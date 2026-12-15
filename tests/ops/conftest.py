"""Pytest configuration for the MLX EP op-correctness suite.

The MLX execution-provider plugin is registered once per test session from the
``ONNXRUNTIME_MLX_EP_LIB`` environment variable (the cargo-built
``rust/target/release/libonnxruntime_mlx_ep.dylib``). Running ``pytest`` without
that variable skips the suite rather than failing, so the tests are usable both
in CI and by hand (``ONNXRUNTIME_MLX_EP_LIB=<dylib> pytest tests/ops``).
"""

from __future__ import annotations

import os

import onnxruntime as ort
import pytest

EP_NAME = "MLXExecutionProvider"


@pytest.fixture(scope="session", autouse=True)
def register_mlx_ep() -> None:
    """Register the MLX EP plugin exactly once for the whole session."""
    lib = os.environ.get("ONNXRUNTIME_MLX_EP_LIB")
    if not lib:
        pytest.skip(
            "ONNXRUNTIME_MLX_EP_LIB is not set (absolute path to libonnxruntime_mlx_ep.dylib)",
            allow_module_level=True,
        )
    lib = os.path.abspath(lib)
    if not os.path.isfile(lib):
        pytest.skip(f"MLX EP library not found at {lib}", allow_module_level=True)
    ort.register_execution_provider_library(EP_NAME, lib)


@pytest.fixture(scope="session", autouse=True)
def disable_ort_python_fallback() -> None:
    """Make MLX EP failures fail the test instead of silently rerunning on CPU.

    ORT Python retries a failed session construction, or a ``run()`` that raises ``EPFail``,
    with CPU only and keeps that CPU session. A test would then pass on CPU output. This only
    disables that retry; nodes the EP declines are still assigned to CPU during partitioning.
    A test may still opt in with an explicit ``enable_fallback=True``.
    """
    original = ort.InferenceSession.__init__

    def init(self, *args, **kwargs):
        kwargs.setdefault("enable_fallback", False)
        original(self, *args, **kwargs)

    ort.InferenceSession.__init__ = init
    yield
    ort.InferenceSession.__init__ = original
