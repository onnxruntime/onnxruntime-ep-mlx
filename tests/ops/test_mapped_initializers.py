"""External-data initializers are mapped read-only instead of copied into the EP."""

from __future__ import annotations

import ctypes
import gc
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from test_shared_initializers import model

# A non-page offset: the tensor must be an element-aligned view into a page-aligned window.
OFFSET = 4160


def save_external(path: Path, weights: np.ndarray, *, offset=OFFSET):
    proto = onnx.load_from_string(model(weights))
    tensor = proto.graph.initializer[0]
    tensor.ClearField("raw_data")
    for key, value in {"location": "weights.bin", "offset": offset, "length": weights.nbytes}.items():
        tensor.external_data.add(key=key, value=str(value))
    tensor.data_location = onnx.TensorProto.EXTERNAL
    staged = path / "weights.bin.tmp"
    staged.write_bytes(b"\0" * offset + weights.tobytes())
    os.replace(staged, path / "weights.bin")
    onnx.save(proto, path / "model.onnx")
    return str(path / "model.onnx")


def session(path):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return ort.InferenceSession(path, options, providers=["MLXExecutionProvider"])


def run(executor, weights):
    rows = executor.run(None, {"indices": np.array([3], np.int64)})[0]
    np.testing.assert_array_equal(rows, weights[3:4])


def phys_footprint():
    usage = (ctypes.c_uint64 * 80)()
    assert ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, usage) == 0
    return usage[2 + 7]


@pytest.fixture(autouse=True)
def eager(monkeypatch):
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", "1")
    gc.collect()


def test_replaced_file_keeps_old_session_and_maps_new_contents(tmp_path):
    old = np.arange(1024 * 64, dtype=np.float32).reshape(1024, 64)
    path = save_external(tmp_path, old)
    first = session(path)
    run(first, old)
    new = old[::-1].copy()
    save_external(tmp_path, new)
    run(first, old)
    run(session(path), new)


@pytest.mark.parametrize("dtype", [np.float16, np.int32, np.uint8, np.float64])
def test_mapped_dtypes_match_contents(tmp_path, dtype):
    weights = (np.arange(256 * 128) % 97).astype(dtype).reshape(256, 128)
    run(session(save_external(tmp_path, weights)), weights)


def test_misaligned_external_offset_is_copied(tmp_path):
    weights = (np.arange(256 * 128) % 97).astype(np.int32).reshape(256, 128)
    run(session(save_external(tmp_path, weights, offset=OFFSET + 1)), weights)


@pytest.mark.skipif(os.environ.get("MLX_MAPPED_CHILD") is None, reason="run by footprint test")
def test_mapped_footprint_child():
    weights = np.ones((4096, 4096), np.float32)
    path = save_external(Path(os.environ["MLX_MAPPED_DIR"]), weights)
    del weights
    gc.collect()
    expected = np.ones((4, 4096), np.float32)
    before = phys_footprint()
    executor = session(path)
    run(executor, expected)
    print(f"FOOTPRINT {phys_footprint() - before}")


@pytest.mark.parametrize("mapped", [True, False])
def test_mapping_avoids_ep_weight_copy(tmp_path, mapped):
    env = {**os.environ, "MLX_MAPPED_CHILD": "1", "MLX_MAPPED_DIR": str(tmp_path)}
    env.pop("ONNXRUNTIME_EP_MLX_NO_MAPPED_INITIALIZERS", None)
    if not mapped:
        env["ONNXRUNTIME_EP_MLX_NO_MAPPED_INITIALIZERS"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", f"{Path(__file__)}::test_mapped_footprint_child",
         "-q", "-s", "-p", "no:cacheprovider"],
        check=False, timeout=120, capture_output=True, text=True, env=env, cwd=Path(__file__).parent)
    assert result.returncode == 0, result.stdout + result.stderr
    grown = int(result.stdout.split("FOOTPRINT ")[1].split()[0])
    weights = 4096 * 4096 * 4
    if mapped:
        assert grown < weights // 4, grown
    else:
        assert grown >= weights, grown
