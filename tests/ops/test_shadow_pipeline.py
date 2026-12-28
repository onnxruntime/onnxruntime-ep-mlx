"""End-to-end multi-partition ORT session tests for cross-subgraph shadow pipelining."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest

BOUNDARY_METADATA_KEY = "onnxruntime_ep_mlx.layer_boundary_outputs"


def _chain_model_bytes() -> bytes:
    """Three-stage sequential graph cut into 3 MLX fused subgraphs via layer boundaries."""
    x = ir.val("x", dtype=ir.DataType.FLOAT, shape=["rows", 64])
    tape = ir.tape.Tape()
    b0 = tape.initializer(ir.tensor(np.float32(0.15), name="b0"))
    s0 = tape.initializer(ir.tensor(np.float32(0.75), name="s0"))
    b1 = tape.initializer(ir.tensor(np.float32(-0.2), name="b1"))
    s1 = tape.initializer(ir.tensor(np.float32(1.1), name="s1"))
    b2 = tape.initializer(ir.tensor(np.float32(0.05), name="b2"))
    s2 = tape.initializer(ir.tensor(np.float32(0.65), name="s2"))

    h0 = tape.op("Tanh", [tape.op("Mul", [tape.op("Add", [x, b0]), s0])])
    h0.name, h0.dtype, h0.shape = "h0", ir.DataType.FLOAT, ir.Shape(["rows", 64])
    h1 = tape.op("Sin", [tape.op("Add", [tape.op("Mul", [h0, s1]), b1])])
    h1.name, h1.dtype, h1.shape = "h1", ir.DataType.FLOAT, ir.Shape(["rows", 64])
    y = tape.op("Tanh", [tape.op("Add", [tape.op("Mul", [h1, s2]), b2])])
    y.name, y.dtype, y.shape = "y", ir.DataType.FLOAT, ir.Shape(["rows", 64])

    for index, node in enumerate(tape.nodes):
        node.name = f"chain.{index}"
    model = ir.Model(
        ir.Graph(
            [x],
            [y],
            nodes=tape.nodes,
            initializers=tape.initializers,
            opset_imports={"": 18},
            name="shadow_chain",
        ),
        ir_version=10,
    )
    proto = ir.to_proto(model)
    entry = proto.metadata_props.add()
    entry.key = BOUNDARY_METADATA_KEY
    # Include the terminal stage output "y" so the final-tail merge keeps all 3 explicit stages.
    entry.value = json.dumps(["h0", "h1", "y"])
    onnx.checker.check_model(proto, full_check=True)
    return proto.SerializeToString()


def _chain_reference(x: np.ndarray) -> np.ndarray:
    h0 = np.tanh((x + np.float32(0.15)) * np.float32(0.75))
    h1 = np.sin(h0 * np.float32(1.1) + np.float32(-0.2))
    return np.tanh(h1 * np.float32(0.65) + np.float32(0.05))


def _diamond_model_bytes() -> bytes:
    """Four-partition diamond graph with two independent middle branches for ORT_PARALLEL."""
    x = ir.val("x", dtype=ir.DataType.FLOAT, shape=["rows", 64])
    tape = ir.tape.Tape()
    b0 = tape.initializer(ir.tensor(np.float32(0.1), name="b0"))
    sa = tape.initializer(ir.tensor(np.float32(0.9), name="sa"))
    ba = tape.initializer(ir.tensor(np.float32(0.2), name="ba"))
    sb = tape.initializer(ir.tensor(np.float32(-0.8), name="sb"))
    bb = tape.initializer(ir.tensor(np.float32(0.3), name="bb"))
    sm = tape.initializer(ir.tensor(np.float32(0.5), name="sm"))

    h0 = tape.op("Tanh", [tape.op("Add", [x, b0])])
    h0.name, h0.dtype, h0.shape = "h0", ir.DataType.FLOAT, ir.Shape(["rows", 64])
    branch_a = tape.op("Sin", [tape.op("Add", [tape.op("Mul", [h0, sa]), ba])])
    branch_a.name, branch_a.dtype, branch_a.shape = "branch_a", ir.DataType.FLOAT, ir.Shape(["rows", 64])
    branch_b = tape.op("Cos", [tape.op("Add", [tape.op("Mul", [h0, sb]), bb])])
    branch_b.name, branch_b.dtype, branch_b.shape = "branch_b", ir.DataType.FLOAT, ir.Shape(["rows", 64])
    y = tape.op("Tanh", [tape.op("Mul", [tape.op("Add", [branch_a, branch_b]), sm])])
    y.name, y.dtype, y.shape = "y", ir.DataType.FLOAT, ir.Shape(["rows", 64])

    for index, node in enumerate(tape.nodes):
        node.name = f"diamond.{index}"
    model = ir.Model(
        ir.Graph(
            [x],
            [y],
            nodes=tape.nodes,
            initializers=tape.initializers,
            opset_imports={"": 18},
            name="shadow_diamond",
        ),
        ir_version=10,
    )
    proto = ir.to_proto(model)
    entry = proto.metadata_props.add()
    entry.key = BOUNDARY_METADATA_KEY
    # Include the terminal merge output "y" so branch_b and y stay separate and ORT_PARALLEL
    # exercises two genuinely independent middle branches.
    entry.value = json.dumps(["h0", "branch_a", "branch_b", "y"])
    onnx.checker.check_model(proto, full_check=True)
    return proto.SerializeToString()


def _diamond_reference(x: np.ndarray) -> np.ndarray:
    h0 = np.tanh(x + np.float32(0.1))
    branch_a = np.sin(h0 * np.float32(0.9) + np.float32(0.2))
    branch_b = np.cos(h0 * np.float32(-0.8) + np.float32(0.3))
    return np.tanh((branch_a + branch_b) * np.float32(0.5))


def _run_probe(tmp_path, mode: str, shadow_enabled: bool) -> list[dict]:
    trace = tmp_path / f"trace_{mode}_{int(shadow_enabled)}.json"
    env = {
        **os.environ,
        "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
        "ONNXRUNTIME_EP_MLX_LAYER_PARTITIONS": "1",
        "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0",
        "ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE": "0",
        "ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE": "1" if shadow_enabled else "0",
    }
    proc = subprocess.run(
        [sys.executable, __file__, "--mode", mode],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"probe {mode} failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    with open(trace) as stream:
        return json.load(stream)


def _claim_args(events: list[dict]) -> dict:
    claims = [e["args"] for e in events if e.get("name") == "mlx.getcapability"]
    assert len(claims) == 1, f"expected 1 getcapability event, got {len(claims)}"
    return claims[0]


def _full_copyout_count(events: list[dict]) -> int:
    return sum(
        1
        for e in events
        if e.get("name") == "mlx.copyout_bytes" and "full" in e.get("args", {})
    )


def _execution_paths(events: list[dict]) -> list[str]:
    return [e["args"]["path"] for e in events if e.get("cat") == "ep.path"]


@pytest.mark.parametrize("mode", ["eager", "compiled"])
def test_multi_partition_shadow_pipeline_skips_intermediate_copyouts(tmp_path, mode):
    baseline = _run_probe(tmp_path, mode, shadow_enabled=False)
    shadowed = _run_probe(tmp_path, mode, shadow_enabled=True)

    for events in (baseline, shadowed):
        claim = _claim_args(events)
        assert claim["claimed"] == claim["total"]
        assert claim["fused_subgraphs"] == 3

    if mode == "eager":
        assert set(_execution_paths(shadowed)) == {"eager"}
    else:
        assert "general" in _execution_paths(shadowed)

    # 4 runs x 3 partitions = 12 full copyouts without shadow pipelining;
    # with shadow pipelining active, h0 and h1 stay on GPU so only y (4 full copyouts) copies out.
    assert _full_copyout_count(baseline) == 12
    assert _full_copyout_count(shadowed) == 4


@pytest.mark.parametrize("mode", ["parallel_api", "parallel_api_compiled", "parallel_config"])
def test_parallel_execution_mode_disables_shadow_pipeline_upfront(tmp_path, mode):
    events = _run_probe(tmp_path, mode, shadow_enabled=True)
    claim = _claim_args(events)
    assert claim["claimed"] == claim["total"]
    assert claim["fused_subgraphs"] == 4
    # ORT_PARALLEL must disable shadowing at EP creation and survive repeated runs across 4
    # inter-op worker threads: all 4 partitions perform full copyouts on all 12 runs (48 total).
    assert _full_copyout_count(events) == 48
    if mode == "parallel_api_compiled":
        assert "general" in _execution_paths(events)


@pytest.mark.parametrize("mode", ["parallel_api", "parallel_config"])
def test_parallel_execution_mode_rejects_device_tensors_upfront(mode):
    env = {
        **os.environ,
        "ONNXRUNTIME_EP_MLX_DEVICE_TENSORS": "1",
        "ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE": "1",
    }
    proc = subprocess.run(
        [sys.executable, __file__, "--mode", f"{mode}_device_tensors_rejected"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"probe {mode} failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def _probe_main(mode: str) -> None:
    ort.register_execution_provider_library(
        "MLXExecutionProvider", os.environ["ONNXRUNTIME_MLX_EP_LIB"]
    )
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")

    if mode in ("parallel_api_device_tensors_rejected", "parallel_config_device_tensors_rejected"):
        options.inter_op_num_threads = 4
        if mode == "parallel_api_device_tensors_rejected":
            options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
        else:
            options.add_session_config_entry("session.execution_mode", "parallel")
        with pytest.raises(
            Exception,
            match="ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1.*ORT_SEQUENTIAL",
        ):
            ort.InferenceSession(
                _diamond_model_bytes(),
                options,
                providers=["MLXExecutionProvider"],
                enable_fallback=False,
            )
        return

    if mode == "eager":
        options.inter_op_num_threads = 1
        options.add_session_config_entry("ep.mlx.enable_compile", "0")
        model = _chain_model_bytes()
        ref = _chain_reference
        row_schedule = (4, 8, 4, 8)
    elif mode == "compiled":
        options.inter_op_num_threads = 1
        options.add_session_config_entry("ep.mlx.enable_compile", "1")
        model = _chain_model_bytes()
        ref = _chain_reference
        row_schedule = (4, 8, 4, 8)
    elif mode == "parallel_api":
        options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
        options.inter_op_num_threads = 4
        options.add_session_config_entry("ep.mlx.enable_compile", "0")
        model = _diamond_model_bytes()
        ref = _diamond_reference
        row_schedule = (4, 8, 4, 8) * 3
    elif mode == "parallel_api_compiled":
        options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
        options.inter_op_num_threads = 4
        options.add_session_config_entry("ep.mlx.enable_compile", "1")
        model = _diamond_model_bytes()
        ref = _diamond_reference
        row_schedule = (4, 8, 4, 8) * 3
    elif mode == "parallel_config":
        options.inter_op_num_threads = 4
        options.add_session_config_entry("session.execution_mode", "parallel")
        options.add_session_config_entry("ep.mlx.enable_compile", "0")
        model = _diamond_model_bytes()
        ref = _diamond_reference
        row_schedule = (4, 8, 4, 8) * 3
    else:
        raise ValueError(f"unknown probe mode: {mode}")

    session = ort.InferenceSession(
        model, options, providers=["MLXExecutionProvider"], enable_fallback=False
    )
    session.disable_fallback()

    for step, rows in enumerate(row_schedule):
        x = np.linspace(-1.0, 1.0, rows * 64, dtype=np.float32).reshape(rows, 64)
        x += np.float32(step * 0.17)
        expected = ref(x)
        actual = session.run(None, {"x": x})[0]
        # Immediately mutate caller input buffer after Run returns to ensure no live borrow leaks.
        x.fill(np.nan)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    _probe_main(parser.parse_args().mode)
