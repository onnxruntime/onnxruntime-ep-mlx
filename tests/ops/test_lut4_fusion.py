"""Frozen blocked lookup-4 products retain ordinary ONNX semantics and outputs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import _models as models
import ml_dtypes
import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest


def _buffers(k, n, block):
    blocks = (k * n + block - 1) // block
    rng = np.random.default_rng(23)
    return {
        "packed": rng.integers(0, 256, blocks * block // 2, dtype=np.uint8),
        "scales": rng.uniform(0.01, 0.1, blocks).astype(np.float32),
        "book": np.linspace(-1, 1, 16, dtype=np.float32) ** 3,
        "sixteen": np.array(16, np.int64),
        "axes": np.array([1], np.int64),
        "blocks": np.array([-1, block], np.int64),
        "flat": np.array([-1], np.int64),
        "start": np.array([0], np.int64),
        "end": np.array([k * n], np.int64),
        "axis": np.array([0], np.int64),
        "matrix": np.array([k, n], np.int64),
    }


def _lookup(
    tape,
    x,
    buffers,
    *,
    prefix="",
    transpose=False,
    low_first=False,
    live=False,
    precision=None,
    adjoint=False,
):
    values, inputs = {}, []
    for name, array in buffers.items():
        tensor = ir.tensor(array, name=prefix + name)
        if live and name in {"packed", "scales"}:
            values[name] = models.tensor(prefix + name, tensor.dtype, array.shape)
            inputs.append(values[name])
        else:
            values[name] = tape.initializer(tensor)
    integer = tape.op("Cast", [values["packed"]], {"to": int(ir.DataType.INT64)})
    high = tape.op("Div", [integer, values["sixteen"]])
    low = tape.op("Mod", [integer, values["sixteen"]])
    hi, lo = [tape.op("Unsqueeze", [v, values["axes"]]) for v in (high, low)]
    pairs = tape.op("Concat", [lo, hi] if low_first else [hi, lo], {"axis": 1})
    indices = tape.op("Reshape", [pairs, values["blocks"]])
    decoded = tape.op("Gather", [values["book"], indices], {"axis": 0})
    scale = tape.op("Unsqueeze", [values["scales"], values["axes"]])
    scaled = tape.op("Mul", [decoded, scale])
    flat = tape.op("Reshape", [scaled, values["flat"]])
    trimmed = tape.op("Slice", [flat, values["start"], values["end"], values["axis"]])
    weight = tape.op("Reshape", [trimmed, values["matrix"]])
    k, n = buffers["matrix"].tolist()
    weight.name, weight.dtype, weight.shape = (
        prefix + "weight",
        ir.DataType.FLOAT,
        ir.Shape([k, n]),
    )
    compute_weight = weight
    operand = x
    if precision is not None:
        dtype = ir.DataType.FLOAT16 if precision == "fp16" else ir.DataType.BFLOAT16
        compute_weight = tape.op("Cast", [weight], {"to": int(dtype)})
        if adjoint:
            compute_weight = tape.op(
                "Cast", [compute_weight], {"to": int(ir.DataType.FLOAT)}
            )
        else:
            operand = tape.op("Cast", [x], {"to": int(dtype)})
    right = (
        tape.op("Transpose", [compute_weight], {"perm": [1, 0]})
        if transpose
        else compute_weight
    )
    output = tape.op("MatMul", [operand, right])
    tape.nodes[-1].name = prefix + "product"
    if precision is not None and not adjoint:
        output = tape.op("Cast", [output], {"to": int(ir.DataType.FLOAT)})
    output.name, output.dtype = prefix + "y", ir.DataType.FLOAT
    output.shape = ir.Shape([*x.shape[:-1], k if transpose else n])
    return output, weight, inputs


def _model(
    *,
    transpose=False,
    shared=False,
    live=False,
    low_first=False,
    rank=2,
    k=19,
    n=23,
    block=64,
    precision=None,
    adjoint=False,
):
    buffers = _buffers(k, n, block)
    inner = n if transpose else k
    prefix = [] if rank == 1 else ["m"] if rank == 2 else [2, "m"]
    x = models.tensor("x", ir.DataType.FLOAT, [*prefix, inner])
    tape = ir.tape.Tape()
    output, weight, inputs = _lookup(
        tape,
        x,
        buffers,
        transpose=transpose,
        low_first=low_first,
        live=live,
        precision=precision,
        adjoint=adjoint,
    )
    outputs = [output]
    if shared:
        added = tape.op("Add", [weight, weight])
        added.name, added.dtype, added.shape = "shared", weight.dtype, weight.shape
        outputs.extend([weight, added])
    model = ir.Model(
        ir.Graph(
            [x, *inputs],
            outputs,
            nodes=tape.nodes,
            initializers=tape.initializers,
            opset_imports={"": 18},
            name="lookup4",
        ),
        ir_version=10,
    )
    onnx.checker.check_model(ir.to_proto(model), full_check=True)
    return model, buffers["packed"], buffers["scales"], buffers["book"], (k, n)


def _session(model, provider):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    if provider == "MLXExecutionProvider":
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return ort.InferenceSession(
        ir.to_proto(model).SerializeToString(), options, providers=[provider]
    )


def _reference(packed, scales, book, shape, low_first=False):
    codes = np.stack(
        [packed & 15, packed >> 4] if low_first else [packed >> 4, packed & 15], axis=1
    ).reshape(-1)
    decoded = book[codes].reshape(len(scales), -1) * scales[:, None]
    return decoded.reshape(-1)[: np.prod(shape)].reshape(shape)


@pytest.mark.parametrize("transpose", [False, True], ids=["forward", "transpose"])
@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("shared", [False, True])
def test_lut4_session_replay(transpose, rank, shared):
    model, p, s, book, shape = _model(transpose=transpose, rank=rank, shared=shared)
    runtime = _session(model, "MLXExecutionProvider")
    cpu = _session(model, "CPUExecutionProvider")
    weight = _reference(p, s, book, shape)
    rng = np.random.default_rng(17)
    for m in [1] if rank == 1 else [1, 17, 128, 129, 0, 3, 1]:
        prefix = () if rank == 1 else (m,) if rank == 2 else (2, m)
        x = rng.normal(0, 0.1, (*prefix, shape[1] if transpose else shape[0])).astype(
            np.float32
        )
        actual = runtime.run(None, {"x": x})
        expected = x @ (weight.T if transpose else weight)
        np.testing.assert_allclose(actual[0], expected, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(
            actual[0], cpu.run(None, {"x": x})[0], rtol=1e-4, atol=1e-6
        )
        if shared:
            np.testing.assert_array_equal(actual[1], weight)
            np.testing.assert_array_equal(actual[2], weight + weight)


@pytest.mark.parametrize("low_first,live", [(True, False), (False, True)])
def test_lut4_unmatched_and_live_parameters(low_first, live):
    model, p, s, book, shape = _model(low_first=low_first, live=live)
    runtime = _session(model, "MLXExecutionProvider")
    x = np.ones((3, shape[0]), np.float32)
    for _ in range(3):
        feeds = {"x": x, **({"packed": p, "scales": s} if live else {})}
        expected = x @ _reference(p, s, book, shape, low_first)
        np.testing.assert_allclose(
            runtime.run(None, feeds)[0], expected, rtol=1e-4, atol=1e-6
        )
        if live:
            p = (p // 2).copy()
            s = (s * np.float32(0.5)).copy()


def test_lut4_dispatch_probe():
    model, p, s, book, shape = _model(transpose=True)
    runtime = _session(model, "MLXExecutionProvider")
    for m in [1, 3]:
        x = np.full((m, shape[1]), 0.1, np.float32)
        np.testing.assert_allclose(
            runtime.run(None, {"x": x})[0],
            x @ _reference(p, s, book, shape).T,
            rtol=1e-4,
            atol=1e-6,
        )


def test_lut4_actual_dispatch(tmp_path):
    for disabled in [False, True]:
        trace = tmp_path / f"lookup-{disabled}.json"
        env = {**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace)}
        if disabled:
            env["ONNXRUNTIME_EP_MLX_NO_LUT4_FUSION"] = "1"
        else:
            env.pop("ONNXRUNTIME_EP_MLX_NO_LUT4_FUSION", None)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                f"{Path(__file__)}::test_lut4_composed_dispatch_probe",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            env=env,
            check=True,
            timeout=180,
        )
        events = json.loads(trace.read_text())
        kernels = {
            e.get("args", {}).get("kernel") for e in events if e.get("cat") == "op.fast"
        }
        assert ("mlx_lookup4_matmul" in kernels) is not disabled, kernels
        if not disabled:
            assert (
                sum(
                    e.get("args", {}).get("kernel") == "mlx_lookup4_matmul"
                    for e in events
                )
                == 6
            )
        if not disabled:
            calls = [e for e in events if e["name"].startswith("mlx.compute[")]
            assert len(calls) == 2, calls
            assert len({e["args"]["partition_id"] for e in calls}) == 1, calls
            assert all(
                e["name"] == "mlx.compute[eager]"
                and e["args"]["nodes"] == 5
                and e["args"]["ops"] == "MatMul,Tanh,MatMul,Tanh,MatMul"
                for e in calls
            ), calls
            regions = [
                e for e in events
                if e.get("cat") == "ep.region"
                and e["args"]["partition_id"] == calls[0]["args"]["partition_id"]
            ]
            assert len(regions) == 4 and all(
                e["name"] == "mlx.region[general]" and e["args"]["nodes"] == 1
                for e in regions
            ), regions
            assert {e["args"]["region_id"] for e in regions} == {0, 1}, regions


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_lut4_nonfinite_input_classification(value):
    model, p, s, book, shape = _model()
    runtime = _session(model, "MLXExecutionProvider")
    x = np.zeros((1, shape[0]), np.float32)
    x[0, 0] = value
    with np.errstate(invalid="ignore"):
        expected = x @ _reference(p, s, book, shape)
    np.testing.assert_allclose(
        runtime.run(None, {"x": x})[0], expected, rtol=1e-4, atol=1e-6, equal_nan=True
    )


def test_lut4_overridable_initializers():
    model, p, s, book, shape = _model()
    for name in ("packed", "scales"):
        model.graph.inputs.append(model.graph.initializers[name])
    runtime = _session(model, "MLXExecutionProvider")
    x = np.full((2, shape[0]), 0.1, np.float32)
    for _ in range(3):
        expected = x @ _reference(p, s, book, shape)
        np.testing.assert_allclose(
            runtime.run(None, {"x": x, "packed": p, "scales": s})[0],
            expected,
            rtol=1e-4,
            atol=1e-6,
        )
        p = (p // 2).copy()
        s = (s * np.float32(0.5)).copy()


def test_lut4_nested_outputs_and_branch_weights():
    shape = (19, 23)
    buffers = _buffers(*shape, 64)
    p, s, book = (buffers[name] for name in ("packed", "scales", "book"))
    alternative = np.bitwise_xor(p, np.uint8(15))
    condition = models.tensor("condition", ir.DataType.BOOL, [])
    x = models.tensor("x", ir.DataType.FLOAT, ["m", shape[0]])

    def branch(name, packed):
        tape = ir.tape.Tape()
        output, weight, _ = _lookup(tape, x, {**buffers, "packed": packed})
        return ir.Graph(
            [],
            [output, weight],
            nodes=tape.nodes,
            initializers=tape.initializers,
            opset_imports={"": 18},
            name=name,
        )

    y = models.tensor("y", ir.DataType.FLOAT, ["m", shape[1]])
    w = models.tensor("w", ir.DataType.FLOAT, list(shape))
    node = ir.node(
        "If",
        [condition],
        outputs=[y, w],
        attributes={
            "then_branch": branch("then", p),
            "else_branch": branch("else", alternative),
        },
    )
    model = ir.Model(
        ir.Graph(
            [condition, x],
            [y, w],
            nodes=[node],
            opset_imports={"": 18},
            name="nested_lookup",
        ),
        ir_version=10,
    )
    onnx.checker.check_model(ir.to_proto(model), full_check=True)
    runtime = _session(model, "MLXExecutionProvider")
    for condition, m in [(True, 1), (False, 3), (True, 2), (False, 1)]:
        x = np.full((m, shape[0]), 0.1, np.float32)
        expected = _reference(p if condition else alternative, s, book, shape)
        y, w = runtime.run(None, {"x": x, "condition": np.array(condition)})
        np.testing.assert_allclose(y, x @ expected, rtol=1e-4, atol=1e-6)
        np.testing.assert_array_equal(w, expected)


def test_lut4_composed_dispatch_probe():
    tape, weights = ir.tape.Tape(), []
    x = models.tensor("x", ir.DataType.FLOAT, ["m", 23])
    previous = x
    for layer in range(3):
        buffers = _buffers(23, 23, 64)
        buffers["packed"] = np.bitwise_xor(buffers["packed"], np.uint8(layer * 17))
        previous, _, _ = _lookup(tape, previous, buffers, prefix=f"layer{layer}_")
        weights.append(
            _reference(buffers["packed"], buffers["scales"], buffers["book"], (23, 23))
        )
        if layer < 2:
            previous = tape.op("Tanh", [previous])
            previous.name = f"layer{layer}_activation"
            previous.dtype, previous.shape = ir.DataType.FLOAT, ir.Shape(["m", 23])
    model = ir.Model(
        ir.Graph(
            [x],
            [previous],
            nodes=tape.nodes,
            initializers=tape.initializers,
            opset_imports={"": 18},
            name="composed_lookup",
        ),
        ir_version=10,
    )
    onnx.checker.check_model(ir.to_proto(model), full_check=True)
    runtime = _session(model, "MLXExecutionProvider")
    for m in [1, 3]:
        x = np.full((m, 23), 0.1, np.float32)
        expected = x
        for i, weight in enumerate(weights):
            expected = expected @ weight
            if i < 2:
                expected = np.tanh(expected)
        np.testing.assert_allclose(
            runtime.run(None, {"x": x})[0], expected, rtol=1e-4, atol=1e-6
        )


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_lut4_rounded_compute(precision, adjoint, transpose, shared, monkeypatch):
    model, p, s, book, shape = _model(
        k=67,
        n=37,
        precision=precision,
        adjoint=adjoint,
        transpose=transpose,
        shared=shared,
    )
    monkeypatch.delenv("ONNXRUNTIME_EP_MLX_NO_LUT4_FUSION", raising=False)
    fused = _session(model, "MLXExecutionProvider")
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_LUT4_FUSION", "1")
    original = _session(model, "MLXExecutionProvider")
    dtype = np.float16 if precision == "fp16" else ml_dtypes.bfloat16
    decoded = _reference(p, s, book, shape)
    weight = decoded.astype(dtype).astype(np.float32)
    weight = weight.T if transpose else weight
    rng = np.random.default_rng(912)
    for m in [1, 17, 128, 129, 0, 3]:
        x = rng.normal(0, 0.1, (m, weight.shape[0])).astype(np.float32)
        expected = (
            x @ weight
            if adjoint
            else (x.astype(dtype).astype(np.float32) @ weight)
            .astype(dtype)
            .astype(np.float32)
        )
        actual = fused.run(None, {"x": x})
        portable = original.run(None, {"x": x})
        for result in [actual[0], portable[0]]:
            np.testing.assert_allclose(
                result,
                expected,
                rtol=1e-4 if adjoint else 0.01,
                atol=1e-6 if adjoint else 0.0001,
            )
        np.testing.assert_array_equal(actual[0], portable[0])
        if shared:
            np.testing.assert_array_equal(actual[1], decoded)
            np.testing.assert_array_equal(actual[2], decoded + decoded)


def test_lut4_rounded_dispatch_probe():
    for precision in ["fp16", "bf16"]:
        for adjoint in [False, True]:
            model, *_ = _model(precision=precision, adjoint=adjoint, transpose=adjoint)
            runtime = _session(model, "MLXExecutionProvider")
            runtime.run(
                None, {"x": np.full((17, 23 if adjoint else 19), 0.1, np.float32)}
            )


def test_lut4_rounded_actual_dispatch(tmp_path):
    for disabled in [False, True]:
        trace = tmp_path / f"rounded-{disabled}.json"
        env = {
            **os.environ,
            "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
            "ONNXRUNTIME_EP_MLX_NO_LUT4_FUSION": "1" if disabled else "0",
        }
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                f"{Path(__file__)}::test_lut4_rounded_dispatch_probe",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            env=env,
            check=True,
            timeout=180,
        )
        events = json.loads(trace.read_text())
        calls = [
            e
            for e in events
            if e.get("cat") == "op.fast"
            and e.get("args", {}).get("kernel") == "lookup4 decode + MLX GEMM"
        ]
        assert len(calls) == (0 if disabled else 4)


def _primal_adjoint_model(precision, *, adjoint_precision=None, adjoint_buffers=None):
    k, n = 67, 37
    buffers = _buffers(k, n, 64)
    x = models.tensor("x", ir.DataType.FLOAT, ["m", k])
    seed = models.tensor("seed", ir.DataType.FLOAT, ["m", n])
    primal, adjoint = ir.tape.Tape(), ir.tape.Tape()
    y, _, _ = _lookup(primal, x, buffers, prefix="primal.", precision=precision)
    cotangent = adjoint.op("Mul", [seed, y])
    cotangent.dtype, cotangent.shape = y.dtype, y.shape
    dx, _, _ = _lookup(adjoint, cotangent,
                       buffers if adjoint_buffers is None else adjoint_buffers,
                       prefix="adjoint.", precision=adjoint_precision or precision,
                       adjoint=True, transpose=True)
    initializers = {v.name.removeprefix("primal."): v for v in primal.initializers}
    additional = []
    for value in adjoint.initializers:
        first = initializers[value.name.removeprefix("adjoint.")]
        if np.array_equal(value.const_value.numpy(), first.const_value.numpy()):
            value.replace_all_uses_with(first)
        else:
            additional.append(value)
    model = ir.Model(ir.Graph([x, seed], [y, dx],
                              nodes=[*primal.nodes, *adjoint.nodes],
                              initializers=[*primal.initializers, *additional],
                              opset_imports={"": 18}, name="primal_adjoint_lookup"),
                     ir_version=10)
    onnx.checker.check_model(ir.to_proto(model), full_check=True)
    return model, buffers


@pytest.mark.parametrize("precision", [None, "fp16", "bf16"], ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("no_compile", ["0", "1"])
def test_lut4_shared_primal_adjoint(precision, no_compile, monkeypatch):
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", no_compile)
    monkeypatch.delenv("ONNXRUNTIME_EP_MLX_NO_LUT4_FUSION", raising=False)
    model, buffers = _primal_adjoint_model(precision)
    fused = _session(model, "MLXExecutionProvider")
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_LUT4_FUSION", "1")
    portable = _session(model, "MLXExecutionProvider")
    dtype = (np.float32 if precision is None else
             np.float16 if precision == "fp16" else ml_dtypes.bfloat16)
    weight = _reference(buffers["packed"], buffers["scales"], buffers["book"], (67, 37))
    rounded = weight.astype(dtype).astype(np.float32)
    rng = np.random.default_rng(931)
    for m in [1, 17, 128, 129, 0, 3, 1]:
        x = rng.normal(0, 0.1, (m, 67)).astype(np.float32)
        seed = rng.normal(0, 0.1, (m, 37)).astype(np.float32)
        feeds = {"x": x, "seed": seed}
        actual, expected = fused.run(None, feeds), portable.run(None, feeds)
        for a, b in zip(actual, expected, strict=True):
            if precision is None:
                # The existing small-row FP32 kernel uses a different reduction
                # from portable GEMM; retain the suite's FP32 comparison policy.
                np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)
            else:
                np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(actual[0],
                                   (x.astype(dtype).astype(np.float32) @ rounded)
                                   .astype(dtype).astype(np.float32),
                                   rtol=1e-4 if precision is None else 0.01,
                                   atol=1e-6 if precision is None else 0.0001)
        # Evaluate the adjoint at the portable forward activation, isolating
        # shared-weight decode semantics from half-GEMM rounding.
        np.testing.assert_allclose(actual[1], (seed * expected[0]) @ rounded.T,
                                   rtol=1e-4, atol=1e-6)


def test_lut4_shared_decode_dispatch_probe(monkeypatch):
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", "1")
    monkeypatch.delenv("ONNXRUNTIME_EP_MLX_NO_LUT4_FUSION", raising=False)
    for precision in ["fp16", "bf16"]:
        model, _ = _primal_adjoint_model(precision)
        session = _session(model, "MLXExecutionProvider")
        session.run(None, {"x": np.ones((3, 67), np.float32),
                           "seed": np.ones((3, 37), np.float32)})


def test_lut4_shared_decode_actual_dispatch(tmp_path):
    trace = tmp_path / "shared-decode.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_lut4_shared_decode_dispatch_probe",
         "-q", "-p", "no:cacheprovider"],
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace)},
        check=True, timeout=180,
    )
    events = json.loads(trace.read_text())
    variants = [e.get("args", {}).get("kernel_variant") for e in events
                if e.get("cat") == "op.fast"]
    assert variants.count("lookup4 decode + MLX GEMM") == 2
    assert variants.count("lookup4 reused decode + MLX GEMM") == 2


@pytest.mark.parametrize("change", ["book", "scales", "precision"])
def test_lut4_shared_decode_preserves_distinct_weights(change, monkeypatch):
    other = _buffers(67, 37, 64)
    if change == "book":
        other["book"] = other["book"][::-1].copy()
    elif change == "scales":
        other["scales"] = other["scales"] * np.float32(0.75)
    precision = "fp16" if change == "precision" else "bf16"
    model, _ = _primal_adjoint_model("bf16", adjoint_precision=precision,
                                     adjoint_buffers=other)
    monkeypatch.delenv("ONNXRUNTIME_EP_MLX_NO_LUT4_FUSION", raising=False)
    fused = _session(model, "MLXExecutionProvider")
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_LUT4_FUSION", "1")
    portable = _session(model, "MLXExecutionProvider")
    rng = np.random.default_rng(92)
    feeds = {"x": rng.normal(0, 0.1, (3, 67)).astype(np.float32),
             "seed": rng.normal(0, 0.1, (3, 37)).astype(np.float32)}
    actual, expected = fused.run(None, feeds), portable.run(None, feeds)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    dtype = np.float16 if precision == "fp16" else ml_dtypes.bfloat16
    weight = _reference(other["packed"], other["scales"], other["book"], (67, 37))
    rounded = weight.astype(dtype).astype(np.float32)
    np.testing.assert_allclose(actual[1], (feeds["seed"] * expected[0]) @ rounded.T,
                               rtol=1e-4, atol=1e-6)
