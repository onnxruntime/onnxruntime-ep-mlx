"""MLX EP correctness tests for the ONNX quantization family (``rust/src/ops/quant.rs``).

Covers the ops registered by ``RegisterQuantizeOps``:
  * ``QuantizeLinear``        — per-tensor and per-axis scale/zero-point; int8/uint8/int16/uint16
                                outputs; optional zero point (``output_dtype`` attr form).
  * ``DequantizeLinear``      — per-tensor and per-axis; int8/uint8/int16/uint16/int32 inputs.
  * ``DynamicQuantizeLinear`` — uint8 tensor + fp32 scale + uint8 zero-point outputs.
  * ``MatMulInteger``         — int8/uint8 A@B with scalar / per-row / per-column zero points, int32 out.
  * ``Dropout``               — inference form (y = x, optional all-true mask).

Each case is proven to actually run on the MLX EP via ORT per-node profiling (``assert_mlx_claims``,
mirroring ``test_gaps_compute.py``), so the CPU-match check is never a vacuous CPU-fallback pass. The
quantized *integer* outputs are compared bit-exactly against ORT's CPU EP; float outputs (dequantized
values, the DynamicQuantizeLinear scale) are tolerance-gated. ``_models.py`` is not editable, so the
initializer-aware single-node model builder is defined locally (mirroring ``test_ssm_quant.py``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

import _models as m

DT = ir.DataType


# --- local model builder (initializer-aware; _models.py is not editable) ------------------------
def initz(name: str, arr: np.ndarray) -> ir.Value:
    """A constant-initializer value (const_value set) — read by the EP at translate time."""
    t = ir.tensor(arr, name=name)
    return ir.Value(
        name=name, type=ir.TensorType(t.dtype), shape=ir.Shape(list(arr.shape)), const_value=t
    )


def build(
    op: str,
    inputs: list[ir.Value],
    outputs: list[ir.Value],
    *,
    inits: tuple[ir.Value, ...] = (),
    attrs: list[ir.Attr] | None = None,
    domain: str = "",
    opset: int = 24,
) -> bytes:
    """Single-node model; constant-initializer inputs are pulled into the graph initializer list."""
    node = ir.node(
        op,
        inputs,
        attributes={attr.name: attr for attr in (attrs or [])},
        domain=domain,
        outputs=outputs,
    )
    graph_inputs = [i for i in inputs if i.const_value is None and i.name]
    imports = {"": opset}
    if domain:
        imports[domain] = 1
    graph = ir.Graph(
        graph_inputs,
        outputs,
        nodes=[node],
        initializers=list(inits),
        opset_imports=imports,
        name=f"mlx_{op}",
    )
    return ir.to_proto(ir.Model(graph, ir_version=11)).SerializeToString()


# --- helpers ------------------------------------------------------------------------------------
def _cpu_supports(model: bytes, feeds: dict[str, np.ndarray]) -> bool:
    """True iff ORT's CPU EP can build+run this model (skip dtypes CPU lacks kernels for)."""
    try:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"]).run(None, feeds)
        return True
    except Exception:
        return False


def assert_mlx_claims(model: bytes, feeds: dict[str, np.ndarray]) -> None:
    """Assert the MLX EP actually claims (executes) at least one node of ``model``.

    ``m.run_mlx`` enables CPU fallback, so a node the EP declines silently runs on CPU and a
    CPU-match check would pass vacuously. ORT per-node profiling confirms an ``MLXExecutionProvider``
    node ran.
    """
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.enable_profiling = True
    opts.profile_file_prefix = "mlx_quant_probe"
    sess = ort.InferenceSession(model, opts, providers=m.EP_PROVIDERS)
    sess.run(None, feeds)
    profile_path = sess.end_profiling()
    try:
        events = json.load(open(profile_path))
    finally:
        os.remove(profile_path)
    providers = {
        e.get("args", {}).get("provider")
        for e in events
        if e.get("cat") == "Node" and e.get("args", {}).get("provider")
    }
    assert "MLXExecutionProvider" in providers, (
        f"MLX EP did not claim the node (ran on {providers or 'no EP'}); the CPU-match check "
        "would be vacuous"
    )


def check(model: bytes, feeds: dict[str, np.ndarray], *, rtol: float = 1e-5, atol: float = 1e-6):
    """Prove the MLX EP claims the node, then compare its outputs to ORT CPU.

    Integer outputs (quantized tensors, zero points, MatMulInteger results) must match ORT CPU
    bit-exactly; float outputs are tolerance-gated.
    """
    if not _cpu_supports(model, feeds):
        pytest.skip("ORT CPU EP lacks a kernel for this op/dtype in this build")
    assert_mlx_claims(model, feeds)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    expected = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"]).run(None, feeds)
    actual = m.run_mlx(model, feeds)
    assert len(actual) == len(expected), "output count differs"
    for i, (got, want) in enumerate(zip(actual, expected, strict=True)):
        if np.issubdtype(want.dtype, np.integer) or want.dtype == np.bool_:
            np.testing.assert_array_equal(got, want, err_msg=f"output {i} ({want.dtype}) not exact")
        else:
            np.testing.assert_allclose(got, want, rtol=rtol, atol=atol, err_msg=f"output {i}")


_NP = {
    DT.INT8: np.int8,
    DT.UINT8: np.uint8,
    DT.INT16: np.int16,
    DT.UINT16: np.uint16,
    DT.INT32: np.int32,
}


def _rng(tag: str) -> np.random.Generator:
    return np.random.default_rng(abs(hash(tag)) & 0xFFFFFFFF)


# --- QuantizeLinear -----------------------------------------------------------------------------
# id, output dtype, zero-point value(s), axis (None => per-tensor scalar scale/zp)
_QLINEAR = [
    ("pertensor-int8", DT.INT8, -5, None),
    ("pertensor-uint8", DT.UINT8, 128, None),
    ("pertensor-int16", DT.INT16, -100, None),
    ("pertensor-uint16", DT.UINT16, 30000, None),
    ("peraxis0-int8", DT.INT8, [-3, 4], 0),
    ("peraxis1-uint8", DT.UINT8, [100, 128, 150], 1),
]


@pytest.mark.parametrize("case", _QLINEAR, ids=[c[0] for c in _QLINEAR])
def test_quantize_linear(case: tuple) -> None:
    name, out_dt, zp_val, axis = case
    xshape = [2, 3]
    rng = _rng(("q", name))
    x = (rng.standard_normal(xshape) * 3.0).astype(np.float32)

    if axis is None:
        scale = np.array(0.037, np.float32)
        zp = np.array(zp_val, _NP[out_dt])
        attrs = []
    else:
        c = xshape[axis]
        scale = (np.linspace(0.02, 0.09, c)).astype(np.float32)
        zp = np.array(zp_val, _NP[out_dt])
        attrs = [ir.AttrInt64("axis", axis)]

    s_init, z_init = initz("scale", scale), initz("zp", zp)
    model = build(
        "QuantizeLinear",
        [m.tensor("x", DT.FLOAT, xshape), s_init, z_init],
        [m.tensor("y", out_dt, xshape)],
        inits=(s_init, z_init),
        attrs=attrs,
    )
    check(model, {"x": x})


def test_quantize_linear_no_zero_point() -> None:
    """Optional-zero-point branch: output dtype pinned by the ``output_dtype`` attribute (opset 21+)."""
    xshape = [2, 4]
    x = (_rng("q-nozp").standard_normal(xshape) * 2.0).astype(np.float32)
    scale = initz("scale", np.array(0.05, np.float32))
    model = build(
        "QuantizeLinear",
        [m.tensor("x", DT.FLOAT, xshape), scale],
        [m.tensor("y", DT.UINT8, xshape)],
        inits=(scale,),
        attrs=[ir.AttrInt64("output_dtype", int(DT.UINT8))],
    )
    check(model, {"x": x})


def test_quantize_linear_honors_float16_precision() -> None:
    """The opset-24 precision attribute applies to division, not the final integer clamp."""
    x = np.array([2049.0, -2049.0, 3.25], np.float32)
    scale = initz("scale", np.array(1.0, np.float32))
    zp = initz("zp", np.array(0, np.int16))
    model = build(
        "QuantizeLinear",
        [m.tensor("x", DT.FLOAT, [3]), scale, zp],
        [m.tensor("y", DT.INT16, [3])],
        inits=(scale, zp),
        attrs=[ir.AttrInt64("precision", int(DT.FLOAT16))],
    )
    assert_mlx_claims(model, {"x": x})
    (actual,) = m.run_mlx(model, {"x": x})
    expected = np.rint(x.astype(np.float16)).astype(np.int16)
    np.testing.assert_array_equal(actual, expected)


def _round_to_bfloat16(x: np.ndarray) -> np.ndarray:
    """Round fp32 values to bfloat16, returned as fp32 for NumPy reference arithmetic."""
    bits = x.astype(np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def test_quantize_linear_bfloat16_inputs() -> None:
    """Bfloat16 x/scale use bfloat16 division precision, including the in-graph Cast boundary."""
    x = np.array([[1.01, -0.99, 2.49], [3.51, -2.51, 0.49]], np.float32)
    scale = np.array(0.2, np.float32)
    x_v = m.tensor("x", DT.FLOAT, [2, 3])
    scale_v = m.tensor("scale", DT.FLOAT, [])
    x_bf = m.tensor("x_bf", DT.BFLOAT16, [2, 3])
    scale_bf = m.tensor("scale_bf", DT.BFLOAT16, [])
    y = m.tensor("y", DT.INT8, [2, 3])
    graph = ir.Graph(
        [x_v, scale_v],
        [y],
        nodes=[
            ir.node("Cast", [x_v], attributes={"to": int(DT.BFLOAT16)}, outputs=[x_bf]),
            ir.node("Cast", [scale_v], attributes={"to": int(DT.BFLOAT16)}, outputs=[scale_bf]),
            ir.node(
                "QuantizeLinear",
                [x_bf, scale_bf],
                attributes={"output_dtype": int(DT.INT8)},
                outputs=[y],
            ),
        ],
        opset_imports={"": 24},
        name="mlx_bfloat16_quantize",
    )
    model = ir.to_proto(ir.Model(graph, ir_version=11)).SerializeToString()
    feeds = {"x": x, "scale": scale}
    assert_mlx_claims(model, feeds)
    (actual,) = m.run_mlx(model, feeds)
    expected = np.clip(
        np.rint(_round_to_bfloat16(x) / _round_to_bfloat16(scale)), -128, 127
    ).astype(np.int8)
    np.testing.assert_array_equal(actual, expected)


def test_quantize_linear_blocked_partial_final_block() -> None:
    """Opset-24 blocked scales are repeated by block_size, then trimmed at the input edge."""
    x = np.array([[0.4, 1.1, -0.4, 2.2, -1.4], [1.0, -0.8, 0.6, -1.2, 2.4]], np.float32)
    scale_np = np.array([[0.2, 0.5, 0.7], [0.4, 0.25, 0.6]], np.float32)
    zp_np = np.array([[3, -2, 7], [4, 1, -5]], np.int16)
    scale, zp = initz("scale", scale_np), initz("zp", zp_np)
    model = build(
        "QuantizeLinear",
        [m.tensor("x", DT.FLOAT, [2, 5]), scale, zp],
        [m.tensor("y", DT.INT16, [2, 5])],
        inits=(scale, zp),
        attrs=[ir.AttrInt64("axis", 1), ir.AttrInt64("block_size", 2)],
    )
    assert_mlx_claims(model, {"x": x})
    (actual,) = m.run_mlx(model, {"x": x})
    scale_full = np.repeat(scale_np, 2, axis=1)[:, :5]
    zp_full = np.repeat(zp_np, 2, axis=1)[:, :5]
    expected = np.clip(np.rint(x / scale_full) + zp_full, -32768, 32767).astype(np.int16)
    np.testing.assert_array_equal(actual, expected)


# --- DequantizeLinear ---------------------------------------------------------------------------
# id, input dtype, zero-point value(s), axis (None => per-tensor)
_DQLINEAR = [
    ("pertensor-int8", DT.INT8, -5, None),
    ("pertensor-uint8", DT.UINT8, 130, None),
    ("pertensor-int32", DT.INT32, 0, None),
    ("peraxis0-int8", DT.INT8, [-3, 4], 0),
    ("peraxis1-uint8", DT.UINT8, [100, 128, 150], 1),
]


@pytest.mark.parametrize("case", _DQLINEAR, ids=[c[0] for c in _DQLINEAR])
def test_dequantize_linear(case: tuple) -> None:
    name, in_dt, zp_val, axis = case
    xshape = [2, 3]
    rng = _rng(("dq", name))
    np_dt = _NP[in_dt]
    info = np.iinfo(np_dt)
    x = rng.integers(max(info.min, -1000), min(info.max, 1000), size=xshape, dtype=np_dt)

    if axis is None:
        scale = np.array(0.05, np.float32)
        zp = np.array(zp_val, np_dt)
        attrs = []
    else:
        c = xshape[axis]
        scale = np.linspace(0.02, 0.09, c).astype(np.float32)
        zp = np.array(zp_val, np_dt)
        attrs = [ir.AttrInt64("axis", axis)]

    inputs = [m.tensor("x", in_dt, xshape)]
    s_init, z_init = initz("scale", scale), initz("zp", zp)
    inits = [s_init, z_init]
    inputs += [s_init, z_init]
    model = build(
        "DequantizeLinear", inputs, [m.tensor("y", DT.FLOAT, xshape)], inits=tuple(inits), attrs=attrs
    )
    check(model, {"x": x})


def test_dequantize_linear_no_zero_point() -> None:
    xshape = [3, 2]
    x = _rng("dq-nozp").integers(-120, 120, size=xshape, dtype=np.int8)
    scale = initz("scale", np.array(0.04, np.float32))
    model = build(
        "DequantizeLinear",
        [m.tensor("x", DT.INT8, xshape), scale],
        [m.tensor("y", DT.FLOAT, xshape)],
        inits=(scale,),
    )
    check(model, {"x": x})


def test_dequantize_linear_blocked_float16_output() -> None:
    """Blocked dequantization uses the output dtype as multiplication precision."""
    x = np.array([[13, -7, 3, 19, -11], [8, -5, 17, -9, 4]], np.int16)
    scale_np = np.array([[0.2, 0.5, 0.7], [0.4, 0.25, 0.6]], np.float32)
    zp_np = np.array([[3, -2, 7], [4, 1, -5]], np.int16)
    scale, zp = initz("scale", scale_np), initz("zp", zp_np)
    model = build(
        "DequantizeLinear",
        [m.tensor("x", DT.INT16, [2, 5]), scale, zp],
        [m.tensor("y", DT.FLOAT16, [2, 5])],
        inits=(scale, zp),
        attrs=[
            ir.AttrInt64("axis", 1),
            ir.AttrInt64("block_size", 2),
            ir.AttrInt64("output_dtype", int(DT.FLOAT16)),
        ],
    )
    assert_mlx_claims(model, {"x": x})
    (actual,) = m.run_mlx(model, {"x": x})
    scale_full = np.repeat(scale_np, 2, axis=1)[:, :5]
    zp_full = np.repeat(zp_np, 2, axis=1)[:, :5]
    expected = (x - zp_full).astype(np.float16) * scale_full.astype(np.float16)
    np.testing.assert_array_equal(actual, expected)


# --- DynamicQuantizeLinear ----------------------------------------------------------------------
@pytest.mark.parametrize("shape", [[2, 4], [8], [2, 3, 4]], ids=["2d", "1d", "3d"])
def test_dynamic_quantize_linear(shape: list[int]) -> None:
    x = (_rng(("dql", tuple(shape))).standard_normal(shape) * 4.0).astype(np.float32)
    model = build(
        "DynamicQuantizeLinear",
        [m.tensor("x", DT.FLOAT, shape)],
        [
            m.tensor("y", DT.UINT8, shape),
            m.tensor("y_scale", DT.FLOAT, []),
            m.tensor("y_zero_point", DT.UINT8, []),
        ],
    )
    check(model, {"x": x})


# --- MatMulInteger ------------------------------------------------------------------------------
# id, A dtype, B dtype, a_zp ("none"|"scalar"|"perrow"), b_zp ("none"|"scalar"|"percol")
_MMI = [
    ("uint8-nozp", DT.UINT8, DT.UINT8, "none", "none"),
    ("uint8-scalarzp", DT.UINT8, DT.UINT8, "scalar", "scalar"),
    ("int8-scalarzp", DT.INT8, DT.INT8, "scalar", "scalar"),
    ("uint8-percol-bzp", DT.UINT8, DT.UINT8, "scalar", "percol"),
]


@pytest.mark.parametrize("case", _MMI, ids=[c[0] for c in _MMI])
def test_matmul_integer(case: tuple) -> None:
    name, a_dt, b_dt, a_zp_kind, b_zp_kind = case
    M, K, N = 3, 16, 4
    rng = _rng(("mmi", name))
    a_np, b_np = _NP[a_dt], _NP[b_dt]
    a_info, b_info = np.iinfo(a_np), np.iinfo(b_np)
    A = rng.integers(a_info.min, a_info.max, size=(M, K), dtype=a_np)
    B = rng.integers(b_info.min, b_info.max, size=(K, N), dtype=b_np)

    inputs = [m.tensor("A", a_dt, [M, K]), m.tensor("B", b_dt, [K, N])]
    inits: list[ir.Value] = []

    def _zp(kind: str, np_dt, count: int, name: str) -> ir.Value:
        info = np.iinfo(np_dt)
        if kind == "scalar":
            arr = np.array(rng.integers(info.min, info.max, dtype=np_dt), np_dt)
        else:  # per-row / per-column 1-D
            arr = rng.integers(info.min, info.max, size=(count,), dtype=np_dt)
        v = initz(name, arr)
        inits.append(v)
        return v

    if a_zp_kind != "none" or b_zp_kind != "none":
        inputs.append(_zp(a_zp_kind if a_zp_kind != "none" else "scalar", a_np, M, "a_zp"))
    if b_zp_kind != "none":
        inputs.append(_zp(b_zp_kind, b_np, N, "b_zp"))

    model = build("MatMulInteger", inputs, [m.tensor("Y", DT.INT32, [M, N])], inits=tuple(inits))
    check(model, {"A": A, "B": B})


def test_matmul_integer_per_row_a_zero_point() -> None:
    """Per-row (1-D size M) ``a_zero_point``: valid ONNX, but ORT CPU MatMulInteger only accepts a
    scalar a_zero_point, so this path is verified against an exact numpy integer reference instead of
    ORT CPU (the MLX EP is still proven to claim the node)."""
    M, K, N = 3, 16, 4
    rng = _rng("mmi-perrow")
    A = rng.integers(0, 255, size=(M, K), dtype=np.uint8)
    B = rng.integers(0, 255, size=(K, N), dtype=np.uint8)
    a_zp = rng.integers(0, 255, size=(M,), dtype=np.uint8)
    b_zp = np.array(130, np.uint8)
    az, bz = initz("a_zp", a_zp), initz("b_zp", b_zp)
    model = build(
        "MatMulInteger",
        [m.tensor("A", DT.UINT8, [M, K]), m.tensor("B", DT.UINT8, [K, N]), az, bz],
        [m.tensor("Y", DT.INT32, [M, N])],
        inits=(az, bz),
    )
    feeds = {"A": A, "B": B}
    expected = (A.astype(np.int32) - a_zp.astype(np.int32)[:, None]) @ (
        B.astype(np.int32) - np.int32(b_zp)
    )
    assert_mlx_claims(model, feeds)
    (actual,) = m.run_mlx(model, feeds)
    np.testing.assert_array_equal(actual, expected)


def _large_matmul_integer_model(k, a_dtype, b_dtype, a_zp, b_zp, *, weight=None,
                                overridable=False):
    a_type = helper.np_dtype_to_tensor_dtype(np.dtype(a_dtype))
    b_type = helper.np_dtype_to_tensor_dtype(np.dtype(b_dtype))
    n = weight.shape[1] if weight is not None else "columns"
    inputs = [helper.make_tensor_value_info("A", a_type, ["rows", k])]
    initializers = []
    if weight is None or overridable:
        inputs.append(helper.make_tensor_value_info("B", b_type, [k, n]))
    if weight is not None:
        initializers.append(numpy_helper.from_array(weight, "B"))
    names = ["A", "B"]
    for name, mode, dtype, length in [
        ("AZ", a_zp, a_type, "rows"), ("BZ", b_zp, b_type, n)
    ]:
        if mode == "none":
            names.append("")
            continue
        shape = [] if mode == "scalar" else [1] if mode == "singleton" else [length]
        inputs.append(helper.make_tensor_value_info(name, dtype, shape))
        names.append(name)
    node = helper.make_node("MatMulInteger", names, ["Y"], name="integer_projection")
    graph = helper.make_graph(
        [node], "large_matmul_integer", inputs,
        [helper.make_tensor_value_info("Y", TensorProto.INT32, ["rows", n])], initializers,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    ).SerializeToString()


def _large_integer_session(model):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(
        model, options, providers=["MLXExecutionProvider"], enable_fallback=False,
    )
    session.disable_fallback()
    return session


def _random_int8(rng, shape, dtype):
    limits = np.iinfo(dtype)
    return rng.integers(limits.min, limits.max + 1, shape, dtype=dtype)


def _large_integer_feeds(rng, rows, k, columns, a_dtype, b_dtype, a_zp, b_zp,
                         *, live_weight):
    feeds = {"A": _random_int8(rng, (rows, k), a_dtype)}
    if live_weight:
        feeds["B"] = _random_int8(rng, (k, columns), b_dtype)
    for name, mode, dtype, length in [
        ("AZ", a_zp, a_dtype, rows), ("BZ", b_zp, b_dtype, columns)
    ]:
        if mode != "none":
            shape = () if mode == "scalar" else (1,) if mode == "singleton" else (length,)
            feeds[name] = _random_int8(rng, shape, dtype)
    return feeds


def _large_integer_reference(feeds, weight=None):
    a = feeds["A"].astype(np.int64)
    b = (feeds["B"] if weight is None else weight).astype(np.int64)
    if "AZ" in feeds:
        a -= feeds["AZ"].astype(np.int64).reshape(-1, 1)
    if "BZ" in feeds:
        b -= feeds["BZ"].astype(np.int64).reshape(1, -1)
    return (a @ b).astype(np.int32)


@pytest.mark.parametrize(
    "rows,k,columns,a_dtype,b_dtype,a_zp,b_zp,constant",
    [
        (1, 259, 1, np.uint8, np.uint8, "none", "none", True),
        (4, 257, 7, np.uint8, np.int8, "scalar", "singleton", True),
        (2, 513, 35, np.int8, np.uint8, "axis", "scalar", False),
        (3, 1025, 37, np.int8, np.int8, "axis", "axis", False),
        (5, 511, 13, np.uint8, np.int8, "axis", "axis", True),
        (5, 513, 31, np.uint8, np.int8, "axis", "axis", False),
        (16, 257, 17, np.int8, np.uint8, "axis", "axis", True),
        (17, 769, 33, np.int8, np.uint8, "scalar", "axis", False),
        (33, 257, 1, np.uint8, np.uint8, "axis", "axis", False),
    ],
)
def test_matmul_integer_large_exact(rows, k, columns, a_dtype, b_dtype, a_zp, b_zp, constant):
    rng = np.random.default_rng(rows + k + columns)
    weight = _random_int8(rng, (k, columns), b_dtype) if constant else None
    model = _large_matmul_integer_model(k, a_dtype, b_dtype, a_zp, b_zp, weight=weight)
    session = _large_integer_session(model)
    for _ in range(3):
        feeds = _large_integer_feeds(rng, rows, k, columns, a_dtype, b_dtype, a_zp, b_zp,
                                     live_weight=not constant)
        actual = session.run(None, feeds)[0]
        expected = _large_integer_reference(feeds, weight)
        assert actual.dtype == np.int32 and actual.shape == (rows, columns)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("rows,constant", [(1, True), (2, False), (6, True),
                                          (16, True), (17, True)])
@pytest.mark.parametrize("k", [259, 4097, 33025])
def test_matmul_integer_large_full_range(rows, constant, k):
    weight = np.full((k, 2), 255, np.uint8)
    weight[:, 1] = 0
    model = _large_matmul_integer_model(
        k, np.uint8, np.uint8, "scalar", "axis", weight=weight if constant else None,
    )
    session = _large_integer_session(model)
    feeds = {"A": np.full((rows, k), 255, np.uint8), "AZ": np.array(0, np.uint8),
             "BZ": np.array([0, 255], np.uint8)}
    if not constant:
        feeds["B"] = weight
    actual = session.run(None, feeds)[0]
    np.testing.assert_array_equal(actual, _large_integer_reference(feeds, weight))
    assert actual[0, 0] == k * 65025
    assert actual[0, 1] == -k * 65025


@pytest.mark.parametrize("rows", [1, 7])
def test_matmul_integer_large_portable_fallback(monkeypatch, rows):
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_MATMUL_INTEGER_METAL", "1")
    rng = np.random.default_rng(rows)
    k, columns = 515, 7
    model = _large_matmul_integer_model(k, np.int8, np.uint8, "axis", "axis")
    session = _large_integer_session(model)
    feeds = _large_integer_feeds(rng, rows, k, columns, np.int8, np.uint8, "axis", "axis",
                                 live_weight=True)
    np.testing.assert_array_equal(session.run(None, feeds)[0], _large_integer_reference(feeds))


def test_matmul_integer_large_live_geometry():
    rng = np.random.default_rng(42)
    k = 513
    model = _large_matmul_integer_model(k, np.uint8, np.int8, "axis", "axis")
    session = _large_integer_session(model)
    for rows, columns in [(1, 6), (2, 3), (5, 9), (0, 9), (2, 3), (1, 6), (3, 0)]:
        feeds = _large_integer_feeds(rng, rows, k, columns, np.uint8, np.int8, "axis", "axis",
                                     live_weight=True)
        actual = session.run(None, feeds)[0]
        assert actual.shape == (rows, columns)
        np.testing.assert_array_equal(actual, _large_integer_reference(feeds))


def test_matmul_integer_large_live_geometry_trace(tmp_path):
    trace = tmp_path / "large_mmi_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmul_integer_large_live_geometry",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
             "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0"},
    )
    paths = [event["args"] for event in json.loads(trace.read_text())
             if event.get("cat") == "ep.path"
             and "integer_projection" in event.get("args", {}).get("node_names", "")]
    assert len(paths) == 7, paths
    assert [path["path"] for path in paths] == [
        "general", "general", "general", "eager", "general", "general", "eager",
    ], paths
    assert [path["cache"] for path in paths] == [
        "MISS", "RETRACE", "RETRACE", "n/a", "HIT", "HIT", "n/a",
    ], paths


def _matmul_integer_decode_model(k, zeros, a_dtype, b_dtype):
    rng = np.random.default_rng(k)
    embedding = rng.normal(0, 0.1, (5, 64)).astype(np.float32)
    names = ["A", "B"]
    a_type = helper.np_dtype_to_tensor_dtype(np.dtype(a_dtype))
    b_type = helper.np_dtype_to_tensor_dtype(np.dtype(b_dtype))
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 1]),
        helper.make_tensor_value_info("pk", TensorProto.FLOAT, [1, 1, 16, 64]),
        helper.make_tensor_value_info("pv", TensorProto.FLOAT, [1, 1, 16, 64]),
        helper.make_tensor_value_info("lengths", TensorProto.INT32, [1]),
        helper.make_tensor_value_info("total", TensorProto.INT32, [1]),
        helper.make_tensor_value_info("A", a_type, [2 if zeros == "fixed-row" else "rows", k]),
        helper.make_tensor_value_info("B", b_type, [k, 7 if zeros == "fixed-col" else "columns"]),
    ]
    if zeros != "none":
        shape_a = {
            "scalar": [], "singleton": [1], "axis": ["rows"],
            "fixed-row": [2], "fixed-col": [],
        }.get(zeros)
        shape_b = {
            "scalar": [], "singleton": [1], "axis": ["columns"],
            "fixed-row": [], "fixed-col": [7],
        }.get(zeros)
        inputs.extend([
            helper.make_tensor_value_info("AZ", a_type, shape_a),
            helper.make_tensor_value_info("BZ", b_type, shape_b),
        ])
        names.extend(["AZ", "BZ"])
    nodes = [
        helper.make_node("Gather", ["embedding", "input_ids"], ["q"], axis=0),
        helper.make_node(
            "GroupQueryAttention", ["q", "q", "q", "pk", "pv", "lengths", "total"],
            ["attention", "present_k", "present_v"], domain="com.microsoft",
            num_heads=1, kv_num_heads=1, do_rotary=0,
        ),
        helper.make_node("MatMulInteger", names, ["integer"], name="integer_aux"),
        helper.make_node("Identity", ["integer"], ["result"]),
    ]
    outputs = [
        helper.make_tensor_value_info("attention", TensorProto.FLOAT, [1, 1, 64]),
        helper.make_tensor_value_info("present_k", TensorProto.FLOAT, [1, 1, 16, 64]),
        helper.make_tensor_value_info("present_v", TensorProto.FLOAT, [1, 1, 16, 64]),
        helper.make_tensor_value_info("result", TensorProto.INT32, ["rows", "columns"]),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "integer_decode", inputs, outputs,
                          [numpy_helper.from_array(embedding, "embedding")]),
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    ).SerializeToString()
    return model, embedding


@pytest.mark.parametrize(
    "k,zeros,a_dtype,b_dtype",
    [
        (512, "none", np.uint8, np.uint8),
        (512, "scalar", np.uint8, np.uint8),
        (512, "singleton", np.uint8, np.uint8),
        (1024, "scalar", np.uint8, np.uint8),
        (512, "scalar", np.uint8, np.int8),
        (512, "scalar", np.int8, np.uint8),
        (512, "scalar", np.int8, np.int8),
        (32768, "scalar", np.uint8, np.uint8),
        (257, "scalar", np.uint8, np.uint8),
        (513, "scalar", np.uint8, np.uint8),
        (33025, "scalar", np.uint8, np.uint8),
        (512, "fixed-col", np.uint8, np.uint8),
        (513, "fixed-col", np.uint8, np.uint8),
        (513, "fixed-col", np.uint8, np.int8),
        (512, "fixed-row", np.uint8, np.uint8),
        (512, "fixed-row", np.int8, np.uint8),
        (512, "unknown", np.uint8, np.uint8),
        (16, "axis", np.uint8, np.uint8),
        (16, "unknown", np.uint8, np.uint8),
    ],
    ids=["u8u8-none-512", "u8u8-scalar-512", "u8u8-singleton-512",
         "u8u8-scalar-1024", "u8i8-scalar-512", "i8u8-scalar-512",
         "i8i8-scalar-512", "u8u8-scalar-32768", "u8u8-scalar-257",
         "u8u8-scalar-513", "u8u8-scalar-33025", "u8u8-fixed-col-512",
         "u8u8-fixed-col-513", "u8i8-fixed-col-513", "u8u8-fixed-row-512",
         "i8u8-fixed-row-512", "u8u8-unknown-512", "u8u8-axis-16", "u8u8-unknown-16"],
)
def test_matmul_integer_decode_live_geometry(k, zeros, a_dtype, b_dtype):
    rng = np.random.default_rng(k)
    model, embedding = _matmul_integer_decode_model(k, zeros, a_dtype, b_dtype)
    session = _large_integer_session(model)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    cpu = (ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
           if a_dtype == b_dtype == np.uint8 and zeros in ("none", "scalar", "singleton")
           else None)
    feeds = {
        "input_ids": np.array([[2]], np.int64),
        "pk": np.zeros((1, 1, 16, 64), np.float32),
        "pv": np.zeros((1, 1, 16, 64), np.float32),
    }
    geometry = [(1, 6), (2, 3), (3, 7), (0, 9), (1, 1), (1, 6), (2, 1)]
    if zeros == "fixed-col":
        geometry = [(1, 7), (2, 7), (4, 7), (0, 7), (1, 7), (2, 7), (3, 7)]
    elif zeros == "fixed-row":
        geometry = [(2, 1), (2, 3), (2, 7), (2, 0), (2, 1), (2, 3), (2, 5)]
    for step, (rows, columns) in enumerate(geometry):
        if zeros == "unknown":
            a_mode = b_mode = "scalar" if step == 0 else "axis"
        elif zeros == "fixed-row":
            a_mode, b_mode = "axis", "scalar"
        elif zeros == "fixed-col":
            a_mode, b_mode = "scalar", "axis"
        else:
            a_mode = b_mode = zeros
        feeds.update(_large_integer_feeds(rng, rows, k, columns, a_dtype, b_dtype,
                                          a_mode, b_mode, live_weight=True))
        feeds.update(lengths=np.array([step], np.int32), total=np.array([step + 1], np.int32))
        if step in (0, 1):
            feeds["A"].fill(np.iinfo(a_dtype).max)
            feeds["B"].fill(np.iinfo(b_dtype).max if step == 0 else np.iinfo(b_dtype).min)
            if zeros != "none":
                feeds["AZ"].fill(np.iinfo(a_dtype).min)
                feeds["BZ"].fill(np.iinfo(b_dtype).min if step == 0 else np.iinfo(b_dtype).max)
        actual = session.run(None, feeds)
        assert actual[-1].dtype == np.int32 and actual[-1].shape == (rows, columns)
        np.testing.assert_array_equal(actual[-1], _large_integer_reference(feeds))
        if rows and cpu is not None:
            for result, reference in zip(actual, cpu.run(None, feeds)):
                np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-5)
        else:
            q = embedding[2].reshape(1, 1, 64)
            score = np.square(q).sum(axis=-1, keepdims=True) / 8
            expected = q / (1 + step * np.exp(-score))
            np.testing.assert_allclose(actual[0], expected, rtol=1e-5, atol=1e-5)
            cache = np.zeros((1, 1, 16, 64), np.float32)
            cache[:, :, step:step + 1] = q.reshape(1, 1, 1, 64)
            for present in actual[1:3]:
                np.testing.assert_array_equal(present, cache)


@pytest.mark.parametrize("case", ["u8u8-scalar-257", "u8u8-scalar-513",
                                 "u8u8-scalar-33025", "u8u8-scalar-512",
                                 "u8u8-scalar-1024",
                                 "u8u8-fixed-col-512", "u8u8-fixed-col-513",
                                 "u8i8-fixed-col-513", "u8u8-fixed-row-512",
                                 "i8u8-fixed-row-512"])
def test_matmul_integer_decode_live_geometry_trace(tmp_path, case):
    trace = tmp_path / "large_mmi_decode_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmul_integer_decode_live_geometry[{case}]",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
             "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0"},
    )
    paths = [event["args"] for event in json.loads(trace.read_text())
             if event.get("cat") == "ep.path"
             and "integer_aux" in event.get("args", {}).get("node_names", "")]
    assert len(paths) == 7, paths
    assert [path["path"] for path in paths] == ["decode"] * 3 + ["eager"] + ["decode"] * 3, paths
    assert [path["cache"] for path in paths] == ["MISS", "HIT", "HIT", "n/a", "HIT", "HIT", "HIT"], paths


@pytest.mark.parametrize("case", ["u8u8-unknown-16", "u8u8-unknown-512", "u8u8-axis-16"])
def test_matmul_integer_decode_dynamic_zero_shape_trace(tmp_path, case):
    trace = tmp_path / "large_mmi_unknown_zero_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmul_integer_decode_live_geometry[{case}]",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
             "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0"},
    )
    paths = [event["args"] for event in json.loads(trace.read_text())
             if event.get("cat") == "ep.path"
             and "integer_aux" in event.get("args", {}).get("node_names", "")]
    assert len(paths) == 7, paths
    assert all(path["path"] == "general" for path in paths if path["path"] != "eager"), paths
    assert any(path["cache"] == "RETRACE" for path in paths), paths


@pytest.mark.parametrize("k", [16, 513])
def test_matmul_integer_decode_rejects_bad_live_zero_points(k):
    model, _ = _matmul_integer_decode_model(k, "axis", np.uint8, np.uint8)
    session = _large_integer_session(model)
    rng = np.random.default_rng(k)
    feeds = {
        "input_ids": np.array([[2]], np.int64),
        "pk": np.zeros((1, 1, 16, 64), np.float32),
        "pv": np.zeros((1, 1, 16, 64), np.float32),
        "lengths": np.array([0], np.int32),
        "total": np.array([1], np.int32),
    }
    feeds.update(_large_integer_feeds(rng, 1, k, 1, np.uint8, np.uint8, "axis", "axis",
                                      live_weight=True))
    for _ in range(2):
        np.testing.assert_array_equal(session.run(None, feeds)[-1], _large_integer_reference(feeds))
    for name, index in [("AZ", 2), ("BZ", 3)]:
        valid = feeds[name]
        feeds[name] = np.array([0, 1], np.uint8)
        with pytest.raises(Exception, match=rf"zero point input {index}.*scalar or length 1"):
            session.run(None, feeds)
        feeds[name] = valid
        np.testing.assert_array_equal(session.run(None, feeds)[-1], _large_integer_reference(feeds))


@pytest.mark.parametrize("k", [16, 513])
def test_matmul_integer_bad_zero_point_replay_trace(tmp_path, k):
    trace = tmp_path / "invalid_mmi_decode_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmul_integer_decode_rejects_bad_live_zero_points[{k}]",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
             "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0"},
    )
    paths = [event["args"] for event in json.loads(trace.read_text())
             if event.get("cat") == "ep.path"
             and "integer_aux" in event.get("args", {}).get("node_names", "")]
    assert [path["path"] for path in paths] == ["general"] * 4, paths
    assert [path["cache"] for path in paths] == ["MISS", "HIT", "HIT", "HIT"], paths


@pytest.mark.parametrize("first_large", [False, True])
def test_matmul_integer_decode_workspace_is_bounded(first_large):
    k = 257
    model, _ = _matmul_integer_decode_model(k, "none", np.uint8, np.uint8)
    session = _large_integer_session(model)
    feeds = {
        "input_ids": np.array([[2]], np.int64),
        "pk": np.zeros((1, 1, 16, 64), np.float32),
        "pv": np.zeros((1, 1, 16, 64), np.float32),
        "lengths": np.array([0], np.int32),
        "total": np.array([1], np.int32),
    }
    small, large = (1, 3), (2048, 4097)
    shapes = [large, small, small] if first_large else [small, small, large, small]
    for rows, columns in shapes:
        feeds["A"] = np.ones((rows, k), np.uint8)
        feeds["B"] = np.ones((k, columns), np.uint8)
        result = session.run(None, feeds)[-1]
        assert result.shape == (rows, columns)
        np.testing.assert_array_equal(result, np.full((rows, columns), k, np.int32))


@pytest.mark.parametrize("first_large", [False, True])
def test_matmul_integer_decode_workspace_guard_trace(tmp_path, first_large):
    trace = tmp_path / "bounded_mmi_decode_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmul_integer_decode_workspace_is_bounded[{first_large}]",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=180, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
             "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0"},
    )
    paths = [event["args"] for event in json.loads(trace.read_text())
             if event.get("cat") == "ep.path"
             and "integer_aux" in event.get("args", {}).get("node_names", "")]
    expected = ["eager", "decode", "decode"] if first_large else [
        "decode", "decode", "eager", "decode",
    ]
    assert [path["path"] for path in paths] == expected, paths
    assert paths[-1]["cache"] == "HIT", paths


@pytest.mark.parametrize("constant_weight", [False, True])
def test_matmul_integer_decode_chained_projections(constant_weight):
    k = 512
    data, _ = _matmul_integer_decode_model(k, "none", np.uint8, np.uint8)
    model = onnx.load_from_string(data)
    a = next(value for value in model.graph.input if value.name == "A")
    a.name = "values"
    a.type.tensor_type.elem_type = TensorProto.FLOAT
    del model.graph.node[-2:]
    del model.graph.output[-1]
    if constant_weight:
        b = next(value for value in model.graph.input if value.name == "B")
        model.graph.input.remove(b)
    model.graph.initializer.append(numpy_helper.from_array(np.array(0.001, np.float32), "gain"))
    source = "values"
    for index in range(3):
        weight = f"B_{index}" if constant_weight else "B"
        if constant_weight:
            model.graph.initializer.append(numpy_helper.from_array(
                np.full((k, k), index + 1, np.uint8), weight,
            ))
        model.graph.node.extend([
            helper.make_node(
                "DynamicQuantizeLinear", [source],
                [f"quantized_{index}", f"scale_{index}", f"zero_{index}"],
            ),
            helper.make_node(
                "MatMulInteger", [f"quantized_{index}", weight, f"zero_{index}"],
                [f"integer_{index}"], name=f"integer_chained_{index}",
            ),
            helper.make_node("Cast", [f"integer_{index}"], [f"float_{index}"],
                             to=TensorProto.FLOAT),
            helper.make_node("Mul", [f"float_{index}", f"scale_{index}"], [f"scaled_{index}"]),
            helper.make_node("Mul", [f"scaled_{index}", "gain"], [f"delta_{index}"]),
            helper.make_node("Add", [source, f"delta_{index}"], [f"result_{index}"]),
        ])
        model.graph.output.append(helper.make_tensor_value_info(
            f"result_{index}", TensorProto.FLOAT, ["rows", k],
        ))
        source = f"result_{index}"
    data = model.SerializeToString()
    session = _large_integer_session(data)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    cpu = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    feeds = {
        "input_ids": np.array([[2]], np.int64),
        "pk": np.zeros((1, 1, 16, 64), np.float32),
        "pv": np.zeros((1, 1, 16, 64), np.float32),
        "lengths": np.array([0], np.int32),
        "total": np.array([1], np.int32),
    }
    for rows in [1, 2, 1]:
        feeds["values"] = rng.normal(size=(rows, k)).astype(np.float32)
        if not constant_weight:
            feeds["B"] = rng.integers(0, 256, (k, k), dtype=np.uint8)
        actual = session.run(None, feeds)
        expected = cpu.run(None, feeds)
        for result, reference in zip(actual, expected):
            np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("constant_weight", [False, True])
def test_matmul_integer_decode_chained_projections_trace(tmp_path, constant_weight):
    trace = tmp_path / "chained_integer_decode_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmul_integer_decode_chained_projections[{constant_weight}]",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
             "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0"},
    )
    paths = [event["args"] for event in json.loads(trace.read_text())
             if event.get("cat") == "ep.path"
             and "integer_chained_0" in event.get("args", {}).get("node_names", "")]
    assert [path["path"] for path in paths] == ["decode"] * 3, paths
    assert [path["cache"] for path in paths] == ["MISS", "HIT", "HIT"], paths


def test_matmul_integer_decode_quantized_qkv():
    k = 512
    data, _ = _matmul_integer_decode_model(k, "none", np.uint8, np.uint8)
    model = onnx.load_from_string(data)
    a = next(value for value in model.graph.input if value.name == "A")
    model.graph.input.remove(a)
    b = next(value for value in model.graph.input if value.name == "B")
    model.graph.input.remove(b)
    attention = model.graph.node[1]
    del model.graph.node[:]
    del model.graph.output[-1]
    del model.graph.initializer[:]
    rng = np.random.default_rng(59)
    model.graph.initializer.extend([
        numpy_helper.from_array(rng.normal(size=(5, k)).astype(np.float32), "embedding"),
        numpy_helper.from_array(np.array(0.001, np.float32), "gain"),
        numpy_helper.from_array(np.array([-1, k], np.int64), "flat_shape"),
        numpy_helper.from_array(np.array([1, 1, 64], np.int64), "qkv_shape"),
    ])
    model.graph.node.extend([
        helper.make_node("Gather", ["embedding", "input_ids"], ["tokens"], axis=0),
        helper.make_node("Reshape", ["tokens", "flat_shape"], ["values"]),
    ])
    for index in range(3):
        weight = f"B_{index}"
        model.graph.initializer.append(numpy_helper.from_array(
            rng.integers(0, 256, (k, 64), dtype=np.uint8), weight,
        ))
        model.graph.node.extend([
            helper.make_node(
                "DynamicQuantizeLinear", ["values"],
                [f"quantized_{index}", f"scale_{index}", f"zero_{index}"],
            ),
            helper.make_node(
                "MatMulInteger", [f"quantized_{index}", weight, f"zero_{index}"],
                [f"integer_{index}"], name=f"integer_qkv_{index}",
            ),
            helper.make_node("Cast", [f"integer_{index}"], [f"float_{index}"],
                             to=TensorProto.FLOAT),
            helper.make_node("Mul", [f"scale_{index}", "gain"], [f"combined_{index}"]),
            helper.make_node("Mul", [f"float_{index}", f"combined_{index}"], [f"matrix_{index}"]),
            helper.make_node("Reshape", [f"matrix_{index}", "qkv_shape"], [f"qkv_{index}"]),
        ])
        attention.input[index] = f"qkv_{index}"
    model.graph.node.append(attention)
    data = model.SerializeToString()
    session = _large_integer_session(data)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    cpu = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    feeds = {
        "input_ids": np.array([[2]], np.int64),
        "pk": np.zeros((1, 1, 16, 64), np.float32),
        "pv": np.zeros((1, 1, 16, 64), np.float32),
        "lengths": np.array([0], np.int32),
        "total": np.array([1], np.int32),
    }
    for step in range(3):
        feeds["input_ids"] = np.array([[step + 1]], np.int64)
        feeds["lengths"] = np.array([step], np.int32)
        feeds["total"] = np.array([step + 1], np.int32)
        for result, reference in zip(session.run(None, feeds), cpu.run(None, feeds)):
            np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-5)


def test_matmul_integer_decode_quantized_qkv_trace(tmp_path):
    trace = tmp_path / "quantized_qkv_decode_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmul_integer_decode_quantized_qkv",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
             "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0"},
    )
    paths = [event["args"] for event in json.loads(trace.read_text())
             if event.get("cat") == "ep.path"
             and "integer_qkv_0" in event.get("args", {}).get("node_names", "")]
    assert [path["path"] for path in paths] == ["decode"] * 3, paths
    assert [path["cache"] for path in paths] == ["MISS", "HIT", "HIT"], paths


@pytest.mark.parametrize("k", [16, 513])
def test_matmul_integer_rejects_bad_intermediate_zero_point(k):
    model = onnx.load_from_string(_large_matmul_integer_model(
        k, np.uint8, np.uint8, "axis", "none",
    ))
    model.graph.node[0].input[2] = "AZ_internal"
    model.graph.node.insert(0, helper.make_node("Identity", ["AZ"], ["AZ_internal"]))
    model.graph.value_info.append(
        helper.make_tensor_value_info("AZ_internal", TensorProto.UINT8, ["rows"]),
    )
    session = _large_integer_session(model.SerializeToString())
    rng = np.random.default_rng(k)
    feeds = _large_integer_feeds(rng, 1, k, 3, np.uint8, np.uint8, "axis", "none",
                                 live_weight=True)
    np.testing.assert_array_equal(session.run(None, feeds)[0], _large_integer_reference(feeds))
    valid = feeds["AZ"]
    feeds["AZ"] = np.array([0, 1], np.uint8)
    with pytest.raises(Exception, match=r"zero point input 2.*scalar or length 1"):
        session.run(None, feeds)
    feeds["AZ"] = valid
    np.testing.assert_array_equal(session.run(None, feeds)[0], _large_integer_reference(feeds))


@pytest.mark.parametrize("k", [16, 513])
def test_matmul_integer_intermediate_zero_point_uses_eager(tmp_path, k):
    trace = tmp_path / "intermediate_mmi_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmul_integer_rejects_bad_intermediate_zero_point[{k}]",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
             "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0"},
    )
    paths = [event["args"] for event in json.loads(trace.read_text())
             if event.get("cat") == "ep.path"
             and "integer_projection" in event.get("args", {}).get("node_names", "")]
    assert len(paths) == 2, paths
    assert all(path["path"] == "eager" for path in paths), paths


@pytest.mark.parametrize("rows", [1, 7])
def test_matmul_integer_large_strided_inputs(rows):
    rng = np.random.default_rng(rows + 11)
    k, columns = 515, 13
    graph = helper.make_graph(
        [
            helper.make_node("Transpose", ["AT"], ["A"], perm=[1, 0]),
            helper.make_node("Transpose", ["BT"], ["B"], perm=[1, 0]),
            helper.make_node("MatMulInteger", ["A", "B", "AZ", "BZ"], ["Y"]),
        ],
        "strided_integer",
        [
            helper.make_tensor_value_info("AT", TensorProto.UINT8, [k, rows]),
            helper.make_tensor_value_info("BT", TensorProto.INT8, [columns, k]),
            helper.make_tensor_value_info("AZ", TensorProto.UINT8, [rows]),
            helper.make_tensor_value_info("BZ", TensorProto.INT8, [columns]),
        ],
        [helper.make_tensor_value_info("Y", TensorProto.INT32, [rows, columns])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    ).SerializeToString()
    session = _large_integer_session(model)
    feeds = {
        "AT": _random_int8(rng, (k, rows), np.uint8),
        "BT": _random_int8(rng, (columns, k), np.int8),
        "AZ": _random_int8(rng, (rows,), np.uint8),
        "BZ": _random_int8(rng, (columns,), np.int8),
    }
    ref = {"A": feeds["AT"].T, "B": feeds["BT"].T, "AZ": feeds["AZ"], "BZ": feeds["BZ"]}
    np.testing.assert_array_equal(session.run(None, feeds)[0], _large_integer_reference(ref))


def test_matmul_integer_large_bad_live_zero_point():
    rng = np.random.default_rng(128)
    k = 513
    session = _large_integer_session(
        _large_matmul_integer_model(k, np.uint8, np.int8, "axis", "none")
    )
    feeds = _large_integer_feeds(rng, 3, k, 5, np.uint8, np.int8, "axis", "none",
                                 live_weight=True)
    np.testing.assert_array_equal(session.run(None, feeds)[0], _large_integer_reference(feeds))
    valid_zero_point = feeds["AZ"]
    feeds["AZ"] = np.array([0, 1], np.uint8)
    with pytest.raises(Exception, match=r"zero point input 2.*scalar or length 3"):
        session.run(None, feeds)
    feeds["AZ"] = valid_zero_point
    np.testing.assert_array_equal(session.run(None, feeds)[0], _large_integer_reference(feeds))


@pytest.mark.parametrize("rows", [2, 8, 16])
def test_matmul_integer_large_overridable_weight(rows):
    rng = np.random.default_rng(318)
    k, columns = 513, 9
    default = _random_int8(rng, (k, columns), np.int8)
    model = _large_matmul_integer_model(
        k, np.uint8, np.int8, "scalar", "scalar", weight=default, overridable=True,
    )
    session = _large_integer_session(model)
    feeds = _large_integer_feeds(rng, rows, k, columns, np.uint8, np.int8, "scalar", "scalar",
                                 live_weight=False)
    np.testing.assert_array_equal(session.run(None, feeds)[0], _large_integer_reference(feeds, default))
    for _ in range(3):
        feeds["B"] = _random_int8(rng, (k, columns), np.int8)
        np.testing.assert_array_equal(session.run(None, feeds)[0], _large_integer_reference(feeds))


def test_matmul_integer_large_declines_accumulation_overflow():
    rng = np.random.default_rng(17)
    k, rows, columns = 33026, 1, 2
    model = _large_matmul_integer_model(k, np.uint8, np.uint8, "none", "none")
    feeds = _large_integer_feeds(rng, rows, k, columns, np.uint8, np.uint8, "none", "none",
                                 live_weight=True)
    m.assert_op_declined(model, feeds, "MatMulInteger")
    np.testing.assert_array_equal(m.run_mlx(model, feeds)[0], _large_integer_reference(feeds))


def test_matmul_integer_large_declines_unknown_k():
    k = 513
    model = onnx.load_from_string(_large_matmul_integer_model(
        k, np.uint8, np.uint8, "none", "none",
    ))
    for info, axis in [(model.graph.input[0], 1), (model.graph.input[1], 0)]:
        info.type.tensor_type.shape.dim[axis].dim_param = "inner"
    model = model.SerializeToString()
    rng = np.random.default_rng(92)
    feeds = _large_integer_feeds(rng, 2, k, 3, np.uint8, np.uint8, "none", "none",
                                 live_weight=True)
    m.assert_op_declined(model, feeds, "MatMulInteger")
    np.testing.assert_array_equal(m.run_mlx(model, feeds)[0], _large_integer_reference(feeds))


def test_matmul_integer_large_declines_rank3():
    k = 513
    graph = helper.make_graph(
        [helper.make_node("MatMulInteger", ["A", "B"], ["Y"])], "rank3_integer",
        [helper.make_tensor_value_info("A", TensorProto.UINT8, [2, 3, k]),
         helper.make_tensor_value_info("B", TensorProto.UINT8, [k, 5])],
        [helper.make_tensor_value_info("Y", TensorProto.INT32, [2, 3, 5])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    ).SerializeToString()
    rng = np.random.default_rng(77)
    feeds = {"A": _random_int8(rng, (2, 3, k), np.uint8),
             "B": _random_int8(rng, (k, 5), np.uint8)}
    m.assert_op_declined(model, feeds, "MatMulInteger")
    np.testing.assert_array_equal(m.run_mlx(model, feeds)[0], _large_integer_reference(feeds))


# --- Dropout (inference) ------------------------------------------------------------------------
def test_dropout_identity() -> None:
    shape = [2, 5]
    x = _rng("drop1").standard_normal(shape).astype(np.float32)
    model = build("Dropout", [m.tensor("x", DT.FLOAT, shape)], [m.tensor("y", DT.FLOAT, shape)])
    check(model, {"x": x})


def test_dropout_with_ratio_and_mask() -> None:
    """Inference Dropout with a ratio input (ignored) and the optional all-true bool mask output."""
    shape = [3, 4]
    x = _rng("drop2").standard_normal(shape).astype(np.float32)
    ratio = initz("ratio", np.array(0.4, np.float32))
    model = build(
        "Dropout",
        [m.tensor("x", DT.FLOAT, shape), ratio],
        [m.tensor("y", DT.FLOAT, shape), m.tensor("mask", DT.BOOL, shape)],
        inits=(ratio,),
    )
    check(model, {"x": x})
