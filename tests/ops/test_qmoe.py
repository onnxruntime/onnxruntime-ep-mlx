"""QMoE (com.microsoft.QMoE) coverage for the MLX EP.

The EP implements the ``quant_type='int'`` subset: symmetric int4/int8 column- or block-wise expert
weights, top-k softmax routing, and SwiGLU (interleaved, ``swiglu_fusion=1``) / silu / gelu / relu /
identity activation. Each case is proven to actually run on the MLX EP (ORT per-node profiling — a
CPU fallback would make the correctness check vacuous) and then compared, tolerance-gated, against
ORT's CPU EP. If this ORT build lacks a QMoE CPU kernel, the case is skipped rather than failing.
"""

from __future__ import annotations

import json
import os
import platform
import re

import ml_dtypes
import numpy as np
import onnx_ir as ir
import onnxruntime as ort
import pytest
from onnx_ir import DataType as DT

import _models as m


def _pack_int4_last(vals: np.ndarray) -> np.ndarray:
    """Pack the last axis of int4 values into uint8 (two nibbles per byte, low then high)."""
    lo = vals[..., 0::2]
    hi = vals[..., 1::2]
    return (lo | (hi << 4)).astype(np.uint8)


def _absent() -> ir.Value:
    """An omitted optional node input (empty name — dropped from graph inputs by make_model)."""
    return ir.Value(name="")


def _qmoe_model(
    *,
    E: int,
    H: int,
    I: int,
    K: int,
    bits: int,
    act: str,
    fusion: int,
    block: int = 0,
    fc1b: bool = False,
    fc2b: bool = False,
    T: int = 3,
):
    rng = np.random.default_rng(hash((E, H, I, K, bits, act, fusion, block, fc1b, fc2b, T)) & 0xFFFFFFFF)
    pack = 8 // bits
    F = 2 if fusion > 0 else 1
    FI = F * I

    def qweight(rows_last_packed_shape, k_dim):
        vals = rng.integers(0, 2**bits, size=(*rows_last_packed_shape, k_dim), dtype=np.uint8)
        return _pack_int4_last(vals) if bits == 4 else vals.astype(np.uint8)

    fc1_w = qweight((E, FI), H)  # [E, FI, H/pack]
    fc2_w = qweight((E, H), I)  # [E, H, I/pack]
    if block > 0:
        fc1_s = (rng.random((E, FI, H // block)).astype(np.float32) * 0.2 + 0.02)
        fc2_s = (rng.random((E, H, I // block)).astype(np.float32) * 0.2 + 0.02)
    else:
        fc1_s = (rng.random((E, FI)).astype(np.float32) * 0.2 + 0.02)
        fc2_s = (rng.random((E, H)).astype(np.float32) * 0.2 + 0.02)

    pk_h = (H + pack - 1) // pack
    pk_i = (I + pack - 1) // pack
    inputs = [
        m.tensor("input", DT.FLOAT, [T, H]),
        m.tensor("router", DT.FLOAT, [T, E]),
        m.tensor("fc1w", DT.UINT8, [E, FI, pk_h]),
        m.tensor("fc1s", DT.FLOAT, list(fc1_s.shape)),
    ]
    feeds = {
        "fc1w": fc1_w,
        "fc1s": fc1_s,
        "fc2w": fc2_w,
        "fc2s": fc2_s,
    }
    inputs.append(m.tensor("fc1b", DT.FLOAT, [E, FI]) if fc1b else _absent())
    if fc1b:
        feeds["fc1b"] = (rng.random((E, FI)).astype(np.float32) - 0.5)
    inputs.append(m.tensor("fc2w", DT.UINT8, [E, H, pk_i]))
    inputs.append(m.tensor("fc2s", DT.FLOAT, list(fc2_s.shape)))
    if fc2b:
        inputs.append(m.tensor("fc2b", DT.FLOAT, [E, H]))
        feeds["fc2b"] = (rng.random((E, H)).astype(np.float32) - 0.5)

    attrs: dict[str, object] = {
        "k": K,
        "activation_type": act,
        "expert_weight_bits": bits,
        "normalize_routing_weights": 0,
    }
    if fusion > 0:
        attrs["swiglu_fusion"] = fusion
    if act == "swiglu":
        attrs["swiglu_limit"] = 7.0
        attrs["activation_alpha"] = 1.702
        attrs["activation_beta"] = 1.0
    if block > 0:
        attrs["block_size"] = block

    outputs = [m.tensor("output", DT.FLOAT, [T, H])]
    model = m.make_model("QMoE", inputs, outputs, domain="com.microsoft", attributes=attrs, opset=17)

    feeds["input"] = (rng.random((T, H)).astype(np.float32) * 2 - 1)
    feeds["router"] = (rng.random((T, E)).astype(np.float32) * 4 - 2)
    return model, feeds


def _cpu_supports(model: bytes, feeds: dict[str, np.ndarray]) -> bool:
    try:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"]).run(None, feeds)
        return True
    except Exception:
        return False


def _assert_mlx_claims(model: bytes, feeds: dict[str, np.ndarray]) -> None:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.enable_profiling = True
    opts.profile_file_prefix = "mlx_qmoe_probe"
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
        f"MLX EP did not claim QMoE (ran on {providers or 'no EP'})"
    )


def _check(model: bytes, feeds: dict[str, np.ndarray], *, rtol=2e-3, atol=2e-3) -> None:
    if not _cpu_supports(model, feeds):
        pytest.skip("ORT CPU lacks a QMoE kernel in this build")
    _assert_mlx_claims(model, feeds)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    expected = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"]).run(None, feeds)
    actual = m.run_mlx(model, feeds)
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


# --- SwiGLU (gpt-oss form): interleaved fusion, int4, top-k -------------------------------------
@pytest.mark.parametrize("K", [1, 2])
@pytest.mark.parametrize("bias", [False, True], ids=["nobias", "bias"])
def test_qmoe_swiglu_int4(K: int, bias: bool) -> None:
    model, feeds = _qmoe_model(
        E=4, H=8, I=16, K=K, bits=4, act="swiglu", fusion=1, fc1b=bias, fc2b=bias
    )
    _check(model, feeds)


# --- plain activations (silu/gelu/relu/identity), int4 ------------------------------------------
@pytest.mark.parametrize("act", ["silu", "gelu", "relu", "identity"])
def test_qmoe_activation_int4(act: str) -> None:
    model, feeds = _qmoe_model(E=4, H=8, I=8, K=2, bits=4, act=act, fusion=0)
    _check(model, feeds)


# --- 8-bit weights (fp accumulation → looser tolerance) ----------------------------------------
@pytest.mark.parametrize("act,fusion", [("swiglu", 1), ("silu", 0)])
def test_qmoe_int8(act: str, fusion: int) -> None:
    model, feeds = _qmoe_model(E=4, H=8, I=8, K=2, bits=8, act=act, fusion=fusion, fc2b=True)
    _check(model, feeds, rtol=5e-3, atol=5e-3)


# --- block-wise scales (int4, block_size along K) ----------------------------------------------
@pytest.mark.parametrize("block", [16, 32])
def test_qmoe_blockwise_int4(block: int) -> None:
    model, feeds = _qmoe_model(
        E=2, H=block * 2, I=block * 2, K=1, bits=4, act="swiglu", fusion=1, block=block
    )
    _check(model, feeds)


def test_qmoe_gathers_multiple_experts_with_signed_scales_and_bias():
    model, feeds = _qmoe_model(
        E=4, H=64, I=32, K=2, bits=4, act="swiglu", fusion=1, block=32, fc1b=True, fc2b=True
    )
    feeds["router"][:] = [[0, 0, 0, 0], [1, 2, 0, 1], [4, -1, 2, -3]]
    feeds["fc1s"][1::2] *= -1
    feeds["fc2s"][:, ::2] *= -1

    def unpack(packed, scales):
        codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(*packed.shape[:-1], -1)
        return (codes.astype(np.float64) - 8) * scales.repeat(32, axis=-1)

    w1 = unpack(feeds["fc1w"], feeds["fc1s"])
    w2 = unpack(feeds["fc2w"], feeds["fc2s"])
    expected = []
    for row, router in zip(feeds["input"], feeds["router"], strict=True):
        experts = np.argsort(router, kind="stable")[-2:][::-1]
        probs = np.exp(router[experts] - np.max(router))
        probs /= np.sum(probs)
        h = w1[experts] @ row + feeds["fc1b"][experts]
        gate, up = np.minimum(h[:, ::2], 7), np.clip(h[:, 1::2], -7, 7)
        y = gate / (1 + np.exp(-1.702 * gate)) * (up + 1)
        projected = (w2[experts] @ y[:, :, None]).squeeze(-1) + feeds["fc2b"][experts]
        expected.append(probs @ projected)
    _assert_mlx_claims(model, feeds)
    np.testing.assert_allclose(m.run_mlx(model, feeds)[0], expected, rtol=2e-5, atol=2e-5)


# --- top-k = num_experts (all experts active) --------------------------------------------------
def test_qmoe_topk_all_experts() -> None:
    model, feeds = _qmoe_model(E=4, H=8, I=8, K=4, bits=4, act="silu", fusion=0)
    _check(model, feeds)


def test_qmoe_fp16_large_scale_and_nan_router_safety() -> None:
    E, H, I, K, T, block = 4, 64, 32, 2, 2, 32
    fc1_w = np.full((E, 2 * I, H), 128, dtype=np.uint8)
    fc2_w = np.full((E, H, I), 128, dtype=np.uint8)
    # 8-bit midpoint is 128; 128 * 1000.0 = 128000 overflows FP16 (max 65504) if computed in FP16.
    fc1_s = np.full((E, 2 * I, H // block), 1000.0, dtype=np.float16)
    fc2_s = np.full((E, H, I // block), 1000.0, dtype=np.float16)
    inputs = [
        m.tensor("input", DT.FLOAT16, [T, H]),
        m.tensor("router", DT.FLOAT16, [T, E]),
        m.tensor("fc1w", DT.UINT8, list(fc1_w.shape)),
        m.tensor("fc1s", DT.FLOAT16, list(fc1_s.shape)),
        _absent(),
        m.tensor("fc2w", DT.UINT8, list(fc2_w.shape)),
        m.tensor("fc2s", DT.FLOAT16, list(fc2_s.shape)),
    ]
    outputs = [m.tensor("output", DT.FLOAT16, [T, H])]
    attrs = {
        "k": K,
        "activation_type": "swiglu",
        "expert_weight_bits": 8,
        "normalize_routing_weights": 0,
        "swiglu_fusion": 1,
        "swiglu_limit": 7.0,
        "activation_alpha": 1.702,
        "activation_beta": 1.0,
        "block_size": block,
    }
    model = m.make_model("QMoE", inputs, outputs, domain="com.microsoft", attributes=attrs, opset=17)
    feeds = {
        "input": np.ones((T, H), dtype=np.float16),
        "router": np.array([[1.0, 2.0, 0.5, -1.0], [np.nan, 0.0, 1.0, 2.0]], dtype=np.float16),
        "fc1w": fc1_w,
        "fc1s": fc1_s,
        "fc2w": fc2_w,
        "fc2s": fc2_s,
    }
    _assert_mlx_claims(model, feeds)
    out = m.run_mlx(model, feeds)[0]
    np.testing.assert_allclose(out[0], np.zeros(H, dtype=np.float16), atol=1e-3)
    assert np.all(np.isnan(out[1]))


def test_qmoe_fp32_large_scale_offset_overflow_safety() -> None:
    E, H, I, K, T, block = 2, 64, 32, 1, 2, 32
    fc1_w = np.full((E, 2 * I, H), 128, dtype=np.uint8)
    fc2_w = np.full((E, H, I), 128, dtype=np.uint8)
    # 8-bit midpoint is 128; 128 * 1e38 overflows FP32 (max ~3.4e38) if offset = -128 * scale is formed directly.
    fc1_s = np.full((E, 2 * I, H // block), 1e38, dtype=np.float32)
    fc2_s = np.full((E, H, I // block), 1e38, dtype=np.float32)
    inputs = [
        m.tensor("input", DT.FLOAT, [T, H]),
        m.tensor("router", DT.FLOAT, [T, E]),
        m.tensor("fc1w", DT.UINT8, list(fc1_w.shape)),
        m.tensor("fc1s", DT.FLOAT, list(fc1_s.shape)),
        _absent(),
        m.tensor("fc2w", DT.UINT8, list(fc2_w.shape)),
        m.tensor("fc2s", DT.FLOAT, list(fc2_s.shape)),
    ]
    outputs = [m.tensor("output", DT.FLOAT, [T, H])]
    attrs = {
        "k": K,
        "activation_type": "swiglu",
        "expert_weight_bits": 8,
        "normalize_routing_weights": 0,
        "swiglu_fusion": 1,
        "swiglu_limit": 7.0,
        "activation_alpha": 1.702,
        "activation_beta": 1.0,
        "block_size": block,
    }
    model = m.make_model("QMoE", inputs, outputs, domain="com.microsoft", attributes=attrs, opset=17)
    feeds = {
        "input": np.ones((T, H), dtype=np.float32),
        "router": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        "fc1w": fc1_w,
        "fc1s": fc1_s,
        "fc2w": fc2_w,
        "fc2s": fc2_s,
    }
    _assert_mlx_claims(model, feeds)
    out = m.run_mlx(model, feeds)[0]
    np.testing.assert_allclose(out, np.zeros((T, H), dtype=np.float32), atol=1e-5)


def test_qmoe_fp32_large_activation_offset_overflow_safety() -> None:
    E, H, I, K, T, block = 2, 64, 32, 1, 2, 32
    # 4-bit centered zero is 8 -> 0x88 per byte; constant small scales trigger the gather_qmm path.
    fc1_w = np.full((E, 2 * I, H // 2), 0x88, dtype=np.uint8)
    fc2_w = np.full((E, H, I // 2), 0x88, dtype=np.uint8)
    fc1_s = np.full((E, 2 * I, H // block), 4096.0, dtype=np.float32)
    fc2_s = np.full((E, H, I // block), 1.0, dtype=np.float32)
    inputs = [
        m.tensor("input", DT.FLOAT, [T, H]),
        m.tensor("router", DT.FLOAT, [T, E]),
        _absent(),
        _absent(),
        _absent(),
        _absent(),
        _absent(),
    ]
    inits = [
        ir.val("fc1w", const_value=ir.tensor(fc1_w)),
        ir.val("fc1s", const_value=ir.tensor(fc1_s)),
        ir.val("fc2w", const_value=ir.tensor(fc2_w)),
        ir.val("fc2s", const_value=ir.tensor(fc2_s)),
    ]
    inputs[2] = inits[0]
    inputs[3] = inits[1]
    inputs[5] = inits[2]
    inputs[6] = inits[3]
    outputs = [m.tensor("output", DT.FLOAT, [T, H])]
    attrs = {
        "k": K,
        "activation_type": "swiglu",
        "expert_weight_bits": 4,
        "normalize_routing_weights": 0,
        "swiglu_fusion": 1,
        "swiglu_limit": 7.0,
        "activation_alpha": 1.702,
        "activation_beta": 1.0,
        "block_size": block,
    }
    node = ir.node("QMoE", inputs, attributes=attrs, domain="com.microsoft", outputs=outputs)
    graph = ir.Graph(
        inputs=[inputs[0], inputs[1]],
        outputs=outputs,
        nodes=[node],
        initializers=inits,
        opset_imports={"": 17, "com.microsoft": 1},
    )
    model = ir.to_proto(ir.Model(graph, ir_version=10)).SerializeToString()
    feeds = {
        "input": np.full((T, H), 1e38, dtype=np.float32),
        "router": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    }
    _assert_mlx_claims(model, feeds)
    out = m.run_mlx(model, feeds)[0]
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, np.zeros((T, H), dtype=np.float32), atol=1e-5)


def _qmoe_initializer_model(
    *,
    E: int,
    H: int,
    I: int,
    K: int,
    T: int,
    bits: int,
    block: int,
    dtype: np.dtype,
    fc1_w: np.ndarray,
    fc1_s: np.ndarray,
    fc2_w: np.ndarray,
    fc2_s: np.ndarray,
    fc1_b: np.ndarray | None = None,
    fc2_b: np.ndarray | None = None,
    fusion: int = 1,
    act: str = "swiglu",
    normalize: int = 0,
):
    ort_dt = DT.FLOAT16 if dtype == np.float16 else DT.FLOAT
    inits = [
        ir.val("fc1w", const_value=ir.tensor(fc1_w)),
        ir.val("fc1s", const_value=ir.tensor(fc1_s)),
        ir.val("fc2w", const_value=ir.tensor(fc2_w)),
        ir.val("fc2s", const_value=ir.tensor(fc2_s)),
    ]
    inputs = [
        m.tensor("input", ort_dt, [T, H]),
        m.tensor("router", ort_dt, [T, E]),
        inits[0],
        inits[1],
        _absent(),
        inits[2],
        inits[3],
    ]
    if fc1_b is not None:
        b1 = ir.val("fc1b", const_value=ir.tensor(fc1_b))
        inits.append(b1)
        inputs[4] = b1
    if fc2_b is not None:
        b2 = ir.val("fc2b", const_value=ir.tensor(fc2_b))
        inits.append(b2)
        inputs.append(b2)
    outputs = [m.tensor("output", ort_dt, [T, H])]
    attrs = {
        "k": K,
        "activation_type": act,
        "expert_weight_bits": bits,
        "normalize_routing_weights": normalize,
        "swiglu_fusion": fusion,
        "swiglu_limit": 7.0,
        "activation_alpha": 1.702,
        "activation_beta": 1.0,
        "block_size": block,
    }
    node = ir.node("QMoE", inputs, attributes=attrs, domain="com.microsoft", outputs=outputs)
    graph = ir.Graph(
        inputs=[inputs[0], inputs[1]],
        outputs=outputs,
        nodes=[node],
        initializers=inits,
        opset_imports={"": 17, "com.microsoft": 1},
    )
    return ir.to_proto(ir.Model(graph, ir_version=10)).SerializeToString()


def _qmoe_reference_swiglu(
    x: np.ndarray,
    router: np.ndarray,
    fc1_w: np.ndarray,
    fc1_s: np.ndarray,
    fc2_w: np.ndarray,
    fc2_s: np.ndarray,
    *,
    K: int,
    bits: int,
    block: int,
    fc1_b: np.ndarray | None = None,
    fc2_b: np.ndarray | None = None,
    fusion: int = 1,
    alpha: float = 1.702,
    beta: float = 1.0,
    limit: float = 7.0,
) -> np.ndarray:
    def unpack(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
        if bits == 4:
            codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(*packed.shape[:-1], -1)
            mid = 8.0
        else:
            codes = packed
            mid = 128.0
        return (codes.astype(np.float64) - mid) * scales.astype(np.float64).repeat(block, axis=-1)

    w1 = unpack(fc1_w, fc1_s)
    w2 = unpack(fc2_w, fc2_s)
    x64 = x.astype(np.float64)
    r64 = router.astype(np.float64)
    out = []
    for row, logits in zip(x64, r64, strict=True):
        experts = np.argsort(logits, kind="stable")[-K:][::-1]
        probs = np.exp(logits[experts] - np.max(logits))
        probs /= np.sum(probs)
        h = w1[experts] @ row
        if fc1_b is not None:
            h = h + fc1_b[experts].astype(np.float64)
        if fusion:
            gate, up = np.minimum(h[:, ::2], limit), np.clip(h[:, 1::2], -limit, limit)
            y = gate / (1.0 + np.exp(-alpha * gate)) * (up + beta)
        else:
            y = h / (1.0 + np.exp(-h))
        proj = (w2[experts] @ y[:, :, None]).squeeze(-1)
        if fc2_b is not None:
            proj = proj + fc2_b[experts].astype(np.float64)
        out.append(probs @ proj)
    return np.stack(out, axis=0)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("bits,block", [(4, 32), (4, 64), (8, 32), (8, 128)])
def test_qmoe_initializer_backed_gather_qmm_nonzero(dtype, bits, block) -> None:
    rng = np.random.default_rng(701 + bits * 10 + block)
    E, H, I, K, T = 4, 128, 128, 2, 3
    pack = 2 if bits == 4 else 1
    fc1_w = rng.integers(0, 256, size=(E, 2 * I, H // pack), dtype=np.uint8)
    fc2_w = rng.integers(0, 256, size=(E, H, I // pack), dtype=np.uint8)
    scale_mag = 0.05 if bits == 4 else 0.003
    fc1_s = (rng.uniform(-scale_mag, scale_mag, size=(E, 2 * I, H // block))).astype(dtype)
    fc2_s = (rng.uniform(-scale_mag, scale_mag, size=(E, H, I // block))).astype(dtype)
    fc1_b = rng.normal(0.0, 0.1, size=(E, 2 * I)).astype(dtype)
    fc2_b = rng.normal(0.0, 0.1, size=(E, H)).astype(dtype)
    model = _qmoe_initializer_model(
        E=E,
        H=H,
        I=I,
        K=K,
        T=T,
        bits=bits,
        block=block,
        dtype=dtype,
        fc1_w=fc1_w,
        fc1_s=fc1_s,
        fc2_w=fc2_w,
        fc2_s=fc2_s,
        fc1_b=fc1_b,
        fc2_b=fc2_b,
    )
    feeds = {
        "input": rng.normal(0.0, 0.5, size=(T, H)).astype(dtype),
        "router": rng.normal(0.0, 1.0, size=(T, E)).astype(dtype),
    }
    expected = _qmoe_reference_swiglu(
        feeds["input"],
        feeds["router"],
        fc1_w,
        fc1_s,
        fc2_w,
        fc2_s,
        K=K,
        bits=bits,
        block=block,
        fc1_b=fc1_b,
        fc2_b=fc2_b,
    ).astype(dtype)
    _assert_mlx_claims(model, feeds)
    out = m.run_mlx(model, feeds)[0]
    tol = 2e-2 if dtype == np.float16 else 1e-4
    np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)


def test_qmoe_fp32_mixed_magnitude_activation_no_underflow() -> None:
    """Large activation (1e38) paired with centered-zero weight must not wash out small activation (1e-10)."""
    E, H, I, K, T, block = 2, 64, 32, 1, 2, 32
    # Expert 0 FC1 row 0 (gate 0): nibble 0 = 8 (centered 0), nibble 1 = 9 (centered +1), rest = 8 (0).
    # Scale = 1e10 on block 0 -> dot([1e38, 1e-10, 0, ...], [0, 1e10, 0, ...]) = 1.0!
    fc1_w = np.full((E, 2 * I, H // 2), 0x88, dtype=np.uint8)
    fc1_w[0, 0, 0] = 0x98  # low nibble = 8 (0), high nibble = 9 (+1)
    fc1_s = np.full((E, 2 * I, H // block), 1.0, dtype=np.float32)
    fc1_s[0, 0, 0] = 1e10
    # FC2 row 0 col 0 = centered +1 (nibble 0 = 9), scale = 1.0 -> reads SwiGLU output[0] directly.
    fc2_w = np.full((E, H, I // 2), 0x88, dtype=np.uint8)
    fc2_w[0, 0, 0] = 0x89  # low nibble = 9 (+1), high nibble = 8 (0)
    fc2_s = np.full((E, H, I // block), 1.0, dtype=np.float32)
    model = _qmoe_initializer_model(
        E=E,
        H=H,
        I=I,
        K=K,
        T=T,
        bits=4,
        block=block,
        dtype=np.float32,
        fc1_w=fc1_w,
        fc1_s=fc1_s,
        fc2_w=fc2_w,
        fc2_s=fc2_s,
    )
    x = np.zeros((T, H), dtype=np.float32)
    x[0, 0] = 1e38
    x[0, 1] = 1e-10
    x[1, 1] = 1e-10
    router = np.array([[10.0, 0.0], [10.0, 0.0]], dtype=np.float32)
    feeds = {"input": x, "router": router}
    expected = _qmoe_reference_swiglu(
        x, router, fc1_w, fc1_s, fc2_w, fc2_s, K=K, bits=4, block=block
    ).astype(np.float32)
    _assert_mlx_claims(model, feeds)
    out = m.run_mlx(model, feeds)[0]
    assert np.all(np.isfinite(out))
    assert out[0, 0] > 0.5
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)


def test_qmoe_dequant_fallback_prefill_bank_gather_mm() -> None:
    """When T * K > E on the dequant path, bank dequant + mlx_gather_mm matches reference."""
    rng = np.random.default_rng(709)
    E, H, I, K, T, block = 4, 64, 32, 2, 8, 32
    fc1_w = rng.integers(0, 256, size=(E, 2 * I, H // 2), dtype=np.uint8)
    fc2_w = rng.integers(0, 256, size=(E, H, I // 2), dtype=np.uint8)
    # Runtime (non-initializer) FP32 scales force the dequant projection path with T*K = 16 > E = 4.
    fc1_s = rng.uniform(-0.2, 0.2, size=(E, 2 * I, H // block)).astype(np.float32)
    fc2_s = rng.uniform(-0.2, 0.2, size=(E, H, I // block)).astype(np.float32)
    inputs = [
        m.tensor("input", DT.FLOAT, [T, H]),
        m.tensor("router", DT.FLOAT, [T, E]),
        m.tensor("fc1w", DT.UINT8, list(fc1_w.shape)),
        m.tensor("fc1s", DT.FLOAT, list(fc1_s.shape)),
        _absent(),
        m.tensor("fc2w", DT.UINT8, list(fc2_w.shape)),
        m.tensor("fc2s", DT.FLOAT, list(fc2_s.shape)),
    ]
    outputs = [m.tensor("output", DT.FLOAT, [T, H])]
    attrs = {
        "k": K,
        "activation_type": "swiglu",
        "expert_weight_bits": 4,
        "normalize_routing_weights": 0,
        "swiglu_fusion": 1,
        "swiglu_limit": 7.0,
        "activation_alpha": 1.702,
        "activation_beta": 1.0,
        "block_size": block,
    }
    model = m.make_model("QMoE", inputs, outputs, domain="com.microsoft", attributes=attrs, opset=17)
    feeds = {
        "input": rng.normal(0.0, 0.5, size=(T, H)).astype(np.float32),
        "router": rng.normal(0.0, 1.0, size=(T, E)).astype(np.float32),
        "fc1w": fc1_w,
        "fc1s": fc1_s,
        "fc2w": fc2_w,
        "fc2s": fc2_s,
    }
    expected = _qmoe_reference_swiglu(
        feeds["input"], feeds["router"], fc1_w, fc1_s, fc2_w, fc2_s, K=K, bits=4, block=block
    ).astype(np.float32)
    _assert_mlx_claims(model, feeds)
    out = m.run_mlx(model, feeds)[0]
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.bfloat16, np.float32])
@pytest.mark.parametrize("eager", [True, False])
def test_qmoe_nonfinite_activation_centered_inf(monkeypatch, dtype, eager) -> None:
    """+Inf activation with centered +1 weights and unit scales must produce +Inf, not NaN."""
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", "1" if eager else "0")
    E, H, I, K, T, block = 2, 32, 32, 1, 2, 32
    # All int4 codes = 9 -> centered weight = (9 - 8) * 1.0 = +1.0 for every coordinate.
    fc1_w = np.full((E, I, H // 2), 0x99, dtype=np.uint8)
    fc2_w = np.full((E, H, I // 2), 0x99, dtype=np.uint8)
    fc1_s = np.ones((E, I, H // block), dtype=dtype)
    fc2_s = np.ones((E, H, I // block), dtype=dtype)
    dt = {np.float16: DT.FLOAT16, ml_dtypes.bfloat16: DT.BFLOAT16, np.float32: DT.FLOAT}[dtype]
    inits = [
        ir.Value(name="fc1w", type=ir.TensorType(DT.UINT8), shape=ir.Shape(fc1_w.shape), const_value=ir.tensor(fc1_w)),
        ir.Value(name="fc1s", type=ir.TensorType(dt), shape=ir.Shape(fc1_s.shape), const_value=ir.tensor(fc1_s)),
        ir.Value(name="fc2w", type=ir.TensorType(DT.UINT8), shape=ir.Shape(fc2_w.shape), const_value=ir.tensor(fc2_w)),
        ir.Value(name="fc2s", type=ir.TensorType(dt), shape=ir.Shape(fc2_s.shape), const_value=ir.tensor(fc2_s)),
    ]
    attrs = {
        "k": K,
        "activation_type": "relu",
        "expert_weight_bits": 4,
        "normalize_routing_weights": 1,
        "swiglu_fusion": 0,
        "block_size": block,
    }
    if dtype is ml_dtypes.bfloat16:
        x_in = m.tensor("input", DT.FLOAT, [T, H])
        r_in = m.tensor("router", DT.FLOAT, [T, E])
        x_bf = m.tensor("input_bf", DT.BFLOAT16, [T, H])
        r_bf = m.tensor("router_bf", DT.BFLOAT16, [T, E])
        y_bf = m.tensor("output_bf", DT.BFLOAT16, [T, H])
        y_out = m.tensor("output", DT.FLOAT, [T, H])
        nodes = [
            ir.node("Cast", [x_in], attributes={"to": int(DT.BFLOAT16)}, outputs=[x_bf]),
            ir.node("Cast", [r_in], attributes={"to": int(DT.BFLOAT16)}, outputs=[r_bf]),
            ir.node(
                "QMoE",
                [x_bf, r_bf, inits[0], inits[1], _absent(), inits[2], inits[3]],
                attributes=attrs,
                domain="com.microsoft",
                outputs=[y_bf],
            ),
            ir.node("Cast", [y_bf], attributes={"to": int(DT.FLOAT)}, outputs=[y_out]),
        ]
        outputs = [y_out]
        feed_dtype = np.float32
    else:
        x_in = m.tensor("input", dt, [T, H])
        r_in = m.tensor("router", dt, [T, E])
        outputs = [m.tensor("output", dt, [T, H])]
        nodes = [
            ir.node(
                "QMoE",
                [x_in, r_in, inits[0], inits[1], _absent(), inits[2], inits[3]],
                attributes=attrs,
                domain="com.microsoft",
                outputs=outputs,
            )
        ]
        feed_dtype = dtype
    graph = ir.Graph(
        inputs=[x_in, r_in],
        outputs=outputs,
        nodes=nodes,
        initializers=inits,
        opset_imports={"": 17, "com.microsoft": 1},
    )
    model = ir.to_proto(ir.Model(graph, ir_version=10)).SerializeToString()
    x = np.ones((T, H), dtype=np.float32)
    x[0, :] = np.inf
    router = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    feeds = {
        "input": x.astype(feed_dtype),
        "router": router.astype(feed_dtype),
    }
    out = m.run_mlx(model, feeds)[0].astype(np.float32)
    assert np.all(np.isposinf(out[0])), f"Expected +Inf on nonfinite row, got {out[0, :4]}"
    assert np.all(np.isfinite(out[1])), f"Expected finite on normal row, got {out[1, :4]}"
    # Row 1: x=1.0, FC1=+32, relu=+32, FC2=+1024, normalized K=1 routing weight = 1.0
    np.testing.assert_allclose(out[1], np.full(H, 1024.0, dtype=np.float32), rtol=2e-2)


@pytest.mark.parametrize("eager", [True, False])
def test_qmoe_fp32_large_activation_avoids_cancellation(monkeypatch, eager) -> None:
    """x=[2^20, 2^-34, 0, ...] (> ACT_SAFE_THRESHOLD) with int4 [8, 9, 8, ...] and scale 2^34 returns 1.0."""
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", "1" if eager else "0")
    E, H, I, K, T, block = 2, 32, 32, 1, 1, 32
    # FC1: code 0 = 8 (centered 0), code 1 = 9 (centered +1), rest = 8 (centered 0) -> byte 0 = 0x98, rest 0x88.
    fc1_w = np.full((E, I, H // 2), 0x88, dtype=np.uint8)
    fc1_w[:, :, 0] = 0x98
    fc1_s = np.full((E, I, H // block), np.float32(2.0**34), dtype=np.float32)
    # FC2: identity-like projection (weight[h, 0] = +1 with unit scale, rest 0) -> output == fc1_act[0].
    fc2_w = np.full((E, H, I // 2), 0x88, dtype=np.uint8)
    fc2_w[:, :, 0] = 0x89  # low nibble = 9 (+1), high nibble = 8 (0)
    fc2_s = np.ones((E, H, I // block), dtype=np.float32)
    inits = [
        ir.Value(name="fc1w", type=ir.TensorType(DT.UINT8), shape=ir.Shape(fc1_w.shape), const_value=ir.tensor(fc1_w)),
        ir.Value(name="fc1s", type=ir.TensorType(DT.FLOAT), shape=ir.Shape(fc1_s.shape), const_value=ir.tensor(fc1_s)),
        ir.Value(name="fc2w", type=ir.TensorType(DT.UINT8), shape=ir.Shape(fc2_w.shape), const_value=ir.tensor(fc2_w)),
        ir.Value(name="fc2s", type=ir.TensorType(DT.FLOAT), shape=ir.Shape(fc2_s.shape), const_value=ir.tensor(fc2_s)),
    ]
    x_in = m.tensor("input", DT.FLOAT, [T, H])
    r_in = m.tensor("router", DT.FLOAT, [T, E])
    outputs = [m.tensor("output", DT.FLOAT, [T, H])]
    attrs = {
        "k": K,
        "activation_type": "relu",
        "expert_weight_bits": 4,
        "normalize_routing_weights": 1,
        "swiglu_fusion": 0,
        "block_size": block,
    }
    node = ir.node(
        "QMoE",
        [x_in, r_in, inits[0], inits[1], _absent(), inits[2], inits[3]],
        attributes=attrs,
        domain="com.microsoft",
        outputs=outputs,
    )
    graph = ir.Graph(
        inputs=[x_in, r_in],
        outputs=outputs,
        nodes=[node],
        initializers=inits,
        opset_imports={"": 17, "com.microsoft": 1},
    )
    model = ir.to_proto(ir.Model(graph, ir_version=10)).SerializeToString()
    x = np.zeros((T, H), dtype=np.float32)
    x[0, 0] = np.float32(2.0**20)
    x[0, 1] = np.float32(2.0**-34)
    router = np.array([[1.0, 0.0]], dtype=np.float32)
    out = m.run_mlx(model, {"input": x, "router": router})[0]
    np.testing.assert_allclose(out, np.ones((T, H), dtype=np.float32), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("eager", [True, False])
def test_qmoe_fp16_inf_scale_centered_fallback(monkeypatch, eager) -> None:
    """FP16 +Inf scales with all-one activations and int4 codes 9 must produce +Inf, not NaN."""
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", "1" if eager else "0")
    E, H, I, K, T, block = 2, 32, 32, 1, 2, 32
    fc1_w = np.full((E, I, H // 2), 0x99, dtype=np.uint8)
    fc2_w = np.full((E, H, I // 2), 0x99, dtype=np.uint8)
    fc1_s = np.full((E, I, H // block), np.float16(np.inf), dtype=np.float16)
    fc2_s = np.ones((E, H, I // block), dtype=np.float16)
    inits = [
        ir.Value(name="fc1w", type=ir.TensorType(DT.UINT8), shape=ir.Shape(fc1_w.shape), const_value=ir.tensor(fc1_w)),
        ir.Value(name="fc1s", type=ir.TensorType(DT.FLOAT16), shape=ir.Shape(fc1_s.shape), const_value=ir.tensor(fc1_s)),
        ir.Value(name="fc2w", type=ir.TensorType(DT.UINT8), shape=ir.Shape(fc2_w.shape), const_value=ir.tensor(fc2_w)),
        ir.Value(name="fc2s", type=ir.TensorType(DT.FLOAT16), shape=ir.Shape(fc2_s.shape), const_value=ir.tensor(fc2_s)),
    ]
    x_in = m.tensor("input", DT.FLOAT16, [T, H])
    r_in = m.tensor("router", DT.FLOAT16, [T, E])
    outputs = [m.tensor("output", DT.FLOAT16, [T, H])]
    attrs = {
        "k": K,
        "activation_type": "relu",
        "expert_weight_bits": 4,
        "normalize_routing_weights": 1,
        "swiglu_fusion": 0,
        "block_size": block,
    }
    node = ir.node(
        "QMoE",
        [x_in, r_in, inits[0], inits[1], _absent(), inits[2], inits[3]],
        attributes=attrs,
        domain="com.microsoft",
        outputs=outputs,
    )
    graph = ir.Graph(
        inputs=[x_in, r_in],
        outputs=outputs,
        nodes=[node],
        initializers=inits,
        opset_imports={"": 17, "com.microsoft": 1},
    )
    model = ir.to_proto(ir.Model(graph, ir_version=10)).SerializeToString()
    feeds = {
        "input": np.ones((T, H), dtype=np.float16),
        "router": np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float16),
    }
    _assert_mlx_claims(model, feeds)
    out = m.run_mlx(model, feeds)[0]
    assert np.all(np.isposinf(out)), f"Expected +Inf for FP16 +Inf scale, got {out[0, :4]}"


def _make_matmul_nbits_with_inits(M: int, K: int, N: int, block: int, packed: np.ndarray, scales: np.ndarray) -> bytes:
    a_val = m.tensor("a", DT.FLOAT16, [M, K])
    b_val = ir.val("b", const_value=ir.tensor(packed))
    s_val = ir.val("s", const_value=ir.tensor(scales))
    y_val = m.tensor("y", DT.FLOAT16, [M, N])
    node = ir.node(
        "MatMulNBits",
        [a_val, b_val, s_val],
        attributes={"K": K, "N": N, "bits": 4, "block_size": block},
        domain="com.microsoft",
        outputs=[y_val],
    )
    graph = ir.Graph(
        [a_val],
        [y_val],
        nodes=[node],
        initializers=[b_val, s_val],
        name="mlx_MatMulNBits_init",
        opset_imports={"": 17, "com.microsoft": 1},
    )
    return ir.to_proto(ir.Model(graph, ir_version=11)).SerializeToString()


@pytest.mark.parametrize("K", [64, 2048])
@pytest.mark.parametrize("N", [4, 12, 28, 36, 100])
@pytest.mark.parametrize("M", [1, 8, 9, 17])
def test_nax_std_int4_matmul_unaligned_n(K: int, N: int, M: int) -> None:
    block = 32
    rng = np.random.default_rng(1000 + K * 7 + N * 31 + M)
    a_scale = 0.25 / np.sqrt(K / 64.0)
    a = (rng.normal(size=(M, K)) * a_scale).astype(np.float16)
    codes = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    packed = _pack_int4_last(codes).reshape(N, K // block, block // 2)
    scales = (rng.random((N, K // block)).astype(np.float16) * np.float16(0.2) + np.float16(0.02))
    model = _make_matmul_nbits_with_inits(M, K, N, block, packed, scales)
    got = m.run_mlx(model, {"a": a})[0]
    deq = (codes.astype(np.float32) - 8.0) * np.repeat(scales.astype(np.float32), block, axis=-1)
    want = (a.astype(np.float32) @ deq.T).astype(np.float16)
    np.testing.assert_allclose(got, want, rtol=2e-2, atol=2e-2)


def _qwen4_qmoe_model_and_weights():
    E, H, I, block = 256, 2048, 512, 32
    rng = np.random.default_rng(4242)
    # Generate distinct random INT4 codes across the entire K dimension (tiling only across output
    # rows) so every K-group/K-step has independent weights rather than repeating every 16 values.
    e_pat1 = rng.integers(0, 256, size=(E, 4, H // 2), dtype=np.uint8)
    fc1_w = np.ascontiguousarray(np.tile(e_pat1, (1, (2 * I) // 4, 1)))
    e_pat2 = rng.integers(0, 256, size=(E, 4, I // 2), dtype=np.uint8)
    fc2_w = np.ascontiguousarray(np.tile(e_pat2, (1, H // 4, 1)))
    fc1_s = (rng.random((E, 2 * I, H // block)).astype(np.float16) * np.float16(0.04) + np.float16(0.02))
    fc2_s = (rng.random((E, H, I // block)).astype(np.float16) * np.float16(0.04) + np.float16(0.02))
    return fc1_w, fc1_s, fc2_w, fc2_s


def _save_qwen4_qmoe_init_model(
    path: str,
    fc1_w: np.ndarray,
    fc1_s: np.ndarray,
    fc2_w: np.ndarray,
    fc2_s: np.ndarray,
    *,
    leading_pad_bytes: int = 0,
) -> str:
    """Save a dynamic-T Qwen4 QMoE model with constant initializer weights (external data)."""
    E, H = 256, 2048
    x_val = m.tensor("input", DT.FLOAT16, ["T", H])
    r_val = m.tensor("router", DT.FLOAT16, ["T", E])
    if leading_pad_bytes > 0:
        data_name = os.path.basename(path) + ".data"
        data_path = os.path.join(os.path.dirname(path), data_name)
        base_dir = os.path.dirname(path)
        tensors = [
            ("fc1w", fc1_w, DT.UINT8),
            ("fc1s", fc1_s, DT.FLOAT16),
            ("fc2w", fc2_w, DT.UINT8),
            ("fc2s", fc2_s, DT.FLOAT16),
        ]
        vals = []
        offset = leading_pad_bytes
        with open(data_path, "wb") as fh:
            fh.write(b"\x00" * leading_pad_bytes)
            for name, arr, dt in tensors:
                raw = np.ascontiguousarray(arr).tobytes()
                fh.write(raw)
                ext = ir.ExternalTensor(
                    location=data_name,
                    offset=offset,
                    length=len(raw),
                    dtype=dt,
                    shape=ir.Shape(arr.shape),
                    name=name,
                    base_dir=base_dir,
                )
                vals.append(ir.val(name, const_value=ext))
                offset += len(raw)
        w1_val, s1_val, w2_val, s2_val = vals
    else:
        w1_val = ir.val("fc1w", const_value=ir.tensor(fc1_w))
        s1_val = ir.val("fc1s", const_value=ir.tensor(fc1_s))
        w2_val = ir.val("fc2w", const_value=ir.tensor(fc2_w))
        s2_val = ir.val("fc2s", const_value=ir.tensor(fc2_s))
    y_val = m.tensor("output", DT.FLOAT16, ["T", H])
    node = ir.node(
        "QMoE",
        [x_val, r_val, w1_val, s1_val, _absent(), w2_val, s2_val],
        attributes={
            "k": 8,
            "activation_type": "swiglu",
            "expert_weight_bits": 4,
            "normalize_routing_weights": 0,
            "swiglu_fusion": 1,
            "activation_alpha": 1.0,
            "activation_beta": 0.0,
            "block_size": 32,
        },
        domain="com.microsoft",
        outputs=[y_val],
    )
    graph = ir.Graph(
        [x_val, r_val],
        [y_val],
        nodes=[node],
        initializers=[w1_val, s1_val, w2_val, s2_val],
        name="mlx_QMoE_qwen4_init",
        opset_imports={"": 17, "com.microsoft": 1},
    )
    if leading_pad_bytes > 0:
        ir.save(ir.Model(graph, ir_version=11), path)
    else:
        ir.save(ir.Model(graph, ir_version=11), path, external_data=os.path.basename(path) + ".data")
    return path


def _make_mlx_file_session(
    model_path: str, *, enable_compile: bool | None = None
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if enable_compile is not None:
        opts.add_session_config_entry("ep.mlx.enable_compile", "1" if enable_compile else "0")
    return ort.InferenceSession(
        model_path,
        sess_options=opts,
        providers=["MLXExecutionProvider"],
        enable_fallback=False,
    )


def _run_mlx_file(model_path: str, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    return _make_mlx_file_session(model_path).run(None, feeds)


def test_qwen4_nax_qmoe_parity_ties_nan_and_boundaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import subprocess
    import sys

    if not _ep_and_host_support_metal4_nax():
        pytest.skip("requires Metal 4.0 NAX GPU and NAX-enabled MLX EP build")

    E, H = 256, 2048
    fc1_w, fc1_s, fc2_w, fc2_s = _qwen4_qmoe_model_and_weights()
    model_path = _save_qwen4_qmoe_init_model(
        str(tmp_path / "qwen4_qmoe.onnx"), fc1_w, fc1_s, fc2_w, fc2_s
    )
    rng = np.random.default_rng(777)

    # Check tile boundaries T=1 (len=1), T=3 (ties + NaN + FP16 overflow),
    # T=9 (all tokens share top-8 -> len=9 hits bm16), T=17 (all tokens share top-8 -> len=17
    # hits bm32), and T=40 (all tokens share top-8 -> full 32-row tile + partial 8-row tile).
    for T in (1, 3, 9, 17, 40):
        x = (rng.normal(size=(T, H)) * 0.2).astype(np.float16)
        if T in (9, 17, 40):
            # Force all tokens to share the same top-8 experts across bm16/bm32 tile boundaries.
            base_r = (rng.normal(size=(1, E)) * 1.5).astype(np.float16)
            router = np.tile(base_r, (T, 1))
        else:
            router = (rng.normal(size=(T, E)) * 1.5).astype(np.float16)
        if T == 3:
            # Row 0: exact ties including -0.0 and +0.0 across >8 experts
            router[0] = np.float16(-1.0)
            router[0, :12] = np.float16(0.0)
            router[0, 1::2] = np.float16(-0.0)
            # Row 1: NaN router row -> must output all NaN without OOB
            router[1, 17] = np.float16(np.nan)
            # Row 2: large zero-mean activation that produces a mix of finite and Inf
            # entries in FP16 SwiGLU/FC2 so both Inf handling and finite parity are exercised.
            x[2] = (rng.normal(size=(H,)) * 12.0).astype(np.float16)
        feeds = {"input": x, "router": router}

        monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "0")
        monkeypatch.setenv("ORT_MLX_QWEN4_TOP8_ROUTER", "0")
        monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "0")
        monkeypatch.setenv("ORT_MLX_QWEN4_GROUPED_QMOE", "0")
        ref = _run_mlx_file(model_path, feeds)[0]

        monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "1")
        got = _run_mlx_file(model_path, feeds)[0]

        if T == 3:
            assert float(np.max(np.abs(ref[0]))) > 0.5, "expected O(1) reference magnitude"
            np.testing.assert_allclose(got[0], ref[0], rtol=2e-2, atol=2e-2)
            assert np.all(np.isnan(got[1])) and np.all(np.isnan(ref[1]))
            assert np.any(np.isfinite(ref[2])), "expected row 2 to retain finite entries"
            assert np.any(np.isinf(ref[2])), "expected row 2 to produce FP16 Inf overflow entries"
            assert np.array_equal(np.isnan(got[2]), np.isnan(ref[2]))
            assert np.array_equal(np.isposinf(got[2]), np.isposinf(ref[2]))
            assert np.array_equal(np.isneginf(got[2]), np.isneginf(ref[2]))
            fin = np.isfinite(ref[2]) & np.isfinite(got[2])
            assert np.any(fin)
            np.testing.assert_allclose(got[2][fin], ref[2][fin], rtol=5e-2, atol=1e-1)
        else:
            assert float(np.max(np.abs(ref))) > 0.5, f"expected O(1) reference magnitude for T={T}"
            np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2)

    # Verify kernel dispatch (mlx_nax_qwen4_qmoe + mlx_nax_std_int4_matmul) and ORT_MLX_QMOE_SMALLM=1
    # in an isolated subprocess with ONNXRUNTIME_EP_MLX_TRACE enabled.
    trace_path = str(tmp_path / "nax_dispatch_trace.json")
    code = (
        "import os, sys, numpy as np, onnxruntime as ort; "
        f"sys.path.insert(0, {os.path.dirname(__file__)!r}); "
        "import _models as m, test_qmoe as t; "
        "ort.register_execution_provider_library('MLXExecutionProvider', os.environ['ONNXRUNTIME_MLX_EP_LIB']); "
        "rng = np.random.default_rng(99); "
        "x = (rng.normal(size=(3, 2048)) * 0.2).astype(np.float16); "
        "r = np.tile((rng.normal(size=(1, 256)) * 1.5).astype(np.float16), (3, 1)); "
        "r[2, 10] = np.float16(np.nan); "
        f"model_path = {model_path!r}; "
        "feeds = {'input': x, 'router': r}; "
        "os.environ['ORT_MLX_QWEN4_NAX_QMOE'] = '0'; ref = t._run_mlx_file(model_path, feeds)[0]; "
        "os.environ['ORT_MLX_QWEN4_NAX_QMOE'] = '1'; got = t._run_mlx_file(model_path, feeds)[0]; "
        "assert float(np.max(np.abs(ref[:2]))) > 0.5; "
        "np.testing.assert_allclose(got[:2], ref[:2], rtol=2e-2, atol=2e-2); "
        "assert np.all(np.isnan(got[2])); "
        "a = (rng.normal(size=(9, 64)) * 0.25).astype(np.float16); "
        "codes = rng.integers(0, 16, size=(36, 64), dtype=np.uint8); "
        "packed = t._pack_int4_last(codes).reshape(36, 2, 16); "
        "scales = (rng.random((36, 2)).astype(np.float16) * np.float16(0.2) + np.float16(0.02)); "
        "mm = t._make_matmul_nbits_with_inits(9, 64, 36, 32, packed, scales); "
        "mm_opts = ort.SessionOptions(); mm_opts.log_severity_level = 3; "
        "got_mm = ort.InferenceSession(mm, mm_opts, providers=m.EP_PROVIDERS, enable_fallback=False).run(None, {'a': a})[0]; "
        "deq = (codes.astype(np.float32) - 8.0) * np.repeat(scales.astype(np.float32), 32, axis=-1); "
        "want_mm = (a.astype(np.float32) @ deq.T).astype(np.float16); "
        "np.testing.assert_allclose(got_mm, want_mm, rtol=2e-2, atol=2e-2)"
    )
    env = {
        **os.environ,
        "ORT_MLX_QMOE_SMALLM": "1",
        "ONNXRUNTIME_EP_MLX_TRACE": trace_path,
    }
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"smallm/dispatch subprocess failed:\n{res.stdout}\n{res.stderr}"
    trace_text = open(trace_path, encoding="utf-8").read()
    assert "mlx_nax_qwen4_qmoe" in trace_text, "expected NAX QMoE fast path to dispatch"
    assert "mlx_nax_std_int4_matmul" in trace_text, "expected unaligned NAX MatMulNBits to dispatch"


def test_qwen4_nax_qmoe_unaligned_external_data_offset(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """External-data weights at offset 8 mod 16 must realign once and match reference."""
    if not _ep_and_host_support_metal4_nax():
        pytest.skip("requires Metal 4.0 NAX GPU and NAX-enabled MLX EP build")

    E, H = 256, 2048
    fc1_w, fc1_s, fc2_w, fc2_s = _qwen4_qmoe_model_and_weights()
    model_path = _save_qwen4_qmoe_init_model(
        str(tmp_path / "qwen4_qmoe_unaligned.onnx"),
        fc1_w,
        fc1_s,
        fc2_w,
        fc2_s,
        leading_pad_bytes=8,
    )
    rng = np.random.default_rng(2026)
    x = (rng.normal(size=(4, H)) * 0.2).astype(np.float16)
    router = (rng.normal(size=(4, E)) * 1.5).astype(np.float16)
    feeds = {"input": x, "router": router}

    monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_TOP8_ROUTER", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_GROUPED_QMOE", "0")
    ref = _run_mlx_file(model_path, feeds)[0]
    assert float(np.max(np.abs(ref))) > 0.5

    monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "1")
    sess = _make_mlx_file_session(model_path)
    for _ in range(2):
        got = sess.run(None, feeds)[0]
        np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2)


def test_qwen4_qmoe_narrow_router_and_grouped_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Top-8 Metal router, narrow QMoE, and grouped QMoE paths work on all Metal hosts."""
    E, H = 256, 2048
    fc1_w, fc1_s, fc2_w, fc2_s = _qwen4_qmoe_model_and_weights()
    model_path = _save_qwen4_qmoe_init_model(
        str(tmp_path / "qwen4_qmoe_non_nax.onnx"), fc1_w, fc1_s, fc2_w, fc2_s
    )
    rng = np.random.default_rng(778)

    # Exercise top-8 Metal router + narrow path (T=3, including NaN row)
    x3 = (rng.normal(size=(3, H)) * 0.2).astype(np.float16)
    r3 = (rng.normal(size=(3, E)) * 1.5).astype(np.float16)
    r3[1, 3] = np.float16(np.nan)
    feeds3 = {"input": x3, "router": r3}
    monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_TOP8_ROUTER", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_GROUPED_QMOE", "0")
    ref3 = _run_mlx_file(model_path, feeds3)[0]
    assert float(np.max(np.abs(ref3[0]))) > 0.5
    monkeypatch.setenv("ORT_MLX_QWEN4_TOP8_ROUTER", "1")
    monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "1")
    got_narrow = _run_mlx_file(model_path, feeds3)[0]
    np.testing.assert_allclose(got_narrow[0], ref3[0], rtol=2e-2, atol=2e-2)
    assert np.all(np.isnan(got_narrow[1]))
    np.testing.assert_allclose(got_narrow[2], ref3[2], rtol=2e-2, atol=2e-2)

    # Exercise grouped QMoE path (T=128) with a NaN router row (verifies -1 clamp before argsort)
    x128 = (rng.normal(size=(128, H)) * 0.2).astype(np.float16)
    r128 = (rng.normal(size=(128, E)) * 1.5).astype(np.float16)
    r128[5, 0] = np.float16(np.nan)
    feeds128 = {"input": x128, "router": r128}
    monkeypatch.setenv("ORT_MLX_QWEN4_TOP8_ROUTER", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_GROUPED_QMOE", "0")
    ref128 = _run_mlx_file(model_path, feeds128)[0]
    monkeypatch.setenv("ORT_MLX_QWEN4_GROUPED_QMOE", "1")
    got128 = _run_mlx_file(model_path, feeds128)[0]
    assert np.all(np.isnan(got128[5]))
    valid = np.ones(128, dtype=bool)
    valid[5] = False
    assert float(np.max(np.abs(ref128[valid]))) > 0.5
    np.testing.assert_allclose(got128[valid], ref128[valid], rtol=2e-2, atol=2e-2)


def test_qwen4_scoped_qmoe_matches_unscoped_repeated_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """ORT_MLX_QWEN4_SCOPED_QMOE=1 must match unscoped QMoE across decode and prefill repeats."""
    E, H = 256, 2048
    fc1_w, fc1_s, fc2_w, fc2_s = _qwen4_qmoe_model_and_weights()
    model_path = _save_qwen4_qmoe_init_model(
        str(tmp_path / "qwen4_qmoe_scoped.onnx"), fc1_w, fc1_s, fc2_w, fc2_s
    )
    rng = np.random.default_rng(1337)
    cases = [
        (
            (rng.normal(size=(T, H)) * 0.2).astype(np.float16),
            (rng.normal(size=(T, E)) * 1.5).astype(np.float16),
        )
        for T in (1, 8, 32, 1, 32)
    ]

    monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_TOP8_ROUTER", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_GROUPED_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_SCOPED_QMOE", "0")
    unscoped_sess = _make_mlx_file_session(model_path, enable_compile=False)
    refs = [unscoped_sess.run(None, {"input": x, "router": r})[0] for x, r in cases]

    monkeypatch.setenv("ORT_MLX_QWEN4_SCOPED_QMOE", "1")
    scoped_sess = _make_mlx_file_session(model_path, enable_compile=False)
    for idx, ((x, r), ref) in enumerate(zip(cases, refs, strict=True)):
        assert float(np.max(np.abs(ref))) > 0.5
        got = scoped_sess.run(None, {"input": x, "router": r})[0]
        np.testing.assert_allclose(
            got, ref, rtol=2e-2, atol=2e-2, err_msg=f"scoped QMoE mismatch on run {idx} (T={len(x)})"
        )


def _ep_and_host_support_metal4_nax() -> bool:
    """Return True iff the host OS/GPU and built EP binary support Metal 4.0 NAX."""
    import subprocess

    ver_str = platform.mac_ver()[0]
    try:
        parts = tuple(int(p) for p in ver_str.split(".")[:2])
    except ValueError:
        return False
    if parts < (26, 2):
        return False
    ep_lib = os.environ.get("ONNXRUNTIME_MLX_EP_LIB")
    if not ep_lib or not os.path.isfile(ep_lib):
        return False
    with open(ep_lib, "rb") as fh:
        if b"ort_qwen4_qmoe_nax_fc1_swiglu" not in fh.read():
            return False
    arch = ""
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        m_io = re.search(r'"MetalPluginClassName"\s*=\s*"AGXG(\d+)([A-Za-z])Device"', out)
        if m_io:
            arch = f"g{m_io.group(1)}{m_io.group(2)}"
    except Exception:
        pass
    if not arch:
        try:
            import mlx.core as mx  # type: ignore[import-not-found]

            arch = str(mx.metal.device_info().get("architecture", ""))
        except Exception:
            return False
    match = re.search(r"(?:^|_)g(\d+)([A-Za-z])$", arch)
    if not match:
        return False
    gen = int(match.group(1))
    tier = match.group(2).lower()
    return gen >= (18 if tier == "p" else 17)


@pytest.mark.parametrize("N", [12, 36])
@pytest.mark.parametrize("M", [1, 9])
def test_nax_std_int4_matmul_unaligned_n_weight_cancellation(N: int, M: int) -> None:
    """Post-group FP32 scaling must avoid FP16 `(q - 8) * sc` rounding errors on cancelling sums."""
    K, block = 64, 32
    # Scale 1025.0 is exact in FP16, while 5*1025=5125->5124 and 7*1025=7175->7176 round in FP16.
    # Centered codes (+5, +2, -7) sum to 0 with unit activations; pre-scaling in FP16 gives -2/group.
    a = np.ones((M, K), dtype=np.float16)
    group = np.full(block, 8, dtype=np.uint8)
    group[0], group[1], group[2] = 13, 10, 1  # +5, +2, -7 -> sum = 0
    codes = np.tile(group, (N, K // block))
    packed = _pack_int4_last(codes).reshape(N, K // block, block // 2)
    scales = np.full((N, K // block), 1025.0, dtype=np.float16)
    model = _make_matmul_nbits_with_inits(M, K, N, block, packed, scales)
    got = m.run_mlx(model, {"a": a})[0]
    np.testing.assert_allclose(got, np.zeros((M, N), dtype=np.float16), atol=1e-3)


def test_qwen4_narrow_qmoe_centered_cancellation_and_inf(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Narrow QMoE Metal kernel must avoid split-affine cancellation and Inf-Inf NaN."""
    E, H, I, block = 256, 2048, 512, 32
    fc1_w = np.full((E, 2 * I, H // 2), 0x88, dtype=np.uint8)
    fc1_s = np.ones((E, 2 * I, H // block), dtype=np.float16)
    fc2_w = np.full((E, H, I // 2), 0x88, dtype=np.uint8)
    fc2_s = np.ones((E, H, I // block), dtype=np.float16)

    # Experts 0..8: cancellation case — codes [8, 9, 8, ...], scale 1024; FC2 selects channel 0.
    fc1_w[:8, :, 0] = 0x98
    fc1_s[:8] = np.float16(1024.0)
    fc2_w[:8, :, 0] = 0x89

    # Experts 8..16: +Inf activation case — all codes 9 (+1), unit scales.
    fc1_w[8:16] = 0x99
    fc2_w[8:16] = 0x99

    model_path = _save_qwen4_qmoe_init_model(
        str(tmp_path / "qwen4_qmoe_narrow_centered.onnx"), fc1_w, fc1_s, fc2_w, fc2_s
    )
    x = np.zeros((2, H), dtype=np.float16)
    x[0, 0] = np.float16(65504.0)
    x[0, 1] = np.float16(2.0**-10)
    x[1] = np.float16(np.inf)
    router = np.full((2, E), np.float16(-60.0), dtype=np.float16)
    router[0, :8] = np.float16(10.0)
    router[1, 8:16] = np.float16(10.0)
    feeds = {"input": x, "router": router}

    monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_TOP8_ROUTER", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_GROUPED_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "1")

    got = _run_mlx_file(model_path, feeds)[0]
    expected_row0 = np.full(H, np.float16(1.0 / (1.0 + np.exp(-1.0))), dtype=np.float16)
    np.testing.assert_allclose(got[0], expected_row0, rtol=2e-2, atol=2e-2)
    assert np.all(np.isposinf(got[1])), f"Expected +Inf for all-+Inf narrow QMoE, got {got[1, :4]}"


def test_qwen4_nax_qmoe_weight_cancellation(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Fused NAX QMoE (smallm, BM=8, and BM=32) must cancel exact integer sums before FP32 scaling."""
    E, H, I, block = 256, 2048, 512, 32
    cancel_group = np.full(block, 8, dtype=np.uint8)
    cancel_group[0], cancel_group[1], cancel_group[2] = 13, 10, 1  # +5, +2, -7 -> exact 0 dot
    packed_cancel = _pack_int4_last(cancel_group)

    unit_group = np.full(block, 8, dtype=np.uint8)
    unit_group[0] = 9  # +1 -> non-zero activation propagation
    packed_unit = _pack_int4_last(unit_group)

    # Case 1: FC1 cancels to 0 while FC2 is non-zero (catches FC1 FP16 pre-scaling errors).
    fc1_cancel_w = np.ascontiguousarray(
        np.broadcast_to(np.tile(packed_cancel, (1, 1, H // block)), (E, 2 * I, H // 2))
    )
    fc2_unit_w = np.ascontiguousarray(
        np.broadcast_to(np.tile(packed_unit, (1, 1, I // block)), (E, H, I // 2))
    )
    p_fc1 = _save_qwen4_qmoe_init_model(
        str(tmp_path / "qwen4_cancel_fc1.onnx"),
        fc1_cancel_w,
        np.full((E, 2 * I, H // block), 1025.0, dtype=np.float16),
        fc2_unit_w,
        np.full((E, H, I // block), 1.0, dtype=np.float16),
    )

    # Case 2: FC1 produces uniform non-zero SwiGLU outputs while FC2 cancels to 0 (catches FC2).
    fc1_unit_w = np.ascontiguousarray(
        np.broadcast_to(np.tile(packed_unit, (1, 1, H // block)), (E, 2 * I, H // 2))
    )
    fc2_cancel_w = np.ascontiguousarray(
        np.broadcast_to(np.tile(packed_cancel, (1, 1, I // block)), (E, H, I // 2))
    )
    p_fc2 = _save_qwen4_qmoe_init_model(
        str(tmp_path / "qwen4_cancel_fc2.onnx"),
        fc1_unit_w,
        np.full((E, 2 * I, H // block), 0.0625, dtype=np.float16),
        fc2_cancel_w,
        np.full((E, H, I // block), 1025.0, dtype=np.float16),
    )

    monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "1")
    for model_path in (p_fc1, p_fc2):
        for T, smallm in [(3, "0"), (3, "1"), (32, "0")]:
            monkeypatch.setenv("ORT_MLX_QMOE_SMALLM", smallm)
            x = np.ones((T, H), dtype=np.float16)
            router = np.zeros((T, E), dtype=np.float16)
            router[:, :8] = np.float16(1.0)
            got = _run_mlx_file(model_path, {"input": x, "router": router})[0]
            np.testing.assert_allclose(got, np.zeros((T, H), dtype=np.float16), atol=1e-3)


def test_qwen4_nax_and_narrow_qmoe_scale_overflow_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Large FP16 scales (>8188) and FP32 scales (>65504) must bypass NAX/narrow and stay exact."""
    E, H, I, block = 256, 2048, 512, 32
    # Pack nibbles = 8 (0x88 per byte) so centered weights (q - 8) == 0 everywhere.
    fc1_w = np.full((E, 2 * I, H // 2), 0x88, dtype=np.uint8)
    fc2_w = np.full((E, H, I // 2), 0x88, dtype=np.uint8)
    x = np.ones((2, H), dtype=np.float16)
    router = np.zeros((2, E), dtype=np.float16)
    router[:, :8] = np.float16(1.0)

    # Case 1: FP16 scales = 10000.0 (|8 * scale| = 80000 > 65504 overflows FP16 dequant/offsets).
    p_fp16 = _save_qwen4_qmoe_init_model(
        str(tmp_path / "qwen4_scale_fp16.onnx"),
        fc1_w,
        np.full((E, 2 * I, H // block), 10000.0, dtype=np.float16),
        fc2_w,
        np.full((E, H, I // block), 10000.0, dtype=np.float16),
    )
    monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "1")
    monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "0")
    out_nax_fp16 = _run_mlx_file(p_fp16, {"input": x, "router": router})[0]
    np.testing.assert_allclose(out_nax_fp16, np.zeros((2, H), dtype=np.float16), atol=1e-3)

    monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "1")
    out_narrow_fp16 = _run_mlx_file(p_fp16, {"input": x, "router": router})[0]
    np.testing.assert_allclose(out_narrow_fp16, np.zeros((2, H), dtype=np.float16), atol=1e-3)

    # Case 2: FP32 scales = 1e5 (overflows FP16 cast if NAX or narrow blindly casts scales to FP16).
    p_fp32 = _save_qwen4_qmoe_init_model(
        str(tmp_path / "qwen4_scale_fp32.onnx"),
        fc1_w,
        np.full((E, 2 * I, H // block), 1e5, dtype=np.float32),
        fc2_w,
        np.full((E, H, I // block), 1e5, dtype=np.float32),
    )
    monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "1")
    monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "0")
    out_nax_fp32 = _run_mlx_file(p_fp32, {"input": x, "router": router})[0]
    np.testing.assert_allclose(out_nax_fp32, np.zeros((2, H), dtype=np.float16), atol=1e-3)

    monkeypatch.setenv("ORT_MLX_QWEN4_NAX_QMOE", "0")
    monkeypatch.setenv("ORT_MLX_QWEN4_NARROW_QMOE", "1")
    out_narrow_fp32 = _run_mlx_file(p_fp32, {"input": x, "router": router})[0]
    np.testing.assert_allclose(out_narrow_fp32, np.zeros((2, H), dtype=np.float16), atol=1e-3)
