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






