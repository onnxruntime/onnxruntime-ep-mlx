"""MLX op-correctness tests for the MLX-native ONNX Runtime execution provider.

Each ONNX decoder op the modular registry (``rust/src/ops/*.rs``) translates to MLX is run through the
``MLXExecutionProvider`` plugin and compared, tolerance-gated, against a reference:

* fp32 / fp16 cases compare against ORT's **CPU EP** (which has kernels for these ops);
* bf16 cases keep the compute inside an MLX-claimed subgraph (fp32 boundaries) and compare against a
  **numpy fp32 reference** — ORT's CPU EP ships no bf16 kernels and its Python binding can't feed
  bf16 arrays.

Ops the EP does not claim (Div, Gelu, RotaryEmbedding, Reshape, Transpose, Concat) are intentionally
absent: they fall back to ORT CPU and would only compare CPU-vs-CPU. The MLX EP is registered once
per session by ``conftest.py`` from ``ONNXRUNTIME_MLX_EP_LIB``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnx_ir as ir
import onnxruntime as ort
import pytest
from onnx_ir import DataType as DT

import _models as m

F16 = np.float16

# Fixed small inputs reused across several fp32/fp16 elementwise cases.
A23 = np.array([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]], dtype=np.float32)
B3 = np.array([2.0, -4.0, 0.5], dtype=np.float32)

# Shared random inputs for the dtype-generic (fp16 + bf16) coverage — drawn once, in order.
_rng = np.random.default_rng(7)
RA = _rng.standard_normal((2, 3)).astype(np.float32)
RB = _rng.standard_normal((3,)).astype(np.float32)
RX = _rng.standard_normal((2, 5)).astype(np.float32)
RMS_X = _rng.standard_normal((1, 4, 8)).astype(np.float32)
RMS_G = _rng.standard_normal((8,)).astype(np.float32)

BF_RTOL = BF_ATOL = 2e-2  # bf16 carries ~3 significant digits


# --- Elementwise / activation (fp32) ------------------------------------------------------------
@pytest.mark.parametrize(
    "op,b_shape,feeds",
    [
        ("Mul", [3], {"a": A23, "b": B3}),
        ("Sub", [3], {"a": A23, "b": B3}),
        ("Add", [2, 3], {"a": A23, "b": A23 * 0.5}),
    ],
)
def test_binary_fp32(op: str, b_shape: list[int], feeds: dict[str, np.ndarray]) -> None:
    model = m.make_model(
        op,
        [m.tensor("a", DT.FLOAT, [2, 3]), m.tensor("b", DT.FLOAT, b_shape)],
        [m.tensor("out", DT.FLOAT, [2, 3])],
    )
    m.assert_matches_cpu(model, feeds)


def test_sigmoid_fp32() -> None:
    model = m.make_model(
        "Sigmoid", [m.tensor("x", DT.FLOAT, [2, 3])], [m.tensor("out", DT.FLOAT, [2, 3])]
    )
    m.assert_matches_cpu(model, {"x": A23})


def test_softmax_fp32() -> None:
    x = np.random.default_rng(1).standard_normal((2, 5)).astype(np.float32)
    model = m.make_model(
        "Softmax",
        [m.tensor("x", DT.FLOAT, [2, 5])],
        [m.tensor("out", DT.FLOAT, [2, 5])],
        attributes={"axis": -1},
    )
    m.assert_matches_cpu(model, {"x": x}, rtol=2e-3, atol=2e-3)
@pytest.mark.parametrize(
    "shape,axis",
    [((2, 3, 4), 1), ((1, 16, 4, 8400 // 100), 1), ((2, 5, 6), 0), ((2, 3, 4), -2)],
    ids=["3d-axis1", "dfl-like-axis1", "axis0", "neg-axis"],
)
def test_softmax_nonlast_axis(shape, axis) -> None:
    # opset>=13 per-axis softmax over a non-last axis (e.g. YOLOv8's DFL head uses axis=1).
    x = np.random.default_rng(2).standard_normal(shape).astype(np.float32)
    model = m.make_model(
        "Softmax",
        [m.tensor("x", DT.FLOAT, list(shape))],
        [m.tensor("out", DT.FLOAT, list(shape))],
        attributes={"axis": axis},
    )
    m.assert_matches_cpu(model, {"x": x}, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(
    "src,dst,x",
    [
        (DT.FLOAT, DT.FLOAT16, A23),
        (DT.FLOAT16, DT.FLOAT, A23.astype(F16)),
    ],
    ids=["fp32->fp16", "fp16->fp32"],
)
def test_cast(src: DT, dst: DT, x: np.ndarray) -> None:
    model = m.make_model(
        "Cast",
        [m.tensor("x", src, [2, 3])],
        [m.tensor("out", dst, [2, 3])],
        attributes={"to": int(dst)},
    )
    m.assert_matches_cpu(model, {"x": x}, rtol=0, atol=0)


def test_sub_int64_scalar() -> None:
    model = m.make_model(
        "Sub",
        [m.tensor("a", DT.INT64, [3]), m.tensor("b", DT.INT64, [])],
        [m.tensor("out", DT.INT64, [3])],
    )
    feeds = {"a": np.array([5, -2, 9], dtype=np.int64), "b": np.array(3, dtype=np.int64)}
    m.assert_matches_cpu(model, feeds, rtol=0, atol=0)


# --- Quantization / gather ----------------------------------------------------------------------
def test_gather_block_quantized() -> None:
    model, feeds = m.gather_block_quantized_model()
    m.assert_matches_cpu(model, feeds)


@pytest.mark.parametrize("M", [1, 8], ids=["decode", "prefill"])
def test_matmulnbits(M: int) -> None:
    model, feeds = m.matmulnbits_model(M=M, K=64, N=32)
    m.assert_matches_cpu(model, feeds, rtol=2e-3, atol=2e-3)


# --- Normalization ------------------------------------------------------------------------------
def test_rmsnorm() -> None:
    model, feeds = m.rmsnorm_model(rows=4, hidden=64)
    m.assert_matches_cpu(model, feeds, rtol=2e-3, atol=2e-3)


def test_skip_simplified_layernorm() -> None:
    model, feeds = m.skip_rmsnorm_model(rows=4, hidden=64)
    m.assert_matches_cpu(model, feeds, rtol=2e-3, atol=2e-3)


# --- GroupQueryAttention (real + toy head geometries, decode / prefill / chunked / no-rope) ------
GQA_CASES = [
    ("decode-h64", dict(batch=1, num_heads=14, kv_heads=2, head=64, seq=1, past=40, do_rotary=1)),
    ("prefill-h64", dict(batch=1, num_heads=14, kv_heads=2, head=64, seq=26, past=0, do_rotary=1)),
    ("chunked-h64", dict(batch=1, num_heads=14, kv_heads=2, head=64, seq=3, past=8, do_rotary=1)),
    ("decode", dict(batch=1, num_heads=4, kv_heads=2, head=16, seq=1, past=5, do_rotary=1)),
    ("prefill", dict(batch=1, num_heads=4, kv_heads=2, head=16, seq=6, past=0, do_rotary=1)),
    (
        "decode-packed",
        dict(
            batch=1,
            num_heads=14,
            kv_heads=2,
            head=64,
            seq=1,
            past=40,
            do_rotary=1,
            packed_qkv=True,
        ),
    ),
    (
        "prefill-packed",
        dict(
            batch=1,
            num_heads=14,
            kv_heads=2,
            head=64,
            seq=8,
            past=0,
            do_rotary=1,
            packed_qkv=True,
        ),
    ),
    ("decode-norope", dict(batch=1, num_heads=4, kv_heads=2, head=16, seq=1, past=5, do_rotary=0)),
    # External rotary (genai exports): do_rotary=0 with the cos/sin cache inputs ABSENT (empty slots).
    ("decode-extrope-h64", dict(batch=1, num_heads=14, kv_heads=2, head=64, seq=1, past=40, do_rotary=0, rope_cache=False)),
    ("prefill-extrope-h64", dict(batch=1, num_heads=14, kv_heads=2, head=64, seq=8, past=0, do_rotary=0, rope_cache=False)),
    (
        "decode-extrope-compact-h128",
        dict(
            batch=1,
            num_heads=32,
            kv_heads=2,
            head=128,
            seq=1,
            past=8,
            do_rotary=0,
            rope_cache=False,
            compact_external_rope=True,
        ),
    ),
]


@pytest.mark.parametrize("name,geom", GQA_CASES, ids=[c[0] for c in GQA_CASES])
def test_gqa(name: str, geom: dict[str, int]) -> None:
    model, feeds = m.gqa_model(name, **geom)
    m.assert_matches_cpu(model, feeds, rtol=2e-3, atol=2e-3)


def test_gqa_packed_is_claimed() -> None:
    model, feeds = m.gqa_model(
        "decode-packed-claim",
        batch=1,
        num_heads=14,
        kv_heads=2,
        head=64,
        seq=1,
        past=40,
        do_rotary=1,
        packed_qkv=True,
    )
    m.assert_mlx_claims(model, feeds)


SHARED_GQA_CASES = [
    ("shared-decode-h64", dict(batch=1, num_heads=14, kv_heads=2, head=64, seq=1, past=40, cap=128, do_rotary=1)),
    ("shared-chunked-h64", dict(batch=1, num_heads=14, kv_heads=2, head=64, seq=3, past=8, cap=64, do_rotary=1)),
    ("shared-decode", dict(batch=1, num_heads=4, kv_heads=2, head=16, seq=1, past=5, cap=32, do_rotary=1)),
    ("shared-decode-norope", dict(batch=1, num_heads=4, kv_heads=2, head=16, seq=1, past=5, cap=32, do_rotary=0)),
]


@pytest.mark.parametrize("name,geom", SHARED_GQA_CASES, ids=[c[0] for c in SHARED_GQA_CASES])
def test_gqa_shared_buffer(name: str, geom: dict[str, int]) -> None:
    """Fixed-capacity shared-buffer GQA: present is emitted at the full ``cap`` capacity with the
    new K/V written in place at the valid-past offset; attention still matches the ORT-CPU reference.
    """
    model, feeds = m.gqa_shared_buffer_model(name, **geom)
    cap = geom["cap"]
    valid = geom["past"] + geom["seq"]
    expected = m.run_cpu(model, feeds)
    actual = m.run_mlx(model, feeds)
    # (a) attention output matches ORT CPU within tolerance.
    np.testing.assert_allclose(actual[0], expected[0], rtol=2e-3, atol=2e-3, err_msg="attn_output")
    # (b) present carries the full buffer capacity, with the valid prefix (incl. the newly written
    #     K/V at the offset) matching the reference.
    for idx in (1, 2):
        assert actual[idx].shape[2] == cap, f"present[{idx}] capacity must equal {cap}"
        np.testing.assert_allclose(
            actual[idx][:, :, :valid, :],
            expected[idx][:, :, :valid, :],
            rtol=2e-3,
            atol=2e-3,
            err_msg=f"present[{idx}] valid prefix",
        )


def _shared_kv_steps(model, feeds, steps):
    session = m._session(model, m.EP_PROVIDERS)
    rng = np.random.default_rng(7)
    step = dict(feeds)
    valid = int(feeds["total_sequence_length"][0])
    outputs = []
    for _ in range(steps):
        for name in ("query", "key", "value"):
            step[name] = rng.standard_normal(feeds[name].shape).astype(np.float32)
        step["seqlens_k"] = np.full_like(feeds["seqlens_k"], valid - 1)
        step["total_sequence_length"] = np.array([valid], dtype=np.int32)
        attn, step["past_key"], step["past_value"] = session.run(None, step)
        outputs.append(attn)
        valid += feeds["query"].shape[1]
    return outputs + [step["past_key"], step["past_value"]]


@pytest.mark.parametrize("seq", [1, 3])
def test_gqa_shared_buffer_valid_prefix(seq, monkeypatch):
    """Valid-prefix KV attention matches the full-capacity path bitwise across decode steps,
    preserves the unwritten tail of the buffer, and handles every kv-head slab."""
    model, feeds = m.gqa_shared_buffer_model(
        f"shared-prefix-{seq}", batch=1, num_heads=4, kv_heads=2, head=16, seq=seq, past=5, cap=40, do_rotary=0
    )
    for name in ("past_key", "past_value"):
        feeds[name][:, :, 5:] = 7.0
    actual = _shared_kv_steps(model, feeds, 4)
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_KV_PREFIX", "1")
    expected = _shared_kv_steps(model, feeds, 4)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want)
    for buffer in actual[-2:]:
        np.testing.assert_array_equal(buffer[:, :, 5 + 4 * seq :], 7.0)


def _gqa_decoder(cap, window=64, broadcast_kv=False, heads=2, kv_heads=2, head=16, elem=None, name=""):
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(3)
    widths = {"eq": heads * head, "ek": kv_heads * head, "ev": kv_heads * head}
    tables = {name: rng.standard_normal((8, width)).astype(np.float32) for name, width in widths.items()}
    nodes = [helper.make_node("Gather", [t, "input_ids"], [t[1]], axis=0) for t in tables]
    kv = ["k", "v"]
    if broadcast_kv:
        # Stride-zero K/V rows: each token's key/value repeats one gathered element.
        nodes.append(helper.make_node("Constant", [], ["one"], value_ints=[0]))
        nodes.append(helper.make_node("Constant", [], ["width"], value_ints=[1, 1, kv_heads * head]))
        for t in kv:
            nodes.append(helper.make_node("Gather", [t, "one"], [f"{t}0"], axis=2))
            nodes.append(helper.make_node("Expand", [f"{t}0", "width"], [f"{t}b"]))
        kv = ["kb", "vb"]
    qkv, attention = ["q", *kv], "attention"
    elem = elem or TensorProto.FLOAT
    if elem != TensorProto.FLOAT:
        # K/V caches stay direct graph I/O in `elem` so the shared-buffer route still applies.
        nodes += [helper.make_node("Cast", [t], [f"{t}_e"], to=elem) for t in qkv]
        qkv, attention = [f"{t}_e" for t in qkv], "attention_e"
    nodes.append(
        helper.make_node(
            "GroupQueryAttention", [*qkv, "pk", "pv", "lengths", "total"],
            [attention, "present_k", "present_v"], name=name, domain="com.microsoft",
            num_heads=heads, kv_num_heads=kv_heads, do_rotary=0, local_window_size=window,
        )
    )
    if elem != TensorProto.FLOAT:
        nodes.append(helper.make_node("Cast", [attention], ["attention"], to=TensorProto.FLOAT))
    cache = [1, kv_heads, cap, head]
    graph = helper.make_graph(
        nodes,
        "shared_kv_decoder",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "s"]),
            helper.make_tensor_value_info("pk", elem, cache),
            helper.make_tensor_value_info("pv", elem, cache),
            helper.make_tensor_value_info("lengths", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("total", TensorProto.INT32, [1]),
        ],
        [
            helper.make_tensor_value_info("attention", TensorProto.FLOAT, [1, "s", heads * head]),
            helper.make_tensor_value_info("present_k", elem, cache),
            helper.make_tensor_value_info("present_v", elem, cache),
        ],
        [numpy_helper.from_array(table, t) for t, table in tables.items()],
    )
    model = helper.make_model(
        graph, ir_version=10,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    return model.SerializeToString()


def _decode_shared_kv(steps=6, cap=40, providers=None, broadcast_kv=False):
    session = m._session(_gqa_decoder(cap, broadcast_kv=broadcast_kv), providers or m.EP_PROVIDERS)
    rng = np.random.default_rng(5)
    pk, pv = (np.full((1, 2, cap, 16), 7.0, np.float32) for _ in range(2))
    pk[:, :, :3], pv[:, :, :3] = rng.standard_normal((2, 1, 2, 3, 16)).astype(np.float32)
    outputs = []
    for valid in range(4, 4 + steps):
        feeds = {
            "input_ids": np.array([[valid % 8]], np.int64),
            "pk": pk,
            "pv": pv,
            "lengths": np.array([valid - 1], np.int32),
            "total": np.array([valid], np.int32),
        }
        attention, pk, pv = session.run(None, feeds)
        outputs.append(attention)
    return outputs + [pk, pv]


def test_gqa_shared_buffer_valid_prefix_compiled(monkeypatch):
    # A prior MLX session made the old causal-masked shapeless trace mask the newest key on replay.
    model, feeds = m.gqa_shared_buffer_model(
        "shared-prefix-warm", batch=1, num_heads=4, kv_heads=2, head=16, seq=1, past=5, cap=40, do_rotary=0
    )
    _shared_kv_steps(model, feeds, 1)
    reference = _decode_shared_kv(providers=["CPUExecutionProvider"])
    actual = _decode_shared_kv()
    for got, want in zip(actual[:-2], reference[:-2], strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_KV_PREFIX", "1")
    expected = _decode_shared_kv()
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want)
    for buffer in actual[-2:]:
        np.testing.assert_array_equal(buffer[:, :, 9:], 7.0)


def _as_float(value):
    """Read an ORT value as FP32; BF16 has no NumPy type, so it is cast by a CPU session."""
    if not isinstance(value, ort.OrtValue):
        return value.astype(np.float32)
    if value.data_type() != "tensor(bfloat16)":
        return value.numpy().astype(np.float32)
    from onnx import TensorProto, helper

    shape = value.shape()
    graph = helper.make_graph(
        [helper.make_node("Cast", ["x"], ["y"], to=TensorProto.FLOAT)], "bf16_to_float",
        [helper.make_tensor_value_info("x", TensorProto.BFLOAT16, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
    )
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 21)])
    return m._session(model.SerializeToString(), ["CPUExecutionProvider"]).run(None, {"x": value})[0]


def _decode_grouped_kv(providers, steps=300, cap=320, head=64, dtype="float32", name="", broadcast_kv=False):
    """Grouped-query decode (6 query heads per KV head) from an empty past across many lengths."""
    from onnx import TensorProto

    elem = {"float32": TensorProto.FLOAT, "float16": TensorProto.FLOAT16, "bfloat16": TensorProto.BFLOAT16}[dtype]
    session = m._session(_gqa_decoder(cap, window=-1, broadcast_kv=broadcast_kv, heads=12, head=head, elem=elem, name=name), providers)
    session.disable_fallback()
    cache = np.full((1, 2, cap, head), 7.0, np.float32)
    if dtype == "bfloat16":
        bits = cache.view(np.uint32) >> 16  # 7.0 is exact in BF16.
        pk = pv = ort.OrtValue.ortvalue_from_numpy_with_onnx_type(bits.astype(np.uint16), elem)
    else:
        pk = pv = ort.OrtValue.ortvalue_from_numpy(cache.astype(dtype))
    outputs = []
    for valid in range(1, steps + 1):
        feeds = {
            "input_ids": ort.OrtValue.ortvalue_from_numpy(np.array([[valid % 8]], np.int64)),
            "pk": pk,
            "pv": pv,
            "lengths": ort.OrtValue.ortvalue_from_numpy(np.array([valid - 1], np.int32)),
            "total": ort.OrtValue.ortvalue_from_numpy(np.array([valid], np.int32)),
        }
        attention, pk, pv = session.run_with_ort_values(None, feeds)
        outputs.append(attention.numpy())
    return outputs + [_as_float(pk), _as_float(pv)]


def test_gqa_shared_buffer_fused_decode_attention(monkeypatch):
    """The fused past-plus-new-row decode kernel matches CPU and the concat+SDPA route from an empty
    past through multi-row kernel blocks, and leaves the unwritten buffer tail intact."""
    actual = _decode_grouped_kv(m.EP_PROVIDERS)
    reference = _decode_grouped_kv(["CPUExecutionProvider"])
    for got, want in zip(actual[:-2], reference[:-2], strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)
    for got, want in zip(actual[-2:], reference[-2:], strict=True):
        np.testing.assert_allclose(got[:, :, :300], want[:, :, :300], rtol=1e-6, atol=1e-6)
    for buffer in actual[-2:]:
        np.testing.assert_array_equal(buffer[:, :, 300:], 7.0)
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_DECODE_ATTENTION", "1")
    concat = _decode_grouped_kv(m.EP_PROVIDERS)
    for got, want in zip(actual, concat, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


_FUSED_DECODE_CASES = [
    ("float16", 32, False), ("float16", 96, False), ("bfloat16", 64, False), ("bfloat16", 256, False),
    ("float32", 256, False), ("float32", 64, True),
]


@pytest.mark.parametrize(("dtype", "head", "broadcast_kv"), _FUSED_DECODE_CASES)
def test_gqa_fused_decode_attention_dtypes_and_widths(monkeypatch, dtype, head, broadcast_kv):
    """Reduced-precision kernels, other merge layouts and stride-zero new K/V rows match the
    concat+SDPA route."""
    name = f"fused_{dtype}_{head}" + ("_broadcast" if broadcast_kv else "")
    run = dict(steps=150, cap=160, head=head, dtype=dtype, name=name, broadcast_kv=broadcast_kv)
    actual = _decode_grouped_kv(m.EP_PROVIDERS, **run)
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_DECODE_ATTENTION", "1")
    concat = _decode_grouped_kv(m.EP_PROVIDERS, **run)
    tolerance = {"float32": 1e-5, "float16": 2e-3, "bfloat16": 2e-2}[dtype]
    for got, want in zip(actual[:-2], concat[:-2], strict=True):
        np.testing.assert_allclose(got, want, rtol=tolerance, atol=tolerance)
    for got, want in zip(actual[-2:], concat[-2:], strict=True):
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(got[:, :, 150:], 7.0)


def test_gqa_shared_buffer_fused_decode_attention_is_compiled(tmp_path):
    trace = tmp_path / "fused_decode_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_gqa_shared_buffer_fused_decode_attention",
         f"{Path(__file__)}::test_gqa_fused_decode_attention_dtypes_and_widths", "-q", "-p", "no:cacheprovider"],
        check=True, timeout=300, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace)},
    )
    events = json.loads(trace.read_text())
    kernels = [event["args"].get("kernel") for event in events if event.get("name") == "GroupQueryAttention"]
    assert "onnxruntime_mlx_decode_attention" in kernels, kernels
    fused = {
        event["args"].get("node") for event in events
        if event.get("args", {}).get("kernel") == "onnxruntime_mlx_decode_attention"
    }
    expected = {f"fused_{d}_{h}" + ("_broadcast" if b else "") for d, h, b in _FUSED_DECODE_CASES}
    assert expected <= fused, fused
    paths = [event["args"]["path"] for event in events if event.get("cat") == "ep.path"]
    assert paths.count("decode") >= 500, paths.count("decode")


def _prefill_shared_kv(providers=None, chunk=3, chunks=3, cap=40):
    session = m._session(_gqa_decoder(cap), providers or m.EP_PROVIDERS)
    pk, pv = (np.full((1, 2, cap, 16), 7.0, np.float32) for _ in range(2))
    outputs = []
    for index in range(chunks):
        total = (index + 1) * chunk
        feeds = {
            "input_ids": (np.arange(total - chunk, total, dtype=np.int64) % 8)[None],
            "pk": pk,
            "pv": pv,
            "lengths": np.array([total - 1], np.int32),
            "total": np.array([total], np.int32),
        }
        attention, pk, pv = session.run(None, feeds)
        outputs.append(attention)
    return outputs + [pk, pv]


def test_gqa_shared_buffer_chunked_prefill_valid_prefix():
    """Equal-size prefill chunks at different valid pasts each attend their own valid prefix."""
    reference = _prefill_shared_kv(providers=["CPUExecutionProvider"])
    actual = _prefill_shared_kv()
    for got, want in zip(actual[:-2], reference[:-2], strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    for got, want in zip(actual[-2:], reference[-2:], strict=True):
        np.testing.assert_allclose(got[:, :, :9], want[:, :, :9], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(("dtype", "elem"), [(np.float32, DT.FLOAT), (np.float64, DT.DOUBLE)])
def test_session_runs_only_on_a_thread_other_than_its_creator(dtype, elem):
    """MLX default GPU/CPU streams are thread-local; a run thread must not reuse the creator's."""
    a = (np.arange(128).reshape(2, 64) / 128).astype(dtype)
    b = (np.arange(4096).reshape(64, 64) / 4096).astype(dtype)
    a_in = m.tensor("a", elem, [2, 64])
    b_in = m.tensor("b", elem, [64, 64])
    b_in.const_value = ir.tensor(b)
    y = m.tensor("y", elem, [2, 64])
    graph = ir.Graph(
        [a_in], [y], nodes=[ir.node("MatMul", [a_in, b_in], outputs=[y])],
        initializers=[b_in], opset_imports={"": 24}, name="thread_matmul",
    )
    model = ir.to_proto(ir.Model(graph, ir_version=11)).SerializeToString()
    session = m._session(model, ["MLXExecutionProvider"])
    session.disable_fallback()  # otherwise run() silently retries an EP failure on CPU
    with ThreadPoolExecutor(max_workers=1) as pool:
        (actual,) = pool.submit(session.run, None, {"a": a}).result()
    np.testing.assert_allclose(actual, a @ b, rtol=1e-6)


def test_gqa_shared_buffer_valid_prefix_broadcast_rows(monkeypatch):
    """Stride-zero new K/V rows are written to the cache as dense rows."""
    reference = _decode_shared_kv(providers=["CPUExecutionProvider"], broadcast_kv=True)
    actual = _decode_shared_kv(broadcast_kv=True)
    for got, want in zip(actual[:-2], reference[:-2], strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_KV_PREFIX", "1")
    expected = _decode_shared_kv(broadcast_kv=True)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_gqa_shared_buffer_valid_prefix_uses_compiled_decode(tmp_path):
    trace = tmp_path / "shared_kv_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_gqa_shared_buffer_valid_prefix_compiled", "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace)},
    )
    paths = [event["args"]["path"] for event in json.loads(trace.read_text()) if event.get("cat") == "ep.path"]
    assert paths.count("decode") >= 8, paths


def _bound_kv_decode(providers, cap=512):
    """Decode in place over caller-owned page-aligned K/V buffers bound through IOBinding, like
    GenAI's shared past/present buffers. Covers a buffer reused across tokens, an interior page and
    then the whole range remapped at the same addresses with new contents, and two caches
    alternating on one session."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    shape, nbytes = (1, 2, cap, 16), 2 * cap * 16 * 4
    map_fixed = 0x10

    def mapped(seed, at=None):
        flags = 0x1000 | 0x2 | (map_fixed if at else 0)  # MAP_ANON | MAP_PRIVATE
        if at:
            assert libc.munmap(ctypes.c_void_p(at), ctypes.c_size_t(2 * nbytes)) == 0
        address = libc.mmap(at, 2 * nbytes, 0x3, flags, -1, 0)
        assert address not in (None, ctypes.c_void_p(-1).value) and (at is None or address == at)
        caches = np.ctypeslib.as_array((ctypes.c_float * (2 * nbytes // 4)).from_address(address))
        caches = caches.reshape(2, *shape)
        caches[...] = 7.0
        caches[:, :, :, :3] = np.random.default_rng(seed).standard_normal((2, 1, 2, 3, 16))
        return address, caches

    session = m._session(_gqa_decoder(cap), providers)
    session.disable_fallback()
    binding = session.io_binding()

    def step(address, valid):
        binding.clear_binding_inputs()
        binding.clear_binding_outputs()
        binding.bind_output("attention", "cpu")
        binding.bind_cpu_input("input_ids", np.array([[valid % 8]], np.int64))
        binding.bind_cpu_input("lengths", np.array([valid - 1], np.int32))
        binding.bind_cpu_input("total", np.array([valid], np.int32))
        for index, (src, dst) in enumerate((("pk", "present_k"), ("pv", "present_v"))):
            pointer = address + index * nbytes
            binding.bind_input(src, "cpu", 0, np.float32, shape, pointer)
            binding.bind_output(dst, "cpu", 0, np.float32, shape, pointer)
        session.run_with_iobinding(binding)
        return binding.copy_outputs_to_cpu()[0]

    def remap_page(address, seed):
        """Replace one page of K head 1 (rows 0..255) with a fresh mapping holding new rows."""
        page = address + nbytes // 2
        saved = ctypes.string_at(page, 16384)
        assert libc.munmap(ctypes.c_void_p(page), ctypes.c_size_t(16384)) == 0
        assert libc.mmap(page, 16384, 0x3, 0x1000 | 0x2 | map_fixed, -1, 0) == page
        ctypes.memmove(page, saved, 16384)
        a_caches[0, 0, 1, :10] = np.random.default_rng(seed).standard_normal((10, 16))

    outputs = []
    a, a_caches = mapped(1)
    outputs += [step(a, valid) for valid in range(4, 10)]
    remap_page(a, 4)
    outputs += [step(a, valid) for valid in range(10, 14)]
    a, a_caches = mapped(2, at=a)
    outputs += [step(a, valid) for valid in range(4, 8)]
    b, b_caches = mapped(3)
    outputs += [step(address, valid) for valid in range(8, 12) for address in (a, b)]
    outputs += [a_caches[:, :, :, :12].copy(), b_caches[:, :, :, :12].copy()]
    return outputs


def test_gqa_shared_buffer_in_place_wraps_follow_buffer_identity():
    """Whole-buffer wraps reused across decode tokens must never read pages that no longer back
    the bound address, and alternating caches must each read their own contents."""
    reference = _bound_kv_decode(["CPUExecutionProvider"])
    actual = _bound_kv_decode(m.EP_PROVIDERS)
    for got, want in zip(actual, reference, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_gqa_shared_buffer_in_place_decode_reuses_wraps(tmp_path):
    """Compiled decode reuses whole-buffer wraps, re-wraps only replaced buffers, and keeps
    alternating caches on per-token wraps."""
    trace = tmp_path / "kv_wrap_trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_gqa_shared_buffer_in_place_wraps_follow_buffer_identity",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace)},
    )
    events = json.loads(trace.read_text())
    paths = [e["args"]["path"] for e in events if e.get("cat") == "ep.path"]
    assert paths.count("decode") == 22, paths
    modes = [e["args"]["mode"] for e in events if e.get("cat") == "ep.kv_wrap"]
    # K and V per token: wrap on the second sighting, re-wrap K after its interior page and both
    # after the whole range are replaced, and stay per-token while two caches alternate.
    assert {mode: modes.count(mode) for mode in set(modes)} == {
        "created": 5, "reused": 23, "per_token": 16,
    }, modes


def _mixed_kv_decoder(cap):
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(4)
    tables = {name: rng.standard_normal((8, 32)).astype(np.float32) for name in ("eq", "ek", "ev")}
    nodes = [helper.make_node("Gather", [t, "input_ids"], [t[1]], axis=0) for t in tables]
    for i in range(2):
        nodes.append(
            helper.make_node(
                "GroupQueryAttention", ["q", "k", "v", f"pk{i}", f"pv{i}", "lengths", "total"],
                [f"attention{i}", f"present_k{i}", f"present_v{i}"], domain="com.microsoft",
                num_heads=2, kv_num_heads=2, do_rotary=0,
            )
        )
    caches = ([1, 2, cap, 16], [1, 2, "past", 16])
    present = ([1, 2, cap, 16], [1, 2, "total", 16])
    graph = helper.make_graph(
        nodes,
        "mixed_kv_decoder",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 1])]
        + [
            helper.make_tensor_value_info(f"p{kv}{i}", TensorProto.FLOAT, caches[i])
            for i in range(2) for kv in "kv"
        ]
        + [
            helper.make_tensor_value_info("lengths", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("total", TensorProto.INT32, [1]),
        ],
        [helper.make_tensor_value_info(f"attention{i}", TensorProto.FLOAT, [1, 1, 32]) for i in range(2)]
        + [
            helper.make_tensor_value_info(f"present_{kv}{i}", TensorProto.FLOAT, present[i])
            for i in range(2) for kv in "kv"
        ],
        [numpy_helper.from_array(table, name) for name, table in tables.items()],
    )
    model = helper.make_model(
        graph, ir_version=10,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    return model.SerializeToString()


def _decode_mixed_kv(providers, cap=40):
    session = m._session(_mixed_kv_decoder(cap), providers)
    shared = [np.zeros((1, 2, cap, 16), np.float32) for _ in range(2)]
    growing = [np.zeros((1, 2, 3, 16), np.float32) for _ in range(2)]
    outputs = []
    for valid in range(4, 10):
        feeds = {
            "input_ids": np.array([[valid % 8]], np.int64),
            "pk0": shared[0], "pv0": shared[1], "pk1": growing[0], "pv1": growing[1],
            "lengths": np.array([valid - 1], np.int32),
            "total": np.array([valid], np.int32),
        }
        a0, a1, *shared, growing[0], growing[1] = session.run(None, feeds)
        outputs += [a0, a1]
    return outputs + shared + growing


def test_gqa_mixed_shared_and_growing_caches():
    """One partition mixing fixed-capacity and growing caches keeps each contract's present shape."""
    expected = _decode_mixed_kv(["CPUExecutionProvider"])
    actual = _decode_mixed_kv(m.EP_PROVIDERS)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_gqa_shared_buffer_valid_prefix_releases_stale_cache():
    """Growing valid-prefix transients outgrow MLX's cache reuse window; crossing a size class
    must release the stranded buffers instead of accumulating them."""
    import ctypes

    api = ctypes.CDLL(os.environ["ONNXRUNTIME_MLX_EP_LIB"])
    api.mlx_get_cache_memory.argtypes = [ctypes.POINTER(ctypes.c_size_t)]

    def cache():
        value = ctypes.c_size_t()
        assert api.mlx_get_cache_memory(ctypes.byref(value)) == 0
        return value.value

    cap = 600
    session = m._session(_gqa_decoder(cap, window=-1), m.EP_PROVIDERS)
    pk, pv = (np.zeros((1, 2, cap, 16), np.float32) for _ in range(2))
    samples = {}
    for valid in range(4, 560):
        feeds = {
            "input_ids": np.array([[valid % 8]], np.int64),
            "pk": pk,
            "pv": pv,
            "lengths": np.array([valid - 1], np.int32),
            "total": np.array([valid], np.int32),
        }
        _, pk, pv = session.run(None, feeds)
        samples[valid] = cache()
    # 128 prefix bytes per token: the 32 KiB size class moves again at a 512-token past.
    assert samples[513] < samples[512] / 4, samples


@pytest.mark.parametrize(
    "name,geom",
    [
        (
            "sliding-decode",
            dict(
                batch=1,
                num_heads=4,
                kv_heads=2,
                head=16,
                seq=1,
                past=8,
                cap=5,
                do_rotary=0,
                sliding_window=1,
                local_window=3,
            ),
        ),
        (
            "sliding-chunk-staging",
            dict(
                batch=1,
                num_heads=4,
                kv_heads=2,
                head=16,
                seq=3,
                past=5,
                cap=5,
                do_rotary=0,
                sliding_window=1,
                local_window=4,
            ),
        ),
        (
            "sliding-batched-rope",
            dict(
                batch=2,
                num_heads=4,
                kv_heads=2,
                head=16,
                seq=1,
                past=7,
                cap=6,
                do_rotary=1,
                sliding_window=1,
                local_window=4,
            ),
        ),
    ],
)
def test_gqa_sliding_window_cache(name: str, geom: dict[str, int]) -> None:
    model, feeds = m.gqa_shared_buffer_model(name, **geom)
    expected = m.run_cpu(model, feeds)
    m.assert_mlx_claims(model, feeds)
    actual = m.run_mlx(model, feeds)
    np.testing.assert_allclose(actual[0], expected[0], rtol=3e-3, atol=3e-3)
    gap = geom["cap"] - geom["local_window"] + 1
    total = geom["past"] + geom["seq"]
    end = (
        total
        if total <= geom["cap"]
        else total - gap * ((total - geom["cap"] + gap - 1) // gap)
    )
    for index in (1, 2):
        np.testing.assert_allclose(
            actual[index][:, :, :end],
            expected[index][:, :, :end],
            rtol=3e-3,
            atol=3e-3,
        )


def test_gqa_bf16() -> None:
    model, reference, feeds = m.bf16_gqa_model(
        "bf16-decode-h64",
        batch=1,
        num_heads=14,
        kv_heads=2,
        head=64,
        seq=1,
        past=8,
        do_rotary=1,
    )
    expected = m.run_cpu(reference, feeds)
    m.assert_matches_ref(model, feeds, expected, rtol=2e-2, atol=2e-2)


# --- dtype-generic fp16 (vs ORT CPU) ------------------------------------------------------------
def _fp16_mul() -> tuple[bytes, dict[str, np.ndarray]]:
    return (
        m.make_model(
            "Mul",
            [m.tensor("a", DT.FLOAT16, [2, 3]), m.tensor("b", DT.FLOAT16, [3])],
            [m.tensor("out", DT.FLOAT16, [2, 3])],
        ),
        {"a": RA.astype(F16), "b": RB.astype(F16)},
    )


def _fp16_sub() -> tuple[bytes, dict[str, np.ndarray]]:
    return (
        m.make_model(
            "Sub",
            [m.tensor("a", DT.FLOAT16, [2, 3]), m.tensor("b", DT.FLOAT16, [3])],
            [m.tensor("out", DT.FLOAT16, [2, 3])],
        ),
        {"a": RA.astype(F16), "b": RB.astype(F16)},
    )


def _fp16_sigmoid() -> tuple[bytes, dict[str, np.ndarray]]:
    return (
        m.make_model(
            "Sigmoid", [m.tensor("x", DT.FLOAT16, [2, 5])], [m.tensor("out", DT.FLOAT16, [2, 5])]
        ),
        {"x": RX.astype(F16)},
    )


def _fp16_softmax() -> tuple[bytes, dict[str, np.ndarray]]:
    return (
        m.make_model(
            "Softmax",
            [m.tensor("x", DT.FLOAT16, [2, 5])],
            [m.tensor("out", DT.FLOAT16, [2, 5])],
            attributes={"axis": -1},
        ),
        {"x": RX.astype(F16)},
    )


def _fp16_rmsnorm() -> tuple[bytes, dict[str, np.ndarray]]:
    return (
        m.make_model(
            "RMSNormalization",
            [m.tensor("x", DT.FLOAT16, [1, 4, 8]), m.tensor("scale", DT.FLOAT16, [8])],
            [m.tensor("out", DT.FLOAT16, [1, 4, 8])],
            attributes={"axis": -1, "epsilon": 1e-6},
        ),
        {"x": RMS_X.astype(F16), "scale": RMS_G.astype(F16)},
    )


@pytest.mark.parametrize(
    "builder,rtol,atol",
    [
        (_fp16_mul, 2e-3, 2e-3),
        (_fp16_sub, 2e-3, 2e-3),
        (_fp16_sigmoid, 2e-3, 2e-3),
        (_fp16_softmax, 2e-3, 2e-3),
        (_fp16_rmsnorm, 3e-3, 3e-3),
    ],
    ids=["Mul", "Sub", "Sigmoid", "Softmax", "RMSNormalization"],
)
def test_dtype_fp16(builder, rtol: float, atol: float) -> None:
    model, feeds = builder()
    m.assert_matches_cpu(model, feeds, rtol=rtol, atol=atol)


# --- dtype-generic bf16 (MLX bf16 interior vs numpy fp32 reference) ------------------------------
def _bf16_cases() -> list[tuple[str, bytes, dict[str, np.ndarray], list[np.ndarray]]]:
    return [
        (
            "Add",
            m.bf16_interior_model("Add", [("a", [2, 3]), ("b", [2, 3])], [2, 3]),
            {"a": RA, "b": RA * 0.5},
            [RA + RA * 0.5],
        ),
        (
            "Mul",
            m.bf16_interior_model("Mul", [("a", [2, 3]), ("b", [3])], [2, 3]),
            {"a": RA, "b": RB},
            [RA * RB],
        ),
        (
            "Sub",
            m.bf16_interior_model("Sub", [("a", [2, 3]), ("b", [3])], [2, 3]),
            {"a": RA, "b": RB},
            [RA - RB],
        ),
        (
            "Sigmoid",
            m.bf16_interior_model("Sigmoid", [("x", [2, 5])], [2, 5]),
            {"x": RX},
            [1.0 / (1.0 + np.exp(-RX))],
        ),
        (
            "Softmax",
            m.bf16_interior_model("Softmax", [("x", [2, 5])], [2, 5], attributes={"axis": -1}),
            {"x": RX},
            [m.np_softmax(RX)],
        ),
        (
            "RMSNormalization",
            m.bf16_interior_model(
                "RMSNormalization",
                [("x", [1, 4, 8]), ("scale", [8])],
                [1, 4, 8],
                attributes={"axis": -1, "epsilon": 1e-6},
            ),
            {"x": RMS_X, "scale": RMS_G},
            [m.np_rms_norm(RMS_X, RMS_G)],
        ),
        (
            "Cast-roundtrip",
            m.bf16_interior_model("Add", [("a", [2, 3]), ("b", [2, 3])], [2, 3]),
            {"a": RA, "b": np.zeros_like(RA)},
            [RA],
        ),
    ]


BF16_CASES = _bf16_cases()


@pytest.mark.parametrize(
    "model,feeds,expected",
    [(c[1], c[2], c[3]) for c in BF16_CASES],
    ids=[c[0] for c in BF16_CASES],
)
def test_dtype_bf16(
    model: bytes, feeds: dict[str, np.ndarray], expected: list[np.ndarray]
) -> None:
    m.assert_matches_ref(model, feeds, expected, rtol=BF_RTOL, atol=BF_ATOL)
