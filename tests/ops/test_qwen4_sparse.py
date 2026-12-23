"""GPU reference checks for Qwen4's packed QSA operators."""

import math
import os

import numpy as np
import onnx_ir as ir
import onnxruntime as ort
import pytest

import _models as m


def _session(op, inputs, outputs, attrs):
    graph = ir.Graph(
        [v for v in inputs if v.name],
        [v for v in outputs if v.name],
        nodes=[
            ir.node(
                op, inputs, outputs=outputs, attributes=attrs, domain="com.microsoft"
            )
        ],
        opset_imports={"": 22, "com.microsoft": 1},
        name=op,
    )
    model = ir.to_proto(ir.Model(graph, ir_version=11)).SerializeToString()
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return ort.InferenceSession(model, options, providers=["MLXExecutionProvider"])


def _input(name, value):
    return m.tensor(name, ir.tensor(value).dtype, list(value.shape))


def test_packed_qsa_state_capture_and_tied_selection():
    rng = np.random.default_rng(42)
    old, ratio, capacity, budget, head = 5, 2, 6, 4, 4
    queries = rng.normal(size=(4, 2, head)).astype(np.float32)
    queries[-1] = 0  # Three or more visible blocks with equal scores.
    keys = rng.normal(size=(4, head)).astype(np.float32)
    initial = rng.normal(size=(1, capacity, head)).astype(np.float32)
    buffer = rng.normal(size=(1, 2 * ratio - 1, head)).astype(np.float32)
    angle = np.arange(16, dtype=np.float32) * np.float32(0.31)
    cos = np.stack((np.cos(angle),) * 2, axis=-1)[None, :]
    sin = np.stack((np.sin(angle),) * 2, axis=-1)[None, :]
    q_weight = np.array([1.0, 0.8, 1.2, 0.6], dtype=np.float32)
    k_weight = q_weight[::-1].copy()
    feeds = dict(
        query=queries.reshape(4, -1),
        key=keys,
        qnorm=q_weight,
        knorm=k_weight,
        cos=cos,
        sin=sin,
        cum=np.array([0, 4], np.int32),
        past=np.array([old], np.int32),
        state=initial,
        buffer=buffer,
        lengths=np.array([[2, 1]], np.int32),
        count=np.array([3], np.int32),
        active=np.array([1], np.int32),
    )
    inputs = [
        _input(name, feeds[name]) if name else ir.Value(name="")
        for name in (
            "query",
            "key",
            "qnorm",
            "knorm",
            "cos",
            "sin",
            "cum",
            "past",
            "",
            "",
            "",
            "",
            "state",
            "buffer",
            "",
            "lengths",
            "count",
            "active",
        )
    ]
    outputs = [
        m.tensor("indices", ir.DataType.INT32, [4, budget + ratio - 1]),
        m.tensor("counts", ir.DataType.INT32, [4]),
        _input("present", initial),
        _input("tail", buffer),
        ir.Value(name=""),
        _input("new_lengths", feeds["lengths"]),
        m.tensor("capture", ir.DataType.FLOAT, [1, 4, head]),
    ]
    attrs = dict(
        policy_mode="qsa",
        compress_ratio=ratio,
        state_capacity=capacity,
        token_budget=budget,
        state_update_capacity=4,
        epsilon=1e-6,
    )
    session = _session("PackedSparseAttentionIndexer", inputs, outputs, attrs)
    ids, counts, state, tail, lengths, captured = session.run(None, feeds)

    def normalized_rope(x, weight, position):
        x = x.astype(np.float64)
        y = x * weight / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
        first, second = y[..., 0].copy(), y[..., 1].copy()
        y[..., 0] = first * cos[0, position, 0] - second * sin[0, position, 0]
        y[..., 1] = second * cos[0, position, 1] + first * sin[0, position, 1]
        return y

    pending = np.concatenate((buffer[0, :1], keys), axis=0)
    expected_state = initial.copy()
    expected_state[0, 2:4] = [
        normalized_rope(pending[:2].mean(axis=0), k_weight, 4),
        normalized_rope(pending[2:4].mean(axis=0), k_weight, 6),
    ]
    expected_capture = np.stack(
        (expected_state[0, 2], keys[1], expected_state[0, 3], np.zeros(head))
    )
    np.testing.assert_allclose(state, expected_state, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(tail[0, 0], keys[-1])
    np.testing.assert_array_equal(tail[0, 1:], buffer[0, 1:])
    np.testing.assert_array_equal(lengths, [[4, 1]])
    np.testing.assert_allclose(captured[0], expected_capture, rtol=2e-6, atol=2e-6)

    def check_selection(position, history, ids, counts):
        for row, query in enumerate(queries):
            pos = position + row
            visible, remaining = divmod(pos + 1, ratio)
            q = normalized_rope(query, q_weight, pos)
            scores = np.maximum(q @ history[0, :visible].T, 0).sum(axis=0)
            order = np.argsort(-scores, kind="stable")[: budget // ratio]
            selected = [ratio * block + i for block in order for i in range(ratio)]
            selected.extend(range(visible * ratio, visible * ratio + remaining))
            assert counts[row] == len(selected)
            np.testing.assert_array_equal(ids[row, : len(selected)], selected)
            np.testing.assert_array_equal(ids[row, len(selected) :], -1)

    check_selection(old, expected_state, ids, counts)

    # Commit only two captured rows (one block closure, then a raw tail).
    replay_state, replay_tail = initial.copy(), buffer.copy()
    replay_state[0, 2] = captured[0, 0]
    replay_tail[0, 0] = captured[0, 1]
    resumed_at = old + 2
    replay = dict(
        feeds,
        state=replay_state,
        buffer=replay_tail,
        past=np.array([resumed_at], np.int32),
        lengths=np.array([[3, 1]], np.int32),
        active=np.array([0], np.int32),
    )
    ids, counts, state, tail, lengths, captured = session.run(None, replay)
    expected_replay = replay_state.copy()
    expected_replay[0, 3:5] = [
        normalized_rope((keys[1] + keys[0]) / 2, k_weight, 6),
        normalized_rope((keys[1] + keys[2]) / 2, k_weight, 8),
    ]
    np.testing.assert_allclose(state, expected_replay, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(tail[0, 0], keys[-1])
    np.testing.assert_array_equal(lengths, [[5, 1]])
    np.testing.assert_array_equal(captured, np.zeros_like(captured))
    check_selection(resumed_at, expected_replay, ids, counts)


def test_sparse_paged_attention_mask_and_cache_across_page_boundary():
    rng = np.random.default_rng(56)
    head, heads, block = 32, 2, 16
    q = rng.normal(size=(3, heads * head)).astype(np.float16)
    k = rng.normal(size=(3, head)).astype(np.float16)
    v = rng.normal(size=(3, head)).astype(np.float16)
    kc = rng.normal(size=(2, block, 1, head)).astype(np.float16)
    vc = rng.normal(size=kc.shape).astype(np.float16)
    ids = np.array([[14, 15, 16, -1], [1, 16, 16, 18], [-1, 99, 3, 5]], dtype=np.int32)
    counts = np.array([4, 3, 2], dtype=np.int32)
    feeds = dict(
        q=q,
        k=k,
        v=v,
        kc=kc,
        vc=vc,
        cum=np.array([0, 3], np.int32),
        past=np.array([15], np.int32),
        table=np.array([[1, 0]], np.int32),
        ids=ids,
        counts=counts,
        cos=np.ones((32, head // 2), dtype=np.float16),
        sin=np.zeros((32, head // 2), dtype=np.float16),
        metadata=np.array([3, 0, 4, 0, 4], dtype=np.int32),
    )
    inputs = [
        _input(name, feeds[name]) if name else ir.Value(name="")
        for name in (
            "q",
            "k",
            "v",
            "kc",
            "vc",
            "cum",
            "past",
            "table",
            "",
            "ids",
            "counts",
            "",
            "",
            "",
            "cos",
            "sin",
            "",
            "",
            "",
            "",
            "",
            "metadata",
        )
    ]
    outputs = [_input("out", q), _input("present_k", kc), _input("present_v", vc)]
    attrs = dict(
        num_heads=heads,
        kv_num_heads=1,
        attention_mode="selected_only",
        selected_kv_source="main",
        is_causal=1,
        do_rotary=1,
        local_window_size=2,
    )
    expected_k, expected_v = kc.copy(), vc.copy()
    session = _session("SparsePagedAttention", inputs, outputs, attrs)
    output, present_k, present_v = session.run(None, feeds)

    for i, position in enumerate(range(15, 18)):
        page, slot = divmod(position, block)
        expected_k[1 - page, slot, 0] = k[i]
        expected_v[1 - page, slot, 0] = v[i]
    np.testing.assert_array_equal(present_k, expected_k)
    np.testing.assert_array_equal(present_v, expected_v)
    expected = np.zeros_like(q)
    flat_k = expected_k[::-1].reshape(-1, head).astype(np.float64)
    flat_v = expected_v[::-1].reshape(-1, head).astype(np.float64)
    for i in range(len(q)):
        selected = [j for j in ids[i, : counts[i]] if 0 <= j <= 15 + i]
        if selected:
            scores = q[i].reshape(heads, head) @ flat_k[selected].T / math.sqrt(head)
            exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
            expected[i] = (
                (exp / exp.sum(axis=-1, keepdims=True)) @ flat_v[selected]
            ).reshape(-1)
    np.testing.assert_allclose(output, expected, rtol=3e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_engram_gate_norm_uses_rounded_value(dtype):
    rng = np.random.default_rng(16)
    shape = (2, 3, 4, 32)
    feeds = {
        name: rng.normal(size=dims).astype(dtype)
        for name, dims in (
            ("key", shape),
            ("query", shape),
            ("value", (2, 3, 32)),
            ("key_scale", (4, 32)),
            ("query_scale", (4, 32)),
            ("conv_scale", (4, 32)),
        )
    }
    feeds["key"][0, 0] = 0
    inputs = [_input(name, data) for name, data in feeds.items()]
    outputs = [_input(name, feeds["key"]) for name in ("gated", "normed")]
    eps = 1e-6
    session = _session("EngramGate", inputs, outputs, {"epsilon": eps})
    gated, normed = session.run(None, feeds)

    def norm(x, scale):
        x = x.astype(np.float64)
        return x * scale / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

    dot = (
        norm(feeds["key"], feeds["key_scale"])
        * norm(feeds["query"], feeds["query_scale"])
    ).sum(axis=-1, keepdims=True) / math.sqrt(shape[-1])
    gate = 1 / (1 + np.exp(-np.sign(dot) * np.sqrt(np.maximum(np.abs(dot), 1e-6))))
    expected_gated = (gate * feeds["value"][:, :, None]).astype(dtype)
    expected_normed = norm(expected_gated, feeds["conv_scale"]).astype(dtype)
    atol = 2e-3 if dtype == np.float16 else 1e-6
    np.testing.assert_allclose(gated, expected_gated, atol=atol, rtol=atol)
    np.testing.assert_allclose(normed, expected_normed, atol=atol, rtol=atol)
    np.testing.assert_array_equal(gated[0, 0, 0], feeds["value"][0, 0] * 0.5)


def test_packed_qsa_explicit_scale_zero_and_capacity_overflow():
    rng = np.random.default_rng(77)
    ratio, capacity, budget, head = 2, 4, 2, 4
    # Request 0: past=4, rows=6 -> total=10 -> blocks=5 > capacity=4 (overflows).
    # Request 1: past=4, rows=2 -> total=6 -> blocks=3 <= capacity=4 (healthy, 3 blocks > budget/ratio=1).
    queries = rng.normal(size=(8, 2, head)).astype(np.float32)
    keys = rng.normal(size=(8, head)).astype(np.float32)
    initial = rng.normal(size=(2, capacity, head)).astype(np.float32)
    # Give block 1 in request 1 a much stronger score than block 0 under non-zero scale.
    initial[1, 0] = -10.0
    initial[1, 1] = 10.0
    queries[6:] = 1.0
    buffer = rng.normal(size=(2, 2 * ratio - 1, head)).astype(np.float32)
    angle = np.arange(16, dtype=np.float32) * np.float32(0.25)
    cos = np.stack((np.cos(angle),) * 2, axis=-1)
    sin = np.stack((np.sin(angle),) * 2, axis=-1)
    q_weight = np.ones((head,), dtype=np.float32)
    k_weight = np.ones((head,), dtype=np.float32)
    feeds = dict(
        query=queries.reshape(8, -1),
        key=keys,
        qnorm=q_weight,
        knorm=k_weight,
        cos=cos,
        sin=sin,
        cum=np.array([0, 6, 8], np.int32),
        past=np.array([4, 4], np.int32),
        state=initial,
        buffer=buffer,
        lengths=np.array([[2, 0], [2, 0]], np.int32),
    )

    def _io():
        ins = [
            _input(name, feeds[name]) if name else ir.Value(name="")
            for name in (
                "query",
                "key",
                "qnorm",
                "knorm",
                "cos",
                "sin",
                "cum",
                "past",
                "",
                "",
                "",
                "",
                "state",
                "buffer",
                "",
                "lengths",
            )
        ]
        outs = [
            m.tensor("indices", ir.DataType.INT32, [8, budget + ratio - 1]),
            m.tensor("counts", ir.DataType.INT32, [8]),
            _input("present", initial),
            _input("tail", buffer),
            ir.Value(name=""),
            _input("new_lengths", feeds["lengths"]),
        ]
        return ins, outs

    base_attrs = dict(
        policy_mode="qsa",
        compress_ratio=ratio,
        state_capacity=capacity,
        token_budget=budget,
        epsilon=1e-6,
    )
    s_default = _session("PackedSparseAttentionIndexer", *_io(), base_attrs)
    s_zero = _session(
        "PackedSparseAttentionIndexer", *_io(), {**base_attrs, "scale": 0.0}
    )
    ids_default, counts_default, *_ = s_default.run(None, feeds)
    ids, counts, state, tail, lengths = s_zero.run(None, feeds)
    # Request 0 overflowed: empty selection, state/tail/lengths unchanged.
    np.testing.assert_array_equal(ids[:6], -1)
    np.testing.assert_array_equal(counts[:6], 0)
    np.testing.assert_array_equal(state[0], initial[0])
    np.testing.assert_array_equal(tail[0], buffer[0])
    np.testing.assert_array_equal(lengths[0], [2, 0])
    # Request 1 succeeded: explicit scale=0.0 zeroes all scores so index-order tie-breaking
    # selects block 0 (tokens 0, 1), whereas omitted scale defaults to 1/sqrt(head) and picks
    # the higher-scoring block 1 (tokens 2, 3).
    assert np.all(counts[6:] > 0)
    np.testing.assert_array_equal(lengths[1], [3, 0])
    np.testing.assert_array_equal(ids[6, :2], [0, 1])
    np.testing.assert_array_equal(ids_default[6, :2], [2, 3])


def test_sparse_paged_attention_sparse_gather_path():
    rng = np.random.default_rng(91)
    head, heads, kv_heads, block = 32, 4, 2, 16
    # visible_total = 48 + 3 = 51 > 4 * capacity (16), exercising the O(budget) sparse gather path.
    q = rng.normal(size=(3, heads * head)).astype(np.float16)
    k = rng.normal(size=(3, kv_heads * head)).astype(np.float16)
    v = rng.normal(size=(3, kv_heads * head)).astype(np.float16)
    kc = rng.normal(size=(5, block, kv_heads, head)).astype(np.float16)
    vc = rng.normal(size=kc.shape).astype(np.float16)
    ids = np.array(
        [[0, 17, 48, 49], [5, 5, 48, 49], [-1, 99, 55, 10]], dtype=np.int32
    )
    counts = np.array([4, 4, 2], dtype=np.int32)
    table = np.array([[4, 2, 0, 3, 1]], np.int32)
    feeds = dict(
        q=q,
        k=k,
        v=v,
        kc=kc,
        vc=vc,
        cum=np.array([0, 3], np.int32),
        past=np.array([48], np.int32),
        table=table,
        ids=ids,
        counts=counts,
        cos=np.ones((64, head // 2), dtype=np.float16),
        sin=np.zeros((64, head // 2), dtype=np.float16),
        metadata=np.array([3, 0, 4, 0, 4], dtype=np.int32),
    )
    inputs = [
        _input(name, feeds[name]) if name else ir.Value(name="")
        for name in (
            "q",
            "k",
            "v",
            "kc",
            "vc",
            "cum",
            "past",
            "table",
            "",
            "ids",
            "counts",
            "",
            "",
            "",
            "cos",
            "sin",
            "",
            "",
            "",
            "",
            "",
            "metadata",
        )
    ]
    outputs = [_input("out", q), _input("present_k", kc), _input("present_v", vc)]
    attrs = dict(
        num_heads=heads,
        kv_num_heads=kv_heads,
        attention_mode="selected_only",
        selected_kv_source="main",
        is_causal=1,
        do_rotary=1,
    )
    expected_k, expected_v = kc.copy(), vc.copy()
    session = _session("SparsePagedAttention", inputs, outputs, attrs)
    output, present_k, present_v = session.run(None, feeds)

    for i, position in enumerate(range(48, 51)):
        page, slot = divmod(position, block)
        phys = table[0, page]
        expected_k[phys, slot] = k[i].reshape(kv_heads, head)
        expected_v[phys, slot] = v[i].reshape(kv_heads, head)
    np.testing.assert_array_equal(present_k, expected_k)
    np.testing.assert_array_equal(present_v, expected_v)

    expected = np.zeros_like(q)
    logical_k = np.concatenate(
        [expected_k[table[0, p]] for p in range(4)], axis=0
    ).astype(np.float64)
    logical_v = np.concatenate(
        [expected_v[table[0, p]] for p in range(4)], axis=0
    ).astype(np.float64)
    g = heads // kv_heads
    for i in range(len(q)):
        selected = [j for j in ids[i, : counts[i]] if 0 <= j <= 48 + i]
        if not selected:
            continue
        qi = q[i].reshape(heads, head).astype(np.float64)
        ks = np.repeat(logical_k[selected], g, axis=1)  # [S, heads, head]
        vs = np.repeat(logical_v[selected], g, axis=1)
        out_row = np.zeros((heads, head), dtype=np.float64)
        for h in range(heads):
            scores = (qi[h] @ ks[:, h].T) / math.sqrt(head)
            ex = np.exp(scores - scores.max())
            out_row[h] = (ex / ex.sum()) @ vs[:, h]
        expected[i] = out_row.reshape(-1).astype(np.float16)
    np.testing.assert_allclose(output, expected, rtol=3e-3, atol=2e-3)


@pytest.mark.parametrize("past_len", [48, 8], ids=["gather", "fallback"])
def test_sparse_paged_attention_nan_in_masked_kv_isolated(past_len: int):
    rng = np.random.default_rng(109 + past_len)
    head, heads, kv_heads, block = 32, 4, 2, 16
    q = rng.normal(size=(3, heads * head)).astype(np.float16)
    k = rng.normal(size=(3, kv_heads * head)).astype(np.float16)
    v = rng.normal(size=(3, kv_heads * head)).astype(np.float16)
    kc = rng.normal(size=(5, block, kv_heads, head)).astype(np.float16)
    vc = rng.normal(size=kc.shape).astype(np.float16)
    table = np.array([[4, 2, 0, 3, 1]], np.int32)
    # Poison logical slot 0 (selected by q1, masked for q0/q2) and logical slot 3 (masked for all).
    kc[table[0, 0], 0] = np.nan
    vc[table[0, 0], 0] = np.nan
    kc[table[0, 0], 3] = np.nan
    vc[table[0, 0], 3] = np.nan
    # Query 0 selects [1, 2]; Query 1 selects [0, 1] (sees NaN); Query 2 selects nothing.
    ids = np.array([[1, 2, -1, -1], [0, 1, -1, -1], [-1, -1, -1, -1]], dtype=np.int32)
    counts = np.array([2, 2, 0], dtype=np.int32)
    feeds = dict(
        q=q,
        k=k,
        v=v,
        kc=kc,
        vc=vc,
        cum=np.array([0, 3], np.int32),
        past=np.array([past_len], np.int32),
        table=table,
        ids=ids,
        counts=counts,
        cos=np.ones((64, head // 2), dtype=np.float16),
        sin=np.zeros((64, head // 2), dtype=np.float16),
        metadata=np.array([3, 0, 4, 0, 4], dtype=np.int32),
    )
    inputs = [
        _input(name, feeds[name]) if name else ir.Value(name="")
        for name in (
            "q",
            "k",
            "v",
            "kc",
            "vc",
            "cum",
            "past",
            "table",
            "",
            "ids",
            "counts",
            "",
            "",
            "",
            "cos",
            "sin",
            "",
            "",
            "",
            "",
            "",
            "metadata",
        )
    ]
    outputs = [_input("out", q), _input("present_k", kc), _input("present_v", vc)]
    attrs = dict(
        num_heads=heads,
        kv_num_heads=kv_heads,
        attention_mode="selected_only",
        selected_kv_source="main",
        is_causal=1,
        do_rotary=1,
    )
    session = _session("SparsePagedAttention", inputs, outputs, attrs)
    output, _, _ = session.run(None, feeds)

    # Query 0: finite and matches reference over selected slots [1, 2].
    logical_k = kc[table[0, 0], [1, 2]].astype(np.float64)
    logical_v = vc[table[0, 0], [1, 2]].astype(np.float64)
    g = heads // kv_heads
    ks = np.repeat(logical_k, g, axis=1)
    vs = np.repeat(logical_v, g, axis=1)
    qi = q[0].reshape(heads, head).astype(np.float64)
    expected0 = np.zeros((heads, head), dtype=np.float64)
    for h in range(heads):
        scores = (qi[h] @ ks[:, h].T) / math.sqrt(head)
        ex = np.exp(scores - scores.max())
        expected0[h] = (ex / ex.sum()) @ vs[:, h]
    np.testing.assert_allclose(
        output[0], expected0.reshape(-1).astype(np.float16), rtol=3e-3, atol=2e-3
    )
    # Query 1: selected slot 0 (NaN) -> NaN propagates.
    assert np.all(np.isnan(output[1]))
    # Query 2: fully masked -> zeros.
    np.testing.assert_array_equal(output[2], np.zeros(heads * head, dtype=np.float16))


@pytest.mark.parametrize("past_len", [48, 8])
def test_sparse_paged_attention_inf_in_masked_kv_isolated(past_len):
    rng = np.random.default_rng(109)
    head, heads, kv_heads, block = 32, 4, 2, 16
    q = rng.normal(size=(4, heads * head)).astype(np.float16)
    k = rng.normal(size=(4, kv_heads * head)).astype(np.float16)
    v = rng.normal(size=(4, kv_heads * head)).astype(np.float16)
    num_blocks = (past_len + 4 + block - 1) // block
    kc = rng.normal(size=(num_blocks, block, kv_heads, head)).astype(np.float16)
    vc = rng.normal(size=kc.shape).astype(np.float16)
    # Slot 0 has +Inf in v (finite k), slot 1 has -Inf in v (finite k),
    # slot 2 has +Inf in k (finite v); slots 3, 4 are finite.
    table = np.arange(num_blocks, dtype=np.int32).reshape(1, num_blocks)
    vc[table[0, 0], 0] = np.float16(np.inf)
    vc[table[0, 0], 1] = np.float16(-np.inf)
    kc[table[0, 0], 2] = np.float16(np.inf)
    ids = np.array(
        [[3, 4, -1, -1], [0, 3, -1, -1], [1, 3, -1, -1], [0, 1, -1, -1]],
        dtype=np.int32,
    )
    counts = np.array([2, 2, 2, 2], dtype=np.int32)
    feeds = dict(
        q=q,
        k=k,
        v=v,
        kc=kc,
        vc=vc,
        cum=np.array([0, 4], np.int32),
        past=np.array([past_len], np.int32),
        table=table,
        ids=ids,
        counts=counts,
        cos=np.ones((past_len + 16, head // 2), dtype=np.float16),
        sin=np.zeros((past_len + 16, head // 2), dtype=np.float16),
        metadata=np.array([4, 0, 4, 0, 4], dtype=np.int32),
    )
    inputs = [
        _input(name, feeds[name]) if name else ir.Value(name="")
        for name in (
            "q",
            "k",
            "v",
            "kc",
            "vc",
            "cum",
            "past",
            "table",
            "",
            "ids",
            "counts",
            "",
            "",
            "",
            "cos",
            "sin",
            "",
            "",
            "",
            "",
            "",
            "metadata",
        )
    ]
    outputs = [_input("out", q), _input("present_k", kc), _input("present_v", vc)]
    attrs = dict(
        num_heads=heads,
        kv_num_heads=kv_heads,
        attention_mode="selected_only",
        selected_kv_source="main",
        is_causal=1,
        do_rotary=1,
    )
    session = _session("SparsePagedAttention", inputs, outputs, attrs)
    output, _, _ = session.run(None, feeds)

    # Query 0 selects finite slots [3, 4] and must not be corrupted by masked +/-Inf.
    logical_k = kc[table[0, 0], [3, 4]].astype(np.float64)
    logical_v = vc[table[0, 0], [3, 4]].astype(np.float64)
    g = heads // kv_heads
    ks = np.repeat(logical_k, g, axis=1)
    vs = np.repeat(logical_v, g, axis=1)
    qi = q[0].reshape(heads, head).astype(np.float64)
    expected0 = np.zeros((heads, head), dtype=np.float64)
    for h in range(heads):
        scores = (qi[h] @ ks[:, h].T) / math.sqrt(head)
        ex = np.exp(scores - scores.max())
        expected0[h] = (ex / ex.sum()) @ vs[:, h]
    np.testing.assert_allclose(
        output[0], expected0.reshape(-1).astype(np.float16), rtol=3e-3, atol=2e-3
    )
    # Query 1 selects v=+Inf (finite k) -> +Inf.
    assert np.all(np.isposinf(output[1]))
    # Query 2 selects v=-Inf (finite k) -> -Inf.
    assert np.all(np.isneginf(output[2]))
    # Query 3 selects both v=+Inf and v=-Inf -> NaN.
    assert np.all(np.isnan(output[3]))


def test_engram_gate_large_finite_and_empty_geometry():
    rng = np.random.default_rng(202)
    shape = (1, 2, 2, 16)
    key = (rng.normal(size=shape) * 1e25).astype(np.float32)
    query = (rng.normal(size=shape) * 1e25).astype(np.float32)
    value = rng.normal(size=(1, 2, 16)).astype(np.float32)
    key_scale = rng.normal(size=(2, 16)).astype(np.float32)
    query_scale = rng.normal(size=(2, 16)).astype(np.float32)
    conv_scale = rng.normal(size=(2, 16)).astype(np.float32)
    feeds = dict(
        key=key,
        query=query,
        value=value,
        key_scale=key_scale,
        query_scale=query_scale,
        conv_scale=conv_scale,
    )
    inputs = [_input(name, data) for name, data in feeds.items()]
    outputs = [_input(name, key) for name in ("gated", "normed")]
    eps = 1e-6
    session = _session("EngramGate", inputs, outputs, {"epsilon": eps})
    gated, normed = session.run(None, feeds)

    def norm(x, scale):
        x = x.astype(np.float64)
        return x * scale / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

    dot = (
        norm(key, key_scale) * norm(query, query_scale)
    ).sum(axis=-1, keepdims=True) / math.sqrt(shape[-1])
    gate = 1 / (1 + np.exp(-np.sign(dot) * np.sqrt(np.maximum(np.abs(dot), 1e-6))))
    expected_gated = (gate * value[:, :, None]).astype(np.float32)
    expected_normed = norm(expected_gated, conv_scale).astype(np.float32)
    assert np.all(np.isfinite(gated))
    assert np.all(np.isfinite(normed))
    np.testing.assert_allclose(gated, expected_gated, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(normed, expected_normed, rtol=1e-5, atol=1e-5)

    for empty_shape, val_shape, scale_shape in (
        ((1, 2, 0, 16), (1, 2, 16), (0, 16)),
        ((1, 2, 2, 0), (1, 2, 0), (2, 0)),
    ):
        efeeds = dict(
            key=np.zeros(empty_shape, dtype=np.float32),
            query=np.zeros(empty_shape, dtype=np.float32),
            value=np.zeros(val_shape, dtype=np.float32),
            key_scale=np.zeros(scale_shape, dtype=np.float32),
            query_scale=np.zeros(scale_shape, dtype=np.float32),
            conv_scale=np.zeros(scale_shape, dtype=np.float32),
        )
        einputs = [_input(name, data) for name, data in efeeds.items()]
        eoutputs = [_input(name, efeeds["key"]) for name in ("gated", "normed")]
        esession = _session("EngramGate", einputs, eoutputs, {"epsilon": eps})
        egated, enormed = esession.run(None, efeeds)
        assert egated.shape == empty_shape
        assert enormed.shape == empty_shape


def test_engram_gate_dynamic_empty_nonempty_and_large_epsilon():
    """Verify shapeless dynamic (batch, rows) handles empty<->nonempty and preserves large epsilon."""
    rng = np.random.default_rng(203)
    branches, hidden = 2, 16
    eps = 1e38
    dyn_inputs = [
        m.tensor("key", ir.DataType.FLOAT, ["B", "R", branches, hidden]),
        m.tensor("query", ir.DataType.FLOAT, ["B", "R", branches, hidden]),
        m.tensor("value", ir.DataType.FLOAT, ["B", "R", hidden]),
        m.tensor("key_scale", ir.DataType.FLOAT, [branches, hidden]),
        m.tensor("query_scale", ir.DataType.FLOAT, [branches, hidden]),
        m.tensor("conv_scale", ir.DataType.FLOAT, [branches, hidden]),
    ]
    dyn_outputs = [
        m.tensor("gated", ir.DataType.FLOAT, ["B", "R", branches, hidden]),
        m.tensor("normed", ir.DataType.FLOAT, ["B", "R", branches, hidden]),
    ]
    session = _session("EngramGate", dyn_inputs, dyn_outputs, {"epsilon": eps})
    key_scale = rng.normal(size=(branches, hidden)).astype(np.float32)
    query_scale = rng.normal(size=(branches, hidden)).astype(np.float32)
    conv_scale = rng.normal(size=(branches, hidden)).astype(np.float32)

    # First run with empty rows (0), then non-empty large inputs (overflow-safe path with large eps),
    # then back to empty batch (0) on the same session to exercise shapeless reuse.
    for shape in ((1, 0, branches, hidden), (1, 2, branches, hidden), (0, 2, branches, hidden)):
        b, r = shape[0], shape[1]
        key = (rng.normal(size=shape) * 1e19).astype(np.float32)
        query = (rng.normal(size=shape) * 1e19).astype(np.float32)
        value = rng.normal(size=(b, r, hidden)).astype(np.float32)
        feeds = dict(
            key=key,
            query=query,
            value=value,
            key_scale=key_scale,
            query_scale=query_scale,
            conv_scale=conv_scale,
        )
        gated, normed = session.run(None, feeds)
        assert gated.shape == shape
        assert normed.shape == shape
        if b > 0 and r > 0:
            def norm(x, scale):
                x = x.astype(np.float64)
                return x * scale / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

            dot = (
                norm(key, key_scale) * norm(query, query_scale)
            ).sum(axis=-1, keepdims=True) / math.sqrt(hidden)
            gate = 1 / (1 + np.exp(-np.sign(dot) * np.sqrt(np.maximum(np.abs(dot), 1e-6))))
            expected_gated = (gate * value[:, :, None]).astype(np.float32)
            expected_normed = norm(expected_gated, conv_scale).astype(np.float32)
            assert np.all(np.isfinite(gated))
            assert np.all(np.isfinite(normed))
            np.testing.assert_allclose(gated, expected_gated, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(normed, expected_normed, rtol=1e-4, atol=1e-5)


def test_sparse_paged_attention_multi_query_softcap_and_neg_inf_logits():
    """nq > 1 matches nq == 1 semantics for softcap on +/-Inf keys, query-specific -Inf scores, and 0*Inf."""
    rng = np.random.default_rng(311)
    head, heads, kv_heads, block = 32, 4, 2, 16
    past_len = 8
    # Build 2 queries:
    # - Slot 0: k = -Inf (with q[0] > 0 -> score = -Inf; with softcap=0 and finite slot 1, q[0] attends to slot 1!)
    # - Slot 1: finite k, finite v
    # - Slot 2: finite k = -200, v = +Inf (gives prob == 0 on finite slot 1 dominance -> 0 * +Inf = NaN!)
    q = np.full((2, heads * head), 1.0, dtype=np.float16)
    k = rng.normal(size=(2, kv_heads * head)).astype(np.float16)
    v = rng.normal(size=(2, kv_heads * head)).astype(np.float16)
    kc = np.zeros((2, block, kv_heads, head), dtype=np.float16)
    vc = np.zeros_like(kc)
    kc[0, 0] = np.float16(-np.inf)
    vc[0, 0] = np.float16(5.0)
    kc[0, 1] = np.float16(0.25)
    vc[0, 1] = np.float16(2.0)
    kc[0, 2] = np.float16(-200.0)
    vc[0, 2] = np.float16(np.inf)
    table = np.array([[0, 1]], dtype=np.int32)
    ids = np.array([[0, 1, -1, -1], [1, 2, -1, -1]], dtype=np.int32)
    counts = np.array([2, 2], dtype=np.int32)

    def run_case(softcap: float):
        feeds = dict(
            q=q,
            k=k,
            v=v,
            kc=kc.copy(),
            vc=vc.copy(),
            cum=np.array([0, 2], np.int32),
            past=np.array([past_len], np.int32),
            table=table,
            ids=ids,
            counts=counts,
            cos=np.ones((32, head // 2), dtype=np.float16),
            sin=np.zeros((32, head // 2), dtype=np.float16),
            metadata=np.array([2, 0, 4, 0, 4], dtype=np.int32),
        )
        inputs = [
            _input(name, feeds[name]) if name else ir.Value(name="")
            for name in (
                "q",
                "k",
                "v",
                "kc",
                "vc",
                "cum",
                "past",
                "table",
                "",
                "ids",
                "counts",
                "",
                "",
                "",
                "cos",
                "sin",
                "",
                "",
                "",
                "",
                "",
                "metadata",
            )
        ]
        outputs = [_input("out", q), _input("present_k", kc), _input("present_v", vc)]
        attrs = dict(
            num_heads=heads,
            kv_num_heads=kv_heads,
            attention_mode="selected_only",
            selected_kv_source="main",
            is_causal=1,
            do_rotary=1,
            softcap=softcap,
        )
        session = _session("SparsePagedAttention", inputs, outputs, attrs)
        return session.run(None, feeds)[0]

    # softcap = 0.0:
    # Query 0 selects slot 0 (score = -inf) and slot 1 (finite score) -> softmax gives [0, 1] -> v[1] = 2.0.
    # Query 1 selects slot 1 (score > 0) and slot 2 (score << -100 -> prob == 0.0, v = +inf) -> 0 * +inf = NaN.
    out_uncapped = run_case(0.0)
    np.testing.assert_allclose(
        out_uncapped[0], np.full(heads * head, 2.0, dtype=np.float16), rtol=2e-3, atol=2e-3
    )
    assert np.all(np.isnan(out_uncapped[1]))

    # softcap = 10.0:
    # Query 0 selects slot 0 (score = -inf -> softcap(-inf) = -10.0) and slot 1 (finite score) -> finite blend!
    out_capped = run_case(10.0)
    assert np.all(np.isfinite(out_capped[0]))
    s0 = -10.0
    s1 = 10.0 * math.tanh((head * 0.25 / math.sqrt(head)) / 10.0)
    w0 = math.exp(s0 - max(s0, s1))
    w1 = math.exp(s1 - max(s0, s1))
    expected_q0 = (w0 * 5.0 + w1 * 2.0) / (w0 + w1)
    np.testing.assert_allclose(
        out_capped[0],
        np.full(heads * head, expected_q0, dtype=np.float16),
        rtol=2e-3,
        atol=2e-3,
    )


def test_sparse_indexer_rejects_rope_oob_and_aliases_state_in_place():
    rng = np.random.default_rng(409)
    heads, head, ratio, budget, cap = 2, 16, 4, 8, 8

    def _io(feeds):
        inputs = [
            _input(name, feeds[name]) if name else ir.Value(name="")
            for name in (
                "query",
                "key",
                "q_norm",
                "k_norm",
                "cos",
                "sin",
                "cum",
                "past",
                "",
                "",
                "",
                "",
                "state",
                "pending",
                "",
                "lengths",
            )
        ]
        outputs = [
            m.tensor("indices", ir.DataType.INT32, [4, budget + ratio - 1]),
            m.tensor("counts", ir.DataType.INT32, [4]),
            _input("out_state", feeds["state"]),
            _input("out_pending", feeds["pending"]),
            ir.Value(name=""),
            _input("out_lengths", feeds["lengths"]),
        ]
        return inputs, outputs

    attrs = dict(
        policy_mode="qsa",
        compress_ratio=ratio,
        state_capacity=cap,
        token_budget=budget,
        epsilon=1e-6,
    )

    # 1) OOB RoPE cache length (total = 8 > positions = 6) must fail instead of clamping.
    feeds_oob = dict(
        query=rng.normal(size=(4, heads * head)).astype(np.float16),
        key=rng.normal(size=(4, head)).astype(np.float16),
        q_norm=np.ones(head, dtype=np.float16),
        k_norm=np.ones(head, dtype=np.float16),
        cos=np.ones((6, head // 2), dtype=np.float16),
        sin=np.zeros((6, head // 2), dtype=np.float16),
        cum=np.array([0, 4], dtype=np.int32),
        past=np.array([4], dtype=np.int32),
        state=np.zeros((1, cap, head), dtype=np.float16),
        pending=np.zeros((1, 2 * ratio - 1, head), dtype=np.float16),
        lengths=np.array([[1, 0]], dtype=np.int32),
    )
    session_oob = _session("PackedSparseAttentionIndexer", *_io(feeds_oob), attrs)
    with pytest.raises(Exception, match="exceeds RoPE cache positions"):
        session_oob.run(None, feeds_oob)

    # 2) Aliased IOBinding on state (in-place patch writeback) matches non-aliased reference.
    feeds = dict(feeds_oob)
    feeds["cos"] = np.ones((16, head // 2), dtype=np.float16)
    feeds["sin"] = np.zeros((16, head // 2), dtype=np.float16)
    feeds["state"] = rng.normal(size=(1, cap, head)).astype(np.float16)
    ref_state = feeds["state"].copy()
    session = _session("PackedSparseAttentionIndexer", *_io(feeds), attrs)
    ref_out = session.run(None, {**feeds, "state": ref_state.copy()})

    aliased_state = ref_state.copy()
    binding = session.io_binding()
    for name, arr in feeds.items():
        binding.bind_cpu_input(name, aliased_state if name == "state" else arr)
    binding.bind_output("indices", "cpu")
    binding.bind_output("counts", "cpu")
    binding.bind_output(
        "out_state",
        "cpu",
        0,
        np.float16,
        aliased_state.shape,
        aliased_state.ctypes.data,
    )
    binding.bind_output("out_pending", "cpu")
    binding.bind_output("out_lengths", "cpu")
    session.run_with_iobinding(binding)
    aliased_out = binding.copy_outputs_to_cpu()
    np.testing.assert_array_equal(aliased_state, ref_out[2])
    np.testing.assert_array_equal(aliased_out[0], ref_out[0])
    np.testing.assert_array_equal(aliased_out[1], ref_out[1])
    np.testing.assert_array_equal(aliased_out[3], ref_out[3])
    np.testing.assert_array_equal(aliased_out[4], ref_out[4])


def test_engram_gate_wide_fp32_1e18_no_overflow():
    """512 FP32 entries of 1e18 overflow sum(x^2) = 5.12e38 > f32::MAX if not rescaled."""
    branches, hidden, eps = 2, 512, 1e-6
    shape = (1, 2, branches, hidden)
    feeds = dict(
        key=np.full(shape, 1e18, dtype=np.float32),
        query=np.full(shape, 1e18, dtype=np.float32),
        value=np.full((1, 2, hidden), 0.5, dtype=np.float32),
        key_scale=np.ones((branches, hidden), dtype=np.float32),
        query_scale=np.ones((branches, hidden), dtype=np.float32),
        conv_scale=np.ones((branches, hidden), dtype=np.float32),
    )
    inputs = [_input(name, feeds[name]) for name in feeds]
    outputs = [_input("gated", feeds["key"]), _input("normed", feeds["key"])]
    session = _session("EngramGate", inputs, outputs, {"epsilon": eps})
    gated, normed = session.run(None, feeds)
    assert np.all(np.isfinite(gated)), f"Non-finite gated output on wide 1e18 FP32 row: {gated[0, 0, 0, :4]}"
    assert np.all(np.isfinite(normed)), f"Non-finite normed output on wide 1e18 FP32 row: {normed[0, 0, 0, :4]}"
    dot = hidden / math.sqrt(hidden)
    expected_gate = 1.0 / (1.0 + math.exp(-math.sqrt(dot)))
    np.testing.assert_allclose(gated, np.full(shape, expected_gate * 0.5, dtype=np.float32), rtol=1e-4)
    np.testing.assert_allclose(normed, np.ones(shape, dtype=np.float32), rtol=1e-4)


def test_sparse_indexer_rejects_mismatched_state_capacity():
    """state_capacity attribute disagreeing with state tensor shape[1] must fail."""
    rng = np.random.default_rng(413)
    heads, head, ratio, budget, actual_cap = 2, 16, 4, 8, 8
    feeds = dict(
        query=rng.normal(size=(2, heads * head)).astype(np.float16),
        key=rng.normal(size=(2, head)).astype(np.float16),
        q_norm=np.ones(head, dtype=np.float16),
        k_norm=np.ones(head, dtype=np.float16),
        cos=np.ones((16, head // 2), dtype=np.float16),
        sin=np.zeros((16, head // 2), dtype=np.float16),
        cum=np.array([0, 2], dtype=np.int32),
        past=np.array([0], dtype=np.int32),
        state=np.zeros((1, actual_cap, head), dtype=np.float16),
        pending=np.zeros((1, 2 * ratio - 1, head), dtype=np.float16),
        lengths=np.array([[0, 0]], dtype=np.int32),
    )
    inputs = [
        (
            m.tensor("state", ir.DataType.FLOAT16, [1, "C", head])
            if name == "state"
            else (_input(name, feeds[name]) if name else ir.Value(name=""))
        )
        for name in (
            "query",
            "key",
            "q_norm",
            "k_norm",
            "cos",
            "sin",
            "cum",
            "past",
            "",
            "",
            "",
            "",
            "state",
            "pending",
            "",
            "lengths",
        )
    ]
    outputs = [
        m.tensor("indices", ir.DataType.INT32, [2, budget + ratio - 1]),
        m.tensor("counts", ir.DataType.INT32, [2]),
        m.tensor("out_state", ir.DataType.FLOAT16, [1, "C", head]),
        _input("out_pending", feeds["pending"]),
        ir.Value(name=""),
        _input("out_lengths", feeds["lengths"]),
    ]
    attrs = dict(
        policy_mode="qsa",
        compress_ratio=ratio,
        state_capacity=actual_cap + 4,
        token_budget=budget,
        epsilon=1e-6,
    )
    session = _session("PackedSparseAttentionIndexer", inputs, outputs, attrs)
    with pytest.raises(Exception, match="state_capacity attribute"):
        session.run(None, feeds)


def test_sparse_paged_attention_nq1_softcap_and_sink_nonfinite():
    """nq == 1 with softcap or head_sink must stay on the masked-nonfinite-safe path."""
    head, heads, kv_heads, block = 32, 4, 2, 16
    q = np.full((1, heads * head), 1.0, dtype=np.float16)
    k = np.zeros((1, kv_heads * head), dtype=np.float16)
    v = np.zeros((1, kv_heads * head), dtype=np.float16)
    kc = np.zeros((2, block, kv_heads, head), dtype=np.float16)
    vc = np.zeros_like(kc)
    # Slot 0: allowed, finite k/v; Slot 1: -200 k, +Inf v;
    # Slot 2: masked out (-1), NaN k/v -> must not contaminate finite query!
    kc[0, 0] = np.float16(0.25)
    vc[0, 0] = np.float16(2.0)
    kc[0, 1] = np.float16(-200.0)
    vc[0, 1] = np.float16(np.inf)
    kc[0, 2] = np.float16(np.nan)
    vc[0, 2] = np.float16(np.nan)
    table = np.array([[0, 1]], dtype=np.int32)
    feeds = dict(
        q=q,
        k=k,
        v=v,
        kc=kc.copy(),
        vc=vc.copy(),
        cum=np.array([0, 1], np.int32),
        past=np.array([4], np.int32),
        table=table,
        ids=np.array([[0, -1, -1, -1]], dtype=np.int32),
        counts=np.array([1], dtype=np.int32),
        cos=np.ones((16, head // 2), dtype=np.float16),
        sin=np.zeros((16, head // 2), dtype=np.float16),
        sink=np.zeros((heads,), dtype=np.float16),
        metadata=np.array([1, 0, 4, 0, 4], dtype=np.int32),
    )
    inputs = [
        _input(name, feeds[name]) if name else ir.Value(name="")
        for name in (
            "q",
            "k",
            "v",
            "kc",
            "vc",
            "cum",
            "past",
            "table",
            "",
            "ids",
            "counts",
            "",
            "",
            "",
            "cos",
            "sin",
            "sink",
            "",
            "",
            "",
            "",
            "metadata",
        )
    ]
    outputs = [_input("out", q), _input("present_k", kc), _input("present_v", vc)]
    attrs = dict(
        num_heads=heads,
        kv_num_heads=kv_heads,
        attention_mode="selected_only",
        selected_kv_source="main",
        is_causal=1,
        do_rotary=1,
        softcap=10.0,
    )
    session = _session("SparsePagedAttention", inputs, outputs, attrs)
    out = session.run(None, feeds)[0]
    assert np.all(np.isfinite(out))
    s0 = 10.0 * math.tanh((head * 0.25 / math.sqrt(head)) / 10.0)
    # Softmax over [s0, sink=0.0]: weight on slot 0 is exp(s0) / (exp(s0) + 1)
    expected = (math.exp(s0) / (math.exp(s0) + 1.0)) * 2.0
    np.testing.assert_allclose(
        out[0], np.full(heads * head, expected, dtype=np.float32), rtol=3e-3, atol=3e-3
    )







def _qwen4_sparse_attention_ref(q, k, v, kc, vc, table, ids, counts, past, block):
    heads, kv_heads, head = 16, 2, 256
    nq = len(q)
    expected_k, expected_v = kc.copy(), vc.copy()
    for i in range(nq):
        page, slot = divmod(past + i, block)
        phys = int(table[0, page])
        expected_k[phys, slot] = k[i].reshape(kv_heads, head)
        expected_v[phys, slot] = v[i].reshape(kv_heads, head)
    total_pages = (past + nq + block - 1) // block
    logical_k = np.concatenate(
        [expected_k[int(table[0, p])] for p in range(total_pages)], axis=0
    ).astype(np.float64)
    logical_v = np.concatenate(
        [expected_v[int(table[0, p])] for p in range(total_pages)], axis=0
    ).astype(np.float64)
    expected = np.zeros_like(q)
    g = heads // kv_heads
    for i in range(nq):
        cnt = max(0, min(int(counts[i]), ids.shape[1]))
        selected = [int(j) for j in ids[i, :cnt] if 0 <= int(j) <= past + i]
        if not selected:
            continue
        qi = q[i].reshape(heads, head).astype(np.float64)
        ks = np.repeat(logical_k[selected], g, axis=1)
        vs = np.repeat(logical_v[selected], g, axis=1)
        out_row = np.zeros((heads, head), dtype=np.float64)
        for h in range(heads):
            scores = (qi[h] @ ks[:, h].T) / math.sqrt(head)
            ex = np.exp(scores - scores.max())
            out_row[h] = (ex / ex.sum()) @ vs[:, h]
        expected[i] = out_row.reshape(-1).astype(np.float16)
    return expected, expected_k, expected_v


def test_qwen4_sparse_attn_gqa8_and_sparse_qwen4_oracles(monkeypatch):
    """Covers Qwen4 GQA-8 Metal partitions (nq<=8, 9..16, >16), counts==0,
    duplicate/OOB/causal token IDs, and sparse_qwen4 fallback (fused & two-pass)."""
    rng = np.random.default_rng(314)
    heads, kv_heads, head, block = 16, 2, 256, 256

    def run_case(nq, past, capacity, env_overrides, table_perm=None):
        for k_env, v_env in env_overrides.items():
            monkeypatch.setenv(k_env, v_env)
        num_pages = (past + nq + block - 1) // block + 1
        q = (rng.normal(size=(nq, heads * head)) * 0.25).astype(np.float16)
        k = (rng.normal(size=(nq, kv_heads * head)) * 0.25).astype(np.float16)
        v = (rng.normal(size=(nq, kv_heads * head)) * 0.25).astype(np.float16)
        kc = (rng.normal(size=(num_pages, block, kv_heads, head)) * 0.25).astype(
            np.float16
        )
        vc = (rng.normal(size=kc.shape) * 0.25).astype(np.float16)
        if table_perm is not None:
            assert len(table_perm) == num_pages
            table = np.array([table_perm], dtype=np.int32)
        else:
            table = np.array([list(reversed(range(num_pages)))], dtype=np.int32)
        ids = np.full((nq, capacity), -1, dtype=np.int32)
        counts = np.zeros((nq,), dtype=np.int32)
        for r in range(nq):
            if r == 0:
                # Explicitly test counts == 0 -> all-zero output row.
                counts[r] = 0
                ids[r, :4] = [0, 1, 2, 3]
            elif r == 1:
                # Duplicate, negative, OOB, and future-causal (> past + r) IDs mixed with valid ones.
                sample = [0, 0, -5, past + r + 1, past + nq + 99, past - 1, past + r]
                ids[r, : len(sample)] = sample
                counts[r] = len(sample)
            else:
                avail = past + r + 1
                pick = min(capacity, max(12, avail // 2))
                ids[r, :pick] = rng.integers(0, avail, size=pick, dtype=np.int32)
                counts[r] = pick
        feeds = dict(
            q=q,
            k=k,
            v=v,
            kc=kc,
            vc=vc,
            cum=np.array([0, nq], np.int32),
            past=np.array([past], np.int32),
            table=table,
            ids=ids,
            counts=counts,
            cos=np.ones((past + nq + 4, head // 2), dtype=np.float16),
            sin=np.zeros((past + nq + 4, head // 2), dtype=np.float16),
            metadata=np.array([nq, 0, capacity, 0, capacity], dtype=np.int32),
        )
        inputs = [
            _input(name, feeds[name]) if name else ir.Value(name="")
            for name in (
                "q",
                "k",
                "v",
                "kc",
                "vc",
                "cum",
                "past",
                "table",
                "",
                "ids",
                "counts",
                "",
                "",
                "",
                "cos",
                "sin",
                "",
                "",
                "",
                "",
                "",
                "metadata",
            )
        ]
        outputs = [_input("out", q), _input("present_k", kc), _input("present_v", vc)]
        attrs = dict(
            num_heads=heads,
            kv_num_heads=kv_heads,
            attention_mode="selected_only",
            selected_kv_source="main",
            is_causal=1,
            do_rotary=0,
        )
        session = _session("SparsePagedAttention", inputs, outputs, attrs)
        out, pk, pv = session.run(None, feeds)
        expected, exp_k, exp_v = _qwen4_sparse_attention_ref(
            q, k, v, kc, vc, table, ids, counts, past, block
        )
        np.testing.assert_array_equal(pk, exp_k)
        np.testing.assert_array_equal(pv, exp_v)
        np.testing.assert_array_equal(out[0], 0.0)
        np.testing.assert_allclose(out, expected, rtol=3e-3, atol=3e-3)

    # GQA-8 Metal primitive across all 3 partition regimes:
    #   nq<=8 (10 partitions), 9..16 (4 partitions), >16 (1 partition).
    run_case(
        3,
        64,
        64,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "1",
            "ORT_MLX_QWEN4_SPARSE_PREFILL": "1",
        },
    )
    run_case(
        10,
        64,
        64,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "1",
            "ORT_MLX_QWEN4_SPARSE_PREFILL": "1",
        },
    )
    run_case(
        18,
        64,
        64,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "1",
            "ORT_MLX_QWEN4_SPARSE_PREFILL": "1",
        },
    )
    # sparse_qwen4 (two-pass and fused) with capacity=2051 and GQA8 disabled.
    run_case(
        4,
        64,
        2051,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "0",
            "ORT_MLX_QWEN4_SPARSE_FUSED": "0",
        },
    )
    run_case(
        4,
        64,
        2051,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "0",
            "ORT_MLX_QWEN4_SPARSE_FUSED": "1",
        },
    )
    # Multi-page lookup (past=600 spans 3 pages of 256 tokens) with non-trivial shuffled block_table.
    shuffled_4 = [2, 0, 3, 1]
    run_case(
        4,
        600,
        256,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "1",
            "ORT_MLX_QWEN4_SPARSE_PREFILL": "1",
        },
        table_perm=shuffled_4,
    )
    run_case(
        4,
        600,
        2051,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "0",
            "ORT_MLX_QWEN4_SPARSE_FUSED": "0",
        },
        table_perm=shuffled_4,
    )
    run_case(
        4,
        600,
        2051,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "0",
            "ORT_MLX_QWEN4_SPARSE_FUSED": "1",
        },
        table_perm=shuffled_4,
    )


def test_qwen4_fused_qsa_indexer_ordering_ties_capture_and_chunking(monkeypatch):
    """Covers Qwen4-geometry fused Metal QSA indexer (head=128, heads=4, ratio=4,
    rotary=64, FP16): vis==0, vis<=K, vis>K, descending-score order, ties broken
    by ascending block index, capture + in-place state patching, and exact parity
    against the unfused MLX path."""
    rng = np.random.default_rng(2026)
    head, heads, ratio, rotary = 128, 4, 4, 64

    def run_qsa(old, rows, budget, capacity, capture, capture_count, tie_row=None):
        queries = (rng.normal(size=(rows, heads, head)) * 0.4).astype(np.float16)
        if tie_row is not None:
            # Zero query forces identical 0.0 scores across all visible blocks -> tests ascending-block tie-break.
            queries[tie_row] = 0
        keys = (rng.normal(size=(rows, head)) * 0.4).astype(np.float16)
        state = (rng.normal(size=(1, capacity, head)) * 0.4).astype(np.float16)
        # Force exact non-zero tied scores between blocks 1 and 5 when available.
        if capacity > 6:
            state[0, 5] = state[0, 1]
        buffer = (rng.normal(size=(1, 2 * ratio - 1, head)) * 0.4).astype(np.float16)
        positions = max(old + rows + 8, 64)
        angles = np.outer(
            np.arange(positions, dtype=np.float32),
            1.0 / (10000.0 ** (np.arange(0, rotary, 2, dtype=np.float32) / rotary)),
        )
        cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1).astype(
            np.float16
        )
        sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1).astype(
            np.float16
        )
        q_weight = rng.uniform(0.5, 1.5, size=(head,)).astype(np.float16)
        k_weight = rng.uniform(0.5, 1.5, size=(head,)).astype(np.float16)
        feeds = dict(
            query=queries.reshape(rows, -1),
            key=keys,
            qnorm=q_weight,
            knorm=k_weight,
            cos=cos,
            sin=sin,
            cum=np.array([0, rows], np.int32),
            past=np.array([old], np.int32),
            state=state,
            buffer=buffer,
            lengths=np.array([[old // ratio, old % ratio]], np.int32),
        )
        in_names = [
            "query",
            "key",
            "qnorm",
            "knorm",
            "cos",
            "sin",
            "cum",
            "past",
            "",
            "",
            "",
            "",
            "state",
            "buffer",
            "",
            "lengths",
        ]
        if capture > 0:
            feeds["count"] = np.array([capture_count], np.int32)
            feeds["active"] = np.array([1], np.int32)
            in_names += ["count", "active"]

        def build_sess():
            ins = [
                _input(name, feeds[name]) if name else ir.Value(name="")
                for name in in_names
            ]
            outs = [
                m.tensor("indices", ir.DataType.INT32, [rows, budget + ratio - 1]),
                m.tensor("counts", ir.DataType.INT32, [rows]),
                _input("present", state),
                _input("tail", buffer),
                ir.Value(name=""),
                _input("new_lengths", feeds["lengths"]),
            ]
            attrs = dict(
                policy_mode="qsa",
                compress_ratio=ratio,
                state_capacity=capacity,
                token_budget=budget,
                epsilon=1e-6,
            )
            if capture > 0:
                outs.append(
                    m.tensor("capture", ir.DataType.FLOAT16, [1, capture, head])
                )
                attrs["state_update_capacity"] = capture
            return _session("PackedSparseAttentionIndexer", ins, outs, attrs)

        monkeypatch.setenv("ORT_MLX_QWEN4_FUSED_QSA", "1")
        fused_res = build_sess().run(None, feeds)
        monkeypatch.setenv("ORT_MLX_QWEN4_FUSED_QSA", "0")
        ref_res = build_sess().run(None, feeds)

        # Exact parity on counts, state, tail, lengths, and capture.
        np.testing.assert_array_equal(fused_res[1], ref_res[1])
        np.testing.assert_allclose(fused_res[2], ref_res[2], rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(fused_res[3], ref_res[3], rtol=2e-3, atol=2e-3)
        np.testing.assert_array_equal(fused_res[4], ref_res[4])
        if capture > 0:
            np.testing.assert_allclose(fused_res[5], ref_res[5], rtol=2e-3, atol=2e-3)

        # Verify fused Metal indices bit-for-bit against an exact FP64 NumPy reference, and
        # check unfused MLX indices (on M5, MLX's unfused FP32 matmul defaults to TF32 unless
        # MLX_ENABLE_TF32=0, which can swap blocks whose true FP64 scores differ by < 5e-3).
        width = budget + ratio - 1
        half_rot = rotary // 2
        for r in range(rows):
            end = old + r + 1
            vis = end // ratio
            tail_cnt = end % ratio
            sel = min(vis, budget // ratio)
            sel_toks = sel * ratio
            expected = np.full((width,), -1, dtype=np.int32)
            sc64 = None
            if sel > 0:
                qr = queries[r].astype(np.float64)
                rms = np.sqrt(np.mean(qr * qr, axis=-1, keepdims=True) + 1e-6)
                qrn = (qr / rms) * q_weight.astype(np.float64)
                c64 = cos[old + r].astype(np.float64)
                s64 = sin[old + r].astype(np.float64)
                qrr = qrn.copy()
                x1, x2 = qrn[:, :half_rot], qrn[:, half_rot:rotary]
                qrr[:, :half_rot] = x1 * c64[:half_rot] - x2 * s64[:half_rot]
                qrr[:, half_rot:rotary] = x1 * s64[half_rot:] + x2 * c64[half_rot:]
                st64 = fused_res[2][0, :vis].astype(np.float64)
                sc64 = np.maximum(qrr @ st64.T, 0.0).sum(axis=0)
                order = np.argsort(-sc64, kind="stable")[:sel].astype(np.int32)
                expected[:sel_toks] = (
                    order[:, None] * ratio + np.arange(ratio, dtype=np.int32)[None, :]
                ).reshape(-1)
            if tail_cnt > 0:
                expected[sel_toks : sel_toks + tail_cnt] = vis * ratio + np.arange(
                    tail_cnt, dtype=np.int32
                )
            np.testing.assert_array_equal(fused_res[0][r], expected)
            np.testing.assert_array_equal(
                fused_res[0][r, sel_toks:], ref_res[0][r, sel_toks:]
            )
            if r == tie_row or os.environ.get("MLX_ENABLE_TF32") == "0":
                np.testing.assert_array_equal(fused_res[0][r], ref_res[0][r])
            elif sel > 0 and not np.array_equal(
                fused_res[0][r, :sel_toks], ref_res[0][r, :sel_toks]
            ):
                ref_blocks = ref_res[0][r, :sel_toks].reshape(sel, ratio)
                np.testing.assert_array_equal(
                    ref_blocks,
                    ref_blocks[:, :1] + np.arange(ratio, dtype=np.int32)[None, :],
                )
                fb = fused_res[0][r, :sel_toks:ratio] // ratio
                rb = ref_blocks[:, 0] // ratio
                assert len(np.unique(rb)) == sel
                diff = fb != rb
                assert np.all(np.abs(sc64[fb[diff]] - sc64[rb[diff]]) < 5e-3)
        return fused_res

    # Case 1: vis == 0 (tail-only: old=0, rows=3 -> total=3 < 4).
    ids0, cnt0, *_ = run_qsa(old=0, rows=3, budget=16, capacity=8, capture=0, capture_count=0)
    np.testing.assert_array_equal(cnt0, [1, 2, 3])
    np.testing.assert_array_equal(ids0[2, :3], [0, 1, 2])
    np.testing.assert_array_equal(ids0[2, 3:], -1)

    # Case 2: vis <= K (old=13, rows=6, budget=32 -> K=8, vis in 3..4 <= K), with capture and tie row.
    ids_le, cnt_le, *_ = run_qsa(
        old=13, rows=6, budget=32, capacity=16, capture=6, capture_count=5, tie_row=4
    )
    # Tie row (row 4: end=18 -> vis=4, tail=2): all 4 visible blocks tie -> ascending block order 0..3.
    np.testing.assert_array_equal(ids_le[4, :18], np.arange(18, dtype=np.int32))
    assert cnt_le[4] == 18

    # Case 3: vis > K (old=49, rows=12, budget=16 -> K=4, vis in 12..15 > K), with ties & capture.
    ids_gt, cnt_gt, *_ = run_qsa(
        old=49, rows=12, budget=16, capacity=32, capture=8, capture_count=7, tie_row=5
    )
    # Tie row (row 5: end=55 -> vis=13, tail=3, K=4): smallest 4 blocks 0..3 then tail 52..54.
    expected_tie = list(range(16)) + [52, 53, 54]
    np.testing.assert_array_equal(ids_gt[5, : len(expected_tie)], expected_tie)
    assert cnt_gt[5] == len(expected_tie)

    # Case 4: Larger vis > K crossing K=128 blocks (512 tokens) + non-power-of-two K=20.
    run_qsa(old=600, rows=9, budget=80, capacity=200, capture=0, capture_count=0, tie_row=0)

    # Case 5: Realistic Qwen4 budget=2048 (K=512 blocks, exercising multi-iteration 256-stride
    # sort and expand loops) with >512 visible blocks (old=2400 -> vis=600).
    ids_512, cnt_512, *_ = run_qsa(
        old=2400, rows=4, budget=2048, capacity=640, capture=0, capture_count=0, tie_row=2
    )
    assert cnt_512[2] == 2051
    expected_tie_512 = list(range(2048)) + [2400, 2401, 2402]
    np.testing.assert_array_equal(ids_512[2, :2051], expected_tie_512)


def test_qwen4_sparse_attn_nan_propagation_and_huge_scale(monkeypatch):
    """Verify NaN in selected KV propagates (is not zeroed by sum/mass checks)
    across GQA-8 multi-partition, GQA-8 single-partition, and sparse_qwen4 fused/two-pass,
    and huge finite scale (3e38) does not overflow scale * log2(e) into NaN."""
    rng = np.random.default_rng(777)
    heads, kv_heads, head, block, past = 16, 2, 256, 256, 64

    def run_nan_case(nq, capacity, env_overrides, scale=None):
        for k_env, v_env in env_overrides.items():
            monkeypatch.setenv(k_env, v_env)
        q = (rng.normal(size=(nq, heads * head)) * 0.25).astype(np.float16)
        if scale is not None:
            q[:] = 0.0
            q[:, ::16] = np.float16(1e-3)
        k = (rng.normal(size=(nq, kv_heads * head)) * 0.25).astype(np.float16)
        v = (rng.normal(size=(nq, kv_heads * head)) * 0.25).astype(np.float16)
        kc = (rng.normal(size=(2, block, kv_heads, head)) * 0.25).astype(np.float16)
        vc = (rng.normal(size=kc.shape) * 0.25).astype(np.float16)
        table = np.array([[1, 0]], dtype=np.int32)
        if scale is None:
            kc[table[0, 0], 5] = np.nan
        else:
            kc[:] = np.float16(1e-3)
            vc[:] = np.float16(0.5)
        ids = np.full((nq, capacity), -1, dtype=np.int32)
        counts = np.zeros((nq,), dtype=np.int32)
        # Row 0: empty -> 0.0
        counts[0] = 0
        # Row 1: finite tokens [0, 1, 2]
        ids[1, :3] = [0, 1, 2]
        counts[1] = 3
        # Row 2: includes poisoned token 5
        ids[2, :3] = [1, 5, 2]
        counts[2] = 3
        feeds = dict(
            q=q,
            k=k,
            v=v,
            kc=kc,
            vc=vc,
            cum=np.array([0, nq], np.int32),
            past=np.array([past], np.int32),
            table=table,
            ids=ids,
            counts=counts,
            cos=np.ones((past + nq + 4, head // 2), dtype=np.float16),
            sin=np.zeros((past + nq + 4, head // 2), dtype=np.float16),
            metadata=np.array([nq, 0, capacity, 0, capacity], dtype=np.int32),
        )
        inputs = [
            _input(name, feeds[name]) if name else ir.Value(name="")
            for name in (
                "q",
                "k",
                "v",
                "kc",
                "vc",
                "cum",
                "past",
                "table",
                "",
                "ids",
                "counts",
                "",
                "",
                "",
                "cos",
                "sin",
                "",
                "",
                "",
                "",
                "",
                "metadata",
            )
        ]
        outputs = [_input("out", q), _input("present_k", kc), _input("present_v", vc)]
        attrs = dict(
            num_heads=heads,
            kv_num_heads=kv_heads,
            attention_mode="selected_only",
            selected_kv_source="main",
            is_causal=1,
            do_rotary=0,
        )
        if scale is not None:
            attrs["scale"] = float(scale)
        out = _session("SparsePagedAttention", inputs, outputs, attrs).run(None, feeds)[0]
        np.testing.assert_array_equal(out[0], 0.0)
        assert np.all(np.isfinite(out[1]))
        if scale is None:
            assert np.all(np.isnan(out[2]))
        else:
            np.testing.assert_allclose(out[1], np.full(heads * head, 0.5, dtype=np.float16), atol=1e-2)

    # GQA-8 multi-partition (nq=3 -> 10 partitions) and single-partition (nq=17 -> 1 partition)
    gqa8_env = {
        "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
        "ORT_MLX_QWEN4_SPARSE_GQA8": "1",
        "ORT_MLX_QWEN4_SPARSE_PREFILL": "1",
    }
    run_nan_case(3, 64, gqa8_env)
    run_nan_case(17, 64, gqa8_env)
    run_nan_case(3, 64, gqa8_env, scale=3e38)
    # sparse_qwen4 fused & two-pass
    run_nan_case(
        3,
        2051,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "0",
            "ORT_MLX_QWEN4_SPARSE_FUSED": "1",
        },
    )
    run_nan_case(
        3,
        2051,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "0",
            "ORT_MLX_QWEN4_SPARSE_FUSED": "0",
        },
    )


def test_qwen4_qsa_overflow_nan_ordering_and_multichunk(monkeypatch):
    """Covers: (1) fused QSA capacity overflow falls through to non-fatal contract,
    (2) QSA NaN score ordering places finite/zero scores ahead of NaN, and
    (3) multi-chunk QSA score crossing (> 16 MiB score scratch)."""
    head, heads, ratio, rotary = 128, 4, 4, 64

    def build_qsa(rows, budget, capacity, state, buffer, feeds):
        in_names = [
            "query",
            "key",
            "qnorm",
            "knorm",
            "cos",
            "sin",
            "cum",
            "past",
            "",
            "",
            "",
            "",
            "state",
            "buffer",
            "",
            "lengths",
        ]
        ins = [_input(name, feeds[name]) if name else ir.Value(name="") for name in in_names]
        outs = [
            m.tensor("indices", ir.DataType.INT32, [rows, budget + ratio - 1]),
            m.tensor("counts", ir.DataType.INT32, [rows]),
            _input("present", state),
            _input("tail", buffer),
            ir.Value(name=""),
            _input("new_lengths", feeds["lengths"]),
        ]
        attrs = dict(
            policy_mode="qsa",
            compress_ratio=ratio,
            state_capacity=capacity,
            token_budget=budget,
            epsilon=1e-6,
        )
        return _session("PackedSparseAttentionIndexer", ins, outs, attrs)

    # 1. Capacity overflow with fused QSA enabled: must NOT error; must keep state & emit -1 / 0.
    monkeypatch.setenv("ORT_MLX_QWEN4_FUSED_QSA", "1")
    cap = 4
    old, rows, budget = 12, 8, 16  # (12 + 8) // 4 = 5 > capacity=4
    state_ov = np.ones((1, cap, head), dtype=np.float16)
    buf_ov = np.zeros((1, 2 * ratio - 1, head), dtype=np.float16)
    feeds_ov = dict(
        query=np.zeros((rows, heads * head), dtype=np.float16),
        key=np.zeros((rows, head), dtype=np.float16),
        qnorm=np.ones((head,), dtype=np.float16),
        knorm=np.ones((head,), dtype=np.float16),
        cos=np.ones((32, rotary), dtype=np.float16),
        sin=np.zeros((32, rotary), dtype=np.float16),
        cum=np.array([0, rows], np.int32),
        past=np.array([old], np.int32),
        state=state_ov,
        buffer=buf_ov,
        lengths=np.array([[old // ratio, old % ratio]], np.int32),
    )
    ids_ov, cnt_ov, st_ov, _, len_ov = build_qsa(rows, budget, cap, state_ov, buf_ov, feeds_ov).run(
        None, feeds_ov
    )
    np.testing.assert_array_equal(ids_ov, -1)
    np.testing.assert_array_equal(cnt_ov, 0)
    np.testing.assert_array_equal(st_ov, state_ov)
    np.testing.assert_array_equal(len_ov, [[3, 0]])

    # 2. NaN score ordering: block 0 has NaN, block 1 has 0.0 score, block 2 has positive score.
    # Budget K=2 blocks -> must select block 2 (positive) then block 1 (zero), NOT block 0 (NaN).
    old_n, rows_n, budget_n, cap_n = 16, 1, 8, 8  # vis = 4 blocks (0..3), K = 2
    state_n = np.zeros((1, cap_n, head), dtype=np.float16)
    state_n[0, 0] = np.nan  # block 0 -> NaN score
    state_n[0, 1] = 0.0     # block 1 -> 0.0 score
    state_n[0, 2] = 1.0     # block 2 -> positive score
    state_n[0, 3] = -1.0    # block 3 -> 0.0 score after ReLU
    buf_n = np.zeros((1, 2 * ratio - 1, head), dtype=np.float16)
    feeds_n = dict(
        query=np.ones((rows_n, heads * head), dtype=np.float16),
        key=np.zeros((rows_n, head), dtype=np.float16),
        qnorm=np.ones((head,), dtype=np.float16),
        knorm=np.ones((head,), dtype=np.float16),
        cos=np.ones((32, rotary), dtype=np.float16),
        sin=np.zeros((32, rotary), dtype=np.float16),
        cum=np.array([0, rows_n], np.int32),
        past=np.array([old_n], np.int32),
        state=state_n,
        buffer=buf_n,
        lengths=np.array([[old_n // ratio, old_n % ratio]], np.int32),
    )
    monkeypatch.setenv("ORT_MLX_QWEN4_FUSED_QSA", "1")
    ids_f, cnt_f, *_ = build_qsa(rows_n, budget_n, cap_n, state_n, buf_n, feeds_n).run(None, feeds_n)
    monkeypatch.setenv("ORT_MLX_QWEN4_FUSED_QSA", "0")
    ids_r, cnt_r, *_ = build_qsa(rows_n, budget_n, cap_n, state_n, buf_n, feeds_n).run(None, feeds_n)
    np.testing.assert_array_equal(cnt_f, cnt_r)
    np.testing.assert_array_equal(ids_f, ids_r)
    # Block 2 (tokens 8..11) first, then block 1 (tokens 4..7), then tail token 16; NaN block 0 excluded.
    np.testing.assert_array_equal(ids_f[0, :9], [8, 9, 10, 11, 4, 5, 6, 7, 16])

    # 3. Multi-chunk QSA score crossing: blocks=5000 -> max_chunk_rows=838 < rows=900 (2 chunks).
    rng = np.random.default_rng(4242)
    old_c, rows_c, budget_c, cap_c = 19100, 900, 16, 5004  # total=20000 -> blocks=5000
    state_c = (rng.normal(size=(1, cap_c, head)) * 0.25).astype(np.float16)
    buf_c = np.zeros((1, 2 * ratio - 1, head), dtype=np.float16)
    feeds_c = dict(
        query=(rng.normal(size=(rows_c, heads * head)) * 0.25).astype(np.float16),
        key=(rng.normal(size=(rows_c, head)) * 0.25).astype(np.float16),
        qnorm=np.ones((head,), dtype=np.float16),
        knorm=np.ones((head,), dtype=np.float16),
        cos=np.ones((old_c + rows_c + 4, rotary), dtype=np.float16),
        sin=np.zeros((old_c + rows_c + 4, rotary), dtype=np.float16),
        cum=np.array([0, rows_c], np.int32),
        past=np.array([old_c], np.int32),
        state=state_c,
        buffer=buf_c,
        lengths=np.array([[old_c // ratio, old_c % ratio]], np.int32),
    )
    monkeypatch.setenv("ORT_MLX_QWEN4_FUSED_QSA", "1")
    ids_cf, cnt_cf, *_ = build_qsa(rows_c, budget_c, cap_c, state_c, buf_c, feeds_c).run(None, feeds_c)
    monkeypatch.setenv("ORT_MLX_QWEN4_FUSED_QSA", "0")
    ids_cr, cnt_cr, *_ = build_qsa(rows_c, budget_c, cap_c, state_c, buf_c, feeds_c).run(None, feeds_c)
    np.testing.assert_array_equal(cnt_cf, cnt_cr)
    # Check rows in both chunk 0 (row 0, row 837) and chunk 1 (row 838, row 899).
    for r in (0, 837, 838, 899):
        np.testing.assert_array_equal(ids_cf[r], ids_cr[r])


def test_qwen4_nax_sparse_and_qsa_dispatch_trace(tmp_path):
    """Subprocess ONNXRUNTIME_EP_MLX_TRACE dispatch proof under default env settings
    for GQA-8 SparsePagedAttention and fused QSA indexer on Metal 4.0 NAX hardware."""
    import os
    import subprocess
    import sys

    if not _ep_and_host_support_metal4_nax():
        pytest.skip(
            "Metal 4.0 NAX sparse/QSA trace test requires macOS 26.2+ on Apple M5+ with NAX EP build"
        )

    trace_path = tmp_path / "qwen4_sparse_trace.json"
    env = os.environ.copy()
    env["ONNXRUNTIME_EP_MLX_TRACE"] = str(trace_path)
    for key in (
        "ORT_MLX_QWEN4_SPARSE_DIRECT",
        "ORT_MLX_QWEN4_SPARSE_GQA8",
        "ORT_MLX_QWEN4_FUSED_QSA",
    ):
        env.pop(key, None)
    test_dirs = [os.path.dirname(__file__), os.path.dirname(os.path.dirname(__file__))]
    existing_pp = env.get("PYTHONPATH")
    if existing_pp:
        test_dirs.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(test_dirs)
    code = (
        "import os, numpy as np, onnxruntime as ort, onnx_ir as ir, test_qwen4_sparse as t, _models as m; "
        "ort.register_execution_provider_library('MLXExecutionProvider', os.environ['ONNXRUNTIME_MLX_EP_LIB']); "
        "rng = np.random.default_rng(7); "
        "nq, past, cap, block, h, kv, d = 4, 64, 64, 256, 16, 2, 256; "
        "q = (rng.normal(size=(nq, h * d)) * 0.25).astype(np.float16); "
        "k = (rng.normal(size=(nq, kv * d)) * 0.25).astype(np.float16); "
        "v = (rng.normal(size=(nq, kv * d)) * 0.25).astype(np.float16); "
        "kc = (rng.normal(size=(2, block, kv, d)) * 0.25).astype(np.float16); "
        "vc = (rng.normal(size=kc.shape) * 0.25).astype(np.float16); "
        "ids = np.full((nq, cap), -1, dtype=np.int32); ids[:, :4] = [0, 1, 2, 3]; "
        "feeds = dict(q=q, k=k, v=v, kc=kc, vc=vc, cum=np.array([0, nq], np.int32), "
        "past=np.array([past], np.int32), table=np.array([[0, 1]], np.int32), ids=ids, "
        "counts=np.full((nq,), 4, np.int32), cos=np.ones((80, d // 2), np.float16), "
        "sin=np.zeros((80, d // 2), np.float16), metadata=np.array([nq, 0, cap, 0, cap], np.int32)); "
        "names = ('q','k','v','kc','vc','cum','past','table','','ids','counts','','','','cos','sin','','','','','','metadata'); "
        "ins = [t._input(n, feeds[n]) if n else ir.Value(name='') for n in names]; "
        "outs = [t._input('out', q), t._input('pk', kc), t._input('pv', vc)]; "
        "t._session('SparsePagedAttention', ins, outs, dict(num_heads=h, kv_num_heads=kv, "
        "attention_mode='selected_only', selected_kv_source='main', is_causal=1, do_rotary=0)).run(None, feeds); "
        "st = (rng.normal(size=(1, 16, 128)) * 0.25).astype(np.float16); "
        "buf = np.zeros((1, 7, 128), np.float16); "
        "qf = dict(query=np.ones((4, 512), np.float16), key=np.ones((4, 128), np.float16), "
        "qnorm=np.ones((128,), np.float16), knorm=np.ones((128,), np.float16), "
        "cos=np.ones((64, 64), np.float16), sin=np.zeros((64, 64), np.float16), "
        "cum=np.array([0, 4], np.int32), past=np.array([16], np.int32), state=st, buffer=buf, "
        "lengths=np.array([[4, 0]], np.int32)); "
        "qnames = ('query','key','qnorm','knorm','cos','sin','cum','past','','','','','state','buffer','','lengths'); "
        "qins = [t._input(n, qf[n]) if n else ir.Value(name='') for n in qnames]; "
        "qouts = [m.tensor('i', ir.DataType.INT32, [4, 19]), m.tensor('c', ir.DataType.INT32, [4]), "
        "t._input('p', st), t._input('t', buf), ir.Value(name=''), t._input('l', qf['lengths'])]; "
        "t._session('PackedSparseAttentionIndexer', qins, qouts, dict(policy_mode='qsa', "
        "compress_ratio=4, state_capacity=16, token_budget=16, epsilon=1e-6)).run(None, qf)"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"trace subprocess failed: {proc.stderr}"
    trace_text = trace_path.read_text()
    assert "paged_sparse_gqa8_direct_kv" in trace_text, "expected GQA-8 sparse Metal kernel dispatch"
    assert "mlx_qwen4_qsa_indexer" in trace_text, "expected fused QSA Metal kernel dispatch"


def _ep_and_host_support_metal4_nax() -> bool:
    """Return True iff the host OS/GPU and built EP binary support Metal 4.0 NAX."""
    import os
    import platform
    import re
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
        if b"ort_qwen4_sparse_attn_gqa8_partials" not in fh.read():
            return False
    # Probe Apple GPU family/tier directly from IOKit (no dependency on optional Python mlx).
    try:
        ioreg = subprocess.run(
            ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    match = re.search(r'"MetalPluginClassName"\s*=\s*"AGXG(\d+)([A-Za-z])Device"', ioreg.stdout)
    if not match:
        return False
    gen = int(match.group(1))
    tier = match.group(2).lower()
    return gen >= (18 if tier == "p" else 17)


def test_qwen4_sparse_attn_repeated_neg_inf_and_post_dot_scale(monkeypatch):
    """Repeated -inf logits ([-inf, -inf, 0]) and large post-dot scale (q=2, k=0, scale=3e38)
    must not produce NaN across GQA-8 single/multi-partition and sparse_qwen4 fused/two-pass."""
    heads, kv_heads, head, block, past = 16, 2, 256, 256, 64

    def run_case(nq, capacity, env_overrides):
        for k_env, v_env in env_overrides.items():
            monkeypatch.setenv(k_env, v_env)
        q = np.full((nq, heads * head), 2.0, dtype=np.float16)
        k = np.zeros((nq, kv_heads * head), dtype=np.float16)
        v = np.zeros((nq, kv_heads * head), dtype=np.float16)
        kc = np.zeros((2, block, kv_heads, head), dtype=np.float16)
        vc = np.zeros((2, block, kv_heads, head), dtype=np.float16)
        table = np.array([[1, 0]], dtype=np.int32)
        # Slots 0, 1: k=-1 -> (q.k)*3e38 = -inf; Slot 2: k=0 -> (q.k)*3e38 = 0.0 (would be NaN if q*scale first!).
        kc[table[0, 0], 0] = np.float16(-1.0)
        kc[table[0, 0], 1] = np.float16(-1.0)
        vc[table[0, 0], 0] = np.float16(-2.0)
        vc[table[0, 0], 1] = np.float16(-3.0)
        kc[table[0, 0], 2] = np.float16(0.0)
        vc[table[0, 0], 2] = np.float16(0.75)

        ids = np.full((nq, capacity), -1, dtype=np.int32)
        counts = np.zeros((nq,), dtype=np.int32)
        # Row 0: same-partition repeated -inf followed by 0.0 -> [0, 1, 2]
        ids[0, :3] = [0, 1, 2]
        counts[0] = 3
        # Row 1: multi-partition spread (8 -inf tokens in oct 0, finite token 2 in oct 1)
        ids[1, :8] = [0, 1, 0, 1, 0, 1, 0, 1]
        ids[1, 8] = 2
        counts[1] = 9

        feeds = dict(
            q=q,
            k=k,
            v=v,
            kc=kc,
            vc=vc,
            cum=np.array([0, nq], np.int32),
            past=np.array([past], np.int32),
            table=table,
            ids=ids,
            counts=counts,
            cos=np.ones((past + nq + 4, head // 2), np.float16),
            sin=np.zeros((past + nq + 4, head // 2), np.float16),
            metadata=np.array([nq, 0, capacity, 0, capacity], np.int32),
        )
        names = (
            "q",
            "k",
            "v",
            "kc",
            "vc",
            "cum",
            "past",
            "table",
            "",
            "ids",
            "counts",
            "",
            "",
            "",
            "cos",
            "sin",
            "",
            "",
            "",
            "",
            "",
            "metadata",
        )
        inputs = [_input(n, feeds[n]) if n else ir.Value(name="") for n in names]
        outputs = [_input("out", q), _input("pk", kc), _input("pv", vc)]
        attrs = dict(
            num_heads=heads,
            kv_num_heads=kv_heads,
            attention_mode="selected_only",
            selected_kv_source="main",
            is_causal=1,
            do_rotary=0,
            scale=3e38,
        )
        out = _session("SparsePagedAttention", inputs, outputs, attrs).run(None, feeds)[0]
        expected = np.full(heads * head, 0.75, dtype=np.float16)
        np.testing.assert_allclose(out[0], expected, atol=1e-2)
        np.testing.assert_allclose(out[1], expected, atol=1e-2)

    gqa8_env = {
        "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
        "ORT_MLX_QWEN4_SPARSE_GQA8": "1",
        "ORT_MLX_QWEN4_SPARSE_PREFILL": "1",
    }
    run_case(3, 64, gqa8_env)
    run_case(17, 64, gqa8_env)
    run_case(
        3,
        2051,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "0",
            "ORT_MLX_QWEN4_SPARSE_FUSED": "1",
        },
    )
    run_case(
        3,
        2051,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "0",
            "ORT_MLX_QWEN4_SPARSE_FUSED": "0",
        },
    )


def test_qwen4_qsa_rope_bounds_error_when_past_plus_rows_exceeds_cos_cache(monkeypatch):
    """Fused QSA must reject past + rows > cos_cache.shape[0] instead of silently clamping."""
    heads, head, rotary, ratio, cap, budget = 4, 128, 64, 4, 8, 8
    old, rows, positions = 4, 4, 6  # past + rows = 8 > positions = 6
    state = np.zeros((1, cap, head), dtype=np.float16)
    buf = np.zeros((1, 2 * ratio - 1, head), dtype=np.float16)
    feeds = dict(
        query=np.zeros((rows, heads * head), dtype=np.float16),
        key=np.zeros((rows, head), dtype=np.float16),
        qnorm=np.ones((head,), dtype=np.float16),
        knorm=np.ones((head,), dtype=np.float16),
        cos=np.ones((positions, rotary), dtype=np.float16),
        sin=np.zeros((positions, rotary), dtype=np.float16),
        cum=np.array([0, rows], np.int32),
        past=np.array([old], np.int32),
        state=state,
        buffer=buf,
        lengths=np.array([[old // ratio, old % ratio]], np.int32),
    )
    in_names = [
        "query",
        "key",
        "qnorm",
        "knorm",
        "cos",
        "sin",
        "cum",
        "past",
        "",
        "",
        "",
        "",
        "state",
        "buffer",
        "",
        "lengths",
    ]
    attrs = dict(
        policy_mode="qsa",
        compress_ratio=ratio,
        state_capacity=cap,
        token_budget=budget,
        epsilon=1e-6,
    )
    for fused in ("1", "0"):
        ins = [_input(name, feeds[name]) if name else ir.Value(name="") for name in in_names]
        outs = [
            m.tensor("indices", ir.DataType.INT32, [rows, budget + ratio - 1]),
            m.tensor("counts", ir.DataType.INT32, [rows]),
            _input("present", state),
            _input("tail", buf),
            ir.Value(name=""),
            _input("new_lengths", feeds["lengths"]),
        ]
        monkeypatch.setenv("ORT_MLX_QWEN4_FUSED_QSA", fused)
        with pytest.raises(Exception, match="RoPE cache positions"):
            _session("PackedSparseAttentionIndexer", ins, outs, attrs).run(None, feeds)


def test_qwen4_sparse_attn_nonfinite_and_empty_edge_cases(monkeypatch):
    """Verify sparse attention edge-case semantics across GQA-8 (nq=4, nq=17) and sparse_qwen4
    (fused and two-pass):
    - Row 0: empty selection (count=0) -> 0.0
    - Row 1: nonempty all -inf scores -> NaN (0/0)
    - Row 2: +inf score via finite overflow (q=2, k=1, scale=3e38) -> NaN
    - Row 3: zero-mass partition with -inf score and +inf value merged with finite partition -> NaN
    """
    heads, kv_heads, head, block, past = 16, 2, 256, 256, 64

    def run_case(nq, capacity, env_overrides):
        for k_env, v_env in env_overrides.items():
            monkeypatch.setenv(k_env, v_env)
        q = np.full((nq, heads * head), 2.0, dtype=np.float16)
        k = np.zeros((nq, kv_heads * head), dtype=np.float16)
        v = np.zeros((nq, kv_heads * head), dtype=np.float16)
        kc = np.zeros((2, block, kv_heads, head), dtype=np.float16)
        vc = np.zeros((2, block, kv_heads, head), dtype=np.float16)
        table = np.array([[1, 0]], dtype=np.int32)
        # Slot 0: k=-1 -> score = -inf, v = 1.0
        kc[table[0, 0], 0] = np.float16(-1.0)
        vc[table[0, 0], 0] = np.float16(1.0)
        # Slot 1: k=+1 -> score = +inf, v = 0.5
        kc[table[0, 0], 1] = np.float16(1.0)
        vc[table[0, 0], 1] = np.float16(0.5)
        # Slot 2: k=0 -> score = 0.0, v = 0.75
        kc[table[0, 0], 2] = np.float16(0.0)
        vc[table[0, 0], 2] = np.float16(0.75)
        # Slot 3: k=-1 -> score = -inf, v = +inf (0 * inf = NaN)
        kc[table[0, 0], 3] = np.float16(-1.0)
        vc[table[0, 0], 3] = np.float16(np.inf)

        ids = np.full((nq, capacity), -1, dtype=np.int32)
        counts = np.zeros((nq,), dtype=np.int32)
        # Row 0: empty selection
        counts[0] = 0
        # Row 1: nonempty all -inf scores
        ids[1, :2] = [0, 0]
        counts[1] = 2
        # Row 2: +inf score via finite overflow
        ids[2, :2] = [1, 2]
        counts[2] = 2
        # Row 3: finite-v -inf at j=0, +inf-v -inf at j=1..7, finite score+v at j=8.
        # In both contiguous-8 (GQA-8) and strided-8/32 (sparse_qwen4) partitionings, the
        # finite-mass partition has purely finite values while another zero-mass partition has 0*inf.
        ids[3, :8] = [0] + [3] * 7
        ids[3, 8] = 2
        counts[3] = 9

        feeds = dict(
            q=q,
            k=k,
            v=v,
            kc=kc,
            vc=vc,
            cum=np.array([0, nq], np.int32),
            past=np.array([past], np.int32),
            table=table,
            ids=ids,
            counts=counts,
            cos=np.ones((past + nq + 4, head // 2), np.float16),
            sin=np.zeros((past + nq + 4, head // 2), np.float16),
            metadata=np.array([nq, 0, capacity, 0, capacity], np.int32),
        )
        names = (
            "q",
            "k",
            "v",
            "kc",
            "vc",
            "cum",
            "past",
            "table",
            "",
            "ids",
            "counts",
            "",
            "",
            "",
            "cos",
            "sin",
            "",
            "",
            "",
            "",
            "",
            "metadata",
        )
        inputs = [_input(n, feeds[n]) if n else ir.Value(name="") for n in names]
        outputs = [_input("out", q), _input("pk", kc), _input("pv", vc)]
        attrs = dict(
            num_heads=heads,
            kv_num_heads=kv_heads,
            attention_mode="selected_only",
            selected_kv_source="main",
            is_causal=1,
            do_rotary=0,
            scale=3e38,
        )
        out = _session("SparsePagedAttention", inputs, outputs, attrs).run(None, feeds)[0]
        np.testing.assert_array_equal(out[0], np.zeros(heads * head, dtype=np.float16))
        assert np.all(np.isnan(out[1])), "nonempty all -inf selection must return NaN"
        assert np.all(np.isnan(out[2])), "+inf score via finite overflow must return NaN"
        assert np.all(np.isnan(out[3])), "zero-mass partition 0*inf must propagate NaN across merge"

    gqa8_env = {
        "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
        "ORT_MLX_QWEN4_SPARSE_GQA8": "1",
        "ORT_MLX_QWEN4_SPARSE_PREFILL": "1",
    }
    run_case(4, 64, gqa8_env)
    run_case(17, 64, gqa8_env)
    run_case(
        4,
        2051,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "0",
            "ORT_MLX_QWEN4_SPARSE_FUSED": "1",
        },
    )
    run_case(
        4,
        2051,
        {
            "ORT_MLX_QWEN4_SPARSE_DIRECT": "1",
            "ORT_MLX_QWEN4_SPARSE_GQA8": "0",
            "ORT_MLX_QWEN4_SPARSE_FUSED": "0",
        },
    )



