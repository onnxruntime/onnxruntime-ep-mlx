"""GPU reference checks for Qwen4's packed QSA operators."""

import math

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





