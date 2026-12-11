"""Focused quantized operator contracts, with independent exact-valued oracles."""

import json
import os
from pathlib import Path
import subprocess
import sys

import ml_dtypes
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

import _models as m
from test_matmulnbits_asym import _matmulnbits_model
from test_qmoe import _qmoe_model


def _freeze_nbits_parameters(model, feeds):
    proto = onnx.load_from_string(model)
    for name in list(feeds):
        if name != "a":
            proto.graph.initializer.append(numpy_helper.from_array(feeds.pop(name), name))
    inputs = [value for value in proto.graph.input if value.name == "a"]
    del proto.graph.input[:]
    proto.graph.input.extend(inputs)
    return proto.SerializeToString()


@pytest.mark.parametrize("rows,k,n,asymmetric", [
    (7, 64, 32, False), (8, 128, 64, False), (8, 5120, 96, False),
    (8, 128, 64, True), (8, 128, 33, False), (8, 96, 32, False),
    (1, 64, 32, False),
])
def test_small_m_mma_fp16_reference_and_fallbacks(monkeypatch, rows, k, n, asymmetric):
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", "1")
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_SMALL_M_MMA", "1")
    model, feeds = _matmulnbits_model(
        M=rows, K=k, N=n, block=32, asymmetric=asymmetric, dtype=m.DataType.FLOAT16,
    )
    packed = feeds["b"]
    quantized = np.stack([packed & 15, packed >> 4], axis=-1).reshape(n, -1)[:, :k]
    blocks = (k + 31) // 32
    if asymmetric:
        packed_zp = feeds["zero_points"].reshape(n, -1)
        zero_points = np.stack([packed_zp & 15, packed_zp >> 4], axis=-1)
        zero_points = zero_points.reshape(n, -1)[:, :blocks].repeat(32, axis=1)[:, :k]
    else:
        zero_points = 8
    scales = feeds["scales"].reshape(n, blocks).repeat(32, axis=1)[:, :k]
    weights = (quantized.astype(np.int16) - zero_points).astype(np.float16) * scales
    expected = feeds["a"].astype(np.float32) @ weights.astype(np.float32).T
    model = _freeze_nbits_parameters(model, feeds)
    session = ort.InferenceSession(model, providers=m.EP_PROVIDERS)
    session.disable_fallback()
    m.assert_mlx_claims(model, feeds)
    np.testing.assert_allclose(session.run(None, feeds)[0], expected, rtol=2e-3, atol=5e-3)


@pytest.mark.parametrize("rows,selected", [(7, True), (1, False)])
def test_small_m_mma_dispatch_trace(tmp_path, rows, selected):
    trace = tmp_path / "mma.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_small_m_mma_fp16_reference_and_fallbacks[{rows}-64-32-False]",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace)},
    )
    events = json.loads(trace.read_text())
    assert ("mlx_int4_small_m_mma_fp32" in json.dumps(events)) == selected


def test_small_m_mma_keeps_fp32_running_sums(monkeypatch):
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", "1")
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_SMALL_M_MMA", "1")
    model, feeds = _matmulnbits_model(
        M=8, K=5120, N=32, block=32, asymmetric=False, dtype=m.DataType.FLOAT16,
    )
    feeds["b"].fill(0xff)
    feeds["scales"].fill(1)
    feeds["a"].fill(32)
    feeds["a"][:, :, 2560:] = -32
    model = _freeze_nbits_parameters(model, feeds)
    session = ort.InferenceSession(model, providers=m.EP_PROVIDERS)
    session.disable_fallback()
    actual = session.run(None, feeds)[0]
    np.testing.assert_array_equal(actual, np.zeros((1, 8, 32), np.float16))


@pytest.mark.parametrize("offset", [1, 3])
@pytest.mark.parametrize("mma", [False, True])
def test_small_m_mma_contiguous_offset_activation(monkeypatch, offset, mma):
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", "1")
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_SMALL_M_MMA", str(int(mma)))
    model, feeds = _matmulnbits_model(
        M=8, K=64, N=32, block=32, asymmetric=False, dtype=m.DataType.FLOAT16,
    )
    feeds["b"].fill(0x99)
    feeds["scales"].fill(0.125)
    expected = feeds["a"].astype(np.float32).sum(axis=-1, keepdims=True) * 0.125
    expected = np.repeat(expected, 32, axis=-1)
    model = _freeze_nbits_parameters(model, feeds)
    proto = onnx.load_from_string(model)
    proto.graph.node[0].input[0] = "offset_a"
    proto.graph.initializer.extend([
        numpy_helper.from_array(np.array([offset], np.int64), "starts"),
        numpy_helper.from_array(np.array([offset + 512], np.int64), "ends"),
        numpy_helper.from_array(np.array([2], np.int64), "axes"),
        numpy_helper.from_array(np.array([1, 8, 64], np.int64), "shape"),
    ])
    proto.graph.node.insert(0, helper.make_node("Reshape", ["flat_a", "shape"], ["offset_a"]))
    proto.graph.node.insert(0, helper.make_node("Slice", ["a", "starts", "ends", "axes"], ["flat_a"]))
    proto.graph.input[0].CopyFrom(helper.make_tensor_value_info(
        "a", TensorProto.FLOAT16, [1, 1, offset + 512]))
    feeds["a"] = np.pad(feeds["a"].reshape(-1), (offset, 0)).reshape(1, 1, -1)
    session = ort.InferenceSession(proto.SerializeToString(), providers=m.EP_PROVIDERS)
    session.disable_fallback()
    np.testing.assert_allclose(session.run(None, feeds)[0], expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("k", [64, 51])
@pytest.mark.parametrize("intermediate", [False, True])
def test_matmulnbits_live_weight_replay(monkeypatch, eager, k, intermediate):
    if eager:
        monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", "1")
    else:
        monkeypatch.delenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", raising=False)
    model, feeds = _matmulnbits_model(M=1, K=k, N=4, block=32, asymmetric=False)
    if intermediate:
        proto = onnx.load_from_string(model)
        proto.graph.node[0].input[1] = "live_b"
        proto.graph.node.insert(0, helper.make_node("Identity", ["b"], ["live_b"]))
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        model = proto.SerializeToString()
    else:
        options = ort.SessionOptions()
    feeds["a"].fill(1)
    feeds["scales"].fill(1)
    feeds["b"].fill(0x88)
    session = ort.InferenceSession(model, options, providers=m.EP_PROVIDERS)
    m.assert_mlx_claims(model, feeds)
    for value in [0x88, 0x99, 0x77]:
        feeds["b"].fill(value)
        expected = np.full((1, 1, 4), k * ((value & 15) - 8), np.float32)
        np.testing.assert_array_equal(session.run(None, feeds)[0], expected)
        feeds["b"] = feeds["b"].copy()
        np.testing.assert_array_equal(session.run(None, feeds)[0], expected)


@pytest.mark.parametrize("k", [64, 51])
def test_matmulnbits_live_weight_compiled_route(tmp_path, k):
    trace = tmp_path / "trace.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmulnbits_live_weight_replay[False-{k}-False]",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace)},
    )
    events = json.loads(trace.read_text())
    paths = [e["args"] for e in events if e.get("cat") == "ep.path"
             and e.get("args", {}).get("ops") == "MatMulNBits"]
    assert any(p["cache"] == "HIT" and p["path"] != "eager" for p in paths), paths


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("block", [16, 32, 256])
@pytest.mark.parametrize("floating_zp", [False, True])
@pytest.mark.parametrize("initializer", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
def test_matmulnbits_bits_float_zero_point_bias(bits, block, floating_zp, initializer, dtype):
    k, n = block + 3, 4
    blocks = 2
    pack = 8 // bits
    midpoint = 1 << (bits - 1)
    packed = sum((midpoint + 1) << (lane * bits) for lane in range(pack))
    b = np.full((n, blocks, block // pack), packed, np.uint8)
    scales = np.full((n, blocks), 0.5, dtype)
    tensor_type = helper.np_dtype_to_tensor_dtype(scales.dtype)
    zp = (
        np.full((n, blocks), midpoint - 0.5, dtype)
        if floating_zp
        else np.full((n, (blocks + pack - 1) // pack),
                     sum(midpoint << (lane * bits) for lane in range(pack)), np.uint8)
    )
    inputs = [
        helper.make_tensor_value_info("a", tensor_type, [1, k]),
        helper.make_tensor_value_info("b", TensorProto.UINT8, list(b.shape)),
        helper.make_tensor_value_info("s", tensor_type, list(scales.shape)),
        helper.make_tensor_value_info("zp", tensor_type if floating_zp else TensorProto.UINT8, list(zp.shape)),
        helper.make_tensor_value_info("bias", tensor_type, [n]),
    ]
    feeds = {"a": np.zeros((1, k), dtype), "b": b, "s": scales,
             "zp": zp, "bias": np.arange(n, dtype=np.float32).astype(dtype)}
    feeds["a"][:, :4] = 1
    feeds["a"][:, -3:] = 1
    inits = []
    if initializer:
        for name in ["b", "s", "zp"]:
            inits.append(numpy_helper.from_array(feeds.pop(name), name))
        inputs = [v for v in inputs if v.name not in {"b", "s", "zp"}]
    node = helper.make_node("MatMulNBits", ["a", "b", "s", "zp", "", "bias"], ["y"],
                            domain="com.microsoft", K=k, N=n, block_size=block, bits=bits)
    proto = helper.make_model(
        helper.make_graph([node], "nbits", inputs,
                          [helper.make_tensor_value_info("y", tensor_type, [1, n])], inits),
        opset_imports=[helper.make_opsetid("", 24), helper.make_opsetid("com.microsoft", 1)],
        ir_version=11,
    )
    if dtype == ml_dtypes.bfloat16:
        casts = []
        for value in proto.graph.input:
            if value.type.tensor_type.elem_type == TensorProto.BFLOAT16:
                name = value.name
                value.name = f"{name}_fp32"
                value.type.tensor_type.elem_type = TensorProto.FLOAT
                feeds[value.name] = feeds.pop(name).astype(np.float32)
                casts.append(helper.make_node("Cast", [value.name], [name], to=TensorProto.BFLOAT16))
        proto.graph.node[0].output[0] = "y_bf16"
        proto.graph.node.extend([helper.make_node("Cast", ["y_bf16"], ["y"], to=TensorProto.FLOAT)])
        for cast in reversed(casts):
            proto.graph.node.insert(0, cast)
        proto.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT
    model = proto.SerializeToString()
    m.assert_mlx_claims(model, feeds)
    expected = np.arange(n, dtype=np.float32)[None] + 7 * (0.75 if floating_zp else 0.5)
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    actual = ort.InferenceSession(model, options, providers=["MLXExecutionProvider"]).run(None, feeds)[0]
    assert actual.dtype == np.dtype(np.float32 if dtype == ml_dtypes.bfloat16 else dtype)
    np.testing.assert_array_equal(actual.astype(np.float32), expected)


@pytest.mark.parametrize("width", [8, 24, 40])
@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("negative_axes", [False, True])
def test_gather_block_partial_tail(width, asymmetric, negative_axes):
    blocks = (width + 15) // 16
    scales = np.arange(1, 2 * blocks + 1, dtype=np.float32).reshape(2, blocks)
    names = ["data", "indices", "scales"] + (["zp"] if asymmetric else [])
    feeds = {"data": np.full((2, width // 2), 0x99, np.uint8),
             "indices": np.array([1, 0], np.int64), "scales": scales}
    if asymmetric:
        feeds["zp"] = np.full((2, (blocks + 1) // 2), 0x77, np.uint8)
    inputs = [helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(feeds[name].dtype),
                                           list(feeds[name].shape)) for name in names]
    node = helper.make_node("GatherBlockQuantized", names, ["y"], domain="com.microsoft",
                            bits=4, block_size=16, gather_axis=-2 if negative_axes else 0,
                            quantize_axis=-1 if negative_axes else 1)
    model = helper.make_model(
        helper.make_graph([node], "gather", inputs,
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, width])]),
        opset_imports=[helper.make_opsetid("", 24), helper.make_opsetid("com.microsoft", 1)],
        ir_version=11,
    ).SerializeToString()
    expected = np.repeat(scales[[1, 0]], 16, axis=1)[:, :width] * (2 if asymmetric else 1)
    m.assert_mlx_claims(model, feeds)
    m.assert_matches_ref(model, feeds, [expected], rtol=0, atol=0)


def _gather_nbits_model(bits, shape, block, zp, dtype=np.float32, indices=None,
                        gather_axis=0, quantize_axis=-1):
    """Packed uint8 GatherBlockQuantized model with an independent dequantized table."""
    rng = np.random.default_rng(bits * 101 + len(shape))
    width = shape[-1]
    blocks = (width + block - 1) // block
    codes = rng.integers(0, 1 << bits, shape, dtype=np.uint8)
    scales = rng.uniform(1 / 64, 2, shape[:-1] + (blocks,)).astype(dtype)
    zps = rng.integers(0, 1 << bits, shape[:-1] + (blocks,), dtype=np.uint8)
    offsets = zps if zp else np.full_like(zps, 1 << (bits - 1))
    table = ((codes.astype(np.float32) - np.repeat(offsets, block, -1)[..., :width])
             * np.repeat(scales.astype(np.float32), block, -1)[..., :width]).astype(dtype)
    inits = [numpy_helper.from_array(_pack_nbits(codes, bits), "data"),
             numpy_helper.from_array(scales, "scales")]
    names = ["data", "indices", "scales"]
    if zp:
        inits.append(numpy_helper.from_array(_pack_nbits(zps, bits), "zp"))
        names.append("zp")
    indices = np.array([[2, -1, 0], [7, -9, 1]], np.int64) if indices is None else indices
    bf16 = np.dtype(dtype) == np.dtype(ml_dtypes.bfloat16)
    tensor_type = TensorProto.FLOAT if bf16 else helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    nodes = [helper.make_node("GatherBlockQuantized", names, ["y_bf16" if bf16 else "y"],
                              domain="com.microsoft", bits=bits, block_size=block,
                              gather_axis=gather_axis, quantize_axis=quantize_axis)]
    if bf16:
        # Python ORT cannot return BF16; the exact widening Cast keeps every BF16 bit observable.
        nodes.append(helper.make_node("Cast", ["y_bf16"], ["y"], to=TensorProto.FLOAT))
    index_type = helper.np_dtype_to_tensor_dtype(indices.dtype)
    model = helper.make_model(
        helper.make_graph(nodes, "gather_nbits",
                          [helper.make_tensor_value_info("indices", index_type, None)],
                          [helper.make_tensor_value_info("y", tensor_type, None)], inits),
        opset_imports=[helper.make_opsetid("", 24), helper.make_opsetid("com.microsoft", 1)],
        ir_version=11,
    ).SerializeToString()
    valid = (indices >= -shape[0]) & (indices < shape[0])
    expected = table[np.where(valid, indices, 0)]
    expected[~valid] = 0
    return model, {"indices": indices}, expected.astype(np.float32) if bf16 else expected


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("shape", [(5, 72), (5, 3, 40)])
@pytest.mark.parametrize("zp", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
def test_gather_block_nbits_rank_and_zero_points(bits, shape, zp, dtype):
    model, feeds, expected = _gather_nbits_model(bits, shape, 16, zp, dtype)
    m.assert_mlx_claims(model, feeds)
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(model, options, providers=["MLXExecutionProvider"])
    actual = session.run(None, feeds)[0]
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)
    empty = np.zeros((0, 2), np.int64)
    assert session.run(None, {"indices": empty})[0].shape == (0, 2) + shape[1:]


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("zp", [False, True])
def test_gather_block_nbits_bf16_rank4_int32(bits, zp):
    indices = np.array([[3, -4], [4, 0], [-5, 1]], np.int32)
    model, feeds, expected = _gather_nbits_model(bits, (4, 2, 3, 40), 32, zp,
                                                 ml_dtypes.bfloat16, indices=indices)
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    actual = ort.InferenceSession(model, options, providers=["MLXExecutionProvider"]).run(None, feeds)[0]
    assert actual.shape == (3, 2, 2, 3, 40) and not actual[1, 0].any() and not actual[2, 0].any()
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("zp", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
def test_gather_block_decode_live_index_shapes(bits, zp, dtype):
    model, _, embedding = _gather_nbits_model(
        bits, (5, 64), 16, zp, dtype, indices=np.array([[2]], np.int64),
    )
    proto = onnx.load_from_string(model)
    gather = proto.graph.node[0]
    gather.name = "decode_embedding"
    gather.input[1] = "input_ids"
    gather.output[0] = "embedding"
    aux = helper.make_node(
        "GatherBlockQuantized", list(gather.input), ["aux_embedding"],
        name="aux_embedding", domain="com.microsoft", bits=bits, block_size=16,
    )
    aux.input[1] = "aux"
    tensor_type = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    nodes = [
        gather,
        helper.make_node(
            "GroupQueryAttention",
            ["embedding", "embedding", "embedding", "pk", "pv", "lengths", "total"],
            ["attention", "present_k", "present_v"], name="decode_attention",
            domain="com.microsoft", num_heads=1, kv_num_heads=1, do_rotary=0,
        ),
        aux,
        helper.make_node("Relu", ["aux_embedding"], ["aux_result"], name="aux_relu"),
    ]
    outputs = []
    for name, shape in [
        ("attention", [1, 1, 64]), ("present_k", [1, 1, 16, 64]),
        ("present_v", [1, 1, 16, 64]), ("aux_result", ["aux0", "aux1", 64]),
    ]:
        if dtype == ml_dtypes.bfloat16:
            nodes.append(helper.make_node("Cast", [name], [name + "_fp32"], to=TensorProto.FLOAT))
            name += "_fp32"
        outputs.append(helper.make_tensor_value_info(
            name, TensorProto.FLOAT if dtype == ml_dtypes.bfloat16 else tensor_type, shape,
        ))
    proto.graph.CopyFrom(helper.make_graph(
        nodes, "gbq_decode_live_shapes", [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 1]),
            helper.make_tensor_value_info("aux", TensorProto.INT64, ["aux0", "aux1"]),
            helper.make_tensor_value_info("pk", tensor_type, [1, 1, 16, 64]),
            helper.make_tensor_value_info("pv", tensor_type, [1, 1, 16, 64]),
            helper.make_tensor_value_info("lengths", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("total", TensorProto.INT32, [1]),
        ], outputs, list(proto.graph.initializer),
    ))
    feeds = {
        "input_ids": np.array([[2]], np.int64),
        "pk": np.zeros((1, 1, 16, 64), dtype),
        "pv": np.zeros((1, 1, 16, 64), dtype),
    }
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(proto.SerializeToString(), options,
                                   providers=["MLXExecutionProvider"])
    cpu_options = ort.SessionOptions()
    cpu_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    cpu = ort.InferenceSession(proto.SerializeToString(), cpu_options,
                                providers=["CPUExecutionProvider"]) if dtype == np.float32 else None
    for step, shape in enumerate([(1, 2), (2, 1), (2, 3), (0, 2), (1, 1), (1, 2), (2, 1)]):
        indices = np.resize(np.array([1, -1, 7, -9, 0, 2], np.int64), shape)
        feeds.update(aux=indices, lengths=np.array([step], np.int32),
                     total=np.array([step + 1], np.int32))
        if dtype == ml_dtypes.bfloat16:
            # Native BF16 cache inputs are required for the shared-KV decode detector.
            binding = session.io_binding()
            for name, value in feeds.items():
                if value.dtype == np.dtype(ml_dtypes.bfloat16):
                    binding.bind_input(name, "cpu", 0, TensorProto.BFLOAT16, value.shape,
                                       value.ctypes.data)
                else:
                    binding.bind_cpu_input(name, value)
            for output in session.get_outputs():
                binding.bind_output(output.name, "cpu")
            session.run_with_iobinding(binding)
            results = binding.copy_outputs_to_cpu()
        else:
            results = session.run(None, feeds)
        actual = results[-1]
        _, _, expected = _gather_nbits_model(bits, (5, 64), 16, zp, dtype, indices=indices)
        assert actual.shape == shape + (64,)
        np.testing.assert_array_equal(actual, np.maximum(expected, 0))
        # The past cache is zero: the current value's softmax weight is 1/(1+past*exp(-q.k/8)).
        score = np.square(embedding.astype(np.float32)).sum(axis=-1, keepdims=True) / 8
        attention = (embedding.astype(np.float32) / (1 + step * np.exp(-score))).astype(dtype)
        np.testing.assert_allclose(results[0].astype(np.float32), attention.astype(np.float32),
                                   rtol=0.01, atol=0.01)
        cache = np.zeros((1, 1, 16, 64), embedding.dtype)
        cache[:, :, step:step + 1] = embedding.reshape(1, 1, 1, 64)
        for present in results[1:3]:
            np.testing.assert_array_equal(present, cache)
        if cpu is not None:
            for result, reference in zip(results, cpu.run(None, feeds)):
                assert result.shape == reference.shape
                np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("zp", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_gather_block_decode_live_index_shapes_trace(tmp_path, bits, zp, dtype):
    trace = tmp_path / "gbq_decode.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_gather_block_decode_live_index_shapes[{dtype}-{zp}-{bits}]",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
             "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0"},
    )
    paths = [event["args"] for event in json.loads(trace.read_text())
             if event.get("cat") == "ep.path"
             and "aux_embedding" in event.get("args", {}).get("node_names", "")]
    assert len(paths) == 7, paths
    # Empty inputs use the existing per-call eager route, without invalidating the decode closure.
    assert [path["path"] for path in paths] == ["decode"] * 3 + ["eager"] + ["decode"] * 3, paths
    assert [path["cache"] for path in paths] == ["MISS", "HIT", "HIT", "n/a", "HIT", "HIT", "HIT"], paths


@pytest.mark.parametrize("bits", [2, 8])
def test_gather_block_nbits_matches_cpu(bits):
    model, feeds, expected = _gather_nbits_model(bits, (5, 64), 32, True,
                                                 indices=np.array([[4, 0, -2]], np.int64))
    try:
        cpu = m.run_cpu(model, feeds)[0]
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"ORT CPU lacks {bits}-bit GatherBlockQuantized: {error}")
    np.testing.assert_array_equal(cpu, expected)
    np.testing.assert_array_equal(m.run_mlx(model, feeds)[0], expected)


@pytest.mark.parametrize("data_shape,quantize_axis", [
    ([4, 3, 32], 1),
    (["rows", 32], 1),
])
def test_gather_block_nbits_declines_unsupported_forms(data_shape, quantize_axis):
    data = helper.make_tensor_value_info("data", TensorProto.UINT8, data_shape)
    scale_shape = list(data_shape)
    scale_shape[quantize_axis] = (data_shape[quantize_axis] + 15) // 16
    node = helper.make_node("GatherBlockQuantized", ["data", "indices", "scales"], ["y"],
                            domain="com.microsoft", bits=8, block_size=16,
                            gather_axis=0, quantize_axis=quantize_axis)
    model = helper.make_model(
        helper.make_graph([node], "gather_decline", [
            data,
            helper.make_tensor_value_info("indices", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("scales", TensorProto.FLOAT, scale_shape),
        ], [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)]),
        opset_imports=[helper.make_opsetid("", 24), helper.make_opsetid("com.microsoft", 1)],
        ir_version=11,
    ).SerializeToString()
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    with pytest.raises(ort.capi.onnxruntime_pybind11_state.Fail, match="fallback|assigned"):
        ort.InferenceSession(model, options, providers=["MLXExecutionProvider"])


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("nan_unselected", [False, True])
def test_qmoe_exact_topk_ties(k, nan_unselected):
    model, feeds = _qmoe_model(E=3, H=4, I=4, K=k, bits=4, act="identity",
                               fusion=0, fc2b=True, T=1)
    feeds["fc1w"].fill(0x88)
    feeds["fc2w"].fill(0x88)
    feeds["fc1s"].fill(1)
    feeds["fc2s"].fill(1)
    feeds["fc2b"][:] = np.array([0, 2, 9], np.float32)[:, None]
    if nan_unselected:
        feeds["fc2b"][0] = np.nan
    feeds["router"].fill(0)
    expected = np.full((1, 4), 9 if k == 1 else 5.5, np.float32)
    m.assert_mlx_claims(model, feeds)
    np.testing.assert_array_equal(m.run_cpu(model, feeds)[0], expected)
    m.assert_matches_ref(model, feeds, [expected], rtol=0, atol=0)


@pytest.mark.parametrize("bits1,bits2", [(8, 4), (4, 8)])
@pytest.mark.parametrize("half_scales", [False, True])
def test_qmoe_projection_bit_overrides(bits1, bits2, half_scales):
    model, feeds = _qmoe_model(E=2, H=4, I=4, K=1, bits=4, act="identity",
                               fusion=0, T=1)
    proto = onnx.load_from_string(model)
    for projection, width in [(1, bits1), (2, bits2)]:
        name = f"fc{projection}w"
        pack = 8 // width
        q = (1 << (width - 1)) + 1
        byte = sum(q << (lane * width) for lane in range(pack))
        feeds[name] = np.full((2, 4, 4 // pack), byte, np.uint8)
        value = next(v for v in proto.graph.input if v.name == name)
        value.type.tensor_type.shape.dim[2].dim_value = 4 // pack
        proto.graph.node[0].attribute.append(helper.make_attribute(f"fc{projection}_expert_weight_bits", width))
        feeds[f"fc{projection}s"].fill(1)
        if half_scales:
            scale_name = f"fc{projection}s"
            feeds[scale_name] = feeds[scale_name].astype(np.float16)
            value = next(v for v in proto.graph.input if v.name == scale_name)
            value.type.tensor_type.elem_type = TensorProto.FLOAT16
    feeds["input"].fill(1)
    feeds["router"][:] = [2, 0]
    model = proto.SerializeToString()
    m.assert_mlx_claims(model, feeds)
    m.assert_matches_ref(model, feeds, [np.full((1, 4), 16, np.float32)], rtol=0, atol=0)


@pytest.mark.parametrize("layout", [1, 2])
def test_matmulnbits_declines_prepacked_layout(layout):
    model, _ = _matmulnbits_model(M=1, K=64, N=4, block=32, asymmetric=False)
    proto = onnx.load_from_string(model)
    proto.graph.node[0].attribute.append(helper.make_attribute("weight_prepacked", layout))
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    with pytest.raises(ort.capi.onnxruntime_pybind11_state.Fail, match="fallback|assigned"):
        ort.InferenceSession(proto.SerializeToString(), options, providers=["MLXExecutionProvider"])


def test_qmoe_declines_conflicting_fused_projection_bits():
    model, _ = _qmoe_model(E=2, H=4, I=4, K=1, bits=4, act="swiglu",
                           fusion=1, T=1)
    proto = onnx.load_from_string(model)
    proto.graph.node[0].attribute.append(helper.make_attribute("fc1_expert_weight_bits", 8))
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    with pytest.raises(ort.capi.onnxruntime_pybind11_state.Fail, match="fallback|assigned"):
        ort.InferenceSession(proto.SerializeToString(), options, providers=["MLXExecutionProvider"])


def test_matmulnbits_invalid_dynamic_activation_recovers():
    model, feeds = _matmulnbits_model(M=1, K=64, N=4, block=32, asymmetric=False)
    proto = onnx.load_from_string(model)
    dim = proto.graph.input[0].type.tensor_type.shape.dim[2]
    dim.Clear()
    dim.dim_param = "K"
    session = ort.InferenceSession(proto.SerializeToString(), providers=m.EP_PROVIDERS)
    session.disable_fallback()
    good = feeds["a"]
    feeds["a"] = good[..., :-1].copy()
    with pytest.raises(ort.capi.onnxruntime_pybind11_state.EPFail, match="reshape|MatMulNBits"):
        session.run(None, feeds)
    feeds["a"] = good
    np.testing.assert_allclose(session.run(None, feeds)[0], m.run_cpu(model, feeds)[0],
                               rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("vary", ["weight", "scale", "packed_zp", "float_zp"])
def test_matmulnbits_owned_branch_initializer_cache(vary):
    def branch(name, changed):
        byte = 0xAA if changed and vary == "weight" else 0x99
        scale = 2 if changed and vary == "scale" else 1
        zero = 7 if changed and vary in {"packed_zp", "float_zp"} else 8
        zp = (np.full((4, 2), zero, np.float32) if vary == "float_zp"
              else np.full((4, 1), zero * 17, np.uint8))
        inits = [
            numpy_helper.from_array(np.full((4, 2, 16), byte, np.uint8), "b"),
            numpy_helper.from_array(np.full((4, 2), scale, np.float32), "s"),
            numpy_helper.from_array(zp, "zp"),
        ]
        node = helper.make_node("MatMulNBits", ["a", "b", "s", "zp"], ["y"],
                                domain="com.microsoft", K=64, N=4, bits=4, block_size=32)
        return helper.make_graph([node], name, [],
                                 [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
                                 inits)

    node = helper.make_node("If", ["cond"], ["y"],
                            then_branch=branch("then", False), else_branch=branch("else", True))
    model = helper.make_model(
        helper.make_graph([node], "scoped", [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 64]),
        ], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])]),
        opset_imports=[helper.make_opsetid("", 24), helper.make_opsetid("com.microsoft", 1)],
        ir_version=11,
    ).SerializeToString()
    feeds = {"cond": np.array(True), "a": np.ones((1, 64), np.float32)}
    m.assert_mlx_claims(model, feeds)
    session = ort.InferenceSession(model, providers=m.EP_PROVIDERS)
    session.disable_fallback()
    for cond in [True, False, True, False]:
        feeds["cond"] = np.array(cond)
        np.testing.assert_array_equal(
            session.run(None, feeds)[0],
            np.full((1, 4), 64 if cond else 128, np.float32),
        )


def _pack_nbits(values, bits):
    lanes = 8 // bits
    missing = (-values.shape[-1]) % lanes
    if missing:
        values = np.pad(values, [(0, 0)] * (values.ndim - 1) + [(0, missing)])
    result = np.zeros(values.shape[:-1] + (values.shape[-1] // lanes,), np.uint8)
    for lane in range(lanes):
        result |= values[..., lane::lanes] << (lane * bits)
    return result


def _large_nbits_model(bits, block, dtype, zp_kind, *, live=None, name="large_nbits",
                       scale_override=None, k=None):
    rng = np.random.default_rng(921)
    k, n = (2 * block + 19 if k is None else k), 7
    nblocks = (k + block - 1) // block
    codes = rng.integers(0, 1 << bits, (n, nblocks, block), dtype=np.uint8)
    scales = rng.uniform(1 / 512, 1 / 32, (n, nblocks)).astype(dtype)
    if scale_override is not None:
        scales.fill(scale_override)
    zps = rng.integers(0, 1 << bits, (n, nblocks), dtype=np.uint8)
    if zp_kind == "symmetric":
        zps.fill(1 << (bits - 1))
    elif zp_kind == "float":
        zps = (zps.astype(np.float32) + 0.5).astype(dtype)
    bias = (np.arange(n, dtype=np.float32) / 16).astype(dtype)
    packed = _pack_nbits(codes, bits)
    zp_input = _pack_nbits(zps, bits) if zp_kind == "packed" else zps
    tensor_type = helper.np_dtype_to_tensor_dtype(scales.dtype)
    tensors = {"b": packed, "s": scales, "bias": bias}
    if zp_kind != "symmetric":
        tensors["zp"] = zp_input
    feeds = {"a": np.empty((1, 1, k), np.float32)}
    inputs = [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, "M", k])]
    initializers = []
    for key, value in tensors.items():
        if key == live:
            feeds[key] = value.copy()
            inputs.append(helper.make_tensor_value_info(
                key, helper.np_dtype_to_tensor_dtype(value.dtype), list(value.shape)
            ))
        else:
            initializers.append(numpy_helper.from_array(value, key))
    nodes = []
    activation = "a"
    if dtype != np.float32:
        nodes.append(helper.make_node("Cast", ["a"], ["a_compute"], to=tensor_type))
        activation = "a_compute"
    output = "y" if dtype == np.float32 else "y_compute"
    nodes.append(helper.make_node(
        "MatMulNBits",
        [activation, "b", "s", "zp" if zp_kind != "symmetric" else "", "", "bias"],
        [output], name=name, domain="com.microsoft", K=k, N=n, block_size=block, bits=bits,
    ))
    if dtype != np.float32:
        nodes.append(helper.make_node("Cast", [output], ["y"], to=TensorProto.FLOAT))
    model = helper.make_model(
        helper.make_graph(nodes, name, inputs,
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, "M", n])],
                          initializers),
        opset_imports=[helper.make_opsetid("", 24), helper.make_opsetid("com.microsoft", 1)],
        ir_version=11,
    )
    return model, feeds, codes, scales, zps, bias


def _large_nbits_expected(x, codes, scales, zps, bias, dtype):
    k = x.shape[-1]
    weights = ((codes.astype(np.float32) - zps.astype(np.float32)[..., None])
               * scales.astype(np.float32)[..., None]).astype(dtype).astype(np.float32)
    weights = weights.reshape(codes.shape[0], -1)[:, :k]
    activation = x.astype(dtype).astype(np.float32)
    result = (activation @ weights.T).astype(dtype).astype(np.float32)
    return (result + bias.astype(np.float32)).astype(dtype).astype(np.float32)


def _large_nbits_session(model):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return ort.InferenceSession(
        model.SerializeToString(), options, providers=["MLXExecutionProvider"]
    )


def _assert_one_hot_rows(session, feeds, expected):
    """One-hot activations read back each dequantized weight column through the dense route
    (all K rows at once) and the exact GEMV route (eight rows per run)."""
    k = expected.shape[1]
    identity = np.eye(k, dtype=np.float32)[None]
    feeds["a"] = identity
    np.testing.assert_array_equal(session.run(None, feeds)[0], expected)
    for start in range(0, k, 8):
        feeds["a"] = identity[:, start:start + 8]
        np.testing.assert_array_equal(session.run(None, feeds)[0], expected[:, start:start + 8])


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("block", [256, 512])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
@pytest.mark.parametrize("zp_kind", ["symmetric", "packed"])
def test_matmulnbits_large_blocks_match_independent_reference(bits, block, dtype, zp_kind):
    model, feeds, codes, scales, zps, bias = _large_nbits_model(bits, block, dtype, zp_kind)
    session = _large_nbits_session(model)
    rng = np.random.default_rng(17)
    for rows in [1, 5, 33, 1]:
        feeds["a"] = (rng.integers(-3, 4, (1, rows, feeds["a"].shape[-1])) / 8).astype(np.float32)
        expected = _large_nbits_expected(feeds["a"], codes, scales, zps, bias, dtype)
        actual = session.run(None, feeds)[0]
        assert actual.shape == expected.shape and actual.dtype == np.float32
        atol = 2e-5 if dtype == np.float32 else 0.04
        rtol = 4e-5 if dtype == np.float32 else 0.015
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
@pytest.mark.parametrize("zp_kind", ["symmetric", "packed"])
def test_matmulnbits_large_dequantized_weights(bits, dtype, zp_kind):
    scale = 1 / 64 if dtype == np.float32 and zp_kind == "packed" else None
    model, feeds, codes, scales, zps, bias = _large_nbits_model(
        bits, 256, dtype, zp_kind, scale_override=scale
    )
    bias.fill(0)
    for tensor in model.graph.initializer:
        if tensor.name == "bias":
            tensor.CopyFrom(numpy_helper.from_array(bias, "bias"))
    k = feeds["a"].shape[-1]
    expected = ((codes.astype(np.float32) - zps.astype(np.float32)[..., None])
                * scales.astype(np.float32)[..., None]).astype(dtype).astype(np.float32)
    expected = expected.reshape(codes.shape[0], -1)[:, :k].T[None]
    _assert_one_hot_rows(_large_nbits_session(model), feeds, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
@pytest.mark.parametrize("zp_kind", ["symmetric", "packed"])
def test_matmulnbits_large_zero_negative_and_tiny_scales(dtype, zp_kind):
    bits, block = 8, 256
    model, feeds, codes, scales, zps, bias = _large_nbits_model(
        bits, block, dtype, zp_kind, k=block
    )
    codes[:] = np.arange(block, dtype=np.uint8)[None, None, :]
    if zp_kind == "packed":
        zps[:, 0] = [0, 255, 1, 255, 1, 254, 0]
    scales[:, 0] = np.array([0, -0.0, 2**-24, -(2**-24), 2**-126, 0.125, -0.125],
                            dtype=dtype)
    bias.fill(0)
    replacements = {"b": _pack_nbits(codes, bits), "s": scales, "bias": bias}
    if zp_kind == "packed":
        replacements["zp"] = _pack_nbits(zps, bits)
    for tensor in model.graph.initializer:
        if tensor.name in replacements:
            tensor.CopyFrom(numpy_helper.from_array(replacements[tensor.name], tensor.name))
    expected = ((codes.astype(np.float32) - zps.astype(np.float32)[..., None])
                * scales.astype(np.float32)[..., None]).astype(dtype).astype(np.float32)
    expected = expected.reshape(codes.shape[0], -1).T[None]
    _assert_one_hot_rows(_large_nbits_session(model), feeds, expected)


@pytest.mark.parametrize("k", [1, 256, 257, 512])
@pytest.mark.parametrize("zp_kind", ["symmetric", "packed"])
def test_matmulnbits_large_full_and_partial_blocks(k, zp_kind):
    model, feeds, codes, scales, zps, bias = _large_nbits_model(
        2, 256, np.float32, zp_kind, scale_override=1 / 64, k=k
    )
    session = _large_nbits_session(model)
    for rows in [1, 33, 1]:
        feeds["a"] = np.ones((1, rows, k), np.float32)
        expected = _large_nbits_expected(feeds["a"], codes, scales, zps, bias, np.float32)
        np.testing.assert_array_equal(session.run(None, feeds)[0], expected)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.bfloat16])
def test_matmulnbits_large_asymmetric_zero_point_precision(bits, dtype):
    model, feeds, codes, scales, zps, bias = _large_nbits_model(
        bits, 256, dtype, "packed", scale_override=0.1
    )
    zps.fill((1 << bits) - 2)
    codes.fill((1 << bits) - 1)
    bias.fill(0)
    replacements = {"b": _pack_nbits(codes, bits), "zp": _pack_nbits(zps, bits), "bias": bias}
    for tensor in model.graph.initializer:
        if tensor.name in replacements:
            tensor.CopyFrom(numpy_helper.from_array(replacements[tensor.name], tensor.name))
    session = _large_nbits_session(model)
    for rows in [1, 33, 1]:
        feeds["a"] = np.zeros((1, rows, feeds["a"].shape[-1]), np.float32)
        feeds["a"][..., 0] = 1
        expected = np.full((1, rows, codes.shape[0]), float(scales[0, 0]), np.float32)
        np.testing.assert_array_equal(session.run(None, feeds)[0], expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
@pytest.mark.parametrize("zp_kind", ["symmetric", "packed"])
def test_matmulnbits_large_zero_weights_with_extreme_activations(dtype, zp_kind):
    bits = 8
    model, feeds, codes, _, zps, bias = _large_nbits_model(
        bits, 256, dtype, zp_kind, scale_override=0.1
    )
    zp = 128 if zp_kind == "symmetric" else 254
    codes.fill(zp)
    zps.fill(zp)
    bias.fill(0)
    replacements = {"b": _pack_nbits(codes, bits), "bias": bias}
    if zp_kind == "packed":
        replacements["zp"] = _pack_nbits(zps, bits)
    for tensor in model.graph.initializer:
        if tensor.name in replacements:
            tensor.CopyFrom(numpy_helper.from_array(replacements[tensor.name], tensor.name))
    session = _large_nbits_session(model)
    feeds["a"].fill(0)
    feeds["a"][..., 0] = 60000 if dtype == np.float16 else 1e38
    np.testing.assert_array_equal(session.run(None, feeds)[0], np.zeros((1, 1, 7), np.float32))
    feeds["a"][..., 0] = np.inf
    assert np.isnan(session.run(None, feeds)[0]).all()
    codes.fill(zp + 1)
    for tensor in model.graph.initializer:
        if tensor.name == "b":
            tensor.CopyFrom(numpy_helper.from_array(_pack_nbits(codes, bits), "b"))
    assert np.isposinf(_large_nbits_session(model).run(None, feeds)[0]).all()


@pytest.mark.parametrize("symmetric_first", [False, True])
def test_matmulnbits_large_shared_scales_preserve_dtype(symmetric_first):
    dtype, bits = ml_dtypes.bfloat16, 4
    model, feeds, codes, scales, zps, bias = _large_nbits_model(
        bits, 256, dtype, "packed", scale_override=0.1
    )
    zps.fill(14)
    codes.fill(15)
    bias.fill(0)
    replacements = {"b": _pack_nbits(codes, bits), "zp": _pack_nbits(zps, bits), "bias": bias}
    for tensor in model.graph.initializer:
        if tensor.name in replacements:
            tensor.CopyFrom(numpy_helper.from_array(replacements[tensor.name], tensor.name))

    original = next(node for node in model.graph.node if node.op_type == "MatMulNBits")
    symmetric = onnx.NodeProto()
    symmetric.CopyFrom(original)
    symmetric.name = "large_symmetric"
    symmetric.input[3] = ""
    symmetric.output[0] = "symmetric_compute"
    position = next(i for i, node in enumerate(model.graph.node) if node.op_type == "MatMulNBits")
    model.graph.node.insert(position if symmetric_first else position + 1, symmetric)
    model.graph.node.append(helper.make_node("Cast", ["symmetric_compute"], ["symmetric"], to=TensorProto.FLOAT))
    model.graph.output.append(helper.make_tensor_value_info("symmetric", TensorProto.FLOAT, [1, "M", 7]))

    feeds["a"].fill(0)
    feeds["a"][..., 0] = 1
    asymmetric, symmetric = _large_nbits_session(model).run(None, feeds)
    np.testing.assert_array_equal(asymmetric, np.full((1, 1, 7), float(scales[0, 0]), np.float32))
    expected = np.array(7 * float(scales[0, 0]), dtype=dtype).astype(np.float32)
    np.testing.assert_array_equal(symmetric, np.full((1, 1, 7), expected, np.float32))


def test_matmulnbits_large_shared_scales_check_each_bit_width():
    model, feeds, codes2, _, _, bias = _large_nbits_model(
        2, 256, np.float16, "symmetric", scale_override=1000
    )
    other, _, codes8, _, _, _ = _large_nbits_model(
        8, 256, np.float16, "symmetric", scale_override=1000
    )
    codes2.fill(2)
    codes8.fill(128)
    bias.fill(0)
    replacements = {"b": _pack_nbits(codes2, 2), "bias": bias}
    for tensor in model.graph.initializer:
        if tensor.name in replacements:
            tensor.CopyFrom(numpy_helper.from_array(replacements[tensor.name], tensor.name))
    model.graph.initializer.append(numpy_helper.from_array(_pack_nbits(codes8, 8), "b8"))

    nbits8 = next(node for node in other.graph.node if node.op_type == "MatMulNBits")
    nbits8.name = "large_nbits8"
    nbits8.input[1] = "b8"
    nbits8.output[0] = "y8_compute"
    position = next(i for i, node in enumerate(model.graph.node) if node.op_type == "MatMulNBits")
    model.graph.node.insert(position + 1, nbits8)
    model.graph.node.append(helper.make_node("Cast", ["y8_compute"], ["y8"], to=TensorProto.FLOAT))
    model.graph.output.append(helper.make_tensor_value_info("y8", TensorProto.FLOAT, [1, "M", 7]))
    feeds["a"].fill(0)
    feeds["a"][..., 0] = 1
    for actual in _large_nbits_session(model).run(None, feeds):
        np.testing.assert_array_equal(actual, np.zeros((1, 1, 7), np.float32))


def test_matmulnbits_large_shared_scales_check_each_zero_point():
    bits = 4
    model, feeds, codes, _, zps, bias = _large_nbits_model(
        bits, 256, np.float32, "packed", scale_override=0.1
    )
    codes.fill(14)
    zps.fill(8)
    bias.fill(0)
    replacements = {"b": _pack_nbits(codes, bits), "zp": _pack_nbits(zps, bits), "bias": bias}
    for tensor in model.graph.initializer:
        if tensor.name in replacements:
            tensor.CopyFrom(numpy_helper.from_array(replacements[tensor.name], tensor.name))
    zps.fill(14)
    model.graph.initializer.append(numpy_helper.from_array(_pack_nbits(zps, bits), "zp14"))

    original = next(node for node in model.graph.node if node.op_type == "MatMulNBits")
    other = onnx.NodeProto()
    other.CopyFrom(original)
    other.name = "large_zp14"
    other.input[3] = "zp14"
    other.output[0] = "y14"
    model.graph.node.append(other)
    model.graph.output.append(helper.make_tensor_value_info("y14", TensorProto.FLOAT, [1, "M", 7]))
    feeds["a"].fill(0)
    feeds["a"][..., 0] = 1e38
    first, second = _large_nbits_session(model).run(None, feeds)
    np.testing.assert_allclose(first, np.full((1, 1, 7), np.float32(0.6e38)), rtol=1e-6)
    np.testing.assert_array_equal(second, np.zeros((1, 1, 7), np.float32))


@pytest.mark.parametrize("live", ["b", "s", "zp"])
def test_matmulnbits_large_blocks_live_parameter_replay(live):
    bits, block, dtype = 4, 256, np.float32
    model, feeds, codes, scales, zps, bias = _large_nbits_model(
        bits, block, dtype, "packed", live=live
    )
    session = _large_nbits_session(model)
    rng = np.random.default_rng(17)
    for rows in [1, 5, 1]:
        feeds["a"] = (rng.integers(-3, 4, (1, rows, feeds["a"].shape[-1])) / 8).astype(np.float32)
        expected = _large_nbits_expected(feeds["a"], codes, scales, zps, bias, dtype)
        np.testing.assert_allclose(session.run(None, feeds)[0], expected, rtol=4e-5, atol=2e-5)
        if live == "b":
            codes = (codes + 1) & 15
            feeds["b"] = _pack_nbits(codes, bits)
        elif live == "s":
            scales = scales * 0.5
            feeds["s"] = scales
        else:
            zps = (zps + 1) & 15
            feeds["zp"] = _pack_nbits(zps, bits)


@pytest.mark.parametrize("parameter", ["b", "s", "zp"])
def test_matmulnbits_large_overridable_initializers(parameter):
    bits, dtype = 4, np.float32
    model, feeds, codes, scales, zps, bias = _large_nbits_model(bits, 256, dtype, "packed")
    default = next(tensor for tensor in model.graph.initializer if tensor.name == parameter)
    model.graph.input.append(helper.make_tensor_value_info(
        parameter, default.data_type, list(default.dims)
    ))
    feeds["a"].fill(0.125)
    session = _large_nbits_session(model)
    assert parameter in {value.name for value in session.get_overridable_initializers()}
    for override in [False, True, False]:
        weights, block_scales, zero_points = codes, scales, zps
        feeds.pop(parameter, None)
        if override and parameter == "b":
            weights = (codes + 1) & 15
            feeds["b"] = _pack_nbits(weights, bits)
        elif override and parameter == "s":
            block_scales = scales * 0.5
            feeds["s"] = block_scales
        elif override:
            zero_points = (zps + 1) & 15
            feeds["zp"] = _pack_nbits(zero_points, bits)
        expected = _large_nbits_expected(feeds["a"], weights, block_scales, zero_points, bias, dtype)
        np.testing.assert_allclose(session.run(None, feeds)[0], expected, rtol=4e-5, atol=2e-5)


def test_matmulnbits_large_block_dispatch_probe(monkeypatch):
    cases = [
        ("large_fast_sym", 4, np.float32, "symmetric", None, None, None),
        ("large_fast_packed", 2, np.float32, "packed", None, 1 / 64, None),
        ("large_fast_packed_fp16", 8, np.float16, "packed", None, None, None),
        ("large_live_weight", 4, np.float32, "packed", "b", None, None),
        ("large_live_scale", 4, np.float32, "packed", "s", None, None),
        ("large_live_zp", 4, np.float32, "packed", "zp", None, None),
        ("large_float_zp", 4, np.float32, "float", None, None, None),
        ("large_inexact_bias", 8, np.float32, "packed", None, 0.1, None),
        ("large_nonfinite", 4, np.float32, "symmetric", None, np.inf, None),
        ("large_subnormal", 4, np.float32, "symmetric", None, 1e-40, None),
        ("large_overflow", 4, np.float16, "packed", None, 5000, None),
        ("large_disabled", 4, np.float32, "symmetric", None, None,
         "ONNXRUNTIME_EP_MLX_NO_LARGE_BLOCK_DEQUANT"),
        ("large_exact_disabled", 4, np.float32, "symmetric", None, None,
         "ONNXRUNTIME_EP_MLX_NO_EXACT_QGEMV"),
    ]
    for name, bits, dtype, zp_kind, live, scale, disabled in cases:
        for variable in ["ONNXRUNTIME_EP_MLX_NO_LARGE_BLOCK_DEQUANT",
                         "ONNXRUNTIME_EP_MLX_NO_EXACT_QGEMV"]:
            if variable == disabled:
                monkeypatch.setenv(variable, "1")
            else:
                monkeypatch.delenv(variable, raising=False)
        model, feeds, *_ = _large_nbits_model(
            bits, 256, dtype, zp_kind, live=live, name=name, scale_override=scale
        )
        session = _large_nbits_session(model)
        for rows in [1, 8, 9]:
            feeds["a"] = np.full((1, rows, feeds["a"].shape[-1]), 0.125, np.float32)
            session.run(None, feeds)


def test_matmulnbits_large_block_actual_dispatch(tmp_path):
    trace = tmp_path / "large-nbits.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmulnbits_large_block_dispatch_probe",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=180,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace)},
    )
    paths = {}
    for event in json.loads(trace.read_text()):
        args = event.get("args", {})
        if event.get("cat") in {"op.fast", "op.composed"} and args.get("node", "").startswith("large_"):
            paths.setdefault(args["node"], set()).add((event["cat"], args.get("kernel")))
    # Up to eight rows use the exact compressed GEMV; more rows dequantize for a dense matmul.
    for name in ["large_fast_sym", "large_fast_packed", "large_fast_packed_fp16"]:
        assert paths[name] == {("op.fast", "mlx_exact_large_block_gemv"),
                               ("op.fast", "mlx_dequantize_large_block_matmul")}, (name, paths)
    assert paths["large_exact_disabled"] == {("op.fast", "mlx_dequantize_large_block_matmul")}
    for name in ["large_live_weight", "large_live_scale", "large_live_zp", "large_float_zp",
                 "large_inexact_bias", "large_nonfinite", "large_subnormal", "large_overflow",
                 "large_disabled"]:
        assert {cat for cat, _ in paths[name]} == {"op.composed"}, (name, paths)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_matmulnbits_large_block_compiled_decode(bits, dtype):
    """A block-256 projection after GQA replays inside the shapeless decode closure. A
    single-position cache makes attention return its one-hot value, so each output is an exact
    dequantized weight column."""
    # Four blocks keep packed zero points byte-aligned, so the projection stays shapeless.
    k, n, blocks = 1024, 64, 4
    rng = np.random.default_rng(5)
    codes = rng.integers(0, 1 << bits, (n, blocks, 256), dtype=np.uint8)
    scales = rng.uniform(1 / 512, 1 / 32, (n, blocks)).astype(dtype)
    zps = rng.integers(0, 1 << bits, (n, blocks), dtype=np.uint8)
    weights = ((codes.astype(np.float32) - zps[..., None]) * scales.astype(np.float32)[..., None])
    weights = weights.astype(dtype).reshape(n, k)
    tensor_type = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    nodes = [
        helper.make_node(
            "GroupQueryAttention", ["a", "a", "a", "pk", "pv", "lengths", "total"],
            ["attention", "present_k", "present_v"], name="decode_attention",
            domain="com.microsoft", num_heads=1, kv_num_heads=1, do_rotary=0,
        ),
        helper.make_node("MatMulNBits", ["attention", "b", "s", "zp"], ["proj"],
                         name="decode_proj", domain="com.microsoft", K=k, N=n,
                         block_size=256, bits=bits),
    ]
    model = helper.make_model(helper.make_graph(nodes, "large_nbits_decode", [
        helper.make_tensor_value_info("a", tensor_type, [1, 1, k]),
        helper.make_tensor_value_info("pk", tensor_type, [1, 1, 4, k]),
        helper.make_tensor_value_info("pv", tensor_type, [1, 1, 4, k]),
        helper.make_tensor_value_info("lengths", TensorProto.INT32, [1]),
        helper.make_tensor_value_info("total", TensorProto.INT32, [1]),
    ], [
        helper.make_tensor_value_info("proj", tensor_type, [1, 1, n]),
        helper.make_tensor_value_info("present_k", tensor_type, [1, 1, 4, k]),
        helper.make_tensor_value_info("present_v", tensor_type, [1, 1, 4, k]),
    ], [
        numpy_helper.from_array(_pack_nbits(codes, bits), "b"),
        numpy_helper.from_array(scales, "s"),
        numpy_helper.from_array(_pack_nbits(zps, bits), "zp"),
    ]), opset_imports=[helper.make_opsetid("", 24), helper.make_opsetid("com.microsoft", 1)],
        ir_version=11)
    session = _large_nbits_session(model)
    zeros = np.zeros((1, 1, 4, k), dtype)
    for step in range(6):
        column = (37 * step + 11) % k
        activation = np.zeros((1, 1, k), dtype)
        activation[..., column] = 1
        proj = session.run(None, {
            "a": activation, "pk": zeros, "pv": zeros,
            "lengths": np.array([0], np.int32), "total": np.array([1], np.int32),
        })[0]
        np.testing.assert_array_equal(proj, weights[None, None, :, column])


def test_matmulnbits_large_block_compiled_decode_trace(tmp_path):
    trace = tmp_path / "large-nbits-decode.json"
    subprocess.run(
        [sys.executable, "-m", "pytest",
         f"{Path(__file__)}::test_matmulnbits_large_block_compiled_decode[float16-4]",
         "-q", "-p", "no:cacheprovider"],
        check=True, timeout=120, capture_output=True, text=True,
        env={**os.environ, "ONNXRUNTIME_EP_MLX_TRACE": str(trace),
             "ONNXRUNTIME_EP_MLX_NO_COMPILE": "0"},
    )
    events = json.loads(trace.read_text())
    paths = [event["args"] for event in events if event.get("cat") == "ep.path"
             and "decode_proj" in event.get("args", {}).get("node_names", "")]
    assert [path["path"] for path in paths] == ["decode"] * 6, paths
    assert [path["cache"] for path in paths] == ["MISS"] + ["HIT"] * 5, paths
    kernels = {(event["cat"], event["args"].get("kernel")) for event in events
               if event.get("cat") in {"op.fast", "op.composed"}
               and event.get("args", {}).get("node") == "decode_proj"}
    assert kernels == {("op.fast", "mlx_exact_large_block_gemv")}, kernels


@pytest.mark.parametrize("op", ["QuantizeLinear", "DequantizeLinear"])
@pytest.mark.parametrize("shape,axis", [([], 1), ([3], 0), ([3], -1), (["N"], -1)])
@pytest.mark.parametrize("scalar_vector_param", [False, True])
def test_quant_scalar_and_vector_live_axis(op, shape, axis, scalar_vector_param):
    scalar = shape == []
    quantize = op == "QuantizeLinear"
    values = np.array(4, np.float32) if scalar else np.array([2, 4, 8], np.float32)
    scales = np.array(0.5, np.float32) if scalar else np.array([0.5, 1, 2], np.float32)
    if scalar and scalar_vector_param:
        scales = scales.reshape(1)
    x = values if quantize else values.astype(np.uint8)
    zp = np.zeros(scales.shape, np.uint8)
    node = helper.make_node(op, ["x", "s", "zp"], ["y"], axis=axis)
    model = helper.make_model(
        helper.make_graph([node], "quant", [
            helper.make_tensor_value_info("x", TensorProto.FLOAT if quantize else TensorProto.UINT8, shape),
            helper.make_tensor_value_info("s", TensorProto.FLOAT, list(scales.shape) if scalar or shape != ["N"] else ["N"]),
            helper.make_tensor_value_info("zp", TensorProto.UINT8, list(zp.shape) if scalar or shape != ["N"] else ["N"]),
        ], [helper.make_tensor_value_info("y", TensorProto.UINT8 if quantize else TensorProto.FLOAT, shape)]),
        opset_imports=[helper.make_opsetid("", 24)], ir_version=11,
    ).SerializeToString()
    feeds = {"x": x, "s": scales, "zp": zp}
    m.assert_mlx_claims(model, feeds)
    session = ort.InferenceSession(model, providers=m.EP_PROVIDERS)
    session.disable_fallback()
    for factor in [1, 2]:
        feeds["s"] = np.asarray(scales * factor)
        expected = np.rint(x / feeds["s"]).astype(np.uint8) if quantize else x * feeds["s"]
        actual = session.run(None, feeds)[0]
        assert actual.shape == x.shape
        np.testing.assert_array_equal(actual, np.asarray(expected).reshape(x.shape))
    if shape == ["N"]:
        bad = {"x": np.full(1, 4, dtype=x.dtype), "s": np.ones(3, np.float32),
               "zp": np.zeros(3, np.uint8)}
        with pytest.raises(ort.capi.onnxruntime_pybind11_state.EPFail, match="per-axis"):
            session.run(None, bad)
        bad = {"x": np.full(3, 4, dtype=x.dtype), "s": np.ones(3, np.float32),
               "zp": np.zeros(1, np.uint8)}
        with pytest.raises(ort.capi.onnxruntime_pybind11_state.EPFail, match="shapes must match"):
            session.run(None, bad)
        for length in [5, 1, 3]:
            feeds = {"x": np.full(length, 4, dtype=x.dtype),
                     "s": np.full(length, 0.5, np.float32),
                     "zp": np.zeros(length, np.uint8)}
            expected = np.full(length, 8 if quantize else 2, dtype=values.dtype)
            np.testing.assert_array_equal(session.run(None, feeds)[0], expected)
