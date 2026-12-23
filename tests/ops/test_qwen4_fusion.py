"""End-to-end fusion-on vs fusion-off parity tests for Qwen4 mHC/SwiGLU/SigmoidMul fusions."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest


def _ep_and_host_support_metal4_nax() -> bool:
    """Return True iff the host OS/GPU and built EP binary support Metal 4.0 NAX."""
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
        if b"ort_qwen4_mhc_down_act_nax_m8" not in fh.read():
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


def _build_qwen4_fusion_model(path: Path) -> None:
    """Build a small FP16 ONNX graph exercising Qwen4 mHC norm, mhc_pre, Split-SwiGLU,
    SigmoidMul, and HcInjectAndNorm end-to-end through MLXExecutionProvider."""
    rng = np.random.default_rng(2026)

    def _init_f16(name: str, shape: tuple[int, ...], scale: float = 0.05) -> onnx.TensorProto:
        arr = (rng.standard_normal(shape) * scale).astype(np.float16)
        return numpy_helper.from_array(arr, name=name)

    def _init_i64(name: str, vals: list[int]) -> onnx.TensorProto:
        return numpy_helper.from_array(np.array(vals, dtype=np.int64), name=name)

    # Packed 4-bit weights (block_size=32, 16 bytes/block) for mhc_down (8192->260),
    # mhc_up (256->8192), and a small MLP projection (2048->1024, 512->2048).
    w_down = numpy_helper.from_array(
        rng.integers(0, 256, size=(260, 256, 16), dtype=np.uint8), name="w_down"
    )
    s_down = _init_f16("s_down", (260, 256), scale=0.04)
    w_up = numpy_helper.from_array(
        rng.integers(0, 256, size=(8192, 8, 16), dtype=np.uint8), name="w_up"
    )
    s_up = _init_f16("s_up", (8192, 8), scale=0.04)
    w_gu = numpy_helper.from_array(
        rng.integers(0, 256, size=(1024, 64, 16), dtype=np.uint8), name="w_gu"
    )
    s_gu = _init_f16("s_gu", (1024, 64), scale=0.04)
    w_dn = numpy_helper.from_array(
        rng.integers(0, 256, size=(2048, 16, 16), dtype=np.uint8), name="w_dn"
    )
    s_dn = _init_f16("s_dn", (2048, 16), scale=0.04)

    initializers = [
        w_down,
        s_down,
        w_up,
        s_up,
        w_gu,
        s_gu,
        w_dn,
        s_dn,
        _init_f16("norm1_scale", (2048,), scale=0.5),
        _init_f16("norm1_weight", (8192,), scale=0.5),
        _init_f16("norm2_scale", (2048,), scale=0.5),
        _init_f16("norm2_weight", (8192,), scale=0.5),
        _init_i64("shape_4_2048", [-1, 4, 2048]),
        _init_i64("shape_8192", [-1, 8192]),
        _init_i64("split_256_4", [256, 4]),
        _init_i64("split_512_512", [512, 512]),
        _init_i64("axis_m2", [-2]),
        _init_i64("axis_m1", [-1]),
        numpy_helper.from_array(np.array(4.0, dtype=np.float16), name="c_four"),
        numpy_helper.from_array(np.array(2.0, dtype=np.float16), name="c_two"),
    ]

    nodes = [
        # 1. HcNorm: Reshape([-1,4,2048]) -> SimplifiedLayerNormalization -> Reshape([-1,8192]) -> Mul
        helper.make_node("Reshape", ["streams", "shape_4_2048"], ["r1"]),
        helper.make_node(
            "SimplifiedLayerNormalization",
            ["r1", "norm1_scale"],
            ["ln1"],
            axis=-1,
            epsilon=1e-6,
            stash_type=1,
        ),
        helper.make_node("Reshape", ["ln1", "shape_8192"], ["r2"]),
        helper.make_node("Mul", ["r2", "norm1_weight"], ["hc_norm"]),
        # 2. MhcPre: MatMulNBits(8192->260) -> HcDownAct -> MatMulNBits(256->8192) -> HcPreMixMean
        helper.make_node(
            "MatMulNBits",
            ["hc_norm", "w_down", "s_down"],
            ["raw260"],
            domain="com.microsoft",
            K=8192,
            N=260,
            bits=4,
            block_size=32,
        ),
        helper.make_node("Split", ["raw260", "split_256_4"], ["sp_down", "sp_inj"], axis=-1),
        helper.make_node("Div", ["sp_down", "c_four"], ["d0"]),
        helper.make_node("Sigmoid", ["d0"], ["s0"]),
        helper.make_node("Mul", ["d0", "s0"], ["down_act"]),
        helper.make_node("Div", ["sp_inj", "c_four"], ["d1"]),
        helper.make_node("Sigmoid", ["d1"], ["s1"]),
        helper.make_node("Mul", ["s1", "c_two"], ["inject_w"]),
        helper.make_node(
            "MatMulNBits",
            ["down_act", "w_up", "s_up"],
            ["up_raw"],
            domain="com.microsoft",
            K=256,
            N=8192,
            bits=4,
            block_size=32,
        ),
        helper.make_node("Sigmoid", ["up_raw"], ["up_sig"]),
        helper.make_node("Reshape", ["up_sig", "shape_4_2048"], ["up_4"]),
        helper.make_node("Reshape", ["hc_norm", "shape_4_2048"], ["hn_4"]),
        helper.make_node("Mul", ["hn_4", "up_4"], ["mixed_4"]),
        helper.make_node("ReduceMean", ["mixed_4", "axis_m2"], ["mixed"], keepdims=0),
        # 3. Split-SwiGLU + SigmoidMul block: MatMulNBits(2048->1024) -> SplitSwiGLU -> MatMulNBits(512->2048) -> SigmoidMul
        helper.make_node(
            "MatMulNBits",
            ["mixed", "w_gu", "s_gu"],
            ["gu_out"],
            domain="com.microsoft",
            K=2048,
            N=1024,
            bits=4,
            block_size=32,
        ),
        helper.make_node("Split", ["gu_out", "split_512_512"], ["gate", "up"], axis=-1),
        helper.make_node("Sigmoid", ["gate"], ["gate_sig"]),
        helper.make_node("Mul", ["gate", "gate_sig"], ["gate_silu"]),
        helper.make_node("Mul", ["gate_silu", "up"], ["swiglu"]),
        helper.make_node(
            "MatMulNBits",
            ["swiglu", "w_dn", "s_dn"],
            ["dn_out"],
            domain="com.microsoft",
            K=512,
            N=2048,
            bits=4,
            block_size=32,
        ),
        helper.make_node("Sigmoid", ["gate_in"], ["out_gate_sig"]),
        helper.make_node("Mul", ["dn_out", "out_gate_sig"], ["block_out"]),
        # 4. HcInject + HcNorm -> super-fused into Qwen4HcInjectAndNorm
        helper.make_node("Unsqueeze", ["block_out", "axis_m2"], ["bo_u"]),
        helper.make_node("Unsqueeze", ["inject_w", "axis_m1"], ["iw_u"]),
        helper.make_node("Mul", ["bo_u", "iw_u"], ["inj_mul"]),
        helper.make_node("Reshape", ["inj_mul", "shape_8192"], ["inj_flat"]),
        helper.make_node("Add", ["streams", "inj_flat"], ["out_streams"]),
        helper.make_node("Reshape", ["out_streams", "shape_4_2048"], ["r3"]),
        helper.make_node(
            "SimplifiedLayerNormalization",
            ["r3", "norm2_scale"],
            ["ln2"],
            axis=-1,
            epsilon=1e-6,
            stash_type=1,
        ),
        helper.make_node("Reshape", ["ln2", "shape_8192"], ["r4"]),
        helper.make_node("Mul", ["r4", "norm2_weight"], ["out_norm"]),
    ]

    graph = helper.make_graph(
        nodes,
        "qwen4_fusion_e2e",
        [
            helper.make_tensor_value_info("streams", TensorProto.FLOAT16, ["T", 8192]),
            helper.make_tensor_value_info("gate_in", TensorProto.FLOAT16, ["T", 2048]),
        ],
        [
            helper.make_tensor_value_info("out_streams", TensorProto.FLOAT16, ["T", 8192]),
            helper.make_tensor_value_info("out_norm", TensorProto.FLOAT16, ["T", 8192]),
        ],
        initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )
    onnx.save(model, str(path))


_SUBPROCESS_RUNNER = textwrap.dedent(
    """
    import os
    import sys
    import numpy as np
    import onnxruntime as ort

    model_path, inputs_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    lib = os.environ["ONNXRUNTIME_MLX_EP_LIB"]
    ort.register_execution_provider_library("MLXExecutionProvider", os.path.abspath(lib))
    opts = ort.SessionOptions()
    opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    sess = ort.InferenceSession(model_path, opts, providers=["MLXExecutionProvider"])
    data = np.load(inputs_path)
    out_streams, out_norm = sess.run(None, {"streams": data["streams"], "gate_in": data["gate_in"]})
    np.savez(out_path, out_streams=out_streams, out_norm=out_norm)
    """
)


def _run_in_subprocess(
    model_path: Path,
    inputs_path: Path,
    out_path: Path,
    trace_path: Path,
    fuse_enabled: bool,
) -> tuple[np.ndarray, np.ndarray, str]:
    env = os.environ.copy()
    env["ORT_MLX_FUSE_QWEN4_MHC"] = "1" if fuse_enabled else "0"
    env["ONNXRUNTIME_EP_MLX_TRACE"] = str(trace_path)
    proc = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_RUNNER, str(model_path), str(inputs_path), str(out_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"subprocess fuse={fuse_enabled} failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    res = np.load(out_path)
    return res["out_streams"], res["out_norm"], trace_path.read_text()


@pytest.mark.parametrize("seq_len", [1, 4, 17])
def test_qwen4_fusion_on_vs_off_parity(tmp_path: Path, seq_len: int) -> None:
    """Verify Qwen4 fusion-on matches fusion-off end-to-end across M=1, M=4 (NAX), and M=17 (fallback)."""
    if not _ep_and_host_support_metal4_nax():
        pytest.skip("requires Metal 4.0 NAX GPU and NAX-enabled MLX EP")

    model_path = tmp_path / "qwen4_fusion.onnx"
    _build_qwen4_fusion_model(model_path)

    rng = np.random.default_rng(100 + seq_len)
    streams = (rng.standard_normal((seq_len, 8192)) * 0.25).astype(np.float16)
    gate_in = (rng.standard_normal((seq_len, 2048)) * 0.5).astype(np.float16)
    inputs_path = tmp_path / f"inputs_{seq_len}.npz"
    np.savez(inputs_path, streams=streams, gate_in=gate_in)

    fused_streams, fused_norm, fused_trace = _run_in_subprocess(
        model_path,
        inputs_path,
        tmp_path / f"fused_{seq_len}.npz",
        tmp_path / f"fused_{seq_len}.trace.json",
        fuse_enabled=True,
    )
    unfused_streams, unfused_norm, unfused_trace = _run_in_subprocess(
        model_path,
        inputs_path,
        tmp_path / f"unfused_{seq_len}.npz",
        tmp_path / f"unfused_{seq_len}.trace.json",
        fuse_enabled=False,
    )

    for fused_op in (
        "Qwen4HcNorm",
        "Qwen4MhcPre",
        "Qwen4SplitSwiglu",
        "Qwen4SigmoidMul",
        "Qwen4HcInjectAndNorm",
    ):
        assert f'"op_type":"{fused_op}"' in fused_trace, f"expected {fused_op} in fused trace"
        assert f'"op_type":"{fused_op}"' not in unfused_trace, f"unexpected {fused_op} in unfused trace"
    if seq_len <= 16:
        assert "mlx_qwen4_mhc_pre" in fused_trace, (
            f"expected NAX mhc_pre fast path for seq_len={seq_len}"
        )
    else:
        assert "mlx_qwen4_mhc_pre" not in fused_trace, (
            f"expected mhc_pre fallback path for seq_len={seq_len}"
        )
    assert "mlx_qwen4_mhc_pre" not in unfused_trace

    assert np.all(np.isfinite(fused_streams))
    assert np.all(np.isfinite(fused_norm))
    max_delta = float(
        np.max(np.abs(fused_streams.astype(np.float32) - streams.astype(np.float32)))
    )
    assert max_delta > 0.25, f"expected non-trivial residual delta > 0.25, got {max_delta}"
    np.testing.assert_allclose(fused_streams, unfused_streams, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(fused_norm, unfused_norm, rtol=2e-2, atol=2e-2)


def _build_qwen4_moe_block_model(path: Path) -> None:
    """Build a 2-block FP16 ONNX model exercising both Qwen4MoeBlockAndNorm and Qwen4MoeBlock
    end-to-end (shared expert + router + QMoE + GatedAdd + HcInject [+ HcNorm])."""
    rng = np.random.default_rng(4042)

    def _init_f16(name: str, shape: tuple[int, ...], scale: float) -> onnx.TensorProto:
        arr = (rng.standard_normal(shape) * scale).astype(np.float16)
        return numpy_helper.from_array(arr, name=name)

    def _init_u8(name: str, shape: tuple[int, ...]) -> onnx.TensorProto:
        arr = rng.integers(0, 256, size=shape, dtype=np.uint8)
        return numpy_helper.from_array(arr, name=name)

    def _init_i64(name: str, vals: list[int]) -> onnx.TensorProto:
        return numpy_helper.from_array(np.array(vals, dtype=np.int64), name=name)

    # Share the large QMoE expert bank (~432 MiB) across both blocks to keep model
    # creation and I/O fast while testing both Qwen4MoeBlockAndNorm and Qwen4MoeBlock.
    initializers = [
        _init_u8("fc1_w", (256, 1024, 1024)),
        numpy_helper.from_array(np.full((256, 1024, 64), 0.025, dtype=np.float16), name="fc1_s"),
        _init_u8("fc2_w", (256, 2048, 256)),
        numpy_helper.from_array(np.full((256, 2048, 16), 0.025, dtype=np.float16), name="fc2_s"),
        _init_f16("next_scale", (2048,), scale=0.5),
        _init_f16("next_weight", (8192,), scale=0.5),
        _init_i64("shape_4_2048", [-1, 4, 2048]),
        _init_i64("shape_8192", [-1, 8192]),
        _init_i64("split_512_512", [512, 512]),
        _init_i64("axis_m2", [-2]),
        _init_i64("axis_m1", [-1]),
    ]

    nodes = []
    for idx, (x_in, st_in, inj_in, st_out, with_norm) in enumerate(
        [
            ("x1", "streams", "inject_w1", "mid_streams", True),
            ("x2", "mid_streams", "inject_w2", "out_streams", False),
        ],
        start=1,
    ):
        p = f"b{idx}_"
        initializers.extend(
            [
                _init_u8(f"{p}sh_gu_w", (1024, 64, 16)),
                _init_f16(f"{p}sh_gu_s", (1024, 64), scale=0.025),
                _init_u8(f"{p}sh_dn_w", (2048, 16, 16)),
                _init_f16(f"{p}sh_dn_s", (2048, 16), scale=0.025),
                _init_u8(f"{p}sh_gate_w", (1, 64, 16)),
                _init_f16(f"{p}sh_gate_s", (1, 64), scale=0.025),
                _init_u8(f"{p}router_w", (256, 64, 16)),
                _init_f16(f"{p}router_s", (256, 64), scale=0.025),
            ]
        )
        nodes.extend(
            [
                helper.make_node(
                    "MatMulNBits",
                    [x_in, f"{p}sh_gu_w", f"{p}sh_gu_s"],
                    [f"{p}sh_gu"],
                    domain="com.microsoft",
                    K=2048,
                    N=1024,
                    bits=4,
                    block_size=32,
                ),
                helper.make_node(
                    "Split", [f"{p}sh_gu", "split_512_512"], [f"{p}g", f"{p}u"], axis=-1
                ),
                helper.make_node("Sigmoid", [f"{p}g"], [f"{p}g_sig"]),
                helper.make_node("Mul", [f"{p}g", f"{p}g_sig"], [f"{p}g_silu"]),
                helper.make_node("Mul", [f"{p}g_silu", f"{p}u"], [f"{p}sw"]),
                helper.make_node(
                    "MatMulNBits",
                    [f"{p}sw", f"{p}sh_dn_w", f"{p}sh_dn_s"],
                    [f"{p}sh_dn"],
                    domain="com.microsoft",
                    K=512,
                    N=2048,
                    bits=4,
                    block_size=32,
                ),
                helper.make_node(
                    "MatMulNBits",
                    [x_in, f"{p}sh_gate_w", f"{p}sh_gate_s"],
                    [f"{p}sh_gate"],
                    domain="com.microsoft",
                    K=2048,
                    N=1,
                    bits=4,
                    block_size=32,
                ),
                helper.make_node(
                    "MatMulNBits",
                    [x_in, f"{p}router_w", f"{p}router_s"],
                    [f"{p}router"],
                    domain="com.microsoft",
                    K=2048,
                    N=256,
                    bits=4,
                    block_size=32,
                ),
                helper.make_node(
                    "QMoE",
                    [x_in, f"{p}router", "fc1_w", "fc1_s", "", "fc2_w", "fc2_s"],
                    [f"{p}qmoe"],
                    domain="com.microsoft",
                    k=8,
                    expert_weight_bits=4,
                    block_size=32,
                    swiglu_fusion=1,
                    activation_type="swiglu",
                    activation_alpha=1.0,
                    activation_beta=0.0,
                    normalize_routing_weights=1,
                ),
                helper.make_node("Sigmoid", [f"{p}sh_gate"], [f"{p}gate_sig"]),
                helper.make_node(
                    "GatedAdd",
                    [f"{p}qmoe", f"{p}sh_dn", f"{p}gate_sig"],
                    [f"{p}block_out"],
                    domain="com.microsoft",
                ),
                helper.make_node("Unsqueeze", [f"{p}block_out", "axis_m2"], [f"{p}bo_u"]),
                helper.make_node("Unsqueeze", [inj_in, "axis_m1"], [f"{p}iw_u"]),
                helper.make_node("Mul", [f"{p}bo_u", f"{p}iw_u"], [f"{p}inj_mul"]),
                helper.make_node("Reshape", [f"{p}inj_mul", "shape_8192"], [f"{p}inj_flat"]),
                helper.make_node("Add", [st_in, f"{p}inj_flat"], [st_out]),
            ]
        )
        if with_norm:
            nodes.extend(
                [
                    helper.make_node("Reshape", [st_out, "shape_4_2048"], [f"{p}r_in"]),
                    helper.make_node(
                        "SimplifiedLayerNormalization",
                        [f"{p}r_in", "next_scale"],
                        [f"{p}ln"],
                        axis=-1,
                        epsilon=1e-6,
                        stash_type=1,
                    ),
                    helper.make_node("Reshape", [f"{p}ln", "shape_8192"], [f"{p}r_out"]),
                    helper.make_node("Mul", [f"{p}r_out", "next_weight"], ["mid_norm"]),
                ]
            )

    graph = helper.make_graph(
        nodes,
        "qwen4_moe_block_e2e",
        [
            helper.make_tensor_value_info("streams", TensorProto.FLOAT16, ["T", 8192]),
            helper.make_tensor_value_info("x1", TensorProto.FLOAT16, ["T", 2048]),
            helper.make_tensor_value_info("inject_w1", TensorProto.FLOAT16, ["T", 4]),
            helper.make_tensor_value_info("x2", TensorProto.FLOAT16, ["T", 2048]),
            helper.make_tensor_value_info("inject_w2", TensorProto.FLOAT16, ["T", 4]),
        ],
        [
            helper.make_tensor_value_info("mid_streams", TensorProto.FLOAT16, ["T", 8192]),
            helper.make_tensor_value_info("mid_norm", TensorProto.FLOAT16, ["T", 8192]),
            helper.make_tensor_value_info("out_streams", TensorProto.FLOAT16, ["T", 8192]),
        ],
        initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )
    onnx.save_model(
        model,
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"{path.stem}.bin",
        size_threshold=1024,
    )


_MOE_SUBPROCESS_RUNNER = textwrap.dedent(
    """
    import os
    import sys
    import numpy as np
    import onnxruntime as ort

    model_path, inputs_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    lib = os.environ["ONNXRUNTIME_MLX_EP_LIB"]
    ort.register_execution_provider_library("MLXExecutionProvider", os.path.abspath(lib))
    opts = ort.SessionOptions()
    opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    sess = ort.InferenceSession(model_path, opts, providers=["MLXExecutionProvider"])
    data = np.load(inputs_path)
    mid_streams, mid_norm, out_streams = sess.run(
        None,
        {
            "streams": data["streams"],
            "x1": data["x1"],
            "inject_w1": data["inject_w1"],
            "x2": data["x2"],
            "inject_w2": data["inject_w2"],
        },
    )
    np.savez(out_path, mid_streams=mid_streams, mid_norm=mid_norm, out_streams=out_streams)
    """
)


def _run_moe_in_subprocess(
    model_path: Path,
    inputs_path: Path,
    out_path: Path,
    trace_path: Path,
    fuse_enabled: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    env = os.environ.copy()
    env["ORT_MLX_FUSE_QWEN4_MHC"] = "1" if fuse_enabled else "0"
    env["ONNXRUNTIME_EP_MLX_TRACE"] = str(trace_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _MOE_SUBPROCESS_RUNNER,
            str(model_path),
            str(inputs_path),
            str(out_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"MoE subprocess fuse={fuse_enabled} failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    res = np.load(out_path)
    return res["mid_streams"], res["mid_norm"], res["out_streams"], trace_path.read_text()


def test_qwen4_moe_block_fusion_on_vs_off_parity(tmp_path: Path) -> None:
    """Verify Qwen4MoeBlockAndNorm and Qwen4MoeBlock fusion-on matches fusion-off end-to-end."""
    if not _ep_and_host_support_metal4_nax():
        pytest.skip("requires Metal 4.0 NAX GPU and NAX-enabled MLX EP")

    model_path = tmp_path / "qwen4_moe_block.onnx"
    _build_qwen4_moe_block_model(model_path)

    seq_len = 4
    rng = np.random.default_rng(777)
    streams = (rng.standard_normal((seq_len, 8192)) * 0.25).astype(np.float16)
    x1 = (rng.standard_normal((seq_len, 2048)) * 0.5).astype(np.float16)
    inject_w1 = (rng.uniform(0.3, 1.5, size=(seq_len, 4))).astype(np.float16)
    x2 = (rng.standard_normal((seq_len, 2048)) * 0.5).astype(np.float16)
    inject_w2 = (rng.uniform(0.3, 1.5, size=(seq_len, 4))).astype(np.float16)
    inputs_path = tmp_path / "moe_inputs.npz"
    np.savez(
        inputs_path,
        streams=streams,
        x1=x1,
        inject_w1=inject_w1,
        x2=x2,
        inject_w2=inject_w2,
    )

    f_mid, f_norm, f_out, fused_trace = _run_moe_in_subprocess(
        model_path,
        inputs_path,
        tmp_path / "moe_fused.npz",
        tmp_path / "moe_fused.trace.json",
        fuse_enabled=True,
    )
    u_mid, u_norm, u_out, unfused_trace = _run_moe_in_subprocess(
        model_path,
        inputs_path,
        tmp_path / "moe_unfused.npz",
        tmp_path / "moe_unfused.trace.json",
        fuse_enabled=False,
    )

    for fused_op, fast_tag in (
        ("Qwen4MoeBlockAndNorm", "mlx_qwen4_moe_block_and_norm"),
        ("Qwen4MoeBlock", "mlx_qwen4_moe_block"),
    ):
        assert f'"op_type":"{fused_op}"' in fused_trace, f"expected {fused_op} in fused trace"
        assert fast_tag in fused_trace, f"expected {fast_tag} fast path in fused trace"
        assert f'"op_type":"{fused_op}"' not in unfused_trace, (
            f"unexpected {fused_op} in unfused trace"
        )
        assert fast_tag not in unfused_trace, f"unexpected {fast_tag} in unfused trace"

    assert np.all(np.isfinite(f_mid))
    assert np.all(np.isfinite(f_norm))
    assert np.all(np.isfinite(f_out))
    delta1 = float(np.max(np.abs(f_mid.astype(np.float32) - streams.astype(np.float32))))
    delta2 = float(np.max(np.abs(f_out.astype(np.float32) - f_mid.astype(np.float32))))
    assert delta1 > 0.5, f"expected O(1) Qwen4MoeBlockAndNorm delta > 0.5, got {delta1}"
    assert delta2 > 0.5, f"expected O(1) Qwen4MoeBlock delta > 0.5, got {delta2}"

    np.testing.assert_allclose(f_mid, u_mid, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(f_norm, u_norm, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(f_out, u_out, rtol=2e-2, atol=2e-2)
