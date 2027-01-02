//! Compile-time plan fusion and Metal-accelerated ops for Qwen4 mHC Hyper-Connections,
//! Split-SwiGLU, and DFlash2 dynamic convolutions (Waves 2E & 2F).
//!
//! All fused ops preserve exact FP16/FP32 mathematical semantics (zero precision loss) and
//! execute as single Metal kernels via `nax_matmul.cpp` / `nax_matmul.metal`.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_int};
use std::sync::OnceLock;

use half::{bf16, f16};

use crate::engine::{
    ConstTensor, MlxError, NodeDesc, OutRef, Src, SubgraphDesc, TensorRef, TranslationContext,
};
use crate::mlx::{Array, VectorArray};
use crate::registry::{
    ClaimResult, CompileShapeSafety, K_ANY_OPSET, NodeView, OpRegistration, OpRegistry,
    SemanticState,
};
use crate::sys::{mlx, ort};

pub const FUSED_DOMAIN: &str = "com.ort.mlx.fused";

const OP_HC_NORM: &str = "Qwen4HcNorm";
const OP_HC_DOWN_ACT: &str = "Qwen4HcDownAct";
const OP_HC_PRE_MIX_MEAN: &str = "Qwen4HcPreMixMean";
const OP_HC_INJECT: &str = "Qwen4HcInject";
const OP_HC_INJECT_AND_NORM: &str = "Qwen4HcInjectAndNorm";
const OP_SPLIT_SWIGLU: &str = "Qwen4SplitSwiglu";
const OP_DFLASH2_DYNCONV: &str = "Dflash2DynConv";
const OP_GATED_ADD_HC_INJECT: &str = "Qwen4GatedAddHcInject";
const OP_GATED_ADD_HC_INJECT_AND_NORM: &str = "Qwen4GatedAddHcInjectAndNorm";
const OP_SIGMOID_MUL: &str = "Qwen4SigmoidMul";
const OP_MHC_PRE: &str = "Qwen4MhcPre";
const OP_MOE_BLOCK: &str = "Qwen4MoeBlock";
const OP_MOE_BLOCK_AND_NORM: &str = "Qwen4MoeBlockAndNorm";

unsafe extern "C" {
    fn onnxrt_mlx_has_qwen4_fused_kernels() -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn onnxrt_mlx_qwen4_moe_block(
        out_streams: *mut mlx::mlx_array,
        out_norm: *mut mlx::mlx_array,
        x: mlx::mlx_array,
        streams: mlx::mlx_array,
        inject_w: mlx::mlx_array,
        sh_gu_w: mlx::mlx_array,
        sh_gu_s: mlx::mlx_array,
        sh_dn_w: mlx::mlx_array,
        sh_dn_s: mlx::mlx_array,
        sh_gate_w: mlx::mlx_array,
        sh_gate_s: mlx::mlx_array,
        router_w: mlx::mlx_array,
        router_s: mlx::mlx_array,
        fc1_w: mlx::mlx_array,
        fc1_s: mlx::mlx_array,
        fc2_w: mlx::mlx_array,
        fc2_s: mlx::mlx_array,
        next_scale: mlx::mlx_array,
        next_weight: mlx::mlx_array,
        and_norm: c_int,
        eps: f32,
        prescale_mask: u32,
        sh_gu_cw: mlx::mlx_array,
        router_cw: mlx::mlx_array,
        sh_dn_cw: mlx::mlx_array,
        fc1_cw: mlx::mlx_array,
        fc2_cw: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_mhc_pre(
        out_mixed: *mut mlx::mlx_array,
        out_inj: *mut mlx::mlx_array,
        hc_norm: mlx::mlx_array,
        w_down: mlx::mlx_array,
        s_down: mlx::mlx_array,
        w_up: mlx::mlx_array,
        s_up: mlx::mlx_array,
        prescale_mask: u32,
        c_w_down: mlx::mlx_array,
        c_w_up: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_hc_norm(
        result: *mut mlx::mlx_array,
        streams: mlx::mlx_array,
        scale: mlx::mlx_array,
        weight: mlx::mlx_array,
        eps: f32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_hc_down_act(
        out_down: *mut mlx::mlx_array,
        out_inj: *mut mlx::mlx_array,
        raw260: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_hc_pre_mix_mean(
        result: *mut mlx::mlx_array,
        hc_norm: mlx::mlx_array,
        up_raw: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_hc_inject(
        result: *mut mlx::mlx_array,
        streams: mlx::mlx_array,
        block_out: mlx::mlx_array,
        inject_w: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_hc_inject_and_norm(
        out_streams: *mut mlx::mlx_array,
        out_norm: *mut mlx::mlx_array,
        streams: mlx::mlx_array,
        block_out: mlx::mlx_array,
        inject_w: mlx::mlx_array,
        next_scale: mlx::mlx_array,
        next_weight: mlx::mlx_array,
        eps: f32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_split_swiglu(
        result: *mut mlx::mlx_array,
        x: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_dflash2_dynconv(
        result: *mut mlx::mlx_array,
        x: mlx::mlx_array,
        kp: mlx::mlx_array,
        base0: mlx::mlx_array,
        base1: mlx::mlx_array,
        mask: mlx::mlx_array,
        delta_pair: c_int,
        out_fp32: c_int,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_gated_rms_norm(
        result: *mut mlx::mlx_array,
        x: mlx::mlx_array,
        scale: mlx::mlx_array,
        gate: mlx::mlx_array,
        c: c_int,
        eps: f32,
        use_silu: c_int,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_gated_add_hc_inject(
        result: *mut mlx::mlx_array,
        streams: mlx::mlx_array,
        x: mlx::mlx_array,
        y: mlx::mlx_array,
        gate_raw: mlx::mlx_array,
        inject_w: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_gated_add_hc_inject_and_norm(
        out_streams: *mut mlx::mlx_array,
        out_norm: *mut mlx::mlx_array,
        streams: mlx::mlx_array,
        x: mlx::mlx_array,
        y: mlx::mlx_array,
        gate_raw: mlx::mlx_array,
        inject_w: mlx::mlx_array,
        next_scale: mlx::mlx_array,
        next_weight: mlx::mlx_array,
        eps: f32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_sigmoid_mul(
        result: *mut mlx::mlx_array,
        x: mlx::mlx_array,
        g: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
}

fn qwen4_fusion_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ORT_MLX_FUSE_QWEN4_MHC").as_deref() != Ok("0"))
}

fn mhc_pre_fusion_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ORT_MLX_FUSE_MHC_PRE").as_deref() != Ok("0"))
}

fn moe_block_fusion_enabled() -> bool {
    std::env::var("ORT_MLX_FUSE_MOE_BLOCK").as_deref() != Ok("0")
        && std::env::var("ORT_MLX_QWEN4_NAX_QMOE").as_deref() != Ok("0")
        && std::env::var("ORT_MLX_QWEN4_SCOPED_QMOE").as_deref() != Ok("1")
}

fn has_qwen4_fused_kernels() -> bool {
    unsafe { onnxrt_mlx_has_qwen4_fused_kernels() != 0 }
}

fn fused_op_shape_safety(op_type: &str) -> CompileShapeSafety {
    let reason = match op_type {
        OP_HC_NORM => {
            "conservatively shape-keyed: branches between fused Metal HcNorm and MLX fallback by shape/dtype/stream"
        }
        OP_HC_DOWN_ACT => {
            "conservatively shape-keyed: branches between fused Metal HcDownAct and MLX fallback by shape/dtype/stream"
        }
        OP_HC_PRE_MIX_MEAN => {
            "conservatively shape-keyed: branches between fused Metal HcPreMixMean and MLX fallback by shape/dtype/stream"
        }
        OP_HC_INJECT => {
            "conservatively shape-keyed: branches between fused Metal HcInject (non-broadcast) and MLX fallback by shape/dtype/stream"
        }
        OP_HC_INJECT_AND_NORM => {
            "conservatively shape-keyed: branches between fused Metal HcInjectAndNorm (non-broadcast) and MLX fallback by shape/dtype/stream"
        }
        OP_SPLIT_SWIGLU => {
            "conservatively shape-keyed: branches between Metal SplitSwiGLU (last_dim % 8 == 0) and MLX split fallback"
        }
        OP_DFLASH2_DYNCONV => {
            "conservatively shape-keyed: branches between Metal Dflash2DynConv (2D [T,2048]) and MLX fallback by shape/dtype/stream"
        }
        OP_SIGMOID_MUL => {
            "conservatively shape-keyed: branches between Metal SigmoidMul (matching shape, size % 4 == 0) and MLX fallback"
        }
        OP_GATED_ADD_HC_INJECT => {
            "conservatively shape-keyed: branches between fused Metal GatedAddHcInject (scalar-per-row gate, non-broadcast) and unfused fallback"
        }
        OP_GATED_ADD_HC_INJECT_AND_NORM => {
            "conservatively shape-keyed: branches between fused Metal GatedAddHcInjectAndNorm (scalar-per-row gate, non-broadcast) and unfused fallback"
        }
        OP_MHC_PRE => {
            "conservatively shape-keyed: dispatches fused NAX mHC pre-mix for M <= 16 and MLX qmm fallback for M > 16 or unsafe scales"
        }
        OP_MOE_BLOCK => {
            "conservatively shape-keyed: dispatches fused NAX Qwen4MoeBlock or unfused MLX fallback by shape, NAX support, and scale safety"
        }
        OP_MOE_BLOCK_AND_NORM => {
            "conservatively shape-keyed: dispatches fused NAX Qwen4MoeBlockAndNorm or unfused MLX fallback by shape, NAX support, and scale safety"
        }
        _ => {
            "conservatively shape-keyed: custom Qwen4 fused op dispatches by runtime shape, dtype, and stream"
        }
    };
    CompileShapeSafety::ShapeKeyedOnly { reason }
}

fn c_err_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn claim_synthetic(_node: &NodeView) -> ClaimResult {
    Ok(())
}

// ============================================================================
// Runtime Translation Handlers & Unfused MLX Fallbacks
// ============================================================================

fn unfused_hc_norm(
    ctx: &mut TranslationContext,
    streams: mlx::mlx_array,
    scale: mlx::mlx_array,
    weight: mlx::mlx_array,
    eps: f32,
) -> Result<mlx::mlx_array, MlxError> {
    let r = ctx.reshape(streams, &[-1, 4, 2048])?;
    let normed = ctx.emit(|res, st| unsafe { mlx::mlx_fast_rms_norm(res, r, scale, eps, st) })?;
    let flat = ctx.reshape(normed, &[-1, 8192])?;
    ctx.mul(flat, weight)
}

fn unfused_hc_down_act(
    ctx: &mut TranslationContext,
    raw: mlx::mlx_array,
) -> Result<(mlx::mlx_array, mlx::mlx_array), MlxError> {
    let split_at = [256i32];
    let mut parts = VectorArray::new();
    let rc = unsafe {
        mlx::mlx_split_sections(
            parts.as_mut_ptr(),
            raw,
            split_at.as_ptr(),
            split_at.len(),
            -1,
            ctx.stream(),
        )
    };
    if rc != 0 || parts.size() != 2 {
        return Err("Qwen4HcDownAct fallback split failed".to_string());
    }
    let p0 = ctx.keep(parts.get(0));
    let p1 = ctx.keep(parts.get(1));
    let dt = ctx.dtype_of(raw);
    let inv4_f32 = ctx.scalar_f32(0.25);
    let inv4 = if dt == mlx::mlx_dtype__MLX_FLOAT32 {
        inv4_f32
    } else {
        ctx.astype(inv4_f32, dt)?
    };
    let two_f32 = ctx.scalar_f32(2.0);
    let two = if dt == mlx::mlx_dtype__MLX_FLOAT32 {
        two_f32
    } else {
        ctx.astype(two_f32, dt)?
    };
    let d0 = ctx.mul(p0, inv4)?;
    let s0 = ctx.unary(mlx::mlx_sigmoid, d0)?;
    let out_down = ctx.mul(d0, s0)?;
    let d1 = ctx.mul(p1, inv4)?;
    let s1 = ctx.unary(mlx::mlx_sigmoid, d1)?;
    let out_inj = ctx.mul(s1, two)?;
    Ok((out_down, out_inj))
}

fn unfused_hc_pre_mix_mean(
    ctx: &mut TranslationContext,
    hc_norm: mlx::mlx_array,
    up_raw: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let sig = ctx.unary(mlx::mlx_sigmoid, up_raw)?;
    let a = ctx.reshape(hc_norm, &[-1, 4, 2048])?;
    let b = ctx.reshape(sig, &[-1, 4, 2048])?;
    let prod = ctx.mul(a, b)?;
    ctx.emit(|res, st| unsafe { mlx::mlx_mean_axis(res, prod, 1, false, st) })
}

fn unfused_hc_inject(
    ctx: &mut TranslationContext,
    streams: mlx::mlx_array,
    block_out: mlx::mlx_array,
    inject_w: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let bo_u = ctx.expand_dims(block_out, -2)?;
    let iw_u = ctx.expand_dims(inject_w, -1)?;
    let prod = ctx.mul(bo_u, iw_u)?;
    let flat = ctx.reshape(prod, &[-1, 8192])?;
    ctx.add(streams, flat)
}

fn can_use_hc_inject_fast(
    ctx: &TranslationContext,
    streams: mlx::mlx_array,
    block_out: mlx::mlx_array,
    inject_w: mlx::mlx_array,
) -> Result<bool, MlxError> {
    if !has_qwen4_fused_kernels()
        || !ctx.is_gpu_stream()?
        || ctx.dtype_of(streams) != mlx::mlx_dtype__MLX_FLOAT16
        || ctx.dtype_of(block_out) != mlx::mlx_dtype__MLX_FLOAT16
        || ctx.dtype_of(inject_w) != mlx::mlx_dtype__MLX_FLOAT16
    {
        return Ok(false);
    }
    let st_shape = ctx.shape_of(streams);
    let bo_shape = ctx.shape_of(block_out);
    let iw_shape = ctx.shape_of(inject_w);
    if st_shape.len() < 2
        || st_shape.last().copied() != Some(8192)
        || !st_shape[..st_shape.len() - 2].iter().all(|&d| d == 1)
    {
        return Ok(false);
    }
    if bo_shape.is_empty()
        || iw_shape.is_empty()
        || bo_shape.last().copied() != Some(2048)
        || iw_shape.last().copied() != Some(4)
        || bo_shape[..bo_shape.len() - 1] != iw_shape[..iw_shape.len() - 1]
    {
        return Ok(false);
    }
    let t = st_shape[st_shape.len() - 2] as usize;
    Ok(ctx.size_of(block_out) == t * 2048)
}

fn can_use_hc_norm_weights_fast(
    ctx: &TranslationContext,
    scale: mlx::mlx_array,
    weight: mlx::mlx_array,
) -> bool {
    ctx.dtype_of(scale) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.shape_of(scale) == [2048]
        && ctx.dtype_of(weight) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.shape_of(weight) == [8192]
}

fn can_use_gated_add_fast(
    ctx: &TranslationContext,
    streams: mlx::mlx_array,
    x: mlx::mlx_array,
    y: mlx::mlx_array,
    gate_raw: mlx::mlx_array,
    inject_w: mlx::mlx_array,
) -> Result<bool, MlxError> {
    if !can_use_hc_inject_fast(ctx, streams, x, inject_w)? {
        return Ok(false);
    }
    let x_shape = ctx.shape_of(x);
    let y_shape = ctx.shape_of(y);
    let g_shape = ctx.shape_of(gate_raw);
    if ctx.dtype_of(y) != mlx::mlx_dtype__MLX_FLOAT16
        || ctx.dtype_of(gate_raw) != mlx::mlx_dtype__MLX_FLOAT16
        || x_shape != y_shape
    {
        return Ok(false);
    }
    let st_shape = ctx.shape_of(streams);
    let t = st_shape[st_shape.len() - 2] as usize;
    if ctx.size_of(gate_raw) != t {
        return Ok(false);
    }
    // Ensure gate_raw broadcasts cleanly as a per-row scalar onto y without reshaping rows.
    let per_row_shape = g_shape.len() == y_shape.len()
        && g_shape.last().copied() == Some(1)
        && g_shape[..g_shape.len() - 1] == y_shape[..y_shape.len() - 1];
    let unit_broadcast = t == 1 && (g_shape.is_empty() || g_shape.iter().all(|&d| d == 1));
    Ok(per_row_shape || unit_broadcast)
}

fn handle_hc_norm(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let streams = ctx.resolve(&n.inputs[0])?;
    let scale = ctx.resolve(&n.inputs[1])?;
    let weight = ctx.resolve(&n.inputs[2])?;
    let eps = n.floats.get("epsilon").copied().unwrap_or(1e-5);
    if has_qwen4_fused_kernels()
        && ctx.is_gpu_stream()?
        && ctx.dtype_of(streams) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.size_of(streams).is_multiple_of(8192)
        && can_use_hc_norm_weights_fast(ctx, scale, weight)
    {
        let mut err = [0 as c_char; 256];
        let out = ctx
            .emit(|res, stream| unsafe {
                onnxrt_mlx_qwen4_hc_norm(
                    res,
                    streams,
                    scale,
                    weight,
                    eps,
                    stream,
                    err.as_mut_ptr(),
                    err.len(),
                )
            })
            .map_err(|_| format!("Qwen4HcNorm failed: {}", c_err_string(&err)))?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    let out = unfused_hc_norm(ctx, streams, scale, weight, eps)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

fn hc_down_act_arrays(
    ctx: &mut TranslationContext,
    raw: mlx::mlx_array,
) -> Result<(mlx::mlx_array, mlx::mlx_array), MlxError> {
    let raw_shape = ctx.shape_of(raw);
    if has_qwen4_fused_kernels()
        && ctx.is_gpu_stream()?
        && ctx.dtype_of(raw) == mlx::mlx_dtype__MLX_FLOAT16
        && raw_shape.last().copied() == Some(260)
    {
        let mut err = [0 as c_char; 256];
        let mut raw0 = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let mut raw1 = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let rc = unsafe {
            onnxrt_mlx_qwen4_hc_down_act(
                &mut raw0,
                &mut raw1,
                raw,
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(format!("Qwen4HcDownAct failed: {}", c_err_string(&err)));
        }
        return Ok((
            ctx.keep(Array::from_raw(raw0)),
            ctx.keep(Array::from_raw(raw1)),
        ));
    }
    unfused_hc_down_act(ctx, raw)
}

fn hc_pre_mix_mean_array(
    ctx: &mut TranslationContext,
    hc_norm: mlx::mlx_array,
    up_raw: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    if has_qwen4_fused_kernels()
        && ctx.is_gpu_stream()?
        && ctx.dtype_of(hc_norm) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(up_raw) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.size_of(hc_norm).is_multiple_of(8192)
        && ctx.size_of(hc_norm) == ctx.size_of(up_raw)
    {
        let mut err = [0 as c_char; 256];
        return ctx
            .emit(|res, stream| unsafe {
                onnxrt_mlx_qwen4_hc_pre_mix_mean(
                    res,
                    hc_norm,
                    up_raw,
                    stream,
                    err.as_mut_ptr(),
                    err.len(),
                )
            })
            .map_err(|_| format!("Qwen4HcPreMixMean failed: {}", c_err_string(&err)));
    }
    unfused_hc_pre_mix_mean(ctx, hc_norm, up_raw)
}

fn handle_hc_down_act(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let raw = ctx.resolve(&n.inputs[0])?;
    let (a0, a1) = hc_down_act_arrays(ctx, raw)?;
    ctx.bind(&n.outputs[0], a0);
    ctx.bind(&n.outputs[1], a1);
    Ok(())
}

fn handle_hc_pre_mix_mean(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let hc_norm = ctx.resolve(&n.inputs[0])?;
    let up_raw = ctx.resolve(&n.inputs[1])?;
    let out = hc_pre_mix_mean_array(ctx, hc_norm, up_raw)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

fn handle_hc_inject(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let streams = ctx.resolve(&n.inputs[0])?;
    let block_out = ctx.resolve(&n.inputs[1])?;
    let inject_w = ctx.resolve(&n.inputs[2])?;
    if can_use_hc_inject_fast(ctx, streams, block_out, inject_w)? {
        let mut err = [0 as c_char; 256];
        let out = ctx
            .emit(|res, stream| unsafe {
                onnxrt_mlx_qwen4_hc_inject(
                    res,
                    streams,
                    block_out,
                    inject_w,
                    stream,
                    err.as_mut_ptr(),
                    err.len(),
                )
            })
            .map_err(|_| format!("Qwen4HcInject failed: {}", c_err_string(&err)))?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    let out = unfused_hc_inject(ctx, streams, block_out, inject_w)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

fn handle_hc_inject_and_norm(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let streams = ctx.resolve(&n.inputs[0])?;
    let block_out = ctx.resolve(&n.inputs[1])?;
    let inject_w = ctx.resolve(&n.inputs[2])?;
    let next_scale = ctx.resolve(&n.inputs[3])?;
    let next_weight = ctx.resolve(&n.inputs[4])?;
    let eps = n.floats.get("epsilon").copied().unwrap_or(1e-5);
    if can_use_hc_inject_fast(ctx, streams, block_out, inject_w)?
        && can_use_hc_norm_weights_fast(ctx, next_scale, next_weight)
    {
        let mut err = [0 as c_char; 256];
        let mut raw0 = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let mut raw1 = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let rc = unsafe {
            onnxrt_mlx_qwen4_hc_inject_and_norm(
                &mut raw0,
                &mut raw1,
                streams,
                block_out,
                inject_w,
                next_scale,
                next_weight,
                eps,
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "Qwen4HcInjectAndNorm failed: {}",
                c_err_string(&err)
            ));
        }
        let a0 = ctx.keep(Array::from_raw(raw0));
        let a1 = ctx.keep(Array::from_raw(raw1));
        ctx.bind(&n.outputs[0], a0);
        ctx.bind(&n.outputs[1], a1);
        return Ok(());
    }
    let out_streams = unfused_hc_inject(ctx, streams, block_out, inject_w)?;
    let out_norm = unfused_hc_norm(ctx, out_streams, next_scale, next_weight, eps)?;
    ctx.bind(&n.outputs[0], out_streams);
    ctx.bind(&n.outputs[1], out_norm);
    Ok(())
}

fn handle_split_swiglu(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let x_shape = ctx.shape_of(x);
    let last_dim = x_shape.last().copied().unwrap_or(0);
    if has_qwen4_fused_kernels()
        && ctx.is_gpu_stream()?
        && ctx.dtype_of(x) == mlx::mlx_dtype__MLX_FLOAT16
        && !x_shape.is_empty()
        && last_dim >= 8
        && last_dim % 8 == 0
    {
        let mut err = [0 as c_char; 256];
        let out = ctx
            .emit(|res, stream| unsafe {
                onnxrt_mlx_qwen4_split_swiglu(res, x, stream, err.as_mut_ptr(), err.len())
            })
            .map_err(|_| format!("Qwen4SplitSwiglu failed: {}", c_err_string(&err)))?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    if x_shape.is_empty() {
        return Err("Qwen4SplitSwiglu: input must have rank >= 1".to_string());
    }
    let split_at = [(last_dim + 1) / 2];
    let mut parts = VectorArray::new();
    let rc = unsafe {
        mlx::mlx_split_sections(
            parts.as_mut_ptr(),
            x,
            split_at.as_ptr(),
            split_at.len(),
            -1,
            ctx.stream(),
        )
    };
    if rc != 0 || parts.size() != 2 {
        return Err("Qwen4SplitSwiglu fallback split failed".to_string());
    }
    let gate = ctx.keep(parts.get(0));
    let up = ctx.keep(parts.get(1));
    let sig = ctx.unary(mlx::mlx_sigmoid, gate)?;
    let silu = ctx.mul(gate, sig)?;
    let out = ctx.mul(silu, up)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn unfused_dflash2_dynconv(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    kp: mlx::mlx_array,
    b0: mlx::mlx_array,
    b1: mlx::mlx_array,
    mask: mlx::mlx_array,
    delta_pair: c_int,
    out_fp32: c_int,
) -> Result<mlx::mlx_array, MlxError> {
    let x_shape = ctx.shape_of(x);
    if x_shape.is_empty() {
        return Err("Dflash2DynConv: x must have rank >= 1".to_string());
    }
    let (slot0, slot1) = match delta_pair {
        0 => (0i32, 1i32),
        1 => (2i32, 3i32),
        _ => return Err(format!("Dflash2DynConv: invalid delta_pair {delta_pair}")),
    };
    let kp4 = ctx.reshape(kp, &[-1, 4, 128])?;
    let kp4_shape = ctx.shape_of(kp4);
    let t_kp = kp4_shape[0];
    let s0 = ctx.slice(kp4, &[0, slot0, 0], &[t_kp, slot0 + 1, 128])?;
    let s1 = ctx.slice(kp4, &[0, slot1, 0], &[t_kp, slot1 + 1, 128])?;
    let d0 = ctx.reshape(s0, &[-1, 128, 1])?;
    let d1 = ctx.reshape(s1, &[-1, 128, 1])?;
    let c0_raw = ctx.add(b0, d0)?;
    let c1_raw = ctx.add(b1, d1)?;
    let c0 = ctx.reshape(c0_raw, &[-1, 2048])?;
    let c1 = ctx.reshape(c1_raw, &[-1, 2048])?;
    let x_shift = if x_shape[0] <= 1 {
        x
    } else {
        let starts = vec![0i32; x_shape.len()];
        let mut head_stops = x_shape.clone();
        head_stops[0] = 1;
        let head = ctx.slice(x, &starts, &head_stops)?;
        let mut body_stops = x_shape;
        body_stops[0] -= 1;
        let body = ctx.slice(x, &starts, &body_stops)?;
        ctx.concat2(head, body, 0)?
    };
    let cast_if_needed =
        |ctx: &mut TranslationContext, arr: mlx::mlx_array| -> Result<mlx::mlx_array, MlxError> {
            if out_fp32 != 0 && ctx.dtype_of(arr) != mlx::mlx_dtype__MLX_FLOAT32 {
                ctx.astype(arr, mlx::mlx_dtype__MLX_FLOAT32)
            } else {
                Ok(arr)
            }
        };
    let x_c = cast_if_needed(ctx, x)?;
    let xs_c = cast_if_needed(ctx, x_shift)?;
    let c0_c = cast_if_needed(ctx, c0)?;
    let c1_c = cast_if_needed(ctx, c1)?;
    let mask_c = cast_if_needed(ctx, mask)?;
    let term0 = ctx.mul(x_c, c0_c)?;
    let inner = ctx.mul(xs_c, c1_c)?;
    let term1 = ctx.mul(inner, mask_c)?;
    ctx.add(term0, term1)
}

fn handle_dflash2_dynconv(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let kp = ctx.resolve(&n.inputs[1])?;
    let b0 = ctx.resolve(&n.inputs[2])?;
    let b1 = ctx.resolve(&n.inputs[3])?;
    let mask = ctx.resolve(&n.inputs[4])?;
    let delta_pair = n.ints.get("delta_pair").copied().unwrap_or(0) as c_int;
    let out_fp32 = n.ints.get("out_fp32").copied().unwrap_or(0) as c_int;
    let x_shape = ctx.shape_of(x);
    let can_fast = has_qwen4_fused_kernels()
        && ctx.is_gpu_stream()?
        && (delta_pair == 0 || delta_pair == 1)
        && ctx.dtype_of(x) == mlx::mlx_dtype__MLX_FLOAT16
        && x_shape.len() == 2
        && x_shape[1] == 2048
        && ctx.dtype_of(kp) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.size_of(kp) == (x_shape[0] as usize) * 512
        && ctx.dtype_of(b0) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.size_of(b0) == 2048
        && ctx.dtype_of(b1) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.size_of(b1) == 2048
        && ctx.dtype_of(mask) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.shape_of(mask) == [x_shape[0], 1];
    if can_fast {
        let mut err = [0 as c_char; 256];
        let out = ctx
            .emit(|res, stream| unsafe {
                onnxrt_mlx_dflash2_dynconv(
                    res,
                    x,
                    kp,
                    b0,
                    b1,
                    mask,
                    delta_pair,
                    out_fp32,
                    stream,
                    err.as_mut_ptr(),
                    err.len(),
                )
            })
            .map_err(|_| format!("Dflash2DynConv failed: {}", c_err_string(&err)))?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    let out = unfused_dflash2_dynconv(ctx, x, kp, b0, b1, mask, delta_pair, out_fp32)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(crate) fn try_fused_gated_rms_norm(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    scale: mlx::mlx_array,
    gate: mlx::mlx_array,
    c: i32,
    eps: f32,
    use_silu: bool,
) -> Result<Option<mlx::mlx_array>, MlxError> {
    if !qwen4_fusion_enabled()
        || !ctx.is_gpu_stream()?
        || !has_qwen4_fused_kernels()
        || c <= 0
        || c % 4 != 0
        || ctx.shape_of(scale) != [c]
        || ctx.shape_of(gate) != ctx.shape_of(x)
    {
        return Ok(None);
    }
    let mut err = [0 as c_char; 256];
    let out = ctx
        .emit(|res, stream| unsafe {
            onnxrt_mlx_qwen4_gated_rms_norm(
                res,
                x,
                scale,
                gate,
                c as c_int,
                eps,
                if use_silu { 1 } else { 0 },
                stream,
                err.as_mut_ptr(),
                err.len(),
            )
        })
        .map_err(|_| format!("Qwen4GatedRmsNorm failed: {}", c_err_string(&err)))?;
    Ok(Some(out))
}

fn handle_gated_add_hc_inject(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let streams = ctx.resolve(&n.inputs[0])?;
    let x = ctx.resolve(&n.inputs[1])?;
    let y = ctx.resolve(&n.inputs[2])?;
    let gate_raw = ctx.resolve(&n.inputs[3])?;
    let inject_w = ctx.resolve(&n.inputs[4])?;
    if can_use_gated_add_fast(ctx, streams, x, y, gate_raw, inject_w)? {
        let mut err = [0 as c_char; 256];
        let out = ctx
            .emit(|res, stream| unsafe {
                onnxrt_mlx_qwen4_gated_add_hc_inject(
                    res,
                    streams,
                    x,
                    y,
                    gate_raw,
                    inject_w,
                    stream,
                    err.as_mut_ptr(),
                    err.len(),
                )
            })
            .map_err(|_| format!("Qwen4GatedAddHcInject failed: {}", c_err_string(&err)))?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    let sig = ctx.unary(mlx::mlx_sigmoid, gate_raw)?;
    let scaled = ctx.mul(y, sig)?;
    let block_out = ctx.add(x, scaled)?;
    let out = if can_use_hc_inject_fast(ctx, streams, block_out, inject_w)? {
        let mut err = [0 as c_char; 256];
        ctx.emit(|res, stream| unsafe {
            onnxrt_mlx_qwen4_hc_inject(
                res,
                streams,
                block_out,
                inject_w,
                stream,
                err.as_mut_ptr(),
                err.len(),
            )
        })
        .map_err(|_| format!("Qwen4HcInject fallback failed: {}", c_err_string(&err)))?
    } else {
        unfused_hc_inject(ctx, streams, block_out, inject_w)?
    };
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

fn handle_gated_add_hc_inject_and_norm(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let streams = ctx.resolve(&n.inputs[0])?;
    let x = ctx.resolve(&n.inputs[1])?;
    let y = ctx.resolve(&n.inputs[2])?;
    let gate_raw = ctx.resolve(&n.inputs[3])?;
    let inject_w = ctx.resolve(&n.inputs[4])?;
    let next_scale = ctx.resolve(&n.inputs[5])?;
    let next_weight = ctx.resolve(&n.inputs[6])?;
    let eps = n.floats.get("epsilon").copied().unwrap_or(1e-5);
    let norm_ok = can_use_hc_norm_weights_fast(ctx, next_scale, next_weight);
    if norm_ok && can_use_gated_add_fast(ctx, streams, x, y, gate_raw, inject_w)? {
        let mut err = [0 as c_char; 256];
        let mut raw0 = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let mut raw1 = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let rc = unsafe {
            onnxrt_mlx_qwen4_gated_add_hc_inject_and_norm(
                &mut raw0,
                &mut raw1,
                streams,
                x,
                y,
                gate_raw,
                inject_w,
                next_scale,
                next_weight,
                eps,
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "Qwen4GatedAddHcInjectAndNorm failed: {}",
                c_err_string(&err)
            ));
        }
        let a0 = ctx.keep(Array::from_raw(raw0));
        let a1 = ctx.keep(Array::from_raw(raw1));
        ctx.bind(&n.outputs[0], a0);
        ctx.bind(&n.outputs[1], a1);
        return Ok(());
    }
    let sig = ctx.unary(mlx::mlx_sigmoid, gate_raw)?;
    let scaled = ctx.mul(y, sig)?;
    let block_out = ctx.add(x, scaled)?;
    if norm_ok && can_use_hc_inject_fast(ctx, streams, block_out, inject_w)? {
        let mut err = [0 as c_char; 256];
        let mut raw0 = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let mut raw1 = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let rc = unsafe {
            onnxrt_mlx_qwen4_hc_inject_and_norm(
                &mut raw0,
                &mut raw1,
                streams,
                block_out,
                inject_w,
                next_scale,
                next_weight,
                eps,
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "Qwen4GatedAddHcInjectAndNorm fallback failed: {}",
                c_err_string(&err)
            ));
        }
        let a0 = ctx.keep(Array::from_raw(raw0));
        let a1 = ctx.keep(Array::from_raw(raw1));
        ctx.bind(&n.outputs[0], a0);
        ctx.bind(&n.outputs[1], a1);
        return Ok(());
    }
    let out_streams = unfused_hc_inject(ctx, streams, block_out, inject_w)?;
    let out_norm = unfused_hc_norm(ctx, out_streams, next_scale, next_weight, eps)?;
    ctx.bind(&n.outputs[0], out_streams);
    ctx.bind(&n.outputs[1], out_norm);
    Ok(())
}

fn handle_sigmoid_mul(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let g = ctx.resolve(&n.inputs[1])?;
    if has_qwen4_fused_kernels()
        && ctx.is_gpu_stream()?
        && ctx.dtype_of(x) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(g) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.shape_of(x) == ctx.shape_of(g)
        && ctx.size_of(x).is_multiple_of(4)
    {
        let mut err = [0 as c_char; 256];
        let out = ctx
            .emit(|res, stream| unsafe {
                onnxrt_mlx_qwen4_sigmoid_mul(res, x, g, stream, err.as_mut_ptr(), err.len())
            })
            .map_err(|_| format!("Qwen4SigmoidMul failed: {}", c_err_string(&err)))?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    let sig = ctx.unary(mlx::mlx_sigmoid, g)?;
    let out = ctx.mul(x, sig)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

fn handle_mhc_pre(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let hn = ctx.resolve(&n.inputs[0])?;
    let hn_shape = ctx.shape_of(hn);
    if hn_shape.last().copied() != Some(8192) {
        return Err("Qwen4MhcPre: hc_norm last dim must be 8192".to_string());
    }
    let mut m: i32 = 1;
    for &d in &hn_shape[..hn_shape.len().saturating_sub(1)] {
        m *= d;
    }
    let w_down = crate::ops::quant::matmulnbits_repack_ref(ctx, &n.inputs[1], 260, 8192, 32, 4)?;
    let s_down = crate::ops::quant::matmulnbits_scales_ref(ctx, &n.inputs[2], 260, 256)?;
    let w_up = crate::ops::quant::matmulnbits_repack_ref(ctx, &n.inputs[3], 8192, 256, 32, 4)?;
    let s_up = crate::ops::quant::matmulnbits_scales_ref(ctx, &n.inputs[4], 8192, 8)?;

    let use_fused = ctx.is_gpu_stream()?
        && (1..=16).contains(&m)
        && ctx.dtype_of(hn) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(s_down) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(s_up) == mlx::mlx_dtype__MLX_FLOAT16
        && crate::ops::packed_matmul::supports_nax_matmul(ctx)
        && crate::ops::quant::qmoe_gather_scales_safe(
            ctx,
            &n.inputs[2],
            4,
            32,
            8192,
            65504.0,
            "fp16",
        )?
        && crate::ops::quant::qmoe_gather_scales_safe(
            ctx,
            &n.inputs[4],
            4,
            32,
            256,
            65504.0,
            "fp16",
        )?;
    if use_fused {
        let null_arr = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        // At 1 <= M <= 16, mhc_down (K=8192, N=260) is memory-bandwidth bound, so exact post-scale
        // matches prescale speed while eliminating 64x-replicated down-fixups and ||w_up||_2 error
        // amplification into mhc_up. Prescale only mhc_up here.
        let up_cw = crate::ops::quant::nax_prescale_weight_err(
            ctx,
            &n.inputs[3],
            &n.inputs[4],
            w_up,
            s_up,
            2,
        )?;
        let prescale_mask = u32::from(up_cw.is_some()) << 1;
        let mut err = [0 as c_char; 256];
        let mut raw0 = null_arr;
        let mut raw1 = null_arr;
        let rc = unsafe {
            onnxrt_mlx_qwen4_mhc_pre(
                &mut raw0,
                &mut raw1,
                hn,
                w_down,
                s_down,
                w_up,
                s_up,
                prescale_mask,
                null_arr,
                up_cw.unwrap_or(null_arr),
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(format!("Qwen4MhcPre failed: {}", c_err_string(&err)));
        }
        ctx.mark_fast("mlx_qwen4_mhc_pre");
        let a0 = ctx.keep(Array::from_raw(raw0));
        let a1 = ctx.keep(Array::from_raw(raw1));
        ctx.bind(&n.outputs[0], a0);
        ctx.bind(&n.outputs[1], a1);
        return Ok(());
    }

    // Fallback for M > 16, CPU streams, non-FP16, or scale-overflow weights:
    // exact MLX quantized_matmul + hc_down_act + hc_pre_mix_mean.
    let hn2 = ctx.reshape(hn, &[m, 8192])?;
    let raw260_2d = crate::ops::quant::matmulnbits_qmm_std_int4(
        ctx,
        hn2,
        w_down,
        s_down,
        &n.inputs[2],
        260,
        256,
    )?;
    let mut raw260_shape = hn_shape.clone();
    *raw260_shape.last_mut().unwrap() = 260;
    let raw260 = ctx.reshape(raw260_2d, &raw260_shape)?;

    let (down, inj) = hc_down_act_arrays(ctx, raw260)?;
    let down2 = ctx.reshape(down, &[m, 256])?;
    let up_raw_2d =
        crate::ops::quant::matmulnbits_qmm_std_int4(ctx, down2, w_up, s_up, &n.inputs[4], 8192, 8)?;
    let mut up_shape = hn_shape;
    *up_shape.last_mut().unwrap() = 8192;
    let up_raw = ctx.reshape(up_raw_2d, &up_shape)?;
    let mixed = hc_pre_mix_mean_array(ctx, hn, up_raw)?;
    ctx.bind(&n.outputs[0], mixed);
    ctx.bind(&n.outputs[1], inj);
    Ok(())
}

pub fn register(registry: &mut OpRegistry) {
    let ops: [(&str, crate::registry::OpHandler); 13] = [
        (OP_HC_NORM, handle_hc_norm),
        (OP_HC_DOWN_ACT, handle_hc_down_act),
        (OP_HC_PRE_MIX_MEAN, handle_hc_pre_mix_mean),
        (OP_HC_INJECT, handle_hc_inject),
        (OP_HC_INJECT_AND_NORM, handle_hc_inject_and_norm),
        (OP_SPLIT_SWIGLU, handle_split_swiglu),
        (OP_DFLASH2_DYNCONV, handle_dflash2_dynconv),
        (OP_SIGMOID_MUL, handle_sigmoid_mul),
        (OP_GATED_ADD_HC_INJECT, handle_gated_add_hc_inject),
        (
            OP_GATED_ADD_HC_INJECT_AND_NORM,
            handle_gated_add_hc_inject_and_norm,
        ),
        (OP_MHC_PRE, handle_mhc_pre),
        (OP_MOE_BLOCK, handle_moe_block),
        (OP_MOE_BLOCK_AND_NORM, handle_moe_block_and_norm),
    ];
    for (op_type, handler) in ops {
        let CompileShapeSafety::ShapeKeyedOnly { reason } = fused_op_shape_safety(op_type) else {
            unreachable!("all Qwen4 fused ops must be ShapeKeyedOnly");
        };
        registry.register_shape_keyed(
            OpRegistration {
                domain: FUSED_DOMAIN,
                op_type,
                min_opset: K_ANY_OPSET,
                max_opset: K_ANY_OPSET,
                handler,
                claim: claim_synthetic,
                semantic_state: SemanticState::Stateless,
            },
            reason,
        );
    }
}

fn handle_moe_block_impl(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    and_norm: bool,
) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let streams = ctx.resolve(&n.inputs[1])?;
    let inject_w = ctx.resolve(&n.inputs[2])?;
    let x_shape = ctx.shape_of(x);
    if x_shape.last().copied() != Some(2048) {
        return Err("Qwen4MoeBlock: x last dim must be 2048".to_string());
    }
    let sh_gu_w = crate::ops::quant::matmulnbits_repack_ref(ctx, &n.inputs[3], 1024, 2048, 32, 4)?;
    let sh_gu_s = crate::ops::quant::matmulnbits_scales_ref(ctx, &n.inputs[4], 1024, 64)?;
    let sh_dn_w = crate::ops::quant::matmulnbits_repack_ref(ctx, &n.inputs[5], 2048, 512, 32, 4)?;
    let sh_dn_s = crate::ops::quant::matmulnbits_scales_ref(ctx, &n.inputs[6], 2048, 16)?;
    let sh_gate_w = crate::ops::quant::matmulnbits_repack_ref(ctx, &n.inputs[7], 1, 2048, 32, 4)?;
    let sh_gate_s = crate::ops::quant::matmulnbits_scales_ref(ctx, &n.inputs[8], 1, 64)?;
    let router_w = crate::ops::quant::matmulnbits_repack_ref(ctx, &n.inputs[9], 256, 2048, 32, 4)?;
    let router_s = crate::ops::quant::matmulnbits_scales_ref(ctx, &n.inputs[10], 256, 64)?;

    let null_arr = mlx::mlx_array {
        ctx: std::ptr::null_mut(),
    };
    let (next_scale, next_weight, eps) = if and_norm {
        (
            ctx.resolve(&n.inputs[15])?,
            ctx.resolve(&n.inputs[16])?,
            n.floats.get("epsilon").copied().unwrap_or(1e-5),
        )
    } else {
        (null_arr, null_arr, 1e-5)
    };

    let fc1_raw = ctx.resolve(&n.inputs[11])?;
    let fc1_s_raw = ctx.resolve(&n.inputs[12])?;
    let fc2_raw = ctx.resolve(&n.inputs[13])?;
    let fc2_s_raw = ctx.resolve(&n.inputs[14])?;

    let can_fast = ctx.is_gpu_stream()?
        && crate::ops::packed_matmul::supports_nax_matmul(ctx)
        && std::env::var("ORT_MLX_QWEN4_NAX_QMOE").as_deref() != Ok("0")
        && std::env::var("ORT_MLX_QWEN4_SCOPED_QMOE").as_deref() != Ok("1")
        && can_use_hc_inject_fast(ctx, streams, x, inject_w)?
        && (!and_norm || can_use_hc_norm_weights_fast(ctx, next_scale, next_weight))
        && ctx.dtype_of(sh_gu_s) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(sh_dn_s) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(sh_gate_s) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(router_s) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.shape_of(fc1_raw) == [256, 1024, 1024]
        && ctx.shape_of(fc1_s_raw) == [256, 1024, 64]
        && ctx.shape_of(fc2_raw) == [256, 2048, 256]
        && ctx.shape_of(fc2_s_raw) == [256, 2048, 16]
        && ctx.dtype_of(fc1_s_raw) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(fc2_s_raw) == mlx::mlx_dtype__MLX_FLOAT16
        && crate::ops::quant::qmoe_gather_scales_safe(
            ctx,
            &n.inputs[4],
            4,
            32,
            2048,
            65504.0,
            "fp16",
        )?
        && crate::ops::quant::qmoe_gather_scales_safe(
            ctx,
            &n.inputs[6],
            4,
            32,
            512,
            65504.0,
            "fp16",
        )?
        && crate::ops::quant::qmoe_gather_scales_safe(
            ctx,
            &n.inputs[8],
            4,
            32,
            2048,
            65504.0,
            "fp16",
        )?
        && crate::ops::quant::qmoe_gather_scales_safe(
            ctx,
            &n.inputs[10],
            4,
            32,
            2048,
            65504.0,
            "fp16",
        )?
        && crate::ops::quant::qmoe_gather_scales_safe(
            ctx,
            &n.inputs[12],
            4,
            32,
            2048,
            65504.0,
            "fp16",
        )?
        && crate::ops::quant::qmoe_gather_scales_safe(
            ctx,
            &n.inputs[14],
            4,
            32,
            512,
            65504.0,
            "fp16",
        )?;

    if can_fast {
        let fc1_w = crate::ops::quant::align_nax_qmoe_u32_weight(ctx, &n.inputs[11], fc1_raw)?;
        let fc2_w = crate::ops::quant::align_nax_qmoe_u32_weight(ctx, &n.inputs[13], fc2_raw)?;
        let sh_gu_cw = crate::ops::quant::nax_prescale_weight_err(
            ctx,
            &n.inputs[3],
            &n.inputs[4],
            sh_gu_w,
            sh_gu_s,
            8,
        )?;
        let pre_prescale = sh_gu_cw.is_some();
        let sh_dn_cw = crate::ops::quant::nax_prescale_weight_err(
            ctx,
            &n.inputs[5],
            &n.inputs[6],
            sh_dn_w,
            sh_dn_s,
            8,
        )?;
        let fc1_cw = crate::ops::quant::nax_prescale_weight_err(
            ctx,
            &n.inputs[11],
            &n.inputs[12],
            fc1_w,
            fc1_s_raw,
            8,
        )?;
        let fc2_cw = crate::ops::quant::nax_prescale_weight_err(
            ctx,
            &n.inputs[13],
            &n.inputs[14],
            fc2_w,
            fc2_s_raw,
            8,
        )?;
        let prescale_mask = u32::from(pre_prescale)
            | (u32::from(sh_dn_cw.is_some()) << 1)
            | (u32::from(fc1_cw.is_some()) << 2)
            | (u32::from(fc2_cw.is_some()) << 3);
        let mut err = [0 as c_char; 256];
        let mut raw0 = null_arr;
        let mut raw1 = null_arr;
        let rc = unsafe {
            onnxrt_mlx_qwen4_moe_block(
                &mut raw0,
                &mut raw1,
                x,
                streams,
                inject_w,
                sh_gu_w,
                sh_gu_s,
                sh_dn_w,
                sh_dn_s,
                sh_gate_w,
                sh_gate_s,
                router_w,
                router_s,
                fc1_w,
                fc1_s_raw,
                fc2_w,
                fc2_s_raw,
                next_scale,
                next_weight,
                if and_norm { 1 } else { 0 },
                eps,
                prescale_mask,
                if pre_prescale {
                    sh_gu_cw.unwrap_or(null_arr)
                } else {
                    null_arr
                },
                null_arr,
                sh_dn_cw.unwrap_or(null_arr),
                fc1_cw.unwrap_or(null_arr),
                fc2_cw.unwrap_or(null_arr),
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(format!("Qwen4MoeBlock failed: {}", c_err_string(&err)));
        }
        ctx.mark_fast(if and_norm {
            "mlx_qwen4_moe_block_and_norm"
        } else {
            "mlx_qwen4_moe_block"
        });
        let a0 = ctx.keep(Array::from_raw(raw0));
        ctx.bind(&n.outputs[0], a0);
        if and_norm {
            let a1 = ctx.keep(Array::from_raw(raw1));
            ctx.bind(&n.outputs[1], a1);
        }
        return Ok(());
    }

    // Exact unfused MLX fallback for CPU streams, non-NAX GPUs, scale overflow,
    // runtime opt-outs, or broadcast stream shapes.
    let mut m: i32 = 1;
    for &d in &x_shape[..x_shape.len() - 1] {
        m *= d;
    }
    let x2 = ctx.reshape(x, &[m, 2048])?;
    let sh_gu_2d = crate::ops::quant::matmulnbits_qmm_std_int4(
        ctx,
        x2,
        sh_gu_w,
        sh_gu_s,
        &n.inputs[4],
        1024,
        64,
    )?;
    let mut parts = VectorArray::new();
    let rc = unsafe { mlx::mlx_split(parts.as_mut_ptr(), sh_gu_2d, 2, -1, ctx.stream()) };
    if rc != 0 || parts.size() != 2 {
        return Err("Qwen4MoeBlock fallback SplitSwiGLU split failed".to_string());
    }
    let sh_gate_part = ctx.keep(parts.get(0));
    let sh_up_part = ctx.keep(parts.get(1));
    let sh_sig = ctx.unary(mlx::mlx_sigmoid, sh_gate_part)?;
    let sh_silu = ctx.mul(sh_gate_part, sh_sig)?;
    let sh_mid = ctx.mul(sh_silu, sh_up_part)?;
    let sh_dn_2d = crate::ops::quant::matmulnbits_qmm_std_int4(
        ctx,
        sh_mid,
        sh_dn_w,
        sh_dn_s,
        &n.inputs[6],
        2048,
        16,
    )?;
    let sh_dn = ctx.reshape(sh_dn_2d, &x_shape)?;
    let sh_gate_2d = crate::ops::quant::matmulnbits_qmm_std_int4(
        ctx,
        x2,
        sh_gate_w,
        sh_gate_s,
        &n.inputs[8],
        1,
        64,
    )?;
    let mut gate_shape = x_shape.clone();
    *gate_shape.last_mut().unwrap() = 1;
    let sh_gate = ctx.reshape(sh_gate_2d, &gate_shape)?;
    let router_2d = crate::ops::quant::matmulnbits_qmm_std_int4(
        ctx,
        x2,
        router_w,
        router_s,
        &n.inputs[10],
        256,
        64,
    )?;

    let router_name = format!("{}#fallback_router", n.name);
    let qmoe_out_name = format!("{}#fallback_qmoe_out", n.name);
    let router_out_ref = OutRef {
        name: router_name.clone(),
        external: false,
        ctx_index: 0,
        otype: FP16,
    };
    ctx.bind(&router_out_ref, router_2d);
    let empty_tref = TensorRef {
        name: String::new(),
        source: Src::Absent,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    };
    let router_tref = TensorRef {
        name: router_name,
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    };
    let qmoe_out_ref = OutRef {
        name: qmoe_out_name.clone(),
        external: false,
        ctx_index: 0,
        otype: FP16,
    };
    let mut qmoe_ints = HashMap::new();
    qmoe_ints.insert("k".to_string(), 8);
    qmoe_ints.insert("expert_weight_bits".to_string(), 4);
    qmoe_ints.insert("block_size".to_string(), 32);
    qmoe_ints.insert("swiglu_fusion".to_string(), 1);
    let mut qmoe_floats = HashMap::new();
    qmoe_floats.insert("activation_alpha".to_string(), 1.0);
    qmoe_floats.insert("activation_beta".to_string(), 0.0);
    let mut qmoe_strings = HashMap::new();
    qmoe_strings.insert("activation_type".to_string(), "swiglu".to_string());
    let qmoe_node = NodeDesc {
        node_id: n.node_id,
        name: format!("{}#fallback_qmoe", n.name),
        op_type: "QMoE".to_string(),
        domain: "com.microsoft".to_string(),
        since_version: 1,
        compile_shape_safety: CompileShapeSafety::ShapeKeyedOnly {
            reason: "Qwen4MoeBlock fallback QMoE",
        },
        ints: qmoe_ints,
        floats: qmoe_floats,
        int_arrays: HashMap::new(),
        float_arrays: HashMap::new(),
        strings: qmoe_strings,
        string_arrays: HashMap::new(),
        tensors: HashMap::new(),
        inputs: vec![
            n.inputs[0].clone(),
            router_tref,
            n.inputs[11].clone(),
            n.inputs[12].clone(),
            empty_tref,
            n.inputs[13].clone(),
            n.inputs[14].clone(),
        ],
        outputs: vec![qmoe_out_ref],
        subgraphs: Vec::new(),
        qdq: None,
        lut4: None,
        packed_weight: None,
        gdn_updates_cols: None,
    };
    crate::ops::quant::qmoe_op(ctx, &qmoe_node)?;
    let qmoe_out = ctx.resolve(&TensorRef {
        name: qmoe_out_name,
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    })?;

    let g_sig = ctx.unary(mlx::mlx_sigmoid, sh_gate)?;
    let g_scaled = ctx.mul(sh_dn, g_sig)?;
    let block_out = ctx.add(qmoe_out, g_scaled)?;
    let out_streams = unfused_hc_inject(ctx, streams, block_out, inject_w)?;
    ctx.bind(&n.outputs[0], out_streams);
    if and_norm {
        let out_norm = unfused_hc_norm(ctx, out_streams, next_scale, next_weight, eps)?;
        ctx.bind(&n.outputs[1], out_norm);
    }
    Ok(())
}

fn handle_moe_block(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    handle_moe_block_impl(ctx, n, false)
}

fn handle_moe_block_and_norm(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    handle_moe_block_impl(ctx, n, true)
}

// ============================================================================
// Compile-Time Plan Fusion Pass
// ============================================================================

const FP16: ort::ONNXTensorElementDataType =
    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
const FP32: ort::ONNXTensorElementDataType =
    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
const BF16: ort::ONNXTensorElementDataType =
    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
const UINT8: ort::ONNXTensorElementDataType =
    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
const I64: ort::ONNXTensorElementDataType =
    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
const I32: ort::ONNXTensorElementDataType =
    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;

struct GraphIndex<'a> {
    nodes: &'a [NodeDesc],
    /// output_name -> (node_index, output_slot)
    producer: HashMap<&'a str, (usize, usize)>,
    /// tensor_name -> list of consumer node indices
    consumers: HashMap<&'a str, Vec<usize>>,
    /// Constant node output_name -> &ConstTensor
    const_nodes: HashMap<&'a str, &'a ConstTensor>,
}

impl<'a> GraphIndex<'a> {
    fn build(nodes: &'a [NodeDesc]) -> Self {
        let mut producer = HashMap::with_capacity(nodes.len() * 2);
        let mut consumers: HashMap<&'a str, Vec<usize>> = HashMap::with_capacity(nodes.len() * 2);
        let mut const_nodes = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            for (slot, o) in n.outputs.iter().enumerate() {
                if !o.name.is_empty() {
                    producer.insert(o.name.as_str(), (i, slot));
                }
            }
            if n.op_type == "Constant"
                && n.domain.is_empty()
                && let (Some(out), Some(ct)) = (n.outputs.first(), n.tensors.get("value"))
                && !out.name.is_empty()
            {
                const_nodes.insert(out.name.as_str(), ct);
            }
            n.visit_runtime_dependencies(&mut |inp| {
                if !inp.name.is_empty() {
                    consumers.entry(inp.name.as_str()).or_default().push(i);
                }
            });
            for sub in &n.subgraphs {
                fn collect_sub<'b>(
                    sub: &'b SubgraphDesc,
                    parent_idx: usize,
                    consumers: &mut HashMap<&'b str, Vec<usize>>,
                ) {
                    for out_name in &sub.output_names {
                        if !out_name.is_empty() {
                            consumers
                                .entry(out_name.as_str())
                                .or_default()
                                .push(parent_idx);
                        }
                    }
                    for sn in &sub.nodes {
                        sn.visit_runtime_dependencies(&mut |inp| {
                            if !inp.name.is_empty() {
                                consumers
                                    .entry(inp.name.as_str())
                                    .or_default()
                                    .push(parent_idx);
                            }
                        });
                        for nested in &sn.subgraphs {
                            collect_sub(nested, parent_idx, consumers);
                        }
                    }
                }
                collect_sub(sub, i, &mut consumers);
            }
        }
        Self {
            nodes,
            producer,
            consumers,
            const_nodes,
        }
    }

    fn producer_of(&self, r: &TensorRef) -> Option<(usize, usize)> {
        if r.source != Src::Intermediate || r.name.is_empty() {
            return None;
        }
        self.producer.get(r.name.as_str()).copied()
    }

    fn consumer_list(&self, name: &str) -> &[usize] {
        self.consumers.get(name).map(Vec::as_slice).unwrap_or(&[])
    }

    fn single_consumer(&self, out: &OutRef) -> Option<usize> {
        if out.external || out.name.is_empty() {
            return None;
        }
        let c = self.consumer_list(&out.name);
        if c.len() == 1 { Some(c[0]) } else { None }
    }

    fn available_at(&self, r: &TensorRef, target_idx: usize) -> bool {
        match r.source {
            Src::Absent | Src::Initializer | Src::CtxInput => true,
            Src::Intermediate => self.producer_of(r).is_some_and(|(p, _)| p < target_idx),
        }
    }

    fn const_i64s(&self, r: &TensorRef) -> Option<Vec<i64>> {
        if let Some(init) = &r.init
            && !init.data.is_null()
        {
            if init.dtype == I64 {
                let mut out = Vec::with_capacity(init.count);
                for i in 0..init.count {
                    // Use read_unaligned because external/raw initializer pointers need not be 8-byte aligned.
                    out.push(unsafe { (init.data as *const i64).add(i).read_unaligned() });
                }
                return Some(out);
            } else if init.dtype == I32 {
                let mut out = Vec::with_capacity(init.count);
                for i in 0..init.count {
                    out.push(unsafe { (init.data as *const i32).add(i).read_unaligned() } as i64);
                }
                return Some(out);
            }
        }
        if r.source == Src::Intermediate
            && let Some(ct) = self.const_nodes.get(r.name.as_str())
        {
            if ct.dtype == I64 && ct.data.len() >= ct.count * 8 {
                let mut out = Vec::with_capacity(ct.count);
                for chunk in ct.data[..ct.count * 8].as_chunks::<8>().0 {
                    out.push(i64::from_le_bytes(*chunk));
                }
                return Some(out);
            } else if ct.dtype == I32 && ct.data.len() >= ct.count * 4 {
                let mut out = Vec::with_capacity(ct.count);
                for chunk in ct.data[..ct.count * 4].as_chunks::<4>().0 {
                    out.push(i32::from_le_bytes(*chunk) as i64);
                }
                return Some(out);
            }
        }
        None
    }

    fn const_f32_scalar(&self, r: &TensorRef) -> Option<f32> {
        if let Some(init) = &r.init
            && !init.data.is_null()
            && init.count == 1
            && init.shape.len() <= 1
        {
            return match init.dtype {
                FP16 => Some(
                    f16::from_bits(unsafe { (init.data as *const u16).read_unaligned() }).to_f32(),
                ),
                BF16 => Some(
                    bf16::from_bits(unsafe { (init.data as *const u16).read_unaligned() }).to_f32(),
                ),
                FP32 => Some(unsafe { (init.data as *const f32).read_unaligned() }),
                _ => None,
            };
        }
        if r.source == Src::Intermediate
            && let Some(ct) = self.const_nodes.get(r.name.as_str())
            && ct.count == 1
            && ct.shape.len() <= 1
        {
            return match ct.dtype {
                FP16 if ct.data.len() >= 2 => {
                    let bits = u16::from_le_bytes([ct.data[0], ct.data[1]]);
                    Some(f16::from_bits(bits).to_f32())
                }
                BF16 if ct.data.len() >= 2 => {
                    let bits = u16::from_le_bytes([ct.data[0], ct.data[1]]);
                    Some(bf16::from_bits(bits).to_f32())
                }
                FP32 if ct.data.len() >= 4 => Some(f32::from_le_bytes([
                    ct.data[0], ct.data[1], ct.data[2], ct.data[3],
                ])),
                _ => None,
            };
        }
        None
    }

    fn const_shape_and_dtype<'b>(
        &'b self,
        r: &'b TensorRef,
    ) -> Option<(&'b [i64], ort::ONNXTensorElementDataType)> {
        if let Some(init) = &r.init {
            return Some((init.shape.as_slice(), init.dtype));
        }
        if r.source == Src::Intermediate
            && let Some(ct) = self.const_nodes.get(r.name.as_str())
        {
            return Some((ct.shape.as_slice(), ct.dtype));
        }
        None
    }

    fn is_fp16_shape(&self, r: &TensorRef, expected: &[i64]) -> bool {
        self.const_shape_and_dtype(r)
            .is_some_and(|(shape, dtype)| dtype == FP16 && shape == expected)
    }

    fn is_fp16_if_known(&self, r: &TensorRef) -> bool {
        if let Some((_, dtype)) = self.const_shape_and_dtype(r) {
            return dtype == FP16;
        }
        if let Some((pi, po)) = self.producer_of(r)
            && let Some(out) = self.nodes[pi].outputs.get(po)
        {
            return out.otype == FP16;
        }
        true
    }

    fn is_reshape_to(&self, idx: usize, target: &[i64]) -> bool {
        let n = &self.nodes[idx];
        n.domain.is_empty()
            && n.op_type == "Reshape"
            && n.inputs.len() >= 2
            && self.const_i64s(&n.inputs[1]).as_deref() == Some(target)
    }

    fn is_unsqueeze_axes(&self, idx: usize, target: &[i64]) -> bool {
        let n = &self.nodes[idx];
        if !n.domain.is_empty() || n.op_type != "Unsqueeze" {
            return false;
        }
        if n.inputs.len() >= 2
            && let Some(axes) = self.const_i64s(&n.inputs[1])
        {
            return axes == target;
        }
        n.int_arrays
            .get("axes")
            .is_some_and(|axes| axes.as_slice() == target)
    }
}

fn make_fused_node(
    name: String,
    op_type: &str,
    inputs: Vec<TensorRef>,
    outputs: Vec<OutRef>,
    ints: HashMap<String, i64>,
    floats: HashMap<String, f32>,
) -> NodeDesc {
    NodeDesc {
        node_id: 0,
        name,
        op_type: op_type.to_string(),
        domain: FUSED_DOMAIN.to_string(),
        since_version: 1,
        compile_shape_safety: fused_op_shape_safety(op_type),
        ints,
        floats,
        int_arrays: HashMap::new(),
        float_arrays: HashMap::new(),
        strings: HashMap::new(),
        string_arrays: HashMap::new(),
        tensors: HashMap::new(),
        inputs,
        outputs,
        subgraphs: Vec::new(),
        qdq: None,
        lut4: None,
        packed_weight: None,
        gdn_updates_cols: None,
    }
}

fn apply_rewrites(
    nodes: &mut Vec<NodeDesc>,
    removed: &HashSet<usize>,
    replacements: HashMap<usize, NodeDesc>,
) {
    if removed.is_empty() && replacements.is_empty() {
        return;
    }
    let old = std::mem::take(nodes);
    let mut repl = replacements;
    nodes.reserve(old.len());
    for (i, n) in old.into_iter().enumerate() {
        if let Some(mut fused) = repl.remove(&i) {
            fused.node_id = n.node_id;
            nodes.push(fused);
        } else if !removed.contains(&i) {
            nodes.push(n);
        }
    }
}

/// Pass 1: Fuse `Reshape([-1,4,2048]) -> SimplifiedLayerNormalization(scale[2048]) -> Reshape([-1,8192]) -> Mul(weight[8192])`.
fn fuse_hc_norm(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut removed = HashSet::new();
    let mut replacements = HashMap::new();
    let mut count = 0usize;

    for (norm_idx, norm) in nodes.iter().enumerate() {
        if !matches!(norm.domain.as_str(), "" | "com.microsoft")
            || norm.op_type != "SimplifiedLayerNormalization"
            || norm.inputs.len() < 2
            || norm.outputs.is_empty()
            || norm.ints.get("axis").copied().unwrap_or(-1) != -1
            || norm.ints.get("stash_type").copied().unwrap_or(1) != 1
        {
            continue;
        }
        let extra_norm_outputs_used = norm.outputs[1..]
            .iter()
            .any(|o| o.external || (!o.name.is_empty() && !g.consumer_list(&o.name).is_empty()));
        if extra_norm_outputs_used {
            continue;
        }
        if !g.is_fp16_shape(&norm.inputs[1], &[2048]) {
            continue;
        }
        let Some((r1_idx, 0)) = g.producer_of(&norm.inputs[0]) else {
            continue;
        };
        if !g.is_reshape_to(r1_idx, &[-1, 4, 2048])
            || nodes[r1_idx].outputs.len() != 1
            || nodes[r1_idx].outputs[0].otype != FP16
            || g.single_consumer(&nodes[r1_idx].outputs[0]) != Some(norm_idx)
            || !g.is_fp16_if_known(&nodes[r1_idx].inputs[0])
        {
            continue;
        }
        let Some(r2_idx) = g.single_consumer(&norm.outputs[0]) else {
            continue;
        };
        if !g.is_reshape_to(r2_idx, &[-1, 8192]) || nodes[r2_idx].outputs.len() != 1 {
            continue;
        }
        let Some(mul_idx) = g.single_consumer(&nodes[r2_idx].outputs[0]) else {
            continue;
        };
        let mul = &nodes[mul_idx];
        if !mul.domain.is_empty()
            || mul.op_type != "Mul"
            || mul.inputs.len() != 2
            || mul.outputs.len() != 1
        {
            continue;
        }
        if mul.outputs[0].otype != FP16 {
            continue;
        }
        let r2_name = &nodes[r2_idx].outputs[0].name;
        let weight_ref = if mul.inputs[0].name == *r2_name {
            &mul.inputs[1]
        } else if mul.inputs[1].name == *r2_name {
            &mul.inputs[0]
        } else {
            continue;
        };
        if !g.is_fp16_shape(weight_ref, &[8192]) {
            continue;
        }
        if [r1_idx, norm_idx, r2_idx, mul_idx]
            .iter()
            .any(|idx| removed.contains(idx) || replacements.contains_key(idx))
        {
            continue;
        }
        let streams = nodes[r1_idx].inputs[0].clone();
        let scale = norm.inputs[1].clone();
        let weight = weight_ref.clone();
        if !g.available_at(&streams, mul_idx)
            || !g.available_at(&scale, mul_idx)
            || !g.available_at(&weight, mul_idx)
        {
            continue;
        }
        let eps = norm.floats.get("epsilon").copied().unwrap_or(1e-5);
        let mut floats = HashMap::new();
        floats.insert("epsilon".to_string(), eps);

        removed.insert(r1_idx);
        removed.insert(norm_idx);
        removed.insert(r2_idx);
        replacements.insert(
            mul_idx,
            make_fused_node(
                format!("{}_fused_hc_norm", norm.name),
                OP_HC_NORM,
                vec![streams, scale, weight],
                vec![mul.outputs[0].clone()],
                HashMap::new(),
                floats,
            ),
        );
        count += 1;
    }

    apply_rewrites(nodes, &removed, replacements);
    count
}

/// Pass 2: Fuse `Split(raw260, [256,4]) + Div(4)->Sigmoid->Mul (down_silu) + Div(4)->Sigmoid->Mul(2) (inject_w)`.
fn fuse_hc_down_act(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut removed = HashSet::new();
    let mut replacements = HashMap::new();
    let mut count = 0usize;

    for (split_idx, sp) in nodes.iter().enumerate() {
        if !sp.domain.is_empty()
            || sp.op_type != "Split"
            || sp.outputs.len() != 2
            || sp.outputs[0].external
            || sp.outputs[1].external
        {
            continue;
        }
        if sp.ints.get("axis").copied().unwrap_or(0) != -1 {
            continue;
        }
        let split_sizes = if sp.inputs.len() >= 2 {
            g.const_i64s(&sp.inputs[1])
        } else {
            sp.int_arrays.get("split").cloned()
        };
        if split_sizes.as_deref() != Some(&[256, 4]) || !g.is_fp16_if_known(&sp.inputs[0]) {
            continue;
        }

        // Branch 0: Div(x, 4.0) -> Sigmoid -> Mul(div, sig)
        let Some(d0_idx) = g.single_consumer(&sp.outputs[0]) else {
            continue;
        };
        let d0 = &nodes[d0_idx];
        if !d0.domain.is_empty()
            || d0.op_type != "Div"
            || d0.inputs.len() != 2
            || d0.outputs.len() != 1
            || d0.inputs[0].name != sp.outputs[0].name
            || g.const_f32_scalar(&d0.inputs[1]) != Some(4.0)
            || d0.outputs[0].external
        {
            continue;
        }
        let d0_consumers = g.consumer_list(&d0.outputs[0].name);
        if d0_consumers.len() != 2 || d0_consumers[0] == d0_consumers[1] {
            continue;
        }
        let (s0_idx, m0_idx) = if nodes[d0_consumers[0]].op_type == "Sigmoid"
            && nodes[d0_consumers[1]].op_type == "Mul"
        {
            (d0_consumers[0], d0_consumers[1])
        } else if nodes[d0_consumers[1]].op_type == "Sigmoid"
            && nodes[d0_consumers[0]].op_type == "Mul"
        {
            (d0_consumers[1], d0_consumers[0])
        } else {
            continue;
        };
        let s0 = &nodes[s0_idx];
        let m0 = &nodes[m0_idx];
        if !s0.domain.is_empty()
            || !m0.domain.is_empty()
            || s0.outputs.len() != 1
            || m0.outputs.len() != 1
            || g.single_consumer(&s0.outputs[0]) != Some(m0_idx)
            || m0.outputs[0].otype != FP16
        {
            continue;
        }
        let m0_ok = (m0.inputs[0].name == d0.outputs[0].name
            && m0.inputs[1].name == s0.outputs[0].name)
            || (m0.inputs[1].name == d0.outputs[0].name && m0.inputs[0].name == s0.outputs[0].name);
        if !m0_ok {
            continue;
        }

        // Branch 1: Div(x, 4.0) -> Sigmoid -> Mul(sig, 2.0)
        let Some(d1_idx) = g.single_consumer(&sp.outputs[1]) else {
            continue;
        };
        let d1 = &nodes[d1_idx];
        if !d1.domain.is_empty()
            || d1.op_type != "Div"
            || d1.inputs.len() != 2
            || d1.outputs.len() != 1
            || d1.inputs[0].name != sp.outputs[1].name
            || g.const_f32_scalar(&d1.inputs[1]) != Some(4.0)
        {
            continue;
        }
        let Some(s1_idx) = g.single_consumer(&d1.outputs[0]) else {
            continue;
        };
        let s1 = &nodes[s1_idx];
        if !s1.domain.is_empty() || s1.op_type != "Sigmoid" || s1.outputs.len() != 1 {
            continue;
        }
        let Some(m1_idx) = g.single_consumer(&s1.outputs[0]) else {
            continue;
        };
        let m1 = &nodes[m1_idx];
        if !m1.domain.is_empty()
            || m1.op_type != "Mul"
            || m1.inputs.len() != 2
            || m1.outputs.len() != 1
            || m1.outputs[0].otype != FP16
        {
            continue;
        }
        let m1_scale = if m1.inputs[0].name == s1.outputs[0].name {
            g.const_f32_scalar(&m1.inputs[1])
        } else if m1.inputs[1].name == s1.outputs[0].name {
            g.const_f32_scalar(&m1.inputs[0])
        } else {
            None
        };
        if m1_scale != Some(2.0) {
            continue;
        }

        let group = [split_idx, d0_idx, s0_idx, m0_idx, d1_idx, s1_idx, m1_idx];
        if group
            .iter()
            .any(|idx| removed.contains(idx) || replacements.contains_key(idx))
        {
            continue;
        }
        for &idx in &group[1..] {
            removed.insert(idx);
        }
        replacements.insert(
            split_idx,
            make_fused_node(
                format!("{}_fused_hc_down_act", sp.name),
                OP_HC_DOWN_ACT,
                vec![sp.inputs[0].clone()],
                vec![m0.outputs[0].clone(), m1.outputs[0].clone()],
                HashMap::new(),
                HashMap::new(),
            ),
        );
        count += 1;
    }

    apply_rewrites(nodes, &removed, replacements);
    count
}

/// Pass 3: Fuse `Sigmoid(up_raw) + Reshape([-1,4,2048]) + Reshape(hc_norm,[-1,4,2048]) + Mul + ReduceMean(axis=-2, keepdims=0)`.
fn fuse_hc_pre_mix_mean(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut removed = HashSet::new();
    let mut replacements = HashMap::new();
    let mut count = 0usize;

    for (mean_idx, mean) in nodes.iter().enumerate() {
        if !mean.domain.is_empty()
            || mean.op_type != "ReduceMean"
            || mean.outputs.len() != 1
            || mean.outputs[0].otype != FP16
            || mean.ints.get("keepdims").copied().unwrap_or(1) != 0
        {
            continue;
        }
        let axes = if mean.inputs.len() >= 2 {
            g.const_i64s(&mean.inputs[1])
        } else {
            mean.int_arrays.get("axes").cloned()
        };
        if axes.as_deref() != Some(&[-2]) {
            continue;
        }
        let Some((mul_idx, 0)) = g.producer_of(&mean.inputs[0]) else {
            continue;
        };
        let mul = &nodes[mul_idx];
        if !mul.domain.is_empty()
            || mul.op_type != "Mul"
            || mul.inputs.len() != 2
            || mul.outputs.len() != 1
            || g.single_consumer(&mul.outputs[0]) != Some(mean_idx)
        {
            continue;
        }
        let Some((ra_idx, 0)) = g.producer_of(&mul.inputs[0]) else {
            continue;
        };
        let Some((rb_idx, 0)) = g.producer_of(&mul.inputs[1]) else {
            continue;
        };
        if !g.is_reshape_to(ra_idx, &[-1, 4, 2048])
            || !g.is_reshape_to(rb_idx, &[-1, 4, 2048])
            || nodes[ra_idx].outputs.len() != 1
            || nodes[rb_idx].outputs.len() != 1
            || g.single_consumer(&nodes[ra_idx].outputs[0]) != Some(mul_idx)
            || g.single_consumer(&nodes[rb_idx].outputs[0]) != Some(mul_idx)
        {
            continue;
        }
        // Identify which reshape comes from Sigmoid(up_raw) and which comes from hc_norm
        let check_sig = |r_idx: usize| -> Option<usize> {
            let (p_idx, 0) = g.producer_of(&nodes[r_idx].inputs[0])? else {
                return None;
            };
            let p = &nodes[p_idx];
            if p.domain.is_empty()
                && p.op_type == "Sigmoid"
                && p.outputs.len() == 1
                && g.single_consumer(&p.outputs[0]) == Some(r_idx)
            {
                Some(p_idx)
            } else {
                None
            }
        };
        let (r_hn_idx, r_sig_idx, sig_idx) = if let Some(s) = check_sig(rb_idx) {
            (ra_idx, rb_idx, s)
        } else if let Some(s) = check_sig(ra_idx) {
            (rb_idx, ra_idx, s)
        } else {
            continue;
        };

        let group = [sig_idx, r_hn_idx, r_sig_idx, mul_idx, mean_idx];
        if group
            .iter()
            .any(|idx| removed.contains(idx) || replacements.contains_key(idx))
        {
            continue;
        }
        let hc_norm = nodes[r_hn_idx].inputs[0].clone();
        let up_raw = nodes[sig_idx].inputs[0].clone();
        if !g.is_fp16_if_known(&hc_norm)
            || !g.is_fp16_if_known(&up_raw)
            || !g.available_at(&hc_norm, mean_idx)
            || !g.available_at(&up_raw, mean_idx)
        {
            continue;
        }
        for &idx in &group[..4] {
            removed.insert(idx);
        }
        replacements.insert(
            mean_idx,
            make_fused_node(
                format!("{}_fused_hc_pre_mix", mean.name),
                OP_HC_PRE_MIX_MEAN,
                vec![hc_norm, up_raw],
                vec![mean.outputs[0].clone()],
                HashMap::new(),
                HashMap::new(),
            ),
        );
        count += 1;
    }

    apply_rewrites(nodes, &removed, replacements);
    count
}

/// Pass 4: Fuse `Unsqueeze(block_out,-2) * Unsqueeze(inject_w,-1) -> Reshape([-1,8192]) -> Add(streams)`.
fn fuse_hc_inject(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut removed = HashSet::new();
    let mut replacements = HashMap::new();
    let mut count = 0usize;

    for (add_idx, add) in nodes.iter().enumerate() {
        if !add.domain.is_empty()
            || add.op_type != "Add"
            || add.inputs.len() != 2
            || add.outputs.len() != 1
            || add.outputs[0].otype != FP16
        {
            continue;
        }
        let find_reshape = |inp: &TensorRef| -> Option<usize> {
            let (r_idx, 0) = g.producer_of(inp)? else {
                return None;
            };
            if g.is_reshape_to(r_idx, &[-1, 8192])
                && nodes[r_idx].outputs.len() == 1
                && g.single_consumer(&nodes[r_idx].outputs[0]) == Some(add_idx)
            {
                Some(r_idx)
            } else {
                None
            }
        };
        let (streams_ref, r_idx) = if let Some(r) = find_reshape(&add.inputs[1]) {
            (&add.inputs[0], r)
        } else if let Some(r) = find_reshape(&add.inputs[0]) {
            (&add.inputs[1], r)
        } else {
            continue;
        };
        let Some((mul_idx, 0)) = g.producer_of(&nodes[r_idx].inputs[0]) else {
            continue;
        };
        let mul = &nodes[mul_idx];
        if !mul.domain.is_empty()
            || mul.op_type != "Mul"
            || mul.inputs.len() != 2
            || mul.outputs.len() != 1
            || g.single_consumer(&mul.outputs[0]) != Some(r_idx)
        {
            continue;
        }
        let Some((ua_idx, 0)) = g.producer_of(&mul.inputs[0]) else {
            continue;
        };
        let Some((ub_idx, 0)) = g.producer_of(&mul.inputs[1]) else {
            continue;
        };
        if nodes[ua_idx].outputs.len() != 1
            || nodes[ub_idx].outputs.len() != 1
            || g.single_consumer(&nodes[ua_idx].outputs[0]) != Some(mul_idx)
            || g.single_consumer(&nodes[ub_idx].outputs[0]) != Some(mul_idx)
        {
            continue;
        }
        let (u_bo_idx, u_iw_idx) =
            if g.is_unsqueeze_axes(ua_idx, &[-2]) && g.is_unsqueeze_axes(ub_idx, &[-1]) {
                (ua_idx, ub_idx)
            } else if g.is_unsqueeze_axes(ub_idx, &[-2]) && g.is_unsqueeze_axes(ua_idx, &[-1]) {
                (ub_idx, ua_idx)
            } else {
                continue;
            };

        let group = [u_bo_idx, u_iw_idx, mul_idx, r_idx, add_idx];
        if group
            .iter()
            .any(|idx| removed.contains(idx) || replacements.contains_key(idx))
        {
            continue;
        }
        let streams = streams_ref.clone();
        let block_out = nodes[u_bo_idx].inputs[0].clone();
        let inject_w = nodes[u_iw_idx].inputs[0].clone();
        if !g.is_fp16_if_known(&streams)
            || !g.is_fp16_if_known(&block_out)
            || !g.is_fp16_if_known(&inject_w)
            || !g.available_at(&streams, add_idx)
            || !g.available_at(&block_out, add_idx)
            || !g.available_at(&inject_w, add_idx)
        {
            continue;
        }
        for &idx in &group[..4] {
            removed.insert(idx);
        }
        replacements.insert(
            add_idx,
            make_fused_node(
                format!("{}_fused_hc_inject", add.name),
                OP_HC_INJECT,
                vec![streams, block_out, inject_w],
                vec![add.outputs[0].clone()],
                HashMap::new(),
                HashMap::new(),
            ),
        );
        count += 1;
    }

    apply_rewrites(nodes, &removed, replacements);
    count
}

/// Pass 5: Super-fuse `Qwen4HcInject -> Qwen4HcNorm` into `Qwen4HcInjectAndNorm` (saves 79 [T,8192] DRAM reads!).
fn fuse_hc_inject_and_norm(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut removed = HashSet::new();
    let mut replacements = HashMap::new();
    let mut count = 0usize;

    for (inj_idx, inj) in nodes.iter().enumerate() {
        if inj.domain != FUSED_DOMAIN || inj.op_type != OP_HC_INJECT {
            continue;
        }
        let out_name = &inj.outputs[0].name;
        let consumers = g.consumer_list(out_name);
        let norm_idx = consumers.iter().copied().find(|&c_idx| {
            let c = &nodes[c_idx];
            c.domain == FUSED_DOMAIN
                && c.op_type == OP_HC_NORM
                && c.inputs.len() == 3
                && c.inputs[0].name == *out_name
                && g.available_at(&c.inputs[1], inj_idx)
                && g.available_at(&c.inputs[2], inj_idx)
        });
        let Some(norm_idx) = norm_idx else {
            continue;
        };
        if removed.contains(&inj_idx)
            || removed.contains(&norm_idx)
            || replacements.contains_key(&inj_idx)
            || replacements.contains_key(&norm_idx)
        {
            continue;
        }
        let norm = &nodes[norm_idx];
        let mut floats = HashMap::new();
        if let Some(&eps) = norm.floats.get("epsilon") {
            floats.insert("epsilon".to_string(), eps);
        }
        removed.insert(norm_idx);
        replacements.insert(
            inj_idx,
            make_fused_node(
                format!("{}_and_norm", inj.name),
                OP_HC_INJECT_AND_NORM,
                vec![
                    inj.inputs[0].clone(),
                    inj.inputs[1].clone(),
                    inj.inputs[2].clone(),
                    norm.inputs[1].clone(),
                    norm.inputs[2].clone(),
                ],
                vec![inj.outputs[0].clone(), norm.outputs[0].clone()],
                HashMap::new(),
                floats,
            ),
        );
        count += 1;
    }

    apply_rewrites(nodes, &removed, replacements);
    count
}

/// Pass 6: Fuse `Split(x[T,2H], axis=-1, [H,H]) -> Sigmoid(gate) -> Mul(gate,sig) -> Mul(silu,up)`.
fn fuse_split_swiglu(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut removed = HashSet::new();
    let mut replacements = HashMap::new();
    let mut count = 0usize;

    for (split_idx, sp) in nodes.iter().enumerate() {
        if !sp.domain.is_empty()
            || sp.op_type != "Split"
            || sp.outputs.len() != 2
            || sp.outputs[0].external
            || sp.outputs[1].external
            || sp.outputs[0].otype != FP16
            || sp.outputs[1].otype != FP16
        {
            continue;
        }
        if sp.ints.get("axis").copied().unwrap_or(0) != -1 {
            continue;
        }
        // Check equal half split with H divisible by 4 (or num_outputs=2 without explicit split)
        let equal_half_ok = if sp.inputs.len() >= 2 {
            g.const_i64s(&sp.inputs[1])
                .is_some_and(|v| v.len() == 2 && v[0] == v[1] && v[0] >= 4 && v[0] % 4 == 0)
        } else if let Some(v) = sp.int_arrays.get("split") {
            v.len() == 2 && v[0] == v[1] && v[0] >= 4 && v[0] % 4 == 0
        } else {
            sp.ints.get("num_outputs").copied().unwrap_or(2) == 2
        };
        if !equal_half_ok || !g.is_fp16_if_known(&sp.inputs[0]) {
            continue;
        }

        // gate = outputs[0] (2 consumers: Sigmoid + Mul1), up = outputs[1] (1 consumer: Mul2)
        let gate_consumers = g.consumer_list(&sp.outputs[0].name);
        if gate_consumers.len() != 2 || gate_consumers[0] == gate_consumers[1] {
            continue;
        }
        let (sig_idx, mul1_idx) = if nodes[gate_consumers[0]].op_type == "Sigmoid"
            && nodes[gate_consumers[1]].op_type == "Mul"
        {
            (gate_consumers[0], gate_consumers[1])
        } else if nodes[gate_consumers[1]].op_type == "Sigmoid"
            && nodes[gate_consumers[0]].op_type == "Mul"
        {
            (gate_consumers[1], gate_consumers[0])
        } else {
            continue;
        };
        let sig = &nodes[sig_idx];
        let mul1 = &nodes[mul1_idx];
        if !sig.domain.is_empty()
            || !mul1.domain.is_empty()
            || sig.outputs.len() != 1
            || mul1.outputs.len() != 1
            || g.single_consumer(&sig.outputs[0]) != Some(mul1_idx)
        {
            continue;
        }
        let mul1_ok = (mul1.inputs[0].name == sp.outputs[0].name
            && mul1.inputs[1].name == sig.outputs[0].name)
            || (mul1.inputs[1].name == sp.outputs[0].name
                && mul1.inputs[0].name == sig.outputs[0].name);
        if !mul1_ok {
            continue;
        }
        let Some(mul2_idx) = g.single_consumer(&mul1.outputs[0]) else {
            continue;
        };
        if g.single_consumer(&sp.outputs[1]) != Some(mul2_idx) {
            continue;
        }
        let mul2 = &nodes[mul2_idx];
        if !mul2.domain.is_empty()
            || mul2.op_type != "Mul"
            || mul2.inputs.len() != 2
            || mul2.outputs.len() != 1
            || mul2.outputs[0].otype != FP16
        {
            continue;
        }
        let mul2_ok = (mul2.inputs[0].name == mul1.outputs[0].name
            && mul2.inputs[1].name == sp.outputs[1].name)
            || (mul2.inputs[1].name == mul1.outputs[0].name
                && mul2.inputs[0].name == sp.outputs[1].name);
        if !mul2_ok {
            continue;
        }

        let group = [split_idx, sig_idx, mul1_idx, mul2_idx];
        if group
            .iter()
            .any(|idx| removed.contains(idx) || replacements.contains_key(idx))
        {
            continue;
        }
        for &idx in &group[..3] {
            removed.insert(idx);
        }
        replacements.insert(
            mul2_idx,
            make_fused_node(
                format!("{}_fused_swiglu", sp.name),
                OP_SPLIT_SWIGLU,
                vec![sp.inputs[0].clone()],
                vec![mul2.outputs[0].clone()],
                HashMap::new(),
                HashMap::new(),
            ),
        );
        count += 1;
    }

    apply_rewrites(nodes, &removed, replacements);
    count
}

/// Pass 7: Fuse DFlash2 dynamic convolution (`prepare` FP16 & `finish` FP32).
fn fuse_dflash2_dynconv(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut replacements = HashMap::new();
    let mut count = 0usize;

    // Helper: optionally unwrap a Cast(to=FLOAT32) when out_fp32 is true.
    let unwrap_cast = |r: &TensorRef, expect_fp32: bool| -> Option<TensorRef> {
        if !expect_fp32 {
            return Some(r.clone());
        }
        let (c_idx, 0) = g.producer_of(r)? else {
            return None;
        };
        let c = &nodes[c_idx];
        if c.domain.is_empty()
            && c.op_type == "Cast"
            && c.ints.get("to").copied() == Some(FP32 as i64)
        {
            Some(c.inputs[0].clone())
        } else {
            None
        }
    };

    // Helper: trace `delta_k` = Reshape([-1,128,1]) <- Split(axis=1, 4)[k] <- Reshape([-1,4,128]) <- kp.
    let match_delta = |r: &TensorRef| -> Option<(TensorRef, usize)> {
        let (dr_idx, 0) = g.producer_of(r)? else {
            return None;
        };
        if !g.is_reshape_to(dr_idx, &[-1, 128, 1]) {
            return None;
        }
        let (sp_idx, slot) = g.producer_of(&nodes[dr_idx].inputs[0])?;
        let sp = &nodes[sp_idx];
        if !sp.domain.is_empty()
            || sp.op_type != "Split"
            || sp.outputs.len() != 4
            || sp.ints.get("axis").copied().unwrap_or(0) != 1
        {
            return None;
        }
        let equal_four = if sp.inputs.len() >= 2 && !sp.inputs[1].name.is_empty() {
            g.const_i64s(&sp.inputs[1]).as_deref() == Some(&[1, 1, 1, 1])
        } else if let Some(v) = sp.int_arrays.get("split") {
            v.as_slice() == [1, 1, 1, 1]
        } else {
            sp.ints.get("num_outputs").copied().unwrap_or(4) == 4
        };
        if !equal_four {
            return None;
        }
        let (kr_idx, 0) = g.producer_of(&sp.inputs[0])? else {
            return None;
        };
        if !g.is_reshape_to(kr_idx, &[-1, 4, 128]) {
            return None;
        }
        Some((nodes[kr_idx].inputs[0].clone(), slot))
    };

    // Helper: match `Reshape([-1, 2048]) <- Add(base[1,128,16] FP16, delta_k)` -> (base_ref, kp_ref, slot).
    let match_coeff = |r: &TensorRef| -> Option<(TensorRef, TensorRef, usize)> {
        let (cr_idx, 0) = g.producer_of(r)? else {
            return None;
        };
        if !g.is_reshape_to(cr_idx, &[-1, 2048]) {
            return None;
        }
        let (a_idx, 0) = g.producer_of(&nodes[cr_idx].inputs[0])? else {
            return None;
        };
        let a = &nodes[a_idx];
        if !a.domain.is_empty() || a.op_type != "Add" || a.inputs.len() != 2 {
            return None;
        }
        if g.is_fp16_shape(&a.inputs[0], &[1, 128, 16]) {
            let (kp, slot) = match_delta(&a.inputs[1])?;
            return Some((a.inputs[0].clone(), kp, slot));
        }
        if g.is_fp16_shape(&a.inputs[1], &[1, 128, 16]) {
            let (kp, slot) = match_delta(&a.inputs[0])?;
            return Some((a.inputs[1].clone(), kp, slot));
        }
        None
    };

    // Helper: match `shift1(x)` = Concat(axis=0, [Slice(x,[0],[1],[0]), Slice(x,[0],[-1],[0])]).
    let match_shift1 = |r: &TensorRef, expected_x: &str| -> bool {
        let Some((cat_idx, 0)) = g.producer_of(r) else {
            return false;
        };
        let cat = &nodes[cat_idx];
        if !cat.domain.is_empty()
            || cat.op_type != "Concat"
            || cat.inputs.len() != 2
            || cat.ints.get("axis").copied() != Some(0)
        {
            return false;
        }
        let Some((s0_idx, 0)) = g.producer_of(&cat.inputs[0]) else {
            return false;
        };
        let Some((s1_idx, 0)) = g.producer_of(&cat.inputs[1]) else {
            return false;
        };
        let s0 = &nodes[s0_idx];
        let s1 = &nodes[s1_idx];
        if !s0.domain.is_empty()
            || s0.op_type != "Slice"
            || s0.inputs.len() < 4
            || !s1.domain.is_empty()
            || s1.op_type != "Slice"
            || s1.inputs.len() < 4
        {
            return false;
        }
        let step_ok = |s: &NodeDesc| -> bool {
            s.inputs.len() < 5
                || s.inputs[4].name.is_empty()
                || g.const_i64s(&s.inputs[4]).as_deref() == Some(&[1])
        };
        s0.inputs[0].name == expected_x
            && s1.inputs[0].name == expected_x
            && g.const_i64s(&s0.inputs[1]).as_deref() == Some(&[0])
            && g.const_i64s(&s0.inputs[2]).as_deref() == Some(&[1])
            && g.const_i64s(&s0.inputs[3]).as_deref() == Some(&[0])
            && step_ok(s0)
            && g.const_i64s(&s1.inputs[1]).as_deref() == Some(&[0])
            && g.const_i64s(&s1.inputs[2]).as_deref() == Some(&[-1])
            && g.const_i64s(&s1.inputs[3]).as_deref() == Some(&[0])
            && step_ok(s1)
    };

    for (add_idx, add) in nodes.iter().enumerate() {
        if !add.domain.is_empty()
            || add.op_type != "Add"
            || add.inputs.len() != 2
            || add.outputs.is_empty()
        {
            continue;
        }
        let otype = add.outputs[0].otype;
        if otype != FP16 && otype != FP32 {
            continue;
        }
        let out_fp32 = otype == FP32;

        let Some((ta_idx, 0)) = g.producer_of(&add.inputs[0]) else {
            continue;
        };
        let Some((tb_idx, 0)) = g.producer_of(&add.inputs[1]) else {
            continue;
        };
        if nodes[ta_idx].op_type != "Mul" || nodes[tb_idx].op_type != "Mul" {
            continue;
        }

        // Try both orientations: (term0=ta, term1=tb) or (term0=tb, term1=ta).
        let try_orientation =
            |t0_idx: usize,
             t1_idx: usize|
             -> Option<(TensorRef, TensorRef, TensorRef, TensorRef, TensorRef, usize)> {
                let t0 = &nodes[t0_idx];
                let t1 = &nodes[t1_idx];
                if !t0.domain.is_empty()
                    || !t1.domain.is_empty()
                    || t0.inputs.len() != 2
                    || t1.inputs.len() != 2
                {
                    return None;
                }
                // term0 = Mul(opt_cast(x [T,2048] FP16), opt_cast(Reshape([-1,2048], Add(base0, delta0))))
                let t0_a = unwrap_cast(&t0.inputs[0], out_fp32)?;
                let t0_b = unwrap_cast(&t0.inputs[1], out_fp32)?;
                let (x_ref, base0, kp0, slot0) = if let Some((b0, kp, s0)) = match_coeff(&t0_b) {
                    (t0_a, b0, kp, s0)
                } else if let Some((b0, kp, s0)) = match_coeff(&t0_a) {
                    (t0_b, b0, kp, s0)
                } else {
                    return None;
                };

                // term1 = Mul(inner_mul, opt_cast(Reshape(mask_fp16, [-1,1])))
                let extract_mask = |r: &TensorRef| -> Option<TensorRef> {
                    let u = unwrap_cast(r, out_fp32)?;
                    let (mr_idx, 0) = g.producer_of(&u)? else {
                        return None;
                    };
                    if nodes[mr_idx].outputs.first().map(|o| o.otype) == Some(FP16)
                        && g.is_reshape_to(mr_idx, &[-1, 1])
                    {
                        Some(u)
                    } else {
                        None
                    }
                };
                let (inner_ref, mask_ref) = if let Some(m) = extract_mask(&t1.inputs[1]) {
                    (&t1.inputs[0], m)
                } else {
                    let m = extract_mask(&t1.inputs[0])?;
                    (&t1.inputs[1], m)
                };
                let (in_idx, 0) = g.producer_of(inner_ref)? else {
                    return None;
                };
                let inner = &nodes[in_idx];
                if !inner.domain.is_empty() || inner.op_type != "Mul" || inner.inputs.len() != 2 {
                    return None;
                }
                let in_a = unwrap_cast(&inner.inputs[0], out_fp32)?;
                let in_b = unwrap_cast(&inner.inputs[1], out_fp32)?;
                let (shift_ref, base1, kp1, slot1) = if let Some((b1, kp, s1)) = match_coeff(&in_b)
                {
                    (in_a, b1, kp, s1)
                } else if let Some((b1, kp, s1)) = match_coeff(&in_a) {
                    (in_b, b1, kp, s1)
                } else {
                    return None;
                };
                if !match_shift1(&shift_ref, &x_ref.name) {
                    return None;
                }
                if kp0.name != kp1.name {
                    return None;
                }
                let delta_pair = match (slot0, slot1) {
                    (0, 1) => 0usize,
                    (2, 3) => 1usize,
                    _ => return None,
                };
                Some((x_ref, kp0, base0, base1, mask_ref, delta_pair))
            };

        let matched = try_orientation(ta_idx, tb_idx).or_else(|| try_orientation(tb_idx, ta_idx));
        let Some((x_ref, kp_ref, base0, base1, mask_ref, delta_pair)) = matched else {
            continue;
        };
        if !g.is_fp16_if_known(&x_ref)
            || !g.is_fp16_if_known(&kp_ref)
            || !g.available_at(&x_ref, add_idx)
            || !g.available_at(&kp_ref, add_idx)
            || !g.available_at(&base0, add_idx)
            || !g.available_at(&base1, add_idx)
            || !g.available_at(&mask_ref, add_idx)
        {
            continue;
        }
        let mut ints = HashMap::new();
        ints.insert("delta_pair".to_string(), delta_pair as i64);
        ints.insert("out_fp32".to_string(), i64::from(out_fp32));
        replacements.insert(
            add_idx,
            make_fused_node(
                format!("{}_fused_dynconv", add.name),
                OP_DFLASH2_DYNCONV,
                vec![x_ref, kp_ref, base0, base1, mask_ref],
                vec![add.outputs[0].clone()],
                ints,
                HashMap::new(),
            ),
        );
        count += 1;
    }

    apply_rewrites(nodes, &HashSet::new(), replacements);
    count
}

/// Collect every tensor name referenced by raw `NodeDesc::inputs` (recursing into subgraphs).
/// `visit_runtime_dependencies` intentionally skips `inputs[1]` on packed `GroupedMatMul` nodes
/// (runtime uses the `DequantizePacked` payload), while `regional::Schedule::build_with_policy`
/// still walks `inputs[1]` to keep its `Reshape` producer out of compiled regions.
fn collect_raw_inputs<'a>(nodes: &'a [NodeDesc], out: &mut HashSet<&'a str>) {
    for n in nodes {
        for inp in &n.inputs {
            if !inp.name.is_empty() {
                out.insert(inp.name.as_str());
            }
        }
        for sub in &n.subgraphs {
            for out_name in &sub.output_names {
                if !out_name.is_empty() {
                    out.insert(out_name.as_str());
                }
            }
            collect_raw_inputs(&sub.nodes, out);
        }
    }
}

/// Pass 8: Dead-code elimination for pure side-effect-free nodes left unused after fusion.
fn dce_pure_nodes(nodes: &mut Vec<NodeDesc>) -> usize {
    let mut total_removed = 0usize;
    loop {
        let g = GraphIndex::build(nodes);
        let mut raw_consumed = HashSet::new();
        collect_raw_inputs(nodes, &mut raw_consumed);
        let mut dead = HashSet::new();
        for (i, n) in nodes.iter().enumerate() {
            let is_pure = n.domain.is_empty()
                && matches!(
                    n.op_type.as_str(),
                    "Constant"
                        | "Reshape"
                        | "Split"
                        | "Slice"
                        | "Concat"
                        | "Cast"
                        | "Add"
                        | "Mul"
                        | "Div"
                        | "Sigmoid"
                        | "Unsqueeze"
                        | "Squeeze"
                )
                && n.subgraphs.is_empty();
            if !is_pure {
                continue;
            }
            let any_live = n.outputs.iter().any(|o| {
                o.external
                    || (!o.name.is_empty()
                        && (!g.consumer_list(&o.name).is_empty()
                            || raw_consumed.contains(o.name.as_str())))
            });
            if !any_live {
                dead.insert(i);
            }
        }
        if dead.is_empty() {
            break;
        }
        total_removed += dead.len();
        apply_rewrites(nodes, &dead, HashMap::new());
    }
    total_removed
}

/// Fuse Sigmoid(gate_raw) -> GatedAdd(x, y, gate_sig) -> Qwen4HcInject[AndNorm]
/// into Qwen4GatedAddHcInject[AndNorm] (40 layers in Qwen4 MoE blocks).
fn fuse_gated_add_hc_inject(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut remove = HashSet::new();
    let mut replace: HashMap<usize, NodeDesc> = HashMap::new();
    let mut count = 0;

    for (i, n) in nodes.iter().enumerate() {
        if n.domain != FUSED_DOMAIN
            || (n.op_type != OP_HC_INJECT && n.op_type != OP_HC_INJECT_AND_NORM)
        {
            continue;
        }
        // inputs[1] is block_out. Match GatedAdd(x, y, gate_sig) with single consumer.
        let Some((ga_i, 0)) = g.producer_of(&n.inputs[1]) else {
            continue;
        };
        let ga = &nodes[ga_i];
        if ga.domain != "com.microsoft"
            || ga.op_type != "GatedAdd"
            || ga.inputs.len() != 3
            || ga.outputs.len() != 1
        {
            continue;
        }
        if g.single_consumer(&ga.outputs[0]) != Some(i) || ga.outputs[0].otype != FP16 {
            continue;
        }
        // Match Sigmoid(gate_raw) -> gate_sig with single consumer (GatedAdd).
        let Some((sig_i, 0)) = g.producer_of(&ga.inputs[2]) else {
            continue;
        };
        let sig = &nodes[sig_i];
        if !sig.domain.is_empty()
            || sig.op_type != "Sigmoid"
            || sig.inputs.len() != 1
            || sig.outputs.len() != 1
        {
            continue;
        }
        if g.single_consumer(&sig.outputs[0]) != Some(ga_i) || sig.outputs[0].otype != FP16 {
            continue;
        }
        if !g.is_fp16_if_known(&ga.inputs[0])
            || !g.is_fp16_if_known(&ga.inputs[1])
            || !g.is_fp16_if_known(&sig.inputs[0])
            || !g.available_at(&ga.inputs[0], i)
            || !g.available_at(&ga.inputs[1], i)
            || !g.available_at(&sig.inputs[0], i)
        {
            continue;
        }
        if remove.contains(&ga_i) || remove.contains(&sig_i) {
            continue;
        }

        let mut fused = n.clone();
        fused.op_type = if n.op_type == OP_HC_INJECT {
            OP_GATED_ADD_HC_INJECT.to_string()
        } else {
            OP_GATED_ADD_HC_INJECT_AND_NORM.to_string()
        };
        fused.compile_shape_safety = fused_op_shape_safety(&fused.op_type);
        let mut new_inputs = Vec::with_capacity(n.inputs.len() + 2);
        new_inputs.push(n.inputs[0].clone()); // streams
        new_inputs.push(ga.inputs[0].clone()); // x (qmoe_out)
        new_inputs.push(ga.inputs[1].clone()); // y (shared_out)
        new_inputs.push(sig.inputs[0].clone()); // gate_raw
        new_inputs.extend_from_slice(&n.inputs[2..]); // inject_w [, next_scale, next_weight]
        fused.inputs = new_inputs;

        remove.insert(ga_i);
        remove.insert(sig_i);
        replace.insert(i, fused);
        count += 1;
    }

    if count > 0 {
        apply_rewrites(nodes, &remove, replace);
    }
    count
}

/// Fuse Sigmoid(g) -> Mul(x, sig) (or Mul(sig, x)) into Qwen4SigmoidMul (10 SparseAttn output gates).
fn fuse_sigmoid_mul(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut remove = HashSet::new();
    let mut replace: HashMap<usize, NodeDesc> = HashMap::new();
    let mut count = 0;

    for (i, n) in nodes.iter().enumerate() {
        if !n.domain.is_empty() || n.op_type != "Mul" || n.inputs.len() != 2 || n.outputs.len() != 1
        {
            continue;
        }
        if n.outputs[0].otype != FP16 {
            continue;
        }
        let mut matched: Option<(usize, usize)> = None; // (sig_node_idx, other_input_slot)
        for slot in [1usize, 0usize] {
            if let Some((sig_i, 0)) = g.producer_of(&n.inputs[slot]) {
                let sig = &nodes[sig_i];
                if sig.domain.is_empty()
                    && sig.op_type == "Sigmoid"
                    && sig.inputs.len() == 1
                    && sig.outputs.len() == 1
                    && sig.outputs[0].otype == FP16
                    && g.single_consumer(&sig.outputs[0]) == Some(i)
                    && !remove.contains(&sig_i)
                {
                    matched = Some((sig_i, 1 - slot));
                    break;
                }
            }
        }
        let Some((sig_i, x_slot)) = matched else {
            continue;
        };
        let sig = &nodes[sig_i];
        let fused = make_fused_node(
            format!("{}_sigmoid_mul", n.name),
            OP_SIGMOID_MUL,
            vec![n.inputs[x_slot].clone(), sig.inputs[0].clone()],
            n.outputs.clone(),
            HashMap::new(),
            HashMap::new(),
        );
        remove.insert(sig_i);
        replace.insert(i, fused);
        count += 1;
    }

    if count > 0 {
        apply_rewrites(nodes, &remove, replace);
    }
    count
}

/// Elide FP16->FP32 Cast nodes feeding GatedDeltaNet decay (input 4) and beta (input 5).
/// The Metal GDN direct kernel casts half->float on the fly (bitwise identical to ONNX Cast).
fn fuse_gdn_fp16_gates(nodes: &mut [NodeDesc]) -> usize {
    const FLOAT: i64 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT as i64;
    let g = GraphIndex::build(nodes);
    let mut rewires: Vec<(usize, usize, TensorRef)> = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        if n.domain != "com.microsoft" || n.op_type != "GatedDeltaNet" {
            continue;
        }
        for slot in [4usize, 5usize] {
            if slot >= n.inputs.len() || n.inputs[slot].name.is_empty() {
                continue;
            }
            let Some((cast_i, 0)) = g.producer_of(&n.inputs[slot]) else {
                continue;
            };
            let cast = &nodes[cast_i];
            if !cast.domain.is_empty()
                || cast.op_type != "Cast"
                || cast.inputs.len() != 1
                || cast.ints.get("to").copied() != Some(FLOAT)
            {
                continue;
            }
            // Only bypass Cast when its input is an intermediate/input FP16 tensor.
            let src = &cast.inputs[0];
            let src_is_fp16 = if let Some((pi, po)) = g.producer_of(src) {
                nodes[pi].outputs.get(po).is_some_and(|o| o.otype == FP16)
            } else {
                false
            };
            if src_is_fp16 {
                rewires.push((i, slot, src.clone()));
            }
        }
    }
    let count = rewires.len();
    for (ni, slot, src) in rewires {
        nodes[ni].inputs[slot] = src;
    }
    count
}

fn is_std_int4_matmulnbits(g: &GraphIndex<'_>, n: &NodeDesc, expect_k: i64, expect_n: i64) -> bool {
    if n.domain != "com.microsoft"
        || n.op_type != "MatMulNBits"
        || n.inputs.len() < 3
        || n.outputs.len() != 1
        || n.outputs[0].otype != FP16
    {
        return false;
    }
    // Reject zero_points, g_idx, bias, or any other optional inputs beyond (A, B, scales).
    if n.inputs.iter().skip(3).any(|t| !t.name.is_empty()) {
        return false;
    }
    if n.ints.get("K").copied() != Some(expect_k)
        || n.ints.get("N").copied() != Some(expect_n)
        || n.ints.get("bits").copied().unwrap_or(4) != 4
        || n.ints.get("block_size").copied().unwrap_or(32) != 32
    {
        return false;
    }
    let w_ok = n.inputs[1].constant || n.inputs[1].source == Src::Initializer;
    let s_ok = n.inputs[2].constant || n.inputs[2].source == Src::Initializer;
    if !w_ok || !s_ok {
        return false;
    }
    let expect_blocks = expect_k / 32;
    let Some((w_shape, w_dtype)) = g.const_shape_and_dtype(&n.inputs[1]) else {
        return false;
    };
    let w_shape_ok =
        w_shape == [expect_n, expect_blocks, 16] || w_shape == [expect_n, expect_k / 2];
    if w_dtype != UINT8 || !w_shape_ok {
        return false;
    }
    let Some((s_shape, s_dtype)) = g.const_shape_and_dtype(&n.inputs[2]) else {
        return false;
    };
    let s_shape_ok = s_shape == [expect_n, expect_blocks] || s_shape == [expect_n * expect_blocks];
    s_dtype == FP16 && s_shape_ok
}

/// Fuse `MatMulNBits(8192->260) -> Qwen4HcDownAct -> MatMulNBits(256->8192) -> Qwen4HcPreMixMean`
/// into a single `Qwen4MhcPre` op (80x per forward, -320 MLX primitives & -160 GPU dispatches).
fn fuse_mhc_pre(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut removed = HashSet::new();
    let mut replacements = HashMap::new();
    let mut count = 0usize;

    for (mix_idx, mix) in nodes.iter().enumerate() {
        if mix.domain != FUSED_DOMAIN || mix.op_type != OP_HC_PRE_MIX_MEAN || mix.inputs.len() != 2
        {
            continue;
        }
        let hc_norm = &mix.inputs[0];
        let Some((up_idx, 0)) = g.producer_of(&mix.inputs[1]) else {
            continue;
        };
        let up_mm = &nodes[up_idx];
        if !is_std_int4_matmulnbits(&g, up_mm, 256, 8192)
            || g.single_consumer(&up_mm.outputs[0]) != Some(mix_idx)
        {
            continue;
        }
        let Some((dact_idx, 0)) = g.producer_of(&up_mm.inputs[0]) else {
            continue;
        };
        let dact = &nodes[dact_idx];
        if dact.domain != FUSED_DOMAIN
            || dact.op_type != OP_HC_DOWN_ACT
            || dact.inputs.len() != 1
            || dact.outputs.len() != 2
            || g.single_consumer(&dact.outputs[0]) != Some(up_idx)
        {
            continue;
        }
        let Some((down_idx, 0)) = g.producer_of(&dact.inputs[0]) else {
            continue;
        };
        let down_mm = &nodes[down_idx];
        if !is_std_int4_matmulnbits(&g, down_mm, 8192, 260)
            || g.single_consumer(&down_mm.outputs[0]) != Some(dact_idx)
            || down_mm.inputs[0].name != hc_norm.name
        {
            continue;
        }
        // Ensure all consumers of `inject_w` (dact.outputs[1]) occur after `mix_idx`.
        let inj_name = &dact.outputs[1].name;
        if g.consumer_list(inj_name).iter().any(|&c| c <= mix_idx) {
            continue;
        }
        if removed.contains(&mix_idx)
            || removed.contains(&up_idx)
            || removed.contains(&dact_idx)
            || removed.contains(&down_idx)
            || replacements.contains_key(&mix_idx)
        {
            continue;
        }
        removed.insert(down_idx);
        removed.insert(dact_idx);
        removed.insert(up_idx);
        replacements.insert(
            mix_idx,
            make_fused_node(
                format!("{}_mhc_pre", mix.name),
                OP_MHC_PRE,
                vec![
                    hc_norm.clone(),
                    down_mm.inputs[1].clone(),
                    down_mm.inputs[2].clone(),
                    up_mm.inputs[1].clone(),
                    up_mm.inputs[2].clone(),
                ],
                vec![mix.outputs[0].clone(), dact.outputs[1].clone()],
                HashMap::new(),
                HashMap::new(),
            ),
        );
        count += 1;
    }

    apply_rewrites(nodes, &removed, replacements);
    count
}

/// Return true iff `p` is a row-preserving `Reshape` whose constant target shape
/// has rank >= 2, `allowzero == 0`, last dim == `expected_last_dim`, and leading
/// dimensions containing a single `-1` with all other leading dims equal to `1`
/// (e.g. `[-1, 2048]`, `[1, -1, 2048]`, `[-1, 256]`).
fn is_row_preserving_reshape(g: &GraphIndex<'_>, p: &NodeDesc, expected_last_dim: i64) -> bool {
    if !p.domain.is_empty()
        || p.op_type != "Reshape"
        || p.inputs.len() < 2
        || p.ints.get("allowzero").copied().unwrap_or(0) != 0
    {
        return false;
    }
    let Some(dims) = g.const_i64s(&p.inputs[1]) else {
        return false;
    };
    if dims.len() < 2 || dims.last().copied() != Some(expected_last_dim) {
        return false;
    }
    let leading = &dims[..dims.len() - 1];
    leading.iter().all(|&d| d == 1 || d == -1) && leading.iter().filter(|&&d| d == -1).count() == 1
}

/// Follow row-preserving `Reshape` nodes backwards to the source tensor (without consuming them).
fn strip_reshape<'a>(
    g: &GraphIndex<'a>,
    nodes: &'a [NodeDesc],
    t: &'a TensorRef,
    expected_last_dim: i64,
) -> &'a TensorRef {
    let mut cur = t;
    for _ in 0..4 {
        let Some((pi, 0)) = g.producer_of(cur) else {
            break;
        };
        let p = &nodes[pi];
        if is_row_preserving_reshape(g, p, expected_last_dim) {
            cur = &p.inputs[0];
        } else {
            break;
        }
    }
    cur
}

/// Follow an optional single-consumer row-preserving `Reshape` backwards, returning the
/// upstream tensor and optional reshape node index for removal.
fn unwrap_single_reshape<'a>(
    g: &GraphIndex<'a>,
    nodes: &'a [NodeDesc],
    t: &'a TensorRef,
    expected_last_dim: i64,
) -> (&'a TensorRef, Option<usize>) {
    if let Some((pi, 0)) = g.producer_of(t) {
        let p = &nodes[pi];
        if is_row_preserving_reshape(g, p, expected_last_dim)
            && p.outputs.len() == 1
            && !p.outputs[0].external
            && g.consumer_list(&t.name).len() == 1
        {
            return (&p.inputs[0], Some(pi));
        }
    }
    (t, None)
}

fn is_qwen4_nax_qmoe(g: &GraphIndex<'_>, n: &NodeDesc) -> bool {
    if n.domain != "com.microsoft"
        || n.op_type != "QMoE"
        || n.inputs.len() < 7
        || n.outputs.len() != 1
        || n.outputs[0].otype != FP16
    {
        return false;
    }
    let quant_type = n
        .strings
        .get("quant_type")
        .map(String::as_str)
        .unwrap_or("int");
    let k_top = *n.ints.get("k").unwrap_or(&1);
    let bits = *n.ints.get("expert_weight_bits").unwrap_or(&4);
    let bits1 = n
        .ints
        .get("fc1_expert_weight_bits")
        .copied()
        .unwrap_or(bits);
    let bits2 = n
        .ints
        .get("fc2_expert_weight_bits")
        .copied()
        .unwrap_or(bits);
    let block_size = *n.ints.get("block_size").unwrap_or(&0);
    let fusion = *n.ints.get("swiglu_fusion").unwrap_or(&0);
    let sparse_mixer = *n.ints.get("use_sparse_mixer").unwrap_or(&0);
    let prepacked = *n.ints.get("weights_prepacked").unwrap_or(&0);
    let act = n
        .strings
        .get("activation_type")
        .map(String::as_str)
        .unwrap_or("relu");
    let alpha = *n.floats.get("activation_alpha").unwrap_or(&1.0);
    let beta = *n.floats.get("activation_beta").unwrap_or(&0.0);
    let limit = n
        .floats
        .get("swiglu_limit")
        .copied()
        .unwrap_or(f32::INFINITY);
    let has_optional = n.inputs.get(4).is_some_and(|t| !t.name.is_empty())
        || n.inputs.iter().skip(7).any(|t| !t.name.is_empty());
    let fc1_ok = n.inputs[2].constant || n.inputs[2].source == Src::Initializer;
    let fc1_s_ok = n.inputs[3].constant || n.inputs[3].source == Src::Initializer;
    let fc2_ok = n.inputs[5].constant || n.inputs[5].source == Src::Initializer;
    let fc2_s_ok = n.inputs[6].constant || n.inputs[6].source == Src::Initializer;
    if !(quant_type == "int"
        && k_top == 8
        && fusion == 1
        && sparse_mixer != 1
        && prepacked != 1
        && block_size == 32
        && bits1 == 4
        && bits2 == 4
        && act == "swiglu"
        && alpha == 1.0
        && beta == 0.0
        && !limit.is_finite()
        && !has_optional
        && fc1_ok
        && fc1_s_ok
        && fc2_ok
        && fc2_s_ok)
    {
        return false;
    }
    let Some((fc1_shape, fc1_dtype)) = g.const_shape_and_dtype(&n.inputs[2]) else {
        return false;
    };
    if fc1_dtype != UINT8 || fc1_shape != [256, 1024, 1024] {
        return false;
    }
    let Some((fc1_s_shape, fc1_s_dtype)) = g.const_shape_and_dtype(&n.inputs[3]) else {
        return false;
    };
    if fc1_s_dtype != FP16 || fc1_s_shape != [256, 1024, 64] {
        return false;
    }
    let Some((fc2_shape, fc2_dtype)) = g.const_shape_and_dtype(&n.inputs[5]) else {
        return false;
    };
    if fc2_dtype != UINT8 || fc2_shape != [256, 2048, 256] {
        return false;
    }
    let Some((fc2_s_shape, fc2_s_dtype)) = g.const_shape_and_dtype(&n.inputs[6]) else {
        return false;
    };
    fc2_s_dtype == FP16 && fc2_s_shape == [256, 2048, 16]
}

/// Fuse the entire Qwen4 MoE block (40x/forward):
///   `x -> {MatMulNBits(sh_gu 2048->1024) -> Qwen4SplitSwiglu -> MatMulNBits(sh_dn 512->2048),
///          MatMulNBits(sh_gate 2048->1),
///          MatMulNBits(router 2048->256) -> QMoE(E=256,K=8,H=2048,I=512)}
///      -> Qwen4GatedAddHcInject[AndNorm]`
/// into a single `Qwen4MoeBlock` / `Qwen4MoeBlockAndNorm` primitive (-280 MLX primitives &
/// -120 GPU dispatches per forward, with concurrent router+sh_dn and fused reduce8+inject+norm).
fn fuse_moe_block(nodes: &mut Vec<NodeDesc>) -> usize {
    let g = GraphIndex::build(nodes);
    let mut removed = HashSet::new();
    let mut replacements = HashMap::new();
    let mut count = 0usize;

    for (ga_idx, ga) in nodes.iter().enumerate() {
        let and_norm = if ga.domain == FUSED_DOMAIN && ga.op_type == OP_GATED_ADD_HC_INJECT_AND_NORM
        {
            true
        } else if ga.domain == FUSED_DOMAIN && ga.op_type == OP_GATED_ADD_HC_INJECT {
            false
        } else {
            continue;
        };
        let expected_inputs = if and_norm { 7 } else { 5 };
        if ga.inputs.len() != expected_inputs {
            continue;
        }
        // inputs[1] -> optional row-preserving Reshape -> QMoE
        let (qmoe_out_ref, qmoe_out_rs) = unwrap_single_reshape(&g, nodes, &ga.inputs[1], 2048);
        let Some((qmoe_idx, 0)) = g.producer_of(qmoe_out_ref) else {
            continue;
        };
        let qmoe = &nodes[qmoe_idx];
        let qmoe_expected_consumer = qmoe_out_rs.unwrap_or(ga_idx);
        if !is_qwen4_nax_qmoe(&g, qmoe)
            || g.single_consumer(&qmoe.outputs[0]) != Some(qmoe_expected_consumer)
        {
            continue;
        }
        // qmoe.inputs[1] -> optional row-preserving Reshape -> MatMulNBits(router: 2048 -> 256)
        let (router_out_ref, router_rs) = unwrap_single_reshape(&g, nodes, &qmoe.inputs[1], 256);
        let Some((router_idx, 0)) = g.producer_of(router_out_ref) else {
            continue;
        };
        let router_mm = &nodes[router_idx];
        let router_expected_consumer = router_rs.unwrap_or(qmoe_idx);
        if !is_std_int4_matmulnbits(&g, router_mm, 2048, 256)
            || g.single_consumer(&router_mm.outputs[0]) != Some(router_expected_consumer)
        {
            continue;
        }
        // ga.inputs[2] -> MatMulNBits(sh_dn: 512 -> 2048) -> Qwen4SplitSwiglu -> MatMulNBits(sh_gu: 2048 -> 1024)
        let Some((sh_dn_idx, 0)) = g.producer_of(&ga.inputs[2]) else {
            continue;
        };
        let sh_dn_mm = &nodes[sh_dn_idx];
        if !is_std_int4_matmulnbits(&g, sh_dn_mm, 512, 2048)
            || g.single_consumer(&sh_dn_mm.outputs[0]) != Some(ga_idx)
        {
            continue;
        }
        let Some((swiglu_idx, 0)) = g.producer_of(&sh_dn_mm.inputs[0]) else {
            continue;
        };
        let swiglu = &nodes[swiglu_idx];
        if swiglu.domain != FUSED_DOMAIN
            || swiglu.op_type != OP_SPLIT_SWIGLU
            || swiglu.inputs.len() != 1
            || swiglu.outputs.len() != 1
            || g.single_consumer(&swiglu.outputs[0]) != Some(sh_dn_idx)
        {
            continue;
        }
        let Some((sh_gu_idx, 0)) = g.producer_of(&swiglu.inputs[0]) else {
            continue;
        };
        let sh_gu_mm = &nodes[sh_gu_idx];
        if !is_std_int4_matmulnbits(&g, sh_gu_mm, 2048, 1024)
            || g.single_consumer(&sh_gu_mm.outputs[0]) != Some(swiglu_idx)
        {
            continue;
        }
        // ga.inputs[3] -> MatMulNBits(sh_gate: 2048 -> 1)
        let Some((sh_gate_idx, 0)) = g.producer_of(&ga.inputs[3]) else {
            continue;
        };
        let sh_gate_mm = &nodes[sh_gate_idx];
        if !is_std_int4_matmulnbits(&g, sh_gate_mm, 2048, 1)
            || g.single_consumer(&sh_gate_mm.outputs[0]) != Some(ga_idx)
        {
            continue;
        }
        // Preserve the shared-expert input tensor (`sh_gu_mm.inputs[0]`) without stripping its
        // reshape so `x` keeps the exact leading dimensions of `sh_dn`/`sh_gate` and matches
        // `inject_w` in both fast path and fallback. Require `sh_gate_mm` to share that exact
        // tensor, `qmoe` to either share it or reshape its output back, and all 4 branches to
        // originate from the same underlying row-preserving base tensor.
        let x_in = &sh_gu_mm.inputs[0];
        let x_base = strip_reshape(&g, nodes, x_in, 2048);
        if !g.available_at(x_in, ga_idx)
            || sh_gate_mm.inputs[0].name != x_in.name
            || (qmoe_out_rs.is_none() && qmoe.inputs[0].name != x_in.name)
            || strip_reshape(&g, nodes, &router_mm.inputs[0], 2048).name != x_base.name
            || strip_reshape(&g, nodes, &qmoe.inputs[0], 2048).name != x_base.name
        {
            continue;
        }
        // Check FP16 activation/streams dtype when known (ONNX intermediates carry otype).
        let x_ok = g
            .producer_of(x_in)
            .and_then(|(pi, po)| nodes[pi].outputs.get(po))
            .map(|o| o.otype == FP16)
            .unwrap_or(true);
        let st_ok = g
            .producer_of(&ga.inputs[0])
            .and_then(|(pi, po)| nodes[pi].outputs.get(po))
            .map(|o| o.otype == FP16)
            .unwrap_or(true);
        if !x_ok || !st_ok {
            continue;
        }

        let mut to_remove = vec![
            qmoe_idx,
            router_idx,
            sh_dn_idx,
            swiglu_idx,
            sh_gu_idx,
            sh_gate_idx,
        ];
        if let Some(r) = qmoe_out_rs {
            to_remove.push(r);
        }
        if let Some(r) = router_rs {
            to_remove.push(r);
        }
        if replacements.contains_key(&ga_idx)
            || removed.contains(&ga_idx)
            || to_remove.iter().any(|r| removed.contains(r))
        {
            continue;
        }
        for r in to_remove {
            removed.insert(r);
        }
        let mut inputs = vec![
            x_in.clone(),
            ga.inputs[0].clone(),
            ga.inputs[4].clone(),
            sh_gu_mm.inputs[1].clone(),
            sh_gu_mm.inputs[2].clone(),
            sh_dn_mm.inputs[1].clone(),
            sh_dn_mm.inputs[2].clone(),
            sh_gate_mm.inputs[1].clone(),
            sh_gate_mm.inputs[2].clone(),
            router_mm.inputs[1].clone(),
            router_mm.inputs[2].clone(),
            qmoe.inputs[2].clone(),
            qmoe.inputs[3].clone(),
            qmoe.inputs[5].clone(),
            qmoe.inputs[6].clone(),
        ];
        if and_norm {
            inputs.push(ga.inputs[5].clone());
            inputs.push(ga.inputs[6].clone());
        }
        replacements.insert(
            ga_idx,
            make_fused_node(
                format!("{}_moe_block", ga.name),
                if and_norm {
                    OP_MOE_BLOCK_AND_NORM
                } else {
                    OP_MOE_BLOCK
                },
                inputs,
                ga.outputs.clone(),
                HashMap::new(),
                ga.floats.clone(),
            ),
        );
        count += 1;
    }

    apply_rewrites(nodes, &removed, replacements);
    count
}

fn all_nodes_allow_shapeless(nodes: &[NodeDesc]) -> bool {
    nodes.iter().all(|node| {
        node.compile_shape_safety.allows_shapeless()
            && node
                .subgraphs
                .iter()
                .all(|sg| all_nodes_allow_shapeless(&sg.nodes))
    })
}

pub(crate) fn fuse_plan_nodes_unconditional(
    nodes: &mut Vec<NodeDesc>,
    enable_mhc_pre: bool,
    enable_moe_block: bool,
) {
    // Every Qwen4 fused op is conservatively `ShapeKeyedOnly`, so do not run
    // these rewrites on an originally shapeless plan (which would disable
    // reusable shapeless compiled decode in `compiled::decode_enabled`).
    if all_nodes_allow_shapeless(nodes) {
        return;
    }
    let hc_norm = fuse_hc_norm(nodes);
    let hc_down = fuse_hc_down_act(nodes);
    let hc_mix = fuse_hc_pre_mix_mean(nodes);
    let hc_inj = fuse_hc_inject(nodes);
    let hc_inj_norm = fuse_hc_inject_and_norm(nodes);
    let ga_inj = fuse_gated_add_hc_inject(nodes);
    let mhc_pre = if enable_mhc_pre {
        fuse_mhc_pre(nodes)
    } else {
        0
    };
    let swiglu = fuse_split_swiglu(nodes);
    let moe_block = if enable_moe_block {
        fuse_moe_block(nodes)
    } else {
        0
    };
    let sig_mul = fuse_sigmoid_mul(nodes);
    let dynconv = fuse_dflash2_dynconv(nodes);
    let gdn_cast = fuse_gdn_fp16_gates(nodes);
    if hc_norm
        + hc_down
        + hc_mix
        + mhc_pre
        + hc_inj
        + hc_inj_norm
        + ga_inj
        + sig_mul
        + swiglu
        + moe_block
        + dynconv
        + gdn_cast
        > 0
    {
        dce_pure_nodes(nodes);
    }
}

/// Run compile-time Qwen4 mHC / Split-SwiGLU / DFlash2 dynamic-conv fusion on a plan's nodes.
pub(crate) fn fuse_plan_nodes(nodes: &mut Vec<NodeDesc>) {
    if !qwen4_fusion_enabled() || !has_qwen4_fused_kernels() {
        return;
    }
    fuse_plan_nodes_unconditional(nodes, mhc_pre_fusion_enabled(), moe_block_fusion_enabled());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Plan;
    use crate::mlx::{Array, Stream};
    use std::time::Instant;

    fn next_u32(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 32) as u32
    }

    fn eval_to_f16_bits(arr: mlx::mlx_array, count: usize) -> Vec<u16> {
        let rc = unsafe { mlx::mlx_array_eval(arr) };
        assert_eq!(rc, 0, "mlx_array_eval failed");
        let ptr = unsafe { mlx::mlx_array_data_float16(arr) } as *const u16;
        assert!(!ptr.is_null());
        unsafe { std::slice::from_raw_parts(ptr, count) }.to_vec()
    }

    fn assert_f16_close(expected: &[u16], actual: &[u16], tol: f32, label: &str) -> (usize, f32) {
        assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
        let mut max_abs = 0.0f32;
        let mut diffs = 0usize;
        for (idx, (&a_bits, &b_bits)) in expected.iter().zip(actual.iter()).enumerate() {
            let a = half::f16::from_bits(a_bits).to_f32();
            let b = half::f16::from_bits(b_bits).to_f32();
            assert!(
                a.is_finite() && b.is_finite(),
                "{label}: non-finite value at index {idx} (expected={a}, actual={b})"
            );
            if a_bits != b_bits {
                diffs += 1;
                let d = (a - b).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
        }
        assert!(
            max_abs <= tol,
            "{label}: max_abs={max_abs} exceeds tol={tol} ({diffs}/{} elements differ)",
            expected.len()
        );
        (diffs, max_abs)
    }

    #[test]
    fn qwen4_mhc_pre_parity() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
            return;
        }

        let mut seed = 0x1234_abcd_5678_ef01u64;
        let w_down_u32: Vec<u32> = (0..260 * 1024).map(|_| next_u32(&mut seed)).collect();
        let s_down_u16: Vec<u16> = (0..260 * 256)
            .map(|_| {
                half::f16::from_f32(((next_u32(&mut seed) % 15) as f32 + 1.0) * 0.005).to_bits()
            })
            .collect();
        let w_up_u32: Vec<u32> = (0..8192 * 32).map(|_| next_u32(&mut seed)).collect();
        let s_up_u16: Vec<u16> = (0..8192 * 8)
            .map(|_| {
                half::f16::from_f32(((next_u32(&mut seed) % 15) as f32 + 1.0) * 0.005).to_bits()
            })
            .collect();

        let w_down = ctx.keep(Array::from_data(
            w_down_u32.as_ptr().cast(),
            &[260, 1024],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_down = ctx.keep(Array::from_data(
            s_down_u16.as_ptr().cast(),
            &[260, 256],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let w_up = ctx.keep(Array::from_data(
            w_up_u32.as_ptr().cast(),
            &[8192, 32],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_up = ctx.keep(Array::from_data(
            s_up_u16.as_ptr().cast(),
            &[8192, 8],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        for &m in &[1usize, 8usize, 16usize] {
            let hn_u16: Vec<u16> = (0..m * 8192)
                .map(|_| {
                    half::f16::from_f32(((next_u32(&mut seed) % 21) as f32 - 10.0) * 0.1).to_bits()
                })
                .collect();
            let hn = ctx.keep(Array::from_data(
                hn_u16.as_ptr().cast(),
                &[m as i32, 8192],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));

            // Reference: unfused 4 ops (exact w2g3b decode path, FP32 post-scale)
            let raw260 = crate::ops::packed_matmul::nax_std_int4_matmul(
                &mut ctx, hn, w_down, s_down, 260, 8192, false, None,
            )
            .unwrap();
            let mut err = [0 as c_char; 256];
            let mut d_raw = mlx::mlx_array {
                ctx: std::ptr::null_mut(),
            };
            let mut i_raw = mlx::mlx_array {
                ctx: std::ptr::null_mut(),
            };
            assert_eq!(
                unsafe {
                    onnxrt_mlx_qwen4_hc_down_act(
                        &mut d_raw,
                        &mut i_raw,
                        raw260,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                },
                0
            );
            let down = ctx.keep(Array::from_raw(d_raw));
            let ref_inj = ctx.keep(Array::from_raw(i_raw));
            let up_raw = crate::ops::packed_matmul::nax_std_int4_matmul(
                &mut ctx, down, w_up, s_up, 8192, 256, false, None,
            )
            .unwrap();
            let mut m_raw = mlx::mlx_array {
                ctx: std::ptr::null_mut(),
            };
            assert_eq!(
                unsafe {
                    onnxrt_mlx_qwen4_hc_pre_mix_mean(
                        &mut m_raw,
                        hn,
                        up_raw,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                },
                0
            );
            let ref_mixed = ctx.keep(Array::from_raw(m_raw));
            let rm = eval_to_f16_bits(ref_mixed, m * 2048);
            let ri = eval_to_f16_bits(ref_inj, m * 4);

            // Fused: Qwen4MhcPre across all prescale_mask combinations (0..=3)
            let null_arr = mlx::mlx_array {
                ctx: std::ptr::null_mut(),
            };
            for prescale_mask in 0u32..=3u32 {
                let mut f_m = null_arr;
                let mut f_i = null_arr;
                assert_eq!(
                    unsafe {
                        onnxrt_mlx_qwen4_mhc_pre(
                            &mut f_m,
                            &mut f_i,
                            hn,
                            w_down,
                            s_down,
                            w_up,
                            s_up,
                            prescale_mask,
                            null_arr,
                            null_arr,
                            stream.as_raw(),
                            err.as_mut_ptr(),
                            err.len(),
                        )
                    },
                    0
                );
                let fus_mixed = ctx.keep(Array::from_raw(f_m));
                let fus_inj = ctx.keep(Array::from_raw(f_i));

                let fm = eval_to_f16_bits(fus_mixed, m * 2048);
                let fi = eval_to_f16_bits(fus_inj, m * 4);

                let (diff_m, max_m) = assert_f16_close(
                    &rm,
                    &fm,
                    1e-2,
                    &format!("M={m} mask={prescale_mask:#x} mixed"),
                );
                let (diff_i, max_i) = assert_f16_close(
                    &ri,
                    &fi,
                    1e-3,
                    &format!("M={m} mask={prescale_mask:#x} inj"),
                );
                eprintln!(
                    "M={m} mask={prescale_mask:#x}: mixed diff={diff_m}/{} max_abs={max_m:.6} | inj diff={diff_i}/{} max_abs={max_i:.6}",
                    rm.len(),
                    ri.len()
                );
            }
        }
    }

    #[test]
    #[ignore = "heavyweight DRAM-streaming microbenchmark"]
    fn qwen4_mhc_pre_bench_m8() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
            return;
        }
        let mut seed = 0x1234_abcd_5678_ef01u64;
        let w_down_u32: Vec<u32> = (0..260 * 1024).map(|_| next_u32(&mut seed)).collect();
        let s_down_u16: Vec<u16> = (0..260 * 256)
            .map(|_| {
                half::f16::from_f32(((next_u32(&mut seed) % 15) as f32 + 1.0) * 0.005).to_bits()
            })
            .collect();
        let w_up_u32: Vec<u32> = (0..8192 * 32).map(|_| next_u32(&mut seed)).collect();
        let s_up_u16: Vec<u16> = (0..8192 * 8)
            .map(|_| {
                half::f16::from_f32(((next_u32(&mut seed) % 15) as f32 + 1.0) * 0.005).to_bits()
            })
            .collect();
        let w_down = ctx.keep(Array::from_data(
            w_down_u32.as_ptr().cast(),
            &[260, 1024],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_down = ctx.keep(Array::from_data(
            s_down_u16.as_ptr().cast(),
            &[260, 256],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let w_up = ctx.keep(Array::from_data(
            w_up_u32.as_ptr().cast(),
            &[8192, 32],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_up = ctx.keep(Array::from_data(
            s_up_u16.as_ptr().cast(),
            &[8192, 8],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        // Benchmark M=8: 80 back-to-back calls unfused vs fused (per-target-step projection)
        let m = 8usize;
        let hn_u16: Vec<u16> = (0..m * 8192)
            .map(|_| {
                half::f16::from_f32(((next_u32(&mut seed) % 21) as f32 - 10.0) * 0.1).to_bits()
            })
            .collect();
        let hn = ctx.keep(Array::from_data(
            hn_u16.as_ptr().cast(),
            &[m as i32, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let mut err = [0 as c_char; 256];

        // Warmup
        let null_arr = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        for _ in 0..10 {
            let mut f_m = null_arr;
            let mut f_i = null_arr;
            unsafe {
                onnxrt_mlx_qwen4_mhc_pre(
                    &mut f_m,
                    &mut f_i,
                    hn,
                    w_down,
                    s_down,
                    w_up,
                    s_up,
                    0x3,
                    null_arr,
                    null_arr,
                    stream.as_raw(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            let _ = unsafe { mlx::mlx_array_eval(f_m) };
            let _ = unsafe { mlx::mlx_array_eval(f_i) };
            let _ = Array::from_raw(f_m);
            let _ = Array::from_raw(f_i);
        }

        // Time 80 back-to-back calls with 40 distinct weight pairs (>80MB > SLC) so DRAM bandwidth is real!
        let n_unique = 40usize;
        let mut wd_list = Vec::with_capacity(n_unique);
        let mut sd_list = Vec::with_capacity(n_unique);
        let mut wu_list = Vec::with_capacity(n_unique);
        let mut su_list = Vec::with_capacity(n_unique);
        for _ in 0..n_unique {
            wd_list.push(ctx.keep(Array::from_data(
                w_down_u32.as_ptr().cast(),
                &[260, 1024],
                mlx::mlx_dtype__MLX_UINT32,
            )));
            sd_list.push(ctx.keep(Array::from_data(
                s_down_u16.as_ptr().cast(),
                &[260, 256],
                mlx::mlx_dtype__MLX_FLOAT16,
            )));
            wu_list.push(ctx.keep(Array::from_data(
                w_up_u32.as_ptr().cast(),
                &[8192, 32],
                mlx::mlx_dtype__MLX_UINT32,
            )));
            su_list.push(ctx.keep(Array::from_data(
                s_up_u16.as_ptr().cast(),
                &[8192, 8],
                mlx::mlx_dtype__MLX_FLOAT16,
            )));
        }
        let reps = 8usize;
        let mut unfused_best = f64::INFINITY;
        for _ in 0..reps {
            let mut outs = crate::mlx::VectorArray::new();
            let t = Instant::now();
            for i in 0..80 {
                let k = i % n_unique;
                let raw260 = crate::ops::packed_matmul::nax_std_int4_matmul(
                    &mut ctx, hn, wd_list[k], sd_list[k], 260, 8192, true, None,
                )
                .unwrap();
                let mut d_raw = mlx::mlx_array {
                    ctx: std::ptr::null_mut(),
                };
                let mut i_raw = mlx::mlx_array {
                    ctx: std::ptr::null_mut(),
                };
                unsafe {
                    onnxrt_mlx_qwen4_hc_down_act(
                        &mut d_raw,
                        &mut i_raw,
                        raw260,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                let down = ctx.keep(Array::from_raw(d_raw));
                let inj = ctx.keep(Array::from_raw(i_raw));
                let up_raw = crate::ops::packed_matmul::nax_std_int4_matmul(
                    &mut ctx, down, wu_list[k], su_list[k], 8192, 256, true, None,
                )
                .unwrap();
                let mut m_raw = mlx::mlx_array {
                    ctx: std::ptr::null_mut(),
                };
                unsafe {
                    onnxrt_mlx_qwen4_hc_pre_mix_mean(
                        &mut m_raw,
                        hn,
                        up_raw,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                let mixed = ctx.keep(Array::from_raw(m_raw));
                outs.append(mixed);
                outs.append(inj);
            }
            assert_eq!(unsafe { mlx::mlx_eval(outs.as_raw()) }, 0);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if ms < unfused_best {
                unfused_best = ms;
            }
        }
        let mut fused_best = f64::INFINITY;
        for _ in 0..reps {
            let mut outs = crate::mlx::VectorArray::new();
            let t = Instant::now();
            for i in 0..80 {
                let k = i % n_unique;
                let mut f_m = null_arr;
                let mut f_i = null_arr;
                unsafe {
                    onnxrt_mlx_qwen4_mhc_pre(
                        &mut f_m,
                        &mut f_i,
                        hn,
                        wd_list[k],
                        sd_list[k],
                        wu_list[k],
                        su_list[k],
                        0x3,
                        null_arr,
                        null_arr,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                let fm = ctx.keep(Array::from_raw(f_m));
                let fi = ctx.keep(Array::from_raw(f_i));
                outs.append(fm);
                outs.append(fi);
            }
            assert_eq!(unsafe { mlx::mlx_eval(outs.as_raw()) }, 0);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if ms < fused_best {
                fused_best = ms;
            }
        }
        eprintln!(
            "M=8 DRAM-streaming x80 (min of {reps}): unfused={unfused_best:.2}ms vs fused={fused_best:.2}ms (delta={:+.2}ms)",
            fused_best - unfused_best
        );
    }

    #[test]
    fn qwen4_moe_block_parity_and_speed() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
            eprintln!("NAX not supported, skipping qwen4_moe_block_parity_and_speed");
            return;
        }
        let mut seed = 0x1234_5678_9abc_def0u64;
        let rand_f16 = |seed: &mut u64, len: usize, scale: f32| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    let v = (((next_u32(seed) % 21) as f32) - 10.0) * 0.1 * scale;
                    half::f16::from_f32(v).to_bits()
                })
                .collect()
        };
        let rand_u32 =
            |seed: &mut u64, len: usize| -> Vec<u32> { (0..len).map(|_| next_u32(seed)).collect() };

        let sh_gu_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 1024 * 256).as_ptr().cast(),
            &[1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gu_s = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 1024 * 64, 0.05).as_ptr().cast(),
            &[1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_dn_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 2048 * 64).as_ptr().cast(),
            &[2048, 64],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_dn_s = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2048 * 16, 0.05).as_ptr().cast(),
            &[2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_gate_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 256).as_ptr().cast(),
            &[1, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gate_s = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 64, 0.05).as_ptr().cast(),
            &[1, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let router_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 256 * 256).as_ptr().cast(),
            &[256, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let router_s = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 256 * 64, 0.05).as_ptr().cast(),
            &[256, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let fc1_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 256 * 1024 * 256).as_ptr().cast(),
            &[256, 1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let fc1_s = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 256 * 1024 * 64, 0.05).as_ptr().cast(),
            &[256, 1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let fc2_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 256 * 2048 * 64).as_ptr().cast(),
            &[256, 2048, 64],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let fc2_s = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 256 * 2048 * 16, 0.05).as_ptr().cast(),
            &[256, 2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let next_scale = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2048, 1.0).as_ptr().cast(),
            &[2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let next_weight = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 8192, 1.0).as_ptr().cast(),
            &[8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        let mut err = [0 as c_char; 256];
        let null_arr = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };

        for &(m, and_norm) in &[(8i32, false), (8i32, true), (16i32, false), (16i32, true)] {
            let x = ctx.keep(Array::from_data(
                rand_f16(&mut seed, (m as usize) * 2048, 0.5)
                    .as_ptr()
                    .cast(),
                &[1, m, 2048],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let streams = ctx.keep(Array::from_data(
                rand_f16(&mut seed, (m as usize) * 8192, 0.5)
                    .as_ptr()
                    .cast(),
                &[1, m, 8192],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let inject_w = ctx.keep(Array::from_data(
                rand_f16(&mut seed, (m as usize) * 4, 0.5).as_ptr().cast(),
                &[1, m, 4],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));

            // Reference unfused pipeline (FP32 post-scale)
            let x2 = ctx.reshape(x, &[m, 2048]).unwrap();
            let sh_gu = crate::ops::packed_matmul::nax_std_int4_matmul(
                &mut ctx, x2, sh_gu_w, sh_gu_s, 1024, 2048, false, None,
            )
            .unwrap();
            let mut sw_raw = null_arr;
            assert_eq!(
                unsafe {
                    onnxrt_mlx_qwen4_split_swiglu(
                        &mut sw_raw,
                        sh_gu,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                },
                0
            );
            let sw = ctx.keep(Array::from_raw(sw_raw));
            let sh_dn = crate::ops::packed_matmul::nax_std_int4_matmul(
                &mut ctx, sw, sh_dn_w, sh_dn_s, 2048, 512, false, None,
            )
            .unwrap();
            let router = crate::ops::packed_matmul::nax_std_int4_matmul(
                &mut ctx, x2, router_w, router_s, 256, 2048, false, None,
            )
            .unwrap();
            let qmoe = crate::ops::packed_matmul::nax_qwen4_qmoe(
                &mut ctx, x2, router, fc1_w, fc1_s, fc2_w, fc2_s, false, false, None, None,
            )
            .unwrap();
            // Also verify standalone nax_qwen4_qmoe with prescale=true matches post-scale reference
            let qmoe_pre = crate::ops::packed_matmul::nax_qwen4_qmoe(
                &mut ctx, x2, router, fc1_w, fc1_s, fc2_w, fc2_s, true, true, None, None,
            )
            .unwrap();
            let qmoe_ref_bits = eval_to_f16_bits(qmoe, (m as usize) * 2048);
            let qmoe_pre_bits = eval_to_f16_bits(qmoe_pre, (m as usize) * 2048);
            assert_f16_close(
                &qmoe_ref_bits,
                &qmoe_pre_bits,
                2.5e-2,
                &format!("M={m} standalone nax_qwen4_qmoe prescale"),
            );
            // MLX quantized_matmul for sh_gate [1, 2048] with symmetric int4 bias = -8 * scale
            let neg8 = ctx.scalar_f32(-8.0);
            let neg8_h = ctx.astype(neg8, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let gate_b = ctx.mul(sh_gate_s, neg8_h).unwrap();
            let mut gate_raw_out = null_arr;
            let opt_g = mlx::mlx_optional_int {
                has_value: true,
                value: 32,
            };
            let opt_bits = mlx::mlx_optional_int {
                has_value: true,
                value: 4,
            };
            let mode = std::ffi::CString::new("affine").unwrap();
            assert_eq!(
                unsafe {
                    mlx::mlx_quantized_matmul(
                        &mut gate_raw_out,
                        x2,
                        sh_gate_w,
                        sh_gate_s,
                        gate_b,
                        true,
                        opt_g,
                        opt_bits,
                        mode.as_ptr(),
                        stream.as_raw(),
                    )
                },
                0
            );
            let gate_raw = ctx.keep(Array::from_raw(gate_raw_out));

            let (ref_st, ref_nm) = if and_norm {
                let mut r0 = null_arr;
                let mut r1 = null_arr;
                let rc = unsafe {
                    onnxrt_mlx_qwen4_gated_add_hc_inject_and_norm(
                        &mut r0,
                        &mut r1,
                        streams,
                        qmoe,
                        sh_dn,
                        gate_raw,
                        inject_w,
                        next_scale,
                        next_weight,
                        1e-6,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                assert_eq!(
                    rc,
                    0,
                    "ref gated_add_and_norm failed: {}",
                    c_err_string(&err)
                );
                (
                    ctx.keep(Array::from_raw(r0)),
                    Some(ctx.keep(Array::from_raw(r1))),
                )
            } else {
                let mut r0 = null_arr;
                let rc = unsafe {
                    onnxrt_mlx_qwen4_gated_add_hc_inject(
                        &mut r0,
                        streams,
                        qmoe,
                        sh_dn,
                        gate_raw,
                        inject_w,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                assert_eq!(rc, 0, "ref gated_add failed: {}", c_err_string(&err));
                (ctx.keep(Array::from_raw(r0)), None)
            };

            let r_st = eval_to_f16_bits(ref_st, (m as usize) * 8192);
            let r_nm = ref_nm.map(|a| eval_to_f16_bits(a, (m as usize) * 8192));

            // Fused Qwen4MoeBlock across post-scale (0x0), mixed (0x5), and full prescale (0xF)
            for prescale_mask in [0x0u32, 0x4, 0x5, 0xF] {
                let mut f0 = null_arr;
                let mut f1 = null_arr;
                let rc = unsafe {
                    onnxrt_mlx_qwen4_moe_block(
                        &mut f0,
                        &mut f1,
                        x,
                        streams,
                        inject_w,
                        sh_gu_w,
                        sh_gu_s,
                        sh_dn_w,
                        sh_dn_s,
                        sh_gate_w,
                        sh_gate_s,
                        router_w,
                        router_s,
                        fc1_w,
                        fc1_s,
                        fc2_w,
                        fc2_s,
                        if and_norm { next_scale } else { null_arr },
                        if and_norm { next_weight } else { null_arr },
                        if and_norm { 1 } else { 0 },
                        1e-6,
                        prescale_mask,
                        null_arr,
                        null_arr,
                        null_arr,
                        null_arr,
                        null_arr,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                assert_eq!(rc, 0, "fused moe_block failed: {}", c_err_string(&err));
                let fus_st = ctx.keep(Array::from_raw(f0));
                let fus_nm = if and_norm {
                    Some(ctx.keep(Array::from_raw(f1)))
                } else {
                    None
                };

                let f_st = eval_to_f16_bits(fus_st, (m as usize) * 8192);
                let (_, max_st) = assert_f16_close(
                    &r_st,
                    &f_st,
                    2.5e-2,
                    &format!(
                        "Qwen4MoeBlock M={m} and_norm={and_norm} mask={prescale_mask:#x} streams"
                    ),
                );
                let max_nm = if let Some(ref r_nm_bits) = r_nm {
                    let f_nm = eval_to_f16_bits(fus_nm.unwrap(), (m as usize) * 8192);
                    assert_f16_close(
                        r_nm_bits,
                        &f_nm,
                        2.5e-2,
                        &format!(
                            "Qwen4MoeBlock M={m} and_norm={and_norm} mask={prescale_mask:#x} norm"
                        ),
                    )
                    .1
                } else {
                    0.0
                };
                eprintln!(
                    "Qwen4MoeBlock M={m} and_norm={and_norm} mask={prescale_mask:#x}: max_streams_diff={max_st:.6}, max_norm_diff={max_nm:.6}"
                );
            }
        }
    }

    fn t_ctx(name: &str) -> TensorRef {
        TensorRef {
            name: name.to_string(),
            source: Src::CtxInput,
            ctx_index: 0,
            init: None,
            constant: false,
            shape_const: false,
        }
    }

    fn t_inter(name: &str) -> TensorRef {
        TensorRef {
            name: name.to_string(),
            source: Src::Intermediate,
            ctx_index: 0,
            init: None,
            constant: false,
            shape_const: false,
        }
    }

    fn t_empty() -> TensorRef {
        TensorRef {
            name: String::new(),
            source: Src::Absent,
            ctx_index: 0,
            init: None,
            constant: false,
            shape_const: false,
        }
    }

    fn out_ref(name: &str, otype: ort::ONNXTensorElementDataType, external: bool) -> OutRef {
        OutRef {
            name: name.to_string(),
            otype,
            external,
            ctx_index: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mk_node(
        name: &str,
        domain: &str,
        op_type: &str,
        inputs: Vec<TensorRef>,
        outputs: Vec<OutRef>,
        ints: Vec<(&str, i64)>,
        floats: Vec<(&str, f32)>,
        strings: Vec<(&str, &str)>,
    ) -> NodeDesc {
        NodeDesc {
            node_id: 0,
            name: name.to_string(),
            op_type: op_type.to_string(),
            domain: domain.to_string(),
            since_version: 1,
            compile_shape_safety: CompileShapeSafety::Shapeless,
            ints: ints.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            floats: floats
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            int_arrays: HashMap::new(),
            float_arrays: HashMap::new(),
            strings: strings
                .into_iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            string_arrays: HashMap::new(),
            tensors: HashMap::new(),
            inputs,
            outputs,
            subgraphs: Vec::new(),
            qdq: None,
            lut4: None,
            packed_weight: None,
            gdn_updates_cols: None,
        }
    }

    fn mk_const_i64(name: &str, vals: &[i64]) -> NodeDesc {
        let mut data = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let mut n = mk_node(
            name,
            "",
            "Constant",
            vec![],
            vec![out_ref(name, I64, false)],
            vec![],
            vec![],
            vec![],
        );
        n.tensors.insert(
            "value".to_string(),
            ConstTensor {
                data,
                shape: vec![vals.len() as i64],
                dtype: I64,
                count: vals.len(),
            },
        );
        n
    }

    fn mk_const_meta(name: &str, shape: &[i64], dtype: ort::ONNXTensorElementDataType) -> NodeDesc {
        let mut n = mk_node(
            name,
            "",
            "Constant",
            vec![],
            vec![out_ref(name, dtype, false)],
            vec![],
            vec![],
            vec![],
        );
        n.tensors.insert(
            "value".to_string(),
            ConstTensor {
                data: Vec::new(),
                shape: shape.to_vec(),
                dtype,
                count: 0,
            },
        );
        n
    }

    #[test]
    fn fuse_hc_norm_soundness_and_default_eps() {
        let build = |extra_out_external: bool, stash_type: i64| -> Vec<NodeDesc> {
            let mut norm_outs = vec![out_ref("n_out", FP16, false)];
            if extra_out_external {
                norm_outs.push(out_ref("inv_std", FP32, true));
            }
            vec![
                mk_const_i64("sh1", &[-1, 4, 2048]),
                mk_const_i64("sh2", &[-1, 8192]),
                mk_const_meta("scale", &[2048], FP16),
                mk_const_meta("weight", &[8192], FP16),
                mk_node(
                    "r1",
                    "",
                    "Reshape",
                    vec![t_ctx("streams"), t_inter("sh1")],
                    vec![out_ref("r1_out", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "norm",
                    "",
                    "SimplifiedLayerNormalization",
                    vec![t_inter("r1_out"), t_inter("scale")],
                    norm_outs,
                    vec![("axis", -1), ("stash_type", stash_type)],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "r2",
                    "",
                    "Reshape",
                    vec![t_inter("n_out"), t_inter("sh2")],
                    vec![out_ref("r2_out", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "mul",
                    "",
                    "Mul",
                    vec![t_inter("r2_out"), t_inter("weight")],
                    vec![out_ref("hc_norm_out", FP16, true)],
                    vec![],
                    vec![],
                    vec![],
                ),
            ]
        };

        // Valid case fuses and defaults epsilon to 1e-5.
        let mut valid = build(false, 1);
        assert_eq!(fuse_hc_norm(&mut valid), 1);
        let fused = valid.iter().find(|n| n.op_type == OP_HC_NORM).unwrap();
        assert_eq!(fused.floats.get("epsilon").copied(), Some(1e-5));
        assert!(matches!(
            fused.compile_shape_safety,
            CompileShapeSafety::ShapeKeyedOnly { .. }
        ));

        // External inv_std_var output must NOT fuse.
        let mut ext = build(true, 1);
        assert_eq!(fuse_hc_norm(&mut ext), 0);
        assert!(ext.iter().all(|n| n.op_type != OP_HC_NORM));

        // Non-FP32 stash_type must NOT fuse.
        let mut bad_stash = build(false, 10);
        assert_eq!(fuse_hc_norm(&mut bad_stash), 0);
        assert!(bad_stash.iter().all(|n| n.op_type != OP_HC_NORM));
    }

    #[test]
    fn fuse_gated_add_hc_inject_shape_keyed_and_domain_check() {
        let build = |ga_domain: &str| -> Vec<NodeDesc> {
            vec![
                mk_node(
                    "sig",
                    "",
                    "Sigmoid",
                    vec![t_ctx("gate_raw")],
                    vec![out_ref("gate_sig", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "ga",
                    ga_domain,
                    "GatedAdd",
                    vec![t_ctx("qmoe"), t_ctx("shared"), t_inter("gate_sig")],
                    vec![out_ref("ga_out", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                make_fused_node(
                    "inj".to_string(),
                    OP_HC_INJECT,
                    vec![t_ctx("streams"), t_inter("ga_out"), t_ctx("inject_w")],
                    vec![out_ref("out", FP16, true)],
                    HashMap::new(),
                    HashMap::new(),
                ),
            ]
        };

        let mut ok = build("com.microsoft");
        fuse_plan_nodes_unconditional(&mut ok, false, false);
        let fused = ok
            .iter()
            .find(|n| n.op_type == OP_GATED_ADD_HC_INJECT)
            .expect("expected Qwen4GatedAddHcInject fusion");
        assert!(matches!(
            fused.compile_shape_safety,
            CompileShapeSafety::ShapeKeyedOnly { .. }
        ));

        let mut wrong_domain = build("custom.domain");
        fuse_plan_nodes_unconditional(&mut wrong_domain, false, false);
        assert!(
            wrong_domain
                .iter()
                .all(|n| n.op_type != OP_GATED_ADD_HC_INJECT)
        );
    }

    #[test]
    fn fuse_mhc_pre_guards_external_and_extra_inputs() {
        let build = |down_out_external: bool, add_bias: bool| -> Vec<NodeDesc> {
            let mut down_inputs = vec![t_ctx("hc_norm"), t_inter("w_down"), t_inter("s_down")];
            if add_bias {
                down_inputs.push(t_empty());
                down_inputs.push(t_empty());
                down_inputs.push(t_ctx("bias"));
            }
            let mut w_down = t_inter("w_down");
            w_down.constant = true;
            let mut s_down = t_inter("s_down");
            s_down.constant = true;
            down_inputs[1] = w_down;
            down_inputs[2] = s_down;

            let mut w_up = t_inter("w_up");
            w_up.constant = true;
            let mut s_up = t_inter("s_up");
            s_up.constant = true;

            vec![
                mk_const_meta("w_down", &[260, 256, 16], UINT8),
                mk_const_meta("s_down", &[260, 256], FP16),
                mk_const_meta("w_up", &[8192, 8, 16], UINT8),
                mk_const_meta("s_up", &[8192, 8], FP16),
                mk_node(
                    "down_mm",
                    "com.microsoft",
                    "MatMulNBits",
                    down_inputs,
                    vec![out_ref("raw260", FP16, down_out_external)],
                    vec![("K", 8192), ("N", 260), ("bits", 4), ("block_size", 32)],
                    vec![],
                    vec![],
                ),
                make_fused_node(
                    "dact".to_string(),
                    OP_HC_DOWN_ACT,
                    vec![t_inter("raw260")],
                    vec![out_ref("down", FP16, false), out_ref("inj", FP16, true)],
                    HashMap::new(),
                    HashMap::new(),
                ),
                mk_node(
                    "up_mm",
                    "com.microsoft",
                    "MatMulNBits",
                    vec![t_inter("down"), w_up, s_up],
                    vec![out_ref("up_raw", FP16, false)],
                    vec![("K", 256), ("N", 8192), ("bits", 4), ("block_size", 32)],
                    vec![],
                    vec![],
                ),
                make_fused_node(
                    "mix".to_string(),
                    OP_HC_PRE_MIX_MEAN,
                    vec![t_ctx("hc_norm"), t_inter("up_raw")],
                    vec![out_ref("mixed", FP16, true)],
                    HashMap::new(),
                    HashMap::new(),
                ),
            ]
        };

        let mut ok = build(false, false);
        fuse_plan_nodes_unconditional(&mut ok, true, false);
        let fused = ok
            .iter()
            .find(|n| n.op_type == OP_MHC_PRE)
            .expect("expected Qwen4MhcPre fusion");
        assert!(matches!(
            fused.compile_shape_safety,
            CompileShapeSafety::ShapeKeyedOnly { .. }
        ));

        let mut ext = build(true, false);
        fuse_plan_nodes_unconditional(&mut ext, true, false);
        assert!(ext.iter().all(|n| n.op_type != OP_MHC_PRE));

        let mut biased = build(false, true);
        fuse_plan_nodes_unconditional(&mut biased, true, false);
        assert!(biased.iter().all(|n| n.op_type != OP_MHC_PRE));
    }

    #[test]
    fn fuse_dflash2_dynconv_rejects_bad_mask_step_and_split() {
        let build =
            |mask_shape: &[i64], slice_step: Option<i64>, split_sizes: &[i64]| -> Vec<NodeDesc> {
                let mut s0_in = vec![t_ctx("x"), t_inter("c0"), t_inter("c1"), t_inter("c0")];
                let mut s1_in = vec![t_ctx("x"), t_inter("c0"), t_inter("cm1"), t_inter("c0")];
                if slice_step.is_some() {
                    s0_in.push(t_inter("step"));
                    s1_in.push(t_inter("step"));
                }
                let mut nodes = vec![
                    mk_const_i64("c0", &[0]),
                    mk_const_i64("c1", &[1]),
                    mk_const_i64("cm1", &[-1]),
                    mk_const_i64("step", &[slice_step.unwrap_or(1)]),
                    mk_const_i64("sh_kp", &[-1, 4, 128]),
                    mk_const_i64("sp_sizes", split_sizes),
                    mk_const_i64("sh_d", &[-1, 128, 1]),
                    mk_const_i64("sh_c", &[-1, 2048]),
                    mk_const_i64("sh_m", mask_shape),
                    mk_const_meta("base0", &[1, 128, 16], FP16),
                    mk_const_meta("base1", &[1, 128, 16], FP16),
                    mk_node(
                        "kp_r",
                        "",
                        "Reshape",
                        vec![t_ctx("kp"), t_inter("sh_kp")],
                        vec![out_ref("kp4", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "kp_sp",
                        "",
                        "Split",
                        vec![t_inter("kp4"), t_inter("sp_sizes")],
                        vec![
                            out_ref("d0_raw", FP16, false),
                            out_ref("d1_raw", FP16, false),
                            out_ref("d2_raw", FP16, false),
                            out_ref("d3_raw", FP16, false),
                        ],
                        vec![("axis", 1)],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "d0_r",
                        "",
                        "Reshape",
                        vec![t_inter("d0_raw"), t_inter("sh_d")],
                        vec![out_ref("d0", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "d1_r",
                        "",
                        "Reshape",
                        vec![t_inter("d1_raw"), t_inter("sh_d")],
                        vec![out_ref("d1", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "a0",
                        "",
                        "Add",
                        vec![t_inter("base0"), t_inter("d0")],
                        vec![out_ref("c0_3d", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "a1",
                        "",
                        "Add",
                        vec![t_inter("base1"), t_inter("d1")],
                        vec![out_ref("c1_3d", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "c0_r",
                        "",
                        "Reshape",
                        vec![t_inter("c0_3d"), t_inter("sh_c")],
                        vec![out_ref("coeff0", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "c1_r",
                        "",
                        "Reshape",
                        vec![t_inter("c1_3d"), t_inter("sh_c")],
                        vec![out_ref("coeff1", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "s0",
                        "",
                        "Slice",
                        s0_in,
                        vec![out_ref("x_head", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "s1",
                        "",
                        "Slice",
                        s1_in,
                        vec![out_ref("x_body", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "cat",
                        "",
                        "Concat",
                        vec![t_inter("x_head"), t_inter("x_body")],
                        vec![out_ref("x_shift", FP16, false)],
                        vec![("axis", 0)],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "m_r",
                        "",
                        "Reshape",
                        vec![t_ctx("mask"), t_inter("sh_m")],
                        vec![out_ref("mask_2d", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "t0",
                        "",
                        "Mul",
                        vec![t_ctx("x"), t_inter("coeff0")],
                        vec![out_ref("term0", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "inner",
                        "",
                        "Mul",
                        vec![t_inter("x_shift"), t_inter("coeff1")],
                        vec![out_ref("inner_out", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "t1",
                        "",
                        "Mul",
                        vec![t_inter("inner_out"), t_inter("mask_2d")],
                        vec![out_ref("term1", FP16, false)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                    mk_node(
                        "out",
                        "",
                        "Add",
                        vec![t_inter("term0"), t_inter("term1")],
                        vec![out_ref("dyn_out", FP16, true)],
                        vec![],
                        vec![],
                        vec![],
                    ),
                ];
                for (i, n) in nodes.iter_mut().enumerate() {
                    n.node_id = i;
                    if matches!(n.op_type.as_str(), "Split" | "Slice") {
                        n.compile_shape_safety = CompileShapeSafety::ShapeKeyedOnly {
                            reason: "Split/Slice are shape-keyed in real plans",
                        };
                    }
                }
                nodes
            };

        // Valid case fuses.
        let mut ok = build(&[-1, 1], Some(1), &[1, 1, 1, 1]);
        fuse_plan_nodes_unconditional(&mut ok, false, false);
        assert!(ok.iter().any(|n| n.op_type == OP_DFLASH2_DYNCONV));

        // 3D [-1, 1, 1] mask must be rejected.
        let mut bad_mask = build(&[-1, 1, 1], None, &[1, 1, 1, 1]);
        fuse_plan_nodes_unconditional(&mut bad_mask, false, false);
        assert!(bad_mask.iter().all(|n| n.op_type != OP_DFLASH2_DYNCONV));

        // Non-unit Slice step must be rejected.
        let mut bad_step = build(&[-1, 1], Some(2), &[1, 1, 1, 1]);
        fuse_plan_nodes_unconditional(&mut bad_step, false, false);
        assert!(bad_step.iter().all(|n| n.op_type != OP_DFLASH2_DYNCONV));

        // Uneven Split sizes must be rejected.
        let mut bad_split = build(&[-1, 1], None, &[2, 1, 1, 0]);
        fuse_plan_nodes_unconditional(&mut bad_split, false, false);
        assert!(bad_split.iter().all(|n| n.op_type != OP_DFLASH2_DYNCONV));
    }

    #[test]
    fn is_qwen4_nax_qmoe_validates_weight_shapes_and_attrs() {
        let build = |fc1_shape: &[i64], sparse_mixer: i64| -> Vec<NodeDesc> {
            let mut fc1_w = t_inter("fc1_w");
            fc1_w.constant = true;
            let mut fc1_s = t_inter("fc1_s");
            fc1_s.constant = true;
            let mut fc2_w = t_inter("fc2_w");
            fc2_w.constant = true;
            let mut fc2_s = t_inter("fc2_s");
            fc2_s.constant = true;
            vec![
                mk_const_meta("fc1_w", fc1_shape, UINT8),
                mk_const_meta("fc1_s", &[256, 1024, 64], FP16),
                mk_const_meta("fc2_w", &[256, 2048, 256], UINT8),
                mk_const_meta("fc2_s", &[256, 2048, 16], FP16),
                mk_node(
                    "qmoe",
                    "com.microsoft",
                    "QMoE",
                    vec![
                        t_ctx("x"),
                        t_ctx("router"),
                        fc1_w,
                        fc1_s,
                        t_empty(),
                        fc2_w,
                        fc2_s,
                    ],
                    vec![out_ref("qmoe_out", FP16, true)],
                    vec![
                        ("k", 8),
                        ("expert_weight_bits", 4),
                        ("block_size", 32),
                        ("swiglu_fusion", 1),
                        ("use_sparse_mixer", sparse_mixer),
                    ],
                    vec![("activation_alpha", 1.0), ("activation_beta", 0.0)],
                    vec![("activation_type", "swiglu")],
                ),
            ]
        };

        let ok = build(&[256, 1024, 1024], 0);
        let g_ok = GraphIndex::build(&ok);
        assert!(is_qwen4_nax_qmoe(&g_ok, &ok[4]));

        // Wrong fc1_w shape must be rejected.
        let bad_shape = build(&[128, 1024, 1024], 0);
        let g_bad = GraphIndex::build(&bad_shape);
        assert!(!is_qwen4_nax_qmoe(&g_bad, &bad_shape[4]));

        // use_sparse_mixer=1 must be rejected.
        let bad_mixer = build(&[256, 1024, 1024], 1);
        let g_mixer = GraphIndex::build(&bad_mixer);
        assert!(!is_qwen4_nax_qmoe(&g_mixer, &bad_mixer[4]));

        // Non-FP16 scales must be rejected.
        let mut bad_scale_dtype = build(&[256, 1024, 1024], 0);
        bad_scale_dtype[1] = mk_const_meta("fc1_s", &[256, 1024, 64], FP32);
        let g_bad_scale = GraphIndex::build(&bad_scale_dtype);
        assert!(!is_qwen4_nax_qmoe(&g_bad_scale, &bad_scale_dtype[4]));

        // Non-int quant_type must be rejected.
        let mut bad_qtype = build(&[256, 1024, 1024], 0);
        bad_qtype[4]
            .strings
            .insert("quant_type".to_string(), "fp4".to_string());
        let g_bad_qtype = GraphIndex::build(&bad_qtype);
        assert!(!is_qwen4_nax_qmoe(&g_bad_qtype, &bad_qtype[4]));

        // Missing weight/scale metadata must fail closed.
        let mut missing_meta = build(&[256, 1024, 1024], 0);
        missing_meta.remove(0);
        let g_missing = GraphIndex::build(&missing_meta);
        assert!(!is_qwen4_nax_qmoe(&g_missing, &missing_meta[3]));
    }

    #[test]
    fn all_qwen4_ops_are_shape_keyed_only() {
        let all_ops = [
            OP_HC_NORM,
            OP_HC_DOWN_ACT,
            OP_HC_PRE_MIX_MEAN,
            OP_MHC_PRE,
            OP_HC_INJECT,
            OP_HC_INJECT_AND_NORM,
            OP_GATED_ADD_HC_INJECT,
            OP_GATED_ADD_HC_INJECT_AND_NORM,
            OP_MOE_BLOCK,
            OP_MOE_BLOCK_AND_NORM,
            OP_SIGMOID_MUL,
            OP_SPLIT_SWIGLU,
            OP_DFLASH2_DYNCONV,
        ];
        for op in all_ops {
            assert!(
                matches!(
                    fused_op_shape_safety(op),
                    CompileShapeSafety::ShapeKeyedOnly { .. }
                ),
                "{op} must be ShapeKeyedOnly"
            );
        }
    }

    #[test]
    fn std_int4_matmulnbits_fails_closed_without_metadata() {
        let mut w = t_ctx("w");
        w.constant = true;
        let mut s = t_ctx("s");
        s.constant = true;
        let nodes = vec![mk_node(
            "mm",
            "com.microsoft",
            "MatMulNBits",
            vec![t_ctx("x"), w, s],
            vec![out_ref("y", FP16, true)],
            vec![("K", 2048), ("N", 256), ("bits", 4), ("block_size", 32)],
            vec![],
            vec![],
        )];
        let g = GraphIndex::build(&nodes);
        assert!(!is_std_int4_matmulnbits(&g, &nodes[0], 2048, 256));
    }

    #[test]
    fn row_preserving_reshape_checks_shape_and_allowzero() {
        let run = |shape: Option<&[i64]>, allowzero: i64, expected_last: i64| -> bool {
            let mut nodes = Vec::new();
            let shape_ref = if let Some(dims) = shape {
                nodes.push(mk_const_i64("sh", dims));
                t_inter("sh")
            } else {
                t_ctx("dyn_sh")
            };
            let idx = nodes.len();
            nodes.push(mk_node(
                "r",
                "",
                "Reshape",
                vec![t_ctx("x"), shape_ref],
                vec![out_ref("y", FP16, false)],
                vec![("allowzero", allowzero)],
                vec![],
                vec![],
            ));
            let g = GraphIndex::build(&nodes);
            is_row_preserving_reshape(&g, &nodes[idx], expected_last)
        };

        assert!(run(Some(&[-1, 2048]), 0, 2048));
        assert!(run(Some(&[1, -1, 256]), 0, 256));
        assert!(run(Some(&[1, 1, -1, 2048]), 0, 2048));
        assert!(!run(Some(&[2, -1, 2048]), 0, 2048));
        assert!(!run(Some(&[-1, 512]), 0, 2048));
        assert!(!run(Some(&[0, 2048]), 0, 2048));
        assert!(!run(Some(&[-1, 2048]), 1, 2048));
        assert!(!run(None, 0, 2048));
    }

    #[test]
    fn qwen4_hc_and_dynconv_fallbacks_and_2d_outputs() {
        // Exercise CPU fallback on HC norm, down_act, pre_mix_mean, broadcast hc_inject,
        // and dynconv, plus 3D->2D GPU output shape parity.
        let cpu_stream = Stream::new_default_cpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            cpu_stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );

        let mut seed = 0x55aa_1234_9876_fedcu64;
        let rand_f16 = |seed: &mut u64, len: usize, scale: f32| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    let v = (((next_u32(seed) % 21) as f32) - 10.0) * 0.1 * scale;
                    half::f16::from_f32(v).to_bits()
                })
                .collect()
        };

        // 1. CPU fallback for hc_norm with 3D [1, 2, 8192] produces 2D [2, 8192].
        let streams_3d = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2 * 8192, 0.5).as_ptr().cast(),
            &[1, 2, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let scale = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2048, 1.0).as_ptr().cast(),
            &[2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let weight = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 8192, 1.0).as_ptr().cast(),
            &[8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        ctx.bind(&out_ref("s3d", FP16, false), streams_3d);
        ctx.bind(&out_ref("sc", FP16, false), scale);
        ctx.bind(&out_ref("wt", FP16, false), weight);
        let hc_norm_node = make_fused_node(
            "hc_norm_cpu".to_string(),
            OP_HC_NORM,
            vec![t_inter("s3d"), t_inter("sc"), t_inter("wt")],
            vec![out_ref("hc_out", FP16, false)],
            HashMap::new(),
            HashMap::from([("epsilon".to_string(), 1e-6f32)]),
        );
        handle_hc_norm(&mut ctx, &hc_norm_node).unwrap();
        let hc_out = ctx.resolve(&t_inter("hc_out")).unwrap();
        assert_eq!(ctx.shape_of(hc_out), vec![2, 8192]);
        let hc_bits = eval_to_f16_bits(hc_out, 2 * 8192);
        assert!(hc_bits.iter().all(|&b| half::f16::from_bits(b).is_finite()));

        // 2. Broadcast streams [1, 8192] with T=2 block_out [2, 2048] & inject_w [2, 4]
        // must fall back cleanly instead of failing Metal shape checks.
        let bcast_streams = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 8192, 0.5).as_ptr().cast(),
            &[1, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let block_out = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2 * 2048, 0.5).as_ptr().cast(),
            &[2, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let inject_w = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2 * 4, 0.5).as_ptr().cast(),
            &[2, 4],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        ctx.bind(&out_ref("bs", FP16, false), bcast_streams);
        ctx.bind(&out_ref("bo", FP16, false), block_out);
        ctx.bind(&out_ref("iw", FP16, false), inject_w);
        let inj_node = make_fused_node(
            "hc_inj_bcast".to_string(),
            OP_HC_INJECT,
            vec![t_inter("bs"), t_inter("bo"), t_inter("iw")],
            vec![out_ref("inj_out", FP16, false)],
            HashMap::new(),
            HashMap::new(),
        );
        handle_hc_inject(&mut ctx, &inj_node).unwrap();
        let inj_out = ctx.resolve(&t_inter("inj_out")).unwrap();
        assert_eq!(ctx.shape_of(inj_out), vec![2, 8192]);
        let inj_bits = eval_to_f16_bits(inj_out, 2 * 8192);
        assert!(
            inj_bits
                .iter()
                .all(|&b| half::f16::from_bits(b).is_finite())
        );

        // 3. Dflash2DynConv on CPU stream with 3D [1, 3, 2048] x and [3, 1] mask.
        let x_dc = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 3 * 2048, 0.5).as_ptr().cast(),
            &[1, 3, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let kp_dc = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 3 * 512, 0.5).as_ptr().cast(),
            &[3, 512],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let b0_dc = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2048, 0.5).as_ptr().cast(),
            &[1, 128, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let b1_dc = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2048, 0.5).as_ptr().cast(),
            &[1, 128, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let m_dc = ctx.keep(Array::from_data(
            [0.0f32, 1.0, 1.0]
                .map(|v| half::f16::from_f32(v).to_bits())
                .as_ptr()
                .cast(),
            &[3, 1],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        ctx.bind(&out_ref("x_dc", FP16, false), x_dc);
        ctx.bind(&out_ref("kp_dc", FP16, false), kp_dc);
        ctx.bind(&out_ref("b0_dc", FP16, false), b0_dc);
        ctx.bind(&out_ref("b1_dc", FP16, false), b1_dc);
        ctx.bind(&out_ref("m_dc", FP16, false), m_dc);
        let dc_node = make_fused_node(
            "dc_cpu".to_string(),
            OP_DFLASH2_DYNCONV,
            vec![
                t_inter("x_dc"),
                t_inter("kp_dc"),
                t_inter("b0_dc"),
                t_inter("b1_dc"),
                t_inter("m_dc"),
            ],
            vec![out_ref("dc_out", FP16, false)],
            HashMap::from([("delta_pair".to_string(), 0i64)]),
            HashMap::new(),
        );
        handle_dflash2_dynconv(&mut ctx, &dc_node).unwrap();
        let dc_out = ctx.resolve(&t_inter("dc_out")).unwrap();
        assert_eq!(ctx.shape_of(dc_out), vec![1, 3, 2048]);
        let dc_bits = eval_to_f16_bits(dc_out, 3 * 2048);
        assert!(dc_bits.iter().all(|&b| half::f16::from_bits(b).is_finite()));
    }

    #[test]
    fn matmulnbits_qmm_std_int4_handles_fp16_scale_overflow() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        // Scale 9000.0 is finite in FP16, but -8.0 * 9000.0 = -72000.0 overflows FP16.
        // Weight nibble 8 represents signed 0 (8 - 8 = 0), so output must be finite 0.0, not NaN.
        let x_bits = [half::f16::from_f32(1.0).to_bits(); 32];
        let w_words = [0x8888_8888u32; 4]; // 32 nibbles all equal to 8
        let s_bits = [half::f16::from_f32(9000.0).to_bits(); 1];
        let x = ctx.keep(Array::from_data(
            x_bits.as_ptr().cast(),
            &[1, 32],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let w = ctx.keep(Array::from_data(
            w_words.as_ptr().cast(),
            &[1, 4],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s = ctx.keep(Array::from_data(
            s_bits.as_ptr().cast(),
            &[1, 1],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let s_ref = t_inter("overflow_scales");
        let y =
            crate::ops::quant::matmulnbits_qmm_std_int4(&mut ctx, x, w, s, &s_ref, 1, 1).unwrap();
        let y_bits = eval_to_f16_bits(y, 1);
        let val = half::f16::from_bits(y_bits[0]).to_f32();
        assert!(val.is_finite(), "expected finite result, got {val}");
        assert!(val.abs() < 1e-2, "expected ~0.0, got {val}");
    }

    fn make_init_ref(
        name: &str,
        bytes: Vec<u8>,
        dtype: ort::ONNXTensorElementDataType,
        shape: Vec<i64>,
    ) -> TensorRef {
        let count: usize = shape.iter().map(|&d| d as usize).product();
        let owned = std::sync::Arc::new(crate::host_bytes::HostBytes::from(bytes));
        let data = owned.as_ptr().cast();
        TensorRef {
            name: name.to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            constant: true,
            shape_const: false,
            init: Some(crate::engine::InitData {
                data,
                dtype,
                shape,
                count,
                owned: Some(owned),
            }),
        }
    }

    #[test]
    fn dce_pure_nodes_preserves_packed_grouped_matmul_reshape_for_regional_schedule() {
        let mut decode = mk_node(
            "decode",
            "",
            "DequantizePacked",
            vec![t_ctx("packed")],
            vec![out_ref("decoded", FP32, false)],
            vec![],
            vec![],
            vec![("format", "gguf:q4_k")],
        );
        decode.since_version = 29;
        decode.int_arrays.insert("shape".into(), vec![2, 4, 256]);
        decode.compile_shape_safety = CompileShapeSafety::Shapeless;

        let mut shape_c = mk_const_i64("w_shape", &[2, 4, 256]);
        shape_c.since_version = 29;
        shape_c.compile_shape_safety = CompileShapeSafety::Shapeless;

        let mut reshape = mk_node(
            "w_reshape",
            "",
            "Reshape",
            vec![t_inter("decoded"), t_inter("w_shape")],
            vec![out_ref("view", FP32, false)],
            vec![("allowzero", 1)],
            vec![],
            vec![],
        );
        reshape.since_version = 29;
        reshape.compile_shape_safety = CompileShapeSafety::Shapeless;

        let mut id_in = mk_node(
            "id_in",
            "",
            "Identity",
            vec![t_ctx("input")],
            vec![out_ref("x", FP32, false)],
            vec![],
            vec![],
            vec![],
        );
        id_in.since_version = 29;
        id_in.compile_shape_safety = CompileShapeSafety::Shapeless;

        let mut grouped = mk_node(
            "gmm",
            "",
            "GroupedMatMul",
            vec![t_inter("x"), t_inter("view"), t_ctx("indices")],
            vec![out_ref("y", FP32, false)],
            vec![("transB", 1)],
            vec![],
            vec![],
        );
        grouped.since_version = 29;
        grouped.compile_shape_safety = CompileShapeSafety::Shapeless;

        let mut id_out = mk_node(
            "id_out",
            "",
            "Identity",
            vec![t_inter("y")],
            vec![out_ref("result", FP32, true)],
            vec![],
            vec![],
            vec![],
        );
        id_out.since_version = 29;
        id_out.compile_shape_safety = CompileShapeSafety::Shapeless;

        // Trigger a real fusion (Sigmoid + Mul -> Qwen4SigmoidMul) so `dce_pure_nodes` executes.
        let sig = mk_node(
            "sig",
            "",
            "Sigmoid",
            vec![t_ctx("gate_in")],
            vec![out_ref("sig_out", FP16, false)],
            vec![],
            vec![],
            vec![],
        );
        let mul = mk_node(
            "mul",
            "",
            "Mul",
            vec![t_ctx("val_in"), t_inter("sig_out")],
            vec![out_ref("gated_out", FP16, true)],
            vec![],
            vec![],
            vec![],
        );

        let mut nodes = vec![id_in, decode, shape_c, reshape, grouped, id_out, sig, mul];
        crate::ops::packed::recognize(&mut nodes, &HashSet::new()).unwrap();
        assert!(
            nodes
                .iter()
                .find(|n| n.op_type == "GroupedMatMul")
                .unwrap()
                .packed_weight
                .is_some(),
            "expected GroupedMatMul to recognize packed weight"
        );

        fuse_plan_nodes_unconditional(&mut nodes, false, false);

        assert!(
            nodes.iter().any(|n| n.op_type == OP_SIGMOID_MUL),
            "expected trigger fusion to run"
        );
        assert!(
            nodes
                .iter()
                .any(|n| n.op_type == "Reshape" && n.outputs[0].name == "view"),
            "dce_pure_nodes must keep Reshape feeding packed GroupedMatMul inputs[1]"
        );
        assert!(
            nodes
                .iter()
                .any(|n| n.op_type == "Constant" && n.outputs[0].name == "w_shape"),
            "dce_pure_nodes must keep shape Constant feeding packed GroupedMatMul Reshape"
        );

        let schedule = crate::regional::Schedule::build_for_test(&nodes)
            .expect("regional::Schedule::build_for_test must succeed after Qwen4 fusion + DCE");
        let captured = schedule.captured_outputs();
        assert!(captured.contains(&"result"));
        assert!(!captured.contains(&"decoded") && !captured.contains(&"view"));
    }

    #[test]
    fn qwen4_mhc_pre_fp32_post_group_scale_cancellation() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
            return;
        }
        // Codes (+5, +2, -7) with scale 1025.0 cancel to exact 0.0 in FP32 post-group scaling,
        // whereas FP16 pre-scaling rounds 1025*5=5125->5124 and 1025*(-7)=-7175->-7176 (sum=-2.0).
        // Unsigned nibbles: 8+5=13 (0xD), 8+2=10 (0xA), 8-7=1 (0x1), rest 8 (0x8).
        let cancel_word: u32 = 0x8888_81AD;
        let zero_word: u32 = 0x8888_8888;
        let plus1_word: u32 = 0x8888_8889;
        let s1025 = half::f16::from_f32(1025.0).to_bits();
        let s1 = half::f16::from_f32(1.0).to_bits();
        let one_f16 = half::f16::from_f32(1.0).to_bits();

        // Case A: mhc_down cancellation -> raw260 == 0 -> inject_w == sigmoid(0) == 0.5
        let hn_bits = vec![one_f16; 8192];
        let mut w_down_u32 = vec![zero_word; 260 * 1024];
        for r in 0..260 {
            w_down_u32[r * 1024] = cancel_word;
        }
        let s_down_u16 = vec![s1025; 260 * 256];
        let w_up_u32 = vec![zero_word; 8192 * 32];
        let s_up_u16 = vec![s1; 8192 * 8];

        let hn = ctx.keep(Array::from_data(
            hn_bits.as_ptr().cast(),
            &[1, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let w_down = ctx.keep(Array::from_data(
            w_down_u32.as_ptr().cast(),
            &[260, 1024],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_down = ctx.keep(Array::from_data(
            s_down_u16.as_ptr().cast(),
            &[260, 256],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let w_up = ctx.keep(Array::from_data(
            w_up_u32.as_ptr().cast(),
            &[8192, 32],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_up = ctx.keep(Array::from_data(
            s_up_u16.as_ptr().cast(),
            &[8192, 8],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let mut err = [0 as c_char; 256];
        let null_arr = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let mut out_mix = null_arr;
        let mut out_inj = null_arr;
        let rc = unsafe {
            onnxrt_mlx_qwen4_mhc_pre(
                &mut out_mix,
                &mut out_inj,
                hn,
                w_down,
                s_down,
                w_up,
                s_up,
                0,
                null_arr,
                null_arr,
                stream.as_raw(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0, "Case A failed: {}", c_err_string(&err));
        let out_inj = ctx.keep(Array::from_raw(out_inj));
        let _out_mix = ctx.keep(Array::from_raw(out_mix));
        let inj_bits = eval_to_f16_bits(out_inj, 4);
        for (i, &b) in inj_bits.iter().enumerate() {
            let v = half::f16::from_bits(b).to_f32();
            assert!(
                (v - 1.0).abs() < 1e-3,
                "mhc_down cancellation failed at inj[{i}]: got {v}, expected 1.0 (2*sigmoid(0))"
            );
        }

        // Case B: nonzero constant down[0..256] = silu(1.0) feeds mhc_up with (+5,+2,-7)*1025
        // -> up_raw == 0 -> sigmoid(0) == 0.5 -> mixed == mean(0.5 * 1.0) == 0.5.
        let mut w_down_b = vec![zero_word; 260 * 1024];
        for r in 0..256 {
            w_down_b[r * 1024] = plus1_word;
        }
        let s_down_b = vec![s1; 260 * 256];
        let mut w_up_b = vec![zero_word; 8192 * 32];
        for r in 0..8192 {
            w_up_b[r * 32] = cancel_word;
        }
        let s_up_b = vec![s1025; 8192 * 8];
        let w_down = ctx.keep(Array::from_data(
            w_down_b.as_ptr().cast(),
            &[260, 1024],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_down = ctx.keep(Array::from_data(
            s_down_b.as_ptr().cast(),
            &[260, 256],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let w_up = ctx.keep(Array::from_data(
            w_up_b.as_ptr().cast(),
            &[8192, 32],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_up = ctx.keep(Array::from_data(
            s_up_b.as_ptr().cast(),
            &[8192, 8],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let mut out_mix = null_arr;
        let mut out_inj = null_arr;
        let rc = unsafe {
            onnxrt_mlx_qwen4_mhc_pre(
                &mut out_mix,
                &mut out_inj,
                hn,
                w_down,
                s_down,
                w_up,
                s_up,
                0x1, // s_down=1.0 (prescale-safe), s_up=1025.0 (must stay FP32 post-scale)
                null_arr,
                null_arr,
                stream.as_raw(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0, "Case B failed: {}", c_err_string(&err));
        let out_mix = ctx.keep(Array::from_raw(out_mix));
        let _out_inj = ctx.keep(Array::from_raw(out_inj));
        let mix_bits = eval_to_f16_bits(out_mix, 2048);
        for (i, &b) in mix_bits.iter().enumerate() {
            let v = half::f16::from_bits(b).to_f32();
            assert!(
                (v - 0.5).abs() < 1e-3,
                "mhc_up cancellation failed at mix[{i}]: got {v}, expected 0.5"
            );
        }
    }

    #[test]
    fn qwen4_moe_block_fp32_post_group_scale_cancellation() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
            return;
        }
        let cancel_word: u32 = 0x8888_81AD; // (+5, +2, -7, 0...)
        let zero_word: u32 = 0x8888_8888;
        let plus1_word: u32 = 0x8888_8889; // (+1, 0...)
        let s1025 = half::f16::from_f32(1025.0).to_bits();
        let s1 = half::f16::from_f32(1.0).to_bits();
        let one_f16 = half::f16::from_f32(1.0).to_bits();
        let zero_f16 = half::f16::from_f32(0.0).to_bits();

        // Expert weights: expert 0 produces +silu(1.0) on channel 0; experts 1..255 produce 0.
        let mut fc1_u32 = vec![zero_word; 256 * 1024 * 256];
        // Expert 0, gate row 0 and up row 1 (interleaved) have +1 on k=0 -> gate=1, up=1 -> act[0]=silu(1).
        fc1_u32[0] = plus1_word;
        fc1_u32[256] = plus1_word;
        let fc1_s_u16 = vec![s1; 256 * 1024 * 64];
        let mut fc2_u32 = vec![zero_word; 256 * 2048 * 64];
        // Expert 0, output row 0 has +1 on k=0 -> expert 0 output[0] = silu(1.0).
        fc2_u32[0] = plus1_word;
        let fc2_s_u16 = vec![s1; 256 * 2048 * 16];

        let fc1_w = ctx.keep(Array::from_data(
            fc1_u32.as_ptr().cast(),
            &[256, 1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let fc1_s = ctx.keep(Array::from_data(
            fc1_s_u16.as_ptr().cast(),
            &[256, 1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let fc2_w = ctx.keep(Array::from_data(
            fc2_u32.as_ptr().cast(),
            &[256, 2048, 64],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let fc2_s = ctx.keep(Array::from_data(
            fc2_s_u16.as_ptr().cast(),
            &[256, 2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        // 1) Test sh_gu (gate & up) + router cancellation at both M=1 (m8) and M=9 (m16):
        //    - sh_gu has (+5,+2,-7)*1025 on all rows -> sh_act == 0 -> sh_dn == 0
        //      (FP16 pre-scale yields sh_gu=-2 -> silu(-2)*(-2) = +0.477 != 0!)
        //    - router row 0 has +1*1 -> logit 1.0; rows 1..255 have (+5,+2,-7)*1025 -> logit 0.0
        //      (FP16 pre-scale yields rows 1..255 logit -2.0 -> softmax w0 = 0.742 instead of 0.280!)
        let mut sh_gu_u32 = vec![zero_word; 1024 * 256];
        for r in 0..1024 {
            sh_gu_u32[r * 256] = cancel_word;
        }
        let sh_gu_s_u16 = vec![s1025; 1024 * 64];
        let mut sh_dn_u32 = vec![zero_word; 2048 * 64];
        // Make sh_dn row 1 sensitive to sh_act[0] (+1) so any sh_gu non-zero leaks to channel 1.
        sh_dn_u32[64] = plus1_word;
        let sh_dn_s_u16 = vec![s1; 2048 * 16];
        let sh_gate_u32 = vec![zero_word; 256];
        let sh_gate_s_u16 = [s1; 64];
        let mut router_u32 = vec![zero_word; 256 * 256];
        router_u32[0] = plus1_word;
        for r in 1..256 {
            router_u32[r * 256] = cancel_word;
        }
        let mut router_s_u16 = vec![s1025; 256 * 64];
        router_s_u16[..64].fill(s1);

        let sh_gu_w = ctx.keep(Array::from_data(
            sh_gu_u32.as_ptr().cast(),
            &[1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gu_s = ctx.keep(Array::from_data(
            sh_gu_s_u16.as_ptr().cast(),
            &[1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_dn_w = ctx.keep(Array::from_data(
            sh_dn_u32.as_ptr().cast(),
            &[2048, 64],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_dn_s = ctx.keep(Array::from_data(
            sh_dn_s_u16.as_ptr().cast(),
            &[2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_gate_w = ctx.keep(Array::from_data(
            sh_gate_u32.as_ptr().cast(),
            &[1, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gate_s = ctx.keep(Array::from_data(
            sh_gate_s_u16.as_ptr().cast(),
            &[1, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let router_w = ctx.keep(Array::from_data(
            router_u32.as_ptr().cast(),
            &[256, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let router_s = ctx.keep(Array::from_data(
            router_s_u16.as_ptr().cast(),
            &[256, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        let null_arr = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let silu1 = 1.0f32 / (1.0f32 + (-1.0f32).exp());
        let expected_w0 = 1.0f32.exp() / (1.0f32.exp() + 7.0f32);
        let expected_ch0 = expected_w0 * silu1;
        let mut err = [0 as c_char; 256];

        for &m in &[1i32, 9i32] {
            let x_bits = vec![one_f16; (m as usize) * 2048];
            let st_bits = vec![zero_f16; (m as usize) * 8192];
            let iw_bits = vec![one_f16; (m as usize) * 4];
            let x = ctx.keep(Array::from_data(
                x_bits.as_ptr().cast(),
                &[m, 2048],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let streams = ctx.keep(Array::from_data(
                st_bits.as_ptr().cast(),
                &[m, 8192],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let inject_w = ctx.keep(Array::from_data(
                iw_bits.as_ptr().cast(),
                &[m, 4],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let mut r0 = null_arr;
            let mut r1 = null_arr;
            let rc = unsafe {
                onnxrt_mlx_qwen4_moe_block(
                    &mut r0,
                    &mut r1,
                    x,
                    streams,
                    inject_w,
                    sh_gu_w,
                    sh_gu_s,
                    sh_dn_w,
                    sh_dn_s,
                    sh_gate_w,
                    sh_gate_s,
                    router_w,
                    router_s,
                    fc1_w,
                    fc1_s,
                    fc2_w,
                    fc2_s,
                    null_arr,
                    null_arr,
                    0,
                    1e-5,
                    0,
                    null_arr,
                    null_arr,
                    null_arr,
                    null_arr,
                    null_arr,
                    stream.as_raw(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(rc, 0, "MoE cancel M={m} failed: {}", c_err_string(&err));
            let out = ctx.keep(Array::from_raw(r0));
            let bits = eval_to_f16_bits(out, (m as usize) * 8192);
            let ch0 = half::f16::from_bits(bits[0]).to_f32();
            let ch1 = half::f16::from_bits(bits[1]).to_f32();
            assert!(
                (ch0 - expected_ch0).abs() < 2e-3,
                "router cancellation M={m}: ch0={ch0}, expected {expected_ch0}"
            );
            assert!(
                ch1.abs() < 1e-3,
                "sh_gu cancellation M={m}: ch1={ch1}, expected 0.0"
            );
        }

        // 2) Test shared_expert_gate cancellation:
        //    sh_gu gate[0]=1, up[0]=1 -> sh_act[0]=silu(1); sh_dn[1,0]=1 -> sh_dn[1]=silu(1);
        //    sh_gate has (+5,+2,-7)*1025 -> gate_raw == 0 -> sigmoid(0) == 0.5 -> ch1 == 0.5*silu(1)
        //    (FP16 pre-scale gives sigmoid(-2)*silu(1) = 0.087 instead of 0.366!).
        let mut sh_gu_b = vec![zero_word; 1024 * 256];
        sh_gu_b[0] = plus1_word;
        sh_gu_b[512 * 256] = plus1_word;
        let sh_gu_s_b = vec![s1; 1024 * 64];
        let mut sh_gate_b = vec![zero_word; 256];
        sh_gate_b[0] = cancel_word;
        let sh_gate_s_b = [s1025; 64];
        let sh_gu_w_b = ctx.keep(Array::from_data(
            sh_gu_b.as_ptr().cast(),
            &[1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gu_s_b = ctx.keep(Array::from_data(
            sh_gu_s_b.as_ptr().cast(),
            &[1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_gate_w_b = ctx.keep(Array::from_data(
            sh_gate_b.as_ptr().cast(),
            &[1, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gate_s_b = ctx.keep(Array::from_data(
            sh_gate_s_b.as_ptr().cast(),
            &[1, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let x = ctx.keep(Array::from_data(
            vec![one_f16; 2048].as_ptr().cast(),
            &[1, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let streams = ctx.keep(Array::from_data(
            vec![zero_f16; 8192].as_ptr().cast(),
            &[1, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let inject_w = ctx.keep(Array::from_data(
            vec![one_f16; 4].as_ptr().cast(),
            &[1, 4],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let mut r0 = null_arr;
        let mut r1 = null_arr;
        let rc = unsafe {
            onnxrt_mlx_qwen4_moe_block(
                &mut r0,
                &mut r1,
                x,
                streams,
                inject_w,
                sh_gu_w_b,
                sh_gu_s_b,
                sh_dn_w,
                sh_dn_s,
                sh_gate_w_b,
                sh_gate_s_b,
                router_w,
                router_s,
                fc1_w,
                fc1_s,
                fc2_w,
                fc2_s,
                null_arr,
                null_arr,
                0,
                1e-5,
                0,
                null_arr,
                null_arr,
                null_arr,
                null_arr,
                null_arr,
                stream.as_raw(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0, "sh_gate cancel failed: {}", c_err_string(&err));
        let out = ctx.keep(Array::from_raw(r0));
        let bits = eval_to_f16_bits(out, 8192);
        let ch1 = half::f16::from_bits(bits[1]).to_f32();
        let expected_ch1 = 0.5f32 * silu1;
        assert!(
            (ch1 - expected_ch1).abs() < 2e-3,
            "shared_expert_gate cancellation failed: ch1={ch1}, expected {expected_ch1}"
        );
    }

    #[test]
    fn handle_mhc_pre_m1_m16_m17_and_cpu_fallback_parity() {
        let mut seed = 0x91e2_83d4_75c6_67b8u64;
        let w_down_bytes: Vec<u8> = (0..260 * 256 * 16)
            .map(|_| (next_u32(&mut seed) & 0xFF) as u8)
            .collect();
        let s_down_u16: Vec<u16> = (0..260 * 256)
            .map(|_| {
                half::f16::from_f32(((next_u32(&mut seed) % 15) as f32 + 1.0) * 0.005).to_bits()
            })
            .collect();
        let s_down_bytes: Vec<u8> = s_down_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_up_bytes: Vec<u8> = (0..8192 * 8 * 16)
            .map(|_| (next_u32(&mut seed) & 0xFF) as u8)
            .collect();
        let s_up_u16: Vec<u16> = (0..8192 * 8)
            .map(|_| {
                half::f16::from_f32(((next_u32(&mut seed) % 15) as f32 + 1.0) * 0.005).to_bits()
            })
            .collect();
        let s_up_bytes: Vec<u8> = s_up_u16.iter().flat_map(|v| v.to_le_bytes()).collect();

        let w_down_ref = make_init_ref("wd", w_down_bytes, UINT8, vec![260, 256, 16]);
        let s_down_ref = make_init_ref("sd", s_down_bytes, FP16, vec![260, 256]);
        let w_up_ref = make_init_ref("wu", w_up_bytes, UINT8, vec![8192, 8, 16]);
        let s_up_ref = make_init_ref("su", s_up_bytes, FP16, vec![8192, 8]);

        for &(use_gpu, m) in &[
            (true, 1usize),
            (true, 16usize),
            (true, 17usize),
            (false, 1usize),
        ] {
            let stream = if use_gpu {
                Stream::new_default_gpu()
            } else {
                Stream::new_default_cpu()
            };
            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let hn_u16: Vec<u16> = (0..m * 8192)
                .map(|_| {
                    half::f16::from_f32(((next_u32(&mut seed) % 21) as f32 - 10.0) * 0.1).to_bits()
                })
                .collect();
            let hn = ctx.keep(Array::from_data(
                hn_u16.as_ptr().cast(),
                &[1, m as i32, 8192],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            ctx.bind(&out_ref("hn", FP16, false), hn);

            let node = make_fused_node(
                format!("mhc_pre_{use_gpu}_{m}"),
                OP_MHC_PRE,
                vec![
                    t_inter("hn"),
                    w_down_ref.clone(),
                    s_down_ref.clone(),
                    w_up_ref.clone(),
                    s_up_ref.clone(),
                ],
                vec![out_ref("mixed", FP16, false), out_ref("inj", FP16, false)],
                HashMap::new(),
                HashMap::new(),
            );
            handle_mhc_pre(&mut ctx, &node).unwrap();
            let got_mix = ctx.resolve(&t_inter("mixed")).unwrap();
            let got_inj = ctx.resolve(&t_inter("inj")).unwrap();

            // Unfused reference on the same stream.
            let hn2 = ctx.reshape(hn, &[m as i32, 8192]).unwrap();
            let wd =
                crate::ops::quant::matmulnbits_repack_ref(&mut ctx, &w_down_ref, 260, 8192, 32, 4)
                    .unwrap();
            let sd =
                crate::ops::quant::matmulnbits_scales_ref(&mut ctx, &s_down_ref, 260, 256).unwrap();
            let wu =
                crate::ops::quant::matmulnbits_repack_ref(&mut ctx, &w_up_ref, 8192, 256, 32, 4)
                    .unwrap();
            let su =
                crate::ops::quant::matmulnbits_scales_ref(&mut ctx, &s_up_ref, 8192, 8).unwrap();
            let raw260_2d = crate::ops::quant::matmulnbits_qmm_std_int4(
                &mut ctx,
                hn2,
                wd,
                sd,
                &s_down_ref,
                260,
                256,
            )
            .unwrap();
            let raw260 = ctx.reshape(raw260_2d, &[1, m as i32, 260]).unwrap();
            let (down, ref_inj) = unfused_hc_down_act(&mut ctx, raw260).unwrap();
            let down2 = ctx.reshape(down, &[m as i32, 256]).unwrap();
            let up_2d = crate::ops::quant::matmulnbits_qmm_std_int4(
                &mut ctx, down2, wu, su, &s_up_ref, 8192, 8,
            )
            .unwrap();
            let up = ctx.reshape(up_2d, &[1, m as i32, 8192]).unwrap();
            let ref_mix = unfused_hc_pre_mix_mean(&mut ctx, hn, up).unwrap();

            assert_eq!(ctx.shape_of(got_mix), ctx.shape_of(ref_mix));
            assert_eq!(ctx.shape_of(got_inj), ctx.shape_of(ref_inj));
            let got_mix_bits = eval_to_f16_bits(got_mix, m * 2048);
            let ref_mix_bits = eval_to_f16_bits(ref_mix, m * 2048);
            let got_inj_bits = eval_to_f16_bits(got_inj, m * 4);
            let ref_inj_bits = eval_to_f16_bits(ref_inj, m * 4);
            assert_f16_close(
                &ref_mix_bits,
                &got_mix_bits,
                0.02,
                &format!("handle_mhc_pre mix gpu={use_gpu} M={m}"),
            );
            assert_f16_close(
                &ref_inj_bits,
                &got_inj_bits,
                0.02,
                &format!("handle_mhc_pre inj gpu={use_gpu} M={m}"),
            );
        }
    }

    #[test]
    fn handle_moe_block_impl_fallback_and_bias_rejection() {
        // Part 1: Verify `is_qwen4_nax_qmoe` rejects QMoE bias inputs (slots 4 and 7).
        let mut fc1_w_r = t_inter("fc1_w");
        fc1_w_r.constant = true;
        let mut fc1_s_r = t_inter("fc1_s");
        fc1_s_r.constant = true;
        let mut fc2_w_r = t_inter("fc2_w");
        fc2_w_r.constant = true;
        let mut fc2_s_r = t_inter("fc2_s");
        fc2_s_r.constant = true;
        for (fc1_bias, fc2_bias) in [(t_ctx("b1"), None), (t_empty(), Some(t_ctx("b2")))] {
            let mut inputs = vec![
                t_ctx("x"),
                t_ctx("router"),
                fc1_w_r.clone(),
                fc1_s_r.clone(),
                fc1_bias,
                fc2_w_r.clone(),
                fc2_s_r.clone(),
            ];
            if let Some(b2) = fc2_bias {
                inputs.push(b2);
            }
            let nodes = vec![
                mk_const_meta("fc1_w", &[256, 1024, 1024], UINT8),
                mk_const_meta("fc1_s", &[256, 1024, 64], FP16),
                mk_const_meta("fc2_w", &[256, 2048, 256], UINT8),
                mk_const_meta("fc2_s", &[256, 2048, 16], FP16),
                mk_node(
                    "qmoe_bias",
                    "com.microsoft",
                    "QMoE",
                    inputs,
                    vec![out_ref("qmoe_out", FP16, true)],
                    vec![
                        ("k", 8),
                        ("expert_weight_bits", 4),
                        ("block_size", 32),
                        ("swiglu_fusion", 1),
                    ],
                    vec![("activation_alpha", 1.0), ("activation_beta", 0.0)],
                    vec![("activation_type", "swiglu")],
                ),
            ];
            let g = GraphIndex::build(&nodes);
            assert!(
                !is_qwen4_nax_qmoe(&g, &nodes[4]),
                "QMoE with fc1/fc2 bias must be rejected from MoE block fusion"
            );
        }

        // Part 2: Exercise `handle_moe_block_impl` fallback path (both `and_norm = false` and `true`)
        // on GPU by supplying non-constant scales (`can_fast == false`), and compare against NAX.
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        let mut seed = 0x3141_5926_5358_9793u64;
        let rand_f16 = |seed: &mut u64, len: usize, scale: f32| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    let v = (((next_u32(seed) % 21) as f32) - 10.0) * 0.1 * scale;
                    half::f16::from_f32(v).to_bits()
                })
                .collect()
        };
        let rand_u8 = |seed: &mut u64, len: usize| -> Vec<u8> {
            (0..len).map(|_| (next_u32(seed) & 0xFF) as u8).collect()
        };
        let rand_s = |seed: &mut u64, len: usize| -> Vec<u16> {
            (0..len)
                .map(|_| half::f16::from_f32(((next_u32(seed) % 9) as f32 + 1.0) * 0.005).to_bits())
                .collect()
        };

        let m = 2i32;
        let x = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 2048, 0.5)
                .as_ptr()
                .cast(),
            &[m, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let streams = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 8192, 0.5)
                .as_ptr()
                .cast(),
            &[m, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let inject_w = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 4, 1.0).as_ptr().cast(),
            &[m, 4],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let next_scale = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2048, 1.0).as_ptr().cast(),
            &[2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let next_weight = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 8192, 1.0).as_ptr().cast(),
            &[8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        let sh_gu_w_u8 = ctx.keep(Array::from_data(
            rand_u8(&mut seed, 1024 * 64 * 16).as_ptr().cast(),
            &[1024, 64, 16],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        let sh_gu_s = ctx.keep(Array::from_data(
            rand_s(&mut seed, 1024 * 64).as_ptr().cast(),
            &[1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_dn_w_u8 = ctx.keep(Array::from_data(
            rand_u8(&mut seed, 2048 * 16 * 16).as_ptr().cast(),
            &[2048, 16, 16],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        let sh_dn_s = ctx.keep(Array::from_data(
            rand_s(&mut seed, 2048 * 16).as_ptr().cast(),
            &[2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_gate_w_u8 = ctx.keep(Array::from_data(
            rand_u8(&mut seed, 64 * 16).as_ptr().cast(),
            &[1, 64, 16],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        let sh_gate_s = ctx.keep(Array::from_data(
            rand_s(&mut seed, 64).as_ptr().cast(),
            &[1, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let router_w_u8 = ctx.keep(Array::from_data(
            rand_u8(&mut seed, 256 * 64 * 16).as_ptr().cast(),
            &[256, 64, 16],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        let router_s = ctx.keep(Array::from_data(
            rand_s(&mut seed, 256 * 64).as_ptr().cast(),
            &[256, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        // Dense deterministic 4-bit expert weights with O(1) routed expert contribution.
        let fill_dense_u8 = |seed: &mut u64, len: usize| -> Vec<u8> {
            assert_eq!(len % 8, 0);
            let mut out = Vec::with_capacity(len);
            let mut s = *seed;
            for _ in 0..(len / 8) {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                out.extend_from_slice(&s.to_le_bytes());
            }
            *seed = s;
            out
        };
        let fc1_bytes = fill_dense_u8(&mut seed, 256 * 1024 * 1024);
        let fc1_w_u8 = ctx.keep(Array::from_data(
            fc1_bytes.as_ptr().cast(),
            &[256, 1024, 1024],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        let fc1_s = ctx.keep(Array::from_data(
            vec![half::f16::from_f32(0.025).to_bits(); 256 * 1024 * 64]
                .as_ptr()
                .cast(),
            &[256, 1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let fc2_bytes = fill_dense_u8(&mut seed, 256 * 2048 * 256);
        let fc2_w_u8 = ctx.keep(Array::from_data(
            fc2_bytes.as_ptr().cast(),
            &[256, 2048, 256],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        let fc2_s = ctx.keep(Array::from_data(
            vec![half::f16::from_f32(0.025).to_bits(); 256 * 2048 * 16]
                .as_ptr()
                .cast(),
            &[256, 2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        for (name, arr) in [
            ("x", x),
            ("streams", streams),
            ("inject_w", inject_w),
            ("sh_gu_w", sh_gu_w_u8),
            ("sh_gu_s", sh_gu_s),
            ("sh_dn_w", sh_dn_w_u8),
            ("sh_dn_s", sh_dn_s),
            ("sh_gate_w", sh_gate_w_u8),
            ("sh_gate_s", sh_gate_s),
            ("router_w", router_w_u8),
            ("router_s", router_s),
            ("fc1_w", fc1_w_u8),
            ("fc1_s", fc1_s),
            ("fc2_w", fc2_w_u8),
            ("fc2_s", fc2_s),
            ("next_scale", next_scale),
            ("next_weight", next_weight),
        ] {
            ctx.bind(&out_ref(name, FP16, false), arr);
        }

        // Build the original unfused node sequence reference (works on all hosts including
        // non-NAX CI) and verify routed experts contribute >> tolerance to out_streams.
        let ref_sh_gu_w = crate::ops::quant::matmulnbits_repack_ref(
            &mut ctx,
            &t_inter("sh_gu_w"),
            1024,
            2048,
            32,
            4,
        )
        .unwrap();
        let ref_sh_dn_w = crate::ops::quant::matmulnbits_repack_ref(
            &mut ctx,
            &t_inter("sh_dn_w"),
            2048,
            512,
            32,
            4,
        )
        .unwrap();
        let ref_sh_gate_w = crate::ops::quant::matmulnbits_repack_ref(
            &mut ctx,
            &t_inter("sh_gate_w"),
            1,
            2048,
            32,
            4,
        )
        .unwrap();
        let ref_router_w = crate::ops::quant::matmulnbits_repack_ref(
            &mut ctx,
            &t_inter("router_w"),
            256,
            2048,
            32,
            4,
        )
        .unwrap();
        let ref_sh_gu = crate::ops::quant::matmulnbits_qmm_std_int4(
            &mut ctx,
            x,
            ref_sh_gu_w,
            sh_gu_s,
            &t_inter("sh_gu_s"),
            1024,
            64,
        )
        .unwrap();
        let mut ref_parts = VectorArray::new();
        assert_eq!(
            unsafe { mlx::mlx_split(ref_parts.as_mut_ptr(), ref_sh_gu, 2, -1, ctx.stream()) },
            0
        );
        let ref_g = ctx.keep(ref_parts.get(0));
        let ref_u = ctx.keep(ref_parts.get(1));
        let ref_g_sig = ctx.unary(mlx::mlx_sigmoid, ref_g).unwrap();
        let ref_g_silu = ctx.mul(ref_g, ref_g_sig).unwrap();
        let ref_sw = ctx.mul(ref_g_silu, ref_u).unwrap();
        let ref_sh_dn = crate::ops::quant::matmulnbits_qmm_std_int4(
            &mut ctx,
            ref_sw,
            ref_sh_dn_w,
            sh_dn_s,
            &t_inter("sh_dn_s"),
            2048,
            16,
        )
        .unwrap();
        let ref_sh_gate = crate::ops::quant::matmulnbits_qmm_std_int4(
            &mut ctx,
            x,
            ref_sh_gate_w,
            sh_gate_s,
            &t_inter("sh_gate_s"),
            1,
            64,
        )
        .unwrap();
        let ref_router = crate::ops::quant::matmulnbits_qmm_std_int4(
            &mut ctx,
            x,
            ref_router_w,
            router_s,
            &t_inter("router_s"),
            256,
            64,
        )
        .unwrap();
        ctx.bind(&out_ref("ref_router", FP16, false), ref_router);
        let ref_qmoe_node = NodeDesc {
            node_id: 999,
            name: "ref_qmoe".into(),
            op_type: "QMoE".into(),
            domain: "com.microsoft".into(),
            since_version: 1,
            compile_shape_safety: CompileShapeSafety::ShapeKeyedOnly {
                reason: "test unfused QMoE reference",
            },
            ints: HashMap::from([
                ("k".into(), 8),
                ("expert_weight_bits".into(), 4),
                ("block_size".into(), 32),
                ("swiglu_fusion".into(), 1),
            ]),
            floats: HashMap::from([
                ("activation_alpha".into(), 1.0f32),
                ("activation_beta".into(), 0.0f32),
            ]),
            int_arrays: HashMap::new(),
            float_arrays: HashMap::new(),
            strings: HashMap::from([("activation_type".into(), "swiglu".into())]),
            string_arrays: HashMap::new(),
            tensors: HashMap::new(),
            inputs: vec![
                t_inter("x"),
                t_inter("ref_router"),
                t_inter("fc1_w"),
                t_inter("fc1_s"),
                t_empty(),
                t_inter("fc2_w"),
                t_inter("fc2_s"),
            ],
            outputs: vec![out_ref("ref_qmoe_out", FP16, false)],
            subgraphs: Vec::new(),
            qdq: None,
            lut4: None,
            packed_weight: None,
            gdn_updates_cols: None,
        };
        crate::ops::quant::qmoe_op(&mut ctx, &ref_qmoe_node).unwrap();
        let ref_qmoe_out = ctx.resolve(&t_inter("ref_qmoe_out")).unwrap();
        let ref_gate_sig = ctx.unary(mlx::mlx_sigmoid, ref_sh_gate).unwrap();
        let ref_shared_scaled = ctx.mul(ref_sh_dn, ref_gate_sig).unwrap();
        let ref_block_out = ctx.add(ref_qmoe_out, ref_shared_scaled).unwrap();
        let ref_st = unfused_hc_inject(&mut ctx, streams, ref_block_out, inject_w).unwrap();
        let ref_st_no_experts =
            unfused_hc_inject(&mut ctx, streams, ref_shared_scaled, inject_w).unwrap();
        let ref_nm = unfused_hc_norm(&mut ctx, ref_st, next_scale, next_weight, 1e-6).unwrap();

        let ref_st_bits = eval_to_f16_bits(ref_st, (m as usize) * 8192);
        let ref_st_no_exp_bits = eval_to_f16_bits(ref_st_no_experts, (m as usize) * 8192);
        let ref_nm_bits = eval_to_f16_bits(ref_nm, (m as usize) * 8192);
        let max_expert_delta = ref_st_bits
            .iter()
            .zip(ref_st_no_exp_bits.iter())
            .map(|(&a, &b)| {
                (half::f16::from_bits(a).to_f32() - half::f16::from_bits(b).to_f32()).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_expert_delta > 0.5,
            "expected routed experts to contribute > 0.5 to out_streams, got {max_expert_delta}"
        );

        for and_norm in [false, true] {
            let mut inputs = vec![
                t_inter("x"),
                t_inter("streams"),
                t_inter("inject_w"),
                t_inter("sh_gu_w"),
                t_inter("sh_gu_s"),
                t_inter("sh_dn_w"),
                t_inter("sh_dn_s"),
                t_inter("sh_gate_w"),
                t_inter("sh_gate_s"),
                t_inter("router_w"),
                t_inter("router_s"),
                t_inter("fc1_w"),
                t_inter("fc1_s"),
                t_inter("fc2_w"),
                t_inter("fc2_s"),
            ];
            let mut outputs = vec![out_ref("fb_st", FP16, false)];
            if and_norm {
                inputs.push(t_inter("next_scale"));
                inputs.push(t_inter("next_weight"));
                outputs.push(out_ref("fb_nm", FP16, false));
            }
            let node = make_fused_node(
                format!("moe_fb_{and_norm}"),
                if and_norm {
                    OP_MOE_BLOCK_AND_NORM
                } else {
                    OP_MOE_BLOCK
                },
                inputs,
                outputs,
                HashMap::new(),
                HashMap::from([("epsilon".to_string(), 1e-6f32)]),
            );
            handle_moe_block_impl(&mut ctx, &node, and_norm).unwrap();
            let fb_st = ctx.resolve(&t_inter("fb_st")).unwrap();
            let fb_st_bits = eval_to_f16_bits(fb_st, (m as usize) * 8192);
            assert!(
                fb_st_bits
                    .iter()
                    .all(|&b| half::f16::from_bits(b).is_finite())
            );
            assert_f16_close(
                &ref_st_bits,
                &fb_st_bits,
                0.02,
                &format!("handle_moe_block_impl fallback vs unfused streams and_norm={and_norm}"),
            );
            let fb_nm_bits = if and_norm {
                let fb_nm = ctx.resolve(&t_inter("fb_nm")).unwrap();
                let bits = eval_to_f16_bits(fb_nm, (m as usize) * 8192);
                assert!(bits.iter().all(|&b| half::f16::from_bits(b).is_finite()));
                assert_f16_close(
                    &ref_nm_bits,
                    &bits,
                    0.02,
                    "handle_moe_block_impl fallback vs unfused norm",
                );
                Some(bits)
            } else {
                None
            };

            if crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
                let fc1_w = crate::ops::quant::align_nax_qmoe_u32_weight(
                    &mut ctx,
                    &t_inter("fc1_w"),
                    fc1_w_u8,
                )
                .unwrap();
                let fc2_w = crate::ops::quant::align_nax_qmoe_u32_weight(
                    &mut ctx,
                    &t_inter("fc2_w"),
                    fc2_w_u8,
                )
                .unwrap();
                let null_arr = mlx::mlx_array {
                    ctx: std::ptr::null_mut(),
                };
                let mut r0 = null_arr;
                let mut r1 = null_arr;
                let mut err = [0 as c_char; 256];
                let rc = unsafe {
                    onnxrt_mlx_qwen4_moe_block(
                        &mut r0,
                        &mut r1,
                        x,
                        streams,
                        inject_w,
                        ref_sh_gu_w,
                        sh_gu_s,
                        ref_sh_dn_w,
                        sh_dn_s,
                        ref_sh_gate_w,
                        sh_gate_s,
                        ref_router_w,
                        router_s,
                        fc1_w,
                        fc1_s,
                        fc2_w,
                        fc2_s,
                        if and_norm { next_scale } else { null_arr },
                        if and_norm { next_weight } else { null_arr },
                        if and_norm { 1 } else { 0 },
                        1e-6,
                        0xF,
                        null_arr,
                        null_arr,
                        null_arr,
                        null_arr,
                        null_arr,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                assert_eq!(rc, 0, "NAX reference failed: {}", c_err_string(&err));
                let nax_st = ctx.keep(Array::from_raw(r0));
                let nax_st_bits = eval_to_f16_bits(nax_st, (m as usize) * 8192);
                assert_f16_close(
                    &ref_st_bits,
                    &nax_st_bits,
                    0.02,
                    &format!("handle_moe_block_impl NAX vs unfused streams and_norm={and_norm}"),
                );
                if fb_nm_bits.is_some() {
                    let nax_nm = ctx.keep(Array::from_raw(r1));
                    let nax_nm_bits = eval_to_f16_bits(nax_nm, (m as usize) * 8192);
                    assert_f16_close(
                        &ref_nm_bits,
                        &nax_nm_bits,
                        0.02,
                        "handle_moe_block_impl NAX vs unfused norm",
                    );
                }
            }
        }
    }

    #[test]
    fn qwen4_fused_prescale_error_bound_recovers_cancellation_before_nonlinearities() {
        let _fixup_lock = crate::ops::packed_matmul::FIXUP_COUNTER_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
            return;
        }

        // Verify error-bounded prescale recovers exact cancellation BEFORE sigmoid/silu in
        // Qwen4MhcPre (w_down -> 2*sigmoid(0)=1.0) and before top-8 routing/SwiGLU in
        // Qwen4MoeBlock, with s = 0x3BFF <= 1.0 and x = +/-32768.
        let s_cancel = 0x3BFFu16;
        let s1 = half::f16::from_f32(1.0).to_bits();
        let zero_word = 0x8888_8888u32;
        let pos_x = half::f16::from_f32(32768.0).to_bits();
        let neg_x = half::f16::from_f32(-32768.0).to_bits();

        // 1) Qwen4MhcPre down projection (K=8192, 256 groups):
        //    Groups 0..32: q=15 (+7), x=+32768; Groups 32..256: q=9 (+1), x=-32768 -> exact = 0.0
        //    (unguarded prescale would give -16384.0 -> 2*sigmoid(-16384) = 0.0 instead of 1.0!).
        let mut hn_u16 = vec![neg_x; 8192];
        for v in &mut hn_u16[..32 * 32] {
            *v = pos_x;
        }
        let hn = ctx.keep(Array::from_data(
            hn_u16.as_ptr().cast(),
            &[1, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let mut w_down_u32 = vec![0x9999_9999u32; 260 * 1024];
        for r in 0..260 {
            for w in 0..(32 * 4) {
                w_down_u32[r * 1024 + w] = 0xFFFF_FFFFu32;
            }
        }
        let mut s_down_u16 = vec![s_cancel; 260 * 256];
        w_down_u32[..1024].fill(zero_word);
        w_down_u32[0] = 0x8888_8889;
        s_down_u16[0] = half::f16::from_f32(1.0 / 8192.0).to_bits();
        // The up projection's second row cancels across its two 4-group splits.
        // A 7*x term rounds differently under prescale than seven -x terms.
        for r in [32, 128, 129, 130, 131, 132, 133, 134] {
            w_down_u32[r * 1024..(r + 1) * 1024].fill(zero_word);
            w_down_u32[r * 1024] = 0x8888_8889;
            s_down_u16[r * 256] = s1;
        }
        let mut w_up_u32 = vec![zero_word; 8192 * 32];
        w_up_u32[0] = 0x8888_8889;
        w_up_u32[32 + 4] = 0x8888_888F;
        w_up_u32[32 + 16] = 0x7777_7777;
        let mut s_up_u16 = vec![s1; 8192 * 8];
        s_up_u16[0] = half::f16::from_f32(0.125).to_bits();
        s_up_u16[8 + 1] = s_cancel;
        s_up_u16[8 + 4] = s_cancel;
        let w_down = ctx.keep(Array::from_data(
            w_down_u32.as_ptr().cast(),
            &[260, 1024],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_down = ctx.keep(Array::from_data(
            s_down_u16.as_ptr().cast(),
            &[260, 256],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let w_up = ctx.keep(Array::from_data(
            w_up_u32.as_ptr().cast(),
            &[8192, 32],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_up = ctx.keep(Array::from_data(
            s_up_u16.as_ptr().cast(),
            &[8192, 8],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let cw_down = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, w_down, s_down, 32).unwrap(),
        );
        let cw_up = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, w_up, s_up, 2 | (1u32 << 31))
                .unwrap(),
        );
        let null_arr = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let mut err = [0 as c_char; 256];
        crate::ops::packed_matmul::nax_prescale_fixup_count_reset(stream.as_raw());
        let mut f_m = null_arr;
        let mut f_i = null_arr;
        let rc = unsafe {
            onnxrt_mlx_qwen4_mhc_pre(
                &mut f_m,
                &mut f_i,
                hn,
                w_down,
                s_down,
                w_up,
                s_up,
                0x3,
                cw_down,
                cw_up,
                stream.as_raw(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc,
            0,
            "mhc_pre prescale cancel failed: {}",
            c_err_string(&err)
        );
        let out_inj = ctx.keep(Array::from_raw(f_i));
        let out_mix = ctx.keep(Array::from_raw(f_m));
        let mut ref_m = null_arr;
        let mut ref_i = null_arr;
        let rc = unsafe {
            onnxrt_mlx_qwen4_mhc_pre(
                &mut ref_m,
                &mut ref_i,
                hn,
                w_down,
                s_down,
                w_up,
                s_up,
                0,
                null_arr,
                null_arr,
                stream.as_raw(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc,
            0,
            "mhc_pre post-scale reference: {}",
            c_err_string(&err)
        );
        let ref_mix = ctx.keep(Array::from_raw(ref_m));
        let ref_inj = ctx.keep(Array::from_raw(ref_i));
        let mix_bits = eval_to_f16_bits(out_mix, 2048);
        assert_eq!(mix_bits, eval_to_f16_bits(ref_mix, 2048));
        assert_ne!(mix_bits[0], half::f16::from_f32(-8192.0).to_bits());
        assert_eq!(mix_bits[1], half::f16::from_f32(-8192.0).to_bits());
        let inj_bits = eval_to_f16_bits(out_inj, 4);
        assert_eq!(inj_bits, eval_to_f16_bits(ref_inj, 4));
        let fixups = crate::ops::packed_matmul::nax_prescale_fixup_count(stream.as_raw());
        assert!(
            fixups >= 1,
            "mhc_pre cancellation rows in down and up must trigger exact replay"
        );
        for (i, &b) in inj_bits.iter().enumerate() {
            let v = half::f16::from_bits(b).to_f32();
            assert!(
                (v - 1.0).abs() < 1e-3,
                "mhc_pre prescale cancellation failed at inj[{i}]: got {v}, expected 1.0"
            );
        }

        // 2) Qwen4MoeBlock router + sh_gu cancellation (K=2048, 64 groups, s=0x3BFF):
        //    Groups 0..8: q=15 (+7), x=+32768; Groups 8..64: q=9 (+1), x=-32768 -> exact = 0.0
        //    (unguarded prescale would give -4096.0 -> flips router top-8 or SwiGLU!).
        let mut x_u16 = vec![neg_x; 2048];
        for v in &mut x_u16[..8 * 32] {
            *v = pos_x;
        }
        let mut sh_gu_u32 = vec![0x9999_9999u32; 1024 * 256];
        for r in 0..1024 {
            for w in 0..(8 * 4) {
                sh_gu_u32[r * 256 + w] = 0xFFFF_FFFFu32;
            }
        }
        let mut router_u32 = vec![0x9999_9999u32; 256 * 256];
        for r in 0..256 {
            for w in 0..(8 * 4) {
                router_u32[r * 256 + w] = 0xFFFF_FFFFu32;
            }
        }
        let x = ctx.keep(Array::from_data(
            x_u16.as_ptr().cast(),
            &[1, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let streams = ctx.keep(Array::from_data(
            vec![0u16; 8192].as_ptr().cast(),
            &[1, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let inject_w = ctx.keep(Array::from_data(
            vec![s1; 4].as_ptr().cast(),
            &[1, 4],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_gu_w = ctx.keep(Array::from_data(
            sh_gu_u32.as_ptr().cast(),
            &[1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gu_s = ctx.keep(Array::from_data(
            vec![s_cancel; 1024 * 64].as_ptr().cast(),
            &[1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_dn_w = ctx.keep(Array::from_data(
            vec![zero_word; 2048 * 64].as_ptr().cast(),
            &[2048, 64],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_dn_s = ctx.keep(Array::from_data(
            vec![s1; 2048 * 16].as_ptr().cast(),
            &[2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_gate_w = ctx.keep(Array::from_data(
            vec![zero_word; 256].as_ptr().cast(),
            &[1, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gate_s = ctx.keep(Array::from_data(
            vec![s1; 64].as_ptr().cast(),
            &[1, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let router_w = ctx.keep(Array::from_data(
            router_u32.as_ptr().cast(),
            &[256, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let router_s = ctx.keep(Array::from_data(
            vec![s_cancel; 256 * 64].as_ptr().cast(),
            &[256, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let mut fc1_u32 = vec![zero_word; 256 * 1024 * 256];
        fc1_u32[0] = 0x8888_8889u32;
        fc1_u32[512 * 256] = 0x8888_8889u32;
        let mut fc2_u32 = vec![zero_word; 256 * 2048 * 64];
        fc2_u32[0] = 0x8888_8889u32;
        let fc1_w = ctx.keep(Array::from_data(
            fc1_u32.as_ptr().cast(),
            &[256, 1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let fc1_s = ctx.keep(Array::from_data(
            vec![s1; 256 * 1024 * 64].as_ptr().cast(),
            &[256, 1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let fc2_w = ctx.keep(Array::from_data(
            fc2_u32.as_ptr().cast(),
            &[256, 2048, 64],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let fc2_s = ctx.keep(Array::from_data(
            vec![s1; 256 * 2048 * 16].as_ptr().cast(),
            &[256, 2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        let cw_sh_gu = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, sh_gu_w, sh_gu_s, 8).unwrap(),
        );
        let cw_router = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, router_w, router_s, 8).unwrap(),
        );
        let cw_sh_dn = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, sh_dn_w, sh_dn_s, 8).unwrap(),
        );
        let cw_fc1 = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, fc1_w, fc1_s, 8).unwrap(),
        );
        let cw_fc2 = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, fc2_w, fc2_s, 8).unwrap(),
        );

        let mut ref0 = null_arr;
        let mut ref1 = null_arr;
        assert_eq!(
            unsafe {
                onnxrt_mlx_qwen4_moe_block(
                    &mut ref0,
                    &mut ref1,
                    x,
                    streams,
                    inject_w,
                    sh_gu_w,
                    sh_gu_s,
                    sh_dn_w,
                    sh_dn_s,
                    sh_gate_w,
                    sh_gate_s,
                    router_w,
                    router_s,
                    fc1_w,
                    fc1_s,
                    fc2_w,
                    fc2_s,
                    null_arr,
                    null_arr,
                    0,
                    1e-6,
                    0x0,
                    null_arr,
                    null_arr,
                    null_arr,
                    null_arr,
                    null_arr,
                    stream.as_raw(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            0
        );
        let ref_st = ctx.keep(Array::from_raw(ref0));
        let ref_bits = eval_to_f16_bits(ref_st, 8192);

        crate::ops::packed_matmul::nax_prescale_fixup_count_reset(stream.as_raw());
        let mut pre0 = null_arr;
        let mut pre1 = null_arr;
        assert_eq!(
            unsafe {
                onnxrt_mlx_qwen4_moe_block(
                    &mut pre0,
                    &mut pre1,
                    x,
                    streams,
                    inject_w,
                    sh_gu_w,
                    sh_gu_s,
                    sh_dn_w,
                    sh_dn_s,
                    sh_gate_w,
                    sh_gate_s,
                    router_w,
                    router_s,
                    fc1_w,
                    fc1_s,
                    fc2_w,
                    fc2_s,
                    null_arr,
                    null_arr,
                    0,
                    1e-6,
                    0xF,
                    cw_sh_gu,
                    cw_router,
                    cw_sh_dn,
                    cw_fc1,
                    cw_fc2,
                    stream.as_raw(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            0
        );
        let pre_st = ctx.keep(Array::from_raw(pre0));
        let pre_bits = eval_to_f16_bits(pre_st, 8192);
        let moe_fixups = crate::ops::packed_matmul::nax_prescale_fixup_count(stream.as_raw());
        assert!(
            moe_fixups > 0,
            "Qwen4MoeBlock cancellation must trigger selective exact fixup (got fixup_cnt={moe_fixups})"
        );
        assert_f16_close(
            &ref_bits,
            &pre_bits,
            1e-3,
            "Qwen4MoeBlock error-bounded prescale vs exact post-scale on cancellation",
        );

        let bits = |v| half::f16::from_f32(v).to_bits();
        let mut x = [0u16; 2048];
        x[0] = bits(235.625);
        for i in [32, 64, 96] {
            x[i] = s1;
        }
        let x = ctx.keep(Array::from_data(
            x.as_ptr().cast(),
            &[1, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let mut router_words = vec![zero_word; 256 * 256];
        let mut router_scales = vec![s1; 256 * 64];
        for row in router_words.as_chunks_mut::<256>().0.iter_mut().take(7) {
            row[4] = 0x8888_8889;
        }
        router_words[7 * 256 + 4] = 0x8888_8885;
        router_words[7 * 256 + 8] = 0x8888_8889;
        router_words[7 * 256 + 12] = 0x8888_8889;
        router_scales[7 * 64 + 1] = bits(1366.0 / 2048.0);
        router_scales[7 * 64 + 2] = bits(2.0);
        router_scales[7 * 64 + 3] = bits(1.0 / 1024.0);
        router_words[8 * 256 + 4] = 0x8888_8889;
        router_scales[8 * 64 + 1] = bits(1.0 / 4096.0);
        let router_w = ctx.keep(Array::from_data(
            router_words.as_ptr().cast(),
            &[256, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let router_s = ctx.keep(Array::from_data(
            router_scales.as_ptr().cast(),
            &[256, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let mut shared_words = vec![zero_word; 1024 * 256];
        let mut shared_scales = vec![s1; 1024 * 64];
        shared_words[0] = 0x8888_888B;
        shared_words[512 * 256] = 0x8888_888D;
        shared_scales[0] = bits(748.0 / 2048.0);
        shared_scales[512 * 64] = bits(882.0 / 4096.0);
        let sh_gu_w = ctx.keep(Array::from_data(
            shared_words.as_ptr().cast(),
            &[1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gu_s = ctx.keep(Array::from_data(
            shared_scales.as_ptr().cast(),
            &[1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_dn_w = ctx.keep(Array::from_data(
            vec![0x9999_9999u32; 2048 * 64].as_ptr().cast(),
            &[2048, 64],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        // Encode each candidate expert with one exclusive output lane.
        fc1_u32.fill(zero_word);
        fc2_u32.fill(zero_word);
        for id in 0..9 {
            fc1_u32[id * 1024 * 256 + 4] = 0x8888_8889;
            fc1_u32[(id * 1024 + 1) * 256 + 4] = 0x8888_8889;
            fc2_u32[(id * 2048 + id) * 64] = 0x8888_8889;
        }
        let fc1_w = ctx.keep(Array::from_data(
            fc1_u32.as_ptr().cast(),
            &[256, 1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let fc2_w = ctx.keep(Array::from_data(
            fc2_u32.as_ptr().cast(),
            &[256, 2048, 64],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_zero_w = ctx.keep(Array::from_data(
            vec![zero_word; 1024 * 256].as_ptr().cast(),
            &[1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let cw = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, sh_gu_w, sh_gu_s, 8).unwrap(),
        );
        let mut run = |sh_w, sh_scale, down_w, weight_err, mask| {
            let mut out = null_arr;
            let mut unused = null_arr;
            let rc = unsafe {
                onnxrt_mlx_qwen4_moe_block(
                    &mut out,
                    &mut unused,
                    x,
                    streams,
                    inject_w,
                    sh_w,
                    sh_scale,
                    down_w,
                    sh_dn_s,
                    sh_gate_w,
                    sh_gate_s,
                    router_w,
                    router_s,
                    fc1_w,
                    fc1_s,
                    fc2_w,
                    fc2_s,
                    null_arr,
                    null_arr,
                    0,
                    1e-6,
                    mask,
                    weight_err,
                    null_arr,
                    null_arr,
                    null_arr,
                    null_arr,
                    stream.as_raw(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(rc, 0, "Qwen4MoeBlock: {}", c_err_string(&err));
            let out = Array::from_raw(out);
            eval_to_f16_bits(out.as_raw(), 8192)
        };
        let ids = |out: &[u16]| -> Vec<usize> { (0..9).filter(|&id| out[id] != 0).collect() };
        for mask in [0, 1] {
            let output = run(sh_zero_w, sh_gu_s, sh_dn_w, null_arr, mask);
            assert_eq!(ids(&output), [0, 1, 2, 3, 4, 5, 6, 8]);
            let output = run(sh_gu_w, sh_gu_s, sh_dn_w, cw, mask);
            assert_eq!(output[9], half::f16::INFINITY.to_bits());
        }
    }

    #[test]
    fn qwen4_mhc_pre_nax_prescale_down_amplification_triggers_exact_replay() {
        let _fixup_lock = crate::ops::packed_matmul::FIXUP_COUNTER_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
            return;
        }
        // Construct an input where mhc_down prescale has non-overflowing cancellation error on
        // all 256 columns, while w_up has exact power-of-two scales (c_w_up == 0) that amplify
        // the propagated mhc_down rounding error across all 256 columns into sigmoid(u) * h.
        let mut hn_u16 = vec![half::f16::from_f32(0.0).to_bits(); 8192];
        for v in hn_u16.iter_mut().take(32) {
            *v = half::f16::from_f32(128.0).to_bits();
        }
        for v in hn_u16.iter_mut().skip(32).take(32) {
            *v = half::f16::from_f32(-128.0).to_bits();
        }
        hn_u16[2048] = half::f16::from_f32(256.0).to_bits();
        let hn = ctx.keep(Array::from_data(
            hn_u16.as_ptr().cast(),
            &[1, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let zero_word = 0x8888_8888u32;
        let s_non_pow2 = half::f16::from_f32(0.3).to_bits();
        let s_exact = half::f16::from_f32(2.1015625).to_bits();
        let mut w_down_u32 = vec![zero_word; 260 * 1024];
        let mut s_down_u16 = vec![0u16; 260 * 256];
        for r in 0..256 {
            for k in 0..4 {
                w_down_u32[r * 1024 + k] = 0xFFFF_FFFF; // q = +7
                w_down_u32[r * 1024 + 4 + k] = 0x9999_9999; // q = +1
            }
            s_down_u16[r * 256] = s_non_pow2;
            s_down_u16[r * 256 + 1] = s_exact;
        }
        let mut w_up_u32 = vec![zero_word; 8192 * 32];
        let mut s_up_u16 = vec![0u16; 8192 * 8];
        let s_up_pow2 = half::f16::from_f32(0.125).to_bits();
        // Stream 1, col 0 -> row 2048 in w_up: exact power-of-two scale (zero w_up prescale err).
        for k in 0..32 {
            w_up_u32[2048 * 32 + k] = 0xFFFF_FFFF;
        }
        for g in 0..8 {
            s_up_u16[2048 * 8 + g] = s_up_pow2;
        }
        let w_down = ctx.keep(Array::from_data(
            w_down_u32.as_ptr().cast(),
            &[260, 1024],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_down = ctx.keep(Array::from_data(
            s_down_u16.as_ptr().cast(),
            &[260, 256],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let w_up = ctx.keep(Array::from_data(
            w_up_u32.as_ptr().cast(),
            &[8192, 32],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s_up = ctx.keep(Array::from_data(
            s_up_u16.as_ptr().cast(),
            &[8192, 8],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let cw_down = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, w_down, s_down, 32).unwrap(),
        );
        let cw_up = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, w_up, s_up, 2 | (1u32 << 31))
                .unwrap(),
        );
        let null_arr = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let mut err = [0 as c_char; 256];
        let mut ref_m = null_arr;
        let mut ref_i = null_arr;
        let rc = unsafe {
            onnxrt_mlx_qwen4_mhc_pre(
                &mut ref_m,
                &mut ref_i,
                hn,
                w_down,
                s_down,
                w_up,
                s_up,
                0,
                null_arr,
                null_arr,
                stream.as_raw(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0, "mhc_pre ref failed: {}", c_err_string(&err));
        let ref_mix_bits = eval_to_f16_bits(ctx.keep(Array::from_raw(ref_m)), 2048);
        let ref_inj_bits = eval_to_f16_bits(ctx.keep(Array::from_raw(ref_i)), 4);

        for mask in [1u32, 3u32] {
            crate::ops::packed_matmul::nax_prescale_fixup_count_reset(stream.as_raw());
            let mut f_m = null_arr;
            let mut f_i = null_arr;
            let rc = unsafe {
                onnxrt_mlx_qwen4_mhc_pre(
                    &mut f_m,
                    &mut f_i,
                    hn,
                    w_down,
                    s_down,
                    w_up,
                    s_up,
                    mask,
                    cw_down,
                    cw_up,
                    stream.as_raw(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(rc, 0, "mhc_pre mask={mask} failed: {}", c_err_string(&err));
            let mix_bits = eval_to_f16_bits(ctx.keep(Array::from_raw(f_m)), 2048);
            let inj_bits = eval_to_f16_bits(ctx.keep(Array::from_raw(f_i)), 4);
            let fixups = crate::ops::packed_matmul::nax_prescale_fixup_count(stream.as_raw());
            assert_eq!(
                mix_bits, ref_mix_bits,
                "mhc_pre mask={mask} must match post-scale reference bit-for-bit under mhc_down amplification"
            );
            assert_eq!(inj_bits, ref_inj_bits);
            assert!(
                fixups >= 1,
                "mhc_pre mask={mask} must trigger Pass-2 exact replay on amplified mhc_down error"
            );
        }
    }

    #[test]
    fn qwen4_nax_prescale_m5_perf_guard() {
        let _fixup_lock = crate::ops::packed_matmul::FIXUP_COUNTER_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
            return;
        }
        let null_arr = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let mut err = [0 as c_char; 256];
        let mut seed = 0x4a1f_9b2c_8e3d_7051u64;
        let rand_f16 = |seed: &mut u64, len: usize, scale: f32| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    let u = ((next_u32(seed) & 0xFFFF) as f32) / 32768.0 - 1.0;
                    half::f16::from_f32(u * scale).to_bits()
                })
                .collect()
        };
        let rand_scales = |seed: &mut u64, len: usize| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    // Realistic non-power-of-two INT4 scales in [0.004, 0.052] so c_w > 0.
                    let u = ((next_u32(seed) & 0xFFFF) as f32) / 65536.0;
                    half::f16::from_f32(0.004 + u * 0.048).to_bits()
                })
                .collect()
        };
        let rand_u32 =
            |seed: &mut u64, len: usize| -> Vec<u32> { (0..len).map(|_| next_u32(seed)).collect() };

        // --- 1. Qwen4MhcPre (M=8 decode x80, M=512 prefill x20) ---
        let wd = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 260 * 1024).as_ptr().cast(),
            &[260, 1024],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sd = ctx.keep(Array::from_data(
            rand_scales(&mut seed, 260 * 256).as_ptr().cast(),
            &[260, 256],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let wu = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 8192 * 32).as_ptr().cast(),
            &[8192, 32],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let su = ctx.keep(Array::from_data(
            rand_scales(&mut seed, 8192 * 8).as_ptr().cast(),
            &[8192, 8],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let cw_wd =
            ctx.keep(crate::ops::packed_matmul::nax_compute_weight_err(&ctx, wd, sd, 32).unwrap());
        let cw_wu = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, wu, su, 2 | (1u32 << 31))
                .unwrap(),
        );

        let mut bench_mhc = |m: usize, iters: usize, mask: u32, hn: mlx::mlx_array| -> (f64, u32) {
            for _ in 0..4 {
                let (mut o0, mut o1) = (null_arr, null_arr);
                let rc = unsafe {
                    onnxrt_mlx_qwen4_mhc_pre(
                        &mut o0,
                        &mut o1,
                        hn,
                        wd,
                        sd,
                        wu,
                        su,
                        mask,
                        cw_wd,
                        cw_wu,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                assert_eq!(rc, 0, "mhc_pre failed: {}", c_err_string(&err));
                let _a0 = Array::from_raw(o0);
                let _a1 = Array::from_raw(o1);
                unsafe {
                    mlx::mlx_array_eval(o0);
                    mlx::mlx_array_eval(o1);
                }
            }
            crate::ops::packed_matmul::nax_prescale_fixup_count_reset(stream.as_raw());
            let mut outs = Vec::with_capacity(iters * 2);
            let mut eval_vec = crate::mlx::VectorArray::new();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let (mut o0, mut o1) = (null_arr, null_arr);
                let rc = unsafe {
                    onnxrt_mlx_qwen4_mhc_pre(
                        &mut o0,
                        &mut o1,
                        hn,
                        wd,
                        sd,
                        wu,
                        su,
                        mask,
                        cw_wd,
                        cw_wu,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                assert_eq!(rc, 0);
                eval_vec.append(o0);
                eval_vec.append(o1);
                outs.push(Array::from_raw(o0));
                outs.push(Array::from_raw(o1));
            }
            unsafe {
                assert_eq!(mlx::mlx_eval(eval_vec.as_raw()), 0);
                mlx::mlx_synchronize(stream.as_raw());
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let fixups = crate::ops::packed_matmul::nax_prescale_fixup_count(stream.as_raw());
            let _ = m;
            (ms, fixups)
        };

        for &(m, iters, min_speedup) in &[(8usize, 80usize, 0.88f64), (512usize, 20usize, 1.15f64)]
        {
            let hn = ctx.keep(Array::from_data(
                rand_f16(&mut seed, m * 8192, 1.5).as_ptr().cast(),
                &[m as i32, 8192],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            // Ramp GPU clocks before timed interleaved passes (M=8 x80 is ~1.6ms total).
            let _ = bench_mhc(m, iters, 0, hn);
            let _ = bench_mhc(m, iters, 3, hn);
            let mut off = Vec::new();
            let mut on = Vec::new();
            let mut f_on = 0;
            for masks in [[0, 3], [3, 0], [0, 3], [3, 0]] {
                for mask in masks {
                    let (ms, count) = bench_mhc(m, iters, mask, hn);
                    if mask == 0 {
                        off.push(ms);
                    } else {
                        on.push(ms);
                        f_on = f_on.max(count);
                    }
                }
            }
            let (ms_dn, f_dn) = bench_mhc(m, iters, 1, hn);
            let (ms_up, f_up) = bench_mhc(m, iters, 2, hn);
            off.sort_by(f64::total_cmp);
            on.sort_by(f64::total_cmp);
            let ms_off = (off[1] + off[2]) * 0.5;
            let ms_on = (on[1] + on[2]) * 0.5;
            let total_outputs = iters * m * (260 + 8192);
            let fallback_pct = (f_on as f64) * 100.0 / (total_outputs as f64);
            let speedup = ms_off / ms_on;
            eprintln!(
                "qwen4_perf_guard mhc_pre M={m} x{iters}: off={ms_off:.2}ms dn_only={ms_dn:.2}ms(fix={f_dn}) up_only={ms_up:.2}ms(fix={f_up}) both={ms_on:.2}ms(fix={f_on}, {fallback_pct:.4}%) speedup={speedup:.3}x"
            );
            assert!(
                fallback_pct < 0.5,
                "mhc_pre M={m}: prescale fallback rate {fallback_pct:.4}% exceeded 0.5% ({f_on}/{total_outputs})"
            );
            assert!(
                speedup >= min_speedup,
                "mhc_pre M={m}: prescale regressed below {min_speedup:.2}x vs postscale ({ms_off:.2}ms -> {ms_on:.2}ms, {speedup:.3}x)"
            );
        }

        // --- 2. Qwen4MoeBlock (M=8 decode x40, M=512 prefill x10) ---
        let sh_gu_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 1024 * 256).as_ptr().cast(),
            &[1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gu_s = ctx.keep(Array::from_data(
            rand_scales(&mut seed, 1024 * 64).as_ptr().cast(),
            &[1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_dn_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 2048 * 64).as_ptr().cast(),
            &[2048, 64],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_dn_s = ctx.keep(Array::from_data(
            rand_scales(&mut seed, 2048 * 16).as_ptr().cast(),
            &[2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sh_gate_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 256).as_ptr().cast(),
            &[1, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let sh_gate_s = ctx.keep(Array::from_data(
            rand_scales(&mut seed, 64).as_ptr().cast(),
            &[1, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let router_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 256 * 256).as_ptr().cast(),
            &[256, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let router_s = ctx.keep(Array::from_data(
            rand_scales(&mut seed, 256 * 64).as_ptr().cast(),
            &[256, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let fc1_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 256 * 1024 * 256).as_ptr().cast(),
            &[256, 1024, 256],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let fc1_s = ctx.keep(Array::from_data(
            rand_scales(&mut seed, 256 * 1024 * 64).as_ptr().cast(),
            &[256, 1024, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let fc2_w = ctx.keep(Array::from_data(
            rand_u32(&mut seed, 256 * 2048 * 64).as_ptr().cast(),
            &[256, 2048, 64],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let fc2_s = ctx.keep(Array::from_data(
            rand_scales(&mut seed, 256 * 2048 * 16).as_ptr().cast(),
            &[256, 2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let next_scale = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2048, 1.0).as_ptr().cast(),
            &[2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let next_weight = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 8192, 1.0).as_ptr().cast(),
            &[8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let cw_sh_gu = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, sh_gu_w, sh_gu_s, 8).unwrap(),
        );
        let cw_router = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, router_w, router_s, 8).unwrap(),
        );
        let cw_sh_dn = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, sh_dn_w, sh_dn_s, 8).unwrap(),
        );
        let cw_fc1 = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, fc1_w, fc1_s, 8).unwrap(),
        );
        let cw_fc2 = ctx.keep(
            crate::ops::packed_matmul::nax_compute_weight_err(&ctx, fc2_w, fc2_s, 8).unwrap(),
        );

        let mut bench_moe = |iters: usize,
                             mask: u32,
                             x: mlx::mlx_array,
                             streams: mlx::mlx_array,
                             inject_w: mlx::mlx_array|
         -> (f64, u32) {
            for _ in 0..3 {
                let (mut r0, mut r1) = (null_arr, null_arr);
                let rc = unsafe {
                    onnxrt_mlx_qwen4_moe_block(
                        &mut r0,
                        &mut r1,
                        x,
                        streams,
                        inject_w,
                        sh_gu_w,
                        sh_gu_s,
                        sh_dn_w,
                        sh_dn_s,
                        sh_gate_w,
                        sh_gate_s,
                        router_w,
                        router_s,
                        fc1_w,
                        fc1_s,
                        fc2_w,
                        fc2_s,
                        next_scale,
                        next_weight,
                        1,
                        1e-6,
                        mask,
                        cw_sh_gu,
                        cw_router,
                        cw_sh_dn,
                        cw_fc1,
                        cw_fc2,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                assert_eq!(rc, 0, "moe_block failed: {}", c_err_string(&err));
                let _a0 = Array::from_raw(r0);
                let _a1 = Array::from_raw(r1);
                unsafe {
                    mlx::mlx_array_eval(r0);
                    mlx::mlx_array_eval(r1);
                }
            }
            crate::ops::packed_matmul::nax_prescale_fixup_count_reset(stream.as_raw());
            let mut outs = Vec::with_capacity(iters * 2);
            let mut eval_vec = crate::mlx::VectorArray::new();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let (mut r0, mut r1) = (null_arr, null_arr);
                let rc = unsafe {
                    onnxrt_mlx_qwen4_moe_block(
                        &mut r0,
                        &mut r1,
                        x,
                        streams,
                        inject_w,
                        sh_gu_w,
                        sh_gu_s,
                        sh_dn_w,
                        sh_dn_s,
                        sh_gate_w,
                        sh_gate_s,
                        router_w,
                        router_s,
                        fc1_w,
                        fc1_s,
                        fc2_w,
                        fc2_s,
                        next_scale,
                        next_weight,
                        1,
                        1e-6,
                        mask,
                        cw_sh_gu,
                        cw_router,
                        cw_sh_dn,
                        cw_fc1,
                        cw_fc2,
                        stream.as_raw(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                assert_eq!(rc, 0);
                eval_vec.append(r0);
                eval_vec.append(r1);
                outs.push(Array::from_raw(r0));
                outs.push(Array::from_raw(r1));
            }
            unsafe {
                assert_eq!(mlx::mlx_eval(eval_vec.as_raw()), 0);
                mlx::mlx_synchronize(stream.as_raw());
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let fixups = crate::ops::packed_matmul::nax_prescale_fixup_count(stream.as_raw());
            (ms, fixups)
        };

        for &(m, iters) in &[(8usize, 40usize), (512usize, 10usize)] {
            let x = ctx.keep(Array::from_data(
                rand_f16(&mut seed, m * 2048, 1.5).as_ptr().cast(),
                &[m as i32, 2048],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let streams = ctx.keep(Array::from_data(
                rand_f16(&mut seed, m * 8192, 1.5).as_ptr().cast(),
                &[m as i32, 8192],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let inject_w = ctx.keep(Array::from_data(
                rand_f16(&mut seed, m * 4, 1.0).as_ptr().cast(),
                &[m as i32, 4],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let (ms_0, _) = bench_moe(iters, 0x0, x, streams, inject_w);
            let (ms_3, f_3) = bench_moe(iters, 0x3, x, streams, inject_w);
            let (ms_7, f_7) = bench_moe(iters, 0x7, x, streams, inject_w);
            let (ms_b, f_b) = bench_moe(iters, 0xB, x, streams, inject_w);
            let (ms_f, f_f) = bench_moe(iters, 0xF, x, streams, inject_w);
            let total_outputs = iters * m * (1024 + 256 + 2048 + 8 * 1024 + 8 * 2048);
            let fallback_pct = (f_f as f64) * 100.0 / (total_outputs as f64);
            let speedup = ms_0 / ms_f;
            eprintln!(
                "qwen4_perf_guard moe_block M={m} x{iters}: off(0x0)={ms_0:.2}ms pre+shdn(0x3)={ms_3:.2}ms(fix={f_3}) +fc1(0x7)={ms_7:.2}ms(fix={f_7}) +fc2(0xB)={ms_b:.2}ms(fix={f_b}) all(0xF)={ms_f:.2}ms(fix={f_f}, {fallback_pct:.4}%) speedup={speedup:.3}x"
            );
            assert!(
                fallback_pct < 0.5,
                "moe_block M={m}: prescale fallback rate {fallback_pct:.4}% exceeded 0.5% ({f_f}/{total_outputs})"
            );
            assert!(
                speedup >= 1.15,
                "moe_block M={m}: prescale regressed below 1.15x vs postscale ({ms_0:.2}ms -> {ms_f:.2}ms, {speedup:.3}x)"
            );
        }
    }

    #[test]
    fn qwen4_individual_fused_handlers_match_unfused() {
        if !has_qwen4_fused_kernels() {
            eprintln!(
                "Qwen4 fused Metal kernels not supported, skipping qwen4_individual_fused_handlers_match_unfused"
            );
            return;
        }
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        let mut seed = 0xdead_beef_cafe_1234u64;
        let rand_f16 = |seed: &mut u64, len: usize, scale: f32| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    let v = (((next_u32(seed) % 21) as f32) - 10.0) * 0.1 * scale;
                    half::f16::from_f32(v).to_bits()
                })
                .collect()
        };

        let m = 3i32;
        let streams = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 8192, 0.5)
                .as_ptr()
                .cast(),
            &[m, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let scale = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 2048, 1.0).as_ptr().cast(),
            &[2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let weight = ctx.keep(Array::from_data(
            rand_f16(&mut seed, 8192, 1.0).as_ptr().cast(),
            &[8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let raw260 = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 260, 0.5).as_ptr().cast(),
            &[m, 260],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let up_raw = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 8192, 0.5)
                .as_ptr()
                .cast(),
            &[m, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let block_out = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 2048, 0.5)
                .as_ptr()
                .cast(),
            &[m, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let shared_out = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 2048, 0.5)
                .as_ptr()
                .cast(),
            &[m, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let gate_raw = ctx.keep(Array::from_data(
            rand_f16(&mut seed, m as usize, 1.0).as_ptr().cast(),
            &[m, 1],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let inject_w = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 4, 1.0).as_ptr().cast(),
            &[m, 4],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let gu_in = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 1024, 0.5)
                .as_ptr()
                .cast(),
            &[m, 1024],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sm_x = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 64, 0.5).as_ptr().cast(),
            &[m, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let sm_g = ctx.keep(Array::from_data(
            rand_f16(&mut seed, (m as usize) * 64, 0.5).as_ptr().cast(),
            &[m, 64],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        for (name, arr) in [
            ("streams", streams),
            ("scale", scale),
            ("weight", weight),
            ("raw260", raw260),
            ("up_raw", up_raw),
            ("block_out", block_out),
            ("shared_out", shared_out),
            ("gate_raw", gate_raw),
            ("inject_w", inject_w),
            ("gu_in", gu_in),
            ("sm_x", sm_x),
            ("sm_g", sm_g),
        ] {
            ctx.bind(&out_ref(name, FP16, false), arr);
        }

        // 1. handle_hc_norm vs unfused_hc_norm
        let n_hcn = make_fused_node(
            "hcn".into(),
            OP_HC_NORM,
            vec![t_inter("streams"), t_inter("scale"), t_inter("weight")],
            vec![out_ref("hcn_out", FP16, false)],
            HashMap::new(),
            HashMap::from([("epsilon".into(), 1e-6f32)]),
        );
        handle_hc_norm(&mut ctx, &n_hcn).unwrap();
        let got_hcn = ctx.resolve(&t_inter("hcn_out")).unwrap();
        let ref_hcn = unfused_hc_norm(&mut ctx, streams, scale, weight, 1e-6).unwrap();
        assert_f16_close(
            &eval_to_f16_bits(ref_hcn, (m as usize) * 8192),
            &eval_to_f16_bits(got_hcn, (m as usize) * 8192),
            2e-3,
            "handle_hc_norm",
        );

        // 2. handle_hc_down_act vs unfused_hc_down_act
        let n_da = make_fused_node(
            "da".into(),
            OP_HC_DOWN_ACT,
            vec![t_inter("raw260")],
            vec![
                out_ref("da_down", FP16, false),
                out_ref("da_inj", FP16, false),
            ],
            HashMap::new(),
            HashMap::new(),
        );
        handle_hc_down_act(&mut ctx, &n_da).unwrap();
        let (ref_down, ref_inj) = unfused_hc_down_act(&mut ctx, raw260).unwrap();
        assert_f16_close(
            &eval_to_f16_bits(ref_down, (m as usize) * 256),
            &eval_to_f16_bits(
                ctx.resolve(&t_inter("da_down")).unwrap(),
                (m as usize) * 256,
            ),
            2e-3,
            "handle_hc_down_act down",
        );
        assert_f16_close(
            &eval_to_f16_bits(ref_inj, (m as usize) * 4),
            &eval_to_f16_bits(ctx.resolve(&t_inter("da_inj")).unwrap(), (m as usize) * 4),
            2e-3,
            "handle_hc_down_act inj",
        );

        // 3. handle_hc_pre_mix_mean vs unfused_hc_pre_mix_mean
        let n_pm = make_fused_node(
            "pm".into(),
            OP_HC_PRE_MIX_MEAN,
            vec![t_inter("streams"), t_inter("up_raw")],
            vec![out_ref("pm_out", FP16, false)],
            HashMap::new(),
            HashMap::new(),
        );
        handle_hc_pre_mix_mean(&mut ctx, &n_pm).unwrap();
        let ref_pm = unfused_hc_pre_mix_mean(&mut ctx, streams, up_raw).unwrap();
        assert_f16_close(
            &eval_to_f16_bits(ref_pm, (m as usize) * 2048),
            &eval_to_f16_bits(
                ctx.resolve(&t_inter("pm_out")).unwrap(),
                (m as usize) * 2048,
            ),
            2e-3,
            "handle_hc_pre_mix_mean",
        );

        // 4. handle_hc_inject & handle_hc_inject_and_norm
        let n_inj = make_fused_node(
            "inj".into(),
            OP_HC_INJECT,
            vec![
                t_inter("streams"),
                t_inter("block_out"),
                t_inter("inject_w"),
            ],
            vec![out_ref("inj_out", FP16, false)],
            HashMap::new(),
            HashMap::new(),
        );
        handle_hc_inject(&mut ctx, &n_inj).unwrap();
        let ref_inj_st = unfused_hc_inject(&mut ctx, streams, block_out, inject_w).unwrap();
        let ref_inj_st_bits = eval_to_f16_bits(ref_inj_st, (m as usize) * 8192);
        assert_f16_close(
            &ref_inj_st_bits,
            &eval_to_f16_bits(
                ctx.resolve(&t_inter("inj_out")).unwrap(),
                (m as usize) * 8192,
            ),
            2e-3,
            "handle_hc_inject",
        );

        let n_inj_n = make_fused_node(
            "inj_n".into(),
            OP_HC_INJECT_AND_NORM,
            vec![
                t_inter("streams"),
                t_inter("block_out"),
                t_inter("inject_w"),
                t_inter("scale"),
                t_inter("weight"),
            ],
            vec![
                out_ref("inj_n_st", FP16, false),
                out_ref("inj_n_nm", FP16, false),
            ],
            HashMap::new(),
            HashMap::from([("epsilon".into(), 1e-6f32)]),
        );
        handle_hc_inject_and_norm(&mut ctx, &n_inj_n).unwrap();
        let ref_inj_nm = unfused_hc_norm(&mut ctx, ref_inj_st, scale, weight, 1e-6).unwrap();
        assert_f16_close(
            &ref_inj_st_bits,
            &eval_to_f16_bits(
                ctx.resolve(&t_inter("inj_n_st")).unwrap(),
                (m as usize) * 8192,
            ),
            2e-3,
            "handle_hc_inject_and_norm streams",
        );
        assert_f16_close(
            &eval_to_f16_bits(ref_inj_nm, (m as usize) * 8192),
            &eval_to_f16_bits(
                ctx.resolve(&t_inter("inj_n_nm")).unwrap(),
                (m as usize) * 8192,
            ),
            2e-3,
            "handle_hc_inject_and_norm norm",
        );

        // 5. handle_split_swiglu vs unfused split + silu * up
        let n_sw = make_fused_node(
            "sw".into(),
            OP_SPLIT_SWIGLU,
            vec![t_inter("gu_in")],
            vec![out_ref("sw_out", FP16, false)],
            HashMap::new(),
            HashMap::new(),
        );
        handle_split_swiglu(&mut ctx, &n_sw).unwrap();
        let mut parts = VectorArray::new();
        assert_eq!(
            unsafe { mlx::mlx_split(parts.as_mut_ptr(), gu_in, 2, -1, stream.as_raw()) },
            0
        );
        let p0 = ctx.keep(parts.get(0));
        let p1 = ctx.keep(parts.get(1));
        let sig_p0 = ctx.unary(mlx::mlx_sigmoid, p0).unwrap();
        let silu_p0 = ctx.mul(p0, sig_p0).unwrap();
        let ref_sw = ctx.mul(silu_p0, p1).unwrap();
        assert_f16_close(
            &eval_to_f16_bits(ref_sw, (m as usize) * 512),
            &eval_to_f16_bits(ctx.resolve(&t_inter("sw_out")).unwrap(), (m as usize) * 512),
            2e-3,
            "handle_split_swiglu",
        );

        // 6. handle_sigmoid_mul vs unfused x * sigmoid(g)
        let n_sm = make_fused_node(
            "sm".into(),
            OP_SIGMOID_MUL,
            vec![t_inter("sm_x"), t_inter("sm_g")],
            vec![out_ref("sm_out", FP16, false)],
            HashMap::new(),
            HashMap::new(),
        );
        handle_sigmoid_mul(&mut ctx, &n_sm).unwrap();
        let sig_g = ctx.unary(mlx::mlx_sigmoid, sm_g).unwrap();
        let ref_sm = ctx.mul(sm_x, sig_g).unwrap();
        assert_f16_close(
            &eval_to_f16_bits(ref_sm, (m as usize) * 64),
            &eval_to_f16_bits(ctx.resolve(&t_inter("sm_out")).unwrap(), (m as usize) * 64),
            2e-3,
            "handle_sigmoid_mul",
        );

        // 7. handle_gated_add_hc_inject & handle_gated_add_hc_inject_and_norm
        let ga_sig = ctx.unary(mlx::mlx_sigmoid, gate_raw).unwrap();
        let ga_scaled = ctx.mul(shared_out, ga_sig).unwrap();
        let ga_sum = ctx.add(block_out, ga_scaled).unwrap();
        let ref_ga_st = unfused_hc_inject(&mut ctx, streams, ga_sum, inject_w).unwrap();
        let ref_ga_nm = unfused_hc_norm(&mut ctx, ref_ga_st, scale, weight, 1e-6).unwrap();
        let ref_ga_st_bits = eval_to_f16_bits(ref_ga_st, (m as usize) * 8192);
        let ref_ga_nm_bits = eval_to_f16_bits(ref_ga_nm, (m as usize) * 8192);

        let n_ga = make_fused_node(
            "ga".into(),
            OP_GATED_ADD_HC_INJECT,
            vec![
                t_inter("streams"),
                t_inter("block_out"),
                t_inter("shared_out"),
                t_inter("gate_raw"),
                t_inter("inject_w"),
            ],
            vec![out_ref("ga_st", FP16, false)],
            HashMap::new(),
            HashMap::new(),
        );
        handle_gated_add_hc_inject(&mut ctx, &n_ga).unwrap();
        assert_f16_close(
            &ref_ga_st_bits,
            &eval_to_f16_bits(ctx.resolve(&t_inter("ga_st")).unwrap(), (m as usize) * 8192),
            2e-3,
            "handle_gated_add_hc_inject",
        );

        let n_ga_n = make_fused_node(
            "ga_n".into(),
            OP_GATED_ADD_HC_INJECT_AND_NORM,
            vec![
                t_inter("streams"),
                t_inter("block_out"),
                t_inter("shared_out"),
                t_inter("gate_raw"),
                t_inter("inject_w"),
                t_inter("scale"),
                t_inter("weight"),
            ],
            vec![
                out_ref("ga_n_st", FP16, false),
                out_ref("ga_n_nm", FP16, false),
            ],
            HashMap::new(),
            HashMap::from([("epsilon".into(), 1e-6f32)]),
        );
        handle_gated_add_hc_inject_and_norm(&mut ctx, &n_ga_n).unwrap();
        assert_f16_close(
            &ref_ga_st_bits,
            &eval_to_f16_bits(
                ctx.resolve(&t_inter("ga_n_st")).unwrap(),
                (m as usize) * 8192,
            ),
            2e-3,
            "handle_gated_add_hc_inject_and_norm streams",
        );
        assert_f16_close(
            &ref_ga_nm_bits,
            &eval_to_f16_bits(
                ctx.resolve(&t_inter("ga_n_nm")).unwrap(),
                (m as usize) * 8192,
            ),
            2e-3,
            "handle_gated_add_hc_inject_and_norm norm",
        );
    }

    #[test]
    fn qwen4_fusion_graph_index_unaligned_nested_and_rank_guards() {
        use crate::engine::{InitData, SubgraphDesc};

        // 1. Unaligned InitData reads for I64, I32, FP32, FP16, BF16.
        let mut raw_buf = [0u8; 32];
        let off = 1usize; // intentionally 1-byte misaligned
        raw_buf[off..off + 8].copy_from_slice(&(-1i64).to_le_bytes());
        raw_buf[off + 8..off + 16].copy_from_slice(&2048i64.to_le_bytes());
        let i64_ref = TensorRef {
            name: "u_i64".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            init: Some(InitData {
                data: unsafe { raw_buf.as_ptr().add(off) }.cast(),
                dtype: I64,
                shape: vec![2],
                count: 2,
                owned: None,
            }),
            constant: true,
            shape_const: true,
        };
        let mut raw_i32 = [0u8; 16];
        raw_i32[1..5].copy_from_slice(&(-1i32).to_le_bytes());
        raw_i32[5..9].copy_from_slice(&256i32.to_le_bytes());
        let i32_ref = TensorRef {
            name: "u_i32".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            init: Some(InitData {
                data: unsafe { raw_i32.as_ptr().add(1) }.cast(),
                dtype: I32,
                shape: vec![2],
                count: 2,
                owned: None,
            }),
            constant: true,
            shape_const: true,
        };
        let mut raw_f32 = [0u8; 8];
        raw_f32[1..5].copy_from_slice(&0.25f32.to_le_bytes());
        let f32_ref = TensorRef {
            name: "u_f32".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            init: Some(InitData {
                data: unsafe { raw_f32.as_ptr().add(1) }.cast(),
                dtype: FP32,
                shape: vec![],
                count: 1,
                owned: None,
            }),
            constant: true,
            shape_const: true,
        };
        let mut raw_f16 = [0u8; 8];
        raw_f16[1..3].copy_from_slice(&f16::from_f32(1.5).to_bits().to_le_bytes());
        let f16_ref = TensorRef {
            name: "u_f16".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            init: Some(InitData {
                data: unsafe { raw_f16.as_ptr().add(1) }.cast(),
                dtype: FP16,
                shape: vec![1],
                count: 1,
                owned: None,
            }),
            constant: true,
            shape_const: true,
        };
        let mut raw_bf16 = [0u8; 8];
        raw_bf16[1..3].copy_from_slice(&bf16::from_f32(2.5).to_bits().to_le_bytes());
        let bf16_ref = TensorRef {
            name: "u_bf16".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            init: Some(InitData {
                data: unsafe { raw_bf16.as_ptr().add(1) }.cast(),
                dtype: BF16,
                shape: vec![],
                count: 1,
                owned: None,
            }),
            constant: true,
            shape_const: true,
        };
        // 2. High-rank [1, 1, 1] constant must be rejected by const_f32_scalar.
        let rank3_init = TensorRef {
            name: "rank3_init".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            init: Some(InitData {
                data: unsafe { raw_f32.as_ptr().add(1) }.cast(),
                dtype: FP32,
                shape: vec![1, 1, 1],
                count: 1,
                owned: None,
            }),
            constant: true,
            shape_const: true,
        };

        let mut const_rank3_node = mk_node(
            "c_rank3",
            "",
            "Constant",
            vec![],
            vec![out_ref("c_r3_out", FP32, false)],
            vec![],
            vec![],
            vec![],
        );
        const_rank3_node.tensors.insert(
            "value".to_string(),
            ConstTensor {
                dtype: FP32,
                shape: vec![1, 1, 1],
                count: 1,
                data: 0.25f32.to_le_bytes().to_vec(),
            },
        );
        let mut const_bf16_node = mk_node(
            "c_bf16",
            "",
            "Constant",
            vec![],
            vec![out_ref("c_bf16_out", BF16, false)],
            vec![],
            vec![],
            vec![],
        );
        const_bf16_node.tensors.insert(
            "value".to_string(),
            ConstTensor {
                dtype: BF16,
                shape: vec![1],
                count: 1,
                data: bf16::from_f32(2.5).to_bits().to_le_bytes().to_vec(),
            },
        );

        // 3. Nested subgraph output_names must register the outer control-flow node as consumer.
        let mut outer_if = mk_node(
            "outer_if",
            "",
            "If",
            vec![t_ctx("cond0")],
            vec![out_ref("if_out", FP16, false)],
            vec![],
            vec![],
            vec![],
        );
        let mut inner_if = mk_node(
            "inner_if",
            "",
            "If",
            vec![t_ctx("cond1")],
            vec![out_ref("inner_out", FP16, false)],
            vec![],
            vec![],
            vec![],
        );
        inner_if.subgraphs.push(SubgraphDesc {
            local_initializer_names: vec![],
            attr_name: "then_branch".to_string(),
            input_names: vec![],
            output_names: vec!["captured_by_nested_out".to_string()],
            nodes: vec![],
        });
        outer_if.subgraphs.push(SubgraphDesc {
            local_initializer_names: vec![],
            attr_name: "then_branch".to_string(),
            input_names: vec![],
            output_names: vec!["inner_out".to_string()],
            nodes: vec![inner_if],
        });
        let prod = mk_node(
            "prod",
            "",
            "Identity",
            vec![t_ctx("x")],
            vec![out_ref("captured_by_nested_out", FP16, false)],
            vec![],
            vec![],
            vec![],
        );

        let nodes = vec![const_rank3_node, const_bf16_node, prod, outer_if];
        let g = GraphIndex::build(&nodes);
        assert_eq!(g.const_i64s(&i64_ref), Some(vec![-1, 2048]));
        assert_eq!(g.const_i64s(&i32_ref), Some(vec![-1, 256]));
        assert_eq!(g.const_f32_scalar(&f32_ref), Some(0.25));
        assert_eq!(g.const_f32_scalar(&f16_ref), Some(1.5));
        assert_eq!(g.const_f32_scalar(&bf16_ref), Some(2.5));
        assert_eq!(g.const_f32_scalar(&t_inter("c_bf16_out")), Some(2.5));
        assert_eq!(g.const_f32_scalar(&rank3_init), None);
        assert_eq!(g.const_f32_scalar(&t_inter("c_r3_out")), None);
        assert_eq!(g.consumer_list(&nodes[2].outputs[0].name), &[3]);
        assert_eq!(g.single_consumer(&nodes[2].outputs[0]), Some(3));
    }

    #[test]
    fn qwen4_fusion_gdn_domain_and_moe_reshape_rank_guards() {
        // 1. fuse_gdn_fp16_gates must ignore custom-domain GatedDeltaNet nodes.
        let g_prod = mk_node(
            "g_prod",
            "",
            "Identity",
            vec![t_ctx("g_in")],
            vec![out_ref("g_fp16", FP16, false)],
            vec![],
            vec![],
            vec![],
        );
        let custom_cast = mk_node(
            "cast_g",
            "",
            "Cast",
            vec![t_inter("g_fp16")],
            vec![out_ref("g_f32", FP32, false)],
            vec![(
                "to",
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT as i64,
            )],
            vec![],
            vec![],
        );
        let custom_gdn = mk_node(
            "custom_gdn",
            "custom.domain",
            "GatedDeltaNet",
            vec![
                t_ctx("q"),
                t_ctx("k"),
                t_ctx("v"),
                t_ctx("st"),
                t_inter("g_f32"),
                t_ctx("beta"),
            ],
            vec![out_ref("out", FP16, false)],
            vec![],
            vec![],
            vec![],
        );
        let mut custom_nodes = vec![g_prod.clone(), custom_cast.clone(), custom_gdn];
        assert_eq!(fuse_gdn_fp16_gates(&mut custom_nodes), 0);
        assert_eq!(custom_nodes[2].inputs[4].name, "g_f32");

        let ms_gdn = mk_node(
            "ms_gdn",
            "com.microsoft",
            "GatedDeltaNet",
            vec![
                t_ctx("q"),
                t_ctx("k"),
                t_ctx("v"),
                t_ctx("st"),
                t_inter("g_f32"),
                t_ctx("beta"),
            ],
            vec![out_ref("out", FP16, false)],
            vec![],
            vec![],
            vec![],
        );
        let mut ms_nodes = vec![g_prod, custom_cast, ms_gdn];
        assert_eq!(fuse_gdn_fp16_gates(&mut ms_nodes), 1);
        assert_eq!(ms_nodes[2].inputs[4].name, "g_fp16");

        // 2. fuse_moe_block reshape rank preservation / rejection.
        let t_init_meta =
            |name: &str, shape: &[i64], dtype: ort::ONNXTensorElementDataType| -> TensorRef {
                TensorRef {
                    name: name.to_string(),
                    source: Src::Initializer,
                    ctx_index: 0,
                    init: Some(crate::engine::InitData {
                        data: std::ptr::null(),
                        dtype,
                        shape: shape.to_vec(),
                        count: 0,
                        owned: None,
                    }),
                    constant: true,
                    shape_const: true,
                }
            };
        let build_moe_graph = |sh_gate_uses_2d: bool| -> Vec<NodeDesc> {
            let c_shape = mk_const_i64("shape_2d", &[-1, 2048]);
            let rs_x = mk_node(
                "rs_x",
                "",
                "Reshape",
                vec![t_ctx("x_3d"), t_inter("shape_2d")],
                vec![out_ref("x_2d", FP16, false)],
                vec![],
                vec![],
                vec![],
            );
            let sh_gu = mk_node(
                "sh_gu",
                "com.microsoft",
                "MatMulNBits",
                vec![
                    t_inter("x_2d"),
                    t_init_meta("sh_gu_w", &[1024, 64, 16], UINT8),
                    t_init_meta("sh_gu_s", &[1024, 64], FP16),
                ],
                vec![out_ref("sh_gu_out", FP16, false)],
                vec![("K", 2048), ("N", 1024), ("bits", 4), ("block_size", 32)],
                vec![],
                vec![],
            );
            let swiglu = make_fused_node(
                "swiglu".to_string(),
                OP_SPLIT_SWIGLU,
                vec![t_inter("sh_gu_out")],
                vec![out_ref("sw_out", FP16, false)],
                HashMap::new(),
                HashMap::new(),
            );
            let sh_dn = mk_node(
                "sh_dn",
                "com.microsoft",
                "MatMulNBits",
                vec![
                    t_inter("sw_out"),
                    t_init_meta("sh_dn_w", &[2048, 16, 16], UINT8),
                    t_init_meta("sh_dn_s", &[2048, 16], FP16),
                ],
                vec![out_ref("sh_dn_out", FP16, false)],
                vec![("K", 512), ("N", 2048), ("bits", 4), ("block_size", 32)],
                vec![],
                vec![],
            );
            let gate_x = if sh_gate_uses_2d {
                t_inter("x_2d")
            } else {
                t_ctx("x_3d")
            };
            let sh_gate = mk_node(
                "sh_gate",
                "com.microsoft",
                "MatMulNBits",
                vec![
                    gate_x,
                    t_init_meta("sh_gate_w", &[1, 64, 16], UINT8),
                    t_init_meta("sh_gate_s", &[1, 64], FP16),
                ],
                vec![out_ref("sh_gate_out", FP16, false)],
                vec![("K", 2048), ("N", 1), ("bits", 4), ("block_size", 32)],
                vec![],
                vec![],
            );
            let router = mk_node(
                "router",
                "com.microsoft",
                "MatMulNBits",
                vec![
                    t_inter("x_2d"),
                    t_init_meta("router_w", &[256, 64, 16], UINT8),
                    t_init_meta("router_s", &[256, 64], FP16),
                ],
                vec![out_ref("router_out", FP16, false)],
                vec![("K", 2048), ("N", 256), ("bits", 4), ("block_size", 32)],
                vec![],
                vec![],
            );
            let qmoe = mk_node(
                "qmoe",
                "com.microsoft",
                "QMoE",
                vec![
                    t_inter("x_2d"),
                    t_inter("router_out"),
                    t_init_meta("fc1_w", &[256, 1024, 1024], UINT8),
                    t_init_meta("fc1_s", &[256, 1024, 64], FP16),
                    t_empty(),
                    t_init_meta("fc2_w", &[256, 2048, 256], UINT8),
                    t_init_meta("fc2_s", &[256, 2048, 16], FP16),
                    t_empty(),
                ],
                vec![out_ref("qmoe_out", FP16, false)],
                vec![
                    ("expert_weight_bits", 4),
                    ("block_size", 32),
                    ("k", 8),
                    ("normalize_routing_weights", 1),
                    ("use_sparse_mixer", 0),
                    ("swiglu_fusion", 1),
                ],
                vec![],
                vec![("activation_type", "swiglu")],
            );
            let ga = make_fused_node(
                "ga".to_string(),
                OP_GATED_ADD_HC_INJECT,
                vec![
                    t_ctx("streams"),
                    t_inter("qmoe_out"),
                    t_inter("sh_dn_out"),
                    t_inter("sh_gate_out"),
                    t_ctx("inject_w"),
                ],
                vec![out_ref("out_streams", FP16, false)],
                HashMap::new(),
                HashMap::new(),
            );

            vec![
                c_shape, rs_x, sh_gu, swiglu, sh_dn, sh_gate, router, qmoe, ga,
            ]
        };

        // Case A: sh_gate takes x_3d while sh_gu takes x_2d -> must NOT fuse.
        let mut mismatch_nodes = build_moe_graph(false);
        assert_eq!(fuse_moe_block(&mut mismatch_nodes), 0);

        // Case B: all branches take x_2d -> must fuse and preserve x_2d (not strip to x_3d).
        let mut matched_nodes = build_moe_graph(true);
        assert_eq!(fuse_moe_block(&mut matched_nodes), 1);
        let fused = matched_nodes
            .iter()
            .find(|n| n.op_type == OP_MOE_BLOCK)
            .expect("expected fused Qwen4MoeBlock");
        assert_eq!(fused.inputs[0].name, "x_2d");
    }

    #[test]
    fn qwen4_inject_kernels_preserve_fp16_rounding_boundary() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
            return;
        }
        let null_arr = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        let mut err = [0 as c_char; 256];

        // Exact FP16 Mul->Add vs FMA-contracted test vectors:
        // Case 0 (cancellation):
        //   bo = 1 + 2^-10 (0x3c01), w = 1 + 2^-10 (0x3c01), st = -(1 + 2^-9) (0xbc02)
        //   Unfused FP16: half(bo * w) = 1 + 2^-9 (0x3c02), st + prod = 0.0 (0x0000).
        //   Contracted FMA: fma(bo, w, st) = 2^-20 (0x0010) != 0.
        // Case 1 (overflow):
        //   bo = 65504.0 (0x7bff), w = 1 + 2^-10 (0x3c01), st = -65504.0 (0xfbff)
        //   Unfused FP16: half(bo * w) = +inf (0x7c00), st + prod = +inf (0x7c00).
        //   Contracted FMA: fma(bo, w, st) = 64.0 (0x5400, finite).
        let mut streams_bits = vec![0u16; 8192];
        let mut bo_bits = vec![0u16; 2048];
        let inject_bits = [0x3c01u16, 0x3c01, 0x3c00, 0x3c00]; // s0,s1: 1+2^-10; s2,s3: 1.0
        // Stream 0, lane 0: cancellation; lane 1: overflow
        streams_bits[0] = 0xbc02;
        streams_bits[1] = 0xfbff;
        bo_bits[0] = 0x3c01;
        bo_bits[1] = 0x7bff;

        let streams = ctx.keep(Array::from_data(
            streams_bits.as_ptr().cast(),
            &[1, 8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let block_out = ctx.keep(Array::from_data(
            bo_bits.as_ptr().cast(),
            &[1, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let inject_w = ctx.keep(Array::from_data(
            inject_bits.as_ptr().cast(),
            &[1, 4],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let ones_2048 = vec![0x3c00u16; 2048];
        let ones_8192 = vec![0x3c00u16; 8192];
        let next_scale = ctx.keep(Array::from_data(
            ones_2048.as_ptr().cast(),
            &[2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let next_weight = ctx.keep(Array::from_data(
            ones_8192.as_ptr().cast(),
            &[8192],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        // 1. Qwen4HcInject
        let mut out_raw = null_arr;
        assert_eq!(
            unsafe {
                onnxrt_mlx_qwen4_hc_inject(
                    &mut out_raw,
                    streams,
                    block_out,
                    inject_w,
                    stream.as_raw(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            0
        );
        let out_arr = ctx.keep(Array::from_raw(out_raw));
        let bits = eval_to_f16_bits(out_arr, 8192);
        assert_eq!(bits[0], 0x0000, "HcInject contracted FMA on cancellation");
        assert_eq!(bits[1], 0x7c00, "HcInject contracted FMA on overflow");

        // 2. Qwen4HcInjectAndNorm
        let mut os_raw = null_arr;
        let mut on_raw = null_arr;
        assert_eq!(
            unsafe {
                onnxrt_mlx_qwen4_hc_inject_and_norm(
                    &mut os_raw,
                    &mut on_raw,
                    streams,
                    block_out,
                    inject_w,
                    next_scale,
                    next_weight,
                    1e-6,
                    stream.as_raw(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            0
        );
        let os_arr = ctx.keep(Array::from_raw(os_raw));
        let _on_arr = ctx.keep(Array::from_raw(on_raw));
        let bits = eval_to_f16_bits(os_arr, 8192);
        assert_eq!(
            bits[0], 0x0000,
            "HcInjectAndNorm contracted FMA on cancellation"
        );
        assert_eq!(
            bits[1], 0x7c00,
            "HcInjectAndNorm contracted FMA on overflow"
        );

        // 3. Qwen4GatedAddHcInject & Qwen4GatedAddHcInjectAndNorm:
        // gate_raw = 2^-9 (0x1800) -> g = half(sigmoid(2^-9)) = 0.5 + 2^-11 (0x3801).
        // Stream 2 (w=1.0, st=0.0): checks inner bo = x + y * g boundary:
        //   y = 1 + 2^-10 (0x3c01), x = -(0.5 + 2^-10) (0xb802)
        //   Unfused FP16: half(y * g) = 0.5 + 2^-10 (0x3802), x + prod = 0.0 (0x0000).
        //   Contracted FMA: fma(y, g, x) = 2^-21 (0x0008) != 0.
        // Stream 0 (w=1+2^-10, st=-65504.0 at lane 1): checks outer st + bo * w overflow boundary
        //   with x[1]=65504.0, y[1]=0.0 -> bo[1]=65504.0 -> half(bo*w)=+inf -> st+prod=+inf (0x7c00).
        let mut x_bits = vec![0u16; 2048];
        let mut y_bits = vec![0u16; 2048];
        x_bits[0] = 0xb802;
        y_bits[0] = 0x3c01;
        x_bits[1] = 0x7bff;
        y_bits[1] = 0x0000;
        let gate_bits = [0x1800u16];
        let x_arr = ctx.keep(Array::from_data(
            x_bits.as_ptr().cast(),
            &[1, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let y_arr = ctx.keep(Array::from_data(
            y_bits.as_ptr().cast(),
            &[1, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let g_arr = ctx.keep(Array::from_data(
            gate_bits.as_ptr().cast(),
            &[1, 1],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        let mut ga_raw = null_arr;
        assert_eq!(
            unsafe {
                onnxrt_mlx_qwen4_gated_add_hc_inject(
                    &mut ga_raw,
                    streams,
                    x_arr,
                    y_arr,
                    g_arr,
                    inject_w,
                    stream.as_raw(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            0
        );
        let ga_arr = ctx.keep(Array::from_raw(ga_raw));
        let bits = eval_to_f16_bits(ga_arr, 8192);
        assert_eq!(
            bits[2 * 2048],
            0x0000,
            "GatedAddHcInject contracted FMA on inner x + y*g"
        );
        assert_eq!(
            bits[1], 0x7c00,
            "GatedAddHcInject contracted FMA on outer st + bo*w overflow"
        );

        let mut gan_s_raw = null_arr;
        let mut gan_n_raw = null_arr;
        assert_eq!(
            unsafe {
                onnxrt_mlx_qwen4_gated_add_hc_inject_and_norm(
                    &mut gan_s_raw,
                    &mut gan_n_raw,
                    streams,
                    x_arr,
                    y_arr,
                    g_arr,
                    inject_w,
                    next_scale,
                    next_weight,
                    1e-6,
                    stream.as_raw(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            0
        );
        let gan_s_arr = ctx.keep(Array::from_raw(gan_s_raw));
        let _gan_n_arr = ctx.keep(Array::from_raw(gan_n_raw));
        let bits = eval_to_f16_bits(gan_s_arr, 8192);
        assert_eq!(
            bits[2 * 2048],
            0x0000,
            "GatedAddHcInjectAndNorm contracted FMA on inner x + y*g"
        );
        assert_eq!(
            bits[1], 0x7c00,
            "GatedAddHcInjectAndNorm contracted FMA on outer st + bo*w overflow"
        );
    }

    #[test]
    fn fuse_hc_norm_rejects_mixed_type_fp32_reshape() {
        let mut nodes = vec![
            mk_const_i64("sh1", &[-1, 4, 2048]),
            mk_const_i64("sh2", &[-1, 8192]),
            mk_const_meta("scale", &[2048], FP16),
            mk_const_meta("weight", &[8192], FP16),
            mk_node(
                "r1",
                "",
                "Reshape",
                vec![t_ctx("streams_fp32"), t_inter("sh1")],
                vec![out_ref("r1_out", FP32, false)],
                vec![],
                vec![],
                vec![],
            ),
            mk_node(
                "norm",
                "",
                "SimplifiedLayerNormalization",
                vec![t_inter("r1_out"), t_inter("scale")],
                vec![out_ref("n_out", FP16, false)],
                vec![("axis", -1), ("stash_type", 1)],
                vec![],
                vec![],
            ),
            mk_node(
                "r2",
                "",
                "Reshape",
                vec![t_inter("n_out"), t_inter("sh2")],
                vec![out_ref("r2_out", FP16, false)],
                vec![],
                vec![],
                vec![],
            ),
            mk_node(
                "mul",
                "",
                "Mul",
                vec![t_inter("r2_out"), t_inter("weight")],
                vec![out_ref("hc_norm_out", FP16, true)],
                vec![],
                vec![],
                vec![],
            ),
        ];
        assert_eq!(fuse_hc_norm(&mut nodes), 0);
        assert!(nodes.iter().all(|n| n.op_type != OP_HC_NORM));
    }

    #[test]
    fn fuse_sigmoid_mul_respects_shapeless_plan() {
        let make_silu = || {
            vec![
                mk_node(
                    "sig",
                    "",
                    "Sigmoid",
                    vec![t_ctx("x")],
                    vec![out_ref("s", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "mul",
                    "",
                    "Mul",
                    vec![t_ctx("x"), t_inter("s")],
                    vec![out_ref("y", FP16, true)],
                    vec![],
                    vec![],
                    vec![],
                ),
            ]
        };

        let mut shapeless_nodes = make_silu();
        assert!(all_nodes_allow_shapeless(&shapeless_nodes));
        fuse_plan_nodes_unconditional(&mut shapeless_nodes, true, true);
        assert!(
            shapeless_nodes.iter().all(|n| n.op_type != OP_SIGMOID_MUL),
            "shapeless-compatible plan must not rewrite Sigmoid->Mul into ShapeKeyedOnly"
        );
        assert!(all_nodes_allow_shapeless(&shapeless_nodes));

        let mut keyed_nodes = make_silu();
        let mut barrier = mk_node(
            "barrier",
            "",
            "Identity",
            vec![t_ctx("z")],
            vec![out_ref("z_out", FP16, true)],
            vec![],
            vec![],
            vec![],
        );
        barrier.compile_shape_safety = CompileShapeSafety::ShapeKeyedOnly { reason: "test" };
        keyed_nodes.push(barrier);
        fuse_plan_nodes_unconditional(&mut keyed_nodes, true, true);
        assert!(
            keyed_nodes.iter().any(|n| n.op_type == OP_SIGMOID_MUL),
            "already shape-keyed plan should still fuse Sigmoid->Mul"
        );
    }

    #[test]
    fn fuse_plan_nodes_preserves_shapeless_plan_for_hc_norm_and_hc_inject() {
        let t_const_inter = |name: &str| {
            let mut r = t_inter(name);
            r.constant = true;
            r
        };
        let make_nodes = || {
            vec![
                mk_const_i64("sh1", &[-1, 4, 2048]),
                mk_const_i64("sh2", &[-1, 8192]),
                mk_const_i64("ax_m2", &[-2]),
                mk_const_i64("ax_m1", &[-1]),
                mk_const_meta("scale", &[2048], FP16),
                mk_const_meta("weight", &[8192], FP16),
                mk_node(
                    "r1",
                    "",
                    "Reshape",
                    vec![t_ctx("streams"), t_const_inter("sh1")],
                    vec![out_ref("r1_out", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "norm",
                    "",
                    "SimplifiedLayerNormalization",
                    vec![t_inter("r1_out"), t_const_inter("scale")],
                    vec![out_ref("n_out", FP16, false)],
                    vec![("axis", -1), ("stash_type", 1)],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "r2",
                    "",
                    "Reshape",
                    vec![t_inter("n_out"), t_const_inter("sh2")],
                    vec![out_ref("r2_out", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "mul_norm",
                    "",
                    "Mul",
                    vec![t_inter("r2_out"), t_const_inter("weight")],
                    vec![out_ref("hc_norm_out", FP16, true)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "u_bo",
                    "",
                    "Unsqueeze",
                    vec![t_ctx("branch_out"), t_const_inter("ax_m2")],
                    vec![out_ref("bo_u", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "u_iw",
                    "",
                    "Unsqueeze",
                    vec![t_ctx("inject_w"), t_const_inter("ax_m1")],
                    vec![out_ref("iw_u", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "mul_inj",
                    "",
                    "Mul",
                    vec![t_inter("bo_u"), t_inter("iw_u")],
                    vec![out_ref("inj_m", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "r_inj",
                    "",
                    "Reshape",
                    vec![t_inter("inj_m"), t_const_inter("sh2")],
                    vec![out_ref("inj_r", FP16, false)],
                    vec![],
                    vec![],
                    vec![],
                ),
                mk_node(
                    "add_inj",
                    "",
                    "Add",
                    vec![t_ctx("streams"), t_inter("inj_r")],
                    vec![out_ref("injected", FP16, true)],
                    vec![],
                    vec![],
                    vec![],
                ),
            ]
        };

        let mut shapeless = make_nodes();
        assert!(crate::compiled::decode_enabled(false, &shapeless));
        fuse_plan_nodes_unconditional(&mut shapeless, true, true);
        assert!(shapeless.iter().all(|n| n.op_type != OP_HC_NORM));
        assert!(shapeless.iter().all(|n| n.op_type != OP_HC_INJECT));
        assert!(crate::compiled::decode_enabled(false, &shapeless));

        let mut keyed = make_nodes();
        let mut barrier = mk_node(
            "barrier",
            "",
            "Identity",
            vec![t_ctx("z")],
            vec![out_ref("z_out", FP16, true)],
            vec![],
            vec![],
            vec![],
        );
        barrier.compile_shape_safety = CompileShapeSafety::ShapeKeyedOnly { reason: "test" };
        keyed.push(barrier);
        fuse_plan_nodes_unconditional(&mut keyed, true, true);
        assert!(keyed.iter().any(|n| n.op_type == OP_HC_NORM));
        assert!(keyed.iter().any(|n| n.op_type == OP_HC_INJECT));
    }

    #[test]
    fn apply_rewrites_preserves_surviving_node_ids_and_inherits_replaced_id() {
        let mut dead_const = mk_const_i64("unused_const", &[1]);
        dead_const.node_id = 11;
        let mut sig = mk_node(
            "sig",
            "",
            "Sigmoid",
            vec![t_ctx("x")],
            vec![out_ref("s", FP16, false)],
            vec![],
            vec![],
            vec![],
        );
        sig.node_id = 42;
        let mut mul = mk_node(
            "mul",
            "",
            "Mul",
            vec![t_ctx("x"), t_inter("s")],
            vec![out_ref("y", FP16, true)],
            vec![],
            vec![],
            vec![],
        );
        mul.node_id = 77;
        let mut anchor = mk_node(
            "anchor",
            "",
            "Identity",
            vec![t_ctx("z")],
            vec![out_ref("z_out", FP16, true)],
            vec![],
            vec![],
            vec![],
        );
        anchor.node_id = 103;
        anchor.compile_shape_safety = CompileShapeSafety::ShapeKeyedOnly { reason: "test" };

        let mut nodes = vec![dead_const, sig, mul, anchor];
        fuse_plan_nodes_unconditional(&mut nodes, false, false);

        assert_eq!(nodes.len(), 2);
        let fused = nodes
            .iter()
            .find(|n| n.op_type == OP_SIGMOID_MUL)
            .expect("expected fused SigmoidMul");
        assert_eq!(fused.node_id, 77);
        let surviving = nodes
            .iter()
            .find(|n| n.name == "anchor")
            .expect("expected surviving anchor");
        assert_eq!(surviving.node_id, 103);
    }

    #[test]
    fn dflash2_dynconv_gpu_fp16_and_fp32_parity_and_rounding_boundaries() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !crate::ops::packed_matmul::supports_nax_matmul(&ctx) {
            return;
        }

        let eval_f32 = |arr: mlx::mlx_array, count: usize| -> Vec<f32> {
            let rc = unsafe { mlx::mlx_array_eval(arr) };
            assert_eq!(rc, 0, "mlx_array_eval failed");
            let ptr = unsafe { mlx::mlx_array_data_float32(arr) };
            assert!(!ptr.is_null());
            unsafe { std::slice::from_raw_parts(ptr, count) }.to_vec()
        };

        let f16_add = |a: u16, b: u16| -> u16 {
            half::f16::from_f32(half::f16::from_bits(a).to_f32() + half::f16::from_bits(b).to_f32())
                .to_bits()
        };
        let f16_mul = |a: u16, b: u16| -> u16 {
            half::f16::from_f32(half::f16::from_bits(a).to_f32() * half::f16::from_bits(b).to_f32())
                .to_bits()
        };

        let ref_fp16 = |x: &[u16],
                        kp: &[u16],
                        b0: &[u16],
                        b1: &[u16],
                        mask: &[u16],
                        t_len: usize,
                        delta_pair: usize|
         -> Vec<u16> {
            let mut out = vec![0u16; t_len * 2048];
            for t in 0..t_len {
                let prev_t = t.saturating_sub(1);
                let kp_base = t * 512 + delta_pair * 256;
                let m = mask[t];
                for col in 0..2048 {
                    let g = col / 16;
                    let c0 = f16_add(b0[col], kp[kp_base + g]);
                    let c1 = f16_add(b1[col], kp[kp_base + 128 + g]);
                    let p0 = f16_mul(x[t * 2048 + col], c0);
                    let p1 = f16_mul(x[prev_t * 2048 + col], c1);
                    let p1m = f16_mul(p1, m);
                    out[t * 2048 + col] = f16_add(p0, p1m);
                }
            }
            out
        };

        let ref_fp32 = |x: &[u16],
                        kp: &[u16],
                        b0: &[u16],
                        b1: &[u16],
                        mask: &[u16],
                        t_len: usize,
                        delta_pair: usize|
         -> Vec<f32> {
            let mut out = vec![0.0f32; t_len * 2048];
            for t in 0..t_len {
                let prev_t = t.saturating_sub(1);
                let kp_base = t * 512 + delta_pair * 256;
                let m = half::f16::from_bits(mask[t]).to_f32();
                for col in 0..2048 {
                    let g = col / 16;
                    let c0 = half::f16::from_bits(f16_add(b0[col], kp[kp_base + g])).to_f32();
                    let c1 = half::f16::from_bits(f16_add(b1[col], kp[kp_base + 128 + g])).to_f32();
                    let x_cur = half::f16::from_bits(x[t * 2048 + col]).to_f32();
                    let x_prv = half::f16::from_bits(x[prev_t * 2048 + col]).to_f32();
                    let p0 = x_cur * c0;
                    let p1 = x_prv * c1;
                    let p1m = p1 * m;
                    out[t * 2048 + col] = p0 + p1m;
                }
            }
            out
        };

        let mut seed = 0xd1a5_2026_c0de_5123u64;
        let rand_f16 = |seed: &mut u64, n: usize, scale: f32| -> Vec<u16> {
            (0..n)
                .map(|_| {
                    let v = ((next_u32(seed) % 2001) as f32 / 1000.0 - 1.0) * scale;
                    half::f16::from_f32(v).to_bits()
                })
                .collect()
        };

        // 1. Randomized GPU parity for T=1 (first-token shift only) and T=5 (first-token shift +
        //    shifted rows) with nontrivial masks (0, 1, fractional, negative, >1), across both
        //    delta_pair values (0 and 1) and both output dtypes (FP16 and FP32 finish).
        let cases: &[(usize, &[f32])] = &[
            (1, &[0.75]),
            (5, &[0.75, 0.0, 1.0, -0.5, 1.25]),
            (5, &[0.0, 1.0, -0.25, 0.5, -1.5]),
        ];
        for (case_idx, &(t_len, mask_f32)) in cases.iter().enumerate() {
            let x_bits = rand_f16(&mut seed, t_len * 2048, 1.5);
            let kp_bits = rand_f16(&mut seed, t_len * 512, 0.75);
            let b0_bits = rand_f16(&mut seed, 2048, 1.0);
            let b1_bits = rand_f16(&mut seed, 2048, 1.0);
            let mask_bits: Vec<u16> = mask_f32
                .iter()
                .map(|&v| half::f16::from_f32(v).to_bits())
                .collect();

            let x_arr = ctx.keep(Array::from_data(
                x_bits.as_ptr().cast(),
                &[t_len as i32, 2048],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let kp_arr = ctx.keep(Array::from_data(
                kp_bits.as_ptr().cast(),
                &[t_len as i32, 512],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let b0_arr = ctx.keep(Array::from_data(
                b0_bits.as_ptr().cast(),
                &[1, 128, 16],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let b1_arr = ctx.keep(Array::from_data(
                b1_bits.as_ptr().cast(),
                &[1, 128, 16],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let mask_arr = ctx.keep(Array::from_data(
                mask_bits.as_ptr().cast(),
                &[t_len as i32, 1],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));

            for delta_pair in 0..=1i32 {
                for out_fp32 in 0..=1i32 {
                    let mut err = [0 as c_char; 256];
                    let direct_out = ctx
                        .emit(|res, s| unsafe {
                            onnxrt_mlx_dflash2_dynconv(
                                res,
                                x_arr,
                                kp_arr,
                                b0_arr,
                                b1_arr,
                                mask_arr,
                                delta_pair,
                                out_fp32,
                                s,
                                err.as_mut_ptr(),
                                err.len(),
                            )
                        })
                        .unwrap_or_else(|_| {
                            panic!(
                                "onnxrt_mlx_dflash2_dynconv failed (case={case_idx}, dp={delta_pair}, fp32={out_fp32}): {}",
                                c_err_string(&err)
                            )
                        });

                    // Also exercise handle_dflash2_dynconv dispatch end-to-end on the GPU stream.
                    let tag = format!("c{case_idx}_dp{delta_pair}_f{out_fp32}");
                    let out_dt = if out_fp32 != 0 { FP32 } else { FP16 };
                    let x_n = format!("x_{tag}");
                    let kp_n = format!("kp_{tag}");
                    let b0_n = format!("b0_{tag}");
                    let b1_n = format!("b1_{tag}");
                    let m_n = format!("m_{tag}");
                    let y_n = format!("y_{tag}");
                    ctx.bind(&out_ref(&x_n, FP16, false), x_arr);
                    ctx.bind(&out_ref(&kp_n, FP16, false), kp_arr);
                    ctx.bind(&out_ref(&b0_n, FP16, false), b0_arr);
                    ctx.bind(&out_ref(&b1_n, FP16, false), b1_arr);
                    ctx.bind(&out_ref(&m_n, FP16, false), mask_arr);
                    let dc_node = make_fused_node(
                        format!("dc_{tag}"),
                        OP_DFLASH2_DYNCONV,
                        vec![
                            t_inter(&x_n),
                            t_inter(&kp_n),
                            t_inter(&b0_n),
                            t_inter(&b1_n),
                            t_inter(&m_n),
                        ],
                        vec![out_ref(&y_n, out_dt, false)],
                        HashMap::from([
                            ("delta_pair".to_string(), delta_pair as i64),
                            ("out_fp32".to_string(), out_fp32 as i64),
                        ]),
                        HashMap::new(),
                    );
                    handle_dflash2_dynconv(&mut ctx, &dc_node).unwrap();
                    let handler_out = ctx.resolve(&t_inter(&y_n)).unwrap();
                    let unfused_out = unfused_dflash2_dynconv(
                        &mut ctx, x_arr, kp_arr, b0_arr, b1_arr, mask_arr, delta_pair, out_fp32,
                    )
                    .unwrap();

                    let total = t_len * 2048;
                    if out_fp32 == 0 {
                        assert_eq!(ctx.dtype_of(direct_out), mlx::mlx_dtype__MLX_FLOAT16);
                        assert_eq!(ctx.dtype_of(handler_out), mlx::mlx_dtype__MLX_FLOAT16);
                        let want = ref_fp16(
                            &x_bits,
                            &kp_bits,
                            &b0_bits,
                            &b1_bits,
                            &mask_bits,
                            t_len,
                            delta_pair as usize,
                        );
                        let got_direct = eval_to_f16_bits(direct_out, total);
                        let got_handler = eval_to_f16_bits(handler_out, total);
                        let got_unfused = eval_to_f16_bits(unfused_out, total);
                        assert_eq!(got_direct, want, "FP16 Metal kernel != Rust ref ({tag})");
                        assert_eq!(got_handler, want, "FP16 handler != Rust ref ({tag})");
                        assert_eq!(got_unfused, want, "FP16 unfused != Rust ref ({tag})");
                    } else {
                        assert_eq!(ctx.dtype_of(direct_out), mlx::mlx_dtype__MLX_FLOAT32);
                        assert_eq!(ctx.dtype_of(handler_out), mlx::mlx_dtype__MLX_FLOAT32);
                        let want = ref_fp32(
                            &x_bits,
                            &kp_bits,
                            &b0_bits,
                            &b1_bits,
                            &mask_bits,
                            t_len,
                            delta_pair as usize,
                        );
                        let got_direct = eval_f32(direct_out, total);
                        let got_handler = eval_f32(handler_out, total);
                        let got_unfused = eval_f32(unfused_out, total);
                        let to_bits =
                            |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
                        assert_eq!(
                            to_bits(&got_direct),
                            to_bits(&want),
                            "FP32 Metal kernel != Rust ref ({tag})"
                        );
                        assert_eq!(
                            to_bits(&got_handler),
                            to_bits(&want),
                            "FP32 handler != Rust ref ({tag})"
                        );
                        assert_eq!(
                            to_bits(&got_unfused),
                            to_bits(&want),
                            "FP32 unfused != Rust ref ({tag})"
                        );
                    }
                }
            }
        }

        // 2. Targeted rounding, non-FMA, and overflow boundaries for both Metal kernels:
        //    - t=0, col 0 (g=0, mask[0]=0.0): x=1.0, b0=2048.0, d0=0.5 -> FP16 tie-to-even in
        //      b0+d0 yields 2048.0 (not 2048.5) even in the FP32 finish path.
        //    - t=0, col 16 (g=1, mask[0]=0.0): x=256.0, b0=256.0, d0=0.0 -> FP16 overflows to
        //      +Inf (0x7c00) while FP32 stays finite at 65536.0.
        //    - t=1, col 32 (g=2, mask[1]=1.0): x_cur=1+2^-10 (0x3c01), b0=1-2^-10 (0x3bfe),
        //      x_prv=x[0,32]=1.0, b1=-1.0 -> FP16 non-FMA yields +0.0 (FMA would give -2^-20),
        //      while FP32 finish preserves exact -2^-20.
        //    - (d) Separate t=1, col 0 (mask[1]=1-2^-10) case verifies FP32 non-FMA contract(off):
        //      p0 + f32(p1 * m) = -2^-20 (0xb580_0000), not fma(p1, m, p0) = -2^-20 - 2^-30.
        let t_b = 2usize;
        let mut xb = vec![0u16; t_b * 2048];
        let mut kpb = vec![0u16; t_b * 512];
        let mut b0b = vec![0u16; 2048];
        let mut b1b = vec![0u16; 2048];
        let one = half::f16::from_f32(1.0).to_bits();
        let neg_one = half::f16::from_f32(-1.0).to_bits();
        let one_plus = 0x3c01u16; // 1 + 2^-10
        let one_minus = 0x3bfeu16; // 1 - 2^-10
        let neg_one_plus = 0xbc01u16; // -(1 + 2^-10)
        assert_eq!(
            half::f16::from_bits(one_plus).to_f32(),
            1.0 + 2.0f32.powi(-10)
        );
        assert_eq!(
            half::f16::from_bits(one_minus).to_f32(),
            1.0 - 2.0f32.powi(-10)
        );

        // (a) t=0, col 0 (g=0): b0=2048.0, d0=0.5 (in both delta pairs so we test both); x=1.0
        xb[0] = one;
        b0b[0] = half::f16::from_f32(2048.0).to_bits();
        kpb[0] = half::f16::from_f32(0.5).to_bits(); // dp=0, slot 0, g=0
        kpb[256] = half::f16::from_f32(0.5).to_bits(); // dp=1, slot 2, g=0

        // (b) t=0, col 16 (g=1): x=256.0, b0=256.0 -> FP16 +Inf, FP32 65536.0
        xb[16] = half::f16::from_f32(256.0).to_bits();
        b0b[16] = half::f16::from_f32(256.0).to_bits();

        // (c) t=1, col 32 (g=2): x_prv=x[0,32]=1.0, x_cur=1+2^-10, b0=1-2^-10, b1=-1.0, mask[1]=1.0
        xb[32] = one;
        xb[2048 + 32] = one_plus;
        b0b[32] = one_minus;
        b1b[32] = neg_one;

        let mb_a = [0u16, one]; // mask = [0.0, 1.0]
        let x_ba = ctx.keep(Array::from_data(
            xb.as_ptr().cast(),
            &[t_b as i32, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let kp_ba = ctx.keep(Array::from_data(
            kpb.as_ptr().cast(),
            &[t_b as i32, 512],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let b0_ba = ctx.keep(Array::from_data(
            b0b.as_ptr().cast(),
            &[1, 128, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let b1_ba = ctx.keep(Array::from_data(
            b1b.as_ptr().cast(),
            &[1, 128, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let m_ba = ctx.keep(Array::from_data(
            mb_a.as_ptr().cast(),
            &[t_b as i32, 1],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));

        for delta_pair in 0..=1i32 {
            let mut err = [0 as c_char; 256];
            let out16 = ctx
                .emit(|res, s| unsafe {
                    onnxrt_mlx_dflash2_dynconv(
                        res,
                        x_ba,
                        kp_ba,
                        b0_ba,
                        b1_ba,
                        m_ba,
                        delta_pair,
                        0,
                        s,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                })
                .unwrap();
            let out32 = ctx
                .emit(|res, s| unsafe {
                    onnxrt_mlx_dflash2_dynconv(
                        res,
                        x_ba,
                        kp_ba,
                        b0_ba,
                        b1_ba,
                        m_ba,
                        delta_pair,
                        1,
                        s,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                })
                .unwrap();
            let g16 = eval_to_f16_bits(out16, t_b * 2048);
            let g32 = eval_f32(out32, t_b * 2048);
            // (a) FP16 tie-to-even in base + delta before FP32 promotion
            assert_eq!(g16[0], half::f16::from_f32(2048.0).to_bits());
            assert_eq!(g32[0], 2048.0f32);
            // (b) FP16 overflow vs FP32 finite
            assert_eq!(g16[16], 0x7c00u16, "FP16 256*256 must overflow to +Inf");
            assert_eq!(g32[16], 65536.0f32, "FP32 256*256 must remain finite 65536");
            // (c) FP16 non-FMA cancellation to 0.0 vs FP32 exact -2^-20
            assert_eq!(
                g16[2048 + 32],
                0x0000u16,
                "FP16 non-FMA boundary must be +0.0"
            );
            assert_eq!(
                g32[2048 + 32].to_bits(),
                (-(2.0f32.powi(-20))).to_bits(),
                "FP32 finish must preserve exact -2^-20"
            );
        }

        // (d) FP32 non-FMA boundary with m = 1 - 2^-10:
        //     p0 = -(1+2^-10), p1 = (1+2^-10)^2, p1m = f32(p1 * (1-2^-10)) = 1+2^-10-2^-20,
        //     p0 + p1m = -2^-20 (0xb580_0000), NOT fma(p1, m, p0) = -2^-20 - 2^-30 (0xb580_0400).
        let mut xf = vec![0u16; t_b * 2048];
        let kpf = vec![0u16; t_b * 512];
        let mut b0f = vec![0u16; 2048];
        let mut b1f = vec![0u16; 2048];
        xf[0] = one_plus;
        xf[2048] = neg_one_plus;
        b0f[0] = one;
        b1f[0] = one_plus;
        let mf = [0u16, one_minus];
        let x_bf = ctx.keep(Array::from_data(
            xf.as_ptr().cast(),
            &[t_b as i32, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let kp_bf = ctx.keep(Array::from_data(
            kpf.as_ptr().cast(),
            &[t_b as i32, 512],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let b0_bf = ctx.keep(Array::from_data(
            b0f.as_ptr().cast(),
            &[1, 128, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let b1_bf = ctx.keep(Array::from_data(
            b1f.as_ptr().cast(),
            &[1, 128, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let m_bf = ctx.keep(Array::from_data(
            mf.as_ptr().cast(),
            &[t_b as i32, 1],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        for delta_pair in 0..=1i32 {
            let mut err = [0 as c_char; 256];
            let out32 = ctx
                .emit(|res, s| unsafe {
                    onnxrt_mlx_dflash2_dynconv(
                        res,
                        x_bf,
                        kp_bf,
                        b0_bf,
                        b1_bf,
                        m_bf,
                        delta_pair,
                        1,
                        s,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                })
                .unwrap();
            let g32 = eval_f32(out32, t_b * 2048);
            assert_eq!(
                g32[2048].to_bits(),
                (-(2.0f32.powi(-20))).to_bits(),
                "FP32 Metal kernel must honor fp contract(off) (dp={delta_pair})"
            );
        }
    }
}
