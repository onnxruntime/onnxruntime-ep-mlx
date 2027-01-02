//! Quantized / integer op handlers — the fp32 quant path used by the cpu-recipe decoder and the
//! ai.onnx integer/QLinear coverage. Faithful port of the C++ `ops/quant.cc`, `ops/quantize.cc` and
//! `ops/quant2.cc`:
//!
//!   * MatMulNBits — int2/int4/int8 block-quantized weight matmul, with implicit midpoint,
//!     packed uint8 or floating zero points and optional output bias. Dequant is
//!     w = (q - zp) * scale. For immutable weights and MLX-supported group sizes
//!     (32/64/128) the weight is repacked ONCE to MLX affine uint32 words + per-block scales/biases
//!     and run through `mlx_quantized_matmul` (weights stay compressed — the decode memory win).
//!     Larger blocks with constant, safe quantization parameters use native dequantization with
//!     repeated 128-element groups: up to 8 rows run an exact compressed GEMV (src/exact_qgemv.cpp,
//!     2/4/8 bits), larger row counts a dense matmul. Other block sizes or live/intermediate
//!     parameters use in-graph dequantization, preserving live dependencies during compiled replay.
//!   * GatherBlockQuantized — packed uint8 2/4/8-bit block-quantized gather + dequant along axis 0,
//!     with default (2^(bits-1)) or explicit packed `zero_points`.
//!   * QuantizeLinear — y = saturate(round(x / scale) + zero_point).
//!   * DequantizeLinear — y = (x - zero_point) * scale.
//!   * DynamicQuantizeLinear — compute affine uint8 scale + zero point from x's [min,0]..[max,0] range.
//!   * MatMulInteger         — (A - a_zp) @ (B - b_zp), exact int32 matrix products.
//!   * ConvInteger           — conv(x - x_zp, w - w_zp), int32 (exact via a small-accumulation gate).
//!   * QLinearMatMul         — dequant a,b -> matmul -> requantize to int8/uint8.
//!   * QLinearConv           — dequant x,w -> conv (+int32 bias) -> requantize to int8/uint8.
//!
//! Quantized weights arrive as constant initializers (surfaced as constant ctx inputs); the MatMulNBits
//! weight repack runs once and is cached on the Plan (keyed by weight name).

use std::os::raw::c_void;

use crate::engine::{MlxError, NodeDesc, Src, TensorRef, TranslationContext, packed4_signed};
use crate::mlx::metal::{self, Kernel};
use crate::mlx::{Array, VectorArray};
use crate::registry::{
    ClaimResult, CompileShapeSafety, K_ANY_OPSET, NodeView, OpRegistration, OpRegistry,
    is_int_index, is_mlx_float,
};
use crate::sys::mlx;
use crate::sys::ort;
use crate::{deny, require};

// ---- small MLX helpers (each keeps + returns the raw result) -------------------------------------

fn mul(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_multiply, a, b)
}
fn sub(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_subtract, a, b)
}
fn add(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_add, a, b)
}
fn div(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_divide, a, b)
}

/// round-half-to-even (matches ONNX / ORT CPU rounding).
fn round_e(ctx: &mut TranslationContext, a: mlx::mlx_array) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_round(res, a, 0, s) })
}

fn clip(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    lo: mlx::mlx_array,
    hi: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_clip(res, a, lo, hi, s) })
}

/// Full reduction to a scalar.
fn reduce_max(ctx: &mut TranslationContext, a: mlx::mlx_array) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_max(res, a, false, s) })
}
fn reduce_min(ctx: &mut TranslationContext, a: mlx::mlx_array) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_min(res, a, false, s) })
}

fn f32(ctx: &mut TranslationContext, v: f32) -> mlx::mlx_array {
    ctx.scalar_f32(v)
}

/// A kept 0-D uint32 scalar (bit masks / shift amounts for nibble unpacking).
fn u32_scalar(ctx: &mut TranslationContext, v: u32) -> mlx::mlx_array {
    let sh: [i32; 0] = [];
    ctx.keep(Array::from_data(
        &v as *const u32 as *const c_void,
        &sh,
        mlx::mlx_dtype__MLX_UINT32,
    ))
}

/// A node input slot is present (not an omitted optional).
fn present(n: &NodeDesc, i: usize) -> bool {
    i < n.inputs.len() && n.inputs[i].source != Src::Absent
}

/// Reshape a 1-D per-axis parameter (scale / zero point) of length L to a rank-`rank` shape that is 1
/// on every axis except `axis` (= L), so it broadcasts against the data tensor. Single-element
/// parameters are normalized to scalars so scalar inputs keep rank zero.
fn align_per_axis(
    ctx: &mut TranslationContext,
    param: mlx::mlx_array,
    rank: usize,
    axis: usize,
) -> Result<mlx::mlx_array, MlxError> {
    let len = ctx.size_of(param);
    if len == 1 {
        return ctx.reshape(param, &[]);
    }
    let mut shape = vec![1i32; rank.max(1)];
    let ax = axis.min(shape.len() - 1);
    shape[ax] = len as i32;
    ctx.reshape(param, &shape)
}

fn quant_axis(rank: usize, mut axis: i64) -> Option<usize> {
    if rank == 0 {
        return None;
    }
    let r = rank as i64;
    if axis < 0 {
        axis += r;
    }
    (0..r).contains(&axis).then_some(axis as usize)
}

fn node_quant_axis(n: &NodeDesc, rank: usize, per_tensor: bool) -> Result<usize, MlxError> {
    if per_tensor && n.ints.get("block_size").copied().unwrap_or(0) == 0 {
        return Ok(0);
    }
    quant_axis(rank, n.ints.get("axis").copied().unwrap_or(1)).ok_or_else(|| {
        format!(
            "{}: axis {} is outside [-{rank}, {}]",
            n.op_type,
            n.ints.get("axis").copied().unwrap_or(1),
            rank.saturating_sub(1)
        )
    })
}

/// Expand a validated blocked scale/zero-point tensor. The last block may overhang the input axis;
/// ONNX specifies that its unused elements are discarded.
fn align_quant_param(
    ctx: &mut TranslationContext,
    param: mlx::mlx_array,
    data_shape: &[i32],
    axis: usize,
    block_size: i64,
) -> Result<mlx::mlx_array, MlxError> {
    if block_size == 0 {
        let len = ctx.size_of(param);
        if len != 1 && data_shape.get(axis).copied() != i32::try_from(len).ok() {
            return Err("Q/DQ: per-axis parameter length must match the data axis".to_string());
        }
        return align_per_axis(ctx, param, data_shape.len(), axis);
    }

    let param_shape = ctx.shape_of(param);
    let block = i32::try_from(block_size)
        .map_err(|_| format!("QuantizeLinear: block_size {block_size} exceeds MLX limits"))?;
    let expanded_axis = param_shape[axis]
        .checked_mul(block)
        .ok_or_else(|| "QuantizeLinear: expanded block axis exceeds MLX limits".to_string())?;
    let mut grouped_shape = param_shape.clone();
    grouped_shape.insert(axis + 1, 1);
    let grouped = ctx.reshape(param, &grouped_shape)?;
    grouped_shape[axis + 1] = block;
    let grouped = ctx.emit(|res, s| unsafe {
        mlx::mlx_broadcast_to(res, grouped, grouped_shape.as_ptr(), grouped_shape.len(), s)
    })?;

    let mut expanded_shape = data_shape.to_vec();
    expanded_shape[axis] = expanded_axis;
    let expanded = ctx.reshape(grouped, &expanded_shape)?;
    if expanded_axis == data_shape[axis] {
        Ok(expanded)
    } else {
        ctx.slice(expanded, &vec![0; data_shape.len()], data_shape)
    }
}

pub(super) fn mlx_float_dtype(t: ort::ONNXTensorElementDataType) -> Option<mlx::mlx_dtype> {
    use ort::*;
    #[allow(non_upper_case_globals)]
    match t {
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
            Some(mlx::mlx_dtype__MLX_FLOAT32)
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
            Some(mlx::mlx_dtype__MLX_FLOAT16)
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
            Some(mlx::mlx_dtype__MLX_BFLOAT16)
        }
        _ => None,
    }
}

fn quant_precision(
    ctx: &TranslationContext,
    n: &NodeDesc,
    scale: mlx::mlx_array,
) -> Result<mlx::mlx_dtype, MlxError> {
    let precision = n.ints.get("precision").copied().unwrap_or(0);
    let dtype = if precision == 0 {
        ctx.dtype_of(scale)
    } else {
        return mlx_float_dtype(precision as ort::ONNXTensorElementDataType).ok_or_else(|| {
            format!("QuantizeLinear: precision {precision} must be float32, float16, or bfloat16")
        });
    };
    match dtype {
        t if t == mlx::mlx_dtype__MLX_FLOAT32
            || t == mlx::mlx_dtype__MLX_FLOAT16
            || t == mlx::mlx_dtype__MLX_BFLOAT16 =>
        {
            Ok(t)
        }
        _ => Err("QuantizeLinear: scale dtype must be float32, float16, or bfloat16 when precision is omitted".to_string()),
    }
}

/// The integer range and MLX dtype for a quantized ONNX element type.
fn range_for(t: ort::ONNXTensorElementDataType) -> Option<(f32, f32, mlx::mlx_dtype)> {
    use ort::*;
    #[allow(non_upper_case_globals)]
    match t {
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 => {
            Some((-128.0, 127.0, mlx::mlx_dtype__MLX_INT8))
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 => {
            Some((0.0, 255.0, mlx::mlx_dtype__MLX_UINT8))
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 => {
            Some((-32768.0, 32767.0, mlx::mlx_dtype__MLX_INT16))
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 => {
            Some((0.0, 65535.0, mlx::mlx_dtype__MLX_UINT16))
        }
        _ => None,
    }
}

// ---- shared int4 unpack / block-broadcast helpers ------------------------------------------------

/// Gather rows `idx` (0-axis) of `src` → [BS, ...].
fn gather_rows(
    ctx: &mut TranslationContext,
    src: mlx::mlx_array,
    idx: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, src, idx, 0, s) })
}

/// Unpack the interleaved low/high int4 nibbles of a packed uint8 tensor [BS, P] into the flattened
/// int4 values [BS, 2P] (uint32): column order low(byte0), high(byte0), low(byte1), high(byte1), …
/// This is the nibble layout both the packed int4 weight `data` and the packed int4 `zero_points`
/// use along the quantize axis.
fn unpack_nibbles(
    ctx: &mut TranslationContext,
    packed_u8: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    unpack_bits(ctx, packed_u8, 4)
}

fn unpack_bits(
    ctx: &mut TranslationContext,
    packed_u8: mlx::mlx_array,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    let sh = ctx.shape_of(packed_u8);
    let bs = sh[0];
    let p = sh[1];
    let g32 = ctx.astype(packed_u8, mlx::mlx_dtype__MLX_UINT32)?;
    let mask = u32_scalar(ctx, (1 << bits) - 1);
    let mut pair = VectorArray::new();
    for lane in 0..(8 / bits) {
        let shift = u32_scalar(ctx, (lane * bits) as u32);
        let shifted = ctx.binary(mlx::mlx_right_shift, g32, shift)?;
        let value = ctx.binary(mlx::mlx_bitwise_and, shifted, mask)?;
        pair.append(value);
    }
    let stacked = ctx.emit(|res, s| unsafe { mlx::mlx_stack_axis(res, pair.as_raw(), 2, s) })?;
    drop(pair);
    ctx.reshape(stacked, &[bs, p * (8 / bits) as i32])
}

/// Broadcast a per-block float tensor [BS, nblocks] up to per-element [BS, nblocks*block]: element j
/// of a row picks its block value from block j/block.
fn broadcast_blocks(
    ctx: &mut TranslationContext,
    blocks: mlx::mlx_array,
    bs: i32,
    nblocks: i32,
    block: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let r = ctx.reshape(blocks, &[bs, nblocks, 1])?;
    let bshape = [bs, nblocks, block];
    let b = ctx.emit(|res, s| unsafe {
        mlx::mlx_broadcast_to(res, r, bshape.as_ptr(), bshape.len(), s)
    })?;
    ctx.reshape(b, &[bs, nblocks * block])
}

// ---- MatMulNBits --------------------------------------------------------------------------------

/// The float dtype to run an in-graph dequant + dense matmul in: the activation's own float dtype
/// when it is fp16/bf16 (halving weight bytes + speeding the matmul), otherwise fp32.
fn compute_float_dtype(act_dt: mlx::mlx_dtype) -> mlx::mlx_dtype {
    if act_dt == mlx::mlx_dtype__MLX_FLOAT16 || act_dt == mlx::mlx_dtype__MLX_BFLOAT16 {
        act_dt
    } else {
        mlx::mlx_dtype__MLX_FLOAT32
    }
}

fn e4m3fn_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 3) & 0x0f;
    let mantissa = bits & 0x07;
    if exp == 0 {
        sign * (mantissa as f32) * 2.0f32.powi(-9)
    } else if exp == 0x0f && mantissa == 0x07 {
        f32::NAN
    } else {
        sign * (1.0 + (mantissa as f32) / 8.0) * 2.0f32.powi(exp as i32 - 7)
    }
}

fn e2m1_to_f32(bits: u8) -> f32 {
    const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let magnitude = MAGNITUDES[(bits & 0x07) as usize];
    if bits & 0x08 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

fn trim_block_values(
    ctx: &mut TranslationContext,
    values: mlx::mlx_array,
    rows: i32,
    columns: i32,
) -> Result<mlx::mlx_array, MlxError> {
    if ctx.shape_of(values)[1] == columns {
        return Ok(values);
    }
    let starts = [0, 0];
    let stops = [rows, columns];
    let strides = [1, 1];
    ctx.emit(|res, s| unsafe {
        mlx::mlx_slice(
            res,
            values,
            starts.as_ptr(),
            2,
            stops.as_ptr(),
            2,
            strides.as_ptr(),
            2,
            s,
        )
    })
}

fn constant_u8_as_f32(
    ctx: &mut TranslationContext,
    input: &crate::engine::TensorRef,
    shape: &[i32],
    decode: fn(u8) -> f32,
    key_suffix: &str,
) -> Result<mlx::mlx_array, MlxError> {
    let key = format!("{}#{key_suffix}", input.name);
    if let Some(cached) = ctx.cache_get(&key) {
        return Ok(cached);
    }
    ctx.build_cached(key, crate::resources::Class::Weights, |ctx| {
        let host = ctx.raw_host(input)?;
        let expected = shape.iter().map(|&d| d as usize).product::<usize>();
        if host.count != expected {
            return Err(format!(
                "{key_suffix}: initializer has {} elements, expected {expected}",
                host.count
            ));
        }
        let raw = unsafe { std::slice::from_raw_parts(host.data as *const u8, host.count) };
        let decoded: Vec<f32> = raw.iter().copied().map(decode).collect();
        let array = Array::from_data(
            decoded.as_ptr() as *const c_void,
            shape,
            mlx::mlx_dtype__MLX_FLOAT32,
        );
        Ok(array)
    })
}

fn block_quant_matmul(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    weight: mlx::mlx_array,
    bias_index: usize,
) -> Result<(), MlxError> {
    let a = ctx.resolve(&n.inputs[0])?;
    let act_dtype = ctx.dtype_of(a);
    let weight = ctx.astype(weight, act_dtype)?;
    let weight_t = ctx.transpose(weight, &[1, 0])?;
    let mut y = ctx.binary(mlx::mlx_matmul, a, weight_t)?;
    if present(n, bias_index) {
        let bias = ctx.resolve(&n.inputs[bias_index])?;
        y = add(ctx, y, bias)?;
    }
    ctx.bind(&n.outputs[0], y);
    Ok(())
}

fn matmul_block_quantized_fp4_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let a = ctx.resolve(&n.inputs[0])?;
    let k = ctx.shape_of(a).last().copied().unwrap_or(0);
    let packed_weight = ctx.resolve(&n.inputs[1])?;
    let nrows = ctx.shape_of(packed_weight)[0];
    let block = n.ints.get("block_size").copied().unwrap_or(16) as i32;
    let nblocks = (k + block - 1) / block;

    let packed = ctx.raw_host(&n.inputs[1])?;
    let raw = unsafe { std::slice::from_raw_parts(packed.data as *const u8, packed.count) };
    let mut decoded = Vec::with_capacity((nrows * k) as usize);
    for &byte in raw {
        decoded.push(e2m1_to_f32(byte & 0x0f));
        decoded.push(e2m1_to_f32(byte >> 4));
    }
    decoded.truncate((nrows * k) as usize);
    let base_array = Array::from_data(
        decoded.as_ptr() as *const c_void,
        &[nrows, k],
        mlx::mlx_dtype__MLX_FLOAT32,
    );
    base_array.eval();
    let base = ctx.keep(base_array);
    let scales = constant_u8_as_f32(
        ctx,
        &n.inputs[2],
        &[nrows, nblocks],
        e4m3fn_to_f32,
        "fp4-block-scales",
    )?;
    let scales = broadcast_blocks(ctx, scales, nrows, nblocks, block)?;
    let scales = trim_block_values(ctx, scales, nrows, k)?;
    let global = ctx.resolve(&n.inputs[3])?;
    let weight = mul(ctx, base, scales)?;
    let weight = mul(ctx, weight, global)?;
    block_quant_matmul(ctx, n, weight, 5)
}

fn fp8_quantize_dequantize_activation(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    scale: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let a = ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT32)?;
    let scale = ctx.astype(scale, mlx::mlx_dtype__MLX_FLOAT32)?;
    let zero = f32(ctx, 0.0);
    let nonzero = ctx.binary(mlx::mlx_not_equal, scale, zero)?;
    let one = f32(ctx, 1.0);
    let inv = div(ctx, one, scale)?;
    let inv = ctx.emit(|res, s| unsafe { mlx::mlx_where(res, nonzero, inv, zero, s) })?;
    let q = mul(ctx, a, inv)?;
    if crate::mlx::metal::is_gpu(ctx)? {
        let bits = super::float8::quantize_e4m3(ctx, q)?;
        let q = super::float8::decode(ctx, bits, super::float8::Format::E4M3Fn)?;
        return mul(ctx, q, scale);
    }
    let abs = ctx.unary(mlx::mlx_abs, q)?;
    let min_normal = f32(ctx, 2.0f32.powi(-6));
    let subnormal = ctx.binary(mlx::mlx_less, abs, min_normal)?;
    let exponent = ctx.unary(mlx::mlx_log2, abs)?;
    let exponent = ctx.unary(mlx::mlx_floor, exponent)?;
    let three = f32(ctx, 3.0);
    let exponent = sub(ctx, exponent, three)?;
    let two = f32(ctx, 2.0);
    let normal_step = ctx.binary(mlx::mlx_power, two, exponent)?;
    let subnormal_step = f32(ctx, 2.0f32.powi(-9));
    let step = ctx
        .emit(|res, s| unsafe { mlx::mlx_where(res, subnormal, subnormal_step, normal_step, s) })?;
    let scaled = div(ctx, abs, step)?;
    let rounded = round_e(ctx, scaled)?;
    let rounded = mul(ctx, rounded, step)?;
    let max_fp8 = f32(ctx, 448.0);
    let rounded = clip(ctx, rounded, zero, max_fp8)?;
    let negative = ctx.binary(mlx::mlx_less, q, zero)?;
    let neg_rounded = ctx.unary(mlx::mlx_negative, rounded)?;
    let q = ctx.emit(|res, s| unsafe { mlx::mlx_where(res, negative, neg_rounded, rounded, s) })?;
    mul(ctx, q, scale)
}

fn matmul_block_quantized_fp8_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let mut a = ctx.resolve(&n.inputs[0])?;
    let act_dtype = ctx.dtype_of(a);
    if present(n, 3) {
        let scale = ctx.resolve(&n.inputs[3])?;
        a = fp8_quantize_dequantize_activation(ctx, a, scale)?;
        a = ctx.astype(a, act_dtype)?;
    }
    if super::qdq::block_fp8(ctx, n, a)? {
        return Ok(());
    }
    let b_host = ctx.raw_host(&n.inputs[1])?;
    let nrows = i32::try_from(b_host.shape[0]).map_err(|_| "FP8 weight N exceeds i32")?;
    let k = i32::try_from(b_host.shape[1]).map_err(|_| "FP8 weight K exceeds i32")?;
    let block = n.ints.get("block_size").copied().unwrap_or(128) as i32;
    let nblocks = (k + block - 1) / block;
    let base = constant_u8_as_f32(ctx, &n.inputs[1], &[nrows, k], e4m3fn_to_f32, "fp8-weight")?;
    let scales = ctx.resolve(&n.inputs[2])?;
    let scales = ctx.reshape(scales, &[nrows, nblocks])?;
    let scales = broadcast_blocks(ctx, scales, nrows, nblocks, block)?;
    let scales = trim_block_values(ctx, scales, nrows, k)?;
    let weight = mul(ctx, base, scales)?;
    let act_dtype = ctx.dtype_of(a);
    let weight = ctx.astype(weight, act_dtype)?;
    let weight_t = ctx.transpose(weight, &[1, 0])?;
    let mut y = ctx.binary(mlx::mlx_matmul, a, weight_t)?;
    if present(n, 4) {
        let bias = ctx.resolve(&n.inputs[4])?;
        y = add(ctx, y, bias)?;
    }
    ctx.bind(&n.outputs[0], y);
    Ok(())
}

fn block_quant_matmul_claim(node: &NodeView, fp4: bool) -> ClaimResult {
    let expected_inputs = if fp4 { 6 } else { 5 };
    require!(
        node.num_inputs() <= expected_inputs && node.num_outputs() == 1,
        "invalid block-quantized MatMul arity"
    );
    let (a, b, scale, out) = match (
        node.input_info(0),
        node.input_info(1),
        node.input_info(2),
        node.output_info(0),
    ) {
        (Some(a), Some(b), Some(scale), Some(out)) => (a, b, scale, out),
        _ => deny!("block-quantized MatMul requires typed tensors"),
    };
    let f16 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    let bf16 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    require!(
        matches!(a.dtype, t if t == f16 || t == bf16) && out.dtype == a.dtype,
        "activation/output must share fp16 or bf16 dtype"
    );
    require!(
        !a.shape.is_empty()
            && b.shape.len() == 2
            && a.shape.iter().all(|&d| d > 0)
            && b.shape.iter().all(|&d| d > 0),
        "activation and weight require static positive shapes"
    );
    let block = node.int_attr("block_size", if fp4 { 16 } else { 128 });
    require!(block > 0, "block_size must be positive");
    let k = *a.shape.last().unwrap();
    let logical_k = if fp4 { b.shape[1] * 2 } else { b.shape[1] };
    require!(k == logical_k, "activation and weight K dimensions differ");
    let nblocks = (k + block - 1) / block;
    require!(
        scale.shape == [b.shape[0], nblocks],
        "block scale shape must be [N,ceil(K/block_size)]"
    );
    require!(
        node.is_constant_initializer(1),
        "quantized weight must be a constant initializer"
    );
    let uint8 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    let float = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if fp4 {
        require!(
            b.dtype == uint8 && scale.dtype == uint8 && node.is_constant_initializer(2),
            "FP4 weight and raw E4M3 scales must be constant uint8 initializers"
        );
        require!(
            node.input_info(3)
                .is_some_and(|v| v.dtype == float && v.shape.iter().product::<i64>() == 1),
            "weight_scale_2 must be scalar fp32"
        );
        if node.input_present(4) {
            require!(
                node.input_info(4)
                    .is_some_and(|v| v.dtype == float && v.shape.iter().product::<i64>() == 1),
                "input_scale must be scalar fp32"
            );
        }
        if node.input_present(5) {
            require!(
                node.input_info(5)
                    .is_some_and(|v| v.dtype == a.dtype && v.shape == [b.shape[0]]),
                "bias must be [N] in activation dtype"
            );
        }
    } else {
        let fp8 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN;
        require!(
            b.dtype == fp8 && scale.dtype == float,
            "FP8 weight must be float8e4m3fn and b_scale fp32"
        );
        if node.input_present(3) {
            require!(
                node.input_info(3)
                    .is_some_and(|v| v.dtype == float && v.shape.iter().product::<i64>() == 1),
                "a_scale must be scalar fp32"
            );
        }
        if node.input_present(4) {
            require!(
                node.input_info(4)
                    .is_some_and(|v| v.dtype == a.dtype && v.shape == [b.shape[0]]),
                "bias must be [N] in activation dtype"
            );
        }
    }
    Ok(())
}

fn matmul_block_quantized_fp4_claim(node: &NodeView) -> ClaimResult {
    block_quant_matmul_claim(node, true)
}

fn matmul_block_quantized_fp8_claim(node: &NodeView) -> ClaimResult {
    block_quant_matmul_claim(node, false)
}

fn explicit_fp16_qmm_enabled() -> bool {
    std::env::var_os("ONNXRUNTIME_EP_MLX_BF16_QMM_FP16")
        .map(|value| value != "0" && !value.is_empty())
        .unwrap_or(true)
}

#[allow(clippy::too_many_arguments)]
fn explicit_fp16_qmm_eligible(
    ctx: &TranslationContext,
    out_ndim: usize,
    m: i32,
    block: i64,
    bits: i64,
    x_dtype: mlx::mlx_dtype,
    scales_dtype: mlx::mlx_dtype,
    biases_dtype: mlx::mlx_dtype,
    w_dtype: mlx::mlx_dtype,
) -> bool {
    explicit_fp16_qmm_enabled()
        && ctx.shape_keyed_compile()
        && matches!(block, 32 | 64 | 128)
        && matches!(bits, 4 | 8)
        && out_ndim >= 2
        && m >= 32
        && x_dtype == mlx::mlx_dtype__MLX_BFLOAT16
        && scales_dtype == mlx::mlx_dtype__MLX_BFLOAT16
        && biases_dtype == mlx::mlx_dtype__MLX_BFLOAT16
        && w_dtype == mlx::mlx_dtype__MLX_UINT32
}

pub(super) fn quantized_matmul(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    w: mlx::mlx_array,
    scales: mlx::mlx_array,
    biases: mlx::mlx_array,
    quantization: [i64; 2],
    transpose: bool,
) -> Result<mlx::mlx_array, MlxError> {
    let [block, bits] = quantization;
    let group_size = mlx::mlx_optional_int_ {
        value: block as i32,
        has_value: true,
    };
    let bit_width = mlx::mlx_optional_int_ {
        value: bits as i32,
        has_value: true,
    };
    ctx.emit(|res, stream| unsafe {
        mlx::mlx_quantized_matmul(
            res,
            x,
            w,
            scales,
            biases,
            transpose,
            group_size,
            bit_width,
            c"affine".as_ptr(),
            stream,
        )
    })
}

fn pad_last_dim(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    amount: i32,
    dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    if amount == 0 {
        return Ok(a);
    }
    let zero = f32(ctx, 0.0);
    let zero = ctx.astype(zero, dt)?;
    let axis = [1i32];
    let low = [0i32];
    let high = [amount];
    ctx.emit(|res, stream| unsafe {
        mlx::mlx_pad(
            res,
            a,
            axis.as_ptr(),
            axis.len(),
            low.as_ptr(),
            low.len(),
            high.as_ptr(),
            high.len(),
            zero,
            c"constant".as_ptr(),
            stream,
        )
    })
}

/// Repack ORT's block-major uint8 weight to MLX affine uint32 words. Two-, four-, and eight-bit
/// values are packed low-to-high along K. Cached (constant) or kept (dynamic).
fn matmulnbits_repack(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i64,
    k: i64,
    block: i64,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    matmulnbits_repack_ref(ctx, &n.inputs[1], big_n, k, block, bits)
}

pub(crate) fn matmulnbits_repack_ref(
    ctx: &mut TranslationContext,
    wref: &TensorRef,
    big_n: i64,
    k: i64,
    block: i64,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    if wref.constant || wref.source == Src::Initializer {
        ctx.build_cached(
            format!("{}#qw", wref.cache_key()),
            crate::resources::Class::Weights,
            |ctx| matmulnbits_repacked_array_ref(ctx, wref, big_n, k, block, bits),
        )
    } else {
        if !cfg!(target_endian = "little") {
            return Err("MLX MatMulNBits: dynamic affine word views require little-endian storage; select a backend supporting this byte order".into());
        }
        let source = ctx.resolve(wref)?;
        let source = ctx.contiguous(source)?;
        let words = ((k + block - 1) / block) * block / (32 / bits);
        let packed = ctx.emit(|output, stream| unsafe {
            mlx::mlx_view(output, source, mlx::mlx_dtype__MLX_UINT32, stream)
        })?;
        ctx.reshape(packed, &[big_n as i32, words as i32])
    }
}

fn matmulnbits_repacked_array_ref(
    ctx: &mut TranslationContext,
    wref: &TensorRef,
    big_n: i64,
    k: i64,
    block: i64,
    bits: i64,
) -> Result<Array, MlxError> {
    let host = ctx.raw_host(wref)?;
    let values_per_word = 32 / bits;
    let nblocks = (k + block - 1) / block;
    let padded_k = nblocks * block;
    let words = (padded_k / values_per_word) as usize;
    let expected_bytes = (big_n as usize) * words * std::mem::size_of::<u32>();
    if cfg!(target_endian = "little") && host.count == expected_bytes {
        // ORT's block-major layout is byte-for-byte the MLX row-major layout when K is divisible
        // by the group size: blocks are consecutive along K, and each byte packs low then high
        // nibbles. Reinterpret four adjacent bytes as one little-endian uint32 word, avoiding the
        // much more expensive elementwise repack. Plan-owned initializers can be borrowed;
        // runtime constant inputs still need an owned copy.
        let shape = [big_n as i32, words as i32];
        let arr = if wref.source == Src::Initializer {
            ctx.initializer_view(wref, host.data, &shape, mlx::mlx_dtype__MLX_UINT32)?
        } else {
            Array::from_data(host.data, &shape, mlx::mlx_dtype__MLX_UINT32)
        };
        return Ok(arr);
    }
    let src = host.data as *const u8;
    let values_per_byte = 8 / bits;
    let blob = block / values_per_byte;
    let mut packed = vec![0u32; (big_n as usize) * words];
    if !src.is_null() {
        let bytes = unsafe { std::slice::from_raw_parts(src, host.count) };
        for row in 0..big_n {
            for kk in 0..padded_k {
                let blk = kk / block;
                let within = kk % block;
                let byte = within / values_per_byte;
                let lane = within % values_per_byte;
                let idx = ((row * nblocks + blk) * blob + byte) as usize;
                let b = bytes[idx];
                let q = ((b >> (lane * bits)) & ((1u16 << bits) - 1) as u8) as u32;
                let word = (row as usize) * words + (kk / values_per_word) as usize;
                packed[word] |= q << (((kk % values_per_word) * bits) as u32);
            }
        }
    }
    let sh = [big_n as i32, words as i32];
    let arr = Array::from_data(
        packed.as_ptr() as *const c_void,
        &sh,
        mlx::mlx_dtype__MLX_UINT32,
    );
    Ok(arr)
}

/// Per-block int4 zero points [N, nblocks] as fp32 (asymmetric form): unpack the packed uint8
/// `zero_points` input and trim any trailing padding nibble.
fn matmulnbits_zp_f32(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let zp_in = ctx.resolve(&n.inputs[3])?; // uint8, packed int4 (N * ceil(nblocks/2) elements)
    let cols_per_row = (nblocks + 1) / 2; // ceil(nblocks/2)
    let zp_packed = ctx.reshape(zp_in, &[big_n, cols_per_row])?; // [N, ceil(nblocks/2)]
    let zp_un = unpack_nibbles(ctx, zp_packed)?; // [N, 2*ceil(nblocks/2)]
    let cols = ctx.shape_of(zp_un)[1];
    let zp_un = if cols != nblocks {
        let start = [0i32, 0];
        let stop = [big_n, nblocks];
        let strides = [1i32, 1];
        let sl = ctx.emit(|res, s| unsafe {
            mlx::mlx_slice(
                res,
                zp_un,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                s,
            )
        })?;
        ctx.contiguous(sl)?
    } else {
        zp_un
    };
    ctx.astype(zp_un, mlx::mlx_dtype__MLX_FLOAT32)
}

fn matmulnbits_zp8_f32(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let zp = ctx.resolve(&n.inputs[3])?;
    let zp = ctx.reshape(zp, &[big_n, nblocks])?;
    ctx.astype(zp, mlx::mlx_dtype__MLX_FLOAT32)
}

fn matmulnbits_zero_points(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    let zp = ctx.resolve(&n.inputs[3])?;
    if ctx.dtype_of(zp) != mlx::mlx_dtype__MLX_UINT8 || bits == 8 {
        return matmulnbits_zp8_f32(ctx, n, big_n, nblocks);
    }
    if bits == 4 {
        return matmulnbits_zp_f32(ctx, n, big_n, nblocks);
    }
    let pack = (8 / bits) as i32;
    let zp = ctx.reshape(zp, &[big_n, (nblocks + pack - 1) / pack])?;
    let unpacked = unpack_bits(ctx, zp, bits)?;
    let unpacked = trim_block_values(ctx, unpacked, big_n, nblocks)?;
    ctx.astype(unpacked, mlx::mlx_dtype__MLX_FLOAT32)
}

fn matmulnbits_scales(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
) -> Result<mlx::mlx_array, MlxError> {
    matmulnbits_scales_ref(ctx, &n.inputs[2], big_n, nblocks)
}

pub(crate) fn matmulnbits_scales_ref(
    ctx: &mut TranslationContext,
    scales_ref: &TensorRef,
    big_n: i32,
    nblocks: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let key = format!("{}#qs#{big_n}x{nblocks}", scales_ref.cache_key());
    if (scales_ref.constant || scales_ref.source == Src::Initializer)
        && let Some(scales) = ctx.cache_get(&key)
    {
        return Ok(scales);
    }
    if scales_ref.constant || scales_ref.source == Src::Initializer {
        ctx.build_cached(key, crate::resources::Class::Weights, |ctx| {
            let host = ctx.raw_host(scales_ref)?;
            let count = (big_n as usize) * (nblocks as usize);
            if host.count != count {
                return Err("MatMulNBits: scale count does not match N * nblocks".to_string());
            }
            let shape = [big_n, nblocks];
            let scales = if scales_ref.source == Src::Initializer {
                ctx.initializer_view(
                    scales_ref,
                    host.data,
                    &shape,
                    crate::engine::mlx_dtype_from_onnx(host.dtype),
                )?
            } else {
                Array::from_data(
                    host.data,
                    &shape,
                    crate::engine::mlx_dtype_from_onnx(host.dtype),
                )
            };
            Ok(scales)
        })
    } else {
        let scales = ctx.resolve(scales_ref)?;
        ctx.reshape(scales, &[big_n, nblocks])
    }
}

// The caller must provide `count` valid elements; initializer bytes may be unaligned.
unsafe fn matmulnbits_host_values<T: Copy>(
    data: *const c_void,
    count: usize,
) -> impl Iterator<Item = T> {
    (0..count).map(move |index| unsafe { data.cast::<T>().add(index).read_unaligned() })
}

fn matmulnbits_symmetric_biases(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
    bits: i64,
    scales2d: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    matmulnbits_symmetric_biases_ref(ctx, &n.inputs[2], big_n, nblocks, bits, scales2d)
}

pub(crate) fn matmulnbits_qmm_std_int4(
    ctx: &mut TranslationContext,
    a2: mlx::mlx_array,
    w: mlx::mlx_array,
    scales2d: mlx::mlx_array,
    scales_ref: &TensorRef,
    big_n: i32,
    nblocks: i32,
) -> Result<mlx::mlx_array, MlxError> {
    if ctx.dtype_of(scales2d) == mlx::mlx_dtype__MLX_FLOAT16
        && !qmoe_gather_scales_safe(ctx, scales_ref, 4, 32, nblocks * 32, 65504.0, "fp16")?
    {
        let out_dt = ctx.dtype_of(a2);
        let a_f32 = ctx.astype(a2, mlx::mlx_dtype__MLX_FLOAT32)?;
        let s_f32 = ctx.astype(scales2d, mlx::mlx_dtype__MLX_FLOAT32)?;
        let neg8 = ctx.scalar_f32(-8.0);
        let b_f32 = mul(ctx, s_f32, neg8)?;
        let y_f32 = quantized_matmul(ctx, a_f32, w, s_f32, b_f32, [32, 4], true)?;
        return if out_dt == mlx::mlx_dtype__MLX_FLOAT32 {
            Ok(y_f32)
        } else {
            ctx.astype(y_f32, out_dt)
        };
    }
    let biases = matmulnbits_symmetric_biases_ref(ctx, scales_ref, big_n, nblocks, 4, scales2d)?;
    quantized_matmul(ctx, a2, w, scales2d, biases, [32, 4], true)
}

fn matmulnbits_symmetric_biases_ref(
    ctx: &mut TranslationContext,
    scales_ref: &TensorRef,
    big_n: i32,
    nblocks: i32,
    bits: i64,
    scales2d: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let key = format!("{}#qb#{big_n}x{nblocks}b{bits}", scales_ref.cache_key());
    if (scales_ref.constant || scales_ref.source == Src::Initializer)
        && let Some(biases) = ctx.cache_get(&key)
    {
        return Ok(biases);
    }
    if scales_ref.constant || scales_ref.source == Src::Initializer {
        ctx.build_cached(key, crate::resources::Class::Weights, |ctx| {
            let host = ctx.raw_host(scales_ref)?;
            let count = (big_n as usize) * (nblocks as usize);
            if host.count != count || host.data.is_null() {
                return Err(
                    "MatMulNBits: scales must contain N * nblocks values; check the block geometry"
                        .to_string(),
                );
            }
            let multiplier = -((1i64 << (bits - 1)) as f32);
            let shape = [big_n, nblocks];
            let biases = match host.dtype {
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
                    let values = unsafe { matmulnbits_host_values::<u16>(host.data, count) };
                    let biases: Vec<u16> = values
                        .map(|value| {
                            half::f16::from_f32(half::f16::from_bits(value).to_f32() * multiplier)
                                .to_bits()
                        })
                        .collect();
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            biases.as_ptr().cast(),
                            std::mem::size_of_val(biases.as_slice()),
                        )
                    };
                    ctx.derived_initializer_array(scales_ref, bytes, &shape, host.dtype)?
                }
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
                    let values = unsafe { matmulnbits_host_values::<u16>(host.data, count) };
                    let biases: Vec<u16> = values
                        .map(|value| {
                            half::bf16::from_f32(half::bf16::from_bits(value).to_f32() * multiplier)
                                .to_bits()
                        })
                        .collect();
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            biases.as_ptr().cast(),
                            std::mem::size_of_val(biases.as_slice()),
                        )
                    };
                    ctx.derived_initializer_array(scales_ref, bytes, &shape, host.dtype)?
                }
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
                    let values = unsafe { matmulnbits_host_values::<f32>(host.data, count) };
                    let biases: Vec<f32> = values.map(|value| value * multiplier).collect();
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            biases.as_ptr().cast(),
                            std::mem::size_of_val(biases.as_slice()),
                        )
                    };
                    ctx.derived_initializer_array(scales_ref, bytes, &shape, host.dtype)?
                }
                _ => {
                    return Err("MatMulNBits: scales must be fp16, bf16, or fp32".to_string());
                }
            };
            Ok(biases)
        })
    } else {
        let neg_mid = f32(ctx, -((1i64 << (bits - 1)) as f32));
        let neg_mid = ctx.astype(neg_mid, ctx.dtype_of(scales2d))?;
        mul(ctx, scales2d, neg_mid)
    }
}

fn matmulnbits_asymmetric_biases(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
    bits: i64,
    scales2d: mlx::mlx_array,
    promote_to_f32: bool,
) -> Result<mlx::mlx_array, MlxError> {
    let scales_ref = &n.inputs[2];
    let zp_ref = &n.inputs[3];
    let constant = (scales_ref.constant || scales_ref.source == Src::Initializer)
        && (zp_ref.constant || zp_ref.source == Src::Initializer);
    let key = format!(
        "{}#{}#qab#{big_n}x{nblocks}b{bits}{}",
        scales_ref.cache_key(),
        zp_ref.cache_key(),
        if promote_to_f32 { "#fp32" } else { "" }
    );
    if constant && let Some(biases) = ctx.cache_get(&key) {
        return Ok(biases);
    }
    let zp = ctx.resolve(zp_ref)?;
    if constant && bits != 2 && ctx.dtype_of(zp) == mlx::mlx_dtype__MLX_UINT8 && !promote_to_f32 {
        return ctx.build_cached(key, crate::resources::Class::Weights, |ctx| {
            let scales = ctx.raw_host(scales_ref)?;
            let zps = ctx.raw_host(zp_ref)?;
            let count = (big_n as usize) * (nblocks as usize);
            let zp_cols = if bits == 4 {
                (nblocks as usize).div_ceil(2)
            } else {
                nblocks as usize
            };
            if scales.count != count
                || scales.data.is_null()
                || zps.count != (big_n as usize) * zp_cols
                || zps.data.is_null()
            {
                return Err(
                    "MatMulNBits: asymmetric scale/zero-point counts must match the block geometry"
                        .to_string(),
                );
            }
            let zp_values = unsafe { std::slice::from_raw_parts(zps.data as *const u8, zps.count) };
            let zp_at = |index: usize| -> f32 {
                if bits == 4 {
                    let row = index / nblocks as usize;
                    let col = index % nblocks as usize;
                    let packed = zp_values[row * zp_cols + col / 2];
                    if col.is_multiple_of(2) {
                        (packed & 0x0f) as f32
                    } else {
                        (packed >> 4) as f32
                    }
                } else {
                    zp_values[index] as f32
                }
            };
            let shape = [big_n, nblocks];
            let biases = match scales.dtype {
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
                    let values = unsafe { matmulnbits_host_values::<u16>(scales.data, count) };
                    let biases: Vec<u16> = values
                        .enumerate()
                        .map(|(i, value)| {
                            half::f16::from_f32(-zp_at(i) * half::f16::from_bits(value).to_f32())
                                .to_bits()
                        })
                        .collect();
                    Array::from_data(
                        biases.as_ptr() as *const c_void,
                        &shape,
                        mlx::mlx_dtype__MLX_FLOAT16,
                    )
                }
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
                    let values = unsafe { matmulnbits_host_values::<u16>(scales.data, count) };
                    let biases: Vec<u16> = values
                        .enumerate()
                        .map(|(i, value)| {
                            half::bf16::from_f32(-zp_at(i) * half::bf16::from_bits(value).to_f32())
                                .to_bits()
                        })
                        .collect();
                    Array::from_data(
                        biases.as_ptr() as *const c_void,
                        &shape,
                        mlx::mlx_dtype__MLX_BFLOAT16,
                    )
                }
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
                    let values = unsafe { matmulnbits_host_values::<f32>(scales.data, count) };
                    let biases: Vec<f32> = values
                        .enumerate()
                        .map(|(i, value)| -zp_at(i) * value)
                        .collect();
                    Array::from_data(
                        biases.as_ptr() as *const c_void,
                        &shape,
                        mlx::mlx_dtype__MLX_FLOAT32,
                    )
                }
                _ => {
                    return Err("MatMulNBits: scales must be fp16, bf16, or fp32".to_string());
                }
            };
            Ok(biases)
        });
    }

    let zpf = matmulnbits_zero_points(ctx, n, big_n, nblocks, bits)?;
    let zpf = ctx.astype(zpf, ctx.dtype_of(scales2d))?;
    let neg_zp = ctx.unary(mlx::mlx_negative, zpf)?;
    let biases = mul(ctx, neg_zp, scales2d)?;
    if constant && promote_to_f32 {
        ctx.cache_contiguous(key, biases)
    } else {
        Ok(biases)
    }
}

fn matmulnbits_large_dequant_scale_key(
    n: &NodeDesc,
    big_n: i64,
    nblocks: i32,
    repeats: i32,
    bits: i64,
) -> String {
    format!(
        "{}#{}#large_dequant_scales#{big_n}x{nblocks}x{repeats}b{bits}",
        n.inputs[2].cache_key(),
        n.inputs
            .get(3)
            .filter(|_| present(n, 3))
            .map(|input| input.cache_key())
            .unwrap_or_default()
    )
}

fn matmulnbits_large_dequant_supported(
    ctx: &TranslationContext,
    n: &NodeDesc,
    big_n: i64,
    nblocks: i32,
    block: i64,
    bits: i64,
) -> Result<bool, MlxError> {
    let constant =
        |input: &crate::engine::TensorRef| input.constant || input.source == Src::Initializer;
    if block <= 128
        || block % 128 != 0
        || !constant(&n.inputs[1])
        || !constant(&n.inputs[2])
        || std::env::var_os("ONNXRUNTIME_EP_MLX_NO_LARGE_BLOCK_DEQUANT")
            .is_some_and(|value| value != "0" && !value.is_empty())
    {
        return Ok(false);
    }
    let zero_points = if present(n, 3) {
        if !constant(&n.inputs[3]) {
            return Ok(false);
        }
        let host = ctx.raw_host(&n.inputs[3])?;
        if !is_uint8(host.dtype) {
            return Ok(false);
        }
        let pack = (8 / bits) as usize;
        let cols = (nblocks as usize).div_ceil(pack);
        let count = (big_n as usize) * cols;
        if host.count != count || host.data.is_null() {
            return Err(format!(
                "MatMulNBits: packed zero points must contain {count} bytes; check the N and K block geometry"
            ));
        }
        Some(unsafe { std::slice::from_raw_parts(host.data.cast::<u8>(), count) })
    } else {
        None
    };
    let repeats = (block / 128) as i32;
    if ctx
        .cache_get(&matmulnbits_large_dequant_scale_key(
            n, big_n, nblocks, repeats, bits,
        ))
        .is_some()
    {
        return Ok(true);
    }
    let scales = ctx.raw_host(&n.inputs[2])?;
    let count = (big_n as usize) * (nblocks as usize);
    if scales.count != count || (count != 0 && scales.data.is_null()) {
        return Err(format!(
            "MatMulNBits: constant scales must contain {count} values; check the N and K block geometry"
        ));
    }
    // Native affine dequantization forms q*scale and -zp*scale separately.
    // Exclude nonfinite, underflow-prone, or overflowing intermediates.
    let safe = |value: f32, limit: f32| {
        value.is_finite()
            && (value == 0.0 || value.abs() >= f32::MIN_POSITIVE)
            && f64::from(value.abs()) * ((1u64 << bits) - 1) as f64 <= f64::from(limit)
    };
    let valid = match scales.dtype {
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
            let mut values = unsafe { matmulnbits_host_values::<u16>(scales.data, count) };
            values.all(|v| safe(half::f16::from_bits(v).to_f32(), 65504.0))
        }
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
            let mut values = unsafe { matmulnbits_host_values::<u16>(scales.data, count) };
            values.all(|v| {
                safe(
                    half::bf16::from_bits(v).to_f32(),
                    f32::from_bits(0x7f7f0000),
                )
            })
        }
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
            let values = unsafe { matmulnbits_host_values::<f32>(scales.data, count) };
            values.enumerate().all(|(index, value)| {
                if !safe(value, f32::MAX) {
                    return false;
                }
                let Some(zps) = zero_points else {
                    return true;
                };
                let pack = (8 / bits) as usize;
                let cols = (nblocks as usize).div_ceil(pack);
                let row = index / nblocks as usize;
                let col = index % nblocks as usize;
                let packed = zps[row * cols + col / pack];
                let zp = (packed >> ((col % pack) * bits as usize)) & ((1u16 << bits) - 1) as u8;
                f64::from(value * f32::from(zp)) == f64::from(value) * f64::from(zp)
            })
        }
        _ => return Err("MatMulNBits: scales must be fp16, bf16, or fp32".to_string()),
    };
    Ok(valid)
}

fn matmulnbits_repeat_groups(
    ctx: &mut TranslationContext,
    values: mlx::mlx_array,
    key: String,
    repeats: i32,
) -> Result<mlx::mlx_array, MlxError> {
    if let Some(cached) = ctx.cache_get(&key) {
        return Ok(cached);
    }
    let expanded =
        ctx.emit(|res, stream| unsafe { mlx::mlx_repeat_axis(res, values, repeats, 1, stream) })?;
    ctx.cache_contiguous(key, expanded)
}

unsafe extern "C" {
    fn onnxruntime_mlx_exact_qgemv(
        res: *mut mlx::mlx_array,
        x: mlx::mlx_array,
        w: mlx::mlx_array,
        scales: mlx::mlx_array,
        biases: mlx::mlx_array,
        n: i32,
        bits: i32,
        group: i32,
        stream: mlx::mlx_stream,
        error: *mut std::os::raw::c_char,
        error_len: usize,
    ) -> i32;
}

/// Above this many activation rows the dense dequantize + matmul route is faster than the
/// row-at-a-time exact GEMV (measured on Qwen2.5-1.5B projection shapes).
const EXACT_QGEMV_MAX_ROWS: i32 = 8;

/// The exact GEMV is chosen from the traced row count. MatMulNBits reshapes activations to a fixed
/// `[m, K]`, so neither shapeless nor shape-keyed replay can reach it with a different `m`.
fn exact_qgemv_eligible(ctx: &TranslationContext, m: i32, bits: i64) -> Result<bool, MlxError> {
    Ok((1..=EXACT_QGEMV_MAX_ROWS).contains(&m)
        && matches!(bits, 2 | 4 | 8)
        && !std::env::var_os("ONNXRUNTIME_EP_MLX_NO_EXACT_QGEMV")
            .is_some_and(|value| value != "0" && !value.is_empty())
        && metal::is_gpu(ctx)?)
}

#[allow(clippy::too_many_arguments)]
fn exact_qgemv(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    w: mlx::mlx_array,
    scales: mlx::mlx_array,
    biases: mlx::mlx_array,
    n: i32,
    bits: i32,
    group: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let mut error = [0 as std::os::raw::c_char; 256];
    ctx.emit(|res, stream| unsafe {
        onnxruntime_mlx_exact_qgemv(
            res,
            x,
            w,
            scales,
            biases,
            n,
            bits,
            group,
            stream,
            error.as_mut_ptr(),
            error.len(),
        )
    })
    .map_err(|_| {
        let detail = unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        format!(
            "MatMulNBits: exact large-block GEMV failed ({detail}); set \
             ONNXRUNTIME_EP_MLX_NO_EXACT_QGEMV=1 to use dequantize + matmul instead"
        )
    })
}

fn matmulnbits_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let k = *n.ints.get("K").ok_or("MatMulNBits: missing K")?;
    let big_n = *n.ints.get("N").ok_or("MatMulNBits: missing N")?;
    let block = n.ints.get("block_size").copied().unwrap_or(32);
    let bits = n.ints.get("bits").copied().unwrap_or(4);
    if block <= 0 {
        return Err("MatMulNBits: bad block_size".to_string());
    }
    let nblocks = ((k + block - 1) / block) as i32;
    let padded_k = i64::from(nblocks) * block;
    let has_zp = present(n, 3);

    let a = ctx.resolve(&n.inputs[0])?;
    let ashape = ctx.shape_of(a);
    if ashape.last().copied() != Some(k as i32) {
        return Err("MatMulNBits: activation last dimension must equal K".to_string());
    }
    let mut m: i32 = 1;
    for &d in &ashape[..ashape.len().saturating_sub(1)] {
        m *= d;
    }
    let act_dt = ctx.dtype_of(a);

    // Host repacking must never capture live boundary/intermediate bytes as trace constants.
    // Mutable weights use graph dequantization, including inside compiled replay.
    let large_block = matmulnbits_large_dequant_supported(ctx, n, big_n, nblocks, block, bits)?;
    let supported = large_block
        || (matches!(block, 32 | 64 | 128)
            && (n.inputs[1].constant || n.inputs[1].source == Src::Initializer));
    let y = if supported {
        // Reuse the packed uint32 weight and affine parameters across native paths.
        let w = matmulnbits_repack(ctx, n, big_n, k, block, bits)?;
        let mut scales2d = matmulnbits_scales(ctx, n, big_n as i32, nblocks)?;
        let use_nax_std_int4 = !large_block
            && !has_zp
            && bits == 4
            && block == 32
            && act_dt == mlx::mlx_dtype__MLX_FLOAT16
            && ctx.dtype_of(scales2d) == mlx::mlx_dtype__MLX_FLOAT16
            && big_n > 0
            && big_n % 4 == 0
            && k % 32 == 0
            && (1..=16).contains(&m)
            && crate::ops::packed_matmul::supports_nax_matmul(ctx);
        if use_nax_std_int4 {
            let cw = nax_prescale_weight_err(ctx, &n.inputs[1], &n.inputs[2], w, scales2d, 8)?;
            let a2 = ctx.reshape(a, &[m, k as i32])?;
            ctx.mark_fast("mlx_nax_std_int4_matmul");
            crate::ops::packed_matmul::nax_std_int4_matmul(
                ctx,
                a2,
                w,
                scales2d,
                big_n as i32,
                k as i32,
                cw.is_some(),
                cw,
            )?
        } else {
            // Computing -zp*scale in fp16/bf16 can erase a large fraction of a
            // near-zero weight. Dequantize with fp32 parameters, then round the weight to the
            // activation dtype before the dense matmul.
            let promote_to_f32 = large_block && has_zp && act_dt != mlx::mlx_dtype__MLX_FLOAT32;
            if promote_to_f32 {
                scales2d = ctx.cache_astype(
                    format!(
                        "{}#large_dequant_fp32_scales#{big_n}x{nblocks}",
                        n.inputs[2].cache_key()
                    ),
                    scales2d,
                    mlx::mlx_dtype__MLX_FLOAT32,
                )?;
            }
            let mut biases = if has_zp {
                matmulnbits_asymmetric_biases(
                    ctx,
                    n,
                    big_n as i32,
                    nblocks,
                    bits,
                    scales2d,
                    promote_to_f32,
                )?
            } else {
                matmulnbits_symmetric_biases(ctx, n, big_n as i32, nblocks, bits, scales2d)?
            };
            let group = if large_block {
                let repeats = (block / 128) as i32;
                scales2d = matmulnbits_repeat_groups(
                    ctx,
                    scales2d,
                    matmulnbits_large_dequant_scale_key(n, big_n, nblocks, repeats, bits),
                    repeats,
                )?;
                let bias_key = format!(
                    "{}#{}#large_dequant_biases#{big_n}x{nblocks}x{repeats}b{bits}",
                    n.inputs[2].cache_key(),
                    n.inputs
                        .get(3)
                        .filter(|_| has_zp)
                        .map(|input| input.cache_key())
                        .unwrap_or_default()
                );
                biases = matmulnbits_repeat_groups(ctx, biases, bias_key, repeats)?;
                128
            } else {
                block
            };

            if explicit_fp16_qmm_eligible(
                ctx,
                ashape.len(),
                m,
                block,
                bits,
                act_dt,
                ctx.dtype_of(scales2d),
                ctx.dtype_of(biases),
                ctx.dtype_of(w),
            ) {
                // MLX intentionally requires callers to select FP16 computation explicitly. Share one
                // activation cast across sibling projections, cast constant-derived quantization
                // parameters inside the compiled closure, and restore the ONNX BF16 output contract.
                let a_fp16 = ctx.astype_once(a, mlx::mlx_dtype__MLX_FLOAT16)?;
                let a2_fp16 = ctx.reshape(a_fp16, &[m, k as i32])?;
                let a2_fp16 = pad_last_dim(
                    ctx,
                    a2_fp16,
                    (padded_k - k) as i32,
                    mlx::mlx_dtype__MLX_FLOAT16,
                )?;
                let scales_constant =
                    n.inputs[2].constant || n.inputs[2].source == Src::Initializer;
                let biases_constant = scales_constant
                    && (!has_zp || n.inputs[3].constant || n.inputs[3].source == Src::Initializer);
                let scales_fp16 = if scales_constant {
                    ctx.cache_astype(
                        format!("{}#qs_fp16#{big_n}x{nblocks}", n.inputs[2].cache_key()),
                        scales2d,
                        mlx::mlx_dtype__MLX_FLOAT16,
                    )?
                } else {
                    ctx.astype_once(scales2d, mlx::mlx_dtype__MLX_FLOAT16)?
                };
                let biases_fp16 = if biases_constant {
                    ctx.cache_astype(
                        format!(
                            "{}#{}#qb_fp16#{big_n}x{nblocks}b{bits}",
                            n.inputs[2].cache_key(),
                            n.inputs
                                .get(3)
                                .map(|input| input.cache_key())
                                .unwrap_or_default()
                        ),
                        biases,
                        mlx::mlx_dtype__MLX_FLOAT16,
                    )?
                } else {
                    ctx.astype_once(biases, mlx::mlx_dtype__MLX_FLOAT16)?
                };
                let y_fp16 = quantized_matmul(
                    ctx,
                    a2_fp16,
                    w,
                    scales_fp16,
                    biases_fp16,
                    [block, bits],
                    true,
                )?;
                let y = ctx.astype(y_fp16, mlx::mlx_dtype__MLX_BFLOAT16)?;
                ctx.mark_fast("mlx_quantized_matmul_fp16");
                y
            } else {
                let a2 = ctx.reshape(a, &[m, k as i32])?;
                let a2 = pad_last_dim(ctx, a2, (padded_k - k) as i32, act_dt)?;
                if large_block && exact_qgemv_eligible(ctx, m, bits)? {
                    ctx.mark_fast("mlx_exact_large_block_gemv");
                    exact_qgemv(
                        ctx,
                        a2,
                        w,
                        scales2d,
                        biases,
                        big_n as i32,
                        bits as i32,
                        group as i32,
                    )?
                } else if large_block {
                    let group_size = mlx::mlx_optional_int_ {
                        value: group as i32,
                        has_value: true,
                    };
                    let bit_width = mlx::mlx_optional_int_ {
                        value: bits as i32,
                        has_value: true,
                    };
                    let output_dtype = mlx::mlx_optional_dtype {
                        value: act_dt,
                        has_value: true,
                    };
                    let empty = mlx::mlx_array {
                        ctx: std::ptr::null_mut(),
                    };
                    let weight = ctx.emit(|res, stream| unsafe {
                        mlx::mlx_dequantize(
                            res,
                            w,
                            scales2d,
                            biases,
                            group_size,
                            bit_width,
                            c"affine".as_ptr(),
                            empty,
                            output_dtype,
                            stream,
                        )
                    })?;
                    let transposed = ctx.transpose(weight, &[1, 0])?;
                    ctx.mark_fast("mlx_dequantize_large_block_matmul");
                    ctx.binary(mlx::mlx_matmul, a2, transposed)?
                } else {
                    ctx.mark_fast("mlx_quantized_matmul");
                    quantized_matmul(ctx, a2, w, scales2d, biases, [group, bits], true)?
                }
            }
        }
    } else {
        let a2 = ctx.reshape(a, &[m, k as i32])?;
        let a2 = pad_last_dim(ctx, a2, (padded_k - k) as i32, act_dt)?;
        // Unsupported block sizes or live/unsafe parameters stay in the graph.
        // Dequant + dense matmul run in the activation's float dtype (fp16/bf16 halves the weight
        // bytes + speeds the matmul; fp32 activations keep fp32 — no change).
        let comp_dt = compute_float_dtype(act_dt);
        ctx.mark_composed(format!(
            "block_size {block} or live/unsafe quantization parameters require dequant + dense matmul ({})",
            crate::engine::dtype_name(comp_dt)
        ));
        let wpacked = ctx.resolve(&n.inputs[1])?;
        let wflat = ctx.reshape(wpacked, &[big_n as i32, (padded_k * bits / 8) as i32])?;
        let q = unpack_bits(ctx, wflat, bits)?;
        let qf = ctx.astype(q, comp_dt)?;
        let centered = if has_zp {
            let zpf = matmulnbits_zero_points(ctx, n, big_n as i32, nblocks, bits)?;
            let zpf = ctx.astype(zpf, comp_dt)?;
            let zp_full = broadcast_blocks(ctx, zpf, big_n as i32, nblocks, block as i32)?;
            sub(ctx, qf, zp_full)?
        } else {
            let mid_f = f32(ctx, (1i64 << (bits - 1)) as f32);
            let mid = ctx.astype(mid_f, comp_dt)?;
            sub(ctx, qf, mid)?
        };
        let scales2d = matmulnbits_scales(ctx, n, big_n as i32, nblocks)?;
        let scales2d = ctx.astype(scales2d, comp_dt)?;
        let sc_full = broadcast_blocks(ctx, scales2d, big_n as i32, nblocks, block as i32)?;
        let wdeq = mul(ctx, centered, sc_full)?; // [N, K] comp_dt
        let wt = ctx.transpose(wdeq, &[1, 0])?; // [K, N]
        let a2c = ctx.astype(a2, comp_dt)?;
        ctx.binary(mlx::mlx_matmul, a2c, wt)?
    };

    // Restore leading dims with N as the last dim.
    let mut oshape: Vec<i32> = ashape.clone();
    if let Some(last) = oshape.last_mut() {
        *last = big_n as i32;
    } else {
        oshape.push(big_n as i32);
    }
    let mut out = ctx.reshape(y, &oshape)?;
    if present(n, 5) {
        let bias = ctx.resolve(&n.inputs[5])?;
        out = ctx.add(out, bias)?;
    }
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- GatherBlockQuantized -----------------------------------------------------------------------

fn unpack_gather_bits(
    ctx: &mut TranslationContext,
    packed: mlx::mlx_array,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    if bits == 8 {
        return Ok(packed);
    }
    let packed = ctx.expand_dims(packed, -1)?;
    let shifts = ctx.emit(|res, s| unsafe {
        mlx::mlx_arange(res, 0.0, 8.0, bits as f64, mlx::mlx_dtype__MLX_UINT8, s)
    })?;
    let shifted = ctx.binary(mlx::mlx_right_shift, packed, shifts)?;
    let mask = ctx.scalar_f32(((1u32 << bits) - 1) as f32);
    let mask = ctx.astype(mask, mlx::mlx_dtype__MLX_UINT8)?;
    let unpacked = ctx.binary(mlx::mlx_bitwise_and, shifted, mask)?;
    ctx.emit(|res, s| unsafe { mlx::mlx_flatten(res, unpacked, -2, -1, s) })
}

fn gather_block_quantized_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let block = n.ints.get("block_size").copied().unwrap_or(128) as i32;
    let bits = n.ints.get("bits").copied().unwrap_or(4);
    let idx_in = ctx.resolve(&n.inputs[1])?;
    let data = ctx.resolve(&n.inputs[0])?; // uint8 [V, ..., D*bits/8]
    let scales = ctx.resolve(&n.inputs[2])?; // float [V, ..., nblocks]
    let data_shape = ctx.shape_of(data);
    let inner = &data_shape[1..data_shape.len() - 1];
    let inner_rows: i32 = inner.iter().product();

    // Mask before narrowing so large int64 indices cannot wrap into valid rows.
    let idx64 = ctx.astype(idx_in, mlx::mlx_dtype__MLX_INT64)?;
    let rows = ctx.dim(data, 0) as i64;
    let lower = ctx.scalar_i64(-rows);
    let upper = ctx.scalar_i64(rows);
    let above_lower = ctx.binary(mlx::mlx_greater_equal, idx64, lower)?;
    let below_upper = ctx.binary(mlx::mlx_less, idx64, upper)?;
    let valid = ctx.binary(mlx::mlx_logical_and, above_lower, below_upper)?;
    let zero_index = ctx.scalar_i64(0);
    let safe_idx = ctx.where_(valid, idx64, zero_index)?;
    let idx = ctx.astype(safe_idx, mlx::mlx_dtype__MLX_INT32)?;

    let packed = *data_shape.last().unwrap();
    let lanes = (8 / bits) as i32;
    let d = packed * lanes;
    let nblocks = (d + block - 1) / block;
    let zp_data = if present(n, 3) {
        Some(ctx.resolve(&n.inputs[3])?)
    } else {
        None
    };
    let zp_aligned = zp_data.is_none_or(|zp| *ctx.shape_of(zp).last().unwrap() * lanes == nblocks);
    if data_shape.len() == 2 && d == nblocks * block && zp_aligned {
        // Preserve the runtime index dimensions; only the static packed/block axes are reshaped.
        // Flatten/Unflatten infer their output shapes on every shapeless decode replay.
        let gathered = gather_rows(ctx, data, idx)?;
        let q = unpack_gather_bits(ctx, gathered, bits)?;
        let q = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT32)?;
        let block_shape = [nblocks, block];
        let q = ctx.emit(|res, s| unsafe {
            mlx::mlx_unflatten(res, q, -1, block_shape.as_ptr(), block_shape.len(), s)
        })?;
        let centered = if let Some(zp_data) = zp_data {
            let zp = gather_rows(ctx, zp_data, idx)?;
            let zp = unpack_gather_bits(ctx, zp, bits)?;
            let zp = ctx.astype(zp, mlx::mlx_dtype__MLX_FLOAT32)?;
            let zp = ctx.expand_dims(zp, -1)?;
            sub(ctx, q, zp)?
        } else {
            let midpoint = f32(ctx, (1u32 << (bits - 1)) as f32);
            sub(ctx, q, midpoint)?
        };
        let sg = gather_rows(ctx, scales, idx)?;
        let sg = ctx.expand_dims(sg, -1)?;
        let w = mul(ctx, centered, sg)?;
        let w = ctx.emit(|res, s| unsafe { mlx::mlx_flatten(res, w, -2, -1, s) })?;
        let valid = ctx.expand_dims(valid, -1)?;
        let zero = ctx.scalar_f32(0.0);
        let w = ctx.where_(valid, w, zero)?;
        let out = ctx.astype(w, ctx.dtype_of(scales))?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }

    let ish = ctx.shape_of(idx_in);
    let bs: i32 = ish.iter().product();
    let idx = ctx.reshape(idx, &[bs])?;
    let valid = ctx.reshape(valid, &[bs])?;
    let rows = bs * inner_rows;
    let g = gather_rows(ctx, data, idx)?; // [BS, ..., P] uint8
    let g = ctx.reshape(g, &[rows, *data_shape.last().unwrap()])?;
    let sg = gather_rows(ctx, scales, idx)?; // [BS, ..., nblocks]
    let scale_blocks = *ctx.shape_of(scales).last().unwrap();
    let sg = ctx.reshape(sg, &[rows, scale_blocks])?;

    let q = unpack_gather_bits(ctx, g, bits)?;
    let qf = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT32)?;

    let zero_points = if present(n, 3) {
        let zp_data = ctx.resolve(&n.inputs[3])?; // uint8 [V, ..., ceil(nblocks*bits/8)]
        let zpg = gather_rows(ctx, zp_data, idx)?;
        let zp_packed = *ctx.shape_of(zp_data).last().unwrap();
        let zpg = ctx.reshape(zpg, &[rows, zp_packed])?;
        let zp_un = unpack_bits(ctx, zpg, bits)?;
        let zp_un = trim_block_values(ctx, zp_un, rows, nblocks)?;
        Some(ctx.astype(zp_un, mlx::mlx_dtype__MLX_FLOAT32)?)
    } else {
        None
    };

    let w = if d == nblocks * block {
        // Aligned rows dequantize per block via broadcasting, without materializing per-element
        // scale/zero-point tables.
        let q3 = ctx.reshape(qf, &[rows, nblocks, block])?;
        let centered = match zero_points {
            Some(zp) => {
                let zp = ctx.reshape(zp, &[rows, nblocks, 1])?;
                sub(ctx, q3, zp)?
            }
            None => {
                let midpoint = f32(ctx, (1u32 << (bits - 1)) as f32);
                sub(ctx, q3, midpoint)?
            }
        };
        let s3 = ctx.reshape(sg, &[rows, nblocks, 1])?;
        mul(ctx, centered, s3)?
    } else {
        let centered = match zero_points {
            Some(zp) => {
                let zp_full = broadcast_blocks(ctx, zp, rows, nblocks, block)?;
                let zp_full = trim_block_values(ctx, zp_full, rows, d)?;
                sub(ctx, qf, zp_full)?
            }
            None => {
                let midpoint = f32(ctx, (1u32 << (bits - 1)) as f32);
                sub(ctx, qf, midpoint)?
            }
        };
        let sc_full = broadcast_blocks(ctx, sg, rows, nblocks, block)?;
        let sc_full = trim_block_values(ctx, sc_full, rows, d)?;
        mul(ctx, centered, sc_full)?
    };
    let w = ctx.reshape(w, &[bs, inner_rows * d])?;
    let valid = ctx.reshape(valid, &[bs, 1])?;
    let zero = ctx.scalar_f32(0.0);
    let w = ctx.where_(valid, w, zero)?;

    let mut oshape: Vec<i32> = ish.clone();
    oshape.extend_from_slice(inner);
    oshape.push(d);
    let out = ctx.reshape(w, &oshape)?;
    let out_dtype = ctx.dtype_of(scales);
    let out = ctx.astype(out, out_dtype)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- QuantizeLinear -----------------------------------------------------------------------------

fn quantize_linear_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x0 = ctx.resolve(&n.inputs[0])?;
    let s0 = ctx.resolve(&n.inputs[1])?;
    let data_shape = ctx.shape_of(x0);
    let axis = node_quant_axis(n, data_shape.len(), ctx.size_of(s0) == 1)?;
    let precision = quant_precision(ctx, n, s0)?;
    let x = ctx.astype(x0, precision)?;
    let scale = ctx.astype(s0, precision)?;
    let scale = align_quant_param(
        ctx,
        scale,
        &data_shape,
        axis,
        n.ints.get("block_size").copied().unwrap_or(0),
    )?;
    let d = div(ctx, x, scale)?;
    if super::float8::Format::from_onnx(n.outputs[0].otype).is_some() {
        let bits = super::float8::quantize_e4m3(ctx, d)?;
        ctx.bind(&n.outputs[0], bits);
        return Ok(());
    }
    let q = round_e(ctx, d)?;
    let mut q = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT32)?;
    if present(n, 2) {
        let z0 = ctx.resolve(&n.inputs[2])?;
        if ctx.shape_of(z0) != ctx.shape_of(s0) {
            return Err("Q/DQ: scale and zero_point shapes must match".to_string());
        }
        let zp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let zp = align_quant_param(
            ctx,
            zp,
            &data_shape,
            axis,
            n.ints.get("block_size").copied().unwrap_or(0),
        )?;
        q = add(ctx, q, zp)?;
    }
    let (lo, hi, dt) = range_for(n.outputs[0].otype).ok_or("QuantizeLinear: bad output dtype")?;
    let flo = f32(ctx, lo);
    let fhi = f32(ctx, hi);
    let q = clip(ctx, q, flo, fhi)?;
    let out = ctx.astype(q, dt)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- DequantizeLinear ---------------------------------------------------------------------------

fn dequantize_linear_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    validate_packed_dq(ctx, n)?;
    let x0 = dequant_input(ctx, &n.inputs[0])?;
    let mut x = ctx.astype(x0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let s0 = ctx.resolve(&n.inputs[1])?;
    let data_shape = ctx.shape_of(x);
    let axis = node_quant_axis(n, data_shape.len(), ctx.size_of(s0) == 1)?;
    let output_dtype = mlx_float_dtype(n.outputs[0].otype).ok_or_else(|| {
        "DequantizeLinear: output must be float32, float16, or bfloat16".to_string()
    })?;
    let scale = ctx.astype(s0, output_dtype)?;

    if present(n, 2) {
        let z0 = dequant_input(ctx, &n.inputs[2])?;
        if ctx.shape_of(z0) != ctx.shape_of(s0) {
            return Err("Q/DQ: scale and zero_point shapes must match".to_string());
        }
        let zp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let zp = align_quant_param(
            ctx,
            zp,
            &data_shape,
            axis,
            n.ints.get("block_size").copied().unwrap_or(0),
        )?;
        x = sub(ctx, x, zp)?;
    }
    let scale = align_quant_param(
        ctx,
        scale,
        &data_shape,
        axis,
        n.ints.get("block_size").copied().unwrap_or(0),
    )?;
    let x = ctx.astype(x, output_dtype)?;
    let out = mul(ctx, x, scale)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(super) fn validate_packed_dq(
    ctx: &mut TranslationContext,
    node: &NodeDesc,
) -> Result<(), MlxError> {
    let Some(data) = ctx.packed4_host(&node.inputs[0])? else {
        return Ok(());
    };
    let scale = ctx.tensor_shape(&node.inputs[1])?;
    let block = node.ints.get("block_size").copied().unwrap_or(0);
    let axis = claim_quant_axis(
        data.shape.len(),
        node.ints.get("axis").copied().unwrap_or(1),
        &scale,
    )
    .ok_or("DequantizeLinear: packed input axis is outside its logical rank")?;
    if node.since_version < 21 || !quant_param_shape_ok(&data.shape, &scale, axis, block) {
        return Err("DequantizeLinear: invalid packed scale/axis/block geometry".into());
    }
    if present(node, 2) {
        let zero = ctx.raw_host(&node.inputs[2])?;
        if zero.dtype != data.dtype || zero.shape != scale {
            return Err(
                "DequantizeLinear: packed zero point must match input type and scale shape".into(),
            );
        }
    }
    Ok(())
}

fn dequant_input(
    ctx: &mut TranslationContext,
    input: &crate::engine::TensorRef,
) -> Result<mlx::mlx_array, MlxError> {
    let Some(packed) = ctx.resolve_packed4(input)? else {
        if let Some((bits, format)) = ctx.resolve_float8(input)? {
            return super::float8::decode(ctx, bits, format);
        }
        return ctx.resolve(input);
    };
    let count = if packed.shape.contains(&0) {
        0
    } else {
        packed.shape.iter().map(|&d| i64::from(d)).product::<i64>()
    };
    if count == 0 {
        return ctx.zeros(&packed.shape, mlx::mlx_dtype__MLX_INT32);
    }
    let bytes = ctx.size_of(packed.data) as i32;
    let storage = ctx.reshape(packed.data, &[1, bytes])?;
    let values = unpack_nibbles(ctx, storage)?;
    let values = ctx.reshape(values, &[bytes * 2])?;
    let values = ctx.slice(values, &[0], &[count as i32])?;
    let mut values = ctx.astype(values, mlx::mlx_dtype__MLX_INT32)?;
    if packed.signed {
        let eight = ctx.scalar_i32(8);
        values = ctx.binary(mlx::mlx_bitwise_xor, values, eight)?;
        values = sub(ctx, values, eight)?;
    }
    ctx.reshape(values, &packed.shape)
}

// ---- DynamicQuantizeLinear ----------------------------------------------------------------------

fn dynamic_quantize_linear_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x0 = ctx.resolve(&n.inputs[0])?;
    let x = ctx.astype(x0, mlx::mlx_dtype__MLX_FLOAT32)?;

    let zero = f32(ctx, 0.0);
    let rmax = reduce_max(ctx, x)?;
    let xmax = ctx.binary(mlx::mlx_maximum, rmax, zero)?;
    let rmin = reduce_min(ctx, x)?;
    let xmin = ctx.binary(mlx::mlx_minimum, rmin, zero)?;
    let span = sub(ctx, xmax, xmin)?;
    let f255 = f32(ctx, 255.0);
    let scale = div(ctx, span, f255)?;

    let lo = f32(ctx, 0.0);
    let hi = f32(ctx, 255.0);
    let zero2 = f32(ctx, 0.0);
    let neg_min = sub(ctx, zero2, xmin)?;
    let zpq = div(ctx, neg_min, scale)?;
    let zpr = round_e(ctx, zpq)?;
    let zpf = clip(ctx, zpr, lo, hi)?;

    let xq = div(ctx, x, scale)?;
    let xr = round_e(ctx, xq)?;
    let yq = add(ctx, xr, zpf)?;
    let yc = clip(ctx, yq, lo, hi)?;

    let y = ctx.astype(yc, mlx::mlx_dtype__MLX_UINT8)?;
    ctx.bind(&n.outputs[0], y);
    ctx.bind(&n.outputs[1], scale);
    let zpu = ctx.astype(zpf, mlx::mlx_dtype__MLX_UINT8)?;
    ctx.bind(&n.outputs[2], zpu);
    Ok(())
}

// ---- MatMulInteger ------------------------------------------------------------------------------

fn matmul_integer_zero(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    index: usize,
    dtype: mlx::mlx_dtype,
    axis: i32,
) -> Result<(mlx::mlx_array, i32), MlxError> {
    if !present(n, index) {
        return Ok((ctx.scalar_i32(0), 0));
    }
    let value = ctx.resolve(&n.inputs[index])?;
    let shape = ctx.shape_of(value);
    if ctx.dtype_of(value) != dtype || !(shape.is_empty() || shape == [1] || shape == [axis]) {
        return Err(format!(
            "MatMulInteger: zero point input {index} must match its operand dtype and be scalar or length {axis}; correct its dtype or shape"
        ));
    }
    let mode = if ctx.size_of(value) == 1 { 1 } else { 2 };
    Ok((ctx.contiguous(value)?, mode))
}

pub(crate) fn needs_matmul_integer_validation(n: &NodeDesc) -> bool {
    ((n.domain.is_empty() || n.domain == "ai.onnx")
        && n.op_type == "MatMulInteger"
        && (present(n, 2) || present(n, 3))
        && !n.compile_shape_safety.allows_shapeless())
        || n.subgraphs
            .iter()
            .any(|g| g.nodes.iter().any(needs_matmul_integer_validation))
}

pub(crate) fn validate_compiled_matmul_integer(
    ctx: &mut TranslationContext,
    nodes: &[NodeDesc],
) -> Result<bool, MlxError> {
    for n in nodes {
        if n.subgraphs
            .iter()
            .any(|g| g.nodes.iter().any(needs_matmul_integer_validation))
        {
            return Ok(false);
        }
        if !needs_matmul_integer_validation(n) {
            continue;
        }
        for (index, operand, axis) in [(2, 0, 0), (3, 1, 1)] {
            if !present(n, index) {
                continue;
            }
            if n.inputs[index].source == Src::Intermediate
                || n.inputs[operand].source == Src::Intermediate
            {
                return Ok(false);
            }
            let value = ctx.resolve(&n.inputs[operand])?;
            let shape = ctx.shape_of(value);
            if shape.len() != 2 {
                return Err(format!(
                    "MatMulInteger: operand {operand} must be rank 2; correct its shape {shape:?}"
                ));
            }
            matmul_integer_zero(ctx, n, index, ctx.dtype_of(value), shape[axis])?;
        }
    }
    Ok(true)
}

fn matmul_integer_large_fallback(
    ctx: &mut TranslationContext,
    inputs: [mlx::mlx_array; 4],
    modes: [i32; 2],
    [m, k, n]: [i32; 3],
) -> Result<mlx::mlx_array, MlxError> {
    let [a, b, az, bz] = inputs;
    let [az_mode, bz_mode] = modes;
    let mut a = ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT32)?;
    let mut b = ctx.astype(b, mlx::mlx_dtype__MLX_FLOAT32)?;
    if az_mode != 0 {
        let mut zero = ctx.astype(az, mlx::mlx_dtype__MLX_FLOAT32)?;
        if az_mode == 2 {
            zero = ctx.reshape(zero, &[m, 1])?;
        }
        a = sub(ctx, a, zero)?;
    }
    if bz_mode != 0 {
        let mut zero = ctx.astype(bz, mlx::mlx_dtype__MLX_FLOAT32)?;
        if bz_mode == 2 {
            zero = ctx.reshape(zero, &[1, n])?;
        }
        b = sub(ctx, b, zero)?;
    }
    let mut result = None;
    for start in (0..k).step_by(MAX_EXACT_ACCUM as usize) {
        let end = (start + MAX_EXACT_ACCUM as i32).min(k);
        let a_slice = ctx.slice(a, &[0, start], &[m, end])?;
        let b_slice = ctx.slice(b, &[start, 0], &[end, n])?;
        let partial = ctx.binary(mlx::mlx_matmul, a_slice, b_slice)?;
        let partial = ctx.astype(partial, mlx::mlx_dtype__MLX_INT32)?;
        result = Some(match result {
            Some(sum) => add(ctx, sum, partial)?,
            None => partial,
        });
    }
    ctx.mark_composed("exact chunked MatMulInteger");
    result.ok_or_else(|| {
        "MatMulInteger: K must be positive; supply a nonempty contraction dimension".into()
    })
}

fn matmul_integer_large_batched(
    ctx: &mut TranslationContext,
    inputs: [mlx::mlx_array; 4],
    modes: [i32; 2],
    k: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let [a, b, az, bz] = inputs;
    let [az_mode, bz_mode] = modes;
    let mut a = ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT32)?;
    let mut b = ctx.astype(b, mlx::mlx_dtype__MLX_FLOAT32)?;
    if az_mode != 0 {
        let mut az = ctx.astype(az, mlx::mlx_dtype__MLX_FLOAT32)?;
        if ctx.ndim(az) == 1 {
            az = ctx.expand_dims(az, 1)?;
        }
        a = sub(ctx, a, az)?;
    }
    if bz_mode != 0 {
        let mut bz = ctx.astype(bz, mlx::mlx_dtype__MLX_FLOAT32)?;
        if ctx.ndim(bz) == 1 {
            bz = ctx.expand_dims(bz, 0)?;
        }
        b = sub(ctx, b, bz)?;
    }
    let width = MAX_EXACT_ACCUM as i32;
    let padding = (width - k % width) % width;
    if padding != 0 {
        let zero = ctx.scalar_f32(0.0);
        let a_rows =
            ctx.emit(|res, stream| unsafe { mlx::mlx_sum_axis(res, a, 1, true, stream) })?;
        let a_rows = mul(ctx, a_rows, zero)?;
        let a_zeros = ctx.zeros(&[1, padding], mlx::mlx_dtype__MLX_FLOAT32)?;
        let a_zeros = add(ctx, a_rows, a_zeros)?;
        a = ctx.concat2(a, a_zeros, 1)?;
        let b_cols =
            ctx.emit(|res, stream| unsafe { mlx::mlx_sum_axis(res, b, 0, true, stream) })?;
        let b_cols = mul(ctx, b_cols, zero)?;
        let b_zeros = ctx.zeros(&[padding, 1], mlx::mlx_dtype__MLX_FLOAT32)?;
        let b_zeros = add(ctx, b_cols, b_zeros)?;
        b = ctx.concat2(b, b_zeros, 0)?;
    }
    // Each 256-term centered int8 dot product has magnitude below 2^24.
    let chunks = [(k + padding) / width, width];
    let a = ctx.emit(|res, stream| unsafe {
        mlx::mlx_unflatten(res, a, 1, chunks.as_ptr(), chunks.len(), stream)
    })?;
    let a = ctx.transpose(a, &[1, 0, 2])?;
    let b = ctx.emit(|res, stream| unsafe {
        mlx::mlx_unflatten(res, b, 0, chunks.as_ptr(), chunks.len(), stream)
    })?;
    let partial = ctx.matmul(a, b)?;
    if ctx.shapeless_compile() {
        ctx.guard_compiled_workspace(partial);
    }
    let partial = ctx.astype(partial, mlx::mlx_dtype__MLX_INT32)?;
    let result =
        ctx.emit(|res, stream| unsafe { mlx::mlx_sum_axis(res, partial, 0, false, stream) })?;
    ctx.mark_composed("batched exact chunked MatMulInteger");
    Ok(result)
}

pub(crate) fn matmul_integer_partial_fits(shape: &[i64]) -> bool {
    const MAX_BATCHED_PARTIAL_ELEMENTS: i64 = 64 * 1024 * 1024 / 4;
    shape.len() == 3
        && shape
            .iter()
            .try_fold(1i64, |size, &dim| {
                (dim > 0).then(|| size.checked_mul(dim)).flatten()
            })
            .is_some_and(|size| size <= MAX_BATCHED_PARTIAL_ELEMENTS)
}

fn matmul_integer_batched_fits(m: i32, k: i32, n: i32) -> bool {
    let chunks = (k + MAX_EXACT_ACCUM as i32 - 1) / MAX_EXACT_ACCUM as i32;
    matmul_integer_partial_fits(&[i64::from(chunks), i64::from(m), i64::from(n)])
}

fn matmul_integer_large_composed(
    ctx: &mut TranslationContext,
    inputs: [mlx::mlx_array; 4],
    modes: [i32; 2],
    [m, k, n]: [i32; 3],
) -> Result<mlx::mlx_array, MlxError> {
    if matmul_integer_batched_fits(m, k, n) {
        matmul_integer_large_batched(ctx, inputs, modes, k)
    } else {
        matmul_integer_large_fallback(ctx, inputs, modes, [m, k, n])
    }
}

fn matmul_integer_large(
    ctx: &mut TranslationContext,
    node: &NodeDesc,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let ashape = ctx.shape_of(a);
    let bshape = ctx.shape_of(b);
    if ashape.len() != 2 || bshape.len() != 2 || ashape[1] != bshape[0] {
        return Err(format!(
            "MatMulInteger: rank-2 operand shapes {ashape:?} and {bshape:?} must have matching inner dimensions; correct the inputs"
        ));
    }
    let [m, k, n] = [ashape[0], ashape[1], bshape[1]];
    if k <= MAX_EXACT_ACCUM as i32 || i64::from(k) > MAX_INT32_ACCUM {
        return Err(format!(
            "MatMulInteger: K={k} is outside the exact large-matrix range; use K in 257..={MAX_INT32_ACCUM}"
        ));
    }
    let total = m.checked_mul(n).ok_or_else(|| {
        format!(
            "MatMulInteger: output shape [{m},{n}] exceeds MLX limits; reduce the matrix dimensions"
        )
    })?;
    let (az, az_mode) = matmul_integer_zero(ctx, node, 2, ctx.dtype_of(a), m)?;
    let (bz, bz_mode) = matmul_integer_zero(ctx, node, 3, ctx.dtype_of(b), n)?;
    if total == 0 {
        if ctx.shapeless_compile() {
            return Err(
                "MatMulInteger: empty intermediate geometry requires eager execution".into(),
            );
        }
        return ctx.zeros(&[m, n], mlx::mlx_dtype__MLX_INT32);
    }
    let inputs = [a, b, az, bz];
    let modes = [az_mode, bz_mode];
    if ctx.shapeless_compile() {
        return matmul_integer_large_batched(ctx, inputs, modes, k);
    }
    let constant_weight = node.inputs[1].constant || node.inputs[1].source == Src::Initializer;
    let max_metal_rows = if constant_weight { 16 } else { 4 };
    if m > max_metal_rows || !metal::is_gpu(ctx)? {
        return matmul_integer_large_composed(ctx, inputs, modes, [m, k, n]);
    }
    let a = ctx.contiguous(a)?;
    if constant_weight {
        let Some(threads) = n.checked_mul(32) else {
            return matmul_integer_large_composed(ctx, inputs, modes, [m, k, n]);
        };
        let key = format!(
            "{}#matmul_integer_transposed#{k}x{n}",
            node.inputs[1].cache_key()
        );
        let b = if let Some(cached) = ctx.cache_get(&key) {
            cached
        } else {
            let transposed = ctx.transpose(b, &[1, 0])?;
            ctx.cache_contiguous(key, transposed)?
        };
        let y = Kernel {
            name: c"mlx_matmul_integer_transposed_matvec",
            source: include_str!("matmul/integer_matvec_transposed.metal"),
            header: "",
            templates: &[
                ("M", m),
                ("K", k),
                ("N", n),
                ("AZ_MODE", az_mode),
                ("BZ_MODE", bz_mode),
            ],
            shape: &[m, n],
            dtype: mlx::mlx_dtype__MLX_INT32,
            grid: [threads, 1, 1],
            group: [threads.min(256), 1, 1],
        }
        .run(ctx, &[("a", a), ("b", b), ("az", az), ("bz", bz)])?;
        ctx.mark_fast("mlx_matmul_integer_transposed_matvec");
        return Ok(y);
    }
    const SIMDGROUPS: i32 = 8;
    let groups = (n - 1) / 128 + 1;
    let split = (256 / groups).clamp(1, (k / (SIMDGROUPS * 16)).max(1));
    let Some(grid_x) = groups.checked_mul(32) else {
        return matmul_integer_large_composed(ctx, inputs, modes, [m, k, n]);
    };
    if total.checked_mul(split).is_none() {
        return matmul_integer_large_composed(ctx, inputs, modes, [m, k, n]);
    }
    let b = ctx.contiguous(b)?;
    let inputs = [("a", a), ("b", b), ("az", az), ("bz", bz)];
    let partial_shape = [split, m, n];
    let y = Kernel {
        name: c"mlx_matmul_integer_matvec",
        source: include_str!("matmul/integer_matvec.metal"),
        header: "",
        templates: &[
            ("M", m),
            ("K", k),
            ("N", n),
            ("AZ_MODE", az_mode),
            ("BZ_MODE", bz_mode),
            ("SIMDGROUPS", SIMDGROUPS),
            ("SPLIT", split),
        ],
        shape: &partial_shape,
        dtype: mlx::mlx_dtype__MLX_INT32,
        grid: [grid_x, split * SIMDGROUPS, 1],
        group: [32, SIMDGROUPS, 1],
    }
    .run(ctx, &inputs)?;
    let y = if split == 1 {
        ctx.reshape(y, &[m, n])?
    } else {
        ctx.emit(|res, stream| unsafe { mlx::mlx_sum_axis(res, y, 0, false, stream) })?
    };
    ctx.mark_fast("mlx_matmul_integer_matvec");
    Ok(y)
}

fn matmul_integer_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let a0 = ctx.resolve(&n.inputs[0])?;
    let b0 = ctx.resolve(&n.inputs[1])?;
    let ashape = ctx.shape_of(a0);
    let bshape = ctx.shape_of(b0);
    if ashape.len() != 2 || bshape.len() != 2 || ashape[1] != bshape[0] {
        return Err(format!(
            "MatMulInteger: rank-2 operand shapes {ashape:?} and {bshape:?} must have matching inner dimensions; correct the inputs"
        ));
    }
    if ashape[1] > MAX_EXACT_ACCUM as i32 {
        let y = matmul_integer_large(ctx, n, a0, b0)?;
        ctx.bind(&n.outputs[0], y);
        return Ok(());
    }
    let (az, az_mode) = matmul_integer_zero(ctx, n, 2, ctx.dtype_of(a0), ashape[0])?;
    let (bz, bz_mode) = matmul_integer_zero(ctx, n, 3, ctx.dtype_of(b0), bshape[1])?;
    let mut a = ctx.astype(a0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let mut b = ctx.astype(b0, mlx::mlx_dtype__MLX_FLOAT32)?;

    if az_mode != 0 {
        let mut azp = ctx.astype(az, mlx::mlx_dtype__MLX_FLOAT32)?;
        if ctx.ndim(azp) == 1 {
            azp = ctx.expand_dims(azp, 1)?;
        }
        a = sub(ctx, a, azp)?;
    }
    if bz_mode != 0 {
        let mut bzp = ctx.astype(bz, mlx::mlx_dtype__MLX_FLOAT32)?;
        if ctx.ndim(bzp) == 1 {
            bzp = ctx.expand_dims(bzp, 0)?;
        }
        b = sub(ctx, b, bzp)?;
    }

    let y = ctx.binary(mlx::mlx_matmul, a, b)?;
    let yr = round_e(ctx, y)?;
    let out = ctx.astype(yr, mlx::mlx_dtype__MLX_INT32)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- conv NCHW<->NHWC transforms (mlx convs are channels-last) ----------------------------------

fn to_channels_last(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    spatial_rank: usize,
) -> Result<mlx::mlx_array, MlxError> {
    let t = if spatial_rank == 1 {
        ctx.transpose(x, &[0, 2, 1])?
    } else {
        ctx.transpose(x, &[0, 2, 3, 1])?
    };
    ctx.contiguous(t)
}

fn from_channels_last(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    spatial_rank: usize,
) -> Result<mlx::mlx_array, MlxError> {
    let t = if spatial_rank == 1 {
        ctx.transpose(x, &[0, 2, 1])?
    } else {
        ctx.transpose(x, &[0, 3, 1, 2])?
    };
    ctx.contiguous(t)
}

fn weight_to_channels_last(
    ctx: &mut TranslationContext,
    w: mlx::mlx_array,
    spatial_rank: usize,
) -> Result<mlx::mlx_array, MlxError> {
    let t = if spatial_rank == 1 {
        ctx.transpose(w, &[0, 2, 1])?
    } else {
        ctx.transpose(w, &[0, 2, 3, 1])?
    };
    ctx.contiguous(t)
}

fn attr_or(n: &NodeDesc, name: &str, size: usize, value: i64) -> Vec<i64> {
    match n.int_arrays.get(name) {
        Some(v) if !v.is_empty() => v.clone(),
        _ => vec![value; size],
    }
}

/// Centered fp32 conv of an integer x/w pair: subtract zero points, widen, transform to channels-last,
/// conv, transform back to NCHW. `x_zp` is per-tensor scalar; `w_zp` is scalar or per-output-channel.
#[allow(clippy::too_many_arguments)]
fn centered_conv(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    x: mlx::mlx_array,
    w: mlx::mlx_array,
    has_x_zp: bool,
    x_zp: mlx::mlx_array,
    has_w_zp: bool,
    w_zp: mlx::mlx_array,
    spatial_rank: usize,
) -> Result<mlx::mlx_array, MlxError> {
    let mut x = ctx.astype(x, mlx::mlx_dtype__MLX_FLOAT32)?;
    let mut w = ctx.astype(w, mlx::mlx_dtype__MLX_FLOAT32)?;
    if has_x_zp {
        let xz = ctx.astype(x_zp, mlx::mlx_dtype__MLX_FLOAT32)?;
        x = sub(ctx, x, xz)?;
    }
    if has_w_zp {
        let wrank = ctx.shape_of(w).len();
        let wz = ctx.astype(w_zp, mlx::mlx_dtype__MLX_FLOAT32)?;
        let wz = align_per_axis(ctx, wz, wrank, 0)?; // per-output-channel = weight axis 0
        w = sub(ctx, w, wz)?;
    }

    let strides = attr_or(n, "strides", spatial_rank, 1);
    let pads = attr_or(n, "pads", 2 * spatial_rank, 0);
    let dilations = attr_or(n, "dilations", spatial_rank, 1);
    let group = n.ints.get("group").copied().unwrap_or(1) as i32;

    let xl = to_channels_last(ctx, x, spatial_rank)?;
    let wl = weight_to_channels_last(ctx, w, spatial_rank)?;
    let out = if spatial_rank == 1 {
        ctx.emit(|res, s| unsafe {
            mlx::mlx_conv1d(
                res,
                xl,
                wl,
                strides[0] as i32,
                pads[0] as i32,
                dilations[0] as i32,
                group,
                s,
            )
        })?
    } else {
        ctx.emit(|res, s| unsafe {
            mlx::mlx_conv2d(
                res,
                xl,
                wl,
                strides[0] as i32,
                strides[1] as i32,
                pads[0] as i32,
                pads[1] as i32,
                dilations[0] as i32,
                dilations[1] as i32,
                group,
                s,
            )
        })?
    };
    from_channels_last(ctx, out, spatial_rank)
}

// ---- ConvInteger --------------------------------------------------------------------------------

fn conv_integer_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let w = ctx.resolve(&n.inputs[1])?;
    let spatial_rank = ctx.shape_of(x).len() - 2;

    let has_x_zp = present(n, 2);
    let has_w_zp = present(n, 3);
    let x_zp = if has_x_zp {
        ctx.resolve(&n.inputs[2])?
    } else {
        x
    };
    let w_zp = if has_w_zp {
        ctx.resolve(&n.inputs[3])?
    } else {
        w
    };

    let out = centered_conv(ctx, n, x, w, has_x_zp, x_zp, has_w_zp, w_zp, spatial_rank)?;
    let r = round_e(ctx, out)?;
    let out = ctx.astype(r, mlx::mlx_dtype__MLX_INT32)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- QLinearMatMul ------------------------------------------------------------------------------
//
// The dequant->matmul->requantize intermediate stays fp32 on purpose. Although the final output is
// requantized to int8/uint8 (so an fp16 intermediate looked near-free), the matmul here accumulates
// the UN-scaled centered integers: each product is O(2^8 * 2^8) and summed over K, the accumulator
// routinely exceeds the fp16 max (65504) — even at K=16 full-range int8 inputs overflow to inf,
// which then corrupts the requantized output. Measured: fp16 here is unsafe, so we keep fp32.

fn qlinear_matmul_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let a0 = ctx.resolve(&n.inputs[0])?;
    let mut a = ctx.astype(a0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let asc0 = ctx.resolve(&n.inputs[1])?;
    let mut a_scale = ctx.astype(asc0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let b0 = ctx.resolve(&n.inputs[3])?;
    let mut b = ctx.astype(b0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let bsc0 = ctx.resolve(&n.inputs[4])?;
    let mut b_scale = ctx.astype(bsc0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let ysc0 = ctx.resolve(&n.inputs[6])?;
    let mut y_scale = ctx.astype(ysc0, mlx::mlx_dtype__MLX_FLOAT32)?;

    if present(n, 2) {
        let z0 = ctx.resolve(&n.inputs[2])?;
        let mut azp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let sz = ctx.size_of(azp);
        if sz > 1 {
            azp = ctx.reshape(azp, &[sz as i32, 1])?;
        }
        a = sub(ctx, a, azp)?;
    }
    if present(n, 5) {
        let z0 = ctx.resolve(&n.inputs[5])?;
        let mut bzp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let sz = ctx.size_of(bzp);
        if sz > 1 {
            bzp = ctx.reshape(bzp, &[1, sz as i32])?;
        }
        b = sub(ctx, b, bzp)?;
    }

    let acc = ctx.binary(mlx::mlx_matmul, a, b)?;

    let sz = ctx.size_of(a_scale);
    if sz > 1 {
        a_scale = ctx.reshape(a_scale, &[sz as i32, 1])?;
    }
    let sz = ctx.size_of(b_scale);
    if sz > 1 {
        b_scale = ctx.reshape(b_scale, &[1, sz as i32])?;
    }
    let sz = ctx.size_of(y_scale);
    if sz > 1 {
        y_scale = ctx.reshape(y_scale, &[1, sz as i32])?;
    }

    let m1 = mul(ctx, acc, a_scale)?;
    let m2 = mul(ctx, m1, b_scale)?;
    let scaled = div(ctx, m2, y_scale)?;
    let mut q = round_e(ctx, scaled)?;
    if present(n, 7) {
        let z0 = ctx.resolve(&n.inputs[7])?;
        let mut yzp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let sz = ctx.size_of(yzp);
        if sz > 1 {
            yzp = ctx.reshape(yzp, &[1, sz as i32])?;
        }
        q = add(ctx, q, yzp)?;
    }

    let (lo, hi, dt) = range_for(n.outputs[0].otype).ok_or("QLinearMatMul: bad output dtype")?;
    let flo = f32(ctx, lo);
    let fhi = f32(ctx, hi);
    let q = clip(ctx, q, flo, fhi)?;
    let out = ctx.astype(q, dt)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- QLinearConv --------------------------------------------------------------------------------
//
// Like QLinearMatMul, the conv intermediate stays fp32: the un-scaled centered-integer accumulation
// over the receptive field overflows the fp16 range (see the QLinearMatMul note), so fp16 is unsafe
// despite the int8/uint8 requantized output.

fn qlinear_conv_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let xsc0 = ctx.resolve(&n.inputs[1])?;
    let x_scale = ctx.astype(xsc0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let w = ctx.resolve(&n.inputs[3])?;
    let wsc0 = ctx.resolve(&n.inputs[4])?;
    let w_scale = ctx.astype(wsc0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let ysc0 = ctx.resolve(&n.inputs[6])?;
    let y_scale = ctx.astype(ysc0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let spatial_rank = ctx.shape_of(x).len() - 2;

    let has_x_zp = present(n, 2);
    let has_w_zp = present(n, 5);
    let x_zp = if has_x_zp {
        ctx.resolve(&n.inputs[2])?
    } else {
        x
    };
    let w_zp = if has_w_zp {
        ctx.resolve(&n.inputs[5])?
    } else {
        w
    };

    let mut acc = centered_conv(ctx, n, x, w, has_x_zp, x_zp, has_w_zp, w_zp, spatial_rank)?;
    let out_rank = ctx.shape_of(acc).len();

    if present(n, 8) {
        let b0 = ctx.resolve(&n.inputs[8])?;
        let bias = ctx.astype(b0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let bias = align_per_axis(ctx, bias, out_rank, 1)?;
        acc = add(ctx, acc, bias)?;
    }

    let xw = mul(ctx, x_scale, w_scale)?;
    let mult = div(ctx, xw, y_scale)?;
    let mult = align_per_axis(ctx, mult, out_rank, 1)?;
    let scaled = mul(ctx, acc, mult)?;
    let mut q = round_e(ctx, scaled)?;
    if present(n, 7) {
        let z0 = ctx.resolve(&n.inputs[7])?;
        let yzp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let yzp = align_per_axis(ctx, yzp, out_rank, 1)?;
        q = add(ctx, q, yzp)?;
    }

    let (lo, hi, dt) = range_for(n.outputs[0].otype).ok_or("QLinearConv: bad output dtype")?;
    let flo = f32(ctx, lo);
    let fhi = f32(ctx, hi);
    let q = clip(ctx, q, flo, fhi)?;
    let out = ctx.astype(q, dt)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- claim predicates ---------------------------------------------------------------------------

const MAX_EXACT_ACCUM: i64 = 256;
// Worst-case centered operands are each in [-255, 255].
const MAX_INT32_ACCUM: i64 = i32::MAX as i64 / (255 * 255);

fn is_uint8(t: ort::ONNXTensorElementDataType) -> bool {
    t == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
}
fn is_float(t: ort::ONNXTensorElementDataType) -> bool {
    mlx_float_dtype(t).is_some()
}
fn is_int8or(t: ort::ONNXTensorElementDataType) -> bool {
    t == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
        || t == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
}
fn is_quant_output(t: ort::ONNXTensorElementDataType) -> bool {
    t == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
        || t == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
        || t == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16
        || t == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16
}
fn is_dequant_input(t: ort::ONNXTensorElementDataType) -> bool {
    is_quant_output(t)
        || packed4_signed(t).is_some()
        || super::float8::Format::from_onnx(t).is_some()
        || t == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
}

fn block_shape_ok(data: &[i64], param: &[i64], axis: usize, block_size: i64) -> bool {
    if block_size <= 0
        || axis >= data.len()
        || data.len() != param.len()
        || data.iter().any(|&d| d <= 0)
    {
        return false;
    }
    if data
        .iter()
        .zip(param)
        .enumerate()
        .any(|(i, (&d, &p))| p <= 0 || (i != axis && p != d))
    {
        return false;
    }
    let d = data[axis];
    let scales = param[axis];
    scales
        .checked_mul(block_size)
        .is_some_and(|upper| d <= upper)
        && (scales - 1)
            .checked_mul(block_size)
            .is_some_and(|lower| lower < d)
}

fn quant_param_shape_ok(data: &[i64], param: &[i64], axis: usize, block_size: i64) -> bool {
    match block_size {
        0 => {
            param.is_empty()
                || param == [1]
                || (!data.is_empty()
                    && param.len() == 1
                    && (param[0] == data[axis] || param[0] < 0 || data[axis] < 0))
        }
        _ => block_shape_ok(data, param, axis, block_size),
    }
}

fn claim_quant_axis(rank: usize, axis: i64, param_shape: &[i64]) -> Option<usize> {
    if param_shape.is_empty() || param_shape == [1] {
        // Axis is irrelevant for per-tensor quantization, including scalar data.
        Some(0)
    } else {
        quant_axis(rank, axis)
    }
}

fn output_dtype_matches(node: &NodeView, actual: ort::ONNXTensorElementDataType) -> bool {
    let requested = node.int_attr("output_dtype", 0);
    requested == 0 || requested == actual as i64
}

const QUANT_BLOCKED_SHAPE_REASON: &str = "blocked quantization expands scale blocks with static geometry that lacks Primitive::output_shapes";

fn quantize_linear_compile_shape_safety(node: &NodeView) -> crate::registry::CompileShapeSafety {
    if node
        .output_info(0)
        .is_some_and(|out| super::float8::Format::from_onnx(out.dtype).is_some())
    {
        CompileShapeSafety::EagerOnly {
            reason: "FP8 quantization produces byte payloads with device-specialized geometry",
        }
    } else if node.int_attr("block_size", 0) != 0 {
        crate::registry::CompileShapeSafety::ShapeKeyedOnly {
            reason: QUANT_BLOCKED_SHAPE_REASON,
        }
    } else {
        crate::registry::CompileShapeSafety::Shapeless
    }
}

fn dequantize_linear_compile_shape_safety(node: &NodeView) -> crate::registry::CompileShapeSafety {
    if node
        .input_info(0)
        .is_some_and(|info| packed4_signed(info.dtype).is_some())
    {
        CompileShapeSafety::EagerOnly {
            reason: "packed Q/DQ keeps logical ONNX metadata separate from byte storage",
        }
    } else if node
        .input_info(0)
        .is_some_and(|info| super::float8::Format::from_onnx(info.dtype).is_some())
    {
        CompileShapeSafety::EagerOnly {
            reason: "FP8 DQ transports bit patterns that MLX cannot represent as a tensor dtype",
        }
    } else {
        quantize_linear_compile_shape_safety(node)
    }
}

/// A zero-point / scale parameter is claimable when absent, or present with dtype `want` and shape
/// scalar or 1-D of length `axis_len` (per-axis). `axis_len < 0` disables per-axis (scalar only).
fn param_ok(
    node: &NodeView,
    i: usize,
    want: ort::ONNXTensorElementDataType,
    axis_len: i64,
) -> bool {
    if !node.input_present(i) {
        return true;
    }
    let info = match node.input_info(i) {
        Some(x) => x,
        None => return false,
    };
    if info.dtype != want {
        return false;
    }
    if info.shape.is_empty() || (info.shape.len() == 1 && info.shape[0] == 1) {
        return true;
    }
    axis_len >= 0 && info.shape.len() == 1 && info.shape[0] == axis_len
}

fn static_positive(shape: &[i64]) -> bool {
    !shape.is_empty() && shape.iter().all(|&d| d > 0)
}

const QUANT_GEOMETRY_SHAPE_REASON: &str =
    "static quantized geometry unavailable; shapeless compile denied conservatively";

fn block_quantized_compile_shape_safety(k: i64, block: i64) -> CompileShapeSafety {
    if k <= 0 || block <= 0 {
        return CompileShapeSafety::ShapeKeyedOnly {
            reason: QUANT_GEOMETRY_SHAPE_REASON,
        };
    }
    if k % block != 0 {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_SLICE_SHAPE_REASON,
        }
    } else {
        CompileShapeSafety::Shapeless
    }
}

fn block_quantized_fp4_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    let k = node
        .input_info(0)
        .and_then(|input| input.shape.last().copied())
        .unwrap_or(0);
    block_quantized_compile_shape_safety(k, node.int_attr("block_size", 16))
}

fn block_quantized_fp8_compile_shape_safety(_node: &NodeView) -> CompileShapeSafety {
    CompileShapeSafety::EagerOnly {
        reason: "FP8 block products import byte payloads and specialize GPU geometry",
    }
}

fn matmulnbits_compile_shape_safety_for(
    k: i64,
    block: i64,
    bits: i64,
    has_zero_points: bool,
) -> CompileShapeSafety {
    if k <= 0 || block <= 0 {
        return CompileShapeSafety::ShapeKeyedOnly {
            reason: QUANT_GEOMETRY_SHAPE_REASON,
        };
    }
    if k % block != 0 {
        return CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_PAD_SHAPE_REASON,
        };
    }
    let nblocks = k / block;
    if has_zero_points && bits < 8 && nblocks % (8 / bits) != 0 {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_SLICE_SHAPE_REASON,
        }
    } else {
        CompileShapeSafety::Shapeless
    }
}

fn matmulnbits_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    matmulnbits_compile_shape_safety_for(
        node.int_attr("K", 0),
        node.int_attr("block_size", 32),
        node.int_attr("bits", 4),
        node.input_present(3),
    )
}

fn gather_block_quantized_compile_shape_safety_for(
    packed_data: i64,
    packed_zero_points: i64,
    block: i64,
    bits: i64,
    has_zero_points: bool,
) -> CompileShapeSafety {
    if packed_data <= 0
        || block <= 0
        || !matches!(bits, 2 | 4 | 8)
        || (has_zero_points && packed_zero_points <= 0)
    {
        return CompileShapeSafety::ShapeKeyedOnly {
            reason: QUANT_GEOMETRY_SHAPE_REASON,
        };
    }
    let components = 8 / bits;
    let d = packed_data * components;
    let nblocks = (d + block - 1) / block;
    if d % block != 0 || (has_zero_points && packed_zero_points * components != nblocks) {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_SLICE_SHAPE_REASON,
        }
    } else {
        CompileShapeSafety::Shapeless
    }
}

fn gather_block_quantized_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    if node.input_info(0).is_some_and(|data| data.shape.len() > 2) {
        return CompileShapeSafety::ShapeKeyedOnly {
            reason: QUANT_GEOMETRY_SHAPE_REASON,
        };
    }
    let packed_data = node
        .input_info(0)
        .and_then(|input| input.shape.last().copied())
        .unwrap_or(0);
    let packed_zero_points = node
        .input_info(3)
        .and_then(|input| input.shape.last().copied())
        .unwrap_or(0);
    gather_block_quantized_compile_shape_safety_for(
        packed_data,
        packed_zero_points,
        node.int_attr("block_size", 128),
        node.int_attr("bits", 4),
        node.input_present(3),
    )
}

fn matmulnbits_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(node.num_outputs() >= 1, "requires at least one output");
    let out = match node.output_info(0) {
        Some(o) => o,
        None => deny!("missing output type/shape info"),
    };
    require!(
        is_mlx_float(out.dtype),
        "output must be a float (fp32/fp16/bf16), got {}",
        crate::registry::ort_dtype_name(out.dtype)
    );
    let (a, b, s) = match (node.input_info(0), node.input_info(1), node.input_info(2)) {
        (Some(a), Some(b), Some(s)) => (a, b, s),
        _ => deny!("missing tensor type/shape info on an input"),
    };
    require!(
        is_mlx_float(a.dtype) && is_uint8(b.dtype) && is_mlx_float(s.dtype),
        "activation/scales must be float (fp32/fp16/bf16) and packed weights uint8, got a={}, b={}, scales={}",
        crate::registry::ort_dtype_name(a.dtype),
        crate::registry::ort_dtype_name(b.dtype),
        crate::registry::ort_dtype_name(s.dtype)
    );
    // The in-graph dequant + matmul run in the activation's float dtype, so activation, scales and
    // output must share one float dtype (q4f16 = all fp16; q4 = all fp32).
    require!(
        a.dtype == s.dtype && a.dtype == out.dtype,
        "activation, scales and output must share one float dtype, got a={}, scales={}, out={}",
        crate::registry::ort_dtype_name(a.dtype),
        crate::registry::ort_dtype_name(s.dtype),
        crate::registry::ort_dtype_name(out.dtype)
    );
    require!(
        node.int_attr("weight_prepacked", 0) == 0,
        "weight_prepacked layouts are unsupported; raw block-packed weights are required"
    );
    if node.input_present(3) {
        match node.input_info(3) {
            Some(zp) if is_uint8(zp.dtype) || zp.dtype == a.dtype => {}
            _ => deny!("zero_points must be packed uint8 or share the activation float dtype"),
        }
    }
    require!(nin <= 6 && !node.input_present(4), "g_idx is unsupported");
    let bits = node.int_attr("bits", 4);
    let block = node.int_attr("block_size", 32);
    require!(
        matches!(bits, 2 | 4 | 8),
        "only 2-bit, 4-bit and 8-bit weights are supported"
    );
    require!(
        block >= 16 && block <= i32::MAX as i64 && (block as u64).is_power_of_two(),
        "block_size must be a power of two >=16 within MLX limits (got {block})"
    );
    let k = node.int_attr("K", 0);
    let big_n = node.int_attr("N", 0);
    require!(
        k > 0 && k <= i32::MAX as i64 && big_n > 0 && big_n <= i32::MAX as i64,
        "K and N must be positive within MLX limits"
    );
    let nblocks = (k + block - 1) / block;
    require!(
        nblocks * block <= i32::MAX as i64,
        "padded K must fit MLX dimensions"
    );
    require!(
        !a.shape.is_empty() && a.shape.last().is_some_and(|&d| d == k || d < 0),
        "activation last dimension must equal K"
    );
    require!(
        b.shape == [big_n, nblocks, block * bits / 8]
            && s.shape.iter().all(|&d| d > 0)
            && s.shape.iter().try_fold(1i64, |a, &d| a.checked_mul(d)) == Some(big_n * nblocks),
        "packed weight geometry and scale count must match N, K, block_size and bits"
    );
    if let Some(zp) = node.input_info(3) {
        let cols = if is_uint8(zp.dtype) {
            (nblocks + 8 / bits - 1) / (8 / bits)
        } else {
            nblocks
        };
        require!(
            zp.shape.iter().all(|&d| d > 0)
                && zp.shape.iter().try_fold(1i64, |a, &d| a.checked_mul(d)) == Some(big_n * cols),
            "zero_points count must match packed or floating block geometry"
        );
    }
    if let Some(bias) = node.input_info(5) {
        require!(
            bias.dtype == a.dtype && bias.shape == [big_n],
            "bias must be activation dtype [N]"
        );
    }
    Ok(())
}

fn gather_block_quantized_claim(node: &NodeView) -> ClaimResult {
    require!(node.num_outputs() >= 1, "requires at least one output");
    let out = match node.output_info(0) {
        Some(o) => o,
        None => deny!("missing output type/shape info"),
    };
    let (data, idx, scales) = match (node.input_info(0), node.input_info(1), node.input_info(2)) {
        (Some(d), Some(i), Some(s)) => (d, i, s),
        _ => deny!("missing tensor type/shape info on an input"),
    };
    let bits = node.int_attr("bits", 4);
    require!(
        matches!(bits, 2 | 4 | 8),
        "bits={bits} is unsupported; uint8 data must use 2, 4, or 8 bits"
    );
    let rank = data.shape.len();
    let components = 8 / bits;
    require!(
        rank >= 2
            && data.shape.iter().all(|&d| d > 0)
            && data.shape.iter().all(|&d| d <= i32::MAX as i64),
        "data must have rank >= 2 and static positive dimensions that fit MLX i32 geometry"
    );
    if !is_uint8(data.dtype)
        || !is_int_index(idx.dtype)
        || scales.dtype != out.dtype
        || !is_mlx_float(scales.dtype)
    {
        deny!("data must be uint8, indices int32/int64, and scales/output the same float dtype");
    }
    if node.input_present(3) {
        match node.input_info(3) {
            Some(zp) if is_uint8(zp.dtype) => {}
            _ => deny!("zero_points must be uint8 when present"),
        }
    }
    let r = rank as i64;
    let gather_axis = node.int_attr("gather_axis", 0);
    let quantize_axis = node.int_attr("quantize_axis", 1);
    require!(
        (gather_axis == 0 || gather_axis == -r) && (quantize_axis == r - 1 || quantize_axis == -1),
        "uint8 data requires gather_axis=0 and quantize_axis=last; got gather_axis={gather_axis}, quantize_axis={quantize_axis} for rank {rank}"
    );
    let block = node.int_attr("block_size", 128);
    require!(
        (16..=i32::MAX as i64).contains(&block) && (block as u64).is_power_of_two(),
        "block_size must be a power of two at least 16"
    );
    let d = data.shape[rank - 1] * components;
    let blocks = (d + block - 1) / block;
    require!(
        data.shape[1..rank - 1]
            .iter()
            .product::<i64>()
            .saturating_mul(blocks * block)
            <= i32::MAX as i64,
        "expanded block geometry must fit MLX dimensions"
    );
    let mut scale_shape = data.shape.clone();
    scale_shape[rank - 1] = blocks;
    require!(
        scales.shape == scale_shape,
        "scales must have shape {scale_shape:?} (data shape with last axis ceil(D/block_size))"
    );
    if let Some(zp) = node.input_info(3) {
        let mut zp_shape = scale_shape;
        zp_shape[rank - 1] = (blocks + components - 1) / components;
        require!(
            zp.shape == zp_shape,
            "zero_points must have shape {zp_shape:?} ({components} packed values per byte)"
        );
    }
    Ok(())
}

fn quantize_linear_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (2..=3).contains(&nin) && node.num_outputs() >= 1,
        "expects 2 or 3 inputs and at least one output"
    );
    let (x, s, o) = match (node.input_info(0), node.input_info(1), node.output_info(0)) {
        (Some(x), Some(s), Some(o)) => (x, s, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_float(x.dtype)
        && x.dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
    {
        deny!(
            "input dtype must be float32, float16, bfloat16, or int32; got {}",
            crate::registry::ort_dtype_name(x.dtype),
        );
    }
    if !is_float(s.dtype)
        && s.dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
    {
        deny!(
            "scale dtype must be float32, float16, bfloat16, or int32; got {}",
            crate::registry::ort_dtype_name(s.dtype)
        );
    }
    let fp8 = o.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN;
    if fp8 {
        require!(
            node.since_version() >= 19
                && is_float(x.dtype)
                && s.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                && s.shape.iter().product::<i64>() == 1
                && node.int_attr("block_size", 0) == 0
                && node.int_attr("saturate", 1) == 1
                && matches!(node.int_attr("precision", 0), 0 | 1),
            "FP8 QuantizeLinear requires opset >=19, scalar FP32 scale/precision, E4M3FN and saturate=1"
        );
    } else if !is_quant_output(o.dtype) {
        deny!(
            "output dtype {} must be int8, uint8, int16, uint16, or scalar saturated E4M3FN",
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    let axis = match claim_quant_axis(x.shape.len(), node.int_attr("axis", 1), &s.shape) {
        Some(axis) => axis,
        None => deny!(
            "axis must be within [-rank, rank-1] for rank {}",
            x.shape.len()
        ),
    };
    let block_size = node.int_attr("block_size", 0);
    if !quant_param_shape_ok(&x.shape, &s.shape, axis, block_size) {
        deny!(
            "scale shape {:?} is invalid for input {:?}, axis {axis}, block_size {block_size}",
            s.shape,
            x.shape
        );
    }
    let precision = node.int_attr("precision", 0);
    let precision_type = if precision == 0 {
        s.dtype
    } else {
        precision as _
    };
    if !is_float(precision_type) {
        deny!("precision must be float32, float16, or bfloat16");
    }
    if !output_dtype_matches(node, o.dtype) {
        deny!(
            "output_dtype does not match output dtype {}",
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    if node.input_present(2) {
        match node.input_info(2) {
            Some(z)
                if z.dtype == o.dtype
                    && z.shape == s.shape
                    && quant_param_shape_ok(&x.shape, &z.shape, axis, block_size) => {}
            _ => deny!(
                "zero_point must match output dtype {} and scale shape",
                crate::registry::ort_dtype_name(o.dtype)
            ),
        }
    } else if node.int_attr("output_dtype", 0) == 0
        && o.dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
    {
        deny!("without zero_point, output_dtype must be set unless output is uint8");
    }
    Ok(())
}

fn dequantize_linear_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (2..=3).contains(&nin) && node.num_outputs() >= 1,
        "expects 2 or 3 inputs and at least one output"
    );
    let (x, s, o) = match (node.input_info(0), node.input_info(1), node.output_info(0)) {
        (Some(x), Some(s), Some(o)) => (x, s, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_dequant_input(x.dtype) || !is_float(s.dtype) || !is_float(o.dtype) {
        deny!(
            "input dtype {} must be int4, uint4, int8, uint8, int16, uint16, int32, or float8; scale/output must be float32, float16, or bfloat16 (got {} -> {})",
            crate::registry::ort_dtype_name(x.dtype),
            crate::registry::ort_dtype_name(s.dtype),
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    if super::float8::Format::from_onnx(x.dtype).is_some() {
        require!(
            node.since_version() >= 19,
            "float8 DQ requires opset 19 or later"
        );
        require!(
            x.shape.iter().all(|&d| d <= i32::MAX as i64),
            "float8 DQ dimensions must fit int32"
        );
    }
    if packed4_signed(x.dtype).is_some() {
        require!(
            node.since_version() >= 21,
            "packed DQ requires opset 21 or later"
        );
        require!(
            x.shape.iter().all(|&d| d <= i32::MAX as i64),
            "packed DQ dimensions must fit int32"
        );
        require!(
            x.shape.len() == o.shape.len()
                && x.shape
                    .iter()
                    .zip(&o.shape)
                    .all(|(&x, &o)| x < 0 || o < 0 || x == o),
            "packed DQ output shape must match its logical input shape"
        );
        if x.shape.iter().all(|&d| d >= 0) {
            require!(
                x.shape.contains(&0)
                    || x.shape
                        .iter()
                        .try_fold(1i64, |n, &d| n.checked_mul(d))
                        .is_some_and(|count| count <= i64::from(i32::MAX - 1)),
                "packed DQ logical element count must fit int32 unpack indexing"
            );
        }
    }
    let axis = match claim_quant_axis(x.shape.len(), node.int_attr("axis", 1), &s.shape) {
        Some(axis) => axis,
        None => deny!(
            "axis must be within [-rank, rank-1] for rank {}",
            x.shape.len()
        ),
    };
    let block_size = node.int_attr("block_size", 0);
    if !quant_param_shape_ok(&x.shape, &s.shape, axis, block_size) {
        deny!(
            "scale shape {:?} is invalid for input {:?}, axis {axis}, block_size {block_size}",
            s.shape,
            x.shape
        );
    }
    if !output_dtype_matches(node, o.dtype) {
        deny!(
            "output_dtype does not match output dtype {}",
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    if node.int_attr("output_dtype", 0) == 0 && o.dtype != s.dtype {
        deny!("without output_dtype, output dtype must match scale dtype");
    }
    if node.input_present(2) {
        match node.input_info(2) {
            Some(z)
                if z.dtype == x.dtype
                    && z.shape == s.shape
                    && quant_param_shape_ok(&x.shape, &z.shape, axis, block_size) => {}
            _ => deny!(
                "zero_point must match input dtype {} and scale shape",
                crate::registry::ort_dtype_name(x.dtype)
            ),
        }
    }
    Ok(())
}

fn dynamic_quantize_linear_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 3,
        "expects 1 input and 3 outputs, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (x, y, sc, z) = match (
        node.input_info(0),
        node.output_info(0),
        node.output_info(1),
        node.output_info(2),
    ) {
        (Some(x), Some(y), Some(sc), Some(z)) => (x, y, sc, z),
        _ => deny!("missing tensor type/shape info on an input or output"),
    };
    require!(
        is_float(x.dtype) && is_uint8(y.dtype) && is_float(sc.dtype) && is_uint8(z.dtype),
        "input and scale must be float32; quantized output and zero point must be uint8"
    );
    Ok(())
}

fn matmul_integer_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (2..=4).contains(&nin) && node.num_outputs() >= 1,
        "expects 2 to 4 inputs and at least one output"
    );
    let (a, b, o) = match (node.input_info(0), node.input_info(1), node.output_info(0)) {
        (Some(a), Some(b), Some(o)) => (a, b, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_int8or(a.dtype)
        || !is_int8or(b.dtype)
        || o.dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
    {
        deny!(
            "input dtypes {} and {} must be int8 or uint8, and output dtype {} must be int32",
            crate::registry::ort_dtype_name(a.dtype),
            crate::registry::ort_dtype_name(b.dtype),
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    if a.shape.len() != 2 || b.shape.len() != 2 {
        deny!("inputs must both be rank-2 matrices");
    }
    let k = a.shape[1];
    if k <= 0 || k != b.shape[0] || k > MAX_INT32_ACCUM {
        deny!("inner dimensions must match and K must be 1..={MAX_INT32_ACCUM}");
    }
    if node.input_present(2) {
        match node.input_info(2) {
            Some(z) if z.dtype == a.dtype && z.shape.len() <= 1 => {}
            _ => deny!(
                "a_zero_point must match A dtype {} and be scalar or rank-1",
                crate::registry::ort_dtype_name(a.dtype)
            ),
        }
    }
    if node.input_present(3) {
        match node.input_info(3) {
            Some(z) if z.dtype == b.dtype && z.shape.len() <= 1 => {}
            _ => deny!(
                "b_zero_point must match B dtype {} and be scalar or rank-1",
                crate::registry::ort_dtype_name(b.dtype)
            ),
        }
    }
    if k > MAX_EXACT_ACCUM {
        for (index, dtype, axis) in [(2, a.dtype, a.shape[0]), (3, b.dtype, b.shape[1])] {
            if node.input_present(index) {
                let info = node.input_info(index).expect("zero point validated above");
                require!(
                    info.dtype == dtype
                        && (info.shape.is_empty()
                            || info.shape == [1]
                            || info.shape.len() == 1
                                && (info.shape[0] == axis || info.shape[0] < 0 || axis < 0)),
                    "zero point input {index} must match its operand dtype and be scalar or match its matrix axis"
                );
            }
        }
        require!(
            a.shape[0] <= i32::MAX as i64
                && b.shape[1] <= i32::MAX as i64
                && (a.shape[0] < 0
                    || b.shape[1] < 0
                    || a.shape[0]
                        .checked_mul(b.shape[1])
                        .is_some_and(|v| v <= i32::MAX as i64)),
            "MatMulInteger output geometry must fit MLX dimensions"
        );
    }
    Ok(())
}

fn matmul_integer_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    let axes = [
        node.input_info(0)
            .and_then(|info| info.shape.first().copied()),
        node.input_info(1)
            .and_then(|info| info.shape.get(1).copied()),
    ];
    let static_zero_points = (2..4).all(|index| {
        !node.input_present(index)
            || (node.input_rank_known(index) == Some(true)
                && node.input_info(index).is_some_and(|info| {
                    info.shape.is_empty()
                        || info.shape == [1]
                        || axes[index - 2].is_some_and(|axis| axis > 0 && info.shape == [axis])
                }))
    });
    if !static_zero_points {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: "MatMulInteger requires live zero-point shape validation",
        }
    } else {
        CompileShapeSafety::Shapeless
    }
}

fn conv_attrs_ok(
    node: &NodeView,
    spatial_rank: usize,
    w_shape: &[i64],
    channels: i64,
    group: i64,
) -> bool {
    if node.string_attr("auto_pad", "NOTSET") != "NOTSET" {
        return false;
    }
    if group <= 0 || channels % group != 0 || w_shape[1] != channels / group {
        return false;
    }
    if w_shape[0] % group != 0 {
        return false;
    }
    let get = |name: &str, def_len: usize, def: i64| -> Option<Vec<i64>> {
        let (present, v) = node.ints_attr(name);
        if !present {
            Some(vec![def; def_len])
        } else if v.len() == def_len {
            Some(v)
        } else {
            None
        }
    };
    let strides = match get("strides", spatial_rank, 1) {
        Some(v) => v,
        None => return false,
    };
    let dilations = match get("dilations", spatial_rank, 1) {
        Some(v) => v,
        None => return false,
    };
    let pads = match get("pads", 2 * spatial_rank, 0) {
        Some(v) => v,
        None => return false,
    };
    if strides.iter().any(|&v| v <= 0)
        || dilations.iter().any(|&v| v <= 0)
        || pads.iter().any(|&v| v < 0)
    {
        return false;
    }
    for i in 0..spatial_rank {
        if pads[i] != pads[i + spatial_rank] {
            return false; // mlx conv takes a symmetric pad only
        }
    }
    let (kpresent, kernel) = node.ints_attr("kernel_shape");
    if kpresent {
        if kernel.len() != spatial_rank {
            return false;
        }
        for i in 0..spatial_rank {
            if kernel[i] != w_shape[i + 2] {
                return false;
            }
        }
    }
    true
}

fn conv_accum_exact(w_shape: &[i64]) -> bool {
    let mut n_acc = w_shape[1];
    for &d in &w_shape[2..] {
        n_acc *= d;
    }
    (1..=MAX_EXACT_ACCUM).contains(&n_acc)
}

fn conv_integer_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (2..=4).contains(&nin) && node.num_outputs() == 1,
        "expects 2 to 4 inputs and 1 output"
    );
    let (x, w, o) = match (node.input_info(0), node.input_info(1), node.output_info(0)) {
        (Some(x), Some(w), Some(o)) => (x, w, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_int8or(x.dtype)
        || !is_int8or(w.dtype)
        || o.dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
    {
        deny!(
            "input dtypes {} and {} must be int8 or uint8, and output dtype {} must be int32",
            crate::registry::ort_dtype_name(x.dtype),
            crate::registry::ort_dtype_name(w.dtype),
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    if (x.shape.len() != 3 && x.shape.len() != 4) || w.shape.len() != x.shape.len() {
        deny!("input/weight must have matching rank, with input rank 3 or 4");
    }
    if !static_positive(&x.shape) || !static_positive(&w.shape) {
        deny!("input and weight shapes must be static and positive");
    }
    let spatial_rank = x.shape.len() - 2;
    let group = node.int_attr("group", 1);
    require!(
        conv_attrs_ok(node, spatial_rank, &w.shape, x.shape[1], group),
        "convolution attributes, channels, group, or kernel shape are unsupported"
    );
    require!(
        conv_accum_exact(&w.shape),
        "convolution accumulation size must be 1..={MAX_EXACT_ACCUM}"
    );
    require!(
        param_ok(node, 2, x.dtype, -1),
        "x_zero_point must match input dtype {} and be scalar",
        crate::registry::ort_dtype_name(x.dtype)
    );
    require!(
        param_ok(node, 3, w.dtype, w.shape[0]),
        "w_zero_point must match weight dtype {} and be scalar or per-output-channel",
        crate::registry::ort_dtype_name(w.dtype)
    );
    Ok(())
}

fn qlinear_matmul_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 8 && node.num_outputs() == 1,
        "expects 8 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (a, b, o) = match (node.input_info(0), node.input_info(3), node.output_info(0)) {
        (Some(a), Some(b), Some(o)) => (a, b, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_int8or(a.dtype) || !is_int8or(b.dtype) || !is_int8or(o.dtype) {
        deny!("A, B, and output must each be int8 or uint8");
    }
    if a.shape.len() != 2 || b.shape.len() != 2 {
        deny!("A and B must be rank-2 matrices");
    }
    let (m, k, big_n) = (a.shape[0], a.shape[1], b.shape[1]);
    if k <= 0 || k != b.shape[0] || k > MAX_EXACT_ACCUM || m <= 0 || big_n <= 0 {
        deny!(
            "matrix dimensions must be positive, inner dimensions match, and K must be 1..={MAX_EXACT_ACCUM}"
        );
    }
    let f = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    require!(
        param_ok(node, 1, f, m),
        "a_scale must be float32 and scalar or length M"
    );
    require!(
        param_ok(node, 2, a.dtype, m),
        "a_zero_point must match A dtype and be scalar or length M"
    );
    require!(
        param_ok(node, 4, f, big_n),
        "b_scale must be float32 and scalar or length N"
    );
    require!(
        param_ok(node, 5, b.dtype, big_n),
        "b_zero_point must match B dtype and be scalar or length N"
    );
    require!(
        param_ok(node, 6, f, big_n),
        "y_scale must be float32 and scalar or length N"
    );
    require!(
        param_ok(node, 7, o.dtype, big_n),
        "y_zero_point must match output dtype and be scalar or length N"
    );
    Ok(())
}

fn qlinear_conv_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (8..=9).contains(&nin) && node.num_outputs() == 1,
        "expects 8 or 9 inputs and 1 output"
    );
    let (x, w, o) = match (node.input_info(0), node.input_info(3), node.output_info(0)) {
        (Some(x), Some(w), Some(o)) => (x, w, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_int8or(x.dtype) || !is_int8or(w.dtype) || !is_int8or(o.dtype) {
        deny!("input, weight, and output must each be int8 or uint8");
    }
    if (x.shape.len() != 3 && x.shape.len() != 4) || w.shape.len() != x.shape.len() {
        deny!("input/weight must have matching rank, with input rank 3 or 4");
    }
    if !static_positive(&x.shape) || !static_positive(&w.shape) {
        deny!("input and weight shapes must be static and positive");
    }
    let spatial_rank = x.shape.len() - 2;
    let big_m = w.shape[0];
    let group = node.int_attr("group", 1);
    require!(
        conv_attrs_ok(node, spatial_rank, &w.shape, x.shape[1], group),
        "convolution attributes, channels, group, or kernel shape are unsupported"
    );
    require!(
        conv_accum_exact(&w.shape),
        "convolution accumulation size must be 1..={MAX_EXACT_ACCUM}"
    );
    let f = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    require!(param_ok(node, 1, f, -1), "x_scale must be a scalar float32");
    require!(
        param_ok(node, 2, x.dtype, -1),
        "x_zero_point must match input dtype and be scalar"
    );
    require!(
        param_ok(node, 4, f, big_m),
        "w_scale must be float32 and scalar or per-output-channel"
    );
    require!(
        param_ok(node, 5, w.dtype, big_m),
        "w_zero_point must match weight dtype and be scalar or per-output-channel"
    );
    require!(param_ok(node, 6, f, -1), "y_scale must be a scalar float32");
    require!(
        param_ok(node, 7, o.dtype, -1),
        "y_zero_point must match output dtype and be scalar"
    );
    if node.input_present(8) {
        match node.input_info(8) {
            Some(bi)
                if bi.dtype
                    == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                    && bi.shape.len() == 1
                    && bi.shape[0] == big_m => {}
            _ => deny!("bias must be int32 with one element per output channel"),
        }
    }
    Ok(())
}

// ---- QMoE ---------------------------------------------------------------------------------------
// Quantized Mixture-of-Experts (com.microsoft.QMoE). Supported subset: quant_type='int', symmetric
// int4/int8 column- or block-wise expert weights, top-k softmax routing, and SwiGLU (interleaved,
// swiglu_fusion=1) / silu / gelu / relu / identity activation. Block sizes supported by MLX affine
// quantization use gathered matmuls over just the selected experts. Other blocks use dense matmuls.
// Declined (left to ORT CPU):
// fc3 experts, asymmetric zero_points, router_weights, sparse-mixer, and fp4/fp8/wfp4afp8 quant.

const QMOE_IN_INPUT: usize = 0;
const QMOE_IN_ROUTER: usize = 1;
const QMOE_IN_FC1_W: usize = 2;
const QMOE_IN_FC1_S: usize = 3;
const QMOE_IN_FC1_B: usize = 4;
const QMOE_IN_FC2_W: usize = 5;
const QMOE_IN_FC2_S: usize = 6;
const QMOE_IN_FC2_B: usize = 7;
const QMOE_IN_FC3_W: usize = 8;
const QMOE_IN_FC1_ZP: usize = 11;
const QMOE_IN_FC2_ZP: usize = 12;
const QMOE_IN_ROUTER_W: usize = 14;

/// Dequantize a symmetric int4/int8 expert-weight tensor [E, N, ceil(K/pack)] to a dense [E, N, K]
/// MLX array in `comp_dt`. Faithful to ORT's `DequantizeBlock`: value = (q - 2^(bits-1)) * scale,
/// where the nibble/byte for column c is at packed index c/pack with shift (c%pack)*bits, and each
/// scale spans `block_size` columns along K (column-wise = one scale per row when block_size==0).
#[allow(clippy::too_many_arguments)] // full expert-weight geometry (E/N/K/bits/block) + ctx/indices
fn qmoe_dequant(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    widx: usize,
    sidx: usize,
    e: i64,
    nrows: i64,
    k: i64,
    bits: i64,
    block_size: i64,
    comp_dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    let pack = 8 / bits;
    if block_size > 0 && k % block_size != 0 {
        return Err(format!(
            "QMoE: K={k} not divisible by block_size={block_size}"
        ));
    }
    let blocks = if block_size > 0 { k / block_size } else { 1 };
    let block = if block_size > 0 { block_size } else { k };
    let rows = (e * nrows) as i32;
    let packed_k = (k + pack - 1) / pack;
    let wp = ctx.resolve(&n.inputs[widx])?;
    let w2d = ctx.reshape(wp, &[rows, packed_k as i32])?;
    let q = if bits == 4 {
        let un = unpack_nibbles(ctx, w2d)?; // [rows, 2*ceil(K/2)]
        let cols = ctx.shape_of(un)[1];
        if cols != k as i32 {
            ctx.slice(un, &[0, 0], &[rows, k as i32])?
        } else {
            un
        }
    } else {
        w2d // 8-bit: one byte per value, already [rows, K]
    };
    let qf = ctx.astype(q, comp_dt)?;
    let zpv = f32(ctx, (1i64 << (bits - 1)) as f32);
    let zp = ctx.astype(zpv, comp_dt)?;
    let centered = sub(ctx, qf, zp)?;
    let scales = ctx.resolve(&n.inputs[sidx])?;
    let sc2d = ctx.reshape(scales, &[rows, blocks as i32])?;
    let sc2d = ctx.astype(sc2d, comp_dt)?;
    let sc_full = broadcast_blocks(ctx, sc2d, rows, blocks as i32, block as i32)?;
    let deq = mul(ctx, centered, sc_full)?;
    ctx.reshape(deq, &[e as i32, nrows as i32, k as i32])
}

/// SwiGLU on interleaved gate/linear halves (matches ORT `ApplySwiGLUActivation`):
/// g = min(gate, limit); l = clamp(linear, -limit, limit); out = g*sigmoid(alpha*g) * (l + beta).
/// The clamp (limit=+inf), the alpha scale (alpha=1) and the beta shift (beta=0) are identities in
/// the standard SwiGLU form, so we skip those dispatches — fewer eager kernels, same result.
fn qmoe_swiglu(
    ctx: &mut TranslationContext,
    gate: mlx::mlx_array,
    linear: mlx::mlx_array,
    alpha: f32,
    beta: f32,
    limit: f32,
    comp_dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    let (g, l) = if limit.is_finite() {
        let lim_v = f32(ctx, limit);
        let lim = ctx.astype(lim_v, comp_dt)?;
        let neglim_v = f32(ctx, -limit);
        let neglim = ctx.astype(neglim_v, comp_dt)?;
        let g = ctx.binary(mlx::mlx_minimum, gate, lim)?;
        let l = ctx.emit(|res, s| unsafe { mlx::mlx_clip(res, linear, neglim, lim, s) })?;
        (g, l)
    } else {
        (gate, linear)
    };
    let ag = if alpha != 1.0 {
        let alpha_v = f32(ctx, alpha);
        let alpha_c = ctx.astype(alpha_v, comp_dt)?;
        mul(ctx, g, alpha_c)?
    } else {
        g
    };
    let sig = ctx.unary(mlx::mlx_sigmoid, ag)?;
    let swish = mul(ctx, g, sig)?;
    let lb = if beta != 0.0 {
        let beta_v = f32(ctx, beta);
        let beta_c = ctx.astype(beta_v, comp_dt)?;
        add(ctx, l, beta_c)?
    } else {
        l
    };
    mul(ctx, swish, lb)
}

/// Elementwise activation for the non-SwiGLU forms (matches ORT `ApplyActivation`).
fn qmoe_activation(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    act: &str,
    comp_dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    match act {
        "relu" => {
            let z_v = f32(ctx, 0.0);
            let z = ctx.astype(z_v, comp_dt)?;
            ctx.binary(mlx::mlx_maximum, x, z)
        }
        "silu" => {
            let s = ctx.unary(mlx::mlx_sigmoid, x)?;
            mul(ctx, x, s)
        }
        "gelu" => {
            // 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))
            let c0_v = f32(ctx, 0.044715);
            let c0 = ctx.astype(c0_v, comp_dt)?;
            let x2 = mul(ctx, x, x)?;
            let x3 = mul(ctx, x2, x)?;
            let cx3 = mul(ctx, x3, c0)?;
            let inner = add(ctx, x, cx3)?;
            let s_v = f32(ctx, 0.797_884_6);
            let s = ctx.astype(s_v, comp_dt)?;
            let scaled = mul(ctx, inner, s)?;
            let th = ctx.unary(mlx::mlx_tanh, scaled)?;
            let one_v = f32(ctx, 1.0);
            let one = ctx.astype(one_v, comp_dt)?;
            let onep = add(ctx, th, one)?;
            let half_v = f32(ctx, 0.5);
            let half = ctx.astype(half_v, comp_dt)?;
            let hx = mul(ctx, x, half)?;
            mul(ctx, hx, onep)
        }
        "identity" => Ok(x),
        other => Err(format!("QMoE: unsupported activation {other}")),
    }
}

fn fp16_limit_bits(limit: f32) -> Option<u16> {
    if limit.is_nan() || limit < 0.0 {
        return None;
    }
    if limit == 0.0 {
        return Some(0);
    }
    if limit >= 65504.0 {
        return Some(0x7BFF);
    }
    let f = half::f16::from_f32(limit);
    let bits = f.to_bits() & 0x7FFF;
    if f.to_f32() > limit {
        bits.checked_sub(1)
    } else {
        Some(bits)
    }
}

fn fp16_bytes_max_abs_bits(bytes: &[u8]) -> u16 {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .fold(0u16, |acc, &b| acc.max(u16::from_ne_bytes(b) & 0x7FFFu16))
}

/// Maximum FP16 scale magnitude (`1.0f16`) eligible for NAX FP16 weight prescaling.
const NAX_PRESCALE_MAX_ABS_BITS: u16 = 0x3C00;

/// Returns `true` when NAX FP16 weight prescaling is enabled (default-on).
/// Controlled per-session via `ep.mlx.nax_prescale` (`0` or `1`, taking precedence over the
/// environment) with `ONNXRUNTIME_EP_MLX_NAX_PRESCALE=0` (or `false`/`off`/`no`) as process-wide
/// opt-out back to exact per-group FP32 post-scaling (`PRESCALE=false`).
///
/// The `PRESCALE=true` Metal kernels also guard epilogue outputs with `|v| >= 64000` (or non-finite)
/// by recomputing the flagged lane via exact per-group FP32 post-scaling, eliminating FP16
/// boundary overflow/underflow divergence with zero hot-loop overhead.
pub(crate) fn nax_prescale_enabled(session_override: Option<bool>) -> bool {
    crate::config::session_or_env_default_on(session_override, "ONNXRUNTIME_EP_MLX_NAX_PRESCALE")
}

#[cfg(test)]
pub(crate) static NAX_PRESCALE_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Shared scale-bound predicate (`isfinite(s) && |s| <= 1.0f16`) and `Plan::nax_prescale_facts`
/// memoizer used by both `nax_fp16_scales_prescale_safe` and `qmoe_gather_scales_safe`.
fn maybe_record_nax_prescale_fact(
    ctx: &mut TranslationContext,
    scale_ref: &crate::engine::TensorRef,
    count: usize,
    max_abs_bits: u16,
) -> bool {
    let within_bound = count != 0 && max_abs_bits <= NAX_PRESCALE_MAX_ABS_BITS;
    if count != 0
        && scale_ref.is_constant_initializer()
        && scale_ref.binary_scale_binding_key().is_some()
    {
        ctx.remember_nax_prescale_fact(scale_ref, within_bound);
    }
    within_bound
}

fn fp16_host_bytes_max_abs_bits(owned: &crate::host_bytes::HostBytes) -> Option<u16> {
    owned.fold_chunks(0u16, |acc, chunk| acc.max(fp16_bytes_max_abs_bits(chunk)))
}

/// Returns `true` iff NAX prescaling is enabled (default-on unless disabled by session option
/// `ep.mlx.nax_prescale=0` or `ONNXRUNTIME_EP_MLX_NAX_PRESCALE=0`) and `scale_ref` is an
/// immutable constant FP16 scale tensor whose every element satisfies `isfinite(s) && |s| <= 1.0`,
/// allowing NAX kernels to dequantize weights into FP16 `half((q - 8) * s)` before
/// `multiply_accumulate` and accumulate directly across K-groups in FP32. Dynamic, unowned,
/// non-finite, or `|s| > 1.0` scale tensors always return `false` and run exact per-group FP32
/// post-group scaling (`PRESCALE=false`). The pure scale-bound fact is memoized on
/// `Plan::nax_prescale_facts` with zero GPU sync.
pub(crate) fn nax_fp16_scales_prescale_safe(
    ctx: &mut TranslationContext,
    scale_ref: &crate::engine::TensorRef,
) -> Result<bool, MlxError> {
    if !nax_prescale_enabled(ctx.nax_prescale_override()) || !scale_ref.is_constant_initializer() {
        return Ok(false);
    }
    if let Some(fact) = ctx.nax_prescale_fact(scale_ref) {
        return Ok(fact);
    }
    // Reject unowned Src::Initializer raw pointers (potential mutable aliases) and any binding
    // that cannot be keyed immutably for the lifetime of the Plan.
    if scale_ref.binary_scale_binding_key().is_none() {
        return Ok(false);
    }
    let is_safe = if scale_ref.source == Src::Initializer {
        scale_ref.init.as_ref().is_some_and(|init| {
            init.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                && init.count != 0
                && init.owned.as_ref().is_some_and(|owned| {
                    init.count.checked_mul(2) == Some(owned.len())
                        && fp16_host_bytes_max_abs_bits(owned).is_some_and(|m| {
                            maybe_record_nax_prescale_fact(ctx, scale_ref, init.count, m)
                        })
                })
        })
    } else {
        let host = ctx.raw_host(scale_ref)?;
        if host.data.is_null()
            || host.count == 0
            || host.dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
        {
            false
        } else {
            let bytes = host
                .count
                .checked_mul(2)
                .ok_or("NAX prescale: scale byte count overflows")?;
            ctx.validate_host_input_extent(scale_ref, bytes, "NAX FP16 prescale check")?;
            let slice = unsafe { std::slice::from_raw_parts(host.data.cast::<u8>(), bytes) };
            let m = fp16_bytes_max_abs_bits(slice);
            maybe_record_nax_prescale_fact(ctx, scale_ref, host.count, m)
        }
    };
    if !is_safe {
        ctx.remember_nax_prescale_fact(scale_ref, false);
    }
    Ok(is_safe)
}

fn nax_prescale_certificate_key(
    w_key: &str,
    s_key: &str,
    w_shape: &[i32],
    s_shape: &[i32],
    k_split: u32,
) -> String {
    format!(
        "nax_cw_q4_u32_g32_ks{k_split}:{w_shape:?}:{s_shape:?}:{}:{w_key}{}:{s_key}",
        w_key.len(),
        s_key.len(),
    )
}

/// Computes and caches (in `Class::Weights`) the per-row Higham weight-rounding and FP32
/// accumulation error certificate `c_w` needed for mathematically sound error-bounded NAX FP16
/// weight prescaling.
///
/// Enforces dual `(w, s)` immutability: returns `Ok(None)` (leaving the kernel on exact per-group
/// FP32 post-scaling) unless BOTH the weight tensor `w_ref` and the FP16 scale tensor `s_ref` are
/// immutable owned constant initializers AND `nax_fp16_scales_prescale_safe(ctx, s_ref)` holds.
pub(crate) fn nax_prescale_weight_err(
    ctx: &mut TranslationContext,
    w_ref: &crate::engine::TensorRef,
    s_ref: &crate::engine::TensorRef,
    w_arr: mlx::mlx_array,
    s_arr: mlx::mlx_array,
    k_split: u32,
) -> Result<Option<mlx::mlx_array>, MlxError> {
    if !w_ref.is_constant_initializer() || w_ref.binary_scale_binding_key().is_none() {
        return Ok(None);
    }
    if !nax_fp16_scales_prescale_safe(ctx, s_ref)? {
        return Ok(None);
    }
    let w_key = w_ref.cache_key();
    let s_key = s_ref.cache_key();
    let key = nax_prescale_certificate_key(
        &w_key,
        &s_key,
        &ctx.shape_of(w_arr),
        &ctx.shape_of(s_arr),
        k_split,
    );
    let cw = ctx.build_cached(key, crate::resources::Class::Weights, |ctx| {
        crate::ops::packed_matmul::nax_compute_weight_err(ctx, w_arr, s_arr, k_split)
    })?;
    Ok(Some(cw))
}

pub(crate) fn qmoe_gather_scales_safe(
    ctx: &mut TranslationContext,
    scale_ref: &crate::engine::TensorRef,
    bits: i64,
    block: i64,
    k_dim: i32,
    max_abs: f32,
    tag: &str,
) -> Result<bool, MlxError> {
    let constant = scale_ref.constant || scale_ref.source == Src::Initializer;
    if !constant {
        return Ok(false);
    }
    let key = format!(
        "{}#qmoe_{tag}_offset_safe_b{bits}_g{block}_k{k_dim}_m{:08x}",
        scale_ref.cache_key(),
        max_abs.to_bits()
    );
    if let Some(cached) = ctx.cache_get(&key) {
        let mut flag = false;
        if unsafe { mlx::mlx_array_item_bool(&mut flag, cached) } == 0 {
            return Ok(flag);
        }
    }
    let host = ctx.raw_host(scale_ref)?;
    let midpoint = (1u32 << (bits - 1)) as f32;
    let limit = max_abs / midpoint;
    let is_safe = if host.data.is_null() {
        false
    } else {
        match host.dtype {
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
                // Single vectorized pass over FP16 scale bits; also seeds Plan::nax_prescale_facts
                // for immutable constant scales so NAX prescale avoids a redundant 2+ GiB scan.
                let bytes = host
                    .count
                    .checked_mul(2)
                    .ok_or("QMoE: FP16 scale byte count overflows")?;
                let max_bits = if scale_ref.source == Src::Initializer {
                    if let Some(owned) = scale_ref
                        .init
                        .as_ref()
                        .and_then(|init| init.owned.as_ref())
                        .filter(|owned| owned.len() == bytes)
                    {
                        if let Some(m) = fp16_host_bytes_max_abs_bits(owned) {
                            maybe_record_nax_prescale_fact(ctx, scale_ref, host.count, m);
                            m
                        } else {
                            u16::MAX
                        }
                    } else {
                        let slice =
                            unsafe { std::slice::from_raw_parts(host.data.cast::<u8>(), bytes) };
                        fp16_bytes_max_abs_bits(slice)
                    }
                } else {
                    ctx.validate_host_input_extent(scale_ref, bytes, "QMoE FP16 scale check")?;
                    let slice =
                        unsafe { std::slice::from_raw_parts(host.data.cast::<u8>(), bytes) };
                    let m = fp16_bytes_max_abs_bits(slice);
                    maybe_record_nax_prescale_fact(ctx, scale_ref, host.count, m);
                    m
                };
                if host.count == 0 {
                    true
                } else {
                    fp16_limit_bits(limit).is_some_and(|lb| max_bits <= lb)
                }
            }
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
                let mut values = unsafe { matmulnbits_host_values::<u16>(host.data, host.count) };
                values.all(|v| {
                    let s = half::bf16::from_bits(v).to_f32();
                    s.is_finite() && s.abs() <= limit
                })
            }
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
                let mut values = unsafe { matmulnbits_host_values::<f32>(host.data, host.count) };
                values.all(|s| s.is_finite() && s.abs() <= limit)
            }
            _ => false,
        }
    };
    let flag_arr = ctx.scalar_bool(is_safe);
    let _ = ctx.cache_contiguous(key, flag_arr);
    Ok(is_safe)
}

#[allow(clippy::too_many_arguments)]
fn qmoe_gather_dequant_projection(
    ctx: &mut TranslationContext,
    raw: mlx::mlx_array,
    scales_raw: mlx::mlx_array,
    x: mlx::mlx_array,
    indices: mlx::mlx_array,
    block: i64,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    let ws = ctx.shape_of(raw); // [E, out_dim, packed_k]
    let e = ws[0];
    let out_dim = ws[1];
    let packed_k = ws[2];
    let is = ctx.shape_of(indices); // [T, K] or [R]
    let batch_elems: i32 = is.iter().product();
    let k_dim = packed_k * (8 / bits as i32);
    let blocks = k_dim / block as i32;
    let x_f = ctx.astype(x, mlx::mlx_dtype__MLX_FLOAT32)?;

    if i64::from(batch_elems) > i64::from(e) {
        // When T * K > E (e.g. prefill), dequantize the expert bank once ([E, out_dim, k_dim])
        // and use mlx_gather_mm rather than duplicating experts per token/slot.
        let rows = e * out_dim;
        let w2d = ctx.reshape(raw, &[rows, packed_k])?;
        let q = if bits == 4 {
            unpack_nibbles(ctx, w2d)?
        } else {
            w2d
        };
        let qf = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT32)?;
        let zp = f32(ctx, (1u32 << (bits - 1)) as f32);
        let centered = sub(ctx, qf, zp)?;
        let sc2d = ctx.reshape(scales_raw, &[rows, blocks])?;
        let sc2d = ctx.astype(sc2d, mlx::mlx_dtype__MLX_FLOAT32)?;
        let sc_full = broadcast_blocks(ctx, sc2d, rows, blocks, block as i32)?;
        let deq = mul(ctx, centered, sc_full)?;
        let w_f = ctx.reshape(deq, &[e, out_dim, k_dim])?;
        let w_t = ctx.transpose(w_f, &[0, 2, 1])?;
        let none = mlx::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        return ctx.emit(|res, stream| unsafe {
            mlx::mlx_gather_mm(res, x_f, w_t, none, indices, false, stream)
        });
    }

    let rows = batch_elems * out_dim;
    let w_sel =
        ctx.emit(|res, stream| unsafe { mlx::mlx_take_axis(res, raw, indices, 0, stream) })?;
    let w2d = ctx.reshape(w_sel, &[rows, packed_k])?;
    let q = if bits == 4 {
        unpack_nibbles(ctx, w2d)?
    } else {
        w2d
    };
    let qf = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT32)?;
    let zp = f32(ctx, (1u32 << (bits - 1)) as f32);
    let centered = sub(ctx, qf, zp)?;

    let s_sel =
        ctx.emit(|res, stream| unsafe { mlx::mlx_take_axis(res, scales_raw, indices, 0, stream) })?;
    let sc2d = ctx.reshape(s_sel, &[rows, blocks])?;
    let sc2d = ctx.astype(sc2d, mlx::mlx_dtype__MLX_FLOAT32)?;
    let sc_full = broadcast_blocks(ctx, sc2d, rows, blocks, block as i32)?;
    let deq = mul(ctx, centered, sc_full)?;
    let mut w_shape = is;
    w_shape.push(out_dim);
    w_shape.push(k_dim);
    let w_f = ctx.reshape(deq, &w_shape)?;
    let ndim = w_shape.len() as i32;
    let mut perm: Vec<i32> = (0..ndim).collect();
    perm.swap((ndim - 2) as usize, (ndim - 1) as usize);
    let w_t = ctx.transpose(w_f, &perm)?;
    ctx.matmul(x_f, w_t)
}

/// Patch rows flagged in `bad_row` directly from packed centered weights in FP32 without
/// materializing a dense `[E, out_dim, k_dim]` expert bank or performing a host sync barrier.
/// Unflagged rows are a coalesced 1-thread-per-element copy of `qmm_out`.
#[allow(clippy::too_many_arguments)]
fn qmoe_centered_row_patch_metal(
    ctx: &mut TranslationContext,
    qmm_out: mlx::mlx_array,
    x: mlx::mlx_array,
    raw: mlx::mlx_array,
    scales: mlx::mlx_array,
    indices: mlx::mlx_array,
    bad_row_mask: mlx::mlx_array,
    qmm_dtype: mlx::mlx_dtype,
    block: i64,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    let qs = ctx.shape_of(qmm_out); // [T, K, 1, OUT_DIM] or sorted [N, 1, OUT_DIM]
    let xs = ctx.shape_of(x); // [T, X_K, 1, K_DIM] or sorted [N, 1, K_DIM]
    let ws = ctx.shape_of(raw); // [E, OUT_DIM, PACKED_K]
    let (t, k_top, out_dim, x_k, k_dim) = if qs.len() == 3 {
        (qs[0], 1, qs[2], 1, xs[2])
    } else {
        (qs[0], qs[1], qs[3], xs[1], xs[3])
    };
    let packed_k = ws[2];
    let blocks = k_dim / block as i32;
    let rows = t * k_top;
    if rows == 0 || out_dim == 0 {
        return Ok(qmm_out);
    }
    let qmm_out_c = ctx.contiguous(qmm_out)?;
    let x_c = ctx.contiguous(x)?;
    let raw_c = ctx.contiguous(raw)?;
    let scales_c = ctx.contiguous(scales)?;
    let indices_c = ctx.contiguous(indices)?;
    let bad_u8 = ctx.astype(bad_row_mask, mlx::mlx_dtype__MLX_UINT8)?;
    let bad_flat = ctx.reshape(bad_u8, &[t * x_k])?;
    let bad_c = ctx.contiguous(bad_flat)?;

    const SOURCE: &str = r#"
        uint col = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        if (col >= uint(OUT_DIM)) {
            return;
        }
        uint x_row = (X_K == 1) ? (row / uint(K_TOP)) : row;
        uint64_t out_idx = uint64_t(row) * uint64_t(OUT_DIM) + uint64_t(col);
        if (bad_row[x_row] == 0) {
            y[out_idx] = qmm_out[out_idx];
            return;
        }
        int expert = indices[row];
        uint64_t w_base = (uint64_t(expert) * uint64_t(OUT_DIM) + uint64_t(col)) * uint64_t(PACKED_K);
        uint64_t s_base = (uint64_t(expert) * uint64_t(OUT_DIM) + uint64_t(col)) * uint64_t(BLOCKS);
        uint64_t x_base = uint64_t(x_row) * uint64_t(K_DIM);
        float acc = 0.0f;
        if (BITS == 4) {
            const float zp = 8.0f;
            const uint half_block = uint(BLOCK_SIZE) >> 1;
            for (uint b = 0; b < uint(BLOCKS); ++b) {
                float sc = float(scales[s_base + b]);
                uint p0 = b * half_block;
                for (uint p = 0; p < half_block; ++p) {
                    uchar packed = raw[w_base + p0 + p];
                    float w0 = (float(packed & 0x0Fu) - zp) * sc;
                    float w1 = (float(packed >> 4) - zp) * sc;
                    uint j = (p0 + p) << 1;
                    acc += float(x[x_base + j]) * w0;
                    acc += float(x[x_base + j + 1u]) * w1;
                }
            }
        } else {
            const float zp = 128.0f;
            for (uint b = 0; b < uint(BLOCKS); ++b) {
                float sc = float(scales[s_base + b]);
                uint j0 = b * uint(BLOCK_SIZE);
                for (uint j = 0; j < uint(BLOCK_SIZE); ++j) {
                    float w = (float(raw[w_base + j0 + j]) - zp) * sc;
                    acc += float(x[x_base + j0 + j]) * w;
                }
            }
        }
        y[out_idx] = WT(acc);
    "#;

    let tg_x = out_dim.clamp(1, 256);
    let grid_x = ((out_dim + tg_x - 1) / tg_x) * tg_x;
    let kernel = crate::mlx::metal::Kernel {
        name: c"qmoe_centered_row_patch",
        source: SOURCE,
        header: "",
        templates: &[
            ("K_TOP", k_top),
            ("X_K", x_k),
            ("OUT_DIM", out_dim),
            ("K_DIM", k_dim),
            ("PACKED_K", packed_k),
            ("BLOCK_SIZE", block as i32),
            ("BLOCKS", blocks),
            ("BITS", bits as i32),
        ],
        shape: &qs,
        dtype: qmm_dtype,
        grid: [grid_x, rows, 1],
        group: [tg_x, 1, 1],
    };
    kernel.run(
        ctx,
        &[
            ("qmm_out", qmm_out_c),
            ("x", x_c),
            ("raw", raw_c),
            ("scales", scales_c),
            ("indices", indices_c),
            ("bad_row", bad_c),
        ],
    )
}

/// Direct centered FP32 projection from packed weights on GPU when scales are not safe for
/// affine `mlx_gather_qmm`, avoiding dense `[E, out_dim, k_dim]` expert-bank allocation.
fn qmoe_centered_dequant_metal(
    ctx: &mut TranslationContext,
    raw: mlx::mlx_array,
    scales_raw: mlx::mlx_array,
    x: mlx::mlx_array,
    indices: mlx::mlx_array,
    block: i64,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    let xs = ctx.shape_of(x); // [T, X_K, 1, K_DIM] or sorted [N, 1, K_DIM]
    let ws = ctx.shape_of(raw); // [E, OUT_DIM, PACKED_K]
    let is = ctx.shape_of(indices); // [T, K] or sorted [N]
    let out_dim = ws[1];
    let packed_k = ws[2];
    let (t, x_k, k_dim, k_top, out_shape) = if xs.len() == 3 {
        (xs[0], 1, xs[2], 1, vec![xs[0], 1, out_dim])
    } else {
        (xs[0], xs[1], xs[3], is[1], vec![xs[0], is[1], 1, out_dim])
    };
    let blocks = k_dim / block as i32;
    let rows = t * k_top;
    if rows == 0 || out_dim == 0 {
        return ctx.zeros(&out_shape, mlx::mlx_dtype__MLX_FLOAT32);
    }
    let x_f = ctx.astype(x, mlx::mlx_dtype__MLX_FLOAT32)?;
    let x_c = ctx.contiguous(x_f)?;
    let raw_c = ctx.contiguous(raw)?;
    let scales_f = ctx.astype(scales_raw, mlx::mlx_dtype__MLX_FLOAT32)?;
    let scales_c = ctx.contiguous(scales_f)?;
    let indices_c = ctx.contiguous(indices)?;

    const SOURCE: &str = r#"
        uint col = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        if (col >= uint(OUT_DIM)) {
            return;
        }
        uint x_row = (X_K == 1) ? (row / uint(K_TOP)) : row;
        int expert = indices[row];
        uint64_t w_base = (uint64_t(expert) * uint64_t(OUT_DIM) + uint64_t(col)) * uint64_t(PACKED_K);
        uint64_t s_base = (uint64_t(expert) * uint64_t(OUT_DIM) + uint64_t(col)) * uint64_t(BLOCKS);
        uint64_t x_base = uint64_t(x_row) * uint64_t(K_DIM);
        float acc = 0.0f;
        if (BITS == 4) {
            const float zp = 8.0f;
            const uint half_block = uint(BLOCK_SIZE) >> 1;
            for (uint b = 0; b < uint(BLOCKS); ++b) {
                float sc = scales[s_base + b];
                uint p0 = b * half_block;
                for (uint p = 0; p < half_block; ++p) {
                    uchar packed = raw[w_base + p0 + p];
                    float w0 = (float(packed & 0x0Fu) - zp) * sc;
                    float w1 = (float(packed >> 4) - zp) * sc;
                    uint j = (p0 + p) << 1;
                    acc += x[x_base + j] * w0;
                    acc += x[x_base + j + 1u] * w1;
                }
            }
        } else {
            const float zp = 128.0f;
            for (uint b = 0; b < uint(BLOCKS); ++b) {
                float sc = scales[s_base + b];
                uint j0 = b * uint(BLOCK_SIZE);
                for (uint j = 0; j < uint(BLOCK_SIZE); ++j) {
                    float w = (float(raw[w_base + j0 + j]) - zp) * sc;
                    acc += x[x_base + j0 + j] * w;
                }
            }
        }
        y[uint64_t(row) * uint64_t(OUT_DIM) + uint64_t(col)] = WT(acc);
    "#;

    let tg_x = out_dim.clamp(1, 256);
    let grid_x = ((out_dim + tg_x - 1) / tg_x) * tg_x;
    let kernel = crate::mlx::metal::Kernel {
        name: c"qmoe_centered_dequant_f32",
        source: SOURCE,
        header: "",
        templates: &[
            ("K_TOP", k_top),
            ("X_K", x_k),
            ("OUT_DIM", out_dim),
            ("K_DIM", k_dim),
            ("PACKED_K", packed_k),
            ("BLOCK_SIZE", block as i32),
            ("BLOCKS", blocks),
            ("BITS", bits as i32),
        ],
        shape: &out_shape,
        dtype: mlx::mlx_dtype__MLX_FLOAT32,
        grid: [grid_x, rows, 1],
        group: [tg_x, 1, 1],
    };
    kernel.run(
        ctx,
        &[
            ("x", x_c),
            ("raw", raw_c),
            ("scales", scales_c),
            ("indices", indices_c),
        ],
    )
}

fn qmoe_gather_projection(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    x: mlx::mlx_array,
    indices: mlx::mlx_array,
    slots: [usize; 3],
    quantization: (i64, i64, bool, bool),
) -> Result<mlx::mlx_array, MlxError> {
    let [weight, scale, bias] = slots;
    let (block, bits, sorted, scoped) = quantization;
    let mut resolve = |slot: usize| {
        if scoped {
            ctx.resolve_scoped_mapped_initializer(&n.inputs[slot])
        } else {
            ctx.resolve(&n.inputs[slot])
        }
    };
    let raw = resolve(weight)?;
    let scales_raw = resolve(scale)?;
    let dtype = ctx.dtype_of(x);
    let ws = ctx.shape_of(raw);
    let k_dim = ws.get(2).copied().unwrap_or(0) * (8 / bits as i32);
    let k_factor = (k_dim.max(1) as f32) * ((1u32 << bits) as f32);
    const ACT_SAFE_THRESHOLD: f32 = 1e6;
    // Affine `mlx_gather_qmm` forms `offsets = -midpoint * scales` and accumulates
    // `sum_block(x) * offsets` separately from `sum_block(x * q) * scales`. Two cases can
    // produce wrong results in that split formulation:
    //   1. Non-finite activations (`+/-Inf` or `NaN`): `(+Inf)*q*s + (+Inf)*(-zp*s) = Inf - Inf = NaN`
    //      even when `(q - zp)*s > 0` (applies to FP16, BF16, and FP32 alike).
    //   2. Large finite activations (`max_abs > ACT_SAFE_THRESHOLD`) overflowing intermediate sums
    //      or suffering catastrophic cancellation in BF16/FP32.
    // We detect both purely on device (zero host barriers) and patch only flagged rows
    // with a direct centered Metal kernel on GPU (zero dense bank allocation).
    let fp32_max = f32::MAX / (k_factor * ACT_SAFE_THRESHOLD);
    let (native_max, native_tag) = match dtype {
        mlx::mlx_dtype__MLX_FLOAT16 => (65504.0f32, "fp16"),
        mlx::mlx_dtype__MLX_BFLOAT16 => {
            (3.389_531_3e38_f32 / (k_factor * ACT_SAFE_THRESHOLD), "bf16")
        }
        _ => (fp32_max, "fp32"),
    };
    let native_safe = qmoe_gather_scales_safe(
        ctx,
        &n.inputs[scale],
        bits,
        block,
        k_dim,
        native_max,
        native_tag,
    )?;
    let fp32_safe = native_safe
        || qmoe_gather_scales_safe(ctx, &n.inputs[scale], bits, block, k_dim, fp32_max, "fp32")?;
    let on_gpu = crate::mlx::metal::is_gpu(ctx)?;
    let mut output = if fp32_safe {
        let raw_c = ctx.contiguous(raw)?;
        let codes = ctx.emit(|res, stream| unsafe {
            mlx::mlx_view(res, raw_c, mlx::mlx_dtype__MLX_UINT32, stream)
        })?;
        let narrow = !sorted
            && native_safe
            && dtype == mlx::mlx_dtype__MLX_FLOAT16
            && ctx.dtype_of(scales_raw) == dtype
            && (block, bits) == (32, 4)
            && std::env::var("ORT_MLX_QWEN4_NARROW_QMOE").as_deref() == Ok("1");
        let narrow_output = if narrow {
            qwen4_narrow_projection(ctx, x, codes, scales_raw, indices)?
        } else {
            None
        };
        if let Some(output) = narrow_output {
            output
        } else {
            let qmm_dtype = if native_safe {
                dtype
            } else {
                mlx::mlx_dtype__MLX_FLOAT32
            };
            let x_qmm = if qmm_dtype != dtype {
                ctx.astype(x, qmm_dtype)?
            } else {
                x
            };
            let finite_el = ctx.unary(mlx::mlx_isfinite, x_qmm)?;
            let all_finite = ctx.emit(|res, stream| unsafe {
                mlx::mlx_all_axis(res, finite_el, -1, true, stream)
            })?;
            let any_nonfin = ctx.unary(mlx::mlx_logical_not, all_finite)?;
            let bad_row_mask = if qmm_dtype == mlx::mlx_dtype__MLX_FLOAT16 {
                // Finite FP16 values are bounded by 65504 (< ACT_SAFE_THRESHOLD), so only rows with
                // non-finite entries need the centered row-patch kernel.
                any_nonfin
            } else {
                let x_abs = ctx.unary(mlx::mlx_abs, x_qmm)?;
                let max_abs = ctx.emit(|res, stream| unsafe {
                    mlx::mlx_max_axis(res, x_abs, -1, true, stream)
                })?;
                let max_abs_f = ctx.astype(max_abs, mlx::mlx_dtype__MLX_FLOAT32)?;
                let thresh_f = f32(ctx, ACT_SAFE_THRESHOLD);
                let large_max = ctx.binary(mlx::mlx_greater, max_abs_f, thresh_f)?;
                ctx.binary(mlx::mlx_logical_or, any_nonfin, large_max)?
            };
            let scale_ref = &n.inputs[scale];
            let const_scales = scale_ref.constant || scale_ref.source == Src::Initializer;
            let dt_tag = match qmm_dtype {
                mlx::mlx_dtype__MLX_FLOAT16 => "f16",
                mlx::mlx_dtype__MLX_BFLOAT16 => "bf16",
                _ => "f32",
            };
            let build_host_scaled = |ctx: &mut TranslationContext,
                                     multiplier: f32|
             -> Result<Option<Array>, MlxError> {
                let Ok(host) = ctx.raw_host(scale_ref) else {
                    return Ok(None);
                };
                if host.count == 0 || host.data.is_null() {
                    return Ok(None);
                }
                let shape: Vec<i32> = host.shape.iter().map(|&d| d as i32).collect();
                let values: Vec<f32> = match host.dtype {
                    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
                        unsafe { matmulnbits_host_values::<u16>(host.data, host.count) }
                            .map(|v| half::f16::from_bits(v).to_f32() * multiplier)
                            .collect()
                    }
                    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
                        unsafe { matmulnbits_host_values::<u16>(host.data, host.count) }
                            .map(|v| half::bf16::from_bits(v).to_f32() * multiplier)
                            .collect()
                    }
                    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
                        unsafe { matmulnbits_host_values::<f32>(host.data, host.count) }
                            .map(|v| v * multiplier)
                            .collect()
                    }
                    _ => return Ok(None),
                };
                let (bytes_u16, bytes_f32, onnx_dt) = match qmm_dtype {
                    mlx::mlx_dtype__MLX_FLOAT16 => (
                        values
                            .iter()
                            .map(|&v| half::f16::from_f32(v).to_bits())
                            .collect::<Vec<u16>>(),
                        Vec::new(),
                        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    ),
                    mlx::mlx_dtype__MLX_BFLOAT16 => (
                        values
                            .iter()
                            .map(|&v| half::bf16::from_f32(v).to_bits())
                            .collect::<Vec<u16>>(),
                        Vec::new(),
                        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16,
                    ),
                    _ => (
                        Vec::new(),
                        values,
                        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    ),
                };
                let bytes: &[u8] = if !bytes_u16.is_empty() {
                    unsafe {
                        std::slice::from_raw_parts(
                            bytes_u16.as_ptr().cast(),
                            std::mem::size_of_val(bytes_u16.as_slice()),
                        )
                    }
                } else {
                    unsafe {
                        std::slice::from_raw_parts(
                            bytes_f32.as_ptr().cast(),
                            std::mem::size_of_val(bytes_f32.as_slice()),
                        )
                    }
                };
                let arr = if scale_ref.source == Src::Initializer {
                    ctx.derived_initializer_array(scale_ref, bytes, &shape, onnx_dt)?
                } else {
                    Array::from_data(bytes.as_ptr().cast(), &shape, qmm_dtype)
                };
                Ok(Some(arr))
            };
            let scales = if ctx.dtype_of(scales_raw) == qmm_dtype {
                scales_raw
            } else if const_scales {
                let key = format!("{}#qmoe_scales_{dt_tag}", scale_ref.cache_key());
                if let Some(cached) = ctx.cache_get(&key) {
                    cached
                } else if let Some(arr) = build_host_scaled(ctx, 1.0)? {
                    ctx.build_cached(key, crate::resources::Class::Weights, |_| Ok(arr))?
                } else {
                    ctx.astype(scales_raw, qmm_dtype)?
                }
            } else {
                ctx.astype(scales_raw, qmm_dtype)?
            };
            let midpoint_val = -((1u32 << (bits - 1)) as f32);
            let offsets = if const_scales {
                let key = format!("{}#qmoe_offsets_b{bits}_{dt_tag}", scale_ref.cache_key());
                if let Some(cached) = ctx.cache_get(&key) {
                    cached
                } else if let Some(arr) = build_host_scaled(ctx, midpoint_val)? {
                    ctx.build_cached(key, crate::resources::Class::Weights, |_| Ok(arr))?
                } else {
                    let midpoint = f32(ctx, midpoint_val);
                    let midpoint = ctx.astype(midpoint, qmm_dtype)?;
                    mul(ctx, scales, midpoint)?
                }
            } else {
                let midpoint = f32(ctx, midpoint_val);
                let midpoint = ctx.astype(midpoint, qmm_dtype)?;
                mul(ctx, scales, midpoint)?
            };
            let group_size = mlx::mlx_optional_int_ {
                value: block as i32,
                has_value: true,
            };
            let bit_width = mlx::mlx_optional_int_ {
                value: bits as i32,
                has_value: true,
            };
            let none = mlx::mlx_array {
                ctx: std::ptr::null_mut(),
            };
            let zero_f = f32(ctx, 0.0);
            let zero_q = ctx.astype(zero_f, qmm_dtype)?;
            let x_for_qmm = ctx.where_(bad_row_mask, zero_q, x_qmm)?;
            let qmm_out = ctx.emit(|res, stream| unsafe {
                mlx::mlx_gather_qmm(
                    res,
                    x_for_qmm,
                    codes,
                    scales,
                    offsets,
                    none,
                    indices,
                    true,
                    group_size,
                    bit_width,
                    c"affine".as_ptr(),
                    none,
                    sorted,
                    stream,
                )
            })?;
            let out = if on_gpu {
                qmoe_centered_row_patch_metal(
                    ctx,
                    qmm_out,
                    x_qmm,
                    raw,
                    scales,
                    indices,
                    bad_row_mask,
                    qmm_dtype,
                    block,
                    bits,
                )?
            } else {
                let deq =
                    qmoe_gather_dequant_projection(ctx, raw, scales_raw, x, indices, block, bits)?;
                let deq = if qmm_dtype != mlx::mlx_dtype__MLX_FLOAT32 {
                    ctx.astype(deq, qmm_dtype)?
                } else {
                    deq
                };
                ctx.where_(bad_row_mask, deq, qmm_out)?
            };
            if qmm_dtype != dtype {
                ctx.astype(out, dtype)?
            } else {
                out
            }
        }
    } else {
        let out = if on_gpu {
            qmoe_centered_dequant_metal(ctx, raw, scales_raw, x, indices, block, bits)?
        } else {
            qmoe_gather_dequant_projection(ctx, raw, scales_raw, x, indices, block, bits)?
        };
        if dtype != mlx::mlx_dtype__MLX_FLOAT32 {
            ctx.astype(out, dtype)?
        } else {
            out
        }
    };
    if present(n, bias) {
        let b = ctx.resolve(&n.inputs[bias])?;
        let b = ctx.astype(b, dtype)?;
        let b =
            ctx.emit(|res, stream| unsafe { mlx::mlx_take_axis(res, b, indices, 0, stream) })?;
        let b = ctx.expand_dims(b, -2)?;
        output = add(ctx, output, b)?;
    }
    Ok(output)
}

fn qwen4_narrow_projection(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    codes: mlx::mlx_array,
    scales: mlx::mlx_array,
    ids: mlx::mlx_array,
) -> Result<Option<mlx::mlx_array>, MlxError> {
    use crate::mlx::metal::Kernel;

    let inputs = ctx.shape_of(x);
    let routes = ctx.shape_of(ids);
    let weights = ctx.shape_of(codes);
    let scale_shape = ctx.shape_of(scales);
    let ([t, fanout, 1, k], [route_rows, 8], [256, outputs, packed]) =
        (inputs.as_slice(), routes.as_slice(), weights.as_slice())
    else {
        return Ok(None);
    };
    if !(1..=64).contains(t)
        || t != route_rows
        || *packed != *k / 8
        || scale_shape != [256, *outputs, *k / 32]
        || !matches!((*fanout, *k, *outputs), (1, 2048, 1024) | (8, 512, 2048))
        || !crate::mlx::metal::is_gpu(ctx)?
    {
        return Ok(None);
    }
    log::trace!("QMoE narrow implicit bias: {t} rows, {k} -> {outputs}");
    Kernel {
        name: c"ort_qwen4_qmoe_narrow",
        source: include_str!("qwen4_qmoe_narrow.metal"),
        header: "",
        templates: &[("K", *k), ("N", *outputs), ("REPEAT", 8 / *fanout)],
        shape: &[*t, 8, 1, *outputs],
        dtype: mlx::mlx_dtype__MLX_FLOAT16,
        grid: [32, *outputs / 4, *t * 8],
        group: [32, 2, 1],
    }
    .run(
        ctx,
        &[("x", x), ("codes", codes), ("scales", scales), ("ids", ids)],
    )
    .map(Some)
}

fn qwen4_top8_router(
    ctx: &mut TranslationContext,
    router: mlx::mlx_array,
    rows: i32,
) -> Result<(mlx::mlx_array, mlx::mlx_array), MlxError> {
    let plan = crate::mlx::metal::Kernel {
        name: c"ort_qwen4_top8_router",
        source: include_str!("qwen4_top8_router.metal"),
        header: "",
        templates: &[],
        shape: &[rows, 264],
        dtype: mlx::mlx_dtype__MLX_INT32,
        grid: [32, rows, 1],
        group: [32, 1, 1],
    }
    .run(ctx, &[("logits", router)])?;
    let ids = ctx.slice(plan, &[0, 0], &[rows, 8])?;
    let mask = ctx.slice(plan, &[0, 8], &[rows, 264])?;
    let mask = ctx.astype(mask, mlx::mlx_dtype__MLX_BOOL)?;
    Ok((mask, ids))
}

pub(crate) fn align_nax_qmoe_u32_weight(
    ctx: &mut TranslationContext,
    tref: &crate::engine::TensorRef,
    raw: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let is_const = tref.constant || tref.source == Src::Initializer;
    let key = if is_const {
        let k = format!("{}#nax_qmoe_u32_aligned16", tref.cache_key());
        if let Some(cached) = ctx.cache_get(&k) {
            return Ok(cached);
        }
        Some(k)
    } else {
        None
    };
    // Check alignment on the already-materialized raw buffer BEFORE contiguous/view,
    // because lazy views report `is_available() == false`.
    let raw_aligned = crate::ops::packed_matmul::array_is_aligned(raw, 16);
    let raw_c = ctx.contiguous(raw)?;
    let viewed = ctx.emit(|res, stream| unsafe {
        mlx::mlx_view(res, raw_c, mlx::mlx_dtype__MLX_UINT32, stream)
    })?;
    if raw_aligned {
        return Ok(viewed);
    }
    if let Some(key) = key {
        // Allocate a genuinely fresh MLX buffer (offset 0, 256-byte aligned) once
        // in plan.cache instead of copying the full weight bank on every eval_gpu.
        return ctx.build_cached(key, crate::resources::Class::Weights, |ctx| {
            crate::ops::packed_matmul::copy_to_aligned(ctx, viewed, 16)
        });
    }
    Ok(viewed)
}

pub(crate) fn qmoe_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let k_top = *n.ints.get("k").unwrap_or(&1) as i32;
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
    let act = n
        .strings
        .get("activation_type")
        .cloned()
        .unwrap_or_else(|| "relu".to_string());
    let alpha = *n.floats.get("activation_alpha").unwrap_or(&1.0);
    let beta = *n.floats.get("activation_beta").unwrap_or(&0.0);
    let limit = n
        .floats
        .get("swiglu_limit")
        .copied()
        .unwrap_or(f32::INFINITY);
    let x = ctx.resolve(&n.inputs[QMOE_IN_INPUT])?;
    let out_dt = ctx.dtype_of(x);
    let comp_dt = compute_float_dtype(out_dt);
    let xs = ctx.shape_of(x);
    if xs.is_empty() {
        return Err("QMoE: input must have rank >= 1".to_string());
    }
    let hidden = *xs.last().unwrap() as i64;
    let mut t: i64 = 1;
    for &d in &xs[..xs.len() - 1] {
        t *= d as i64;
    }

    // Expert dimensions from the (static) fc1 weight shape [E, F*I, H/pack].
    let scoped_requested = std::env::var("ORT_MLX_QWEN4_SCOPED_QMOE").as_deref() == Ok("1");
    let banks = [
        (QMOE_IN_FC1_W, [256, 1024, 1024]),
        (QMOE_IN_FC1_S, [256, 1024, 64]),
        (QMOE_IN_FC2_W, [256, 2048, 256]),
        (QMOE_IN_FC2_S, [256, 2048, 16]),
    ];
    let scoped = scoped_requested
        && !ctx.is_capturing()
        && comp_dt == mlx::mlx_dtype__MLX_FLOAT16
        && hidden == 2048
        && k_top == 8
        && fusion == 1
        && block_size == 32
        && (bits1, bits2) == (4, 4)
        && banks.iter().all(|(slot, shape)| {
            let input = &n.inputs[*slot];
            input.source == Src::Initializer
                && input.init.as_ref().is_some_and(|init| {
                    init.shape == *shape
                        && init
                            .owned
                            .as_ref()
                            .is_some_and(|storage| storage.window().is_some())
                })
        });
    if scoped_requested && !scoped && log::log_enabled!(log::Level::Trace) {
        let bindings = banks.map(|(slot, _)| {
            let input = &n.inputs[slot];
            (
                &input.source,
                input.init.as_ref().map(|init| {
                    (
                        &init.shape,
                        init.owned
                            .as_ref()
                            .and_then(|bytes| bytes.window())
                            .is_some(),
                    )
                }),
            )
        });
        log::trace!(
            "QMoE skipped scoped expert bindings: capturing={}, hidden={hidden}, bindings={bindings:?}",
            ctx.is_capturing()
        );
    }
    let w1s = if scoped {
        log::trace!("QMoE scoped expert bindings: {t} rows");
        vec![256, 1024, 1024]
    } else {
        let w1_arr = ctx.resolve(&n.inputs[QMOE_IN_FC1_W])?;
        ctx.shape_of(w1_arr)
    };
    if w1s.len() != 3 {
        return Err("QMoE: fc1_experts_weights must be rank 3".to_string());
    }
    let e = w1s[0] as i64;
    let fi = w1s[1] as i64;
    let f = if fusion > 0 { 2 } else { 1 };
    if fi % f != 0 {
        return Err("QMoE: fc1 out features not divisible by fusion size".to_string());
    }
    let inter = fi / f;

    // ORT CPU orders (logit, expert-index) pairs descending, including ties.
    let router = ctx.resolve(&n.inputs[QMOE_IN_ROUTER])?;
    let router = ctx.reshape(router, &[t as i32, e as i32])?;

    // Single-primitive Metal 4.0 NAX fused grouped QMoE fast path intentionally specialized
    // to Qwen4-35B-A3B geometry (E=256, k=8, H=2048, I=512, SwiGLU alpha=1/beta=0/no-limit,
    // symmetric group-32 INT4): the Metal kernels hardcode the 256-expert threadgroup histogram,
    // unrolled K=2048/512 and N=1024/2048 tile loops, and 8-way router reduction. All other
    // geometries execute through the general `qmoe_gather_projection` path below.
    let use_nax_qmoe = std::env::var("ORT_MLX_QWEN4_NAX_QMOE").as_deref() != Ok("0")
        && !scoped
        && comp_dt == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(router) == mlx::mlx_dtype__MLX_FLOAT16
        && e == 256
        && hidden == 2048
        && inter == 512
        && k_top == 8
        && fusion == 1
        && block_size == 32
        && (bits1, bits2) == (4, 4)
        && act == "swiglu"
        && alpha == 1.0
        && beta == 0.0
        && !limit.is_finite()
        && !present(n, QMOE_IN_FC1_B)
        && !present(n, QMOE_IN_FC2_B)
        && t >= 1
        && crate::ops::packed_matmul::supports_nax_matmul(ctx)
        // Require finite constant FP16 scales (f32::INFINITY admits all finite FP16 up to 65504.0,
        // including |s| > 8188.0 since NAX QMoE never forms FP16 `-8 * s` bias) while routing
        // non-finite (+/-Inf, NaN) and dynamic scales to the fallback so NaN/Inf semantics match
        // whether NAX is enabled or disabled. Also seeds Plan::nax_prescale_facts in one pass.
        && qmoe_gather_scales_safe(
            ctx,
            &n.inputs[QMOE_IN_FC1_S],
            bits1,
            block_size,
            hidden as i32,
            f32::INFINITY,
            "fp16_finite",
        )?
        && qmoe_gather_scales_safe(
            ctx,
            &n.inputs[QMOE_IN_FC2_S],
            bits2,
            block_size,
            inter as i32,
            f32::INFINITY,
            "fp16_finite",
        )?;
    if use_nax_qmoe {
        let fc1_raw = ctx.resolve(&n.inputs[QMOE_IN_FC1_W])?;
        let fc1_s_raw = ctx.resolve(&n.inputs[QMOE_IN_FC1_S])?;
        let fc2_raw = ctx.resolve(&n.inputs[QMOE_IN_FC2_W])?;
        let fc2_s_raw = ctx.resolve(&n.inputs[QMOE_IN_FC2_S])?;
        if ctx.shape_of(fc1_raw) == [256, 1024, 1024]
            && ctx.shape_of(fc1_s_raw) == [256, 1024, 64]
            && ctx.shape_of(fc2_raw) == [256, 2048, 256]
            && ctx.shape_of(fc2_s_raw) == [256, 2048, 16]
            && ctx.dtype_of(fc1_s_raw) == comp_dt
            && ctx.dtype_of(fc2_s_raw) == comp_dt
        {
            // NAX QMoE does not form FP16 `-8 * scale` affine biases; scales outside `|s| <= 1.0`
            // or dynamic/unowned weight or scale tensors run exact per-group FP32 post-group
            // scaling (`prescale = false`).
            let xc = ctx.astype(x, comp_dt)?;
            let x2 = ctx.reshape(xc, &[t as i32, hidden as i32])?;
            let fc1_w = align_nax_qmoe_u32_weight(ctx, &n.inputs[QMOE_IN_FC1_W], fc1_raw)?;
            let fc2_w = align_nax_qmoe_u32_weight(ctx, &n.inputs[QMOE_IN_FC2_W], fc2_raw)?;
            let fc1_cw = nax_prescale_weight_err(
                ctx,
                &n.inputs[QMOE_IN_FC1_W],
                &n.inputs[QMOE_IN_FC1_S],
                fc1_w,
                fc1_s_raw,
                8,
            )?;
            let fc2_cw = nax_prescale_weight_err(
                ctx,
                &n.inputs[QMOE_IN_FC2_W],
                &n.inputs[QMOE_IN_FC2_S],
                fc2_w,
                fc2_s_raw,
                8,
            )?;
            ctx.mark_fast("mlx_nax_qwen4_qmoe");
            let out = crate::ops::packed_matmul::nax_qwen4_qmoe(
                ctx,
                x2,
                router,
                fc1_w,
                fc1_s_raw,
                fc2_w,
                fc2_s_raw,
                fc1_cw.is_some(),
                fc2_cw.is_some(),
                fc1_cw,
                fc2_cw,
            )?;
            let out = ctx.astype(out, out_dt)?;
            let out = ctx.reshape(out, &xs)?;
            ctx.bind(&n.outputs[0], out);
            return Ok(());
        }
    }

    let router_f = ctx.astype(router, mlx::mlx_dtype__MLX_FLOAT32)?;
    let neg_inf = f32(ctx, f32::NEG_INFINITY);
    let gather = cfg!(target_endian = "little") && matches!(block_size, 32 | 64 | 128);
    let fast_router = gather
        && ctx.dtype_of(router) == mlx::mlx_dtype__MLX_FLOAT16
        && e == 256
        && k_top == 8
        && (1..=8).contains(&t)
        && std::env::var("ORT_MLX_QWEN4_TOP8_ROUTER").as_deref() == Ok("1")
        && crate::mlx::metal::is_gpu(ctx)?;
    let (mask, selected) = if fast_router {
        log::trace!("QMoE fused top-8 router: {t} rows");
        let (mask, selected) = qwen4_top8_router(ctx, router, t as i32)?;
        (mask, Some(selected))
    } else {
        let indices = ctx.arange(0.0, e as f64, 1.0, mlx::mlx_dtype__MLX_INT32)?;
        let sentinel = ctx.scalar_i32(-1);
        let zeros = ctx.zeros_like(router_f)?;
        let mut mask = ctx.binary(mlx::mlx_less, zeros, zeros)?;
        let mut choices = Vec::new();
        for _ in 0..k_top {
            let remaining = ctx.where_(mask, neg_inf, router_f)?;
            let maximum =
                ctx.emit(|res, s| unsafe { mlx::mlx_max_axis(res, remaining, 1, true, s) })?;
            let equal = ctx.binary(mlx::mlx_equal, remaining, maximum)?;
            let not_selected = ctx.unary(mlx::mlx_logical_not, mask)?;
            let eligible = ctx.binary(mlx::mlx_logical_and, equal, not_selected)?;
            let candidates = ctx.where_(eligible, indices, sentinel)?;
            let chosen =
                ctx.emit(|res, s| unsafe { mlx::mlx_max_axis(res, candidates, 1, true, s) })?;
            if gather {
                choices.push(chosen);
            }
            let selected = ctx.binary(mlx::mlx_equal, indices, chosen)?;
            mask = ctx.binary(mlx::mlx_logical_or, mask, selected)?;
        }
        let selected = if let Some((&first, remaining)) = choices.split_first() {
            let mut selected = first;
            for &next in remaining {
                selected = ctx.concat2(selected, next, 1)?;
            }
            Some(selected)
        } else {
            None
        };
        (mask, selected)
    };
    let masked = ctx.where_(mask, router_f, neg_inf)?;
    let gate_f = ctx.softmax_axis(masked, 1)?; // [T, E] f32
    let gate = ctx.astype(gate_f, comp_dt)?;

    if let Some(selected) = selected {
        // When a router row contains NaN, top-k leaves `-1` sentinel entries. Clamp negative
        // indices to 0 before passing to `mlx_take_along_axis` / `argsort` / `mlx_gather_qmm`
        // (which casts indices to `uint32`), preventing OOB GPU reads; `gate` is already NaN.
        let zero_i32 = ctx.scalar_i32(0);
        let selected = ctx.binary(mlx::mlx_maximum, selected, zero_i32)?;
        let selected_gates = ctx.emit(|res, stream| unsafe {
            mlx::mlx_take_along_axis(res, gate, selected, 1, stream)
        })?;
        let xc = ctx.astype(x, comp_dt)?;
        let grouped_max = if std::env::var("ORT_MLX_QWEN4_WIDE_GROUPED").as_deref() == Ok("1") {
            1024
        } else {
            512
        };
        let grouped = comp_dt == mlx::mlx_dtype__MLX_FLOAT16
            && e == 256
            && k_top == 8
            && (128..=grouped_max).contains(&t)
            && block_size == 32
            && (bits1, bits2) == (4, 4)
            && std::env::var("ORT_MLX_QWEN4_GROUPED_QMOE").as_deref() == Ok("1");
        let routed = if grouped { t as i32 * k_top } else { 0 };
        let (projection_x, expert_ids, restore) = if grouped {
            log::trace!("QMoE grouped projection: {t} rows, {routed} routes");
            let flat = ctx.reshape(selected, &[routed])?;
            let order = ctx.emit(|r, s| unsafe { mlx::mlx_argsort_axis(r, flat, 0, s) })?;
            let sorted = ctx.emit(|r, s| unsafe { mlx::mlx_take_axis(r, flat, order, 0, s) })?;
            let restore = ctx.emit(|r, s| unsafe { mlx::mlx_argsort_axis(r, order, 0, s) })?;
            let fanout = ctx.scalar_i32(k_top);
            let rows = ctx.binary(mlx::mlx_floor_divide, order, fanout)?;
            let x = ctx.reshape(xc, &[t as i32, 1, hidden as i32])?;
            let x = ctx.emit(|r, s| unsafe { mlx::mlx_take_axis(r, x, rows, 0, s) })?;
            (x, sorted, Some(restore))
        } else {
            (
                ctx.reshape(xc, &[t as i32, 1, 1, hidden as i32])?,
                selected,
                None,
            )
        };
        let c1 = qmoe_gather_projection(
            ctx,
            n,
            projection_x,
            expert_ids,
            [QMOE_IN_FC1_W, QMOE_IN_FC1_S, QMOE_IN_FC1_B],
            (block_size, bits1, grouped, scoped),
        )?;
        let a2 = if act == "swiglu" {
            let shape = [t as i32, k_top, inter as i32];
            let c1r = ctx.reshape(c1, &[shape[0], shape[1], shape[2], 2])?;
            let g = ctx.slice(c1r, &[0, 0, 0, 0], &[shape[0], shape[1], shape[2], 1])?;
            let l = ctx.slice(c1r, &[0, 0, 0, 1], &[shape[0], shape[1], shape[2], 2])?;
            qmoe_swiglu(ctx, g, l, alpha, beta, limit, comp_dt)?
        } else {
            let a = qmoe_activation(ctx, c1, &act, comp_dt)?;
            ctx.reshape(a, &[t as i32, k_top, inter as i32, 1])?
        };
        let a2 = if grouped {
            ctx.reshape(a2, &[routed, 1, inter as i32])?
        } else {
            ctx.reshape(a2, &[t as i32, k_top, 1, inter as i32])?
        };
        let c2 = qmoe_gather_projection(
            ctx,
            n,
            a2,
            expert_ids,
            [QMOE_IN_FC2_W, QMOE_IN_FC2_S, QMOE_IN_FC2_B],
            (block_size, bits2, grouped, scoped),
        )?;
        let c2 = if let Some(restore) = restore {
            ctx.emit(|r, s| unsafe { mlx::mlx_take_axis(r, c2, restore, 0, s) })?
        } else {
            c2
        };
        let c2 = ctx.reshape(c2, &[t as i32, k_top, hidden as i32])?;
        let gates = ctx.expand_dims(selected_gates, 2)?;
        let weighted = mul(ctx, c2, gates)?;
        let out = ctx.emit(|res, s| unsafe { mlx::mlx_sum_axis(res, weighted, 1, false, s) })?;
        let out = ctx.astype(out, out_dt)?;
        let out = ctx.reshape(out, &xs)?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }

    // Dequantize experts to dense [E, F*I, H] and [E, H, I].
    let w1 = qmoe_dequant(
        ctx,
        n,
        QMOE_IN_FC1_W,
        QMOE_IN_FC1_S,
        e,
        fi,
        hidden,
        bits1,
        block_size,
        comp_dt,
    )?;
    let w2 = qmoe_dequant(
        ctx,
        n,
        QMOE_IN_FC2_W,
        QMOE_IN_FC2_S,
        e,
        hidden,
        inter,
        bits2,
        block_size,
        comp_dt,
    )?;

    // FC1: C1[e,t,:] = X[t,:] @ W1[e]^T  ->  [E, T, F*I].
    let xc = ctx.astype(x, comp_dt)?;
    let x2 = ctx.reshape(xc, &[t as i32, hidden as i32])?;
    let x_e = ctx.expand_dims(x2, 0)?; // [1, T, H]
    let bshape = [e as i32, t as i32, hidden as i32];
    let x_b = ctx.emit(|res, s| unsafe {
        mlx::mlx_broadcast_to(res, x_e, bshape.as_ptr(), bshape.len(), s)
    })?;
    let x_b = ctx.contiguous(x_b)?;
    let w1t = ctx.transpose(w1, &[0, 2, 1])?; // [E, H, F*I]
    let mut c1 = ctx.matmul(x_b, w1t)?; // [E, T, F*I]
    if present(n, QMOE_IN_FC1_B) {
        let b1 = ctx.resolve(&n.inputs[QMOE_IN_FC1_B])?;
        let b1 = ctx.astype(b1, comp_dt)?;
        let b1 = ctx.reshape(b1, &[e as i32, 1, fi as i32])?;
        c1 = add(ctx, c1, b1)?;
    }

    // Activation -> A2 [E, T, I].
    let a2 = if act == "swiglu" {
        let c1r = ctx.reshape(c1, &[e as i32, t as i32, inter as i32, 2])?;
        let gate_p = ctx.slice(c1r, &[0, 0, 0, 0], &[e as i32, t as i32, inter as i32, 1])?;
        let lin_p = ctx.slice(c1r, &[0, 0, 0, 1], &[e as i32, t as i32, inter as i32, 2])?;
        let gate_p = ctx.reshape(gate_p, &[e as i32, t as i32, inter as i32])?;
        let lin_p = ctx.reshape(lin_p, &[e as i32, t as i32, inter as i32])?;
        qmoe_swiglu(ctx, gate_p, lin_p, alpha, beta, limit, comp_dt)?
    } else {
        qmoe_activation(ctx, c1, &act, comp_dt)?
    };

    // FC2: C2[e,t,:] = A2[e,t,:] @ W2[e]^T  ->  [E, T, H].
    let w2t = ctx.transpose(w2, &[0, 2, 1])?; // [E, I, H]
    let mut c2 = ctx.matmul(a2, w2t)?; // [E, T, H]
    if present(n, QMOE_IN_FC2_B) {
        let b2 = ctx.resolve(&n.inputs[QMOE_IN_FC2_B])?;
        let b2 = ctx.astype(b2, comp_dt)?;
        let b2 = ctx.reshape(b2, &[e as i32, 1, hidden as i32])?;
        c2 = add(ctx, c2, b2)?;
    }

    // Weighted sum over experts: out[t,:] = sum_e gate[t,e] * C2[e,t,:].
    let gate_t = ctx.transpose(gate, &[1, 0])?; // [E, T]
    let gate_e = ctx.reshape(gate_t, &[e as i32, t as i32, 1])?;
    let mask_t = ctx.transpose(mask, &[1, 0])?;
    let mask_e = ctx.reshape(mask_t, &[e as i32, t as i32, 1])?;
    let zero = ctx.scalar_f32(0.0);
    let zero = ctx.astype(zero, comp_dt)?;
    let c2 = ctx.where_(mask_e, c2, zero)?;
    let weighted = mul(ctx, c2, gate_e)?; // [E, T, H]
    let out_e = ctx.emit(|res, s| unsafe { mlx::mlx_sum_axis(res, weighted, 0, false, s) })?; // [T, H]
    let out = ctx.astype(out_e, out_dt)?;
    let out = ctx.reshape(out, &xs)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

fn qmoe_claim(node: &NodeView) -> ClaimResult {
    let ninputs = node.num_inputs();
    require!(
        ninputs >= 7,
        "QMoE expects at least 7 inputs (input, router, fc1_w, fc1_s, fc1_b, fc2_w, fc2_s), got {}",
        ninputs
    );
    let out_dt = match node.output_info(0) {
        Some(o) if is_mlx_float(o.dtype) => o.dtype,
        Some(o) => deny!(
            "output must have an MLX float dtype, got {}",
            crate::registry::ort_dtype_name(o.dtype)
        ),
        None => deny!("output lacks tensor type/shape info"),
    };
    match node.input_info(QMOE_IN_INPUT) {
        Some(i) => require!(
            i.dtype == out_dt,
            "input dtype must match output dtype {}",
            crate::registry::ort_dtype_name(out_dt)
        ),
        None => deny!("input lacks tensor type/shape info"),
    }
    let qt = node.string_attr("quant_type", "int");
    require!(
        qt == "int",
        "only quant_type='int' is supported (got {:?})",
        qt
    );
    require!(
        node.int_attr("weights_prepacked", -1) != 1,
        "weights_prepacked=1 uses an EP-specific layout and is unsupported"
    );
    let bits = node.int_attr("expert_weight_bits", 4);
    require!(
        bits == 4 || bits == 8,
        "expert_weight_bits must be 4 or 8 (got {bits})"
    );
    let bits1 = node.int_attr("fc1_expert_weight_bits", bits);
    let bits2 = node.int_attr("fc2_expert_weight_bits", bits);
    require!(
        matches!(bits1, 4 | 8) && matches!(bits2, 4 | 8),
        "effective fc1/fc2 expert weight bits must be 4 or 8"
    );
    require!(
        node.input_present(QMOE_IN_FC1_W) && node.input_present(QMOE_IN_FC2_W),
        "requires fc1/fc2 expert weights"
    );
    require!(
        node.input_present(QMOE_IN_FC1_S) && node.input_present(QMOE_IN_FC2_S),
        "int quant requires fc1/fc2 scales"
    );
    require!(
        !node.input_present(QMOE_IN_FC3_W),
        "fc3 experts (non-fused gated MLP) not supported"
    );
    require!(
        !node.input_present(QMOE_IN_FC1_ZP) && !node.input_present(QMOE_IN_FC2_ZP),
        "asymmetric quantization (zero_points) not supported"
    );
    require!(
        !node.input_present(QMOE_IN_ROUTER_W),
        "router_weights (decoupled select/aggregate routing) not supported"
    );
    require!(
        node.int_attr("use_sparse_mixer", 0) != 1,
        "sparse mixer routing not supported"
    );
    let act = node.string_attr("activation_type", "relu");
    require!(
        matches!(
            act.as_str(),
            "swiglu" | "silu" | "gelu" | "relu" | "identity"
        ),
        "unsupported activation_type {:?}",
        act
    );
    let fusion = node.int_attr("swiglu_fusion", 0);
    require!(
        fusion == 0 || node.int_attr("fc3_expert_weight_bits", bits) == bits1,
        "fused fc3_expert_weight_bits must equal effective fc1_expert_weight_bits"
    );
    if act == "swiglu" {
        require!(
            fusion == 1,
            "SwiGLU requires swiglu_fusion=1 (interleaved), got {fusion}"
        );
    } else {
        require!(
            fusion == 0,
            "swiglu_fusion is only valid with activation_type=swiglu"
        );
    }
    let k_top = node.int_attr("k", 1);
    require!(k_top >= 1, "k must be >= 1 (got {k_top})");
    // fc1 weights must be a static rank-3 [E, F*I, H/pack] tensor, and k <= num_experts.
    match node.input_info(QMOE_IN_FC1_W) {
        Some(w) => {
            require!(
                w.shape.len() == 3 && w.shape.iter().all(|&d| d > 0),
                "fc1_experts_weights must be a static rank-3 tensor, got shape {:?}",
                w.shape
            );
            require!(
                k_top <= w.shape[0],
                "k={k_top} exceeds num_experts={}",
                w.shape[0]
            );
        }
        None => deny!("fc1_experts_weights lacks tensor type/shape info"),
    }
    let input = node.input_info(QMOE_IN_INPUT).unwrap();
    let w1 = node.input_info(QMOE_IN_FC1_W).unwrap();
    require!(
        matches!(input.shape.len(), 2 | 3) && input.shape.last().is_some_and(|&d| d > 0),
        "input must have rank 2 or 3 and a positive static hidden size"
    );
    let hidden = *input.shape.last().unwrap();
    let experts = w1.shape[0];
    let fi = w1.shape[1];
    let factor = if fusion > 0 { 2 } else { 1 };
    require!(
        fi % factor == 0,
        "fc1 output size must divide the fusion factor"
    );
    let inter = fi / factor;
    require!(
        hidden % (8 / bits1) == 0 && inter % (8 / bits2) == 0,
        "expert weight rows must be byte-aligned"
    );
    let block = node.int_attr("block_size", 0);
    require!(
        block == 0
            || (block >= 16
                && (block as u64).is_power_of_two()
                && hidden % block == 0
                && inter % block == 0),
        "block_size must be zero or a power of two >=16 dividing hidden and intermediate sizes"
    );
    for (weight_idx, scale_idx, bias_idx, rows, cols, width) in [
        (
            QMOE_IN_FC1_W,
            QMOE_IN_FC1_S,
            QMOE_IN_FC1_B,
            fi,
            hidden,
            bits1,
        ),
        (
            QMOE_IN_FC2_W,
            QMOE_IN_FC2_S,
            QMOE_IN_FC2_B,
            hidden,
            inter,
            bits2,
        ),
    ] {
        let w = match node.input_info(weight_idx) {
            Some(w) => w,
            None => deny!("expert weight tensor is missing"),
        };
        require!(
            is_uint8(w.dtype) && w.shape == [experts, rows, cols * width / 8],
            "expert weight dtype/shape disagrees with effective projection bits"
        );
        let s = match node.input_info(scale_idx) {
            Some(s) => s,
            None => deny!("expert scales tensor is missing"),
        };
        let scale_shape = if block == 0 {
            vec![experts, rows]
        } else {
            vec![experts, rows, cols / block]
        };
        require!(
            is_mlx_float(s.dtype) && s.shape == scale_shape,
            "expert scales must be MLX float tensors matching projection geometry"
        );
        if let Some(bias) = node.input_info(bias_idx) {
            require!(
                bias.dtype == out_dt && bias.shape == [experts, rows],
                "expert bias must match activation dtype and projection geometry"
            );
        }
    }
    let router = match node.input_info(QMOE_IN_ROUTER) {
        Some(router) => router,
        None => deny!("router tensor is missing"),
    };
    let flat_tokens = input.shape[..input.shape.len() - 1]
        .iter()
        .try_fold(1i64, |a, &d| if d < 0 { None } else { a.checked_mul(d) });
    require!(
        router.dtype == out_dt
            && router.shape.len() == 2
            && router.shape[1] == experts
            && (router.shape[0] < 0 || flat_tokens.is_none_or(|t| router.shape[0] == t)),
        "router must match activation dtype and have one expert-logit row per token"
    );
    Ok(())
}

// ---- registration -------------------------------------------------------------------------------

fn shapeless(
    registry: &mut OpRegistry,
    domain: &'static str,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
) {
    registry.register_shapeless(OpRegistration {
        semantic_state: crate::registry::SemanticState::Stateless,
        domain,
        op_type,
        min_opset: K_ANY_OPSET,
        max_opset: K_ANY_OPSET,
        handler,
        claim,
    });
}

fn shape_keyed(
    registry: &mut OpRegistry,
    domain: &'static str,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
    reason: &'static str,
) {
    registry.register_shape_keyed(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain,
            op_type,
            min_opset: K_ANY_OPSET,
            max_opset: K_ANY_OPSET,
            handler,
            claim,
        },
        reason,
    );
}

fn shape_classified(
    registry: &mut OpRegistry,
    domain: &'static str,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
    classifier: crate::registry::CompileShapeClassifier,
) {
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain,
            op_type,
            min_opset: K_ANY_OPSET,
            max_opset: K_ANY_OPSET,
            handler,
            claim,
        },
        classifier,
    );
}

pub fn register(registry: &mut OpRegistry) {
    shape_classified(
        registry,
        "com.microsoft",
        "MatMulBlockQuantizedFp4Weight",
        matmul_block_quantized_fp4_op,
        matmul_block_quantized_fp4_claim,
        block_quantized_fp4_compile_shape_safety,
    );
    shape_classified(
        registry,
        "com.microsoft",
        "MatMulBlockQuantizedFp8Weight",
        matmul_block_quantized_fp8_op,
        matmul_block_quantized_fp8_claim,
        block_quantized_fp8_compile_shape_safety,
    );
    shape_classified(
        registry,
        "com.microsoft",
        "MatMulNBits",
        matmulnbits_op,
        matmulnbits_claim,
        matmulnbits_compile_shape_safety,
    );
    shape_keyed(
        registry,
        "com.microsoft",
        "QMoE",
        qmoe_op,
        qmoe_claim,
        crate::registry::MLX_SLICE_SHAPE_REASON,
    );
    shape_classified(
        registry,
        "com.microsoft",
        "GatherBlockQuantized",
        gather_block_quantized_op,
        gather_block_quantized_claim,
        gather_block_quantized_compile_shape_safety,
    );
    shape_classified(
        registry,
        "",
        "QuantizeLinear",
        quantize_linear_op,
        quantize_linear_claim,
        quantize_linear_compile_shape_safety,
    );
    shape_classified(
        registry,
        "",
        "DequantizeLinear",
        dequantize_linear_op,
        dequantize_linear_claim,
        dequantize_linear_compile_shape_safety,
    );
    shapeless(
        registry,
        "",
        "DynamicQuantizeLinear",
        dynamic_quantize_linear_op,
        dynamic_quantize_linear_claim,
    );
    shape_classified(
        registry,
        "",
        "MatMulInteger",
        matmul_integer_op,
        matmul_integer_claim,
        matmul_integer_compile_shape_safety,
    );
    shapeless(
        registry,
        "",
        "ConvInteger",
        conv_integer_op,
        conv_integer_claim,
    );
    shapeless(
        registry,
        "",
        "QLinearMatMul",
        qlinear_matmul_op,
        qlinear_matmul_claim,
    );
    shapeless(
        registry,
        "",
        "QLinearConv",
        qlinear_conv_op,
        qlinear_conv_claim,
    );
}

#[cfg(test)]
mod compile_shape_safety_tests {
    use super::{
        block_quantized_compile_shape_safety, block_shape_ok, claim_quant_axis,
        gather_block_quantized_compile_shape_safety,
        gather_block_quantized_compile_shape_safety_for, matmul_integer_batched_fits,
        matmulnbits_compile_shape_safety_for, matmulnbits_host_values, quant_axis,
        quant_param_shape_ok,
    };
    use crate::registry::{CompileShapeSafety, NodeView};
    use crate::sys::ort;

    #[test]
    fn integer_batched_workspace_is_bounded_and_checked() {
        assert!(matmul_integer_batched_fits(128, 4096, 8192));
        assert!(!matmul_integer_batched_fits(129, 4096, 8192));
        assert!(!matmul_integer_batched_fits(i32::MAX, 33025, i32::MAX));
    }

    #[test]
    fn matmulnbits_reads_unaligned_host_scales() {
        let mut bytes = [0u8; 16];
        let offset = (0..4)
            .find(|offset| !(bytes.as_ptr() as usize + offset).is_multiple_of(4))
            .unwrap();
        bytes[offset..offset + 4].copy_from_slice(&0.1f32.to_ne_bytes());
        bytes[offset + 4..offset + 8].copy_from_slice(&(-32.0f32).to_ne_bytes());
        let values =
            unsafe { matmulnbits_host_values::<f32>(bytes.as_ptr().add(offset).cast(), 2) };
        assert_eq!(values.collect::<Vec<_>>(), vec![0.1, -32.0]);
    }

    #[test]
    fn packed_dq_never_enters_capture_even_inside_a_parent() {
        use crate::engine::{NodeDesc, SubgraphDesc};
        let node = NodeDesc::new(
            "DequantizeLinear".into(),
            String::new(),
            21,
            CompileShapeSafety::EagerOnly {
                reason: "packed Q/DQ keeps logical ONNX metadata separate from byte storage",
            },
        );
        assert!(!crate::compiled::decode_enabled(
            false,
            std::slice::from_ref(&node)
        ));
        assert!(!crate::compiled::general_enabled(
            false,
            std::slice::from_ref(&node)
        ));
        let attention = NodeDesc::new(
            "GroupQueryAttention".into(),
            "com.microsoft".into(),
            1,
            CompileShapeSafety::Shapeless,
        );
        assert!(!crate::compiled::prefill_enabled(
            false,
            &[attention, node.clone()]
        ));
        let mut parent = NodeDesc::new(
            "If".into(),
            String::new(),
            13,
            CompileShapeSafety::Shapeless,
        );
        parent.subgraphs.push(SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "then_branch".into(),
            input_names: vec![],
            output_names: vec![],
            nodes: vec![node],
        });
        assert!(!crate::compiled::decode_enabled(
            false,
            std::slice::from_ref(&parent)
        ));
        assert!(!crate::compiled::general_enabled(false, &[parent]));
    }

    #[test]
    fn block_quantized_matmul_is_shapeless_only_without_trim_slice() {
        assert!(block_quantized_compile_shape_safety(64, 32).allows_shapeless());
        assert!(!block_quantized_compile_shape_safety(48, 32).allows_shapeless());
        assert!(!block_quantized_compile_shape_safety(0, 32).allows_shapeless());
    }

    #[test]
    fn matmulnbits_preserves_common_decode_forms_but_rejects_pad_and_trim() {
        assert!(
            matmulnbits_compile_shape_safety_for(4096, 32, 4, false).allows_shapeless(),
            "ordinary symmetric int4 decode must remain shapeless-compiled"
        );
        assert!(!matmulnbits_compile_shape_safety_for(65, 32, 4, false).allows_shapeless());
        assert!(matches!(
            matmulnbits_compile_shape_safety_for(96, 32, 4, true),
            CompileShapeSafety::ShapeKeyedOnly {
                reason: crate::registry::MLX_SLICE_SHAPE_REASON
            }
        ));
        assert!(matmulnbits_compile_shape_safety_for(128, 32, 4, true).allows_shapeless());
        assert!(matmulnbits_compile_shape_safety_for(96, 32, 8, true).allows_shapeless());
    }

    #[test]
    fn gather_block_quantized_rejects_only_zero_point_trim_forms() {
        assert!(
            gather_block_quantized_compile_shape_safety_for(256, 0, 128, 4, false)
                .allows_shapeless()
        );
        assert!(
            gather_block_quantized_compile_shape_safety_for(256, 2, 128, 4, true)
                .allows_shapeless()
        );
        assert!(
            !gather_block_quantized_compile_shape_safety_for(192, 2, 128, 4, true)
                .allows_shapeless()
        );
        assert!(
            gather_block_quantized_compile_shape_safety_for(256, 2, 128, 8, true)
                .allows_shapeless()
        );
        assert!(
            !gather_block_quantized_compile_shape_safety_for(256, 3, 128, 8, true)
                .allows_shapeless()
        );
        assert!(
            gather_block_quantized_compile_shape_safety_for(64, 1, 64, 2, true).allows_shapeless()
        );
    }

    #[test]
    fn gather_block_quantized_omitted_block_size_keeps_asymmetric_form_shapeless() {
        static DATA_SHAPE: [i64; 2] = [2, 128];
        static ZERO_POINTS_SHAPE: [i64; 2] = [2, 1];

        // Shape arrays stand in for opaque ORT handles; these callbacks only read their dimensions.
        unsafe extern "C" fn num_inputs(
            _: *const ort::OrtNode,
            out: *mut usize,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = 4 };
            std::ptr::null_mut()
        }

        unsafe extern "C" fn inputs(
            _: *const ort::OrtNode,
            out: *mut *const ort::OrtValueInfo,
            _: usize,
        ) -> *mut ort::OrtStatus {
            unsafe {
                *out = DATA_SHAPE.as_ptr().cast();
                *out.add(1) = std::ptr::null();
                *out.add(2) = std::ptr::null();
                *out.add(3) = ZERO_POINTS_SHAPE.as_ptr().cast();
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn type_info(
            value: *const ort::OrtValueInfo,
            out: *mut *const ort::OrtTypeInfo,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = value.cast() };
            std::ptr::null_mut()
        }

        unsafe extern "C" fn onnx_type(
            _: *const ort::OrtTypeInfo,
            out: *mut ort::ONNXType,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = ort::ONNXType_ONNX_TYPE_TENSOR };
            std::ptr::null_mut()
        }

        unsafe extern "C" fn tensor_info(
            info: *const ort::OrtTypeInfo,
            out: *mut *const ort::OrtTensorTypeAndShapeInfo,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = info.cast() };
            std::ptr::null_mut()
        }

        unsafe extern "C" fn element_type(
            _: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut ort::ONNXTensorElementDataType,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 };
            std::ptr::null_mut()
        }

        unsafe extern "C" fn rank(
            _: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut usize,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = 2 };
            std::ptr::null_mut()
        }

        unsafe extern "C" fn dimensions(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut i64,
            count: usize,
        ) -> *mut ort::OrtStatus {
            unsafe { std::ptr::copy_nonoverlapping(info.cast::<i64>(), out, count) };
            std::ptr::null_mut()
        }

        unsafe extern "C" fn absent_attribute(
            _: *const ort::OrtNode,
            _: *const std::ffi::c_char,
            out: *mut *const ort::OrtOpAttr,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = std::ptr::null() };
            std::ptr::null_mut()
        }

        unsafe extern "C" fn input_name(
            _: *const ort::OrtValueInfo,
            out: *mut *const std::ffi::c_char,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = c"zero_points".as_ptr() };
            std::ptr::null_mut()
        }

        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.Node_GetNumInputs = Some(num_inputs);
        api.Node_GetInputs = Some(inputs);
        api.GetValueInfoTypeInfo = Some(type_info);
        api.GetOnnxTypeFromTypeInfo = Some(onnx_type);
        api.CastTypeInfoToTensorInfo = Some(tensor_info);
        api.GetTensorElementType = Some(element_type);
        api.GetDimensionsCount = Some(rank);
        api.GetDimensions = Some(dimensions);
        api.Node_GetAttributeByName = Some(absent_attribute);
        api.GetValueInfoName = Some(input_name);
        let node = NodeView::new(&api, std::ptr::null());

        assert!(gather_block_quantized_compile_shape_safety(&node).allows_shapeless());
    }

    #[test]
    fn quantize_linear_block_shapes_follow_the_opset_24_contract() {
        // A final partial block is valid: three scales, replicated by two, cover an axis of five.
        assert!(block_shape_ok(&[2, 5], &[2, 3], 1, 2));
        assert!(quant_param_shape_ok(&[2, 5], &[2, 3], 1, 2));

        // The interval is exact: two scales cannot cover five values in blocks of two, while
        // three scales in blocks of three leaves an unused middle-scale block.
        assert!(!block_shape_ok(&[2, 5], &[2, 2], 1, 2));
        assert!(!block_shape_ok(&[2, 5], &[2, 3], 1, 3));
        assert!(!block_shape_ok(&[2, 5], &[1, 3], 1, 2));
    }

    #[test]
    fn quantize_linear_axis_and_granularity_reject_ambiguous_forms() {
        assert_eq!(quant_axis(3, -1), Some(2));
        assert_eq!(quant_axis(3, -3), Some(0));
        assert_eq!(quant_axis(3, -4), None);
        assert_eq!(quant_axis(3, 3), None);

        assert!(quant_param_shape_ok(&[2, 3], &[], 1, 0));
        assert!(quant_param_shape_ok(&[2, 3], &[3], 1, 0));
        assert!(!quant_param_shape_ok(&[2, 3], &[2], 1, 0));
        assert!(quant_param_shape_ok(&[3], &[3], 0, 0));
        assert!(quant_param_shape_ok(&[3], &[1], 0, 0));
        assert!(quant_param_shape_ok(&[], &[], 0, 0));
        assert_eq!(claim_quant_axis(0, 1, &[]), Some(0));
        assert_eq!(claim_quant_axis(1, 1, &[]), Some(0));
        assert_eq!(claim_quant_axis(1, 1, &[1]), Some(0));
        assert_eq!(claim_quant_axis(1, 1, &[3]), None);
    }

    #[test]
    fn align_nax_qmoe_u32_weight_caches_aligned_copy_for_constant_offset_slice() {
        use super::{Src, TranslationContext, align_nax_qmoe_u32_weight, mlx};
        use crate::engine::{Plan, TensorRef};
        use crate::mlx::{Array, Stream};

        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );

        let payload_u32: Vec<u32> = (0..64u32)
            .map(|i| 0x2468_ace0u32 ^ (i * 0x0101_0101))
            .collect();
        let mut bytes = vec![0x55u8; 8 + payload_u32.len() * 4];
        for (idx, &w) in payload_u32.iter().enumerate() {
            bytes[8 + idx * 4..8 + (idx + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        let base = ctx.keep(Array::from_data(
            bytes.as_ptr().cast(),
            &[bytes.len() as i32],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        let starts = [8i32];
        let stops = [bytes.len() as i32];
        let strides = [1i32];
        let sliced = ctx
            .emit(|res, s| unsafe {
                mlx::mlx_slice(
                    res,
                    base,
                    starts.as_ptr(),
                    1,
                    stops.as_ptr(),
                    1,
                    strides.as_ptr(),
                    1,
                    s,
                )
            })
            .unwrap();
        unsafe {
            assert_eq!(mlx::mlx_array_eval(sliced), 0);
        }
        assert!(
            !crate::ops::packed_matmul::array_is_aligned(sliced, 16),
            "test precondition: byte-offset-8 slice must be misaligned mod 16"
        );

        let tref = TensorRef {
            name: "const_qmoe_w".into(),
            source: Src::Initializer,
            ctx_index: 0,
            constant: true,
            shape_const: true,
            init: None,
        };
        let aligned = align_nax_qmoe_u32_weight(&mut ctx, &tref, sliced).unwrap();
        unsafe {
            assert_eq!(mlx::mlx_array_eval(aligned), 0);
        }
        assert!(
            crate::ops::packed_matmul::array_is_aligned(aligned, 16),
            "constant offset-8 weight must be cached in a 16-byte-aligned u32 buffer"
        );
        let cache_key = format!("{}#nax_qmoe_u32_aligned16", tref.cache_key());
        assert!(ctx.cache_get(&cache_key).is_some());

        let ptr = unsafe { mlx::mlx_array_data_uint32(aligned) };
        assert!(!ptr.is_null());
        let got = unsafe { std::slice::from_raw_parts(ptr, payload_u32.len()) };
        assert_eq!(got, payload_u32.as_slice());

        // Second call must hit the cached aligned array directly.
        let cached = align_nax_qmoe_u32_weight(&mut ctx, &tref, sliced).unwrap();
        assert!(crate::ops::packed_matmul::array_is_aligned(cached, 16));
    }

    #[test]
    fn nax_fp16_scales_prescale_safe_checks_bounds_and_immutability() {
        use super::{Src, TranslationContext, nax_fp16_scales_prescale_safe};
        use crate::engine::{InitData, Plan, TensorRef};
        use crate::host_bytes::HostBytes;
        use crate::mlx::Stream;
        use std::sync::Arc;

        const FLOAT: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        const FLOAT16: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;

        let owned_f16_ref = |name: &str, bits: &[u16]| -> TensorRef {
            let mut bytes = Vec::with_capacity(bits.len() * 2);
            for &b in bits {
                bytes.extend_from_slice(&b.to_le_bytes());
            }
            let owned = Arc::new(HostBytes::from(bytes));
            let data = owned.as_ptr().cast();
            TensorRef {
                name: name.to_string(),
                source: Src::Initializer,
                ctx_index: 0,
                constant: true,
                shape_const: false,
                init: Some(InitData {
                    data,
                    shape: vec![bits.len() as i64],
                    dtype: FLOAT16,
                    count: bits.len(),
                    owned: Some(owned),
                }),
            }
        };

        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );

        // Explicit opt-out (ONNXRUNTIME_EP_MLX_NAX_PRESCALE=0) must disable prescaling and avoid
        // scanning or populating Plan::nax_prescale_facts.
        let _off_guard = EnvGuard::set("ONNXRUNTIME_EP_MLX_NAX_PRESCALE", "0");
        let safe_ref = owned_f16_ref(
            "safe",
            &[0x0000, 0x8000, 0x0001, 0x03ff, 0x3c00, 0xbc00, 0x2c00],
        );
        assert!(!nax_fp16_scales_prescale_safe(&mut ctx, &safe_ref).unwrap());
        assert_eq!(ctx.nax_prescale_fact(&safe_ref), None);
        drop(_off_guard);

        // Default (env unset) enables the scale-bound scan and memoization.
        let _unset_guard = EnvGuard::remove("ONNXRUNTIME_EP_MLX_NAX_PRESCALE");
        assert!(nax_fp16_scales_prescale_safe(&mut ctx, &safe_ref).unwrap());
        // Second call hits Plan::nax_prescale_facts memo.
        assert_eq!(ctx.nax_prescale_fact(&safe_ref), Some(true));
        assert!(nax_fp16_scales_prescale_safe(&mut ctx, &safe_ref).unwrap());

        // Mapped file-backed HostBytes spanning >64 KiB (chunked fold_chunks) must detect
        // safe <= 1.0 values and reject a single >1.0 or NaN element in a later chunk.
        let mut mapped_bytes = Vec::with_capacity(80_000 * 2);
        for _ in 0..80_000 {
            mapped_bytes.extend_from_slice(&0x3c00u16.to_le_bytes());
        }
        let pid = std::process::id();
        let safe_path = std::env::temp_dir().join(format!("ort-mlx-quant-safe-{pid}.bin"));
        std::fs::write(&safe_path, &mapped_bytes).unwrap();
        let mapped_safe =
            crate::host_bytes::map_file_range(&safe_path, 0, mapped_bytes.len(), false)
                .unwrap()
                .unwrap();
        let mapped_safe_ref = TensorRef {
            name: "mapped_safe".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            constant: true,
            shape_const: false,
            init: Some(InitData {
                data: mapped_safe.as_ptr().cast(),
                shape: vec![80_000],
                dtype: FLOAT16,
                count: 80_000,
                owned: Some(mapped_safe),
            }),
        };
        assert!(nax_fp16_scales_prescale_safe(&mut ctx, &mapped_safe_ref).unwrap());
        std::fs::remove_file(&safe_path).unwrap();

        mapped_bytes[70_000 * 2..70_000 * 2 + 2].copy_from_slice(&0x3c01u16.to_le_bytes());
        let bad_path = std::env::temp_dir().join(format!("ort-mlx-quant-bad-{pid}.bin"));
        std::fs::write(&bad_path, &mapped_bytes).unwrap();
        let mapped_bad = crate::host_bytes::map_file_range(&bad_path, 0, mapped_bytes.len(), false)
            .unwrap()
            .unwrap();
        let mapped_bad_ref = TensorRef {
            name: "mapped_bad".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            constant: true,
            shape_const: false,
            init: Some(InitData {
                data: mapped_bad.as_ptr().cast(),
                shape: vec![80_000],
                dtype: FLOAT16,
                count: 80_000,
                owned: Some(mapped_bad),
            }),
        };
        assert!(!nax_fp16_scales_prescale_safe(&mut ctx, &mapped_bad_ref).unwrap());
        std::fs::remove_file(&bad_path).unwrap();

        // Unsafe values just above 1.0, large cancellation scale, +/-Inf, NaN.
        for (label, bad_bits) in [
            ("gt_one_pos", 0x3c01u16), // 1.0009765625
            ("gt_one_neg", 0xbc01u16), // -1.0009765625
            ("cancel_1025", half::f16::from_f32(1025.0).to_bits()),
            ("pos_inf", 0x7c00u16),
            ("neg_inf", 0xfc00u16),
            ("qnan", 0x7e00u16),
        ] {
            let r = owned_f16_ref(label, &[0x3800, bad_bits, 0x3c00]);
            assert!(
                !nax_fp16_scales_prescale_safe(&mut ctx, &r).unwrap(),
                "expected {label} ({bad_bits:#06x}) to disable prescale"
            );
            assert_eq!(ctx.nax_prescale_fact(&r), Some(false));
        }

        // Empty owned initializer -> false.
        let empty_ref = owned_f16_ref("empty", &[]);
        assert!(!nax_fp16_scales_prescale_safe(&mut ctx, &empty_ref).unwrap());

        // Non-FP16 owned initializer -> false.
        let f32_bytes = Arc::new(HostBytes::from(0.5f32.to_le_bytes().to_vec()));
        let f32_ref = TensorRef {
            name: "f32_scale".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            constant: true,
            shape_const: false,
            init: Some(InitData {
                data: f32_bytes.as_ptr().cast(),
                shape: vec![1],
                dtype: FLOAT,
                count: 1,
                owned: Some(f32_bytes),
            }),
        };
        assert!(!nax_fp16_scales_prescale_safe(&mut ctx, &f32_ref).unwrap());

        // Unowned Src::Initializer raw pointer (mutable-alias hazard) -> false.
        let raw_bits = [0x3800u16; 4];
        let unowned_ref = TensorRef {
            name: "unowned".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            constant: true,
            shape_const: false,
            init: Some(InitData {
                data: raw_bits.as_ptr().cast(),
                shape: vec![4],
                dtype: FLOAT16,
                count: 4,
                owned: None,
            }),
        };
        assert!(!nax_fp16_scales_prescale_safe(&mut ctx, &unowned_ref).unwrap());

        // Dynamic Src::CtxInput and Src::Intermediate -> false.
        let dyn_ref = TensorRef {
            name: "dyn_scale".to_string(),
            source: Src::CtxInput,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };
        assert!(!nax_fp16_scales_prescale_safe(&mut ctx, &dyn_ref).unwrap());

        let inter_ref = TensorRef {
            name: "inter_scale".to_string(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: true,
            shape_const: false,
            init: None,
        };
        assert!(!nax_fp16_scales_prescale_safe(&mut ctx, &inter_ref).unwrap());
    }

    #[test]
    fn fp16_limit_bits_and_qmoe_gather_prescale_seeding() {
        use super::{
            Src, TranslationContext, fp16_limit_bits, nax_fp16_scales_prescale_safe,
            qmoe_gather_scales_safe,
        };
        use crate::engine::{InitData, Plan, TensorRef};
        use crate::host_bytes::HostBytes;
        use crate::mlx::Stream;
        use std::sync::Arc;

        const FLOAT16: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;

        assert_eq!(fp16_limit_bits(f32::NAN), None);
        assert_eq!(fp16_limit_bits(-1.0), None);
        assert_eq!(fp16_limit_bits(-0.0), Some(0x0000));
        assert_eq!(fp16_limit_bits(0.0), Some(0x0000));
        assert_eq!(fp16_limit_bits(4.0e-8), Some(0x0000)); // rounds up to min subnormal 5.96e-8
        assert_eq!(fp16_limit_bits(1.0), Some(0x3c00));
        assert_eq!(fp16_limit_bits(1.0006), Some(0x3c00)); // rounds up to 0x3c01 -> stepped down
        assert_eq!(fp16_limit_bits(8188.0), Some(0x6fff));
        assert_eq!(fp16_limit_bits(65504.0), Some(0x7bff));
        assert_eq!(fp16_limit_bits(f32::INFINITY), Some(0x7bff));

        let owned_f16_ref = |name: &str, bits: &[u16]| -> TensorRef {
            let mut raw = Vec::with_capacity(bits.len() * 2);
            for &b in bits {
                raw.extend_from_slice(&b.to_ne_bytes());
            }
            let owned = Arc::new(HostBytes::from(raw));
            let data = owned.as_ptr().cast();
            TensorRef {
                name: name.to_string(),
                source: Src::Initializer,
                ctx_index: 0,
                constant: true,
                shape_const: false,
                init: Some(InitData {
                    data,
                    shape: vec![bits.len() as i64],
                    dtype: FLOAT16,
                    count: bits.len(),
                    owned: Some(owned),
                }),
            }
        };

        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );

        // Single-pass qmoe_gather_scales_safe both checks the QMoE limit and seeds prescale facts.
        // With ONNXRUNTIME_EP_MLX_NAX_PRESCALE=0, nax_fp16_scales_prescale_safe must still
        // return false even after Plan::nax_prescale_facts was seeded with true.
        let small = owned_f16_ref("small", &[0x3800, 0xbc00]); // 0.5, -1.0
        assert!(qmoe_gather_scales_safe(&mut ctx, &small, 4, 32, 2048, 65504.0, "fp16").unwrap());
        assert_eq!(ctx.nax_prescale_fact(&small), Some(true));
        {
            let _off = EnvGuard::set("ONNXRUNTIME_EP_MLX_NAX_PRESCALE", "0");
            assert!(!nax_fp16_scales_prescale_safe(&mut ctx, &small).unwrap());
        }
        {
            let _unset = EnvGuard::remove("ONNXRUNTIME_EP_MLX_NAX_PRESCALE");
            assert!(nax_fp16_scales_prescale_safe(&mut ctx, &small).unwrap());
        }

        // Safe for QMoE offset (<= 8188.0) but unsafe for NAX prescale (> 1.0).
        let medium = owned_f16_ref("medium", &[0x3c01, 0x4000]); // 1.0009765625, 2.0
        assert!(qmoe_gather_scales_safe(&mut ctx, &medium, 4, 32, 2048, 65504.0, "fp16").unwrap());
        assert_eq!(ctx.nax_prescale_fact(&medium), Some(false));
        {
            let _unset = EnvGuard::remove("ONNXRUNTIME_EP_MLX_NAX_PRESCALE");
            assert!(!nax_fp16_scales_prescale_safe(&mut ctx, &medium).unwrap());
        }

        // +Inf is rejected even when limit is +Inf (f32::MAX / 8 > 65504).
        let inf = owned_f16_ref("inf", &[0x3800, 0x7c00]);
        assert!(
            !qmoe_gather_scales_safe(&mut ctx, &inf, 4, 32, 2048, f32::INFINITY, "fp16").unwrap()
        );
        assert_eq!(ctx.nax_prescale_fact(&inf), Some(false));

        // Large finite FP16 scale (12000.0 > 65504/8 = 8188.0): calling with f32::INFINITY
        // must NOT poison the cache for a subsequent 65504.0 offset-safety check.
        let large = owned_f16_ref("large", &[0x71dc, 0x71dc]); // 12000.0
        assert!(
            qmoe_gather_scales_safe(&mut ctx, &large, 4, 32, 2048, f32::INFINITY, "fp16").unwrap()
        );
        assert!(
            !qmoe_gather_scales_safe(&mut ctx, &large, 4, 32, 2048, 65504.0, "fp16").unwrap(),
            "max_abs must be part of cache key so f32::INFINITY does not poison 65504.0"
        );
    }

    #[test]
    fn qmoe_op_nax_postscale_handles_large_scales_and_preserves_inf_parity() {
        use super::{NodeDesc, Src, TranslationContext, mlx, qmoe_op};
        use crate::engine::{InitData, OutRef, Plan, TensorRef};
        use crate::host_bytes::HostBytes;
        use crate::mlx::{Array, Stream};
        use std::collections::HashMap;
        use std::sync::Arc;

        const FLOAT16: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;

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
        ctx.set_trace_enabled_for_test(true);

        let out_ref = |name: &str| OutRef {
            name: name.to_string(),
            external: false,
            ctx_index: 0,
            otype: FLOAT16,
        };

        // x: [1, 2048] FP16 with x[0]=0.0625, x[2]=0.03125 so expert 0 produces
        // inter[0] = silu(0.0625)*0.0625 ≈ 0.002014, inter[1] = silu(0.0625)*0.03125 ≈ 0.001007.
        let mut x_bits = vec![0u16; 2048];
        x_bits[0] = half::f16::from_f32(0.0625).to_bits();
        x_bits[2] = half::f16::from_f32(0.03125).to_bits();
        let x_arr = ctx.keep(Array::from_data(
            x_bits.as_ptr().cast(),
            &[1, 2048],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        ctx.bind(&out_ref("x"), x_arr);

        // router: [1, 256] FP16 strongly selecting expert 0 (softmax weight ≈ 1.0).
        let mut r_bits = vec![half::f16::from_f32(-20.0).to_bits(); 256];
        r_bits[0] = half::f16::from_f32(10.0).to_bits();
        let r_arr = ctx.keep(Array::from_data(
            r_bits.as_ptr().cast(),
            &[1, 256],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        ctx.bind(&out_ref("router"), r_arr);

        // fc1_w: [256, 1024, 1024] uint8 (0x88 => q=8 => 0). Expert 0:
        //   row 0 (gate[0]): byte 0 = 0x89 (+1 on k=0)
        //   row 1 (up[0]):   byte 0 = 0x89 (+1 on k=0)
        //   row 2 (gate[1]): byte 0 = 0x89 (+1 on k=0)
        //   row 3 (up[1]):   byte 1 = 0x89 (+1 on k=2)
        let mut fc1_w_bytes = vec![0x88u8; 256 * 1024 * 1024];
        fc1_w_bytes[0] = 0x89;
        fc1_w_bytes[1024] = 0x89;
        fc1_w_bytes[2 * 1024] = 0x89;
        fc1_w_bytes[3 * 1024 + 1] = 0x89;
        let fc1_w_arr = ctx.keep(Array::from_data(
            fc1_w_bytes.as_ptr().cast(),
            &[256, 1024, 1024],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        ctx.bind(&out_ref("fc1_w"), fc1_w_arr);

        // fc1_s: owned constant FP16 initializer with scale 1.0 (finite and <= 1.0).
        let owned_f16_tensor = |name: &str, shape: Vec<i64>, fill_bits: u16| -> TensorRef {
            let count: usize = shape.iter().map(|&d| d as usize).product();
            let mut raw = Vec::with_capacity(count * 2);
            let b = fill_bits.to_ne_bytes();
            for _ in 0..count {
                raw.extend_from_slice(&b);
            }
            let owned = Arc::new(HostBytes::from(raw));
            let data = owned.as_ptr().cast();
            TensorRef {
                name: name.to_string(),
                source: Src::Initializer,
                ctx_index: 0,
                constant: true,
                shape_const: false,
                init: Some(InitData {
                    data,
                    shape,
                    dtype: FLOAT16,
                    count,
                    owned: Some(owned),
                }),
            }
        };
        let fc1_s_ref = owned_f16_tensor(
            "fc1_s_const",
            vec![256, 1024, 64],
            half::f16::from_f32(1.0).to_bits(),
        );

        // fc2_w: [256, 2048, 256] uint8. Expert 0 row 0 byte 0 = 0x79 (+1 on inter[0], -1 on inter[1])
        // so group 0 has mixed-sign codes with strictly positive dot (inter[0] - inter[1] ≈ 0.001007).
        let mut fc2_w_bytes = vec![0x88u8; 256 * 2048 * 256];
        fc2_w_bytes[0] = 0x79;
        let fc2_w_arr = ctx.keep(Array::from_data(
            fc2_w_bytes.as_ptr().cast(),
            &[256, 2048, 256],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        ctx.bind(&out_ref("fc2_w"), fc2_w_arr);

        let inter_ref = |name: &str| TensorRef {
            name: name.to_string(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };
        let absent_ref = || TensorRef {
            name: String::new(),
            source: Src::Absent,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };

        let make_node = |fc2_s_ref: TensorRef, out_name: &str| -> NodeDesc {
            let mut ints = HashMap::new();
            ints.insert("k".to_string(), 8);
            ints.insert("expert_weight_bits".to_string(), 4);
            ints.insert("block_size".to_string(), 32);
            ints.insert("swiglu_fusion".to_string(), 1);
            let mut floats = HashMap::new();
            floats.insert("activation_alpha".to_string(), 1.0);
            floats.insert("activation_beta".to_string(), 0.0);
            let mut strings = HashMap::new();
            strings.insert("activation_type".to_string(), "swiglu".to_string());
            NodeDesc {
                node_id: 0,
                name: out_name.to_string(),
                op_type: "QMoE".to_string(),
                domain: "com.microsoft".to_string(),
                since_version: 1,
                compile_shape_safety: crate::registry::CompileShapeSafety::Shapeless,
                ints,
                floats,
                int_arrays: HashMap::new(),
                float_arrays: HashMap::new(),
                strings,
                string_arrays: HashMap::new(),
                tensors: HashMap::new(),
                inputs: vec![
                    inter_ref("x"),
                    inter_ref("router"),
                    inter_ref("fc1_w"),
                    fc1_s_ref.clone(),
                    absent_ref(),
                    inter_ref("fc2_w"),
                    fc2_s_ref,
                    absent_ref(),
                ],
                outputs: vec![out_ref(out_name)],
                subgraphs: Vec::new(),
                qdq: None,
                lut4: None,
                packed_weight: None,
                gdn_updates_cols: None,
            }
        };

        let eval_out0 = |ctx: &mut TranslationContext, out_name: &str| -> f32 {
            let out = ctx.resolve(&inter_ref(out_name)).unwrap();
            let out_f32 = ctx.astype(out, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            unsafe {
                assert_eq!(mlx::mlx_array_eval(out_f32), 0);
                let ptr = mlx::mlx_array_data_float32(out_f32);
                assert!(!ptr.is_null());
                *ptr
            }
        };

        let g = 0.0625f32;
        let silu_g = g / (1.0 + (-g).exp());
        let expected_dot = silu_g * (0.0625 - 0.03125); // ≈ 0.001007

        // Case 1: finite constant FP16 scale 12000.0 (> 8188.0) -> dispatches NAX QMoE postscale
        // (since NAX QMoE never forms FP16 -8*s bias) and matches expected finite value.
        let node_large = make_node(
            owned_f16_tensor(
                "fc2_s_large",
                vec![256, 2048, 16],
                half::f16::from_f32(12000.0).to_bits(),
            ),
            "out_large",
        );
        qmoe_op(&mut ctx, &node_large).unwrap();
        assert!(matches!(
            ctx.take_path_mark(),
            Some(crate::trace::PathMark::Fast("mlx_nax_qwen4_qmoe"))
        ));
        let v_large = eval_out0(&mut ctx, "out_large");
        assert!(
            v_large.is_finite() && (v_large - expected_dot * 12000.0).abs() < 0.25,
            "large scale 12000.0: got {v_large}, expected ≈ {}",
            expected_dot * 12000.0
        );

        // Case 2: dynamic non-constant fc2_s -> routes to fallback (same semantics whether NAX is
        // enabled or disabled) and computes the exact expected finite output.
        let dyn_s_bits = vec![half::f16::from_f32(1.0).to_bits(); 256 * 2048 * 16];
        let dyn_s_arr = ctx.keep(Array::from_data(
            dyn_s_bits.as_ptr().cast(),
            &[256, 2048, 16],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        ctx.bind(&out_ref("fc2_s_dyn"), dyn_s_arr);
        let node_dyn = make_node(inter_ref("fc2_s_dyn"), "out_dyn");
        qmoe_op(&mut ctx, &node_dyn).unwrap();
        assert!(
            !matches!(
                ctx.take_path_mark(),
                Some(crate::trace::PathMark::Fast("mlx_nax_qwen4_qmoe"))
            ),
            "dynamic scales must use fallback for NaN/Inf parity"
        );
        let v_dyn = eval_out0(&mut ctx, "out_dyn");
        assert!(
            (v_dyn - expected_dot).abs() < 1e-4,
            "dynamic scale 1.0: got {v_dyn}, expected ≈ {expected_dot}"
        );

        // Case 3: +Inf scale on group 0 with mixed-sign codes (+1, -1) -> routes to fallback
        // (same NaN result via (+Inf)+(-Inf) as when NAX is disabled).
        let mut inf_raw = Vec::with_capacity(256 * 2048 * 16 * 2);
        let one_b = half::f16::from_f32(1.0).to_bits().to_ne_bytes();
        for _ in 0..(256 * 2048 * 16) {
            inf_raw.extend_from_slice(&one_b);
        }
        inf_raw[0..2].copy_from_slice(&0x7c00u16.to_ne_bytes());
        let inf_owned = Arc::new(HostBytes::from(inf_raw));
        let inf_ref = TensorRef {
            name: "fc2_s_inf".to_string(),
            source: Src::Initializer,
            ctx_index: 0,
            constant: true,
            shape_const: false,
            init: Some(InitData {
                data: inf_owned.as_ptr().cast(),
                shape: vec![256, 2048, 16],
                dtype: FLOAT16,
                count: 256 * 2048 * 16,
                owned: Some(inf_owned),
            }),
        };
        let node_inf = make_node(inf_ref, "out_inf");
        qmoe_op(&mut ctx, &node_inf).unwrap();
        assert!(
            !matches!(
                ctx.take_path_mark(),
                Some(crate::trace::PathMark::Fast("mlx_nax_qwen4_qmoe"))
            ),
            "+Inf scale must use fallback to preserve NaN/Inf parity with non-NAX QMoE"
        );
        let v_inf = eval_out0(&mut ctx, "out_inf");
        assert!(
            v_inf.is_nan(),
            "+Inf scale with mixed-sign codes must match fallback NaN, got {v_inf}"
        );
    }

    struct EnvGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvGuard {
        fn lock() -> std::sync::MutexGuard<'static, ()> {
            super::NAX_PRESCALE_ENV_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        }

        fn set(key: &'static str, val: &str) -> Self {
            let lock = Self::lock();
            let prev = std::env::var_os(key);
            unsafe { std::env::set_var(key, val) };
            Self {
                _lock: lock,
                key,
                prev,
            }
        }

        fn remove(key: &'static str) -> Self {
            let lock = Self::lock();
            let prev = std::env::var_os(key);
            unsafe { std::env::remove_var(key) };
            Self {
                _lock: lock,
                key,
                prev,
            }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match self.prev.take() {
                Some(v) => unsafe { std::env::set_var(self.key, v) },
                None => unsafe { std::env::remove_var(self.key) },
            }
        }
    }

    #[test]
    fn nax_prescale_certificate_distinguishes_operand_pairs_and_schedules() {
        let w = [64, 128];
        let s = [64, 32];
        let baseline = super::nax_prescale_certificate_key("a#b", "c", &w, &s, 8);
        assert_ne!(
            baseline,
            super::nax_prescale_certificate_key("a", "b#c", &w, &s, 8)
        );
        assert_ne!(
            baseline,
            super::nax_prescale_certificate_key("a#b", "c", &w, &s, 16)
        );
    }

    #[test]
    fn nax_prescale_defaults_on_and_respects_session_and_env_overrides() {
        use super::{NodeDesc, Src, TranslationContext, matmulnbits_op, mlx};
        use crate::engine::{InitData, OutRef, Plan, TensorRef};
        use crate::host_bytes::HostBytes;
        use crate::mlx::{Array, Stream};
        use std::collections::HashMap;
        use std::sync::Arc;

        const FLOAT16: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;

        let stream = Stream::new_default_gpu();
        {
            let mut probe_plan = Plan::new(Vec::new());
            let probe_ctx = TranslationContext::new(
                &mut probe_plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            if !crate::ops::packed_matmul::supports_nax_matmul(&probe_ctx) {
                return;
            }
        }

        // Finite cancellation counterexample (M=8, K=1024, N=64, bits=4, block_size=32):
        //   - All 32 K-groups share the same FP16 scale s = 0x3BFF = 2047/2048 <= 1.0.
        //   - Groups 0..4 have q = 15 (q - 8 = +7) and x = +x_mag.
        //   - Groups 4..32 have q = 9 (q - 8 = +1) and x = -x_mag.
        // Exact FP32 post-group scaling (PRESCALE=false):
        //   4 * (32 * 7 * x_mag * s) + 28 * (32 * 1 * (-x_mag) * s) = 0.0 exactly.
        // FP16 weight prescaling (PRESCALE=true):
        //   half(7 * 0x3BFF) rounds down by 1/2048, yielding 4 * 32 * x_mag * (-1/2048) = -x_mag / 16.
        //   - At x_mag = 0.25: drift = -1/64 = -0.015625, bound < PRESCALE_ABS_TOL (0.0625) -> fast
        //     path executes with zero fixups, distinguishing PRESCALE=true from PRESCALE=false.
        //   - At x_mag = 32768.0: unguarded drift = -2048.0 >> tol -> Higham certificate triggers
        //     exact FP32 post-scale fixup (fixup_cnt > 0) and recovers exact 0.0 even when default-on.
        let (m, k, n_dim, block) = (8i32, 1024i32, 64i32, 32i32);
        let n_blocks = (k / block) as usize;
        let bytes_per_block = (block / 2) as usize;

        let mut w_bytes = vec![0u8; n_dim as usize * n_blocks * bytes_per_block];
        for row in 0..n_dim as usize {
            for blk in 0..n_blocks {
                let fill = if blk < 4 { 0xFFu8 } else { 0x99u8 };
                let base = (row * n_blocks + blk) * bytes_per_block;
                w_bytes[base..base + bytes_per_block].fill(fill);
            }
        }

        let run_case = |x_mag: f32,
                        scale_bits: u16,
                        env_val: Option<&str>,
                        session_override: Option<bool>,
                        w_owned_flag: bool,
                        s_owned_flag: bool|
         -> (f32, u32) {
            let _fixup_lock = crate::ops::packed_matmul::FIXUP_COUNTER_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let _guard = match env_val {
                Some(v) => EnvGuard::set("ONNXRUNTIME_EP_MLX_NAX_PRESCALE", v),
                None => EnvGuard::remove("ONNXRUNTIME_EP_MLX_NAX_PRESCALE"),
            };
            crate::ops::packed_matmul::nax_prescale_fixup_count_reset(stream.as_raw());
            let mut plan = Plan::new(Vec::new());
            plan.nax_prescale_override = session_override;
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            ctx.set_trace_enabled_for_test(true);

            let mut x_bits = vec![0u16; (m * k) as usize];
            let pos_x = half::f16::from_f32(x_mag).to_bits();
            let neg_x = half::f16::from_f32(-x_mag).to_bits();
            for row in 0..m as usize {
                for col in 0..k as usize {
                    x_bits[row * k as usize + col] = if col < 4 * block as usize {
                        pos_x
                    } else {
                        neg_x
                    };
                }
            }

            let out_ref = |name: &str| OutRef {
                name: name.to_string(),
                external: false,
                ctx_index: 0,
                otype: FLOAT16,
            };
            let inter_ref = |name: &str| TensorRef {
                name: name.to_string(),
                source: Src::Intermediate,
                ctx_index: 0,
                constant: false,
                shape_const: false,
                init: None,
            };
            let x_arr = ctx.keep(Array::from_data(
                x_bits.as_ptr().cast(),
                &[m, k],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            ctx.bind(&out_ref("a"), x_arr);

            let w_owned = Arc::new(HostBytes::from(w_bytes.clone()));
            let b_ref = TensorRef {
                name: "b".to_string(),
                source: Src::Initializer,
                ctx_index: 0,
                constant: w_owned_flag,
                shape_const: false,
                init: Some(InitData {
                    data: w_owned.as_ptr().cast(),
                    shape: vec![i64::from(n_dim), n_blocks as i64, bytes_per_block as i64],
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                    count: w_bytes.len(),
                    owned: if w_owned_flag {
                        Some(w_owned.clone())
                    } else {
                        None
                    },
                }),
            };

            let count = n_dim as usize * n_blocks;
            let mut s_raw = Vec::with_capacity(count * 2);
            for _ in 0..count {
                s_raw.extend_from_slice(&scale_bits.to_ne_bytes());
            }
            let s_owned = Arc::new(HostBytes::from(s_raw));
            let s_ref = TensorRef {
                name: "scales".to_string(),
                source: Src::Initializer,
                ctx_index: 0,
                constant: s_owned_flag,
                shape_const: false,
                init: Some(InitData {
                    data: s_owned.as_ptr().cast(),
                    shape: vec![i64::from(n_dim), n_blocks as i64],
                    dtype: FLOAT16,
                    count,
                    owned: if s_owned_flag {
                        Some(s_owned.clone())
                    } else {
                        None
                    },
                }),
            };

            let mut ints = HashMap::new();
            ints.insert("K".to_string(), i64::from(k));
            ints.insert("N".to_string(), i64::from(n_dim));
            ints.insert("bits".to_string(), 4);
            ints.insert("block_size".to_string(), i64::from(block));
            let node = NodeDesc {
                node_id: 0,
                name: "mmnb".to_string(),
                op_type: "MatMulNBits".to_string(),
                domain: "com.microsoft".to_string(),
                since_version: 1,
                compile_shape_safety: crate::registry::CompileShapeSafety::Shapeless,
                ints,
                floats: HashMap::new(),
                int_arrays: HashMap::new(),
                float_arrays: HashMap::new(),
                strings: HashMap::new(),
                string_arrays: HashMap::new(),
                tensors: HashMap::new(),
                inputs: vec![inter_ref("a"), b_ref, s_ref],
                outputs: vec![out_ref("y")],
                subgraphs: Vec::new(),
                qdq: None,
                lut4: None,
                packed_weight: None,
                gdn_updates_cols: None,
            };
            matmulnbits_op(&mut ctx, &node).unwrap();
            assert!(matches!(
                ctx.take_path_mark(),
                Some(crate::trace::PathMark::Fast("mlx_nax_std_int4_matmul"))
            ));
            let y = ctx.resolve(&inter_ref("y")).unwrap();
            let y_f32 = ctx.astype(y, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            let val = unsafe {
                assert_eq!(mlx::mlx_array_eval(y_f32), 0);
                *mlx::mlx_array_data_float32(y_f32)
            };
            let fixups = crate::ops::packed_matmul::nax_prescale_fixup_count(stream.as_raw());
            (val, fixups)
        };

        // 1. Default (env unset, no session override) with |s| <= 1.0 & sub-tolerance bound ->
        //    prescale fast path executes with 0 fixups => -0.015625 (-1/64).
        let (v_default, f_default) = run_case(0.25, 0x3BFF, None, None, true, true);
        assert!(
            (v_default - (-0.015625)).abs() <= 1e-4 && f_default == 0,
            "default NAX MatMulNBits must dispatch PRESCALE=true for |s| <= 1.0 (expected -0.015625 with 0 fixups, got {v_default}, fixups={f_default})"
        );

        // 2. Env opt-out (ONNXRUNTIME_EP_MLX_NAX_PRESCALE=0) -> exact FP32 post-scale => 0.0.
        let (v_env_off, f_env_off) = run_case(0.25, 0x3BFF, Some("0"), None, true, true);
        assert_eq!(
            (v_env_off, f_env_off),
            (0.0, 0),
            "ONNXRUNTIME_EP_MLX_NAX_PRESCALE=0 must use exact FP32 post-scale"
        );

        // 3. Session option ep.mlx.nax_prescale=0 overrides truthy env -> exact FP32 post-scale => 0.0.
        let (v_session_off, f_session_off) =
            run_case(0.25, 0x3BFF, Some("1"), Some(false), true, true);
        assert_eq!(
            (v_session_off, f_session_off),
            (0.0, 0),
            "ep.mlx.nax_prescale=0 must override env and use exact FP32 post-scale"
        );

        // 4. Session option ep.mlx.nax_prescale=1 overrides falsy env -> prescale => -0.015625.
        let (v_session_on, f_session_on) =
            run_case(0.25, 0x3BFF, Some("0"), Some(true), true, true);
        assert!(
            (v_session_on - (-0.015625)).abs() <= 1e-4 && f_session_on == 0,
            "ep.mlx.nax_prescale=1 must override falsy env (got {v_session_on}, fixups={f_session_on})"
        );

        // 5. Default-on with |s| > 1.0 (0x3FFF = 1.9990234375) must stay on exact FP32 post-scale.
        let (v_gt_one, f_gt_one) = run_case(0.25, 0x3FFF, None, None, true, true);
        assert_eq!(
            (v_gt_one, f_gt_one),
            (0.0, 0),
            "|s| > 1.0 must stay on exact FP32 post-scale even when prescale is enabled"
        );

        // 6. Dual (w, s) immutability guard: unowned/mutable weight OR unowned/mutable scale
        //    must reject prescaling and stay on exact FP32 post-scale (0.0, 0 fixups).
        let (v_unowned_w, f_unowned_w) = run_case(0.25, 0x3BFF, None, None, false, true);
        assert_eq!(
            (v_unowned_w, f_unowned_w),
            (0.0, 0),
            "unowned/mutable weight must fall back to exact FP32 post-scale"
        );
        let (v_unowned_s, f_unowned_s) = run_case(0.25, 0x3BFF, None, None, true, false);
        assert_eq!(
            (v_unowned_s, f_unowned_s),
            (0.0, 0),
            "unowned/mutable scale must fall back to exact FP32 post-scale"
        );

        // 7. Large cancellation (x_mag = 32768.0, unguarded drift = -2048.0): sound Higham
        //    error-bound certificate must trigger selective fixup (fixup_cnt > 0) and recover
        //    exact 0.0 even under default-on prescale!
        let (v_large_cancel, f_large_cancel) = run_case(32768.0, 0x3BFF, None, None, true, true);
        assert_eq!(
            v_large_cancel, 0.0,
            "error-bounded prescale must recover exact 0.0 on large cancellation (got {v_large_cancel})"
        );
        assert!(
            f_large_cancel > 0,
            "large cancellation must trigger selective exact fixup (got fixup_cnt={f_large_cancel})"
        );
    }

    #[test]
    fn nax_prescale_fp16_overflow_and_cancellation_opt_out_recovers_exact() {
        use super::{NodeDesc, Src, TranslationContext, matmulnbits_op, mlx};
        use crate::engine::{InitData, OutRef, Plan, TensorRef};
        use crate::host_bytes::HostBytes;
        use crate::mlx::{Array, Stream};
        use std::collections::HashMap;
        use std::sync::Arc;

        const FLOAT16: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;

        let stream = Stream::new_default_gpu();
        {
            let mut probe_plan = Plan::new(Vec::new());
            let probe_ctx = TranslationContext::new(
                &mut probe_plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            if !crate::ops::packed_matmul::supports_nax_matmul(&probe_ctx) {
                return;
            }
        }

        // Scales <= 1.0f16 with w = [3, -1] (int4 codes [11, 7], packed into low/high nibbles of
        // byte 0 as 0x7B; all other weights 8 => 0):
        //   - s = 1365 / 2048 = 0.66650390625 (0x3955): half(3 * s) rounds UP to 2.0.
        //   - s = 1366 / 2048 = 0.6669921875  (0x3956): half(3 * s) rounds DOWN to 2.0.
        let (m, k, n_dim, block) = (8i32, 1024i32, 64i32, 32i32);
        let n_blocks = (k / block) as usize;
        let bytes_per_block = (block / 2) as usize;
        let scale_up_bits = half::f16::from_f32(1365.0 / 2048.0).to_bits();
        let scale_down_bits = half::f16::from_f32(1366.0 / 2048.0).to_bits();
        assert_eq!(scale_up_bits, 0x3955);
        assert_eq!(scale_down_bits, 0x3956);

        let mut w_bytes = vec![0x88u8; n_dim as usize * n_blocks * bytes_per_block];
        for row in 0..n_dim as usize {
            w_bytes[row * n_blocks * bytes_per_block] = 0x7B; // lane 0 = 11 (+3), lane 1 = 7 (-1)
        }

        let run = |scale_bits: u16, x0: f32, x1: f32, session_override: Option<bool>| -> f32 {
            let _fixup_lock = crate::ops::packed_matmul::FIXUP_COUNTER_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let _unset = EnvGuard::remove("ONNXRUNTIME_EP_MLX_NAX_PRESCALE");
            let mut plan = Plan::new(Vec::new());
            plan.nax_prescale_override = session_override;
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            ctx.set_trace_enabled_for_test(true);

            let mut x_bits = vec![0u16; (m * k) as usize];
            let x0_h = half::f16::from_f32(x0).to_bits();
            let x1_h = half::f16::from_f32(x1).to_bits();
            for row in 0..m as usize {
                x_bits[row * k as usize] = x0_h;
                x_bits[row * k as usize + 1] = x1_h;
            }
            let out_ref = |name: &str| OutRef {
                name: name.to_string(),
                external: false,
                ctx_index: 0,
                otype: FLOAT16,
            };
            let inter_ref = |name: &str| TensorRef {
                name: name.to_string(),
                source: Src::Intermediate,
                ctx_index: 0,
                constant: false,
                shape_const: false,
                init: None,
            };
            let x_arr = ctx.keep(Array::from_data(
                x_bits.as_ptr().cast(),
                &[m, k],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            ctx.bind(&out_ref("a"), x_arr);

            let w_owned = Arc::new(HostBytes::from(w_bytes.clone()));
            let b_ref = TensorRef {
                name: "b".to_string(),
                source: Src::Initializer,
                ctx_index: 0,
                constant: true,
                shape_const: false,
                init: Some(InitData {
                    data: w_owned.as_ptr().cast(),
                    shape: vec![i64::from(n_dim), n_blocks as i64, bytes_per_block as i64],
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                    count: w_bytes.len(),
                    owned: Some(w_owned),
                }),
            };

            let count = n_dim as usize * n_blocks;
            let mut s_raw = Vec::with_capacity(count * 2);
            for _ in 0..count {
                s_raw.extend_from_slice(&scale_bits.to_ne_bytes());
            }
            let s_owned = Arc::new(HostBytes::from(s_raw));
            let s_ref = TensorRef {
                name: "scales".to_string(),
                source: Src::Initializer,
                ctx_index: 0,
                constant: true,
                shape_const: false,
                init: Some(InitData {
                    data: s_owned.as_ptr().cast(),
                    shape: vec![i64::from(n_dim), n_blocks as i64],
                    dtype: FLOAT16,
                    count,
                    owned: Some(s_owned),
                }),
            };

            let mut ints = HashMap::new();
            ints.insert("K".to_string(), i64::from(k));
            ints.insert("N".to_string(), i64::from(n_dim));
            ints.insert("bits".to_string(), 4);
            ints.insert("block_size".to_string(), i64::from(block));
            let node = NodeDesc {
                node_id: 0,
                name: "mmnb".to_string(),
                op_type: "MatMulNBits".to_string(),
                domain: "com.microsoft".to_string(),
                since_version: 1,
                compile_shape_safety: crate::registry::CompileShapeSafety::Shapeless,
                ints,
                floats: HashMap::new(),
                int_arrays: HashMap::new(),
                float_arrays: HashMap::new(),
                strings: HashMap::new(),
                string_arrays: HashMap::new(),
                tensors: HashMap::new(),
                inputs: vec![inter_ref("a"), b_ref, s_ref],
                outputs: vec![out_ref("y")],
                subgraphs: Vec::new(),
                qdq: None,
                lut4: None,
                packed_weight: None,
                gdn_updates_cols: None,
            };
            matmulnbits_op(&mut ctx, &node).unwrap();
            assert!(matches!(
                ctx.take_path_mark(),
                Some(crate::trace::PathMark::Fast("mlx_nax_std_int4_matmul"))
            ));
            let y = ctx.resolve(&inter_ref("y")).unwrap();
            let y_f32 = ctx.astype(y, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            unsafe {
                assert_eq!(mlx::mlx_array_eval(y_f32), 0);
                *mlx::mlx_array_data_float32(y_f32)
            }
        };

        // 1. Positive FP16-boundary overflow case: s=1365/2048, w=[3,-1], x=[32768, 2].
        //    Exact FP32 post-scale: (3*32768 - 2)*s = 65518.668 -> finite 65504.0f16.
        //    Unguarded prescale would give 65534.667 -> +Inf; epilogue guard (|v| >= 64000)
        //    recomputes exact FP32 post-scale so default NAX prescale matches 65504.0.
        let v_ovf_default = run(scale_up_bits, 32768.0, 2.0, None);
        assert_eq!(
            v_ovf_default, 65504.0,
            "guarded NAX prescale must preserve finite 65504.0 at +FP16 boundary (got {v_ovf_default})"
        );
        let v_ovf_exact = run(scale_up_bits, 32768.0, 2.0, Some(false));
        assert_eq!(
            v_ovf_exact, 65504.0,
            "ep.mlx.nax_prescale=0 must produce exact finite 65504.0 (got {v_ovf_exact})"
        );

        // 2. Negative FP16-boundary overflow case: x=[-32768, -2] -> exact finite -65504.0.
        let v_neg_ovf_default = run(scale_up_bits, -32768.0, -2.0, None);
        assert_eq!(
            v_neg_ovf_default, -65504.0,
            "guarded NAX prescale must preserve finite -65504.0 at -FP16 boundary (got {v_neg_ovf_default})"
        );

        // 3. Reverse FP16-boundary case: s=1366/2048, w=[3,-1], x=[32768, 24].
        //    Exact FP32 post-scale: (3*32768 - 24)*s = 65551.992 -> +Inf in FP16.
        //    Unguarded prescale would round down to 65519.992 -> finite 65504.0; epilogue guard
        //    recomputes exact FP32 post-scale so default NAX prescale preserves +Inf.
        let v_rev_default = run(scale_down_bits, 32768.0, 24.0, None);
        assert!(
            v_rev_default.is_infinite() && v_rev_default.is_sign_positive(),
            "guarded NAX prescale must preserve +Inf at reverse FP16 boundary (got {v_rev_default})"
        );
        let v_rev_exact = run(scale_down_bits, 32768.0, 24.0, Some(false));
        assert!(
            v_rev_exact.is_infinite() && v_rev_exact.is_sign_positive(),
            "ep.mlx.nax_prescale=0 must produce +Inf at reverse FP16 boundary (got {v_rev_exact})"
        );

        // 4. Cancellation case at s=1365/2048: w=[3,-1], x=[1, 3].
        //    Exact FP32 post-scale: (3*1 - 3)*s = 0.0.
        //    Prescaled fast path (|v| << 64000): half(3*s)*1 - s*3 = 2.0 - 1.99951171875 = +1/2048.
        let v_cancel_default = run(scale_up_bits, 1.0, 3.0, None);
        assert!(
            (v_cancel_default - (1.0 / 2048.0)).abs() <= 1e-6,
            "default NAX prescale expected +1/2048 cancellation drift, got {v_cancel_default}"
        );
        let v_cancel_exact = run(scale_up_bits, 1.0, 3.0, Some(false));
        assert_eq!(
            v_cancel_exact, 0.0,
            "ep.mlx.nax_prescale=0 must recover exact 0.0 on cancellation (got {v_cancel_exact})"
        );
    }

    #[test]
    fn nax_prescale_soundness_cancellation_hidden_overflow_and_nonfinite() {
        use super::{NodeDesc, Src, TranslationContext, matmulnbits_op, mlx};
        use crate::engine::{InitData, OutRef, Plan, TensorRef};
        use crate::host_bytes::HostBytes;
        use crate::mlx::{Array, Stream};
        use std::collections::HashMap;
        use std::sync::Arc;

        const FLOAT16: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;

        let stream = Stream::new_default_gpu();
        {
            let mut probe_plan = Plan::new(Vec::new());
            let probe_ctx = TranslationContext::new(
                &mut probe_plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            if !crate::ops::packed_matmul::supports_nax_matmul(&probe_ctx) {
                return;
            }
        }

        // Reviewer counterexample: cancellation-hidden FP16 overflow where unguarded prescale
        // produces a finite value WELL BELOW 64000 (v_pre ~= 57344), while exact FP32 post-scale
        // overflows FP16 (+65535.984 -> +Inf). Tested on BOTH standard-N (std_int4_ks8p_m8) and
        // large-N (std_int4_ks8_k16_v2_m8, N=32768) schedules.
        //   K=4096 (128 groups of 32), s = 0x3BFF = 2047/2048:
        //   - Groups 0..16:  q=15 (+7), x=+32768  (exact=+117383168, unguarded prescale err=-8192)
        //   - Groups 16..127: q=9 (+1), x=-32768  (exact=-116335104, prescale err=0)
        //   - Group 127: 29 lanes q=9 x=-32768, 1 lane q=9 x=-32736, 2 lanes q=8 (0)
        //     -> exact sum = +(2*32768 + 32) * (2047/2048) = +65535.984 -> +Inf in FP16
        //     -> unguarded prescale = +65535.984 - 8192 = +57343.984 (finite, < 64000!).
        let k = 4096i32;
        let block = 32i32;
        let n_blocks = (k / block) as usize;
        let bytes_per_block = (block / 2) as usize;

        for &n_dim in &[64i32, 32768i32] {
            let m = 8i32;
            let mut w_bytes = vec![0u8; n_dim as usize * n_blocks * bytes_per_block];
            for row in 0..n_dim as usize {
                for blk in 0..n_blocks {
                    let base = (row * n_blocks + blk) * bytes_per_block;
                    if blk < 16 {
                        w_bytes[base..base + bytes_per_block].fill(0xFF);
                    } else if blk < 127 {
                        w_bytes[base..base + bytes_per_block].fill(0x99);
                    } else {
                        w_bytes[base..base + bytes_per_block].fill(0x99);
                        // Lanes 30 and 31 (last byte of group 127) -> q = 8 (weight 0).
                        w_bytes[base + bytes_per_block - 1] = 0x88;
                    }
                }
            }
            let count = n_dim as usize * n_blocks;
            let mut s_raw = Vec::with_capacity(count * 2);
            for _ in 0..count {
                s_raw.extend_from_slice(&0x3BFFu16.to_ne_bytes());
            }
            let w_owned = Arc::new(HostBytes::from(w_bytes));
            let s_owned = Arc::new(HostBytes::from(s_raw));

            let run_with_sign_and_special = |sign: f32,
                                             special_lane0: Option<f32>,
                                             session_override: Option<bool>|
             -> (f32, u32) {
                let _fixup_lock = crate::ops::packed_matmul::FIXUP_COUNTER_LOCK
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let _unset = EnvGuard::remove("ONNXRUNTIME_EP_MLX_NAX_PRESCALE");
                crate::ops::packed_matmul::nax_prescale_fixup_count_reset(stream.as_raw());
                let mut plan = Plan::new(Vec::new());
                plan.nax_prescale_override = session_override;
                let mut ctx = TranslationContext::new(
                    &mut plan,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                );
                let mut x_bits = vec![0u16; (m * k) as usize];
                let pos_x = half::f16::from_f32(sign * 32768.0).to_bits();
                let neg_x = half::f16::from_f32(-sign * 32768.0).to_bits();
                let adj_x = half::f16::from_f32(-sign * 32736.0).to_bits();
                for row in 0..m as usize {
                    for col in 0..k as usize {
                        x_bits[row * k as usize + col] = if col < 16 * 32 {
                            pos_x
                        } else if col == 127 * 32 + 29 {
                            adj_x
                        } else {
                            neg_x
                        };
                    }
                    if let Some(sp) = special_lane0 {
                        x_bits[row * k as usize] = half::f16::from_f32(sp).to_bits();
                    }
                }
                let out_ref = |name: &str| OutRef {
                    name: name.to_string(),
                    external: false,
                    ctx_index: 0,
                    otype: FLOAT16,
                };
                let inter_ref = |name: &str| TensorRef {
                    name: name.to_string(),
                    source: Src::Intermediate,
                    ctx_index: 0,
                    constant: false,
                    shape_const: false,
                    init: None,
                };
                let x_arr = ctx.keep(Array::from_data(
                    x_bits.as_ptr().cast(),
                    &[m, k],
                    mlx::mlx_dtype__MLX_FLOAT16,
                ));
                ctx.bind(&out_ref("a"), x_arr);
                let b_ref = TensorRef {
                    name: "b".to_string(),
                    source: Src::Initializer,
                    ctx_index: 0,
                    constant: true,
                    shape_const: false,
                    init: Some(InitData {
                        data: w_owned.as_ptr().cast(),
                        shape: vec![i64::from(n_dim), n_blocks as i64, bytes_per_block as i64],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                        count: w_owned.len(),
                        owned: Some(w_owned.clone()),
                    }),
                };
                let s_ref = TensorRef {
                    name: "scales".to_string(),
                    source: Src::Initializer,
                    ctx_index: 0,
                    constant: true,
                    shape_const: false,
                    init: Some(InitData {
                        data: s_owned.as_ptr().cast(),
                        shape: vec![i64::from(n_dim), n_blocks as i64],
                        dtype: FLOAT16,
                        count,
                        owned: Some(s_owned.clone()),
                    }),
                };
                let mut ints = HashMap::new();
                ints.insert("K".to_string(), i64::from(k));
                ints.insert("N".to_string(), i64::from(n_dim));
                ints.insert("bits".to_string(), 4);
                ints.insert("block_size".to_string(), i64::from(block));
                let node = NodeDesc {
                    node_id: 0,
                    name: "mmnb".to_string(),
                    op_type: "MatMulNBits".to_string(),
                    domain: "com.microsoft".to_string(),
                    since_version: 1,
                    compile_shape_safety: crate::registry::CompileShapeSafety::Shapeless,
                    ints,
                    floats: HashMap::new(),
                    int_arrays: HashMap::new(),
                    float_arrays: HashMap::new(),
                    strings: HashMap::new(),
                    string_arrays: HashMap::new(),
                    tensors: HashMap::new(),
                    inputs: vec![inter_ref("a"), b_ref, s_ref],
                    outputs: vec![out_ref("y")],
                    subgraphs: Vec::new(),
                    qdq: None,
                    lut4: None,
                    packed_weight: None,
                    gdn_updates_cols: None,
                };
                matmulnbits_op(&mut ctx, &node).unwrap();
                let y = ctx.resolve(&inter_ref("y")).unwrap();
                let y_f32 = ctx.astype(y, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                let val = unsafe {
                    assert_eq!(mlx::mlx_array_eval(y_f32), 0);
                    *mlx::mlx_array_data_float32(y_f32)
                };
                let fixups = crate::ops::packed_matmul::nax_prescale_fixup_count(stream.as_raw());
                (val, fixups)
            };

            // Positive cancellation-hidden overflow: must recover +Inf with fixup_cnt > 0.
            let (vp_on, fp_on) = run_with_sign_and_special(1.0, None, None);
            let (vp_off, _) = run_with_sign_and_special(1.0, None, Some(false));
            assert!(
                vp_off.is_infinite() && vp_off.is_sign_positive(),
                "N={n_dim} exact ref expected +Inf, got {vp_off}"
            );
            assert!(
                vp_on.is_infinite() && vp_on.is_sign_positive() && fp_on > 0,
                "N={n_dim} cancellation-hidden +Inf failed: got {vp_on}, fixups={fp_on}"
            );

            // Negative cancellation-hidden overflow: must recover -Inf with fixup_cnt > 0.
            let (vn_on, fn_on) = run_with_sign_and_special(-1.0, None, None);
            assert!(
                vn_on.is_infinite() && vn_on.is_sign_negative() && fn_on > 0,
                "N={n_dim} cancellation-hidden -Inf failed: got {vn_on}, fixups={fn_on}"
            );

            // Non-finite activations (NaN, +Inf, -Inf) on N=64.
            if n_dim == 64 {
                let (v_nan, f_nan) = run_with_sign_and_special(1.0, Some(f32::NAN), None);
                assert!(
                    v_nan.is_nan() && f_nan > 0,
                    "NaN activation must trigger fixup and preserve NaN (got {v_nan}, fixups={f_nan})"
                );
                let (v_pinf, f_pinf) = run_with_sign_and_special(1.0, Some(f32::INFINITY), None);
                assert!(
                    v_pinf.is_infinite() && v_pinf.is_sign_positive() && f_pinf > 0,
                    "+Inf activation must trigger fixup and preserve +Inf (got {v_pinf}, fixups={f_pinf})"
                );
                let (v_ninf, f_ninf) =
                    run_with_sign_and_special(1.0, Some(f32::NEG_INFINITY), None);
                assert!(
                    v_ninf.is_infinite() && v_ninf.is_sign_negative() && f_ninf > 0,
                    "-Inf activation must trigger fixup and preserve -Inf (got {v_ninf}, fixups={f_ninf})"
                );
            }
        }
    }

    #[test]
    fn nax_prescale_split_k_replay_matches_postscale_at_fp16_overflow_boundary() {
        use crate::engine::{Plan, TranslationContext};
        use crate::mlx::{Array, Stream};
        use crate::ops::packed_matmul as packed;
        use crate::sys::mlx;
        const M: i32 = 8;
        const K: i32 = 2560;
        const N: i32 = 64;
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !packed::supports_nax_matmul(&ctx) {
            return;
        }
        let f16 = |v| half::f16::from_f32(v).to_bits();
        let mut a = vec![0u16; (M * K) as usize];
        for (r, row) in a.as_chunks_mut::<{ K as usize }>().0.iter_mut().enumerate() {
            row[..32].fill(f16(65504.0));
            row[32] = f16(65504.0);
            row[33] = f16(if r % 2 == 0 { 15.75 } else { 16.0 });
            row[256..288].fill(f16(-65504.0));
        }
        let mut w = vec![0x8888_8888u32; (N * K / 8) as usize];
        for row in w.as_chunks_mut::<{ (K / 8) as usize }>().0 {
            row[..4].fill(0xCCCC_CCCC);
            row[4..8].fill(0x9999_9999);
            row[32..36].fill(0xCCCC_CCCC);
        }
        let s = vec![f16(1.0); (N * K / 32) as usize];
        let a = ctx.keep(Array::from_data(
            a.as_ptr().cast(),
            &[M, K],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let w = ctx.keep(Array::from_data(
            w.as_ptr().cast(),
            &[N, K / 8],
            mlx::mlx_dtype__MLX_UINT32,
        ));
        let s = ctx.keep(Array::from_data(
            s.as_ptr().cast(),
            &[N, K / 32],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        let cw = ctx.keep(packed::nax_compute_weight_err(&ctx, w, s, 8).unwrap());
        let _counter = packed::FIXUP_COUNTER_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        packed::nax_prescale_fixup_count_reset(stream.as_raw());
        let run = |ctx: &mut TranslationContext, prescale: bool| {
            let result =
                packed::nax_std_int4_matmul(ctx, a, w, s, N, K, prescale, prescale.then_some(cw))
                    .unwrap();
            let out = ctx.astype(result, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            unsafe {
                assert_eq!(mlx::mlx_array_eval(out), 0);
                std::slice::from_raw_parts(mlx::mlx_array_data_float32(out), (M * N) as usize)
                    .to_vec()
            }
        };
        let reference = run(&mut ctx, false);
        for (r, row) in reference.as_chunks::<{ N as usize }>().0.iter().enumerate() {
            let expected = if r % 2 == 0 { 65504.0 } else { f32::INFINITY };
            assert!(
                row.iter().all(|&value| value == expected),
                "post-scale row {r}: {}",
                row[0]
            );
        }
        assert_eq!(run(&mut ctx, true), reference);
        assert_eq!(
            packed::nax_prescale_fixup_count(stream.as_raw()),
            (M * N) as u32
        );
    }

    #[test]
    fn nax_prescale_ci_occupancy_and_m5_speedup_guard() {
        use super::{TranslationContext, mlx};
        use crate::engine::Plan;
        use crate::mlx::{Array, Stream};
        use std::time::Instant;

        let stream = Stream::new_default_gpu();
        {
            let mut probe_plan = Plan::new(Vec::new());
            let probe_ctx = TranslationContext::new(
                &mut probe_plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            if !crate::ops::packed_matmul::supports_nax_matmul(&probe_ctx) {
                return;
            }
        }

        // 1. Permanent CI occupancy & threadgroup-memory guard for all 14 PRESCALE=true variants
        //    (decode m8/bm8 and prefill m16/bm32). Guards against register spills or threadgroup
        //    memory bloat collapsing M5 occupancy.
        let variant_names = [
            "std_int4_ks8p_m8",
            "std_int4_ks8_k16_v2_m8",
            "qmoe_fc1_bm8",
            "qmoe_fc2_bm8",
            "mhc_down_act_m8",
            "mhc_up_premix_m8",
            "moe_pre_m8",
            "std_int4_ks8p_m16",
            "std_int4_ks8_k16_v2_m16",
            "qmoe_fc1_bm32",
            "qmoe_fc2_bm32",
            "mhc_down_act_m16",
            "mhc_up_premix_m16",
            "moe_pre_m16",
        ];
        for (variant, name) in variant_names.iter().enumerate() {
            let (max_threads, simd_width, tg_mem_bytes) =
                crate::ops::packed_matmul::nax_prescale_occupancy_probe(
                    variant as i32,
                    stream.as_raw(),
                )
                .unwrap_or_else(|e| panic!("occupancy probe {name} failed: {e}"));
            eprintln!(
                "nax_prescale occupancy[{name}]: max_threads={max_threads} simd_width={simd_width} tg_mem_bytes={tg_mem_bytes}"
            );
            assert_eq!(simd_width, 32, "{name}: expected simd_width == 32");
            assert!(
                max_threads >= 512,
                "{name}: occupancy regression! maxTotalThreadsPerThreadgroup={max_threads} < 512"
            );
            assert!(
                tg_mem_bytes <= 32768,
                "{name}: threadgroup memory regression! tg_mem_bytes={tg_mem_bytes} > 32768"
            );
        }

        // 2. Realistic Qwen3.8-27B decode distribution check: zero fixups, tight accuracy vs
        //    exact FP32 post-scale, and positive M5 latency gain (cached c_w).
        let mut seed = 0x5eed_cafe_1234_5678u64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };

        for &(label, m, k, n_dim) in &[
            ("qwen38_gate_up_m8", 8i32, 5120i32, 12288i32),
            ("qwen38_down_proj_m8", 8i32, 17408i32, 5120i32),
        ] {
            let groups = (k / 32) as usize;
            let a_u16: Vec<u16> = (0..(m * k) as usize)
                .map(|_| {
                    let u = ((next_u32(&mut seed) % 2001) as f32 - 1000.0) / 1000.0;
                    half::f16::from_f32(u * 0.6).to_bits()
                })
                .collect();
            let w_u32: Vec<u32> = (0..(n_dim as usize) * (k as usize / 8))
                .map(|_| next_u32(&mut seed))
                .collect();
            // Realistic Qwen3.8/Qwen4 INT4 scales in [0.002, 0.04], including non-exact FP16 bits.
            let s_u16: Vec<u16> = (0..(n_dim as usize) * groups)
                .map(|_| {
                    let v = 0.002 + ((next_u32(&mut seed) % 380) as f32) * 1e-4;
                    half::f16::from_f32(v).to_bits()
                })
                .collect();

            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let a_arr = ctx.keep(Array::from_data(
                a_u16.as_ptr().cast(),
                &[m, k],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let w_arr = ctx.keep(Array::from_data(
                w_u32.as_ptr().cast(),
                &[n_dim, k / 8],
                mlx::mlx_dtype__MLX_UINT32,
            ));
            let s_arr = ctx.keep(Array::from_data(
                s_u16.as_ptr().cast(),
                &[n_dim, groups as i32],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let cw_owned =
                crate::ops::packed_matmul::nax_compute_weight_err(&ctx, w_arr, s_arr, 8).unwrap();
            let cw_arr = ctx.keep(cw_owned);
            unsafe {
                assert_eq!(mlx::mlx_array_eval(cw_arr), 0);
            }

            // Parity & zero-fixup check.
            let _fixup_lock = crate::ops::packed_matmul::FIXUP_COUNTER_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            crate::ops::packed_matmul::nax_prescale_fixup_count_reset(stream.as_raw());
            let y_on = crate::ops::packed_matmul::nax_std_int4_matmul(
                &mut ctx,
                a_arr,
                w_arr,
                s_arr,
                n_dim,
                k,
                true,
                Some(cw_arr),
            )
            .unwrap();
            let y_off = crate::ops::packed_matmul::nax_std_int4_matmul(
                &mut ctx, a_arr, w_arr, s_arr, n_dim, k, false, None,
            )
            .unwrap();
            let y_on_f32 = ctx.astype(y_on, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            let y_off_f32 = ctx.astype(y_off, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            let total = (m * n_dim) as usize;
            let mut max_abs = 0.0f32;
            unsafe {
                assert_eq!(mlx::mlx_array_eval(y_on_f32), 0);
                assert_eq!(mlx::mlx_array_eval(y_off_f32), 0);
                let p_on = std::slice::from_raw_parts(mlx::mlx_array_data_float32(y_on_f32), total);
                let p_off =
                    std::slice::from_raw_parts(mlx::mlx_array_data_float32(y_off_f32), total);
                for i in 0..total {
                    let d = (p_on[i] - p_off[i]).abs();
                    if d > max_abs {
                        max_abs = d;
                    }
                }
            }
            let fixups = crate::ops::packed_matmul::nax_prescale_fixup_count(stream.as_raw());
            assert_eq!(
                fixups, 0,
                "{label}: expected 0 fixups on realistic Qwen3.8/Qwen4 distribution, got {fixups}"
            );
            assert!(
                max_abs <= 0.05,
                "{label}: prescale vs post-scale max_abs={max_abs} exceeded 0.05"
            );

            // Warmup & paired latency check (best of 5 batches of 20 dispatches).
            let bench = |ctx: &mut TranslationContext, prescale: bool| -> f64 {
                let cw = if prescale { Some(cw_arr) } else { None };
                for _ in 0..3 {
                    let y = crate::ops::packed_matmul::nax_std_int4_matmul(
                        ctx, a_arr, w_arr, s_arr, n_dim, k, prescale, cw,
                    )
                    .unwrap();
                    unsafe {
                        assert_eq!(mlx::mlx_array_eval(y), 0);
                    }
                }
                let mut best_ms = f64::INFINITY;
                for _ in 0..5 {
                    let mut outs = crate::mlx::VectorArray::new();
                    let t0 = Instant::now();
                    for _ in 0..20 {
                        let y = crate::ops::packed_matmul::nax_std_int4_matmul(
                            ctx, a_arr, w_arr, s_arr, n_dim, k, prescale, cw,
                        )
                        .unwrap();
                        outs.append(y);
                    }
                    unsafe {
                        assert_eq!(mlx::mlx_eval(outs.as_raw()), 0);
                    }
                    best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1000.0 / 20.0);
                }
                best_ms
            };
            let ms_off = bench(&mut ctx, false);
            let ms_on = bench(&mut ctx, true);
            eprintln!(
                "nax_prescale M5 bench[{label}]: postscale={ms_off:.3} ms prescale={ms_on:.3} ms speedup={:.2}x max_abs={max_abs:.5} fixups={fixups}",
                ms_off / ms_on
            );
            // Guard against severe prescale regression (must never be slower than post-scale).
            assert!(
                ms_on <= ms_off * 1.05,
                "{label}: prescale ({ms_on:.3} ms) regressed vs postscale ({ms_off:.3} ms)"
            );
        }
    }
}
