//! Always-available `com.ort.mlx::PackedInt4MatMul` custom op handler and Metal 4.0 NAX bridge.
//!
//! On Apple M5+ (Metal 4.0 NAX), dispatches directly to embedded NAX split-K decode (`1 <= M <= 16`)
//! and cooperative-tensor prefill (`M > 16`) kernels with zero weight repacking.
//! On M1–M4 GPUs without Metal 4.0 NAX, constant packed weights/scales are unpacked once on the host
//! into `plan.cache` (`Class::Weights`) and executed via `mlx::quantized_matmul` so `PackedInt4MatMul`
//! graphs run with zero per-call repacking on all Apple Silicon Macs.

use std::ffi::{CStr, c_char, c_int, c_void};

use crate::engine::{MlxError, NodeDesc, TensorRef, TranslationContext};
use crate::mlx::Array;
use crate::packed_schema::{DOMAIN, FP16, OP, UINT32};
use crate::registry::{
    ClaimResult, CompileShapeSafety, K_ANY_OPSET, NodeView, OpRegistration, OpRegistry,
    SemanticState,
};
use crate::sys::mlx;
use crate::{deny, require};

unsafe extern "C" {
    fn onnxrt_mlx_array_is_aligned(a: mlx::mlx_array, alignment: usize) -> c_int;
    fn onnxrt_mlx_copy_to_aligned(
        result: *mut mlx::mlx_array,
        src: mlx::mlx_array,
        alignment: usize,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_supports_nax_matmul(stream: mlx::mlx_stream) -> c_int;
    fn onnxrt_mlx_nax_compute_weight_err(
        result: *mut mlx::mlx_array,
        w: mlx::mlx_array,
        s: mlx::mlx_array,
        k_split: u32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    #[cfg(test)]
    fn onnxrt_mlx_nax_prescale_fixup_count(stream: mlx::mlx_stream) -> u32;
    #[cfg(test)]
    fn onnxrt_mlx_nax_prescale_fixup_count_reset(stream: mlx::mlx_stream);
    #[cfg(test)]
    fn onnxrt_mlx_nax_prescale_occupancy_probe(
        out_max_threads: *mut u32,
        out_simd_width: *mut u32,
        out_tg_mem_bytes: *mut u32,
        variant: c_int,
        stream: mlx::mlx_stream,
    ) -> c_int;
    fn onnxrt_mlx_nax_std_int4_matmul(
        result: *mut mlx::mlx_array,
        a: mlx::mlx_array,
        w: mlx::mlx_array,
        s: mlx::mlx_array,
        n: c_int,
        k: c_int,
        prescale: c_int,
        c_w: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_nax_packed_matmul(
        result: *mut mlx::mlx_array,
        a: mlx::mlx_array,
        w: mlx::mlx_array,
        s: mlx::mlx_array,
        n: c_int,
        k: c_int,
        is_int3: c_int,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_nax_qwen4_qmoe(
        result: *mut mlx::mlx_array,
        x: mlx::mlx_array,
        router: mlx::mlx_array,
        fc1_w: mlx::mlx_array,
        fc1_s: mlx::mlx_array,
        fc2_w: mlx::mlx_array,
        fc2_s: mlx::mlx_array,
        fc1_prescale: c_int,
        fc2_prescale: c_int,
        fc1_cw: mlx::mlx_array,
        fc2_cw: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
}

pub(crate) fn array_is_aligned(a: mlx::mlx_array, alignment: usize) -> bool {
    unsafe { onnxrt_mlx_array_is_aligned(a, alignment) != 0 }
}

pub(crate) fn copy_to_aligned(
    ctx: &TranslationContext,
    a: mlx::mlx_array,
    alignment: usize,
) -> Result<Array, MlxError> {
    let mut raw = unsafe { mlx::mlx_array_new() };
    let mut error = [0 as c_char; 256];
    let rc = unsafe {
        onnxrt_mlx_copy_to_aligned(
            &mut raw,
            a,
            alignment,
            ctx.stream(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    let out = Array::from_raw(raw);
    if rc != 0 {
        let detail = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        return Err(format!("aligned weight copy failed: {detail}"));
    }
    Ok(out)
}

pub(crate) fn supports_nax_matmul(ctx: &TranslationContext) -> bool {
    unsafe { onnxrt_mlx_supports_nax_matmul(ctx.stream()) != 0 }
}

pub(crate) fn nax_compute_weight_err(
    ctx: &TranslationContext,
    w: mlx::mlx_array,
    s: mlx::mlx_array,
    k_split: u32,
) -> Result<Array, MlxError> {
    let mut raw = unsafe { mlx::mlx_array_new() };
    let mut error = [0 as c_char; 256];
    let rc = unsafe {
        onnxrt_mlx_nax_compute_weight_err(
            &mut raw,
            w,
            s,
            k_split,
            ctx.stream(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    let out = Array::from_raw(raw);
    if rc != 0 {
        let detail = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        return Err(format!("NAX prescale weight error bound failed: {detail}"));
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) static FIXUP_COUNTER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn nax_prescale_fixup_count(stream: mlx::mlx_stream) -> u32 {
    unsafe { onnxrt_mlx_nax_prescale_fixup_count(stream) }
}

#[cfg(test)]
pub(crate) fn nax_prescale_fixup_count_reset(stream: mlx::mlx_stream) {
    unsafe { onnxrt_mlx_nax_prescale_fixup_count_reset(stream) }
}

#[cfg(test)]
pub(crate) fn nax_prescale_occupancy_probe(
    variant: i32,
    stream: mlx::mlx_stream,
) -> Result<(u32, u32, u32), MlxError> {
    let mut max_threads = 0u32;
    let mut simd_width = 0u32;
    let mut tg_mem_bytes = 0u32;
    let rc = unsafe {
        onnxrt_mlx_nax_prescale_occupancy_probe(
            &mut max_threads,
            &mut simd_width,
            &mut tg_mem_bytes,
            variant,
            stream,
        )
    };
    if rc != 0 {
        return Err(format!(
            "NAX prescale occupancy probe failed for variant {variant} (rc={rc})"
        ));
    }
    Ok((max_threads, simd_width, tg_mem_bytes))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn nax_std_int4_matmul(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    w: mlx::mlx_array,
    s: mlx::mlx_array,
    n: i32,
    k: i32,
    prescale: bool,
    c_w: Option<mlx::mlx_array>,
) -> Result<mlx::mlx_array, MlxError> {
    let mut error = [0 as c_char; 256];
    let prescale_i: c_int = i32::from(prescale);
    let cw_raw = c_w.unwrap_or(mlx::mlx_array {
        ctx: std::ptr::null_mut(),
    });
    ctx.emit(|res, stream| unsafe {
        onnxrt_mlx_nax_std_int4_matmul(
            res,
            a,
            w,
            s,
            n,
            k,
            prescale_i,
            cw_raw,
            stream,
            error.as_mut_ptr(),
            error.len(),
        )
    })
    .map_err(|_| {
        let detail = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        format!("MatMulNBits: Metal 4.0 NAX split-K decode failed: {detail}")
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn nax_qwen4_qmoe(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    router: mlx::mlx_array,
    fc1_w: mlx::mlx_array,
    fc1_s: mlx::mlx_array,
    fc2_w: mlx::mlx_array,
    fc2_s: mlx::mlx_array,
    fc1_prescale: bool,
    fc2_prescale: bool,
    fc1_cw: Option<mlx::mlx_array>,
    fc2_cw: Option<mlx::mlx_array>,
) -> Result<mlx::mlx_array, MlxError> {
    let mut error = [0 as c_char; 256];
    let fc1_p: c_int = i32::from(fc1_prescale);
    let fc2_p: c_int = i32::from(fc2_prescale);
    let null_arr = mlx::mlx_array {
        ctx: std::ptr::null_mut(),
    };
    let fc1_cw_raw = fc1_cw.unwrap_or(null_arr);
    let fc2_cw_raw = fc2_cw.unwrap_or(null_arr);
    ctx.emit(|res, stream| unsafe {
        onnxrt_mlx_nax_qwen4_qmoe(
            res,
            x,
            router,
            fc1_w,
            fc1_s,
            fc2_w,
            fc2_s,
            fc1_p,
            fc2_p,
            fc1_cw_raw,
            fc2_cw_raw,
            stream,
            error.as_mut_ptr(),
            error.len(),
        )
    })
    .map_err(|_| {
        let detail = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        format!("QMoE: Metal 4.0 NAX fused Qwen4 QMoE failed: {detail}")
    })
}

fn nax_packed_matmul(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    w: mlx::mlx_array,
    s: mlx::mlx_array,
    n: i32,
    k: i32,
    is_int3: bool,
) -> Result<mlx::mlx_array, MlxError> {
    let mut error = [0 as c_char; 256];
    ctx.emit(|res, stream| unsafe {
        onnxrt_mlx_nax_packed_matmul(
            res,
            a,
            w,
            s,
            n,
            k,
            i32::from(is_int3),
            stream,
            error.as_mut_ptr(),
            error.len(),
        )
    })
    .map_err(|_| {
        let detail = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        format!("PackedInt4MatMul: Metal 4.0 NAX kernel failed: {detail}")
    })
}

/// Validate lane-packed weight/scale shapes and return `(k, n, is_int3)`.
fn packed_geometry(weight: &[i64], scales: &[i64]) -> Option<(i32, i32, bool)> {
    let &[tiles, groups, 32, words] = weight else {
        return None;
    };
    if !matches!(words, 3 | 4) || tiles <= 0 || groups <= 0 || scales != [tiles, groups, 8, 4] {
        return None;
    }
    let k = i32::try_from(groups.checked_mul(32)?).ok()?;
    let n = i32::try_from(tiles.checked_mul(32)?).ok()?;
    Some((k, n, words == 3))
}

fn packed_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 3 && node.num_outputs() == 1,
        "PackedInt4MatMul expects 3 inputs and 1 output"
    );
    let Some(a) = node.input_info(0) else {
        deny!("missing activation info");
    };
    let Some(w) = node.input_info(1) else {
        deny!("missing packed weight info");
    };
    let Some(s) = node.input_info(2) else {
        deny!("missing packed scale info");
    };
    require!(
        a.dtype == FP16 && w.dtype == UINT32 && s.dtype == FP16,
        "PackedInt4MatMul expects FP16 activations/scales and UINT32 weights"
    );
    let Some((k, _, _)) = packed_geometry(&w.shape, &s.shape) else {
        deny!("unsupported PackedInt4MatMul weight/scale shape");
    };
    require!(
        !a.shape.is_empty()
            && (a.shape[a.shape.len() - 1] == i64::from(k) || a.shape[a.shape.len() - 1] < 0),
        "PackedInt4MatMul activation K dimension mismatch"
    );
    Ok(())
}

fn quantized_matmul_affine4(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    w_std: mlx::mlx_array,
    s_std: mlx::mlx_array,
    b_std: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let group_size = mlx::mlx_optional_int_ {
        value: 32,
        has_value: true,
    };
    let bit_width = mlx::mlx_optional_int_ {
        value: 4,
        has_value: true,
    };
    let y = ctx.emit(|res, stream| unsafe {
        mlx::mlx_quantized_matmul(
            res,
            a,
            w_std,
            s_std,
            b_std,
            true,
            group_size,
            bit_width,
            c"affine".as_ptr(),
            stream,
        )
    })?;
    if ctx.dtype_of(y) != mlx::mlx_dtype__MLX_FLOAT16 {
        ctx.astype(y, mlx::mlx_dtype__MLX_FLOAT16)
    } else {
        Ok(y)
    }
}

#[inline]
fn pack_12_to_16(x: u32) -> u16 {
    ((x & 7) | (((x >> 3) & 7) << 4) | (((x >> 6) & 7) << 8) | (((x >> 9) & 7) << 12)) as u16
}

/// Unpack lane-packed INT4 (`words == 4`) or INT3 (`words == 3`) weights from host memory into
/// standard MLX affine group-32 INT4 layout `[N, groups * 4]`.
unsafe fn unpack_packed_weights_host(
    w_raw: *const c_void,
    tiles: usize,
    groups: usize,
    is_int3: bool,
) -> Vec<u32> {
    let n = tiles * 32;
    let cols = groups * 4;
    let mut out = vec![0u32; n * cols];
    let src = w_raw.cast::<u32>();
    for t in 0..tiles {
        for g in 0..groups {
            for row in 0..8 {
                let mut lo_xc = [[0u16; 4]; 4];
                let mut hi_xc = [[0u16; 4]; 4];
                for xc4 in 0..4 {
                    let w_lane = row * 4 + xc4;
                    if is_int3 {
                        let base = ((t * groups + g) * 32 + w_lane) * 3;
                        let w0 = unsafe { src.add(base).read_unaligned() };
                        let w1 = unsafe { src.add(base + 1).read_unaligned() };
                        let w2 = unsafe { src.add(base + 2).read_unaligned() };
                        let parts = [w0, (w0 >> 24) | (w1 << 8), (w1 >> 16) | (w2 << 16), w2 >> 8];
                        for part in 0..4 {
                            lo_xc[part][xc4] = pack_12_to_16(parts[part]);
                            hi_xc[part][xc4] = pack_12_to_16(parts[part] >> 12);
                        }
                    } else {
                        let base = ((t * groups + g) * 32 + w_lane) * 4;
                        for part in 0..4 {
                            let word = unsafe { src.add(base + part).read_unaligned() };
                            lo_xc[part][xc4] = word as u16;
                            hi_xc[part][xc4] = (word >> 16) as u16;
                        }
                    }
                }
                for part in 0..4 {
                    let n_idx = t * 32 + part * 8 + row;
                    let dst_base = n_idx * cols + g * 4;
                    out[dst_base] = u32::from(lo_xc[part][0]) | (u32::from(lo_xc[part][1]) << 16);
                    out[dst_base + 1] =
                        u32::from(lo_xc[part][2]) | (u32::from(lo_xc[part][3]) << 16);
                    out[dst_base + 2] =
                        u32::from(hi_xc[part][0]) | (u32::from(hi_xc[part][1]) << 16);
                    out[dst_base + 3] =
                        u32::from(hi_xc[part][2]) | (u32::from(hi_xc[part][3]) << 16);
                }
            }
        }
    }
    out
}

/// Unpack lane-packed FP16 scales `[tiles, groups, 8, 4]` into standard `[N, groups]` FP16 bits.
unsafe fn unpack_packed_scales_host(s_raw: *const c_void, tiles: usize, groups: usize) -> Vec<u16> {
    let n = tiles * 32;
    let mut out = vec![0u16; n * groups];
    let src = s_raw.cast::<u16>();
    for t in 0..tiles {
        for g in 0..groups {
            for row in 0..8 {
                let base = ((t * groups + g) * 8 + row) * 4;
                for part in 0..4 {
                    let n_idx = t * 32 + part * 8 + row;
                    out[n_idx * groups + g] = unsafe { src.add(base + part).read_unaligned() };
                }
            }
        }
    }
    out
}

/// Compute standard `[N, groups]` FP16 symmetric biases (`-4 * scale` for INT3, `-8 * scale` for INT4)
/// directly from lane-packed FP16 scales `[tiles, groups, 8, 4]`.
unsafe fn unpack_packed_biases_host(
    s_raw: *const c_void,
    tiles: usize,
    groups: usize,
    is_int3: bool,
) -> Vec<u16> {
    let n = tiles * 32;
    let neg_zp = if is_int3 { -4.0f32 } else { -8.0f32 };
    let mut out = vec![0u16; n * groups];
    let src = s_raw.cast::<u16>();
    for t in 0..tiles {
        for g in 0..groups {
            for row in 0..8 {
                let base = ((t * groups + g) * 8 + row) * 4;
                for part in 0..4 {
                    let n_idx = t * 32 + part * 8 + row;
                    let s_bits = unsafe { src.add(base + part).read_unaligned() };
                    let bias = half::f16::from_bits(s_bits).to_f32() * neg_zp;
                    out[n_idx * groups + g] = half::f16::from_f32(bias).to_bits();
                }
            }
        }
    }
    out
}

/// Returns true when every lane-packed FP16 scale keeps `q * scale` and `-zp * scale`
/// within FP16 finite range (`<= 65504.0`) for affine `mlx_quantized_matmul`.
unsafe fn packed_scales_safe_fp16(s_raw: *const c_void, count: usize, is_int3: bool) -> bool {
    let max_code = if is_int3 { 7.0f64 } else { 15.0f64 };
    let src = s_raw.cast::<u16>();
    for i in 0..count {
        let v = half::f16::from_bits(unsafe { src.add(i).read_unaligned() }).to_f32();
        if !v.is_finite() || f64::from(v.abs()) * max_code > 65504.0 {
            return false;
        }
    }
    true
}

/// Unpack lane-packed FP16 scales `[tiles, groups, 8, 4]` into standard `[N, groups]` FP32 values.
unsafe fn unpack_packed_scales_host_f32(
    s_raw: *const c_void,
    tiles: usize,
    groups: usize,
) -> Vec<f32> {
    let n = tiles * 32;
    let mut out = vec![0.0f32; n * groups];
    let src = s_raw.cast::<u16>();
    for t in 0..tiles {
        for g in 0..groups {
            for row in 0..8 {
                let base = ((t * groups + g) * 8 + row) * 4;
                for part in 0..4 {
                    let n_idx = t * 32 + part * 8 + row;
                    let s_bits = unsafe { src.add(base + part).read_unaligned() };
                    out[n_idx * groups + g] = half::f16::from_bits(s_bits).to_f32();
                }
            }
        }
    }
    out
}

/// Compute standard `[N, groups]` FP32 symmetric biases (`-4 * scale` for INT3, `-8 * scale` for INT4)
/// directly from lane-packed FP16 scales `[tiles, groups, 8, 4]` without FP16 overflow.
unsafe fn unpack_packed_biases_host_f32(
    s_raw: *const c_void,
    tiles: usize,
    groups: usize,
    is_int3: bool,
) -> Vec<f32> {
    let n = tiles * 32;
    let neg_zp = if is_int3 { -4.0f32 } else { -8.0f32 };
    let mut out = vec![0.0f32; n * groups];
    let src = s_raw.cast::<u16>();
    for t in 0..tiles {
        for g in 0..groups {
            for row in 0..8 {
                let base = ((t * groups + g) * 8 + row) * 4;
                for part in 0..4 {
                    let n_idx = t * 32 + part * 8 + row;
                    let s_bits = unsafe { src.add(base + part).read_unaligned() };
                    out[n_idx * groups + g] = half::f16::from_bits(s_bits).to_f32() * neg_zp;
                }
            }
        }
    }
    out
}

/// Cached host-side unpack for constant/initializer packed weights & scales on non-NAX Macs.
/// Avoids uploading packed weights to GPU and avoids repeating unpack ops on every call or trace.
fn cached_fallback_tensors(
    ctx: &mut TranslationContext,
    wref: &TensorRef,
    sref: &TensorRef,
) -> Result<(i32, i32, mlx::mlx_array, mlx::mlx_array, mlx::mlx_array), MlxError> {
    let w_host = ctx.raw_host(wref)?;
    let s_host = ctx.raw_host(sref)?;
    if w_host.dtype != UINT32 || s_host.dtype != FP16 {
        return Err("PackedInt4MatMul: expected FP16 activations/scales and UINT32 weights".into());
    }
    let (k, big_n, is_int3) = packed_geometry(&w_host.shape, &s_host.shape)
        .ok_or("PackedInt4MatMul: invalid weight/scale tensor geometry")?;
    let tiles = (big_n / 32) as usize;
    let groups = (k / 32) as usize;
    let words = if is_int3 { 3usize } else { 4usize };
    let expected_w = tiles * groups * 32 * words;
    let expected_s = tiles * groups * 32;
    if w_host.count != expected_w
        || w_host.data.is_null()
        || s_host.count != expected_s
        || s_host.data.is_null()
    {
        return Err("PackedInt4MatMul: packed host tensor size mismatch".into());
    }

    let w_data = w_host.data;
    let s_data = s_host.data;
    let bits_tag = if is_int3 { "i3" } else { "i4" };
    let safe_fp16 = unsafe { packed_scales_safe_fp16(s_data, expected_s, is_int3) };
    let w_std = ctx.build_cached(
        format!("{}#packed_fb_w_{tiles}x{groups}x{words}", wref.cache_key()),
        crate::resources::Class::Weights,
        |_| {
            let unpacked = unsafe { unpack_packed_weights_host(w_data, tiles, groups, is_int3) };
            Ok(Array::from_data(
                unpacked.as_ptr().cast(),
                &[big_n, (groups * 4) as i32],
                mlx::mlx_dtype__MLX_UINT32,
            ))
        },
    )?;
    let (s_std, b_std) = if safe_fp16 {
        let s_std = ctx.build_cached(
            format!("{}#packed_fb_s_{tiles}x{groups}", sref.cache_key()),
            crate::resources::Class::Weights,
            |_| {
                let unpacked = unsafe { unpack_packed_scales_host(s_data, tiles, groups) };
                Ok(Array::from_data(
                    unpacked.as_ptr().cast(),
                    &[big_n, groups as i32],
                    mlx::mlx_dtype__MLX_FLOAT16,
                ))
            },
        )?;
        let b_std = ctx.build_cached(
            format!(
                "{}#packed_fb_b_{tiles}x{groups}_{bits_tag}",
                sref.cache_key()
            ),
            crate::resources::Class::Weights,
            |_| {
                let unpacked = unsafe { unpack_packed_biases_host(s_data, tiles, groups, is_int3) };
                Ok(Array::from_data(
                    unpacked.as_ptr().cast(),
                    &[big_n, groups as i32],
                    mlx::mlx_dtype__MLX_FLOAT16,
                ))
            },
        )?;
        (s_std, b_std)
    } else {
        // Large FP16 scales would overflow `-zp * scale` or `q * scale` in FP16 affine
        // dequantization; promote scales/biases to FP32 and cast output back to FP16.
        let s_std = ctx.build_cached(
            format!("{}#packed_fb_s_f32_{tiles}x{groups}", sref.cache_key()),
            crate::resources::Class::Weights,
            |_| {
                let unpacked = unsafe { unpack_packed_scales_host_f32(s_data, tiles, groups) };
                Ok(Array::from_data(
                    unpacked.as_ptr().cast(),
                    &[big_n, groups as i32],
                    mlx::mlx_dtype__MLX_FLOAT32,
                ))
            },
        )?;
        let b_std = ctx.build_cached(
            format!(
                "{}#packed_fb_b_f32_{tiles}x{groups}_{bits_tag}",
                sref.cache_key()
            ),
            crate::resources::Class::Weights,
            |_| {
                let unpacked =
                    unsafe { unpack_packed_biases_host_f32(s_data, tiles, groups, is_int3) };
                Ok(Array::from_data(
                    unpacked.as_ptr().cast(),
                    &[big_n, groups as i32],
                    mlx::mlx_dtype__MLX_FLOAT32,
                ))
            },
        )?;
        (s_std, b_std)
    };
    Ok((k, big_n, w_std, s_std, b_std))
}

/// Dynamic GPU fallback for non-constant packed weights/scales on M1–M4 Macs without Metal 4.0 NAX:
/// unpacks lane-packed INT4/INT3 weights into standard MLX affine group-32 INT4 layout `[N, K/8]`
/// with `[N, K/32]` FP32 scales and biases (preventing FP16 `-zp * scale` overflow for large
/// scales), then executes `mlx::quantized_matmul` and casts back to FP16.
fn fallback_quantized_matmul(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    w: mlx::mlx_array,
    s: mlx::mlx_array,
    tiles: i32,
    groups: i32,
    is_int3: bool,
) -> Result<mlx::mlx_array, MlxError> {
    if !cfg!(target_endian = "little") {
        return Err(
            "PackedInt4MatMul: dynamic fallback word views require little-endian storage".into(),
        );
    }
    let n = tiles * 32;
    let s_std = ctx.transpose(s, &[0, 3, 2, 1])?;
    let s_std = ctx.reshape(s_std, &[n, groups])?;
    let s_f32 = ctx.astype(s_std, mlx::mlx_dtype__MLX_FLOAT32)?;
    let neg_zp = if is_int3 { -4.0f32 } else { -8.0f32 };
    let zp_scalar = Array::from_data(
        (&neg_zp as *const f32).cast(),
        &[],
        mlx::mlx_dtype__MLX_FLOAT32,
    );
    let zp_raw = ctx.keep(zp_scalar);
    let b_f32 = ctx.binary(mlx::mlx_multiply, s_f32, zp_raw)?;

    let w_std = if !is_int3 {
        // w: [tiles, groups, 32, 4] u32 -> [tiles, groups, 8(row), 4(xc4), 4(part)] u32
        // -> view u16 [tiles, groups, 8, 4, 4, 2(lo/hi)]
        // -> transpose [0, 4(part), 2(row), 1(groups), 5(lo/hi), 3(xc4)]
        // -> contiguous -> view u32 -> [N, groups * 4]
        let w5 = ctx.reshape(w, &[tiles, groups, 8, 4, 4])?;
        let w_u16 = ctx.emit(|res, stream| unsafe {
            mlx::mlx_view(res, w5, mlx::mlx_dtype__MLX_UINT16, stream)
        })?;
        let w6 = ctx.reshape(w_u16, &[tiles, groups, 8, 4, 4, 2])?;
        let wt = ctx.transpose(w6, &[0, 4, 2, 1, 5, 3])?;
        let wt = ctx.contiguous(wt)?;
        let w_u32 = ctx.emit(|res, stream| unsafe {
            mlx::mlx_view(res, wt, mlx::mlx_dtype__MLX_UINT32, stream)
        })?;
        ctx.reshape(w_u32, &[n, groups * 4])?
    } else {
        // Unpack 3 u32 words -> 4 x 24-bit parts -> 8 x 3-bit codes per part -> pack as 4-bit
        // codes (0..7) so standard affine INT4 with bias = -4*scale is bit-exact.
        let slice_col =
            |ctx: &mut TranslationContext, col: i32| -> Result<mlx::mlx_array, MlxError> {
                let starts = [0i32, 0, 0, col];
                let stops = [tiles, groups, 32, col + 1];
                let strides = [1i32, 1, 1, 1];
                let sl = ctx.emit(|res, stream| unsafe {
                    mlx::mlx_slice(
                        res,
                        w,
                        starts.as_ptr(),
                        4,
                        stops.as_ptr(),
                        4,
                        strides.as_ptr(),
                        4,
                        stream,
                    )
                })?;
                ctx.reshape(sl, &[tiles, groups, 8, 4])
            };
        let lo = slice_col(ctx, 0)?;
        let mid = slice_col(ctx, 1)?;
        let hi = slice_col(ctx, 2)?;
        let u32_c = |ctx: &mut TranslationContext, val: u32| -> Result<mlx::mlx_array, MlxError> {
            let arr =
                Array::from_data((&val as *const u32).cast(), &[], mlx::mlx_dtype__MLX_UINT32);
            Ok(ctx.keep(arr))
        };
        let c8 = u32_c(ctx, 8)?;
        let c16 = u32_c(ctx, 16)?;
        let c24 = u32_c(ctx, 24)?;
        let p0 = lo;
        let p1_lo = ctx.binary(mlx::mlx_right_shift, lo, c24)?;
        let p1_hi = ctx.binary(mlx::mlx_left_shift, mid, c8)?;
        let p1 = ctx.binary(mlx::mlx_bitwise_or, p1_lo, p1_hi)?;
        let p2_lo = ctx.binary(mlx::mlx_right_shift, mid, c16)?;
        let p2_hi = ctx.binary(mlx::mlx_left_shift, hi, c16)?;
        let p2 = ctx.binary(mlx::mlx_bitwise_or, p2_lo, p2_hi)?;
        let p3 = ctx.binary(mlx::mlx_right_shift, hi, c8)?;
        let parts = ctx.stack(&[p0, p1, p2, p3], 4)?; // [tiles, groups, 8, 4, 4]

        // Convert each 12-bit half (4 x 3-bit codes) to a 16-bit half (4 x 4-bit codes).
        let pack_12_to_16_gpu = |ctx: &mut TranslationContext,
                                 src: mlx::mlx_array|
         -> Result<mlx::mlx_array, MlxError> {
            let m7 = u32_c(ctx, 7)?;
            let mut acc = ctx.binary(mlx::mlx_bitwise_and, src, m7)?;
            for i in 1u32..4 {
                let sh3 = u32_c(ctx, i * 3)?;
                let sh4 = u32_c(ctx, i * 4)?;
                let v = ctx.binary(mlx::mlx_right_shift, src, sh3)?;
                let v = ctx.binary(mlx::mlx_bitwise_and, v, m7)?;
                let v = ctx.binary(mlx::mlx_left_shift, v, sh4)?;
                acc = ctx.binary(mlx::mlx_bitwise_or, acc, v)?;
            }
            ctx.astype(acc, mlx::mlx_dtype__MLX_UINT16)
        };
        let c12 = u32_c(ctx, 12)?;
        let parts_hi = ctx.binary(mlx::mlx_right_shift, parts, c12)?;
        let h_lo = pack_12_to_16_gpu(ctx, parts)?;
        let h_hi = pack_12_to_16_gpu(ctx, parts_hi)?;
        let w6 = ctx.stack(&[h_lo, h_hi], 5)?; // [tiles, groups, 8, 4, 4, 2] u16
        let wt = ctx.transpose(w6, &[0, 4, 2, 1, 5, 3])?;
        let wt = ctx.contiguous(wt)?;
        let w_u32 = ctx.emit(|res, stream| unsafe {
            mlx::mlx_view(res, wt, mlx::mlx_dtype__MLX_UINT32, stream)
        })?;
        ctx.reshape(w_u32, &[n, groups * 4])?
    };

    quantized_matmul_affine4(ctx, a, w_std, s_f32, b_f32)
}

fn packed_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    if n.inputs.len() != 3 || n.outputs.len() != 1 {
        return Err("PackedInt4MatMul: expected 3 inputs and 1 output".into());
    }
    let a = ctx.resolve(&n.inputs[0])?;
    if ctx.dtype_of(a) != mlx::mlx_dtype__MLX_FLOAT16 {
        return Err("PackedInt4MatMul: expected FP16 activations/scales and UINT32 weights".into());
    }
    let ashape = ctx.shape_of(a);
    let wref = &n.inputs[1];
    let sref = &n.inputs[2];

    let validate_a = |k: i32| -> Result<(), MlxError> {
        if ashape.is_empty() || ashape[ashape.len() - 1] != k {
            return Err("PackedInt4MatMul: activation last dimension must equal K".into());
        }
        ashape[..ashape.len() - 1]
            .iter()
            .try_fold(1u64, |acc, &d| {
                u64::try_from(d).ok().and_then(|du| acc.checked_mul(du))
            })
            .filter(|&m| m <= u64::from(u32::MAX))
            .ok_or_else(|| "PackedInt4MatMul: activation row count overflow".to_string())?;
        Ok(())
    };

    let y = if supports_nax_matmul(ctx) {
        let w = ctx.resolve(wref)?;
        let s = ctx.resolve(sref)?;
        let wshape: Vec<i64> = ctx.shape_of(w).into_iter().map(i64::from).collect();
        let sshape: Vec<i64> = ctx.shape_of(s).into_iter().map(i64::from).collect();
        let (k, big_n, is_int3) = packed_geometry(&wshape, &sshape)
            .ok_or("PackedInt4MatMul: invalid weight/scale tensor geometry")?;
        if ctx.dtype_of(w) != mlx::mlx_dtype__MLX_UINT32
            || ctx.dtype_of(s) != mlx::mlx_dtype__MLX_FLOAT16
        {
            return Err(
                "PackedInt4MatMul: expected FP16 activations/scales and UINT32 weights".into(),
            );
        }
        validate_a(k)?;
        ctx.mark_fast(if is_int3 {
            "mlx_nax_packed_int3_matmul"
        } else {
            "mlx_nax_packed_int4_matmul"
        });
        nax_packed_matmul(ctx, a, w, s, big_n, k, is_int3)?
    } else if wref.is_constant_initializer() && sref.is_constant_initializer() {
        let (k, _big_n, w_std, s_std, b_std) = cached_fallback_tensors(ctx, wref, sref)?;
        validate_a(k)?;
        ctx.mark_fast("mlx_packed_matmul_fallback");
        quantized_matmul_affine4(ctx, a, w_std, s_std, b_std)?
    } else {
        let w = ctx.resolve(wref)?;
        let s = ctx.resolve(sref)?;
        let wshape: Vec<i64> = ctx.shape_of(w).into_iter().map(i64::from).collect();
        let sshape: Vec<i64> = ctx.shape_of(s).into_iter().map(i64::from).collect();
        let (k, big_n, is_int3) = packed_geometry(&wshape, &sshape)
            .ok_or("PackedInt4MatMul: invalid weight/scale tensor geometry")?;
        if ctx.dtype_of(w) != mlx::mlx_dtype__MLX_UINT32
            || ctx.dtype_of(s) != mlx::mlx_dtype__MLX_FLOAT16
        {
            return Err(
                "PackedInt4MatMul: expected FP16 activations/scales and UINT32 weights".into(),
            );
        }
        validate_a(k)?;
        ctx.mark_fast("mlx_packed_matmul_fallback");
        fallback_quantized_matmul(ctx, a, w, s, big_n / 32, k / 32, is_int3)?
    };

    ctx.bind(&n.outputs[0], y);
    Ok(())
}

fn packed_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    if node.is_constant_initializer(1) && node.is_constant_initializer(2) {
        CompileShapeSafety::Shapeless
    } else {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_VIEW_SHAPE_REASON,
        }
    }
}

pub fn register(registry: &mut OpRegistry) {
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: SemanticState::Stateless,
            domain: DOMAIN,
            op_type: OP,
            min_opset: K_ANY_OPSET,
            max_opset: K_ANY_OPSET,
            handler: packed_op,
            claim: packed_claim,
        },
        packed_compile_shape_safety,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{InitData, Plan, Src};
    use crate::mlx::{Array, Closure, Stream, VectorArray};

    fn f32_to_f16_bits(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    fn f16_bits_to_f32(bits: u16) -> f32 {
        half::f16::from_bits(bits).to_f32()
    }

    fn next_u32(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    fn make_f16_array(
        ctx: &mut TranslationContext,
        vals: &[f32],
        shape: &[i32],
    ) -> (mlx::mlx_array, Vec<f32>) {
        let bits: Vec<u16> = vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let rounded: Vec<f32> = bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
        let arr = ctx.keep(Array::from_data(
            bits.as_ptr().cast(),
            shape,
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        (arr, rounded)
    }

    fn eval_f16_to_f32(
        ctx: &mut TranslationContext,
        arr: mlx::mlx_array,
        count: usize,
    ) -> Vec<f32> {
        let f32_arr = ctx.astype(arr, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
        let f32_arr = ctx.contiguous(f32_arr).unwrap();
        let mut outs = VectorArray::new();
        outs.append(f32_arr);
        crate::mlx::eval(&outs).unwrap();
        unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(f32_arr), count).to_vec() }
    }

    fn pack_std_int4(codes: &[u8], n: usize, k: usize) -> Vec<u32> {
        let cols = k / 8;
        let mut out = vec![0u32; n * cols];
        for row in 0..n {
            for c in 0..cols {
                let mut word = 0u32;
                for j in 0..8 {
                    word |= u32::from(codes[row * k + c * 8 + j] & 0xf) << (j * 4);
                }
                out[row * cols + c] = word;
            }
        }
        out
    }

    fn pack_lane_scales(scales_bits: &[u16], tiles: usize, groups: usize) -> Vec<u16> {
        // [tiles, groups, 8(row), 4(part)] where n_local = part * 8 + row
        let mut out = vec![0u16; tiles * groups * 32];
        for t in 0..tiles {
            for g in 0..groups {
                for row in 0..8 {
                    for part in 0..4 {
                        let n_idx = t * 32 + part * 8 + row;
                        out[((t * groups + g) * 8 + row) * 4 + part] =
                            scales_bits[n_idx * groups + g];
                    }
                }
            }
        }
        out
    }

    fn pack_lane_int4(codes: &[u8], tiles: usize, groups: usize) -> Vec<u32> {
        let k = groups * 32;
        let mut out = vec![0u32; tiles * groups * 32 * 4];
        for t in 0..tiles {
            for g in 0..groups {
                for row in 0..8 {
                    for xc4 in 0..4 {
                        let w_lane = row * 4 + xc4;
                        for part in 0..4 {
                            let n_idx = t * 32 + part * 8 + row;
                            let mut word = 0u32;
                            for j in 0..4 {
                                let lo = u32::from(codes[n_idx * k + g * 32 + xc4 * 4 + j] & 0xf);
                                let hi =
                                    u32::from(codes[n_idx * k + g * 32 + 16 + xc4 * 4 + j] & 0xf);
                                word |= lo << (j * 4);
                                word |= hi << (16 + j * 4);
                            }
                            out[((t * groups + g) * 32 + w_lane) * 4 + part] = word;
                        }
                    }
                }
            }
        }
        out
    }

    fn pack_lane_int3(codes: &[u8], tiles: usize, groups: usize) -> Vec<u32> {
        let k = groups * 32;
        let mut out = vec![0u32; tiles * groups * 32 * 3];
        for t in 0..tiles {
            for g in 0..groups {
                for row in 0..8 {
                    for xc4 in 0..4 {
                        let w_lane = row * 4 + xc4;
                        let mut p = [0u32; 4];
                        for (part, slot) in p.iter_mut().enumerate() {
                            let n_idx = t * 32 + part * 8 + row;
                            let mut v = 0u32;
                            for j in 0..4 {
                                let lo = u32::from(codes[n_idx * k + g * 32 + xc4 * 4 + j] & 0x7);
                                let hi =
                                    u32::from(codes[n_idx * k + g * 32 + 16 + xc4 * 4 + j] & 0x7);
                                v |= lo << (j * 3);
                                v |= hi << (12 + j * 3);
                            }
                            *slot = v;
                        }
                        let base = ((t * groups + g) * 32 + w_lane) * 3;
                        out[base] = p[0] | (p[1] << 24);
                        out[base + 1] = (p[1] >> 8) | (p[2] << 16);
                        out[base + 2] = (p[2] >> 16) | (p[3] << 8);
                    }
                }
            }
        }
        out
    }

    fn ref_matmul(
        a: &[f32],
        codes: &[u8],
        scales: &[f32],
        m: usize,
        n: usize,
        k: usize,
        zp: f32,
    ) -> Vec<f32> {
        let groups = k / 32;
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for g in 0..groups {
                    let s = scales[c * groups + g];
                    for j in 0..32 {
                        let kk = g * 32 + j;
                        let w = (f32::from(codes[c * k + kk]) - zp) * s;
                        acc += a[r * k + kk] * w;
                    }
                }
                out[r * n + c] = acc;
            }
        }
        out
    }

    fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let mut max_err = 0.0f32;
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(a.is_finite(), "{label}: non-finite output at {idx}: {a}");
            let err = (a - e).abs();
            let tol = 3e-2 + 2.5e-2 * e.abs();
            assert!(
                err <= tol,
                "{label}: idx={idx} actual={a} expected={e} err={err} tol={tol}"
            );
            max_err = max_err.max(err);
        }
        assert!(max_err.is_finite());
    }

    #[test]
    fn packed_geometry_validates_int4_and_int3_shapes() {
        assert_eq!(
            packed_geometry(&[4, 8, 32, 4], &[4, 8, 8, 4]),
            Some((256, 128, false))
        );
        assert_eq!(
            packed_geometry(&[3, 5, 32, 3], &[3, 5, 8, 4]),
            Some((160, 96, true))
        );
        assert_eq!(packed_geometry(&[4, 8, 32, 2], &[4, 8, 8, 4]), None);
        assert_eq!(packed_geometry(&[4, 8, 32, 4], &[4, 7, 8, 4]), None);
        assert_eq!(packed_geometry(&[4, 8, 32], &[4, 8, 8, 4]), None);
    }

    #[test]
    fn nax_std_int4_decode_matches_fp32_reference() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let ctx_probe = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !supports_nax_matmul(&ctx_probe) {
            return;
        }
        drop(ctx_probe);

        let mut seed = 0x1234_5678_9abc_def0u64;
        // Cover M<=8, M>8, odd-group tails (<8 and %8!=0), and both dispatch schedules:
        // N < 32768 or groups < 16 (ks8p) and N >= 32768 && groups >= 16 (ks8_k16_v2).
        for &(m, k, n) in &[
            (1usize, 32usize, 32usize),
            (4, 96, 64),
            (7, 224, 64),
            (8, 128, 96),
            (8, 512, 128),
            (12, 352, 64),
            (16, 512, 96),
            (20, 256, 64),
            (8, 16384, 32),
            (12, 16416, 32),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let groups = k / 32;
            let a_vals: Vec<f32> = (0..m * k)
                .map(|_| ((next_u32(&mut seed) % 21) as f32 - 10.0) * 0.05)
                .collect();
            let codes: Vec<u8> = (0..n * k)
                .map(|_| (next_u32(&mut seed) & 0xf) as u8)
                .collect();
            let s_vals: Vec<f32> = (0..n * groups)
                .map(|_| ((next_u32(&mut seed) % 15) as f32 + 1.0) * 0.02)
                .collect();
            let (a_arr, a_f16) = make_f16_array(&mut ctx, &a_vals, &[m as i32, k as i32]);
            let (s_arr, s_f16) = make_f16_array(&mut ctx, &s_vals, &[n as i32, groups as i32]);
            let w_packed = pack_std_int4(&codes, n, k);
            let w_arr = ctx.keep(Array::from_data(
                w_packed.as_ptr().cast(),
                &[n as i32, (k / 8) as i32],
                mlx::mlx_dtype__MLX_UINT32,
            ));
            for prescale in [false, true] {
                let y_arr = nax_std_int4_matmul(
                    &mut ctx, a_arr, w_arr, s_arr, n as i32, k as i32, prescale, None,
                )
                .expect("nax_std_int4_matmul");
                let actual = eval_f16_to_f32(&mut ctx, y_arr, m * n);
                let expected = ref_matmul(&a_f16, &codes, &s_f16, m, n, k, 8.0);
                assert_close(
                    &actual,
                    &expected,
                    &format!("nax_std_int4_m{m}_k{k}_n{n}_prescale{prescale}"),
                );
            }
        }

        // Large-N schedule (N >= 32768 && groups >= 16 -> std_int4_ks8_k16_v2_{m8,m16}), verified
        // across every element against mlx_quantized_matmul and on sampled columns against FP32.
        for &(m, k, n) in &[(8usize, 512usize, 32768usize), (12, 544, 32768)] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let groups = k / 32;
            let a_vals: Vec<f32> = (0..m * k)
                .map(|_| ((next_u32(&mut seed) % 21) as f32 - 10.0) * 0.05)
                .collect();
            let codes: Vec<u8> = (0..n * k)
                .map(|_| (next_u32(&mut seed) & 0xf) as u8)
                .collect();
            let s_vals: Vec<f32> = (0..n * groups)
                .map(|_| ((next_u32(&mut seed) % 15) as f32 + 1.0) * 0.02)
                .collect();
            let (a_arr, a_f16) = make_f16_array(&mut ctx, &a_vals, &[m as i32, k as i32]);
            let (s_arr, s_f16) = make_f16_array(&mut ctx, &s_vals, &[n as i32, groups as i32]);
            let b_vals: Vec<f32> = s_f16.iter().map(|&s| -8.0 * s).collect();
            let (b_arr, _) = make_f16_array(&mut ctx, &b_vals, &[n as i32, groups as i32]);
            let w_packed = pack_std_int4(&codes, n, k);
            let w_arr = ctx.keep(Array::from_data(
                w_packed.as_ptr().cast(),
                &[n as i32, (k / 8) as i32],
                mlx::mlx_dtype__MLX_UINT32,
            ));
            let ref_arr = quantized_matmul_affine4(&mut ctx, a_arr, w_arr, s_arr, b_arr)
                .expect("quantized_matmul reference");
            let expected_gpu = eval_f16_to_f32(&mut ctx, ref_arr, m * n);
            for prescale in [false, true] {
                let y_arr = nax_std_int4_matmul(
                    &mut ctx, a_arr, w_arr, s_arr, n as i32, k as i32, prescale, None,
                )
                .expect("nax_std_int4_matmul large-N");
                let actual = eval_f16_to_f32(&mut ctx, y_arr, m * n);
                assert_close(
                    &actual,
                    &expected_gpu,
                    &format!("nax_std_int4_large_n_gpu_m{m}_k{k}_n{n}_prescale{prescale}"),
                );
                for col in [0usize, 1, 31, 32, 1024, 16383, 16384, n - 32, n - 1] {
                    for r in 0..m {
                        let mut acc = 0.0f32;
                        for g in 0..groups {
                            let sc = s_f16[col * groups + g];
                            for j in 0..32 {
                                let kk = g * 32 + j;
                                acc +=
                                    a_f16[r * k + kk] * (f32::from(codes[col * k + kk]) - 8.0) * sc;
                            }
                        }
                        let got = actual[r * n + col];
                        let err = (got - acc).abs();
                        let tol = 3e-2 + 2.5e-2 * acc.abs();
                        assert!(
                            err <= tol,
                            "nax_std_int4_large_n_cpu m={m} k={k} n={n} prescale={prescale} r={r} col={col}: got={got} acc={acc}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn nax_std_int4_postscale_preserves_large_scale_cancellation() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let ctx_probe = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !supports_nax_matmul(&ctx_probe) {
            return;
        }
        drop(ctx_probe);

        // With scale = 1025.0 and weights (+5, +2, -7) in group 0:
        //   FP32 post-scale: ((+5) + (+2) + (-7)) * 1025.0 = 0.0 (exact).
        //   FP16 pre-scale:  half(+5*1025)=5124, half(+2*1025)=2050, half(-7*1025)=-7176 => -2.0.
        for &(m, k, n) in &[(1usize, 32usize, 64usize), (8, 512, 32768)] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let groups = k / 32;
            let a_vals = vec![1.0f32; m * k];
            let mut codes = vec![8u8; n * k];
            for col in 0..n {
                codes[col * k] = 13; // +5
                codes[col * k + 1] = 10; // +2
                codes[col * k + 2] = 1; // -7
            }
            let s_vals = vec![1025.0f32; n * groups];
            let (a_arr, _) = make_f16_array(&mut ctx, &a_vals, &[m as i32, k as i32]);
            let (s_arr, _) = make_f16_array(&mut ctx, &s_vals, &[n as i32, groups as i32]);
            let w_packed = pack_std_int4(&codes, n, k);
            let w_arr = ctx.keep(Array::from_data(
                w_packed.as_ptr().cast(),
                &[n as i32, (k / 8) as i32],
                mlx::mlx_dtype__MLX_UINT32,
            ));
            let y_post = nax_std_int4_matmul(
                &mut ctx, a_arr, w_arr, s_arr, n as i32, k as i32, false, None,
            )
            .expect("nax_std_int4_matmul postscale");
            let actual = eval_f16_to_f32(&mut ctx, y_post, m * n);
            for &col in &[0usize, 31, n - 1] {
                for r in 0..m {
                    assert!(
                        actual[r * n + col].abs() < 1e-3,
                        "nax_std_int4 postscale cancellation failed m={m} k={k} n={n} r={r} col={col}: got {}",
                        actual[r * n + col]
                    );
                }
            }
        }
    }

    #[test]
    fn nax_packed_int4_and_int3_decode_and_prefill_match_fp32_reference() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let ctx_probe = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !supports_nax_matmul(&ctx_probe) {
            return;
        }
        drop(ctx_probe);

        let mut seed = 0xfeed_face_cafe_beefu64;
        for is_int3 in [false, true] {
            for &(m, tiles, groups) in &[
                // Decode paths (KS=1,2,4 and M<=8 / 9..16)
                (1usize, 1usize, 1usize),
                (7, 2, 2),
                (8, 3, 4),
                (12, 2, 8),
                (16, 3, 8),
                // Prefill paths (odd/even groups -> SM=32/64, odd/even tiles, non-multiple M)
                (17, 1, 1),
                (64, 3, 3),
                (137, 4, 4),
            ] {
                let mut plan = Plan::new(Vec::new());
                let mut ctx = TranslationContext::new(
                    &mut plan,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                );
                let n = tiles * 32;
                let k = groups * 32;
                let mask = if is_int3 { 0x7u32 } else { 0xfu32 };
                let zp = if is_int3 { 4.0f32 } else { 8.0f32 };
                let a_vals: Vec<f32> = (0..m * k)
                    .map(|_| ((next_u32(&mut seed) % 19) as f32 - 9.0) * 0.04)
                    .collect();
                let codes: Vec<u8> = (0..n * k)
                    .map(|_| (next_u32(&mut seed) & mask) as u8)
                    .collect();
                let s_vals: Vec<f32> = (0..n * groups)
                    .map(|_| ((next_u32(&mut seed) % 13) as f32 + 1.0) * 0.025)
                    .collect();
                let (a_arr, a_f16) = make_f16_array(&mut ctx, &a_vals, &[m as i32, k as i32]);
                let s_bits: Vec<u16> = s_vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
                let s_f16: Vec<f32> = s_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
                let s_packed = pack_lane_scales(&s_bits, tiles, groups);
                let s_arr = ctx.keep(Array::from_data(
                    s_packed.as_ptr().cast(),
                    &[tiles as i32, groups as i32, 8, 4],
                    mlx::mlx_dtype__MLX_FLOAT16,
                ));
                let words = if is_int3 { 3 } else { 4 };
                let w_packed = if is_int3 {
                    pack_lane_int3(&codes, tiles, groups)
                } else {
                    pack_lane_int4(&codes, tiles, groups)
                };
                let w_arr = ctx.keep(Array::from_data(
                    w_packed.as_ptr().cast(),
                    &[tiles as i32, groups as i32, 32, words],
                    mlx::mlx_dtype__MLX_UINT32,
                ));
                let y_arr =
                    nax_packed_matmul(&mut ctx, a_arr, w_arr, s_arr, n as i32, k as i32, is_int3)
                        .expect("nax_packed_matmul");
                let actual = eval_f16_to_f32(&mut ctx, y_arr, m * n);
                let expected = ref_matmul(&a_f16, &codes, &s_f16, m, n, k, zp);
                assert_close(
                    &actual,
                    &expected,
                    &format!(
                        "nax_packed_int{}_m{m}_t{tiles}_g{groups}",
                        if is_int3 { 3 } else { 4 }
                    ),
                );
            }
        }

        // Large-N decode schedules: packed_int4_ks4_m8 (N=14336, groups=4) and
        // packed_int3_ks8_m8 (N=16384, groups=8).
        for &(is_int3, m, tiles, groups) in &[
            (false, 8usize, 448usize, 4usize),
            (true, 8usize, 512usize, 8usize),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let n = tiles * 32;
            let k = groups * 32;
            let mask = if is_int3 { 0x7u32 } else { 0xfu32 };
            let zp = if is_int3 { 4.0f32 } else { 8.0f32 };
            let a_vals: Vec<f32> = (0..m * k)
                .map(|_| ((next_u32(&mut seed) % 19) as f32 - 9.0) * 0.04)
                .collect();
            let codes: Vec<u8> = (0..n * k)
                .map(|_| (next_u32(&mut seed) & mask) as u8)
                .collect();
            let s_vals: Vec<f32> = (0..n * groups)
                .map(|_| ((next_u32(&mut seed) % 13) as f32 + 1.0) * 0.025)
                .collect();
            let (a_arr, a_f16) = make_f16_array(&mut ctx, &a_vals, &[m as i32, k as i32]);
            let s_bits: Vec<u16> = s_vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
            let s_f16: Vec<f32> = s_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
            let s_packed = pack_lane_scales(&s_bits, tiles, groups);
            let s_arr = ctx.keep(Array::from_data(
                s_packed.as_ptr().cast(),
                &[tiles as i32, groups as i32, 8, 4],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let words = if is_int3 { 3 } else { 4 };
            let w_packed = if is_int3 {
                pack_lane_int3(&codes, tiles, groups)
            } else {
                pack_lane_int4(&codes, tiles, groups)
            };
            let w_arr = ctx.keep(Array::from_data(
                w_packed.as_ptr().cast(),
                &[tiles as i32, groups as i32, 32, words],
                mlx::mlx_dtype__MLX_UINT32,
            ));
            let y_arr =
                nax_packed_matmul(&mut ctx, a_arr, w_arr, s_arr, n as i32, k as i32, is_int3)
                    .expect("nax_packed_matmul large-N");
            let ref_arr = fallback_quantized_matmul(
                &mut ctx,
                a_arr,
                w_arr,
                s_arr,
                tiles as i32,
                groups as i32,
                is_int3,
            )
            .expect("fallback_quantized_matmul large-N reference");
            let actual = eval_f16_to_f32(&mut ctx, y_arr, m * n);
            let expected_gpu = eval_f16_to_f32(&mut ctx, ref_arr, m * n);
            assert_close(
                &actual,
                &expected_gpu,
                &format!(
                    "nax_packed_large_n_int{}_m{m}_n{n}_k{k}",
                    if is_int3 { 3 } else { 4 }
                ),
            );
            for col in [0usize, 31, 32, n / 2, n - 32, n - 1] {
                for r in 0..m {
                    let mut acc = 0.0f32;
                    for g in 0..groups {
                        let sc = s_f16[col * groups + g];
                        for j in 0..32 {
                            let kk = g * 32 + j;
                            acc += a_f16[r * k + kk] * (f32::from(codes[col * k + kk]) - zp) * sc;
                        }
                    }
                    let got = actual[r * n + col];
                    let err = (got - acc).abs();
                    let tol = 3e-2 + 2.5e-2 * acc.abs();
                    assert!(
                        err <= tol,
                        "nax_packed_large_n_cpu int{} n={n} r={r} col={col}: got={got} acc={acc}",
                        if is_int3 { 3 } else { 4 }
                    );
                }
            }
        }
    }

    #[test]
    fn nax_packed_prefill_tail_tiles_do_not_read_oob() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let ctx_probe = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        if !supports_nax_matmul(&ctx_probe) {
            return;
        }
        drop(ctx_probe);

        let mut seed = 0x51a7_c0de_2026_beefu64;
        // Exercise tail tiles on both SM=32 (M=17, 33) and SM=64 (M=65, 96) where M is not a
        // multiple of SM. Slice `a` zero-copy from an oversized buffer whose rows >= M contain
        // large canary values (100.0h) to catch any out-of-bounds activation reads.
        for is_int3 in [false, true] {
            for &m in &[17usize, 33, 65, 96] {
                let tiles = 4usize;
                let groups = 2usize;
                let n = tiles * 32;
                let k = groups * 32;
                let pad_rows = 64usize;
                let mask = if is_int3 { 0x7u32 } else { 0xfu32 };
                let zp = if is_int3 { 4.0f32 } else { 8.0f32 };
                let mut plan = Plan::new(Vec::new());
                let mut ctx = TranslationContext::new(
                    &mut plan,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                );
                let mut a_padded_vals: Vec<f32> = (0..m * k)
                    .map(|_| ((next_u32(&mut seed) % 19) as f32 - 9.0) * 0.04)
                    .collect();
                a_padded_vals.resize((m + pad_rows) * k, 100.0);
                let (a_padded, a_padded_f16) =
                    make_f16_array(&mut ctx, &a_padded_vals, &[(m + pad_rows) as i32, k as i32]);
                let a_slice = ctx
                    .slice(a_padded, &[0, 0], &[m as i32, k as i32])
                    .expect("slice a");
                let codes: Vec<u8> = (0..n * k)
                    .map(|_| (next_u32(&mut seed) & mask) as u8)
                    .collect();
                let s_vals: Vec<f32> = (0..n * groups)
                    .map(|_| ((next_u32(&mut seed) % 13) as f32 + 1.0) * 0.025)
                    .collect();
                let s_bits: Vec<u16> = s_vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
                let s_f16: Vec<f32> = s_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
                let s_packed = pack_lane_scales(&s_bits, tiles, groups);
                let s_arr = ctx.keep(Array::from_data(
                    s_packed.as_ptr().cast(),
                    &[tiles as i32, groups as i32, 8, 4],
                    mlx::mlx_dtype__MLX_FLOAT16,
                ));
                let words = if is_int3 { 3 } else { 4 };
                let w_packed = if is_int3 {
                    pack_lane_int3(&codes, tiles, groups)
                } else {
                    pack_lane_int4(&codes, tiles, groups)
                };
                let w_arr = ctx.keep(Array::from_data(
                    w_packed.as_ptr().cast(),
                    &[tiles as i32, groups as i32, 32, words],
                    mlx::mlx_dtype__MLX_UINT32,
                ));
                let y_arr =
                    nax_packed_matmul(&mut ctx, a_slice, w_arr, s_arr, n as i32, k as i32, is_int3)
                        .expect("nax_packed_matmul tail");
                let actual = eval_f16_to_f32(&mut ctx, y_arr, m * n);
                let expected = ref_matmul(&a_padded_f16[..m * k], &codes, &s_f16, m, n, k, zp);
                assert_close(
                    &actual,
                    &expected,
                    &format!(
                        "nax_packed_prefill_oob_int{}_m{m}",
                        if is_int3 { 3 } else { 4 }
                    ),
                );
            }
        }
    }

    #[test]
    fn packed_cached_host_unpack_and_shapeless_compile_parity() {
        struct ShapelessPayload {
            stream: mlx::mlx_stream,
            use_nax: bool,
            is_int3: bool,
            n: i32,
            k: i32,
            w_arr: Array,
            s_arr: Array,
            b_arr: Option<Array>,
            trace_calls: std::sync::atomic::AtomicUsize,
        }

        unsafe extern "C" fn trace_packed(
            res: *mut mlx::mlx_vector_array,
            inputs: mlx::mlx_vector_array,
            payload: *mut c_void,
        ) -> c_int {
            let p = unsafe { &*(payload as *const ShapelessPayload) };
            p.trace_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut a_raw = unsafe { mlx::mlx_array_new() };
            if unsafe { mlx::mlx_vector_array_get(&mut a_raw, inputs, 0) } != 0 {
                return 1;
            }
            let a_owned = Array::from_raw(a_raw);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                p.stream,
                &crate::resources::OperationResources::UNMANAGED,
            );
            let a = ctx.keep(a_owned);
            let y = if p.use_nax {
                match nax_packed_matmul(
                    &mut ctx,
                    a,
                    p.w_arr.as_raw(),
                    p.s_arr.as_raw(),
                    p.n,
                    p.k,
                    p.is_int3,
                ) {
                    Ok(y) => y,
                    Err(_) => return 1,
                }
            } else {
                let b = p.b_arr.as_ref().unwrap().as_raw();
                match quantized_matmul_affine4(&mut ctx, a, p.w_arr.as_raw(), p.s_arr.as_raw(), b) {
                    Ok(y) => y,
                    Err(_) => return 1,
                }
            };
            let mut out = VectorArray::new();
            out.append(y);
            unsafe { *res = out.into_raw() };
            0
        }

        let stream = Stream::new_default_gpu();
        let mut seed = 0x7777_8888_9999_aaaau64;
        for is_int3 in [false, true] {
            let tiles = 3usize;
            let groups = 3usize;
            let n = tiles * 32;
            let k = groups * 32;
            let words = if is_int3 { 3 } else { 4 };
            let mask = if is_int3 { 0x7u32 } else { 0xfu32 };
            let zp = if is_int3 { 4.0f32 } else { 8.0f32 };

            let codes: Vec<u8> = (0..n * k)
                .map(|_| (next_u32(&mut seed) & mask) as u8)
                .collect();
            let s_vals: Vec<f32> = (0..n * groups)
                .map(|_| ((next_u32(&mut seed) % 11) as f32 + 1.0) * 0.03)
                .collect();
            let s_bits: Vec<u16> = s_vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
            let s_f16: Vec<f32> = s_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
            let s_packed = pack_lane_scales(&s_bits, tiles, groups);
            let w_packed = if is_int3 {
                pack_lane_int3(&codes, tiles, groups)
            } else {
                pack_lane_int4(&codes, tiles, groups)
            };

            // Verify cached host unpack populates plan.cache once and matches FP32 reference.
            let wref = TensorRef {
                name: format!("packed_w_int{}", if is_int3 { 3 } else { 4 }),
                source: Src::Initializer,
                ctx_index: 0,
                constant: true,
                shape_const: false,
                init: Some(InitData {
                    data: w_packed.as_ptr().cast(),
                    shape: vec![tiles as i64, groups as i64, 32, words as i64],
                    dtype: UINT32,
                    count: w_packed.len(),
                    owned: None,
                }),
            };
            let sref = TensorRef {
                name: format!("packed_s_int{}", if is_int3 { 3 } else { 4 }),
                source: Src::Initializer,
                ctx_index: 0,
                constant: true,
                shape_const: false,
                init: Some(InitData {
                    data: s_packed.as_ptr().cast(),
                    shape: vec![tiles as i64, groups as i64, 8, 4],
                    dtype: FP16,
                    count: s_packed.len(),
                    owned: None,
                }),
            };

            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let (k1, n1, w1, s1, b1) =
                cached_fallback_tensors(&mut ctx, &wref, &sref).expect("first cached unpack");
            assert_eq!((k1, n1), (k as i32, n as i32));
            let (_, _, w2, s2, b2) =
                cached_fallback_tensors(&mut ctx, &wref, &sref).expect("second cached unpack");
            assert_eq!(
                w1.ctx, w2.ctx,
                "cached unpacked weights should hit plan.cache"
            );
            assert_eq!(
                s1.ctx, s2.ctx,
                "cached unpacked scales should hit plan.cache"
            );
            assert_eq!(
                b1.ctx, b2.ctx,
                "cached unpacked biases should hit plan.cache"
            );
            let has_nax = supports_nax_matmul(&ctx);

            // Verify shapeless Closure::compile(..., true) works across varying M = 1, 8, 33
            // with a single trace for both the cached fallback path and (on M5+) the NAX path.
            let w_std_host = unsafe {
                unpack_packed_weights_host(w_packed.as_ptr().cast(), tiles, groups, is_int3)
            };
            let s_std_host =
                unsafe { unpack_packed_scales_host(s_packed.as_ptr().cast(), tiles, groups) };
            let b_std_host = unsafe {
                unpack_packed_biases_host(s_packed.as_ptr().cast(), tiles, groups, is_int3)
            };
            drop(ctx);

            let mut modes = vec![false];
            if has_nax {
                modes.push(true);
            }
            for use_nax in modes {
                let payload = if use_nax {
                    Box::new(ShapelessPayload {
                        stream: stream.as_raw(),
                        use_nax: true,
                        is_int3,
                        n: n as i32,
                        k: k as i32,
                        w_arr: Array::from_data(
                            w_packed.as_ptr().cast(),
                            &[tiles as i32, groups as i32, 32, words],
                            mlx::mlx_dtype__MLX_UINT32,
                        ),
                        s_arr: Array::from_data(
                            s_packed.as_ptr().cast(),
                            &[tiles as i32, groups as i32, 8, 4],
                            mlx::mlx_dtype__MLX_FLOAT16,
                        ),
                        b_arr: None,
                        trace_calls: std::sync::atomic::AtomicUsize::new(0),
                    })
                } else {
                    Box::new(ShapelessPayload {
                        stream: stream.as_raw(),
                        use_nax: false,
                        is_int3,
                        n: n as i32,
                        k: k as i32,
                        w_arr: Array::from_data(
                            w_std_host.as_ptr().cast(),
                            &[n as i32, (groups * 4) as i32],
                            mlx::mlx_dtype__MLX_UINT32,
                        ),
                        s_arr: Array::from_data(
                            s_std_host.as_ptr().cast(),
                            &[n as i32, groups as i32],
                            mlx::mlx_dtype__MLX_FLOAT16,
                        ),
                        b_arr: Some(Array::from_data(
                            b_std_host.as_ptr().cast(),
                            &[n as i32, groups as i32],
                            mlx::mlx_dtype__MLX_FLOAT16,
                        )),
                        trace_calls: std::sync::atomic::AtomicUsize::new(0),
                    })
                };
                let base = Closure::new_func_payload(
                    trace_packed,
                    (&*payload as *const ShapelessPayload).cast_mut().cast(),
                );
                let compiled = Closure::compile(&base, true)
                    .expect("shapeless PackedInt4MatMul closure should compile");
                for &m in &[1usize, 8, 33] {
                    let a_vals: Vec<f32> = (0..m * k)
                        .map(|_| ((next_u32(&mut seed) % 17) as f32 - 8.0) * 0.05)
                        .collect();
                    let a_bits: Vec<u16> = a_vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
                    let a_f16: Vec<f32> = a_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
                    let a_arr = Array::from_data(
                        a_bits.as_ptr().cast(),
                        &[m as i32, k as i32],
                        mlx::mlx_dtype__MLX_FLOAT16,
                    );
                    let mut ins = VectorArray::new();
                    ins.append(a_arr.as_raw());
                    let outs = compiled
                        .apply(&ins)
                        .expect("shapeless compiled PackedInt4MatMul apply");
                    assert_eq!(outs.size(), 1);
                    let mut eval_plan = Plan::new(Vec::new());
                    let mut eval_ctx = TranslationContext::new(
                        &mut eval_plan,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        stream.as_raw(),
                        &crate::resources::OperationResources::UNMANAGED,
                    );
                    let y = eval_ctx.keep(outs.get(0));
                    let actual = eval_f16_to_f32(&mut eval_ctx, y, m * n);
                    let expected = ref_matmul(&a_f16, &codes, &s_f16, m, n, k, zp);
                    assert_close(
                        &actual,
                        &expected,
                        &format!(
                            "shapeless_int{}_nax{}_m{m}",
                            if is_int3 { 3 } else { 4 },
                            use_nax
                        ),
                    );
                }
                assert_eq!(
                    payload
                        .trace_calls
                        .load(std::sync::atomic::Ordering::Relaxed),
                    1,
                    "shapeless compile should trace once across M=1,8,33"
                );
            }
        }
    }

    #[test]
    fn packed_fallback_matches_fp32_for_int4_and_int3() {
        let stream = Stream::new_default_gpu();
        let mut seed = 0x0bad_c0de_1337_cafeu64;
        for is_int3 in [false, true] {
            for &m in &[1usize, 8, 37] {
                let tiles = 3usize;
                let groups = 3usize;
                let n = tiles * 32;
                let k = groups * 32;
                let mask = if is_int3 { 0x7u32 } else { 0xfu32 };
                let zp = if is_int3 { 4.0f32 } else { 8.0f32 };
                let mut plan = Plan::new(Vec::new());
                let mut ctx = TranslationContext::new(
                    &mut plan,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                );
                let a_vals: Vec<f32> = (0..m * k)
                    .map(|_| ((next_u32(&mut seed) % 17) as f32 - 8.0) * 0.05)
                    .collect();
                let codes: Vec<u8> = (0..n * k)
                    .map(|_| (next_u32(&mut seed) & mask) as u8)
                    .collect();
                let s_vals: Vec<f32> = (0..n * groups)
                    .map(|_| ((next_u32(&mut seed) % 11) as f32 + 1.0) * 0.03)
                    .collect();
                let (a_arr, a_f16) = make_f16_array(&mut ctx, &a_vals, &[m as i32, k as i32]);
                let s_bits: Vec<u16> = s_vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
                let s_f16: Vec<f32> = s_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
                let s_packed = pack_lane_scales(&s_bits, tiles, groups);
                let s_arr = ctx.keep(Array::from_data(
                    s_packed.as_ptr().cast(),
                    &[tiles as i32, groups as i32, 8, 4],
                    mlx::mlx_dtype__MLX_FLOAT16,
                ));
                let words = if is_int3 { 3 } else { 4 };
                let w_packed = if is_int3 {
                    pack_lane_int3(&codes, tiles, groups)
                } else {
                    pack_lane_int4(&codes, tiles, groups)
                };
                let w_arr = ctx.keep(Array::from_data(
                    w_packed.as_ptr().cast(),
                    &[tiles as i32, groups as i32, 32, words],
                    mlx::mlx_dtype__MLX_UINT32,
                ));
                let y_arr = fallback_quantized_matmul(
                    &mut ctx,
                    a_arr,
                    w_arr,
                    s_arr,
                    tiles as i32,
                    groups as i32,
                    is_int3,
                )
                .expect("fallback_quantized_matmul");
                let actual = eval_f16_to_f32(&mut ctx, y_arr, m * n);
                let expected = ref_matmul(&a_f16, &codes, &s_f16, m, n, k, zp);
                assert_close(
                    &actual,
                    &expected,
                    &format!("fallback_int{}_m{m}", if is_int3 { 3 } else { 4 }),
                );
            }
        }
    }

    #[test]
    fn packed_large_scale_zero_weights_avoid_fp16_bias_overflow() {
        let stream = Stream::new_default_gpu();
        let tiles = 2usize;
        let groups = 2usize;
        let n = tiles * 32;
        let k = groups * 32;

        // INT4 scale=10000 => -8*scale = -80000 (overflows FP16 max 65504).
        // INT3 scale=20000 => -4*scale = -80000 (overflows FP16 max 65504).
        for &(is_int3, scale_val) in &[(false, 10_000.0f32), (true, 20_000.0f32)] {
            let zp_u8 = if is_int3 { 4u8 } else { 8u8 };
            let zp = f32::from(zp_u8);
            let words = if is_int3 { 3 } else { 4 };

            // Even rows have code == zp (exact zero weight), odd rows have code == zp + 1
            // (weight == +scale) so we verify both zero-weight non-NaN and non-zero accuracy.
            let mut codes = vec![zp_u8; n * k];
            for row in (1..n).step_by(2) {
                for kk in 0..k {
                    codes[row * k + kk] = zp_u8 + 1;
                }
            }
            let s_bits = vec![f32_to_f16_bits(scale_val); n * groups];
            let s_f16: Vec<f32> = s_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
            let s_packed = pack_lane_scales(&s_bits, tiles, groups);
            let w_packed = if is_int3 {
                pack_lane_int3(&codes, tiles, groups)
            } else {
                pack_lane_int4(&codes, tiles, groups)
            };

            let wref = TensorRef {
                name: format!("large_scale_w_int{}", if is_int3 { 3 } else { 4 }),
                source: Src::Initializer,
                ctx_index: 0,
                constant: true,
                shape_const: false,
                init: Some(InitData {
                    data: w_packed.as_ptr().cast(),
                    shape: vec![tiles as i64, groups as i64, 32, words as i64],
                    dtype: UINT32,
                    count: w_packed.len(),
                    owned: None,
                }),
            };
            let sref = TensorRef {
                name: format!("large_scale_s_int{}", if is_int3 { 3 } else { 4 }),
                source: Src::Initializer,
                ctx_index: 0,
                constant: true,
                shape_const: false,
                init: Some(InitData {
                    data: s_packed.as_ptr().cast(),
                    shape: vec![tiles as i64, groups as i64, 8, 4],
                    dtype: FP16,
                    count: s_packed.len(),
                    owned: None,
                }),
            };

            // Check decode (m=4) and prefill (m=33) across NAX, cached fallback, and dynamic fallback.
            for &m in &[4usize, 33] {
                let mut plan = Plan::new(Vec::new());
                let mut ctx = TranslationContext::new(
                    &mut plan,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                );
                // Small non-zero activation so odd-row dot product stays well within FP16:
                // 64 * 0.0005 * 20000 = 640.0.
                let a_vals = vec![0.0005f32; m * k];
                let (a_arr, a_f16) = make_f16_array(&mut ctx, &a_vals, &[m as i32, k as i32]);
                let expected = ref_matmul(&a_f16, &codes, &s_f16, m, n, k, zp);

                // 1) Cached host-unpack fallback
                let (_, _, w_std, s_std, b_std) =
                    cached_fallback_tensors(&mut ctx, &wref, &sref).expect("cached fallback");
                assert_eq!(
                    ctx.dtype_of(s_std),
                    mlx::mlx_dtype__MLX_FLOAT32,
                    "large scales should promote cached fallback scales to FP32"
                );
                let y_cached = quantized_matmul_affine4(&mut ctx, a_arr, w_std, s_std, b_std)
                    .expect("cached fallback matmul");
                assert_eq!(ctx.dtype_of(y_cached), mlx::mlx_dtype__MLX_FLOAT16);
                let actual_cached = eval_f16_to_f32(&mut ctx, y_cached, m * n);
                assert_close(
                    &actual_cached,
                    &expected,
                    &format!("large_scale_cached_int{}_m{m}", if is_int3 { 3 } else { 4 }),
                );

                // 2) Dynamic GPU fallback
                let w_arr = ctx.keep(Array::from_data(
                    w_packed.as_ptr().cast(),
                    &[tiles as i32, groups as i32, 32, words],
                    mlx::mlx_dtype__MLX_UINT32,
                ));
                let s_arr = ctx.keep(Array::from_data(
                    s_packed.as_ptr().cast(),
                    &[tiles as i32, groups as i32, 8, 4],
                    mlx::mlx_dtype__MLX_FLOAT16,
                ));
                let y_dyn = fallback_quantized_matmul(
                    &mut ctx,
                    a_arr,
                    w_arr,
                    s_arr,
                    tiles as i32,
                    groups as i32,
                    is_int3,
                )
                .expect("dynamic fallback matmul");
                assert_eq!(ctx.dtype_of(y_dyn), mlx::mlx_dtype__MLX_FLOAT16);
                let actual_dyn = eval_f16_to_f32(&mut ctx, y_dyn, m * n);
                assert_close(
                    &actual_dyn,
                    &expected,
                    &format!("large_scale_dyn_int{}_m{m}", if is_int3 { 3 } else { 4 }),
                );

                // 3) Metal 4.0 NAX decode & prefill kernels (on M5+)
                if supports_nax_matmul(&ctx) {
                    let y_nax = nax_packed_matmul(
                        &mut ctx, a_arr, w_arr, s_arr, n as i32, k as i32, is_int3,
                    )
                    .expect("nax_packed_matmul large scale");
                    assert_eq!(ctx.dtype_of(y_nax), mlx::mlx_dtype__MLX_FLOAT16);
                    let actual_nax = eval_f16_to_f32(&mut ctx, y_nax, m * n);
                    assert_close(
                        &actual_nax,
                        &expected,
                        &format!("large_scale_nax_int{}_m{m}", if is_int3 { 3 } else { 4 }),
                    );
                }
            }
        }
    }

    #[test]
    fn packed_op_3d_and_1d_shapeless_compile_handles_changing_batch_and_seq() {
        struct OpPayload {
            stream: mlx::mlx_stream,
            node: NodeDesc,
            use_fallback_direct: bool,
            w_std: Option<Array>,
            s_std: Option<Array>,
            b_std: Option<Array>,
            trace_calls: std::sync::atomic::AtomicUsize,
        }

        unsafe extern "C" fn trace_packed_op(
            res: *mut mlx::mlx_vector_array,
            inputs: mlx::mlx_vector_array,
            payload: *mut c_void,
        ) -> c_int {
            let p = unsafe { &*(payload as *const OpPayload) };
            p.trace_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut a_raw = unsafe { mlx::mlx_array_new() };
            if unsafe { mlx::mlx_vector_array_get(&mut a_raw, inputs, 0) } != 0 {
                return 1;
            }
            let a_owned = Array::from_raw(a_raw);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                p.stream,
                &crate::resources::OperationResources::UNMANAGED,
            );
            let a = ctx.keep(a_owned);
            let y = if p.use_fallback_direct {
                match quantized_matmul_affine4(
                    &mut ctx,
                    a,
                    p.w_std.as_ref().unwrap().as_raw(),
                    p.s_std.as_ref().unwrap().as_raw(),
                    p.b_std.as_ref().unwrap().as_raw(),
                ) {
                    Ok(y) => y,
                    Err(_) => return 1,
                }
            } else {
                ctx.bind(
                    &crate::engine::OutRef {
                        name: "a".to_string(),
                        external: false,
                        ctx_index: 0,
                        otype: FP16,
                    },
                    a,
                );
                if packed_op(&mut ctx, &p.node).is_err() {
                    return 1;
                }
                let y_ref = TensorRef {
                    name: "y".to_string(),
                    source: Src::Intermediate,
                    ctx_index: 0,
                    constant: false,
                    shape_const: false,
                    init: None,
                };
                match ctx.resolve(&y_ref) {
                    Ok(y) => y,
                    Err(_) => return 1,
                }
            };
            let mut out = VectorArray::new();
            out.append(y);
            unsafe { *res = out.into_raw() };
            0
        }

        let stream = Stream::new_default_gpu();
        let mut seed = 0x3141_5926_5358_9793u64;
        for is_int3 in [false, true] {
            let tiles = 2usize;
            let groups = 2usize;
            let n = tiles * 32;
            let k = groups * 32;
            let words = if is_int3 { 3 } else { 4 };
            let mask = if is_int3 { 0x7u32 } else { 0xfu32 };
            let zp = if is_int3 { 4.0f32 } else { 8.0f32 };

            let codes: Vec<u8> = (0..n * k)
                .map(|_| (next_u32(&mut seed) & mask) as u8)
                .collect();
            let s_vals: Vec<f32> = (0..n * groups)
                .map(|_| ((next_u32(&mut seed) % 11) as f32 + 1.0) * 0.03)
                .collect();
            let s_bits: Vec<u16> = s_vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
            let s_f16: Vec<f32> = s_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
            let s_packed = pack_lane_scales(&s_bits, tiles, groups);
            let w_packed = if is_int3 {
                pack_lane_int3(&codes, tiles, groups)
            } else {
                pack_lane_int4(&codes, tiles, groups)
            };
            let w_std_host = unsafe {
                unpack_packed_weights_host(w_packed.as_ptr().cast(), tiles, groups, is_int3)
            };
            let s_std_host =
                unsafe { unpack_packed_scales_host(s_packed.as_ptr().cast(), tiles, groups) };
            let b_std_host = unsafe {
                unpack_packed_biases_host(s_packed.as_ptr().cast(), tiles, groups, is_int3)
            };

            let node = NodeDesc {
                node_id: 0,
                name: "packed_3d_test".to_string(),
                op_type: OP.to_string(),
                domain: DOMAIN.to_string(),
                since_version: 1,
                compile_shape_safety: CompileShapeSafety::Shapeless,
                ints: Default::default(),
                floats: Default::default(),
                int_arrays: Default::default(),
                float_arrays: Default::default(),
                strings: Default::default(),
                string_arrays: Default::default(),
                tensors: Default::default(),
                inputs: vec![
                    TensorRef {
                        name: "a".to_string(),
                        source: Src::Intermediate,
                        ctx_index: 0,
                        constant: false,
                        shape_const: false,
                        init: None,
                    },
                    TensorRef {
                        name: format!("w3d_int{}", if is_int3 { 3 } else { 4 }),
                        source: Src::Initializer,
                        ctx_index: 0,
                        constant: true,
                        shape_const: false,
                        init: Some(InitData {
                            data: w_packed.as_ptr().cast(),
                            shape: vec![tiles as i64, groups as i64, 32, words as i64],
                            dtype: UINT32,
                            count: w_packed.len(),
                            owned: None,
                        }),
                    },
                    TensorRef {
                        name: format!("s3d_int{}", if is_int3 { 3 } else { 4 }),
                        source: Src::Initializer,
                        ctx_index: 0,
                        constant: true,
                        shape_const: false,
                        init: Some(InitData {
                            data: s_packed.as_ptr().cast(),
                            shape: vec![tiles as i64, groups as i64, 8, 4],
                            dtype: FP16,
                            count: s_packed.len(),
                            owned: None,
                        }),
                    },
                ],
                outputs: vec![crate::engine::OutRef {
                    name: "y".to_string(),
                    external: false,
                    ctx_index: 0,
                    otype: FP16,
                }],
                subgraphs: Vec::new(),
                qdq: None,
                gdn_updates_cols: None,
                lut4: None,
                packed_weight: None,
            };

            // Exercise both the actual `packed_op` handler (NAX on M5+, cached fallback on M1-M4)
            // and the direct affine fallback path under shapeless compile.
            for use_fallback_direct in [false, true] {
                // 3D [B, S, K] changing both B and S on a single shapeless trace.
                let payload = Box::new(OpPayload {
                    stream: stream.as_raw(),
                    node: node.clone(),
                    use_fallback_direct,
                    w_std: use_fallback_direct.then(|| {
                        Array::from_data(
                            w_std_host.as_ptr().cast(),
                            &[n as i32, (groups * 4) as i32],
                            mlx::mlx_dtype__MLX_UINT32,
                        )
                    }),
                    s_std: use_fallback_direct.then(|| {
                        Array::from_data(
                            s_std_host.as_ptr().cast(),
                            &[n as i32, groups as i32],
                            mlx::mlx_dtype__MLX_FLOAT16,
                        )
                    }),
                    b_std: use_fallback_direct.then(|| {
                        Array::from_data(
                            b_std_host.as_ptr().cast(),
                            &[n as i32, groups as i32],
                            mlx::mlx_dtype__MLX_FLOAT16,
                        )
                    }),
                    trace_calls: std::sync::atomic::AtomicUsize::new(0),
                });
                let base = Closure::new_func_payload(
                    trace_packed_op,
                    (&*payload as *const OpPayload).cast_mut().cast(),
                );
                let compiled =
                    Closure::compile(&base, true).expect("3D shapeless closure should compile");
                for &(b, s) in &[(1usize, 1usize), (2, 4), (3, 11)] {
                    let m = b * s;
                    let a_vals: Vec<f32> = (0..m * k)
                        .map(|_| ((next_u32(&mut seed) % 17) as f32 - 8.0) * 0.05)
                        .collect();
                    let a_bits: Vec<u16> = a_vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
                    let a_f16: Vec<f32> =
                        a_bits.iter().map(|&bits| f16_bits_to_f32(bits)).collect();
                    let a_arr = Array::from_data(
                        a_bits.as_ptr().cast(),
                        &[b as i32, s as i32, k as i32],
                        mlx::mlx_dtype__MLX_FLOAT16,
                    );
                    let mut ins = VectorArray::new();
                    ins.append(a_arr.as_raw());
                    let outs = compiled
                        .apply(&ins)
                        .expect("3D shapeless compiled apply should succeed");
                    assert_eq!(outs.size(), 1);
                    let mut eval_plan = Plan::new(Vec::new());
                    let mut eval_ctx = TranslationContext::new(
                        &mut eval_plan,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        stream.as_raw(),
                        &crate::resources::OperationResources::UNMANAGED,
                    );
                    let y = eval_ctx.keep(outs.get(0));
                    assert_eq!(
                        eval_ctx.shape_of(y),
                        vec![b as i32, s as i32, n as i32],
                        "3D output shape must track dynamic B and S"
                    );
                    let actual = eval_f16_to_f32(&mut eval_ctx, y, m * n);
                    let expected = ref_matmul(&a_f16, &codes, &s_f16, m, n, k, zp);
                    assert_close(
                        &actual,
                        &expected,
                        &format!(
                            "packed_op_3d_int{}_fb{use_fallback_direct}_{b}x{s}",
                            if is_int3 { 3 } else { 4 }
                        ),
                    );
                }
                assert_eq!(
                    payload
                        .trace_calls
                        .load(std::sync::atomic::Ordering::Relaxed),
                    1,
                    "3D shapeless compile should trace once across (1,1),(2,4),(3,11)"
                );

                // 1D [K] -> [N] activation rank.
                let a_vals: Vec<f32> = (0..k)
                    .map(|_| ((next_u32(&mut seed) % 17) as f32 - 8.0) * 0.05)
                    .collect();
                let a_bits: Vec<u16> = a_vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
                let a_f16: Vec<f32> = a_bits.iter().map(|&bits| f16_bits_to_f32(bits)).collect();
                let a_arr = Array::from_data(
                    a_bits.as_ptr().cast(),
                    &[k as i32],
                    mlx::mlx_dtype__MLX_FLOAT16,
                );
                let mut ins = VectorArray::new();
                ins.append(a_arr.as_raw());
                let outs = compiled.apply(&ins).expect("1D apply should succeed");
                let mut eval_plan = Plan::new(Vec::new());
                let mut eval_ctx = TranslationContext::new(
                    &mut eval_plan,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                );
                let y = eval_ctx.keep(outs.get(0));
                assert_eq!(eval_ctx.shape_of(y), vec![n as i32]);
                let actual = eval_f16_to_f32(&mut eval_ctx, y, n);
                let expected = ref_matmul(&a_f16, &codes, &s_f16, 1, n, k, zp);
                assert_close(
                    &actual,
                    &expected,
                    &format!(
                        "packed_op_1d_int{}_fb{use_fallback_direct}",
                        if is_int3 { 3 } else { 4 }
                    ),
                );
            }
        }
    }

    #[test]
    fn copy_to_aligned_realigns_offset_slice_without_buffer_sharing() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );

        // Create a byte buffer and slice at byte offset 8 (8 mod 16). Because the parent buffer
        // is only 8 bytes larger than the slice (<= 16384), mlx_copy would share the input buffer
        // and preserve the misaligned offset.
        let payload_u32: Vec<u32> = (0..64u32)
            .map(|i| 0x1357_9bdfu32 ^ (i * 0x0101_0101))
            .collect();
        let mut bytes = vec![0xaau8; 8 + payload_u32.len() * 4];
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
            .expect("slice at offset 8");
        let viewed = ctx
            .emit(|res, s| unsafe { mlx::mlx_view(res, sliced, mlx::mlx_dtype__MLX_UINT32, s) })
            .expect("view u32");
        let mut to_eval = VectorArray::new();
        to_eval.append(viewed);
        crate::mlx::eval(&to_eval).expect("eval viewed slice");
        assert!(
            !array_is_aligned(viewed, 16),
            "offset-8 slice must not report 16-byte alignment"
        );

        let aligned = copy_to_aligned(&ctx, viewed, 16).expect("copy_to_aligned");
        let mut eval_aligned = VectorArray::new();
        eval_aligned.append(aligned.as_raw());
        crate::mlx::eval(&eval_aligned).expect("aligned buffer must be directly eval-able");
        assert!(
            array_is_aligned(aligned.as_raw(), 16),
            "copy_to_aligned must produce a 16-byte aligned buffer"
        );
        let got = unsafe {
            std::slice::from_raw_parts(
                mlx::mlx_array_data_uint32(aligned.as_raw()),
                payload_u32.len(),
            )
        };
        assert_eq!(got, payload_u32.as_slice());
    }
}
