//! Direct paged-cache vector attention.
//! The default path preserves MLX's FP32 reduction order; fused GQA-4/8
//! (`ORT_MLX_PAGED_GQA4_D128`, enabled by default) uses pre-dot scaling and
//! 8-partition online softmax, and Qwen4 sparse kernels use post-dot scaling
//! and partition reductions.
// Adapted from MLX v0.32.4, mlx/backend/metal/kernels/sdpa_vector.h.
//
// Copyright (c) 2024 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#[cfg(test)]
use std::cell::Cell;
use std::ffi::CStr;
use std::sync::OnceLock;

#[cfg(test)]
thread_local! {
    static TEST_INT8_GATHER_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    static TEST_INT8_NAX_DECODE_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    static TEST_INT8_NAX_PREFILL_DISPATCHES: Cell<usize> = const { Cell::new(0) };
}

use std::ffi::{c_char, c_int};

use crate::engine::{MlxError, TranslationContext};
use crate::mlx::Array;
use crate::mlx::VectorArray;
use crate::sys::mlx;

const VECTOR_BODY: &str = r#"
    constexpr int BN = 32, BD = 32, E = D / BD;
    uint h = threadgroup_position_in_grid.x;
    uint row = TWO_PASS ? thread_position_in_threadgroup.y : threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint partition = TWO_PASS ? threadgroup_position_in_grid.z : sg;
    uint kh = h / (H / KV);
    int past = position[0], nq = position[1];
    int total = past + (CAUSAL ? int(row) + 1 : nq);
    int start = WINDOW > 0 ? max(0, past + int(row) - (WINDOW - 1)) : 0;
    int base_i = (start / PARTITIONS) * PARTITIONS + int(partition);
    if (base_i < start) base_i += PARTITIONS;
    float q[E], o[E];
    for (int j = 0; j < E; ++j) {
        q[j] = as_type<float>(SCALE_BITS) * float(query[(h * nq + row) * D + lane * E + j]);
        o[j] = 0.0f;
    }
    float maximum = -FLT_MAX, sum = 0.0f;
    for (int i = base_i; i < total; i += PARTITIONS) {
        size_t offset = 0;
        int source_row = i - past;
        if (i < past) {
            int physical = table[position[3] * position[2] + i / BLOCK];
            int slot = physical * BLOCK + i % BLOCK;
            offset = (size_t(slot) * KV + kh) * D;
            for (int j = 0; j < position[4]; ++j)
                if (position[j + 5] == slot)
                    source_row = j;
        }
        bool patched = source_row >= 0;
        float score = 0.0f;
        for (int j = 0; j < E; ++j) {
            uint d = lane * E + j;
            float k = !patched ? float(keys[offset + d]) : float(new_key[(kh * nq + source_row) * D + d]);
            score += q[j] * k;
        }
        score = simd_sum(score);
        float next = max(maximum, score);
        float factor = fast::exp(maximum - next), weight = fast::exp(score - next);
        maximum = next;
        sum = sum * factor + weight;
        for (int j = 0; j < E; ++j) {
            uint d = lane * E + j;
            float v = !patched ? float(values[offset + d]) : float(new_value[(kh * nq + source_row) * D + d]);
            o[j] = o[j] * factor + weight * v;
        }
    }
 "#;

const VECTOR_REDUCE: &str = r#"
    threadgroup float outputs[BN * BD];
    threadgroup float maxima[BN], sums[BN];
    if (lane == 0) {
        maxima[sg] = maximum;
        sums[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = maxima[lane];
    float next = simd_max(maximum);
    float factor = fast::exp(maximum - next);
    sum = simd_sum(sums[lane] * factor);
    for (int j = 0; j < E; ++j) {
        outputs[lane * BD + sg] = o[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[j] = simd_sum(outputs[sg * BD + lane] * factor);
        o[j] = sum == 0.0f ? o[j] : o[j] / sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0)
        for (int j = 0; j < E; ++j) output[(h * nq + row) * D + sg * E + j] = T(o[j]);
"#;

const VECTOR_PARTIALS: &str = r#"
    size_t index = (h * nq + row) * PARTITIONS + partition;
    if (lane == 0) {
        partial_sums[index] = sum;
        partial_maxima[index] = maximum;
    }
    for (int j = 0; j < E; ++j)
        output[index * D + lane * E + j] = o[j];
"#;

const PARTIALS_REDUCE: &str = r#"
    constexpr int BN = 32, BD = 32, E = D / BD;
    uint h = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int nq = position[1];
    size_t base = (h * nq + row) * PARTITIONS;
    float o[E] = {0};
    threadgroup float outputs[BN * BD];
    float sum = 0.0f, maximum = -FLT_MAX;
    for (int b = 0; b < PARTITIONS / BN; ++b)
        maximum = max(maximum, maxima[base + lane + BN * b]);
    maximum = simd_max(maximum);
    for (int b = 0; b < PARTITIONS / BN; ++b) {
        float factor = fast::exp(maxima[base + lane + BN * b] - maximum);
        sum += factor * sums[base + lane + BN * b];
    }
    sum = simd_sum(sum);
    for (int b = 0; b < PARTITIONS / BN; ++b) {
        float factor = fast::exp(maxima[base + sg + BN * b] - maximum);
        for (int j = 0; j < E; ++j)
            o[j] += factor * partials[(base + sg + BN * b) * D + lane * E + j];
    }
    for (int j = 0; j < E; ++j) {
        outputs[lane * BD + sg] = o[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[j] = simd_sum(outputs[sg * BD + lane]);
        o[j] = sum == 0.0f ? o[j] : o[j] / sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0)
        for (int j = 0; j < E; ++j)
            output[(h * nq + row) * D + sg * E + j] = T(o[j]);
"#;

fn architecture(ctx: &TranslationContext) -> Result<u8, MlxError> {
    static ARCHITECTURE: OnceLock<Result<u8, MlxError>> = OnceLock::new();
    ARCHITECTURE
        .get_or_init(|| {
            let mut device = unsafe { mlx::mlx_device_new() };
            let mut info = unsafe { mlx::mlx_device_info_new() };
            let mut value = std::ptr::null();
            let mut rc = unsafe { mlx::mlx_stream_get_device(&mut device, ctx.stream()) };
            if rc == 0 {
                rc = unsafe { mlx::mlx_device_info_get(&mut info, device) };
            }
            if rc == 0 {
                rc = unsafe {
                    mlx::mlx_device_info_get_string(&mut value, info, c"architecture".as_ptr())
                };
            }
            let result = if rc == 0 && !value.is_null() {
                unsafe { CStr::from_ptr(value) }
                    .to_bytes()
                    .last()
                    .copied()
                    .ok_or_else(|| "PagedAttention: empty GPU architecture; verify MLX device support".into())
            } else {
                Err(format!(
                    "PagedAttention: cannot read GPU architecture (status {rc}); verify MLX device support"
                ))
            };
            unsafe {
                mlx::mlx_device_info_free(info);
                mlx::mlx_device_free(device);
            }
            result
        })
        .clone()
}

fn partitions(architecture: u8, length: i32, queries: i32) -> i32 {
    // Match the FP32 dense fallback, whose KV heads have already been repeated.
    match architecture {
        b's' if length >= 1024 => {
            if queries > 8 && length <= 4096 {
                32
            } else if length <= 1024 || queries <= 4 {
                64
            } else if length <= 8192 {
                128
            } else if length <= 32768 {
                256
            } else if length <= 65536 {
                512
            } else {
                1024
            }
        }
        b'd' if length >= 1024 => {
            if queries <= 2 && length > 8192 {
                256
            } else if queries >= 6 && (16384..65536).contains(&length) {
                512
            } else if queries >= 6 && length >= 65536 {
                1024
            } else {
                128
            }
        }
        _ => 0,
    }
}

pub(super) fn gpu_stream(ctx: &TranslationContext) -> Result<bool, MlxError> {
    ctx.is_gpu_stream()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn vector(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array; 7],
    heads: i32,
    kv_heads: i32,
    head: i32,
    block: i32,
    max_blocks: i32,
    batch: i32,
    queries: i32,
    length: i32,
    causal: bool,
    window: i32,
    scale: f32,
) -> Result<mlx::mlx_array, MlxError> {
    let enable_gqa4_d128 = std::env::var("ORT_MLX_PAGED_GQA4_D128").as_deref() != Ok("0");
    vector_with_gqa4_d128(
        ctx,
        arrays,
        heads,
        kv_heads,
        head,
        block,
        max_blocks,
        batch,
        queries,
        length,
        causal,
        window,
        scale,
        enable_gqa4_d128,
    )
}

/// Eligibility predicate for the single-pass fused GQA-4/8 `head_dim=128` decode kernel.
/// On non-NAX GPUs (M4), only `queries in 7..=8` is eligible (M4 regresses at 4 queries and
/// intermediate query counts 5..=6 are unbenchmarked on M4); Metal 4.0 NAX GPUs (M5+) enable
/// `queries in 4..=8`.
fn gqa4_d128_eligible(
    heads: i32,
    kv_heads: i32,
    head: i32,
    queries: i32,
    effective_len: i32,
    has_nax: bool,
) -> bool {
    let query_ok = (7..=8).contains(&queries) || ((4..=6).contains(&queries) && has_nax);
    head == 128
        && kv_heads > 0
        && heads % kv_heads == 0
        && matches!(heads / kv_heads, 4 | 8)
        && query_ok
        && effective_len <= 4096
}

#[allow(clippy::too_many_arguments)]
fn vector_with_gqa4_d128(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array; 7],
    heads: i32,
    kv_heads: i32,
    head: i32,
    block: i32,
    max_blocks: i32,
    batch: i32,
    queries: i32,
    length: i32,
    causal: bool,
    window: i32,
    scale: f32,
    enable_gqa4_d128: bool,
) -> Result<mlx::mlx_array, MlxError> {
    let effective_len = if window > 0 {
        length.min(window.saturating_add(queries - 1))
    } else {
        length
    };
    let partitions = if effective_len < 1024 {
        0
    } else {
        partitions(architecture(ctx)?, effective_len, queries)
    };
    let two_pass = partitions > 0;
    let templates = [
        (c"H", heads),
        (c"KV", kv_heads),
        (c"D", head),
        (c"BLOCK", block),
        (c"CAUSAL", i32::from(causal)),
        (c"WINDOW", window.max(0)),
        (c"TWO_PASS", i32::from(two_pass)),
        (c"PARTITIONS", if two_pass { partitions } else { 32 }),
        (c"SCALE_BITS", scale.to_bits() as i32),
    ];
    let names = [
        "query",
        "keys",
        "values",
        "table",
        "new_key",
        "new_value",
        "position",
    ];
    let shape = vec![1, heads, queries, head];
    if enable_gqa4_d128
        && gqa4_d128_eligible(
            heads,
            kv_heads,
            head,
            queries,
            effective_len,
            crate::ops::packed_matmul::supports_nax_matmul(ctx),
        )
        && [arrays[0], arrays[1], arrays[2], arrays[4], arrays[5]]
            .iter()
            .all(|&a| ctx.dtype_of(a) == mlx::mlx_dtype__MLX_FLOAT16)
    {
        const FUSED_GQA4_D128: &str = r#"
    constexpr int H_GROUP = 4;
    constexpr int PARTITIONS = 8;
    const uint hg = threadgroup_position_in_grid.x;
    const uint h_base = hg * H_GROUP;
    const uint row = threadgroup_position_in_grid.y;
    const uint partition = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint kh = h_base / (H / KV);
    const int past = position[0], nq = position[1], max_blocks = position[2], batch = position[3];
    const int total = past + (CAUSAL ? int(row) + 1 : nq);
    const int start = WINDOW > 0 ? max(0, past + int(row) - (WINDOW - 1)) : 0;
    const int n_patches = clamp(position[4], 0, 8);
    int patch_slots[8];
    bool has_patches = false;
    for (int j = 0; j < n_patches; ++j) {
        int ps = position[j + 5];
        patch_slots[j] = ps;
        if (ps >= 0) has_patches = true;
    }
    const uint d = lane * 4;
    const float scale = as_type<float>(SCALE_BITS);
    float4 q[H_GROUP], o[H_GROUP];
    float maximum[H_GROUP], sum[H_GROUP];
#pragma unroll
    for (int g = 0; g < H_GROUP; ++g) {
        q[g] = float4(*reinterpret_cast<const device half4*>(
            query + ((h_base + g) * nq + row) * 128 + d)) * scale;
        o[g] = float4(0.0f);
        maximum[g] = -INFINITY;
        sum[g] = 0.0f;
    }
    bool had_nonfin_v = false;
    for (int i = start + int(partition); i < total; i += PARTITIONS) {
        size_t offset = 0;
        int slot = -1;
        if (i < past) {
            int physical = table[batch * max_blocks + i / BLOCK];
            slot = physical * BLOCK + i % BLOCK;
            offset = (size_t(slot) * KV + kh) * 128 + d;
        }
        int source_row = i - past;
        if (i < past && has_patches) {
            for (int j = 0; j < n_patches; ++j) {
                if (patch_slots[j] >= 0 && slot == patch_slots[j]) source_row = j;
            }
        }
        const bool patched = source_row >= 0;
        const size_t n_off = patched ? ((kh * nq + source_row) * 128 + d) : 0;
        const float4 kv_k = float4(*reinterpret_cast<const device half4*>(
            !patched ? (keys + offset) : (new_key + n_off)));
        const float4 kv_v = float4(*reinterpret_cast<const device half4*>(
            !patched ? (values + offset) : (new_value + n_off)));
        if (!all(isfinite(kv_v))) had_nonfin_v = true;
#pragma unroll
        for (int g = 0; g < H_GROUP; ++g) {
            const float score = simd_sum(dot(q[g], kv_k));
            if (isnan(score) || isnan(maximum[g])) {
                maximum[g] = NAN;
                sum[g] = NAN;
                o[g] = float4(NAN);
            } else if (score == -INFINITY) {
                o[g] += 0.0f * kv_v;
            } else if (sum[g] == 0.0f) {
                maximum[g] = score;
                sum[g] = 1.0f;
                o[g] += kv_v;
            } else if (score > maximum[g]) {
                const float factor = fast::exp(maximum[g] - score);
                maximum[g] = score;
                sum[g] = sum[g] * factor + 1.0f;
                o[g] = o[g] * factor + kv_v;
            } else {
                const float weight = fast::exp(score - maximum[g]);
                sum[g] += weight;
                o[g] += weight * kv_v;
            }
        }
    }
    threadgroup float4 states[PARTITIONS][32];
    threadgroup float maxima[PARTITIONS], sums[PARTITIONS], factors[PARTITIONS], mass, peak_tg;
    threadgroup uint nonfin_v_part[PARTITIONS];
    if (lane == 0) nonfin_v_part[partition] = 0u;
    if (simd_any(had_nonfin_v) && lane == 0) nonfin_v_part[partition] = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool row_has_nonfin_v =
        (nonfin_v_part[0] | nonfin_v_part[1] | nonfin_v_part[2] | nonfin_v_part[3] |
         nonfin_v_part[4] | nonfin_v_part[5] | nonfin_v_part[6] | nonfin_v_part[7]) != 0u;
#pragma unroll
    for (int g = 0; g < H_GROUP; ++g) {
        if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            maxima[partition] = maximum[g];
            sums[partition] = sum[g];
        }
        states[partition][d >> 2] = o[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (partition == 0) {
            const bool active = lane < PARTITIONS && sums[lane] != 0.0f;
            const bool any_nan = simd_any(active && (isnan(sums[lane]) || isnan(maxima[lane])));
            const float part_max = active ? maxima[lane] : -FLT_MAX;
            const float peak = any_nan ? NAN : simd_max(part_max);
            const float factor = active ? fast::exp(part_max - peak) : 0.0f;
            const float total_s = simd_sum(active ? sums[lane] * factor : 0.0f);
            if (lane < PARTITIONS) factors[lane] = factor;
            if (lane == 0) {
                mass = total_s;
                peak_tg = peak;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_has_nonfin_v) {
            // Replay PV directly against the global peak so chained online rescalings cannot
            // preserve an Inf whose final FP32 softmax weight underflows to 0.0f (0 * Inf = NaN).
            const float pk = peak_tg;
            float4 o_exact = float4(0.0f);
            for (int i = start + int(partition); i < total; i += PARTITIONS) {
                size_t offset = 0;
                int slot = -1;
                if (i < past) {
                    int physical = table[batch * max_blocks + i / BLOCK];
                    slot = physical * BLOCK + i % BLOCK;
                    offset = (size_t(slot) * KV + kh) * 128 + d;
                }
                int source_row = i - past;
                if (i < past && has_patches) {
                    for (int j = 0; j < n_patches; ++j) {
                        if (patch_slots[j] >= 0 && slot == patch_slots[j]) source_row = j;
                    }
                }
                const bool patched = source_row >= 0;
                const size_t n_off = patched ? ((kh * nq + source_row) * 128 + d) : 0;
                const float4 kv_k = float4(*reinterpret_cast<const device half4*>(
                    !patched ? (keys + offset) : (new_key + n_off)));
                const float4 kv_v = float4(*reinterpret_cast<const device half4*>(
                    !patched ? (values + offset) : (new_value + n_off)));
                const float score = simd_sum(dot(q[g], kv_k));
                const float w = (isnan(score) || isnan(pk)) ? NAN
                    : (score == -INFINITY ? 0.0f : fast::exp(score - pk));
                o_exact += w * kv_v;
            }
            states[partition][d >> 2] = o_exact;
            if (partition == 0 && lane < PARTITIONS) factors[lane] = 1.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (partition < 4) {
            const uint col = partition * 32 + lane;
            float value = 0.0f;
#pragma unroll
            for (int p = 0; p < PARTITIONS; ++p) value += factors[p] * states[p][col >> 2][col & 3];
            output[((h_base + g) * nq + row) * 128 + col] =
                half(mass == 0.0f ? value : value / mass);
        }
    }
"#;
        let templates = [
            (c"H", heads),
            (c"KV", kv_heads),
            (c"BLOCK", block),
            (c"CAUSAL", i32::from(causal)),
            (c"WINDOW", window.max(0)),
            (c"SCALE_BITS", scale.to_bits() as i32),
        ];
        let results = dispatch(
            ctx,
            c"onnxrt_mlx_paged_gqa4_d128_fused",
            FUSED_GQA4_D128,
            &names,
            arrays,
            &templates,
            &[("output", shape, mlx::mlx_dtype__MLX_FLOAT16)],
            [(heads / 4) * 256, queries, 1],
            [256, 1, 1],
        )?;
        let _ = (max_blocks, batch);
        ctx.mark_fast("mlx_paged_gqa4_d128_fused");
        return Ok(results[0]);
    }
    let mut specs = vec![("output", shape.clone(), mlx::mlx_dtype__MLX_FLOAT16)];
    if two_pass {
        specs = vec![
            (
                "output",
                vec![heads, queries, partitions, head],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_sums",
                vec![heads, queries, partitions],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_maxima",
                vec![heads, queries, partitions],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
        ];
    }
    static VECTOR_TWO_PASS_SRC: OnceLock<String> = OnceLock::new();
    static VECTOR_ONE_PASS_SRC: OnceLock<String> = OnceLock::new();
    let source = if two_pass {
        VECTOR_TWO_PASS_SRC.get_or_init(|| format!("{VECTOR_BODY}{VECTOR_PARTIALS}"))
    } else {
        VECTOR_ONE_PASS_SRC.get_or_init(|| format!("{VECTOR_BODY}{VECTOR_REDUCE}"))
    };
    let results = dispatch(
        ctx,
        c"onnxrt_mlx_paged_vector",
        source,
        &names,
        arrays,
        &templates,
        &specs,
        [
            heads * if two_pass { 32 } else { 1024 },
            queries,
            if two_pass { partitions } else { 1 },
        ],
        [
            if two_pass { 32 } else { 1024 },
            if two_pass { queries } else { 1 },
            1,
        ],
    )?;
    if !two_pass {
        return Ok(results[0]);
    }
    let reduce_inputs = [results[0], results[1], results[2], arrays[6]];
    let reduced = dispatch(
        ctx,
        c"onnxrt_mlx_paged_vector_reduce",
        PARTIALS_REDUCE,
        &["partials", "sums", "maxima", "position"],
        &reduce_inputs,
        &templates,
        &[("output", shape, mlx::mlx_dtype__MLX_FLOAT16)],
        [heads * 1024, queries, 1],
        [1024, 1, 1],
    )?;
    let _ = (max_blocks, batch);
    Ok(reduced[0])
}

pub(super) fn sparse_qwen4(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array; 9],
    queries: i32,
    block: i32,
    capacity: i32,
    scale: f32,
    fused: bool,
) -> Result<mlx::mlx_array, MlxError> {
    let (heads, head, partitions) = (16, 256, if fused { 8 } else { 32 });
    let h_group = 1;
    let part_shape = vec![heads, queries, partitions];
    let templates = [
        (c"D", head),
        (c"BLOCK", block),
        (c"CAPACITY", capacity),
        (c"PARTITIONS", partitions),
        (c"FUSED", i32::from(fused)),
        (c"H_GROUP", h_group),
        (c"SCALE_BITS", scale.to_bits() as i32),
    ];
    let inputs = [
        "query",
        "keys",
        "values",
        "table",
        "new_key",
        "new_value",
        "position",
        "ids",
        "counts",
    ];
    if fused {
        const FUSED_BODY: &str = concat!(
            include_str!("qwen4_sparse_attention.metal"),
            include_str!("qwen4_sparse_attention_merge.metal")
        );
        let threads = partitions * 32;
        return Ok(dispatch(
            ctx,
            c"onnxrt_mlx_qwen4_sparse_fused",
            FUSED_BODY,
            &inputs,
            arrays,
            &templates,
            &[(
                "output",
                vec![1, heads, queries, head],
                mlx::mlx_dtype__MLX_FLOAT16,
            )],
            [(heads / h_group) * threads, queries, 1],
            [threads, 1, 1],
        )?[0]);
    }

    const PARTIALS_BODY: &str = concat!(
        include_str!("qwen4_sparse_attention.metal"),
        r#"
    const size_t index = (h_base * nq + row) * PARTITIONS + partition;
    if (lane == 0) {
        partial_sums[index] = saw_valid[0] ? sum[0] : -1.0f;
        partial_maxima[index] = maximum[0];
    }
    *reinterpret_cast<device float4*>(output + index * D + d) = o0[0];
    *reinterpret_cast<device float4*>(output + index * D + d + 4) = o1[0];
    "#
    );
    const SPARSE_PARTIALS_REDUCE: &str = r#"
    constexpr int BN = 32, BD = 32, E = D / BD;
    uint h = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int nq = position[1];
    size_t base = (h * nq + row) * PARTITIONS;
    float o[E] = {0};
    threadgroup float outputs[BN * BD];
    bool any_selected = false;
    bool any_mass = false;
    bool any_nan = false;
    float maximum = -FLT_MAX;
    for (int b = 0; b < PARTITIONS / BN; ++b) {
        float ps = sums[base + lane + BN * b];
        float pm = maxima[base + lane + BN * b];
        bool sel = !(ps < 0.0f);
        bool hm = !(ps <= 0.0f);
        any_selected = any_selected || sel;
        any_mass = any_mass || hm;
        any_nan = any_nan || (hm && (isnan(ps) || isnan(pm)));
        if (hm) maximum = max(maximum, pm);
    }
    any_selected = simd_any(any_selected);
    any_mass = simd_any(any_mass);
    any_nan = simd_any(any_nan);
    maximum = any_nan ? NAN : simd_max(maximum);
    float sum = 0.0f;
    for (int b = 0; b < PARTITIONS / BN; ++b) {
        float ps = sums[base + lane + BN * b];
        float pm = maxima[base + lane + BN * b];
        if (!(ps <= 0.0f)) {
            float factor = (pm == maximum && isfinite(pm)) ? 1.0f : fast::exp(pm - maximum);
            sum += factor * ps;
        }
    }
    sum = simd_sum(sum);
    for (int b = 0; b < PARTITIONS / BN; ++b) {
        float ps = sums[base + sg + BN * b];
        float pm = maxima[base + sg + BN * b];
        bool sel = !(ps < 0.0f);
        bool hm = !(ps <= 0.0f);
        float factor = hm
            ? ((pm == maximum && isfinite(pm)) ? 1.0f : fast::exp(pm - maximum))
            : (sel ? 1.0f : 0.0f);
        for (int j = 0; j < E; ++j)
            o[j] += factor * partials[(base + sg + BN * b) * D + lane * E + j];
    }
    for (int j = 0; j < E; ++j) {
        outputs[lane * BD + sg] = o[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[j] = simd_sum(outputs[sg * BD + lane]);
        o[j] = !any_selected ? 0.0f : (!any_mass ? NAN : o[j] / sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0)
        for (int j = 0; j < E; ++j)
            output[(h * nq + row) * D + sg * E + j] = half(o[j]);
"#;
    let f32t = mlx::mlx_dtype__MLX_FLOAT32;
    let partials = dispatch(
        ctx,
        c"onnxrt_mlx_qwen4_sparse_partials",
        PARTIALS_BODY,
        &inputs,
        arrays,
        &templates,
        &[
            ("output", vec![heads, queries, partitions, head], f32t),
            ("partial_sums", part_shape.clone(), f32t),
            ("partial_maxima", part_shape, f32t),
        ],
        [heads * 32, queries, partitions],
        [32, 1, 1],
    )?;
    let reduced = dispatch(
        ctx,
        c"onnxrt_mlx_qwen4_sparse_reduce",
        SPARSE_PARTIALS_REDUCE,
        &["partials", "sums", "maxima", "position"],
        &[partials[0], partials[1], partials[2], arrays[6]],
        &templates,
        &[(
            "output",
            vec![1, heads, queries, head],
            mlx::mlx_dtype__MLX_FLOAT16,
        )],
        [heads * 1024, queries, 1],
        [1024, 1, 1],
    )?;
    Ok(reduced[0])
}

unsafe extern "C" {
    fn onnxrt_mlx_qwen4_sparse_attn_gqa8(
        result: *mut mlx::mlx_array,
        q: mlx::mlx_array,
        k_cache: mlx::mlx_array,
        v_cache: mlx::mlx_array,
        block_table: mlx::mlx_array,
        new_k: mlx::mlx_array,
        new_v: mlx::mlx_array,
        ids: mlx::mlx_array,
        counts: mlx::mlx_array,
        past: i32,
        nq: u32,
        block_size: u32,
        capacity: u32,
        scale: f32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_qwen4_qsa_indexer(
        out_ids: *mut mlx::mlx_array,
        out_counts: *mut mlx::mlx_array,
        out_stored_keys: *mut mlx::mlx_array,
        out_new_pending: *mut mlx::mlx_array,
        out_updates: *mut mlx::mlx_array,
        query: mlx::mlx_array,
        key: mlx::mlx_array,
        q_norm: mlx::mlx_array,
        k_norm: mlx::mlx_array,
        cos: mlx::mlx_array,
        sin: mlx::mlx_array,
        state: mlx::mlx_array,
        pending: mlx::mlx_array,
        rows: u32,
        old_len: u32,
        positions: u32,
        budget_blocks: u32,
        width: u32,
        capture: u32,
        capture_count: u32,
        epsilon: f32,
        scale: f32,
        sort_descending: u32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_sparse_sdpa_sanitize(
        out_k_clean: *mut mlx::mlx_array,
        out_v_clean: *mut mlx::mlx_array,
        out_bad_flag: *mut mlx::mlx_array,
        q: mlx::mlx_array,
        k: mlx::mlx_array,
        v: mlx::mlx_array,
        mask: mlx::mlx_array,
        scale: f32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
    fn onnxrt_mlx_sparse_sdpa_nonfin_fixup(
        out_result: *mut mlx::mlx_array,
        q: mlx::mlx_array,
        k: mlx::mlx_array,
        v: mlx::mlx_array,
        mask: mlx::mlx_array,
        fast_o: mlx::mlx_array,
        bad_flag: mlx::mlx_array,
        scale: f32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;
}

fn c_err_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen4_qsa_indexer(
    ctx: &mut TranslationContext,
    query: mlx::mlx_array,
    key: mlx::mlx_array,
    q_norm: mlx::mlx_array,
    k_norm: mlx::mlx_array,
    cos: mlx::mlx_array,
    sin: mlx::mlx_array,
    state: mlx::mlx_array,
    pending: mlx::mlx_array,
    rows: u32,
    old_len: u32,
    positions: u32,
    budget_blocks: u32,
    width: u32,
    capture: u32,
    capture_count: u32,
    epsilon: f32,
    scale: f32,
    sort_descending: bool,
) -> Result<[mlx::mlx_array; 5], MlxError> {
    let mut err = [0 as c_char; 256];
    let mut outs = [mlx::mlx_array {
        ctx: std::ptr::null_mut(),
    }; 5];
    let rc = unsafe {
        onnxrt_mlx_qwen4_qsa_indexer(
            &mut outs[0],
            &mut outs[1],
            &mut outs[2],
            &mut outs[3],
            &mut outs[4],
            query,
            key,
            q_norm,
            k_norm,
            cos,
            sin,
            state,
            pending,
            rows,
            old_len,
            positions,
            budget_blocks,
            width,
            capture,
            capture_count,
            epsilon,
            scale,
            u32::from(sort_descending),
            ctx.stream(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if rc != 0 {
        for a in outs {
            if !a.ctx.is_null() {
                unsafe { mlx::mlx_array_free(a) };
            }
        }
        return Err(format!("Qwen4QsaIndexer failed: {}", c_err_string(&err)));
    }
    Ok([
        ctx.keep(Array::from_raw(outs[0])),
        ctx.keep(Array::from_raw(outs[1])),
        ctx.keep(Array::from_raw(outs[2])),
        ctx.keep(Array::from_raw(outs[3])),
        ctx.keep(Array::from_raw(outs[4])),
    ])
}

pub(crate) fn sparse_sdpa_sanitize(
    ctx: &mut TranslationContext,
    q: mlx::mlx_array,
    k: mlx::mlx_array,
    v: mlx::mlx_array,
    mask: mlx::mlx_array,
    scale: f32,
) -> Result<[mlx::mlx_array; 3], MlxError> {
    let mut err = [0 as c_char; 256];
    let mut outs = [mlx::mlx_array {
        ctx: std::ptr::null_mut(),
    }; 3];
    let rc = unsafe {
        onnxrt_mlx_sparse_sdpa_sanitize(
            &mut outs[0],
            &mut outs[1],
            &mut outs[2],
            q,
            k,
            v,
            mask,
            scale,
            ctx.stream(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if rc != 0 {
        for a in outs {
            if !a.ctx.is_null() {
                unsafe { mlx::mlx_array_free(a) };
            }
        }
        return Err(format!("SparseSdpaSanitize failed: {}", c_err_string(&err)));
    }
    Ok([
        ctx.keep(Array::from_raw(outs[0])),
        ctx.keep(Array::from_raw(outs[1])),
        ctx.keep(Array::from_raw(outs[2])),
    ])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sparse_sdpa_nonfin_fixup(
    ctx: &mut TranslationContext,
    q: mlx::mlx_array,
    k: mlx::mlx_array,
    v: mlx::mlx_array,
    mask: mlx::mlx_array,
    fast_o: mlx::mlx_array,
    bad_flag: mlx::mlx_array,
    scale: f32,
) -> Result<mlx::mlx_array, MlxError> {
    let mut err = [0 as c_char; 256];
    let mut out = mlx::mlx_array {
        ctx: std::ptr::null_mut(),
    };
    let rc = unsafe {
        onnxrt_mlx_sparse_sdpa_nonfin_fixup(
            &mut out,
            q,
            k,
            v,
            mask,
            fast_o,
            bad_flag,
            scale,
            ctx.stream(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if rc != 0 {
        if !out.ctx.is_null() {
            unsafe { mlx::mlx_array_free(out) };
        }
        return Err(format!(
            "SparseSdpaNonfinFixup failed: {}",
            c_err_string(&err)
        ));
    }
    Ok(ctx.keep(Array::from_raw(out)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen4_sparse_attn_gqa8(
    ctx: &mut TranslationContext,
    q: mlx::mlx_array,
    k_cache: mlx::mlx_array,
    v_cache: mlx::mlx_array,
    block_table: mlx::mlx_array,
    new_k: mlx::mlx_array,
    new_v: mlx::mlx_array,
    ids: mlx::mlx_array,
    counts: mlx::mlx_array,
    past: i32,
    nq: u32,
    block_size: u32,
    capacity: u32,
    scale: f32,
) -> Result<mlx::mlx_array, MlxError> {
    let mut err = [0 as c_char; 256];
    ctx.emit(|res, stream| unsafe {
        onnxrt_mlx_qwen4_sparse_attn_gqa8(
            res,
            q,
            k_cache,
            v_cache,
            block_table,
            new_k,
            new_v,
            ids,
            counts,
            past,
            nq,
            block_size,
            capacity,
            scale,
            stream,
            err.as_mut_ptr(),
            err.len(),
        )
    })
    .map_err(|_| format!("Qwen4SparseAttnGqa8 failed: {}", c_err_string(&err)))
}

const INT8_DF_HEADER: &str = r#"
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

inline bool ort_is_nan_bits(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool ort_is_inf_bits(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) == 0x7F800000u;
}

inline bool ort_is_zero_bits(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) == 0u;
}

inline bool ort_is_subnormal_bits(float x) {
    uint mag = as_type<uint>(x) & 0x7FFFFFFFu;
    return mag != 0u && mag < 0x00800000u;
}

inline float ort_unpack_finite_f32(float x, thread int& exp) {
    uint bits = as_type<uint>(x);
    uint sign = bits & 0x80000000u;
    uint mag = bits & 0x7FFFFFFFu;
    if (mag == 0u) {
        exp = 0;
        return as_type<float>(sign);
    }
    int raw_e = int(mag >> 23);
    uint mant = mag & 0x007FFFFFu;
    if (raw_e == 0) {
        int shift = int(clz(mant)) - 8;
        mant = (mant << uint(shift)) & 0x007FFFFFu;
        exp = -125 - shift;
    } else {
        exp = raw_e - 126;
    }
    return as_type<float>(sign | 0x3F000000u | mant);
}

inline float ort_safe_ldexp(float m, int exp) {
    if (ort_is_zero_bits(m) || ort_is_nan_bits(m) || ort_is_inf_bits(m)) {
        return m;
    }
    int em = 0;
    float fm = ort_unpack_finite_f32(m, em);
    uint fbits = as_type<uint>(fm);
    uint sign = fbits & 0x80000000u;
    uint mant = fbits & 0x007FFFFFu;
    int cexp = clamp(exp, -10000, 10000);
    int total_e = em + cexp;
    if (total_e > 128) {
        return as_type<float>(sign | 0x7F800000u);
    }
    if (total_e <= -126) {
        if (total_e < -149) {
            return as_type<float>(sign);
        }
        uint mant24 = 0x00800000u | mant;
        uint rshift = uint(-125 - total_e);
        uint sub = mant24 >> rshift;
        uint rem = mant24 & ((1u << rshift) - 1u);
        uint half_bit = 1u << (rshift - 1u);
        if (rem > half_bit || (rem == half_bit && (sub & 1u) != 0u)) {
            sub += 1u;
        }
        return as_type<float>(sign | sub);
    }
    return as_type<float>(sign | (uint(total_e + 126) << 23) | mant);
}

inline float2 ort_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

inline float2 ort_two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

inline void ort_df_add_df(thread float& hi, thread float& lo, float b_hi, float b_lo) {
    float2 s = ort_two_sum(hi, b_hi);
    float2 t = ort_two_sum(lo, b_lo);
    float2 c = ort_two_sum(s.x, s.y + t.x);
    float2 r = ort_two_sum(c.x, c.y + t.y);
    hi = r.x;
    lo = r.y;
}

inline void ort_df_add_prod(thread float& hi, thread float& lo, float a, float b) {
    float2 p = ort_two_prod(a, b);
    ort_df_add_df(hi, lo, p.x, p.y);
}

inline void ort_df_scale(thread float& hi, thread float& lo, float f) {
    float2 p = ort_two_prod(hi, f);
    float2 r = ort_two_sum(p.x, fma(lo, f, p.y));
    hi = r.x;
    lo = r.y;
}

inline void ort_df_scale_ldexp(thread float& hi, thread float& lo, float cf, int ck) {
    ort_df_scale(hi, lo, cf);
    hi = ort_safe_ldexp(hi, ck);
    lo = ort_safe_ldexp(lo, ck);
}

inline bool ort_df_gt(float a_hi, float a_lo, float b_hi, float b_lo) {
    return (a_hi > b_hi) || (a_hi == b_hi && a_lo > b_lo);
}

inline bool ort_df_lt(float a_hi, float a_lo, float b_hi, float b_lo) {
    return (a_hi < b_hi) || (a_hi == b_hi && a_lo < b_lo);
}

inline void ort_df_mul_df(thread float& a_hi, thread float& a_lo, float b_hi, float b_lo) {
    float2 p = ort_two_prod(a_hi, b_hi);
    float err = fma(a_hi, b_lo, fma(a_lo, b_hi, p.y));
    float2 r = ort_two_sum(p.x, err);
    a_hi = r.x;
    a_lo = r.y;
}

inline float2 ort_df_sub_df(float a_hi, float a_lo, float b_hi, float b_lo) {
    if (ort_is_nan_bits(a_hi) || ort_is_nan_bits(b_hi)) {
        return float2(as_type<float>(0x7FC00000u), 0.0f);
    }
    if (ort_is_inf_bits(a_hi) || ort_is_inf_bits(b_hi)) {
        return float2(a_hi - b_hi, 0.0f);
    }
    float diff_hi = a_hi - b_hi;
    if (ort_is_inf_bits(diff_hi)) {
        return float2(diff_hi, 0.0f);
    }
    float hi = a_hi;
    float lo = a_lo;
    ort_df_add_df(hi, lo, -b_hi, -b_lo);
    return float2(hi, lo);
}

inline float ort_df_sub_f32(float a_hi, float a_lo, float b_hi, float b_lo) {
    float2 d = ort_df_sub_df(a_hi, a_lo, b_hi, b_lo);
    return d.x + d.y;
}

// Extended-exponent double-float logit score: represents (hi + lo) * 2^exp.
// Normal scores (|x| < 2^120) use exp == 0; huge finite scores (|x| >= 2^120) store
// |hi| in [2^63, 2^64) with exp >= 57 so finite logits > FLT_MAX never overflow to +-inf.
struct OrtScore {
    float hi;
    float lo;
    int exp;
};

inline OrtScore ort_score_from_f32(float x) {
    return {x, 0.0f, 0};
}

inline OrtScore ort_score_neg_inf() {
    return {-INFINITY, 0.0f, 0};
}

inline OrtScore ort_score_pos_inf() {
    return {INFINITY, 0.0f, 0};
}

inline OrtScore ort_score_nan() {
    return {as_type<float>(0x7FC00000u), 0.0f, 0};
}

inline bool ort_score_is_nan(OrtScore s) {
    return ort_is_nan_bits(s.hi) || ort_is_nan_bits(s.lo);
}

inline bool ort_score_is_finite(OrtScore s) {
    return ((as_type<uint>(s.hi) & 0x7FFFFFFFu) < 0x7F800000u) && !ort_is_nan_bits(s.lo);
}

inline bool ort_score_is_neg_inf(OrtScore s) {
    return s.exp == 0 && s.hi == -INFINITY;
}

inline OrtScore ort_score_from_df_ldexp(float hi, float lo, int shift) {
    float2 norm = ort_two_sum(hi, lo);
    if (ort_is_nan_bits(norm.x) || ort_is_nan_bits(norm.y)) {
        return ort_score_nan();
    }
    if (ort_is_inf_bits(norm.x) || ort_is_zero_bits(norm.x)) {
        return {norm.x, 0.0f, 0};
    }
    int em = 0;
    (void)ort_unpack_finite_f32(norm.x, em);
    int cshift = clamp(shift, -10000, 10000);
    int total_e = em + cshift;
    if (total_e <= 120) {
        return {ort_safe_ldexp(norm.x, cshift), ort_safe_ldexp(norm.y, cshift), 0};
    }
    int extra = total_e - 64;
    int adj = 64 - em;
    return {ort_safe_ldexp(norm.x, adj), ort_safe_ldexp(norm.y, adj), extra};
}

inline bool ort_score_gt(OrtScore a, OrtScore b) {
    if (ort_score_is_nan(a) || ort_score_is_nan(b)) {
        return false;
    }
    if (!ort_score_is_finite(a) || !ort_score_is_finite(b)) {
        return a.hi > b.hi;
    }
    if (a.exp == b.exp) {
        return ort_df_gt(a.hi, a.lo, b.hi, b.lo);
    }
    if (a.exp > b.exp) {
        int diff_e = a.exp - b.exp;
        if (diff_e > 120) {
            return a.hi > 0.0f;
        }
        return ort_df_gt(
            a.hi, a.lo, ort_safe_ldexp(b.hi, -diff_e), ort_safe_ldexp(b.lo, -diff_e));
    }
    int diff_e = b.exp - a.exp;
    if (diff_e > 120) {
        return b.hi < 0.0f;
    }
    return ort_df_gt(
        ort_safe_ldexp(a.hi, -diff_e), ort_safe_ldexp(a.lo, -diff_e), b.hi, b.lo);
}

inline bool ort_score_lt(OrtScore a, OrtScore b) {
    return ort_score_gt(b, a);
}

inline bool ort_score_eq(OrtScore a, OrtScore b) {
    if (ort_score_is_nan(a) || ort_score_is_nan(b)) {
        return false;
    }
    if (!ort_score_is_finite(a) || !ort_score_is_finite(b)) {
        return a.hi == b.hi;
    }
    if (a.exp == b.exp) {
        return a.hi == b.hi && a.lo == b.lo;
    }
    if (a.exp > b.exp) {
        int diff_e = a.exp - b.exp;
        if (diff_e > 120) {
            return false;
        }
        return a.hi == ort_safe_ldexp(b.hi, -diff_e)
            && a.lo == ort_safe_ldexp(b.lo, -diff_e);
    }
    int diff_e = b.exp - a.exp;
    if (diff_e > 120) {
        return false;
    }
    return ort_safe_ldexp(a.hi, -diff_e) == b.hi
        && ort_safe_ldexp(a.lo, -diff_e) == b.lo;
}

inline float2 ort_score_sub_df(OrtScore a, OrtScore b) {
    if (ort_score_is_nan(a) || ort_score_is_nan(b)) {
        return float2(as_type<float>(0x7FC00000u), 0.0f);
    }
    if (!ort_score_is_finite(a) || !ort_score_is_finite(b)) {
        return float2(a.hi - b.hi, 0.0f);
    }
    float2 d;
    int shift;
    if (a.exp == b.exp) {
        d = ort_df_sub_df(a.hi, a.lo, b.hi, b.lo);
        shift = a.exp;
    } else if (a.exp > b.exp) {
        int diff_e = a.exp - b.exp;
        if (diff_e > 120) {
            return float2((a.hi > 0.0f) ? INFINITY : -INFINITY, 0.0f);
        }
        d = ort_df_sub_df(
            a.hi, a.lo, ort_safe_ldexp(b.hi, -diff_e), ort_safe_ldexp(b.lo, -diff_e));
        shift = a.exp;
    } else {
        int diff_e = b.exp - a.exp;
        if (diff_e > 120) {
            return float2((b.hi > 0.0f) ? -INFINITY : INFINITY, 0.0f);
        }
        d = ort_df_sub_df(
            ort_safe_ldexp(a.hi, -diff_e), ort_safe_ldexp(a.lo, -diff_e), b.hi, b.lo);
        shift = b.exp;
    }
    float r_hi = ort_safe_ldexp(d.x, shift);
    if (ort_is_inf_bits(r_hi) || ort_is_nan_bits(r_hi)) {
        return float2(r_hi, 0.0f);
    }
    return float2(r_hi, ort_safe_ldexp(d.y, shift));
}

inline float ort_score_sub_f32(OrtScore a, OrtScore b) {
    float2 d = ort_score_sub_df(a, b);
    return d.x + d.y;
}

inline void ort_score_simd_max(thread OrtScore& s) {
    for (ushort off = 16; off > 0; off >>= 1) {
        OrtScore o = {
            simd_shuffle_xor(s.hi, off),
            simd_shuffle_xor(s.lo, off),
            simd_shuffle_xor(s.exp, off),
        };
        if (ort_score_gt(o, s)) {
            s = o;
        }
    }
}

// Exact 19-limb fixed-point Kulisch superaccumulator covering the full
// FP32 query * FP32 key_scale * INT8 key dynamic range (bits [-320, +287]).
inline void ort_kulisch_add_term(thread long acc[19], float q_d, float ks_d, int ki) {
    uint bits_q = as_type<uint>(q_d);
    uint bits_ks = as_type<uint>(ks_d);
    uint exp_q_bits = (bits_q >> 23) & 0xFFu;
    uint frac_q = bits_q & 0x7FFFFFu;
    uint mant_q = (exp_q_bits == 0u) ? frac_q : ((1u << 23) | frac_q);
    int e_q = (exp_q_bits == 0u) ? -149 : (int(exp_q_bits) - 150);

    uint exp_ks_bits = (bits_ks >> 23) & 0xFFu;
    uint frac_ks = bits_ks & 0x7FFFFFu;
    uint mant_ks = (exp_ks_bits == 0u) ? frac_ks : ((1u << 23) | frac_ks);
    int e_ks = (exp_ks_bits == 0u) ? -149 : (int(exp_ks_bits) - 150);

    uint abs_k = uint(ki < 0 ? -ki : ki);
    ulong prod_u = (ulong(mant_q) * ulong(mant_ks)) * ulong(abs_k);
    int bit = e_q + e_ks + 320;
    int w = bit >> 5;
    uint sh = uint(bit & 31);
    ulong lo32 = (prod_u << sh) & 0xFFFFFFFFUL;
    ulong mid32 = (prod_u >> (32u - sh)) & 0xFFFFFFFFUL;
    ulong hi32 = (sh == 0u) ? 0UL : (prod_u >> (64u - sh));
    bool neg_term = ((((bits_q ^ bits_ks) & 0x80000000u) != 0u) != (ki < 0));
    long sgn = neg_term ? -1L : 1L;
    acc[w] += sgn * long(lo32);
    acc[w + 1] += sgn * long(mid32);
    acc[w + 2] += sgn * long(hi32);
}

inline long ort_simd_sum_long(long v) {
    for (ushort delta = 16; delta >= 1; delta >>= 1) {
        ulong u = as_type<ulong>(v);
        uint lo = simd_shuffle_xor(uint(u & 0xFFFFFFFFUL), delta);
        uint hi = simd_shuffle_xor(uint(u >> 32), delta);
        v += as_type<long>((ulong(hi) << 32) | ulong(lo));
    }
    return v;
}

inline OrtScore ort_kulisch_finalize(thread long acc[19], float ms, int es) {
    long carry = 0L;
    for (int i = 0; i < 18; ++i) {
        long v = acc[i] + carry;
        long rem = v & 0xFFFFFFFFL;
        acc[i] = rem;
        carry = (v - rem) >> 32;
    }
    acc[18] += carry;
    bool neg = acc[18] < 0L;
    if (neg) {
        long ncarry = 0L;
        for (int i = 0; i < 18; ++i) {
            long v = -acc[i] + ncarry;
            long rem = v & 0xFFFFFFFFL;
            acc[i] = rem;
            ncarry = (v - rem) >> 32;
        }
        acc[18] = -acc[18] + ncarry;
    }
    int top = -1;
    for (int i = 18; i >= 0; --i) {
        if (acc[i] != 0L) {
            top = i;
            break;
        }
    }
    if (top < 0) {
        return ort_score_from_f32(0.0f);
    }
    ulong w0 = ulong(acc[top]);
    ulong w1 = (top >= 1) ? ulong(acc[top - 1]) : 0UL;
    ulong w2 = (top >= 2) ? ulong(acc[top - 2]) : 0UL;
    uint s = uint(clz(w0));
    ulong top64;
    if (s >= 32u) {
        top64 = (w0 << s) | (w1 << (s - 32u)) | ((s == 32u) ? 0UL : (w2 >> (64u - s)));
    } else {
        top64 = (w0 << s) | ((s == 0u) ? 0UL : (w1 >> (32u - s)));
    }
    int exp_lsb = -320 + top * 32 - int(s);
    uint hi24 = uint(top64 >> 40);
    uint lo24 = uint((top64 >> 16) & 0xFFFFFFUL) + uint((top64 >> 15) & 1UL);
    float s_hi = ldexp(float(hi24), -24);
    float s_lo = ldexp(float(lo24), -48);
    int e_sum = exp_lsb + 64;
    if (neg) {
        s_hi = -s_hi;
        s_lo = -s_lo;
    }
    float2 p_hi = ort_two_prod(s_hi, ms);
    float2 r = ort_two_sum(p_hi.x, fma(s_lo, ms, p_hi.y));
    return ort_score_from_df_ldexp(r.x, r.y, e_sum + es);
}

constant uint ORT_KULISCH_FINITE = 0u;
constant uint ORT_KULISCH_POS_INF = 1u;
constant uint ORT_KULISCH_NEG_INF = 2u;
constant uint ORT_KULISCH_NAN = 3u;
constant uint ORT_KULISCH_FAST_SENTINEL = 0xFFFFFFFFu;

struct OrtKulisch {
    uint limbs[19];
    uint kind;
};

inline OrtKulisch ort_kulisch_zero() {
    OrtKulisch out;
    for (int i = 0; i < 19; ++i) {
        out.limbs[i] = 0u;
    }
    out.kind = ORT_KULISCH_FINITE;
    return out;
}

inline OrtKulisch ort_kulisch_neg_inf() {
    OrtKulisch out = ort_kulisch_zero();
    out.kind = ORT_KULISCH_NEG_INF;
    return out;
}

inline OrtKulisch ort_kulisch_pos_inf() {
    OrtKulisch out = ort_kulisch_zero();
    out.kind = ORT_KULISCH_POS_INF;
    return out;
}

inline OrtKulisch ort_kulisch_nan() {
    OrtKulisch out = ort_kulisch_zero();
    out.kind = ORT_KULISCH_NAN;
    return out;
}

inline OrtKulisch ort_kulisch_from_acc(thread long acc[19], bool negate) {
    long norm[19];
    long carry = 0L;
    for (int i = 0; i < 18; ++i) {
        long s = (negate ? -acc[i] : acc[i]) + carry;
        long lo = s & 0xFFFFFFFFL;
        carry = s >> 32;
        norm[i] = lo;
    }
    norm[18] = (negate ? -acc[18] : acc[18]) + carry;
    OrtKulisch out;
    for (int i = 0; i < 18; ++i) {
        out.limbs[i] = uint(ulong(norm[i]));
    }
    out.limbs[18] = as_type<uint>(int(norm[18]));
    out.kind = ORT_KULISCH_FINITE;
    return out;
}

inline OrtKulisch ort_kulisch_load(const device uint* src) {
    OrtKulisch out;
    for (int i = 0; i < 19; ++i) {
        out.limbs[i] = src[i];
    }
    out.kind = src[19];
    return out;
}

inline void ort_kulisch_store(device uint* dst, OrtKulisch v) {
    for (int i = 0; i < 19; ++i) {
        dst[i] = v.limbs[i];
    }
    dst[19] = v.kind;
}

inline OrtKulisch ort_kulisch_load_tg(const threadgroup uint* src) {
    OrtKulisch out;
    for (int i = 0; i < 19; ++i) {
        out.limbs[i] = src[i];
    }
    out.kind = src[19];
    return out;
}

inline void ort_kulisch_store_tg(threadgroup uint* dst, OrtKulisch v) {
    for (int i = 0; i < 19; ++i) {
        dst[i] = v.limbs[i];
    }
    dst[19] = v.kind;
}

inline bool ort_kulisch_is_nan(OrtKulisch v) {
    return v.kind == ORT_KULISCH_NAN;
}

inline bool ort_kulisch_is_finite(OrtKulisch v) {
    return v.kind == ORT_KULISCH_FINITE;
}

inline bool ort_kulisch_is_neg_inf(OrtKulisch v) {
    return v.kind == ORT_KULISCH_NEG_INF;
}

inline bool ort_kulisch_gt(OrtKulisch a, OrtKulisch b) {
    if (a.kind == ORT_KULISCH_NAN || b.kind == ORT_KULISCH_NAN) {
        return false;
    }
    if (a.kind != ORT_KULISCH_FINITE || b.kind != ORT_KULISCH_FINITE) {
        int ra = (a.kind == ORT_KULISCH_POS_INF) ? 1
            : ((a.kind == ORT_KULISCH_NEG_INF) ? -1 : 0);
        int rb = (b.kind == ORT_KULISCH_POS_INF) ? 1
            : ((b.kind == ORT_KULISCH_NEG_INF) ? -1 : 0);
        return ra > rb;
    }
    int ta = as_type<int>(a.limbs[18]);
    int tb = as_type<int>(b.limbs[18]);
    if (ta != tb) {
        return ta > tb;
    }
    for (int i = 17; i >= 0; --i) {
        if (a.limbs[i] != b.limbs[i]) {
            return a.limbs[i] > b.limbs[i];
        }
    }
    return false;
}

inline bool ort_kulisch_lt(OrtKulisch a, OrtKulisch b) {
    return ort_kulisch_gt(b, a);
}

inline bool ort_kulisch_eq(OrtKulisch a, OrtKulisch b) {
    if (a.kind == ORT_KULISCH_NAN || b.kind == ORT_KULISCH_NAN) {
        return false;
    }
    if (a.kind != b.kind) {
        return false;
    }
    if (a.kind != ORT_KULISCH_FINITE) {
        return true;
    }
    for (int i = 0; i < 19; ++i) {
        if (a.limbs[i] != b.limbs[i]) {
            return false;
        }
    }
    return true;
}

inline float2 ort_kulisch_diff_df(OrtKulisch a, OrtKulisch b, float ms_abs, int es) {
    if (a.kind == ORT_KULISCH_NAN || b.kind == ORT_KULISCH_NAN) {
        return float2(as_type<float>(0x7FC00000u), 0.0f);
    }
    if (a.kind != ORT_KULISCH_FINITE || b.kind != ORT_KULISCH_FINITE) {
        float fa = (a.kind == ORT_KULISCH_POS_INF) ? INFINITY
            : ((a.kind == ORT_KULISCH_NEG_INF) ? -INFINITY : 0.0f);
        float fb = (b.kind == ORT_KULISCH_POS_INF) ? INFINITY
            : ((b.kind == ORT_KULISCH_NEG_INF) ? -INFINITY : 0.0f);
        return float2(fa - fb, 0.0f);
    }
    if (ort_is_zero_bits(ms_abs)) {
        return float2(0.0f, 0.0f);
    }
    long diff[19];
    for (int i = 0; i < 18; ++i) {
        diff[i] = long(ulong(a.limbs[i])) - long(ulong(b.limbs[i]));
    }
    diff[18] = long(as_type<int>(a.limbs[18])) - long(as_type<int>(b.limbs[18]));
    OrtScore s = ort_kulisch_finalize(diff, ms_abs, es);
    if (ort_score_is_nan(s)) {
        return float2(as_type<float>(0x7FC00000u), 0.0f);
    }
    if (!ort_score_is_finite(s)) {
        return float2(s.hi, 0.0f);
    }
    if (s.exp > 0) {
        return float2(((as_type<uint>(s.hi) & 0x80000000u) != 0u) ? -INFINITY : INFINITY, 0.0f);
    }
    return float2(s.hi, s.lo);
}

inline float ort_kulisch_diff_f32(OrtKulisch a, OrtKulisch b, float ms_abs, int es) {
    float2 d = ort_kulisch_diff_df(a, b, ms_abs, es);
    return d.x + d.y;
}

// Normalized exponent-scaled double-float: (hi + lo) * 2^exp with |hi| in [0.5, 1) or exact zero.
inline void ort_exp_df_norm(thread float& hi, thread float& lo, thread int& exp) {
    float2 s = ort_two_sum(hi, lo);
    if (ort_is_nan_bits(s.x) || ort_is_nan_bits(s.y)) {
        hi = as_type<float>(0x7FC00000u);
        lo = 0.0f;
        exp = 0;
        return;
    }
    if (ort_is_inf_bits(s.x)) {
        hi = s.x;
        lo = 0.0f;
        exp = 0;
        return;
    }
    if (ort_is_zero_bits(s.x)) {
        hi = 0.0f;
        lo = 0.0f;
        exp = 0;
        return;
    }
    int e_s = 0;
    float m_hi = ort_unpack_finite_f32(s.x, e_s);
    float m_lo = ort_safe_ldexp(s.y, -e_s);
    hi = m_hi;
    lo = m_lo;
    exp += e_s;
}

inline void ort_exp_df_add(
    thread float& a_hi,
    thread float& a_lo,
    thread int& a_exp,
    float b_hi,
    float b_lo,
    int b_exp) {
    if (ort_is_nan_bits(a_hi) || ort_is_nan_bits(b_hi)) {
        a_hi = as_type<float>(0x7FC00000u);
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    if (ort_is_inf_bits(a_hi) || ort_is_inf_bits(b_hi)) {
        if (ort_is_inf_bits(a_hi) && ort_is_inf_bits(b_hi)
            && ((as_type<uint>(a_hi) ^ as_type<uint>(b_hi)) & 0x80000000u) != 0u) {
            a_hi = as_type<float>(0x7FC00000u);
        } else {
            a_hi = ort_is_inf_bits(a_hi) ? a_hi : b_hi;
        }
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    if (ort_is_zero_bits(b_hi)) {
        return;
    }
    if (ort_is_zero_bits(a_hi)) {
        a_hi = b_hi;
        a_lo = b_lo;
        a_exp = b_exp;
        return;
    }
    if (b_exp > a_exp) {
        float th = a_hi;
        float tl = a_lo;
        int te = a_exp;
        a_hi = b_hi;
        a_lo = b_lo;
        a_exp = b_exp;
        b_hi = th;
        b_lo = tl;
        b_exp = te;
    }
    int shift = a_exp - b_exp;
    if (shift > 60) {
        return;
    }
    float sb_hi = ort_safe_ldexp(b_hi, -shift);
    float sb_lo = ort_safe_ldexp(b_lo, -shift);
    ort_df_add_df(a_hi, a_lo, sb_hi, sb_lo);
    ort_exp_df_norm(a_hi, a_lo, a_exp);
}

inline void ort_exp_df_mul_df(
    thread float& a_hi,
    thread float& a_lo,
    thread int& a_exp,
    float b_hi,
    float b_lo,
    int b_exp) {
    if (ort_is_nan_bits(a_hi) || ort_is_nan_bits(b_hi)) {
        a_hi = as_type<float>(0x7FC00000u);
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    if (ort_is_inf_bits(a_hi) || ort_is_inf_bits(b_hi)) {
        if (ort_is_zero_bits(a_hi) || ort_is_zero_bits(b_hi)) {
            a_hi = as_type<float>(0x7FC00000u);
        } else {
            uint sgn = (as_type<uint>(a_hi) ^ as_type<uint>(b_hi)) & 0x80000000u;
            a_hi = as_type<float>(sgn | 0x7F800000u);
        }
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    if (ort_is_zero_bits(a_hi) || ort_is_zero_bits(b_hi)) {
        a_hi = 0.0f;
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    float2 p = ort_two_prod(a_hi, b_hi);
    float err = fma(a_hi, b_lo, fma(a_lo, b_hi, p.y));
    a_hi = p.x;
    a_lo = err;
    a_exp += b_exp;
    ort_exp_df_norm(a_hi, a_lo, a_exp);
}

inline void ort_exp_df_add_scaled_f32(
    thread float& a_hi,
    thread float& a_lo,
    thread int& a_exp,
    float w_hi,
    float w_lo,
    int w_exp,
    float v) {
    if (ort_is_nan_bits(v) || ort_is_nan_bits(w_hi)
        || (ort_is_inf_bits(w_hi) && ort_is_zero_bits(v))) {
        a_hi = as_type<float>(0x7FC00000u);
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    if (ort_is_zero_bits(v) || ort_is_zero_bits(w_hi)) {
        return;
    }
    int e_v = 0;
    float m_v = ort_unpack_finite_f32(v, e_v);
    float t_hi = w_hi;
    float t_lo = w_lo;
    int t_exp = w_exp;
    ort_exp_df_mul_df(t_hi, t_lo, t_exp, m_v, 0.0f, e_v);
    ort_exp_df_add(a_hi, a_lo, a_exp, t_hi, t_lo, t_exp);
}

inline void ort_exp_df_inv(
    float a_hi,
    float a_lo,
    int a_exp,
    thread float& inv_hi,
    thread float& inv_lo,
    thread int& inv_exp) {
    float q1 = 1.0f / a_hi;
    float2 p = ort_two_prod(q1, a_hi);
    float rem = ((1.0f - p.x) - p.y) - q1 * a_lo;
    inv_hi = q1;
    inv_lo = rem * q1;
    inv_exp = -a_exp;
    ort_exp_df_norm(inv_hi, inv_lo, inv_exp);
}

// 48-bit accuracy exp(x.x + x.y) = (hi + lo) * 2^exp2_k with hi in [0.5, 1) (or 0 / inf / NaN).
inline void ort_exp_scaled_df(
    float2 x,
    thread float& hi,
    thread float& lo,
    thread int& exp2_k) {
    if (ort_is_nan_bits(x.x) || ort_is_nan_bits(x.y)) {
        hi = as_type<float>(0x7FC00000u);
        lo = 0.0f;
        exp2_k = 0;
        return;
    }
    if (ort_is_zero_bits(x.x) && ort_is_zero_bits(x.y)) {
        hi = 0.5f;
        lo = 0.0f;
        exp2_k = 1;
        return;
    }
    if (x.x <= -100000.0f) {
        hi = 0.0f;
        lo = 0.0f;
        exp2_k = 0;
        return;
    }
    if (x.x >= 100000.0f) {
        hi = INFINITY;
        lo = 0.0f;
        exp2_k = 0;
        return;
    }
    constexpr float ORT_LOG2E = 1.4426950408889634f;
    int k = int(rint(x.x * ORT_LOG2E));
    float fk = float(k);
    constexpr float LN2_HI = 6.931471825e-01f;
    constexpr float LN2_MID = -1.904654212e-09f;
    constexpr float LN2_LO = -8.783183739e-17f;
    float r_hi = x.x;
    float r_lo = x.y;
    float2 p1 = ort_two_prod(fk, LN2_HI);
    ort_df_add_df(r_hi, r_lo, -p1.x, -p1.y);
    float2 p2 = ort_two_prod(fk, LN2_MID);
    ort_df_add_df(r_hi, r_lo, -p2.x, -p2.y);
    ort_df_add_df(r_hi, r_lo, -(fk * LN2_LO), 0.0f);

    float e_hi = 1.0f;
    float e_lo = 0.0f;
    if (fabs(r_hi) < 1e-16f) {
        ort_df_add_df(e_hi, e_lo, r_hi, r_lo);
    } else {
        float p_hi = 1.605904437e-10f;
        float p_lo = -5.352526512e-18f;
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 2.087675588e-09f, 1.108283915e-16f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 2.505210794e-08f, 4.417623045e-16f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 2.755731998e-07f, -7.575112209e-15f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 2.755731884e-06f, 3.793571224e-14f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 2.480158764e-05f, -3.406996094e-13f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 1.984127011e-04f, -2.725596875e-12f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 1.388888923e-03f, -3.363109444e-11f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 8.333333768e-03f, -4.346172033e-10f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 4.166666791e-02f, -1.241763470e-09f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 1.666666716e-01f, -4.967053879e-09f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 5.000000000e-01f, 0.0f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 1.0f, 0.0f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(e_hi, e_lo, p_hi, p_lo);
    }
    exp2_k = k;
    ort_exp_df_norm(e_hi, e_lo, exp2_k);
    hi = e_hi;
    lo = e_lo;
}

// Exact 320-bit fixed-point ln(2) = floor(ln(2) * 2^320), little-endian limbs ([0]=2^-320 .. [9]=2^-32).
constant uint ORT_LN2_320[10] = {
    0x6DEBAC98u, 0xE7B87620u, 0x8BAAFA2Bu, 0x8A0D175Bu, 0x7298B62Du,
    0x40F34326u, 0x03F2F6AFu, 0xC9E3B398u, 0xD1CF79ABu, 0xB17217F7u,
};

inline void ort_fp320_mul_11x10(
    const thread uint a[11],
    const thread uint b[10],
    thread uint out[11]) {
    ulong prod[22] = {};
    for (int i = 0; i < 11; ++i) {
        uint ai = a[i];
        if (ai == 0u) {
            continue;
        }
        for (int j = 0; j < 10; ++j) {
            ulong p = ulong(ai) * ulong(b[j]);
            prod[i + j] += p & 0xFFFFFFFFUL;
            prod[i + j + 1] += p >> 32;
        }
    }
    ulong carry = 0UL;
    for (int k = 0; k < 21; ++k) {
        ulong s = prod[k] + carry;
        prod[k] = s & 0xFFFFFFFFUL;
        carry = s >> 32;
    }
    carry = (prod[9] >> 31) & 1UL;
    for (int i = 0; i < 11; ++i) {
        ulong s = prod[i + 10] + carry;
        out[i] = uint(s & 0xFFFFFFFFUL);
        carry = s >> 32;
    }
}

inline void ort_fp320_mul_11x11(
    const thread uint a[11],
    const thread uint b[11],
    thread uint out[11]) {
    ulong prod[23] = {};
    for (int i = 0; i < 11; ++i) {
        uint ai = a[i];
        if (ai == 0u) {
            continue;
        }
        for (int j = 0; j < 11; ++j) {
            ulong p = ulong(ai) * ulong(b[j]);
            prod[i + j] += p & 0xFFFFFFFFUL;
            prod[i + j + 1] += p >> 32;
        }
    }
    ulong carry = 0UL;
    for (int k = 0; k < 22; ++k) {
        ulong s = prod[k] + carry;
        prod[k] = s & 0xFFFFFFFFUL;
        carry = s >> 32;
    }
    carry = (prod[9] >> 31) & 1UL;
    for (int i = 0; i < 11; ++i) {
        ulong s = prod[i + 10] + carry;
        out[i] = uint(s & 0xFFFFFFFFUL);
        carry = s >> 32;
    }
}

inline void ort_fp320_div_11_u32(thread uint a[11], uint d) {
    ulong rem = 0UL;
    for (int i = 10; i >= 0; --i) {
        ulong cur = (rem << 32) | ulong(a[i]);
        a[i] = uint(cur / ulong(d));
        rem = cur % ulong(d);
    }
}

inline bool ort_fp320_ge_11(const thread uint a[11], const thread uint b[11]) {
    for (int i = 10; i >= 0; --i) {
        if (a[i] != b[i]) {
            return a[i] > b[i];
        }
    }
    return true;
}

inline void ort_fp320_mul_ln2(uint k, thread uint out[11]) {
    ulong carry = 0UL;
    for (int i = 0; i < 10; ++i) {
        ulong s = ulong(ORT_LN2_320[i]) * ulong(k) + carry;
        out[i] = uint(s & 0xFFFFFFFFUL);
        carry = s >> 32;
    }
    out[10] = uint(carry);
}

inline void ort_fp320_sub_11(
    const thread uint a[11],
    const thread uint b[11],
    thread uint out[11]) {
    long borrow = 0L;
    for (int i = 0; i < 11; ++i) {
        long d = long(ulong(a[i])) - long(ulong(b[i])) - borrow;
        if (d < 0L) {
            d += 0x100000000L;
            borrow = 1L;
        } else {
            borrow = 0L;
        }
        out[i] = uint(ulong(d));
    }
}

// Compute exp(-x) for 0 <= x < 256 (x[0..9] frac at 2^-320..2^-32, x[10] integer)
// to >312 bits relative precision, shifted into ws[0..11] at base_bit = -352 (ws[11] at 2^0).
inline void ort_fp320_exp_neg(const thread uint x[11], thread uint ws[12]) {
    for (int i = 0; i < 12; ++i) {
        ws[i] = 0u;
    }
    bool is_zero = true;
    for (int i = 0; i < 11; ++i) {
        if (x[i] != 0u) {
            is_zero = false;
            break;
        }
    }
    if (is_zero) {
        ws[11] = 1u;
        return;
    }
    float x_approx = float(x[10]) + ldexp(float(x[9]), -32);
    int k_est = int(floor(x_approx * 1.4426950408889634f)) + 1;
    uint k = uint(clamp(k_est, 1, 370));
    uint kl[11];
    ort_fp320_mul_ln2(k, kl);
    while (!ort_fp320_ge_11(kl, x)) {
        k += 1u;
        ort_fp320_mul_ln2(k, kl);
    }
    uint t[11];
    ort_fp320_sub_11(kl, x, t);
    uint ln2_11[11];
    for (int i = 0; i < 10; ++i) {
        ln2_11[i] = ORT_LN2_320[i];
    }
    ln2_11[10] = 0u;
    while (k > 0u && ort_fp320_ge_11(t, ln2_11)) {
        k -= 1u;
        ort_fp320_sub_11(t, ln2_11, t);
    }
    // u = t / 64 in [0, ln(2)/64) < 2^-6.528; degree-32 Taylor has tail < 2^-329.
    uint u[10];
    for (int i = 0; i < 9; ++i) {
        u[i] = (t[i] >> 6) | (t[i + 1] << 26);
    }
    u[9] = t[9] >> 6;
    uint acc[11];
    for (int i = 0; i < 10; ++i) {
        acc[i] = 0u;
    }
    acc[10] = 1u;
    for (uint n = 32u; n >= 1u; --n) {
        uint tmp[11];
        ort_fp320_mul_11x10(acc, u, tmp);
        ort_fp320_div_11_u32(tmp, n);
        tmp[10] += 1u;
        for (int i = 0; i < 11; ++i) {
            acc[i] = tmp[i];
        }
    }
    for (int s = 0; s < 6; ++s) {
        uint tmp[11];
        ort_fp320_mul_11x11(acc, acc, tmp);
        for (int i = 0; i < 11; ++i) {
            acc[i] = tmp[i];
        }
    }
    // Shift acc (base_bit = -320) right by k into ws[0..11] (base_bit = -352).
    for (int i = 0; i < 11; ++i) {
        uint wi = acc[i];
        if (wi == 0u) {
            continue;
        }
        int rel = 32 * i + 32 - int(k);
        if (rel + 32 <= 0) {
            continue;
        }
        if (rel < 0) {
            ws[0] |= wi >> uint(-rel);
            continue;
        }
        int idx = rel >> 5;
        uint sh = uint(rel & 31);
        if (idx < 12) {
            ws[idx] |= wi << sh;
        }
        if (sh != 0u && idx + 1 < 12) {
            ws[idx + 1] |= wi >> (32u - sh);
        }
    }
}

// Compute exact 320-bit fixed-point exp(-((max_k - dot_k) * ms_abs * 2^es)) into ws[0..11]
// (base_bit = -352). Returns false when the weight is exact zero (dot_k = -Inf or diff >= 256).
inline bool ort_kulisch_exp_neg_diff(
    OrtKulisch dot_k,
    OrtKulisch max_k,
    float ms_abs,
    int es,
    thread uint ws[12]) {
    if (dot_k.kind != ORT_KULISCH_FINITE || max_k.kind != ORT_KULISCH_FINITE) {
        return false;
    }
    if (ort_is_zero_bits(ms_abs)) {
        for (int i = 0; i < 11; ++i) {
            ws[i] = 0u;
        }
        ws[11] = 1u;
        return true;
    }
    long borrow = 0L;
    uint u[19];
    for (int i = 0; i < 18; ++i) {
        long d = long(ulong(max_k.limbs[i])) - long(ulong(dot_k.limbs[i])) - borrow;
        if (d < 0L) {
            d += 0x100000000L;
            borrow = 1L;
        } else {
            borrow = 0L;
        }
        u[i] = uint(ulong(d));
    }
    long top_d = long(as_type<int>(max_k.limbs[18])) - long(as_type<int>(dot_k.limbs[18])) - borrow;
    if (top_d < 0L) {
        for (int i = 0; i < 11; ++i) {
            ws[i] = 0u;
        }
        ws[11] = 1u;
        return true;
    }
    u[18] = uint(ulong(top_d));
    // ms_abs is in [0.5, 1) from ort_unpack_finite_f32, so ms_abs * 2^es = m24 * 2^(es - 24).
    uint m24 = (as_type<uint>(ms_abs) & 0x7FFFFFu) | 0x800000u;
    ulong d_acc[11] = {};
    for (int i = 0; i < 19; ++i) {
        uint ui = u[i];
        if (ui == 0u) {
            continue;
        }
        ulong p = ulong(ui) * ulong(m24);
        int rel = 32 * i + es - 24;
        int top_bit = 63 - int(clz(p));
        if (rel + top_bit >= 328) {
            return false;
        }
        if (rel + 56 <= 0) {
            continue;
        }
        if (rel < 0) {
            p >>= uint(-rel);
            rel = 0;
        }
        int wi = rel >> 5;
        uint sh = uint(rel & 31);
        d_acc[wi] += (p << sh) & 0xFFFFFFFFUL;
        if (wi + 1 < 11) {
            d_acc[wi + 1] += (p >> (32u - sh)) & 0xFFFFFFFFUL;
        }
        if (sh != 0u && wi + 2 < 11) {
            d_acc[wi + 2] += p >> (64u - sh);
        }
    }
    uint x[11];
    ulong carry = 0UL;
    for (int i = 0; i < 10; ++i) {
        ulong s = d_acc[i] + carry;
        x[i] = uint(s & 0xFFFFFFFFUL);
        carry = s >> 32;
    }
    ulong top_x = d_acc[10] + carry;
    if (top_x >= 256UL) {
        return false;
    }
    x[10] = uint(top_x);
    ort_fp320_exp_neg(x, ws);
    return true;
}

// 448-bit signed Kulisch superaccumulator (14 limbs, base_bit = -352) for exact PV sums.
// Accumulates exact integer products int8_v * ws[0..11] with zero rounding residual so any
// exact cancellation (e.g. 3*w - 1*w - 2*w) yields bit-exact zero at every limb.
struct OrtPvKulisch {
    long limbs[14];
};

inline void ort_pv_kulisch_add_int8(
    thread OrtPvKulisch& acc,
    const thread uint ws[12],
    int v) {
    if (v == 0) {
        return;
    }
    long lv = long(v);
    for (int i = 0; i < 12; ++i) {
        uint wi = ws[i];
        if (wi == 0u) {
            continue;
        }
        long p = lv * long(ulong(wi));
        long lo = p & 0xFFFFFFFFL;
        acc.limbs[i] += lo;
        acc.limbs[i + 1] += (p - lo) >> 32;
    }
}

inline void ort_pv_kulisch_to_exp_df(
    OrtPvKulisch acc,
    thread float& out_hi,
    thread float& out_lo,
    thread int& out_exp) {
    long carry = 0L;
    uint mag[14];
    for (int i = 0; i < 13; ++i) {
        long v = acc.limbs[i] + carry;
        long lo = v & 0xFFFFFFFFL;
        mag[i] = uint(ulong(lo));
        carry = (v - lo) >> 32;
    }
    long top_signed = acc.limbs[13] + carry;
    bool neg = top_signed < 0L;
    mag[13] = uint(ulong(top_signed) & 0xFFFFFFFFUL);
    if (neg) {
        uint c = 1u;
        for (int i = 0; i < 14; ++i) {
            uint inv = ~mag[i];
            uint s = inv + c;
            c = (s < inv) ? 1u : 0u;
            mag[i] = s;
        }
    }
    int top = -1;
    for (int i = 13; i >= 0; --i) {
        if (mag[i] != 0u) {
            top = i;
            break;
        }
    }
    if (top < 0) {
        out_hi = 0.0f;
        out_lo = 0.0f;
        out_exp = 0;
        return;
    }
    uint lz = clz(mag[top]);
    int msb = top * 32 + int(31u - lz);
    uint w0 = mag[top];
    uint w1 = (top >= 1) ? mag[top - 1] : 0u;
    uint w2 = (top >= 2) ? mag[top - 2] : 0u;
    ulong top64;
    if (lz == 0u) {
        top64 = (ulong(w0) << 32) | ulong(w1);
    } else {
        top64 = (ulong(w0) << (32u + lz)) | (ulong(w1) << lz) | (ulong(w2) >> (32u - lz));
    }
    ulong mant48 = (top64 >> 16) + ((top64 >> 15) & 1ul);
    int exp_val = msb + 1 - 352;
    if (mant48 >= (1ul << 48)) {
        mant48 >>= 1;
        exp_val += 1;
    }
    uint hi24 = uint(mant48 >> 24);
    uint lo24 = uint(mant48 & 0xFFFFFFul);
    float hi_f = ldexp(float(hi24), -24);
    float lo_f = ldexp(float(lo24), -48);
    if (neg) {
        hi_f = -hi_f;
        lo_f = -lo_f;
    }
    ort_exp_df_norm(hi_f, lo_f, exp_val);
    out_hi = hi_f;
    out_lo = lo_f;
    out_exp = exp_val;
}
"#;

const INT8_PARTIALS_REDUCE: &str = r#"
    constexpr int G = H / KV;
    uint h = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint d = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    size_t base = (size_t(h) * NQ + row) * PARTITIONS;
    float scale_val = as_type<float>(uint(SCALE_BITS));
    bool s_nan = ort_is_nan_bits(scale_val);
    bool s_inf = ort_is_inf_bits(scale_val);
    int es_scale = 0;
    float ms_scale_abs = (!s_nan && !s_inf && !ort_is_zero_bits(scale_val))
        ? fabs(ort_unpack_finite_f32(scale_val, es_scale))
        : 0.0f;

    threadgroup float max_tg;
    threadgroup float max_lo_tg;
    threadgroup int max_exp_tg;
    threadgroup uint max_acc_tg[20];
    threadgroup float inv_sum_hi_tg;
    threadgroup float inv_sum_lo_tg;
    threadgroup int inv_sum_exp_tg;
    threadgroup float sum_hi_tg;
    threadgroup int sum_exp_tg;
    threadgroup uint row_nan_tg;
    threadgroup uint row_exact_tg;
    threadgroup uchar sg_cancel_tg[8];

    if (sg == 0) {
        bool row_exact = (maxima_acc[base * 20 + 19] != ORT_KULISCH_FAST_SENTINEL);
        if (lane == 0) {
            row_exact_tg = row_exact ? 1u : 0u;
        }
        if (!row_exact) {
            OrtScore maximum = ort_score_neg_inf();
            bool local_nan = false;
            for (int p = int(lane); p < PARTITIONS; p += 32) {
                float sp_hi = sums[base + p];
                OrtScore mx = {maxima[base + p], maxima_lo[base + p], maxima_exp[base + p]};
                bool sp_nan = ort_is_nan_bits(sp_hi);
                bool mx_nan = ort_score_is_nan(mx);
                if (sp_nan || (!ort_is_zero_bits(sp_hi) && mx_nan)) {
                    local_nan = true;
                } else if (!ort_is_zero_bits(sp_hi) && ort_score_gt(mx, maximum)) {
                    maximum = mx;
                }
            }
            bool any_nan = simd_any(local_nan);
            ort_score_simd_max(maximum);
            bool max_fin = ort_score_is_finite(maximum);
            float s_hi = 0.0f;
            float s_lo = 0.0f;
            int s_exp = 0;
            for (int p = int(lane); p < PARTITIONS; p += 32) {
                float sp_hi = sums[base + p];
                bool p_active = (!any_nan && !ort_is_zero_bits(sp_hi));
                if (p_active && max_fin) {
                    OrtScore mx = {maxima[base + p], maxima_lo[base + p], maxima_exp[base + p]};
                    if (!ort_score_is_neg_inf(mx)) {
                        float2 diff_df = ort_score_sub_df(mx, maximum);
                        if (ort_is_nan_bits(diff_df.x) || ort_is_nan_bits(diff_df.y)) {
                            any_nan = true;
                        } else if (diff_df.x > -100000.0f) {
                            float f_hi = 0.0f;
                            float f_lo = 0.0f;
                            int f_exp = 0;
                            ort_exp_scaled_df(diff_df, f_hi, f_lo, f_exp);
                            float t_hi = sp_hi;
                            float t_lo = sums_lo[base + p];
                            int t_exp = sums_exp[base + p];
                            ort_exp_df_mul_df(t_hi, t_lo, t_exp, f_hi, f_lo, f_exp);
                            ort_exp_df_add(s_hi, s_lo, s_exp, t_hi, t_lo, t_exp);
                        }
                    }
                }
            }
            any_nan = simd_any(any_nan);
            for (ushort off = 16; off > 0; off >>= 1) {
                float o_hi = simd_shuffle_down(s_hi, off);
                float o_lo = simd_shuffle_down(s_lo, off);
                int o_exp = simd_shuffle_down(s_exp, off);
                ort_exp_df_add(s_hi, s_lo, s_exp, o_hi, o_lo, o_exp);
            }
            if (lane == 0) {
                max_tg = maximum.hi;
                max_lo_tg = maximum.lo;
                max_exp_tg = maximum.exp;
                if (any_nan || ort_is_nan_bits(s_hi) || ort_is_inf_bits(s_hi) || !(s_hi > 0.0f)) {
                    row_nan_tg = 1u;
                    inv_sum_hi_tg = 0.0f;
                    inv_sum_lo_tg = 0.0f;
                    inv_sum_exp_tg = 0;
                    sum_hi_tg = 0.0f;
                    sum_exp_tg = 0;
                } else {
                    float inv_hi = 0.0f;
                    float inv_lo = 0.0f;
                    int inv_exp = 0;
                    ort_exp_df_inv(s_hi, s_lo, s_exp, inv_hi, inv_lo, inv_exp);
                    row_nan_tg = 0u;
                    inv_sum_hi_tg = inv_hi;
                    inv_sum_lo_tg = inv_lo;
                    inv_sum_exp_tg = inv_exp;
                    sum_hi_tg = s_hi;
                    sum_exp_tg = s_exp;
                }
            }
        } else {
            bool any_nan = false;
            if (lane == 0) {
                OrtKulisch max_k = ort_kulisch_neg_inf();
                for (int p = 0; p < PARTITIONS; ++p) {
                    float sp_hi = sums[base + p];
                    OrtKulisch mx = ort_kulisch_load(maxima_acc + (base + p) * 20);
                    bool sp_nan = ort_is_nan_bits(sp_hi);
                    bool mx_nan = ort_kulisch_is_nan(mx);
                    if (sp_nan || (!ort_is_zero_bits(sp_hi) && mx_nan)) {
                        any_nan = true;
                    } else if (!ort_is_zero_bits(sp_hi) && ort_kulisch_gt(mx, max_k)) {
                        max_k = mx;
                    }
                }
                ort_kulisch_store_tg(max_acc_tg, max_k);
                row_nan_tg = any_nan ? 1u : 0u;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            any_nan = (row_nan_tg != 0u);
            OrtKulisch max_k = ort_kulisch_load_tg(max_acc_tg);
            bool max_fin = ort_kulisch_is_finite(max_k);
            float s_hi = 0.0f;
            float s_lo = 0.0f;
            int s_exp = 0;
            for (int p = int(lane); p < PARTITIONS; p += 32) {
                float sp_hi = sums[base + p];
                bool p_active = (!any_nan && !ort_is_zero_bits(sp_hi));
                if (p_active && max_fin) {
                    OrtKulisch mx = ort_kulisch_load(maxima_acc + (base + p) * 20);
                    if (!ort_kulisch_is_neg_inf(mx)) {
                        float2 diff_df = ort_kulisch_diff_df(mx, max_k, ms_scale_abs, es_scale);
                        if (ort_is_nan_bits(diff_df.x) || ort_is_nan_bits(diff_df.y)) {
                            any_nan = true;
                        } else if (diff_df.x > -100000.0f) {
                            float f_hi = 0.0f;
                            float f_lo = 0.0f;
                            int f_exp = 0;
                            ort_exp_scaled_df(diff_df, f_hi, f_lo, f_exp);
                            float t_hi = sp_hi;
                            float t_lo = sums_lo[base + p];
                            int t_exp = sums_exp[base + p];
                            ort_exp_df_mul_df(t_hi, t_lo, t_exp, f_hi, f_lo, f_exp);
                            ort_exp_df_add(s_hi, s_lo, s_exp, t_hi, t_lo, t_exp);
                        }
                    }
                }
            }
            any_nan = simd_any(any_nan);
            for (ushort off = 16; off > 0; off >>= 1) {
                float o_hi = simd_shuffle_down(s_hi, off);
                float o_lo = simd_shuffle_down(s_lo, off);
                int o_exp = simd_shuffle_down(s_exp, off);
                ort_exp_df_add(s_hi, s_lo, s_exp, o_hi, o_lo, o_exp);
            }
            if (lane == 0) {
                if (any_nan || ort_is_nan_bits(s_hi) || ort_is_inf_bits(s_hi) || !(s_hi > 0.0f)) {
                    row_nan_tg = 1u;
                    inv_sum_hi_tg = 0.0f;
                    inv_sum_lo_tg = 0.0f;
                    inv_sum_exp_tg = 0;
                    sum_hi_tg = 0.0f;
                    sum_exp_tg = 0;
                } else {
                    float inv_hi = 0.0f;
                    float inv_lo = 0.0f;
                    int inv_exp = 0;
                    ort_exp_df_inv(s_hi, s_lo, s_exp, inv_hi, inv_lo, inv_exp);
                    row_nan_tg = 0u;
                    inv_sum_hi_tg = inv_hi;
                    inv_sum_lo_tg = inv_lo;
                    inv_sum_exp_tg = inv_exp;
                    sum_hi_tg = s_hi;
                    sum_exp_tg = s_exp;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vs = value_scales[(h / G) * D + d];
    bool vs_nan = ort_is_nan_bits(vs);
    bool vs_inf = ort_is_inf_bits(vs);
    if (row_nan_tg != 0u) {
        output[(size_t(h) * NQ + row) * D + d] = T(as_type<float>(0x7FC00000u));
        if (d == 0u) {
            need_kulisch[size_t(h) * NQ + row] = 0u;
        }
        return;
    }
    bool row_exact = (row_exact_tg != 0u);
    OrtScore maximum = {max_tg, max_lo_tg, max_exp_tg};
    OrtKulisch max_k = row_exact ? ort_kulisch_load_tg(max_acc_tg) : ort_kulisch_neg_inf();
    bool dim_cancel = false;
    if (vs_nan) {
        output[(size_t(h) * NQ + row) * D + d] = T(as_type<float>(0x7FC00000u));
    } else if (vs_inf) {
        bool seen_pos = false;
        bool seen_neg = false;
        bool inf_nan = false;
        float ln_sum = (float(sum_exp_tg) + log2(sum_hi_tg)) * 0.69314718f;
        for (int p = 0; p < PARTITIONS; ++p) {
            float val = partials[(base + p) * D + d];
            if (ort_is_nan_bits(val)) {
                inf_nan = true;
                break;
            }
            if (ort_is_zero_bits(sums[base + p])) {
                continue;
            }
            if (!ort_is_zero_bits(val)) {
                float min_diff = row_exact
                    ? ort_kulisch_diff_f32(
                          ort_kulisch_load(minima_acc + (base + p) * 20),
                          max_k,
                          ms_scale_abs,
                          es_scale)
                    : ort_score_sub_f32(
                          {minima[base + p], minima_lo[base + p], minima_exp[base + p]},
                          maximum);
                if (min_diff - ln_sum < -745.133219f) {
                    inf_nan = true;
                    break;
                }
                if (val > 0.0f) {
                    seen_pos = true;
                } else {
                    seen_neg = true;
                }
            }
        }
        if (inf_nan || (seen_pos && seen_neg) || (!seen_pos && !seen_neg)) {
            output[(size_t(h) * NQ + row) * D + d] = T(as_type<float>(0x7FC00000u));
        } else {
            output[(size_t(h) * NQ + row) * D + d] = T((seen_pos ? 1.0f : -1.0f) * vs);
        }
    } else {
        int e_vs = 0;
        float m_vs = ort_unpack_finite_f32(vs, e_vs);
        float res = 0.0f;
        bool val_nan = false;
        if (!ort_is_zero_bits(m_vs) && !ort_is_zero_bits(inv_sum_hi_tg)) {
            float acc_hi = 0.0f;
            float acc_lo = 0.0f;
            int acc_exp = 0;
            float max_part_log2 = 0.0f;
            bool has_nz_part = false;
            for (int p = 0; p < PARTITIONS; ++p) {
                float sp_hi = sums[base + p];
                if (!ort_is_zero_bits(sp_hi)) {
                    bool p_cancel = (partial_cancelled[base + p] != 0u);
                    float val_hi = partials[(base + p) * D + d];
                    float val_lo = partials_lo[(base + p) * D + d];
                    if (ort_is_nan_bits(val_hi) || ort_is_nan_bits(val_lo)) {
                        val_nan = true;
                        dim_cancel = false;
                        break;
                    }
                    if (p_cancel || !ort_is_zero_bits(val_hi)) {
                        float2 diff_df = row_exact
                            ? ort_kulisch_diff_df(
                                  ort_kulisch_load(maxima_acc + (base + p) * 20),
                                  max_k,
                                  ms_scale_abs,
                                  es_scale)
                            : ort_score_sub_df(
                                  {maxima[base + p], maxima_lo[base + p], maxima_exp[base + p]},
                                  maximum);
                        if (diff_df.x > -100000.0f) {
                            float f_hi = 0.0f;
                            float f_lo = 0.0f;
                            int f_exp = 0;
                            ort_exp_scaled_df(diff_df, f_hi, f_lo, f_exp);
                            if (p_cancel && !ort_is_zero_bits(f_hi)
                                && (f_exp - sum_exp_tg + e_vs >= -200)) {
                                dim_cancel = true;
                            }
                            if (!ort_is_zero_bits(val_hi)) {
                                int val_exp = partials_exp[(base + p) * D + d];
                                if (!ort_is_zero_bits(f_hi)
                                    && (val_exp + f_exp) - sum_exp_tg + e_vs >= -170) {
                                    ort_exp_df_mul_df(val_hi, val_lo, val_exp, f_hi, f_lo, f_exp);
                                    if (!ort_is_zero_bits(val_hi)) {
                                        float part_log2 = float(val_exp) + log2(fabs(val_hi));
                                        max_part_log2 = has_nz_part
                                            ? max(max_part_log2, part_log2)
                                            : part_log2;
                                        has_nz_part = true;
                                    }
                                    ort_exp_df_add(acc_hi, acc_lo, acc_exp, val_hi, val_lo, val_exp);
                                }
                            }
                        }
                    }
                }
            }
            constexpr float CANCEL_THRESH = (sizeof(T) == 2) ? 20.0f : 14.0f;
            if (!val_nan && has_nz_part && max_part_log2 > -350.0f) {
                if (ort_is_zero_bits(acc_hi)
                    || (max_part_log2 - (float(acc_exp) + log2(fabs(acc_hi))) > CANCEL_THRESH)) {
                    dim_cancel = true;
                }
            }
            if (!val_nan && !ort_is_zero_bits(acc_hi)) {
                ort_exp_df_mul_df(acc_hi, acc_lo, acc_exp, inv_sum_hi_tg, inv_sum_lo_tg, inv_sum_exp_tg);
                ort_exp_df_mul_df(acc_hi, acc_lo, acc_exp, m_vs, 0.0f, e_vs);
                res = ort_safe_ldexp(acc_hi + acc_lo, acc_exp);
            }
        }
        output[(size_t(h) * NQ + row) * D + d] =
            val_nan ? T(as_type<float>(0x7FC00000u)) : T(res);
    }
    bool sg_any = simd_any(dim_cancel);
    if (lane == 0u) {
        sg_cancel_tg[sg] = uchar(sg_any ? 1u : 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) {
        uchar any_c = 0u;
        for (int i = 0; i < 8; ++i) {
            any_c |= sg_cancel_tg[i];
        }
        need_kulisch[size_t(h) * NQ + row] = any_c;
    }
"#;

const INT8_SDPA_POST: &str = r#"
    constexpr int D = 256, KV = 4, H = 24, BLOCK = 256, E = D / 32;
    uint h = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint kh = h / (H / KV);
    size_t q_base = (size_t(h) * NQ + row) * D;
    if (OVERLAY_MODE != 0) {
        if (need_kulisch[size_t(h) * NQ + row] == 0) {
            for (int j = 0; j < E; ++j) {
                uint d = lane * E + j;
                output[q_base + d] = T(sdpa_out[q_base + d]);
            }
            return;
        }
    }
    float scale_val = as_type<float>(SCALE_BITS);

    bool local_bad = ort_is_nan_bits(scale_val)
        || ort_is_inf_bits(scale_val)
        || ort_is_subnormal_bits(scale_val)
        || (!ort_is_zero_bits(scale_val) && (fabs(scale_val) < 1e-10f || fabs(scale_val) > 1e10f));
    float qv[E];
    float ks[E];
    float vs[E];
    float local_max_vs = 0.0f;
    float local_l1 = 0.0f;
    for (int j = 0; j < E; ++j) {
        uint d = lane * E + j;
        float q_d = float(query[q_base + d]);
        float ks_d = key_scales[kh * D + d];
        float vs_d = value_scales[kh * D + d];
        qv[j] = q_d;
        ks[j] = ks_d;
        vs[j] = vs_d;
        if (((as_type<uint>(q_d) & 0x7FFFFFFFu) >= 0x7F800000u)
            || ort_is_subnormal_bits(q_d)
            || fabs(q_d) > 1e10f) {
            local_bad = true;
        }
        if (((as_type<uint>(ks_d) & 0x7FFFFFFFu) >= 0x7F800000u)
            || ort_is_subnormal_bits(ks_d)
            || (!ort_is_zero_bits(ks_d) && (fabs(ks_d) < 1e-10f || fabs(ks_d) > 1e10f))) {
            local_bad = true;
        }
        if (((as_type<uint>(vs_d) & 0x7FFFFFFFu) >= 0x7F800000u)
            || ort_is_subnormal_bits(vs_d)
            || (!ort_is_zero_bits(vs_d) && fabs(vs_d) < 1e-30f)) {
            local_bad = true;
        } else {
            local_max_vs = max(local_max_vs, fabs(vs_d));
        }
        float prod = (q_d * ks_d) * scale_val;
        if (((as_type<uint>(prod) & 0x7FFFFFFFu) >= 0x7F800000u)
            || ort_is_subnormal_bits(prod)
            || (!ort_is_zero_bits(q_d) && !ort_is_zero_bits(ks_d)
                && !ort_is_zero_bits(scale_val)
                && (ort_is_zero_bits(prod) || fabs(prod) < 1e-35f))) {
            local_bad = true;
        }
        local_l1 += fabs(prod);
    }
    float max_vs = simd_max(local_max_vs);
    float row_l1 = 127.0f * simd_sum(local_l1);
    if (max_vs > 0.5f || row_l1 > 2048.0f || (row_l1 * max_vs) > 256.0f) {
        local_bad = true;
    }
    if (OVERLAY_MODE == 0 && !simd_any(local_bad)) {
        for (int j = 0; j < E; ++j) {
            uint d = lane * E + j;
            output[q_base + d] = T(float(sdpa_out[q_base + d]) * vs[j]);
        }
        return;
    }

    int past = position[0];
    int total = past + int(row) + 1;
    size_t table_base = size_t(position[1]) * table_shape[1];
    float out_hi[E] = {};
    float out_lo[E] = {};
    int out_exp[E] = {};
    float max_term_log2[E] = {};
    uchar has_nz_term[E] = {};
    uchar v_flags[E] = {};
    threadgroup uint max_acc_tg[20];
    threadgroup uint min_acc_tg[20];
    if (lane == 0) {
        ort_kulisch_store_tg(max_acc_tg, ort_kulisch_neg_inf());
        ort_kulisch_store_tg(min_acc_tg, ort_kulisch_pos_inf());
    }
    float sum_hi = 0.0f;
    float sum_lo = 0.0f;
    int sum_exp = 0;
    bool has_nan = false;
    bool s_nan = ort_is_nan_bits(scale_val);
    bool s_inf = ort_is_inf_bits(scale_val);
    bool s_neg = (as_type<uint>(scale_val) & 0x80000000u) != 0u;
    int es = 0;
    float ms_abs = (!s_nan && !s_inf && !ort_is_zero_bits(scale_val))
        ? fabs(ort_unpack_finite_f32(scale_val, es))
        : 0.0f;

    for (int token = 0; token < total; ++token) {
        bool from_cache = token < past;
        size_t kv_off;
        if (from_cache) {
            int page = table[table_base + token / BLOCK];
            kv_off = ((size_t(page) * BLOCK + token % BLOCK) * KV + kh) * D;
        } else {
            kv_off = (size_t(token - past) * KV + kh) * D;
        }
        float v[E];
        bool l_nan = false;
        bool l_pinf = false;
        bool l_ninf = false;
        bool l_fin = false;
        long acc[19] = {};
        for (int j = 0; j < E; ++j) {
            uint d = lane * E + j;
            int ki = from_cache ? int(keys[kv_off + d]) : int(new_key[kv_off + d]);
            v[j] = from_cache ? float(values[kv_off + d]) : float(new_value[kv_off + d]);
            float q_d = qv[j];
            float ks_d = ks[j];
            bool c_nan = s_nan || ort_is_nan_bits(ks_d) || ort_is_nan_bits(q_d);
            bool c_inf = s_inf || ort_is_inf_bits(ks_d) || ort_is_inf_bits(q_d);
            bool c_zero = ort_is_zero_bits(scale_val) || ort_is_zero_bits(ks_d)
                || ort_is_zero_bits(q_d) || (ki == 0);
            if (c_nan || (c_inf && c_zero)) {
                l_nan = true;
            } else if (c_inf) {
                uint sign = (as_type<uint>(scale_val) ^ as_type<uint>(ks_d)
                             ^ as_type<uint>(q_d) ^ ((ki < 0) ? 0x80000000u : 0u))
                    & 0x80000000u;
                if (sign != 0u) {
                    l_ninf = true;
                } else {
                    l_pinf = true;
                }
            } else if (!c_zero) {
                ort_kulisch_add_term(acc, q_d, ks_d, ki);
                l_fin = true;
            }
        }
        bool g_nan = simd_any(l_nan);
        bool g_pinf = simd_any(l_pinf);
        bool g_ninf = simd_any(l_ninf);
        bool g_fin = simd_any(l_fin);
        if (has_nan || g_nan || (g_pinf && g_ninf)) {
            has_nan = true;
            continue;
        }
        if (g_ninf) {
            for (int j = 0; j < E; ++j) {
                v_flags[j] |= 1u;
            }
            continue;
        }
        if (!g_pinf && g_fin) {
            for (int i = 0; i < 19; ++i) {
                acc[i] = ort_simd_sum_long(acc[i]);
            }
        }
        float l_span_nat = 0.0f;
        float l_diff_hi = 0.0f;
        float l_diff_lo = 0.0f;
        float l_prev_diff_hi = 0.0f;
        float l_prev_diff_lo = 0.0f;
        int l_flags = 0;
        if (lane == 0) {
            OrtKulisch dot_k = g_pinf
                ? ort_kulisch_pos_inf()
                : (g_fin ? ort_kulisch_from_acc(acc, s_neg) : ort_kulisch_zero());
            OrtKulisch prev_max_k = ort_kulisch_load_tg(max_acc_tg);
            OrtKulisch prev_min_k = ort_kulisch_load_tg(min_acc_tg);
            OrtKulisch next_max_k = ort_kulisch_gt(dot_k, prev_max_k) ? dot_k : prev_max_k;
            OrtKulisch next_min_k = ort_kulisch_lt(dot_k, prev_min_k) ? dot_k : prev_min_k;
            bool next_max_fin = ort_kulisch_is_finite(next_max_k);
            bool next_min_fin = ort_kulisch_is_finite(next_min_k);
            l_span_nat = (next_max_fin && next_min_fin)
                ? ort_kulisch_diff_f32(next_max_k, next_min_k, ms_abs, es)
                : 0.0f;
            float2 l_diff = ort_kulisch_diff_df(dot_k, next_max_k, ms_abs, es);
            l_diff_hi = l_diff.x;
            l_diff_lo = l_diff.y;
            bool prev_is_neg_inf = ort_kulisch_is_neg_inf(prev_max_k);
            float2 l_prev_diff = prev_is_neg_inf
                ? float2(0.0f, 0.0f)
                : ort_kulisch_diff_df(prev_max_k, next_max_k, ms_abs, es);
            l_prev_diff_hi = l_prev_diff.x;
            l_prev_diff_lo = l_prev_diff.y;
            l_flags = (next_max_fin ? 1 : 0) | (next_min_fin ? 2 : 0)
                | (prev_is_neg_inf ? 4 : 0)
                | (ort_kulisch_eq(prev_max_k, next_max_k) ? 8 : 0);
            ort_kulisch_store_tg(max_acc_tg, next_max_k);
            ort_kulisch_store_tg(min_acc_tg, next_min_k);
        }
        float span_nat = simd_broadcast(l_span_nat, 0);
        float2 diff_df = float2(
            simd_broadcast(l_diff_hi, 0),
            simd_broadcast(l_diff_lo, 0));
        float2 prev_diff_df = float2(
            simd_broadcast(l_prev_diff_hi, 0),
            simd_broadcast(l_prev_diff_lo, 0));
        int flags = simd_broadcast(l_flags, 0);
        bool next_max_fin = (flags & 1) != 0;
        bool next_min_fin = (flags & 2) != 0;
        bool prev_is_neg_inf = (flags & 4) != 0;
        bool prev_eq_next = (flags & 8) != 0;
        if (ort_is_nan_bits(diff_df.x) || ort_is_nan_bits(diff_df.y)) {
            has_nan = true;
            continue;
        }
        bool zero_weight = (diff_df.x < -745.133219f)
            || (next_max_fin && next_min_fin && span_nat > 745.133219f);
        for (int j = 0; j < E; ++j) {
            v_flags[j] |= zero_weight
                ? 1u
                : ((v[j] > 0.0f) ? 2u : ((v[j] < 0.0f) ? 4u : 1u));
        }
        float w_hi = 0.0f;
        float w_lo = 0.0f;
        int w_exp = 0;
        ort_exp_scaled_df(diff_df, w_hi, w_lo, w_exp);
        if (prev_is_neg_inf) {
            sum_hi = w_hi;
            sum_lo = w_lo;
            sum_exp = w_exp;
            for (int j = 0; j < E; ++j) {
                out_hi[j] = 0.0f;
                out_lo[j] = 0.0f;
                out_exp[j] = 0;
                if (!ort_is_zero_bits(w_hi) && v[j] != 0.0f) {
                    max_term_log2[j] = float(w_exp) + log2(w_hi * fabs(v[j]));
                    has_nz_term[j] = 1u;
                } else {
                    max_term_log2[j] = 0.0f;
                    has_nz_term[j] = 0u;
                }
                ort_exp_df_add_scaled_f32(out_hi[j], out_lo[j], out_exp[j], w_hi, w_lo, w_exp, v[j]);
            }
        } else {
            if (!prev_eq_next) {
                if (ort_is_nan_bits(prev_diff_df.x) || ort_is_nan_bits(prev_diff_df.y)) {
                    has_nan = true;
                    continue;
                }
                float f_hi = 0.0f;
                float f_lo = 0.0f;
                int f_exp = 0;
                ort_exp_scaled_df(prev_diff_df, f_hi, f_lo, f_exp);
                ort_exp_df_mul_df(sum_hi, sum_lo, sum_exp, f_hi, f_lo, f_exp);
                float shift_log2 = prev_diff_df.x * 1.4426950408889634f;
                for (int j = 0; j < E; ++j) {
                    ort_exp_df_mul_df(out_hi[j], out_lo[j], out_exp[j], f_hi, f_lo, f_exp);
                    if (has_nz_term[j] != 0u) {
                        max_term_log2[j] += shift_log2;
                    }
                }
            }
            ort_exp_df_add(sum_hi, sum_lo, sum_exp, w_hi, w_lo, w_exp);
            for (int j = 0; j < E; ++j) {
                if (!ort_is_zero_bits(w_hi) && v[j] != 0.0f) {
                    float t_log2 = float(w_exp) + log2(w_hi * fabs(v[j]));
                    max_term_log2[j] = (has_nz_term[j] != 0u)
                        ? max(max_term_log2[j], t_log2)
                        : t_log2;
                    if (has_nz_term[j] < 3u) {
                        has_nz_term[j] += 1u;
                    }
                }
                ort_exp_df_add_scaled_f32(out_hi[j], out_lo[j], out_exp[j], w_hi, w_lo, w_exp, v[j]);
                if (!ort_is_zero_bits(out_hi[j]) && !ort_is_nan_bits(out_hi[j])) {
                    float o_log2 = float(out_exp[j]) + log2(fabs(out_hi[j]));
                    max_term_log2[j] = (has_nz_term[j] != 0u)
                        ? max(max_term_log2[j], o_log2)
                        : o_log2;
                }
            }
        }
    }

    if (has_nan || ort_is_nan_bits(sum_hi) || ort_is_inf_bits(sum_hi) || !(sum_hi > 0.0f)) {
        for (int j = 0; j < E; ++j) {
            output[q_base + lane * E + j] = T(as_type<float>(0x7FC00000u));
        }
        return;
    }

    // Detect severe PV cancellation on any finite nonzero value_scales dim and replay
    // only those dims with exact 320-bit fixed-point exp(-|diff|) and a 448-bit Kulisch
    // superaccumulator against the final exact max.
    constexpr float CANCEL_THRESH = (sizeof(T) == 2) ? 20.0f : 14.0f;
    bool need_kulisch_j[E] = {};
    bool any_need_kulisch = false;
    for (int j = 0; j < E; ++j) {
        float vs_d = vs[j];
        if (!ort_is_nan_bits(vs_d) && !ort_is_inf_bits(vs_d) && !ort_is_zero_bits(vs_d)
            && !ort_is_nan_bits(out_hi[j]) && !ort_is_nan_bits(out_lo[j])
            && has_nz_term[j] >= 2u && max_term_log2[j] > -350.0f) {
            if (ort_is_zero_bits(out_hi[j])
                || (max_term_log2[j] - (float(out_exp[j]) + log2(fabs(out_hi[j])))
                    > CANCEL_THRESH)) {
                need_kulisch_j[j] = true;
                any_need_kulisch = true;
            }
        }
    }
    if (simd_any(any_need_kulisch)) {
        for (int j = 0; j < E; ++j) {
            if (!simd_any(need_kulisch_j[j])) {
                continue;
            }
            OrtPvKulisch kacc = {};
            uint dj = lane * E + j;
            for (int token = 0; token < total; ++token) {
                bool from_cache = token < past;
                size_t kv_off;
                if (from_cache) {
                    int page = table[table_base + token / BLOCK];
                    kv_off = ((size_t(page) * BLOCK + token % BLOCK) * KV + kh) * D;
                } else {
                    kv_off = (size_t(token - past) * KV + kh) * D;
                }
                bool l_ninf = false;
                bool l_fin = false;
                long acc[19] = {};
                for (int jj = 0; jj < E; ++jj) {
                    uint d = lane * E + jj;
                    int ki = from_cache ? int(keys[kv_off + d]) : int(new_key[kv_off + d]);
                    float q_d = qv[jj];
                    float ks_d = ks[jj];
                    bool c_inf = s_inf || ort_is_inf_bits(ks_d) || ort_is_inf_bits(q_d);
                    bool c_zero = ort_is_zero_bits(scale_val) || ort_is_zero_bits(ks_d)
                        || ort_is_zero_bits(q_d) || (ki == 0);
                    if (c_inf && !c_zero) {
                        uint sign = (as_type<uint>(scale_val) ^ as_type<uint>(ks_d)
                                     ^ as_type<uint>(q_d) ^ ((ki < 0) ? 0x80000000u : 0u))
                            & 0x80000000u;
                        if (sign != 0u) {
                            l_ninf = true;
                        }
                    } else if (!c_zero) {
                        ort_kulisch_add_term(acc, q_d, ks_d, ki);
                        l_fin = true;
                    }
                }
                if (simd_any(l_ninf)) {
                    continue;
                }
                bool g_fin = simd_any(l_fin);
                if (g_fin) {
                    for (int i = 0; i < 19; ++i) {
                        acc[i] = ort_simd_sum_long(acc[i]);
                    }
                }
                uint l_ws[12] = {};
                int l_has_w = 0;
                if (lane == 0) {
                    OrtKulisch dot_k = g_fin
                        ? ort_kulisch_from_acc(acc, s_neg)
                        : ort_kulisch_zero();
                    l_has_w = ort_kulisch_exp_neg_diff(
                        dot_k,
                        ort_kulisch_load_tg(max_acc_tg),
                        ms_abs,
                        es,
                        l_ws) ? 1 : 0;
                }
                if (simd_broadcast(l_has_w, 0) == 0) {
                    continue;
                }
                uint ws[12];
                for (int i = 0; i < 12; ++i) {
                    ws[i] = simd_broadcast(l_ws[i], 0);
                }
                if (need_kulisch_j[j]) {
                    int vj = from_cache
                        ? int(values[kv_off + dj])
                        : int(new_value[kv_off + dj]);
                    ort_pv_kulisch_add_int8(kacc, ws, vj);
                }
            }
            if (need_kulisch_j[j]) {
                ort_pv_kulisch_to_exp_df(kacc, out_hi[j], out_lo[j], out_exp[j]);
            }
        }
    }

    float inv_sum_hi = 0.0f;
    float inv_sum_lo = 0.0f;
    int inv_sum_exp = 0;
    ort_exp_df_inv(sum_hi, sum_lo, sum_exp, inv_sum_hi, inv_sum_lo, inv_sum_exp);
    float ln_sum = (float(sum_exp) + log2(sum_hi)) * 0.69314718f;
    float min_minus_max_l = 0.0f;
    if (lane == 0) {
        min_minus_max_l = ort_kulisch_diff_f32(
            ort_kulisch_load_tg(min_acc_tg),
            ort_kulisch_load_tg(max_acc_tg),
            ms_abs,
            es);
    }
    float min_minus_max = simd_broadcast(min_minus_max_l, 0);
    bool underflow_any = min_minus_max - ln_sum < -745.133219f;
    for (int j = 0; j < E; ++j) {
        uint d = lane * E + j;
        float vs_d = vs[j];
        if (ort_is_nan_bits(vs_d)) {
            output[q_base + d] = T(as_type<float>(0x7FC00000u));
        } else if (ort_is_inf_bits(vs_d)) {
            uchar vf = v_flags[j] | (underflow_any ? 1u : 0u);
            if (vf == 0u || (vf & 1u) != 0u || (vf & 6u) == 6u) {
                output[q_base + d] = T(as_type<float>(0x7FC00000u));
            } else if ((vf & 2u) != 0u) {
                output[q_base + d] = T(vs_d);
            } else {
                output[q_base + d] = T(-vs_d);
            }
        } else {
            int e_vs = 0;
            float m_vs = ort_unpack_finite_f32(vs_d, e_vs);
            if (ort_is_nan_bits(out_hi[j]) || ort_is_nan_bits(out_lo[j])) {
                output[q_base + d] = T(as_type<float>(0x7FC00000u));
            } else if (ort_is_zero_bits(m_vs) || ort_is_zero_bits(out_hi[j])) {
                output[q_base + d] = T(0.0f);
            } else {
                float r_hi = out_hi[j];
                float r_lo = out_lo[j];
                int r_exp = out_exp[j];
                ort_exp_df_mul_df(r_hi, r_lo, r_exp, inv_sum_hi, inv_sum_lo, inv_sum_exp);
                ort_exp_df_mul_df(r_hi, r_lo, r_exp, m_vs, 0.0f, e_vs);
                float res = ort_safe_ldexp(r_hi + r_lo, r_exp);
                output[q_base + d] = T(res);
            }
        }
    }
"#;

const INT8_GATHER: &str = include_str!("paged_attention_int8_gather.metal");
const INT8_DECODE: &str = include_str!("paged_attention_int8_decode.metal");
const INT8_HEAD: i32 = 256;
const INT8_HEADS: i32 = 24;
const INT8_KV_HEADS: i32 = 4;
const INT8_BLOCK: i32 = 256;
const INT8_PREFILL_TILED_THRESHOLD: i32 = 2048;

unsafe extern "C" {
    fn onnxrt_mlx_supports_metal4_nax(stream: mlx::mlx_stream) -> std::ffi::c_int;

    #[cfg(test)]
    fn onnxrt_mlx_architecture_supports_nax(arch_name: *const std::ffi::c_char) -> std::ffi::c_int;

    fn onnxrt_mlx_int8_paged_decode_nax(
        result: *mut mlx::mlx_array,
        arrays: *const mlx::mlx_array,
        scale: f32,
        partitions: std::ffi::c_int,
        scatter_inplace: std::ffi::c_int,
        pv_mode: std::ffi::c_int,
        stream: mlx::mlx_stream,
        error: *mut std::ffi::c_char,
        error_len: usize,
    ) -> std::ffi::c_int;

    fn onnxrt_mlx_int8_paged_prefill_nax(
        result: *mut mlx::mlx_array,
        arrays: *const mlx::mlx_array,
        scale: f32,
        scatter_inplace: std::ffi::c_int,
        pv_mode: std::ffi::c_int,
        stream: mlx::mlx_stream,
        error: *mut std::ffi::c_char,
        error_len: usize,
    ) -> std::ffi::c_int;

    #[cfg(test)]
    fn onnxrt_mlx_int8_nax_prescale_probe(
        out_row_scale: *mut mlx::mlx_array,
        out_need_exact: *mut mlx::mlx_array,
        query: mlx::mlx_array,
        key_scales: mlx::mlx_array,
        value_scales: mlx::mlx_array,
        scale: f32,
        is_prefill: std::ffi::c_int,
        stream: mlx::mlx_stream,
        error: *mut std::ffi::c_char,
        error_len: usize,
    ) -> std::ffi::c_int;

    #[cfg(test)]
    fn onnxrt_mlx_int8_nax_pv_stats_probe(
        out_result: *mut mlx::mlx_array,
        out_pv_stats: *mut mlx::mlx_array,
        out_need_exact: *mut mlx::mlx_array,
        arrays: *const mlx::mlx_array,
        scale: f32,
        partitions: std::ffi::c_int,
        scatter_inplace: std::ffi::c_int,
        is_prefill: std::ffi::c_int,
        stream: mlx::mlx_stream,
        error: *mut std::ffi::c_char,
        error_len: usize,
    ) -> std::ffi::c_int;

    #[cfg(test)]
    fn onnxrt_mlx_int8_nax_prescale_probe_fast(
        out_row_scale: *mut mlx::mlx_array,
        out_need_exact: *mut mlx::mlx_array,
        query: mlx::mlx_array,
        key_scales: mlx::mlx_array,
        value_scales: mlx::mlx_array,
        scale: f32,
        is_prefill: std::ffi::c_int,
        stream: mlx::mlx_stream,
        error: *mut std::ffi::c_char,
        error_len: usize,
    ) -> std::ffi::c_int;

    #[cfg(test)]
    fn onnxrt_mlx_int8_nax_fast_probe(
        out_result: *mut mlx::mlx_array,
        out_need_exact: *mut mlx::mlx_array,
        arrays: *const mlx::mlx_array,
        scale: f32,
        partitions: std::ffi::c_int,
        scatter_inplace: std::ffi::c_int,
        is_prefill: std::ffi::c_int,
        stream: mlx::mlx_stream,
        error: *mut std::ffi::c_char,
        error_len: usize,
    ) -> std::ffi::c_int;

    #[cfg(test)]
    fn onnxrt_mlx_int8_nax_fast_stats_probe(
        out_result: *mut mlx::mlx_array,
        out_need_exact: *mut mlx::mlx_array,
        out_fast_stats: *mut mlx::mlx_array,
        arrays: *const mlx::mlx_array,
        scale: f32,
        partitions: std::ffi::c_int,
        scatter_inplace: std::ffi::c_int,
        is_prefill: std::ffi::c_int,
        stream: mlx::mlx_stream,
        error: *mut std::ffi::c_char,
        error_len: usize,
    ) -> std::ffi::c_int;

    #[cfg(test)]
    fn onnxrt_mlx_int8_nax_fast_occupancy_probe(
        stream: mlx::mlx_stream,
        out_dec_max_threads: *mut u32,
        out_dec_static_tg_bytes: *mut u32,
        out_pref_max_threads: *mut u32,
        out_pref_static_tg_bytes: *mut u32,
        error: *mut std::ffi::c_char,
        error_len: usize,
    ) -> std::ffi::c_int;

    #[cfg(test)]
    fn onnxrt_mlx_int8_nax_set_force_fast_load_failure(enable: std::ffi::c_int);
}

fn c_error_string(buf: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Return true when the active stream is a GPU with Metal 4.0 NAX support compiled in.
pub(super) fn supports_metal4_nax(ctx: &TranslationContext) -> bool {
    if !gpu_stream(ctx).unwrap_or(false) {
        return false;
    }
    static NAX_SUPPORTED: OnceLock<bool> = OnceLock::new();
    *NAX_SUPPORTED.get_or_init(|| unsafe { onnxrt_mlx_supports_metal4_nax(ctx.stream()) != 0 })
}

fn prepare_nax_inputs(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array; 9],
    scatter_inplace: bool,
) -> Result<[mlx::mlx_array; 9], MlxError> {
    let mut inputs = *arrays;
    for i in [0, 3, 4, 5, 6, 7, 8] {
        inputs[i] = ctx.contiguous(inputs[i])?;
    }
    if !scatter_inplace {
        // Preserve zero-copy pointer identity on K/V cache buffers when scattering in place.
        inputs[1] = ctx.contiguous(inputs[1])?;
        inputs[2] = ctx.contiguous(inputs[2])?;
    }
    Ok(inputs)
}

/// Default-on single-pass Metal 4 NAX INT8 paged attention fast path (`pv_mode == 3`).
/// Controlled per-session via `ep.mlx.int8_nax_fast` (`0` or `1`, taking precedence over
/// `ONNXRUNTIME_EP_MLX_INT8_NAX_FAST`), falling back to compensated NAX kernels when disabled.
fn int8_nax_fast_enabled(session_override: Option<bool>) -> bool {
    crate::config::session_or_env_default_on(session_override, "ONNXRUNTIME_EP_MLX_INT8_NAX_FAST")
}

fn int8_nax_decode_parts(length: i32, fast: bool) -> i32 {
    if let Ok(value) = std::env::var("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS")
        && let Ok(parsed) = value.parse::<i32>()
        && (1..=64).contains(&parsed)
    {
        return parsed;
    }
    if length <= 1024 {
        5
    } else if fast {
        if length <= 10240 {
            10
        } else if length <= 163840 {
            20
        } else {
            40
        }
    } else if length <= 32768 {
        10
    } else if length <= 163840 {
        20
    } else {
        40
    }
}

fn int8_nax_prefill_enabled() -> bool {
    !matches!(
        std::env::var("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX")
            .ok()
            .as_deref(),
        Some("0") | Some("gather")
    )
}

fn try_inspect_materialized_f32_scales<T>(
    ctx: &TranslationContext,
    arr: mlx::mlx_array,
    expected: usize,
    predicate: impl FnOnce(&[f32]) -> T,
) -> Option<T> {
    if ctx.dtype_of(arr) != mlx::mlx_dtype__MLX_FLOAT32
        || unsafe { mlx::mlx_array_size(arr) } != expected
    {
        return None;
    }
    let mut available = false;
    let mut row_contiguous = false;
    if unsafe { mlx::_mlx_array_is_available(&mut available, arr) } != 0
        || !available
        || unsafe { mlx::_mlx_array_is_row_contiguous(&mut row_contiguous, arr) } != 0
        || !row_contiguous
    {
        return None;
    }
    let ptr = unsafe { mlx::mlx_array_data_float32(arr) };
    if ptr.is_null() {
        return None;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, expected) };
    Some(predicate(slice))
}

fn inspect_materialized_f32_scales(
    ctx: &TranslationContext,
    arr: mlx::mlx_array,
    expected: usize,
    predicate: impl FnOnce(&[f32]) -> bool,
) -> bool {
    try_inspect_materialized_f32_scales(ctx, arr, expected, predicate).unwrap_or(false)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Int8NaxScaleMode {
    Unsafe,
    Fast,
    ExactPv,
    FastConditional,
}

impl Int8NaxScaleMode {
    fn pv_mode_arg(self, fast: bool) -> std::ffi::c_int {
        match self {
            Self::Fast => {
                if fast {
                    3
                } else {
                    0
                }
            }
            Self::ExactPv => 1,
            Self::FastConditional => {
                if fast {
                    3
                } else {
                    2
                }
            }
            Self::Unsafe => unreachable!("Unsafe must not dispatch to NAX"),
        }
    }
}

/// Classify FP32 INT8 scale tensors for Metal 4 NAX:
/// - `Unsafe`: wrong dtype/size, or materialized non-finite/extreme `key_scales` (per-KV-head
///   dynamic range exceeding `1024x`) — routes to the compensated portable kernel.
/// - `Fast`: materialized finite `value_scales` with `|value_scales| <= 1.0` (runs the NAX
///   hot path with tile-wise 48-bit compensated PV and 2-pass `t_prob_lo` tensor-op PV when
///   `|value_scales| > 0.004`, and zero overlay overhead).
/// - `ExactPv`: materialized non-finite or `|value_scales| > 1.0` (routes inside the NAX
///   primitive to the compensated double-float PV path while preserving in-place GPU scatter).
/// - `FastConditional`: lazy/non-contiguous `value_scales` (runs the NAX hot path and lets
///   the GPU prescale kernel trigger the exact DF overlay only for rows with `|vs| > 1.0` or
///   non-finite scales, without a host sync).
fn int8_scales_nax_mode(
    ctx: &TranslationContext,
    key_scales: mlx::mlx_array,
    value_scales: mlx::mlx_array,
    scale: f32,
) -> Int8NaxScaleMode {
    const MIN_NAX_KEY_SCALE: f32 = 1e-30;
    const MAX_NAX_KEY_SCALE: f32 = 1e30;
    const MIN_FAST_KEY_SCALE: f32 = 1e-12;
    const MAX_FAST_KEY_SCALE: f32 = 1e12;
    const MAX_HEAD_SCALE_RATIO: f32 = 1024.0;
    const MIN_FAST_SCALE: f32 = 1e-12;
    const MAX_FAST_SCALE: f32 = 1e12;
    const MAX_FAST_KEY_SCALE_PRODUCT: f32 = 64.0;
    const MIN_FAST_VALUE_SCALE: f32 = 1e-30;
    const MAX_FAST_VALUE_SCALE: f32 = 1.0;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum KeyState {
        Unsafe,
        Conditional,
        Fast,
    }
    let head = INT8_HEAD as usize;
    let expected = (INT8_KV_HEADS as usize) * head;
    if ctx.dtype_of(key_scales) != mlx::mlx_dtype__MLX_FLOAT32
        || ctx.dtype_of(value_scales) != mlx::mlx_dtype__MLX_FLOAT32
        || unsafe { mlx::mlx_array_size(key_scales) } != expected
        || unsafe { mlx::mlx_array_size(value_scales) } != expected
    {
        return Int8NaxScaleMode::Unsafe;
    }
    let scale_fast = scale.is_finite()
        && scale > 0.0
        && !scale.is_subnormal()
        && (MIN_FAST_SCALE..=MAX_FAST_SCALE).contains(&scale);
    let key_state = try_inspect_materialized_f32_scales(ctx, key_scales, expected, |slice| {
        let mut all_fast = scale_fast;
        for kh_scales in slice.chunks_exact(head) {
            let mut min_nz = f32::INFINITY;
            let mut max_abs = 0.0f32;
            for &s in kh_scales {
                if !s.is_finite() || s.is_subnormal() {
                    return KeyState::Unsafe;
                }
                let a = s.abs();
                if a > 0.0 {
                    if !(MIN_NAX_KEY_SCALE..=MAX_NAX_KEY_SCALE).contains(&a) {
                        return KeyState::Unsafe;
                    }
                    if !(MIN_FAST_KEY_SCALE..=MAX_FAST_KEY_SCALE).contains(&a) {
                        all_fast = false;
                    }
                    min_nz = min_nz.min(a);
                    max_abs = max_abs.max(a);
                }
            }
            if max_abs > 0.0 {
                if max_abs > min_nz * MAX_HEAD_SCALE_RATIO {
                    return KeyState::Unsafe;
                }
                if all_fast && max_abs * scale > MAX_FAST_KEY_SCALE_PRODUCT {
                    all_fast = false;
                }
            }
        }
        if all_fast {
            KeyState::Fast
        } else {
            KeyState::Conditional
        }
    });
    if key_state == Some(KeyState::Unsafe) {
        return Int8NaxScaleMode::Unsafe;
    }
    let value_state = try_inspect_materialized_f32_scales(ctx, value_scales, expected, |slice| {
        slice.iter().all(|&s| {
            s.is_finite()
                && !s.is_subnormal()
                && (s == 0.0 || (MIN_FAST_VALUE_SCALE..=MAX_FAST_VALUE_SCALE).contains(&s.abs()))
        })
    });
    match (key_state, value_state) {
        (Some(KeyState::Fast), Some(true)) => Int8NaxScaleMode::Fast,
        (_, Some(false)) => Int8NaxScaleMode::ExactPv,
        _ => Int8NaxScaleMode::FastConditional,
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e: u32 = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x03FF) << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Return true when `INT8_GATHER` + MLX FP32 SDPA + `INT8_SDPA_POST` can execute without
/// intermediate FP32 key-dequantization overflow/underflow, cross-channel QK cancellation,
/// deep-sink probability underflow, or `0 * inf` value-scale corruption. When `query` is lazy
/// or non-contiguous, `INT8_SDPA_POST` enforces the same per-row L1/finiteness guard on GPU.
fn int8_gather_sdpa_safe(
    ctx: &TranslationContext,
    query: mlx::mlx_array,
    key_scales: mlx::mlx_array,
    value_scales: mlx::mlx_array,
    scale: f32,
) -> bool {
    const MIN_SAFE_SCALE: f32 = 1e-10;
    const MAX_SAFE_SCALE: f32 = 1e10;
    const MAX_HEAD_SCALE_RATIO: f32 = 1024.0;
    const MIN_SAFE_VALUE_SCALE: f32 = 1e-30;
    const MAX_SAFE_VALUE_SCALE: f32 = 0.5;
    const MAX_SAFE_QUERY: f32 = 1e10;
    const MIN_SAFE_PROD: f32 = 1e-35;
    const MAX_SAFE_ROW_L1: f32 = 2048.0;
    const MAX_SAFE_L1_VS: f32 = 256.0;
    if !scale.is_finite()
        || (scale != 0.0 && !(MIN_SAFE_SCALE..=MAX_SAFE_SCALE).contains(&scale.abs()))
    {
        return false;
    }
    let head = INT8_HEAD as usize;
    let kv_heads = INT8_KV_HEADS as usize;
    let expected = kv_heads * head;
    let mut max_vs = [0.0f32; INT8_KV_HEADS as usize];
    let value_ok = inspect_materialized_f32_scales(ctx, value_scales, expected, |slice| {
        for (kh, vs_head) in slice.chunks_exact(head).enumerate() {
            let mut m = 0.0f32;
            for &s in vs_head {
                if !s.is_finite()
                    || s.is_subnormal()
                    || (s != 0.0 && s.abs() < MIN_SAFE_VALUE_SCALE)
                    || s.abs() > MAX_SAFE_VALUE_SCALE
                {
                    return false;
                }
                m = m.max(s.abs());
            }
            max_vs[kh] = m;
        }
        true
    });
    if !value_ok {
        return false;
    }
    let mut ks_buf = [0.0f32; (INT8_KV_HEADS * INT8_HEAD) as usize];
    let key_ok = inspect_materialized_f32_scales(ctx, key_scales, expected, |slice| {
        for kh_scales in slice.chunks_exact(head) {
            let mut min_nz = f32::INFINITY;
            let mut max_abs = 0.0f32;
            for &s in kh_scales {
                if !s.is_finite() {
                    return false;
                }
                let a = s.abs();
                if a > 0.0 {
                    if !(MIN_SAFE_SCALE..=MAX_SAFE_SCALE).contains(&a) {
                        return false;
                    }
                    min_nz = min_nz.min(a);
                    max_abs = max_abs.max(a);
                }
            }
            if max_abs > 0.0 && max_abs > min_nz * MAX_HEAD_SCALE_RATIO {
                return false;
            }
        }
        ks_buf.copy_from_slice(slice);
        true
    });
    if !key_ok {
        return false;
    }

    let mut available = false;
    let mut row_contiguous = false;
    if unsafe { mlx::_mlx_array_is_available(&mut available, query) } != 0
        || !available
        || unsafe { mlx::_mlx_array_is_row_contiguous(&mut row_contiguous, query) } != 0
        || !row_contiguous
    {
        return true;
    }
    let heads = INT8_HEADS as usize;
    let gqa = heads / kv_heads;
    let q_size = unsafe { mlx::mlx_array_size(query) };
    if q_size == 0 || !q_size.is_multiple_of(heads * head) {
        return false;
    }
    let nq = q_size / (heads * head);
    let q_dtype = ctx.dtype_of(query);
    let check_rows = |read_q: &dyn Fn(usize) -> f32| -> bool {
        for h in 0..heads {
            let kh = h / gqa;
            let ks_row = &ks_buf[kh * head..(kh + 1) * head];
            let mvs = max_vs[kh];
            for r in 0..nq {
                let row_off = (h * nq + r) * head;
                let mut row_l1 = 0.0f32;
                for (d, &ks) in ks_row.iter().enumerate() {
                    let qv = read_q(row_off + d);
                    if !qv.is_finite() || qv.is_subnormal() || qv.abs() > MAX_SAFE_QUERY {
                        return false;
                    }
                    let prod = (qv * ks) * scale;
                    if !prod.is_finite() || prod.is_subnormal() {
                        return false;
                    }
                    if qv != 0.0 && ks != 0.0 && scale != 0.0 && prod.abs() < MIN_SAFE_PROD {
                        return false;
                    }
                    row_l1 += prod.abs();
                }
                let l1_score = 127.0 * row_l1;
                if !l1_score.is_finite()
                    || l1_score > MAX_SAFE_ROW_L1
                    || l1_score * mvs > MAX_SAFE_L1_VS
                {
                    return false;
                }
            }
        }
        true
    };
    if q_dtype == mlx::mlx_dtype__MLX_FLOAT32 {
        let ptr = unsafe { mlx::mlx_array_data_float32(query) };
        if ptr.is_null() {
            return false;
        }
        let slice = unsafe { std::slice::from_raw_parts(ptr, q_size) };
        check_rows(&|i| slice[i])
    } else if q_dtype == mlx::mlx_dtype__MLX_FLOAT16 {
        let ptr = unsafe { mlx::mlx_array_data_uint8(query) };
        if ptr.is_null() {
            return false;
        }
        let raw = unsafe { std::slice::from_raw_parts(ptr, q_size * 2) };
        check_rows(&|i| f16_bits_to_f32(u16::from_ne_bytes([raw[2 * i], raw[2 * i + 1]])))
    } else if q_dtype == mlx::mlx_dtype__MLX_BFLOAT16 {
        let ptr = unsafe { mlx::mlx_array_data_uint8(query) };
        if ptr.is_null() {
            return false;
        }
        let raw = unsafe { std::slice::from_raw_parts(ptr, q_size * 2) };
        check_rows(&|i| {
            f32::from_bits(u32::from(u16::from_ne_bytes([raw[2 * i], raw[2 * i + 1]])) << 16)
        })
    } else {
        false
    }
}

/// Direct paged INT8 attention for Qwen3.8 head geometry (`H=24, KV=4, D=256, BLOCK=256`).
///
/// Returns `(output, scattered_on_gpu)`:
/// - On Metal 4.0 NAX GPUs (M5+), dispatches the AOT-compiled NAX decode (`queries <= 8`) or
///   NAX prefill (`queries > 8, length >= 2048`) primitive, optionally scattering the newly
///   quantized INT8 KV rows into the unified-memory cache in place on the GPU.
/// - Otherwise falls back to the portable Metal 3.x INT8 decode or INT8 gather + fused SDPA
///   path (`scattered_on_gpu == false`).
pub(super) fn int8_attention(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array; 9],
    queries: i32,
    length: i32,
    scale: f32,
    scatter_inplace: bool,
) -> Result<(mlx::mlx_array, bool), MlxError> {
    let names = [
        "query",
        "keys",
        "values",
        "table",
        "new_key",
        "new_value",
        "position",
        "key_scales",
        "value_scales",
    ];
    let query_is_f16 = ctx.dtype_of(arrays[0]) == mlx::mlx_dtype__MLX_FLOAT16;
    let nax_mode = if query_is_f16 {
        int8_scales_nax_mode(ctx, arrays[7], arrays[8], scale)
    } else {
        Int8NaxScaleMode::Unsafe
    };
    if queries > 8 {
        if length >= INT8_PREFILL_TILED_THRESHOLD
            && supports_metal4_nax(ctx)
            && int8_nax_prefill_enabled()
            && nax_mode != Int8NaxScaleMode::Unsafe
        {
            let fast = int8_nax_fast_enabled(ctx.int8_nax_fast_override());
            let inputs = prepare_nax_inputs(ctx, arrays, scatter_inplace)?;
            let mut out = unsafe { mlx::mlx_array_new() };
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                onnxrt_mlx_int8_paged_prefill_nax(
                    &mut out,
                    inputs.as_ptr(),
                    scale,
                    i32::from(scatter_inplace),
                    nax_mode.pv_mode_arg(fast),
                    ctx.stream(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                unsafe { mlx::mlx_array_free(out) };
                let detail = c_error_string(&err_buf);
                return Err(format!(
                    "PagedAttention: INT8 NAX prefill failed (status {rc}, length {length}): {detail}"
                ));
            }
            #[cfg(test)]
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(|c| c.set(c.get() + 1));
            return Ok((ctx.keep(crate::mlx::Array::from_raw(out)), scatter_inplace));
        }
        if int8_gather_sdpa_safe(ctx, arrays[0], arrays[7], arrays[8], scale) {
            #[cfg(test)]
            TEST_INT8_GATHER_DISPATCHES.with(|c| c.set(c.get() + 1));
            // Run the gather + SDPA fallback in FP32 and apply `value_scales` (plus a per-row
            // exact DF guard for lazy cancelling/extreme queries) in a single post-SDPA kernel.
            let gathered = dispatch(
                ctx,
                c"onnxrt_mlx_int8_paged_gather",
                INT8_GATHER,
                &names[1..8],
                &arrays[1..8],
                &[(c"LENGTH", length)],
                &[
                    (
                        "out_key",
                        vec![1, INT8_KV_HEADS, length, INT8_HEAD],
                        mlx::mlx_dtype__MLX_FLOAT32,
                    ),
                    (
                        "out_value",
                        vec![1, INT8_KV_HEADS, length, INT8_HEAD],
                        mlx::mlx_dtype__MLX_FLOAT32,
                    ),
                ],
                [INT8_HEAD * INT8_KV_HEADS, length, 1],
                [256, 1, 1],
            )?;
            let query_sdpa = ctx.astype(arrays[0], mlx::mlx_dtype__MLX_FLOAT32)?;
            let empty = mlx::mlx_array_ {
                ctx: std::ptr::null_mut(),
            };
            let force_fused = length >= INT8_PREFILL_TILED_THRESHOLD;
            let out = ctx.emit(|res, st| unsafe {
                mlx::mlx_fast_scaled_dot_product_attention(
                    res,
                    query_sdpa,
                    gathered[0],
                    gathered[1],
                    scale,
                    c"causal".as_ptr(),
                    empty,
                    empty,
                    force_fused,
                    st,
                )
            })?;
            let post_inputs = [
                out, arrays[0], arrays[1], arrays[2], arrays[3], arrays[4], arrays[5], arrays[6],
                arrays[7], arrays[8], arrays[6],
            ];
            let post = dispatch_with_header(
                ctx,
                c"onnxrt_mlx_int8_paged_sdpa_post",
                INT8_SDPA_POST,
                INT8_DF_HEADER,
                &[
                    "sdpa_out",
                    "query",
                    "keys",
                    "values",
                    "table",
                    "new_key",
                    "new_value",
                    "position",
                    "key_scales",
                    "value_scales",
                    "need_kulisch",
                ],
                &post_inputs,
                &[
                    (c"NQ", queries),
                    (c"SCALE_BITS", scale.to_bits() as i32),
                    (c"OVERLAY_MODE", 0),
                ],
                &[(
                    "output",
                    vec![1, INT8_HEADS, queries, INT8_HEAD],
                    ctx.dtype_of(arrays[0]),
                )],
                [INT8_HEADS * 32, queries, 1],
                [32, 1, 1],
            )?;
            return Ok((post[0], false));
        }
    } else {
        let nax_decode_enabled = supports_metal4_nax(ctx)
            && !std::env::var_os("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX").is_some_and(|v| v == "0")
            && nax_mode != Int8NaxScaleMode::Unsafe;
        if nax_decode_enabled {
            let fast = int8_nax_fast_enabled(ctx.int8_nax_fast_override());
            let inputs = prepare_nax_inputs(ctx, arrays, scatter_inplace)?;
            let parts = int8_nax_decode_parts(length, fast);
            let mut out = unsafe { mlx::mlx_array_new() };
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                onnxrt_mlx_int8_paged_decode_nax(
                    &mut out,
                    inputs.as_ptr(),
                    scale,
                    parts,
                    i32::from(scatter_inplace),
                    nax_mode.pv_mode_arg(fast),
                    ctx.stream(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                unsafe { mlx::mlx_array_free(out) };
                let detail = c_error_string(&err_buf);
                return Err(format!(
                    "PagedAttention: INT8 NAX decode failed (status {rc}, queries {queries}, length {length}): {detail}"
                ));
            }
            #[cfg(test)]
            TEST_INT8_NAX_DECODE_DISPATCHES.with(|c| c.set(c.get() + 1));
            return Ok((ctx.keep(crate::mlx::Array::from_raw(out)), scatter_inplace));
        }
    }

    let parts = if queries > 8 {
        let bytes_per_part =
            3usize * (INT8_HEADS as usize) * (queries as usize) * (INT8_HEAD as usize) * 4;
        let max_parts = ((32 * 1024 * 1024) / bytes_per_part.max(1)).clamp(1, 64) as i32;
        max_parts.min(((length + INT8_BLOCK - 1) / INT8_BLOCK).max(1))
    } else if length <= 16384 {
        128
    } else if length <= 65536 {
        256
    } else {
        512
    };
    let tg_rows = queries.min(8);
    let grid_y = ((queries + tg_rows - 1) / tg_rows) * tg_rows;
    let templates = [
        (c"NQ", queries),
        (c"TG_ROWS", tg_rows),
        (c"PARTITIONS", parts),
        (c"SCALE_BITS", scale.to_bits() as i32),
    ];
    let partials = dispatch_with_header(
        ctx,
        c"onnxrt_mlx_int8_paged_decode",
        INT8_DECODE,
        INT8_DF_HEADER,
        &names,
        arrays,
        &templates,
        &[
            (
                "output",
                vec![INT8_HEADS, queries, parts, INT8_HEAD],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "output_lo",
                vec![INT8_HEADS, queries, parts, INT8_HEAD],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "output_exp",
                vec![INT8_HEADS, queries, parts, INT8_HEAD],
                mlx::mlx_dtype__MLX_INT32,
            ),
            (
                "partial_sums",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_sums_lo",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_sums_exp",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_INT32,
            ),
            (
                "partial_maxima",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_maxima_lo",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_maxima_exp",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_INT32,
            ),
            (
                "partial_minima",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_minima_lo",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_minima_exp",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_INT32,
            ),
            (
                "partial_maxima_acc",
                vec![INT8_HEADS, queries, parts, 20],
                mlx::mlx_dtype__MLX_UINT32,
            ),
            (
                "partial_minima_acc",
                vec![INT8_HEADS, queries, parts, 20],
                mlx::mlx_dtype__MLX_UINT32,
            ),
            (
                "partial_cancelled",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_UINT8,
            ),
        ],
        [INT8_HEADS / 2 * 32, grid_y, parts],
        [32, tg_rows, 1],
    )?;
    let reduce_inputs = [
        partials[0],
        partials[1],
        partials[2],
        partials[3],
        partials[4],
        partials[5],
        partials[6],
        partials[7],
        partials[8],
        partials[9],
        partials[10],
        partials[11],
        partials[12],
        partials[13],
        partials[14],
        arrays[8],
    ];
    let reduced = dispatch_with_header(
        ctx,
        c"onnxrt_mlx_int8_paged_decode_reduce",
        INT8_PARTIALS_REDUCE,
        INT8_DF_HEADER,
        &[
            "partials",
            "partials_lo",
            "partials_exp",
            "sums",
            "sums_lo",
            "sums_exp",
            "maxima",
            "maxima_lo",
            "maxima_exp",
            "minima",
            "minima_lo",
            "minima_exp",
            "maxima_acc",
            "minima_acc",
            "partial_cancelled",
            "value_scales",
        ],
        &reduce_inputs,
        &[
            (c"D", INT8_HEAD),
            (c"H", INT8_HEADS),
            (c"KV", INT8_KV_HEADS),
            (c"NQ", queries),
            (c"PARTITIONS", parts),
            (c"SCALE_BITS", scale.to_bits() as i32),
        ],
        &[
            (
                "output",
                vec![1, INT8_HEADS, queries, INT8_HEAD],
                ctx.dtype_of(arrays[0]),
            ),
            (
                "need_kulisch",
                vec![INT8_HEADS, queries],
                mlx::mlx_dtype__MLX_UINT8,
            ),
        ],
        [INT8_HEADS * INT8_HEAD, queries, 1],
        [INT8_HEAD, 1, 1],
    )?;
    let overlay_inputs = [
        reduced[0], arrays[0], arrays[1], arrays[2], arrays[3], arrays[4], arrays[5], arrays[6],
        arrays[7], arrays[8], reduced[1],
    ];
    let overlay = dispatch_with_header(
        ctx,
        c"onnxrt_mlx_int8_paged_sdpa_post",
        INT8_SDPA_POST,
        INT8_DF_HEADER,
        &[
            "sdpa_out",
            "query",
            "keys",
            "values",
            "table",
            "new_key",
            "new_value",
            "position",
            "key_scales",
            "value_scales",
            "need_kulisch",
        ],
        &overlay_inputs,
        &[
            (c"NQ", queries),
            (c"SCALE_BITS", scale.to_bits() as i32),
            (c"OVERLAY_MODE", 1),
        ],
        &[(
            "output",
            vec![1, INT8_HEADS, queries, INT8_HEAD],
            ctx.dtype_of(arrays[0]),
        )],
        [INT8_HEADS * 32, queries, 1],
        [32, 1, 1],
    )?;
    Ok((overlay[0], false))
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    ctx: &mut TranslationContext,
    name: &CStr,
    source: &str,
    input_names: &[&str],
    arrays: &[mlx::mlx_array],
    templates: &[(&CStr, i32)],
    specs: &[(&str, Vec<i32>, mlx::mlx_dtype)],
    grid: [i32; 3],
    group: [i32; 3],
) -> Result<Vec<mlx::mlx_array>, MlxError> {
    dispatch_with_header(
        ctx,
        name,
        source,
        "",
        input_names,
        arrays,
        templates,
        specs,
        grid,
        group,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_with_header(
    ctx: &mut TranslationContext,
    name: &CStr,
    source: &str,
    header: &str,
    input_names: &[&str],
    arrays: &[mlx::mlx_array],
    templates: &[(&CStr, i32)],
    specs: &[(&str, Vec<i32>, mlx::mlx_dtype)],
    grid: [i32; 3],
    group: [i32; 3],
) -> Result<Vec<mlx::mlx_array>, MlxError> {
    let output_names = specs.iter().map(|spec| spec.0).collect::<Vec<_>>();
    let kernel = crate::mlx::metal::cached_fast_metal_kernel(
        name,
        input_names,
        &output_names,
        source,
        header,
        true,
        false,
    )?;
    let config = unsafe { mlx::mlx_fast_metal_kernel_config_new() };
    let mut rc = unsafe {
        mlx::mlx_fast_metal_kernel_config_add_template_arg_dtype(config, c"T".as_ptr(), specs[0].2)
    };
    for &(name, value) in templates {
        rc |= unsafe {
            mlx::mlx_fast_metal_kernel_config_add_template_arg_int(config, name.as_ptr(), value)
        };
    }
    for (_, shape, dtype) in specs {
        rc |= unsafe {
            mlx::mlx_fast_metal_kernel_config_add_output_arg(
                config,
                shape.as_ptr(),
                shape.len(),
                *dtype,
            )
        };
    }
    rc |= unsafe { mlx::mlx_fast_metal_kernel_config_set_grid(config, grid[0], grid[1], grid[2]) };
    rc |= unsafe {
        mlx::mlx_fast_metal_kernel_config_set_thread_group(config, group[0], group[1], group[2])
    };
    let mut input = VectorArray::new();
    for &array in arrays {
        input.append(array);
    }
    let mut result = VectorArray::new();
    if rc == 0 {
        rc = unsafe {
            mlx::mlx_fast_metal_kernel_apply(
                result.as_mut_ptr(),
                kernel,
                input.as_raw(),
                config,
                ctx.stream(),
            )
        };
    }
    unsafe {
        mlx::mlx_fast_metal_kernel_config_free(config);
    }
    if rc != 0 || result.size() != specs.len() {
        return Err(format!(
            "PagedAttention: direct Metal dispatch failed (status {rc}); verify GPU limits and cache geometry"
        ));
    }
    Ok((0..specs.len()).map(|i| ctx.keep(result.get(i))).collect())
}

#[cfg(test)]
mod tests {
    use super::{
        INT8_BLOCK, INT8_HEAD, INT8_HEADS, INT8_KV_HEADS, Int8NaxScaleMode,
        TEST_INT8_GATHER_DISPATCHES, TEST_INT8_NAX_DECODE_DISPATCHES,
        TEST_INT8_NAX_PREFILL_DISPATCHES, c_error_string, f16_bits_to_f32, int8_attention,
        int8_gather_sdpa_safe, int8_nax_decode_parts, int8_scales_nax_mode,
        onnxrt_mlx_architecture_supports_nax, onnxrt_mlx_int8_nax_fast_occupancy_probe,
        onnxrt_mlx_int8_nax_fast_probe, onnxrt_mlx_int8_nax_fast_stats_probe,
        onnxrt_mlx_int8_nax_prescale_probe, onnxrt_mlx_int8_nax_prescale_probe_fast,
        onnxrt_mlx_int8_nax_pv_stats_probe, onnxrt_mlx_int8_nax_set_force_fast_load_failure,
        partitions, prepare_nax_inputs, supports_metal4_nax,
    };
    use crate::engine::{Plan, TranslationContext};
    use crate::mlx::{self as mlx_wrap, Array, VectorArray};
    use crate::resources::OperationResources;
    use crate::sys::mlx;
    use std::cell::Cell;
    use std::ffi::{OsStr, OsString, c_void};
    use std::sync::{Mutex, MutexGuard};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvGuard {
        _lock: MutexGuard<'static, ()>,
        saved: Vec<(&'static str, Option<OsString>)>,
    }

    impl EnvGuard {
        fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
            let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mut saved = Vec::with_capacity(vars.len());
            for &(key, val) in vars {
                saved.push((key, std::env::var_os(key)));
                match val {
                    Some(v) => unsafe { std::env::set_var(key, OsStr::new(v)) },
                    None => unsafe { std::env::remove_var(key) },
                }
            }
            Self { _lock: lock, saved }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (key, old) in self.saved.drain(..).rev() {
                match old {
                    Some(v) => unsafe { std::env::set_var(key, v) },
                    None => unsafe { std::env::remove_var(key) },
                }
            }
        }
    }

    struct GpuStream(mlx::mlx_stream);

    impl GpuStream {
        fn new() -> Option<Self> {
            let mut dev = unsafe { mlx::mlx_device_new() };
            if unsafe { mlx::mlx_get_default_device(&mut dev) } != 0 {
                unsafe { mlx::mlx_device_free(dev) };
                return None;
            }
            let mut kind = mlx::mlx_device_type__MLX_CPU;
            let rc = unsafe { mlx::mlx_device_get_type(&mut kind, dev) };
            unsafe { mlx::mlx_device_free(dev) };
            if rc != 0 || kind != mlx::mlx_device_type__MLX_GPU {
                return None;
            }
            let stream = unsafe { mlx::mlx_default_gpu_stream_new() };
            if stream.ctx.is_null() {
                return None;
            }
            Some(Self(stream))
        }
    }

    impl Drop for GpuStream {
        fn drop(&mut self) {
            unsafe { mlx::mlx_stream_free(self.0) };
        }
    }

    fn make_gpu_ctx<'a>(plan: &'a mut Plan, stream: &GpuStream) -> TranslationContext<'a> {
        TranslationContext::new(
            plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.0,
            &OperationResources::UNMANAGED,
        )
    }

    fn f32_array(ctx: &mut TranslationContext, data: &[f32], shape: &[i32]) -> mlx::mlx_array {
        let arr = Array::from_data(
            data.as_ptr() as *const c_void,
            shape,
            mlx::mlx_dtype__MLX_FLOAT32,
        );
        ctx.keep(arr)
    }

    fn i8_array(ctx: &mut TranslationContext, data: &[i8], shape: &[i32]) -> mlx::mlx_array {
        let arr = Array::from_data(
            data.as_ptr() as *const c_void,
            shape,
            mlx::mlx_dtype__MLX_INT8,
        );
        ctx.keep(arr)
    }

    fn i32_array(ctx: &mut TranslationContext, data: &[i32], shape: &[i32]) -> mlx::mlx_array {
        let arr = Array::from_data(
            data.as_ptr() as *const c_void,
            shape,
            mlx::mlx_dtype__MLX_INT32,
        );
        ctx.keep(arr)
    }

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
        }

        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }

        fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u32() as f32) / (u32::MAX as f32);
            lo + u * (hi - lo)
        }

        fn next_i8(&mut self) -> i8 {
            ((self.next_u32() % 121) as i32 - 60) as i8
        }
    }

    struct Int8Case {
        nq: i32,
        past: i32,
        num_blocks: i32,
        scale: f32,
        query_f32: Vec<f32>,
        keys: Vec<i8>,
        values: Vec<i8>,
        table: Vec<i32>,
        new_key: Vec<i8>,
        new_value: Vec<i8>,
        key_scales: Vec<f32>,
        value_scales: Vec<f32>,
    }

    impl Int8Case {
        fn new(nq: i32, past: i32, seed: u64) -> Self {
            let total = past + nq;
            let needed_blocks = (total + INT8_BLOCK - 1) / INT8_BLOCK;
            let num_blocks = needed_blocks + 2;
            let mut rng = Lcg::new(seed);

            // Non-identity physical page permutation to catch any linear-vs-paged bugs.
            let mut table: Vec<i32> = (0..num_blocks).collect();
            for i in (1..table.len()).rev() {
                let j = (rng.next_u32() as usize) % (i + 1);
                table.swap(i, j);
            }

            let h = INT8_HEADS as usize;
            let kv = INT8_KV_HEADS as usize;
            let d = INT8_HEAD as usize;
            let blk = INT8_BLOCK as usize;
            let nqu = nq as usize;

            let query_f32: Vec<f32> = (0..h * nqu * d).map(|_| rng.next_f32(-0.6, 0.6)).collect();
            let cache_len = (num_blocks as usize) * blk * kv * d;
            // Initialize untouched cache slots to a non-zero sentinel (-99) so scatter tests
            // prove untouched slots remain untouched and written slots match new_key/new_value.
            let mut keys = vec![-99i8; cache_len];
            let mut values = vec![-99i8; cache_len];
            for tok in 0..past as usize {
                let page = table[tok / blk] as usize;
                let off = tok % blk;
                let base = (page * blk + off) * kv * d;
                for i in 0..kv * d {
                    keys[base + i] = rng.next_i8();
                    values[base + i] = rng.next_i8();
                }
            }
            let new_key: Vec<i8> = (0..nqu * kv * d).map(|_| rng.next_i8()).collect();
            let new_value: Vec<i8> = (0..nqu * kv * d).map(|_| rng.next_i8()).collect();
            let key_scales: Vec<f32> = (0..kv * d).map(|_| rng.next_f32(0.008, 0.03)).collect();
            let value_scales: Vec<f32> = (0..kv * d).map(|_| rng.next_f32(0.008, 0.03)).collect();

            Self {
                nq,
                past,
                num_blocks,
                scale: 1.0 / (INT8_HEAD as f32).sqrt(),
                query_f32,
                keys,
                values,
                table,
                new_key,
                new_value,
                key_scales,
                value_scales,
            }
        }

        fn build_arrays(&self, ctx: &mut TranslationContext) -> [mlx::mlx_array; 9] {
            let q32 = f32_array(ctx, &self.query_f32, &[1, INT8_HEADS, self.nq, INT8_HEAD]);
            let q16 = ctx
                .astype(q32, mlx::mlx_dtype__MLX_FLOAT16)
                .expect("cast query to fp16");
            let keys = i8_array(
                ctx,
                &self.keys,
                &[self.num_blocks, INT8_BLOCK, INT8_KV_HEADS, INT8_HEAD],
            );
            let values = i8_array(
                ctx,
                &self.values,
                &[self.num_blocks, INT8_BLOCK, INT8_KV_HEADS, INT8_HEAD],
            );
            let table = i32_array(ctx, &self.table, &[1, self.num_blocks]);
            let new_key = i8_array(ctx, &self.new_key, &[self.nq, 1, INT8_KV_HEADS, INT8_HEAD]);
            let new_value = i8_array(
                ctx,
                &self.new_value,
                &[self.nq, 1, INT8_KV_HEADS, INT8_HEAD],
            );
            let position = i32_array(ctx, &[self.past, 0], &[2]);
            let ks = f32_array(ctx, &self.key_scales, &[1, 1, INT8_KV_HEADS, INT8_HEAD]);
            let vs = f32_array(ctx, &self.value_scales, &[1, 1, INT8_KV_HEADS, INT8_HEAD]);
            [
                q16, keys, values, table, new_key, new_value, position, ks, vs,
            ]
        }

        /// Exact FP32 reference oracle returning `[nq, H * D]` row-major output.
        fn reference_fp32(&self) -> Vec<f32> {
            let h = INT8_HEADS as usize;
            let kv = INT8_KV_HEADS as usize;
            let gqa = h / kv;
            let d = INT8_HEAD as usize;
            let blk = INT8_BLOCK as usize;
            let nqu = self.nq as usize;
            let past = self.past as usize;
            let total = past + nqu;

            // Pre-dequantize K and V for [kv, total, d].
            let mut k_deq = vec![0.0f32; kv * total * d];
            let mut v_deq = vec![0.0f32; kv * total * d];
            for tok in 0..total {
                for kh in 0..kv {
                    let dst = (kh * total + tok) * d;
                    let ks_off = kh * d;
                    if tok < past {
                        let page = self.table[tok / blk] as usize;
                        let src = ((page * blk + tok % blk) * kv + kh) * d;
                        for j in 0..d {
                            k_deq[dst + j] =
                                (self.keys[src + j] as f32) * self.key_scales[ks_off + j];
                            v_deq[dst + j] =
                                (self.values[src + j] as f32) * self.value_scales[ks_off + j];
                        }
                    } else {
                        let src = ((tok - past) * kv + kh) * d;
                        for j in 0..d {
                            k_deq[dst + j] =
                                (self.new_key[src + j] as f32) * self.key_scales[ks_off + j];
                            v_deq[dst + j] =
                                (self.new_value[src + j] as f32) * self.value_scales[ks_off + j];
                        }
                    }
                }
            }

            let mut out = vec![0.0f32; nqu * h * d];
            let mut scores = vec![0.0f32; total];
            for hi in 0..h {
                let kh = hi / gqa;
                for r in 0..nqu {
                    let causal_len = past + r + 1;
                    let q_off = (hi * nqu + r) * d;
                    let mut max_s = f32::NEG_INFINITY;
                    for (t, slot) in scores.iter_mut().enumerate().take(causal_len) {
                        let k_off = (kh * total + t) * d;
                        let mut dot = 0.0f32;
                        for j in 0..d {
                            dot += self.query_f32[q_off + j] * k_deq[k_off + j];
                        }
                        let s = dot * self.scale;
                        *slot = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f32;
                    for s in &mut scores[..causal_len] {
                        let w = (*s - max_s).exp();
                        *s = w;
                        denom += w;
                    }
                    let out_off = (r * h + hi) * d;
                    for (t, &score) in scores.iter().enumerate().take(causal_len) {
                        let w = score / denom;
                        let v_off = (kh * total + t) * d;
                        for j in 0..d {
                            out[out_off + j] += w * v_deq[v_off + j];
                        }
                    }
                }
            }
            out
        }

        /// Round an FP32 value to IEEE-754 binary16 (round-to-nearest-even) and return as FP32,
        /// matching the `MLX_FLOAT16` query cast in `build_arrays`.
        fn round_f32_to_f16(x: f32) -> f32 {
            let bits = x.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32;
            let frac = bits & 0x007F_FFFF;
            let f16_bits = if exp == 0xFF {
                if frac == 0 {
                    sign | 0x7C00
                } else {
                    sign | 0x7E00 | ((frac >> 13) as u16)
                }
            } else {
                let e16 = exp - 127 + 15;
                if e16 >= 31 {
                    sign | 0x7C00
                } else if e16 <= 0 {
                    if e16 < -10 {
                        sign
                    } else {
                        let sig = 0x0080_0000u32 | frac;
                        let shift = (14 - e16) as u32;
                        let mant = sig >> shift;
                        let rem = sig & ((1u32 << shift) - 1);
                        let half = 1u32 << (shift - 1);
                        let round_up = rem > half || (rem == half && (mant & 1) != 0);
                        sign | (mant + u32::from(round_up)) as u16
                    }
                } else {
                    let rem = frac & 0x1FFF;
                    let mut mant = frac >> 13;
                    let mut e_out = e16 as u32;
                    if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
                        mant += 1;
                        if mant == 0x0400 {
                            mant = 0;
                            e_out += 1;
                            if e_out >= 31 {
                                return f16_bits_to_f32(sign | 0x7C00);
                            }
                        }
                    }
                    sign | ((e_out as u16) << 10) | (mant as u16)
                }
            };
            f16_bits_to_f32(f16_bits)
        }

        /// Exact FP64 reference oracle returning `[nq, H * D]` row-major output,
        /// avoiding FP32 exp/scale underflow or overflow on extreme-range regression tests.
        /// Queries are rounded through IEEE-754 FP16 to match `build_arrays`.
        fn reference_fp64(&self) -> Vec<f32> {
            self.reference_fp64_with_query_rounding(true)
        }

        /// Exact FP64 reference oracle using unrounded FP32 queries (for tests that replace
        /// `arrays[0]` with an `MLX_FLOAT32` query tensor).
        fn reference_fp64_f32_query(&self) -> Vec<f32> {
            self.reference_fp64_with_query_rounding(false)
        }

        fn reference_fp64_with_query_rounding(&self, round_query_to_f16: bool) -> Vec<f32> {
            let h = INT8_HEADS as usize;
            let kv = INT8_KV_HEADS as usize;
            let gqa = h / kv;
            let d = INT8_HEAD as usize;
            let blk = INT8_BLOCK as usize;
            let nqu = self.nq as usize;
            let past = self.past as usize;
            let total = past + nqu;

            let mut k_deq = vec![0.0f64; kv * total * d];
            let mut v_raw = vec![0.0f64; kv * total * d];
            for tok in 0..total {
                for kh in 0..kv {
                    let dst = (kh * total + tok) * d;
                    let ks_off = kh * d;
                    if tok < past {
                        let page = self.table[tok / blk] as usize;
                        let src = ((page * blk + tok % blk) * kv + kh) * d;
                        for j in 0..d {
                            k_deq[dst + j] =
                                (self.keys[src + j] as f64) * (self.key_scales[ks_off + j] as f64);
                            v_raw[dst + j] = self.values[src + j] as f64;
                        }
                    } else {
                        let src = ((tok - past) * kv + kh) * d;
                        for j in 0..d {
                            k_deq[dst + j] = (self.new_key[src + j] as f64)
                                * (self.key_scales[ks_off + j] as f64);
                            v_raw[dst + j] = self.new_value[src + j] as f64;
                        }
                    }
                }
            }

            let mut out = vec![0.0f32; nqu * h * d];
            let mut scores = vec![0.0f64; total];
            let mut acc = vec![0.0f64; d];
            for hi in 0..h {
                let kh = hi / gqa;
                let vs_off = kh * d;
                for r in 0..nqu {
                    let causal_len = past + r + 1;
                    let q_off = (hi * nqu + r) * d;
                    let mut max_s = f64::NEG_INFINITY;
                    for (t, slot) in scores.iter_mut().enumerate().take(causal_len) {
                        let k_off = (kh * total + t) * d;
                        let mut dot = 0.0f64;
                        for j in 0..d {
                            let q_val = if round_query_to_f16 {
                                Self::round_f32_to_f16(self.query_f32[q_off + j]) as f64
                            } else {
                                self.query_f32[q_off + j] as f64
                            };
                            dot += q_val * k_deq[k_off + j];
                        }
                        let s = dot * (self.scale as f64);
                        *slot = s;
                        if s.is_nan() {
                            max_s = f64::NAN;
                        } else if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f64;
                    for s in &mut scores[..causal_len] {
                        let w = (*s - max_s).exp();
                        *s = w;
                        denom += w;
                    }
                    acc.fill(0.0);
                    for (t, &score) in scores.iter().enumerate().take(causal_len) {
                        let w = score / denom;
                        let v_off = (kh * total + t) * d;
                        for j in 0..d {
                            let vs = self.value_scales[vs_off + j] as f64;
                            if vs.is_finite() {
                                acc[j] += w * v_raw[v_off + j];
                            } else {
                                acc[j] += w * (v_raw[v_off + j] * vs);
                            }
                        }
                    }
                    let out_off = (r * h + hi) * d;
                    for j in 0..d {
                        let vs = self.value_scales[vs_off + j] as f64;
                        out[out_off + j] = if vs.is_finite() {
                            (acc[j] * vs) as f32
                        } else {
                            acc[j] as f32
                        };
                    }
                }
            }
            out
        }
    }

    fn eval_output_row_major_f32(
        ctx: &mut TranslationContext,
        out: mlx::mlx_array,
        nq: i32,
    ) -> Vec<f32> {
        let shape = ctx.shape_of(out);
        let flat = if shape.len() == 2 {
            out
        } else {
            let t = ctx.transpose(out, &[0, 2, 1, 3]).expect("transpose out");
            ctx.reshape(t, &[nq, INT8_HEADS * INT8_HEAD])
                .expect("reshape out")
        };
        let f32_out = ctx
            .astype(flat, mlx::mlx_dtype__MLX_FLOAT32)
            .expect("cast out to f32");
        let f32_out = ctx.contiguous(f32_out).expect("contiguous out");
        let mut vec = VectorArray::new();
        vec.append(f32_out);
        mlx_wrap::eval(&vec).expect("eval attention output");
        let n = (nq * INT8_HEADS * INT8_HEAD) as usize;
        let ptr = unsafe { mlx::mlx_array_data_float32(f32_out) };
        assert!(!ptr.is_null());
        unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec()
    }

    fn assert_matches_oracle(actual: &[f32], expected: &[f32], max_abs_tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let mut max_abs = 0.0f32;
        let mut worst = (0usize, 0.0f32, 0.0f32);
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(a.is_finite(), "{label}[{idx}]: non-finite value {a}");
            let diff = (a - e).abs();
            if diff > max_abs {
                max_abs = diff;
                worst = (idx, a, e);
            }
        }
        assert!(
            max_abs <= max_abs_tol,
            "{label}: max_abs {max_abs:.6} at idx {} (actual={:.6}, expected={:.6}) exceeds tolerance {max_abs_tol:.6}",
            worst.0,
            worst.1,
            worst.2
        );
    }

    fn verify_inplace_scatter(
        case: &Int8Case,
        keys_arr: mlx::mlx_array,
        values_arr: mlx::mlx_array,
    ) {
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;
        let total_elems = (case.num_blocks as usize) * blk * kv * d;
        let k_slice =
            unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_int8(keys_arr), total_elems) };
        let v_slice = unsafe {
            std::slice::from_raw_parts(mlx::mlx_array_data_int8(values_arr), total_elems)
        };
        let mut expected_k = case.keys.clone();
        let mut expected_v = case.values.clone();
        for r in 0..case.nq as usize {
            let tok = case.past as usize + r;
            let page = case.table[tok / blk] as usize;
            let dst = (page * blk + tok % blk) * kv * d;
            let src = r * kv * d;
            expected_k[dst..dst + kv * d].copy_from_slice(&case.new_key[src..src + kv * d]);
            expected_v[dst..dst + kv * d].copy_from_slice(&case.new_value[src..src + kv * d]);
        }
        assert_eq!(
            k_slice,
            expected_k.as_slice(),
            "in-place K scatter mismatch"
        );
        assert_eq!(
            v_slice,
            expected_v.as_slice(),
            "in-place V scatter mismatch"
        );
    }

    #[test]
    fn fp32_dense_partition_boundaries() {
        for (architecture, length, queries, expected) in [
            (b'd', 1023, 8, 0),
            (b'd', 1024, 1, 128),
            (b'd', 8192, 1, 128),
            (b'd', 8193, 1, 256),
            (b'd', 16384, 5, 128),
            (b'd', 16384, 8, 512),
            (b'd', 65536, 8, 1024),
            (b's', 1024, 8, 64),
            (b's', 1025, 5, 128),
            (b's', 8193, 5, 256),
            (b's', 32769, 5, 512),
            (b's', 65537, 5, 1024),
            (b's', 65537, 4, 64),
            (b'g', 16384, 8, 0),
        ] {
            assert_eq!(partitions(architecture, length, queries), expected);
        }
    }

    #[test]
    fn int8_gather_prefill_matches_fp32_oracle() {
        let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None)]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        // Crosses the 256-token page boundary while staying below the 2048 NAX threshold.
        let case = Int8Case::new(16, 250, 101);
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect("int8 gather prefill");
        assert!(
            !scattered,
            "Metal 3.x gather path must not claim GPU scatter"
        );
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp32();
        assert_matches_oracle(&actual, &expected, 2e-2, "int8_gather_prefill");
    }

    #[test]
    fn int8_decode_metal3_matches_fp32_oracle() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        for (nq, past, seed) in [(1, 260, 201), (7, 252, 202)] {
            let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0"))]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let case = Int8Case::new(nq, past, seed);
            let arrays = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect("metal3 int8 decode");
            assert!(!scattered, "Metal 3.x decode must not claim GPU scatter");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp32();
            assert_matches_oracle(&actual, &expected, 2e-2, &format!("metal3_decode_nq{nq}"));
        }
    }

    #[test]
    fn int8_decode_nax_matches_fp32_oracle_and_scatters_inplace() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        for (nq, past, scatter_inplace, seed) in [
            (1, 0, false, 301),
            (5, 253, false, 302),
            (8, 252, true, 303),
        ] {
            let case = Int8Case::new(nq, past, seed);
            let arrays = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                scatter_inplace,
            )
            .expect("nax int8 decode");
            assert_eq!(scattered, scatter_inplace);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp32();
            assert_matches_oracle(
                &actual,
                &expected,
                2e-2,
                &format!("nax_decode_nq{nq}_past{past}_scatter{scatter_inplace}"),
            );
            if scatter_inplace {
                verify_inplace_scatter(&case, arrays[1], arrays[2]);
            }
        }
    }

    #[test]
    fn int8_prefill_nax_matches_fp32_oracle_and_scatters_inplace() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        for (mode_env, nq, past, scatter_inplace, seed) in [
            (None, 12, 2044, true, 401),
            (Some("half"), 40, 2020, false, 402),
        ] {
            let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", mode_env)]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let case = Int8Case::new(nq, past, seed);
            let arrays = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                scatter_inplace,
            )
            .expect("nax int8 prefill");
            assert_eq!(scattered, scatter_inplace);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp32();
            assert_matches_oracle(
                &actual,
                &expected,
                2.5e-2,
                &format!(
                    "nax_prefill_{}_nq{nq}_scatter{scatter_inplace}",
                    mode_env.unwrap_or("default")
                ),
            );
            if scatter_inplace {
                verify_inplace_scatter(&case, arrays[1], arrays[2]);
            }
        }
    }

    #[test]
    fn int8_gather_prefill_large_scales_use_fp32_fallback() {
        let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("0"))]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        for (nq, past, seed) in [(16, 250, 501), (12, 2044, 502)] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, seed);
            // 127 * 600 = 76200 > 65504 (FP16 max), which would overflow to +/-inf without FP32 fallback.
            case.key_scales.fill(600.0);
            case.value_scales.fill(0.01);
            // Keep queries small so dot products stay well-conditioned for softmax while K*scale overflows FP16.
            for q in &mut case.query_f32 {
                *q *= 1e-4;
            }
            let arrays = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("fp32 gather fallback");
            assert!(!scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp32();
            assert_matches_oracle(
                &actual,
                &expected,
                2e-2,
                &format!("int8_gather_fp32_fallback_nq{nq}_past{past}"),
            );
        }
    }

    #[test]
    fn int8_nax_extreme_key_scales_preserve_precision() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        for (ks_val, q_mul, label) in [
            (5000.0f32, 1e-4f32, "huge_scale"),
            (1e-6f32, 1e3f32, "tiny_scale"),
        ] {
            for (nq, past, seed) in [(4, 260, 601), (12, 2044, 602)] {
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                let mut case = Int8Case::new(nq, past, seed);
                // Without per-row FP32 prescale normalization, q*ks*scale would overflow FP16
                // (`huge_scale`) or underflow to FP16 zero (`tiny_scale`).
                case.key_scales.fill(ks_val);
                for q in &mut case.query_f32 {
                    *q *= q_mul;
                }
                let arrays = case.build_arrays(&mut ctx);
                let (out, _) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    false,
                )
                .expect("nax extreme key scales");
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                let expected = case.reference_fp32();
                assert_matches_oracle(
                    &actual,
                    &expected,
                    3e-2,
                    &format!("nax_extreme_{label}_nq{nq}_past{past}"),
                );
            }
        }
    }

    #[test]
    fn int8_nax_attention_sink_avoids_fp16_prob_underflow() {
        // Pin `DEC_PARTS=1` so the decode kernel scans all subsequent tiles inside the same
        // partition that saw the token-0 attention sink, exercising tile-local `ldexp` rescaling.
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("1")),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        // Token 0 (in tile 0, pos 0..127) is an attention sink with score 17.1875 (~24.8 log2 units
        // above tail tokens: exp(-17.1875) = 3.43e-8 < FP16 min subnormal 5.96e-8). Subsequent
        // tiles (pos 128..past) carry V = 127 * 400 = 50800 -> expected tail output ~3.35.
        // Without tile-local `ldexp`, every subsequent tile flushes FP16 probs to 0.0 (error ~3.35).
        for (nq, past) in [(1, 2048), (12, 2048)] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let kv = INT8_KV_HEADS as usize;
            let d = INT8_HEAD as usize;
            let blk = INT8_BLOCK as usize;
            let mut case = Int8Case::new(nq, past, 701);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1.0);
            case.value_scales.fill(400.0);
            // Exact FP16 value: 2.75 * 100 / sqrt(256) = 17.1875 (~24.8 log2 units).
            let q0 = 2.75f32;
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d] = q0;
                }
            }
            // Token 0 (tile 0): K[..., 0] = 100, V = 0 (attention sink).
            let page0 = case.table[0] as usize;
            for kh in 0..kv {
                case.keys[((page0 * blk) * kv + kh) * d] = 100;
            }
            // Tokens in subsequent BK=128 tiles (128..past): K = 0, V[..., 1] = 127.
            for tok in 128..past as usize {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    case.values[((page * blk + off) * kv + kh) * d + 1] = 127;
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_value[(r * kv + kh) * d + 1] = 127;
                }
            }
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("nax attention sink");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp32();
            assert!(
                expected[1] > 3.0,
                "test setup expected strong tail signal (>3.0), got {}",
                expected[1]
            );
            assert_matches_oracle(
                &actual,
                &expected,
                5e-2,
                &format!("nax_attention_sink_nq{nq}_past{past}"),
            );
        }
    }

    #[test]
    fn int8_nax_mixed_extreme_key_scales_fall_back_to_fp32() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        for (nq, past, seed) in [(4, 260, 801), (16, 2040, 802)] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, seed);
            // Channels 0..1 have 1e6x larger scale than channels 2..255 with canceling K values
            // (+1 / -1), which would crush channels 2..255 to FP16 zero in NAX prescaling.
            for kh in 0..kv {
                case.key_scales[kh * d] = 1e6;
                case.key_scales[kh * d + 1] = 1e6;
                for c in 2..d {
                    case.key_scales[kh * d + c] = 1.0;
                }
            }
            case.query_f32.fill(1.0);
            for tok in 0..past as usize {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    case.keys[base] = 1;
                    case.keys[base + 1] = -1;
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let base = (r * kv + kh) * d;
                    case.new_key[base] = 1;
                    case.new_key[base + 1] = -1;
                }
            }
            let arrays = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect("mixed extreme key scales fallback");
            assert!(
                !scattered,
                "mixed extreme key scales must fall back off NAX inplace scatter"
            );
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp32();
            assert_matches_oracle(
                &actual,
                &expected,
                2e-2,
                &format!("mixed_extreme_key_scales_nq{nq}_past{past}"),
            );
        }
    }

    #[test]
    fn int8_nax_intratile_attention_sink_preserves_fp32_pv() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("1")),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        // Token 0 is an attention sink inside tile 0 (pos 0..127), and tail tokens 1..127 share
        // the SAME BK=128 tile (~24.8 log2 units lower, below FP16 min subnormal). Tile-local
        // FP32 PV promotion keeps their weighted value contribution intact.
        for (nq, past, scatter) in [(4, 256, true), (16, 2040, false)] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let kv = INT8_KV_HEADS as usize;
            let d = INT8_HEAD as usize;
            let blk = INT8_BLOCK as usize;
            let mut case = Int8Case::new(nq, past, 901);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1.0);
            case.value_scales.fill(400.0);
            let q0 = 2.75f32;
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d] = q0;
                }
            }
            let page0 = case.table[0] as usize;
            for kh in 0..kv {
                case.keys[((page0 * blk) * kv + kh) * d] = 100;
            }
            for tok in 1..128usize {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    case.values[((page * blk + off) * kv + kh) * d + 1] = 127;
                }
            }
            let arrays = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                scatter,
            )
            .expect("nax intratile attention sink");
            assert_eq!(scattered, scatter);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp32();
            assert!(
                expected[1] > 0.2,
                "test setup expected visible intratile tail signal (>0.2), got {}",
                expected[1]
            );
            assert_matches_oracle(
                &actual,
                &expected,
                2e-2,
                &format!("nax_intratile_sink_nq{nq}_past{past}"),
            );
        }
    }

    #[test]
    fn int8_gather_tiny_scales_fall_back_to_fp32() {
        let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather"))]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        let mut case = Int8Case::new(16, 250, 951);
        // 28 * 1e-9 = 2.8e-8 < 0.5 * FP16 min subnormal (2.98e-8): FP16 gather flushes every K
        // entry to exact 0.0 (producing output 0.0), whereas FP32 gather preserves exact scores
        // (~+/-0.0269) and separates the positive/negative V halves (~+0.268).
        case.key_scales.fill(1e-9);
        case.value_scales.fill(0.1);
        case.query_f32.fill(60000.0);
        for tok in 0..case.past as usize {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            let sign: i8 = if tok < 125 { 1 } else { -1 };
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                case.keys[base..base + d].fill(28 * sign);
                case.values[base..base + d].fill(100 * sign);
            }
        }
        case.new_key.fill(0);
        case.new_value.fill(0);
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("tiny scale fp32 gather fallback");
        assert!(!scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp32();
        assert!(
            expected[0] > 0.2,
            "test setup expected clear separation (>0.2), got {}",
            expected[0]
        );
        assert_matches_oracle(&actual, &expected, 2e-2, "int8_gather_tiny_scales_fp32");
    }

    #[test]
    fn int8_nax_extreme_query_dynamic_range_uses_fp32_qk() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        // Uniform key_scales=256.0 passes host-side scale checks, while Q[0]=65504 vs
        // Q[1..65]=2^-16 has 2^32 query dynamic range so FP16 prescaling flushes Q[1..65]
        // to 0.0. The prescale sentinel must route QK to FP32 and preserve the ~0.96 signal.
        for (nq, past, scatter) in [(4, 260, true), (16, 2040, false)] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let kv = INT8_KV_HEADS as usize;
            let d = INT8_HEAD as usize;
            let blk = INT8_BLOCK as usize;
            let mut case = Int8Case::new(nq, past, 961);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(256.0);
            case.value_scales.fill(0.01);
            let q_small = 1.0f32 / 65536.0;
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let base = (hi * nq as usize + r) * d;
                    case.query_f32[base] = 65504.0;
                    for j in 1..65 {
                        case.query_f32[base + j] = q_small;
                    }
                }
            }
            for tok in 0..past as usize {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                let sign: i8 = if tok % 2 == 0 { 1 } else { -1 };
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    for j in 1..65 {
                        case.keys[base + j] = 127 * sign;
                    }
                    case.values[base + 1] = 100 * sign;
                }
            }
            let arrays = case.build_arrays(&mut ctx);
            assert_eq!(
                super::int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                super::Int8NaxScaleMode::Fast,
                "uniform key_scales=256.0 must enter NAX and rely on the GPU prescale sentinel"
            );
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                scatter,
            )
            .expect("extreme query dynamic range nax");
            assert_eq!(scattered, scatter);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp64();
            assert!(
                expected[1] > 0.8,
                "test setup expected strong signal (>0.8), got {}",
                expected[1]
            );
            assert_matches_oracle(
                &actual,
                &expected,
                2e-2,
                &format!("extreme_q_range_nq{nq}_past{past}"),
            );
        }
    }

    #[test]
    fn int8_deep_attention_sink_with_large_value_scales_matches_fp64_oracle() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let has_nax = {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            require_nax_or_skip(&ctx)
        };
        // Score gap ~130.18 log2 units (2^-130.18 ~ 6.48e-40 < FP32 min normal 1.18e-38) with
        // value_scales = 2.5e38 so tail tokens produce an O(1) output (~2.06) that vanishes
        // under naive exp2/FP32 scaling or overflows if value_scales is multiplied early.
        let build_case =
            |nq: i32, past: i32, sink_tok: usize, tail_start: usize, tail_end: usize| {
                let kv = INT8_KV_HEADS as usize;
                let d = INT8_HEAD as usize;
                let blk = INT8_BLOCK as usize;
                let mut case = Int8Case::new(nq, past, 971);
                case.query_f32.fill(0.0);
                case.keys.fill(0);
                case.values.fill(0);
                case.new_key.fill(0);
                case.new_value.fill(0);
                case.key_scales.fill(1.0);
                case.value_scales.fill(2.5e38);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        case.query_f32[(hi * nq as usize + r) * d] = 14.4375;
                    }
                }
                let sp = case.table[sink_tok / blk] as usize;
                let so = sink_tok % blk;
                for kh in 0..kv {
                    case.keys[((sp * blk + so) * kv + kh) * d] = 100;
                }
                for tok in tail_start..tail_end {
                    let page = case.table[tok / blk] as usize;
                    let off = tok % blk;
                    for kh in 0..kv {
                        case.values[((page * blk + off) * kv + kh) * d + 1] = 1;
                    }
                }
                case
            };

        // 1. Portable Metal 3.x decode (multi-partition).
        {
            let label = "portable_interleaved";
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let case = build_case(4, 260, 0, 1, 101);
            let arrays = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(label);
            assert!(!scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp64();
            assert!(
                expected[1] > 1.0,
                "{label} expected >1.0, got {}",
                expected[1]
            );
            assert_matches_oracle(&actual, &expected, 3e-2, label);
        }

        if !has_nax {
            return;
        }
        // 2. NAX decode (intratile, intertile sink-first, intertile sink-second, multi-partition)
        //    and NAX prefill (intratile, intertile sink-first, intertile sink-second).
        for (label, nq, past, sink, t0, t1, parts, scatter) in [
            ("nax_dec_intratile", 4, 260, 0, 1, 101, "1", true),
            ("nax_dec_sink_first", 4, 260, 0, 130, 230, "1", true),
            ("nax_dec_sink_second", 4, 260, 130, 0, 100, "1", true),
            ("nax_dec_multipart", 4, 520, 0, 260, 360, "4", false),
            ("nax_pref_intratile", 16, 2040, 0, 1, 101, "1", false),
            ("nax_pref_sink_first", 16, 2040, 0, 130, 230, "1", false),
            ("nax_pref_sink_second", 16, 2040, 130, 0, 100, "1", false),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some(parts)),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let case = build_case(nq, past, sink, t0, t1);
            let arrays = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                scatter,
            )
            .expect(label);
            assert_eq!(scattered, scatter, "{label} expected NAX path");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp64();
            assert!(
                expected[1] > 1.0,
                "{label} expected >1.0, got {}",
                expected[1]
            );
            assert_matches_oracle(&actual, &expected, 3e-2, label);
        }
    }

    #[test]
    fn int8_decode_portable_and_nax_canceling_large_value_scales_avoid_nan() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let has_nax = {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            require_nax_or_skip(&ctx)
        };
        // Partition-level values sum to +/-large, then cancel to 0 across partitions.
        // Multiplying by value_scales = 2.5e38 before reduction produces +inf + (-inf) = NaN.
        let build_case = |nq: i32, past: i32| {
            let kv = INT8_KV_HEADS as usize;
            let d = INT8_HEAD as usize;
            let blk = INT8_BLOCK as usize;
            let mut case = Int8Case::new(nq, past, 981);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1.0);
            case.value_scales.fill(2.5e38);
            // Half pages +127, half pages -127 so each 256-token contiguous partition has huge
            // same-sign magnitude while the total cancels cleanly to 0.
            let half = past as usize / 2;
            for tok in 0..past as usize {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                let sign: i8 = if tok < half { 1 } else { -1 };
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    case.values[base..base + d].fill(127 * sign);
                }
            }
            case
        };

        for (label, nq, past, dec_nax, pref_nax, parts) in [
            ("portable_interleaved_cancel", 4, 256, Some("0"), None, None),
            ("nax_decode_cancel", 4, 512, None, None, Some("4")),
            ("nax_prefill_cancel", 16, 2048, None, None, None),
            (
                "gather_prefill_cancel",
                16,
                256,
                Some("0"),
                Some("gather"),
                None,
            ),
        ] {
            if dec_nax.is_none() && !has_nax {
                continue;
            }
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", parts),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let case = build_case(nq, past);
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(label);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            for (idx, &v) in actual.iter().enumerate() {
                assert!(
                    v.is_finite() && v.abs() < 1e-3,
                    "{label}[{idx}] expected finite ~0.0, got {v}"
                );
            }
        }
    }

    #[test]
    fn int8_nax_misaligned_sliced_inputs_match_oracle() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        for (label, nq, past, scatter, seed) in [
            ("nax_dec_misaligned", 4, 260, true, 991),
            ("nax_pref_misaligned", 16, 2040, false, 992),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let case = Int8Case::new(nq, past, seed);

            // Build lazy misaligned sliced views for query (2B offset), new_key (3B), new_value (5B),
            // table (4B), and position (4B), plus evaluated misaligned slices for key/value scales (4B).
            let mut q_pad = vec![0.0f32; 1 + case.query_f32.len()];
            q_pad[1..].copy_from_slice(&case.query_f32);
            let q_pad_f32 = f32_array(&mut ctx, &q_pad, &[q_pad.len() as i32]);
            let q_pad_f16 = ctx
                .astype(q_pad_f32, mlx::mlx_dtype__MLX_FLOAT16)
                .expect("cast padded q");
            let q_slice = ctx
                .slice(q_pad_f16, &[1], &[q_pad.len() as i32])
                .expect("slice q");
            let q16 = ctx
                .reshape(q_slice, &[1, INT8_HEADS, case.nq, INT8_HEAD])
                .expect("reshape q");

            let keys = i8_array(
                &mut ctx,
                &case.keys,
                &[case.num_blocks, INT8_BLOCK, INT8_KV_HEADS, INT8_HEAD],
            );
            let values = i8_array(
                &mut ctx,
                &case.values,
                &[case.num_blocks, INT8_BLOCK, INT8_KV_HEADS, INT8_HEAD],
            );

            let mut tab_pad = vec![777i32; 1 + case.table.len()];
            tab_pad[1..].copy_from_slice(&case.table);
            let tab_raw = i32_array(&mut ctx, &tab_pad, &[tab_pad.len() as i32]);
            let tab_slice = ctx
                .slice(tab_raw, &[1], &[tab_pad.len() as i32])
                .expect("slice table");
            let table = ctx
                .reshape(tab_slice, &[1, case.num_blocks])
                .expect("reshape table");

            let mut nk_pad = vec![42i8; 3 + case.new_key.len()];
            nk_pad[3..].copy_from_slice(&case.new_key);
            let nk_raw = i8_array(&mut ctx, &nk_pad, &[nk_pad.len() as i32]);
            let nk_slice = ctx
                .slice(nk_raw, &[3], &[nk_pad.len() as i32])
                .expect("slice new_key");
            let new_key = ctx
                .reshape(nk_slice, &[case.nq, 1, INT8_KV_HEADS, INT8_HEAD])
                .expect("reshape new_key");

            let mut nv_pad = vec![-17i8; 5 + case.new_value.len()];
            nv_pad[5..].copy_from_slice(&case.new_value);
            let nv_raw = i8_array(&mut ctx, &nv_pad, &[nv_pad.len() as i32]);
            let nv_slice = ctx
                .slice(nv_raw, &[5], &[nv_pad.len() as i32])
                .expect("slice new_value");
            let new_value = ctx
                .reshape(nv_slice, &[case.nq, 1, INT8_KV_HEADS, INT8_HEAD])
                .expect("reshape new_value");

            let pos_raw = i32_array(&mut ctx, &[999, case.past, 0], &[3]);
            let position = ctx.slice(pos_raw, &[1], &[3]).expect("slice position");

            let mut ks_pad = vec![0.0f32; 1 + case.key_scales.len()];
            ks_pad[1..].copy_from_slice(&case.key_scales);
            let ks_raw = f32_array(&mut ctx, &ks_pad, &[ks_pad.len() as i32]);
            let ks_slice = ctx
                .slice(ks_raw, &[1], &[ks_pad.len() as i32])
                .expect("slice key_scales");
            let ks = ctx
                .reshape(ks_slice, &[1, 1, INT8_KV_HEADS, INT8_HEAD])
                .expect("reshape key_scales");

            let mut vs_pad = vec![0.0f32; 1 + case.value_scales.len()];
            vs_pad[1..].copy_from_slice(&case.value_scales);
            let vs_raw = f32_array(&mut ctx, &vs_pad, &[vs_pad.len() as i32]);
            let vs_slice = ctx
                .slice(vs_raw, &[1], &[vs_pad.len() as i32])
                .expect("slice value_scales");
            let vs = ctx
                .reshape(vs_slice, &[1, 1, INT8_KV_HEADS, INT8_HEAD])
                .expect("reshape value_scales");

            // Materialize only the misaligned scale views so `int8_scales_nax_mode` sees them
            // while keeping query, table, new_key, new_value, and position lazy & misaligned.
            let mut scale_eval = VectorArray::new();
            scale_eval.append(ks);
            scale_eval.append(vs);
            mlx_wrap::eval(&scale_eval).expect("eval misaligned scale views");

            let arrays = [
                q16, keys, values, table, new_key, new_value, position, ks, vs,
            ];
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                scatter,
            )
            .expect(label);
            assert_eq!(scattered, scatter, "{label} expected NAX path");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp32();
            assert_matches_oracle(&actual, &expected, 2.5e-2, label);
            if scatter {
                verify_inplace_scatter(&case, keys, values);
            }
        }
    }

    #[test]
    fn int8_nax_large_value_scales_preserve_qk_and_pv_precision() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;

        for (nq, past, scatter) in [(4, 260, true), (16, 2040, false)] {
            // Subtest A: QK FP16 prescale rounding amplified by value_scales = 400.0 even when
            // raw tot_score_bound (~0.00039) is well below 0.02. Channels 0..50 (+127) and
            // 50..100 (-127) differ by 2^-12 in key_scales so FP16 prescale rounds both to 1.0
            // (collapsing the ~+4.92 output to 0.0) unless the max_vs bound routes QK to FP32.
            {
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                let mut case = Int8Case::new(nq, past, 1001);
                case.query_f32.fill(0.0);
                case.keys.fill(0);
                case.values.fill(0);
                case.new_key.fill(0);
                case.new_value.fill(0);
                case.key_scales.fill(0.001);
                for kh in 0..kv {
                    case.key_scales[kh * d..kh * d + 50].fill(0.001_000_244);
                }
                case.value_scales.fill(400.0);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        let base = (hi * nq as usize + r) * d;
                        case.query_f32[base..base + 100].fill(1.0);
                    }
                }
                for tok in 0..past as usize {
                    let page = case.table[tok / blk] as usize;
                    let off = tok % blk;
                    let sign: i8 = if tok % 2 == 0 { 1 } else { -1 };
                    for kh in 0..kv {
                        let base = ((page * blk + off) * kv + kh) * d;
                        case.keys[base..base + 50].fill(127 * sign);
                        case.keys[base + 50..base + 100].fill(-127 * sign);
                        case.values[base + 1] = 127 * sign;
                    }
                }
                let arrays = case.build_arrays(&mut ctx);
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    scatter,
                )
                .expect("nax large vs qk precision");
                assert_eq!(scattered, scatter);
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                let expected = case.reference_fp64();
                assert!(
                    expected[1] > 4.0,
                    "test setup expected strong QK signal (>4.0), got {}",
                    expected[1]
                );
                assert_matches_oracle(
                    &actual,
                    &expected,
                    0.15,
                    &format!("nax_large_vs_qk_nq{nq}_past{past}"),
                );
            }

            // Subtest B: Exact power-of-two QK score difference 1/4096 where FP16 probability
            // rounding turns exp(-1/4096)=0.999756 into 1.0, collapsing the ~+6.20 signal to 0.0
            // unless high value_scales promotes PV accumulation to FP32.
            {
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                let mut case = Int8Case::new(nq, past, 1002);
                case.query_f32.fill(0.0);
                case.keys.fill(0);
                case.values.fill(0);
                case.new_key.fill(0);
                case.new_value.fill(0);
                case.key_scales.fill(1.0);
                case.value_scales.fill(400.0);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        let base = (hi * nq as usize + r) * d;
                        case.query_f32[base] = 1.0 / 256.0;
                        case.query_f32[base + 2] = 64.0;
                    }
                }
                for tok in 0..past as usize {
                    let page = case.table[tok / blk] as usize;
                    let off = tok % blk;
                    for kh in 0..kv {
                        let base = ((page * blk + off) * kv + kh) * d;
                        if tok == 0 {
                            case.keys[base] = 1;
                            case.values[base + 1] = 127;
                        } else if tok == 1 {
                            case.keys[base] = 0;
                            case.values[base + 1] = -127;
                        } else {
                            case.keys[base + 2] = -10;
                        }
                    }
                }
                for r in 0..nq as usize {
                    for kh in 0..kv {
                        case.new_key[(r * kv + kh) * d + 2] = -10;
                    }
                }
                let arrays = case.build_arrays(&mut ctx);
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    scatter,
                )
                .expect("nax large vs pv precision");
                assert_eq!(scattered, scatter);
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                let expected = case.reference_fp64();
                assert!(
                    expected[1] > 5.0,
                    "test setup expected strong PV signal (>5.0), got {}",
                    expected[1]
                );
                assert_matches_oracle(
                    &actual,
                    &expected,
                    0.2,
                    &format!("nax_large_vs_pv_nq{nq}_past{past}"),
                );
            }
        }
    }

    #[test]
    fn int8_gather_subnormal_fp16_scales_preserve_fp32_precision() {
        let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather"))]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;
        let mut case = Int8Case::new(16, 250, 1011);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.scale = 4.0;
        case.value_scales.fill(0.1);
        // Both 8.3e-7 and 8.1e-7 satisfy 127 * ks > 1e-4 (so an FP16-safe heuristic would run
        // FP16 gather), yet for k = +/-1 both quantize to identical FP16 subnormal 14 * 2^-24,
        // collapsing the ~+5.47 signal to 0.0. Always-FP32 gather preserves full exponent range.
        for kh in 0..kv {
            for j in 0..d {
                case.key_scales[kh * d + j] = if j % 2 == 0 { 8.3e-7 } else { 8.1e-7 };
            }
        }
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case.nq as usize {
                let base = (hi * case.nq as usize + r) * d;
                case.query_f32[base..base + d].fill(60_000.0);
            }
        }
        for tok in 0..case.past as usize {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            let sign: i8 = if tok % 2 == 0 { 1 } else { -1 };
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                for j in 0..d {
                    case.keys[base + j] = if j % 2 == 0 { sign } else { -sign };
                }
                case.values[base + 1] = 100 * sign;
            }
        }
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("gather fp32 subnormal scale precision");
        assert!(!scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp64();
        assert!(
            expected[1] > 4.0,
            "test setup expected strong signal (>4.0), got {}",
            expected[1]
        );
        assert_matches_oracle(&actual, &expected, 0.25, "gather_subnormal_fp16_scales");
    }

    #[test]
    fn int8_overflowing_key_scale_times_scale_avoids_nan() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let has_nax = {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            require_nax_or_skip(&ctx)
        };
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;

        let build_case = |nq: i32, past: i32| {
            let mut case = Int8Case::new(nq, past, 1021);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            // key_scales * scale = 1e40 overflows FP32 to +inf; channel 0 has K=0 so naive
            // prescaling produces (+inf) * 0 = NaN while channel 1 selects token 0 cleanly.
            case.key_scales.fill(1e20);
            case.scale = 1e20;
            case.value_scales.fill(0.01);
            let q_sub = 1.0f32 / 16_777_216.0; // exact FP16 subnormal 2^-24
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let base = (hi * nq as usize + r) * d;
                    case.query_f32[base] = 1.0;
                    case.query_f32[base + 1] = q_sub;
                }
            }
            for tok in 0..past as usize {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    if tok == 0 {
                        case.keys[base + 1] = 1;
                        case.values[base] = 100;
                    } else {
                        case.values[base] = -100;
                    }
                }
            }
            case
        };

        for (label, nq, past, dec_nax, pref_nax, parts) in [
            ("portable_interleaved_ovf", 4, 260, Some("0"), None, None),
            ("nax_decode_ovf", 4, 520, None, None, Some("4")),
            ("nax_prefill_ovf", 16, 2040, None, None, None),
            (
                "gather_prefill_ovf",
                16,
                250,
                Some("0"),
                Some("gather"),
                None,
            ),
        ] {
            if dec_nax.is_none() && !has_nax {
                continue;
            }
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", parts),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let case = build_case(nq, past);
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(label);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp64();
            assert!(
                (expected[0] - 1.0).abs() < 1e-3,
                "{label} expected +1.0, got {}",
                expected[0]
            );
            assert_matches_oracle(&actual, &expected, 2e-2, label);
        }
    }

    #[test]
    fn int8_extreme_natural_log_scores_avoid_log2e_overflow() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let has_nax = {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            require_nax_or_skip(&ctx)
        };
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;

        // Score = 2.0 * 1 * 1e20 * 1.2e18 = 2.4e38 (finite FP32), whereas 2.4e38 * LOG2E = 3.46e38
        // overflows FP32 to +inf and makes (+inf) - (+inf) = NaN unless scores stay in natural log.
        for mixed_signs in [false, true] {
            for (label, nq, past, dec_nax, parts) in [
                ("portable_interleaved_nat", 4, 256, Some("0"), None),
                ("nax_decode_nat", 4, 512, None, Some("4")),
                ("nax_prefill_nat", 16, 2048, None, None),
            ] {
                if dec_nax.is_none() && !has_nax {
                    continue;
                }
                let _guard = EnvGuard::set(&[
                    ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                    ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
                    ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", parts),
                ]);
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                let mut case = Int8Case::new(nq, past, 1031);
                case.query_f32.fill(0.0);
                case.keys.fill(0);
                case.values.fill(0);
                case.new_key.fill(0);
                case.new_value.fill(0);
                case.key_scales.fill(1e20);
                case.scale = 1.2e18;
                case.value_scales.fill(0.01);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        case.query_f32[(hi * nq as usize + r) * d] = 2.0;
                    }
                }
                for tok in 0..past as usize {
                    let page = case.table[tok / blk] as usize;
                    let off = tok % blk;
                    for kh in 0..kv {
                        let base = ((page * blk + off) * kv + kh) * d;
                        if mixed_signs {
                            case.keys[base] = if tok == 0 { 1 } else { -1 };
                            case.values[base] = if tok == 0 { 100 } else { -100 };
                        } else {
                            case.keys[base] = 1;
                            case.values[base] = if tok % 2 == 0 { 100 } else { 0 };
                        }
                    }
                }
                for r in 0..nq as usize {
                    for kh in 0..kv {
                        let base = (r * kv + kh) * d;
                        if mixed_signs {
                            case.new_key[base] = -1;
                            case.new_value[base] = -100;
                        } else {
                            case.new_key[base] = 1;
                            case.new_value[base] = if (past as usize + r).is_multiple_of(2) {
                                100
                            } else {
                                0
                            };
                        }
                    }
                }
                let arrays = case.build_arrays(&mut ctx);
                let (out, _) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    false,
                )
                .expect(label);
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                let expected = case.reference_fp64();
                assert_matches_oracle(
                    &actual,
                    &expected,
                    2e-2,
                    &format!("{label}_mixed{mixed_signs}"),
                );
            }
        }
    }

    #[test]
    fn int8_nan_inputs_propagate_to_output() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let has_nax = {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            require_nax_or_skip(&ctx)
        };

        // 1. NaN in query propagates across portable decode, NAX decode, NAX prefill, and gather.
        for (label, nq, past, dec_nax, pref_nax, parts) in [
            ("nan_q_portable_interleaved", 4, 260, Some("0"), None, None),
            ("nan_q_nax_decode", 4, 520, None, None, Some("4")),
            ("nan_q_nax_prefill", 16, 2040, None, None, None),
            ("nan_q_gather", 16, 250, Some("0"), Some("gather"), None),
        ] {
            if dec_nax.is_none() && !has_nax {
                continue;
            }
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", parts),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1041);
            case.query_f32[0] = f32::NAN;
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(label);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert!(
                actual[0].is_nan(),
                "{label}: expected NaN at row 0 head 0 dim 0, got {}",
                actual[0]
            );
        }

        // 2. NaN in key_scales or value_scales propagates across portable decode and gather.
        for nan_on_key in [true, false] {
            for (label, nq, past, pref_nax) in [
                ("nan_scale_portable_interleaved", 4, 260, None),
                ("nan_scale_gather", 16, 250, Some("gather")),
            ] {
                let _guard = EnvGuard::set(&[
                    ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
                    ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
                ]);
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                let mut case = Int8Case::new(nq, past, 1042);
                if nan_on_key {
                    case.key_scales[0] = f32::NAN;
                } else {
                    case.value_scales[0] = f32::NAN;
                }
                let arrays = case.build_arrays(&mut ctx);
                let (out, _) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    false,
                )
                .expect(label);
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                assert!(
                    actual[0].is_nan(),
                    "{label} (nan_on_key={nan_on_key}): expected NaN at output[0], got {}",
                    actual[0]
                );
            }
        }
    }

    #[test]
    fn int8_qk_catastrophic_cancellation_matches_fp64() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        for (label, nq, past, dec_nax, pref_nax) in [
            ("qk_cancel_portable_dec", 2, 300, Some("0"), None),
            ("qk_cancel_nax_dec", 2, 300, None, None),
            ("qk_cancel_nax_pref", 12, 2048, None, None),
            ("qk_cancel_gather_guard", 12, 300, Some("0"), Some("gather")),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1101);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            // Large cancelling channels (d=0,1: +/- 1e6 * 127 * scale) plus small signal at d=2.
            case.key_scales.fill(1.0);
            for kh in 0..kv {
                case.key_scales[kh * d] = 1e6;
                case.key_scales[kh * d + 1] = 1e6;
                case.key_scales[kh * d + 2] = 1.0;
            }
            case.value_scales.fill(1.0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 1.0;
                    case.query_f32[off + 1] = -1.0;
                    case.query_f32[off + 2] = 1.0;
                }
            }
            // Token 0: +1e6*127 - 1e6*127 + 64*scale = +4.0, V[0] = +100
            // Token 1: +1e6*127 - 1e6*127 - 64*scale = -4.0, V[0] = -100
            let page0 = case.table[0] as usize;
            for kh in 0..kv {
                let off0 = ((page0 * blk) * kv + kh) * d;
                case.keys[off0] = 127;
                case.keys[off0 + 1] = 127;
                case.keys[off0 + 2] = 64;
                case.values[off0] = 100;

                let off1 = ((page0 * blk + 1) * kv + kh) * d;
                case.keys[off1] = 127;
                case.keys[off1 + 1] = 127;
                case.keys[off1 + 2] = -64;
                case.values[off1] = -100;
            }
            let expected = case.reference_fp64();
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(label);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(&actual, &expected, 2e-2, label);
        }
    }

    #[test]
    fn int8_pv_catastrophic_cancellation_matches_fp64() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        for (label, nq, past, dec_nax, pref_nax) in [
            ("pv_cancel_portable_dec", 2, 512, Some("0"), None),
            ("pv_cancel_nax_dec", 2, 512, None, None),
            ("pv_cancel_nax_pref", 12, 2048, None, None),
            ("pv_cancel_gather_guard", 12, 512, Some("0"), Some("gather")),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1102);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1.0);
            // Large value_scale amplifies FP32 PV cancellation across opposite-signed tokens:
            // token 0 (score 12.0, V = +127), token 1 (score 12.0, V = -127) cancel exactly,
            // leaving token 2 (score 0.0, V = +127, weight ~ 3.07e-6) * value_scale(1e6) ~ 390.
            case.value_scales.fill(1e6);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d] = 2.0;
                }
            }
            let page0 = case.table[0] as usize;
            let page1 = case.table[1] as usize;
            for kh in 0..kv {
                let off0 = ((page0 * blk) * kv + kh) * d;
                case.keys[off0] = 96; // 2.0 * 96 / 16 = 12.0
                case.values[off0] = 127;

                // Put the cancelling token in another block/partition to test cross-partition lo.
                let off1 = ((page1 * blk) * kv + kh) * d;
                case.keys[off1] = 96;
                case.values[off1] = -127;

                let off2 = ((page0 * blk + 2) * kv + kh) * d;
                case.keys[off2] = 0; // score = 0.0
                case.values[off2] = 127;
            }
            let expected = case.reference_fp64();
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(label);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            // Output magnitude is ~390 in FP16 (ULP = 0.25); allow 1.0 abs error.
            assert_matches_oracle(&actual, &expected, 1.0, label);
        }
    }

    #[test]
    fn int8_infinite_value_scales_follow_ieee_zero_times_inf() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        for (label, nq, past, dec_nax, pref_nax) in [
            ("inf_vs_portable_dec", 2, 300, Some("0"), None),
            ("inf_vs_nax_dec", 2, 300, None, None),
            ("inf_vs_nax_pref", 12, 2048, None, None),
            ("inf_vs_gather_guard", 12, 300, Some("0"), Some("gather")),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1103);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(1);
            case.new_key.fill(0);
            case.new_value.fill(1);
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            for kh in 0..kv {
                // d=0: +inf scale with all V=+1 -> +inf
                case.value_scales[kh * d] = f32::INFINITY;
                // d=1: +inf scale with one V=0 -> 0 * inf = NaN
                case.value_scales[kh * d + 1] = f32::INFINITY;
                // d=2: +inf scale with both V=+1 and V=-1 -> (+inf) + (-inf) = NaN
                case.value_scales[kh * d + 2] = f32::INFINITY;
            }
            let page0 = case.table[0] as usize;
            for kh in 0..kv {
                let off0 = ((page0 * blk) * kv + kh) * d;
                case.values[off0 + 1] = 0;
                case.values[off0 + 2] = -1;
            }
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(label);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert!(
                actual[0].is_infinite() && actual[0].is_sign_positive(),
                "{label}: d=0 expected +inf, got {}",
                actual[0]
            );
            assert!(
                actual[1].is_nan(),
                "{label}: d=1 expected NaN (0 * inf), got {}",
                actual[1]
            );
            assert!(
                actual[2].is_nan(),
                "{label}: d=2 expected NaN (+inf + -inf), got {}",
                actual[2]
            );
        }
    }

    #[test]
    fn int8_gather_fallback_handles_extreme_scales_and_deep_sink() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        // 1. Key scales 1e38 * scale 1e-38 (overflows raw `int8 * key_scale` in INT8_GATHER).
        {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(16, 260, 1104);
            case.scale = 1e-38 * (1.0 / (INT8_HEAD as f32).sqrt());
            case.key_scales.fill(1e38);
            case.value_scales.fill(0.05);
            let expected = case.reference_fp64();
            let arrays = case.build_arrays(&mut ctx);
            assert!(!int8_gather_sdpa_safe(
                &ctx, arrays[0], arrays[7], arrays[8], case.scale
            ));
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("gather fallback extreme 1e38 key_scales");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(&actual, &expected, 2e-2, "gather_fallback_ks_1e38");
        }

        // 2. Deep attention sink with large value_scales=400.0 (underflows FP16/FP32 SDPA path).
        {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(12, 600, 1105);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1.0);
            case.value_scales.fill(400.0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case.nq as usize {
                    case.query_f32[(hi * case.nq as usize + r) * d] = 2.75;
                }
            }
            let page0 = case.table[0] as usize;
            for kh in 0..kv {
                case.keys[((page0 * blk) * kv + kh) * d] = 100;
            }
            for tok in 128..case.past as usize {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    case.values[((page * blk + off) * kv + kh) * d + 1] = 127;
                }
            }
            let expected = case.reference_fp64();
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("gather fallback deep sink");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(&actual, &expected, 3e-2, "gather_fallback_deep_sink");
        }
    }

    #[test]
    fn int8_decode_portable_qk_cancellation_matches_fp64() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        for (nax_env, label) in [(Some("0"), "portable"), (None, "nax")] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", nax_env),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if nax_env.is_none() && !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(4, 260, 1201);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(128.0);
            case.value_scales.fill(0.1);
            // 8 channels of +32768 (lane 0: +2.66e8, FP32 ULP = 32) followed by channel 8
            // (+/-8.0, 1/4 ULP) and 8 channels of -32768 (lane 2: -2.66e8). Plain FP32 dot
            // products (sequential, SIMD butterfly, or 16-wide MMA) erase channel 8 completely.
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case.nq as usize {
                    let base = (hi * case.nq as usize + r) * d;
                    for c in 0..8 {
                        case.query_f32[base + c] = 32768.0;
                        case.query_f32[base + 16 + c] = -32768.0;
                    }
                    case.query_f32[base + 8] = 1.0;
                }
            }
            for (tok, k8, v0) in [(0usize, 1i8, 100i8), (1usize, -1i8, -100i8)] {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    for c in 0..8 {
                        case.keys[base + c] = 127;
                        case.keys[base + 16 + c] = 127;
                    }
                    case.keys[base + 8] = k8;
                    case.values[base] = v0;
                }
            }
            let expected = case.reference_fp64();
            assert!(
                expected[0] > 7.0,
                "{label}: expected strong QK cancellation signal (>7.0), got {}",
                expected[0]
            );
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("qk cancellation decode");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(&actual, &expected, 2e-2, &format!("qk_cancel_{label}"));
        }
    }

    #[test]
    fn int8_gather_post_cancelling_query_materialized_and_lazy() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        for materialize in [true, false] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(9, 260, 1202);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(128.0);
            case.value_scales.fill(0.1);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case.nq as usize {
                    let base = (hi * case.nq as usize + r) * d;
                    for c in 0..8 {
                        case.query_f32[base + c] = 32768.0;
                        case.query_f32[base + 16 + c] = -32768.0;
                    }
                    case.query_f32[base + 8] = 1.0;
                }
            }
            for (tok, k8, v0) in [(0usize, 1i8, 100i8), (1usize, -1i8, -100i8)] {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    for c in 0..8 {
                        case.keys[base + c] = 127;
                        case.keys[base + 16 + c] = 127;
                    }
                    case.keys[base + 8] = k8;
                    case.values[base] = v0;
                }
            }
            let expected = case.reference_fp64();
            assert!(expected[0] > 7.0);
            let mut arrays = case.build_arrays(&mut ctx);
            if materialize {
                assert_eq!(unsafe { mlx::mlx_array_eval(arrays[0]) }, 0);
                assert!(
                    !int8_gather_sdpa_safe(&ctx, arrays[0], arrays[7], arrays[8], case.scale),
                    "materialized cancelling query must bypass gather+SDPA"
                );
            } else {
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                let zero16 = ctx
                    .astype(zero, mlx::mlx_dtype__MLX_FLOAT16)
                    .expect("cast zero");
                arrays[0] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[0], zero16, st) })
                    .expect("lazy query");
                assert!(
                    int8_gather_sdpa_safe(&ctx, arrays[0], arrays[7], arrays[8], case.scale),
                    "lazy query with safe scales enters gather+SDPA+post guard"
                );
            }
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("nq=9 cancelling query");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(
                &actual,
                &expected,
                2e-2,
                if materialize {
                    "nq9_cancel_materialized"
                } else {
                    "nq9_cancel_lazy_post"
                },
            );
        }
    }

    #[test]
    fn int8_large_score_df_preserves_sub_ulp_differences() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        let configs = [
            ("portable_strided", Some("0"), Some("gather"), 4, 512),
            ("gather_post_lazy", Some("0"), Some("gather"), 12, 512),
            ("nax_decode", None, None, 4, 512),
            ("nax_prefill", None, None, 16, 2040),
        ];
        for (label, dec_nax, pref_nax, nq, past) in configs {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if dec_nax.is_none() && !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(nq, past, 1203);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(16.0);
            case.value_scales.fill(0.1);
            // 17 * 4096 * 127 = 8,843,264 (> 2^23, where FP32 ULP = 1.0).
            // Token 0 has score 8,843,264.0 (v=-100); token 257 (in a different partition/tile)
            // has score 8,843,264.25 (v=+100). Dropping score `lo` collapses output from +1.24 to 0.
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case.nq as usize {
                    let base = (hi * case.nq as usize + r) * d;
                    for c in 0..17 {
                        case.query_f32[base + c] = 4096.0;
                    }
                    case.query_f32[base + 17] = 0.25;
                }
            }
            for (tok, k17, v0) in [(0usize, 0i8, -100i8), (257usize, 1i8, 100i8)] {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    for c in 0..17 {
                        case.keys[base + c] = 127;
                    }
                    case.keys[base + 17] = k17;
                    case.values[base] = v0;
                }
            }
            let expected = case.reference_fp64();
            assert!(
                expected[0] > 1.2,
                "{label}: expected sub-ULP DF signal (>1.2), got {}",
                expected[0]
            );
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("large score DF");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(&actual, &expected, 2e-2, &format!("large_score_df_{label}"));
        }
    }

    #[test]
    fn int8_biased_ldexp_deep_sink_transition_matches_fp64() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        let configs = [
            ("portable_decode", Some("0"), Some("gather"), 1, 256),
            ("nax_decode_exact", None, None, 1, 1026),
            ("nax_prefill_exact", None, None, 16, 2040),
        ];
        for (label, dec_nax, pref_nax, nq, past) in configs {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("1")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if dec_nax.is_none() && !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(nq, past, 1204);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1.0);
            case.value_scales.fill(3e38);
            // Token 0: score 0.0; tokens 1..mid: score 50.0 (activates bias=80, out ~ 2^87..2^97);
            // token mid: score 154.25 (d_exp = -150.4 < -150, requiring normalized frexp+ldexp).
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case.nq as usize {
                    let base = (hi * case.nq as usize + r) * d;
                    case.query_f32[base] = 100.0;
                    case.query_f32[base + 1] = 17.0;
                }
            }
            let mid = (past as usize).min(1025) - 1;
            for tok in 1..mid {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    case.keys[base] = 8;
                    case.values[base] = 127;
                }
            }
            {
                let page = case.table[mid / blk] as usize;
                let off = mid % blk;
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    case.keys[base] = 24;
                    case.keys[base + 1] = 4;
                }
            }
            let expected = if dec_nax == Some("0") {
                case.reference_fp64_f32_query()
            } else {
                case.reference_fp64()
            };
            assert!(
                expected[0] > 4e-3,
                "{label}: expected non-zero biased ldexp output (>4e-3), got {}",
                expected[0]
            );
            let mut arrays = case.build_arrays(&mut ctx);
            if dec_nax == Some("0") {
                // Keep FP32 output on the smaller 256-token single-partition case so the ~5.1e-3
                // signal is verified well above FP16 rounding.
                arrays[0] = f32_array(
                    &mut ctx,
                    &case.query_f32,
                    &[1, INT8_HEADS, case.nq, INT8_HEAD],
                );
            }
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("biased ldexp deep sink");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert!(
                actual[0] > expected[0] * 0.9 && actual[0] < expected[0] * 1.1,
                "{label}: biased ldexp flushed or drifted: actual={} expected={}",
                actual[0],
                expected[0]
            );
        }
    }

    #[test]
    fn int8_infinite_value_scale_underflow_returns_nan() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        let configs = [
            ("portable_strided", Some("0"), Some("gather"), 4, 512),
            ("portable_short", Some("0"), Some("gather"), 1, 10),
            ("gather_fallback", Some("0"), Some("gather"), 12, 512),
            ("default_nax_fallback", None, None, 4, 512),
        ];
        for (label, dec_nax, pref_nax, nq, past) in configs {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1205);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(10);
            case.new_key.fill(0);
            case.new_value.fill(10);
            case.key_scales.fill(1.0);
            case.value_scales.fill(0.1);
            for kh in 0..kv {
                case.value_scales[kh * d] = f32::INFINITY;
            }
            // Token 0 has score -2000 (FP64 softmax weight underflows to exact 0.0 -> 0 * inf = NaN);
            // all remaining tokens have score 0.0 and strictly positive V=+10 (no sign cancellation).
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case.nq as usize {
                    case.query_f32[(hi * case.nq as usize + r) * d] = 256.0;
                }
            }
            let page0 = case.table[0] as usize;
            for kh in 0..kv {
                case.keys[(page0 * blk * kv + kh) * d] = -125;
            }
            let expected = case.reference_fp64();
            assert!(
                expected[0].is_nan(),
                "{label}: FP64 oracle must produce NaN on d=0"
            );
            assert!(
                (expected[1] - 1.0).abs() < 1e-3,
                "{label}: FP64 oracle expected ~1.0 on d=1, got {}",
                expected[1]
            );
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("infinite value_scales underflow");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert!(
                actual[0].is_nan(),
                "{label}: expected NaN (0 * inf) on d=0, got {}",
                actual[0]
            );
            assert!(
                (actual[1] - 1.0).abs() < 2e-2,
                "{label}: expected ~1.0 on d=1, got {}",
                actual[1]
            );
        }
    }

    #[test]
    fn int8_huge_finite_qk_logits_above_flt_max_preserve_softmax() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        let configs = [
            (
                "portable_strided_fast",
                Some("0"),
                Some("gather"),
                4,
                512,
                0.05f32,
                false,
            ),
            ("nax_dec_fast", None, None, 4, 512, 0.05f32, true),
            ("nax_dec_exact_pv", None, None, 4, 512, 4.0f32, true),
            ("nax_pref_fast", None, None, 12, 2048, 0.05f32, true),
            ("nax_pref_exact_pv", None, None, 12, 2048, 4.0f32, true),
        ];
        for (label, dec_nax, pref_nax, nq, past, vs_val, need_nax) in configs {
            for sign_neg in [false, true] {
                let _guard = EnvGuard::set(&[
                    ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                    ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
                ]);
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                if need_nax && !require_nax_or_skip(&ctx) {
                    continue;
                }
                let mut case = Int8Case::new(nq, past, 1301 + u64::from(sign_neg));
                // q=4.0, ks=1e20, scale=1e19, k=±127 -> |logit| = 5.08e41 > FLT_MAX (3.4e38).
                case.scale = 1e19;
                case.query_f32.fill(0.0);
                case.key_scales.fill(1e20);
                case.value_scales.fill(vs_val);
                let bg_k = if sign_neg { -127i8 } else { 126i8 };
                let top_k = if sign_neg { -126i8 } else { 127i8 };
                case.keys.fill(bg_k);
                case.new_key.fill(bg_k);
                case.values.fill(-120);
                case.new_value.fill(-120);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..case.nq as usize {
                        case.query_f32[(hi * case.nq as usize + r) * d] = 4.0;
                    }
                }
                // Tie two max-logit tokens across distinct pages/partitions (tok 0 and tok 300).
                for (tok, v_fill) in [(0usize, 80i8), (300usize, 40i8)] {
                    let page = case.table[tok / blk] as usize;
                    let slot = tok % blk;
                    for kh in 0..kv {
                        let base = ((page * blk + slot) * kv + kh) * d;
                        case.keys[base] = top_k;
                        for j in 0..d {
                            case.values[base + j] = v_fill;
                        }
                    }
                }
                let expected = case.reference_fp64();
                assert!(
                    (expected[0] - 60.0 * vs_val).abs() < 1e-2,
                    "{label} (neg={sign_neg}): oracle mismatch {}",
                    expected[0]
                );
                let arrays = case.build_arrays(&mut ctx);
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    need_nax,
                )
                .expect("huge finite QK logits");
                if need_nax {
                    assert!(scattered, "{label}: expected NAX path");
                }
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                assert_matches_oracle(
                    &actual,
                    &expected,
                    (60.0 * vs_val * 2e-3).max(2e-2),
                    &format!("{label}_neg_{sign_neg}"),
                );
            }
        }
    }

    #[test]
    fn int8_severe_pv_cancellation_across_value_scale_regimes() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        for (mode_label, nq, past) in [("nax_decode", 4, 512), ("nax_prefill", 12, 2048)] {
            for vs_val in [0.08f32, 0.5f32, 0.95f32, 16.0f32] {
                let _guard = EnvGuard::set(&[
                    ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
                    ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
                ]);
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                if !require_nax_or_skip(&ctx) {
                    return;
                }
                let mut case = Int8Case::new(nq, past, 1309);
                case.scale = 0.008;
                case.query_f32.fill(0.0);
                case.keys.fill(-127);
                case.new_key.fill(-127);
                case.values.fill(0);
                case.new_value.fill(0);
                case.key_scales.fill(1.0);
                case.value_scales.fill(vs_val);
                // Tokens 0 and 300 have scores 0.100 and 0.099 (diff -0.001, exp(-0.001) non-dyadic
                // in FP16) with opposite V=+127 and V=-127 across partitions.
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..case.nq as usize {
                        case.query_f32[(hi * case.nq as usize + r) * d] = 0.125;
                    }
                }
                for (tok, k0, v_fill) in [(0usize, 100i8, 127i8), (300usize, 99i8, -127i8)] {
                    let page = case.table[tok / blk] as usize;
                    let slot = tok % blk;
                    for kh in 0..kv {
                        let base = ((page * blk + slot) * kv + kh) * d;
                        case.keys[base] = k0;
                        for j in 0..d {
                            case.values[base + j] = v_fill;
                        }
                    }
                }
                let expected = case.reference_fp64();
                let arrays = case.build_arrays(&mut ctx);
                let expected_mode = if vs_val <= 1.0 {
                    Int8NaxScaleMode::Fast
                } else {
                    Int8NaxScaleMode::ExactPv
                };
                assert_eq!(
                    int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                    expected_mode,
                    "{mode_label} vs={vs_val}: unexpected scale mode"
                );
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    true,
                )
                .expect("severe PV cancellation");
                assert!(scattered, "{mode_label} vs={vs_val}: expected NAX path");
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                assert_matches_oracle(
                    &actual,
                    &expected,
                    5e-3,
                    &format!("{mode_label}_vs_{vs_val}"),
                );
            }
        }
    }

    #[test]
    fn int8_lazy_value_scales_nax_conditional_overlay_and_inplace_scatter() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        for (mode_label, nq, past) in [("nax_decode", 4, 512), ("nax_prefill", 12, 2048)] {
            for (kind, vs_val, inf_d0) in [
                ("normal_0p5", 0.5f32, false),
                ("cancel_16p0", 16.0f32, false),
                ("inf_d0", 0.1f32, true),
            ] {
                let _guard = EnvGuard::set(&[
                    ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
                    ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
                ]);
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                if !require_nax_or_skip(&ctx) {
                    return;
                }
                let mut case = Int8Case::new(nq, past, 1321);
                case.query_f32.fill(0.0);
                case.key_scales.fill(1.0);
                case.value_scales.fill(vs_val);
                if inf_d0 {
                    case.keys.fill(0);
                    case.new_key.fill(0);
                    case.values.fill(10);
                    case.new_value.fill(10);
                    for kh in 0..kv {
                        case.value_scales[kh * d] = f32::INFINITY;
                    }
                    for hi in 0..INT8_HEADS as usize {
                        for r in 0..case.nq as usize {
                            case.query_f32[(hi * case.nq as usize + r) * d] = 256.0;
                        }
                    }
                    let page0 = case.table[0] as usize;
                    for kh in 0..kv {
                        case.keys[(page0 * blk * kv + kh) * d] = -125;
                    }
                } else {
                    case.scale = 0.008;
                    case.keys.fill(-127);
                    case.new_key.fill(-127);
                    case.values.fill(0);
                    case.new_value.fill(0);
                    for hi in 0..INT8_HEADS as usize {
                        for r in 0..case.nq as usize {
                            case.query_f32[(hi * case.nq as usize + r) * d] = 0.125;
                        }
                    }
                    for (tok, k0, v_fill) in [(0usize, 100i8, 127i8), (300usize, 99i8, -127i8)] {
                        let page = case.table[tok / blk] as usize;
                        let slot = tok % blk;
                        for kh in 0..kv {
                            let base = ((page * blk + slot) * kv + kh) * d;
                            case.keys[base] = k0;
                            for j in 0..d {
                                case.values[base + j] = v_fill;
                            }
                        }
                    }
                }
                let expected = case.reference_fp64();
                let mut arrays = case.build_arrays(&mut ctx);
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                arrays[8] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[8], zero, st) })
                    .expect("lazy value_scales");
                assert_eq!(
                    int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                    Int8NaxScaleMode::FastConditional,
                    "{mode_label}/{kind}: expected FastConditional for lazy value_scales"
                );
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    true,
                )
                .expect("lazy value_scales NAX conditional overlay");
                assert!(
                    scattered,
                    "{mode_label}/{kind}: expected in-place NAX scatter"
                );
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                verify_inplace_scatter(&case, arrays[1], arrays[2]);
                if inf_d0 {
                    assert!(
                        actual[0].is_nan(),
                        "{mode_label}/{kind}: expected NaN on d=0, got {}",
                        actual[0]
                    );
                    assert!(
                        (actual[1] - 1.0).abs() < 2e-2,
                        "{mode_label}/{kind}: expected ~1.0 on d=1, got {}",
                        actual[1]
                    );
                } else {
                    assert_matches_oracle(
                        &actual,
                        &expected,
                        5e-3,
                        &format!("{mode_label}_{kind}"),
                    );
                }
            }
        }
    }

    #[test]
    fn int8_infinite_value_scale_empty_and_underflow_partitions() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        let configs = [
            ("portable_strided", Some("0"), false),
            ("nax_exact_pv", None, true),
            ("nax_lazy_overlay", None, true),
        ];
        // Case A: empty partitions (past=0, nq=1, parts=4) with vs[d=0]=+inf and positive V -> +inf, not NaN.
        for (label, dec_nax, need_nax) in configs {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("4")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if need_nax && !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(1, 0, 1341);
            case.query_f32.fill(0.0);
            case.new_key.fill(0);
            case.new_value.fill(10);
            case.key_scales.fill(1.0);
            case.value_scales.fill(0.1);
            for kh in 0..kv {
                case.value_scales[kh * d] = f32::INFINITY;
            }
            let mut arrays = case.build_arrays(&mut ctx);
            if label == "nax_lazy_overlay" {
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                arrays[8] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[8], zero, st) })
                    .expect("lazy vs");
            }
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("empty partitions with +inf vs");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert!(
                actual[0].is_infinite() && actual[0].is_sign_positive(),
                "{label} (empty parts): expected +inf on d=0, got {}",
                actual[0]
            );
            assert!(
                (actual[1] - 1.0).abs() < 2e-2,
                "{label} (empty parts): expected ~1.0 on d=1, got {}",
                actual[1]
            );
        }

        // Case B: whole second partition underflows relative to partition 0 (score -2000 vs 0)
        // with vs[d=0]=+inf -> IEEE 0 * inf = NaN on d=0, ~1.0 on d=1.
        for (label, dec_nax, need_nax) in configs {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if need_nax && !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(4, 512, 1347);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.new_key.fill(-125);
            case.values.fill(10);
            case.new_value.fill(10);
            case.key_scales.fill(1.0);
            case.value_scales.fill(0.1);
            for kh in 0..kv {
                case.value_scales[kh * d] = f32::INFINITY;
            }
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case.nq as usize {
                    case.query_f32[(hi * case.nq as usize + r) * d] = 256.0;
                }
            }
            for tok in 256..512 {
                let page = case.table[tok / blk] as usize;
                let slot = tok % blk;
                for kh in 0..kv {
                    case.keys[((page * blk + slot) * kv + kh) * d] = -125;
                }
            }
            let mut arrays = case.build_arrays(&mut ctx);
            if label == "nax_lazy_overlay" {
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                arrays[8] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[8], zero, st) })
                    .expect("lazy vs");
            }
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("underflowed partition with +inf vs");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert!(
                actual[0].is_nan(),
                "{label} (underflow part): expected NaN on d=0, got {}",
                actual[0]
            );
            assert!(
                (actual[1] - 1.0).abs() < 2e-2,
                "{label} (underflow part): expected ~1.0 on d=1, got {}",
                actual[1]
            );
        }
    }

    #[test]
    fn int8_qk_extreme_cancellation_kulisch_matches_exact_softmax() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        for (label, nq, past, dec_nax, pref_nax, route_kind) in [
            ("kulisch_portable_dec", 2, 300, Some("0"), None, "portable"),
            ("kulisch_nax_dec", 2, 300, None, None, "nax"),
            ("kulisch_nax_pref", 12, 2048, None, None, "nax"),
            (
                "kulisch_gather_guard",
                12,
                300,
                Some("0"),
                Some("gather"),
                "gather_post",
            ),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if route_kind == "nax" && !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(nq, past, 1399);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1.0);
            case.value_scales.fill(if route_kind == "gather_post" {
                0.5
            } else {
                1.0
            });
            if route_kind == "gather_post" {
                // Keep key_scales/value_scales safe and put +/-1e30 in a lazy FP32 query so
                // `int8_gather_sdpa_safe` returns true and `INT8_SDPA_POST` runs its GPU Kulisch guard.
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        let off = (hi * nq as usize + r) * d;
                        case.query_f32[off] = 1e30;
                        case.query_f32[off + 64] = 1.0;
                        case.query_f32[off + 255] = -1e30;
                    }
                }
            } else {
                // Put +1e30 at d=0 (lane 0), small signal at d=64 (lane 8), and
                // -1e30 at d=255 (lane 31) so both single-thread and cross-lane
                // reductions span ~100 bits beyond double-float precision.
                for kh in 0..kv {
                    case.key_scales[kh * d] = 1e30;
                    case.key_scales[kh * d + 64] = 1.0;
                    case.key_scales[kh * d + 255] = 1e30;
                }
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        let off = (hi * nq as usize + r) * d;
                        case.query_f32[off] = 1.0;
                        case.query_f32[off + 64] = 1.0;
                        case.query_f32[off + 255] = -1.0;
                    }
                }
            }
            // Token 0: +1e30*127 + 64*1.0 - 1e30*127 => exact +64 * scale (+4.0), V[0] = +100
            // Token 1: +1e30*127 - 128*1.0 - 1e30*127 => exact -128 * scale (-8.0), V[0] = -100
            // Exercises both positive and negative finalized Kulisch sums and int8 -128.
            let page0 = case.table[0] as usize;
            for kh in 0..kv {
                let off0 = ((page0 * blk) * kv + kh) * d;
                case.keys[off0] = 127;
                case.keys[off0 + 64] = 64;
                case.keys[off0 + 255] = 127;
                case.values[off0] = 100;

                let off1 = ((page0 * blk + 1) * kv + kh) * d;
                case.keys[off1] = 127;
                case.keys[off1 + 64] = -128;
                case.keys[off1 + 255] = 127;
                case.values[off1] = -100;
            }
            let mut arrays = case.build_arrays(&mut ctx);
            let scatter = route_kind == "nax";
            if route_kind == "nax" {
                // Lazy key_scales forces FastConditional so the NAX GPU prescale sentinel and
                // NAX Kulisch fallback execute instead of host-side Unsafe routing.
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                arrays[7] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[7], zero, st) })
                    .expect("lazy key_scales");
                assert_eq!(
                    int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                    Int8NaxScaleMode::FastConditional,
                    "{label}: expected NAX FastConditional route"
                );
            } else if route_kind == "gather_post" {
                let q32 = f32_array(
                    &mut ctx,
                    &case.query_f32,
                    &[1, INT8_HEADS, case.nq, INT8_HEAD],
                );
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                arrays[0] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
                    .expect("lazy fp32 query");
                assert!(
                    int8_gather_sdpa_safe(&ctx, arrays[0], arrays[7], arrays[8], case.scale),
                    "{label}: expected INT8_GATHER + INT8_SDPA_POST route"
                );
            }
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                scatter,
            )
            .expect(label);
            assert_eq!(
                scattered, scatter,
                "{label}: unexpected NAX scatter dispatch state"
            );
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let s0 = 64.0f64 * f64::from(case.scale);
            let s1 = -128.0f64 * f64::from(case.scale);
            let vs0 = f64::from(case.value_scales[0]);
            for r in 0..nq as usize {
                let total = (past as usize) + r + 1;
                let w0 = s0.exp();
                let w1 = s1.exp();
                let w_rest = (total - 2) as f64;
                let expected_d0 = (((w0 * 100.0 - w1 * 100.0) / (w0 + w1 + w_rest)) * vs0) as f32;
                for hi in 0..INT8_HEADS as usize {
                    let got = actual[(r * INT8_HEADS as usize + hi) * d];
                    assert!(
                        (got - expected_d0).abs() < 2e-2,
                        "{label} row={r} head={hi}: got {got}, expected {expected_d0}"
                    );
                }
            }
        }
    }

    #[test]
    fn int8_large_logit_exact_diff_all_routes() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        // Two competing tokens with S_0 = 2^E and S_1 = 2^E + 1 (E in {50, 100}),
        // where 48-bit DfScore/OrtScore loses the +1 difference completely.
        // Test both single-partition (tok 0 vs tok 1) and cross-partition (tok 0 vs tok 300).
        for logit_exp in [50i32, 100i32] {
            let big = 2.0f32.powi(logit_exp);
            for (label, nq, past, tok_a, tok_b, dec_nax, pref_nax, route_kind) in [
                (
                    "portable_dec_single",
                    1,
                    2,
                    0usize,
                    1usize,
                    Some("0"),
                    None,
                    "portable",
                ),
                (
                    "portable_dec_multi",
                    2,
                    512,
                    0usize,
                    300usize,
                    Some("0"),
                    None,
                    "portable",
                ),
                ("nax_dec_single", 1, 2, 0usize, 1usize, None, None, "nax"),
                ("nax_dec_multi", 2, 512, 0usize, 300usize, None, None, "nax"),
                (
                    "nax_pref_multi",
                    12,
                    2048,
                    0usize,
                    300usize,
                    None,
                    None,
                    "nax",
                ),
                (
                    "gather_post_single",
                    12,
                    2,
                    0usize,
                    1usize,
                    Some("0"),
                    Some("gather"),
                    "gather_post",
                ),
                (
                    "gather_post_multi",
                    12,
                    512,
                    0usize,
                    300usize,
                    Some("0"),
                    Some("gather"),
                    "gather_post",
                ),
            ] {
                let _guard = EnvGuard::set(&[
                    ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                    ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
                ]);
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                if route_kind == "nax" && !require_nax_or_skip(&ctx) {
                    continue;
                }
                let mut case = Int8Case::new(nq, past, 1423);
                case.scale = 1.0;
                case.query_f32.fill(0.0);
                case.keys.fill(0);
                case.values.fill(0);
                case.new_key.fill(0);
                case.new_value.fill(0);
                case.key_scales.fill(1.0);
                case.value_scales.fill(0.5);
                if route_kind == "gather_post" {
                    for hi in 0..INT8_HEADS as usize {
                        for r in 0..nq as usize {
                            let off = (hi * nq as usize + r) * d;
                            case.query_f32[off] = big;
                            case.query_f32[off + 64] = 1.0;
                        }
                    }
                } else {
                    for kh in 0..kv {
                        case.key_scales[kh * d] = big;
                        case.key_scales[kh * d + 64] = 1.0;
                    }
                    for hi in 0..INT8_HEADS as usize {
                        for r in 0..nq as usize {
                            let off = (hi * nq as usize + r) * d;
                            case.query_f32[off] = 1.0;
                            case.query_f32[off + 64] = 1.0;
                        }
                    }
                }
                for (tok, k64, val) in [(tok_a, 0i8, -100i8), (tok_b, 1i8, 100i8)] {
                    let page = case.table[tok / blk] as usize;
                    let slot = tok % blk;
                    for kh in 0..kv {
                        let off = ((page * blk + slot) * kv + kh) * d;
                        case.keys[off] = 1;
                        case.keys[off + 64] = k64;
                        case.values[off] = val;
                    }
                }
                let mut arrays = case.build_arrays(&mut ctx);
                let scatter = route_kind == "nax";
                if route_kind == "nax" {
                    let zero = f32_array(&mut ctx, &[0.0], &[1]);
                    arrays[7] = ctx
                        .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[7], zero, st) })
                        .expect("lazy key_scales");
                    assert_eq!(
                        int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                        Int8NaxScaleMode::FastConditional,
                        "{label}/2^{logit_exp}: expected NAX FastConditional"
                    );
                } else if route_kind == "gather_post" {
                    let q32 = f32_array(
                        &mut ctx,
                        &case.query_f32,
                        &[1, INT8_HEADS, case.nq, INT8_HEAD],
                    );
                    let zero = f32_array(&mut ctx, &[0.0], &[1]);
                    arrays[0] = ctx
                        .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
                        .expect("lazy fp32 query");
                    assert!(
                        int8_gather_sdpa_safe(&ctx, arrays[0], arrays[7], arrays[8], case.scale),
                        "{label}/2^{logit_exp}: expected INT8_GATHER + INT8_SDPA_POST"
                    );
                }
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    scatter,
                )
                .expect(label);
                assert_eq!(
                    scattered, scatter,
                    "{label}/2^{logit_exp}: unexpected scatter state"
                );
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                // S_b - S_a = +1.0 => p_b = e / (1 + e), p_a = 1 / (1 + e), all other tokens have weight 0.
                let e = 1.0f64.exp();
                let expected_d0 = (((e - 1.0) / (e + 1.0)) * 100.0 * 0.5) as f32;
                for r in 0..nq as usize {
                    for hi in 0..INT8_HEADS as usize {
                        let got = actual[(r * INT8_HEADS as usize + hi) * d];
                        assert!(
                            (got - expected_d0).abs() < 5e-2,
                            "{label}/2^{logit_exp} row={r} head={hi}: got {got}, expected {expected_d0}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn int8_subnormal_fp32_scales_and_outputs_all_routes() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;
        let sub_2m127 = f32::from_bits(0x0040_0000); // exact 2^-127 (subnormal FP32)
        let huge_2p127 = f32::from_bits(0x7F00_0000); // exact 2^+127
        assert!(sub_2m127.is_subnormal());

        // 1. Subnormal scale * huge key_scales = 1.0 and subnormal key_scales * huge scale = 1.0
        //    across portable paged, NAX decode, and NAX prefill.
        for (sub_label, scale_val, ks_val) in [
            ("subnormal_scale", sub_2m127, huge_2p127),
            ("subnormal_ks", huge_2p127, sub_2m127),
        ] {
            for (route_label, nq, past, dec_nax, pref_nax, is_nax) in [
                ("portable_dec", 2, 300, Some("0"), None, false),
                ("nax_dec", 2, 300, None, None, true),
                ("nax_pref", 12, 2048, None, None, true),
            ] {
                let _guard = EnvGuard::set(&[
                    ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                    ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
                ]);
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                if is_nax && !require_nax_or_skip(&ctx) {
                    continue;
                }
                let mut case = Int8Case::new(nq, past, 1451);
                case.scale = scale_val;
                case.query_f32.fill(0.0);
                case.keys.fill(0);
                case.values.fill(0);
                case.new_key.fill(0);
                case.new_value.fill(0);
                case.key_scales.fill(ks_val);
                case.value_scales.fill(0.5);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        case.query_f32[(hi * nq as usize + r) * d] = 1.0;
                    }
                }
                let page0 = case.table[0] as usize;
                for kh in 0..kv {
                    let off0 = ((page0 * blk) * kv + kh) * d;
                    case.keys[off0] = 8;
                    case.values[off0] = 100;
                    let off1 = ((page0 * blk + 1) * kv + kh) * d;
                    case.keys[off1] = -8;
                    case.values[off1] = -100;
                }
                let mut arrays = case.build_arrays(&mut ctx);
                if is_nax {
                    // Use bitwise UINT32 view round-trip to make key_scales lazy without
                    // running an FP32 GPU op that would flush subnormal bits to 0 under FTZ.
                    let ks_u32 = ctx
                        .emit(|res, st| unsafe {
                            mlx::mlx_view(res, arrays[7], mlx::mlx_dtype__MLX_UINT32, st)
                        })
                        .expect("u32 view key_scales");
                    arrays[7] = ctx
                        .emit(|res, st| unsafe {
                            mlx::mlx_view(res, ks_u32, mlx::mlx_dtype__MLX_FLOAT32, st)
                        })
                        .expect("lazy f32 view key_scales");
                    assert_eq!(
                        int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                        Int8NaxScaleMode::FastConditional,
                        "{sub_label}/{route_label}: expected NAX FastConditional"
                    );
                }
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    is_nax,
                )
                .expect(route_label);
                assert_eq!(
                    scattered, is_nax,
                    "{sub_label}/{route_label}: unexpected scatter state"
                );
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                let w0 = 8.0f64.exp();
                let w1 = (-8.0f64).exp();
                for r in 0..nq as usize {
                    let total = (past as usize) + r + 1;
                    let w_rest = (total - 2) as f64;
                    let expected_d0 =
                        (((w0 * 100.0 - w1 * 100.0) / (w0 + w1 + w_rest)) * 0.5) as f32;
                    for hi in 0..INT8_HEADS as usize {
                        let got = actual[(r * INT8_HEADS as usize + hi) * d];
                        assert!(
                            (got - expected_d0).abs() < 5e-2,
                            "{sub_label}/{route_label} row={r} head={hi}: got {got}, expected {expected_d0}"
                        );
                    }
                }
            }
        }

        // 2. Subnormal FP32 value_scales output preservation (must NOT flush to 0.0 under Metal FTZ).
        for (route_label, nq, past, route_kind) in [
            ("portable_dec_sub_out", 2, 300, "portable"),
            ("gather_post_sub_out", 12, 2, "gather_post"),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1471);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(1);
            case.new_key.fill(0);
            case.new_value.fill(1);
            case.key_scales.fill(1.0);
            let expected_bits: u32 = if route_kind == "gather_post" {
                // Use normal value_scale = 2^-99 (~1.58e-30 >= 1e-30) and a lazy FP32 query with
                // S_0 = 0, S_1 = 28*ln(2) so token 0 contributes weight ~2^-28 * v=1 * 2^-99 = 2^-127
                // (subnormal FP32!) while triggering INT8_SDPA_POST's slow path via row_l1 > 2048.
                case.scale = 1.0;
                case.value_scales.fill(2.0f32.powi(-99));
                case.values.fill(0);
                case.new_value.fill(0);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        let off = (hi * nq as usize + r) * d;
                        case.query_f32[off] = 28.0 * std::f32::consts::LN_2;
                        case.query_f32[off + 1] = 2000.0; // pushes row_l1 > 2048 with k[1] = 0
                    }
                }
                let page0 = case.table[0] as usize;
                for kh in 0..kv {
                    let off0 = ((page0 * blk) * kv + kh) * d;
                    case.keys[off0] = 0;
                    case.values[off0] = 1;
                    let off1 = ((page0 * blk + 1) * kv + kh) * d;
                    case.keys[off1] = 1;
                    case.values[off1] = 0;
                }
                sub_2m127.to_bits()
            } else {
                case.value_scales.fill(sub_2m127);
                sub_2m127.to_bits()
            };
            let mut arrays = case.build_arrays(&mut ctx);
            let q32 = f32_array(
                &mut ctx,
                &case.query_f32,
                &[1, INT8_HEADS, case.nq, INT8_HEAD],
            );
            if route_kind == "gather_post" {
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                arrays[0] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
                    .expect("lazy fp32 query");
                assert!(
                    int8_gather_sdpa_safe(&ctx, arrays[0], arrays[7], arrays[8], case.scale),
                    "{route_label}: expected INT8_GATHER + INT8_SDPA_POST"
                );
            } else {
                arrays[0] = q32;
            }
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(route_label);
            assert!(!scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let got = actual[0];
            assert!(
                got.is_subnormal(),
                "{route_label}: expected non-zero subnormal FP32 output, got {got:e} (bits=0x{:08x})",
                got.to_bits()
            );
            let expected_f = f32::from_bits(expected_bits);
            let rel_err = ((got - expected_f) / expected_f).abs();
            assert!(
                rel_err < 1e-2,
                "{route_label}: subnormal output {got:e} (0x{:08x}) vs expected {expected_f:e} (0x{expected_bits:08x})",
                got.to_bits()
            );
        }
    }

    #[test]
    fn int8_nax_fast_mode_flagged_row_cancellation_matches_oracle() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        for (label, nq, past, is_prefill) in [
            ("nax_fast_decode", 4, 260, false),
            ("nax_fast_prefill", 16, 2040, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(nq, past, 1511);
            case.scale = 1.0;
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);

            // Row 0 is flagged (row_l1 > 2048) with 2^-13 score separation and cancelling
            // v = (+127, -127); FP16 PV rounds exp(-2^-13) to 1.0h and yields 0.0 instead of
            // 127 * tanh(2^-14) ~= 0.007751. Row 1 stays unflagged to verify mixed rows.
            let delta = 2.0f32.powi(-13);
            for hi in 0..INT8_HEADS as usize {
                let r0 = (hi * nq as usize) * d;
                case.query_f32[r0] = delta;
                case.query_f32[r0 + 1] = 2048.0;
                case.query_f32[r0 + 2] = 2048.0;

                let r1 = (hi * nq as usize + 1) * d;
                case.query_f32[r1] = 1.0;
            }
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.keys[off] = 1;
                        case.keys[off + 1] = 1;
                        case.keys[off + 2] = -1;
                        case.values[off] = 127;
                    } else if t == 1 {
                        case.keys[off] = 0;
                        case.keys[off + 1] = 1;
                        case.keys[off + 2] = -1;
                        case.values[off] = -127;
                    } else {
                        case.keys[off + 1] = -1;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let off = (r * kv + kh) * d;
                    case.new_key[off + 1] = -1;
                }
            }

            let arrays = case.build_arrays(&mut ctx);
            assert_eq!(
                int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                Int8NaxScaleMode::Fast,
                "{label}: expected Int8NaxScaleMode::Fast (pv_mode == 0)"
            );
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX route dispatch");
            assert!(scattered, "{label}: expected in-place NAX scatter");

            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp64();
            let expected_r0 = (127.0f64 * (f64::from(delta) * 0.5).tanh()) as f32;
            for hi in 0..INT8_HEADS as usize {
                let got0 = actual[hi * d];
                assert!(
                    (got0 - expected_r0).abs() < 2e-4,
                    "{label} row=0 head={hi}: got {got0}, expected {expected_r0} (FP16 PV bug returns 0.0)"
                );
                let got1 = actual[(INT8_HEADS as usize + hi) * d];
                let exp1 = expected[(INT8_HEADS as usize + hi) * d];
                assert!(
                    (got1 - exp1).abs() < 5e-2,
                    "{label} row=1 head={hi}: got {got1}, expected {exp1}"
                );
            }
        }
    }

    #[test]
    fn int8_close_probability_cancellation_matches_oracle() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        // 1. Metal 3.x decode, NAX decode, and NAX prefill:
        //    scores (2^-30, 0), v = (+1, -1), value_scales = 2^30 -> expected ~0.5.
        //    FP32 exp2(-2^-30 * LOG2E) rounds to 1.0f and cancels to 0.0.
        for (label, nq, past, dec_nax, pref_nax, route) in [
            ("portable_dec", 2, 300, Some("0"), None, "portable"),
            ("nax_dec", 4, 260, Some("1"), None, "nax_dec"),
            ("nax_pref", 16, 2040, None, Some("1"), "nax_pref"),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let is_nax = route != "portable";
            if is_nax && !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(nq, past, 1523);
            case.scale = 1.0;
            case.key_scales.fill(1.0);
            case.value_scales.fill(2.0f32.powi(30));
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);

            for kh in 0..kv {
                case.key_scales[kh * d] = 2.0f32.powi(-16);
            }
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 2.0f32.powi(-14); // exact FP16; * ks[0] = 2^-30
                    case.query_f32[off + 1] = 100.0;
                }
            }
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.keys[off] = 1;
                        case.values[off] = 1;
                    } else if t == 1 {
                        case.values[off] = -1;
                    } else {
                        case.keys[off + 1] = -1;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d + 1] = -1;
                }
            }

            let mut arrays = case.build_arrays(&mut ctx);
            if is_nax {
                // Keep key_scales lazy so 1.0 / 2^-16 (> MAX_HEAD_SCALE_RATIO) exercises the
                // GPU NAX ExactPv route rather than being rejected on the host as Unsafe.
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                let ks = arrays[7];
                arrays[7] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, ks, zero, st) })
                    .expect("lazy key_scales");
            }
            let dec_before = TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get);
            let pref_before = TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                is_nax,
            )
            .expect(label);
            assert_eq!(scattered, is_nax, "{label}: unexpected scatter flag");
            if route == "nax_dec" {
                assert_eq!(
                    TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get),
                    dec_before + 1,
                    "{label}: expected NAX decode dispatch"
                );
            } else if route == "nax_pref" {
                assert_eq!(
                    TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get),
                    pref_before + 1,
                    "{label}: expected NAX prefill dispatch"
                );
            }
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected_d0 = (2.0f64.powi(30) * (2.0f64.powi(-31)).tanh()) as f32;
            for hi in 0..INT8_HEADS as usize {
                let got = actual[hi * d];
                assert!(
                    (got - expected_d0).abs() < 2e-3,
                    "{label} head={hi}: got {got}, expected {expected_d0}"
                );
            }
        }

        // 2. Gather + INT8_SDPA_POST slow path with lazy FP32 query (vs = 0.5 satisfies
        //    int8_gather_sdpa_safe; row_l1 > 2048 triggers INT8_SDPA_POST exact DF path).
        {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let nq = 12;
            let past = 4;
            let mut case = Int8Case::new(nq, past, 1531);
            case.scale = 1.0;
            case.key_scales.fill(1.0);
            case.value_scales.fill(0.5);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 2.0f32.powi(-30);
                    case.query_f32[off + 1] = 2000.0;
                }
            }
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.keys[off] = 1;
                        case.values[off] = 1;
                    } else if t == 1 {
                        case.values[off] = -1;
                    } else {
                        case.keys[off + 1] = -1;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d + 1] = -1;
                }
            }
            let mut arrays = case.build_arrays(&mut ctx);
            let q32 = f32_array(
                &mut ctx,
                &case.query_f32,
                &[1, INT8_HEADS, case.nq, INT8_HEAD],
            );
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            arrays[0] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
                .expect("lazy fp32 query");
            let gather_before = TEST_INT8_GATHER_DISPATCHES.with(Cell::get);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("gather_post close prob");
            assert!(!scattered);
            assert_eq!(
                TEST_INT8_GATHER_DISPATCHES.with(Cell::get),
                gather_before + 1,
                "expected gather+SDPA-post route dispatch"
            );
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected_d0 = (0.5f64 * (2.0f64.powi(-31)).tanh()) as f32;
            let got = actual[0];
            let rel_err = ((got - expected_d0) / expected_d0).abs();
            assert!(
                rel_err < 1e-3,
                "gather_post close prob: got {got:e}, expected {expected_d0:e}"
            );
        }
    }

    #[test]
    fn int8_deep_sink_ftz_and_cross_partition_cancellation_match_oracle() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        // 1. Metal 3.x decode:
        //    (a) single-partition deep-sink diff = -208*ln(2) (below old bias-80 FTZ -206),
        //        vs = 2^125 -> normal FP32 ~1.313e-23;
        //    (b) cross-partition deep-sink diff = -261*ln(2) (below old -260 cutoff),
        //        vs = 2^127 -> subnormal FP32 ~5.83e-39.
        for (sub_label, past, live_tok, shift_bits, vs_exp, expect_subnormal) in [
            ("single_part_ftz", 300, 128usize, 208.0f32, 125, false),
            ("cross_part_261", 600, 257usize, 261.0f32, 127, true),
        ] {
            let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0"))]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(1, past, 1543);
            case.scale = 1.0;
            case.key_scales.fill(1.0);
            case.value_scales.fill(2.0f32.powi(vs_exp));
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                case.query_f32[hi * d] = shift_bits * std::f32::consts::LN_2;
            }
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.keys[off] = 1;
                    } else if t == live_tok {
                        case.values[off] = 127;
                    } else {
                        case.keys[off] = -1;
                    }
                }
            }
            for kh in 0..kv {
                case.new_key[kh * d] = -1;
            }
            let mut arrays = case.build_arrays(&mut ctx);
            arrays[0] = f32_array(
                &mut ctx,
                &case.query_f32,
                &[1, INT8_HEADS, case.nq, INT8_HEAD],
            );
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(sub_label);
            assert!(!scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = (127.0f64 * 2.0f64.powi(vs_exp - (shift_bits as i32))) as f32;
            let got = actual[0];
            if expect_subnormal {
                assert!(
                    got.is_subnormal(),
                    "{sub_label}: expected subnormal output, got {got:e} (0x{:08x})",
                    got.to_bits()
                );
            }
            let rel_err = ((got - expected) / expected).abs();
            assert!(
                rel_err < 1e-2,
                "{sub_label}: got {got:e}, expected {expected:e}"
            );
        }

        // 2. Gather + INT8_SDPA_POST deep-sink subnormal (diff = -135*ln(2), vs = 0.5).
        {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let nq = 12;
            let past = 4;
            let mut case = Int8Case::new(nq, past, 1553);
            case.scale = 1.0;
            case.key_scales.fill(1.0);
            case.value_scales.fill(0.5);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 135.0 * std::f32::consts::LN_2;
                    case.query_f32[off + 1] = 2000.0;
                }
            }
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.keys[off] = 1;
                    } else if t == 1 {
                        case.values[off] = 127;
                    } else {
                        case.keys[off] = -1;
                        case.keys[off + 1] = -1;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -1;
                    case.new_key[(r * kv + kh) * d + 1] = -1;
                }
            }
            let mut arrays = case.build_arrays(&mut ctx);
            let q32 = f32_array(
                &mut ctx,
                &case.query_f32,
                &[1, INT8_HEADS, case.nq, INT8_HEAD],
            );
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            arrays[0] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
                .expect("lazy fp32 query");
            let gather_before = TEST_INT8_GATHER_DISPATCHES.with(Cell::get);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("gather_post deep sink");
            assert!(!scattered);
            assert_eq!(
                TEST_INT8_GATHER_DISPATCHES.with(Cell::get),
                gather_before + 1,
                "expected gather+SDPA-post route dispatch"
            );
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = (127.0f64 * 2.0f64.powi(-136)) as f32;
            let got = actual[0];
            assert!(
                got.is_subnormal(),
                "gather_post deep sink: expected subnormal output, got {got:e}"
            );
            let rel_err = ((got - expected) / expected).abs();
            assert!(
                rel_err < 1e-2,
                "gather_post deep sink: got {got:e}, expected {expected:e}"
            );
        }

        // 3. NAX decode (cross-partition) & NAX prefill deep-sink diff = -140*ln(2), vs = 2^127
        //    -> normal FP16 output 127 * 2^-13 ~= 0.015503.
        for (label, nq, past, is_prefill) in [
            ("nax_dec_deep_sink", 4, 600, false),
            ("nax_pref_deep_sink", 16, 2040, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(nq, past, 1559);
            case.scale = 1.0;
            case.key_scales.fill(1.0);
            for kh in 0..kv {
                case.key_scales[kh * d] = 140.0 * std::f32::consts::LN_2;
            }
            case.value_scales.fill(2.0f32.powi(127));
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d] = 1.0;
                }
            }
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.keys[off] = 1;
                    } else if t == 257 {
                        case.values[off] = 127;
                    } else {
                        case.keys[off] = -1;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -1;
                }
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX route dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = (127.0f64 * 2.0f64.powi(-13)) as f32;
            let got = actual[0];
            let rel_err = ((got - expected) / expected).abs();
            assert!(
                rel_err < 1e-2,
                "{label}: got {got:e}, expected {expected:e}"
            );
        }
    }

    #[test]
    fn int8_fp32_query_rejects_nax_and_preserves_precision() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        for (label, nq, past, is_prefill) in [
            ("fp32_query_decode", 4, 260, false),
            ("fp32_query_prefill", 16, 2040, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1571);
            case.scale = 1e-5;
            case.key_scales.fill(1.0);
            case.value_scales.fill(0.5);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            // 1e5 exceeds FP16 max (65504); if wrongly cast to FP16 NAX, QK saturates to +-inf/NaN.
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d] = 1e5;
                }
            }
            let page0 = case.table[0] as usize;
            for kh in 0..kv {
                let off0 = ((page0 * blk) * kv + kh) * d;
                case.keys[off0] = 2;
                case.values[off0] = 100;
                let off1 = ((page0 * blk + 1) * kv + kh) * d;
                case.keys[off1] = -2;
                case.values[off1] = -100;
            }
            let mut arrays = case.build_arrays(&mut ctx);
            arrays[0] = f32_array(
                &mut ctx,
                &case.query_f32,
                &[1, INT8_HEADS, case.nq, INT8_HEAD],
            );
            let dec_before = TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get);
            let pref_before = TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(label);
            assert_eq!(
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get),
                dec_before,
                "{label}: FP32 query must not dispatch NAX decode"
            );
            assert_eq!(
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get),
                pref_before,
                "{label}: FP32 query must not dispatch NAX prefill"
            );
            assert!(
                !scattered,
                "{label}: FP32 query fallback must not scatter in-place"
            );
            assert_eq!(
                ctx.dtype_of(out),
                mlx::mlx_dtype__MLX_FLOAT32,
                "{label}: expected FP32 output dtype"
            );
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp64_f32_query();
            assert!(
                expected[0] > 0.1,
                "{label}: expected non-trivial output (>0.1), got {}",
                expected[0]
            );
            // Decode runs exact DF (`1e-5`); prefill runs MLX fused FP32 SDPA, which uses TF32
            // (`relaxed_precision=true` on M5 NAX, ~1e-3 tolerance vs NaN/inf if cast to FP16).
            let tol = if is_prefill { 1e-3 } else { 1e-5 };
            assert_matches_oracle(&actual, &expected, tol, label);

            // Sanity-check that the same geometry with FP16 query DOES dispatch NAX on Metal 4.
            if require_nax_or_skip(&ctx) {
                case.query_f32.fill(0.0);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        case.query_f32[(hi * nq as usize + r) * d] = 1.0;
                    }
                }
                let f16_arrays = case.build_arrays(&mut ctx);
                let before = if is_prefill {
                    TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
                } else {
                    TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
                };
                let (_out16, scattered16) = int8_attention(
                    &mut ctx,
                    &f16_arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    true,
                )
                .expect("fp16 nax control");
                let after = if is_prefill {
                    TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
                } else {
                    TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
                };
                assert!(scattered16);
                assert_eq!(after, before + 1, "{label}: FP16 control must dispatch NAX");
            }
        }
    }

    #[test]
    fn int8_pv_over_60bit_cancellation_kulisch_all_routes() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        // Build a deterministic >60-bit PV cancellation fixture with exact analytical oracle:
        //   q[0]=1, q[1]=1; key_scales[0]=80*ln(2), key_scales[1]=30*ln(2)
        //   - t_pos:    k=(+1,+1) -> logit +110*ln(2) (w = 1),       v[0]=+100, v[1]=+100, v[2]=+100
        //   - t_res80:  k=( 0,+1) -> logit  +30*ln(2) (w = 2^-80),   v[0]= +64
        //   - t_res110: k=( 0, 0) -> logit    0       (w = 2^-110),  v[1]= -64
        //   - t_neg:    k=(+1,+1) -> logit +110*ln(2) (w = 1),       v[0]=-100, v[1]=-100, v[2]=-100
        //   - others:   k=(-1,-1) -> logit -110*ln(2) (w = 2^-220),  v=0
        // Softmax sum = 2 + 2^-80 + 2^-110 + O(2^-220), so with vs[0]=2^75, vs[1]=2^105, vs[2]=2^105:
        //   out[0] = (+64 * 2^-80 / 2) * 2^75  = +1.0  (80-bit cancellation; DF yields 0.0)
        //   out[1] = (-64 * 2^-110 / 2) * 2^105 = -1.0 (110-bit cancellation; DF yields 0.0)
        //   out[2] = 0.0 (exact cancellation control)
        let make_case =
            |nq: i32, past: i32, t_pos: usize, t_r80: usize, t_r110: usize, t_neg: usize| {
                let mut case = Int8Case::new(nq, past, 1597);
                case.scale = 1.0;
                case.key_scales.fill(1.0);
                case.value_scales.fill(1.0);
                for kh in 0..kv {
                    case.key_scales[kh * d] = 80.0 * std::f32::consts::LN_2;
                    case.key_scales[kh * d + 1] = 30.0 * std::f32::consts::LN_2;
                    case.value_scales[kh * d] = 2.0f32.powi(75);
                    case.value_scales[kh * d + 1] = 2.0f32.powi(105);
                    case.value_scales[kh * d + 2] = 2.0f32.powi(105);
                }
                case.query_f32.fill(0.0);
                case.keys.fill(0);
                case.values.fill(0);
                case.new_key.fill(0);
                case.new_value.fill(0);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        let off = (hi * nq as usize + r) * d;
                        case.query_f32[off] = 1.0;
                        case.query_f32[off + 1] = 1.0;
                    }
                }
                for t in 0..past as usize {
                    let page = case.table[t / blk] as usize;
                    let off_tok = t % blk;
                    for kh in 0..kv {
                        let off = ((page * blk + off_tok) * kv + kh) * d;
                        if t == t_pos {
                            case.keys[off] = 1;
                            case.keys[off + 1] = 1;
                            case.values[off] = 100;
                            case.values[off + 1] = 100;
                            case.values[off + 2] = 100;
                        } else if t == t_r80 {
                            case.keys[off] = 0;
                            case.keys[off + 1] = 1;
                            case.values[off] = 64;
                        } else if t == t_r110 {
                            case.keys[off] = 0;
                            case.keys[off + 1] = 0;
                            case.values[off + 1] = -64;
                        } else if t == t_neg {
                            case.keys[off] = 1;
                            case.keys[off + 1] = 1;
                            case.values[off] = -100;
                            case.values[off + 1] = -100;
                            case.values[off + 2] = -100;
                        } else {
                            case.keys[off] = -1;
                            case.keys[off + 1] = -1;
                        }
                    }
                }
                for r in 0..nq as usize {
                    for kh in 0..kv {
                        let off = (r * kv + kh) * d;
                        case.new_key[off] = -1;
                        case.new_key[off + 1] = -1;
                    }
                }
                case
            };

        let check_outputs = |actual: &[f32], nq: i32, label: &str| {
            for r in 0..nq as usize {
                for hi in 0..INT8_HEADS as usize {
                    let base = (r * INT8_HEADS as usize + hi) * d;
                    let g0 = actual[base];
                    let g1 = actual[base + 1];
                    let g2 = actual[base + 2];
                    assert!(
                        (g0 - 1.0).abs() < 1e-2,
                        "{label} row {r} head {hi} d=0 (80-bit cancel): got {g0:e}, expected 1.0"
                    );
                    assert!(
                        (g1 + 1.0).abs() < 1e-2,
                        "{label} row {r} head {hi} d=1 (110-bit cancel): got {g1:e}, expected -1.0"
                    );
                    assert_eq!(
                        g2, 0.0,
                        "{label} row {r} head {hi} d=2 (exact cancel): got {g2:e}, expected 0.0"
                    );
                }
            }
        };

        // 1. Portable decode: within-partition (FP16 + FP32) and cross-partition (FP16 + FP32).
        for (label, past, t_pos, t_r80, t_r110, t_neg, fp32_query) in [
            ("portable_decode_f16_within_part", 200, 0, 1, 2, 3, false),
            ("portable_decode_f16_cross_part", 600, 0, 1, 2, 400, false),
            ("portable_decode_f32_cross_part", 600, 0, 1, 2, 400, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("0")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let case = make_case(4, past, t_pos, t_r80, t_r110, t_neg);
            let mut arrays = case.build_arrays(&mut ctx);
            if fp32_query {
                arrays[0] = f32_array(
                    &mut ctx,
                    &case.query_f32,
                    &[1, INT8_HEADS, case.nq, INT8_HEAD],
                );
            }
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(label);
            assert!(!scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            check_outputs(&actual, case.nq, label);
        }

        // 2. Portable prefill / gather + INT8_SDPA_POST (OVERLAY_MODE = 0) with safe
        //    value_scales = 0.5 and lazy FP32 query (row_l1 > 2048 triggers exact overlay;
        //    80-bit and 110-bit residuals +2^-76 and -2^-106 remain normal FP32 values).
        {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = make_case(12, 8, 0, 1, 2, 3);
            case.key_scales.fill(1.0);
            case.value_scales.fill(0.5);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case.nq as usize {
                    let off = (hi * case.nq as usize + r) * d;
                    case.query_f32[off] = 80.0 * std::f32::consts::LN_2;
                    case.query_f32[off + 1] = 30.0 * std::f32::consts::LN_2;
                    case.query_f32[off + 2] = 2000.0;
                }
            }
            let mut arrays = case.build_arrays(&mut ctx);
            let q32 = f32_array(
                &mut ctx,
                &case.query_f32,
                &[1, INT8_HEADS, case.nq, INT8_HEAD],
            );
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            arrays[0] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
                .expect("lazy fp32 query");
            let gather_before = TEST_INT8_GATHER_DISPATCHES.with(Cell::get);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("portable_sdpa_post");
            assert!(!scattered);
            assert_eq!(
                TEST_INT8_GATHER_DISPATCHES.with(Cell::get),
                gather_before + 1,
                "expected gather+SDPA-post route dispatch"
            );
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let exp0 = 2.0f32.powi(-76);
            let exp1 = -2.0f32.powi(-106);
            for r in 0..case.nq as usize {
                for hi in 0..INT8_HEADS as usize {
                    let base = (r * INT8_HEADS as usize + hi) * d;
                    let g0 = actual[base];
                    let g1 = actual[base + 1];
                    let g2 = actual[base + 2];
                    assert!(
                        ((g0 - exp0) / exp0).abs() < 1e-2,
                        "portable_sdpa_post row {r} head {hi} d=0: got {g0:e}, expected {exp0:e}"
                    );
                    assert!(
                        ((g1 - exp1) / exp1).abs() < 1e-2,
                        "portable_sdpa_post row {r} head {hi} d=1: got {g1:e}, expected {exp1:e}"
                    );
                    assert_eq!(
                        g2, 0.0,
                        "portable_sdpa_post row {r} head {hi} d=2: got {g2:e}, expected 0.0"
                    );
                }
            }
        }

        // 3. NAX decode (ExactPv within-part, ExactPv cross-part, FastConditional lazy vs) and
        //    NAX prefill (ExactPv).
        for (label, nq, past, t_pos, t_r80, t_r110, t_neg, lazy_vs, is_prefill) in [
            (
                "nax_dec_exact_within_part",
                4,
                600,
                0,
                1,
                2,
                3,
                false,
                false,
            ),
            (
                "nax_dec_exact_cross_part",
                4,
                600,
                0,
                1,
                2,
                400,
                false,
                false,
            ),
            (
                "nax_dec_fast_cond_cross_part",
                4,
                600,
                0,
                1,
                2,
                400,
                true,
                false,
            ),
            ("nax_pref_exact", 16, 2040, 0, 1, 2, 1000, false, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                continue;
            }
            let case = make_case(nq, past, t_pos, t_r80, t_r110, t_neg);
            let mut arrays = case.build_arrays(&mut ctx);
            if lazy_vs {
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                let vs = arrays[8];
                arrays[8] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, vs, zero, st) })
                    .expect("lazy value_scales");
            }
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX route dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            check_outputs(&actual, case.nq, label);
        }
    }

    #[test]
    fn int8_pv_kulisch_edge_cancellation_all_routes() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        // Case A: 2-term zero-sum cancellation with tiny diff (2^-125) and equal-score exact zero.
        //   scores: t_a = 0, t_b = -2^-125, t_c = 0, t_d = 0; others = -254 (weight ~ 2^-366).
        //   d=0: v=(+1, -1, 0, 0), vs=2^125 -> (2^-125 / 4) * 2^125 = +0.25
        //   d=1: v=(+3, 0, -1, -2), vs=2^125 -> 0.0 (exact)
        let make_case_a = |nq: i32, past: i32, t_a: usize, t_b: usize, t_c: usize, t_d: usize| {
            let mut case = Int8Case::new(nq, past, 2029);
            case.scale = 1.0;
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            for kh in 0..kv {
                case.key_scales[kh * d] = 2.0;
                case.key_scales[kh * d + 1] = 2.0f32.powi(-125);
                case.value_scales[kh * d] = 2.0f32.powi(125);
                case.value_scales[kh * d + 1] = 2.0f32.powi(125);
            }
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 1.0;
                    case.query_f32[off + 1] = 1.0;
                }
            }
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == t_a {
                        case.values[off] = 1;
                        case.values[off + 1] = 3;
                    } else if t == t_b {
                        case.keys[off + 1] = -1;
                        case.values[off] = -1;
                    } else if t == t_c {
                        case.values[off + 1] = -1;
                    } else if t == t_d {
                        case.values[off + 1] = -2;
                    } else {
                        case.keys[off] = -127;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let off = (r * kv + kh) * d;
                    case.new_key[off] = -127;
                }
            }
            case
        };

        // Case B: sub-DF close logit difference away from max (-1 vs -1 - 2^-60) AND
        //   equal non-max score exact cancellation (3*exp(-1) - 1*exp(-1) - 2*exp(-1) == 0).
        //   scores: t_a=0, t_b=-1, t_c=-1-2^-60, t_d=-1, t_e=-1; others = -254.
        //   sum = 1 + 4*exp(-1) - 2^-60*exp(-1)
        //   d=0: v=(0, +1, -1, 0, 0), vs=2^60 -> exp(-1) / (1 + 4*exp(-1))
        //   d=1: v=(0, +3, 0, -1, -2), vs=2^125 -> 0.0 (exact, even with non-trivial exp(-1) limbs)
        let make_case_b =
            |nq: i32, past: i32, t_a: usize, t_b: usize, t_c: usize, t_d: usize, t_e: usize| {
                let mut case = Int8Case::new(nq, past, 2039);
                case.scale = 1.0;
                case.key_scales.fill(1.0);
                case.value_scales.fill(1.0);
                for kh in 0..kv {
                    case.key_scales[kh * d] = 2.0;
                    case.key_scales[kh * d + 1] = 1.0;
                    case.key_scales[kh * d + 2] = 2.0f32.powi(-60);
                    case.value_scales[kh * d] = 2.0f32.powi(60);
                    case.value_scales[kh * d + 1] = 2.0f32.powi(125);
                }
                case.query_f32.fill(0.0);
                case.keys.fill(0);
                case.values.fill(0);
                case.new_key.fill(0);
                case.new_value.fill(0);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        let off = (hi * nq as usize + r) * d;
                        case.query_f32[off] = 1.0;
                        case.query_f32[off + 1] = 1.0;
                        case.query_f32[off + 2] = 1.0;
                    }
                }
                for t in 0..past as usize {
                    let page = case.table[t / blk] as usize;
                    let off_tok = t % blk;
                    for kh in 0..kv {
                        let off = ((page * blk + off_tok) * kv + kh) * d;
                        if t == t_a {
                            // logit = 0, v = 0
                        } else if t == t_b {
                            case.keys[off + 1] = -1;
                            case.values[off] = 1;
                            case.values[off + 1] = 3;
                        } else if t == t_c {
                            case.keys[off + 1] = -1;
                            case.keys[off + 2] = -1;
                            case.values[off] = -1;
                        } else if t == t_d {
                            case.keys[off + 1] = -1;
                            case.values[off + 1] = -1;
                        } else if t == t_e {
                            case.keys[off + 1] = -1;
                            case.values[off + 1] = -2;
                        } else {
                            case.keys[off] = -127;
                        }
                    }
                }
                for r in 0..nq as usize {
                    for kh in 0..kv {
                        let off = (r * kv + kh) * d;
                        case.new_key[off] = -127;
                    }
                }
                case
            };

        let exp_b0 = ((-1.0f64).exp() / (1.0 + 4.0 * (-1.0f64).exp())) as f32;
        let check_pair = |actual: &[f32], nq: i32, expected_d0: f32, label: &str| {
            for r in 0..nq as usize {
                for hi in 0..INT8_HEADS as usize {
                    let base = (r * INT8_HEADS as usize + hi) * d;
                    let g0 = actual[base];
                    let g1 = actual[base + 1];
                    assert!(
                        (g0 - expected_d0).abs() < 2e-3,
                        "{label} row {r} head {hi} d=0: got {g0:e}, expected {expected_d0:e}"
                    );
                    assert_eq!(
                        g1, 0.0,
                        "{label} row {r} head {hi} d=1 (exact 3-1-2 cancel): got {g1:e}, expected 0.0"
                    );
                }
            }
        };

        // Portable decode (FP16 within-part, FP16 cross-part, FP32 cross-part)
        for (label, past, cross, fp32_query) in [
            ("portable_f16_within_part", 200, false, false),
            ("portable_f16_cross_part", 600, true, false),
            ("portable_f32_cross_part", 600, true, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("0")),
            ]);
            let (t_c, t_d, t_e) = if cross { (400, 401, 402) } else { (2, 3, 4) };
            for (kind, case, expected_d0) in [
                ("case_a", make_case_a(4, past, 0, 1, t_c, t_d), 0.25f32),
                ("case_b", make_case_b(4, past, 0, 1, t_c, t_d, t_e), exp_b0),
            ] {
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                let mut arrays = case.build_arrays(&mut ctx);
                if fp32_query {
                    arrays[0] = f32_array(
                        &mut ctx,
                        &case.query_f32,
                        &[1, INT8_HEADS, case.nq, INT8_HEAD],
                    );
                }
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    false,
                )
                .expect(label);
                assert!(!scattered);
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                check_pair(&actual, case.nq, expected_d0, &format!("{label}/{kind}"));
            }
        }

        // Portable gather + INT8_SDPA_POST (value_scales = 0.5, lazy FP32 query with
        // row_l1 > 2048 to exercise the exact Kulisch replay path on normal FP32 outputs).
        {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
            ]);
            // Case A scaled to 2^-120 via lazy FP32 query (key_scales=1.0 satisfies
            // MAX_HEAD_SCALE_RATIO) so (2^-120 / 4) * 0.5 = 2^-123 stays normal FP32.
            let mut case_a = make_case_a(12, 8, 0, 1, 2, 3);
            case_a.key_scales.fill(1.0);
            case_a.value_scales.fill(0.5);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case_a.nq as usize {
                    let off = (hi * case_a.nq as usize + r) * d;
                    case_a.query_f32[off] = 2.0;
                    case_a.query_f32[off + 1] = 2.0f32.powi(-120);
                    case_a.query_f32[off + 3] = 2049.0;
                }
            }
            let mut case_b = make_case_b(12, 8, 0, 1, 2, 3, 4);
            case_b.key_scales.fill(1.0);
            case_b.value_scales.fill(0.5);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case_b.nq as usize {
                    let off = (hi * case_b.nq as usize + r) * d;
                    case_b.query_f32[off] = 2.0;
                    case_b.query_f32[off + 1] = 1.0;
                    case_b.query_f32[off + 2] = 2.0f32.powi(-60);
                    case_b.query_f32[off + 3] = 2049.0;
                }
            }
            let exp_a0 = 2.0f32.powi(-123);
            let exp_b0_post = (exp_b0 as f64 * 2.0f64.powi(-61)) as f32;
            for (kind, case, expected_d0) in
                [("case_a", case_a, exp_a0), ("case_b", case_b, exp_b0_post)]
            {
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                let mut arrays = case.build_arrays(&mut ctx);
                let q32 = f32_array(
                    &mut ctx,
                    &case.query_f32,
                    &[1, INT8_HEADS, case.nq, INT8_HEAD],
                );
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                arrays[0] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
                    .expect("lazy fp32 query");
                let gather_before = TEST_INT8_GATHER_DISPATCHES.with(Cell::get);
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    false,
                )
                .expect("portable_sdpa_post");
                assert!(!scattered);
                assert_eq!(
                    TEST_INT8_GATHER_DISPATCHES.with(Cell::get),
                    gather_before + 1,
                    "portable_sdpa_post/{kind}: expected gather+SDPA-post route dispatch"
                );
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                for r in 0..case.nq as usize {
                    for hi in 0..INT8_HEADS as usize {
                        let base = (r * INT8_HEADS as usize + hi) * d;
                        let g0 = actual[base];
                        let g1 = actual[base + 1];
                        assert!(
                            ((g0 - expected_d0) / expected_d0).abs() < 1e-2,
                            "portable_sdpa_post/{kind} row {r} head {hi} d=0: got {g0:e}, expected {expected_d0:e}"
                        );
                        assert_eq!(
                            g1, 0.0,
                            "portable_sdpa_post/{kind} row {r} head {hi} d=1: got {g1:e}, expected 0.0"
                        );
                    }
                }
            }
        }

        // NAX decode (ExactPv within-part, ExactPv cross-part, FastConditional) and NAX prefill.
        for (label, nq, past, cross, lazy_vs, is_prefill) in [
            ("nax_dec_exact_within_part", 4, 600, false, false, false),
            ("nax_dec_exact_cross_part", 4, 600, true, false, false),
            ("nax_dec_fast_cond_cross_part", 4, 600, true, true, false),
            ("nax_pref_exact", 16, 2040, true, false, true),
            ("nax_pref_fast_cond", 16, 2040, true, true, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ]);
            let (t_c, t_d, t_e) = if cross {
                (
                    past as usize / 2,
                    past as usize / 2 + 1,
                    past as usize / 2 + 2,
                )
            } else {
                (2, 3, 4)
            };
            for (kind, case, expected_d0) in [
                ("case_a", make_case_a(nq, past, 0, 1, t_c, t_d), 0.25f32),
                ("case_b", make_case_b(nq, past, 0, 1, t_c, t_d, t_e), exp_b0),
            ] {
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                if !require_nax_or_skip(&ctx) {
                    continue;
                }
                let mut arrays = case.build_arrays(&mut ctx);
                // Keep key_scales lazy so host inspection does not reject 2^-125 / 2^-60 as
                // Unsafe and instead exercises NAX ExactPv / FastConditional on GPU.
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                let ks = arrays[7];
                arrays[7] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, ks, zero, st) })
                    .expect("lazy key_scales");
                if lazy_vs {
                    let vs = arrays[8];
                    arrays[8] = ctx
                        .emit(|res, st| unsafe { mlx::mlx_add(res, vs, zero, st) })
                        .expect("lazy value_scales");
                }
                let before = if is_prefill {
                    TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
                } else {
                    TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
                };
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    true,
                )
                .expect(label);
                let after = if is_prefill {
                    TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
                } else {
                    TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
                };
                assert_eq!(
                    after,
                    before + 1,
                    "{label}/{kind}: expected NAX route dispatch"
                );
                assert!(scattered);
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                check_pair(&actual, case.nq, expected_d0, &format!("{label}/{kind}"));
            }
        }
    }

    fn nax_required() -> bool {
        std::env::var_os("ONNXRUNTIME_EP_MLX_REQUIRE_NAX").as_deref() == Some(OsStr::new("1"))
    }

    fn require_gpu_stream_or_skip() -> Option<GpuStream> {
        let stream = GpuStream::new();
        assert!(
            stream.is_some() || !nax_required(),
            "ONNXRUNTIME_EP_MLX_REQUIRE_NAX=1 set, but Metal GPU stream is unavailable"
        );
        stream
    }

    fn require_nax_or_skip(ctx: &TranslationContext) -> bool {
        if supports_metal4_nax(ctx) {
            return true;
        }
        assert!(
            !nax_required(),
            "ONNXRUNTIME_EP_MLX_REQUIRE_NAX=1 set, but Metal 4.0 NAX is unavailable"
        );
        false
    }

    fn probe_nax_prescale(
        ctx: &mut TranslationContext,
        arrays: &[mlx::mlx_array],
        nq: i32,
        scale: f32,
        is_prefill: bool,
    ) -> (Vec<f32>, Vec<u8>) {
        let mut row_scale = unsafe { mlx::mlx_array_new() };
        let mut need_exact = unsafe { mlx::mlx_array_new() };
        let mut err = [0 as std::ffi::c_char; 512];
        let rc = unsafe {
            onnxrt_mlx_int8_nax_prescale_probe(
                &mut row_scale,
                &mut need_exact,
                arrays[0],
                arrays[7],
                arrays[8],
                scale,
                i32::from(is_prefill),
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc,
            0,
            "onnxrt_mlx_int8_nax_prescale_probe failed: {}",
            c_error_string(&err)
        );
        let rs_c = ctx.contiguous(row_scale).expect("contiguous row_scale");
        let ne_c = ctx.contiguous(need_exact).expect("contiguous need_exact");
        let mut vec = VectorArray::new();
        vec.append(rs_c);
        vec.append(ne_c);
        mlx_wrap::eval(&vec).expect("eval prescale probe");

        let nq_pad = if is_prefill { ((nq + 7) / 8) * 8 } else { 8 };
        let rs_ptr = unsafe { mlx::mlx_array_data_float32(rs_c) };
        assert!(!rs_ptr.is_null());
        let rs_all =
            unsafe { std::slice::from_raw_parts(rs_ptr, (INT8_KV_HEADS * nq_pad * 6) as usize) };
        let mut active_rs = Vec::with_capacity((INT8_HEADS * nq) as usize);
        for kh in 0..INT8_KV_HEADS as usize {
            for r in 0..nq as usize {
                for g in 0..6usize {
                    let idx = if is_prefill {
                        (kh * (nq_pad as usize) + r) * 6 + g
                    } else {
                        kh * 48 + g * 8 + r
                    };
                    active_rs.push(rs_all[idx]);
                }
            }
        }
        let ne_ptr = unsafe { mlx::mlx_array_data_uint8(ne_c) };
        assert!(!ne_ptr.is_null());
        let ne_vec =
            unsafe { std::slice::from_raw_parts(ne_ptr, (INT8_HEADS * nq) as usize) }.to_vec();
        unsafe {
            mlx::mlx_array_free(row_scale);
            mlx::mlx_array_free(need_exact);
        }
        (active_rs, ne_vec)
    }

    fn assert_prescale_fast_path(
        ctx: &mut TranslationContext,
        arrays: &[mlx::mlx_array],
        nq: i32,
        scale: f32,
        is_prefill: bool,
        label: &str,
    ) {
        let (row_scale, need_exact) = probe_nax_prescale(ctx, arrays, nq, scale, is_prefill);
        assert!(
            row_scale.iter().all(|&s| s.is_finite() && s > 0.0),
            "{label}: expected positive radix row_scale on NAX fast path, got min={:?}",
            row_scale.iter().copied().reduce(f32::min)
        );
        assert!(
            need_exact.iter().all(|&f| f == 0),
            "{label}: expected need_exact_row == 0 on NAX fast path, got {} flagged rows",
            need_exact.iter().filter(|&&f| f != 0).count()
        );
    }

    #[derive(Debug, Clone, Copy, Default)]
    struct NaxPvStats {
        nax_1pass_tiles: u64,
        nax_2pass_tiles: u64,
        scalar_tiles: u64,
        need_exact_rows: usize,
    }

    fn int8_nax_decode_part_stride(past: i32, nq: i32, parts: i32) -> usize {
        let total = (past + nq) as usize;
        let page = INT8_BLOCK as usize;
        let total_pages = total.div_ceil(page).max(1);
        let pages_per_part = total_pages.div_ceil(parts as usize).max(1);
        pages_per_part * page
    }

    fn probe_nax_pv_stats(
        ctx: &mut TranslationContext,
        arrays: &[mlx::mlx_array; 9],
        nq: i32,
        scale: f32,
        partitions: i32,
        scatter_inplace: bool,
        is_prefill: bool,
    ) -> (Vec<f32>, NaxPvStats) {
        let inputs = prepare_nax_inputs(ctx, arrays, scatter_inplace).expect("prepare_nax_inputs");
        let mut out_arr = unsafe { mlx::mlx_array_new() };
        let mut stats_arr = unsafe { mlx::mlx_array_new() };
        let mut need_exact = unsafe { mlx::mlx_array_new() };
        let mut err = [0 as std::ffi::c_char; 512];
        let rc = unsafe {
            onnxrt_mlx_int8_nax_pv_stats_probe(
                &mut out_arr,
                &mut stats_arr,
                &mut need_exact,
                inputs.as_ptr(),
                scale,
                partitions,
                i32::from(scatter_inplace),
                i32::from(is_prefill),
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc,
            0,
            "onnxrt_mlx_int8_nax_pv_stats_probe failed: {}",
            c_error_string(&err)
        );
        let flat = if ctx.shape_of(out_arr).len() == 2 {
            out_arr
        } else {
            let t = ctx.transpose(out_arr, &[0, 2, 1, 3]).expect("transpose");
            ctx.reshape(t, &[nq, INT8_HEADS * INT8_HEAD])
                .expect("reshape")
        };
        let out_f32 = ctx
            .astype(flat, mlx::mlx_dtype__MLX_FLOAT32)
            .expect("cast out f32");
        let out_c = ctx.contiguous(out_f32).expect("contiguous out");
        let stats_c = ctx.contiguous(stats_arr).expect("contiguous pv_stats");
        let ne_c = ctx.contiguous(need_exact).expect("contiguous need_exact");
        let mut vec = VectorArray::new();
        vec.append(out_c);
        vec.append(stats_c);
        vec.append(ne_c);
        mlx_wrap::eval(&vec).expect("eval pv_stats probe");

        let out_len = (nq * INT8_HEADS * INT8_HEAD) as usize;
        let out_ptr = unsafe { mlx::mlx_array_data_float32(out_c) };
        assert!(!out_ptr.is_null());
        let out_vec = unsafe { std::slice::from_raw_parts(out_ptr, out_len) }.to_vec();

        let nq_pad = ((nq + 7) / 8) * 8;
        let num_tgs = if is_prefill {
            ((nq_pad / 8) * INT8_KV_HEADS) as usize
        } else {
            (INT8_KV_HEADS * partitions) as usize
        };
        let stats_ptr = unsafe { mlx::mlx_array_data_uint32(stats_c) };
        assert!(!stats_ptr.is_null());
        let stats_raw = unsafe { std::slice::from_raw_parts(stats_ptr, num_tgs * 3) };
        let mut totals = NaxPvStats::default();
        for tg in 0..num_tgs {
            totals.nax_1pass_tiles += u64::from(stats_raw[tg * 3]);
            totals.nax_2pass_tiles += u64::from(stats_raw[tg * 3 + 1]);
            totals.scalar_tiles += u64::from(stats_raw[tg * 3 + 2]);
        }

        let ne_ptr = unsafe { mlx::mlx_array_data_uint8(ne_c) };
        assert!(!ne_ptr.is_null());
        let ne_raw = unsafe { std::slice::from_raw_parts(ne_ptr, (INT8_HEADS * nq) as usize) };
        totals.need_exact_rows = ne_raw.iter().filter(|&&f| f != 0).count();

        unsafe {
            mlx::mlx_array_free(out_arr);
            mlx::mlx_array_free(stats_arr);
            mlx::mlx_array_free(need_exact);
        }
        (out_vec, totals)
    }

    fn assert_prescale_exact_fallback(
        ctx: &mut TranslationContext,
        arrays: &[mlx::mlx_array],
        nq: i32,
        scale: f32,
        is_prefill: bool,
        label: &str,
    ) {
        let (row_scale, need_exact) = probe_nax_prescale(ctx, arrays, nq, scale, is_prefill);
        assert!(
            row_scale.iter().all(|&s| s == -1.0),
            "{label}: expected row_scale == -1.0 for exact DF fallback, got {:?}",
            row_scale.first()
        );
        assert!(
            need_exact.iter().all(|&f| f == 1),
            "{label}: expected need_exact_row == 1 for exact DF fallback"
        );
    }

    #[test]
    fn int8_nax_architecture_gate_excludes_non_nax_metal4_gpus() {
        let check = |arch: &str| -> bool {
            let cstr = std::ffi::CString::new(arch).expect("valid CString");
            unsafe { onnxrt_mlx_architecture_supports_nax(cstr.as_ptr()) != 0 }
        };

        assert_eq!(
            unsafe { onnxrt_mlx_architecture_supports_nax(std::ptr::null()) },
            0
        );
        for non_nax in [
            "applegpu_g13g",
            "applegpu_g14s",
            "applegpu_g15c",
            "applegpu_g16g",
            "applegpu_g16s",
            "applegpu_g16c",
            "applegpu_g16d",
            "applegpu_g17p",
            "applegpu_g17P",
            "",
            "applegpu",
            "applegpu_g17",
            "applegpu_gs",
            "applegpu_g16s1",
            "bug99s",
        ] {
            assert!(
                !check(non_nax),
                "architecture {non_nax:?} must not enable Metal 4 NAX"
            );
        }
        for nax in [
            "applegpu_g17g",
            "applegpu_g17s",
            "applegpu_g17c",
            "applegpu_g17d",
            "applegpu_g18p",
            "applegpu_g18P",
            "applegpu_g18s",
            "applegpu_g100s",
            "g17s",
        ] {
            assert!(check(nax), "architecture {nax:?} must enable Metal 4 NAX");
        }
    }

    #[test]
    fn int8_nax_available_when_required() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        let _ = require_nax_or_skip(&ctx);
    }

    #[test]
    fn int8_nax_prescale_cancellation_and_real_scale_fast_path() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        // 1. Small-residual score cancellation repro:
        //    q = [16, 1, 2^-7, 0...], key_scales = [1, 1.0078405, 1, ...], scale = 0.0625,
        //    value_scales = 1.0.
        //    k[0]=[0,0,0] (v=+127), k[1]=[-8,127,1] (v=-127), k[2]=[0,0,0] (v=0),
        //    all remaining tokens have k[0]=-127 (score=-127, negligible weight).
        //    Single-half prescaling rounds 1.0078405/16 to 1.0078125/16, yielding 0.0 instead
        //    of the true ~-0.009415. Two-term split-half NAX QK preserves the exact residual.
        let make_cancel_case = |nq: i32, past: i32| {
            let mut case = Int8Case::new(nq, past, 3001);
            case.scale = 0.0625;
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            for kh in 0..kv {
                case.key_scales[kh * d + 1] = 1.0078405;
            }
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 16.0;
                    case.query_f32[off + 1] = 1.0;
                    case.query_f32[off + 2] = 2.0f32.powi(-7);
                }
            }
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.values[off] = 127;
                    } else if t == 1 {
                        case.keys[off] = -8;
                        case.keys[off + 1] = 127;
                        case.keys[off + 2] = 1;
                        case.values[off] = -127;
                    } else if t == 2 {
                        // score = 0, v = 0
                    } else {
                        case.keys[off] = -127;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let off = (r * kv + kh) * d;
                    case.new_key[off] = -127;
                }
            }
            case
        };

        for (label, nq, past, lazy_vs, is_prefill) in [
            ("dec_nax_full_fast", 1, 128, false, false),
            ("dec_nax_full_fast_cond", 1, 128, true, false),
            ("dec_nax_partial_fast", 1, 4, false, false),
            ("pref_nax_fast", 16, 2048, false, true),
            ("pref_nax_fast_cond", 16, 2048, true, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("0")),
            ]);
            let case = make_cancel_case(nq, past);
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let mut arrays = case.build_arrays(&mut ctx);
            if lazy_vs {
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                let vs = arrays[8];
                arrays[8] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, vs, zero, st) })
                    .expect("lazy value_scales");
            }
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
            assert_matches_oracle(&actual, &expected, 1e-4, label);
            assert!(
                expected[0] < -0.008 && actual[0] < -0.008,
                "{label}: cancellation residual lost (actual={}, expected={})",
                actual[0],
                expected[0]
            );
        }

        // 2. Residual below 2-term split-half ULP (2^-19 under e_hi=8) where 2-term q_hi+q_lo
        //    drops the residue (error ~1.30): exact 3-term radix-512 NAX QK represents it
        //    with zero residue and stays on the NAX fast path (need_exact_row == 0).
        for (label, nq, past, is_prefill) in [
            ("adv_below_2term_dec_nax", 1, 128, false),
            ("adv_below_2term_pref_nax", 16, 2048, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("0")),
            ]);
            let mut case = Int8Case::new(nq, past, 3007);
            case.scale = 0.0625;
            case.key_scales.fill(1.0 + 2.0f32.powi(-15));
            for kh in 0..kv {
                case.key_scales[kh * d] = 1.0;
            }
            case.value_scales.fill(0.99);
            case.query_f32.fill(1.0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d] = 128.0;
                }
            }
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.values[off] = 127;
                    } else if t == 1 {
                        // -127 * 128 + 128 * 127 * (1 + 2^-15) = +0.49609375 (score = +0.031006).
                        case.keys[off] = -127;
                        for c in 1..=128 {
                            case.keys[off + c] = 127;
                        }
                        case.values[off] = -127;
                    } else if t == 2 {
                        // score = 0, v = 0
                    } else {
                        case.keys[off] = -127;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -127;
                }
            }
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
            assert_matches_oracle(&actual, &expected, 1e-3, label);
            assert!(
                expected[0] < -1.0 && actual[0] < -1.0,
                "{label}: 3-term radix residual lost (actual={}, expected={})",
                actual[0],
                expected[0]
            );
        }

        // 3. Real Qwen3.8-27B calibrated INT8 KV scale spread (ks in [0.0002, 0.18],
        //    vs in [0.007, 0.92]) on NAX decode and prefill Fast paths.
        for (label, nq, past, is_prefill) in [
            ("qwen_calibrated_dec_nax", 8, 512, false),
            ("qwen_calibrated_pref_nax", 16, 2048, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ]);
            let mut case = Int8Case::new(nq, past, 3011);
            case.scale = 0.0625;
            for kh in 0..kv {
                for c in 0..d {
                    let frac = (c as f32) / ((d - 1) as f32);
                    case.key_scales[kh * d + c] = 0.0002 * (900.0f32).powf(frac);
                    case.value_scales[kh * d + c] = 0.0075 * (120.0f32).powf(frac);
                }
            }
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
            assert_matches_oracle(&actual, &expected, 3e-3, label);
        }

        // 4. Swapped-halves equal-logit invariance on the NAX fast path:
        //    Non-associative FP32 accumulation in 2-term NAX matmul2d drifts by ~3-4e-3 when
        //    two mathematically equal logits have opposite halves swapped (v = +127 vs -127).
        //    Exact 3-term radix-512 integer NAX QK stays on the fast path (need_exact_row == 0)
        //    and must be order-invariant (exact 0.0).
        for (label, nq, past, is_prefill) in [
            ("swapped_halves_dec_nax", 1, 128, false),
            ("swapped_halves_dec_nax_multipart", 1, 600, false),
            ("swapped_halves_pref_nax", 16, 2048, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ]);
            let mut case = Int8Case::new(nq, past, 3017);
            case.scale = 0.0625;
            case.value_scales.fill(1.0);
            for kh in 0..kv {
                for c in 0..128 {
                    let ks = 1.0 + 2.0f32.powi(-10) + ((c & 7) as f32) * 2.0f32.powi(-14);
                    case.key_scales[kh * d + c] = ks;
                    case.key_scales[kh * d + 128 + c] = ks;
                }
            }
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    for c in 0..128 {
                        let qv = if c % 4 == 0 {
                            16.0
                        } else if c % 4 == 1 {
                            1.0
                        } else if c % 4 == 2 {
                            0.125
                        } else {
                            1.0 + 2.0f32.powi(-6)
                        };
                        case.query_f32[off + c] = qv;
                        case.query_f32[off + 128 + c] = qv;
                    }
                }
            }
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            let t1 = if past > 256 { past as usize / 2 } else { 1 };
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        for c in 0..128 {
                            case.keys[off + c] = 127;
                            case.keys[off + 128 + c] = -127;
                        }
                        case.values[off] = 127;
                    } else if t == t1 {
                        for c in 0..128 {
                            case.keys[off + c] = -127;
                            case.keys[off + 128 + c] = 127;
                        }
                        case.values[off] = -127;
                    } else {
                        for c in 0..d {
                            case.keys[off + c] = -127;
                        }
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let off = (r * kv + kh) * d;
                    for c in 0..d {
                        case.new_key[off + c] = -127;
                    }
                }
            }
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
            assert_matches_oracle(&actual, &expected, 1e-5, label);
        }

        // 5. Large-magnitude close-logit difference below single-float score ULP:
        //    score_0 ~ +32391.9375 (ulp = 2^-8 = 0.00390625), score_1 = score_0 - 2^-11 (~0.000488).
        //    Single-float score rounding collapses score_0 == score_1 (output 0.0 instead of ~0.031).
        //    Direct DfScore from exact 3-term NAX (d_hi, d_lo) preserves the sub-ULP gap.
        for (label, nq, past, is_prefill) in [
            ("large_score_sub_ulp_dec_nax", 1, 128, false),
            ("large_score_sub_ulp_dec_nax_multipart", 1, 600, false),
            ("large_score_sub_ulp_pref_nax", 16, 2048, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ]);
            let mut case = Int8Case::new(nq, past, 3023);
            case.scale = 0.0625;
            case.key_scales.fill(1.0 + 2.0f32.powi(-12));
            case.value_scales.fill(1.0);
            case.query_f32.fill(16.0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d + (d - 1)] = 2.0f32.powi(-7);
                }
            }
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            let t1 = if past > 256 { past as usize / 2 } else { 1 };
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        for c in 0..d {
                            case.keys[off + c] = 127;
                        }
                        case.values[off] = 127;
                    } else if t == t1 {
                        for c in 0..d {
                            case.keys[off + c] = 127;
                        }
                        case.keys[off + (d - 1)] = 126;
                        case.values[off] = -127;
                    } else {
                        for c in 0..d {
                            case.keys[off + c] = -127;
                        }
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let off = (r * kv + kh) * d;
                    for c in 0..d {
                        case.new_key[off + c] = -127;
                    }
                }
            }
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
            assert_matches_oracle(&actual, &expected, 1e-3, label);
            assert!(
                expected[0] > 0.025 && actual[0] > 0.025,
                "{label}: sub-ULP score bias collapsed (actual={}, expected={})",
                actual[0],
                expected[0]
            );
        }

        // 6. Adversarial residual strictly below 3-term radix-512 precision (2^-20 under e_hi=9):
        //    verifies need_fp32_qk -> safe_qk_dot_df fallback on GPU for decode and prefill.
        for (label, nq, past, is_prefill) in [
            ("adv_below_3term_dec_nax", 1, 128, false),
            ("adv_below_3term_pref_nax", 16, 2048, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ]);
            let mut case = Int8Case::new(nq, past, 3029);
            case.scale = 0.0625;
            case.key_scales.fill(1.0 + 2.0f32.powi(-20));
            for kh in 0..kv {
                case.key_scales[kh * d] = 1.0;
            }
            case.value_scales.fill(0.99);
            case.query_f32.fill(1.0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d] = 255.0;
                }
            }
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.values[off] = 127;
                    } else if t == 1 {
                        // -127 * 255 + 255 * 127 * (1 + 2^-20) = +0.030884 (score = +0.001930).
                        case.keys[off] = -127;
                        for c in 1..256 {
                            case.keys[off + c] = 127;
                        }
                        case.values[off] = -127;
                    } else {
                        case.keys[off] = -127;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -127;
                }
            }
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_exact_fallback(
                &mut ctx, &arrays, case.nq, case.scale, is_prefill, label,
            );
            assert_matches_oracle(&actual, &expected, 1e-3, label);
            assert!(
                expected[0] < -0.05 && actual[0] < -0.05,
                "{label}: sub-3-term residual lost (actual={}, expected={})",
                actual[0],
                expected[0]
            );
        }
    }

    #[test]
    fn int8_nax_pv_cancelling_tiny_weights_matches_oracle() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        // Regime A: past = 32768 cancelling +127/-127 pair with 510 middle tiles containing
        //   logit -6.625 (keeps pk - row_max < NAT_SHIFT_10 so post_k == 0) and 63 tokens at
        //   logit -18.6875 (~ -27 ln(2), r_fp32 == true) with v = -127.
        //   Naive FP32 PV accumulation loses every -9.4e-7 contribution inside +127 (0.5 ulp ~
        //   3.81e-6), returning 0.0 instead of ~-0.01156. Tile-wise 48-bit (out, out_lo)
        //   preserves the exact residual on the NAX fast path (need_exact_row == 0).
        let build_mixed_scalar_cancel = |nq: i32, past: i32| {
            let mut case = Int8Case::new(nq, past, 3037);
            case.scale = 0.0625;
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 16.0;
                    case.query_f32[off + 1] = 1.0;
                }
            }
            let last_tile_start = (past as usize) - 64;
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        // logit 0.0, v = +127
                        case.values[off] = 127;
                    } else if t == last_tile_start {
                        // logit 0.0, v = -127 (cancels t == 0)
                        case.values[off] = -127;
                    } else if t >= 64 && t < last_tile_start {
                        if t % 64 == 0 {
                            // logit -6.625, v = 0
                            case.keys[off] = -6;
                            case.keys[off + 1] = -10;
                        } else {
                            // logit -18.6875 (~ -26.96 * ln 2), v = -127
                            case.keys[off] = -18;
                            case.keys[off + 1] = -11;
                            case.values[off] = -127;
                        }
                    } else {
                        case.keys[off] = -127;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -127;
                }
            }
            let mid_tiles = ((past as usize) / 64 - 2) as f64;
            let w_mid = (-6.625f64).exp();
            let w_lo = (-18.6875f64).exp();
            let denom = 2.0 + mid_tiles * w_mid + (mid_tiles * 63.0) * w_lo;
            let expected_d0 = ((mid_tiles * 63.0) * w_lo * (-127.0) / denom) as f32;
            (case, expected_d0)
        };

        // Cross-check closed-form oracle against full reference_fp64() on past = 2048.
        {
            let (small_case, expected_d0) = build_mixed_scalar_cancel(1, 2048);
            let ref_out = small_case.reference_fp64();
            assert!(
                (ref_out[0] - expected_d0).abs() < 1e-6,
                "closed-form oracle mismatch: ref={} vs closed={}",
                ref_out[0],
                expected_d0
            );
        }

        for (label, nq, past, dec_parts, is_prefill) in [
            ("pv_scalar_cancel_dec_1part", 1, 32768, Some("1"), false),
            ("pv_scalar_cancel_dec_multipart", 1, 32768, None, false),
            ("pv_scalar_cancel_pref_32k", 16, 32768, None, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", dec_parts),
            ]);
            let (case, expected_d0) = build_mixed_scalar_cancel(nq, past);
            let mut expected = vec![0.0f32; (nq * INT8_HEADS * INT8_HEAD) as usize];
            for r in 0..nq as usize {
                for hi in 0..INT8_HEADS as usize {
                    expected[(r * INT8_HEADS as usize + hi) * d] = expected_d0;
                }
            }
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
            assert_matches_oracle(&actual, &expected, 1e-4, label);
            assert!(
                expected_d0 < -0.010 && actual[0] < -0.010,
                "{label}: tiny-weight PV residual lost (actual={}, expected={})",
                actual[0],
                expected_d0
            );
        }

        // Regime B: 100% pure NAX pv.run fast-path cancellation (new_bias == 0 and
        //   r_fp32 == false on EVERY single past tile):
        //   All tokens stay within [0.0, -18.0] (span 18.0 <= NAT_SPAN_64 = 44.36 -> bias == 0).
        //   - Tile 0: t = 0 at logit -5.5 (v = 0, anchors pk = -5.5), t = 1..63 at -12.0
        //     (p = exp(-6.5) = 1.5e-3 >= 2^-14 -> pure NAX pv.run).
        //   - Tile 1: t = 64 at logit 0.0 (v = +127, p = exp(5.5) = 244.69, out[0] = +31076,
        //     0.5 ulp = 9.77e-4), t = 65..127 at -8.0 (p = exp(-2.5) = 0.0821 >= 2^-14).
        //   - 509 middle tiles: ALL 64 tokens at logit -18.0 -> post_k = -18 shifts every
        //     token to pv_val = 0.9769 >= 2^-14 (pure NAX pv.run); two tokens per tile have
        //     v = -127 so each tile contributes -9.47e-4 < 0.5 ulp of out[0] (dropped to 0
        //     by naive FP32 inter-tile accumulation).
        //   - Last tile: t = 32704 at logit 0.0 (v = -127, cancels t = 64), rest at -8.0.
        //   - new_key: logit -8.0 (v = 0).
        let build_nax_pv_cancel = |nq: i32, past: i32| {
            let mut case = Int8Case::new(nq, past, 3041);
            case.scale = 0.0625;
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 16.0;
                    case.query_f32[off + 1] = 1.0;
                }
            }
            let last_tile_start = (past as usize) - 64;
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        // logit -5.5, v = 0 -> anchors pk = -5.5
                        case.keys[off] = -5;
                        case.keys[off + 1] = -8;
                    } else if t < 64 {
                        // logit -12.0, v = 0 -> pv_val = exp(-6.5) >= 2^-14
                        case.keys[off] = -12;
                    } else if t == 64 {
                        // logit 0.0, v = +127
                        case.values[off] = 127;
                    } else if t < 128 {
                        // logit -8.0, v = 0 -> pv_val = exp(-2.5) >= 2^-14
                        case.keys[off] = -8;
                    } else if t == last_tile_start {
                        // logit 0.0, v = -127 (cancels t == 64)
                        case.values[off] = -127;
                    } else if t > last_tile_start {
                        // logit -8.0, v = 0 -> pv_val = exp(-2.5) >= 2^-14
                        case.keys[off] = -8;
                    } else {
                        // Middle tiles: all 64 tokens at logit -18.0 -> post_k = -18 shifts
                        // every token to pv_val = 0.9769 >= 2^-14 (pure NAX pv.run).
                        case.keys[off] = -18;
                        if t % 64 < 2 {
                            case.values[off] = -127;
                        }
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -8;
                }
            }
            // Verify every single past tile stays strictly on the pure NAX pv.run branch:
            // new_bias == 0 (span <= NAT_SPAN_64) and every token's pv_val >= 2^-14.
            const NAT_SPAN_64: f64 = 44.3614195558365;
            const NAT_SHIFT_8: f64 = 8.0 * std::f64::consts::LN_2;
            const NAT_SHIFT_10: f64 = 10.0 * std::f64::consts::LN_2;
            let mut pk = f64::NEG_INFINITY;
            let mut true_max = f64::NEG_INFINITY;
            let mut min_pk = f64::INFINITY;
            for tile in 0..(past as usize / 64) {
                let mut row_max = f64::NEG_INFINITY;
                let mut row_min = f64::INFINITY;
                let mut tile_logits = [0.0f64; 64];
                for (col, slot) in tile_logits.iter_mut().enumerate() {
                    let t = tile * 64 + col;
                    let page = case.table[t / blk] as usize;
                    let off = ((page * blk + (t % blk)) * kv) * d;
                    let logit = f64::from(case.keys[off]) + f64::from(case.keys[off + 1]) * 0.0625;
                    *slot = logit;
                    row_max = row_max.max(logit);
                    row_min = row_min.min(logit);
                }
                true_max = true_max.max(row_max);
                min_pk = min_pk.min(row_min);
                assert!(
                    true_max - min_pk <= NAT_SPAN_64,
                    "Regime B tile {tile} tripped new_bias=80 (span={})",
                    true_max - min_pk
                );
                let new_pk = if !pk.is_finite() || (row_max - pk) > NAT_SHIFT_8 {
                    row_max
                } else {
                    pk
                };
                let shift_l2_int = if pk.is_finite() && (pk - row_max) > NAT_SHIFT_10 {
                    ((pk - row_max) * std::f64::consts::LOG2_E)
                        .min(64.0)
                        .floor() as i32
                } else {
                    0
                };
                for (col, &logit) in tile_logits.iter().enumerate() {
                    let raw_diff = (logit - new_pk) * std::f64::consts::LOG2_E;
                    let pv_val = (raw_diff + f64::from(shift_l2_int)).exp2();
                    assert!(
                        pv_val >= 6.103515625e-5,
                        "Regime B tile {tile} col {col} tripped scalar PV (pv_val={pv_val})"
                    );
                }
                pk = new_pk;
            }
            let mid_tiles = ((past as usize) / 64 - 3) as f64;
            let base_denom = 2.0
                + (-5.5f64).exp()
                + 63.0 * (-12.0f64).exp()
                + 126.0 * (-8.0f64).exp()
                + (mid_tiles * 64.0) * (-18.0f64).exp();
            let numer = (mid_tiles * 2.0) * (-18.0f64).exp() * (-127.0);
            let expected_per_row: Vec<f32> = (0..nq as usize)
                .map(|r| {
                    let denom = base_denom + ((r + 1) as f64) * (-8.0f64).exp();
                    (numer / denom) as f32
                })
                .collect();
            (case, expected_per_row)
        };

        // Cross-check Regime B closed-form oracle against full reference_fp64() on past = 2048.
        {
            let (small_case, expected_rows) = build_nax_pv_cancel(4, 2048);
            let ref_out = small_case.reference_fp64();
            for (r, &exp_d0) in expected_rows.iter().enumerate() {
                let actual_ref = ref_out[(r * INT8_HEADS as usize) * d];
                assert!(
                    (actual_ref - exp_d0).abs() < 1e-6,
                    "Regime B closed-form oracle mismatch at row {r}: ref={actual_ref} vs closed={exp_d0}"
                );
            }
        }

        for (label, nq, past, dec_parts, is_prefill) in [
            ("pv_nax_run_cancel_dec_1part", 1, 32768, Some("1"), false),
            ("pv_nax_run_cancel_dec_multipart", 1, 32768, None, false),
            ("pv_nax_run_cancel_pref_32k", 16, 32768, None, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", dec_parts),
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("0")),
            ]);
            let (case, expected_rows) = build_nax_pv_cancel(nq, past);
            let mut expected = vec![0.0f32; (nq * INT8_HEADS * INT8_HEAD) as usize];
            for r in 0..nq as usize {
                for hi in 0..INT8_HEADS as usize {
                    expected[(r * INT8_HEADS as usize + hi) * d] = expected_rows[r];
                }
            }
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
            // Direct on-GPU proof via hardware PV branch counters that EVERY tile executed
            // 2-pass NAX pv.run with zero scalar PV tiles and zero exact-overlay rows.
            let probe_arrays = case.build_arrays(&mut ctx);
            let parts = if is_prefill {
                1
            } else {
                int8_nax_decode_parts(case.past + case.nq, false)
            };
            let (probe_out, pv_stats) = probe_nax_pv_stats(
                &mut ctx,
                &probe_arrays,
                case.nq,
                case.scale,
                parts,
                true,
                is_prefill,
            );
            let expected_tiles = if is_prefill {
                let q_blocks = ((case.nq + 7) / 8) as u64;
                let tiles_per_qb = ((case.past + case.nq + 63) / 64) as u64;
                q_blocks * (INT8_KV_HEADS as u64) * tiles_per_qb
            } else {
                ((case.past + case.nq + 63) / 64) as u64 * (INT8_KV_HEADS as u64)
            };
            assert_eq!(
                pv_stats.need_exact_rows, 0,
                "{label}: expected zero exact-overlay rows on GPU (stats={pv_stats:?})"
            );
            assert_eq!(
                pv_stats.nax_1pass_tiles, 0,
                "{label}: expected zero 1-pass NAX PV tiles on GPU (stats={pv_stats:?})"
            );
            assert_eq!(
                pv_stats.scalar_tiles, 0,
                "{label}: expected zero scalar PV fallback tiles on GPU (stats={pv_stats:?})"
            );
            assert_eq!(
                pv_stats.nax_2pass_tiles, expected_tiles,
                "{label}: expected every tile to execute 2-pass NAX pv.run on GPU \
                 (stats={pv_stats:?}, expected={expected_tiles})"
            );
            assert_eq!(
                probe_out, actual,
                "{label}: pv_stats probe output diverged from production NAX output"
            );
            assert_matches_oracle(&actual, &expected, 2e-5, label);
            assert!(
                expected_rows[0] < -9.0e-4 && actual[0] < -9.0e-4,
                "{label}: pure NAX pv.run inter-tile residual lost (actual={}, expected={})",
                actual[0],
                expected_rows[0]
            );
        }

        // Regime C: high_vs boundary (0.004 single-pass half t_prob vs 0.005 2-pass t_prob_lo)
        //   verified against full reference_fp64() AND proved directly on GPU via FP16 prob
        //   quantization: with logits 0.0 (v=+127) and -24*2^-15 = -0.000732421875 (v=-127),
        //   single-pass pv.run rounds exp(-0.000732421875)=0.99926785 to half(0.99951172),
        //   producing ~1.24e-4 (vs true FP32 / 2-pass pv.run ~1.86e-4). Observing that exact
        //   shift proves GPU execution stayed on NAX pv.run rather than falling back to scalar PV.
        for (label, nq, past, is_prefill) in [
            ("pv_nax_branch_proof_dec", 1, 256, false),
            ("pv_nax_branch_proof_pref", 16, 2048, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("0")),
            ]);
            let run_branch_probe = |vs_val: f32| {
                let mut case = Int8Case::new(nq, past, 3047);
                case.scale = 0.0625;
                case.key_scales.fill(1.0);
                case.key_scales[1] = 0.5;
                case.value_scales.fill(vs_val);
                case.query_f32.fill(0.0);
                case.keys.fill(0);
                case.values.fill(0);
                case.new_key.fill(0);
                case.new_value.fill(0);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        let off = (hi * nq as usize + r) * d;
                        case.query_f32[off] = 16.0;
                        case.query_f32[off + 1] = 1.0 / 1024.0; // * 0.5 * 0.0625 = 2^-15 per k[1]
                    }
                }
                for t in 0..past as usize {
                    let page = case.table[t / blk] as usize;
                    let off_tok = t % blk;
                    for kh in 0..kv {
                        let off = ((page * blk + off_tok) * kv + kh) * d;
                        if t == 0 {
                            case.values[off] = 127;
                        } else if t == 1 {
                            case.keys[off + 1] = -24; // logit = -24 * 2^-15 = -0.000732421875
                            case.values[off] = -127;
                        } else {
                            case.keys[off] = -9; // pv_val = exp(-9) = 1.23e-4 >= 2^-14
                        }
                    }
                }
                for r in 0..nq as usize {
                    for kh in 0..kv {
                        case.new_key[(r * kv + kh) * d] = -9;
                    }
                }
                let expected = case.reference_fp64();
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                if !require_nax_or_skip(&ctx) {
                    return None;
                }
                let arrays = case.build_arrays(&mut ctx);
                let before = if is_prefill {
                    TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
                } else {
                    TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
                };
                let (out, scattered) = int8_attention(
                    &mut ctx,
                    &arrays,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    true,
                )
                .expect(label);
                let after = if is_prefill {
                    TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
                } else {
                    TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
                };
                assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
                assert!(scattered);
                let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
                assert_prescale_fast_path(
                    &mut ctx, &arrays, case.nq, case.scale, is_prefill, label,
                );
                let probe_arrays = case.build_arrays(&mut ctx);
                let (probe_out, pv_stats) = probe_nax_pv_stats(
                    &mut ctx,
                    &probe_arrays,
                    case.nq,
                    case.scale,
                    1,
                    true,
                    is_prefill,
                );
                let expected_tiles = if is_prefill {
                    let q_blocks = ((case.nq + 7) / 8) as u64;
                    let tiles_per_qb = ((case.past + case.nq + 63) / 64) as u64;
                    q_blocks * (INT8_KV_HEADS as u64) * tiles_per_qb
                } else {
                    ((case.past + case.nq + 63) / 64) as u64 * (INT8_KV_HEADS as u64)
                };
                assert_eq!(
                    pv_stats.need_exact_rows, 0,
                    "{label} (vs={vs_val}): expected zero exact-overlay rows ({pv_stats:?})"
                );
                assert_eq!(
                    pv_stats.scalar_tiles, 0,
                    "{label} (vs={vs_val}): expected zero scalar PV tiles ({pv_stats:?})"
                );
                if vs_val <= 0.0045 {
                    assert_eq!(
                        pv_stats.nax_1pass_tiles, expected_tiles,
                        "{label} (vs={vs_val}): expected 1-pass NAX pv.run ({pv_stats:?})"
                    );
                    assert_eq!(
                        pv_stats.nax_2pass_tiles, 0,
                        "{label} (vs={vs_val}): expected zero 2-pass NAX pv.run ({pv_stats:?})"
                    );
                } else {
                    assert_eq!(
                        pv_stats.nax_1pass_tiles, 0,
                        "{label} (vs={vs_val}): expected zero 1-pass NAX pv.run ({pv_stats:?})"
                    );
                    assert_eq!(
                        pv_stats.nax_2pass_tiles, expected_tiles,
                        "{label} (vs={vs_val}): expected 2-pass NAX pv.run ({pv_stats:?})"
                    );
                }
                assert_eq!(
                    probe_out, actual,
                    "{label} (vs={vs_val}): pv_stats probe output diverged"
                );
                Some((actual, expected))
            };
            let Some((act_004, exp_004)) = run_branch_probe(0.004) else {
                return;
            };
            let Some((act_005, exp_005)) = run_branch_probe(0.005) else {
                return;
            };
            assert_matches_oracle(&act_004, &exp_004, 1e-4, label);
            assert_matches_oracle(&act_005, &exp_005, 5e-6, label);
            // Single-pass pv.run (vs=0.004) uses half(p) -> ~2/3 of true FP64 value;
            // 2-pass pv.run (vs=0.005) uses t_prob_lo -> matches FP64 (~1.00x).
            let ratio_004 = act_004[0] / exp_004[0];
            let ratio_005 = (act_005[0] * (0.004 / 0.005)) / exp_004[0];
            assert!(
                ratio_004 < 0.75 && ratio_005 > 0.98,
                "{label}: expected single-pass half pv.run vs 2-pass t_prob_lo separation \
                 (act_004={}, exp_004={}, ratio_004={}, ratio_005={})",
                act_004[0],
                exp_004[0],
                ratio_004,
                ratio_005
            );
        }

        for (label, nq, past, vs_val, is_prefill) in [
            ("pv_vs_boundary_004_dec", 4, 512, 0.004f32, false),
            ("pv_vs_boundary_005_dec", 4, 512, 0.005f32, false),
            ("pv_vs_boundary_004_pref", 16, 2048, 0.004f32, true),
            ("pv_vs_boundary_005_pref", 16, 2048, 0.005f32, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ]);
            let mut case = Int8Case::new(nq, past, 3049);
            case.scale = 0.0625;
            case.key_scales.fill(0.125);
            case.value_scales.fill(vs_val);
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
            assert_matches_oracle(&actual, &expected, 5e-4, label);
        }
    }

    /// Regression for separating integer exponent bias (`new_bias = 80`, `bias_shift = -80`)
    /// from float log2 score differences before `exp2` in `dec_nax`, `pref_nax`, and
    /// `dec_reduce_any`:
    /// Adding `80.0f` before `exp2` rounds away a `2^-19` logit difference (since
    /// `1 ulp(80.0f) = 2^-17`), turning cancelling `+127 / -127` values with a third `-127`
    /// logit from `~+1.21e-4` into `0.0`.
    #[test]
    fn int8_nax_bias80_close_logit_difference_preserves_precision() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        // Helper: q[0]=16.0 (ks=1.0) -> 1.0 per k[0]; q[1]=2^-14 (ks=0.5) -> 2^-19 per k[1]
        // (exact 3-term prescale decomposition with zero quantization error).
        let make_base = |nq: i32, past: i32, seed: u64| {
            let mut case = Int8Case::new(nq, past, seed);
            case.scale = 0.0625;
            case.key_scales.fill(1.0);
            case.key_scales[1] = 0.5;
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 16.0;
                    case.query_f32[off + 1] = 1.0 / 16384.0;
                }
            }
            case
        };

        let run_case = |label: &str,
                        case: &Int8Case,
                        dec_parts: Option<&str>,
                        is_prefill: bool,
                        min_expected_abs: f32| {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", dec_parts),
            ]);
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return false;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
            assert_matches_oracle(&actual, &expected, 2e-5, label);
            assert!(
                expected[0].abs() >= min_expected_abs && actual[0].abs() >= min_expected_abs,
                "{label}: close-logit 2^-19 difference rounded away under bias=80 \
                 (actual={}, expected={})",
                actual[0],
                expected[0]
            );
            true
        };

        // Case 1: Same-tile bias == 80 (`pv_val` path) — logits 0.0 (+127), -2^-19 (-127), -127 (0).
        for (label, nq, past, dec_parts, is_prefill) in [
            ("bias80_same_tile_dec_1p", 1, 256, Some("1"), false),
            ("bias80_same_tile_dec_mp", 1, 511, Some("2"), false),
            ("bias80_same_tile_pref", 16, 2048, None, true),
        ] {
            let mut case = make_base(nq, past, 3061);
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.values[off] = 127;
                    } else if t == 1 {
                        case.keys[off + 1] = -1; // logit = -2^-19
                        case.values[off] = -127;
                    } else {
                        case.keys[off] = -127; // triggers new_bias = 80
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -127;
                }
            }
            if !run_case(label, &case, dec_parts, is_prefill, 1.0e-4) {
                return;
            }
        }

        // Case 2: Inter-tile transition old_bias=0 -> new_bias=80 with 2^-19 peak step (`pre`/`pre_k`).
        for (label, nq, past, dec_parts, is_prefill) in [
            ("bias80_tile_flip_dec_1p", 1, 256, Some("1"), false),
            ("bias80_tile_flip_pref", 16, 2048, None, true),
        ] {
            let mut case = make_base(nq, past, 3067);
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        // Tile 0 stays unbiased (span 30 <= NAT_SPAN_64), pk = -2^-19
                        case.keys[off + 1] = -1;
                        case.values[off] = -127;
                    } else if t < 64 {
                        case.keys[off] = -30;
                    } else if t == 64 {
                        // Tile 1 raises peak by +2^-19 AND flips new_bias = 80 via t >= 65
                        case.values[off] = 127;
                    } else {
                        case.keys[off] = -127;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -127;
                }
            }
            if !run_case(label, &case, dec_parts, is_prefill, 1.0e-4) {
                return;
            }
        }

        // Case 3: Cross-partition `dec_reduce_any` where Partition 0 is biased (bias=80,
        //   mx = -2^-19, v = -127) and Partition 1 is unbiased (mx = 0.0, v = +127).
        //   past = 511, nq = 1, parts = 2 -> total = 512 -> 2 pages -> part_stride = 256,
        //   putting t = 0 strictly in Partition 0 and t = 256 strictly in Partition 1.
        {
            let mut case = make_base(1, 511, 3079);
            let stride = int8_nax_decode_part_stride(case.past, case.nq, 2);
            assert_eq!(
                stride, 256,
                "expected part_stride=256 so t=0 is in Partition 0 and t=256 is in Partition 1"
            );
            assert_eq!(
                256 / stride,
                1,
                "t=256 must be in Partition 1 (stride={stride})"
            );
            for t in 0..511usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.keys[off + 1] = -1; // Partition 0 peak = -2^-19
                        case.values[off] = -127;
                    } else if t < 256 {
                        case.keys[off] = -127; // Partition 0 biased (bias=80)
                    } else if t == 256 {
                        case.values[off] = 127; // Partition 1 peak = 0.0
                    } else {
                        case.keys[off] = -30; // Partition 1 unbiased
                    }
                }
            }
            for kh in 0..kv {
                case.new_key[kh * d] = -30;
            }
            let _ = run_case("bias80_cross_part_reduce", &case, Some("2"), false, 1.0e-4);
        }
    }

    /// Regression for preserving 48-bit `(partials, partials_lo)` and `(sums, sums_lo)` across
    /// decode partition boundaries into `ort_mlx_int8_dec_reduce_any`:
    /// Partition 0 holds `+127` (logit `0.0`) plus `-127 * exp(-18)` (`< 0.5 ulp(127.0)`),
    /// and Partition 1 cancels `+127` with `-127` (logit `0.0`). Collapsing `out + out_lo`
    /// before `dec_reduce_any` returns `0.0` instead of `~-9.67e-7`.
    #[test]
    fn int8_nax_decode_cross_partition_pv_cancellation_matches_oracle() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        for (label, bg_key, large_cluster) in [
            ("dec_xpart_cancel_fast_exact_1tok", -40i8, false),
            ("dec_xpart_cancel_biased_1tok", -127i8, false),
            ("dec_xpart_cancel_fast_cluster", -40i8, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
            ]);
            // past = 511, nq = 1, parts = 2 -> total = 512 -> 2 pages -> part_stride = 256:
            // Partition 0 owns [0, 256) and Partition 1 owns [256, 512).
            let mut case = Int8Case::new(1, 511, 3083);
            let stride = int8_nax_decode_part_stride(case.past, case.nq, 2);
            assert_eq!(stride, 256, "{label}: expected part_stride=256");
            assert_eq!(191 / stride, 0, "{label}: t=191 must be in Partition 0");
            assert_eq!(256 / stride, 1, "{label}: t=256 must be in Partition 1");
            assert_eq!(319 / stride, 1, "{label}: t=319 must be in Partition 1");
            case.scale = 0.0625;
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                case.query_f32[hi * d] = 16.0;
            }
            for t in 0..511usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if !large_cluster {
                        if t == 0 {
                            case.values[off] = 127;
                        } else if t == 1 {
                            case.keys[off] = -18;
                            case.values[off] = -127;
                        } else if t == 256 {
                            case.values[off] = -127;
                        } else {
                            case.keys[off] = bg_key;
                        }
                    } else if t < 64 {
                        // Partition 0 dominant sum: 64 * 127 = +8128 (0.5 ulp = 2.44e-4)
                        case.values[off] = 127;
                    } else if t < 192 {
                        // 128 tiny tokens each -127 * exp(-14) = -1.056e-4 < 0.5 ulp(8128)
                        case.keys[off] = -14;
                        case.values[off] = -127;
                    } else if (256..320).contains(&t) {
                        // Partition 1 cancels +8128 with -8128
                        case.values[off] = -127;
                    } else {
                        case.keys[off] = bg_key;
                    }
                }
            }
            for kh in 0..kv {
                case.new_key[kh * d] = bg_key;
            }
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            let after = TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get);
            assert_eq!(after, before + 1, "{label}: expected NAX decode dispatch");
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, false, label);
            assert_matches_oracle(&actual, &expected, 2e-6, label);
            let min_neg = if large_cluster { -9.0e-5 } else { -8.0e-7 };
            assert!(
                expected[0] < min_neg && actual[0] < min_neg,
                "{label}: cross-partition out_lo lost (actual={}, expected={})",
                actual[0],
                expected[0]
            );
        }
    }

    /// Regression for sub-FP32 close-logit residual (`delta = -2^-25`) in Fast NAX mode across
    /// `dec_nax` (2-pass NAX `pv.run`, partial-tile scalar PV, biased same-tile & inter-tile),
    /// `dec_reduce_any` (cross-partition unbiased & biased), and `pref_nax` (pure 2-pass NAX
    /// `pv.run` & biased inter-tile).
    ///
    /// FP32 `exp2(-2^-25 * LOG2E)` rounds to `1.0f`, cancelling `+127` and `-127` to exact `0.0`
    /// even though `vs = 1.0` (within Fast NAX `max_vs <= 1.0`, `need_exact_row == 0`) produces a
    /// true FP16 output of `~1.8e-6` (~30 FP16 ULPs above `0.0`). Splitting `exp(d)` into
    /// double-float `(p_hi, p_lo)` preserves the exact `-2^-25` tail on the Fast NAX path.
    #[test]
    fn int8_nax_close_logit_2m25_residual_matches_oracle() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let blk = INT8_BLOCK as usize;

        let make_base = |nq: i32, past: i32, seed: u64| {
            let mut case = Int8Case::new(nq, past, seed);
            case.scale = 0.0625;
            case.key_scales.fill(1.0);
            case.key_scales[1] = 1.0 / 128.0; // 2^-7
            case.value_scales.fill(1.0); // max_vs <= 1.0 -> stays on Fast NAX path (`need_exact_row == 0`)
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 16.0; // * 1.0 * 0.0625 = 1.0 per k[0]
                    // 2^-14 is exact in FP16; * 2^-7 * 2^-4 = 2^-25 per k[1]
                    case.query_f32[off + 1] = 1.0 / 16384.0;
                }
            }
            case
        };

        let run_case = |label: &str,
                        case: &Int8Case,
                        dec_parts: Option<&str>,
                        scatter_inplace: bool,
                        is_prefill: bool,
                        expect_pure_nax_2pass: bool,
                        expect_nonzero_scalar: bool|
         -> bool {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", dec_parts),
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("0")),
            ]);
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return false;
            }
            let arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                scatter_inplace,
            )
            .expect(label);
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
            assert_eq!(scattered, scatter_inplace);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);

            let probe_arrays = case.build_arrays(&mut ctx);
            let parts = if is_prefill {
                1
            } else {
                int8_nax_decode_parts(case.past + case.nq, false)
            };
            let (probe_out, pv_stats) = probe_nax_pv_stats(
                &mut ctx,
                &probe_arrays,
                case.nq,
                case.scale,
                parts,
                scatter_inplace,
                is_prefill,
            );
            assert_eq!(
                pv_stats.need_exact_rows, 0,
                "{label}: expected Fast NAX path (need_exact_rows == 0, got {pv_stats:?})"
            );
            assert_eq!(
                pv_stats.nax_1pass_tiles, 0,
                "{label}: expected zero 1-pass tiles at vs=1.0 ({pv_stats:?})"
            );
            if expect_pure_nax_2pass {
                assert_eq!(
                    pv_stats.scalar_tiles, 0,
                    "{label}: expected pure 2-pass NAX pv.run ({pv_stats:?})"
                );
                assert!(
                    pv_stats.nax_2pass_tiles > 0,
                    "{label}: expected positive 2-pass NAX tiles ({pv_stats:?})"
                );
            }
            if expect_nonzero_scalar {
                assert!(
                    pv_stats.scalar_tiles > 0,
                    "{label}: expected scalar PV tiles ({pv_stats:?})"
                );
            }
            assert_eq!(
                probe_out, actual,
                "{label}: pv_stats probe output diverged from production output"
            );
            assert_matches_oracle(&actual, &expected, 1e-7, label);
            assert!(
                expected[0] > 1.5e-6 && actual[0] > 1.5e-6,
                "{label}: -2^-25 close-logit residual lost (actual={}, expected={})",
                actual[0],
                expected[0]
            );
            true
        };

        // 1. Decode 1-part pure 2-pass NAX pv.run (`scatter_inplace = true`, bg -9 -> pv >= 2^-14).
        {
            let mut case = make_base(1, 255, 3089);
            for t in 0..255usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.values[off] = 127;
                    } else if t == 1 {
                        case.keys[off + 1] = -1; // logit = -2^-25
                        case.values[off] = -127;
                    } else {
                        case.keys[off] = -9;
                    }
                }
            }
            for kh in 0..kv {
                case.new_key[kh * d] = -9;
            }
            if !run_case(
                "close2m25_dec_nax_2pass",
                &case,
                Some("1"),
                true,
                false,
                true,
                false,
            ) {
                return;
            }
        }

        // 2. Decode partial-tile scalar PV (`scatter_inplace = false`, new_key at t = 255 carries -2^-25).
        {
            let mut case = make_base(1, 255, 3109);
            for t in 0..255usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 254 {
                        case.values[off] = 127;
                    } else {
                        case.keys[off] = -9;
                    }
                }
            }
            for kh in 0..kv {
                case.new_key[kh * d + 1] = -1; // logit = -2^-25 in partial tail tile
                case.new_value[kh * d] = -127;
            }
            if !run_case(
                "close2m25_dec_partial_scalar",
                &case,
                Some("1"),
                false,
                false,
                false,
                true,
            ) {
                return;
            }
        }

        // 3. Decode & Prefill biased (`new_bias = 80`) inter-tile (`carry_lo_tg`) and same-tile (`sp_tg.fprob.lo`).
        for (label, nq, past, dec_parts, is_prefill, same_tile) in [
            (
                "close2m25_dec_biased_intertile",
                1,
                255,
                Some("1"),
                false,
                false,
            ),
            (
                "close2m25_pref_biased_intertile",
                16,
                2048,
                None,
                true,
                false,
            ),
            (
                "close2m25_dec_biased_sametile",
                1,
                255,
                Some("1"),
                false,
                true,
            ),
            ("close2m25_pref_biased_sametile", 16, 2048, None, true, true),
        ] {
            let mut case = make_base(nq, past, 3119);
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if same_tile {
                        if t == 0 {
                            case.values[off] = 127; // Tile 0 peak = 0.0, bias = 80
                        } else if t == 1 {
                            case.keys[off + 1] = -1; // Tile 0 sp_tg.fprob.lo carries -2^-25 * 2^80
                            case.values[off] = -127;
                        } else {
                            case.keys[off] = -127;
                        }
                    } else if t == 0 {
                        case.keys[off + 1] = -1; // Tile 0 peak = -2^-25 (unbiased)
                        case.values[off] = -127;
                    } else if t < 64 {
                        case.keys[off] = -9;
                    } else if t == 64 {
                        case.values[off] = 127; // Tile 1 peak = 0.0 & flips bias = 80
                    } else {
                        case.keys[off] = -127;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -127;
                }
            }
            if !run_case(label, &case, dec_parts, true, is_prefill, false, true) {
                return;
            }
        }

        // 4. Decode cross-partition `dec_reduce_any` (unbiased & biased Partition 0 -> `fac_lo_tg`).
        for (label, p0_bg, expect_pure_nax, expect_scalar) in [
            ("close2m25_dec_xpart_unbiased", -9i8, true, false),
            ("close2m25_dec_xpart_biased", -127i8, false, true),
        ] {
            let mut case = make_base(1, 511, 3121);
            let stride = int8_nax_decode_part_stride(case.past, case.nq, 2);
            assert_eq!(stride, 256, "{label}: expected part_stride=256");
            assert_eq!(256 / stride, 1, "{label}: t=256 must be in Partition 1");
            for t in 0..511usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.keys[off + 1] = -1; // Partition 0 peak = -2^-25
                        case.values[off] = -127;
                    } else if t < 256 {
                        case.keys[off] = p0_bg;
                    } else if t == 256 {
                        case.values[off] = 127; // Partition 1 peak = 0.0
                    } else {
                        case.keys[off] = -9;
                    }
                }
            }
            for kh in 0..kv {
                case.new_key[kh * d] = -9;
            }
            if !run_case(
                label,
                &case,
                Some("2"),
                true,
                false,
                expect_pure_nax,
                expect_scalar,
            ) {
                return;
            }
        }

        // 5. Prefill pure 2-pass NAX `pv.run` (`nq = 16, past = 2048, scatter_inplace = true`).
        {
            let mut case = make_base(16, 2048, 3137);
            for t in 0..2048usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == 0 {
                        case.values[off] = 127;
                    } else if t == 1 {
                        case.keys[off + 1] = -1; // logit = -2^-25
                        case.values[off] = -127;
                    } else {
                        case.keys[off] = -9;
                    }
                }
            }
            for r in 0..16usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -9;
                }
            }
            let _ = run_case(
                "close2m25_pref_nax_2pass",
                &case,
                None,
                true,
                true,
                true,
                false,
            );
        }
    }

    #[test]
    fn int8_nax_qwen_scale_regime_matches_fp64_oracle() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        for (label, nq, past, seed) in [
            ("qwen_regime_dec_1", 1, 520, 2001),
            ("qwen_regime_dec_8", 8, 1040, 2002),
            ("qwen_regime_pref_16", 16, 2048, 2003),
            ("qwen_regime_pref_52", 52, 2048, 2004),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, seed);
            // Match measured Qwen3.8-27B INT8 KV scale regime:
            // key_scales in [0.0003, 0.18] (per-head ratio <= 600 < 1024),
            // value_scales in [0.007, 0.91] (<= 1.0).
            for kh in 0..kv {
                for c in 0..d {
                    let t = (c as f32) / ((d - 1) as f32);
                    case.key_scales[kh * d + c] = 0.0003 + 0.1797 * t * t;
                    case.value_scales[kh * d + c] = 0.007 + 0.903 * (1.0 - t);
                }
            }
            let arrays = case.build_arrays(&mut ctx);
            let dec_before = TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get);
            let pref_before = TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            assert!(scattered, "{label}: expected Metal 4 NAX in-place scatter");
            if nq > 8 {
                assert_eq!(
                    TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get),
                    pref_before + 1,
                    "{label}: expected NAX prefill dispatch"
                );
            } else {
                assert_eq!(
                    TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get),
                    dec_before + 1,
                    "{label}: expected NAX decode dispatch"
                );
            }
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp64();
            assert_matches_oracle(&actual, &expected, 2.5e-2, label);
            verify_inplace_scatter(&case, arrays[1], arrays[2]);
        }
    }

    fn probe_nax_fast(
        ctx: &mut TranslationContext,
        arrays: &[mlx::mlx_array; 9],
        nq: i32,
        scale: f32,
        partitions: i32,
        scatter_inplace: bool,
        is_prefill: bool,
    ) -> (Vec<f32>, usize) {
        let inputs = prepare_nax_inputs(ctx, arrays, scatter_inplace).expect("prepare_nax_inputs");
        let mut out_arr = unsafe { mlx::mlx_array_new() };
        let mut need_exact = unsafe { mlx::mlx_array_new() };
        let mut err = [0 as std::ffi::c_char; 512];
        let rc = unsafe {
            onnxrt_mlx_int8_nax_fast_probe(
                &mut out_arr,
                &mut need_exact,
                inputs.as_ptr(),
                scale,
                partitions,
                i32::from(scatter_inplace),
                i32::from(is_prefill),
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc,
            0,
            "onnxrt_mlx_int8_nax_fast_probe failed: {}",
            c_error_string(&err)
        );
        let out_f32 = ctx
            .astype(out_arr, mlx::mlx_dtype__MLX_FLOAT32)
            .expect("cast fast out f32");
        let out_c = ctx.contiguous(out_f32).expect("contiguous fast out");
        let ne_c = ctx
            .contiguous(need_exact)
            .expect("contiguous fast need_exact");
        let mut vec = VectorArray::new();
        vec.append(out_c);
        vec.append(ne_c);
        mlx_wrap::eval(&vec).expect("eval fast probe");

        let out_len = (nq * INT8_HEADS * INT8_HEAD) as usize;
        let out_ptr = unsafe { mlx::mlx_array_data_float32(out_c) };
        assert!(!out_ptr.is_null());
        let out_vec = unsafe { std::slice::from_raw_parts(out_ptr, out_len) }.to_vec();

        let ne_ptr = unsafe { mlx::mlx_array_data_uint8(ne_c) };
        assert!(!ne_ptr.is_null());
        let ne_raw = unsafe { std::slice::from_raw_parts(ne_ptr, (INT8_HEADS * nq) as usize) };
        let need_exact_rows = ne_raw.iter().filter(|&&f| f != 0).count();

        unsafe {
            mlx::mlx_array_free(out_arr);
            mlx::mlx_array_free(need_exact);
        }
        (out_vec, need_exact_rows)
    }

    #[derive(Debug, Default, Clone, Copy)]
    struct FastTileStats {
        total_tiles: u64,
        qk2_tiles: u64,
        pv2_tiles: u64,
    }

    fn probe_nax_fast_stats(
        ctx: &mut TranslationContext,
        arrays: &[mlx::mlx_array; 9],
        nq: i32,
        scale: f32,
        partitions: i32,
        scatter_inplace: bool,
        is_prefill: bool,
    ) -> (Vec<f32>, usize, FastTileStats) {
        let inputs = prepare_nax_inputs(ctx, arrays, scatter_inplace).expect("prepare_nax_inputs");
        let mut out_arr = unsafe { mlx::mlx_array_new() };
        let mut need_exact = unsafe { mlx::mlx_array_new() };
        let mut fast_stats = unsafe { mlx::mlx_array_new() };
        let mut err = [0 as std::ffi::c_char; 512];
        let rc = unsafe {
            onnxrt_mlx_int8_nax_fast_stats_probe(
                &mut out_arr,
                &mut need_exact,
                &mut fast_stats,
                inputs.as_ptr(),
                scale,
                partitions,
                i32::from(scatter_inplace),
                i32::from(is_prefill),
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc,
            0,
            "onnxrt_mlx_int8_nax_fast_stats_probe failed: {}",
            c_error_string(&err)
        );
        let out_f32 = ctx
            .astype(out_arr, mlx::mlx_dtype__MLX_FLOAT32)
            .expect("cast fast stats out f32");
        let out_c = ctx.contiguous(out_f32).expect("contiguous fast stats out");
        let ne_c = ctx
            .contiguous(need_exact)
            .expect("contiguous fast stats need_exact");
        let st_c = ctx
            .contiguous(fast_stats)
            .expect("contiguous fast stats counters");
        let mut vec = VectorArray::new();
        vec.append(out_c);
        vec.append(ne_c);
        vec.append(st_c);
        mlx_wrap::eval(&vec).expect("eval fast stats probe");

        let out_len = (nq * INT8_HEADS * INT8_HEAD) as usize;
        let out_ptr = unsafe { mlx::mlx_array_data_float32(out_c) };
        assert!(!out_ptr.is_null());
        let out_vec = unsafe { std::slice::from_raw_parts(out_ptr, out_len) }.to_vec();

        let ne_ptr = unsafe { mlx::mlx_array_data_uint8(ne_c) };
        assert!(!ne_ptr.is_null());
        let ne_raw = unsafe { std::slice::from_raw_parts(ne_ptr, (INT8_HEADS * nq) as usize) };
        let need_exact_rows = ne_raw.iter().filter(|&&f| f != 0).count();

        let st_len = unsafe { mlx::mlx_array_size(st_c) };
        assert_eq!(st_len % 3, 0, "fast_stats length must be a multiple of 3");
        let st_ptr = unsafe { mlx::mlx_array_data_uint32(st_c) };
        assert!(!st_ptr.is_null());
        let st_raw = unsafe { std::slice::from_raw_parts(st_ptr, st_len) };
        let (chunks, remainder) = st_raw.as_chunks::<3>();
        assert!(
            remainder.is_empty(),
            "fast_stats length must be a multiple of 3"
        );
        let mut stats = FastTileStats::default();
        for &[total, qk2, pv2] in chunks {
            stats.total_tiles += u64::from(total);
            stats.qk2_tiles += u64::from(qk2);
            stats.pv2_tiles += u64::from(pv2);
        }

        unsafe {
            mlx::mlx_array_free(out_arr);
            mlx::mlx_array_free(need_exact);
            mlx::mlx_array_free(fast_stats);
        }
        (out_vec, need_exact_rows, stats)
    }

    #[test]
    fn int8_nax_fast_env_toggle_and_decode_parts() {
        // Default (unset session option and unset env): single-pass fast path is ON.
        {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", None),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
            ]);
            let fast = super::int8_nax_fast_enabled(None);
            assert!(fast);
            assert_eq!(Int8NaxScaleMode::Fast.pv_mode_arg(fast), 3);
            assert_eq!(Int8NaxScaleMode::ExactPv.pv_mode_arg(fast), 1);
            assert_eq!(Int8NaxScaleMode::FastConditional.pv_mode_arg(fast), 3);
            assert_eq!(int8_nax_decode_parts(1024, fast), 5);
            assert_eq!(int8_nax_decode_parts(10240, fast), 10);
            assert_eq!(int8_nax_decode_parts(10241, fast), 20);
            assert_eq!(int8_nax_decode_parts(163840, fast), 20);
            assert_eq!(int8_nax_decode_parts(163841, fast), 40);
        }
        // Explicit falsy env disables fast path when no session override is set.
        for falsy in ["0", "false", "FALSE", "off", "no"] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some(falsy)),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
            ]);
            let fast = super::int8_nax_fast_enabled(None);
            assert!(!fast, "expected falsy env {falsy:?} to disable fast path");
            assert_eq!(Int8NaxScaleMode::Fast.pv_mode_arg(fast), 0);
            assert_eq!(Int8NaxScaleMode::ExactPv.pv_mode_arg(fast), 1);
            assert_eq!(Int8NaxScaleMode::FastConditional.pv_mode_arg(fast), 2);
            assert_eq!(int8_nax_decode_parts(1024, fast), 5);
            assert_eq!(int8_nax_decode_parts(16384, fast), 10);
            assert_eq!(int8_nax_decode_parts(32768, fast), 10);
            assert_eq!(int8_nax_decode_parts(32769, fast), 20);
            // Session option `ep.mlx.int8_nax_fast=1` overrides falsy env.
            assert!(super::int8_nax_fast_enabled(Some(true)));
        }
        for truthy in ["1", "true", "TRUE", "yes", "YES"] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some(truthy)),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
            ]);
            let fast = super::int8_nax_fast_enabled(None);
            assert!(fast);
            assert_eq!(Int8NaxScaleMode::Fast.pv_mode_arg(fast), 3);
            assert_eq!(Int8NaxScaleMode::ExactPv.pv_mode_arg(fast), 1);
            assert_eq!(Int8NaxScaleMode::FastConditional.pv_mode_arg(fast), 3);
            // Session option `ep.mlx.int8_nax_fast=0` overrides truthy env.
            assert!(!super::int8_nax_fast_enabled(Some(false)));
        }
    }

    #[test]
    fn int8_nax_fast_prescale_qk_output_error_counterexamples() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("1")),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let kv = INT8_KV_HEADS as usize;
        let h = INT8_HEADS as usize;
        let d = INT8_HEAD as usize;

        // Case 1: Copilot counterexample — ks=1.0, vs=1.0, q=256.0 with a cancelling K pair
        // where FP16 prescale QK rounding alone shifts logits and flips softmax weights.
        for &(label, nq, is_prefill) in &[
            ("fast_qk_err_copilot_dec1", 1, false),
            ("fast_qk_err_copilot_dec8", 8, false),
            ("fast_qk_err_copilot_pref16", 16, true),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, 256, 7101);
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for qh in 0..h {
                for qi in 0..nq as usize {
                    case.query_f32[(qh * nq as usize + qi) * d] = 256.0;
                    case.query_f32[(qh * nq as usize + qi) * d + 1] = 0.25;
                }
            }
            for kh in 0..kv {
                let p0 = case.table[0] as usize;
                // Token 0: k = (+1, +2), v = +127
                case.keys[((p0 * INT8_BLOCK as usize) * kv + kh) * d] = 1;
                case.keys[((p0 * INT8_BLOCK as usize) * kv + kh) * d + 1] = 2;
                case.values[((p0 * INT8_BLOCK as usize) * kv + kh) * d] = 127;
                // Token 1: k = (-1, -2), v = -127
                case.keys[((p0 * INT8_BLOCK as usize + 1) * kv + kh) * d] = -1;
                case.keys[((p0 * INT8_BLOCK as usize + 1) * kv + kh) * d + 1] = -2;
                case.values[((p0 * INT8_BLOCK as usize + 1) * kv + kh) * d] = -127;
            }
            let arrays = case.build_arrays(&mut ctx);
            // Verify fast prescale probe flags every row.
            let mut row_scale = unsafe { mlx::mlx_array_new() };
            let mut prescale_ne = unsafe { mlx::mlx_array_new() };
            let mut err = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                onnxrt_mlx_int8_nax_prescale_probe_fast(
                    &mut row_scale,
                    &mut prescale_ne,
                    arrays[0],
                    arrays[7],
                    arrays[8],
                    case.scale,
                    i32::from(is_prefill),
                    ctx.stream(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(
                rc,
                0,
                "{label}: prescale probe failed: {}",
                c_error_string(&err)
            );
            let ne_c = ctx.contiguous(prescale_ne).expect("contiguous");
            let mut v = VectorArray::new();
            v.append(ne_c);
            mlx_wrap::eval(&v).expect("eval prescale");
            let ne_raw = unsafe {
                std::slice::from_raw_parts(mlx::mlx_array_data_uint8(ne_c), h * nq as usize)
            };
            assert!(
                ne_raw.iter().all(|&f| f != 0),
                "{label}: expected fast prescale guard to flag all rows"
            );
            unsafe {
                mlx::mlx_array_free(row_scale);
                mlx::mlx_array_free(prescale_ne);
            }

            let (actual, need_exact_rows) =
                probe_nax_fast(&mut ctx, &arrays, case.nq, case.scale, 1, false, is_prefill);
            assert_eq!(
                need_exact_rows,
                h * nq as usize,
                "{label}: expected all rows routed to exact DF overlay"
            );
            let expected = case.reference_fp64();
            assert_matches_oracle(&actual, &expected, 2.5e-2, label);
        }

        // Case 2: Adversarial 1-plane FP16 Q*key_scales rounding (`qk_err_bound > 0.15f`)
        // with `l1_score_bound <= 2048` and `vs_hi <= 1.0`, proving the QK rounding guard
        // itself routes to exact DF even when L1 and scale bounds pass.
        for &(label, nq, is_prefill) in &[
            ("fast_qk_err_rounding_dec1", 1, false),
            ("fast_qk_err_rounding_pref16", 16, true),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, 256, 7103);
            // vals[c] = q * ks = 0.75024414 -> amax_p2 = 0.5, vals[c] * inv_amax_p2 = 1.50048828125
            // (exact half-ULP of half in [1, 2), rounding to 1.5000): per-channel err = 2^-12,
            // so qk_err_bound = 128 * (1/16) * 256 * 2^-12 = 0.50 > 0.15 while
            // l1_score_bound = 128 * (1/16) * 256 * 0.75024414 ≈ 1536.5 <= 2048.
            case.key_scales.fill(0.750_244_14);
            case.value_scales.fill(0.5);
            case.query_f32.fill(1.0);
            let arrays = case.build_arrays(&mut ctx);
            let (actual, need_exact_rows) =
                probe_nax_fast(&mut ctx, &arrays, case.nq, case.scale, 1, false, is_prefill);
            assert_eq!(
                need_exact_rows, 0,
                "{label}: adaptive 2-plane QK must handle half-ULP rounding directly on fast NAX"
            );
            let expected = case.reference_fp64();
            assert_matches_oracle(&actual, &expected, 2.5e-2, label);
        }

        // Case 3: Layer-63 high value-scale envelope (vs=0.913, ks=[0.001, 0.1], q*4.0):
        // With the tightened per-channel PV guard (p_err_d > 5e-3 && > 5% |out_d|), any row with
        // a near-zero high-vs channel falls back to exact DF rather than allowing >5e-3 per-channel
        // cancellation loss, so both FAST=1 and FAST=0 match the FP64 oracle tightly.
        let make_layer63_case = |nq: i32| {
            let mut case = Int8Case::new(nq, 256, 7102);
            for kh in 0..kv {
                for c in 0..d {
                    case.key_scales[kh * d + c] = if c < d / 2 { 0.001 } else { 0.1 };
                    case.value_scales[kh * d + c] = 0.913;
                }
            }
            for x in &mut case.query_f32 {
                *x *= 4.0;
            }
            case
        };
        for &(label, nq, is_prefill) in &[
            ("fast_qk_err_layer63_dec1", 1, false),
            ("fast_qk_err_layer63_pref16", 16, true),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let case = make_layer63_case(nq);
            let expected = case.reference_fp64();
            let max_expected = expected.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let arrays = case.build_arrays(&mut ctx);
            let (actual, _need_exact_rows) =
                probe_nax_fast(&mut ctx, &arrays, case.nq, case.scale, 1, false, is_prefill);
            assert_matches_oracle(&actual, &expected, 2.5e-2 + 5e-3 * max_expected, label);
        }
        drop(_guard);
        let _default_guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ]);
        for &(label, nq) in &[
            ("default_qk_err_layer63_dec1", 1),
            ("default_qk_err_layer63_pref16", 16),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let case = make_layer63_case(nq);
            let expected = case.reference_fp64();
            let arrays = case.build_arrays(&mut ctx);
            let (out_def, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect(label);
            let actual_def = eval_output_row_major_f32(&mut ctx, out_def, case.nq);
            assert_matches_oracle(&actual_def, &expected, 2.5e-2, label);
        }
    }

    #[test]
    fn int8_nax_fast_tail_underflow_32k_matches_fp64_oracle() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let kv = INT8_KV_HEADS as usize;
        let h = INT8_HEADS as usize;
        let d = INT8_HEAD as usize;

        // 1 peak token at logit 0 (v=0) + 32767 tail tokens at log2 = -35.03 (below the
        // PROB_SHIFT=10 FP16 round-to-zero threshold of -35.0 so every tail probability
        // flushes to 0h) with vs=1.0 (<= 1.0, so prescale does NOT flag).
        // For 1-part decode and prefill, all 32767 tail tokens share peak=0 ->
        // u_err = 127 * 1.0 * 32767 * exp2(-35.03) ≈ 1.19e-4 > 1e-4 triggers post-PV
        // `partial_underflow` / `underflow_tg`. For 16-part decode, partitions 1..15 keep
        // their own peak=-35.03 and reweight in FP32, so u_err is only 7.4e-6 (already exact).
        for &(label, nq, parts, is_prefill, expect_flag) in &[
            ("fast_underflow_32k_dec1_p1", 1, 1, false, true),
            ("fast_underflow_32k_dec1_p16", 1, 16, false, false),
            ("fast_underflow_32k_pref16", 16, 1, true, true),
        ] {
            let past = 32768 - nq;
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 7201);
            case.key_scales.fill(1.0 / 16.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            // Score = q[0] * ks[0] * k[0] * scale. With scale = 1/16, ks = 1/16, q[0] = 48.5625
            // (exact in FP16): k[0] = 0 -> score = 0; k[0] = -128 -> score = -24.28125 (ln),
            // i.e. -35.0304 in log2 (below PROB_SHIFT=10 FP16 round-to-zero cutoff -35.0).
            for qh in 0..h {
                for qi in 0..nq as usize {
                    case.query_f32[(qh * nq as usize + qi) * d] = 48.5625;
                }
            }
            for t in 0..past as usize {
                let page = case.table[t / INT8_BLOCK as usize] as usize;
                let off = t % INT8_BLOCK as usize;
                for kh in 0..kv {
                    let base = ((page * INT8_BLOCK as usize + off) * kv + kh) * d;
                    if t == 0 {
                        case.keys[base] = 0;
                        case.values[base] = 0;
                    } else {
                        case.keys[base] = -128;
                        case.values[base] = 127;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let base = (r * kv + kh) * d;
                    case.new_key[base] = -128;
                    case.new_value[base] = 127;
                }
            }
            let arrays = case.build_arrays(&mut ctx);
            // Confirm prescale leaves all rows unflagged so the post-PV underflow guard is tested.
            let mut row_scale = unsafe { mlx::mlx_array_new() };
            let mut prescale_ne = unsafe { mlx::mlx_array_new() };
            let mut err = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                onnxrt_mlx_int8_nax_prescale_probe_fast(
                    &mut row_scale,
                    &mut prescale_ne,
                    arrays[0],
                    arrays[7],
                    arrays[8],
                    case.scale,
                    i32::from(is_prefill),
                    ctx.stream(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(
                rc,
                0,
                "{label}: prescale probe failed: {}",
                c_error_string(&err)
            );
            let ne_c = ctx.contiguous(prescale_ne).expect("contiguous");
            let mut v = VectorArray::new();
            v.append(ne_c);
            mlx_wrap::eval(&v).expect("eval prescale");
            let ne_raw = unsafe {
                std::slice::from_raw_parts(mlx::mlx_array_data_uint8(ne_c), h * nq as usize)
            };
            assert!(
                ne_raw.iter().all(|&f| f == 0),
                "{label}: prescale must leave vs=1.0 rows unflagged to exercise post-PV underflow"
            );
            unsafe {
                mlx::mlx_array_free(row_scale);
                mlx::mlx_array_free(prescale_ne);
            }

            let (actual, need_exact_rows) = probe_nax_fast(
                &mut ctx, &arrays, case.nq, case.scale, parts, false, is_prefill,
            );
            let expected_flags = if expect_flag { h * nq as usize } else { 0 };
            assert_eq!(
                need_exact_rows, expected_flags,
                "{label}: unexpected FP16 underflow guard flag count"
            );
            let expected = case.reference_fp64();
            assert_matches_oracle(&actual, &expected, 1e-3, label);

            // Also verify the default dispatcher at 32K (20 decode partitions) end to end.
            if label == "fast_underflow_32k_dec1_p16" {
                let default_parts = int8_nax_decode_parts(case.past + case.nq, true);
                assert_eq!(
                    default_parts, 20,
                    "default 32K decode should use 20 partitions"
                );
                let arrays_def = case.build_arrays(&mut ctx);
                let (out_def, scattered) = int8_attention(
                    &mut ctx,
                    &arrays_def,
                    case.nq,
                    case.past + case.nq,
                    case.scale,
                    true,
                )
                .expect("fast_underflow_32k_default_dispatcher");
                assert!(scattered);
                let actual_def = eval_output_row_major_f32(&mut ctx, out_def, case.nq);
                assert_matches_oracle(
                    &actual_def,
                    &expected,
                    1e-3,
                    "fast_underflow_32k_default_dispatcher",
                );
            }
        }
    }

    #[test]
    fn int8_nax_fast_mixed_tile_small_results_match_fp64_oracle() {
        let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1"))]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        for (nq, prefill) in [(1, false), (16, true)] {
            for (value_scale, past) in [(0.05, 1), (0.05, 128), (0.10, 128), (1.0, 1)] {
                let mut case = Int8Case::new(nq, past, 9091);
                case.scale = if value_scale == 1.0 {
                    1.0 / 8192.0
                } else {
                    1.0
                };
                case.key_scales.fill(1.0);
                case.value_scales.fill(value_scale);
                case.keys.fill(if past == 1 { 0 } else { -128 });
                case.values.fill(0);
                case.new_key.fill(if past == 1 { 0 } else { -128 });
                case.new_value.fill(0);
                case.query_f32.fill(0.0);
                for row in case.query_f32.chunks_exact_mut(d) {
                    if value_scale == 1.0 {
                        row[0] = 32768.0;
                        row[4] = 1.0 / 1024.0;
                        row[8] = 32768.0;
                    } else {
                        if past > 1 {
                            row[0] = 0.25;
                        }
                        row[4] = 3.0 / 16384.0;
                    }
                }
                let cached = case.table[0] as usize * INT8_BLOCK as usize * kv * d;
                for kh in 0..kv {
                    let base = cached + kh * d;
                    if value_scale == 1.0 {
                        case.keys[base] = 127;
                        case.keys[base + 4] = 127;
                        case.keys[base + 8] = -127;
                    } else {
                        case.keys[base] = 0;
                        case.keys[base + 4] = 1;
                    }
                    case.values[base] = 127;
                    if past == 1 {
                        case.new_value[kh * d] = -127;
                    } else {
                        let other = base + kv * d;
                        case.keys[other] = 0;
                        case.keys[other + 4] = 0;
                        case.values[other] = -127;
                    }
                }
                let oracle = case.reference_fp64();
                assert!(oracle[0] > 4e-4);
                let arrays = case.build_arrays(&mut ctx);
                let (actual, flags) =
                    probe_nax_fast(&mut ctx, &arrays, nq, case.scale, 1, false, prefill);
                if value_scale <= 0.075 {
                    assert_eq!(
                        flags, 0,
                        "the fast QK/PV correction must not rely on exact overlay (nq={nq}, past={past}, vs={value_scale})"
                    );
                }
                assert!(
                    (actual[0] - oracle[0]).abs() < 5e-5,
                    "nq={nq}, past={past}, vs={value_scale}, flags={flags}: {} vs {}",
                    actual[0],
                    oracle[0]
                );
            }
        }
    }

    #[test]
    fn int8_nax_fast_normal_prob_opposing_v_cancellation_matches_fp64_oracle() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let kv = INT8_KV_HEADS as usize;
        let h = INT8_HEADS as usize;
        let d = INT8_HEAD as usize;

        // Two normal-probability tokens (p0 ≈ 0.501, p1 ≈ 0.499) with opposing V = +/-127
        // and vs = 1.0: `out_amax ≈ 0.25` while `127 * vs * sum_p ≈ 127` (>500x cancellation).
        // Verify fast NAX post-PV `prob_err_bound` flags the row and matches FP64 within 1e-3.
        for &(label, nq, parts, is_prefill) in &[
            ("fast_cancel_dec1_p1", 1, 1, false),
            ("fast_cancel_dec1_p4", 1, 4, false),
            ("fast_cancel_pref16", 16, 1, true),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, 1024, 7301);
            case.key_scales.fill(1.0 / 64.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(-128);
            case.values.fill(0);
            case.new_key.fill(-128);
            case.new_value.fill(0);
            for qh in 0..h {
                for qi in 0..nq as usize {
                    // Use channel 0 for coarse separation and channel 1 for 0.004 logit delta.
                    case.query_f32[(qh * nq as usize + qi) * d] = 64.0;
                    case.query_f32[(qh * nq as usize + qi) * d + 1] = 4.096;
                }
            }
            // Place a non-exact FP16 probability pair on page 0 (v=+64, +63) and opposing
            // tokens on page 2 (v=-64, -63) so both parts=1 and parts=4 incur FP16 probability
            // rounding error while nearly cancelling across pages/partitions.
            let p0 = case.table[0] as usize;
            let p2 = case.table[2] as usize;
            for kh in 0..kv {
                let b0 = ((p0 * INT8_BLOCK as usize) * kv + kh) * d;
                case.keys[b0] = 127;
                case.keys[b0 + 1] = 2;
                case.values[b0] = 64;

                let b1 = ((p0 * INT8_BLOCK as usize + 1) * kv + kh) * d;
                case.keys[b1] = 127;
                case.keys[b1 + 1] = 1;
                case.values[b1] = 63;

                let b2 = ((p2 * INT8_BLOCK as usize) * kv + kh) * d;
                case.keys[b2] = 127;
                case.keys[b2 + 1] = 2;
                case.values[b2] = -64;

                let b3 = ((p2 * INT8_BLOCK as usize + 1) * kv + kh) * d;
                case.keys[b3] = 127;
                case.keys[b3 + 1] = 1;
                case.values[b3] = -63;
            }
            let arrays = case.build_arrays(&mut ctx);
            let (actual, need_exact_rows) = probe_nax_fast(
                &mut ctx, &arrays, case.nq, case.scale, parts, false, is_prefill,
            );
            // Distant opposing-V cancellation across tiles/pages flags via the per-tile FP32
            // accumulation error guard (and cross-partition `c_err` for parts > 1), ensuring the
            // exact DF overlay handles severe opposing-tile cancellation without FP32 rounding loss.
            assert_eq!(
                need_exact_rows,
                h * nq as usize,
                "{label}: expected need_exact_rows for severe opposing-V cancellation (parts={parts})"
            );
            let expected = case.reference_fp64();
            assert_matches_oracle(&actual, &expected, 1e-3, label);
        }
    }

    #[test]
    fn int8_nax_fast_qk_rounding_below_0p15_and_two_channel_cancellation_match_fp64_oracle() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let kv = INT8_KV_HEADS as usize;
        let h = INT8_HEADS as usize;
        let d = INT8_HEAD as usize;

        // 1. Sub-0.15 QK rounding tie case: 64 pairs of Q*ks = (0.750244140625, 0.75), extra
        // Q*ks = 4.0 suppressing other tokens, scale = 1/16, opposite keys +/- (127, -127) per
        // pair, and V = +/- 127. Here qk_err_bound = 0.125 (< old 0.15 cutoff), where unguarded
        // FP16 rounding ties both scores to output 0 instead of ~15.67.
        for &(label, nq, is_prefill) in &[
            ("fast_qk_0p125_dec1", 1, false),
            ("fast_qk_0p125_pref16", 16, true),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, 256, 7351);
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for qh in 0..h {
                for qi in 0..nq as usize {
                    let row = (qh * nq as usize + qi) * d;
                    for pair in 0..64 {
                        // Put the 0.750244140625 value in key_scales so q (FP16) stays exact 1.0
                        // while vals[c] = q * ks is exact 0.750244140625 in FP32.
                        case.query_f32[row + 2 * pair] = 1.0;
                        case.query_f32[row + 2 * pair + 1] = 1.0;
                    }
                    case.query_f32[row + 128] = 4.0;
                }
            }
            for kh in 0..kv {
                for pair in 0..64 {
                    case.key_scales[kh * d + 2 * pair] = 0.75 + 1.0 / 4096.0;
                    case.key_scales[kh * d + 2 * pair + 1] = 0.75;
                }
                case.key_scales[kh * d + 128] = 1.0;
            }
            // Suppress all background tokens via channel 128 = -128 (logit = -32).
            for t in 0..case.past as usize {
                let page = case.table[t / INT8_BLOCK as usize] as usize;
                let off = t % INT8_BLOCK as usize;
                for kh in 0..kv {
                    let base = ((page * INT8_BLOCK as usize + off) * kv + kh) * d;
                    if t == 0 || t == 1 {
                        let sign = if t == 0 { 1i8 } else { -1i8 };
                        for pair in 0..64 {
                            case.keys[base + 2 * pair] = 127 * sign;
                            case.keys[base + 2 * pair + 1] = -127 * sign;
                        }
                        case.keys[base + 128] = 0;
                        case.values[base] = 127 * sign;
                    } else {
                        case.keys[base + 128] = -128;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d + 128] = -128;
                }
            }
            let expected = case.reference_fp64();
            assert!(
                (expected[0] - 15.67).abs() < 0.2,
                "{label}: expected exact FP64 output ~15.67, got {}",
                expected[0]
            );
            let arrays = case.build_arrays(&mut ctx);
            let (actual, need_exact_rows) =
                probe_nax_fast(&mut ctx, &arrays, case.nq, case.scale, 1, false, is_prefill);
            assert_eq!(
                need_exact_rows, 0,
                "{label}: adaptive 2-plane QK must handle bound=0.125 directly on fast NAX"
            );
            assert_matches_oracle(&actual, &expected, 2e-3, label);
        }

        // 1b. Sub-0.05 QK rounding tie cases with large value_scales (16 pairs -> bound=0.03125,
        // output ~3.936; 1 pair -> bound=0.00195, output ~0.246): qk_err_bound alone is <= 0.05,
        // so value-weighted qk_out_err = 128 * vs_hi * qk_err_bound must flag the row.
        for &(label, pairs, expected_approx, nq, is_prefill) in &[
            ("fast_qk_16pair_dec1", 16usize, 3.936f32, 1i32, false),
            ("fast_qk_16pair_dec8", 16, 3.936, 8, false),
            ("fast_qk_16pair_pref16", 16, 3.936, 16, true),
            ("fast_qk_1pair_dec1", 1, 0.246, 1, false),
            ("fast_qk_1pair_pref16", 1, 0.246, 16, true),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, 256, 7353 + pairs as u64);
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for qh in 0..h {
                for qi in 0..nq as usize {
                    let row = (qh * nq as usize + qi) * d;
                    for pair in 0..pairs {
                        case.query_f32[row + 2 * pair] = 1.0;
                        case.query_f32[row + 2 * pair + 1] = 1.0;
                    }
                    case.query_f32[row + 128] = 4.0;
                }
            }
            for kh in 0..kv {
                for pair in 0..pairs {
                    case.key_scales[kh * d + 2 * pair] = 0.75 + 1.0 / 4096.0;
                    case.key_scales[kh * d + 2 * pair + 1] = 0.75;
                }
                case.key_scales[kh * d + 128] = 1.0;
            }
            for t in 0..case.past as usize {
                let page = case.table[t / INT8_BLOCK as usize] as usize;
                let off = t % INT8_BLOCK as usize;
                for kh in 0..kv {
                    let base = ((page * INT8_BLOCK as usize + off) * kv + kh) * d;
                    if t == 0 || t == 1 {
                        let sign = if t == 0 { 1i8 } else { -1i8 };
                        for pair in 0..pairs {
                            case.keys[base + 2 * pair] = 127 * sign;
                            case.keys[base + 2 * pair + 1] = -127 * sign;
                        }
                        case.keys[base + 128] = 0;
                        case.values[base] = 127 * sign;
                    } else {
                        case.keys[base + 128] = -128;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d + 128] = -128;
                }
            }
            let expected = case.reference_fp64();
            assert!(
                (expected[0] - expected_approx).abs() < 0.05,
                "{label}: expected exact FP64 output ~{expected_approx}, got {}",
                expected[0]
            );
            let arrays = case.build_arrays(&mut ctx);
            let (actual, need_exact_rows) =
                probe_nax_fast(&mut ctx, &arrays, case.nq, case.scale, 1, false, is_prefill);
            assert_eq!(
                need_exact_rows, 0,
                "{label}: adaptive 2-plane QK must handle sub-0.15 rounding directly on fast NAX"
            );
            assert_matches_oracle(&actual, &expected, 2e-3, label);
        }

        // 2. Two-channel cancellation: channel 0 stays at 127 while channel 1 drops from ~0.01379
        // to 0 under 1-plane FP16 probability rounding. Conditional 2-plane PV (`kh_vs_hi > 0.075`)
        // resolves the cancellation directly on fast NAX with `need_exact_rows == 0` while keeping
        // the per-channel post-PV exact-DF guard active on the 2-plane residual.
        for &(label, nq, parts, is_prefill) in &[
            ("fast_two_ch_cancel_dec1_p1", 1, 1, false),
            ("fast_two_ch_cancel_dec1_p4", 1, 4, false),
            ("fast_two_ch_cancel_pref16", 16, 1, true),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, 1024, 7352);
            case.key_scales.fill(1.0 / 64.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(-128);
            case.values.fill(0);
            case.new_key.fill(-128);
            case.new_value.fill(0);
            for qh in 0..h {
                for qi in 0..nq as usize {
                    let row = (qh * nq as usize + qi) * d;
                    // Suppress background tokens (k0 = -128) with logit = -32.
                    case.query_f32[row] = 256.0;
                    // logit delta = (1/16) * (1/64) * 0.222412 * 1 = 0.0002172 ->
                    // exp(-delta) = 0.9997828 rounds to 1.0h in 1-plane FP16 so unguarded ch1
                    // drops from ~0.01379 to 0 while ch0 stays at 127.0.
                    case.query_f32[row + 1] = 0.222_412;
                }
            }
            for &(tok, k1, v1) in &[(0usize, 1i8, 127i8), (1usize, 0i8, -127i8)] {
                let page = case.table[tok / INT8_BLOCK as usize] as usize;
                let off = tok % INT8_BLOCK as usize;
                for kh in 0..kv {
                    let base = ((page * INT8_BLOCK as usize + off) * kv + kh) * d;
                    case.keys[base] = 0;
                    case.keys[base + 1] = k1;
                    case.values[base] = 127; // channel 0 stays at 127
                    case.values[base + 1] = v1; // channel 1 cancels to ~0.01379
                }
            }
            let expected = case.reference_fp64();
            assert!(
                (expected[0] - 127.0).abs() < 1e-2 && (expected[1] - 0.01379).abs() < 2e-3,
                "{label}: expected ch0≈127, ch1≈0.01379, got ch0={}, ch1={}",
                expected[0],
                expected[1]
            );
            let arrays = case.build_arrays(&mut ctx);
            let (actual, need_exact_rows) = probe_nax_fast(
                &mut ctx, &arrays, case.nq, case.scale, parts, false, is_prefill,
            );
            assert_eq!(
                need_exact_rows, 0,
                "{label}: conditional 2-plane PV must handle two-channel cancellation on fast NAX"
            );
            assert_matches_oracle(&actual, &expected, 2e-3, label);
        }

        // 3. Extreme 3-plane-required QK case: passes all prescale L1/scale guards
        // (l1_score_bound = 2041 <= 2048, vs_hi = 1.0, ks_hi/ks_lo = 1.0), fails 1-plane QK,
        // enters 2-plane QK, and still leaves qk2_out_err = 0.0311 > 0.025 so the 2-plane
        // residual guard routes to exact DF.
        for &(label, nq, is_prefill) in &[
            ("fast_qk_3plane_fallback_dec1", 1i32, false),
            ("fast_qk_3plane_fallback_pref16", 16i32, true),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, 256, 7359);
            // 255 channels with q=1.0, ks = 1 + 2^-11 - 2^-23:
            // plane-0 rounds to 1.0h (rem = 2^-11 - 2^-23), plane-1 rounds to 2.0h * 2^-12
            // (rem2 = -2^-23), giving qk2_err_bound = 2.43e-4 and qk2_out_err = 0.0311 > 0.025.
            let ks_3plane = 1.0f32 + f32::from_bits(0x3a00_0000) - f32::from_bits(0x3400_0000);
            case.key_scales.fill(ks_3plane);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            for qh in 0..h {
                for qi in 0..nq as usize {
                    let row = (qh * nq as usize + qi) * d;
                    for c in 0..(d - 1) {
                        case.query_f32[row + c] = 1.0;
                    }
                }
            }
            let expected = case.reference_fp64();
            let arrays = case.build_arrays(&mut ctx);
            let (actual, need_exact_rows) =
                probe_nax_fast(&mut ctx, &arrays, case.nq, case.scale, 1, false, is_prefill);
            assert_eq!(
                need_exact_rows,
                h * nq as usize,
                "{label}: expected 2-plane residual guard to flag all rows for exact DF overlay"
            );
            let max_expected = expected.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            assert_matches_oracle(&actual, &expected, 2.5e-2 + 5e-3 * max_expected, label);
        }
    }

    #[test]
    fn int8_nax_fast_qwen_scale_regime_stays_fast_and_matches_fp64_oracle() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;

        // Typical Qwen3.8 attention layer scales must stay 100% on the single-pass fast path
        // (need_exact_rows == 0) while matching FP64 oracle and preserving in-place scatter.
        for (label, nq, past, seed) in [
            ("fast_typical_dec_1", 1, 520, 7401),
            ("fast_typical_dec_8", 8, 1040, 7402),
            ("fast_typical_pref_16", 16, 2048, 7403),
            ("fast_typical_pref_52", 52, 2048, 7404),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, seed);
            for kh in 0..kv {
                for c in 0..d {
                    let t = (c as f32) / ((d - 1) as f32);
                    case.key_scales[kh * d + c] = 0.002 + 0.048 * t;
                    case.value_scales[kh * d + c] = 0.005 + 0.045 * (1.0 - t);
                }
            }
            let arrays = case.build_arrays(&mut ctx);
            let is_prefill = nq > 8;
            let parts = int8_nax_decode_parts(case.past + case.nq, true);
            let (probe_out, need_exact_rows) = probe_nax_fast(
                &mut ctx, &arrays, case.nq, case.scale, parts, false, is_prefill,
            );
            assert_eq!(
                need_exact_rows, 0,
                "{label}: typical Qwen3.8 scale regime should stay on single-pass fast path"
            );
            let expected = case.reference_fp64();
            assert_matches_oracle(&probe_out, &expected, 2.5e-2, label);

            // Also verify end-to-end dispatch through `int8_attention` with in-place scatter.
            let arrays_ep = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays_ep,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            assert!(scattered, "{label}: expected in-place scatter on fast NAX");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(&actual, &expected, 2.5e-2, label);
            verify_inplace_scatter(&case, arrays_ep[1], arrays_ep[2]);
        }

        // Layer-59/63 high scale-ratio & high value-scale envelope (ks ratio ~600, vs up to 0.913):
        // Adaptive 2-plane QK + conditional 2-plane PV must keep 100% of rows on fast NAX
        // (`need_exact_rows == 0`) while matching the FP64 oracle and preserving in-place scatter.
        for (label, nq, past, seed) in [
            ("fast_layer63_dec_8", 8, 1040, 7405),
            ("fast_layer63_pref_16", 16, 2048, 7406),
            ("fast_layer63_pref_52", 52, 2048, 7407),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, seed);
            for kh in 0..kv {
                for c in 0..d {
                    let t = (c as f32) / ((d - 1) as f32);
                    case.key_scales[kh * d + c] = 0.0003 + 0.1797 * t * t;
                    case.value_scales[kh * d + c] = 0.007 + 0.903 * (1.0 - t);
                }
            }
            let expected = case.reference_fp64();
            let max_expected = expected.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let arrays = case.build_arrays(&mut ctx);
            let is_prefill = nq > 8;
            let parts = int8_nax_decode_parts(case.past + case.nq, true);
            let (probe_out, need_exact_rows) = probe_nax_fast(
                &mut ctx, &arrays, case.nq, case.scale, parts, false, is_prefill,
            );
            assert_eq!(
                need_exact_rows, 0,
                "{label}: Qwen3.8 Layer-63 high-vs scale regime must stay on fast NAX"
            );
            assert_matches_oracle(&probe_out, &expected, 2.5e-2 + 5e-3 * max_expected, label);

            let arrays_ep = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays_ep,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            assert!(scattered, "{label}: expected in-place scatter on fast NAX");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(&actual, &expected, 2.5e-2 + 5e-3 * max_expected, label);
            verify_inplace_scatter(&case, arrays_ep[1], arrays_ep[2]);
        }
    }

    #[test]
    fn int8_nax_fast_pipeline_load_failure_falls_back_with_exact_df_overlay() {
        struct ForceLoadFailureGuard;
        impl Drop for ForceLoadFailureGuard {
            fn drop(&mut self) {
                unsafe {
                    onnxrt_mlx_int8_nax_set_force_fast_load_failure(0);
                }
            }
        }

        let _env = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }

        unsafe {
            onnxrt_mlx_int8_nax_set_force_fast_load_failure(1);
        }
        let _force_guard = ForceLoadFailureGuard;

        let kv = INT8_KV_HEADS as usize;
        let h = INT8_HEADS as usize;
        let d = INT8_HEAD as usize;

        // Construct a row that stays in `Int8NaxScaleMode::Fast` (`pv_mode = 3`, uniform
        // `key_scales = 32.0`, `value_scales = 1.0`, `scale = 1.0`), while its 3-plane radix-512
        // decomposition in compensated NAX prescale (`dec_prescale_q` / `pref_prescale_q`) drops
        // channels 1..17 (`q = 2^-12`, `ldexp(2^-12 * 32, 26 - 20) = 0.5 -> rint = 0`) relative to
        // channel 0 (`q[0] = 65504.0`, `e_hi = 20`). Compensated prescale flags `need_exact_row = 1`
        // (`tot_score_bound = 16.0 > 0.001`) while `dec_nax` / `pref_nax` sees all tokens tied at
        // 0 (`output ≈ -126`) unless `effective_pv_mode = 0` runs the exact DF overlay to recover
        // the exact FP64 peak (`~127.0`).
        for &(label, nq, past, is_prefill) in &[
            ("fast_load_fail_dec1", 1i32, 256i32, false),
            ("fast_load_fail_dec8", 8, 256, false),
            ("fast_load_fail_pref16", 16, 2048, true),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 7451 + nq as u64);
            case.scale = 1.0;
            case.key_scales.fill(32.0);
            case.value_scales.fill(1.0);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for qh in 0..h {
                for qi in 0..nq as usize {
                    let row = (qh * nq as usize + qi) * d;
                    case.query_f32[row] = 65504.0;
                    for c in 1..17 {
                        case.query_f32[row + c] = 1.0 / 4096.0;
                    }
                }
            }
            for t in 0..case.past as usize {
                let page = case.table[t / INT8_BLOCK as usize] as usize;
                let off = t % INT8_BLOCK as usize;
                for kh in 0..kv {
                    let base = ((page * INT8_BLOCK as usize + off) * kv + kh) * d;
                    let kval = if t == 0 { 127i8 } else { -127i8 };
                    for c in 1..17 {
                        case.keys[base + c] = kval;
                    }
                    case.values[base] = kval;
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let base = (r * kv + kh) * d;
                    for c in 1..17 {
                        case.new_key[base + c] = -127;
                    }
                    case.new_value[base] = -127;
                }
            }
            let expected = case.reference_fp64();
            assert!(
                (expected[0] - 127.0).abs() < 1e-2,
                "{label}: expected exact FP64 peak ~127.0, got {}",
                expected[0]
            );
            let arrays = case.build_arrays(&mut ctx);
            let mut probe_out = unsafe { mlx::mlx_array_new() };
            let mut probe_flags = unsafe { mlx::mlx_array_new() };
            let mut probe_stats = unsafe { mlx::mlx_array_new() };
            let mut error = [0; 256];
            let rc = unsafe {
                onnxrt_mlx_int8_nax_fast_stats_probe(
                    &mut probe_out,
                    &mut probe_flags,
                    &mut probe_stats,
                    arrays.as_ptr(),
                    case.scale,
                    1,
                    0,
                    i32::from(is_prefill),
                    ctx.stream(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            unsafe {
                mlx::mlx_array_free(probe_out);
                mlx::mlx_array_free(probe_flags);
                mlx::mlx_array_free(probe_stats);
            }
            assert_ne!(rc, 0, "{label}: unavailable stats must fail");
            let detail = unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
            assert!(
                detail.contains("fast stats unavailable"),
                "{label}: {detail}"
            );
            let (actual, need_exact_rows) =
                probe_nax_fast(&mut ctx, &arrays, case.nq, case.scale, 1, false, is_prefill);
            assert_eq!(
                need_exact_rows,
                h * nq as usize,
                "{label}: expected compensated fallback prescale to flag all rows"
            );
            assert_matches_oracle(&actual, &expected, 1e-2, label);

            // Also verify end-to-end dispatch through `int8_attention` with in-place scatter.
            let arrays_ep = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays_ep,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect(label);
            assert!(scattered, "{label}: expected in-place scatter on fallback");
            let actual_ep = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(&actual_ep, &expected, 1e-2, label);
            verify_inplace_scatter(&case, arrays_ep[1], arrays_ep[2]);
        }
    }

    #[test]
    fn int8_nax_fast_dynamic_tile_skip_preserves_single_plane_throughput() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let kv = INT8_KV_HEADS as usize;
        let h = INT8_HEADS as usize;
        let d = INT8_HEAD as usize;

        // Structural performance-regression guard for Qwen3.8 sparse long-context regimes:
        //   - High value scale (`vs_hi = 0.35 > 0.075`) arms 2-plane PV (`need_pv2 = true`).
        //   - Large query/key-scale product arms 2-plane QK (`q_qk_expm1 > 0`).
        //   - Attention is sparse across 32 tiles (4096 past tokens): an attention sink at tile 0
        //     dominates softmax mass while the remaining 31 cold tiles sit ~12 log2 units lower.
        // Dynamic per-tile QK2 and PV2 must skip almost all cold tiles (<25% of total tiles) while
        // keeping `need_exact_rows == 0` and matching the FP64 oracle. Reverting to unconditional
        // 2-plane QK or PV raises the ratio to 100% and fails this test.
        for &(label, nq, past, parts, is_prefill) in &[
            ("fast_dyn_skip_pref64_4k", 64i32, 4096i32, 1i32, true),
            ("fast_dyn_skip_dec8_4k_p1", 8, 4096, 1, false),
            ("fast_dyn_skip_dec1_4k_p1", 1, 4096, 1, false),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 7601 + nq as u64);
            case.scale = 1.0 / (d as f32).sqrt();
            // Arm both 2-plane PV (vs_hi = 0.35 > 0.075) and 2-plane QK (qk_err_bound ~ 0.04,
            // well within <= 0.5 so q_qk_expm1 is finite and positive).
            for kh in 0..kv {
                for c in 0..d {
                    case.key_scales[kh * d + c] = if c == 0 { 0.25 } else { 0.04 };
                    case.value_scales[kh * d + c] = if c == 0 { 0.35 } else { 0.025 };
                }
            }
            // Give channel 0 a dominant query weight (~42.0) and non-trivial secondary channels
            // (~0.4) so FP16 prescale rounding exceeds 0.002/0.35 (arming QK2) without overflowing.
            for qh in 0..h {
                for qi in 0..nq as usize {
                    let row = (qh * nq as usize + qi) * d;
                    case.query_f32[row] = 42.0;
                    for c in 1..d {
                        case.query_f32[row + c] = if (c + qi) % 2 == 0 { 0.35 } else { -0.35 };
                    }
                }
            }
            // Tile 0 holds a sparse hot pair (sink at t=0 with k[0]=127 and non-dyadic runner-up
            // at t=1 with k[0]=126, delta ~0.95 log2) so tile 0 arms and triggers BOTH QK2 and PV2.
            // Tiles 1..31 sit at k[0]=103 (~22.7 log2 below sink: normal non-underflowing FP16
            // probs ~1.5e-4, ~0.06% total background mass), so dynamic QK2 and PV2 must skip them.
            for t in 0..case.past as usize {
                let page = case.table[t / INT8_BLOCK as usize] as usize;
                let off = t % INT8_BLOCK as usize;
                for kh in 0..kv {
                    let base = ((page * INT8_BLOCK as usize + off) * kv + kh) * d;
                    case.keys[base] = match t {
                        0 => 127,
                        1 => 126,
                        _ => 103,
                    };
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let base = (r * kv + kh) * d;
                    case.new_key[base] = 103;
                }
            }

            let expected = case.reference_fp64();
            let max_expected = expected
                .iter()
                .copied()
                .map(f32::abs)
                .fold(0.0f32, f32::max);
            let arrays = case.build_arrays(&mut ctx);
            let (actual, need_exact_rows, stats) = probe_nax_fast_stats(
                &mut ctx, &arrays, case.nq, case.scale, parts, false, is_prefill,
            );
            assert_eq!(
                need_exact_rows, 0,
                "{label}: realistic Qwen3.8 sparse regime must stay on fast path (stats={stats:?})"
            );
            assert_matches_oracle(&actual, &expected, 2.5e-2 + 5e-3 * max_expected, label);
            assert!(
                stats.total_tiles >= 32,
                "{label}: expected >= 32 tiles to exercise dynamic skip, got {stats:?}"
            );
            assert_eq!(
                stats.qk2_tiles, 0,
                "{label}: single-pass 3-plane int8 QK must not need secondary QK2 passes, got {stats:?}"
            );
            assert!(
                stats.pv2_tiles > 0 && stats.pv2_tiles * 4 <= stats.total_tiles,
                "{label}: PV2 regression — expected 0 < pv2_tiles <= 25% of total_tiles, got {stats:?}"
            );
        }
    }

    #[test]
    fn int8_nax_fast_dynamic_tile_escalation_triggers_when_precision_requires_it() {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ]);
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let kv = INT8_KV_HEADS as usize;
        let h = INT8_HEADS as usize;
        let d = INT8_HEAD as usize;

        // Proves both dynamic per-tile gates actually escalate (non-zero qk2_tiles / pv2_tiles)
        // and preserve FP64 parity when hot tiles carry precision-sensitive logits/probabilities.
        for &(label, nq, is_prefill) in &[
            ("fast_dyn_escalate_dec8", 8i32, false),
            ("fast_dyn_escalate_pref16", 16, true),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, 512, 7701 + nq as u64);
            case.scale = 1.0 / (d as f32).sqrt();
            case.key_scales.fill(0.35);
            case.value_scales.fill(0.5);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            // Hot-tile QK tie + opposing V with non-dyadic Q residuals and non-power-of-two probs
            // so BOTH QK2 and PV2 are needed on hot tiles while staying strictly on the fast path
            // (`need_exact_rows == 0`).
            for qh in 0..h {
                for qi in 0..nq as usize {
                    let row = (qh * nq as usize + qi) * d;
                    case.query_f32[row] = 64.0;
                    for c in 1..16 {
                        case.query_f32[row + c] = 0.3;
                    }
                }
            }
            for t in 0..case.past as usize {
                let page = case.table[t / INT8_BLOCK as usize] as usize;
                let off = t % INT8_BLOCK as usize;
                for kh in 0..kv {
                    let base = ((page * INT8_BLOCK as usize + off) * kv + kh) * d;
                    // All tokens tie on channel 0 and split slightly on channel 1 (non-power-of-two
                    // probs) with alternating opposing V so 1-plane QK and 1-plane PV both fail
                    // their tile budgets and trigger dynamic 2-plane escalation.
                    case.keys[base] = 64;
                    case.keys[base + 1] = if t % 2 == 0 { 20 } else { -20 };
                    case.values[base] = if t % 2 == 0 { 127 } else { -127 };
                    case.values[base + 1] = 127;
                }
            }
            let expected = case.reference_fp64();
            let arrays = case.build_arrays(&mut ctx);
            let (actual, need_exact_rows, stats) =
                probe_nax_fast_stats(&mut ctx, &arrays, case.nq, case.scale, 1, false, is_prefill);
            assert_eq!(
                need_exact_rows, 0,
                "{label}: dynamic 2-plane escalation must resolve without exact-DF fallback ({stats:?})"
            );
            assert_eq!(
                stats.qk2_tiles, 0,
                "{label}: single-pass 3-plane int8 QK resolves hot ties without QK2 escalation, got {stats:?}"
            );
            assert!(
                stats.pv2_tiles > 0,
                "{label}: expected dynamic PV2 gate to escalate on high-vs non-dyadic tiles, got {stats:?}"
            );
            assert_matches_oracle(&actual, &expected, 2e-2, label);
        }
    }

    #[test]
    fn int8_nax_fast_pipeline_occupancy_and_tg_memory_guard() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let mut dec_max_threads = 0u32;
        let mut dec_static_tg = 0u32;
        let mut pref_max_threads = 0u32;
        let mut pref_static_tg = 0u32;
        let mut err = [0 as std::ffi::c_char; 512];
        let rc = unsafe {
            onnxrt_mlx_int8_nax_fast_occupancy_probe(
                ctx.stream(),
                &mut dec_max_threads,
                &mut dec_static_tg,
                &mut pref_max_threads,
                &mut pref_static_tg,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc,
            0,
            "onnxrt_mlx_int8_nax_fast_occupancy_probe failed: {}",
            c_error_string(&err)
        );
        // Permanent regression guard: keep both NAX fast kernels within a single 8-simdgroup
        // threadgroup occupancy envelope (>= 256 max threads/TG, <= 28 KiB static TG memory) so
        // future changes cannot reintroduce duplicated matmul2d register spills or TG bloat.
        assert!(
            dec_max_threads >= 256,
            "decode fast PSO occupancy regressed: max_threads={dec_max_threads} < 256"
        );
        assert!(
            pref_max_threads >= 256,
            "prefill fast PSO occupancy regressed: max_threads={pref_max_threads} < 256"
        );
        assert!(
            dec_static_tg <= 28672,
            "decode fast PSO static TG memory regressed: {dec_static_tg} > 28672 bytes"
        );
        assert!(
            pref_static_tg <= 28672,
            "prefill fast PSO static TG memory regressed: {pref_static_tg} > 28672 bytes"
        );
    }

    #[test]
    fn int8_nax_fast_qwen38_regime_no_fallback_and_speedup_guard() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let d = INT8_HEAD as usize;
        let scale = 1.0 / (d as f32).sqrt();

        // 1. Verify realistic Qwen3.8 distributed-attention regimes (both L00-L06 low-vs where
        //    vs <= 0.075 and L07-L15 mid-vs where vs > 0.075) stay strictly on the fast path
        //    (`need_exact_rows == 0`) with FP64 parity.
        for &(label, nq, past, vs_val, is_prefill) in &[
            ("qwen38_low_vs_dec8", 8i32, 4096i32, 0.035f32, false),
            ("qwen38_mid_vs_dec8", 8, 4096, 0.22, false),
            ("qwen38_low_vs_pref64", 64, 2048, 0.035, true),
            ("qwen38_mid_vs_pref64", 64, 2048, 0.22, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case =
                Int8Case::new(nq, past, 8801 + (nq as u64) * 31 + (vs_val * 1000.0) as u64);
            case.scale = scale;
            case.key_scales.fill(0.08);
            case.value_scales.fill(vs_val);
            let expected = case.reference_fp64();
            let max_expected = expected.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let arrays = case.build_arrays(&mut ctx);
            let parts = if is_prefill {
                1
            } else {
                int8_nax_decode_parts(past + nq, true)
            };
            let (actual, need_exact_rows, stats) = probe_nax_fast_stats(
                &mut ctx, &arrays, case.nq, case.scale, parts, false, is_prefill,
            );
            assert_eq!(
                need_exact_rows, 0,
                "{label}: normal Qwen3.8 distributed regime must not fall back to exact-DF ({stats:?})"
            );
            assert_matches_oracle(&actual, &expected, 2.5e-2 + 5e-3 * max_expected, label);
        }

        // 2. Permanent GPU latency/speedup regression guard: on realistic long-context decode
        //    (nq=8, past=16384) and prefill (nq=1024, past=4096) in the Qwen3.8 regime, the fast
        //    path (`FAST=1`) must remain strictly faster than compensated 2-plane NAX (`FAST=0`).
        let bench_mode = |nq: i32, past: i32, vs_val: f32, fast: bool| -> f64 {
            let _guard = EnvGuard::set(&[
                (
                    "ONNXRUNTIME_EP_MLX_INT8_NAX_FAST",
                    Some(if fast { "1" } else { "0" }),
                ),
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 9901 + nq as u64);
            case.scale = scale;
            case.key_scales.fill(0.08);
            case.value_scales.fill(vs_val);
            let arrays = case.build_arrays(&mut ctx);
            let run_once = |ctx: &mut TranslationContext| {
                let (out, _scattered) =
                    int8_attention(ctx, &arrays, nq, past + nq, scale, false).unwrap();
                unsafe {
                    mlx::mlx_array_eval(out);
                }
            };
            TEST_INT8_NAX_DECODE_DISPATCHES.with(|c| c.set(0));
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(|c| c.set(0));
            // Warmup GPU clocks & pipeline caches.
            for _ in 0..3 {
                run_once(&mut ctx);
            }
            if nq > 8 {
                assert!(
                    TEST_INT8_NAX_PREFILL_DISPATCHES.with(|c| c.get()) >= 3,
                    "expected NAX prefill dispatch for nq={nq}, past={past}"
                );
            } else {
                assert!(
                    TEST_INT8_NAX_DECODE_DISPATCHES.with(|c| c.get()) >= 3,
                    "expected NAX decode dispatch for nq={nq}, past={past}"
                );
            }
            let mut samples = Vec::with_capacity(9);
            for _ in 0..9 {
                let t0 = std::time::Instant::now();
                run_once(&mut ctx);
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[samples.len() / 2]
        };

        // Low-vs decode (nq=8, past=16384) and prefill (nq=1024, past=4096)
        let dec_comp_ms = bench_mode(8, 16384, 0.035, false);
        let dec_fast_ms = bench_mode(8, 16384, 0.035, true);
        assert!(
            dec_fast_ms * 1.15 <= dec_comp_ms,
            "decode fast-path speedup regressed: fast={dec_fast_ms:.3} ms vs compensated={dec_comp_ms:.3} ms"
        );

        let pref_comp_ms = bench_mode(1024, 4096, 0.035, false);
        let pref_fast_ms = bench_mode(1024, 4096, 0.035, true);
        assert!(
            pref_fast_ms * 1.15 <= pref_comp_ms,
            "prefill fast-path speedup regressed: fast={pref_fast_ms:.3} ms vs compensated={pref_comp_ms:.3} ms"
        );
    }

    #[test]
    fn int8_nax_fast_outlier_pv_qwen38_and_cancellation_soundness() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let scale = 1.0 / (d as f32).sqrt();

        // Tier 1 (vs_rest <= 0.075) and Tier 2 (0.075 < vs_rest <= 0.14) with 2 outlier channels
        // at vs=0.50 matching Qwen3.8 L13-L15: must avoid exact-DF fallback and match FP64 oracle.
        for &(label, nq, past, vs_rest, is_prefill) in &[
            ("outlier_tier1_dec8", 8i32, 4096i32, 0.06f32, false),
            ("outlier_tier1_pref64", 64, 2048, 0.06, true),
            ("outlier_tier2_dec8", 8, 4096, 0.12, false),
            ("outlier_tier2_pref64", 64, 2048, 0.12, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(
                nq,
                past,
                9101 + (nq as u64) * 37 + (vs_rest * 1000.0) as u64,
            );
            case.scale = scale;
            case.key_scales.fill(0.08);
            case.value_scales.fill(vs_rest);
            for kh in 0..kv {
                case.value_scales[kh * d + 17 + kh] = 0.50;
                case.value_scales[kh * d + 193 - kh] = 0.48;
            }
            let expected = case.reference_fp64();
            let max_expected = expected.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let arrays = case.build_arrays(&mut ctx);
            let parts = if is_prefill {
                1
            } else {
                int8_nax_decode_parts(past + nq, true)
            };
            let (actual, need_exact_rows, stats) = probe_nax_fast_stats(
                &mut ctx, &arrays, case.nq, case.scale, parts, false, is_prefill,
            );
            assert_eq!(
                need_exact_rows, 0,
                "{label}: outlier PV regime must not fall back to exact-DF ({stats:?})"
            );
            assert_eq!(
                stats.qk2_tiles, 0,
                "{label}: expected single-pass 3-plane QK"
            );
            if vs_rest <= 0.075 && !is_prefill {
                // Full 128-token tiles in Tier 1 should skip 2-plane NAX PV; only partial tiles
                // (at most one per KV head * q_tile * active tail partition) run scalar PV.
                assert!(
                    stats.pv2_tiles < stats.total_tiles / 4,
                    "{label}: Tier 1 outlier PV should skip 2-plane PV on full tiles ({stats:?})"
                );
            }
            assert_matches_oracle(&actual, &expected, 2.5e-2 + 5e-3 * max_expected, label);
        }

        // Outlier-channel cancellation counterexample: two outlier channels have opposing +/-127
        // values that nearly cancel while remaining channels are small. Verify tight FP64 parity.
        for &(label, is_prefill) in &[
            ("outlier_cancel_dec8", false),
            ("outlier_cancel_pref8", true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(8, 256, 9401);
            case.scale = scale;
            case.key_scales.fill(0.05);
            case.value_scales.fill(0.04);
            for kh in 0..kv {
                case.value_scales[kh * d + 5] = 0.50;
                case.value_scales[kh * d + 200] = 0.49;
            }
            case.values.fill(0);
            case.new_value.fill(0);
            for tok in 0..256usize {
                let page = case.table[tok / INT8_BLOCK as usize] as usize;
                let off = tok % INT8_BLOCK as usize;
                let sign: i8 = if tok % 2 == 0 { 127 } else { -127 };
                for kh in 0..kv {
                    let base = (page * INT8_BLOCK as usize + off) * kv * d + kh * d;
                    case.values[base + 5] = sign;
                    case.values[base + 200] = -sign;
                }
            }
            case.keys.fill(0);
            case.new_key.fill(0);
            // Make keys identical on even/odd pairs so probabilities are closely balanced and
            // opposing +/-127 values on the outlier channels cancel tightly.
            for tok in 0..256usize {
                let page = case.table[tok / INT8_BLOCK as usize] as usize;
                let off = tok % INT8_BLOCK as usize;
                let k_val: i8 = if tok < 2 { 100 } else { 10 };
                for kh in 0..kv {
                    let base = (page * INT8_BLOCK as usize + off) * kv * d + kh * d;
                    case.keys[base] = k_val;
                }
            }
            let expected = case.reference_fp64();
            let arrays = case.build_arrays(&mut ctx);
            let (actual, _need_exact_rows, _stats) =
                probe_nax_fast_stats(&mut ctx, &arrays, case.nq, case.scale, 1, false, is_prefill);
            assert_matches_oracle(&actual, &expected, 2e-3, label);
        }
    }

    #[test]
    fn int8_nax_fast_single_outlier_scale_no_simd_race() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        {
            let mut plan = Plan::new(Vec::new());
            let ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
        }
        let d = INT8_HEAD as usize;
        let kv = INT8_KV_HEADS as usize;
        let scale = 1.0 / (d as f32).sqrt();

        // Regression test for the threadgroup WAR race on `vs_sg_val`/`sg_vs_max`:
        // place a single outlier scale (> 0.075) in simdgroup 1 (`d = 49`) while all other
        // channels remain <= 0.075 (`top2 = 0.072`). Without separate stage scratch buffers,
        // simdgroup 1 can overwrite `vs_sg_val[1]` before simdgroup 0 reads it, causing
        // simdgroup 0 to skip `if (kh_vs_hi > 0.075f)` and its barriers (corrupting d=0..63).
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_NAX_FAST", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);

        // Prefill: nq = 2048, past = 0, scatter_inplace = true (3072 threadgroups per launch).
        {
            let mut case = Int8Case::new(2048, 0, 0x51a7_2048);
            case.scale = scale;
            case.key_scales.fill(0.06);
            case.value_scales.fill(0.05);
            for kh in 0..kv {
                case.value_scales[kh * d + 49] = 0.25;
                case.value_scales[kh * d + 229] = 0.072;
                case.value_scales[kh * d + 193] = 0.069;
            }
            let mut ref_plan = Plan::new(Vec::new());
            let mut ref_ctx = make_gpu_ctx(&mut ref_plan, &stream);
            let ref_arrays = case.build_arrays(&mut ref_ctx);
            let ref_inputs =
                prepare_nax_inputs(&mut ref_ctx, &ref_arrays, true).expect("prepare_nax_inputs");
            let mut ref_out = unsafe { mlx::mlx_array_new() };
            let mut ref_err = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                super::onnxrt_mlx_int8_paged_prefill_nax(
                    &mut ref_out,
                    ref_inputs.as_ptr(),
                    case.scale,
                    1,
                    0,
                    ref_ctx.stream(),
                    ref_err.as_mut_ptr(),
                    ref_err.len(),
                )
            };
            assert_eq!(rc, 0, "prefill reference (mode 0) failed");
            let ref_f32 = ref_ctx
                .astype(ref_out, mlx::mlx_dtype__MLX_FLOAT32)
                .expect("cast ref f32");
            let ref_c = ref_ctx.contiguous(ref_f32).expect("contiguous ref f32");
            let mut ref_vec = VectorArray::new();
            ref_vec.append(ref_c);
            mlx_wrap::eval(&ref_vec).expect("eval ref");
            let out_len = (case.nq * INT8_HEADS * INT8_HEAD) as usize;
            let expected =
                unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(ref_c), out_len) }
                    .to_vec();
            unsafe { mlx::mlx_array_free(ref_out) };

            for iter in 0..4 {
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                let arrays = case.build_arrays(&mut ctx);
                let (actual, need_exact_rows, _stats) =
                    probe_nax_fast_stats(&mut ctx, &arrays, case.nq, case.scale, 1, true, true);
                assert_eq!(
                    need_exact_rows, 0,
                    "prefill iter {iter}: unexpected exact fallback"
                );
                assert!(
                    actual.iter().all(|v| v.is_finite()),
                    "prefill iter {iter}: non-finite output detected"
                );
                assert_matches_oracle(&actual, &expected, 2.5e-2, "single_outlier_pref2048");
            }
        }

        // Decode: nq = 8, past = 4096, scatter_inplace = true (exercises dec_nax_fast + dec_reduce_fast).
        {
            let mut case = Int8Case::new(8, 4096, 0x51a7_4096);
            case.scale = scale;
            case.key_scales.fill(0.06);
            case.value_scales.fill(0.05);
            for kh in 0..kv {
                case.value_scales[kh * d + 49] = 0.25;
                case.value_scales[kh * d + 229] = 0.072;
                case.value_scales[kh * d + 193] = 0.069;
            }
            let expected = case.reference_fp64();
            let parts = int8_nax_decode_parts(case.past + case.nq, true);
            for iter in 0..8 {
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                let arrays = case.build_arrays(&mut ctx);
                let (actual, need_exact_rows, _stats) = probe_nax_fast_stats(
                    &mut ctx, &arrays, case.nq, case.scale, parts, true, false,
                );
                assert_eq!(
                    need_exact_rows, 0,
                    "decode iter {iter}: unexpected exact fallback"
                );
                assert!(
                    actual.iter().all(|v| v.is_finite()),
                    "decode iter {iter}: non-finite output detected"
                );
                assert_matches_oracle(&actual, &expected, 2.5e-2, "single_outlier_dec8");
            }
        }
    }

    #[test]
    fn fp16_local_window_vector_matches_fp32_reference() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let n_heads = 4usize;
        let n_kv = 2usize;
        let d = 64usize;
        let blk = 64usize;
        let past = 200usize;
        let n_pages = 4usize;
        let scale = 1.0f32 / (d as f32).sqrt();

        for &(nq, window) in &[(1usize, 1i32), (1, 64), (8, 1), (8, 64), (8, 128)] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut st = 0x9e37_79b9_7f4a_7c15u64 ^ ((nq as u64) << 16) ^ (window as u64);
            let mut next_f = || -> f32 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((st >> 33) % 201) as f32 - 100.0) * 0.01
            };

            let q_f32: Vec<f32> = (0..n_heads * nq * d).map(|_| next_f()).collect();
            let k_f32: Vec<f32> = (0..n_pages * blk * n_kv * d).map(|_| next_f()).collect();
            let v_f32: Vec<f32> = (0..n_pages * blk * n_kv * d).map(|_| next_f()).collect();
            let nk_f32: Vec<f32> = (0..n_kv * nq * d).map(|_| next_f()).collect();
            let nv_f32: Vec<f32> = (0..n_kv * nq * d).map(|_| next_f()).collect();
            // Shuffle physical page order to exercise block_table indirection.
            let table: [i32; 4] = [2, 0, 3, 1];
            let mut pos = vec![-1i32; nq + 5];
            pos[0] = past as i32;
            pos[1] = nq as i32;
            pos[2] = n_pages as i32;
            pos[3] = 0;
            pos[4] = 0;

            let q_f32_arr = ctx.keep(Array::from_data(
                q_f32.as_ptr().cast(),
                &[1, n_heads as i32, nq as i32, d as i32],
                crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
            ));
            let k_f32_arr = ctx.keep(Array::from_data(
                k_f32.as_ptr().cast(),
                &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
                crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
            ));
            let v_f32_arr = ctx.keep(Array::from_data(
                v_f32.as_ptr().cast(),
                &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
                crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
            ));
            let nk_f32_arr = ctx.keep(Array::from_data(
                nk_f32.as_ptr().cast(),
                &[1, n_kv as i32, nq as i32, d as i32],
                crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
            ));
            let nv_f32_arr = ctx.keep(Array::from_data(
                nv_f32.as_ptr().cast(),
                &[1, n_kv as i32, nq as i32, d as i32],
                crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
            ));
            let q = ctx
                .astype(q_f32_arr, crate::sys::mlx::mlx_dtype__MLX_FLOAT16)
                .unwrap();
            let kc = ctx
                .astype(k_f32_arr, crate::sys::mlx::mlx_dtype__MLX_FLOAT16)
                .unwrap();
            let vc = ctx
                .astype(v_f32_arr, crate::sys::mlx::mlx_dtype__MLX_FLOAT16)
                .unwrap();
            let nk = ctx
                .astype(nk_f32_arr, crate::sys::mlx::mlx_dtype__MLX_FLOAT16)
                .unwrap();
            let nv = ctx
                .astype(nv_f32_arr, crate::sys::mlx::mlx_dtype__MLX_FLOAT16)
                .unwrap();
            let bt = ctx.keep(Array::from_data(
                table.as_ptr().cast(),
                &[1, n_pages as i32],
                crate::sys::mlx::mlx_dtype__MLX_INT32,
            ));
            let pos_arr = ctx.keep(Array::from_data(
                pos.as_ptr().cast(),
                &[(nq + 5) as i32],
                crate::sys::mlx::mlx_dtype__MLX_INT32,
            ));

            let arrays = [q, kc, vc, bt, nk, nv, pos_arr];
            let out = super::vector(
                &mut ctx,
                &arrays,
                n_heads as i32,
                n_kv as i32,
                d as i32,
                blk as i32,
                n_pages as i32,
                0,
                nq as i32,
                (past + nq) as i32,
                true,
                window,
                scale,
            )
            .expect("local window paged_attention::vector");

            let out_f32 = ctx
                .astype(out, crate::sys::mlx::mlx_dtype__MLX_FLOAT32)
                .unwrap();
            let out_f32 = ctx.contiguous(out_f32).unwrap();
            let mut outs = VectorArray::new();
            outs.append(out_f32);
            crate::mlx::eval(&outs).unwrap();
            let actual = unsafe {
                std::slice::from_raw_parts(
                    crate::sys::mlx::mlx_array_data_float32(out_f32),
                    n_heads * nq * d,
                )
            };

            let mut expected = vec![0.0f32; n_heads * nq * d];
            let ratio = n_heads / n_kv;
            for h in 0..n_heads {
                let kh = h / ratio;
                for qi in 0..nq {
                    let q_pos = past + qi;
                    let win_start = (q_pos + 1).saturating_sub(window as usize);
                    let mut scores = Vec::with_capacity(q_pos + 1 - win_start);
                    let mut max_s = f32::NEG_INFINITY;
                    for t in win_start..=q_pos {
                        let mut dot = 0.0f32;
                        for j in 0..d {
                            let kv = if t < past {
                                let page = table[t / blk] as usize;
                                let off = t % blk;
                                k_f32[((page * blk + off) * n_kv + kh) * d + j]
                            } else {
                                nk_f32[(kh * nq + (t - past)) * d + j]
                            };
                            dot += q_f32[(h * nq + qi) * d + j] * kv;
                        }
                        let sc = dot * scale;
                        max_s = max_s.max(sc);
                        scores.push(sc);
                    }
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    for (idx, t) in (win_start..=q_pos).enumerate() {
                        let p = exps[idx] / denom;
                        for j in 0..d {
                            let vv = if t < past {
                                let page = table[t / blk] as usize;
                                let off = t % blk;
                                v_f32[((page * blk + off) * n_kv + kh) * d + j]
                            } else {
                                nv_f32[(kh * nq + (t - past)) * d + j]
                            };
                            expected[(h * nq + qi) * d + j] += p * vv;
                        }
                    }
                }
            }
            assert_matches_oracle(
                actual,
                &expected,
                5e-3,
                &format!("fp16_local_window_nq{nq}_w{window}"),
            );
        }
    }

    #[test]
    fn fp16_local_window_noncausal_ring_vector_matches_fp64_oracle() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        // Exact dflash2 draft geometry: 32 Q heads, 8 KV heads, head=128, block=256,
        // 10-page ring buffer, local_window_size=2048, is_causal=0, nq in 8..=16.
        let n_heads = 32usize;
        let n_kv = 8usize;
        let d = 128usize;
        let blk = 256usize;
        let n_pages = 10usize;
        let window = 2048i32;
        let scale = 1.0f32 / (d as f32).sqrt();
        let perm = [7i32, 2, 9, 0, 5, 1, 8, 3, 6, 4];

        for &(past, nq) in &[
            (2500usize, 8usize),
            (2500, 12),
            (16395, 9),
            (16395, 15),
            (16395, 16),
        ] {
            let max_blocks = (past + nq).div_ceil(blk);
            let table: Vec<i32> = (0..max_blocks).map(|i| perm[i % n_pages]).collect();

            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut rng = Lcg::new(0x51a7_c0de_u64 ^ ((past as u64) << 8) ^ (nq as u64));

            let q_f32: Vec<f32> = (0..n_heads * nq * d)
                .map(|_| rng.next_f32(-0.5, 0.5))
                .collect();
            let k_f32: Vec<f32> = (0..n_pages * blk * n_kv * d)
                .map(|_| rng.next_f32(-0.5, 0.5))
                .collect();
            let v_f32: Vec<f32> = (0..n_pages * blk * n_kv * d)
                .map(|_| rng.next_f32(-0.5, 0.5))
                .collect();
            let nk_f32: Vec<f32> = (0..n_kv * nq * d)
                .map(|_| rng.next_f32(-0.5, 0.5))
                .collect();
            let nv_f32: Vec<f32> = (0..n_kv * nq * d)
                .map(|_| rng.next_f32(-0.5, 0.5))
                .collect();

            let mut pos = Vec::with_capacity(nq + 5);
            pos.extend_from_slice(&[past as i32, nq as i32, max_blocks as i32, 0, nq as i32]);
            for row in 0..nq {
                let logical = past + row;
                let physical = table[logical / blk];
                pos.push(physical * (blk as i32) + (logical % blk) as i32);
            }

            let q_arr = f32_array(&mut ctx, &q_f32, &[1, n_heads as i32, nq as i32, d as i32]);
            let k_arr = f32_array(
                &mut ctx,
                &k_f32,
                &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
            );
            let v_arr = f32_array(
                &mut ctx,
                &v_f32,
                &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
            );
            let nk_arr = f32_array(&mut ctx, &nk_f32, &[1, n_kv as i32, nq as i32, d as i32]);
            let nv_arr = f32_array(&mut ctx, &nv_f32, &[1, n_kv as i32, nq as i32, d as i32]);
            let q = ctx.astype(q_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let kc = ctx.astype(k_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let vc = ctx.astype(v_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let nk = ctx.astype(nk_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let nv = ctx.astype(nv_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let bt = i32_array(&mut ctx, &table, &[1, max_blocks as i32]);
            let pos_arr = i32_array(&mut ctx, &pos, &[pos.len() as i32]);

            let arrays = [q, kc, vc, bt, nk, nv, pos_arr];
            let out = super::vector(
                &mut ctx,
                &arrays,
                n_heads as i32,
                n_kv as i32,
                d as i32,
                blk as i32,
                max_blocks as i32,
                0,
                nq as i32,
                (past + nq) as i32,
                false,
                window,
                scale,
            )
            .expect("dflash2 non-causal ring paged_attention::vector");

            let out_f32 = ctx.astype(out, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            let out_f32 = ctx.contiguous(out_f32).unwrap();
            let mut outs = VectorArray::new();
            outs.append(out_f32);
            crate::mlx::eval(&outs).unwrap();
            let actual = unsafe {
                std::slice::from_raw_parts(mlx::mlx_array_data_float32(out_f32), n_heads * nq * d)
            };

            // Independent FP64 oracle for non-causal sliding window with ring-buffer wrap.
            let mut expected = vec![0.0f32; n_heads * nq * d];
            let ratio = n_heads / n_kv;
            let total = past + nq;
            let written_slots = &pos[5..];
            for h in 0..n_heads {
                let kh = h / ratio;
                for qi in 0..nq {
                    let win_start = (past + qi).saturating_sub((window - 1) as usize);
                    let mut scores = Vec::with_capacity(total - win_start);
                    let mut max_s = f64::NEG_INFINITY;
                    for t in win_start..total {
                        let source_row = if t >= past {
                            Some(t - past)
                        } else {
                            let slot = table[t / blk] * (blk as i32) + (t % blk) as i32;
                            written_slots.iter().position(|&s| s == slot)
                        };
                        let mut dot = 0.0f64;
                        for j in 0..d {
                            let kv = match source_row {
                                Some(sr) => nk_f32[(kh * nq + sr) * d + j] as f64,
                                None => {
                                    let page = table[t / blk] as usize;
                                    let off = t % blk;
                                    k_f32[((page * blk + off) * n_kv + kh) * d + j] as f64
                                }
                            };
                            dot += (q_f32[(h * nq + qi) * d + j] as f64) * kv;
                        }
                        let sc = dot * (scale as f64);
                        if sc > max_s {
                            max_s = sc;
                        }
                        scores.push((sc, source_row, t));
                    }
                    let mut denom = 0.0f64;
                    let exps: Vec<f64> = scores
                        .iter()
                        .map(|&(s, _, _)| {
                            let e = (s - max_s).exp();
                            denom += e;
                            e
                        })
                        .collect();
                    for j in 0..d {
                        let mut acc = 0.0f64;
                        for (idx, &(_, source_row, t)) in scores.iter().enumerate() {
                            let vv = match source_row {
                                Some(sr) => nv_f32[(kh * nq + sr) * d + j] as f64,
                                None => {
                                    let page = table[t / blk] as usize;
                                    let off = t % blk;
                                    v_f32[((page * blk + off) * n_kv + kh) * d + j] as f64
                                }
                            };
                            acc += (exps[idx] / denom) * vv;
                        }
                        expected[(h * nq + qi) * d + j] = acc as f32;
                    }
                }
            }
            assert_matches_oracle(
                actual,
                &expected,
                5e-3,
                &format!("dflash2_noncausal_ring_past{past}_nq{nq}"),
            );
        }
    }

    #[test]
    fn fp16_local_window_vector_preserves_partition_alignment_and_occupancy() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let n_heads = 6usize;
        let n_kv = 2usize;
        let blk = 256usize;
        let n_pages = 5usize;
        let length = 1023usize;
        let window = 3i32;
        let table: [i32; 5] = [3, 1, 4, 0, 2];

        for &d in &[64usize, 96, 128, 256] {
            let scale = 1.0f32 / (d as f32).sqrt();
            for &(nq, causal) in &[(1usize, true), (8, false), (8, true)] {
                let past = length - nq;
                let mut plan = Plan::new(Vec::new());
                let mut ctx = make_gpu_ctx(&mut plan, &stream);
                let mut rng = Lcg::new(0x1023_0003u64 ^ ((d as u64) << 16) ^ (nq as u64));

                let q_f32: Vec<f32> = (0..n_heads * nq * d)
                    .map(|_| rng.next_f32(-0.3, 0.3))
                    .collect();
                let k_f32: Vec<f32> = (0..n_pages * blk * n_kv * d)
                    .map(|_| rng.next_f32(-0.3, 0.3))
                    .collect();
                let v_f32: Vec<f32> = (0..n_pages * blk * n_kv * d)
                    .map(|_| rng.next_f32(-2000.0, 2000.0))
                    .collect();
                let nk_f32: Vec<f32> = (0..n_kv * nq * d)
                    .map(|_| rng.next_f32(-0.3, 0.3))
                    .collect();
                let nv_f32: Vec<f32> = (0..n_kv * nq * d)
                    .map(|_| rng.next_f32(-2000.0, 2000.0))
                    .collect();

                let mut pos = vec![-1i32; nq + 5];
                pos[0] = past as i32;
                pos[1] = nq as i32;
                pos[2] = n_pages as i32;
                pos[3] = 0;
                pos[4] = 0;

                let q_arr = f32_array(&mut ctx, &q_f32, &[1, n_heads as i32, nq as i32, d as i32]);
                let k_arr = f32_array(
                    &mut ctx,
                    &k_f32,
                    &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
                );
                let v_arr = f32_array(
                    &mut ctx,
                    &v_f32,
                    &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
                );
                let nk_arr = f32_array(&mut ctx, &nk_f32, &[1, n_kv as i32, nq as i32, d as i32]);
                let nv_arr = f32_array(&mut ctx, &nv_f32, &[1, n_kv as i32, nq as i32, d as i32]);
                let q = ctx.astype(q_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
                let kc = ctx.astype(k_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
                let vc = ctx.astype(v_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
                let nk = ctx.astype(nk_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
                let nv = ctx.astype(nv_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
                let bt = i32_array(&mut ctx, &table, &[1, n_pages as i32]);
                let pos_arr = i32_array(&mut ctx, &pos, &[pos.len() as i32]);

                let arrays = [q, kc, vc, bt, nk, nv, pos_arr];
                let out = super::vector(
                    &mut ctx,
                    &arrays,
                    n_heads as i32,
                    n_kv as i32,
                    d as i32,
                    blk as i32,
                    n_pages as i32,
                    0,
                    nq as i32,
                    length as i32,
                    causal,
                    window,
                    scale,
                )
                .expect("window=3 paged_attention::vector");

                // Compare bit-for-bit against MLX FP32 SDPA with the exact additive mask.
                let mut dense_k = vec![0.0f32; n_heads * length * d];
                let mut dense_v = vec![0.0f32; n_heads * length * d];
                let ratio = n_heads / n_kv;
                for h in 0..n_heads {
                    let kh = h / ratio;
                    for t in 0..length {
                        for j in 0..d {
                            let (kv_val, vv_val) = if t < past {
                                let page = table[t / blk] as usize;
                                let off = t % blk;
                                let idx = ((page * blk + off) * n_kv + kh) * d + j;
                                (k_f32[idx], v_f32[idx])
                            } else {
                                let idx = (kh * nq + (t - past)) * d + j;
                                (nk_f32[idx], nv_f32[idx])
                            };
                            dense_k[(h * length + t) * d + j] = kv_val;
                            dense_v[(h * length + t) * d + j] = vv_val;
                        }
                    }
                }
                let q_ref = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                let k_dense_f32 = f32_array(
                    &mut ctx,
                    &dense_k,
                    &[1, n_heads as i32, length as i32, d as i32],
                );
                let v_dense_f32 = f32_array(
                    &mut ctx,
                    &dense_v,
                    &[1, n_heads as i32, length as i32, d as i32],
                );
                let k_f16 = ctx
                    .astype(k_dense_f32, mlx::mlx_dtype__MLX_FLOAT16)
                    .unwrap();
                let v_f16 = ctx
                    .astype(v_dense_f32, mlx::mlx_dtype__MLX_FLOAT16)
                    .unwrap();
                let k_ref = ctx.astype(k_f16, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                let v_ref = ctx.astype(v_f16, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                let mut mask = vec![0.0f32; nq * length];
                for qi in 0..nq {
                    let row = past + qi;
                    for col in 0..length {
                        if (causal && col > row) || col + (window as usize) <= row {
                            mask[qi * length + col] = f32::NEG_INFINITY;
                        }
                    }
                }
                let mask_arr = f32_array(&mut ctx, &mask, &[1, 1, nq as i32, length as i32]);
                let ref_f32 = ctx
                    .emit(|res, s| unsafe {
                        mlx::mlx_fast_scaled_dot_product_attention(
                            res,
                            q_ref,
                            k_ref,
                            v_ref,
                            scale,
                            c"".as_ptr(),
                            mask_arr,
                            mlx::mlx_array {
                                ctx: std::ptr::null_mut(),
                            },
                            false,
                            s,
                        )
                    })
                    .unwrap();
                let ref_f16 = ctx.astype(ref_f32, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
                let out_c = ctx.contiguous(out).unwrap();
                let ref_c = ctx.contiguous(ref_f16).unwrap();
                let mut outs = VectorArray::new();
                outs.append(out_c);
                outs.append(ref_c);
                crate::mlx::eval(&outs).unwrap();
                let actual_bits = unsafe {
                    std::slice::from_raw_parts(
                        mlx::mlx_array_data_float16(out_c).cast::<u16>(),
                        n_heads * nq * d,
                    )
                };
                let ref_bits = unsafe {
                    std::slice::from_raw_parts(
                        mlx::mlx_array_data_float16(ref_c).cast::<u16>(),
                        n_heads * nq * d,
                    )
                };
                assert_eq!(
                    actual_bits, ref_bits,
                    "d={d}, nq={nq}, causal={causal}: bit-exact FP16 parity with MLX FP32 SDPA failed"
                );
            }
        }
    }

    #[test]
    fn fused_gqa4_d128_unpatched_and_patched_match_fp32_reference() {
        let Some(stream) = GpuStream::new() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !super::gpu_stream(&ctx).unwrap() {
            return;
        }
        let heads = 16i32;
        let head = 128i32;
        let block = 16i32;
        let num_pages = 6i32;
        let past = 40i32;
        let max_blocks = 4i32;
        let scale = (head as f32).sqrt().recip();

        let make_f16 = |ctx: &mut TranslationContext, shape: &[i32], seed: u32| -> mlx::mlx_array {
            let n: usize = shape.iter().map(|&x| x as usize).product();
            let mut s = seed;
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    (((s >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.5
                })
                .collect();
            let f32_arr = f32_array(ctx, &vals, shape);
            ctx.astype(f32_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap()
        };

        let table_host = [0i32, 3, 1, 2]; // physical page 0 holds logical tokens 0..16 (slot 0!)
        let table = i32_array(&mut ctx, &table_host, &[1, max_blocks]);

        for &kv_heads in &[2i32, 4] {
            let keys = make_f16(
                &mut ctx,
                &[num_pages, block, kv_heads, head],
                11 + kv_heads as u32,
            );
            let values = make_f16(
                &mut ctx,
                &[num_pages, block, kv_heads, head],
                29 + kv_heads as u32,
            );

            for &nq in &[4i32, 8] {
                let query = make_f16(&mut ctx, &[1, heads, nq, head], 101 + nq as u32);
                let new_key = make_f16(&mut ctx, &[1, kv_heads, nq, head], 203 + nq as u32);
                let new_value = make_f16(&mut ctx, &[1, kv_heads, nq, head], 307 + nq as u32);

                for &causal in &[false, true] {
                    for &patched in &[false, true] {
                        // When patched == false, position[4] == 0 and position[5..] == -1:
                        // the old off-by-one bug read position[4] as a patch slot (0) and
                        // overwrote physical slot 0 with new_key[0]!
                        let mut pos = vec![past, nq, max_blocks, 0, if patched { nq } else { 0 }];
                        if patched {
                            // Patch physical slot 0 and slot 17 with new_key[0] and new_key[1], etc.
                            for j in 0..nq {
                                pos.push(if j == 0 {
                                    0
                                } else if j == 1 {
                                    17
                                } else {
                                    -1
                                });
                            }
                        } else {
                            pos.extend(std::iter::repeat_n(-1, nq as usize));
                        }
                        let position = i32_array(&mut ctx, &pos, &[pos.len() as i32]);
                        let arrays = [query, keys, values, table, new_key, new_value, position];
                        let out = super::vector_with_gqa4_d128(
                            &mut ctx,
                            &arrays,
                            heads,
                            kv_heads,
                            head,
                            block,
                            max_blocks,
                            0,
                            nq,
                            past + nq,
                            causal,
                            -1,
                            scale,
                            true,
                        )
                        .unwrap();
                        let out_default = super::vector_with_gqa4_d128(
                            &mut ctx,
                            &arrays,
                            heads,
                            kv_heads,
                            head,
                            block,
                            max_blocks,
                            0,
                            nq,
                            past + nq,
                            causal,
                            -1,
                            scale,
                            false,
                        )
                        .unwrap();

                        // Reference: gather logical K/V on CPU-equivalent MLX ops with exact patch rule.
                        let q_f32 = ctx.astype(query, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                        let k_f32 = ctx.astype(keys, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                        let v_f32 = ctx.astype(values, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                        let nk_f32 = ctx.astype(new_key, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                        let nv_f32 = ctx.astype(new_value, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                        let out_f32 = ctx.astype(out, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                        let out_def_f32 = ctx
                            .astype(out_default, mlx::mlx_dtype__MLX_FLOAT32)
                            .unwrap();
                        let out_c = ctx.contiguous(out_f32).unwrap();
                        let out_def_c = ctx.contiguous(out_def_f32).unwrap();
                        let q_c = ctx.contiguous(q_f32).unwrap();
                        let k_c = ctx.contiguous(k_f32).unwrap();
                        let v_c = ctx.contiguous(v_f32).unwrap();
                        let nk_c = ctx.contiguous(nk_f32).unwrap();
                        let nv_c = ctx.contiguous(nv_f32).unwrap();
                        let mut all = VectorArray::new();
                        for a in [out_c, out_def_c, q_c, k_c, v_c, nk_c, nv_c] {
                            all.append(a);
                        }
                        crate::mlx::eval(&all).unwrap();

                        let read = |a: mlx::mlx_array, len: usize| -> &[f32] {
                            unsafe {
                                std::slice::from_raw_parts(mlx::mlx_array_data_float32(a), len)
                            }
                        };
                        let got = read(out_c, (heads * nq * head) as usize);
                        let got_def = read(out_def_c, (heads * nq * head) as usize);
                        let q_h = read(q_c, (heads * nq * head) as usize);
                        let k_h = read(k_c, (num_pages * block * kv_heads * head) as usize);
                        let v_h = read(v_c, (num_pages * block * kv_heads * head) as usize);
                        let nk_h = read(nk_c, (kv_heads * nq * head) as usize);
                        let nv_h = read(nv_c, (kv_heads * nq * head) as usize);

                        let gqa = (heads / kv_heads) as usize;
                        let total = (past + nq) as usize;
                        let mut max_err = 0.0f32;
                        for h in 0..heads as usize {
                            let kh = h / gqa;
                            for r in 0..nq as usize {
                                let lim = if causal { past as usize + r + 1 } else { total };
                                let mut scores = vec![0.0f64; lim];
                                let mut max_s = f64::NEG_INFINITY;
                                for (t, slot_score) in scores.iter_mut().enumerate() {
                                    let mut src_row = t as i32 - past;
                                    let mut phys_slot = -1i32;
                                    if t < past as usize {
                                        let p = table_host[t / block as usize];
                                        phys_slot = p * block + (t as i32 % block);
                                        if patched {
                                            for j in 0..nq as usize {
                                                if pos[5 + j] == phys_slot {
                                                    src_row = j as i32;
                                                }
                                            }
                                        }
                                    }
                                    let mut dot = 0.0f64;
                                    for d_i in 0..head as usize {
                                        let qv =
                                            q_h[(h * nq as usize + r) * head as usize + d_i] as f64;
                                        let kv = if src_row >= 0 {
                                            nk_h[(kh * nq as usize + src_row as usize)
                                                * head as usize
                                                + d_i]
                                                as f64
                                        } else {
                                            k_h[(phys_slot as usize * kv_heads as usize + kh)
                                                * head as usize
                                                + d_i]
                                                as f64
                                        };
                                        dot += qv * kv;
                                    }
                                    let s = dot * scale as f64;
                                    *slot_score = s;
                                    if s > max_s {
                                        max_s = s;
                                    }
                                }
                                let mut denom = 0.0f64;
                                for s in &mut scores {
                                    *s = (*s - max_s).exp();
                                    denom += *s;
                                }
                                for d_i in 0..head as usize {
                                    let mut acc = 0.0f64;
                                    for (t, &w) in scores.iter().enumerate() {
                                        let mut src_row = t as i32 - past;
                                        let mut phys_slot = -1i32;
                                        if t < past as usize {
                                            let p = table_host[t / block as usize];
                                            phys_slot = p * block + (t as i32 % block);
                                            if patched {
                                                for j in 0..nq as usize {
                                                    if pos[5 + j] == phys_slot {
                                                        src_row = j as i32;
                                                    }
                                                }
                                            }
                                        }
                                        let vv = if src_row >= 0 {
                                            nv_h[(kh * nq as usize + src_row as usize)
                                                * head as usize
                                                + d_i]
                                                as f64
                                        } else {
                                            v_h[(phys_slot as usize * kv_heads as usize + kh)
                                                * head as usize
                                                + d_i]
                                                as f64
                                        };
                                        acc += (w / denom) * vv;
                                    }
                                    let idx = (h * nq as usize + r) * head as usize + d_i;
                                    let g = got[idx];
                                    let gd = got_def[idx];
                                    assert!(
                                        g.is_finite() && gd.is_finite(),
                                        "non-finite output kv_heads={kv_heads} nq={nq} causal={causal} patched={patched} h={h} r={r} d={d_i}: g={g} gd={gd}"
                                    );
                                    max_err =
                                        max_err.max((g - acc as f32).abs()).max((g - gd).abs());
                                }
                            }
                        }
                        assert!(
                            max_err < 3e-3,
                            "FUSED_GQA4_D128 mismatch kv_heads={kv_heads} nq={nq} causal={causal} patched={patched}: max_err={max_err}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fused_gqa4_d128_zero_mass_neg_inf_logits_nonfinite_v_matches_default() {
        let Some(stream) = GpuStream::new() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !super::gpu_stream(&ctx).unwrap() {
            return;
        }
        ctx.set_trace_enabled_for_test(true);
        let heads = 16i32;
        let kv_heads = 4i32;
        let head = 128i32;
        let block = 16i32;
        let num_pages = 2i32;
        let past = 8i32;
        // nq = 8 is eligible on both NAX (M5+) and non-NAX (M4) GPUs.
        let nq = 8i32;
        let max_blocks = 2i32;
        // q = 2, k = -1, scale = 3e38 -> every score overflows to -Inf, so mass == 0.0.
        let scale = 3e38_f32;

        let make_const_f16 =
            |ctx: &mut TranslationContext, shape: &[i32], val: f32| -> mlx::mlx_array {
                let n: usize = shape.iter().map(|&x| x as usize).product();
                let a = f32_array(ctx, &vec![val; n], shape);
                ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT16).unwrap()
            };

        let query = make_const_f16(&mut ctx, &[1, heads, nq, head], 2.0);
        let keys = make_const_f16(&mut ctx, &[num_pages, block, kv_heads, head], -1.0);
        let new_key = make_const_f16(&mut ctx, &[1, kv_heads, nq, head], -1.0);

        let v_shape = [num_pages, block, kv_heads, head];
        let mut v_host = vec![1.0_f32; v_shape.iter().map(|&x| x as usize).product()];
        for kh in 0..kv_heads as usize {
            let base = kh * head as usize; // slot 0 (visible to all causal & non-causal rows)
            v_host[base] = f32::INFINITY;
            v_host[base + 1] = f32::NEG_INFINITY;
            v_host[base + 2] = f32::NAN;
        }
        let values = {
            let a = f32_array(&mut ctx, &v_host, &v_shape);
            ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT16).unwrap()
        };
        let new_value = make_const_f16(&mut ctx, &[1, kv_heads, nq, head], 1.0);
        let table = i32_array(&mut ctx, &[0, 1], &[1, max_blocks]);
        let mut pos = vec![past, nq, max_blocks, 0, 0];
        pos.extend(std::iter::repeat_n(-1, nq as usize));
        let position = i32_array(&mut ctx, &pos, &[pos.len() as i32]);
        let arrays = [query, keys, values, table, new_key, new_value, position];

        for &causal in &[false, true] {
            let _ = ctx.take_path_mark();
            let out_fused = super::vector_with_gqa4_d128(
                &mut ctx,
                &arrays,
                heads,
                kv_heads,
                head,
                block,
                max_blocks,
                0,
                nq,
                past + nq,
                causal,
                -1,
                scale,
                true,
            )
            .unwrap();
            assert!(
                matches!(
                    ctx.take_path_mark(),
                    Some(crate::trace::PathMark::Fast("mlx_paged_gqa4_d128_fused"))
                ),
                "expected fused GQA-4 D=128 kernel to dispatch (causal={causal}, nq={nq})"
            );
            let out_default = super::vector_with_gqa4_d128(
                &mut ctx,
                &arrays,
                heads,
                kv_heads,
                head,
                block,
                max_blocks,
                0,
                nq,
                past + nq,
                causal,
                -1,
                scale,
                false,
            )
            .unwrap();
            let fused_cast = ctx.astype(out_fused, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            let fused_f32 = ctx.contiguous(fused_cast).unwrap();
            let def_cast = ctx
                .astype(out_default, mlx::mlx_dtype__MLX_FLOAT32)
                .unwrap();
            let def_f32 = ctx.contiguous(def_cast).unwrap();
            let mut all = VectorArray::new();
            all.append(fused_f32);
            all.append(def_f32);
            crate::mlx::eval(&all).unwrap();

            let len = (heads * nq * head) as usize;
            let got =
                unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(fused_f32), len) };
            let got_def =
                unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(def_f32), len) };
            for h in 0..heads as usize {
                for r in 0..nq as usize {
                    for d_i in 0..head as usize {
                        let idx = (h * nq as usize + r) * head as usize + d_i;
                        if d_i < 3 {
                            assert!(
                                got[idx].is_nan() && got_def[idx].is_nan(),
                                "causal={causal} h={h} r={r} d={d_i}: expected NaN for 0 * nonfinite V, got fused={} default={}",
                                got[idx],
                                got_def[idx]
                            );
                        } else {
                            assert_eq!(
                                got[idx], 0.0,
                                "causal={causal} h={h} r={r} d={d_i}: expected 0.0 for finite V, got {}",
                                got[idx]
                            );
                            assert_eq!(got[idx], got_def[idx]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fused_gqa4_d128_chained_rescale_underflow_zero_times_inf_matches_default() {
        let Some(stream) = GpuStream::new() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !super::gpu_stream(&ctx).unwrap() {
            return;
        }
        ctx.set_trace_enabled_for_test(true);
        let heads = 16i32;
        let kv_heads = 4i32;
        let head = 128i32;
        let block = 16i32;
        let num_pages = 2i32;
        let past = 16i32;
        // nq = 8 is eligible on both NAX (M5+) and non-NAX (M4) GPUs.
        let nq = 8i32;
        let max_blocks = 2i32;
        let scale = 1.0_f32;

        // Partition 0 visits tokens 0 (-120), 8 (-60), 16 (0). Each online rescale factor
        // exp(-60) is nonzero in FP32, but the final weight exp(-120) underflows to 0.0,
        // so V[token 0, d=0] = +Inf must yield NaN (0 * Inf = NaN), not +Inf.
        let mut q_host = vec![0.0_f32; (heads * nq * head) as usize];
        for h in 0..heads as usize {
            for r in 0..nq as usize {
                q_host[(h * nq as usize + r) * head as usize] = 1.0;
            }
        }
        let k_shape = [num_pages, block, kv_heads, head];
        let mut k_host = vec![0.0_f32; k_shape.iter().map(|&x| x as usize).product()];
        for t in 0..past as usize {
            let val = if t == 8 { -60.0_f32 } else { -120.0_f32 };
            for kh in 0..kv_heads as usize {
                k_host[(t * kv_heads as usize + kh) * head as usize] = val;
            }
        }
        let nk_host = vec![0.0_f32; (kv_heads * nq * head) as usize];

        let mut v_host = vec![0.0_f32; k_shape.iter().map(|&x| x as usize).product()];
        for kh in 0..kv_heads as usize {
            v_host[kh * head as usize] = f32::INFINITY;
        }
        let nv_host = vec![0.0_f32; (kv_heads * nq * head) as usize];

        let to_f16 = |ctx: &mut TranslationContext, data: &[f32], shape: &[i32]| {
            let a = f32_array(ctx, data, shape);
            ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT16).unwrap()
        };
        let query = to_f16(&mut ctx, &q_host, &[1, heads, nq, head]);
        let keys = to_f16(&mut ctx, &k_host, &k_shape);
        let values = to_f16(&mut ctx, &v_host, &k_shape);
        let new_key = to_f16(&mut ctx, &nk_host, &[1, kv_heads, nq, head]);
        let new_value = to_f16(&mut ctx, &nv_host, &[1, kv_heads, nq, head]);
        let table = i32_array(&mut ctx, &[0, 1], &[1, max_blocks]);
        let mut pos = vec![past, nq, max_blocks, 0, 0];
        pos.extend(std::iter::repeat_n(-1, nq as usize));
        let position = i32_array(&mut ctx, &pos, &[pos.len() as i32]);
        let arrays = [query, keys, values, table, new_key, new_value, position];

        for &causal in &[false, true] {
            let _ = ctx.take_path_mark();
            let out_fused = super::vector_with_gqa4_d128(
                &mut ctx,
                &arrays,
                heads,
                kv_heads,
                head,
                block,
                max_blocks,
                0,
                nq,
                past + nq,
                causal,
                -1,
                scale,
                true,
            )
            .unwrap();
            assert!(
                matches!(
                    ctx.take_path_mark(),
                    Some(crate::trace::PathMark::Fast("mlx_paged_gqa4_d128_fused"))
                ),
                "expected fused GQA-4 D=128 kernel to dispatch (causal={causal}, nq={nq})"
            );
            let out_default = super::vector_with_gqa4_d128(
                &mut ctx,
                &arrays,
                heads,
                kv_heads,
                head,
                block,
                max_blocks,
                0,
                nq,
                past + nq,
                causal,
                -1,
                scale,
                false,
            )
            .unwrap();
            let fused_cast = ctx.astype(out_fused, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            let fused_f32 = ctx.contiguous(fused_cast).unwrap();
            let def_cast = ctx
                .astype(out_default, mlx::mlx_dtype__MLX_FLOAT32)
                .unwrap();
            let def_f32 = ctx.contiguous(def_cast).unwrap();
            let mut all = VectorArray::new();
            all.append(fused_f32);
            all.append(def_f32);
            crate::mlx::eval(&all).unwrap();

            let len = (heads * nq * head) as usize;
            let got =
                unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(fused_f32), len) };
            let got_def =
                unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(def_f32), len) };
            for h in 0..heads as usize {
                for r in 0..nq as usize {
                    for d_i in 0..head as usize {
                        let idx = (h * nq as usize + r) * head as usize + d_i;
                        if d_i == 0 {
                            assert!(
                                got[idx].is_nan() && got_def[idx].is_nan(),
                                "causal={causal} h={h} r={r} d=0: expected NaN for underflowed 0 * Inf, got fused={} default={}",
                                got[idx],
                                got_def[idx]
                            );
                        } else {
                            assert_eq!(got[idx], 0.0);
                            assert_eq!(got[idx], got_def[idx]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn qwen4_sparse_attn_gqa8_strided_lazy_views_match_contiguous() {
        let Some(stream) = GpuStream::new() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !super::gpu_stream(&ctx).unwrap()
            || !crate::ops::packed_matmul::supports_nax_matmul(&ctx)
        {
            return;
        }
        let nq = 3i32;
        let past = 16i32;
        let block = 256i32;
        let capacity = 8i32;
        let scale = (256.0f32).sqrt().recip();

        let make_f16 = |ctx: &mut TranslationContext, shape: &[i32], seed: u32| -> mlx::mlx_array {
            let n: usize = shape.iter().map(|&x| x as usize).product();
            let mut s = seed;
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    (((s >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.4
                })
                .collect();
            let f32_arr = f32_array(ctx, &vals, shape);
            ctx.astype(f32_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap()
        };

        let kc = make_f16(&mut ctx, &[1, block, 2, 256], 5);
        let vc = make_f16(&mut ctx, &[1, block, 2, 256], 7);
        let table = i32_array(&mut ctx, &[0], &[1, 1]);
        let ids = i32_array(
            &mut ctx,
            &[
                0, 3, 7, 15, 16, -1, -1, -1, 1, 4, 16, 17, -1, -1, -1, -1, 2, 5, 16, 17, 18, -1,
                -1, -1,
            ],
            &[nq, capacity],
        );
        let counts = i32_array(&mut ctx, &[5, 4, 5], &[nq]);

        // Build lazy non-contiguous strided views (step-2 along nq + misaligned odd FP16 offset).
        let q_big = make_f16(&mut ctx, &[1, 16, nq * 2, 257], 13);
        let nk_big = make_f16(&mut ctx, &[1, 2, nq * 2, 257], 17);
        let nv_big = make_f16(&mut ctx, &[1, 2, nq * 2, 257], 19);

        let slice_misaligned_strided =
            |ctx: &mut TranslationContext, a: mlx::mlx_array, h: i32| -> mlx::mlx_array {
                // Slice last dim [1..257] (odd byte offset = 2, not 8-byte aligned) and stride 2 on nq.
                let start = [0i32, 0, 0, 1];
                let stop = [1i32, h, nq * 2, 257];
                let stride = [1i32, 1, 2, 1];
                ctx.emit(|res, s| unsafe {
                    mlx::mlx_slice(
                        res,
                        a,
                        start.as_ptr(),
                        4,
                        stop.as_ptr(),
                        4,
                        stride.as_ptr(),
                        4,
                        s,
                    )
                })
                .unwrap()
            };

        let q_strided = slice_misaligned_strided(&mut ctx, q_big, 16);
        let nk_strided = slice_misaligned_strided(&mut ctx, nk_big, 2);
        let nv_strided = slice_misaligned_strided(&mut ctx, nv_big, 2);

        let q_contig = ctx.contiguous(q_strided).unwrap();
        let nk_contig = ctx.contiguous(nk_strided).unwrap();
        let nv_contig = ctx.contiguous(nv_strided).unwrap();

        let out_strided = super::qwen4_sparse_attn_gqa8(
            &mut ctx,
            q_strided,
            kc,
            vc,
            table,
            nk_strided,
            nv_strided,
            ids,
            counts,
            past,
            nq as u32,
            block as u32,
            capacity as u32,
            scale,
        )
        .unwrap();
        let out_contig = super::qwen4_sparse_attn_gqa8(
            &mut ctx,
            q_contig,
            kc,
            vc,
            table,
            nk_contig,
            nv_contig,
            ids,
            counts,
            past,
            nq as u32,
            block as u32,
            capacity as u32,
            scale,
        )
        .unwrap();

        let mut both = VectorArray::new();
        both.append(out_strided);
        both.append(out_contig);
        crate::mlx::eval(&both).unwrap();
        let a = unsafe {
            std::slice::from_raw_parts(
                mlx::mlx_array_data_float16(out_strided).cast::<u16>(),
                (nq * 16 * 256) as usize,
            )
        };
        let b = unsafe {
            std::slice::from_raw_parts(
                mlx::mlx_array_data_float16(out_contig).cast::<u16>(),
                (nq * 16 * 256) as usize,
            )
        };
        assert_eq!(
            a, b,
            "qwen4_sparse_attn_gqa8 lazy misaligned/strided views must match contiguous inputs bit-for-bit"
        );
    }

    #[test]
    fn sparse_sdpa_sanitize_and_fixup_handle_finite_nonfin_and_all_masked_rows() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let num_heads = 4i32;
        let kh_heads = 2i32;
        let nq = 3i32;
        let s_len = 4i32;
        let d = 8i32;
        let scale = (d as f32).sqrt().recip();

        let q_vals: Vec<f32> = (0..(num_heads * nq * d) as usize)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
            .collect();
        let mut k_vals: Vec<f32> = (0..(kh_heads * s_len * d) as usize)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.3)
            .collect();
        let mut v_vals: Vec<f32> = (0..(kh_heads * s_len * d) as usize)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.2)
            .collect();
        // Row 0: keys 0,1 allowed (key 2 masked with -Inf, key 3 masked with -Inf).
        // Row 1: ALL keys masked with -Inf (must output exact 0.0 even when inputs are finite).
        // Row 2: key 2 allowed (will contain NaN/Inf in the non-finite case).
        let mask_vals: Vec<f32> = vec![
            0.0,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
        ];

        for dt in [mlx::mlx_dtype__MLX_FLOAT32, mlx::mlx_dtype__MLX_FLOAT16] {
            for inject_nonfin in [false, true] {
                let mut k_case = k_vals.clone();
                let mut v_case = v_vals.clone();
                if inject_nonfin {
                    // Put NaN in key 2 of kv-head 0 (masked out on row 0, selected on row 2)
                    // and +Inf in key 3 of kv-head 1 (masked out on all rows).
                    k_case[(2 * d) as usize] = f32::NAN;
                    v_case[(2 * d + 1) as usize] = f32::INFINITY;
                    k_case[((s_len + 3) * d) as usize] = f32::INFINITY;
                    v_case[((s_len + 3) * d) as usize] = f32::NAN;
                }
                let to_dt = |ctx: &mut TranslationContext, vals: &[f32], shape: &[i32]| {
                    let a = f32_array(ctx, vals, shape);
                    if dt == mlx::mlx_dtype__MLX_FLOAT16 {
                        ctx.astype(a, dt).unwrap()
                    } else {
                        a
                    }
                };
                let q = to_dt(&mut ctx, &q_vals, &[1, num_heads, nq, d]);
                let k = to_dt(&mut ctx, &k_case, &[1, kh_heads, s_len, d]);
                let v = to_dt(&mut ctx, &v_case, &[1, kh_heads, s_len, d]);
                let m = to_dt(&mut ctx, &mask_vals, &[1, 1, nq, s_len]);

                let [k_clean, v_clean, bad_flag] =
                    super::sparse_sdpa_sanitize(&mut ctx, q, k, v, m, scale).unwrap();
                let fast_o = ctx
                    .emit(|res, s| unsafe {
                        mlx::mlx_fast_scaled_dot_product_attention(
                            res,
                            q,
                            k_clean,
                            v_clean,
                            scale,
                            c"array".as_ptr(),
                            m,
                            mlx::mlx_array {
                                ctx: std::ptr::null_mut(),
                            },
                            false,
                            s,
                        )
                    })
                    .unwrap();
                let out =
                    super::sparse_sdpa_nonfin_fixup(&mut ctx, q, k, v, m, fast_o, bad_flag, scale)
                        .unwrap();
                let out_f32 = ctx.astype(out, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                let mut arrs = VectorArray::new();
                arrs.append(out_f32);
                arrs.append(bad_flag);
                crate::mlx::eval(&arrs).unwrap();

                let flag = unsafe { *mlx::mlx_array_data_uint32(bad_flag) };
                assert_eq!(flag, u32::from(inject_nonfin));
                let got = unsafe {
                    std::slice::from_raw_parts(
                        mlx::mlx_array_data_float32(out_f32),
                        (num_heads * nq * d) as usize,
                    )
                };
                for h in 0..num_heads as usize {
                    // Row 0: keys 2,3 are masked out -> must always be finite!
                    for col in 0..d as usize {
                        let v0 = got[(h * nq as usize) * d as usize + col];
                        assert!(
                            v0.is_finite(),
                            "row 0 must ignore masked NaN/Inf (dt={dt}, nonfin={inject_nonfin}, h={h}, col={col}, got={v0})"
                        );
                    }
                    // Row 1: all keys masked with -Inf -> must always be exact 0.0!
                    for col in 0..d as usize {
                        let v1 = got[(h * nq as usize + 1) * d as usize + col];
                        assert_eq!(
                            v1, 0.0,
                            "all-masked row 1 must be exact 0.0 (dt={dt}, nonfin={inject_nonfin}, h={h}, col={col}, got={v1})"
                        );
                    }
                    // Row 2: kv-head 0 (heads 0,1) attends to key 2 which has NaN when inject_nonfin=true.
                    if inject_nonfin && h < 2 {
                        for col in 0..d as usize {
                            let v2 = got[(h * nq as usize + 2) * d as usize + col];
                            assert!(
                                v2.is_nan(),
                                "row 2 head {h} must propagate selected NaN (dt={dt}, col={col}, got={v2})"
                            );
                        }
                    } else {
                        for col in 0..d as usize {
                            let v2 = got[(h * nq as usize + 2) * d as usize + col];
                            assert!(
                                v2.is_finite(),
                                "row 2 head {h} must stay finite (dt={dt}, nonfin={inject_nonfin}, col={col}, got={v2})"
                            );
                        }
                    }
                }
            }
        }
        let _ = (&mut k_vals, &mut v_vals);
    }

    #[test]
    fn qwen4_sparse_attn_gqa8_prescale_replays_exact_ieee_on_nonfin_inputs() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let nq = 2i32;
        let past = 4i32;
        let block = 256i32;
        let capacity = 6i32;
        let scale = (256.0f32).sqrt().recip();

        let q_vals = vec![0.25f32; (16 * nq * 256) as usize];
        let mut kc_vals = vec![0.1f32; (block * 2 * 256) as usize];
        let mut vc_vals = vec![0.5f32; (block * 2 * 256) as usize];
        // Inject +Inf into past key 1 of kv-head 0 (which is selected on row 0, NOT on row 1)
        // and NaN into past value 2 of kv-head 1 (masked out on row 0, selected on row 1).
        kc_vals[2 * 256] = f32::INFINITY;
        vc_vals[(2 * 2 + 1) * 256] = f32::NAN;

        let to_f16 = |ctx: &mut TranslationContext, vals: &[f32], shape: &[i32]| {
            let a = f32_array(ctx, vals, shape);
            ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT16).unwrap()
        };
        let q = to_f16(&mut ctx, &q_vals, &[1, 16, nq, 256]);
        let kc = to_f16(&mut ctx, &kc_vals, &[1, block, 2, 256]);
        let vc = to_f16(&mut ctx, &vc_vals, &[1, block, 2, 256]);
        let table = i32_array(&mut ctx, &[0], &[1, 1]);
        let nk = to_f16(
            &mut ctx,
            &vec![0.1f32; (2 * nq * 256) as usize],
            &[1, 2, nq, 256],
        );
        let nv = to_f16(
            &mut ctx,
            &vec![0.5f32; (2 * nq * 256) as usize],
            &[1, 2, nq, 256],
        );
        let ids = i32_array(
            &mut ctx,
            &[0, 1, 4, -1, -1, -1, 0, 2, 4, 5, -1, -1],
            &[nq, capacity],
        );
        let counts = i32_array(&mut ctx, &[3, 4], &[nq]);

        let out = super::qwen4_sparse_attn_gqa8(
            &mut ctx,
            q,
            kc,
            vc,
            table,
            nk,
            nv,
            ids,
            counts,
            past,
            nq as u32,
            block as u32,
            capacity as u32,
            scale,
        )
        .unwrap();
        let out_f32 = ctx.astype(out, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
        let mut arrs = VectorArray::new();
        arrs.append(out_f32);
        crate::mlx::eval(&arrs).unwrap();
        let got = unsafe {
            std::slice::from_raw_parts(
                mlx::mlx_array_data_float32(out_f32),
                (nq * 16 * 256) as usize,
            )
        };
        // Row 0, head 0 (kv-head 0): key 1 has +Inf -> score=+Inf, exp(+Inf - +Inf)=NaN -> NaN!
        assert!(
            got[0].is_nan(),
            "row 0 head 0 should propagate NaN from +Inf key"
        );
        // Row 0, head 8 (kv-head 1): only keys 0,1,4 are selected; NaN is in value 2 -> finite!
        assert!(
            (got[8 * 256] - 0.5).abs() < 1e-2,
            "row 0 head 8 should remain finite ~0.5, got {}",
            got[8 * 256]
        );
        // Row 1, head 0 (kv-head 0): keys 0,2,4,5 (skips +Inf key 1) -> finite ~0.5!
        assert!(
            (got[16 * 256] - 0.5).abs() < 1e-2,
            "row 1 head 0 should remain finite ~0.5, got {}",
            got[16 * 256]
        );
        // Row 1, head 8 (kv-head 1): selects value 2 (NaN) -> NaN!
        assert!(
            got[(16 + 8) * 256].is_nan(),
            "row 1 head 8 should propagate NaN from selected value"
        );
    }

    #[test]
    fn sparse_sdpa_fixup_handles_score_neg_inf_overflow_and_huge_values() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        // Case A: Finite Q=1e20, K=-1e20, mask=0 -> selected scores overflow to -Inf.
        // Must output NaN (not false 0.0 as if all keys were masked).
        let q = f32_array(&mut ctx, &[1e20f32, 0.0, 0.0, 0.0], &[1, 1, 1, 4]);
        let k = f32_array(
            &mut ctx,
            &[-1e20f32, 0.0, 0.0, 0.0, -1e20f32, 0.0, 0.0, 0.0],
            &[1, 1, 2, 4],
        );
        let v = f32_array(
            &mut ctx,
            &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[1, 1, 2, 4],
        );
        let m = f32_array(&mut ctx, &[0.0f32, 0.0], &[1, 1, 1, 2]);
        let [kc, vc, bad_flag] = super::sparse_sdpa_sanitize(&mut ctx, q, k, v, m, 1.0).unwrap();
        let fast_o = ctx
            .emit(|res, s| unsafe {
                mlx::mlx_fast_scaled_dot_product_attention(
                    res,
                    q,
                    kc,
                    vc,
                    1.0,
                    c"array".as_ptr(),
                    m,
                    mlx::mlx_array {
                        ctx: std::ptr::null_mut(),
                    },
                    false,
                    s,
                )
            })
            .unwrap();
        let out =
            super::sparse_sdpa_nonfin_fixup(&mut ctx, q, k, v, m, fast_o, bad_flag, 1.0).unwrap();
        let mut arrs = VectorArray::new();
        arrs.append(out);
        arrs.append(bad_flag);
        crate::mlx::eval(&arrs).unwrap();
        assert_eq!(unsafe { *mlx::mlx_array_data_uint32(bad_flag) }, 1u32);
        let got_a = unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(out), 4) };
        assert!(
            got_a.iter().all(|x| x.is_nan()),
            "finite-input -Inf score overflow must yield NaN, got {got_a:?}"
        );

        // Case B: Huge finite V=3e38 across 2 equal-weight keys.
        // 3-pass normalized-weight replay must yield ~3e38 (not +Inf from (3e38+3e38)/2).
        let q2 = f32_array(&mut ctx, &[0.0f32; 4], &[1, 1, 1, 4]);
        let k2 = f32_array(&mut ctx, &[0.0f32; 8], &[1, 1, 2, 4]);
        let v2 = f32_array(&mut ctx, &[3e38f32; 8], &[1, 1, 2, 4]);
        let [kc2, vc2, bad2] = super::sparse_sdpa_sanitize(&mut ctx, q2, k2, v2, m, 1.0).unwrap();
        let fast_o2 = ctx
            .emit(|res, s| unsafe {
                mlx::mlx_fast_scaled_dot_product_attention(
                    res,
                    q2,
                    kc2,
                    vc2,
                    1.0,
                    c"array".as_ptr(),
                    m,
                    mlx::mlx_array {
                        ctx: std::ptr::null_mut(),
                    },
                    false,
                    s,
                )
            })
            .unwrap();
        let out2 =
            super::sparse_sdpa_nonfin_fixup(&mut ctx, q2, k2, v2, m, fast_o2, bad2, 1.0).unwrap();
        let mut arrs2 = VectorArray::new();
        arrs2.append(out2);
        arrs2.append(bad2);
        crate::mlx::eval(&arrs2).unwrap();
        assert_eq!(unsafe { *mlx::mlx_array_data_uint32(bad2) }, 1u32);
        let got_b = unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(out2), 4) };
        assert!(
            got_b
                .iter()
                .all(|&x| x.is_finite() && (x - 3e38f32).abs() / 3e38f32 < 1e-5),
            "normalized 3-pass fixup must preserve huge finite V=3e38, got {got_b:?}"
        );
    }

    #[test]
    fn qwen4_sparse_attn_gqa8_post_dot_scale_and_order_invariant_nonfin_v() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let to_f16 = |ctx: &mut TranslationContext, vals: &[f32], shape: &[i32]| {
            let a = f32_array(ctx, vals, shape);
            ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT16).unwrap()
        };

        // Case 1: Q=[60000, 60032, 0..], K0=[1, -1, 0..] (dot=-32) vs K1=[0..] (dot=0)
        // with scale=0.0625 -> exact scores are -2.0 vs 0.0 (no Q-prescale rounding blowup).
        let block = 256i32;
        let mut q_vals = vec![0.0f32; 16 * 256];
        for h in 0..16 {
            q_vals[h * 256] = 60000.0;
            q_vals[h * 256 + 1] = 60032.0;
        }
        let mut kc_vals = vec![0.0f32; (block * 2 * 256) as usize];
        let mut vc_vals = vec![0.0f32; (block * 2 * 256) as usize];
        // Token 0: K=[1, -1, 0..], V=1.0; Token 1: K=[0..], V=2.0.
        kc_vals[0] = 1.0;
        kc_vals[1] = -1.0;
        for d in 0..256 {
            vc_vals[d] = 1.0;
            vc_vals[(2 * 256) + d] = 2.0;
        }
        let q = to_f16(&mut ctx, &q_vals, &[1, 16, 1, 256]);
        let kc = to_f16(&mut ctx, &kc_vals, &[1, block, 2, 256]);
        let vc = to_f16(&mut ctx, &vc_vals, &[1, block, 2, 256]);
        let table = i32_array(&mut ctx, &[0], &[1, 1]);
        let nk = to_f16(&mut ctx, &vec![0.0f32; 2 * 256], &[1, 2, 1, 256]);
        let nv = to_f16(&mut ctx, &vec![0.0f32; 2 * 256], &[1, 2, 1, 256]);
        let ids = i32_array(&mut ctx, &[0, 1], &[1, 2]);
        let counts = i32_array(&mut ctx, &[2], &[1]);
        let out = super::qwen4_sparse_attn_gqa8(
            &mut ctx,
            q,
            kc,
            vc,
            table,
            nk,
            nv,
            ids,
            counts,
            2,
            1,
            block as u32,
            2,
            0.0625,
        )
        .unwrap();
        let out_f32 = ctx.astype(out, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
        let mut arrs = VectorArray::new();
        arrs.append(out_f32);
        crate::mlx::eval(&arrs).unwrap();
        let got = unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(out_f32), 256) };
        let w0 = (-2.0f32).exp();
        let expected = (w0 * 1.0 + 1.0 * 2.0) / (w0 + 1.0);
        assert!(
            (got[0] - expected).abs() < 2e-3,
            "post-dot scaling must preserve exact score=-2.0 (expected ~{expected}, got {})",
            got[0]
        );

        // Case 2: Large scale=1e36 with dot=256 (score=2.56e38 < FLT_MAX, but score*log2(e) overflows).
        // Must remain finite V=3.0 (not NaN).
        let q_big = to_f16(&mut ctx, &vec![1.0f32; 16 * 256], &[1, 16, 1, 256]);
        let kc_big = to_f16(
            &mut ctx,
            &vec![1.0f32; (block * 2 * 256) as usize],
            &[1, block, 2, 256],
        );
        let vc_big = to_f16(
            &mut ctx,
            &vec![3.0f32; (block * 2 * 256) as usize],
            &[1, block, 2, 256],
        );
        let out_big = super::qwen4_sparse_attn_gqa8(
            &mut ctx,
            q_big,
            kc_big,
            vc_big,
            table,
            nk,
            nv,
            ids,
            counts,
            2,
            1,
            block as u32,
            2,
            1e36,
        )
        .unwrap();
        let out_big_f32 = ctx.astype(out_big, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
        let mut arrs_big = VectorArray::new();
        arrs_big.append(out_big_f32);
        crate::mlx::eval(&arrs_big).unwrap();
        let got_big =
            unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(out_big_f32), 256) };
        assert!(
            (got_big[0] - 3.0).abs() < 1e-2,
            "scale=1e36 with dot=256 must not overflow via log2(e), got {}",
            got_big[0]
        );

        // Case 3: Order-invariance on non-finite V with scores [-120, -60, 0] and V=[+Inf, 1, 1]
        // for both ascending and descending key orders, and both single- and multi-partition runs.
        let mut q_ord = vec![0.0f32; 16 * 256];
        for h in 0..16 {
            q_ord[h * 256] = 1.0;
        }
        let mut kc_ord = vec![0.0f32; (block * 2 * 256) as usize];
        let mut vc_ord = vec![1.0f32; (block * 2 * 256) as usize];
        // Token 0: score=-120, V=+Inf; Token 1: score=-60, V=1; Token 2: score=0, V=1.
        kc_ord[0] = -120.0;
        kc_ord[2 * 256] = -60.0;
        kc_ord[4 * 256] = 0.0;
        vc_ord[..256].fill(f32::INFINITY);
        let q_o = to_f16(&mut ctx, &q_ord, &[1, 16, 1, 256]);
        let kc_o = to_f16(&mut ctx, &kc_ord, &[1, block, 2, 256]);
        let vc_o = to_f16(&mut ctx, &vc_ord, &[1, block, 2, 256]);
        for (cap, ord) in [
            (4i32, vec![0i32, 1, 2, -1]),
            (4i32, vec![2i32, 1, 0, -1]),
            (512i32, {
                let mut v = vec![-1i32; 512];
                v[0] = 0;
                v[1] = 1;
                v[2] = 2;
                v
            }),
            (512i32, {
                let mut v = vec![-1i32; 512];
                v[0] = 2;
                v[1] = 1;
                v[2] = 0;
                v
            }),
        ] {
            let ids_o = i32_array(&mut ctx, &ord, &[1, cap]);
            let cnt_o = i32_array(&mut ctx, &[cap], &[1]);
            let out_o = super::qwen4_sparse_attn_gqa8(
                &mut ctx,
                q_o,
                kc_o,
                vc_o,
                table,
                nk,
                nv,
                ids_o,
                cnt_o,
                3,
                1,
                block as u32,
                cap as u32,
                1.0,
            )
            .unwrap();
            let out_o_f32 = ctx.astype(out_o, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            let mut arrs_o = VectorArray::new();
            arrs_o.append(out_o_f32);
            crate::mlx::eval(&arrs_o).unwrap();
            let got_o =
                unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(out_o_f32), 256) };
            assert!(
                got_o[0].is_nan(),
                "non-finite V with underflowed weight must produce order-invariant NaN (cap={cap}, first={}, got={})",
                ord[0],
                got_o[0]
            );
        }

        // Case 4: Single-partition (nq=17) vs multi-partition (nq=1) replay must use identical
        // paired-half dot reduction so boundary cancellation matches bit-for-bit.
        let mut q_par = vec![0.0f32; 16 * 17 * 256];
        for h in 0..16 {
            for r in 0..17 {
                let base = (h * 17 + r) * 256;
                q_par[base] = 65504.0;
                q_par[base + 1] = 1.0;
                q_par[base + 128] = 65504.0;
            }
        }
        let mut kc_par = vec![0.0f32; (block * 2 * 256) as usize];
        let vc_par = vec![f32::INFINITY; (block * 2 * 256) as usize];
        for kh in 0..2 {
            let base = kh * 256;
            kc_par[base] = -65504.0;
            kc_par[base + 1] = -1.0;
            kc_par[base + 128] = 65504.0;
        }
        let kc_p = to_f16(&mut ctx, &kc_par, &[1, block, 2, 256]);
        let vc_p = to_f16(&mut ctx, &vc_par, &[1, block, 2, 256]);
        let q_p1 = to_f16(&mut ctx, &q_par[..16 * 256], &[1, 16, 1, 256]);
        let q_p17 = to_f16(&mut ctx, &q_par, &[1, 16, 17, 256]);
        let mut ids1_vec = vec![-1i32; 512];
        ids1_vec[0] = 0;
        let ids1 = i32_array(&mut ctx, &ids1_vec, &[1, 512]);
        let cnt1 = i32_array(&mut ctx, &[512], &[1]);
        let mut ids17_vec = vec![-1i32; 17 * 512];
        for r in 0..17 {
            ids17_vec[r * 512] = 0;
        }
        let ids17 = i32_array(&mut ctx, &ids17_vec, &[17, 512]);
        let cnt17 = i32_array(&mut ctx, &[512; 17], &[17]);
        let nk17 = to_f16(&mut ctx, &vec![0.0f32; 2 * 17 * 256], &[1, 2, 17, 256]);
        let nv17 = to_f16(&mut ctx, &vec![0.0f32; 2 * 17 * 256], &[1, 2, 17, 256]);
        let out_p1 = super::qwen4_sparse_attn_gqa8(
            &mut ctx,
            q_p1,
            kc_p,
            vc_p,
            table,
            nk,
            nv,
            ids1,
            cnt1,
            1,
            1,
            block as u32,
            512,
            200.0,
        )
        .unwrap();
        let out_p17 = super::qwen4_sparse_attn_gqa8(
            &mut ctx,
            q_p17,
            kc_p,
            vc_p,
            table,
            nk17,
            nv17,
            ids17,
            cnt17,
            1,
            17,
            block as u32,
            512,
            200.0,
        )
        .unwrap();
        let p1_f32 = ctx.astype(out_p1, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
        let p17_f32 = ctx.astype(out_p17, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
        let mut arrs_p = VectorArray::new();
        arrs_p.append(p1_f32);
        arrs_p.append(p17_f32);
        crate::mlx::eval(&arrs_p).unwrap();
        let got_p1 = unsafe { *mlx::mlx_array_data_float32(p1_f32) };
        let got_p17 = unsafe { *mlx::mlx_array_data_float32(p17_f32) };
        assert_eq!(
            got_p1.to_bits(),
            got_p17.to_bits(),
            "multi-partition (nq=1) and single-partition (nq=17) replay must agree bit-for-bit on paired-half cancellation: nq=1={got_p1}, nq=17={got_p17}"
        );
    }

    #[test]
    fn qwen4_qsa_indexer_ascending_matches_descending_set_and_small_visible_fastpath() {
        let Some(stream) = require_gpu_stream_or_skip() else {
            return;
        };
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let nq = 2i32;
        let head = 128i32;
        let heads = 4i32;
        let ratio = 4i32;
        let rotary_dim = 64i32;
        let positions = 256i32;
        let state_cap = 64i32;

        let make_f16 = |ctx: &mut TranslationContext, shape: &[i32], seed: u32| -> mlx::mlx_array {
            let n: usize = shape.iter().map(|&x| x as usize).product();
            let mut s = seed;
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    (((s >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.5
                })
                .collect();
            let f32_arr = f32_array(ctx, &vals, shape);
            ctx.astype(f32_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap()
        };

        // Test both cases:
        // 1) max_visible <= budget_blocks (small-visible score-skip fast path, old=20, budget_blocks=8)
        // 2) max_visible > budget_blocks (topk selection with ascending output order, old=120, budget_blocks=4)
        for (old, budget_blocks) in [(20i32, 8u32), (120i32, 4u32)] {
            let budget = (budget_blocks as i32) * ratio;
            let width = budget + ratio - 1;
            let q_in = make_f16(&mut ctx, &[nq, heads * head], 101);
            let k_in = make_f16(&mut ctx, &[nq, head], 103);
            let q_norm = make_f16(&mut ctx, &[head], 107);
            let k_norm = make_f16(&mut ctx, &[head], 109);
            let cos_t = make_f16(&mut ctx, &[positions, rotary_dim], 113);
            let sin_t = make_f16(&mut ctx, &[positions, rotary_dim], 127);
            let state = make_f16(&mut ctx, &[1, state_cap, head], 131);
            let pending = make_f16(&mut ctx, &[1, ratio - 1, head], 137);
            let epsilon = 1e-6f32;
            let scale = (head as f32).sqrt().recip();

            let [desc_ids, desc_cnt, desc_keys, desc_pend, _] = super::qwen4_qsa_indexer(
                &mut ctx,
                q_in,
                k_in,
                q_norm,
                k_norm,
                cos_t,
                sin_t,
                state,
                pending,
                nq as u32,
                old as u32,
                positions as u32,
                budget_blocks,
                width as u32,
                0,
                0,
                epsilon,
                scale,
                true,
            )
            .unwrap();
            let [asc_ids, asc_cnt, asc_keys, asc_pend, _] = super::qwen4_qsa_indexer(
                &mut ctx,
                q_in,
                k_in,
                q_norm,
                k_norm,
                cos_t,
                sin_t,
                state,
                pending,
                nq as u32,
                old as u32,
                positions as u32,
                budget_blocks,
                width as u32,
                0,
                0,
                epsilon,
                scale,
                false,
            )
            .unwrap();
            let mut arrs = VectorArray::new();
            arrs.append(desc_ids);
            arrs.append(desc_cnt);
            arrs.append(desc_keys);
            arrs.append(desc_pend);
            arrs.append(asc_ids);
            arrs.append(asc_cnt);
            arrs.append(asc_keys);
            arrs.append(asc_pend);
            crate::mlx::eval(&arrs).unwrap();

            let d_cnt = unsafe {
                std::slice::from_raw_parts(mlx::mlx_array_data_int32(desc_cnt), nq as usize)
            };
            let a_cnt = unsafe {
                std::slice::from_raw_parts(mlx::mlx_array_data_int32(asc_cnt), nq as usize)
            };
            let d_ids = unsafe {
                std::slice::from_raw_parts(
                    mlx::mlx_array_data_int32(desc_ids),
                    (nq * width) as usize,
                )
            };
            let a_ids = unsafe {
                std::slice::from_raw_parts(
                    mlx::mlx_array_data_int32(asc_ids),
                    (nq * width) as usize,
                )
            };
            assert_eq!(a_cnt, d_cnt);
            for row in 0..nq as usize {
                let c = a_cnt[row] as usize;
                let mut d_set: Vec<i32> =
                    d_ids[row * width as usize..row * width as usize + c].to_vec();
                let a_slice: Vec<i32> =
                    a_ids[row * width as usize..row * width as usize + c].to_vec();
                assert!(
                    a_slice.windows(2).all(|w| w[0] < w[1]),
                    "ascending QSA ids must be strictly increasing (old={old}, budget={budget_blocks}, row={row}): {a_slice:?}"
                );
                d_set.sort_unstable();
                assert_eq!(a_slice, d_set);
                if old == 20 {
                    assert_eq!(c, (old + row as i32 + 1) as usize);
                }
                for &pad in &a_ids[row * width as usize + c..(row + 1) * width as usize] {
                    assert_eq!(pad, -1);
                }
            }
        }
    }

    #[test]
    fn fused_gqa4_d128_query_and_nax_eligibility_policy() {
        use super::gqa4_d128_eligible;

        // Non-NAX (M4): queries in 7..=8 only; queries <= 6 (including 4, 5, 6) and >= 9 must be rejected.
        for q in 1..=16 {
            let expected = (7..=8).contains(&q);
            assert_eq!(
                gqa4_d128_eligible(16, 4, 128, q, 2048, false),
                expected,
                "non-NAX GQA-4 D=128 eligibility mismatch at queries={q}"
            );
            assert_eq!(
                gqa4_d128_eligible(16, 2, 128, q, 2048, false),
                expected,
                "non-NAX GQA-8 D=128 eligibility mismatch at queries={q}"
            );
        }
        assert!(!gqa4_d128_eligible(16, 4, 128, 5, 2048, false));
        assert!(gqa4_d128_eligible(16, 4, 128, 5, 2048, true));

        // NAX (M5+): queries in 4..=8 only; queries <= 3 and queries >= 9 must be rejected.
        for q in 1..=16 {
            let expected = (4..=8).contains(&q);
            assert_eq!(
                gqa4_d128_eligible(16, 4, 128, q, 2048, true),
                expected,
                "NAX GQA-4 D=128 eligibility mismatch at queries={q}"
            );
        }

        // Reject unsupported head_dim, GQA ratio, and effective_len > 4096.
        assert!(!gqa4_d128_eligible(16, 4, 256, 8, 2048, true));
        assert!(!gqa4_d128_eligible(16, 16, 128, 8, 2048, true));
        assert!(!gqa4_d128_eligible(16, 8, 128, 8, 2048, true));
        assert!(!gqa4_d128_eligible(16, 4, 128, 8, 4097, true));
        assert!(gqa4_d128_eligible(16, 4, 128, 8, 4096, true));
    }
}
