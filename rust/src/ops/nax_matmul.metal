// Metal 4.0 NAX (Neural Accelerator) quantized matrix multiplication kernels.
//
// Pure public Metal 4.0 (`<metal_stdlib>`, `<metal_tensor>`, `<MetalPerformancePrimitives>`):
//   1. `ort_mlx_nax_std_int4_*`: split-K NAX decode for standard `com.microsoft::MatMulNBits`
//      FP16 symmetric group-32 INT4 weights `[N, K/8]` (`uint32`) and scales `[N, K/32]` (`half`).
//   2. `ort_mlx_nax_packed_int4_*` / `ort_mlx_nax_packed_int3_*`: split-K NAX decode for
//      lane-packed `com.ort.mlx::PackedInt4MatMul` weights `[N/32, K/32, 32, 4|3]` (`uint32`)
//      and scales `[N/32, K/32, 8, 4]` (`half`).
//   3. `ort_mlx_nax_packed_prefill_*`: cooperative-tensor NAX prefill (`BM=64, BN=64, BK=64|32,
//      SG=2`) reading the same lane-packed INT4/INT3 weight layout directly.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

struct NaxMatMulParams {
    uint M;
    uint K;
    uint N;
    uint Groups;
};

kernel void ort_mlx_nax_copy_bytes(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ulong& nbytes [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsize [[threads_per_grid]]) {
    for (ulong i = gid; i < nbytes; i += gsize) {
        dst[i] = src[i];
    }
}

struct CopyStrided4F16Params {
    uint d1;
    uint d2;
    uint d3;
    uint _pad;
    long base_byte_offset;
    long s1;
    long s2;
    long s3;
};

kernel void ort_mlx_copy_strided4_f16(
    const device uchar* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant CopyStrided4F16Params& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.d1 * p.d2 * p.d3;
    if (tid >= total) {
        return;
    }
    const uint d = tid % p.d3;
    const uint rem = tid / p.d3;
    const uint r = rem % p.d2;
    const uint h = rem / p.d2;
    const long elem_off = long(h) * p.s1 + long(r) * p.s2 + long(d) * p.s3;
    const long byte_off = p.base_byte_offset + elem_off * 2;
    dst[tid] = *reinterpret_cast<const device half*>(src + byte_off);
}

inline half4 unpack_q4_noscale(ushort nib) {
    const ushort4 bits(
        (nib & 15u) | 0x6400u,
        ((nib >> 4) & 15u) | 0x6400u,
        ((nib >> 8) & 15u) | 0x6400u,
        ((nib >> 12) & 15u) | 0x6400u);
    return as_type<half4>(bits) - half4(1032.0h);
}

inline half4 unpack_std_int4_u16(ushort nib, half sc) {
    return unpack_q4_noscale(nib) * half4(sc);
}

inline half4 unpack_packed_int3_u16(ushort nib, half sc) {
    const ushort4 bits(
        (nib & 7u) | 0x6400u,
        ((nib >> 3) & 7u) | 0x6400u,
        ((nib >> 6) & 7u) | 0x6400u,
        ((nib >> 9) & 7u) | 0x6400u);
    return (as_type<half4>(bits) - half4(1028.0h)) * half4(sc);
}

// ============================================================================
// Sound per-output-row NAX prescale error-bound precomputation & fixup helpers
// ============================================================================
// For a quantized row (w_row, s_row) with `Groups` 32-element groups and split-K
// reduction factor `k_split`, the worst-case distance between a `PRESCALE=true`
// FP32 dot product (accumulating `half(q * s)` in `k_split` partial sums) and
// the exact `PRESCALE=false` FP32 post-scaled dot product satisfies (Higham):
//
//   |v_pre - v_post| <= C_w[row] * ||a||_2
//
// where (with zero hardware-rounding assumptions beyond IEEE-754 FP32 `u = 2^-24`):
//   w_ex  = float(q) * float(s_g)
//   w_pre = float(half(half(q) * s_g))
//   g_sub = ceil(Groups / k_split)
//   D_pre  = 32 * g_sub + max(k_split - 1, 0)
//   D_post = 33 + Groups
//   gamma(D) = (D * u) / (1 - D * u)
//   C_w[row] = 1.002 * ((1 + gamma(D_pre)) * ||w_pre - w_ex||_2
//                     + (gamma(D_pre) + gamma(D_post)) * ||w_ex||_2)
//
// Factor 1.002 absorbs FP32 rounding of `sqrt(sum)` and `||a||_2` computation.
// Stored as upward-rounded IEEE-754 binary16 so `float(c_w[row]) >= cw_f32`
// always holds while halving memory footprint and epilogue L1/L2 traffic.
inline half f32_to_f16_round_up(float x) {
    if (!(x <= 65504.0f)) {
        return half(INFINITY);
    }
    if (x <= 0.0f) {
        return half(0.0h);
    }
    half h = half(x);
    if (float(h) < x) {
        h = as_type<half>(ushort(as_type<ushort>(h) + 1u));
    }
    return h;
}

struct NaxRowNormParams {
    uint M;
    uint K;
};

// Pre-computes per-row L2 norms ||a[row, :]||_2 in FP32 so PRESCALE=true NAX
// kernels keep zero extra arithmetic or threadgroup memory in their hot K-loops.
// Grid: {M, 1, 1}, TG: {256, 1, 1}.
kernel void ort_mlx_nax_row_norm2(
    const device half* a [[buffer(0)]],
    device float* out_norm [[buffer(1)]],
    constant NaxRowNormParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
    const uint row = tgid;
    if (row >= p.M) {
        return;
    }
    const uint K = p.K;
    const device half* a_row = a + size_t(row) * K;
    const uint k4 = K >> 2u;
    const device half4* a4 = reinterpret_cast<const device half4*>(a_row);
    float acc = 0.0f;
    for (uint i = tid; i < k4; i += 256u) {
        const float4 v = float4(a4[i]);
        acc += dot(v, v);
    }
    const uint tail_start = k4 << 2u;
    if (tail_start + tid < K) {
        const float v = float(a_row[tail_start + tid]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    threadgroup float sg_sum[8];
    if (lane == 0u) {
        sg_sum[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float total = (lane < 8u) ? sg_sum[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) {
            out_norm[row] = sqrt(total);
        }
    }
}

struct NaxWeightErrParams {
    uint total_rows;
    uint Groups;
    uint k_split;
    uint flags;
};

kernel void ort_mlx_nax_compute_weight_err(
    const device uint* w [[buffer(0)]],
    const device half* s [[buffer(1)]],
    device half* c_w [[buffer(2)]],
    constant NaxWeightErrParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
    const uint row = tgid;
    if (row >= p.total_rows) {
        return;
    }
    const uint Groups = p.Groups;
    const uint k_split = max(p.k_split, 1u);
    const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w);
    const size_t row_base = size_t(row) * Groups;

    float dw2 = 0.0f;
    float w2 = 0.0f;
    for (uint g = tid; g < Groups; g += 64u) {
        const size_t g_idx = row_base + g;
        const half sc = s[g_idx];
        const float sc_f = float(sc);
        const device ushort* wp = reinterpret_cast<const device ushort*>(w_u4 + g_idx);
#pragma unroll
        for (uint k4 = 0u; k4 < 8u; ++k4) {
            const half4 qh = unpack_q4_noscale(wp[k4]);
            const float4 w_ex = float4(qh) * sc_f;
            const float4 w_pre = float4(qh * half4(sc));
            const float4 dw = w_pre - w_ex;
            dw2 += dot(dw, dw);
            w2 += dot(w_ex, w_ex);
        }
    }

    dw2 = simd_sum(dw2);
    w2 = simd_sum(w2);
    threadgroup float red_dw2[2];
    threadgroup float red_w2[2];
    const uint sg = tid >> 5u;
    const uint ln = tid & 31u;
    if (ln == 0u) {
        red_dw2[sg] = dw2;
        red_w2[sg] = w2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float total_dw2 = red_dw2[0] + red_dw2[1];
        const float total_w2 = red_w2[0] + red_w2[1];
        const uint g_sub = (Groups + k_split - 1u) / k_split;
        const uint d_pre = 32u * g_sub + (k_split > 1u ? (k_split - 1u) : 0u);
        const uint d_post = 33u + Groups;
        constexpr float FP32_U = 5.9604645e-8f; // 2^-24
        const float du_pre = float(d_pre) * FP32_U;
        const float du_post = float(d_post) * FP32_U;
        if (!(du_pre < 0.5f) || !(du_post < 0.5f)) {
            c_w[row] = half(INFINITY);
        } else {
            const float g_pre = du_pre / (1.0f - du_pre);
            const float g_post = du_post / (1.0f - du_post);
            const float cw = 1.002f * ((1.0f + g_pre) * sqrt(total_dw2) +
                                       (g_pre + g_post) * sqrt(total_w2));
            c_w[row] = f32_to_f16_round_up(cw);
        }
        if ((p.flags & 1u) != 0u) {
            c_w[p.total_rows + row] = !isfinite(total_w2)
                ? half(INFINITY)
                : f32_to_f16_round_up(1.001f * sqrt(total_w2));
        }
    }
}

// Exact IEEE-754 FP16 overflow boundary and accuracy tolerances for selective
// FP32 post-group recomputation in PRESCALE=true NAX kernels.
constexpr constant float PRESCALE_OVERFLOW_LIMIT = 65520.0f;
constexpr constant float PRESCALE_ABS_TOL = 1.0f;
constexpr constant float PRESCALE_REL_TOL = 0.05f;

// Returns true when `[v - bound, v + bound]` can cross finite <-> +/-Inf at FP16
// store (including non-finite `v` or `bound`, and cancellation-hidden overflow),
// or when `bound` exceeds `abs_tol + rel_tol * |v|`.
inline bool prescale_needs_fixup(
    float v,
    float bound,
    float overflow_limit = PRESCALE_OVERFLOW_LIMIT,
    float abs_tol = PRESCALE_ABS_TOL,
    float rel_tol = PRESCALE_REL_TOL) {
    return !(fabs(v) + bound < overflow_limit) ||
           !(bound <= fma(rel_tol, fabs(v), abs_tol));
}

// Cold epilogue exact FP32 post-group dot product used ONLY when the sound
// error bound triggers selective recomputation. Marked noinline so the hot NAX
// K-loop register allocation stays completely untouched.
__attribute__((noinline)) static float exact_q4_dot_range_f32(
    const device half* a_row,
    const device uint* w_row,
    const device half* s_row,
    uint g_start,
    uint g_end,
    device atomic_uint* fixup_cnt,
    uint split_count = 8u,
    uint groups_per_block = 8u) {
    if (fixup_cnt != nullptr) {
        atomic_fetch_add_explicit(fixup_cnt, 1u, memory_order_relaxed);
    }
    const device ushort* w_u16 = reinterpret_cast<const device ushort*>(w_row);
    const uint groups_per_split = groups_per_block / split_count;
    float result = 0.0f;
    for (uint split = 0u; split < split_count; ++split) {
        float acc = 0.0f;
        for (uint base = g_start; base < g_end; base += groups_per_block) {
            for (uint sub = 0u; sub < groups_per_split; ++sub) {
                const uint g = base + split * groups_per_split + sub;
                if (g >= g_end) break;
                const device half* ap = a_row + size_t(g) * 32u;
                const device ushort* wp = w_u16 + size_t(g) * 8u;
                float grp = 0.0f;
#pragma unroll
                for (uint k4 = 0u; k4 < 8u; ++k4) {
                    const half4 av = *reinterpret_cast<const device half4*>(ap + k4 * 4u);
                    const half4 qv = unpack_q4_noscale(wp[k4]);
                    grp += dot(float4(av), float4(qv));
                }
                acc = fma(grp, float(s_row[g]), acc);
            }
        }
        result = split == 0u ? acc : result + acc;
    }
    return result;
}

template <uint KS, uint K_BLK>
inline float4 fixup_prescale_f4(
    float4 v,
    float norm2_a,
    const device half* c_w,
    const device half* a_row,
    const device uint* w_base,
    const device half* s_base,
    uint col_base,
    uint col_limit,
    uint g_start,
    uint g_end,
    uint groups_stride,
    device atomic_uint* fixup_cnt) {
    bool f0, f1, f2, f3;
    if (col_base + 4u <= col_limit) {
        const float4 b = norm2_a * float4(*reinterpret_cast<const device half4*>(c_w + col_base));
        f0 = prescale_needs_fixup(v.x, b.x);
        f1 = prescale_needs_fixup(v.y, b.y);
        f2 = prescale_needs_fixup(v.z, b.z);
        f3 = prescale_needs_fixup(v.w, b.w);
    } else {
        const float b0 = (col_base + 0u < col_limit) ? (norm2_a * float(c_w[col_base + 0u])) : 0.0f;
        const float b1 = (col_base + 1u < col_limit) ? (norm2_a * float(c_w[col_base + 1u])) : 0.0f;
        const float b2 = (col_base + 2u < col_limit) ? (norm2_a * float(c_w[col_base + 2u])) : 0.0f;
        const float b3 = (col_base + 3u < col_limit) ? (norm2_a * float(c_w[col_base + 3u])) : 0.0f;
        f0 = (col_base + 0u < col_limit) && prescale_needs_fixup(v.x, b0);
        f1 = (col_base + 1u < col_limit) && prescale_needs_fixup(v.y, b1);
        f2 = (col_base + 2u < col_limit) && prescale_needs_fixup(v.z, b2);
        f3 = (col_base + 3u < col_limit) && prescale_needs_fixup(v.w, b3);
    }
    if (f0 || f1 || f2 || f3) {
        const size_t w_stride = size_t(groups_stride) * 4u;
        if (f0) {
            const size_t r = col_base + 0u;
            v.x = exact_q4_dot_range_f32(
                a_row, w_base + r * w_stride, s_base + r * groups_stride, g_start, g_end, fixup_cnt, KS, K_BLK);
        }
        if (f1) {
            const size_t r = col_base + 1u;
            v.y = exact_q4_dot_range_f32(
                a_row, w_base + r * w_stride, s_base + r * groups_stride, g_start, g_end, fixup_cnt, KS, K_BLK);
        }
        if (f2) {
            const size_t r = col_base + 2u;
            v.z = exact_q4_dot_range_f32(
                a_row, w_base + r * w_stride, s_base + r * groups_stride, g_start, g_end, fixup_cnt, KS, K_BLK);
        }
        if (f3) {
            const size_t r = col_base + 3u;
            v.w = exact_q4_dot_range_f32(
                a_row, w_base + r * w_stride, s_base + r * groups_stride, g_start, g_end, fixup_cnt, KS, K_BLK);
        }
    }
    return v;
}

inline bool mhc_down_needs_fixup(float acc, float bound) {
    // Guard both the `half(acc)` cast and the `* 0.25h` -> silu/sigmoid error budget.
    return !(fabs(acc) + bound < PRESCALE_OVERFLOW_LIMIT) ||
           !(0.25f * bound <= fma(PRESCALE_REL_TOL, fabs(0.25f * acc), PRESCALE_ABS_TOL));
}

inline float4 fixup_prescale_mhc_down_f4(
    float4 acc,
    float norm2_hc,
    const device half* c_w_down,
    const device half* hc_row,
    const device uint* w_down,
    const device half* s_down,
    uint col_base,
    device atomic_uint* fixup_cnt,
    thread float4& b_out) {
    float4 b =
        norm2_hc * float4(*reinterpret_cast<const device half4*>(c_w_down + col_base));
    const bool f0 = mhc_down_needs_fixup(acc.x, b.x);
    const bool f1 = mhc_down_needs_fixup(acc.y, b.y);
    const bool f2 = mhc_down_needs_fixup(acc.z, b.z);
    const bool f3 = mhc_down_needs_fixup(acc.w, b.w);
    if (f0 || f1 || f2 || f3) {
        if (f0) {
            const size_t r = col_base + 0u;
            acc.x = exact_q4_dot_range_f32(
                hc_row, w_down + r * 1024u, s_down + r * 256u, 0u, 256u, fixup_cnt);
            b.x = 0.0f;
        }
        if (f1) {
            const size_t r = col_base + 1u;
            acc.y = exact_q4_dot_range_f32(
                hc_row, w_down + r * 1024u, s_down + r * 256u, 0u, 256u, fixup_cnt);
            b.y = 0.0f;
        }
        if (f2) {
            const size_t r = col_base + 2u;
            acc.z = exact_q4_dot_range_f32(
                hc_row, w_down + r * 1024u, s_down + r * 256u, 0u, 256u, fixup_cnt);
            b.z = 0.0f;
        }
        if (f3) {
            const size_t r = col_base + 3u;
            acc.w = exact_q4_dot_range_f32(
                hc_row, w_down + r * 1024u, s_down + r * 256u, 0u, 256u, fixup_cnt);
            b.w = 0.0f;
        }
    }
    b_out = b;
    return acc;
}

template <uint SPLIT_K>
__attribute__((noinline)) static float exact_q4_dot_mhc_up_f32(
    const device half* hc_row,
    const device float* down_part,
    const device uint* w_down,
    const device half* s_down,
    const device half* c_w_down,
    float norm2_hc,
    bool down_prescaled,
    float h_abs,
    uint M,
    uint mr,
    const device uint* w_row,
    const device half* s_row,
    device atomic_uint* fixup_cnt) {
    atomic_fetch_add_explicit(fixup_cnt, 1u, memory_order_relaxed);
    const device ushort* w_u16 = reinterpret_cast<const device ushort*>(w_row);
    const size_t sk_stride = size_t(M) * 264u;
    const size_t row_off = size_t(mr) * 264u;

    // Pass 1: exact w_up dot product against current down activations + tight per-element L1
    // bound on propagated mhc_down error. Avoids replaying w_down rows unless genuinely needed.
    float acc = 0.0f;
    float first = 0.0f;
    float b_l1 = 0.0f;
    for (uint g = 0u; g < 8u; ++g) {
        if (g == 4u) {
            first = acc;
            acc = 0.0f;
        }
        const device ushort* wp = w_u16 + size_t(g) * 8u;
        const float sc_f = float(s_row[g]);
        float grp = 0.0f;
        float grp_err = 0.0f;
        for (uint k4 = 0u; k4 < 8u; ++k4) {
            const uint col = g * 32u + k4 * 4u;
            const size_t off = row_off + col;
            float4 sum = *reinterpret_cast<const device float4*>(down_part + off);
#pragma unroll
            for (uint sk = 1u; sk < SPLIT_K; ++sk) {
                sum += *reinterpret_cast<const device float4*>(down_part + sk * sk_stride + off);
            }
            const half4 d = half4(sum) * half4(0.25h);
            const half4 sig = half4(1.0f / (1.0f + exp(-float4(d))));
            const half4 av = d * sig;
            const half4 qv = unpack_q4_noscale(wp[k4]);
            grp += dot(float4(av), float4(qv));
            if (down_prescaled) {
                const float4 bd = norm2_hc *
                    float4(*reinterpret_cast<const device half4*>(c_w_down + col));
                const half4 d_lo_h = half4(sum - bd) * half4(0.25h);
                const half4 d_hi_h = half4(sum + bd) * half4(0.25h);
                if (any((fabs(sum) + bd >= PRESCALE_OVERFLOW_LIMIT) | (d_lo_h != d_hi_h))) {
                    const float4 d_lo = float4(d_lo_h);
                    const float4 d_hi = float4(d_hi_h);
                    const float4 silu_lo = d_lo / (1.0f + exp(-d_lo));
                    const float4 silu_hi = d_hi / (1.0f + exp(-d_hi));
                    const float4 hi_v = fmax(silu_lo, silu_hi);
                    float4 lo_v = fmin(silu_lo, silu_hi);
                    const bool4 spans_min = (d_lo < -1.27846454f) & (d_hi > -1.27846454f);
                    lo_v = select(lo_v, float4(-0.27846454f), spans_min);
                    const float4 xv = float4(av);
                    float4 rad = fmax(hi_v - xv, xv - lo_v)
                        + fma(float4(0x1p-10f), fmax(fabs(hi_v), fabs(lo_v)), float4(0x1p-23f));
                    rad = select(rad, float4(INFINITY), fabs(sum) + bd >= PRESCALE_OVERFLOW_LIMIT);
                    const float4 e_x = select(rad, float4(0.0f),
                        (fabs(sum) + bd < PRESCALE_OVERFLOW_LIMIT) & ((bd == 0.0f) | (d_lo_h == d_hi_h)));
                    grp_err += dot(e_x, fabs(float4(qv)));
                }
            }
        }
        acc = fma(grp, sc_f, acc);
        b_l1 = fma(grp_err, fabs(sc_f), b_l1);
    }
    const float u_pre_x = first + acc;
    if (!down_prescaled) {
        return u_pre_x;
    }
    const float b_tight = 1.001f * b_l1;
    const float sig_mid = 1.0f / (1.0f + exp(-float(half(u_pre_x))));
    const float sig_lo = 1.0f / (1.0f + exp(-float(half(u_pre_x - b_tight))));
    const float sig_hi = 1.0f / (1.0f + exp(-float(half(u_pre_x + b_tight))));
    const float dsig = fmax(sig_hi - sig_mid, sig_mid - sig_lo);
    if ((fabs(u_pre_x) + b_tight < PRESCALE_OVERFLOW_LIMIT)
        && (h_abs * dsig <= fma(PRESCALE_REL_TOL, h_abs * sig_mid, PRESCALE_ABS_TOL))) {
        return u_pre_x;
    }

    // Pass 2: rare exact replay of non-exact mhc_down columns (without double-counting fixup_cnt).
    acc = 0.0f;
    first = 0.0f;
    for (uint g = 0u; g < 8u; ++g) {
        if (g == 4u) {
            first = acc;
            acc = 0.0f;
        }
        const device ushort* wp = w_u16 + size_t(g) * 8u;
        const float sc_f = float(s_row[g]);
        float grp = 0.0f;
        for (uint k4 = 0u; k4 < 8u; ++k4) {
            const uint col = g * 32u + k4 * 4u;
            const size_t off = row_off + col;
            float4 sum = *reinterpret_cast<const device float4*>(down_part + off);
#pragma unroll
            for (uint sk = 1u; sk < SPLIT_K; ++sk) {
                sum += *reinterpret_cast<const device float4*>(down_part + sk * sk_stride + off);
            }
            const half4 qv = unpack_q4_noscale(wp[k4]);
            const float4 bd = norm2_hc *
                float4(*reinterpret_cast<const device half4*>(c_w_down + col));
            const half4 d_lo = half4(sum - bd) * half4(0.25h);
            const half4 d_hi = half4(sum + bd) * half4(0.25h);
            const bool4 exact_ok =
                (fabs(sum) + bd < PRESCALE_OVERFLOW_LIMIT) & (d_lo == d_hi);
            if (!all(exact_ok) && sc_f != 0.0f) {
                for (uint j = 0u; j < 4u; ++j) {
                    if (!exact_ok[j] && qv[j] != 0.0h) {
                        const size_t r = col + j;
                        sum[j] = exact_q4_dot_range_f32(
                            hc_row, w_down + r * 1024u, s_down + r * 256u, 0u, 256u, nullptr);
                    }
                }
            }
            const half4 d = half4(sum) * half4(0.25h);
            const half4 sig = half4(1.0f / (1.0f + exp(-float4(d))));
            const half4 av = d * sig;
            grp += dot(float4(av), float4(qv));
        }
        acc = fma(grp, sc_f, acc);
    }
    return first + acc;
}

__attribute__((noinline)) static float exact_q4_dot_mhc_up_smem_f32(
    const threadgroup half* x,
    const device uint* w_row,
    const device half* s_row,
    device atomic_uint* fixup_cnt) {
    atomic_fetch_add_explicit(fixup_cnt, 1u, memory_order_relaxed);
    const device ushort* w_u16 = reinterpret_cast<const device ushort*>(w_row);
    float acc = 0.0f;
    float first = 0.0f;
    for (uint g = 0u; g < 8u; ++g) {
        if (g == 4u) {
            first = acc;
            acc = 0.0f;
        }
        const device ushort* wp = w_u16 + size_t(g) * 8u;
        float grp = 0.0f;
        for (uint k4 = 0u; k4 < 8u; ++k4) {
            const uint col = g * 32u + k4 * 4u;
            const half4 av = *reinterpret_cast<const threadgroup half4*>(x + col);
            const ushort pack = wp[k4];
            const half4 qv = half4(
                half(int(pack & 0xFu) - 8),
                half(int((pack >> 4) & 0xFu) - 8),
                half(int((pack >> 8) & 0xFu) - 8),
                half(int((pack >> 12) & 0xFu) - 8));
            grp += dot(float4(av), float4(qv));
        }
        acc = fma(grp, float(s_row[g]), acc);
    }
    return first + acc;
}

inline half4 fixup_prescale_mhc_up_sig4_smem(
    float4 v,
    half4 h_val,
    float norm2_x,
    const device half* c_w_up,
    const threadgroup half* x_row,
    const device uint* w_up,
    const device half* s_up,
    uint stream_col_base,
    device atomic_uint* fixup_cnt) {
    float4 sig = 1.0f / (1.0f + exp(-float4(half4(v))));
    const float4 b = norm2_x * float4(*reinterpret_cast<const device half4*>(c_w_up + stream_col_base));
    const float4 v_abs = fabs(v);
    const float4 h_abs = fabs(float4(h_val));
    const float4 u_mid = float4(half4(v));
    const float4 u_lo = float4(half4(v - b));
    const float4 u_hi = float4(half4(v + b));
    const float4 du = fmax(u_hi - u_mid, u_mid - u_lo);
    const float4 tol = fma(float4(PRESCALE_REL_TOL), h_abs * sig, float4(PRESCALE_ABS_TOL));
    bool4 safe = (v_abs + b < PRESCALE_OVERFLOW_LIMIT) & (h_abs * (0.25f * du) <= tol);
    if (!all(safe)) {
        const float4 sig_lo = 1.0f / (1.0f + exp(-u_lo));
        const float4 sig_hi = 1.0f / (1.0f + exp(-u_hi));
        const float4 dsig = fmax(sig_hi - sig, sig - sig_lo);
        safe = (v_abs + b < PRESCALE_OVERFLOW_LIMIT) & (h_abs * dsig <= tol);
        if (!all(safe)) {
            for (uint i = 0u; i < 4u; ++i) {
                if (!safe[i]) {
                    const size_t r = stream_col_base + i;
                    const float exact = exact_q4_dot_mhc_up_smem_f32(
                        x_row, w_up + r * 32u, s_up + r * 8u, fixup_cnt);
                    sig[i] = 1.0f / (1.0f + exp(-float(half(exact))));
                }
            }
        }
    }
    return half4(sig);
}

template <uint SPLIT_K, bool UP_PRESCALE>
inline half4 fixup_prescale_mhc_up_sig4(
    float4 v,
    half4 h_val,
    float norm2_x,
    float norm2_dx,
    const device half* c_w_up,
    const device half* hc_row,
    const device float* down_part,
    const device uint* w_down,
    const device half* s_down,
    const device half* c_w_down,
    float norm2_hc,
    bool down_prescaled,
    bool has_w_up_norm,
    uint M,
    uint mr,
    const device uint* w_up,
    const device half* s_up,
    uint stream_col_base,
    device atomic_uint* fixup_cnt) {
    float4 sig = 1.0f / (1.0f + exp(-float4(half4(v))));
    float4 b = float4(0.0f);
    if constexpr (UP_PRESCALE) {
        b = norm2_x * float4(*reinterpret_cast<const device half4*>(c_w_up + stream_col_base));
    }
    if (down_prescaled && norm2_dx > 0.0f) {
        float4 nw;
        if (has_w_up_norm) {
            nw = float4(*reinterpret_cast<const device half4*>(c_w_up + 8192u + stream_col_base));
        } else {
#pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const device half* sp = s_up + size_t(stream_col_base + i) * 8u;
                const float4 s0 = float4(*reinterpret_cast<const device half4*>(sp));
                const float4 s1 = float4(*reinterpret_cast<const device half4*>(sp + 4u));
                nw[i] = sqrt(2050.0f * (dot(s0, s0) + dot(s1, s1)));
            }
        }
        b += norm2_dx * nw;
    }
    const float4 v_abs = fabs(v);
    const float4 h_abs = fabs(float4(h_val));
    const float4 u_mid = float4(half4(v));
    const float4 u_lo = float4(half4(v - b));
    const float4 u_hi = float4(half4(v + b));
    const float4 du = fmax(u_hi - u_mid, u_mid - u_lo);
    const float4 tol = fma(float4(PRESCALE_REL_TOL), h_abs * sig, float4(PRESCALE_ABS_TOL));
    bool4 safe = (v_abs + b < PRESCALE_OVERFLOW_LIMIT) & (h_abs * (0.25f * du) <= tol);
    if (!all(safe)) {
        const float4 sig_lo = 1.0f / (1.0f + exp(-u_lo));
        const float4 sig_hi = 1.0f / (1.0f + exp(-u_hi));
        const float4 dsig = fmax(sig_hi - sig, sig - sig_lo);
        safe = (v_abs + b < PRESCALE_OVERFLOW_LIMIT) & (h_abs * dsig <= tol);
        if (!all(safe)) {
            for (uint i = 0u; i < 4u; ++i) {
                if (!safe[i]) {
                    const size_t r = stream_col_base + i;
                    const float exact = exact_q4_dot_mhc_up_f32<SPLIT_K>(
                        hc_row, down_part, w_down, s_down, c_w_down, norm2_hc, down_prescaled,
                        h_abs[i], M, mr, w_up + r * 32u, s_up + r * 8u, fixup_cnt);
                    sig[i] = 1.0f / (1.0f + exp(-float(half(exact))));
                }
            }
        }
    }
    return half4(sig);
}

inline half qmoe_swiglu_f16(float g_f, float u_f);

inline float half_rounding_allowance(float magnitude) {
    return fma(0x1p-11f, magnitude, 0x1p-25f);
}

inline bool swiglu_pair_needs_fixup(float g, float u, float bg, float bu, float out_abs) {
    if (prescale_needs_fixup(g, bg) || prescale_needs_fixup(u, bu)) {
        return true;
    }
    // Exact interval bounds on x in [g - bg, g + bg]:
    //   - For x <= 0: silu(x) in [-0.2785, 0], so |silu(x)| <= 0.28.
    //   - For x > 0: 0 < silu(x) < x <= g + bg.
    //   => |silu(x)| <= max(0.28, g + bg).
    // Derivative |silu'(x)| <= 0.10 on (-inf, -3], <= 0.50 on (-inf, 0], <= 1.10 everywhere.
    const float g_round = half_rounding_allowance(fabs(g) + bg);
    const float u_round = half_rounding_allowance(fabs(u) + bu);
    const float g_upper = g + bg + g_round;
    const float silu_hi = fmax(0.28f, g_upper);
    const float dsilu_hi = (g_upper <= -3.0f) ? 0.10f : ((g_upper <= 0.0f) ? 0.50f : 1.10f);
    const float silu_round =
        (fabs(g) + bg + g_round) * half_rounding_allowance(1.0f) +
        half_rounding_allowance(silu_hi * 1.001f);
    const float u_hi = fabs(u) + bu + u_round;
    const float rounded_silu_hi = silu_hi + silu_round;
    const float product_hi = rounded_silu_hi * u_hi;
    if (!(product_hi < PRESCALE_OVERFLOW_LIMIT) || !isfinite(out_abs)) {
        return true;
    }
    const float out_bound =
        (dsilu_hi * (bg + 2.0f * g_round) + 2.0f * silu_round) * u_hi +
        rounded_silu_hi * (bu + 2.0f * u_round) + 2.0f * half_rounding_allowance(product_hi);
    return !(out_bound <= fma(PRESCALE_REL_TOL, out_abs, PRESCALE_ABS_TOL));
}

inline half2 fixup_prescale_swiglu_h2(
    float4 v,
    float norm2_a,
    const device half* c_w,
    const device half* a_row,
    const device uint* w_base,
    const device half* s_base,
    uint col_base,
    uint Groups,
    device atomic_uint* fixup_cnt) {
    half h0 = qmoe_swiglu_f16(v.x, v.y);
    half h1 = qmoe_swiglu_f16(v.z, v.w);
    const float4 b = norm2_a * float4(*reinterpret_cast<const device half4*>(c_w + col_base));
    if (swiglu_pair_needs_fixup(v.x, v.y, b.x, b.y, fabs(float(h0)))) {
        const size_t w_stride = size_t(Groups) * 4u;
        const size_t r0 = col_base + 0u;
        const size_t r1 = col_base + 1u;
        const float gx = exact_q4_dot_range_f32(
            a_row, w_base + r0 * w_stride, s_base + r0 * Groups, 0u, Groups, fixup_cnt);
        const float uy = exact_q4_dot_range_f32(
            a_row, w_base + r1 * w_stride, s_base + r1 * Groups, 0u, Groups, fixup_cnt);
        h0 = qmoe_swiglu_f16(gx, uy);
    }
    if (swiglu_pair_needs_fixup(v.z, v.w, b.z, b.w, fabs(float(h1)))) {
        const size_t w_stride = size_t(Groups) * 4u;
        const size_t r2 = col_base + 2u;
        const size_t r3 = col_base + 3u;
        const float gz = exact_q4_dot_range_f32(
            a_row, w_base + r2 * w_stride, s_base + r2 * Groups, 0u, Groups, fixup_cnt);
        const float uw = exact_q4_dot_range_f32(
            a_row, w_base + r3 * w_stride, s_base + r3 * Groups, 0u, Groups, fixup_cnt);
        h1 = qmoe_swiglu_f16(gz, uw);
    }
    return half2(h0, h1);
}

inline bool weighted_needs_fixup(float v, float bound, float gate_abs) {
    return prescale_needs_fixup(v, bound) ||
           !((fabs(v) + bound) * gate_abs < PRESCALE_OVERFLOW_LIMIT) ||
           !(bound * gate_abs <= fma(PRESCALE_REL_TOL, fabs(v) * gate_abs, PRESCALE_ABS_TOL));
}

inline half4 fixup_prescale_weighted_h4(
    float4 v,
    half gate,
    float norm2_a,
    const device half* c_w,
    const device half* a_row,
    const device uint* w_base,
    const device half* s_base,
    uint col_base,
    uint Groups,
    device atomic_uint* fixup_cnt) {
    half4 out = half4(v) * gate;
    const float gate_abs = fabs(float(gate));
    const float4 b = norm2_a * float4(*reinterpret_cast<const device half4*>(c_w + col_base));
    const bool f0 = weighted_needs_fixup(v.x, b.x, gate_abs);
    const bool f1 = weighted_needs_fixup(v.y, b.y, gate_abs);
    const bool f2 = weighted_needs_fixup(v.z, b.z, gate_abs);
    const bool f3 = weighted_needs_fixup(v.w, b.w, gate_abs);
    if (f0 || f1 || f2 || f3) {
        const size_t w_stride = size_t(Groups) * 4u;
        if (f0) {
            const size_t r = col_base + 0u;
            out.x = half(exact_q4_dot_range_f32(
                a_row, w_base + r * w_stride, s_base + r * Groups, 0u, Groups, fixup_cnt)) * gate;
        }
        if (f1) {
            const size_t r = col_base + 1u;
            out.y = half(exact_q4_dot_range_f32(
                a_row, w_base + r * w_stride, s_base + r * Groups, 0u, Groups, fixup_cnt)) * gate;
        }
        if (f2) {
            const size_t r = col_base + 2u;
            out.z = half(exact_q4_dot_range_f32(
                a_row, w_base + r * w_stride, s_base + r * Groups, 0u, Groups, fixup_cnt)) * gate;
        }
        if (f3) {
            const size_t r = col_base + 3u;
            out.w = half(exact_q4_dot_range_f32(
                a_row, w_base + r * w_stride, s_base + r * Groups, 0u, Groups, fixup_cnt)) * gate;
        }
    }
    return out;
}

inline half4 fixup_prescale_split_swiglu_h4(
    float4 g,
    float4 u,
    float norm2_a,
    const device half* c_w,
    const device half* a_row,
    const device uint* w_base,
    const device half* s_base,
    uint col_base,
    uint up_row_offset,
    uint Groups,
    device atomic_uint* fixup_cnt) {
    const half4 hg = half4(g);
    const half4 sig = half4(1.0f / (1.0f + exp(-float4(hg))));
    half4 out = (hg * sig) * half4(u);
    const float4 bg = norm2_a * float4(*reinterpret_cast<const device half4*>(c_w + col_base));
    const float4 bu = norm2_a * float4(
        *reinterpret_cast<const device half4*>(c_w + up_row_offset + col_base));
    const bool f0 = swiglu_pair_needs_fixup(g.x, u.x, bg.x, bu.x, fabs(float(out.x)));
    const bool f1 = swiglu_pair_needs_fixup(g.y, u.y, bg.y, bu.y, fabs(float(out.y)));
    const bool f2 = swiglu_pair_needs_fixup(g.z, u.z, bg.z, bu.z, fabs(float(out.z)));
    const bool f3 = swiglu_pair_needs_fixup(g.w, u.w, bg.w, bu.w, fabs(float(out.w)));
    if (f0 || f1 || f2 || f3) {
        const size_t w_stride = size_t(Groups) * 4u;
        const bool flags[4] = {f0, f1, f2, f3};
        for (uint lane_i = 0u; lane_i < 4u; ++lane_i) {
            if (flags[lane_i]) {
                const size_t rg = col_base + lane_i;
                const size_t ru = size_t(up_row_offset) + rg;
                const float gx = exact_q4_dot_range_f32(
                    a_row, w_base + rg * w_stride, s_base + rg * Groups, 0u, Groups, fixup_cnt);
                const float ux = exact_q4_dot_range_f32(
                    a_row, w_base + ru * w_stride, s_base + ru * Groups, 0u, Groups, fixup_cnt);
                const half hgi = half(gx);
                const half sigi = half(1.0f / (1.0f + exp(-float(hgi))));
                out[lane_i] = (hgi * sigi) * half(ux);
            }
        }
    }
    return out;
}

// ============================================================================
// 1. Standard MatMulNBits Cooperative threadgroup-staged split-K NAX decode (M <= 16)
//     All KS=8 simdgroups cooperatively load 32 rows x K_BLK groups with 100%
//     128B/256B cache-line coalescing into a double-buffered threadgroup stage,
//     overlapping DRAM weight prefetch with NAX tensor-op compute.
//     VEC2=false (K_BLK=8, 9 KB smem) maximizes occupancy on narrow/deep shapes.
//     VEC2=true  (K_BLK=16, 18 KB smem, 32B dual-uint4 loads) saturates bandwidth
//     on wide shapes (N >= 32768, e.g., gate/up and lm_head).
// ============================================================================

template <uint KS, uint K_BLK, bool VEC2, bool M_GT_8, bool ALIGNED_N = true, bool PRESCALE = false>
kernel void ort_mlx_nax_std_int4_coop(
    const device half* a [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device half* s [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant NaxMatMulParams& p [[buffer(4)]],
    const device half* c_w [[buffer(5)]],
    device atomic_uint* fixup_cnt [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint M = p.M;
    const uint K = p.K;
    const uint N = p.N;
    const uint Groups = p.Groups;
    const uint row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    const uint k4 = ((lane >> 2) & 2u) | (lane & 1u);
    const uint xcol = k4 * 4u;
    const uint tile0 = tgid.x;
    const uint m_base = M_GT_8 ? (tgid.y * 16u) : 0u;
    const uint m_lo = m_base + row;
    const uint m_hi = m_base + row + 8u;

    constexpr uint T = KS * 32u;
    constexpr uint G_PER_SIMD = K_BLK / KS;
    constexpr uint G_STEP = VEC2 ? 2u : 1u;
    constexpr uint G_SLOTS = K_BLK / G_STEP;
    constexpr uint R_STRIDE = T / G_SLOTS;
    constexpr uint LD_ITERS = 32u / R_STRIDE;
    constexpr uint RED_STRIDE = M_GT_8 ? 128u : 64u;

    const uint tid = simd * 32u + lane;
    const uint ld_g = (tid & (G_SLOTS - 1u)) * G_STEP;
    const uint r_base = tid / G_SLOTS;

    threadgroup union {
        struct {
            uint4 w[2][K_BLK][32];
            half s[2][K_BLK][32];
        } stage;
        struct {
            float4 red[KS - 1][RED_STRIDE];
            float x2[KS - 1][M_GT_8 ? 16u : 8u];
        } ep;
    } smem;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto aa = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto bb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(aa)>,
        metal::remove_addrspace_t<decltype(bb)>,
        float>();
#pragma unroll
    for (uint i = 0; i < 16; ++i) {
        cc0[i] = 0.0f;
    }

    const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w);
    const device half* a_lo = a + size_t(m_lo) * K + xcol;
    const device half* a_hi = a + size_t(m_hi) * K + xcol;

    // Prologue: load first K_BLK groups into buffer 0.
    const bool v0 = (ld_g < Groups);
    const bool v0b = VEC2 && (ld_g + 1u < Groups);
#pragma unroll
    for (uint it = 0; it < LD_ITERS; ++it) {
        const uint r_local = r_base + it * R_STRIDE;
        const uint row_g = tile0 * 32u + r_local;
        const bool row_ok = ALIGNED_N || (row_g < N);
        const size_t g_idx = size_t(row_g) * Groups + ld_g;
        smem.stage.w[0][ld_g][r_local] = (row_ok && v0) ? w_u4[g_idx] : uint4(0);
        smem.stage.s[0][ld_g][r_local] = (row_ok && v0) ? s[g_idx] : half(0);
        if (VEC2) {
            smem.stage.w[0][ld_g + 1u][r_local] = (row_ok && v0b) ? w_u4[g_idx + 1u] : uint4(0);
            smem.stage.s[0][ld_g + 1u][r_local] = (row_ok && v0b) ? s[g_idx + 1u] : half(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    float x2_lo = 0.0f;
    float x2_hi = 0.0f;
    for (uint g = 0; g < Groups; g += K_BLK) {
        const uint next_g = g + K_BLK;
        const uint nxt = buf ^ 1u;
        uint4 w_pref0[LD_ITERS];
        half s_pref0[LD_ITERS];
        uint4 w_pref1[LD_ITERS];
        half s_pref1[LD_ITERS];
        if (next_g < Groups) {
            const bool vn0 = (next_g + ld_g < Groups);
            const bool vn1 = VEC2 && (next_g + ld_g + 1u < Groups);
#pragma unroll
            for (uint it = 0; it < LD_ITERS; ++it) {
                const uint r_local = r_base + it * R_STRIDE;
                const uint row_g = tile0 * 32u + r_local;
                const bool row_ok = ALIGNED_N || (row_g < N);
                const size_t g_idx = size_t(row_g) * Groups + next_g + ld_g;
                w_pref0[it] = (row_ok && vn0) ? w_u4[g_idx] : uint4(0);
                s_pref0[it] = (row_ok && vn0) ? s[g_idx] : half(0);
                if (VEC2) {
                    w_pref1[it] = (row_ok && vn1) ? w_u4[g_idx + 1u] : uint4(0);
                    s_pref1[it] = (row_ok && vn1) ? s[g_idx + 1u] : half(0);
                }
            }
        }

#pragma unroll
        for (uint sub = 0; sub < G_PER_SIMD; ++sub) {
            const uint gg = simd * G_PER_SIMD + sub;
            if (g + gg < Groups) {
                const threadgroup ushort* w_u16 =
                    reinterpret_cast<const threadgroup ushort*>(&smem.stage.w[buf][gg][0]);
                const size_t k_off = size_t(g + gg) * 32u;
                const half4 a0 =
                    m_lo < M ? *reinterpret_cast<const device half4*>(a_lo + k_off) : half4(0);
                const half4 a1 = m_lo < M
                    ? *reinterpret_cast<const device half4*>(a_lo + k_off + 16u)
                    : half4(0);
                const half4 a0_hi = (M_GT_8 && m_hi < M)
                    ? *reinterpret_cast<const device half4*>(a_hi + k_off)
                    : half4(0);
                const half4 a1_hi = (M_GT_8 && m_hi < M)
                    ? *reinterpret_cast<const device half4*>(a_hi + k_off + 16u)
                    : half4(0);

                if constexpr (PRESCALE) {
                    x2_lo += dot(float4(a0), float4(a0)) + dot(float4(a1), float4(a1));
                    if (M_GT_8) {
                        x2_hi += dot(float4(a0_hi), float4(a0_hi)) +
                            dot(float4(a1_hi), float4(a1_hi));
                    }
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a0[i];
                        aa[i + 4] = a0_hi[i];
                    }
                    half sc_cache[4];
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half sc = smem.stage.s[buf][gg][r_idx];
                        sc_cache[part] = sc;
                        const half4 q = unpack_std_int4_u16(w_u16[r_idx * 8u + k4], sc);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) {
                            bb[part * 4 + i] = q[i];
                        }
                    }
                    op.run(aa, bb, cc0);

#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a1[i];
                        aa[i + 4] = a1_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half4 q =
                            unpack_std_int4_u16(w_u16[r_idx * 8u + 4u + k4], sc_cache[part]);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) {
                            bb[part * 4 + i] = q[i];
                        }
                    }
                    op.run(aa, bb, cc0);
                } else {
                    auto tmp0 = op.template get_destination_cooperative_tensor<
                        metal::remove_addrspace_t<decltype(aa)>,
                        metal::remove_addrspace_t<decltype(bb)>,
                        float>();
#pragma unroll
                    for (uint i = 0; i < 16; ++i) {
                        tmp0[i] = 0.0f;
                    }

#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a0[i];
                        aa[i + 4] = a0_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + k4]);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) {
                            bb[part * 4 + i] = q[i];
                        }
                    }
                    op.run(aa, bb, tmp0);

#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a1[i];
                        aa[i + 4] = a1_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + 4u + k4]);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) {
                            bb[part * 4 + i] = q[i];
                        }
                    }
                    op.run(aa, bb, tmp0);

                    // Post-group FP32 scaling avoids FP16 rounding of `(q - 8) * sc` before
                    // dot-product cancellation.
                    const float4 s_lo = float4(
                        *reinterpret_cast<const threadgroup half4*>(&smem.stage.s[buf][gg][xcol]));
                    const float4 s_hi = float4(*reinterpret_cast<const threadgroup half4*>(
                        &smem.stage.s[buf][gg][xcol + 16u]));
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        cc0[i] = fma(tmp0[i], s_lo[i], cc0[i]);
                        cc0[i + 8] = fma(tmp0[i + 8], s_hi[i], cc0[i + 8]);
                        if (M_GT_8) {
                            cc0[i + 4] = fma(tmp0[i + 4], s_lo[i], cc0[i + 4]);
                            cc0[i + 12] = fma(tmp0[i + 12], s_hi[i], cc0[i + 12]);
                        }
                    }
                }
            }
        }

        if (next_g < Groups) {
#pragma unroll
            for (uint it = 0; it < LD_ITERS; ++it) {
                const uint r_local = r_base + it * R_STRIDE;
                smem.stage.w[nxt][ld_g][r_local] = w_pref0[it];
                smem.stage.s[nxt][ld_g][r_local] = s_pref0[it];
                if (VEC2) {
                    smem.stage.w[nxt][ld_g + 1u][r_local] = w_pref1[it];
                    smem.stage.s[nxt][ld_g + 1u][r_local] = s_pref1[it];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
        }
    }

    if constexpr (PRESCALE) {
        x2_lo += simd_shuffle_xor(x2_lo, 1u);
        x2_lo += simd_shuffle_xor(x2_lo, 8u);
        if (M_GT_8) {
            x2_hi += simd_shuffle_xor(x2_hi, 1u);
            x2_hi += simd_shuffle_xor(x2_hi, 8u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd > 0 && m_lo < M) {
        smem.ep.red[simd - 1][row * 8u + k4] = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        smem.ep.red[simd - 1][row * 8u + k4 + 4u] = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
        if constexpr (PRESCALE) {
            if (k4 == 0u) {
                smem.ep.x2[simd - 1][row] = x2_lo;
            }
        }
        if (M_GT_8 && m_hi < M) {
            smem.ep.red[simd - 1][(row + 8u) * 8u + k4] = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            smem.ep.red[simd - 1][(row + 8u) * 8u + k4 + 4u] =
                float4(cc0[12], cc0[13], cc0[14], cc0[15]);
            if constexpr (PRESCALE) {
                if (k4 == 0u) {
                    smem.ep.x2[simd - 1][row + 8u] = x2_hi;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && m_lo < M) {
        float4 v0 = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        float4 v1 = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
#pragma unroll
        for (uint k = 0; k < KS - 1; ++k) {
            v0 += smem.ep.red[k][row * 8u + k4];
            v1 += smem.ep.red[k][row * 8u + k4 + 4u];
        }
        const uint col0 = tile0 * 32u + xcol;
        const size_t base0 = size_t(m_lo) * N + col0;
        if constexpr (PRESCALE) {
            float x2_sum = x2_lo;
#pragma unroll
            for (uint k = 0; k < KS - 1; ++k) {
                x2_sum += smem.ep.x2[k][row];
            }
            const float norm2_lo = sqrt(x2_sum) * 1.0001f;
            const device half* a_row_lo = a + size_t(m_lo) * K;
            if (ALIGNED_N || col0 < N) {
                v0 = fixup_prescale_f4<KS, K_BLK>(
                    v0, norm2_lo, c_w, a_row_lo, w, s, col0, N, 0u, Groups, Groups, fixup_cnt);
            }
            if (ALIGNED_N || col0 + 16u < N) {
                v1 = fixup_prescale_f4<KS, K_BLK>(
                    v1, norm2_lo, c_w, a_row_lo, w, s, col0 + 16u, N, 0u, Groups, Groups, fixup_cnt);
            }
        }
        if (ALIGNED_N || col0 < N) {
            *reinterpret_cast<device half4*>(y + base0) = half4(v0);
        }
        if (ALIGNED_N || col0 + 16u < N) {
            *reinterpret_cast<device half4*>(y + base0 + 16u) = half4(v1);
        }
        if (M_GT_8 && m_hi < M) {
            float4 v2 = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            float4 v3 = float4(cc0[12], cc0[13], cc0[14], cc0[15]);
#pragma unroll
            for (uint k = 0; k < KS - 1; ++k) {
                v2 += smem.ep.red[k][(row + 8u) * 8u + k4];
                v3 += smem.ep.red[k][(row + 8u) * 8u + k4 + 4u];
            }
            if constexpr (PRESCALE) {
                float x2_sum_hi = x2_hi;
#pragma unroll
                for (uint k = 0; k < KS - 1; ++k) {
                    x2_sum_hi += smem.ep.x2[k][row + 8u];
                }
                const float norm2_hi = sqrt(x2_sum_hi) * 1.0001f;
                const device half* a_row_hi = a + size_t(m_hi) * K;
                if (ALIGNED_N || col0 < N) {
                    v2 = fixup_prescale_f4<KS, K_BLK>(
                        v2, norm2_hi, c_w, a_row_hi, w, s, col0, N, 0u, Groups, Groups, fixup_cnt);
                }
                if (ALIGNED_N || col0 + 16u < N) {
                    v3 = fixup_prescale_f4<KS, K_BLK>(
                        v3, norm2_hi, c_w, a_row_hi, w, s, col0 + 16u, N, 0u, Groups, Groups,
                        fixup_cnt);
                }
            }
            const size_t base0_hi = size_t(m_hi) * N + col0;
            if (ALIGNED_N || col0 < N) {
                *reinterpret_cast<device half4*>(y + base0_hi) = half4(v2);
            }
            if (ALIGNED_N || col0 + 16u < N) {
                *reinterpret_cast<device half4*>(y + base0_hi + 16u) = half4(v3);
            }
        }
    }
}

#define INSTANTIATE_COOP_STD_INT4(KS, K_BLK, VEC2, M_GT_8, ALIGNED_N, SUFFIX)                 \
    template [[host_name("ort_mlx_nax_std_int4_coop_" #SUFFIX)]]                              \
    kernel void ort_mlx_nax_std_int4_coop<KS, K_BLK, VEC2, M_GT_8, ALIGNED_N, false>(         \
        const device half*, const device uint*, const device half*, device half*,             \
        constant NaxMatMulParams&, const device half*, device atomic_uint*,                   \
        uint, uint, uint2);                                                                   \
    template [[host_name("ort_mlx_nax_std_int4_coop_" #SUFFIX "_prescale")]]                  \
    kernel void ort_mlx_nax_std_int4_coop<KS, K_BLK, VEC2, M_GT_8, ALIGNED_N, true>(          \
        const device half*, const device uint*, const device half*, device half*,             \
        constant NaxMatMulParams&, const device half*, device atomic_uint*,                   \
        uint, uint, uint2)

INSTANTIATE_COOP_STD_INT4(8, 8, false, false, true, ks8_k8p_m8);
INSTANTIATE_COOP_STD_INT4(8, 8, false, true, true, ks8_k8p_m16);
INSTANTIATE_COOP_STD_INT4(8, 8, false, false, false, ks8_k8p_unaligned_m8);
INSTANTIATE_COOP_STD_INT4(8, 8, false, true, false, ks8_k8p_unaligned_m16);
INSTANTIATE_COOP_STD_INT4(8, 16, true, false, true, ks8_k16_v2_m8);
INSTANTIATE_COOP_STD_INT4(8, 16, true, true, true, ks8_k16_v2_m16);

// ============================================================================
// 2. Lane-packed INT4/INT3 split-K NAX decode (com.ort.mlx::PackedInt4MatMul)
// ============================================================================

template <uint KS, bool IS_INT3, bool M_GT_8>
kernel void ort_mlx_nax_packed_decode(
    const device half* a [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device half* s [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant NaxMatMulParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint M = p.M;
    const uint K = p.K;
    const uint N = p.N;
    const uint Groups = p.Groups;
    const uint row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint xcol = (((lane >> 2) & 2) | (lane & 1)) * 4;
    const uint tile = tgid.x;
    const uint m_base = M_GT_8 ? (tgid.y * 16) : 0;
    const uint m_lo = m_base + row;
    const uint m_hi = m_base + row + 8;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto aa = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto bb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(aa)>,
        metal::remove_addrspace_t<decltype(bb)>,
        float>();
#pragma unroll
    for (uint i = 0; i < 16; ++i) {
        cc[i] = 0.0f;
    }

    const uint g_begin = (Groups * simd) / KS;
    const uint g_end = (Groups * (simd + 1)) / KS;
    const uint w_lane = row * 4 + xcol / 4;
    const device half* a_lo = a + size_t(m_lo) * K + xcol;
    const device half* a_hi = a + size_t(m_hi) * K + xcol;
    const device half4* s_tile =
        reinterpret_cast<const device half4*>(s) + size_t(tile) * Groups * 8 + row;

    for (uint g = g_begin; g < g_end; ++g) {
        uint4 words;
        if (IS_INT3) {
            const device uint* wp =
                w + ((size_t(tile) * Groups + g) * 32 + w_lane) * 3;
            const uint lo = wp[0];
            const uint mid = wp[1];
            const uint hi = wp[2];
            words = uint4(
                lo,
                (lo >> 24) | (mid << 8),
                (mid >> 16) | (hi << 16),
                hi >> 8);
        } else {
            const device uint4* w_tile =
                reinterpret_cast<const device uint4*>(w) + size_t(tile) * Groups * 32 + w_lane;
            words = w_tile[g * 32];
        }
        const half4 scale = s_tile[g * 8];
        const half4 a0 =
            m_lo < M ? *reinterpret_cast<const device half4*>(a_lo + g * 32) : half4(0);
        const half4 a1 =
            m_lo < M ? *reinterpret_cast<const device half4*>(a_lo + g * 32 + 16) : half4(0);
        const half4 a0_hi = (M_GT_8 && m_hi < M)
            ? *reinterpret_cast<const device half4*>(a_hi + g * 32)
            : half4(0);
        const half4 a1_hi = (M_GT_8 && m_hi < M)
            ? *reinterpret_cast<const device half4*>(a_hi + g * 32 + 16)
            : half4(0);

#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            aa[i] = a0[i];
            aa[i + 4] = a0_hi[i];
        }
#pragma unroll
        for (uint part = 0; part < 4; ++part) {
            const half4 q = IS_INT3
                ? unpack_packed_int3_u16(ushort(words[part]), scale[part])
                : unpack_std_int4_u16(ushort(words[part]), scale[part]);
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                bb[part * 4 + i] = q[i];
            }
        }
        op.run(aa, bb, cc);

#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            aa[i] = a1[i];
            aa[i + 4] = a1_hi[i];
        }
#pragma unroll
        for (uint part = 0; part < 4; ++part) {
            const half4 q = IS_INT3
                ? unpack_packed_int3_u16(ushort(words[part] >> 12), scale[part])
                : unpack_std_int4_u16(ushort(words[part] >> 16), scale[part]);
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                bb[part * 4 + i] = q[i];
            }
        }
        op.run(aa, bb, cc);
    }

    threadgroup float4 red[KS > 1 ? KS - 1 : 1][M_GT_8 ? 128 : 64];
    if (KS == 1) {
        if (m_lo < M) {
            const size_t base = size_t(m_lo) * N + tile * 32 + xcol;
            *reinterpret_cast<device half4*>(y + base) = half4(cc[0], cc[1], cc[2], cc[3]);
            *reinterpret_cast<device half4*>(y + base + 16) =
                half4(cc[8], cc[9], cc[10], cc[11]);
            if (M_GT_8 && m_hi < M) {
                const size_t base_hi = size_t(m_hi) * N + tile * 32 + xcol;
                *reinterpret_cast<device half4*>(y + base_hi) =
                    half4(cc[4], cc[5], cc[6], cc[7]);
                *reinterpret_cast<device half4*>(y + base_hi + 16) =
                    half4(cc[12], cc[13], cc[14], cc[15]);
            }
        }
        return;
    }
    if (simd > 0 && m_lo < M) {
        red[simd - 1][row * 8 + (xcol / 4)] = float4(cc[0], cc[1], cc[2], cc[3]);
        red[simd - 1][row * 8 + (xcol / 4) + 4] = float4(cc[8], cc[9], cc[10], cc[11]);
        if (M_GT_8 && m_hi < M) {
            red[simd - 1][(row + 8) * 8 + (xcol / 4)] = float4(cc[4], cc[5], cc[6], cc[7]);
            red[simd - 1][(row + 8) * 8 + (xcol / 4) + 4] =
                float4(cc[12], cc[13], cc[14], cc[15]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && m_lo < M) {
        float4 v0 = float4(cc[0], cc[1], cc[2], cc[3]);
        float4 v1 = float4(cc[8], cc[9], cc[10], cc[11]);
#pragma unroll
        for (uint k = 0; k < KS - 1; ++k) {
            v0 += red[k][row * 8 + (xcol / 4)];
            v1 += red[k][row * 8 + (xcol / 4) + 4];
        }
        const size_t base = size_t(m_lo) * N + tile * 32 + xcol;
        *reinterpret_cast<device half4*>(y + base) = half4(v0);
        *reinterpret_cast<device half4*>(y + base + 16) = half4(v1);
        if (M_GT_8 && m_hi < M) {
            float4 v2 = float4(cc[4], cc[5], cc[6], cc[7]);
            float4 v3 = float4(cc[12], cc[13], cc[14], cc[15]);
#pragma unroll
            for (uint k = 0; k < KS - 1; ++k) {
                v2 += red[k][(row + 8) * 8 + (xcol / 4)];
                v3 += red[k][(row + 8) * 8 + (xcol / 4) + 4];
            }
            const size_t base_hi = size_t(m_hi) * N + tile * 32 + xcol;
            *reinterpret_cast<device half4*>(y + base_hi) = half4(v2);
            *reinterpret_cast<device half4*>(y + base_hi + 16) = half4(v3);
        }
    }
}

#define INSTANTIATE_PACKED_DECODE(KS, IS_INT3, M_GT_8, SUFFIX)                               \
    template [[host_name("ort_mlx_nax_packed_" #SUFFIX)]]                                    \
    kernel void ort_mlx_nax_packed_decode<KS, IS_INT3, M_GT_8>(                              \
        const device half*, const device uint*, const device half*, device half*,            \
        constant NaxMatMulParams&, uint, uint, uint2)

INSTANTIATE_PACKED_DECODE(1, false, false, int4_ks1_m8);
INSTANTIATE_PACKED_DECODE(1, false, true, int4_ks1_m16);
INSTANTIATE_PACKED_DECODE(2, false, false, int4_ks2_m8);
INSTANTIATE_PACKED_DECODE(2, false, true, int4_ks2_m16);
INSTANTIATE_PACKED_DECODE(4, false, false, int4_ks4_m8);

INSTANTIATE_PACKED_DECODE(1, true, false, int3_ks1_m8);
INSTANTIATE_PACKED_DECODE(1, true, true, int3_ks1_m16);
INSTANTIATE_PACKED_DECODE(2, true, false, int3_ks2_m8);
INSTANTIATE_PACKED_DECODE(2, true, true, int3_ks2_m16);
INSTANTIATE_PACKED_DECODE(4, true, false, int3_ks4_m8);
INSTANTIATE_PACKED_DECODE(4, true, true, int3_ks4_m16);
INSTANTIATE_PACKED_DECODE(8, true, false, int3_ks8_m8);

// ============================================================================
// 3. Lane-packed INT4/INT3 NAX prefill (BM=2*SM, BN=64, SG=4, 2D M-band L2 swizzle)
//    Zero threadgroup memory, zero barriers: each simdgroup unpacks a 32x16 weight
//    subtile directly into cooperative-tensor registers and reuses it across SM rows.
// ============================================================================

template <int SM, bool IS_INT3, size_t M_EXT>
static inline void ort_mlx_nax_packed_prefill_tile(
    const device half* a,
    const device uint* w,
    const device half* s,
    device half* y,
    uint M,
    uint K,
    uint N,
    uint Groups,
    uint m_base,
    uint tile,
    uint row,
    uint w_lane) {
    const uint n_base = tile * 32;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SM, 32, 16, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
        const_cast<device half*>(a), dextents<int, 2>(int(K), int(M)));
    auto tY = tensor<device half, dextents<int, 2>, tensor_inline>(
        y, dextents<int, 2>(int(N), int(M)));

    auto bb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        decltype(tA.template slice<16, M_EXT>(0, 0)),
        metal::remove_addrspace_t<decltype(bb)>,
        float>();
#pragma unroll
    for (int i = 0; i < cc.get_capacity(); ++i) {
        cc[i] = 0.0f;
    }

    const device half4* s_tile =
        reinterpret_cast<const device half4*>(s) + size_t(tile) * Groups * 8 + row;
    const device uint4* w_tile_i4 =
        reinterpret_cast<const device uint4*>(w) + size_t(tile) * Groups * 32 + w_lane;

    for (uint g = 0; g < Groups; ++g) {
        uint4 words;
        if (IS_INT3) {
            const device uint* wp =
                w + ((size_t(tile) * Groups + g) * 32 + w_lane) * 3;
            const uint lo = wp[0];
            const uint mid = wp[1];
            const uint hi = wp[2];
            words = uint4(
                lo,
                (lo >> 24) | (mid << 8),
                (mid >> 16) | (hi << 16),
                hi >> 8);
        } else {
            words = w_tile_i4[g * 32];
        }
        const half4 scale = s_tile[g * 8];

#pragma unroll
        for (uint part = 0; part < 4; ++part) {
            const half4 q = IS_INT3
                ? unpack_packed_int3_u16(ushort(words[part]), scale[part])
                : unpack_std_int4_u16(ushort(words[part]), scale[part]);
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                bb[part * 4 + i] = q[i];
            }
        }
        auto a_lo = tA.template slice<16, M_EXT>(int(g * 32), int(m_base));
        op.run(a_lo, bb, cc);

#pragma unroll
        for (uint part = 0; part < 4; ++part) {
            const half4 q = IS_INT3
                ? unpack_packed_int3_u16(ushort(words[part] >> 12), scale[part])
                : unpack_std_int4_u16(ushort(words[part] >> 16), scale[part]);
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                bb[part * 4 + i] = q[i];
            }
        }
        auto a_hi = tA.template slice<16, M_EXT>(int(g * 32 + 16), int(m_base));
        op.run(a_hi, bb, cc);
    }

    auto ch = op.template get_destination_cooperative_tensor<
        decltype(tA.template slice<16, M_EXT>(0, 0)),
        metal::remove_addrspace_t<decltype(bb)>,
        half>();
#pragma unroll
    for (int i = 0; i < cc.get_capacity(); ++i) {
        ch[i] = half(cc[i]);
    }
    auto y_slice = tY.template slice<32, M_EXT>(int(n_base), int(m_base));
    ch.store(y_slice);
}

template <int SM, int BM_BAND, bool IS_INT3>
kernel void ort_mlx_nax_packed_prefill(
    const device half* a [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device half* s [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant NaxMatMulParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr uint WN = 2;
    constexpr uint WM = 2;
    constexpr uint BM = SM * WM;
    const uint M = p.M;
    const uint K = p.K;
    const uint N = p.N;
    const uint Groups = p.Groups;
    const uint Tiles = N / 32;
    const uint grid_n = (Tiles + WN - 1) / WN;
    const uint grid_m = (M + BM - 1) / BM;

    uint gx = tgid.x;
    uint gy = tgid.y;
    if constexpr (BM_BAND > 0) {
        const uint linear = gy * grid_n + gx;
        const uint band_tiles = uint(BM_BAND) * grid_n;
        const uint band = linear / band_tiles;
        const uint rem = linear % band_tiles;
        const uint m_in_band = min(uint(BM_BAND), grid_m - band * uint(BM_BAND));
        gx = rem / m_in_band;
        gy = band * uint(BM_BAND) + (rem % m_in_band);
    }

    const uint m_base = gy * BM + (simd / WN) * uint(SM);
    if (m_base >= M) {
        return;
    }
    const uint tile = gx * WN + (simd % WN);
    if (tile >= Tiles) {
        return;
    }

    const uint row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint xcol = (((lane >> 2) & 2) | (lane & 1)) * 4;
    const uint w_lane = row * 4 + xcol / 4;

    // Static SM slices keep interior tiles free of per-row bounds checks; tail tiles use
    // metal::dynamic_extent so loads and stores clamp strictly to M - m_base.
    if (m_base + uint(SM) <= M) {
        ort_mlx_nax_packed_prefill_tile<SM, IS_INT3, SM>(
            a, w, s, y, M, K, N, Groups, m_base, tile, row, w_lane);
    } else {
        ort_mlx_nax_packed_prefill_tile<SM, IS_INT3, metal::dynamic_extent>(
            a, w, s, y, M, K, N, Groups, m_base, tile, row, w_lane);
    }
}

#define INSTANTIATE_PACKED_PREFILL(SM, BM_BAND, IS_INT3, SUFFIX)                             \
    template [[host_name("ort_mlx_nax_packed_prefill_" #SUFFIX)]]                            \
    kernel void ort_mlx_nax_packed_prefill<SM, BM_BAND, IS_INT3>(                            \
        const device half*, const device uint*, const device half*, device half*,            \
        constant NaxMatMulParams&, uint, uint, uint2)

INSTANTIATE_PACKED_PREFILL(32, 8, false, int4_sm32);
INSTANTIATE_PACKED_PREFILL(64, 8, false, int4_sm64);
INSTANTIATE_PACKED_PREFILL(32, 32, true, int3_sm32);
INSTANTIATE_PACKED_PREFILL(64, 32, true, int3_sm64);

// ============================================================================

struct NaxQwen4QMoEParams {
    uint T;
    uint max_tiles;
    uint bm;
    uint _pad;
};

inline half qmoe_swiglu_f16(float g_f, float u_f) {
    const half gh = half(g_f);
    const half uh = half(u_f);
    const float g = float(gh);
    const float sig_f = (g >= 0.0f) ? (1.0f / (1.0f + exp(-g))) : (exp(g) / (1.0f + exp(g)));
    const half sig = half(sig_f);
    const half swish = gh * sig;
    return swish * uh;
}

kernel void ort_qwen4_qmoe_route(
    const device half* router [[buffer(0)]],
    device int* route_expert [[buffer(1)]],
    device half* route_gate [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint row = tgid.y;
    const device half* inputs = router + size_t(row) * 256u;
    device int* out_exp = route_expert + size_t(row) * 8u;
    device half* out_gate = route_gate + size_t(row) * 8u;
    uint keys[8];
    bool has_nan = false;
#pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        const uint expert = i * 32u + lane;
        uint bits = as_type<ushort>(inputs[expert]);
        const uint magnitude = bits & 0x7fffu;
        has_nan |= magnitude > 0x7c00u;
        if (magnitude == 0u) {
            bits = 0u;
        }
        const uint ordered = bits >= 0x8000u ? 0xffffu - bits : 0x8000u + bits;
        keys[i] = (ordered << 8) | expert;
    }
    if (simd_any(has_nan)) {
        if (lane < 8u) {
            out_exp[lane] = -1;
            out_gate[lane] = half(NAN);
        }
        return;
    }
    uint chosen_exp = 0u;
    float chosen_val = -INFINITY;
#pragma unroll
    for (uint pick = 0; pick < 8u; ++pick) {
        uint best = 0u;
#pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            best = max(best, keys[i]);
        }
        best = simd_max(best);
        if (lane == pick) {
            chosen_exp = best & 0xffu;
            chosen_val = float(inputs[chosen_exp]);
        }
#pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            if (keys[i] == best) {
                keys[i] = 0u;
            }
        }
    }
    const float max_v = simd_max(lane < 8u ? chosen_val : -INFINITY);
    const float ex = (lane < 8u) ? exp(chosen_val - max_v) : 0.0f;
    const float sum_e = simd_sum(ex);
    if (lane < 8u) {
        out_exp[lane] = int(chosen_exp);
        out_gate[lane] = half(ex / sum_e);
    }
}

kernel void ort_qwen4_qmoe_build_tiles(
    const device int* route_expert [[buffer(0)]],
    const device half* route_gate [[buffer(1)]],
    device uint* tile_count [[buffer(2)]],
    device uint4* tile_meta [[buffer(3)]],
    device uint* sorted_token [[buffer(4)]],
    device uint* sorted_slot [[buffer(5)]],
    device half* sorted_gate [[buffer(6)]],
    constant NaxQwen4QMoEParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[256];
    threadgroup uint sg_totals[8];
    threadgroup uint sg_tile_totals[8];
    threadgroup atomic_uint write_cursor[256];

    const uint R = p.T * 8u;
    const uint BM = p.bm;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < R; r += 256u) {
        const int e = route_expert[r];
        if (e >= 0 && e < 256) {
            atomic_fetch_add_explicit(&counts[uint(e)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint nt = (c + BM - 1u) / BM;
    const uint c_scan = simd_prefix_exclusive_sum(c);
    const uint t_scan = simd_prefix_exclusive_sum(nt);
    if (lane == 31u) {
        sg_totals[sg] = c_scan + c;
        sg_tile_totals[sg] = t_scan + nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint v_c = (lane < 8u) ? sg_totals[lane] : 0u;
        const uint v_t = (lane < 8u) ? sg_tile_totals[lane] : 0u;
        const uint p_c = simd_prefix_exclusive_sum(v_c);
        const uint p_t = simd_prefix_exclusive_sum(v_t);
        if (lane < 8u) {
            sg_totals[lane] = p_c;
            sg_tile_totals[lane] = p_t;
        }
        if (lane == 7u) {
            tile_count[0] = p_t + v_t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint off = c_scan + sg_totals[sg];
    const uint toff = t_scan + sg_tile_totals[sg];
    atomic_store_explicit(&write_cursor[tid], off, memory_order_relaxed);

    for (uint k = 0u; k < nt; ++k) {
        const uint start = off + k * BM;
        const uint len = min(BM, c - k * BM);
        tile_meta[toff + k] = uint4(tid, start, len, 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < R; r += 256u) {
        const int e = route_expert[r];
        if (e >= 0 && e < 256) {
            const uint pos =
                atomic_fetch_add_explicit(&write_cursor[uint(e)], 1u, memory_order_relaxed);
            sorted_token[pos] = r >> 3;
            sorted_slot[pos] = r;
            sorted_gate[pos] = route_gate[r];
        }
    }
}

template <uint BM, bool PRESCALE = false>
kernel void ort_qwen4_qmoe_nax_fc1_swiglu(
    const device half* a [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device half* s [[buffer(2)]],
    const device uint* tile_count [[buffer(3)]],
    const device uint4* tile_meta [[buffer(4)]],
    const device uint* sorted_token [[buffer(5)]],
    device half* a2 [[buffer(6)]],
    const device half* c_w [[buffer(7)]],
    device atomic_uint* fixup_cnt [[buffer(8)]],
    const device float* a_norm [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    if (tgid.y >= tile_count[0]) {
        return;
    }
    const uint4 meta = tile_meta[tgid.y];
    const uint expert = meta.x;
    const uint sorted_start = meta.y;
    const uint len = meta.z;

    constexpr uint K = 2048u;
    constexpr uint N = 1024u;
    constexpr uint Groups = 64u;
    constexpr uint KS = 8u;
    constexpr uint K_BLK = 8u;
    constexpr uint RED_STRIDE = (BM > 8u) ? 128u : 64u;

    const uint row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    const uint k4 = ((lane >> 2) & 2u) | (lane & 1u);
    const uint xcol = k4 * 4u;
    const uint tile0 = tgid.x;

    const uint tid = simd * 32u + lane;
    const uint ld_g = tid & 7u;
    const uint r_local = tid >> 3;

    threadgroup union {
        struct {
            uint4 w[2][K_BLK][32];
            half s[2][K_BLK][32];
        } stage;
        struct {
            float4 red[KS - 1][RED_STRIDE];
        } ep;
    } smem;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto aa = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto bb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(aa)>,
        metal::remove_addrspace_t<decltype(bb)>,
        float>();
    auto cc1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(aa)>,
        metal::remove_addrspace_t<decltype(bb)>,
        float>();
#pragma unroll
    for (uint i = 0; i < 16u; ++i) {
        cc0[i] = 0.0f;
        if (BM >= 32u) {
            cc1[i] = 0.0f;
        }
    }

    const uint r0 = row;
    const uint r1 = row + 8u;
    const uint r2 = row + 16u;
    const uint r3 = row + 24u;
    const bool ok0 = (r0 < len);
    const bool ok1 = (BM >= 16u) && (r1 < len);
    const bool ok2 = (BM >= 32u) && (r2 < len);
    const bool ok3 = (BM >= 32u) && (r3 < len);
    const bool has_hi = (BM >= 32u) && (len > 16u);

    const device half* a0_p =
        ok0 ? (a + size_t(sorted_token[sorted_start + r0]) * K + xcol) : nullptr;
    const device half* a1_p =
        ok1 ? (a + size_t(sorted_token[sorted_start + r1]) * K + xcol) : nullptr;
    const device half* a2_p =
        ok2 ? (a + size_t(sorted_token[sorted_start + r2]) * K + xcol) : nullptr;
    const device half* a3_p =
        ok3 ? (a + size_t(sorted_token[sorted_start + r3]) * K + xcol) : nullptr;

    const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w);
    const size_t exp_row_base =
        size_t(expert) * size_t(N * Groups) + size_t(tile0 * 32u + r_local) * Groups;

    smem.stage.w[0][ld_g][r_local] = w_u4[exp_row_base + ld_g];
    smem.stage.s[0][ld_g][r_local] = s[exp_row_base + ld_g];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint g = 0u; g < Groups; g += K_BLK) {
        const uint next_g = g + K_BLK;
        const uint nxt = buf ^ 1u;
        uint4 w_pref = uint4(0);
        half s_pref = half(0);
        if (next_g < Groups) {
            w_pref = w_u4[exp_row_base + next_g + ld_g];
            s_pref = s[exp_row_base + next_g + ld_g];
        }

        const uint gg = simd;
        const threadgroup ushort* w_u16 =
            reinterpret_cast<const threadgroup ushort*>(&smem.stage.w[buf][gg][0]);
        const size_t k_off = size_t(g + gg) * 32u;

        if constexpr (PRESCALE) {
            half sc_cache[4];
#pragma unroll
            for (uint part = 0u; part < 4u; ++part) {
                const uint r_idx = part * 8u + row;
                const half sc = smem.stage.s[buf][gg][r_idx];
                sc_cache[part] = sc;
                const half4 q = unpack_std_int4_u16(w_u16[r_idx * 8u + k4], sc);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    bb[part * 4u + i] = q[i];
                }
            }
            {
                const half4 a0 =
                    ok0 ? *reinterpret_cast<const device half4*>(a0_p + k_off) : half4(0);
                const half4 a1 =
                    ok1 ? *reinterpret_cast<const device half4*>(a1_p + k_off) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a0[i];
                    aa[i + 4u] = a1[i];
                }
                op.run(aa, bb, cc0);
            }
            if (has_hi) {
                const half4 a2v =
                    ok2 ? *reinterpret_cast<const device half4*>(a2_p + k_off) : half4(0);
                const half4 a3v =
                    ok3 ? *reinterpret_cast<const device half4*>(a3_p + k_off) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a2v[i];
                    aa[i + 4u] = a3v[i];
                }
                op.run(aa, bb, cc1);
            }

#pragma unroll
            for (uint part = 0u; part < 4u; ++part) {
                const uint r_idx = part * 8u + row;
                const half4 q = unpack_std_int4_u16(w_u16[r_idx * 8u + 4u + k4], sc_cache[part]);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    bb[part * 4u + i] = q[i];
                }
            }
            {
                const half4 a0 =
                    ok0 ? *reinterpret_cast<const device half4*>(a0_p + k_off + 16u) : half4(0);
                const half4 a1 =
                    ok1 ? *reinterpret_cast<const device half4*>(a1_p + k_off + 16u) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a0[i];
                    aa[i + 4u] = a1[i];
                }
                op.run(aa, bb, cc0);
            }
            if (has_hi) {
                const half4 a2v =
                    ok2 ? *reinterpret_cast<const device half4*>(a2_p + k_off + 16u) : half4(0);
                const half4 a3v =
                    ok3 ? *reinterpret_cast<const device half4*>(a3_p + k_off + 16u) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a2v[i];
                    aa[i + 4u] = a3v[i];
                }
                op.run(aa, bb, cc1);
            }
        } else {
            // Accumulate unscaled integer codes per 32-element group, then scale in FP32 to avoid
            // FP16 weight-rounding cancellation errors.
            auto tmp0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(aa)>,
                metal::remove_addrspace_t<decltype(bb)>,
                float>();
            auto tmp1 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(aa)>,
                metal::remove_addrspace_t<decltype(bb)>,
                float>();
#pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                tmp0[i] = 0.0f;
                if (has_hi) {
                    tmp1[i] = 0.0f;
                }
            }

            // First 16 elements of the 32-element quantization group.
#pragma unroll
            for (uint part = 0u; part < 4u; ++part) {
                const uint r_idx = part * 8u + row;
                const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + k4]);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    bb[part * 4u + i] = q[i];
                }
            }
            {
                const half4 a0 =
                    ok0 ? *reinterpret_cast<const device half4*>(a0_p + k_off) : half4(0);
                const half4 a1 =
                    ok1 ? *reinterpret_cast<const device half4*>(a1_p + k_off) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a0[i];
                    aa[i + 4u] = a1[i];
                }
                op.run(aa, bb, tmp0);
            }
            if (has_hi) {
                const half4 a2v =
                    ok2 ? *reinterpret_cast<const device half4*>(a2_p + k_off) : half4(0);
                const half4 a3v =
                    ok3 ? *reinterpret_cast<const device half4*>(a3_p + k_off) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a2v[i];
                    aa[i + 4u] = a3v[i];
                }
                op.run(aa, bb, tmp1);
            }

            // Second 16 elements of the 32-element quantization group.
#pragma unroll
            for (uint part = 0u; part < 4u; ++part) {
                const uint r_idx = part * 8u + row;
                const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + 4u + k4]);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    bb[part * 4u + i] = q[i];
                }
            }
            {
                const half4 a0 =
                    ok0 ? *reinterpret_cast<const device half4*>(a0_p + k_off + 16u) : half4(0);
                const half4 a1 =
                    ok1 ? *reinterpret_cast<const device half4*>(a1_p + k_off + 16u) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a0[i];
                    aa[i + 4u] = a1[i];
                }
                op.run(aa, bb, tmp0);
            }
            if (has_hi) {
                const half4 a2v =
                    ok2 ? *reinterpret_cast<const device half4*>(a2_p + k_off + 16u) : half4(0);
                const half4 a3v =
                    ok3 ? *reinterpret_cast<const device half4*>(a3_p + k_off + 16u) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a2v[i];
                    aa[i + 4u] = a3v[i];
                }
                op.run(aa, bb, tmp1);
            }

            const float4 s_lo = float4(
                *reinterpret_cast<const threadgroup half4*>(&smem.stage.s[buf][gg][xcol]));
            const float4 s_hi = float4(
                *reinterpret_cast<const threadgroup half4*>(&smem.stage.s[buf][gg][xcol + 16u]));
#pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                cc0[i] = fma(tmp0[i], s_lo[i], cc0[i]);
                cc0[i + 4u] = fma(tmp0[i + 4u], s_lo[i], cc0[i + 4u]);
                cc0[i + 8u] = fma(tmp0[i + 8u], s_hi[i], cc0[i + 8u]);
                cc0[i + 12u] = fma(tmp0[i + 12u], s_hi[i], cc0[i + 12u]);
                if (has_hi) {
                    cc1[i] = fma(tmp1[i], s_lo[i], cc1[i]);
                    cc1[i + 4u] = fma(tmp1[i + 4u], s_lo[i], cc1[i + 4u]);
                    cc1[i + 8u] = fma(tmp1[i + 8u], s_hi[i], cc1[i + 8u]);
                    cc1[i + 12u] = fma(tmp1[i + 12u], s_hi[i], cc1[i + 12u]);
                }
            }
        }

        if (next_g < Groups) {
            smem.stage.w[nxt][ld_g][r_local] = w_pref;
            smem.stage.s[nxt][ld_g][r_local] = s_pref;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
        }
    }

    // Reduce cc0 (rows 0..15) and write fused SwiGLU to a2[sorted_row, 512].
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd > 0u && ok0) {
        smem.ep.red[simd - 1u][row * 8u + k4] = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        smem.ep.red[simd - 1u][row * 8u + k4 + 4u] = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
        if (ok1) {
            smem.ep.red[simd - 1u][(row + 8u) * 8u + k4] = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            smem.ep.red[simd - 1u][(row + 8u) * 8u + k4 + 4u] =
                float4(cc0[12], cc0[13], cc0[14], cc0[15]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && ok0) {
        float4 v0 = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        float4 v1 = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
#pragma unroll
        for (uint k = 0u; k < KS - 1u; ++k) {
            v0 += smem.ep.red[k][row * 8u + k4];
            v1 += smem.ep.red[k][row * 8u + k4 + 4u];
        }
        const size_t ob0 = size_t(sorted_start + r0) * 512u + tile0 * 16u + k4 * 2u;
        if constexpr (PRESCALE) {
            const float norm2_0 = a_norm[sorted_token[sorted_start + r0]];
            const device uint* w_exp = w + size_t(expert) * size_t(N * Groups) * 4u;
            const device half* s_exp = s + size_t(expert) * size_t(N * Groups);
            const device half* cw_exp = c_w + size_t(expert) * N;
            const uint col0 = tile0 * 32u + xcol;
            *reinterpret_cast<device half2*>(a2 + ob0) = fixup_prescale_swiglu_h2(
                v0, norm2_0, cw_exp, a0_p - xcol, w_exp, s_exp, col0, Groups, fixup_cnt);
            *reinterpret_cast<device half2*>(a2 + ob0 + 8u) = fixup_prescale_swiglu_h2(
                v1, norm2_0, cw_exp, a0_p - xcol, w_exp, s_exp, col0 + 16u, Groups, fixup_cnt);
        } else {
            *reinterpret_cast<device half2*>(a2 + ob0) =
                half2(qmoe_swiglu_f16(v0.x, v0.y), qmoe_swiglu_f16(v0.z, v0.w));
            *reinterpret_cast<device half2*>(a2 + ob0 + 8u) =
                half2(qmoe_swiglu_f16(v1.x, v1.y), qmoe_swiglu_f16(v1.z, v1.w));
        }
        if (ok1) {
            float4 v2 = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            float4 v3 = float4(cc0[12], cc0[13], cc0[14], cc0[15]);
#pragma unroll
            for (uint k = 0u; k < KS - 1u; ++k) {
                v2 += smem.ep.red[k][(row + 8u) * 8u + k4];
                v3 += smem.ep.red[k][(row + 8u) * 8u + k4 + 4u];
            }
            const size_t ob1 = size_t(sorted_start + r1) * 512u + tile0 * 16u + k4 * 2u;
            if constexpr (PRESCALE) {
                const float norm2_1 = a_norm[sorted_token[sorted_start + r1]];
                const device uint* w_exp = w + size_t(expert) * size_t(N * Groups) * 4u;
                const device half* s_exp = s + size_t(expert) * size_t(N * Groups);
                const device half* cw_exp = c_w + size_t(expert) * N;
                const uint col0 = tile0 * 32u + xcol;
                *reinterpret_cast<device half2*>(a2 + ob1) = fixup_prescale_swiglu_h2(
                    v2, norm2_1, cw_exp, a1_p - xcol, w_exp, s_exp, col0, Groups, fixup_cnt);
                *reinterpret_cast<device half2*>(a2 + ob1 + 8u) = fixup_prescale_swiglu_h2(
                    v3, norm2_1, cw_exp, a1_p - xcol, w_exp, s_exp, col0 + 16u, Groups, fixup_cnt);
            } else {
                *reinterpret_cast<device half2*>(a2 + ob1) =
                    half2(qmoe_swiglu_f16(v2.x, v2.y), qmoe_swiglu_f16(v2.z, v2.w));
                *reinterpret_cast<device half2*>(a2 + ob1 + 8u) =
                    half2(qmoe_swiglu_f16(v3.x, v3.y), qmoe_swiglu_f16(v3.z, v3.w));
            }
        }
    }

    if (has_hi) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd > 0u && ok2) {
            smem.ep.red[simd - 1u][row * 8u + k4] = float4(cc1[0], cc1[1], cc1[2], cc1[3]);
            smem.ep.red[simd - 1u][row * 8u + k4 + 4u] = float4(cc1[8], cc1[9], cc1[10], cc1[11]);
            if (ok3) {
                smem.ep.red[simd - 1u][(row + 8u) * 8u + k4] =
                    float4(cc1[4], cc1[5], cc1[6], cc1[7]);
                smem.ep.red[simd - 1u][(row + 8u) * 8u + k4 + 4u] =
                    float4(cc1[12], cc1[13], cc1[14], cc1[15]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u && ok2) {
            float4 v0 = float4(cc1[0], cc1[1], cc1[2], cc1[3]);
            float4 v1 = float4(cc1[8], cc1[9], cc1[10], cc1[11]);
#pragma unroll
            for (uint k = 0u; k < KS - 1u; ++k) {
                v0 += smem.ep.red[k][row * 8u + k4];
                v1 += smem.ep.red[k][row * 8u + k4 + 4u];
            }
            const size_t ob2 = size_t(sorted_start + r2) * 512u + tile0 * 16u + k4 * 2u;
            if constexpr (PRESCALE) {
                const float norm2_2 = a_norm[sorted_token[sorted_start + r2]];
                const device uint* w_exp = w + size_t(expert) * size_t(N * Groups) * 4u;
                const device half* s_exp = s + size_t(expert) * size_t(N * Groups);
                const device half* cw_exp = c_w + size_t(expert) * N;
                const uint col0 = tile0 * 32u + xcol;
                *reinterpret_cast<device half2*>(a2 + ob2) = fixup_prescale_swiglu_h2(
                    v0, norm2_2, cw_exp, a2_p - xcol, w_exp, s_exp, col0, Groups, fixup_cnt);
                *reinterpret_cast<device half2*>(a2 + ob2 + 8u) = fixup_prescale_swiglu_h2(
                    v1, norm2_2, cw_exp, a2_p - xcol, w_exp, s_exp, col0 + 16u, Groups, fixup_cnt);
            } else {
                *reinterpret_cast<device half2*>(a2 + ob2) =
                    half2(qmoe_swiglu_f16(v0.x, v0.y), qmoe_swiglu_f16(v0.z, v0.w));
                *reinterpret_cast<device half2*>(a2 + ob2 + 8u) =
                    half2(qmoe_swiglu_f16(v1.x, v1.y), qmoe_swiglu_f16(v1.z, v1.w));
            }
            if (ok3) {
                float4 v2 = float4(cc1[4], cc1[5], cc1[6], cc1[7]);
                float4 v3 = float4(cc1[12], cc1[13], cc1[14], cc1[15]);
#pragma unroll
                for (uint k = 0u; k < KS - 1u; ++k) {
                    v2 += smem.ep.red[k][(row + 8u) * 8u + k4];
                    v3 += smem.ep.red[k][(row + 8u) * 8u + k4 + 4u];
                }
                const size_t ob3 = size_t(sorted_start + r3) * 512u + tile0 * 16u + k4 * 2u;
                if constexpr (PRESCALE) {
                    const float norm2_3 = a_norm[sorted_token[sorted_start + r3]];
                    const device uint* w_exp = w + size_t(expert) * size_t(N * Groups) * 4u;
                    const device half* s_exp = s + size_t(expert) * size_t(N * Groups);
                    const device half* cw_exp = c_w + size_t(expert) * N;
                    const uint col0 = tile0 * 32u + xcol;
                    *reinterpret_cast<device half2*>(a2 + ob3) = fixup_prescale_swiglu_h2(
                        v2, norm2_3, cw_exp, a3_p - xcol, w_exp, s_exp, col0, Groups, fixup_cnt);
                    *reinterpret_cast<device half2*>(a2 + ob3 + 8u) = fixup_prescale_swiglu_h2(
                        v3, norm2_3, cw_exp, a3_p - xcol, w_exp, s_exp, col0 + 16u, Groups,
                        fixup_cnt);
                } else {
                    *reinterpret_cast<device half2*>(a2 + ob3) =
                        half2(qmoe_swiglu_f16(v2.x, v2.y), qmoe_swiglu_f16(v2.z, v2.w));
                    *reinterpret_cast<device half2*>(a2 + ob3 + 8u) =
                        half2(qmoe_swiglu_f16(v3.x, v3.y), qmoe_swiglu_f16(v3.z, v3.w));
                }
            }
        }
    }
}

template <uint BM, bool PRESCALE = false>
kernel void ort_qwen4_qmoe_nax_fc2_weighted(
    const device half* a2 [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device half* s [[buffer(2)]],
    const device uint* tile_count [[buffer(3)]],
    const device uint4* tile_meta [[buffer(4)]],
    const device uint* sorted_slot [[buffer(5)]],
    const device half* sorted_gate [[buffer(6)]],
    device half* c2 [[buffer(7)]],
    const device half* c_w [[buffer(8)]],
    device atomic_uint* fixup_cnt [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    if (tgid.y >= tile_count[0]) {
        return;
    }
    const uint4 meta = tile_meta[tgid.y];
    const uint expert = meta.x;
    const uint sorted_start = meta.y;
    const uint len = meta.z;

    constexpr uint K = 512u;
    constexpr uint N = 2048u;
    constexpr uint Groups = 16u;
    constexpr uint KS = 8u;
    constexpr uint K_BLK = 8u;
    constexpr uint RED_STRIDE = (BM > 8u) ? 128u : 64u;

    const uint row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    const uint k4 = ((lane >> 2) & 2u) | (lane & 1u);
    const uint xcol = k4 * 4u;
    const uint tile0 = tgid.x;

    const uint tid = simd * 32u + lane;
    const uint ld_g = tid & 7u;
    const uint r_local = tid >> 3;

    threadgroup union {
        struct {
            uint4 w[2][K_BLK][32];
            half s[2][K_BLK][32];
        } stage;
        struct {
            float4 red[KS - 1][RED_STRIDE];
            float x2[KS - 1][(BM > 8u) ? 16u : 8u];
        } ep;
    } smem;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto aa = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto bb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(aa)>,
        metal::remove_addrspace_t<decltype(bb)>,
        float>();
    auto cc1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(aa)>,
        metal::remove_addrspace_t<decltype(bb)>,
        float>();
#pragma unroll
    for (uint i = 0; i < 16u; ++i) {
        cc0[i] = 0.0f;
        if (BM >= 32u) {
            cc1[i] = 0.0f;
        }
    }

    const uint r0 = row;
    const uint r1 = row + 8u;
    const uint r2 = row + 16u;
    const uint r3 = row + 24u;
    const bool ok0 = (r0 < len);
    const bool ok1 = (BM >= 16u) && (r1 < len);
    const bool ok2 = (BM >= 32u) && (r2 < len);
    const bool ok3 = (BM >= 32u) && (r3 < len);
    const bool has_hi = (BM >= 32u) && (len > 16u);

    const device half* a0_p = ok0 ? (a2 + size_t(sorted_start + r0) * K + xcol) : nullptr;
    const device half* a1_p = ok1 ? (a2 + size_t(sorted_start + r1) * K + xcol) : nullptr;
    const device half* a2_p = ok2 ? (a2 + size_t(sorted_start + r2) * K + xcol) : nullptr;
    const device half* a3_p = ok3 ? (a2 + size_t(sorted_start + r3) * K + xcol) : nullptr;

    const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w);
    const size_t exp_row_base =
        size_t(expert) * size_t(N * Groups) + size_t(tile0 * 32u + r_local) * Groups;

    smem.stage.w[0][ld_g][r_local] = w_u4[exp_row_base + ld_g];
    smem.stage.s[0][ld_g][r_local] = s[exp_row_base + ld_g];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    float x2_0 = 0.0f;
    float x2_1 = 0.0f;
    float x2_2 = 0.0f;
    float x2_3 = 0.0f;
    for (uint g = 0u; g < Groups; g += K_BLK) {
        const uint next_g = g + K_BLK;
        const uint nxt = buf ^ 1u;
        uint4 w_pref = uint4(0);
        half s_pref = half(0);
        if (next_g < Groups) {
            w_pref = w_u4[exp_row_base + next_g + ld_g];
            s_pref = s[exp_row_base + next_g + ld_g];
        }

        const uint gg = simd;
        const threadgroup ushort* w_u16 =
            reinterpret_cast<const threadgroup ushort*>(&smem.stage.w[buf][gg][0]);
        const size_t k_off = size_t(g + gg) * 32u;

        if constexpr (PRESCALE) {
            half sc_cache[4];
#pragma unroll
            for (uint part = 0u; part < 4u; ++part) {
                const uint r_idx = part * 8u + row;
                const half sc = smem.stage.s[buf][gg][r_idx];
                sc_cache[part] = sc;
                const half4 q = unpack_std_int4_u16(w_u16[r_idx * 8u + k4], sc);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    bb[part * 4u + i] = q[i];
                }
            }
            {
                const half4 a0 =
                    ok0 ? *reinterpret_cast<const device half4*>(a0_p + k_off) : half4(0);
                const half4 a1 =
                    ok1 ? *reinterpret_cast<const device half4*>(a1_p + k_off) : half4(0);
                x2_0 += dot(float4(a0), float4(a0));
                if (BM >= 16u) {
                    x2_1 += dot(float4(a1), float4(a1));
                }
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a0[i];
                    aa[i + 4u] = a1[i];
                }
                op.run(aa, bb, cc0);
            }
            if (has_hi) {
                const half4 a2v =
                    ok2 ? *reinterpret_cast<const device half4*>(a2_p + k_off) : half4(0);
                const half4 a3v =
                    ok3 ? *reinterpret_cast<const device half4*>(a3_p + k_off) : half4(0);
                x2_2 += dot(float4(a2v), float4(a2v));
                x2_3 += dot(float4(a3v), float4(a3v));
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a2v[i];
                    aa[i + 4u] = a3v[i];
                }
                op.run(aa, bb, cc1);
            }

#pragma unroll
            for (uint part = 0u; part < 4u; ++part) {
                const uint r_idx = part * 8u + row;
                const half4 q = unpack_std_int4_u16(w_u16[r_idx * 8u + 4u + k4], sc_cache[part]);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    bb[part * 4u + i] = q[i];
                }
            }
            {
                const half4 a0 =
                    ok0 ? *reinterpret_cast<const device half4*>(a0_p + k_off + 16u) : half4(0);
                const half4 a1 =
                    ok1 ? *reinterpret_cast<const device half4*>(a1_p + k_off + 16u) : half4(0);
                x2_0 += dot(float4(a0), float4(a0));
                if (BM >= 16u) {
                    x2_1 += dot(float4(a1), float4(a1));
                }
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a0[i];
                    aa[i + 4u] = a1[i];
                }
                op.run(aa, bb, cc0);
            }
            if (has_hi) {
                const half4 a2v =
                    ok2 ? *reinterpret_cast<const device half4*>(a2_p + k_off + 16u) : half4(0);
                const half4 a3v =
                    ok3 ? *reinterpret_cast<const device half4*>(a3_p + k_off + 16u) : half4(0);
                x2_2 += dot(float4(a2v), float4(a2v));
                x2_3 += dot(float4(a3v), float4(a3v));
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a2v[i];
                    aa[i + 4u] = a3v[i];
                }
                op.run(aa, bb, cc1);
            }
        } else {
            auto tmp0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(aa)>,
                metal::remove_addrspace_t<decltype(bb)>,
                float>();
            auto tmp1 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(aa)>,
                metal::remove_addrspace_t<decltype(bb)>,
                float>();
#pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                tmp0[i] = 0.0f;
                if (has_hi) {
                    tmp1[i] = 0.0f;
                }
            }

#pragma unroll
            for (uint part = 0u; part < 4u; ++part) {
                const uint r_idx = part * 8u + row;
                const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + k4]);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    bb[part * 4u + i] = q[i];
                }
            }
            {
                const half4 a0 =
                    ok0 ? *reinterpret_cast<const device half4*>(a0_p + k_off) : half4(0);
                const half4 a1 =
                    ok1 ? *reinterpret_cast<const device half4*>(a1_p + k_off) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a0[i];
                    aa[i + 4u] = a1[i];
                }
                op.run(aa, bb, tmp0);
            }
            if (has_hi) {
                const half4 a2v =
                    ok2 ? *reinterpret_cast<const device half4*>(a2_p + k_off) : half4(0);
                const half4 a3v =
                    ok3 ? *reinterpret_cast<const device half4*>(a3_p + k_off) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a2v[i];
                    aa[i + 4u] = a3v[i];
                }
                op.run(aa, bb, tmp1);
            }

#pragma unroll
            for (uint part = 0u; part < 4u; ++part) {
                const uint r_idx = part * 8u + row;
                const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + 4u + k4]);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    bb[part * 4u + i] = q[i];
                }
            }
            {
                const half4 a0 =
                    ok0 ? *reinterpret_cast<const device half4*>(a0_p + k_off + 16u) : half4(0);
                const half4 a1 =
                    ok1 ? *reinterpret_cast<const device half4*>(a1_p + k_off + 16u) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a0[i];
                    aa[i + 4u] = a1[i];
                }
                op.run(aa, bb, tmp0);
            }
            if (has_hi) {
                const half4 a2v =
                    ok2 ? *reinterpret_cast<const device half4*>(a2_p + k_off + 16u) : half4(0);
                const half4 a3v =
                    ok3 ? *reinterpret_cast<const device half4*>(a3_p + k_off + 16u) : half4(0);
#pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    aa[i] = a2v[i];
                    aa[i + 4u] = a3v[i];
                }
                op.run(aa, bb, tmp1);
            }

            const float4 s_lo = float4(
                *reinterpret_cast<const threadgroup half4*>(&smem.stage.s[buf][gg][xcol]));
            const float4 s_hi = float4(
                *reinterpret_cast<const threadgroup half4*>(&smem.stage.s[buf][gg][xcol + 16u]));
#pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                cc0[i] = fma(tmp0[i], s_lo[i], cc0[i]);
                cc0[i + 4u] = fma(tmp0[i + 4u], s_lo[i], cc0[i + 4u]);
                cc0[i + 8u] = fma(tmp0[i + 8u], s_hi[i], cc0[i + 8u]);
                cc0[i + 12u] = fma(tmp0[i + 12u], s_hi[i], cc0[i + 12u]);
                if (has_hi) {
                    cc1[i] = fma(tmp1[i], s_lo[i], cc1[i]);
                    cc1[i + 4u] = fma(tmp1[i + 4u], s_lo[i], cc1[i + 4u]);
                    cc1[i + 8u] = fma(tmp1[i + 8u], s_hi[i], cc1[i + 8u]);
                    cc1[i + 12u] = fma(tmp1[i + 12u], s_hi[i], cc1[i + 12u]);
                }
            }
        }

        if (next_g < Groups) {
            smem.stage.w[nxt][ld_g][r_local] = w_pref;
            smem.stage.s[nxt][ld_g][r_local] = s_pref;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
        }
    }

    // Reduce cc0 (rows 0..15) and scatter weighted output into c2[slot, 2048].
    if constexpr (PRESCALE) {
        x2_0 += simd_shuffle_xor(x2_0, 1u);
        x2_0 += simd_shuffle_xor(x2_0, 8u);
        if (BM >= 16u) {
            x2_1 += simd_shuffle_xor(x2_1, 1u);
            x2_1 += simd_shuffle_xor(x2_1, 8u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd > 0u && ok0) {
        smem.ep.red[simd - 1u][row * 8u + k4] = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        smem.ep.red[simd - 1u][row * 8u + k4 + 4u] = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
        if constexpr (PRESCALE) {
            if (k4 == 0u) {
                smem.ep.x2[simd - 1u][row] = x2_0;
            }
        }
        if (ok1) {
            smem.ep.red[simd - 1u][(row + 8u) * 8u + k4] = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            smem.ep.red[simd - 1u][(row + 8u) * 8u + k4 + 4u] =
                float4(cc0[12], cc0[13], cc0[14], cc0[15]);
            if constexpr (PRESCALE) {
                if (k4 == 0u) {
                    smem.ep.x2[simd - 1u][row + 8u] = x2_1;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && ok0) {
        float4 v0 = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        float4 v1 = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
#pragma unroll
        for (uint k = 0u; k < KS - 1u; ++k) {
            v0 += smem.ep.red[k][row * 8u + k4];
            v1 += smem.ep.red[k][row * 8u + k4 + 4u];
        }
        const uint slot0 = sorted_slot[sorted_start + r0];
        const half gate0 = sorted_gate[sorted_start + r0];
        const uint col0 = tile0 * 32u + xcol;
        const size_t base0 = size_t(slot0) * N + col0;
        if constexpr (PRESCALE) {
            float x2_sum0 = x2_0;
#pragma unroll
            for (uint k = 0u; k < KS - 1u; ++k) {
                x2_sum0 += smem.ep.x2[k][row];
            }
            const float norm2_0 = sqrt(x2_sum0) * 1.0001f;
            const device uint* w_exp = w + size_t(expert) * size_t(N * Groups) * 4u;
            const device half* s_exp = s + size_t(expert) * size_t(N * Groups);
            const device half* cw_exp = c_w + size_t(expert) * N;
            *reinterpret_cast<device half4*>(c2 + base0) = fixup_prescale_weighted_h4(
                v0, gate0, norm2_0, cw_exp, a0_p - xcol, w_exp, s_exp, col0, Groups, fixup_cnt);
            *reinterpret_cast<device half4*>(c2 + base0 + 16u) = fixup_prescale_weighted_h4(
                v1, gate0, norm2_0, cw_exp, a0_p - xcol, w_exp, s_exp, col0 + 16u, Groups,
                fixup_cnt);
        } else {
            *reinterpret_cast<device half4*>(c2 + base0) = half4(v0) * gate0;
            *reinterpret_cast<device half4*>(c2 + base0 + 16u) = half4(v1) * gate0;
        }
        if (ok1) {
            float4 v2 = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            float4 v3 = float4(cc0[12], cc0[13], cc0[14], cc0[15]);
#pragma unroll
            for (uint k = 0u; k < KS - 1u; ++k) {
                v2 += smem.ep.red[k][(row + 8u) * 8u + k4];
                v3 += smem.ep.red[k][(row + 8u) * 8u + k4 + 4u];
            }
            const uint slot1 = sorted_slot[sorted_start + r1];
            const half gate1 = sorted_gate[sorted_start + r1];
            const size_t base1 = size_t(slot1) * N + col0;
            if constexpr (PRESCALE) {
                float x2_sum1 = x2_1;
#pragma unroll
                for (uint k = 0u; k < KS - 1u; ++k) {
                    x2_sum1 += smem.ep.x2[k][row + 8u];
                }
                const float norm2_1 = sqrt(x2_sum1) * 1.0001f;
                const device uint* w_exp = w + size_t(expert) * size_t(N * Groups) * 4u;
                const device half* s_exp = s + size_t(expert) * size_t(N * Groups);
                const device half* cw_exp = c_w + size_t(expert) * N;
                *reinterpret_cast<device half4*>(c2 + base1) = fixup_prescale_weighted_h4(
                    v2, gate1, norm2_1, cw_exp, a1_p - xcol, w_exp, s_exp, col0, Groups, fixup_cnt);
                *reinterpret_cast<device half4*>(c2 + base1 + 16u) = fixup_prescale_weighted_h4(
                    v3, gate1, norm2_1, cw_exp, a1_p - xcol, w_exp, s_exp, col0 + 16u, Groups,
                    fixup_cnt);
            } else {
                *reinterpret_cast<device half4*>(c2 + base1) = half4(v2) * gate1;
                *reinterpret_cast<device half4*>(c2 + base1 + 16u) = half4(v3) * gate1;
            }
        }
    }

    if (has_hi) {
        if constexpr (PRESCALE) {
            x2_2 += simd_shuffle_xor(x2_2, 1u);
            x2_2 += simd_shuffle_xor(x2_2, 8u);
            x2_3 += simd_shuffle_xor(x2_3, 1u);
            x2_3 += simd_shuffle_xor(x2_3, 8u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd > 0u && ok2) {
            smem.ep.red[simd - 1u][row * 8u + k4] = float4(cc1[0], cc1[1], cc1[2], cc1[3]);
            smem.ep.red[simd - 1u][row * 8u + k4 + 4u] = float4(cc1[8], cc1[9], cc1[10], cc1[11]);
            if constexpr (PRESCALE) {
                if (k4 == 0u) {
                    smem.ep.x2[simd - 1u][row] = x2_2;
                }
            }
            if (ok3) {
                smem.ep.red[simd - 1u][(row + 8u) * 8u + k4] =
                    float4(cc1[4], cc1[5], cc1[6], cc1[7]);
                smem.ep.red[simd - 1u][(row + 8u) * 8u + k4 + 4u] =
                    float4(cc1[12], cc1[13], cc1[14], cc1[15]);
                if constexpr (PRESCALE) {
                    if (k4 == 0u) {
                        smem.ep.x2[simd - 1u][row + 8u] = x2_3;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u && ok2) {
            float4 v0 = float4(cc1[0], cc1[1], cc1[2], cc1[3]);
            float4 v1 = float4(cc1[8], cc1[9], cc1[10], cc1[11]);
#pragma unroll
            for (uint k = 0u; k < KS - 1u; ++k) {
                v0 += smem.ep.red[k][row * 8u + k4];
                v1 += smem.ep.red[k][row * 8u + k4 + 4u];
            }
            const uint slot2 = sorted_slot[sorted_start + r2];
            const half gate2 = sorted_gate[sorted_start + r2];
            const uint col0 = tile0 * 32u + xcol;
            const size_t base2 = size_t(slot2) * N + col0;
            if constexpr (PRESCALE) {
                float x2_sum2 = x2_2;
#pragma unroll
                for (uint k = 0u; k < KS - 1u; ++k) {
                    x2_sum2 += smem.ep.x2[k][row];
                }
                const float norm2_2 = sqrt(x2_sum2) * 1.0001f;
                const device uint* w_exp = w + size_t(expert) * size_t(N * Groups) * 4u;
                const device half* s_exp = s + size_t(expert) * size_t(N * Groups);
                const device half* cw_exp = c_w + size_t(expert) * N;
                *reinterpret_cast<device half4*>(c2 + base2) = fixup_prescale_weighted_h4(
                    v0, gate2, norm2_2, cw_exp, a2_p - xcol, w_exp, s_exp, col0, Groups, fixup_cnt);
                *reinterpret_cast<device half4*>(c2 + base2 + 16u) = fixup_prescale_weighted_h4(
                    v1, gate2, norm2_2, cw_exp, a2_p - xcol, w_exp, s_exp, col0 + 16u, Groups,
                    fixup_cnt);
            } else {
                *reinterpret_cast<device half4*>(c2 + base2) = half4(v0) * gate2;
                *reinterpret_cast<device half4*>(c2 + base2 + 16u) = half4(v1) * gate2;
            }
            if (ok3) {
                float4 v2 = float4(cc1[4], cc1[5], cc1[6], cc1[7]);
                float4 v3 = float4(cc1[12], cc1[13], cc1[14], cc1[15]);
#pragma unroll
                for (uint k = 0u; k < KS - 1u; ++k) {
                    v2 += smem.ep.red[k][(row + 8u) * 8u + k4];
                    v3 += smem.ep.red[k][(row + 8u) * 8u + k4 + 4u];
                }
                const uint slot3 = sorted_slot[sorted_start + r3];
                const half gate3 = sorted_gate[sorted_start + r3];
                const size_t base3 = size_t(slot3) * N + col0;
                if constexpr (PRESCALE) {
                    float x2_sum3 = x2_3;
#pragma unroll
                    for (uint k = 0u; k < KS - 1u; ++k) {
                        x2_sum3 += smem.ep.x2[k][row + 8u];
                    }
                    const float norm2_3 = sqrt(x2_sum3) * 1.0001f;
                    const device uint* w_exp = w + size_t(expert) * size_t(N * Groups) * 4u;
                    const device half* s_exp = s + size_t(expert) * size_t(N * Groups);
                    const device half* cw_exp = c_w + size_t(expert) * N;
                    *reinterpret_cast<device half4*>(c2 + base3) = fixup_prescale_weighted_h4(
                        v2, gate3, norm2_3, cw_exp, a3_p - xcol, w_exp, s_exp, col0, Groups,
                        fixup_cnt);
                    *reinterpret_cast<device half4*>(c2 + base3 + 16u) = fixup_prescale_weighted_h4(
                        v3, gate3, norm2_3, cw_exp, a3_p - xcol, w_exp, s_exp, col0 + 16u, Groups,
                        fixup_cnt);
                } else {
                    *reinterpret_cast<device half4*>(c2 + base3) = half4(v2) * gate3;
                    *reinterpret_cast<device half4*>(c2 + base3 + 16u) = half4(v3) * gate3;
                }
            }
        }
    }
}

kernel void ort_qwen4_qmoe_reduce8(
    const device int* route_expert [[buffer(0)]],
    const device half* c2 [[buffer(1)]],
    device half* y [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint row = tgid.y;
    const uint col4 = tgid.x * 256u + tid;
    device half4* out_p = reinterpret_cast<device half4*>(y + size_t(row) * 2048u) + col4;
    if (route_expert[size_t(row) * 8u] < 0) {
        *out_p = half4(half(NAN));
        return;
    }
    const device half4* c2_row =
        reinterpret_cast<const device half4*>(c2 + size_t(row) * (8u * 2048u));
    float4 acc = float4(0.0f);
#pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        acc += float4(c2_row[k * 512u + col4]);
    }
    *out_p = half4(acc);
}

#define INSTANTIATE_QWEN4_QMOE_NAX(BM, SUFFIX)                                                \
    template [[host_name("ort_qwen4_qmoe_nax_fc1_swiglu_" #SUFFIX)]]                          \
    kernel void ort_qwen4_qmoe_nax_fc1_swiglu<BM, false>(                                     \
        const device half*, const device uint*, const device half*, const device uint*,       \
        const device uint4*, const device uint*, device half*, const device half*,            \
        device atomic_uint*, const device float*, uint, uint, uint2);                         \
    template [[host_name("ort_qwen4_qmoe_nax_fc1_swiglu_" #SUFFIX "_prescale")]]              \
    kernel void ort_qwen4_qmoe_nax_fc1_swiglu<BM, true>(                                      \
        const device half*, const device uint*, const device half*, const device uint*,       \
        const device uint4*, const device uint*, device half*, const device half*,            \
        device atomic_uint*, const device float*, uint, uint, uint2);                         \
    template [[host_name("ort_qwen4_qmoe_nax_fc2_weighted_" #SUFFIX)]]                        \
    kernel void ort_qwen4_qmoe_nax_fc2_weighted<BM, false>(                                   \
        const device half*, const device uint*, const device half*, const device uint*,       \
        const device uint4*, const device uint*, const device half*, device half*,            \
        const device half*, device atomic_uint*, uint, uint, uint2);                          \
    template [[host_name("ort_qwen4_qmoe_nax_fc2_weighted_" #SUFFIX "_prescale")]]            \
    kernel void ort_qwen4_qmoe_nax_fc2_weighted<BM, true>(                                    \
        const device half*, const device uint*, const device half*, const device uint*,       \
        const device uint4*, const device uint*, const device half*, device half*,            \
        const device half*, device atomic_uint*, uint, uint, uint2)

INSTANTIATE_QWEN4_QMOE_NAX(8, bm8);
INSTANTIATE_QWEN4_QMOE_NAX(16, bm16);
INSTANTIATE_QWEN4_QMOE_NAX(32, bm32);

// ============================================================================
// Wave 2D: Zero-barrier SIMD-register small-M (T <= 8) decode QMoE kernels.
//   At T <= 8 decode, ~80-85% of active experts receive 1 token and ~12-15%
//   receive 2 tokens. Replacing 256-thread 16x32x16 NAX MMA + 11 KiB smem +
//   18 barriers with zero-smem, zero-barrier SIMD-register kernels eliminates
//   padded MMA compute, maximizes GPU occupancy, and streams weights at peak
//   LPDDR5X bandwidth.
// ============================================================================

inline float dot32_q4_reg(uint4 wv, half sc, thread const half4 xv[8]) {
    const ushort2 w0 = as_type<ushort2>(wv.x);
    const ushort2 w1 = as_type<ushort2>(wv.y);
    const ushort2 w2 = as_type<ushort2>(wv.z);
    const ushort2 w3 = as_type<ushort2>(wv.w);
    float acc = 0.0f;
    acc += dot(float4(xv[0]), float4(unpack_q4_noscale(w0.x)));
    acc += dot(float4(xv[1]), float4(unpack_q4_noscale(w0.y)));
    acc += dot(float4(xv[2]), float4(unpack_q4_noscale(w1.x)));
    acc += dot(float4(xv[3]), float4(unpack_q4_noscale(w1.y)));
    acc += dot(float4(xv[4]), float4(unpack_q4_noscale(w2.x)));
    acc += dot(float4(xv[5]), float4(unpack_q4_noscale(w2.y)));
    acc += dot(float4(xv[6]), float4(unpack_q4_noscale(w3.x)));
    acc += dot(float4(xv[7]), float4(unpack_q4_noscale(w3.y)));
    return acc * float(sc);
}

inline void unpack32_q4_reg(uint4 wv, thread half4 qv[8]) {
    const ushort2 w0 = as_type<ushort2>(wv.x);
    const ushort2 w1 = as_type<ushort2>(wv.y);
    const ushort2 w2 = as_type<ushort2>(wv.z);
    const ushort2 w3 = as_type<ushort2>(wv.w);
    qv[0] = unpack_q4_noscale(w0.x);
    qv[1] = unpack_q4_noscale(w0.y);
    qv[2] = unpack_q4_noscale(w1.x);
    qv[3] = unpack_q4_noscale(w1.y);
    qv[4] = unpack_q4_noscale(w2.x);
    qv[5] = unpack_q4_noscale(w2.y);
    qv[6] = unpack_q4_noscale(w3.x);
    qv[7] = unpack_q4_noscale(w3.y);
}

inline float dot32_preunpacked(thread const half4 qv[8], const device half4* xp, half sc) {
    float acc = 0.0f;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        acc += dot(float4(xp[i]), float4(qv[i]));
    }
    return acc * float(sc);
}

inline float halfwarp_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

// Fused top-8 routing + expert histogram + prefix scan + route scatter for T <= 8.
// Replaces 2 kernels + 1 full GPU encoder barrier per layer.
kernel void ort_qwen4_qmoe_route_and_build_tiles(
    const device half* router [[buffer(0)]],
    device int* route_expert [[buffer(1)]],
    device uint* tile_count [[buffer(2)]],
    device uint4* tile_meta [[buffer(3)]],
    device uint* sorted_token [[buffer(4)]],
    device uint* sorted_slot [[buffer(5)]],
    device half* sorted_gate [[buffer(6)]],
    constant NaxQwen4QMoEParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int tg_exp[64];
    threadgroup half tg_gate[64];
    threadgroup atomic_uint counts[256];
    threadgroup uint sg_totals[8];
    threadgroup uint sg_tile_totals[8];
    threadgroup atomic_uint write_cursor[256];

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint T = p.T;
    const uint R = T * 8u;

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);

    if (sg < T) {
        const device half* inputs = router + size_t(sg) * 256u;
        uint keys[8];
        bool has_nan = false;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint expert = i * 32u + lane;
            uint bits = as_type<ushort>(inputs[expert]);
            const uint magnitude = bits & 0x7fffu;
            has_nan |= magnitude > 0x7c00u;
            if (magnitude == 0u) {
                bits = 0u;
            }
            const uint ordered = bits >= 0x8000u ? 0xffffu - bits : 0x8000u + bits;
            keys[i] = (ordered << 8) | expert;
        }
        if (simd_any(has_nan)) {
            if (lane < 8u) {
                tg_exp[sg * 8u + lane] = -1;
                tg_gate[sg * 8u + lane] = half(NAN);
                route_expert[sg * 8u + lane] = -1;
            }
        } else {
            uint chosen_exp = 0u;
            float chosen_val = -INFINITY;
#pragma unroll
            for (uint pick = 0u; pick < 8u; ++pick) {
                uint best = 0u;
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    best = max(best, keys[i]);
                }
                best = simd_max(best);
                if (lane == pick) {
                    chosen_exp = best & 0xffu;
                    chosen_val = float(inputs[chosen_exp]);
                }
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (keys[i] == best) {
                        keys[i] = 0u;
                    }
                }
            }
            const float max_v = simd_max(lane < 8u ? chosen_val : -INFINITY);
            const float ex = (lane < 8u) ? exp(chosen_val - max_v) : 0.0f;
            const float sum_e = simd_sum(ex);
            if (lane < 8u) {
                tg_exp[sg * 8u + lane] = int(chosen_exp);
                tg_gate[sg * 8u + lane] = half(ex / sum_e);
                route_expert[sg * 8u + lane] = int(chosen_exp);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < R) {
        const int e = tg_exp[tid];
        if (e >= 0 && e < 256) {
            atomic_fetch_add_explicit(&counts[uint(e)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    // Since T <= 8 and BM = 8, each active expert has 1 <= c <= 8 -> nt is 0 or 1.
    const uint nt = (c > 0u) ? 1u : 0u;
    const uint c_scan = simd_prefix_exclusive_sum(c);
    const uint t_scan = simd_prefix_exclusive_sum(nt);
    if (lane == 31u) {
        sg_totals[sg] = c_scan + c;
        sg_tile_totals[sg] = t_scan + nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint v_c = (lane < 8u) ? sg_totals[lane] : 0u;
        const uint v_t = (lane < 8u) ? sg_tile_totals[lane] : 0u;
        const uint p_c = simd_prefix_exclusive_sum(v_c);
        const uint p_t = simd_prefix_exclusive_sum(v_t);
        if (lane < 8u) {
            sg_totals[lane] = p_c;
            sg_tile_totals[lane] = p_t;
        }
        if (lane == 7u) {
            tile_count[0] = p_t + v_t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint off = c_scan + sg_totals[sg];
    const uint toff = t_scan + sg_tile_totals[sg];
    atomic_store_explicit(&write_cursor[tid], off, memory_order_relaxed);
    if (nt > 0u) {
        tile_meta[toff] = uint4(tid, off, c, 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < R) {
        const int e = tg_exp[tid];
        if (e >= 0 && e < 256) {
            const uint pos =
                atomic_fetch_add_explicit(&write_cursor[uint(e)], 1u, memory_order_relaxed);
            sorted_token[pos] = tid >> 3;
            sorted_slot[pos] = tid;
            sorted_gate[pos] = tg_gate[tid];
        }
    }
}

// Zero-smem, zero-barrier SIMD-register FC1 + fused SwiGLU for T <= 8 (1 <= len <= 8).
// Grid: {64, max_tiles, 1}, Threadgroup: {128, 1, 1} (4 simdgroups x 2 pairs = 8 pairs/TG).
kernel void ort_qwen4_qmoe_smallm_fc1_swiglu(
    const device half* a [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device half* s [[buffer(2)]],
    const device uint* tile_count [[buffer(3)]],
    const device uint4* tile_meta [[buffer(4)]],
    const device uint* sorted_token [[buffer(5)]],
    device half* a2 [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    if (tgid.y >= tile_count[0]) {
        return;
    }
    const uint4 meta = tile_meta[tgid.y];
    const uint expert = meta.x;
    const uint sorted_start = meta.y;
    const uint len = meta.z;

    constexpr uint K = 2048u;
    constexpr uint N = 1024u;
    constexpr uint Groups = 64u;

    const uint j0 = tgid.x * 8u + simd * 2u;
    const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w);
    const size_t exp_base = size_t(expert) * size_t(N * Groups);
    const size_t r_g0 = exp_base + size_t(2u * j0 + 0u) * Groups;
    const size_t r_u0 = exp_base + size_t(2u * j0 + 1u) * Groups;
    const size_t r_g1 = exp_base + size_t(2u * j0 + 2u) * Groups;
    const size_t r_u1 = exp_base + size_t(2u * j0 + 3u) * Groups;

    if (len == 1u) {
        const device half* x0_base = a + size_t(sorted_token[sorted_start]) * K;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
#pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint g = pass * 32u + lane;
            const device half4* xp = reinterpret_cast<const device half4*>(x0_base + g * 32u);
            half4 xv[8];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                xv[i] = xp[i];
            }
            g0 += dot32_q4_reg(w_u4[r_g0 + g], s[r_g0 + g], xv);
            u0 += dot32_q4_reg(w_u4[r_u0 + g], s[r_u0 + g], xv);
            g1 += dot32_q4_reg(w_u4[r_g1 + g], s[r_g1 + g], xv);
            u1 += dot32_q4_reg(w_u4[r_u1 + g], s[r_u1 + g], xv);
        }
        g0 = simd_sum(g0);
        u0 = simd_sum(u0);
        g1 = simd_sum(g1);
        u1 = simd_sum(u1);
        if (lane == 0u) {
            *reinterpret_cast<device half2*>(a2 + size_t(sorted_start) * 512u + j0) =
                half2(qmoe_swiglu_f16(g0, u0), qmoe_swiglu_f16(g1, u1));
        }
        return;
    }

    if (len == 2u) {
        const device half* x0_base = a + size_t(sorted_token[sorted_start]) * K;
        const device half* x1_base = a + size_t(sorted_token[sorted_start + 1u]) * K;
        float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
        float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
#pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint g = pass * 32u + lane;
            const device half4* xp0 = reinterpret_cast<const device half4*>(x0_base + g * 32u);
            const device half4* xp1 = reinterpret_cast<const device half4*>(x1_base + g * 32u);
            half4 qv[8];
            half sc = s[r_g0 + g];
            unpack32_q4_reg(w_u4[r_g0 + g], qv);
            g0_0 += dot32_preunpacked(qv, xp0, sc);
            g0_1 += dot32_preunpacked(qv, xp1, sc);
            sc = s[r_u0 + g];
            unpack32_q4_reg(w_u4[r_u0 + g], qv);
            u0_0 += dot32_preunpacked(qv, xp0, sc);
            u0_1 += dot32_preunpacked(qv, xp1, sc);
            sc = s[r_g1 + g];
            unpack32_q4_reg(w_u4[r_g1 + g], qv);
            g1_0 += dot32_preunpacked(qv, xp0, sc);
            g1_1 += dot32_preunpacked(qv, xp1, sc);
            sc = s[r_u1 + g];
            unpack32_q4_reg(w_u4[r_u1 + g], qv);
            u1_0 += dot32_preunpacked(qv, xp0, sc);
            u1_1 += dot32_preunpacked(qv, xp1, sc);
        }
        g0_0 = simd_sum(g0_0); u0_0 = simd_sum(u0_0);
        g1_0 = simd_sum(g1_0); u1_0 = simd_sum(u1_0);
        g0_1 = simd_sum(g0_1); u0_1 = simd_sum(u0_1);
        g1_1 = simd_sum(g1_1); u1_1 = simd_sum(u1_1);
        if (lane == 0u) {
            *reinterpret_cast<device half2*>(a2 + size_t(sorted_start) * 512u + j0) =
                half2(qmoe_swiglu_f16(g0_0, u0_0), qmoe_swiglu_f16(g1_0, u1_0));
            *reinterpret_cast<device half2*>(a2 + size_t(sorted_start + 1u) * 512u + j0) =
                half2(qmoe_swiglu_f16(g0_1, u0_1), qmoe_swiglu_f16(g1_1, u1_1));
        }
        return;
    }

    // General path: 3 <= len <= 8 (each weight row loaded & unpacked ONCE across all len tokens)
    uint toks[8];
    for (uint r = 0u; r < len; ++r) {
        toks[r] = sorted_token[sorted_start + r];
    }
    float g0[8], u0[8], g1[8], u1[8];
    for (uint r = 0u; r < len; ++r) {
        g0[r] = 0.0f; u0[r] = 0.0f; g1[r] = 0.0f; u1[r] = 0.0f;
    }
#pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint g = pass * 32u + lane;
        const size_t k_off = size_t(g) * 32u;
        half4 qv[8];
        half sc = s[r_g0 + g];
        unpack32_q4_reg(w_u4[r_g0 + g], qv);
        for (uint r = 0u; r < len; ++r) {
            g0[r] += dot32_preunpacked(
                qv, reinterpret_cast<const device half4*>(a + size_t(toks[r]) * K + k_off), sc);
        }
        sc = s[r_u0 + g];
        unpack32_q4_reg(w_u4[r_u0 + g], qv);
        for (uint r = 0u; r < len; ++r) {
            u0[r] += dot32_preunpacked(
                qv, reinterpret_cast<const device half4*>(a + size_t(toks[r]) * K + k_off), sc);
        }
        sc = s[r_g1 + g];
        unpack32_q4_reg(w_u4[r_g1 + g], qv);
        for (uint r = 0u; r < len; ++r) {
            g1[r] += dot32_preunpacked(
                qv, reinterpret_cast<const device half4*>(a + size_t(toks[r]) * K + k_off), sc);
        }
        sc = s[r_u1 + g];
        unpack32_q4_reg(w_u4[r_u1 + g], qv);
        for (uint r = 0u; r < len; ++r) {
            u1[r] += dot32_preunpacked(
                qv, reinterpret_cast<const device half4*>(a + size_t(toks[r]) * K + k_off), sc);
        }
    }
    for (uint r = 0u; r < len; ++r) {
        const float vg0 = simd_sum(g0[r]);
        const float vu0 = simd_sum(u0[r]);
        const float vg1 = simd_sum(g1[r]);
        const float vu1 = simd_sum(u1[r]);
        if (lane == 0u) {
            *reinterpret_cast<device half2*>(a2 + size_t(sorted_start + r) * 512u + j0) =
                half2(qmoe_swiglu_f16(vg0, vu0), qmoe_swiglu_f16(vg1, vu1));
        }
    }
}

// Zero-smem, zero-barrier 16-lane half-warp SIMD-register FC2 + weighted scatter for T <= 8.
// Grid: {64, max_tiles, 1}, Threadgroup: {128, 1, 1} (8 half-warps x 4 rows = 32 rows/TG).
kernel void ort_qwen4_qmoe_smallm_fc2_weighted(
    const device half* a2 [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device half* s [[buffer(2)]],
    const device uint* tile_count [[buffer(3)]],
    const device uint4* tile_meta [[buffer(4)]],
    const device uint* sorted_slot [[buffer(5)]],
    const device half* sorted_gate [[buffer(6)]],
    device half* c2 [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    if (tgid.y >= tile_count[0]) {
        return;
    }
    const uint4 meta = tile_meta[tgid.y];
    const uint expert = meta.x;
    const uint sorted_start = meta.y;
    const uint len = meta.z;

    constexpr uint K = 512u;
    constexpr uint N = 2048u;
    constexpr uint Groups = 16u;

    const uint hw = tid >> 4;
    const uint g = tid & 15u;
    const uint n0 = (tgid.x * 8u + hw) * 4u;

    const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w);
    const size_t exp_base = size_t(expert) * size_t(N * Groups);
    const size_t r0 = exp_base + size_t(n0 + 0u) * Groups + g;
    const size_t r1 = exp_base + size_t(n0 + 1u) * Groups + g;
    const size_t r2 = exp_base + size_t(n0 + 2u) * Groups + g;
    const size_t r3 = exp_base + size_t(n0 + 3u) * Groups + g;

    if (len == 1u) {
        const device half4* ap =
            reinterpret_cast<const device half4*>(a2 + size_t(sorted_start) * K + g * 32u);
        half4 av[8];
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            av[i] = ap[i];
        }
        float v0 = halfwarp_sum(dot32_q4_reg(w_u4[r0], s[r0], av));
        float v1 = halfwarp_sum(dot32_q4_reg(w_u4[r1], s[r1], av));
        float v2 = halfwarp_sum(dot32_q4_reg(w_u4[r2], s[r2], av));
        float v3 = halfwarp_sum(dot32_q4_reg(w_u4[r3], s[r3], av));
        if (g == 0u) {
            const uint slot0 = sorted_slot[sorted_start];
            const half gate0 = sorted_gate[sorted_start];
            *reinterpret_cast<device half4*>(c2 + size_t(slot0) * N + n0) =
                half4(float4(v0, v1, v2, v3)) * gate0;
        }
        return;
    }

    if (len == 2u) {
        const device half4* ap0 =
            reinterpret_cast<const device half4*>(a2 + size_t(sorted_start) * K + g * 32u);
        const device half4* ap1 =
            reinterpret_cast<const device half4*>(a2 + size_t(sorted_start + 1u) * K + g * 32u);
        half4 qv[8];
        half sc = s[r0];
        unpack32_q4_reg(w_u4[r0], qv);
        float v0_0 = halfwarp_sum(dot32_preunpacked(qv, ap0, sc));
        float v0_1 = halfwarp_sum(dot32_preunpacked(qv, ap1, sc));
        sc = s[r1];
        unpack32_q4_reg(w_u4[r1], qv);
        float v1_0 = halfwarp_sum(dot32_preunpacked(qv, ap0, sc));
        float v1_1 = halfwarp_sum(dot32_preunpacked(qv, ap1, sc));
        sc = s[r2];
        unpack32_q4_reg(w_u4[r2], qv);
        float v2_0 = halfwarp_sum(dot32_preunpacked(qv, ap0, sc));
        float v2_1 = halfwarp_sum(dot32_preunpacked(qv, ap1, sc));
        sc = s[r3];
        unpack32_q4_reg(w_u4[r3], qv);
        float v3_0 = halfwarp_sum(dot32_preunpacked(qv, ap0, sc));
        float v3_1 = halfwarp_sum(dot32_preunpacked(qv, ap1, sc));
        if (g == 0u) {
            const uint slot0 = sorted_slot[sorted_start];
            const half gate0 = sorted_gate[sorted_start];
            *reinterpret_cast<device half4*>(c2 + size_t(slot0) * N + n0) =
                half4(float4(v0_0, v1_0, v2_0, v3_0)) * gate0;
            const uint slot1 = sorted_slot[sorted_start + 1u];
            const half gate1 = sorted_gate[sorted_start + 1u];
            *reinterpret_cast<device half4*>(c2 + size_t(slot1) * N + n0) =
                half4(float4(v0_1, v1_1, v2_1, v3_1)) * gate1;
        }
        return;
    }

    // General path: 3 <= len <= 8
    float v0[8], v1[8], v2[8], v3[8];
    half4 qv[8];
    half sc = s[r0];
    unpack32_q4_reg(w_u4[r0], qv);
    for (uint r = 0u; r < len; ++r) {
        v0[r] = dot32_preunpacked(
            qv,
            reinterpret_cast<const device half4*>(a2 + size_t(sorted_start + r) * K + g * 32u),
            sc);
    }
    sc = s[r1];
    unpack32_q4_reg(w_u4[r1], qv);
    for (uint r = 0u; r < len; ++r) {
        v1[r] = dot32_preunpacked(
            qv,
            reinterpret_cast<const device half4*>(a2 + size_t(sorted_start + r) * K + g * 32u),
            sc);
    }
    sc = s[r2];
    unpack32_q4_reg(w_u4[r2], qv);
    for (uint r = 0u; r < len; ++r) {
        v2[r] = dot32_preunpacked(
            qv,
            reinterpret_cast<const device half4*>(a2 + size_t(sorted_start + r) * K + g * 32u),
            sc);
    }
    sc = s[r3];
    unpack32_q4_reg(w_u4[r3], qv);
    for (uint r = 0u; r < len; ++r) {
        v3[r] = dot32_preunpacked(
            qv,
            reinterpret_cast<const device half4*>(a2 + size_t(sorted_start + r) * K + g * 32u),
            sc);
    }
    for (uint r = 0u; r < len; ++r) {
        const float s0 = halfwarp_sum(v0[r]);
        const float s1 = halfwarp_sum(v1[r]);
        const float s2 = halfwarp_sum(v2[r]);
        const float s3 = halfwarp_sum(v3[r]);
        if (g == 0u) {
            const uint slot_r = sorted_slot[sorted_start + r];
            const half gate_r = sorted_gate[sorted_start + r];
            *reinterpret_cast<device half4*>(c2 + size_t(slot_r) * N + n0) =
                half4(float4(s0, s1, s2, s3)) * gate_r;
        }
    }
}
// ============================================================================
// Wave 2G-2a: GQA-8 SparsePagedAttention (16 Q heads, 2 KV heads, D=256)
// ============================================================================
// Wave 2E / 2F: Fused Qwen4 mHC Hyper-Connection, Split-SwiGLU, and DFlash2
// Dynamic-Convolution kernels (zero precision loss, zero intermediate DRAM).
// ============================================================================

struct Qwen4HcNormParams {
    uint T;
    float eps;
};

struct Qwen4HcSimpleParams {
    uint T;
    uint H;
};

struct Dflash2DynConvParams {
    uint T;
    uint delta_pair; // 0 = prepare (deltas 0,1), 1 = finish (deltas 2,3)
};

// 1. Qwen4HcNorm: Reshape([-1,4,2048]) -> RMSNorm(scale[2048], eps) -> Reshape([-1,8192]) -> Mul(weight[8192])
// Grid: {4, T, 1}, TG: {256, 1, 1} (8 elements = 2 x half4 per thread)
kernel void ort_qwen4_hc_norm(
    device const half* streams [[buffer(0)]],
    device const half* scale [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant Qwen4HcNormParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tgid.x;
    const uint t = tgid.y;
    if (t >= p.T || s >= 4u) return;

    const device half4* st4 = reinterpret_cast<const device half4*>(streams) + (size_t(t) * 4u + s) * 512u;
    const device half4* sc4 = reinterpret_cast<const device half4*>(scale);
    const device half4* w4 = reinterpret_cast<const device half4*>(weight) + size_t(s) * 512u;
    device half4* out4 = reinterpret_cast<device half4*>(out) + (size_t(t) * 4u + s) * 512u;

    const float4 x0 = float4(st4[tid]);
    const float4 x1 = float4(st4[tid + 256u]);
    float ss = simd_sum(dot(x0, x0) + dot(x1, x1));

    threadgroup float sg_sum[8];
    if (lane == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_sum[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) sg_sum[0] = rsqrt(v * (1.0f / 2048.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];

    out4[tid] = (half4(x0 * inv) * sc4[tid]) * w4[tid];
    out4[tid + 256u] = (half4(x1 * inv) * sc4[tid + 256u]) * w4[tid + 256u];
}

// 2. Qwen4HcDownAct: Split(raw260, [256,4]) -> down=silu(x/4), inj=sigmoid(x/4)*2
// Grid: {T, 1, 1}, TG: {288, 1, 1}
kernel void ort_qwen4_hc_down_act(
    device const half* raw260 [[buffer(0)]],
    device half* out_down [[buffer(1)]],
    device half* out_inj [[buffer(2)]],
    constant Qwen4HcSimpleParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tgid.x;
    if (t >= p.T || tid >= 260u) return;
    const half x = raw260[size_t(t) * 260u + tid];
    const half d = x * half(0.25h);
    const half sig = half(1.0f / (1.0f + exp(-float(d))));
    if (tid < 256u) {
        out_down[size_t(t) * 256u + tid] = d * sig;
    } else {
        out_inj[size_t(t) * 4u + (tid - 256u)] = sig * half(2.0h);
    }
}

// 3. Qwen4HcPreMixMean: ReduceMean(Reshape(hc_norm,[-1,4,2048]) * Reshape(Sigmoid(up_raw),[-1,4,2048]), axis=-2)
// Grid: {2, T, 1}, TG: {256, 1, 1}
kernel void ort_qwen4_hc_pre_mix_mean(
    device const half* hc_norm [[buffer(0)]],
    device const half* up_raw [[buffer(1)]],
    device half* mixed [[buffer(2)]],
    constant Qwen4HcSimpleParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tgid.y;
    const uint col4 = tgid.x * 256u + tid;
    if (t >= p.T || col4 >= 512u) return;

    const device half4* hn4 = reinterpret_cast<const device half4*>(hc_norm) + size_t(t) * 2048u + col4;
    const device half4* ur4 = reinterpret_cast<const device half4*>(up_raw) + size_t(t) * 2048u + col4;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < 4u; ++s) {
        const half4 h = hn4[s * 512u];
        const half4 u = ur4[s * 512u];
        const half4 sig = half4(1.0f / (1.0f + exp(-float4(u))));
        acc += float4(h * sig);
    }
    reinterpret_cast<device half4*>(mixed)[size_t(t) * 512u + col4] = half4(acc * 0.25f);
}

// Enforce ONNX FP16 Mul -> Add rounding boundary (prevent Clang/Metal FP16 FMA contraction).
static inline half4 exact_mul_add_f16(half4 a, half4 b, half c) {
#pragma clang fp contract(off)
    const half4 prod = b * c;
    return a + prod;
}

// 4. Qwen4HcInject: streams[T,8192] + Reshape(Unsqueeze(block_out,-2) * Unsqueeze(inject_w,-1), [-1,8192])
// Grid: {4, T, 1}, TG: {256, 1, 1}
kernel void ort_qwen4_hc_inject(
    device const half* streams [[buffer(0)]],
    device const half* block_out [[buffer(1)]],
    device const half* inject_w [[buffer(2)]],
    device half* out_streams [[buffer(3)]],
    constant Qwen4HcSimpleParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint s = tgid.x;
    const uint t = tgid.y;
    if (t >= p.T || s >= 4u) return;

    const half w = inject_w[size_t(t) * 4u + s];
    const device half4* st4 = reinterpret_cast<const device half4*>(streams) + (size_t(t) * 4u + s) * 512u;
    const device half4* bo4 = reinterpret_cast<const device half4*>(block_out) + size_t(t) * 512u;
    device half4* out4 = reinterpret_cast<device half4*>(out_streams) + (size_t(t) * 4u + s) * 512u;

    out4[tid] = exact_mul_add_f16(st4[tid], bo4[tid], w);
    out4[tid + 256u] = exact_mul_add_f16(st4[tid + 256u], bo4[tid + 256u], w);
}

// 5. Qwen4HcInjectAndNorm: Super-fused Inject + Next HcNorm (eliminates 80 full [T,8192] DRAM round-trips!)
// Grid: {4, T, 1}, TG: {256, 1, 1}
kernel void ort_qwen4_hc_inject_and_norm(
    device const half* streams [[buffer(0)]],
    device const half* block_out [[buffer(1)]],
    device const half* inject_w [[buffer(2)]],
    device const half* next_scale [[buffer(3)]],
    device const half* next_weight [[buffer(4)]],
    device half* out_streams [[buffer(5)]],
    device half* out_norm [[buffer(6)]],
    constant Qwen4HcNormParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tgid.x;
    const uint t = tgid.y;
    if (t >= p.T || s >= 4u) return;

    const half w = inject_w[size_t(t) * 4u + s];
    const device half4* st4 = reinterpret_cast<const device half4*>(streams) + (size_t(t) * 4u + s) * 512u;
    const device half4* bo4 = reinterpret_cast<const device half4*>(block_out) + size_t(t) * 512u;
    const device half4* sc4 = reinterpret_cast<const device half4*>(next_scale);
    const device half4* nw4 = reinterpret_cast<const device half4*>(next_weight) + size_t(s) * 512u;
    device half4* os4 = reinterpret_cast<device half4*>(out_streams) + (size_t(t) * 4u + s) * 512u;
    device half4* on4 = reinterpret_cast<device half4*>(out_norm) + (size_t(t) * 4u + s) * 512u;

    const half4 ns0 = exact_mul_add_f16(st4[tid], bo4[tid], w);
    const half4 ns1 = exact_mul_add_f16(st4[tid + 256u], bo4[tid + 256u], w);
    os4[tid] = ns0;
    os4[tid + 256u] = ns1;

    const float4 x0 = float4(ns0);
    const float4 x1 = float4(ns1);
    float ss = simd_sum(dot(x0, x0) + dot(x1, x1));

    threadgroup float sg_sum[8];
    if (lane == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_sum[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) sg_sum[0] = rsqrt(v * (1.0f / 2048.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];

    on4[tid] = (half4(x0 * inv) * sc4[tid]) * nw4[tid];
    on4[tid + 256u] = (half4(x1 * inv) * sc4[tid + 256u]) * nw4[tid + 256u];
}

// 6. Qwen4SplitSwiglu: Split(x[T,2H], axis=-1, [H,H]) -> (gate * sigmoid(gate)) * up
// Grid: {(H/4 + 255)/256, T, 1}, TG: {256, 1, 1}
kernel void ort_qwen4_split_swiglu(
    device const half* x [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant Qwen4HcSimpleParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tgid.y;
    const uint H4 = p.H >> 2u;
    const uint col4 = tgid.x * 256u + tid;
    if (t >= p.T || col4 >= H4) return;

    const device half4* row4 = reinterpret_cast<const device half4*>(x) + size_t(t) * (2u * H4);
    const half4 g = row4[col4];
    const half4 u = row4[H4 + col4];
    const half4 sig = half4(1.0f / (1.0f + exp(-float4(g))));
    reinterpret_cast<device half4*>(out)[size_t(t) * H4 + col4] = (g * sig) * u;
}

// 7a. Dflash2DynConv (FP16 output, prepare: delta_pair=0)
// Grid: {2, T, 1}, TG: {256, 1, 1}
kernel void ort_dflash2_dynconv_fp16(
    device const half* x [[buffer(0)]],
    device const half* kp [[buffer(1)]],
    device const half* base0 [[buffer(2)]],
    device const half* base1 [[buffer(3)]],
    device const half* mask [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant Dflash2DynConvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tgid.y;
    const uint col4 = tgid.x * 256u + tid;
    if (t >= p.T || col4 >= 512u) return;

    const uint g = col4 >> 2u; // 16 cols per group = 4 half4s
    const uint prev_t = (t == 0u) ? 0u : (t - 1u);
    const uint kp_base = t * 512u + p.delta_pair * 256u;
    const half d0 = kp[kp_base + g];
    const half d1 = kp[kp_base + 128u + g];

    const device half4* x4 = reinterpret_cast<const device half4*>(x);
    const half4 c0 = reinterpret_cast<const device half4*>(base0)[col4] + d0;
    const half4 c1 = reinterpret_cast<const device half4*>(base1)[col4] + d1;
    const half4 x_cur = x4[size_t(t) * 512u + col4];
    const half4 x_prv = x4[size_t(prev_t) * 512u + col4];
    const half m = mask[t];

    {
#pragma clang fp contract(off)
        const half4 p0 = x_cur * c0;
        const half4 p1 = x_prv * c1;
        const half4 p1m = p1 * m;
        reinterpret_cast<device half4*>(out)[size_t(t) * 512u + col4] = p0 + p1m;
    }
}

// 7b. Dflash2DynConv (FP32 output, finish: delta_pair=1)
// Grid: {2, T, 1}, TG: {256, 1, 1}
kernel void ort_dflash2_dynconv_fp32(
    device const half* x [[buffer(0)]],
    device const half* kp [[buffer(1)]],
    device const half* base0 [[buffer(2)]],
    device const half* base1 [[buffer(3)]],
    device const half* mask [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Dflash2DynConvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tgid.y;
    const uint col4 = tgid.x * 256u + tid;
    if (t >= p.T || col4 >= 512u) return;

    const uint g = col4 >> 2u;
    const uint prev_t = (t == 0u) ? 0u : (t - 1u);
    const uint kp_base = t * 512u + p.delta_pair * 256u;
    const half d0 = kp[kp_base + g];
    const half d1 = kp[kp_base + 128u + g];

    const device half4* x4 = reinterpret_cast<const device half4*>(x);
    const half4 c0 = reinterpret_cast<const device half4*>(base0)[col4] + d0;
    const half4 c1 = reinterpret_cast<const device half4*>(base1)[col4] + d1;
    const half4 x_cur = x4[size_t(t) * 512u + col4];
    const half4 x_prv = x4[size_t(prev_t) * 512u + col4];
    const half m = mask[t];

    {
#pragma clang fp contract(off)
        const float4 p0 = float4(x_cur) * float4(c0);
        const float4 p1 = float4(x_prv) * float4(c1);
        const float4 p1m = p1 * float(m);
        reinterpret_cast<device float4*>(out)[size_t(t) * 512u + col4] = p0 + p1m;
    }
}

// ============================================================================
// Wave 2G-1: Fused GatedRMSNorm, GatedAdd+HcInject(AndNorm), and SigmoidMul
// ============================================================================

struct Qwen4GatedRmsNormParams {
    uint rows;
    uint C;
    float eps;
    uint use_silu;
};

// 8. GatedRMSNorm: FP32 RMSNorm(x, scale, eps) * act(gate) -> FP16.
// Grid: {(rows + 3)/4, 1, 1}, TG: {128, 1, 1} (4 simdgroups = 4 rows/TG, zero smem).
kernel void ort_qwen4_gated_rms_norm(
    device const half* x [[buffer(0)]],
    device const half* scale [[buffer(1)]],
    device const half* gate [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant Qwen4GatedRmsNormParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tgid.x * 4u + sg;
    if (r >= p.rows) return;
    const uint C4 = p.C >> 2u;
    const device half4* x4 = reinterpret_cast<const device half4*>(x) + size_t(r) * C4;
    const device half4* s4 = reinterpret_cast<const device half4*>(scale);
    const device half4* g4 = reinterpret_cast<const device half4*>(gate) + size_t(r) * C4;
    device half4* o4 = reinterpret_cast<device half4*>(out) + size_t(r) * C4;

    if (C4 == 32u) {
        const float4 xv = float4(x4[lane]);
        const float ss = simd_sum(dot(xv, xv));
        const float inv = rsqrt(ss * (1.0f / 128.0f) + p.eps);
        const float4 gv = float4(g4[lane]);
        const float4 sig = 1.0f / (1.0f + exp(-gv));
        const float4 act = p.use_silu ? (gv * sig) : sig;
        o4[lane] = half4((xv * inv * float4(s4[lane])) * act);
        return;
    }

    float ss = 0.0f;
    for (uint i = lane; i < C4; i += 32u) {
        const float4 xv = float4(x4[i]);
        ss += dot(xv, xv);
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / float(p.C) + p.eps);
    for (uint i = lane; i < C4; i += 32u) {
        const float4 xv = float4(x4[i]);
        const float4 gv = float4(g4[i]);
        const float4 sig = 1.0f / (1.0f + exp(-gv));
        const float4 act = p.use_silu ? (gv * sig) : sig;
        o4[i] = half4((xv * inv * float4(s4[i])) * act);
    }
}

// 9a. Fused Sigmoid(gate_raw[T,1]) * shared[T,2048] + qmoe[T,2048] -> HcInject.
// Grid: {4, T, 1}, TG: {256, 1, 1}
kernel void ort_qwen4_gated_add_hc_inject(
    device const half* streams [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device const half* y [[buffer(2)]],
    device const half* gate_raw [[buffer(3)]],
    device const half* inject_w [[buffer(4)]],
    device half* out_streams [[buffer(5)]],
    constant Qwen4HcSimpleParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint s = tgid.x;
    const uint t = tgid.y;
    if (t >= p.T || s >= 4u) return;

    const half g = half(1.0f / (1.0f + exp(-float(gate_raw[t]))));
    const half w = inject_w[size_t(t) * 4u + s];
    const device half4* st4 = reinterpret_cast<const device half4*>(streams) + (size_t(t) * 4u + s) * 512u;
    const device half4* x4 = reinterpret_cast<const device half4*>(x) + size_t(t) * 512u;
    const device half4* y4 = reinterpret_cast<const device half4*>(y) + size_t(t) * 512u;
    device half4* out4 = reinterpret_cast<device half4*>(out_streams) + (size_t(t) * 4u + s) * 512u;

    const half4 bo0 = exact_mul_add_f16(x4[tid], y4[tid], g);
    const half4 bo1 = exact_mul_add_f16(x4[tid + 256u], y4[tid + 256u], g);
    out4[tid] = exact_mul_add_f16(st4[tid], bo0, w);
    out4[tid + 256u] = exact_mul_add_f16(st4[tid + 256u], bo1, w);
}

// 9b. Super-fused Sigmoid(gate_raw[T,1]) * shared + qmoe -> HcInjectAndNorm.
// Grid: {4, T, 1}, TG: {256, 1, 1}
kernel void ort_qwen4_gated_add_hc_inject_and_norm(
    device const half* streams [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device const half* y [[buffer(2)]],
    device const half* gate_raw [[buffer(3)]],
    device const half* inject_w [[buffer(4)]],
    device const half* next_scale [[buffer(5)]],
    device const half* next_weight [[buffer(6)]],
    device half* out_streams [[buffer(7)]],
    device half* out_norm [[buffer(8)]],
    constant Qwen4HcNormParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tgid.x;
    const uint t = tgid.y;
    if (t >= p.T || s >= 4u) return;

    const half g = half(1.0f / (1.0f + exp(-float(gate_raw[t]))));
    const half w = inject_w[size_t(t) * 4u + s];
    const device half4* st4 = reinterpret_cast<const device half4*>(streams) + (size_t(t) * 4u + s) * 512u;
    const device half4* x4 = reinterpret_cast<const device half4*>(x) + size_t(t) * 512u;
    const device half4* y4 = reinterpret_cast<const device half4*>(y) + size_t(t) * 512u;
    const device half4* sc4 = reinterpret_cast<const device half4*>(next_scale);
    const device half4* nw4 = reinterpret_cast<const device half4*>(next_weight) + size_t(s) * 512u;
    device half4* os4 = reinterpret_cast<device half4*>(out_streams) + (size_t(t) * 4u + s) * 512u;
    device half4* on4 = reinterpret_cast<device half4*>(out_norm) + (size_t(t) * 4u + s) * 512u;

    const half4 bo0 = exact_mul_add_f16(x4[tid], y4[tid], g);
    const half4 bo1 = exact_mul_add_f16(x4[tid + 256u], y4[tid + 256u], g);
    const half4 ns0 = exact_mul_add_f16(st4[tid], bo0, w);
    const half4 ns1 = exact_mul_add_f16(st4[tid + 256u], bo1, w);
    os4[tid] = ns0;
    os4[tid + 256u] = ns1;

    const float4 v0 = float4(ns0);
    const float4 v1 = float4(ns1);
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));

    threadgroup float sg_sum[8];
    if (lane == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_sum[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) sg_sum[0] = rsqrt(v * (1.0f / 2048.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];

    on4[tid] = (half4(v0 * inv) * sc4[tid]) * nw4[tid];
    on4[tid + 256u] = (half4(v1 * inv) * sc4[tid + 256u]) * nw4[tid + 256u];
}

// 10. Fused Sigmoid(g) * x (FP16 elementwise, N % 4 == 0).
// Grid: {(n4 + 255)/256, 1, 1}, TG: {256, 1, 1}
kernel void ort_qwen4_sigmoid_mul(
    device const half* x [[buffer(0)]],
    device const half* g [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& n4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= n4) return;
    const half4 xv = reinterpret_cast<const device half4*>(x)[gid];
    const half4 gv = reinterpret_cast<const device half4*>(g)[gid];
    const half4 sig = half4(1.0f / (1.0f + exp(-float4(gv))));
    reinterpret_cast<device half4*>(out)[gid] = xv * sig;
}

// ============================================================================

struct Qwen4SparseAttnParams {
    int past;
    uint nq;
    uint block_size;
    uint capacity;
    float scale;
    uint partitions;
    uint q_head_stride4;
    uint q_row_stride4;
    uint k_head_stride4;
    uint k_row_stride4;
    uint v_head_stride4;
    uint v_row_stride4;
};

// Stage 1 (and complete kernel when partitions == 1):
// Grid: {2 (kh), nq (row), partitions (part)}, TG: {256, 1, 1} (8 simdgroups = 8 Q heads per KV head).
// All 8 query heads sharing kh cooperatively load 8 tokens of K & V into 8 KB threadgroup memory
// via coalesced 128-bit half4 loads -> 8x less KV DRAM traffic than per-head sparse_qwen4.
// Computes exact post-dot scores in natural-log units (avoiding Q-prescale precision loss and
// log2(e) overflow on large scales) and converts only score differences to base 2 for exp2.
// FAST_SCORE=true tracks score finiteness via branchless score_acc; any non-finite score, sum,
// or V triggers an exact order-invariant 3-pass normalized-weight IEEE-754 replay.
template <bool FAST_SCORE>
kernel void ort_qwen4_sparse_attn_gqa8_partials_impl(
    device const half* query [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device const int* table [[buffer(3)]],
    device const half* new_k [[buffer(4)]],
    device const half* new_v [[buffer(5)]],
    device const int* ids [[buffer(6)]],
    device const int* counts [[buffer(7)]],
    device float* partials [[buffer(8)]],
    device float* partial_sums [[buffer(9)]],
    device float* partial_maxima [[buffer(10)]],
    device half* direct_out [[buffer(11)]],
    constant Qwen4SparseAttnParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    const uint kh = tgid.x;
    const uint row = tgid.y;
    const uint part = tgid.z;
    if (kh >= 2u || row >= p.nq || part >= p.partitions) return;

    const uint h = kh * 8u + sg;
    const int past = p.past;
    const int visible = past + int(row) + 1;
    const uint uentries = uint(clamp(counts[row], 0, int(p.capacity)));

    const device half4* q4 = reinterpret_cast<const device half4*>(query)
        + size_t(h) * p.q_head_stride4 + size_t(row) * p.q_row_stride4;
    const float4 q0 = float4(q4[lane]);
    const float4 q1 = float4(q4[lane + 32u]);

    const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache);
    const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache);
    const device half4* nk4 = reinterpret_cast<const device half4*>(new_k);
    const device half4* nv4 = reinterpret_cast<const device half4*>(new_v);
    const device int* row_ids = ids + size_t(row) * p.capacity;

    threadgroup half4 smem_k[8][64];
    threadgroup half4 smem_v[8][64];
    threadgroup uint smem_valid[8];

    const uint num_octs = (uentries >> 3u) + (((uentries & 7u) != 0u) ? 1u : 0u);
    const uint o_start = (num_octs * part) / p.partitions;
    const uint o_end = (num_octs * (part + 1u)) / p.partitions;

    const uint t_sub = tid >> 6u;  // 0..3
    const uint v_idx = tid & 63u;  // 0..63
    const uint bmask = p.block_size - 1u;
    const bool pow2 = (p.block_size & bmask) == 0u;
    const uint bshift = ctz(p.block_size);

    float maximum = -INFINITY;
    float sum = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float score_acc = 0.0f;
    bool saw_nonfin_score = false;

    for (uint o_idx = o_start; o_idx < o_end; ++o_idx) {
        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint slot_s = t_sub + pass * 4u;
            const uint idx = o_idx * 8u + slot_s;
            const int tok = (idx < uentries) ? row_ids[idx] : -1;
            const bool valid = (tok >= 0 && tok < visible);
            if (valid) {
                if (tok < past) {
                    const uint utok = uint(tok);
                    const uint blk = pow2 ? (utok >> bshift) : (utok / p.block_size);
                    const uint rem = pow2 ? (utok & bmask) : (utok % p.block_size);
                    const uint page = uint(table[blk]);
                    const size_t slot = size_t(page) * p.block_size + rem;
                    const size_t off4 = (slot * 2u + kh) * 64u + v_idx;
                    smem_k[slot_s][v_idx] = kc4[off4];
                    smem_v[slot_s][v_idx] = vc4[off4];
                } else {
                    const size_t t_rel = uint(tok - past);
                    smem_k[slot_s][v_idx] = nk4[size_t(kh) * p.k_head_stride4 + t_rel * p.k_row_stride4 + v_idx];
                    smem_v[slot_s][v_idx] = nv4[size_t(kh) * p.v_head_stride4 + t_rel * p.v_row_stride4 + v_idx];
                }
            }
            if (v_idx == 0u) smem_valid[slot_s] = valid ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Under -fno-fast-math and |scale| <= 1e12, finite FP16 Q/K scores satisfy
        // |score| <= 1.1e24, so score_acc remains finite iff every valid score was
        // finite. Any +/-Inf or NaN score or V makes lane_bad true and triggers the
        // exact order-invariant 3-pass normalized-weight IEEE-754 replay.
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            if (!smem_valid[t]) continue;
            const float score = simd_sum(
                dot(q0, float4(smem_k[t][lane])) + dot(q1, float4(smem_k[t][lane + 32u]))) * p.scale;
            if (FAST_SCORE) {
                score_acc += score;
            } else if (!isfinite(score)) {
                saw_nonfin_score = true;
                continue;
            }
            if (score > maximum) {
                const float factor = (sum > 0.0f) ? exp2((maximum - score) * kLog2E) : 0.0f;
                maximum = score;
                sum = sum * factor + 1.0f;
                o0 = o0 * factor + float4(smem_v[t][lane]);
                o1 = o1 * factor + float4(smem_v[t][lane + 32u]);
            } else {
                const float weight = exp2((score - maximum) * kLog2E);
                sum += weight;
                o0 += weight * float4(smem_v[t][lane]);
                o1 += weight * float4(smem_v[t][lane + 32u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool lane_bad =
        !isfinite(score_acc) || saw_nonfin_score || !isfinite(sum) ||
        !isfinite(o0.x) || !isfinite(o0.y) || !isfinite(o0.z) || !isfinite(o0.w) ||
        !isfinite(o1.x) || !isfinite(o1.y) || !isfinite(o1.z) || !isfinite(o1.w);
    const bool any_bad = simd_any(lane_bad);

    if (p.partitions == 1u) {
        device half4* dst4 = reinterpret_cast<device half4*>(direct_out)
            + (size_t(row) * 16u + h) * 64u;
        if (__builtin_expect(!any_bad, 1)) {
            if (sum == 0.0f) {
                dst4[lane] = half4(0.0h);
                dst4[lane + 32u] = half4(0.0h);
            } else {
                const float inv = 1.0f / sum;
                dst4[lane] = half4(o0 * inv);
                dst4[lane + 32u] = half4(o1 * inv);
            }
            return;
        }

        // Cold exact order-invariant 3-pass normalized-weight IEEE-754 replay.
        bool saw_valid = false;
        bool has_finite = false;
        bool poison = false;
        float max_score = -INFINITY;
        for (uint idx = 0u; idx < uentries; ++idx) {
            const int tok = row_ids[idx];
            if (tok < 0 || tok >= visible) continue;
            saw_valid = true;
            float4 k0, k1;
            if (tok < past) {
                const uint utok = uint(tok);
                const uint blk = pow2 ? (utok >> bshift) : (utok / p.block_size);
                const uint rem = pow2 ? (utok & bmask) : (utok % p.block_size);
                const uint page = uint(table[blk]);
                const size_t base4 = ((size_t(page) * p.block_size + rem) * 2u + kh) * 64u;
                k0 = float4(kc4[base4 + lane]);
                k1 = float4(kc4[base4 + lane + 32u]);
            } else {
                const size_t t_rel = uint(tok - past);
                const size_t kbase = size_t(kh) * p.k_head_stride4 + t_rel * p.k_row_stride4;
                k0 = float4(nk4[kbase + lane]);
                k1 = float4(nk4[kbase + lane + 32u]);
            }
            const float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;
            if (isnan(score) || score == INFINITY) {
                poison = true;
            } else if (score > -INFINITY) {
                has_finite = true;
                max_score = max(max_score, score);
            }
        }
        if (!saw_valid) {
            dst4[lane] = half4(0.0h);
            dst4[lane + 32u] = half4(0.0h);
            return;
        }
        if (poison || !has_finite) {
            dst4[lane] = half4(NAN);
            dst4[lane + 32u] = half4(NAN);
            return;
        }

        float exact_sum = 0.0f;
        for (uint idx = 0u; idx < uentries; ++idx) {
            const int tok = row_ids[idx];
            if (tok < 0 || tok >= visible) continue;
            float4 k0, k1;
            if (tok < past) {
                const uint utok = uint(tok);
                const uint blk = pow2 ? (utok >> bshift) : (utok / p.block_size);
                const uint rem = pow2 ? (utok & bmask) : (utok % p.block_size);
                const uint page = uint(table[blk]);
                const size_t base4 = ((size_t(page) * p.block_size + rem) * 2u + kh) * 64u;
                k0 = float4(kc4[base4 + lane]);
                k1 = float4(kc4[base4 + lane + 32u]);
            } else {
                const size_t t_rel = uint(tok - past);
                const size_t kbase = size_t(kh) * p.k_head_stride4 + t_rel * p.k_row_stride4;
                k0 = float4(nk4[kbase + lane]);
                k1 = float4(nk4[kbase + lane + 32u]);
            }
            const float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;
            exact_sum += (score == -INFINITY) ? 0.0f : exp(score - max_score);
        }

        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        for (uint idx = 0u; idx < uentries; ++idx) {
            const int tok = row_ids[idx];
            if (tok < 0 || tok >= visible) continue;
            float4 k0, k1, v0, v1;
            if (tok < past) {
                const uint utok = uint(tok);
                const uint blk = pow2 ? (utok >> bshift) : (utok / p.block_size);
                const uint rem = pow2 ? (utok & bmask) : (utok % p.block_size);
                const uint page = uint(table[blk]);
                const size_t base4 = ((size_t(page) * p.block_size + rem) * 2u + kh) * 64u;
                k0 = float4(kc4[base4 + lane]);
                k1 = float4(kc4[base4 + lane + 32u]);
                v0 = float4(vc4[base4 + lane]);
                v1 = float4(vc4[base4 + lane + 32u]);
            } else {
                const size_t t_rel = uint(tok - past);
                const size_t kbase = size_t(kh) * p.k_head_stride4 + t_rel * p.k_row_stride4;
                const size_t vbase = size_t(kh) * p.v_head_stride4 + t_rel * p.v_row_stride4;
                k0 = float4(nk4[kbase + lane]);
                k1 = float4(nk4[kbase + lane + 32u]);
                v0 = float4(nv4[vbase + lane]);
                v1 = float4(nv4[vbase + lane + 32u]);
            }
            const float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;
            const float prob = ((score == -INFINITY) ? 0.0f : exp(score - max_score)) / exact_sum;
            acc0 += prob * v0;
            acc1 += prob * v1;
        }
        dst4[lane] = half4(acc0);
        dst4[lane + 32u] = half4(acc1);
        return;
    }

    const size_t p_idx = (size_t(h) * p.nq + row) * p.partitions + part;
    if (__builtin_expect(any_bad, 0)) {
        if (lane == 0u) {
            // NaN sentinel tells reduce to execute exact order-invariant 3-pass IEEE replay.
            partial_sums[p_idx] = NAN;
            partial_maxima[p_idx] = NAN;
        }
        return;
    }
    if (lane == 0u) {
        // Negative sentinel (-1.0f) encodes an empty partition.
        partial_sums[p_idx] = (sum > 0.0f) ? sum : -1.0f;
        partial_maxima[p_idx] = maximum;
    }
    device float4* dst_p4 = reinterpret_cast<device float4*>(partials) + p_idx * 64u;
    dst_p4[lane] = o0;
    dst_p4[lane + 32u] = o1;
}

template [[host_name("ort_qwen4_sparse_attn_gqa8_partials")]]
kernel void ort_qwen4_sparse_attn_gqa8_partials_impl<false>(
    device const half*, device const half*, device const half*, device const int*,
    device const half*, device const half*, device const int*, device const int*,
    device float*, device float*, device float*, device half*,
    constant Qwen4SparseAttnParams&, uint3, uint, uint, uint);

template [[host_name("ort_qwen4_sparse_attn_gqa8_partials_fast")]]
kernel void ort_qwen4_sparse_attn_gqa8_partials_impl<true>(
    device const half*, device const half*, device const half*, device const int*,
    device const half*, device const half*, device const int*, device const int*,
    device float*, device float*, device float*, device half*,
    constant Qwen4SparseAttnParams&, uint3, uint, uint, uint);

// Stage 2: Merge partitions and write directly in [nq, 16 * 256] FP16 layout (zero transpose).
// Grid: {16 (h), nq (row), 1}, TG: {64, 1, 1}
kernel void ort_qwen4_sparse_attn_gqa8_reduce(
    device const float* partials [[buffer(0)]],
    device const float* partial_sums [[buffer(1)]],
    device const float* partial_maxima [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant Qwen4SparseAttnParams& p [[buffer(4)]],
    device const half* query [[buffer(5)]],
    device const half* k_cache [[buffer(6)]],
    device const half* v_cache [[buffer(7)]],
    device const int* table [[buffer(8)]],
    device const half* new_k [[buffer(9)]],
    device const half* new_v [[buffer(10)]],
    device const int* ids [[buffer(11)]],
    device const int* counts [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    const uint h = tgid.x;
    const uint row = tgid.y;
    if (h >= 16u || row >= p.nq || tid >= 64u) return;

    const size_t base = (size_t(h) * p.nq + row) * p.partitions;
    float peak = -INFINITY;
    bool any_selected = false;
    bool any_nonfin = false;
    for (uint i = 0u; i < p.partitions; ++i) {
        const float ps = partial_sums[base + i];
        if (isnan(ps)) {
            any_nonfin = true;
            break;
        }
        if (!(ps < 0.0f)) {
            any_selected = true;
            peak = max(peak, partial_maxima[base + i]);
        }
    }
    device half4* dst4 = reinterpret_cast<device half4*>(out)
        + (size_t(row) * 16u + h) * 64u;
    if (__builtin_expect(!any_nonfin, 1)) {
        if (!any_selected) {
            dst4[tid] = half4(0.0h);
            return;
        }
        float mass = 0.0f;
        float4 acc = float4(0.0f);
        const device float4* p4 = reinterpret_cast<const device float4*>(partials);
        for (uint i = 0u; i < p.partitions; ++i) {
            const float ps = partial_sums[base + i];
            if (ps < 0.0f) continue;
            const float m = partial_maxima[base + i];
            const float f = (m == peak) ? 1.0f : exp2((m - peak) * kLog2E);
            mass += ps * f;
            acc += f * p4[(base + i) * 64u + tid];
        }
        if (__builtin_expect(isfinite(mass) && mass > 0.0f, 1)) {
            dst4[tid] = half4(acc / mass);
            return;
        }
    }

    // Cold exact order-invariant 3-pass normalized-weight IEEE-754 replay across all 0..uentries.
    const uint kh = h >> 3u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const int past = p.past;
    const int visible = past + int(row) + 1;
    const uint uentries = uint(clamp(counts[row], 0, int(p.capacity)));
    const uint bmask = p.block_size - 1u;
    const bool pow2 = (p.block_size & bmask) == 0u;
    const uint bshift = ctz(p.block_size);

    const device half4* q4 = reinterpret_cast<const device half4*>(query)
        + size_t(h) * p.q_head_stride4 + size_t(row) * p.q_row_stride4;
    const float4 qv = float4(q4[tid]);
    const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache);
    const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache);
    const device half4* nk4 = reinterpret_cast<const device half4*>(new_k);
    const device half4* nv4 = reinterpret_cast<const device half4*>(new_v);
    const device int* row_ids = ids + size_t(row) * p.capacity;

    threadgroup float smem_lane[32];
    threadgroup float smem_score;

    bool saw_valid = false;
    bool has_finite = false;
    bool poison = false;
    float max_score = -INFINITY;
    for (uint idx = 0u; idx < uentries; ++idx) {
        const int tok = row_ids[idx];
        if (tok < 0 || tok >= visible) continue;
        saw_valid = true;
        float4 kv;
        if (tok < past) {
            const uint utok = uint(tok);
            const uint blk = pow2 ? (utok >> bshift) : (utok / p.block_size);
            const uint rem = pow2 ? (utok & bmask) : (utok % p.block_size);
            const uint page = uint(table[blk]);
            const size_t base4 = ((size_t(page) * p.block_size + rem) * 2u + kh) * 64u;
            kv = float4(kc4[base4 + tid]);
        } else {
            const size_t t_rel = uint(tok - past);
            kv = float4(nk4[size_t(kh) * p.k_head_stride4 + t_rel * p.k_row_stride4 + tid]);
        }
        const float lane_dot = dot(qv, kv);
        if (sg == 1u) smem_lane[lane] = lane_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float s = simd_sum(lane_dot + smem_lane[lane]) * p.scale;
            if (lane == 0u) smem_score = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = smem_score;
        if (isnan(score) || score == INFINITY) {
            poison = true;
        } else if (score > -INFINITY) {
            has_finite = true;
            max_score = max(max_score, score);
        }
    }
    if (!saw_valid) {
        dst4[tid] = half4(0.0h);
        return;
    }
    if (poison || !has_finite) {
        dst4[tid] = half4(NAN);
        return;
    }

    float exact_sum = 0.0f;
    for (uint idx = 0u; idx < uentries; ++idx) {
        const int tok = row_ids[idx];
        if (tok < 0 || tok >= visible) continue;
        float4 kv;
        if (tok < past) {
            const uint utok = uint(tok);
            const uint blk = pow2 ? (utok >> bshift) : (utok / p.block_size);
            const uint rem = pow2 ? (utok & bmask) : (utok % p.block_size);
            const uint page = uint(table[blk]);
            const size_t base4 = ((size_t(page) * p.block_size + rem) * 2u + kh) * 64u;
            kv = float4(kc4[base4 + tid]);
        } else {
            const size_t t_rel = uint(tok - past);
            kv = float4(nk4[size_t(kh) * p.k_head_stride4 + t_rel * p.k_row_stride4 + tid]);
        }
        const float lane_dot = dot(qv, kv);
        if (sg == 1u) smem_lane[lane] = lane_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float s = simd_sum(lane_dot + smem_lane[lane]) * p.scale;
            if (lane == 0u) smem_score = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = smem_score;
        exact_sum += (score == -INFINITY) ? 0.0f : exp(score - max_score);
    }

    float4 acc = float4(0.0f);
    for (uint idx = 0u; idx < uentries; ++idx) {
        const int tok = row_ids[idx];
        if (tok < 0 || tok >= visible) continue;
        float4 kv, vv;
        if (tok < past) {
            const uint utok = uint(tok);
            const uint blk = pow2 ? (utok >> bshift) : (utok / p.block_size);
            const uint rem = pow2 ? (utok & bmask) : (utok % p.block_size);
            const uint page = uint(table[blk]);
            const size_t base4 = ((size_t(page) * p.block_size + rem) * 2u + kh) * 64u;
            kv = float4(kc4[base4 + tid]);
            vv = float4(vc4[base4 + tid]);
        } else {
            const size_t t_rel = uint(tok - past);
            kv = float4(nk4[size_t(kh) * p.k_head_stride4 + t_rel * p.k_row_stride4 + tid]);
            vv = float4(nv4[size_t(kh) * p.v_head_stride4 + t_rel * p.v_row_stride4 + tid]);
        }
        const float lane_dot = dot(qv, kv);
        if (sg == 1u) smem_lane[lane] = lane_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float s = simd_sum(lane_dot + smem_lane[lane]) * p.scale;
            if (lane == 0u) smem_score = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = smem_score;
        const float prob = ((score == -INFINITY) ? 0.0f : exp(score - max_score)) / exact_sum;
        acc += prob * vv;
    }
    dst4[tid] = half4(acc);
}

// ============================================================================
// Wave 2G-2b: Fused Qwen4 PackedSparseAttentionIndexer (head=128, heads=4,
// compress_ratio=4, rotary=64, FP16).
// Eliminates ~85 MLX ops/layer, FP32 state casts, and O(B log B) argsort;
// selects top-K blocks in O(vis) and sorts the <= 1024 selected blocks in
// threadgroup memory by descending score (ties broken by ascending block index).
// ============================================================================

struct Qwen4QsaIndexerParams {
    uint rows;
    uint row_offset;
    uint chunk_rows;
    uint old_len;
    uint old_blocks;
    uint old_tail;
    uint blocks;
    uint closed;
    uint new_tail;
    uint pending_cap;
    uint positions;
    uint budget_blocks;
    uint width;
    uint capture;
    uint capture_count;
    float epsilon;
    float scale;
};

static inline uint qsa_score_to_u32(float s) {
    if (isnan(s)) return 0u;
    if (s <= 0.0f) return 1u;
    return as_type<uint>(s) + 1u;
}

kernel void ort_qwen4_qsa_prep_keys(
    device const half* key [[buffer(0)]],
    device const half* k_norm [[buffer(1)]],
    device const half* cos_buf [[buffer(2)]],
    device const half* sin_buf [[buffer(3)]],
    device const half* pending [[buffer(4)]],
    device half* stored_keys [[buffer(5)]],
    device half* new_pending [[buffer(6)]],
    device half* updates [[buffer(7)]],
    constant Qwen4QsaIndexerParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const device half4* key4 = reinterpret_cast<const device half4*>(key);
    const device half4* k_norm4 = reinterpret_cast<const device half4*>(k_norm);
    const device half4* cos4 = reinterpret_cast<const device half4*>(cos_buf);
    const device half4* sin4 = reinterpret_cast<const device half4*>(sin_buf);
    const device half4* pending4 = reinterpret_cast<const device half4*>(pending);
    device half4* stored4 = reinterpret_cast<device half4*>(stored_keys);
    device half4* new_pending4 = reinterpret_cast<device half4*>(new_pending);
    device half4* updates4 = reinterpret_cast<device half4*>(updates);

    if (tgid.x < p.closed) {
        const uint b = tgid.x;
        const uint base_raw = b * 4u;
        float4 avg = float4(0.0f);
        for (uint k = 0u; k < 4u; ++k) {
            const uint idx = base_raw + k;
            const half4 h = (idx < p.old_tail)
                ? pending4[size_t(idx) * 32u + lane]
                : key4[size_t(idx - p.old_tail) * 32u + lane];
            avg += float4(h);
        }
        avg *= 0.25f;
        const float ss = simd_sum(dot(avg, avg));
        float4 v = avg * rsqrt(ss * (1.0f / 128.0f) + p.epsilon) * float4(k_norm4[lane]);

        const uint pos = min((p.old_blocks + b) * 4u, p.positions - 1u);
        const float4 partner = simd_shuffle(v, lane ^ 8u);
        if (lane < 16u) {
            const float4 paired = (lane < 8u) ? -partner : partner;
            const float4 c = float4(cos4[size_t(pos) * 16u + lane]);
            const float4 s = float4(sin4[size_t(pos) * 16u + lane]);
            v = v * c + paired * s;
        }
        const half4 out_h = half4(v);
        stored4[size_t(b) * 32u + lane] = out_h;
        if (p.capture > 0u) {
            const int completion = int((b + 1u) * 4u) - int(p.old_tail) - 1;
            if (completion >= 0 && uint(completion) < p.capture_count) {
                updates4[size_t(uint(completion)) * 32u + lane] = out_h;
            }
        }
        return;
    }

    if (tgid.x == p.closed) {
        for (uint t = 0u; t < p.pending_cap; ++t) {
            half4 val;
            if (t < p.new_tail) {
                const uint raw_idx = p.closed * 4u + t;
                val = (raw_idx < p.old_tail)
                    ? pending4[size_t(raw_idx) * 32u + lane]
                    : key4[size_t(raw_idx - p.old_tail) * 32u + lane];
            } else {
                val = pending4[size_t(t) * 32u + lane];
            }
            new_pending4[size_t(t) * 32u + lane] = val;
        }
        for (uint i = 0u; i < p.capture; ++i) {
            if (i < p.capture_count) {
                const uint sum = i + p.old_tail + 1u;
                const bool is_completion = ((sum & 3u) == 0u) && ((sum >> 2u) <= p.closed);
                if (!is_completion) {
                    updates4[size_t(i) * 32u + lane] = key4[size_t(i) * 32u + lane];
                }
            } else {
                updates4[size_t(i) * 32u + lane] = half4(0.0h);
            }
        }
    }
}

kernel void ort_qwen4_qsa_prep_queries(
    device const half* query [[buffer(0)]],
    device const half* q_norm [[buffer(1)]],
    device const half* cos_buf [[buffer(2)]],
    device const half* sin_buf [[buffer(3)]],
    device float* q_rot [[buffer(4)]],
    constant Qwen4QsaIndexerParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tgid.x;
    if (r >= p.rows || sg >= 4u) return;

    const device half4* query4 = reinterpret_cast<const device half4*>(query);
    const device half4* q_norm4 = reinterpret_cast<const device half4*>(q_norm);
    const device half4* cos4 = reinterpret_cast<const device half4*>(cos_buf);
    const device half4* sin4 = reinterpret_cast<const device half4*>(sin_buf);
    device float4* q_rot4 = reinterpret_cast<device float4*>(q_rot);

    const size_t q_idx = (size_t(r) * 4u + sg) * 32u + lane;
    float4 v = float4(query4[q_idx]);
    const float ss = simd_sum(dot(v, v));
    v = v * rsqrt(ss * (1.0f / 128.0f) + p.epsilon) * float4(q_norm4[lane]);

    const uint pos = min(p.old_len + r, p.positions - 1u);
    const float4 partner = simd_shuffle(v, lane ^ 8u);
    if (lane < 16u) {
        const float4 paired = (lane < 8u) ? -partner : partner;
        const float4 c = float4(cos4[size_t(pos) * 16u + lane]);
        const float4 s = float4(sin4[size_t(pos) * 16u + lane]);
        v = v * c + paired * s;
    }
    q_rot4[q_idx] = v;
}

kernel void ort_qwen4_qsa_score(
    device const float* q_rot [[buffer(0)]],
    device const half* state [[buffer(1)]],
    device const half* stored_keys [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant Qwen4QsaIndexerParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r_base = tgid.y * 8u;
    if (r_base >= p.chunk_rows) return;
    const uint r_cnt = min(8u, p.chunk_rows - r_base);

    threadgroup float4 smem_q[8][4][32];
    const device float4* q_rot4 = reinterpret_cast<const device float4*>(q_rot);
    const uint total_q4 = r_cnt * 128u;
    for (uint i = tid; i < total_q4; i += 256u) {
        const uint ri = i >> 7u;
        const uint h = (i >> 5u) & 3u;
        const uint l = i & 31u;
        const uint gr = p.row_offset + r_base + ri;
        smem_q[ri][h][l] = q_rot4[(size_t(gr) * 4u + h) * 32u + l];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = tgid.x * 8u + sg;
    if (b >= p.blocks) return;

    const device half4* state4 = reinterpret_cast<const device half4*>(state);
    const device half4* stored4 = reinterpret_cast<const device half4*>(stored_keys);
    const half4 kh = (b < p.old_blocks)
        ? state4[size_t(b) * 32u + lane]
        : stored4[size_t(b - p.old_blocks) * 32u + lane];
    const float4 kv = float4(kh);

    for (uint ri = 0u; ri < r_cnt; ++ri) {
        const uint gr = p.row_offset + r_base + ri;
        const uint vis = (p.old_len + gr + 1u) >> 2u;
        if (b < vis) {
            float acc = 0.0f;
            const float d0 = simd_sum(dot(smem_q[ri][0][lane], kv));
            const float d1 = simd_sum(dot(smem_q[ri][1][lane], kv));
            const float d2 = simd_sum(dot(smem_q[ri][2][lane], kv));
            const float d3 = simd_sum(dot(smem_q[ri][3][lane], kv));
            acc += isnan(d0) ? d0 : max(0.0f, d0);
            acc += isnan(d1) ? d1 : max(0.0f, d1);
            acc += isnan(d2) ? d2 : max(0.0f, d2);
            acc += isnan(d3) ? d3 : max(0.0f, d3);
            if (lane == 0u) {
                scores[size_t(r_base + ri) * p.blocks + b] = acc * p.scale;
            }
        }
    }
}

static inline void qsa_find_desc_bin(
    threadgroup atomic_uint* hist,
    uint num_bins,
    uint target_rem,
    uint shift_prev,
    uint prev_prefix,
    uint tid,
    uint sg,
    uint lane,
    threadgroup uint* smem_sg_eq,
    threadgroup uint& smem_win_sg,
    threadgroup uint& smem_win_base,
    threadgroup uint& smem_prefix,
    threadgroup uint& smem_rem) {
    const uint bpt = num_bins >> 8u;  // 8 for 2048, 4 for 1024
    const uint bin_hi = num_bins - 1u - tid * bpt;
    uint my_sum = 0u;
    for (uint k = 0u; k < bpt; ++k) {
        my_sum += atomic_load_explicit(&hist[bin_hi - k], memory_order_relaxed);
    }
    const uint sg_sum = simd_sum(my_sum);
    if (lane == 0u) smem_sg_eq[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        uint chosen_sg = 7u;
        for (uint s = 0u; s < 8u; ++s) {
            const uint h = smem_sg_eq[s];
            if (acc + h >= target_rem) {
                chosen_sg = s;
                break;
            }
            acc += h;
        }
        smem_win_sg = chosen_sg;
        smem_win_base = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == smem_win_sg) {
        const uint pref = smem_win_base + simd_prefix_exclusive_sum(my_sum);
        if (pref < target_rem && pref + my_sum >= target_rem) {
            uint acc = pref;
            uint chosen = bin_hi - (bpt - 1u);
            for (uint k = 0u; k < bpt; ++k) {
                const uint b = bin_hi - k;
                const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + h >= target_rem) {
                    chosen = b;
                    break;
                }
                acc += h;
            }
            smem_prefix = (prev_prefix << shift_prev) | chosen;
            smem_rem = target_rem - acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void ort_qwen4_qsa_topk_expand(
    device const float* scores [[buffer(0)]],
    device int* ids [[buffer(1)]],
    device int* counts [[buffer(2)]],
    constant Qwen4QsaIndexerParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r_chunk = tgid.x;
    if (r_chunk >= p.chunk_rows) return;
    const uint gr = p.row_offset + r_chunk;
    const uint end = p.old_len + gr + 1u;
    const uint vis = end >> 2u;
    const uint tail_cnt = end & 3u;
    const uint K = p.budget_blocks;
    const uint selected_blocks = min(vis, K);
    const uint selected_tokens = selected_blocks * 4u;
    const uint total_count = selected_tokens + tail_cnt;

    if (tid == 0u) {
        counts[gr] = int(total_count);
    }

    device int* row_ids = ids + size_t(gr) * p.width;
    if (selected_blocks == 0u) {
        for (uint i = tid; i < p.width; i += 256u) {
            row_ids[i] = (i < tail_cnt) ? int(vis * 4u + i) : -1;
        }
        return;
    }

    const device float* row_scores = scores + size_t(r_chunk) * p.blocks;
    threadgroup atomic_uint hist[2048];
    threadgroup uint smem_sel_u[1024];
    threadgroup uint smem_sel_b[1024];
    threadgroup uint smem_prefix;
    threadgroup uint smem_rem;
    threadgroup uint smem_out_pos;
    threadgroup uint smem_eq_left;
    threadgroup uint smem_win_sg;
    threadgroup uint smem_win_base;
    threadgroup uint smem_sg_eq[8];
    threadgroup uint smem_sg_take[8];

    if (vis <= K) {
        for (uint i = tid; i < vis; i += 256u) {
            smem_sel_u[i] = qsa_score_to_u32(row_scores[i]);
            smem_sel_b[i] = i;
        }
    } else {
        // Pass 1: top 11 bits (31..21)
        for (uint i = tid; i < 2048u; i += 256u) {
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < vis; b += 256u) {
            const uint u = qsa_score_to_u32(row_scores[b]);
            atomic_fetch_add_explicit(&hist[u >> 21u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_desc_bin(hist, 2048u, K, 0u, 0u, tid, sg, lane,
                          smem_sg_eq, smem_win_sg, smem_win_base, smem_prefix, smem_rem);
        const uint hi_bin = smem_prefix;

        // Pass 2: middle 11 bits (20..10)
        for (uint i = tid; i < 2048u; i += 256u) {
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < vis; b += 256u) {
            const uint u = qsa_score_to_u32(row_scores[b]);
            if ((u >> 21u) == hi_bin) {
                atomic_fetch_add_explicit(&hist[(u >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_desc_bin(hist, 2048u, smem_rem, 11u, hi_bin, tid, sg, lane,
                          smem_sg_eq, smem_win_sg, smem_win_base, smem_prefix, smem_rem);
        const uint prefix22 = smem_prefix;

        // Pass 3: bottom 10 bits (9..0)
        for (uint i = tid; i < 1024u; i += 256u) {
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < vis; b += 256u) {
            const uint u = qsa_score_to_u32(row_scores[b]);
            if ((u >> 10u) == prefix22) {
                atomic_fetch_add_explicit(&hist[u & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_desc_bin(hist, 1024u, smem_rem, 10u, prefix22, tid, sg, lane,
                          smem_sg_eq, smem_win_sg, smem_win_base, smem_prefix, smem_rem);
        if (tid == 0u) {
            smem_eq_left = smem_rem;
            smem_out_pos = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint thresh_u = smem_prefix;

        // Pass 4: gather all (u > thresh_u) and first eq_quota (u == thresh_u)
        // (tie-breaking on smallest block index).
        for (uint base = 0u; base < vis; base += 256u) {
            const uint cur_out = smem_out_pos;
            const uint cur_eq_left = smem_eq_left;
            const uint b = base + tid;
            const uint u = (b < vis) ? qsa_score_to_u32(row_scores[b]) : 0u;
            const uint is_gt = (b < vis && u > thresh_u) ? 1u : 0u;
            const uint is_eq = (b < vis && u == thresh_u) ? 1u : 0u;

            const uint eq_lane_rank = simd_prefix_exclusive_sum(is_eq);
            const uint eq_sg_sum = simd_sum(is_eq);
            if (lane == 0u) smem_sg_eq[sg] = eq_sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint eq_sg_off = 0u;
            for (uint s = 0u; s < sg; ++s) eq_sg_off += smem_sg_eq[s];
            const uint eq_rank = eq_sg_off + eq_lane_rank;
            const uint take_eq = (is_eq != 0u && eq_rank < cur_eq_left) ? 1u : 0u;
            const uint take = is_gt | take_eq;

            const uint take_lane_rank = simd_prefix_exclusive_sum(take);
            const uint take_sg_sum = simd_sum(take);
            if (lane == 0u) smem_sg_take[sg] = take_sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint take_sg_off = 0u;
            for (uint s = 0u; s < sg; ++s) take_sg_off += smem_sg_take[s];
            if (take != 0u) {
                const uint slot = cur_out + take_sg_off + take_lane_rank;
                smem_sel_u[slot] = u;
                smem_sel_b[slot] = b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint chunk_eq = 0u;
                uint chunk_take = 0u;
                for (uint s = 0u; s < 8u; ++s) {
                    chunk_eq += smem_sg_eq[s];
                    chunk_take += smem_sg_take[s];
                }
                smem_out_pos = cur_out + chunk_take;
                smem_eq_left = (chunk_eq >= cur_eq_left) ? 0u : (cur_eq_left - chunk_eq);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (smem_out_pos >= K) break;
        }
    }

    // Pass 5: sort selected_blocks (<= 1024) by descending score, ties broken by ascending block index.
    uint sort_n = 1u;
    while (sort_n < selected_blocks) sort_n <<= 1u;
    for (uint i = selected_blocks + tid; i < sort_n; i += 256u) {
        smem_sel_u[i] = 0u;
        smem_sel_b[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= sort_n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const uint low_mask = j - 1u;
            for (uint p_idx = tid; p_idx < (sort_n >> 1u); p_idx += 256u) {
                const uint i = ((p_idx & ~low_mask) << 1u) | (p_idx & low_mask);
                const uint ixj = i | j;
                const bool want_first = ((i & k) == 0u);
                const uint ua = smem_sel_u[i];
                const uint ba = smem_sel_b[i];
                const uint ub = smem_sel_u[ixj];
                const uint bb = smem_sel_b[ixj];
                const bool a_before_b = (ua > ub) || (ua == ub && ba < bb);
                if (want_first ? !a_before_b : a_before_b) {
                    smem_sel_u[i] = ub;
                    smem_sel_b[i] = bb;
                    smem_sel_u[ixj] = ua;
                    smem_sel_b[ixj] = ba;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Pass 6: expand sorted blocks to 4 tokens each + trailing unclosed tail + -1 padding.
    for (uint s = tid; s < selected_blocks; s += 256u) {
        const uint tok0 = smem_sel_b[s] * 4u;
        row_ids[s * 4u + 0u] = int(tok0 + 0u);
        row_ids[s * 4u + 1u] = int(tok0 + 1u);
        row_ids[s * 4u + 2u] = int(tok0 + 2u);
        row_ids[s * 4u + 3u] = int(tok0 + 3u);
    }
    for (uint i = selected_tokens + tid; i < p.width; i += 256u) {
        const uint t = i - selected_tokens;
        row_ids[i] = (t < tail_cnt) ? int(vis * 4u + t) : -1;
    }
}

// Consumer-aware variant for internal PackedSparseAttentionIndexer -> SparsePagedAttention edges:
// emits the exact same top-K block set (with identical tie-breaking by smallest block index) in
// strictly ascending block order. Eliminates 8 KiB smem_sel_u/b (2x threadgroup occupancy) and the
// 1024-element bitonic sort, while turning SparsePagedAttention's KV page gathers into sequential
// DRAM/L2 streams.
kernel void ort_qwen4_qsa_topk_expand_asc(
    device const float* scores [[buffer(0)]],
    device int* ids [[buffer(1)]],
    device int* counts [[buffer(2)]],
    constant Qwen4QsaIndexerParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r_chunk = tgid.x;
    if (r_chunk >= p.chunk_rows) return;
    const uint gr = p.row_offset + r_chunk;
    const uint end = p.old_len + gr + 1u;
    const uint vis = end >> 2u;
    const uint tail_cnt = end & 3u;
    const uint K = p.budget_blocks;
    const uint selected_blocks = min(vis, K);
    const uint selected_tokens = selected_blocks * 4u;
    const uint total_count = selected_tokens + tail_cnt;

    if (tid == 0u) {
        counts[gr] = int(total_count);
    }

    device int* row_ids = ids + size_t(gr) * p.width;
    if (vis <= K) {
        for (uint i = tid; i < p.width; i += 256u) {
            row_ids[i] = (i < total_count) ? int(i) : -1;
        }
        return;
    }

    const device float* row_scores = scores + size_t(r_chunk) * p.blocks;
    threadgroup atomic_uint hist[2048];
    threadgroup uint smem_prefix;
    threadgroup uint smem_rem;
    threadgroup uint smem_out_pos;
    threadgroup uint smem_eq_left;
    threadgroup uint smem_win_sg;
    threadgroup uint smem_win_base;
    threadgroup uint smem_sg_eq[8];
    threadgroup uint smem_sg_take[8];

    // Pass 1: top 11 bits (31..21)
    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < vis; b += 256u) {
        const uint u = qsa_score_to_u32(row_scores[b]);
        atomic_fetch_add_explicit(&hist[u >> 21u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_find_desc_bin(hist, 2048u, K, 0u, 0u, tid, sg, lane,
                      smem_sg_eq, smem_win_sg, smem_win_base, smem_prefix, smem_rem);
    const uint hi_bin = smem_prefix;

    // Pass 2: middle 11 bits (20..10)
    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < vis; b += 256u) {
        const uint u = qsa_score_to_u32(row_scores[b]);
        if ((u >> 21u) == hi_bin) {
            atomic_fetch_add_explicit(&hist[(u >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_find_desc_bin(hist, 2048u, smem_rem, 11u, hi_bin, tid, sg, lane,
                      smem_sg_eq, smem_win_sg, smem_win_base, smem_prefix, smem_rem);
    const uint prefix22 = smem_prefix;

    // Pass 3: bottom 10 bits (9..0)
    for (uint i = tid; i < 1024u; i += 256u) {
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < vis; b += 256u) {
        const uint u = qsa_score_to_u32(row_scores[b]);
        if ((u >> 10u) == prefix22) {
            atomic_fetch_add_explicit(&hist[u & 0x3FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_find_desc_bin(hist, 1024u, smem_rem, 10u, prefix22, tid, sg, lane,
                      smem_sg_eq, smem_win_sg, smem_win_base, smem_prefix, smem_rem);
    if (tid == 0u) {
        smem_eq_left = smem_rem;
        smem_out_pos = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thresh_u = smem_prefix;

    // Pass 4: stream all (u > thresh_u) and first eq_quota (u == thresh_u) directly to row_ids
    // in strictly ascending block order.
    for (uint base = 0u; base < vis; base += 256u) {
        const uint cur_out = smem_out_pos;
        const uint cur_eq_left = smem_eq_left;
        const uint b = base + tid;
        const uint u = (b < vis) ? qsa_score_to_u32(row_scores[b]) : 0u;
        const uint is_gt = (b < vis && u > thresh_u) ? 1u : 0u;
        const uint is_eq = (b < vis && u == thresh_u) ? 1u : 0u;

        const uint eq_lane_rank = simd_prefix_exclusive_sum(is_eq);
        const uint eq_sg_sum = simd_sum(is_eq);
        if (lane == 0u) smem_sg_eq[sg] = eq_sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint eq_sg_off = 0u;
        for (uint s = 0u; s < sg; ++s) eq_sg_off += smem_sg_eq[s];
        const uint eq_rank = eq_sg_off + eq_lane_rank;
        const uint take_eq = (is_eq != 0u && eq_rank < cur_eq_left) ? 1u : 0u;
        const uint take = is_gt | take_eq;

        const uint take_lane_rank = simd_prefix_exclusive_sum(take);
        const uint take_sg_sum = simd_sum(take);
        if (lane == 0u) smem_sg_take[sg] = take_sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint take_sg_off = 0u;
        for (uint s = 0u; s < sg; ++s) take_sg_off += smem_sg_take[s];
        if (take != 0u) {
            const uint slot = cur_out + take_sg_off + take_lane_rank;
            const uint tok0 = b * 4u;
            row_ids[slot * 4u + 0u] = int(tok0 + 0u);
            row_ids[slot * 4u + 1u] = int(tok0 + 1u);
            row_ids[slot * 4u + 2u] = int(tok0 + 2u);
            row_ids[slot * 4u + 3u] = int(tok0 + 3u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint chunk_eq = 0u;
            uint chunk_take = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                chunk_eq += smem_sg_eq[s];
                chunk_take += smem_sg_take[s];
            }
            smem_out_pos = cur_out + chunk_take;
            smem_eq_left = (chunk_eq >= cur_eq_left) ? 0u : (cur_eq_left - chunk_eq);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (smem_out_pos >= K) break;
    }

    for (uint i = selected_tokens + tid; i < p.width; i += 256u) {
        const uint t = i - selected_tokens;
        row_ids[i] = (t < tail_cnt) ? int(vis * 4u + t) : -1;
    }
}

// ============================================================================
// Zero-sync IEEE-safe FlashAttention helpers for sparse_safe_paged_sdpa (FP32):
//   1) ort_sparse_sdpa_sanitize_init + ort_sparse_sdpa_sanitize:
//      Scans Q, K, V, mask in a single bandwidth pass, produces sanitized k_clean / v_clean
//      (non-finite -> 0.0f) so MLX FlashAttention runs at full speed, and records bad_flag[0] = 1
//      if any element of Q, K, V, scale is non-finite or any mask entry is NaN/+Inf.
//   2) ort_sparse_sdpa_nonfin_fixup:
//      When bad_flag[0] == 0 (all finite inputs), streams fast_o -> out in a single coalesced pass.
//      When bad_flag[0] != 0, recomputes exact 2-pass IEEE-754 masked softmax over allowed keys
//      (mask > -INFINITY) directly from raw Q, K, V, mask to preserve masked NaN/+-Inf isolation
//      and selected NaN / +Inf / -Inf / (+Inf + -Inf = NaN) / (0 * +-Inf = NaN) semantics.
// ============================================================================

struct SparseSdpaSanitizeParams {
    uint q_n;
    uint kv_n;
    uint m_n;
    uint init_flag;
};

struct SparseSdpaFixupParams {
    uint num_heads;
    uint kh_heads;
    uint nq;
    uint s_len;
    uint head_dim;
    float scale;
};

kernel void ort_sparse_sdpa_sanitize_init(
    device uint* bad_flag [[buffer(0)]],
    constant SparseSdpaSanitizeParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        bad_flag[0] = p.init_flag;
    }
}

template <typename T>
inline void ort_sparse_sdpa_sanitize_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* mask,
    device T* k_clean,
    device T* v_clean,
    device atomic_uint* bad_flag,
    constant SparseSdpaSanitizeParams& p,
    uint gid,
    uint lane) {
    // Magnitude guards ensure |dot(q, k) * scale + mask| <= 5.2e34 << FLT_MAX
    // (for head_dim <= 512 and |scale| <= 1e4) and |sum(w * v)| <= 4e35 << FLT_MAX,
    // so the fast SDPA path cannot silently overflow finite selected scores to -Inf
    // or overflow unnormalized V sums. Any extreme or non-finite input sets bad_flag
    // so the cold exact 3-pass normalized-weight IEEE replay handles it.
    uint bad = 0u;
    if (gid < p.kv_n) {
        const T kv_raw = k[gid];
        const T vv_raw = v[gid];
        const float kf_val = float(kv_raw);
        const float vf_val = float(vv_raw);
        const bool kf = isfinite(kf_val);
        const bool vf = isfinite(vf_val);
        k_clean[gid] = kf ? kv_raw : T(0.0f);
        v_clean[gid] = vf ? vv_raw : T(0.0f);
        if (!kf || fabs(kf_val) > 1e14f || !vf || fabs(vf_val) > 1e26f) bad = 1u;
    }
    if (gid < p.q_n) {
        const float qf_val = float(q[gid]);
        if (!isfinite(qf_val) || fabs(qf_val) > 1e14f) bad = 1u;
    }
    if (gid < p.m_n) {
        const float mv = float(mask[gid]);
        if (isnan(mv) || mv == INFINITY || (mv > -INFINITY && fabs(mv) > 1e30f)) bad = 1u;
    }
    if (simd_any(bad != 0u) && lane == 0u) {
        atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
    }
}

kernel void ort_sparse_sdpa_sanitize_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device float* k_clean [[buffer(4)]],
    device float* v_clean [[buffer(5)]],
    device atomic_uint* bad_flag [[buffer(6)]],
    constant SparseSdpaSanitizeParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    ort_sparse_sdpa_sanitize_impl<float>(q, k, v, mask, k_clean, v_clean, bad_flag, p, gid, lane);
}

kernel void ort_sparse_sdpa_sanitize_f16(
    device const half* q [[buffer(0)]],
    device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device const half* mask [[buffer(3)]],
    device half* k_clean [[buffer(4)]],
    device half* v_clean [[buffer(5)]],
    device atomic_uint* bad_flag [[buffer(6)]],
    constant SparseSdpaSanitizeParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    ort_sparse_sdpa_sanitize_impl<half>(q, k, v, mask, k_clean, v_clean, bad_flag, p, gid, lane);
}

// Grid: {num_heads, nq, 1}, TG: {32, 1, 1} (head_dim <= 512).
template <typename T>
inline void ort_sparse_sdpa_nonfin_fixup_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* mask,
    device const T* fast_o,
    device const uint* bad_flag,
    device T* out,
    constant SparseSdpaFixupParams& p,
    uint3 tgid,
    uint lane) {
    const uint h = tgid.x;
    const uint row = tgid.y;
    if (h >= p.num_heads || row >= p.nq) return;

    const size_t q_off = (size_t(h) * p.nq + row) * p.head_dim;
    device T* out_row = out + q_off;
    const uint kh = h / (p.num_heads / p.kh_heads);
    const device T* q_row = q + q_off;
    const device T* k_base = k + size_t(kh) * p.s_len * p.head_dim;
    const device T* v_base = v + size_t(kh) * p.s_len * p.head_dim;
    const device T* m_row = mask + size_t(row) * p.s_len;

    bool replay = false;
    if (__builtin_expect(bad_flag[0] != 0u, 0)) {
        replay = !isfinite(p.scale) || fabs(p.scale) > 1e4f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            const float qv = float(q_row[d]);
            replay |= !isfinite(qv) || fabs(qv) > 1e14f;
        }
        replay = simd_any(replay);
        for (uint s = 0u; s < p.s_len && !replay; ++s) {
            const float m = float(m_row[s]);
            if (m == -INFINITY) continue;
            bool bad = !isfinite(m) || fabs(m) > 1e30f;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                const size_t off = size_t(s) * p.head_dim + d;
                const float kv = float(k_base[off]);
                const float vv = float(v_base[off]);
                bad |= !isfinite(kv) || fabs(kv) > 1e14f || !isfinite(vv) || fabs(vv) > 1e26f;
            }
            replay = simd_any(bad);
        }
    }
    if (!replay) {
        const device T* fast_row = fast_o + q_off;
        bool row_nonfin = false;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            const T val = fast_row[d];
            out_row[d] = val;
            if (!isfinite(float(val))) row_nonfin = true;
        }
        if (__builtin_expect(!simd_any(row_nonfin), 1)) {
            return;
        }
    }

    bool saw_valid = false;
    bool has_finite = false;
    bool poison = false;
    float max_score = -INFINITY;

    // Pass 1: find exact max score across allowed keys (mask > -INFINITY).
    for (uint s = 0u; s < p.s_len; ++s) {
        const float m = float(m_row[s]);
        if (!(m > -INFINITY)) continue;
        saw_valid = true;
        const device T* ks = k_base + size_t(s) * p.head_dim;
        float partial = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            partial += float(q_row[d]) * float(ks[d]);
        }
        const float score = simd_sum(partial) * p.scale + m;
        if (isnan(score) || score == INFINITY) {
            poison = true;
        } else if (score > -INFINITY) {
            has_finite = true;
            max_score = max(max_score, score);
        }
    }

    if (!saw_valid) {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            out_row[d] = T(0.0f);
        }
        return;
    }
    if (poison || !has_finite) {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            out_row[d] = T(NAN);
        }
        return;
    }

    // Pass 2: compute exact softmax normalizer sum over allowed keys.
    float sum = 0.0f;
    for (uint s = 0u; s < p.s_len; ++s) {
        const float m = float(m_row[s]);
        if (!(m > -INFINITY)) continue;
        const device T* ks = k_base + size_t(s) * p.head_dim;
        float partial = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            partial += float(q_row[d]) * float(ks[d]);
        }
        const float score = simd_sum(partial) * p.scale + m;
        sum += (score == -INFINITY) ? 0.0f : exp(score - max_score);
    }

    // Pass 3: accumulate normalized probabilities * V (prevents V-sum overflow and
    // preserves 0 * Inf = NaN when w / sum underflows to 0).
    float acc[16];
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) acc[c] = 0.0f;

    for (uint s = 0u; s < p.s_len; ++s) {
        const float m = float(m_row[s]);
        if (!(m > -INFINITY)) continue;
        const device T* ks = k_base + size_t(s) * p.head_dim;
        const device T* vs = v_base + size_t(s) * p.head_dim;
        float partial = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            partial += float(q_row[d]) * float(ks[d]);
        }
        const float score = simd_sum(partial) * p.scale + m;
        const float prob = ((score == -INFINITY) ? 0.0f : exp(score - max_score)) / sum;
        for (uint c = 0u; c < 16u; ++c) {
            const uint d = lane + c * 32u;
            if (d >= p.head_dim) break;
            acc[c] += prob * float(vs[d]);
        }
    }

    for (uint c = 0u; c < 16u; ++c) {
        const uint d = lane + c * 32u;
        if (d >= p.head_dim) break;
        out_row[d] = T(acc[c]);
    }
}

kernel void ort_sparse_sdpa_nonfin_fixup_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device const float* fast_o [[buffer(4)]],
    device const uint* bad_flag [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant SparseSdpaFixupParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    ort_sparse_sdpa_nonfin_fixup_impl<float>(q, k, v, mask, fast_o, bad_flag, out, p, tgid, lane);
}

kernel void ort_sparse_sdpa_nonfin_fixup_f16(
    device const half* q [[buffer(0)]],
    device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device const half* mask [[buffer(3)]],
    device const half* fast_o [[buffer(4)]],
    device const uint* bad_flag [[buffer(5)]],
    device half* out [[buffer(6)]],
    constant SparseSdpaFixupParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    ort_sparse_sdpa_nonfin_fixup_impl<half>(q, k, v, mask, fast_o, bad_flag, out, p, tgid, lane);
}

// ============================================================================
// Wave 2G-3c: Fused Qwen4 mHC Pre-Block (80x/forward)
//   1) ort_qwen4_mhc_down_act_nax: MatMulNBits(8192->260) + Qwen4HcDownAct
//   2) ort_qwen4_mhc_up_premix_nax: MatMulNBits(256->8192) + Qwen4HcPreMixMean
//      (caches [M,256] in TG mem, 1 simdgroup/stream, 0 barriers in K=256 loop,
//       eliminates [M,8192] intermediate buffer!)
// ============================================================================

template <bool M_GT_8, bool PRESCALE = false>
kernel void ort_qwen4_mhc_down_act_nax(
    const device half* hc_norm [[buffer(0)]],
    const device uint* w_down [[buffer(1)]],
    const device half* s_down [[buffer(2)]],
    device float* out_part [[buffer(3)]],
    constant NaxMatMulParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    constexpr uint KS = M_GT_8 ? 8u : 4u;
    constexpr uint BM = M_GT_8 ? 16u : 8u;
    constexpr uint RED_STRIDE = M_GT_8 ? 128u : 64u;
    constexpr uint PART_STRIDE = 264u;
    // Decode (M<=8): 8 split-K slices x 9 N-tiles = 72 TGs x 128 threads, zero smem weight staging,
    // zero K-loop barriers (~3 KB smem -> max occupancy on 20 cores).
    // Prefill (M>8): 4 split-K slices x 9 N-tiles x m_tiles, 256 threads, direct L1/L2 loads.
    constexpr uint GROUPS_PER_SK = M_GT_8 ? 64u : 32u;

    const uint M = p.M;
    const uint K = p.K;
    const uint N = p.N;
    const uint Groups = p.Groups;
    const uint row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    const uint k4 = ((lane >> 2) & 2u) | (lane & 1u);
    const uint xcol = k4 * 4u;
    const uint tile0 = tgid.x;
    const uint sk = tgid.y;
    const uint m_base = M_GT_8 ? (tgid.z * 16u) : 0u;
    const uint m_lo = m_base + row;
    const uint m_hi = m_base + row + 8u;
    const uint g_start = sk * GROUPS_PER_SK;
    const uint g_end = min(g_start + GROUPS_PER_SK, Groups);

    threadgroup float4 red[KS - 1][RED_STRIDE];
    threadgroup float sq_red[KS - 1][BM];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto aa = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto bb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(aa)>,
        metal::remove_addrspace_t<decltype(bb)>,
        float>();
#pragma unroll
    for (uint i = 0; i < 16; ++i) cc0[i] = 0.0f;

    const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w_down);
    const device half* a_lo = hc_norm + size_t(m_lo) * K + xcol;
    const device half* a_hi = hc_norm + size_t(m_hi) * K + xcol;
    float sq_lo = 0.0f;
    float sq_hi = 0.0f;

    for (uint g = g_start + simd; g < g_end; g += KS) {
        const size_t k_off = size_t(g) * 32u;
        const half4 a0 =
            m_lo < M ? *reinterpret_cast<const device half4*>(a_lo + k_off) : half4(0);
        const half4 a1 =
            m_lo < M ? *reinterpret_cast<const device half4*>(a_lo + k_off + 16u) : half4(0);
        const half4 a0_hi = (M_GT_8 && m_hi < M)
            ? *reinterpret_cast<const device half4*>(a_hi + k_off)
            : half4(0);
        const half4 a1_hi = (M_GT_8 && m_hi < M)
            ? *reinterpret_cast<const device half4*>(a_hi + k_off + 16u)
            : half4(0);

        if constexpr (PRESCALE) {
            if (tile0 == 8u) {
                sq_lo += dot(float4(a0), float4(a0)) + dot(float4(a1), float4(a1));
                if (M_GT_8) {
                    sq_hi += dot(float4(a0_hi), float4(a0_hi)) + dot(float4(a1_hi), float4(a1_hi));
                }
            }
        }

        ushort w_hi[4];
        if constexpr (PRESCALE) {
            half sc_cache[4];
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                aa[i] = a0[i];
                aa[i + 4] = a0_hi[i];
            }
#pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const uint row_g = tile0 * 32u + part * 8u + row;
                ushort wl = 0x8888u, wh = 0x8888u;
                half sc = half(0);
                if (row_g < N) {
                    const size_t g_idx = size_t(row_g) * Groups + g;
                    const device ushort* wr = reinterpret_cast<const device ushort*>(w_u4 + g_idx);
                    wl = wr[k4];
                    wh = wr[4u + k4];
                    sc = s_down[g_idx];
                }
                w_hi[part] = wh;
                sc_cache[part] = sc;
                const half4 q = unpack_std_int4_u16(wl, sc);
#pragma unroll
                for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
            }
            op.run(aa, bb, cc0);

#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                aa[i] = a1[i];
                aa[i + 4] = a1_hi[i];
            }
#pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const half4 q = unpack_std_int4_u16(w_hi[part], sc_cache[part]);
#pragma unroll
                for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
            }
            op.run(aa, bb, cc0);
        } else {
            auto tmp0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(aa)>,
                metal::remove_addrspace_t<decltype(bb)>,
                float>();
#pragma unroll
            for (uint i = 0; i < 16; ++i) tmp0[i] = 0.0f;
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                aa[i] = a0[i];
                aa[i + 4] = a0_hi[i];
            }
#pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const uint row_g = tile0 * 32u + part * 8u + row;
                ushort wl = 0x8888u, wh = 0x8888u;
                if (row_g < N) {
                    const size_t g_idx = size_t(row_g) * Groups + g;
                    const device ushort* wr = reinterpret_cast<const device ushort*>(w_u4 + g_idx);
                    wl = wr[k4];
                    wh = wr[4u + k4];
                }
                w_hi[part] = wh;
                const half4 q = unpack_q4_noscale(wl);
#pragma unroll
                for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
            }
            op.run(aa, bb, tmp0);

#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                aa[i] = a1[i];
                aa[i + 4] = a1_hi[i];
            }
#pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const half4 q = unpack_q4_noscale(w_hi[part]);
#pragma unroll
                for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
            }
            op.run(aa, bb, tmp0);

            float4 s_lo, s_hi;
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const uint c_lo = tile0 * 32u + xcol + i;
                const uint c_hi = c_lo + 16u;
                s_lo[i] = c_lo < N ? float(s_down[size_t(c_lo) * Groups + g]) : 0.0f;
                s_hi[i] = c_hi < N ? float(s_down[size_t(c_hi) * Groups + g]) : 0.0f;
            }
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                cc0[i] = fma(tmp0[i], s_lo[i], cc0[i]);
                cc0[i + 8] = fma(tmp0[i + 8], s_hi[i], cc0[i + 8]);
                if (M_GT_8) {
                    cc0[i + 4] = fma(tmp0[i + 4], s_lo[i], cc0[i + 4]);
                    cc0[i + 12] = fma(tmp0[i + 12], s_hi[i], cc0[i + 12]);
                }
            }
        }
    }

    if constexpr (PRESCALE) {
        if (tile0 == 8u) {
            sq_lo += simd_shuffle_xor(sq_lo, 1u);
            sq_lo += simd_shuffle_xor(sq_lo, 8u);
            if (M_GT_8) {
                sq_hi += simd_shuffle_xor(sq_hi, 1u);
                sq_hi += simd_shuffle_xor(sq_hi, 8u);
            }
            if (simd > 0u && k4 == 0u) {
                if (m_lo < M) {
                    sq_red[simd - 1u][row] = sq_lo;
                }
                if (M_GT_8 && m_hi < M) {
                    sq_red[simd - 1u][row + 8u] = sq_hi;
                }
            }
        }
    }

    if (simd > 0 && m_lo < M) {
        red[simd - 1][row * 8u + k4] = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        red[simd - 1][row * 8u + k4 + 4u] = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
        if (M_GT_8 && m_hi < M) {
            red[simd - 1][(row + 8u) * 8u + k4] = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            red[simd - 1][(row + 8u) * 8u + k4 + 4u] =
                float4(cc0[12], cc0[13], cc0[14], cc0[15]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && m_lo < M) {
        float4 v0 = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        float4 v1 = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
#pragma unroll
        for (uint k = 0; k < KS - 1; ++k) {
            v0 += red[k][row * 8u + k4];
            v1 += red[k][row * 8u + k4 + 4u];
        }
        const uint col0 = tile0 * 32u + xcol;
        const size_t base_lo = (size_t(sk) * M + m_lo) * PART_STRIDE + col0;
        if (col0 < 260u) {
            *reinterpret_cast<device float4*>(out_part + base_lo) = v0;
        }
        if (col0 + 16u < 260u) {
            *reinterpret_cast<device float4*>(out_part + base_lo + 16u) = v1;
        }
        if constexpr (PRESCALE) {
            if (tile0 == 8u && k4 == 0u) {
                float s_lo = sq_lo;
#pragma unroll
                for (uint k = 0u; k < KS - 1u; ++k) {
                    s_lo += sq_red[k][row];
                }
                out_part[(size_t(sk) * M + m_lo) * PART_STRIDE + 260u] = s_lo;
            }
        }
        if (M_GT_8 && m_hi < M) {
            float4 v2 = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            float4 v3 = float4(cc0[12], cc0[13], cc0[14], cc0[15]);
#pragma unroll
            for (uint k = 0; k < KS - 1; ++k) {
                v2 += red[k][(row + 8u) * 8u + k4];
                v3 += red[k][(row + 8u) * 8u + k4 + 4u];
            }
            const size_t base_hi = (size_t(sk) * M + m_hi) * PART_STRIDE + col0;
            if (col0 < 260u) {
                *reinterpret_cast<device float4*>(out_part + base_hi) = v2;
            }
            if (col0 + 16u < 260u) {
                *reinterpret_cast<device float4*>(out_part + base_hi + 16u) = v3;
            }
            if constexpr (PRESCALE) {
                if (tile0 == 8u && k4 == 0u) {
                    float s_hi = sq_hi;
#pragma unroll
                    for (uint k = 0u; k < KS - 1u; ++k) {
                        s_hi += sq_red[k][row + 8u];
                    }
                    out_part[(size_t(sk) * M + m_hi) * PART_STRIDE + 260u] = s_hi;
                }
            }
        }
    }
}

template <bool M_GT_8, bool PRESCALE = false, bool DOWN_PRESCALE = false>
kernel void ort_qwen4_mhc_up_premix_nax(
    const device half* hc_norm [[buffer(0)]],
    const device float* down_part [[buffer(1)]],
    const device uint* w_up [[buffer(2)]],
    const device half* s_up [[buffer(3)]],
    device half* mixed [[buffer(4)]],
    device half* out_inj [[buffer(5)]],
    constant NaxMatMulParams& p [[buffer(6)]],
    const device uint* w_down [[buffer(7)]],
    const device half* s_down [[buffer(8)]],
    const device half* c_w_down [[buffer(9)]],
    const device half* c_w_up [[buffer(10)]],
    device atomic_uint* fixup_cnt [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = M_GT_8 ? 16u : 8u;
    constexpr uint RED_STRIDE = M_GT_8 ? 128u : 64u;
    constexpr uint SPLIT_K = M_GT_8 ? 4u : 8u;
    constexpr uint PART_STRIDE = 264u;

    const uint M = p.M;
    const bool has_w_up_norm = DOWN_PRESCALE && ((p.K & 2u) != 0u);
    const uint row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    const uint k4 = ((lane >> 2) & 2u) | (lane & 1u);
    const uint xcol = k4 * 4u;
    const uint tile0 = tgid.x;
    const uint m_base = M_GT_8 ? (tgid.y * 16u) : 0u;
    const uint m_lo = m_base + row;
    const uint m_hi = m_base + row + 8u;
    const uint tid = simd * 32u + lane;

    // 4 KB smem (M<=8) or 8 KB (M>8): union x and red for full occupancy.
    threadgroup union {
        half x[BM][256];
        float4 red[4][RED_STRIDE];
    } smem;
    threadgroup float smem_norm_x[BM];
    threadgroup float smem_hc_norm2[DOWN_PRESCALE ? BM : 1u];
    threadgroup float smem_dx2[DOWN_PRESCALE ? BM : 1u][2];
    threadgroup float smem_norm_dx[DOWN_PRESCALE ? BM : 1u];

    const size_t sk_stride = size_t(M) * PART_STRIDE;

    // 1. Reduce split-K partials from L2 -> error-bounded down fixup -> silu(sum * 0.25) in smem.x
    // Every lane in a simdgroup shares the same row `r = idx >> 6u`, so lane 0 reduces
    // `down_part[..260]` once per row and broadcasts `hc_n2` across the simdgroup.
    for (uint idx = tid; idx < BM * 64u; idx += 256u) {
        const uint r = idx >> 6u;
        const uint c4 = idx & 63u;
        const uint mr = m_base + r;
        float hc_n2 = 0.0f;
        if constexpr (DOWN_PRESCALE) {
            if (mr < M) {
                if (lane == 0u) {
                    const size_t n_off = size_t(mr) * PART_STRIDE + 260u;
                    float n2 = down_part[n_off];
#pragma unroll
                    for (uint sk = 1u; sk < SPLIT_K; ++sk) {
                        n2 += down_part[sk * sk_stride + n_off];
                    }
                    hc_n2 = sqrt(n2);
                }
                hc_n2 = simd_broadcast_first(hc_n2);
                if (c4 == 0u) {
                    smem_hc_norm2[r] = hc_n2;
                }
            }
        }
        half4 out_v = half4(0);
        float dx2_lane = 0.0f;
        if (mr < M) {
            const size_t off = size_t(mr) * PART_STRIDE + c4 * 4u;
            float4 acc = *reinterpret_cast<const device float4*>(down_part + off);
#pragma unroll
            for (uint sk = 1u; sk < SPLIT_K; ++sk) {
                acc += *reinterpret_cast<const device float4*>(down_part + sk * sk_stride + off);
            }
            float4 bd = float4(0.0f);
            if constexpr (DOWN_PRESCALE) {
                acc = fixup_prescale_mhc_down_f4(
                    acc, hc_n2, c_w_down, hc_norm + size_t(mr) * 8192u,
                    w_down, s_down, c4 * 4u, fixup_cnt, bd);
            }
            const half4 d = half4(acc) * half4(0.25h);
            const half4 sig = half4(1.0f / (1.0f + exp(-float4(d))));
            out_v = d * sig;
            if constexpr (DOWN_PRESCALE) {
                const half4 d_lo_h = half4(acc - bd) * half4(0.25h);
                const half4 d_hi_h = half4(acc + bd) * half4(0.25h);
                const float4 dd = fmax(
                    fabs(float4(d_hi_h) - float4(d)),
                    fabs(float4(d) - float4(d_lo_h)));
                const float4 rad = fma(
                    float4(1.102f),
                    dd,
                    fma(float4(0x1.01p-9f), fabs(float4(out_v)), float4(0x1p-22f)));
                const float4 e_x = select(rad, float4(0.0f), (bd == 0.0f) | (d_lo_h == d_hi_h));
                dx2_lane = dot(e_x, e_x);
            }
        }
        reinterpret_cast<threadgroup half4*>(smem.x[r])[c4] = out_v;
        if constexpr (DOWN_PRESCALE) {
            const float sg_dx2 = simd_sum(dx2_lane);
            if (lane == 0u) {
                smem_dx2[r][simd & 1u] = sg_dx2;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile0 == 0u && tid < BM) {
        const uint mr = m_base + tid;
        if (mr < M) {
            const size_t off = size_t(mr) * PART_STRIDE + 256u;
            float4 acc = *reinterpret_cast<const device float4*>(down_part + off);
#pragma unroll
            for (uint sk = 1u; sk < SPLIT_K; ++sk) {
                acc += *reinterpret_cast<const device float4*>(down_part + sk * sk_stride + off);
            }
            if constexpr (DOWN_PRESCALE) {
                const float hc_n2 = smem_hc_norm2[tid];
                const float4 b = hc_n2 *
                    float4(*reinterpret_cast<const device half4*>(c_w_down + 256u));
                const float4 d_lo = float4(half4(acc - b) * half4(0.25h));
                const float4 d_hi = float4(half4(acc + b) * half4(0.25h));
                const float4 inj_lo = 2.0f / (1.0f + exp(-d_lo));
                const float4 inj_hi = 2.0f / (1.0f + exp(-d_hi));
                const float4 inj_mid = 2.0f / (1.0f + exp(-float4(half4(acc) * half4(0.25h))));
                const float4 dinj = fmax(inj_hi - inj_mid, inj_mid - inj_lo);
                const bool4 ok = (fabs(acc) + b < PRESCALE_OVERFLOW_LIMIT)
                    & (dinj <= fma(float4(PRESCALE_REL_TOL), inj_mid, float4(0.05f)));
                if (!all(ok)) {
                    const device half* hc_row = hc_norm + size_t(mr) * 8192u;
                    for (uint i = 0u; i < 4u; ++i) {
                        if (!ok[i]) {
                            const size_t rr = 256u + i;
                            acc[i] = exact_q4_dot_range_f32(
                                hc_row, w_down + rr * 1024u, s_down + rr * 256u, 0u, 256u, fixup_cnt);
                        }
                    }
                }
            }
            const half4 d = half4(acc) * half4(0.25h);
            const half4 sig = half4(1.0f / (1.0f + exp(-float4(d))));
            *reinterpret_cast<device half4*>(out_inj + size_t(mr) * 4u) = sig * half4(2.0h);
        }
    }

    // 1b. Compute ||smem.x[r]||_2 and ||delta_x[r]||_2 per row (read only in Step 3 -> 0 extra barriers).
    if constexpr (PRESCALE) {
        const half4 xl0 = *reinterpret_cast<const threadgroup half4*>(&smem.x[simd][lane * 8u]);
        const half4 xl1 = *reinterpret_cast<const threadgroup half4*>(&smem.x[simd][lane * 8u + 4u]);
        const float n0 = simd_sum(dot(float4(xl0), float4(xl0)) + dot(float4(xl1), float4(xl1)));
        if (lane == 0u) {
            smem_norm_x[simd] = sqrt(n0);
        }
        if (M_GT_8) {
            const half4 xh0 =
                *reinterpret_cast<const threadgroup half4*>(&smem.x[simd + 8u][lane * 8u]);
            const half4 xh1 =
                *reinterpret_cast<const threadgroup half4*>(&smem.x[simd + 8u][lane * 8u + 4u]);
            const float n1 =
                simd_sum(dot(float4(xh0), float4(xh0)) + dot(float4(xh1), float4(xh1)));
            if (lane == 0u) {
                smem_norm_x[simd + 8u] = sqrt(n1);
            }
        }
    }
    if constexpr (DOWN_PRESCALE) {
        if (lane == 0u) {
            smem_norm_dx[simd] = sqrt(smem_dx2[simd][0] + smem_dx2[simd][1]) * 1.0005f;
            if (M_GT_8) {
                smem_norm_dx[simd + 8u] =
                    sqrt(smem_dx2[simd + 8u][0] + smem_dx2[simd + 8u][1]) * 1.0005f;
            }
        }
    }

    // 2. 8 simdgroups = 4 streams x 2 K-halves (4 groups each); direct coalesced w_up loads.
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto aa = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto bb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(aa)>,
        metal::remove_addrspace_t<decltype(bb)>,
        float>();
#pragma unroll
    for (uint i = 0; i < 16; ++i) cc0[i] = 0.0f;

    const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w_up);
    const uint my_s = simd >> 1u;
    const uint my_k = simd & 1u;
    const uint g_base = my_k * 4u;
    const uint stream_row_base = my_s * 2048u + tile0 * 32u + row;

#pragma unroll
    for (uint dg = 0u; dg < 4u; ++dg) {
        const uint g = g_base + dg;
        const uint k_off = g * 32u + xcol;
        const half4 a0 = *reinterpret_cast<const threadgroup half4*>(&smem.x[row][k_off]);
        const half4 a1 = *reinterpret_cast<const threadgroup half4*>(&smem.x[row][k_off + 16u]);
        const half4 a0_hi = M_GT_8
            ? *reinterpret_cast<const threadgroup half4*>(&smem.x[row + 8u][k_off])
            : half4(0);
        const half4 a1_hi = M_GT_8
            ? *reinterpret_cast<const threadgroup half4*>(&smem.x[row + 8u][k_off + 16u])
            : half4(0);

        ushort w_hi[4];
        if constexpr (PRESCALE) {
            half sc_cache[4];
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                aa[i] = a0[i];
                aa[i + 4] = a0_hi[i];
            }
#pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const size_t g_idx = size_t(stream_row_base + part * 8u) * 8u + g;
                const device ushort* wr = reinterpret_cast<const device ushort*>(w_u4 + g_idx);
                const ushort wl = wr[k4];
                w_hi[part] = wr[4u + k4];
                const half sc = s_up[g_idx];
                sc_cache[part] = sc;
                const half4 q = unpack_std_int4_u16(wl, sc);
#pragma unroll
                for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
            }
            op.run(aa, bb, cc0);

#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                aa[i] = a1[i];
                aa[i + 4] = a1_hi[i];
            }
#pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const half4 q = unpack_std_int4_u16(w_hi[part], sc_cache[part]);
#pragma unroll
                for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
            }
            op.run(aa, bb, cc0);
        } else {
            auto tmp0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(aa)>,
                metal::remove_addrspace_t<decltype(bb)>,
                float>();
#pragma unroll
            for (uint i = 0; i < 16; ++i) tmp0[i] = 0.0f;
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                aa[i] = a0[i];
                aa[i + 4] = a0_hi[i];
            }
#pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const size_t g_idx = size_t(stream_row_base + part * 8u) * 8u + g;
                const device ushort* wr = reinterpret_cast<const device ushort*>(w_u4 + g_idx);
                const ushort wl = wr[k4];
                w_hi[part] = wr[4u + k4];
                const half4 q = unpack_q4_noscale(wl);
#pragma unroll
                for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
            }
            op.run(aa, bb, tmp0);

#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                aa[i] = a1[i];
                aa[i + 4] = a1_hi[i];
            }
#pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const half4 q = unpack_q4_noscale(w_hi[part]);
#pragma unroll
                for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
            }
            op.run(aa, bb, tmp0);

            const uint stream_col_base = my_s * 2048u + tile0 * 32u + xcol;
            const float4 s_lo = float4(
                float(s_up[size_t(stream_col_base + 0u) * 8u + g]),
                float(s_up[size_t(stream_col_base + 1u) * 8u + g]),
                float(s_up[size_t(stream_col_base + 2u) * 8u + g]),
                float(s_up[size_t(stream_col_base + 3u) * 8u + g]));
            const float4 s_hi = float4(
                float(s_up[size_t(stream_col_base + 16u) * 8u + g]),
                float(s_up[size_t(stream_col_base + 17u) * 8u + g]),
                float(s_up[size_t(stream_col_base + 18u) * 8u + g]),
                float(s_up[size_t(stream_col_base + 19u) * 8u + g]));
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                cc0[i] = fma(tmp0[i], s_lo[i], cc0[i]);
                cc0[i + 8] = fma(tmp0[i + 8], s_hi[i], cc0[i + 8]);
                if (M_GT_8) {
                    cc0[i + 4] = fma(tmp0[i + 4], s_lo[i], cc0[i + 4]);
                    cc0[i + 12] = fma(tmp0[i + 12], s_hi[i], cc0[i + 12]);
                }
            }
        }
    }

    // 3. Reduce my_k=1 -> my_k=0 for each stream, apply hc_norm * sigmoid(u), then reduce 4 streams
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (my_k == 1u && m_lo < M) {
        smem.red[my_s][row * 8u + k4] = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        smem.red[my_s][row * 8u + k4 + 4u] = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
        if (M_GT_8 && m_hi < M) {
            smem.red[my_s][(row + 8u) * 8u + k4] = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            smem.red[my_s][(row + 8u) * 8u + k4 + 4u] =
                float4(cc0[12], cc0[13], cc0[14], cc0[15]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col0 = tile0 * 32u + xcol;
    float4 c0 = float4(0.0f), c1 = float4(0.0f);
    float4 c2 = float4(0.0f), c3 = float4(0.0f);
    if (my_k == 0u && m_lo < M) {
        float4 u0_f = float4(cc0[0], cc0[1], cc0[2], cc0[3]) + smem.red[my_s][row * 8u + k4];
        float4 u1_f = float4(cc0[8], cc0[9], cc0[10], cc0[11]) + smem.red[my_s][row * 8u + k4 + 4u];
        const device half* hn_lo = hc_norm + size_t(m_lo) * 8192u + my_s * 2048u + col0;
        const half4 h0 = *reinterpret_cast<const device half4*>(hn_lo);
        const half4 h1 = *reinterpret_cast<const device half4*>(hn_lo + 16u);
        if constexpr (DOWN_PRESCALE) {
            const uint stream_col_base = my_s * 2048u + col0;
            const device half* hc_row_lo = hc_norm + size_t(m_lo) * 8192u;
            const float nx = PRESCALE ? smem_norm_x[row] : 0.0f;
            const float ndx = smem_norm_dx[row];
            const float hcn = smem_hc_norm2[row];
            const half4 sig0 = fixup_prescale_mhc_up_sig4<SPLIT_K, PRESCALE>(
                u0_f, h0, nx, ndx, c_w_up, hc_row_lo, down_part, w_down, s_down, c_w_down,
                hcn, true, has_w_up_norm, M, m_lo, w_up, s_up, stream_col_base, fixup_cnt);
            const half4 sig1 = fixup_prescale_mhc_up_sig4<SPLIT_K, PRESCALE>(
                u1_f, h1, nx, ndx, c_w_up, hc_row_lo, down_part, w_down, s_down, c_w_down,
                hcn, true, has_w_up_norm, M, m_lo, w_up, s_up, stream_col_base + 16u, fixup_cnt);
            c0 = float4(h0 * sig0);
            c1 = float4(h1 * sig1);
        } else if constexpr (PRESCALE) {
            const uint stream_col_base = my_s * 2048u + col0;
            const float nx = smem_norm_x[row];
            const half4 sig0 = fixup_prescale_mhc_up_sig4_smem(
                u0_f, h0, nx, c_w_up, smem.x[row], w_up, s_up, stream_col_base, fixup_cnt);
            const half4 sig1 = fixup_prescale_mhc_up_sig4_smem(
                u1_f, h1, nx, c_w_up, smem.x[row], w_up, s_up, stream_col_base + 16u, fixup_cnt);
            c0 = float4(h0 * sig0);
            c1 = float4(h1 * sig1);
        } else {
            c0 = float4(h0 * half4(1.0f / (1.0f + exp(-float4(half4(u0_f))))));
            c1 = float4(h1 * half4(1.0f / (1.0f + exp(-float4(half4(u1_f))))));
        }
        if (M_GT_8 && m_hi < M) {
            float4 u2_f = float4(cc0[4], cc0[5], cc0[6], cc0[7]) + smem.red[my_s][(row + 8u) * 8u + k4];
            float4 u3_f = float4(cc0[12], cc0[13], cc0[14], cc0[15]) + smem.red[my_s][(row + 8u) * 8u + k4 + 4u];
            const device half* hn_hi = hc_norm + size_t(m_hi) * 8192u + my_s * 2048u + col0;
            const half4 h2 = *reinterpret_cast<const device half4*>(hn_hi);
            const half4 h3 = *reinterpret_cast<const device half4*>(hn_hi + 16u);
            if constexpr (DOWN_PRESCALE) {
                const uint stream_col_base = my_s * 2048u + col0;
                const device half* hc_row_hi = hc_norm + size_t(m_hi) * 8192u;
                const float nx = PRESCALE ? smem_norm_x[row + 8u] : 0.0f;
                const float ndx = smem_norm_dx[row + 8u];
                const float hcn = smem_hc_norm2[row + 8u];
                const half4 sig2 = fixup_prescale_mhc_up_sig4<SPLIT_K, PRESCALE>(
                    u2_f, h2, nx, ndx, c_w_up, hc_row_hi, down_part, w_down, s_down, c_w_down,
                    hcn, true, has_w_up_norm, M, m_hi, w_up, s_up, stream_col_base, fixup_cnt);
                const half4 sig3 = fixup_prescale_mhc_up_sig4<SPLIT_K, PRESCALE>(
                    u3_f, h3, nx, ndx, c_w_up, hc_row_hi, down_part, w_down, s_down, c_w_down,
                    hcn, true, has_w_up_norm, M, m_hi, w_up, s_up, stream_col_base + 16u, fixup_cnt);
                c2 = float4(h2 * sig2);
                c3 = float4(h3 * sig3);
            } else if constexpr (PRESCALE) {
                const uint stream_col_base = my_s * 2048u + col0;
                const float nx = smem_norm_x[row + 8u];
                const half4 sig2 = fixup_prescale_mhc_up_sig4_smem(
                    u2_f, h2, nx, c_w_up, smem.x[row + 8u], w_up, s_up, stream_col_base, fixup_cnt);
                const half4 sig3 = fixup_prescale_mhc_up_sig4_smem(
                    u3_f, h3, nx, c_w_up, smem.x[row + 8u], w_up, s_up, stream_col_base + 16u, fixup_cnt);
                c2 = float4(h2 * sig2);
                c3 = float4(h3 * sig3);
            } else {
                c2 = float4(h2 * half4(1.0f / (1.0f + exp(-float4(half4(u2_f))))));
                c3 = float4(h3 * half4(1.0f / (1.0f + exp(-float4(half4(u3_f))))));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (my_k == 0u && my_s > 0u && m_lo < M) {
        smem.red[my_s][row * 8u + k4] = c0;
        smem.red[my_s][row * 8u + k4 + 4u] = c1;
        if (M_GT_8 && m_hi < M) {
            smem.red[my_s][(row + 8u) * 8u + k4] = c2;
            smem.red[my_s][(row + 8u) * 8u + k4 + 4u] = c3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && m_lo < M) {
#pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            c0 += smem.red[s][row * 8u + k4];
            c1 += smem.red[s][row * 8u + k4 + 4u];
        }
        const size_t base0 = size_t(m_lo) * 2048u + col0;
        *reinterpret_cast<device half4*>(mixed + base0) = half4(c0 * 0.25f);
        *reinterpret_cast<device half4*>(mixed + base0 + 16u) = half4(c1 * 0.25f);
        if (M_GT_8 && m_hi < M) {
#pragma unroll
            for (uint s = 1u; s < 4u; ++s) {
                c2 += smem.red[s][(row + 8u) * 8u + k4];
                c3 += smem.red[s][(row + 8u) * 8u + k4 + 4u];
            }
            const size_t base0_hi = size_t(m_hi) * 2048u + col0;
            *reinterpret_cast<device half4*>(mixed + base0_hi) = half4(c2 * 0.25f);
            *reinterpret_cast<device half4*>(mixed + base0_hi + 16u) = half4(c3 * 0.25f);
        }
    }
}

template [[host_name("ort_qwen4_mhc_down_act_nax_m8")]]
kernel void ort_qwen4_mhc_down_act_nax<false, false>(
    const device half*, const device uint*, const device half*, device float*,
    constant NaxMatMulParams&, uint, uint, uint3);
template [[host_name("ort_qwen4_mhc_down_act_nax_m8_prescale")]]
kernel void ort_qwen4_mhc_down_act_nax<false, true>(
    const device half*, const device uint*, const device half*, device float*,
    constant NaxMatMulParams&, uint, uint, uint3);
template [[host_name("ort_qwen4_mhc_down_act_nax_m16")]]
kernel void ort_qwen4_mhc_down_act_nax<true, false>(
    const device half*, const device uint*, const device half*, device float*,
    constant NaxMatMulParams&, uint, uint, uint3);
template [[host_name("ort_qwen4_mhc_down_act_nax_m16_prescale")]]
kernel void ort_qwen4_mhc_down_act_nax<true, true>(
    const device half*, const device uint*, const device half*, device float*,
    constant NaxMatMulParams&, uint, uint, uint3);
template [[host_name("ort_qwen4_mhc_up_premix_nax_m8")]]
kernel void ort_qwen4_mhc_up_premix_nax<false, false, false>(
    const device half*, const device float*, const device uint*, const device half*,
    device half*, device half*, constant NaxMatMulParams&,
    const device uint*, const device half*, const device half*, const device half*,
    device atomic_uint*, uint, uint, uint2);
template [[host_name("ort_qwen4_mhc_up_premix_nax_m8_prescale")]]
kernel void ort_qwen4_mhc_up_premix_nax<false, true, false>(
    const device half*, const device float*, const device uint*, const device half*,
    device half*, device half*, constant NaxMatMulParams&,
    const device uint*, const device half*, const device half*, const device half*,
    device atomic_uint*, uint, uint, uint2);
template [[host_name("ort_qwen4_mhc_up_premix_nax_m8_down_prescale")]]
kernel void ort_qwen4_mhc_up_premix_nax<false, false, true>(
    const device half*, const device float*, const device uint*, const device half*,
    device half*, device half*, constant NaxMatMulParams&,
    const device uint*, const device half*, const device half*, const device half*,
    device atomic_uint*, uint, uint, uint2);
template [[host_name("ort_qwen4_mhc_up_premix_nax_m8_both_prescale")]]
kernel void ort_qwen4_mhc_up_premix_nax<false, true, true>(
    const device half*, const device float*, const device uint*, const device half*,
    device half*, device half*, constant NaxMatMulParams&,
    const device uint*, const device half*, const device half*, const device half*,
    device atomic_uint*, uint, uint, uint2);
template [[host_name("ort_qwen4_mhc_up_premix_nax_m16")]]
kernel void ort_qwen4_mhc_up_premix_nax<true, false, false>(
    const device half*, const device float*, const device uint*, const device half*,
    device half*, device half*, constant NaxMatMulParams&,
    const device uint*, const device half*, const device half*, const device half*,
    device atomic_uint*, uint, uint, uint2);
template [[host_name("ort_qwen4_mhc_up_premix_nax_m16_prescale")]]
kernel void ort_qwen4_mhc_up_premix_nax<true, true, false>(
    const device half*, const device float*, const device uint*, const device half*,
    device half*, device half*, constant NaxMatMulParams&,
    const device uint*, const device half*, const device half*, const device half*,
    device atomic_uint*, uint, uint, uint2);
template [[host_name("ort_qwen4_mhc_up_premix_nax_m16_down_prescale")]]
kernel void ort_qwen4_mhc_up_premix_nax<true, false, true>(
    const device half*, const device float*, const device uint*, const device half*,
    device half*, device half*, constant NaxMatMulParams&,
    const device uint*, const device half*, const device half*, const device half*,
    device atomic_uint*, uint, uint, uint2);
template [[host_name("ort_qwen4_mhc_up_premix_nax_m16_both_prescale")]]
kernel void ort_qwen4_mhc_up_premix_nax<true, true, true>(
    const device half*, const device float*, const device uint*, const device half*,
    device half*, device half*, constant NaxMatMulParams&,
    const device uint*, const device half*, const device half*, const device half*,
    device atomic_uint*, uint, uint, uint2);

// ============================================================================
// Wave 2G-3c Step 2: Fused Qwen4 MoE Block (40x/forward)
//   1) ort_qwen4_moe_pre_nax: 1 dispatch computing all 3 x[T,2048] projections:
//        - tgid.x = 0..15 : sh_gu [1024,2048] + fused SplitSwiGLU -> sh_act [T,512]
//          (reuses 9 KB double-buffered smem & keeps x in registers across gate/up)
//        - tgid.x = 16..23: router [256,2048] -> router_out [T,256]
//        - tgid.x = 24    : sh_gate [1,2048] -> gate_raw [T,1] (eliminates 40x MLX fallback)
//   2) ort_qwen4_qmoe_reduce8_gated_inject[_and_norm]:
//        fuses qmoe_reduce8 + gated_add_hc_inject[_and_norm] in 1 dispatch,
//        eliminating 40x qmoe_out [T,2048] buffers + 40x dispatches + 40x barriers.
// ============================================================================

template <bool M_GT_8, bool PRESCALE = false>
kernel void ort_qwen4_moe_pre_nax(
    const device half* x [[buffer(0)]],
    const device uint* sh_gu_w [[buffer(1)]],
    const device half* sh_gu_s [[buffer(2)]],
    const device uint* router_w [[buffer(3)]],
    const device half* router_s [[buffer(4)]],
    const device uint* sh_gate_w [[buffer(5)]],
    const device half* sh_gate_s [[buffer(6)]],
    device half* sh_act [[buffer(7)]],
    device half* router_out [[buffer(8)]],
    device half* gate_raw [[buffer(9)]],
    constant uint& M [[buffer(10)]],
    const device half* sh_gu_cw [[buffer(11)]],
    const device half* unused_router_cw [[buffer(12)]],
    device atomic_uint* fixup_cnt [[buffer(13)]],
    device float* x_norm_out [[buffer(14)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr uint KS = 8u;
    constexpr uint K_BLK = 8u;
    constexpr uint K = 2048u;
    constexpr uint Groups = 64u;
    constexpr uint BM = M_GT_8 ? 16u : 8u;
    constexpr uint RED_STRIDE = M_GT_8 ? 128u : 64u;

    const uint m_base = M_GT_8 ? (tgid.y * 16u) : 0u;
    const uint tid = simd * 32u + lane;

    threadgroup union {
        struct {
            uint4 w[2][K_BLK][32];
            half s[2][K_BLK][32];
        } stage;
        struct {
            float4 red[KS - 1][RED_STRIDE];
            float x2[KS - 1][M_GT_8 ? 16u : 8u];
        } ep;
        float2 sg_red[8];
    } smem;

    // Branch 3: tgid.x == 24 -> shared_expert_gate (N=1, K=2048) [+ x_norm_out for qmoe_fc1]
    if (tgid.x == 24u) {
        const uint grp = tid >> 2u; // 0..63
        const uint k4 = tid & 3u;   // 0..3
        const device ushort* w_u16 = reinterpret_cast<const device ushort*>(sh_gate_w);
        const float sc_f = float(sh_gate_s[grp]);
        const half4 q0 = unpack_q4_noscale(w_u16[grp * 8u + k4]);
        const half4 q1 = unpack_q4_noscale(w_u16[grp * 8u + 4u + k4]);
        const uint k_off = grp * 32u + k4 * 4u;

        for (uint dm = 0u; dm < BM; ++dm) {
            const uint mr = m_base + dm;
            if (mr >= M) break;
            const device half* xp = x + size_t(mr) * K + k_off;
            const half4 a0 = *reinterpret_cast<const device half4*>(xp);
            const half4 a1 = *reinterpret_cast<const device half4*>(xp + 16u);
            float grp_dot = dot(float4(a0), float4(q0)) + dot(float4(a1), float4(q1));
            grp_dot += simd_shuffle_xor(grp_dot, 1u);
            grp_dot += simd_shuffle_xor(grp_dot, 2u);
            float acc = (k4 == 0u) ? (grp_dot * sc_f) : 0.0f;
            acc = simd_sum(acc);
            float sq = 0.0f;
            if constexpr (PRESCALE) {
                sq = simd_sum(dot(float4(a0), float4(a0)) + dot(float4(a1), float4(a1)));
            }
            if (lane == 0u) smem.sg_red[simd] = float2(acc, sq);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                float2 v = (lane < 8u) ? smem.sg_red[lane] : float2(0.0f);
                float g_sum = simd_sum(v.x);
                if (lane == 0u) gate_raw[mr] = half(g_sum);
                if constexpr (PRESCALE) {
                    float x2_sum = simd_sum(v.y);
                    if (lane == 0u) x_norm_out[mr] = sqrt(x2_sum) * 1.0001f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    const uint k4 = ((lane >> 2) & 2u) | (lane & 1u);
    const uint xcol = k4 * 4u;
    const uint m_lo = m_base + row;
    const uint m_hi = m_base + row + 8u;
    const uint ld_g = tid & (K_BLK - 1u);
    const uint r_local = tid >> 3u; // 0..31 (256 threads / 8 groups = 32 rows, 1 load/thread)

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto aa = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto bb = op.template get_right_input_cooperative_tensor<half, half, float>();

    const device half* a_lo = x + size_t(m_lo) * K + xcol;
    const device half* a_hi = x + size_t(m_hi) * K + xcol;

    // Branch 1: tgid.x = 0..15 -> shared gate_up (64 rows/TG: 32 gate + 32 up) + SwiGLU
    if (tgid.x < 16u) {
        const uint tile0 = tgid.x;
        const uint row_g = tile0 * 32u + r_local;
        const uint row_u = 512u + row_g;
        const device uint4* w_u4 = reinterpret_cast<const device uint4*>(sh_gu_w);

        auto cc_g = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(aa)>,
            metal::remove_addrspace_t<decltype(bb)>,
            float>();
        auto cc_u = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(aa)>,
            metal::remove_addrspace_t<decltype(bb)>,
            float>();
#pragma unroll
        for (uint i = 0; i < 16; ++i) {
            cc_g[i] = 0.0f;
            cc_u[i] = 0.0f;
        }

        // Initial load: gate weights for g = 0
        {
            const size_t gi = size_t(row_g) * Groups + ld_g;
            smem.stage.w[0][ld_g][r_local] = w_u4[gi];
            smem.stage.s[0][ld_g][r_local] = sh_gu_s[gi];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint buf = 0u;
        float x2_lo = 0.0f;
        float x2_hi = 0.0f;
        for (uint g = 0u; g < Groups; g += K_BLK) {
            const uint gg = simd;
            const size_t k_off = size_t(g + gg) * 32u;

            // Load x once into registers, shared across both gate and up!
            const half4 a0 =
                m_lo < M ? *reinterpret_cast<const device half4*>(a_lo + k_off) : half4(0);
            const half4 a1 =
                m_lo < M ? *reinterpret_cast<const device half4*>(a_lo + k_off + 16u) : half4(0);
            const half4 a0_hi = (M_GT_8 && m_hi < M)
                ? *reinterpret_cast<const device half4*>(a_hi + k_off)
                : half4(0);
            const half4 a1_hi = (M_GT_8 && m_hi < M)
                ? *reinterpret_cast<const device half4*>(a_hi + k_off + 16u)
                : half4(0);
            if constexpr (PRESCALE) {
                x2_lo += dot(float4(a0), float4(a0)) + dot(float4(a1), float4(a1));
                if (M_GT_8) {
                    x2_hi += dot(float4(a0_hi), float4(a0_hi)) + dot(float4(a1_hi), float4(a1_hi));
                }
            }

            // Prefetch up weights for SAME g while computing gate NAX
            const size_t ui = size_t(row_u) * Groups + g + ld_g;
            const uint4 w_pref_u = w_u4[ui];
            const half s_pref_u = sh_gu_s[ui];

            {
                const threadgroup ushort* w_u16 =
                    reinterpret_cast<const threadgroup ushort*>(&smem.stage.w[buf][gg][0]);
                if constexpr (PRESCALE) {
                    half sc_cache[4];
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a0[i];
                        aa[i + 4] = a0_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half sc = smem.stage.s[buf][gg][r_idx];
                        sc_cache[part] = sc;
                        const half4 q = unpack_std_int4_u16(w_u16[r_idx * 8u + k4], sc);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
                    }
                    op.run(aa, bb, cc_g);

#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a1[i];
                        aa[i + 4] = a1_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half4 q =
                            unpack_std_int4_u16(w_u16[r_idx * 8u + 4u + k4], sc_cache[part]);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
                    }
                    op.run(aa, bb, cc_g);
                } else {
                    auto tmp0 = op.template get_destination_cooperative_tensor<
                        metal::remove_addrspace_t<decltype(aa)>,
                        metal::remove_addrspace_t<decltype(bb)>,
                        float>();
#pragma unroll
                    for (uint i = 0; i < 16; ++i) tmp0[i] = 0.0f;
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a0[i];
                        aa[i + 4] = a0_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + k4]);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
                    }
                    op.run(aa, bb, tmp0);

#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a1[i];
                        aa[i + 4] = a1_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + 4u + k4]);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
                    }
                    op.run(aa, bb, tmp0);

                    const float4 s_lo = float4(
                        float(smem.stage.s[buf][gg][xcol + 0u]),
                        float(smem.stage.s[buf][gg][xcol + 1u]),
                        float(smem.stage.s[buf][gg][xcol + 2u]),
                        float(smem.stage.s[buf][gg][xcol + 3u]));
                    const float4 s_hi = float4(
                        float(smem.stage.s[buf][gg][xcol + 16u]),
                        float(smem.stage.s[buf][gg][xcol + 17u]),
                        float(smem.stage.s[buf][gg][xcol + 18u]),
                        float(smem.stage.s[buf][gg][xcol + 19u]));
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        cc_g[i] = fma(tmp0[i], s_lo[i], cc_g[i]);
                        cc_g[i + 8] = fma(tmp0[i + 8], s_hi[i], cc_g[i + 8]);
                        if (M_GT_8) {
                            cc_g[i + 4] = fma(tmp0[i + 4], s_lo[i], cc_g[i + 4]);
                            cc_g[i + 12] = fma(tmp0[i + 12], s_hi[i], cc_g[i + 12]);
                        }
                    }
                }
            }

            // Stage up weights into nxt buffer
            const uint nxt = buf ^ 1u;
            smem.stage.w[nxt][ld_g][r_local] = w_pref_u;
            smem.stage.s[nxt][ld_g][r_local] = s_pref_u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;

            // Prefetch gate weights for g + K_BLK while computing up NAX
            const uint next_g = g + K_BLK;
            uint4 w_pref_g = uint4(0);
            half s_pref_g = half(0);
            if (next_g < Groups) {
                const size_t gi = size_t(row_g) * Groups + next_g + ld_g;
                w_pref_g = w_u4[gi];
                s_pref_g = sh_gu_s[gi];
            }

            {
                const threadgroup ushort* w_u16 =
                    reinterpret_cast<const threadgroup ushort*>(&smem.stage.w[buf][gg][0]);
                if constexpr (PRESCALE) {
                    half sc_cache[4];
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a0[i];
                        aa[i + 4] = a0_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half sc = smem.stage.s[buf][gg][r_idx];
                        sc_cache[part] = sc;
                        const half4 q = unpack_std_int4_u16(w_u16[r_idx * 8u + k4], sc);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
                    }
                    op.run(aa, bb, cc_u);

#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a1[i];
                        aa[i + 4] = a1_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half4 q =
                            unpack_std_int4_u16(w_u16[r_idx * 8u + 4u + k4], sc_cache[part]);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
                    }
                    op.run(aa, bb, cc_u);
                } else {
                    auto tmp0 = op.template get_destination_cooperative_tensor<
                        metal::remove_addrspace_t<decltype(aa)>,
                        metal::remove_addrspace_t<decltype(bb)>,
                        float>();
#pragma unroll
                    for (uint i = 0; i < 16; ++i) tmp0[i] = 0.0f;
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a0[i];
                        aa[i + 4] = a0_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + k4]);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
                    }
                    op.run(aa, bb, tmp0);

#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        aa[i] = a1[i];
                        aa[i + 4] = a1_hi[i];
                    }
#pragma unroll
                    for (uint part = 0; part < 4; ++part) {
                        const uint r_idx = part * 8u + row;
                        const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + 4u + k4]);
#pragma unroll
                        for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
                    }
                    op.run(aa, bb, tmp0);

                    const float4 s_lo = float4(
                        float(smem.stage.s[buf][gg][xcol + 0u]),
                        float(smem.stage.s[buf][gg][xcol + 1u]),
                        float(smem.stage.s[buf][gg][xcol + 2u]),
                        float(smem.stage.s[buf][gg][xcol + 3u]));
                    const float4 s_hi = float4(
                        float(smem.stage.s[buf][gg][xcol + 16u]),
                        float(smem.stage.s[buf][gg][xcol + 17u]),
                        float(smem.stage.s[buf][gg][xcol + 18u]),
                        float(smem.stage.s[buf][gg][xcol + 19u]));
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        cc_u[i] = fma(tmp0[i], s_lo[i], cc_u[i]);
                        cc_u[i + 8] = fma(tmp0[i + 8], s_hi[i], cc_u[i + 8]);
                        if (M_GT_8) {
                            cc_u[i + 4] = fma(tmp0[i + 4], s_lo[i], cc_u[i + 4]);
                            cc_u[i + 12] = fma(tmp0[i + 12], s_hi[i], cc_u[i + 12]);
                        }
                    }
                }
            }

            if (next_g < Groups) {
                const uint nxt2 = buf ^ 1u;
                smem.stage.w[nxt2][ld_g][r_local] = w_pref_g;
                smem.stage.s[nxt2][ld_g][r_local] = s_pref_g;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf = nxt2;
            }
        }

        // Reduce gate accumulators across KS=8 simdgroups
        if constexpr (PRESCALE) {
            x2_lo += simd_shuffle_xor(x2_lo, 1u);
            x2_lo += simd_shuffle_xor(x2_lo, 8u);
            if (M_GT_8) {
                x2_hi += simd_shuffle_xor(x2_hi, 1u);
                x2_hi += simd_shuffle_xor(x2_hi, 8u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd > 0u && m_lo < M) {
            smem.ep.red[simd - 1u][row * 8u + k4] = float4(cc_g[0], cc_g[1], cc_g[2], cc_g[3]);
            smem.ep.red[simd - 1u][row * 8u + k4 + 4u] =
                float4(cc_g[8], cc_g[9], cc_g[10], cc_g[11]);
            if constexpr (PRESCALE) {
                if (k4 == 0u) {
                    smem.ep.x2[simd - 1u][row] = x2_lo;
                }
            }
            if (M_GT_8 && m_hi < M) {
                smem.ep.red[simd - 1u][(row + 8u) * 8u + k4] =
                    float4(cc_g[4], cc_g[5], cc_g[6], cc_g[7]);
                smem.ep.red[simd - 1u][(row + 8u) * 8u + k4 + 4u] =
                    float4(cc_g[12], cc_g[13], cc_g[14], cc_g[15]);
                if constexpr (PRESCALE) {
                    if (k4 == 0u) {
                        smem.ep.x2[simd - 1u][row + 8u] = x2_hi;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 g0 = float4(cc_g[0], cc_g[1], cc_g[2], cc_g[3]);
        float4 g1 = float4(cc_g[8], cc_g[9], cc_g[10], cc_g[11]);
        float4 g2 = float4(cc_g[4], cc_g[5], cc_g[6], cc_g[7]);
        float4 g3 = float4(cc_g[12], cc_g[13], cc_g[14], cc_g[15]);
        float norm2_lo = 0.0f;
        float norm2_hi = 0.0f;
        if (simd == 0u && m_lo < M) {
#pragma unroll
            for (uint k = 0u; k < KS - 1u; ++k) {
                g0 += smem.ep.red[k][row * 8u + k4];
                g1 += smem.ep.red[k][row * 8u + k4 + 4u];
            }
            if constexpr (PRESCALE) {
                float x2_sum = x2_lo;
#pragma unroll
                for (uint k = 0u; k < KS - 1u; ++k) {
                    x2_sum += smem.ep.x2[k][row];
                }
                norm2_lo = sqrt(x2_sum) * 1.0001f;
            }
            if (M_GT_8 && m_hi < M) {
#pragma unroll
                for (uint k = 0u; k < KS - 1u; ++k) {
                    g2 += smem.ep.red[k][(row + 8u) * 8u + k4];
                    g3 += smem.ep.red[k][(row + 8u) * 8u + k4 + 4u];
                }
                if constexpr (PRESCALE) {
                    float x2_sum_hi = x2_hi;
#pragma unroll
                    for (uint k = 0u; k < KS - 1u; ++k) {
                        x2_sum_hi += smem.ep.x2[k][row + 8u];
                    }
                    norm2_hi = sqrt(x2_sum_hi) * 1.0001f;
                }
            }
        }

        // Reduce up accumulators across KS=8 simdgroups and write silu(gate) * up
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd > 0u && m_lo < M) {
            smem.ep.red[simd - 1u][row * 8u + k4] = float4(cc_u[0], cc_u[1], cc_u[2], cc_u[3]);
            smem.ep.red[simd - 1u][row * 8u + k4 + 4u] =
                float4(cc_u[8], cc_u[9], cc_u[10], cc_u[11]);
            if (M_GT_8 && m_hi < M) {
                smem.ep.red[simd - 1u][(row + 8u) * 8u + k4] =
                    float4(cc_u[4], cc_u[5], cc_u[6], cc_u[7]);
                smem.ep.red[simd - 1u][(row + 8u) * 8u + k4 + 4u] =
                    float4(cc_u[12], cc_u[13], cc_u[14], cc_u[15]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u && m_lo < M) {
            float4 u0 = float4(cc_u[0], cc_u[1], cc_u[2], cc_u[3]);
            float4 u1 = float4(cc_u[8], cc_u[9], cc_u[10], cc_u[11]);
#pragma unroll
            for (uint k = 0u; k < KS - 1u; ++k) {
                u0 += smem.ep.red[k][row * 8u + k4];
                u1 += smem.ep.red[k][row * 8u + k4 + 4u];
            }
            const uint col0 = tile0 * 32u + xcol;
            const size_t base_lo = size_t(m_lo) * 512u + col0;
            if constexpr (PRESCALE) {
                const device half* a_row_lo = x + size_t(m_lo) * K;
                *reinterpret_cast<device half4*>(sh_act + base_lo) = fixup_prescale_split_swiglu_h4(
                    g0, u0, norm2_lo, sh_gu_cw, a_row_lo, sh_gu_w, sh_gu_s, col0, 512u, Groups,
                    fixup_cnt);
                *reinterpret_cast<device half4*>(sh_act + base_lo + 16u) =
                    fixup_prescale_split_swiglu_h4(
                        g1, u1, norm2_lo, sh_gu_cw, a_row_lo, sh_gu_w, sh_gu_s, col0 + 16u, 512u,
                        Groups, fixup_cnt);
            } else {
                const half4 hg0 = half4(g0);
                const half4 hg1 = half4(g1);
                const half4 sig0 = half4(1.0f / (1.0f + exp(-float4(hg0))));
                const half4 sig1 = half4(1.0f / (1.0f + exp(-float4(hg1))));
                *reinterpret_cast<device half4*>(sh_act + base_lo) = (hg0 * sig0) * half4(u0);
                *reinterpret_cast<device half4*>(sh_act + base_lo + 16u) = (hg1 * sig1) * half4(u1);
            }

            if (M_GT_8 && m_hi < M) {
                float4 u2 = float4(cc_u[4], cc_u[5], cc_u[6], cc_u[7]);
                float4 u3 = float4(cc_u[12], cc_u[13], cc_u[14], cc_u[15]);
#pragma unroll
                for (uint k = 0u; k < KS - 1u; ++k) {
                    u2 += smem.ep.red[k][(row + 8u) * 8u + k4];
                    u3 += smem.ep.red[k][(row + 8u) * 8u + k4 + 4u];
                }
                const size_t base_hi = size_t(m_hi) * 512u + col0;
                if constexpr (PRESCALE) {
                    const device half* a_row_hi = x + size_t(m_hi) * K;
                    *reinterpret_cast<device half4*>(sh_act + base_hi) =
                        fixup_prescale_split_swiglu_h4(
                            g2, u2, norm2_hi, sh_gu_cw, a_row_hi, sh_gu_w, sh_gu_s, col0, 512u,
                            Groups, fixup_cnt);
                    *reinterpret_cast<device half4*>(sh_act + base_hi + 16u) =
                        fixup_prescale_split_swiglu_h4(
                            g3, u3, norm2_hi, sh_gu_cw, a_row_hi, sh_gu_w, sh_gu_s, col0 + 16u,
                            512u, Groups, fixup_cnt);
                } else {
                    const half4 hg2 = half4(g2);
                    const half4 hg3 = half4(g3);
                    const half4 sig2 = half4(1.0f / (1.0f + exp(-float4(hg2))));
                    const half4 sig3 = half4(1.0f / (1.0f + exp(-float4(hg3))));
                    *reinterpret_cast<device half4*>(sh_act + base_hi) = (hg2 * sig2) * half4(u2);
                    *reinterpret_cast<device half4*>(sh_act + base_hi + 16u) =
                        (hg3 * sig3) * half4(u3);
                }
            }
        }
        return;
    }

    // Branch 2: tgid.x = 16..23 -> router (N=256, K=2048)
    const uint tile0 = tgid.x - 16u;
    const uint row_r = tile0 * 32u + r_local;
    const device uint4* w_u4 = reinterpret_cast<const device uint4*>(router_w);

    auto cc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(aa)>,
        metal::remove_addrspace_t<decltype(bb)>,
        float>();
#pragma unroll
    for (uint i = 0; i < 16; ++i) cc0[i] = 0.0f;

    {
        const size_t gi = size_t(row_r) * Groups + ld_g;
        smem.stage.w[0][ld_g][r_local] = w_u4[gi];
        smem.stage.s[0][ld_g][r_local] = router_s[gi];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint g = 0u; g < Groups; g += K_BLK) {
        const uint next_g = g + K_BLK;
        const uint nxt = buf ^ 1u;
        uint4 w_pref = uint4(0);
        half s_pref = half(0);
        if (next_g < Groups) {
            const size_t gi = size_t(row_r) * Groups + next_g + ld_g;
            w_pref = w_u4[gi];
            s_pref = router_s[gi];
        }

        const uint gg = simd;
        const threadgroup ushort* w_u16 =
            reinterpret_cast<const threadgroup ushort*>(&smem.stage.w[buf][gg][0]);
        const size_t k_off = size_t(g + gg) * 32u;
        const half4 a0 =
            m_lo < M ? *reinterpret_cast<const device half4*>(a_lo + k_off) : half4(0);
        const half4 a1 =
            m_lo < M ? *reinterpret_cast<const device half4*>(a_lo + k_off + 16u) : half4(0);
        const half4 a0_hi = (M_GT_8 && m_hi < M)
            ? *reinterpret_cast<const device half4*>(a_hi + k_off)
            : half4(0);
        const half4 a1_hi = (M_GT_8 && m_hi < M)
            ? *reinterpret_cast<const device half4*>(a_hi + k_off + 16u)
            : half4(0);

        {
            auto tmp0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(aa)>,
                metal::remove_addrspace_t<decltype(bb)>,
                float>();
#pragma unroll
            for (uint i = 0; i < 16; ++i) tmp0[i] = 0.0f;
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                aa[i] = a0[i];
                aa[i + 4] = a0_hi[i];
            }
#pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const uint r_idx = part * 8u + row;
                const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + k4]);
#pragma unroll
                for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
            }
            op.run(aa, bb, tmp0);

#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                aa[i] = a1[i];
                aa[i + 4] = a1_hi[i];
            }
#pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const uint r_idx = part * 8u + row;
                const half4 q = unpack_q4_noscale(w_u16[r_idx * 8u + 4u + k4]);
#pragma unroll
                for (uint i = 0; i < 4; ++i) bb[part * 4 + i] = q[i];
            }
            op.run(aa, bb, tmp0);

            const float4 s_lo = float4(
                float(smem.stage.s[buf][gg][xcol + 0u]),
                float(smem.stage.s[buf][gg][xcol + 1u]),
                float(smem.stage.s[buf][gg][xcol + 2u]),
                float(smem.stage.s[buf][gg][xcol + 3u]));
            const float4 s_hi = float4(
                float(smem.stage.s[buf][gg][xcol + 16u]),
                float(smem.stage.s[buf][gg][xcol + 17u]),
                float(smem.stage.s[buf][gg][xcol + 18u]),
                float(smem.stage.s[buf][gg][xcol + 19u]));
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                cc0[i] = fma(tmp0[i], s_lo[i], cc0[i]);
                cc0[i + 8] = fma(tmp0[i + 8], s_hi[i], cc0[i + 8]);
                if (M_GT_8) {
                    cc0[i + 4] = fma(tmp0[i + 4], s_lo[i], cc0[i + 4]);
                    cc0[i + 12] = fma(tmp0[i + 12], s_hi[i], cc0[i + 12]);
                }
            }
        }

        if (next_g < Groups) {
            smem.stage.w[nxt][ld_g][r_local] = w_pref;
            smem.stage.s[nxt][ld_g][r_local] = s_pref;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd > 0u && m_lo < M) {
        smem.ep.red[simd - 1u][row * 8u + k4] = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        smem.ep.red[simd - 1u][row * 8u + k4 + 4u] = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
        if (M_GT_8 && m_hi < M) {
            smem.ep.red[simd - 1u][(row + 8u) * 8u + k4] = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            smem.ep.red[simd - 1u][(row + 8u) * 8u + k4 + 4u] =
                float4(cc0[12], cc0[13], cc0[14], cc0[15]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u && m_lo < M) {
        float4 v0 = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        float4 v1 = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
#pragma unroll
        for (uint k = 0u; k < KS - 1u; ++k) {
            v0 += smem.ep.red[k][row * 8u + k4];
            v1 += smem.ep.red[k][row * 8u + k4 + 4u];
        }
        const uint col0 = tile0 * 32u + xcol;
        const size_t base_lo = size_t(m_lo) * 256u + col0;
        *reinterpret_cast<device half4*>(router_out + base_lo) = half4(v0);
        *reinterpret_cast<device half4*>(router_out + base_lo + 16u) = half4(v1);

        if (M_GT_8 && m_hi < M) {
            float4 v2 = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            float4 v3 = float4(cc0[12], cc0[13], cc0[14], cc0[15]);
#pragma unroll
            for (uint k = 0u; k < KS - 1u; ++k) {
                v2 += smem.ep.red[k][(row + 8u) * 8u + k4];
                v3 += smem.ep.red[k][(row + 8u) * 8u + k4 + 4u];
            }
            const size_t base_hi = size_t(m_hi) * 256u + col0;
            *reinterpret_cast<device half4*>(router_out + base_hi) = half4(v2);
            *reinterpret_cast<device half4*>(router_out + base_hi + 16u) = half4(v3);
        }
    }
}

template [[host_name("ort_qwen4_moe_pre_nax_m8")]]
kernel void ort_qwen4_moe_pre_nax<false, false>(
    const device half*, const device uint*, const device half*,
    const device uint*, const device half*, const device uint*, const device half*,
    device half*, device half*, device half*, constant uint&,
    const device half*, const device half*, device atomic_uint*, device float*,
    uint, uint, uint2);
template [[host_name("ort_qwen4_moe_pre_nax_m8_prescale")]]
kernel void ort_qwen4_moe_pre_nax<false, true>(
    const device half*, const device uint*, const device half*,
    const device uint*, const device half*, const device uint*, const device half*,
    device half*, device half*, device half*, constant uint&,
    const device half*, const device half*, device atomic_uint*, device float*,
    uint, uint, uint2);
template [[host_name("ort_qwen4_moe_pre_nax_m16")]]
kernel void ort_qwen4_moe_pre_nax<true, false>(
    const device half*, const device uint*, const device half*,
    const device uint*, const device half*, const device uint*, const device half*,
    device half*, device half*, device half*, constant uint&,
    const device half*, const device half*, device atomic_uint*, device float*,
    uint, uint, uint2);
template [[host_name("ort_qwen4_moe_pre_nax_m16_prescale")]]
kernel void ort_qwen4_moe_pre_nax<true, true>(
    const device half*, const device uint*, const device half*,
    const device uint*, const device half*, const device uint*, const device half*,
    device half*, device half*, device half*, constant uint&,
    const device half*, const device half*, device atomic_uint*, device float*,
    uint, uint, uint2);

// Fused QMoE reduce8 + GatedAdd + HcInject (layer 39)
// Grid: {4, T, 1}, TG: {256, 1, 1}
kernel void ort_qwen4_qmoe_reduce8_gated_inject(
    device const half* streams [[buffer(0)]],
    device const int* route_expert [[buffer(1)]],
    device const half* c2 [[buffer(2)]],
    device const half* sh_out [[buffer(3)]],
    device const half* gate_raw [[buffer(4)]],
    device const half* inject_w [[buffer(5)]],
    device half* out_streams [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint s = tgid.x;
    const uint t = tgid.y;
    if (t >= T || s >= 4u) return;

    half4 q0, q1;
    if (route_expert[size_t(t) * 8u] < 0) {
        q0 = half4(half(NAN));
        q1 = half4(half(NAN));
    } else {
        const device half4* c2_row =
            reinterpret_cast<const device half4*>(c2 + size_t(t) * (8u * 2048u));
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
#pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            acc0 += float4(c2_row[k * 512u + tid]);
            acc1 += float4(c2_row[k * 512u + tid + 256u]);
        }
        q0 = half4(acc0);
        q1 = half4(acc1);
    }

    const half g = half(1.0f / (1.0f + exp(-float(gate_raw[t]))));
    const half w = inject_w[size_t(t) * 4u + s];
    const device half4* st4 =
        reinterpret_cast<const device half4*>(streams) + (size_t(t) * 4u + s) * 512u;
    const device half4* y4 =
        reinterpret_cast<const device half4*>(sh_out) + size_t(t) * 512u;
    device half4* os4 =
        reinterpret_cast<device half4*>(out_streams) + (size_t(t) * 4u + s) * 512u;

    const half4 bo0 = exact_mul_add_f16(q0, y4[tid], g);
    const half4 bo1 = exact_mul_add_f16(q1, y4[tid + 256u], g);
    os4[tid] = exact_mul_add_f16(st4[tid], bo0, w);
    os4[tid + 256u] = exact_mul_add_f16(st4[tid + 256u], bo1, w);
}

// Fused QMoE reduce8 + GatedAdd + HcInject + next-layer RMSNorm (layers 0..38)
// Grid: {4, T, 1}, TG: {256, 1, 1}
kernel void ort_qwen4_qmoe_reduce8_gated_inject_and_norm(
    device const half* streams [[buffer(0)]],
    device const int* route_expert [[buffer(1)]],
    device const half* c2 [[buffer(2)]],
    device const half* sh_out [[buffer(3)]],
    device const half* gate_raw [[buffer(4)]],
    device const half* inject_w [[buffer(5)]],
    device const half* next_scale [[buffer(6)]],
    device const half* next_weight [[buffer(7)]],
    device half* out_streams [[buffer(8)]],
    device half* out_norm [[buffer(9)]],
    constant Qwen4HcNormParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tgid.x;
    const uint t = tgid.y;
    if (t >= p.T || s >= 4u) return;

    half4 q0, q1;
    if (route_expert[size_t(t) * 8u] < 0) {
        q0 = half4(half(NAN));
        q1 = half4(half(NAN));
    } else {
        const device half4* c2_row =
            reinterpret_cast<const device half4*>(c2 + size_t(t) * (8u * 2048u));
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
#pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            acc0 += float4(c2_row[k * 512u + tid]);
            acc1 += float4(c2_row[k * 512u + tid + 256u]);
        }
        q0 = half4(acc0);
        q1 = half4(acc1);
    }

    const half g = half(1.0f / (1.0f + exp(-float(gate_raw[t]))));
    const half w = inject_w[size_t(t) * 4u + s];
    const device half4* st4 =
        reinterpret_cast<const device half4*>(streams) + (size_t(t) * 4u + s) * 512u;
    const device half4* y4 =
        reinterpret_cast<const device half4*>(sh_out) + size_t(t) * 512u;
    const device half4* sc4 = reinterpret_cast<const device half4*>(next_scale);
    const device half4* nw4 = reinterpret_cast<const device half4*>(next_weight) + size_t(s) * 512u;
    device half4* os4 =
        reinterpret_cast<device half4*>(out_streams) + (size_t(t) * 4u + s) * 512u;
    device half4* on4 =
        reinterpret_cast<device half4*>(out_norm) + (size_t(t) * 4u + s) * 512u;

    const half4 bo0 = exact_mul_add_f16(q0, y4[tid], g);
    const half4 bo1 = exact_mul_add_f16(q1, y4[tid + 256u], g);
    const half4 ns0 = exact_mul_add_f16(st4[tid], bo0, w);
    const half4 ns1 = exact_mul_add_f16(st4[tid + 256u], bo1, w);
    os4[tid] = ns0;
    os4[tid + 256u] = ns1;

    const float4 v0 = float4(ns0);
    const float4 v1 = float4(ns1);
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));

    threadgroup float sg_sum[8];
    if (lane == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_sum[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) sg_sum[0] = rsqrt(v * (1.0f / 2048.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];

    on4[tid] = (half4(v0 * inv) * sc4[tid]) * nw4[tid];
    on4[tid + 256u] = (half4(v1 * inv) * sc4[tid + 256u]) * nw4[tid + 256u];
}




