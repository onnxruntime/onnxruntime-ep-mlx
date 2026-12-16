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

inline half4 unpack_std_int4_u16(ushort nib, half sc) {
    const ushort4 bits(
        (nib & 15u) | 0x6400u,
        ((nib >> 4) & 15u) | 0x6400u,
        ((nib >> 8) & 15u) | 0x6400u,
        ((nib >> 12) & 15u) | 0x6400u);
    return (as_type<half4>(bits) - half4(1032.0h)) * half4(sc);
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
// 1. Standard MatMulNBits Cooperative threadgroup-staged split-K NAX decode (M <= 16)
//     All KS=8 simdgroups cooperatively load 32 rows x K_BLK groups with 100%
//     128B/256B cache-line coalescing into a double-buffered threadgroup stage,
//     overlapping DRAM weight prefetch with NAX tensor-op compute.
//     VEC2=false (K_BLK=8, 9 KB smem) maximizes occupancy on narrow/deep shapes.
//     VEC2=true  (K_BLK=16, 18 KB smem, 32B dual-uint4 loads) saturates bandwidth
//     on wide shapes (N >= 32768, e.g., gate/up and lm_head).
// ============================================================================

template <uint KS, uint K_BLK, bool VEC2, bool M_GT_8>
kernel void ort_mlx_nax_std_int4_coop(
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
        float4 red[KS - 1][RED_STRIDE];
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
        const size_t g_idx = size_t(tile0 * 32u + r_local) * Groups + ld_g;
        smem.stage.w[0][ld_g][r_local] = v0 ? w_u4[g_idx] : uint4(0);
        smem.stage.s[0][ld_g][r_local] = v0 ? s[g_idx] : half(0);
        if (VEC2) {
            smem.stage.w[0][ld_g + 1u][r_local] = v0b ? w_u4[g_idx + 1u] : uint4(0);
            smem.stage.s[0][ld_g + 1u][r_local] = v0b ? s[g_idx + 1u] : half(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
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
                const size_t g_idx = size_t(tile0 * 32u + r_local) * Groups + next_g + ld_g;
                w_pref0[it] = vn0 ? w_u4[g_idx] : uint4(0);
                s_pref0[it] = vn0 ? s[g_idx] : half(0);
                if (VEC2) {
                    w_pref1[it] = vn1 ? w_u4[g_idx + 1u] : uint4(0);
                    s_pref1[it] = vn1 ? s[g_idx + 1u] : half(0);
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
                    const half4 q = unpack_std_int4_u16(w_u16[r_idx * 8u + 4u + k4], sc_cache[part]);
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        bb[part * 4 + i] = q[i];
                    }
                }
                op.run(aa, bb, cc0);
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

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd > 0 && m_lo < M) {
        smem.red[simd - 1][row * 8u + k4] = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        smem.red[simd - 1][row * 8u + k4 + 4u] = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
        if (M_GT_8 && m_hi < M) {
            smem.red[simd - 1][(row + 8u) * 8u + k4] = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            smem.red[simd - 1][(row + 8u) * 8u + k4 + 4u] =
                float4(cc0[12], cc0[13], cc0[14], cc0[15]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && m_lo < M) {
        float4 v0 = float4(cc0[0], cc0[1], cc0[2], cc0[3]);
        float4 v1 = float4(cc0[8], cc0[9], cc0[10], cc0[11]);
#pragma unroll
        for (uint k = 0; k < KS - 1; ++k) {
            v0 += smem.red[k][row * 8u + k4];
            v1 += smem.red[k][row * 8u + k4 + 4u];
        }
        const size_t base0 = size_t(m_lo) * N + tile0 * 32u + xcol;
        *reinterpret_cast<device half4*>(y + base0) = half4(v0);
        *reinterpret_cast<device half4*>(y + base0 + 16u) = half4(v1);
        if (M_GT_8 && m_hi < M) {
            float4 v2 = float4(cc0[4], cc0[5], cc0[6], cc0[7]);
            float4 v3 = float4(cc0[12], cc0[13], cc0[14], cc0[15]);
#pragma unroll
            for (uint k = 0; k < KS - 1; ++k) {
                v2 += smem.red[k][(row + 8u) * 8u + k4];
                v3 += smem.red[k][(row + 8u) * 8u + k4 + 4u];
            }
            const size_t base0_hi = size_t(m_hi) * N + tile0 * 32u + xcol;
            *reinterpret_cast<device half4*>(y + base0_hi) = half4(v2);
            *reinterpret_cast<device half4*>(y + base0_hi + 16u) = half4(v3);
        }
    }
}

#define INSTANTIATE_COOP_STD_INT4(KS, K_BLK, VEC2, M_GT_8, SUFFIX)                            \
    template [[host_name("ort_mlx_nax_std_int4_coop_" #SUFFIX)]]                              \
    kernel void ort_mlx_nax_std_int4_coop<KS, K_BLK, VEC2, M_GT_8>(                           \
        const device half*, const device uint*, const device half*, device half*,             \
        constant NaxMatMulParams&, uint, uint, uint2)

INSTANTIATE_COOP_STD_INT4(8, 8, false, false, ks8_k8p_m8);
INSTANTIATE_COOP_STD_INT4(8, 8, false, true, ks8_k8p_m16);
INSTANTIATE_COOP_STD_INT4(8, 16, true, false, ks8_k16_v2_m8);
INSTANTIATE_COOP_STD_INT4(8, 16, true, true, ks8_k16_v2_m16);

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
