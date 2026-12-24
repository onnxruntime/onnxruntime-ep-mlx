#include <metal_stdlib>
using namespace metal;

struct GdnDirectParams {
  int B;
  int N;
  int H;
  int HQ;
  int K;
  int V;
  int WIDTH;
  int CAP;
  int ACTIVE;
  int DECAY;
  int BETA;
  int RETRIEVE;
  int SOFTPLUS;
  int SIGMOID;
  int NORM;
  int WRITE_SENTINEL;
  int DECAY_F16;
  int BETA_F16;
  float scale;
};

template <int K_DIM, bool PAIRED, bool HAS_CAP>
inline void gdn_direct_f16_impl(
    const device half* qkv,
    const device int* offsets,
    const device float* initial,
    const device half* decay,
    const device half* beta,
    const device float* a_log,
    const device float* dt_bias,
    const device int* counts,
    const device int* active,
    device half* output,
    device uchar* sentinel,
    device float* final_state,
    device float* updates,
    constant GdnDirectParams& p,
    uint gid) {
  if (p.WRITE_SENTINEL && gid == 0) {
    sentinel[0] = 1;
  }
  constexpr int COLUMNS = PAIRED ? 2 : 1;
  constexpr uint J_ITERS = (K_DIM + 31) / 32;
  size_t column = size_t(gid) / 32;
  uint lane = gid % 32;
  column *= COLUMNS;
  if (column >= size_t(p.B) * p.H * p.V) {
    return;
  }
  uint vi = column % uint(p.V);
  uint h = (column / uint(p.V)) % uint(p.H);
  uint b = column / (uint(p.V) * uint(p.H));
  uint kh = h / uint(p.H / p.HQ);
  int start = offsets[b];
  int end = offsets[b + 1];
  if (offsets[0] != 0 || offsets[p.B] != p.N || start < 0 || end < start || end > p.N) {
    return;
  }

  float state[J_ITERS];
  float state2[J_ITERS];
  for (uint j = 0; j < J_ITERS; ++j) {
    uint ki = lane + 32 * j;
    state[j] = ki < uint(K_DIM) ? initial[column * K_DIM + ki] : 0.0f;
    if (PAIRED) {
      state2[j] = ki < uint(K_DIM) ? initial[(column + 1) * K_DIM + ki] : 0.0f;
    }
  }

  int captured = 0;
  size_t base = 0;
  if (HAS_CAP) {
    captured = (p.ACTIVE && active[0] == 0)
                   ? 0
                   : max(0, min(min(counts[b], p.CAP), end - start));
    base = size_t(b) * p.CAP * (p.H + p.HQ * K_DIM + p.H * p.V);
    for (int i = 0; i < p.CAP; ++i) {
      if (vi == 0 && lane == 0) {
        updates[base + i * p.H + h] = 0.0f;
      }
      if (vi == 0 && h == kh * uint(p.H / p.HQ)) {
        for (uint j = 0; j < J_ITERS; ++j) {
          uint ki = lane + 32 * j;
          if (ki < uint(K_DIM)) {
            updates[base + p.CAP * p.H + (i * p.HQ + kh) * K_DIM + ki] = 0.0f;
          }
        }
      }
      if (lane == 0) {
        size_t index = base + p.CAP * (p.H + p.HQ * K_DIM) + (i * p.H + h) * p.V + vi;
        updates[index] = 0.0f;
        if (PAIRED) {
          updates[index + 1] = 0.0f;
        }
      }
    }
  }

  for (int t = start; t < end; ++t) {
    float q[J_ITERS];
    float k[J_ITERS];
    float nq = 0.0f;
    float nk = 0.0f;
    for (uint j = 0; j < J_ITERS; ++j) {
      uint ki = lane + 32 * j;
      q[j] = ki < uint(K_DIM) ? float(qkv[size_t(t) * p.WIDTH + kh * K_DIM + ki]) : 0.0f;
      k[j] = ki < uint(K_DIM)
                 ? float(qkv[size_t(t) * p.WIDTH + p.HQ * K_DIM + kh * K_DIM + ki])
                 : 0.0f;
      nq += q[j] * q[j];
      nk += k[j] * k[j];
    }
    float rq = p.NORM ? fast::rsqrt(simd_sum(nq) + 1e-12f) : 1.0f;
    float rk = p.NORM ? fast::rsqrt(simd_sum(nk) + 1e-12f) : 1.0f;
    float g = 1.0f;
    if (p.DECAY) {
      float x = p.DECAY_F16
                    ? float(decay[t * p.H + h])
                    : reinterpret_cast<const device float*>(decay)[t * p.H + h];
      if (p.SOFTPLUS) {
        x += dt_bias[h];
        x = -precise::exp(a_log[h]) *
            (max(x, 0.0f) + precise::log(1.0f + precise::exp(-abs(x))));
      }
      g = precise::exp(x);
    }

    float retrieval = 0.0f;
    float retrieval2 = 0.0f;
    for (uint j = 0; j < J_ITERS; ++j) {
      k[j] *= rk;
      state[j] *= g;
      retrieval += k[j] * state[j];
      if (PAIRED) {
        state2[j] *= g;
        retrieval2 += k[j] * state2[j];
      }
    }
    float delta = float(qkv[size_t(t) * p.WIDTH + 2 * p.HQ * K_DIM + h * p.V + vi]);
    float delta2 = PAIRED ? float(qkv[size_t(t) * p.WIDTH + 2 * p.HQ * K_DIM + h * p.V + vi + 1])
                          : 0.0f;
    if (p.RETRIEVE) {
      delta -= simd_sum(retrieval);
      if (PAIRED) {
        delta2 -= simd_sum(retrieval2);
      }
    }
    if (p.BETA) {
      float rate = p.BETA_F16
                       ? float(beta[t * p.H + h])
                       : reinterpret_cast<const device float*>(beta)[t * p.H + h];
      if (p.SIGMOID) {
        rate = 1.0f / (1.0f + precise::exp(-rate));
      }
      delta *= rate;
      if (PAIRED) {
        delta2 *= rate;
      }
    }

    if (HAS_CAP) {
      int slot = t - start;
      if (slot < captured) {
        if (vi == 0 && lane == 0) {
          updates[base + slot * p.H + h] = g;
        }
        if (vi == 0 && h == kh * uint(p.H / p.HQ)) {
          for (uint j = 0; j < J_ITERS; ++j) {
            uint ki = lane + 32 * j;
            if (ki < uint(K_DIM)) {
              updates[base + p.CAP * p.H + (slot * p.HQ + kh) * K_DIM + ki] = k[j];
            }
          }
        }
        if (lane == 0) {
          size_t index = base + p.CAP * (p.H + p.HQ * K_DIM) + (slot * p.H + h) * p.V + vi;
          updates[index] = delta;
          if (PAIRED) {
            updates[index + 1] = delta2;
          }
        }
      }
    }

    float readout = 0.0f;
    float readout2 = 0.0f;
    for (uint j = 0; j < J_ITERS; ++j) {
      uint ki = lane + 32 * j;
      if (ki < uint(K_DIM)) {
        state[j] = fma(k[j], delta, state[j]);
        readout += q[j] * rq * state[j];
        if (PAIRED) {
          state2[j] = fma(k[j], delta2, state2[j]);
          readout2 += q[j] * rq * state2[j];
        }
      }
    }
    float result = simd_sum(readout);
    if (lane == 0) {
      output[(size_t(t) * p.H + h) * p.V + vi] = half(result * p.scale);
    }
    if (PAIRED) {
      float result2 = simd_sum(readout2);
      if (lane == 0) {
        output[(size_t(t) * p.H + h) * p.V + vi + 1] = half(result2 * p.scale);
      }
    }
  }

  for (uint j = 0; j < J_ITERS; ++j) {
    uint ki = lane + 32 * j;
    if (ki < uint(K_DIM)) {
      final_state[column * K_DIM + ki] = state[j];
      if (PAIRED) {
        final_state[(column + 1) * K_DIM + ki] = state2[j];
      }
    }
  }
}

kernel void ort_mlx_gdn_direct_f16_k128_cap(
    const device half* qkv [[buffer(0)]],
    const device int* offsets [[buffer(1)]],
    const device float* initial [[buffer(2)]],
    const device half* decay [[buffer(3)]],
    const device half* beta [[buffer(4)]],
    const device float* a_log [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    const device int* counts [[buffer(7)]],
    const device int* active [[buffer(8)]],
    device half* output [[buffer(9)]],
    device uchar* sentinel [[buffer(10)]],
    device float* final_state [[buffer(11)]],
    device float* updates [[buffer(12)]],
    constant GdnDirectParams& p [[buffer(13)]],
    uint gid [[thread_position_in_grid]]) {
  gdn_direct_f16_impl<128, false, true>(
      qkv, offsets, initial, decay, beta, a_log, dt_bias, counts, active,
      output, sentinel, final_state, updates, p, gid);
}

kernel void ort_mlx_gdn_direct_f16_k128_cap_paired(
    const device half* qkv [[buffer(0)]],
    const device int* offsets [[buffer(1)]],
    const device float* initial [[buffer(2)]],
    const device half* decay [[buffer(3)]],
    const device half* beta [[buffer(4)]],
    const device float* a_log [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    const device int* counts [[buffer(7)]],
    const device int* active [[buffer(8)]],
    device half* output [[buffer(9)]],
    device uchar* sentinel [[buffer(10)]],
    device float* final_state [[buffer(11)]],
    device float* updates [[buffer(12)]],
    constant GdnDirectParams& p [[buffer(13)]],
    uint gid [[thread_position_in_grid]]) {
  gdn_direct_f16_impl<128, true, true>(
      qkv, offsets, initial, decay, beta, a_log, dt_bias, counts, active,
      output, sentinel, final_state, updates, p, gid);
}

kernel void ort_mlx_gdn_direct_f16_k128_nocap(
    const device half* qkv [[buffer(0)]],
    const device int* offsets [[buffer(1)]],
    const device float* initial [[buffer(2)]],
    const device half* decay [[buffer(3)]],
    const device half* beta [[buffer(4)]],
    const device float* a_log [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    const device int* counts [[buffer(7)]],
    const device int* active [[buffer(8)]],
    device half* output [[buffer(9)]],
    device uchar* sentinel [[buffer(10)]],
    device float* final_state [[buffer(11)]],
    device float* updates [[buffer(12)]],
    constant GdnDirectParams& p [[buffer(13)]],
    uint gid [[thread_position_in_grid]]) {
  gdn_direct_f16_impl<128, false, false>(
      qkv, offsets, initial, decay, beta, a_log, dt_bias, counts, active,
      output, sentinel, final_state, updates, p, gid);
}

kernel void ort_mlx_gdn_direct_f16_k128_nocap_paired(
    const device half* qkv [[buffer(0)]],
    const device int* offsets [[buffer(1)]],
    const device float* initial [[buffer(2)]],
    const device half* decay [[buffer(3)]],
    const device half* beta [[buffer(4)]],
    const device float* a_log [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    const device int* counts [[buffer(7)]],
    const device int* active [[buffer(8)]],
    device half* output [[buffer(9)]],
    device uchar* sentinel [[buffer(10)]],
    device float* final_state [[buffer(11)]],
    device float* updates [[buffer(12)]],
    constant GdnDirectParams& p [[buffer(13)]],
    uint gid [[thread_position_in_grid]]) {
  gdn_direct_f16_impl<128, true, false>(
      qkv, offsets, initial, decay, beta, a_log, dt_bias, counts, active,
      output, sentinel, final_state, updates, p, gid);
}

// Threadgroup-shared K=128 decode kernel (N <= 8, CAP <= 8, V % 16 == 0).
// Eight simdgroups cooperatively compute normalized q/k and scalar decay/beta
// once per head into 8 KB of threadgroup memory, then each simdgroup processes
// two V-columns using the exact stride-32 lane reduction order of DELTA/DELTA_PREPARE.
template <bool HAS_CAP>
inline void gdn_direct_f16_k128_tg_impl(
    const device half* qkv,
    const device int* offsets,
    const device float* initial,
    const device half* decay,
    const device half* beta,
    const device float* a_log,
    const device float* dt_bias,
    const device int* counts,
    const device int* active,
    device half* output,
    device uchar* sentinel,
    device float* final_state,
    device float* updates,
    constant GdnDirectParams& p,
    threadgroup float4 (*sm_q)[32],
    threadgroup float4 (*sm_k)[32],
    threadgroup float* sm_g,
    threadgroup float* sm_r,
    uint tgid,
    uint simd,
    uint lane) {
  if (p.WRITE_SENTINEL && tgid == 0 && simd == 0 && lane == 0) {
    sentinel[0] = 1;
  }
  constexpr int COLS = 2;
  constexpr int V_TILE = 8 * COLS;
  const uint v_tiles = uint(p.V) / V_TILE;
  const uint v_tile = tgid % v_tiles;
  const uint bh = tgid / v_tiles;
  const uint h = bh % uint(p.H);
  const uint b = bh / uint(p.H);
  if (b >= uint(p.B)) {
    return;
  }
  const uint kh = h / uint(p.H / p.HQ);
  const int start = offsets[b];
  const int end = offsets[b + 1];
  if (offsets[0] != 0 || offsets[p.B] != p.N || start < 0 || end < start || end > p.N) {
    return;
  }
  const int steps = end - start;

  if (int(simd) < steps) {
    const int t = start + int(simd);
    const device half* q_base = qkv + size_t(t) * p.WIDTH + kh * 128;
    const device half* k_base = qkv + size_t(t) * p.WIDTH + p.HQ * 128 + kh * 128;
    float q[4];
    float k[4];
    float nq = 0.0f;
    float nk = 0.0f;
    for (uint j = 0; j < 4; ++j) {
      uint ki = lane + 32 * j;
      q[j] = float(q_base[ki]);
      k[j] = float(k_base[ki]);
      nq += q[j] * q[j];
      nk += k[j] * k[j];
    }
    float rq = p.NORM ? fast::rsqrt(simd_sum(nq) + 1e-12f) : 1.0f;
    float rk = p.NORM ? fast::rsqrt(simd_sum(nk) + 1e-12f) : 1.0f;
    sm_q[simd][lane] = float4(q[0] * rq, q[1] * rq, q[2] * rq, q[3] * rq);
    sm_k[simd][lane] = float4(k[0] * rk, k[1] * rk, k[2] * rk, k[3] * rk);
    if (lane == 0) {
      float g = 1.0f;
      if (p.DECAY) {
        float x = p.DECAY_F16
                      ? float(decay[t * p.H + h])
                      : reinterpret_cast<const device float*>(decay)[t * p.H + h];
        if (p.SOFTPLUS) {
          x += dt_bias[h];
          x = -precise::exp(a_log[h]) *
              (max(x, 0.0f) + precise::log(1.0f + precise::exp(-abs(x))));
        }
        g = precise::exp(x);
      }
      sm_g[simd] = g;
      float rate = 1.0f;
      if (p.BETA) {
        rate = p.BETA_F16
                   ? float(beta[t * p.H + h])
                   : reinterpret_cast<const device float*>(beta)[t * p.H + h];
        if (p.SIGMOID) {
          rate = 1.0f / (1.0f + precise::exp(-rate));
        }
      }
      sm_r[simd] = rate;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint vi0 = v_tile * V_TILE + simd * COLS;
  const size_t col0 = (size_t(b) * p.H + h) * p.V + vi0;
  float s0[4];
  float s1[4];
  for (uint j = 0; j < 4; ++j) {
    uint ki = lane + 32 * j;
    s0[j] = initial[col0 * 128 + ki];
    s1[j] = initial[(col0 + 1) * 128 + ki];
  }

  int captured = 0;
  size_t base = 0;
  if (HAS_CAP) {
    captured = (p.ACTIVE && active[0] == 0)
                   ? 0
                   : max(0, min(min(counts[b], p.CAP), steps));
    base = size_t(b) * p.CAP * (p.H + p.HQ * 128 + p.H * p.V);
    if (v_tile == 0 && int(simd) < p.CAP) {
      const int i = int(simd);
      if (lane == 0) {
        updates[base + size_t(i) * p.H + h] = (i < captured) ? sm_g[i] : 0.0f;
      }
      if (h == kh * uint(p.H / p.HQ)) {
        float4 kv = (i < captured) ? sm_k[i][lane] : float4(0.0f);
        device float* uk =
            updates + base + p.CAP * p.H + (size_t(i) * p.HQ + kh) * 128;
        uk[lane] = kv.x;
        uk[lane + 32] = kv.y;
        uk[lane + 64] = kv.z;
        uk[lane + 96] = kv.w;
      }
    }
    if (lane == 0) {
      for (int i = captured; i < p.CAP; ++i) {
        size_t idx = base + p.CAP * (p.H + p.HQ * 128) + (size_t(i) * p.H + h) * p.V + vi0;
        updates[idx] = 0.0f;
        updates[idx + 1] = 0.0f;
      }
    }
  }

  const size_t v_base_off = 2 * size_t(p.HQ) * 128 + size_t(h) * p.V + vi0;
  for (int t_rel = 0; t_rel < steps; ++t_rel) {
    const int t = start + t_rel;
    const float4 qv = sm_q[t_rel][lane];
    const float4 kv = sm_k[t_rel][lane];
    const float q0[4] = {qv.x, qv.y, qv.z, qv.w};
    const float k0[4] = {kv.x, kv.y, kv.z, kv.w};
    const float g = sm_g[t_rel];
    const float rate = sm_r[t_rel];

    float r0 = 0.0f;
    float r1 = 0.0f;
    for (uint j = 0; j < 4; ++j) {
      s0[j] *= g;
      r0 += k0[j] * s0[j];
      s1[j] *= g;
      r1 += k0[j] * s1[j];
    }
    float d0 = float(qkv[size_t(t) * p.WIDTH + v_base_off]);
    float d1 = float(qkv[size_t(t) * p.WIDTH + v_base_off + 1]);
    if (p.RETRIEVE) {
      d0 -= simd_sum(r0);
      d1 -= simd_sum(r1);
    }
    if (p.BETA) {
      d0 *= rate;
      d1 *= rate;
    }
    if (HAS_CAP && t_rel < captured && lane == 0) {
      size_t idx = base + p.CAP * (p.H + p.HQ * 128) + (size_t(t_rel) * p.H + h) * p.V + vi0;
      updates[idx] = d0;
      updates[idx + 1] = d1;
    }
    float o0 = 0.0f;
    float o1 = 0.0f;
    for (uint j = 0; j < 4; ++j) {
      s0[j] = fma(k0[j], d0, s0[j]);
      o0 += q0[j] * s0[j];
      s1[j] = fma(k0[j], d1, s1[j]);
      o1 += q0[j] * s1[j];
    }
    float res0 = simd_sum(o0);
    float res1 = simd_sum(o1);
    if (lane == 0) {
      size_t oidx = (size_t(t) * p.H + h) * p.V + vi0;
      output[oidx] = half(res0 * p.scale);
      output[oidx + 1] = half(res1 * p.scale);
    }
  }

  for (uint j = 0; j < 4; ++j) {
    uint ki = lane + 32 * j;
    final_state[col0 * 128 + ki] = s0[j];
    final_state[(col0 + 1) * 128 + ki] = s1[j];
  }
}

kernel void ort_mlx_gdn_direct_f16_k128_tg_cap(
    const device half* qkv [[buffer(0)]],
    const device int* offsets [[buffer(1)]],
    const device float* initial [[buffer(2)]],
    const device half* decay [[buffer(3)]],
    const device half* beta [[buffer(4)]],
    const device float* a_log [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    const device int* counts [[buffer(7)]],
    const device int* active [[buffer(8)]],
    device half* output [[buffer(9)]],
    device uchar* sentinel [[buffer(10)]],
    device float* final_state [[buffer(11)]],
    device float* updates [[buffer(12)]],
    constant GdnDirectParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 sm_q[8][32];
  threadgroup float4 sm_k[8][32];
  threadgroup float sm_g[8];
  threadgroup float sm_r[8];
  gdn_direct_f16_k128_tg_impl<true>(
      qkv, offsets, initial, decay, beta, a_log, dt_bias, counts, active,
      output, sentinel, final_state, updates, p, sm_q, sm_k, sm_g, sm_r, tgid, simd, lane);
}

kernel void ort_mlx_gdn_direct_f16_k128_tg_nocap(
    const device half* qkv [[buffer(0)]],
    const device int* offsets [[buffer(1)]],
    const device float* initial [[buffer(2)]],
    const device half* decay [[buffer(3)]],
    const device half* beta [[buffer(4)]],
    const device float* a_log [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    const device int* counts [[buffer(7)]],
    const device int* active [[buffer(8)]],
    device half* output [[buffer(9)]],
    device uchar* sentinel [[buffer(10)]],
    device float* final_state [[buffer(11)]],
    device float* updates [[buffer(12)]],
    constant GdnDirectParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 sm_q[8][32];
  threadgroup float4 sm_k[8][32];
  threadgroup float sm_g[8];
  threadgroup float sm_r[8];
  gdn_direct_f16_k128_tg_impl<false>(
      qkv, offsets, initial, decay, beta, a_log, dt_bias, counts, active,
      output, sentinel, final_state, updates, p, sm_q, sm_k, sm_g, sm_r, tgid, simd, lane);
}

struct CausalConvDirectParams {
  int B;
  int N;
  int C;
  int K;
  int L;
  int D;
  int BIAS;
  int CAP;
  int SILU;
  int WRITE_SENTINEL;
};

template <bool HAS_CAP>
inline void causal_conv_direct_f16_impl(
    const device half* input,
    const device half* weight,
    const device int* offsets,
    const device half* initial,
    const device half* bias,
    const device int* counts,
    device half* output,
    device uchar* sentinel,
    device half* final_state,
    device half* updates,
    constant CausalConvDirectParams& p,
    uint gid) {
  if (p.WRITE_SENTINEL && gid == 0) {
    sentinel[0] = 1;
  }
  const uint c = gid % uint(p.C);
  const uint b = gid / uint(p.C);
  if (b >= uint(p.B)) {
    return;
  }
  const int start = offsets[b];
  const int end = offsets[b + 1];
  if (offsets[0] != 0 || offsets[p.B] != p.N || start < 0 || end < start || end > p.N) {
    return;
  }

  int captured = 0;
  if (HAS_CAP) {
    captured = max(0, min(min(counts[b], p.CAP), end - start));
    for (int i = captured; i < p.CAP; ++i) {
      updates[(size_t(b) * p.CAP + i) * p.C + c] = half(0);
    }
  }

  const float b_val = p.BIAS ? float(bias[c]) : 0.0f;
  const size_t state_off = (size_t(b) * p.C + c) * p.L;

  if (p.D == 1 && p.K == 4 && p.L == 3) {
    const float w0 = float(weight[size_t(c) * 4 + 0]);
    const float w1 = float(weight[size_t(c) * 4 + 1]);
    const float w2 = float(weight[size_t(c) * 4 + 2]);
    const float w3 = float(weight[size_t(c) * 4 + 3]);
    half h0 = initial[state_off + 0];
    half h1 = initial[state_off + 1];
    half h2 = initial[state_off + 2];
    const int cap_end = HAS_CAP ? (start + captured) : start;
    for (int t = start; t < cap_end; ++t) {
      const half cur = input[size_t(t) * p.C + c];
      updates[(size_t(b) * p.CAP + (t - start)) * p.C + c] = cur;
      float sum = b_val + float(h0) * w0 + float(h1) * w1 + float(h2) * w2 + float(cur) * w3;
      if (p.SILU) {
        sum = sum / (1.0f + precise::exp(-sum));
      }
      output[size_t(t) * p.C + c] = half(sum);
      h0 = h1;
      h1 = h2;
      h2 = cur;
    }
    for (int t = cap_end; t < end; ++t) {
      const half cur = input[size_t(t) * p.C + c];
      float sum = b_val + float(h0) * w0 + float(h1) * w1 + float(h2) * w2 + float(cur) * w3;
      if (p.SILU) {
        sum = sum / (1.0f + precise::exp(-sum));
      }
      output[size_t(t) * p.C + c] = half(sum);
      h0 = h1;
      h1 = h2;
      h2 = cur;
    }
    final_state[state_off + 0] = h0;
    final_state[state_off + 1] = h1;
    final_state[state_off + 2] = h2;
    return;
  }

  for (int t = start; t < end; ++t) {
    if (HAS_CAP && (t - start) < captured) {
      updates[(size_t(b) * p.CAP + (t - start)) * p.C + c] = input[size_t(t) * p.C + c];
    }
    float sum = b_val;
    for (int j = 0; j < p.K; ++j) {
      int local = t - start - (p.K - 1 - j) * p.D;
      float x = local >= 0 ? float(input[size_t(start + local) * p.C + c])
                           : float(initial[state_off + p.L + local]);
      sum += x * float(weight[size_t(c) * p.K + j]);
    }
    if (p.SILU) {
      sum = sum / (1.0f + precise::exp(-sum));
    }
    output[size_t(t) * p.C + c] = half(sum);
  }
  for (int j = 0; j < p.L; ++j) {
    int local = end - start - p.L + j;
    final_state[state_off + j] = local >= 0
                                     ? input[size_t(start + local) * p.C + c]
                                     : initial[state_off + p.L + local];
  }
}

kernel void ort_mlx_causal_conv_direct_f16_cap(
    const device half* input [[buffer(0)]],
    const device half* weight [[buffer(1)]],
    const device int* offsets [[buffer(2)]],
    const device half* initial [[buffer(3)]],
    const device half* bias [[buffer(4)]],
    const device int* counts [[buffer(5)]],
    device half* output [[buffer(6)]],
    device uchar* sentinel [[buffer(7)]],
    device half* final_state [[buffer(8)]],
    device half* updates [[buffer(9)]],
    constant CausalConvDirectParams& p [[buffer(10)]],
    uint gid [[thread_position_in_grid]]) {
  causal_conv_direct_f16_impl<true>(
      input, weight, offsets, initial, bias, counts, output, sentinel, final_state, updates, p,
      gid);
}

kernel void ort_mlx_causal_conv_direct_f16_nocap(
    const device half* input [[buffer(0)]],
    const device half* weight [[buffer(1)]],
    const device int* offsets [[buffer(2)]],
    const device half* initial [[buffer(3)]],
    const device half* bias [[buffer(4)]],
    const device int* counts [[buffer(5)]],
    device half* output [[buffer(6)]],
    device uchar* sentinel [[buffer(7)]],
    device half* final_state [[buffer(8)]],
    device half* updates [[buffer(9)]],
    constant CausalConvDirectParams& p [[buffer(10)]],
    uint gid [[thread_position_in_grid]]) {
  causal_conv_direct_f16_impl<false>(
      input, weight, offsets, initial, bias, counts, output, sentinel, final_state, updates, p,
      gid);
}
