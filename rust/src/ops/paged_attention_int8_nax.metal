#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

namespace {
constant constexpr int D = 256;
constant constexpr int KV = 4;
constant constexpr int H = 24;
constant constexpr int G = 6;
constant constexpr int PAGE = 256;
constant constexpr float LOG2E = 1.4426950408889634f;
constant constexpr float LOG2E_16 = 23.083120654223415f;  // 16 * log2(e)
constant constexpr float LN2_16_HI = 0x1.62e4300000000p-5f;
constant constexpr float LN2_16_MID = -0x1.05c6100000000p-33f;
constant constexpr float LN2_16_LO = -0x1.950d880000000p-58f;
constant constexpr float NAT_SHIFT_8 = 5.5451774f;    // 8 * ln(2)
constant constexpr float NAT_SHIFT_10 = 6.9314718f;   // 10 * ln(2)
constant constexpr float NAT_SPAN_64 = 44.361420f;    // 64 * ln(2)

constant constexpr float2 EXP2_16[16] = {
    {0x1.0000000000000p+0f, 0x0.0p+0f},
    {0x1.0b55860000000p+0f, 0x1.9f31220000000p-25f},
    {0x1.172b840000000p+0f, -0x1.c157420000000p-27f},
    {0x1.2387a60000000p+0f, 0x1.ceac480000000p-25f},
    {0x1.306fe00000000p+0f, 0x1.4636e20000000p-25f},
    {0x1.3dea640000000p+0f, 0x1.8246840000000p-25f},
    {0x1.4bfdae0000000p+0f, -0x1.593abc0000000p-25f},
    {0x1.5ab07e0000000p+0f, -0x1.5bd5ec0000000p-27f},
    {0x1.6a09e60000000p+0f, 0x1.9fcef40000000p-26f},
    {0x1.7a11480000000p+0f, -0x1.829fd00000000p-25f},
    {0x1.8ace540000000p+0f, 0x1.15506e0000000p-27f},
    {0x1.9c49180000000p+0f, 0x1.51f8480000000p-27f},
    {0x1.ae89fa0000000p+0f, -0x1.a94b140000000p-26f},
    {0x1.c199be0000000p+0f, -0x1.3d56b20000000p-27f},
    {0x1.d5818e0000000p+0f, -0x1.822dbc0000000p-27f},
    {0x1.ea4afa0000000p+0f, 0x1.52486c0000000p-27f},
};

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

inline bool df_is_nan_bits(float x) {
  return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool df_is_inf_bits(float x) {
  return (as_type<uint>(x) & 0x7FFFFFFFu) == 0x7F800000u;
}

inline bool df_is_zero_bits(float x) {
  return (as_type<uint>(x) & 0x7FFFFFFFu) == 0u;
}

inline bool df_is_subnormal_bits(float x) {
  const uint mag = as_type<uint>(x) & 0x7FFFFFFFu;
  return mag != 0u && mag < 0x00800000u;
}

// Bitwise FP32 frexp equivalent immune to Metal flush-to-zero (FTZ) on subnormals.
// Returns normal mantissa in (-1, -0.5] U [0.5, 1) and sets e_out so x == m * 2^e_out,
// or returns 0.0f with e_out = 0 for zero/NaN/Inf.
inline float df_unpack_finite_f32(float x, thread int& e_out) {
  const uint bits = as_type<uint>(x);
  const uint exp_bits = (bits >> 23) & 0xFFu;
  const uint frac = bits & 0x7FFFFFu;
  if (exp_bits == 0xFFu || (exp_bits == 0u && frac == 0u)) {
    e_out = 0;
    return 0.0f;
  }
  const uint mant = (exp_bits == 0u) ? frac : (0x00800000u | frac);
  const int e_lsb = (exp_bits == 0u) ? -149 : (int(exp_bits) - 150);
  const uint lz = uint(clz(mant));
  const uint norm_mant = mant << (lz - 8u);
  float fm = ldexp(float(norm_mant), -24);
  e_out = e_lsb + 32 - int(lz);
  return ((bits & 0x80000000u) != 0u) ? -fm : fm;
}

inline float df_safe_ldexp(float m, int exp) {
  if (df_is_zero_bits(m) || df_is_nan_bits(m) || df_is_inf_bits(m)) {
    return m;
  }
  int em = 0;
  const float mant = df_unpack_finite_f32(m, em);
  const uint fbits = as_type<uint>(mant);
  const uint sign = fbits & 0x80000000u;
  const uint frac = fbits & 0x007FFFFFu;
  const int cexp = clamp(exp, -10000, 10000);
  const int total_e = em + cexp;
  if (total_e > 128) {
    return as_type<float>(sign | 0x7F800000u);
  }
  if (total_e <= -126) {
    if (total_e < -149) {
      return as_type<float>(sign);
    }
    const uint mant24 = 0x00800000u | frac;
    const uint rshift = uint(-125 - total_e);
    uint sub = mant24 >> rshift;
    const uint rem = mant24 & ((1u << rshift) - 1u);
    const uint half_bit = 1u << (rshift - 1u);
    if (rem > half_bit || (rem == half_bit && (sub & 1u) != 0u)) {
      sub += 1u;
    }
    return as_type<float>(sign | sub);
  }
  return as_type<float>(sign | (uint(total_e + 126) << 23) | frac);
}

inline float2 df_two_sum(float a, float b) {
  const float s = a + b;
  const float bb = s - a;
  const float e = (a - (s - bb)) + (b - bb);
  return float2(s, e);
}

inline float2 df_two_prod(float a, float b) {
  const float p = a * b;
  const float e = fma(a, b, -p);
  return float2(p, e);
}

inline void df_add_df(thread float& hi, thread float& lo, float b_hi, float b_lo) {
  const float2 s = df_two_sum(hi, b_hi);
  const float2 t = df_two_sum(lo, b_lo);
  const float2 c = df_two_sum(s.x, s.y + t.x);
  const float2 r = df_two_sum(c.x, c.y + t.y);
  hi = r.x;
  lo = r.y;
}

inline void df_add_prod(thread float& hi, thread float& lo, float a, float b) {
  const float2 p = df_two_prod(a, b);
  df_add_df(hi, lo, p.x, p.y);
}

__attribute__((noinline)) static float mixed_qk_dot(
    const device half* q, const device half* q_lo, const device int8_t* k, bool use_lo, int dim) {
  float hi = 0.0f;
  float lo = 0.0f;
  for (int d = 0; d < dim; d += 4) {
    const float4 kv = float4(*reinterpret_cast<const device char4*>(k + d));
    const float4 terms = float4(*reinterpret_cast<const device half4*>(q + d)) * kv;
    const float2 a = df_two_sum(terms.x, terms.y);
    const float2 b = df_two_sum(terms.z, terms.w);
    df_add_df(hi, lo, a.x, a.y);
    df_add_df(hi, lo, b.x, b.y);
    if (use_lo) {
      const float4 low_terms = float4(*reinterpret_cast<const device half4*>(q_lo + d)) * kv;
      const float2 c = df_two_sum(low_terms.x, low_terms.y);
      const float2 e = df_two_sum(low_terms.z, low_terms.w);
      df_add_df(hi, lo, c.x, c.y);
      df_add_df(hi, lo, e.x, e.y);
    }
  }
  return hi + lo;
}

constant constexpr float FAST_PROB_SHIFT = 10.0f;
constant constexpr float FAST_Q3_RADIX1 = 256.0f;
constant constexpr float FAST_Q3_INV_RADIX1 = 1.0f / 256.0f;
constant constexpr float FAST_Q3_RADIX2 = 65536.0f;
constant constexpr float FAST_Q3_INV_RADIX2 = 1.0f / 65536.0f;

inline float fast_qk_err_norm(float qk_err_bound) {
  const float x = 2.0f * qk_err_bound;
  return x * (1.0f + x * (0.5f + 0.2f * x));
}

inline int int8_qk_dot_256(const device int8_t* q, const device int8_t* k) {
  int acc = 0;
  #pragma unroll
  for (int d = 0; d < 256; d += 4) {
    const char4 qv = *reinterpret_cast<const device char4*>(q + d);
    const char4 kv = *reinterpret_cast<const device char4*>(k + d);
    acc += int(qv.x) * int(kv.x) + int(qv.y) * int(kv.y)
        + int(qv.z) * int(kv.z) + int(qv.w) * int(kv.w);
  }
  return acc;
}

inline bool fast_pv_tile_needs_residual(
    bool high_scale, float base_err, float row_err_1p, float scale, float new_sum) {
  if (!high_scale) return false;
  return 127.0f * scale * (base_err + row_err_1p) > 1.5e-3f * new_sum;
}

inline bool fast_pv_low_scale_candidate(
    bool high_scale, float new_sum, float scale, float row_err_1p) {
  return !high_scale && new_sum > 0.0f
      && new_sum <= 8.0f * exp2(FAST_PROB_SHIFT)
      && 127.0f * scale * row_err_1p > 1.0e-5f * new_sum;
}

inline bool fast_pv_channel_uncertain(float bound, float abs_out) {
  return !isfinite(bound) || (bound > 5e-3f && bound > 0.05f * abs_out);
}

inline void df_scale(thread float& hi, thread float& lo, float f) {
  const float2 p = df_two_prod(hi, f);
  const float2 r = df_two_sum(p.x, fma(lo, f, p.y));
  hi = r.x;
  lo = r.y;
}

inline void df_scale_ldexp(thread float& hi, thread float& lo, float cf, int ck) {
  if (df_is_nan_bits(hi) || df_is_nan_bits(lo) || df_is_nan_bits(cf)) {
    hi = NAN;
    lo = 0.0f;
    return;
  }
  if (df_is_zero_bits(cf) || (df_is_zero_bits(hi) && df_is_zero_bits(lo))) {
    hi = 0.0f;
    lo = 0.0f;
    return;
  }
  if (!isfinite(hi) || !isfinite(cf)) {
    hi = hi * cf;
    lo = 0.0f;
    return;
  }
  int e_val = 0;
  float m_hi;
  float m_lo;
  if (!df_is_zero_bits(hi)) {
    m_hi = df_unpack_finite_f32(hi, e_val);
    m_lo = df_safe_ldexp(lo, -e_val);
  } else {
    m_hi = df_unpack_finite_f32(lo, e_val);
    m_lo = 0.0f;
  }
  int e_cf = 0;
  const float m_cf = df_unpack_finite_f32(cf, e_cf);
  df_scale(m_hi, m_lo, m_cf);
  const int tot_k = e_val + e_cf + ck;
  hi = df_safe_ldexp(m_hi, tot_k);
  lo = df_safe_ldexp(m_lo, tot_k);
}

inline void df_scale_df_ldexp(
    thread float& hi,
    thread float& lo,
    float cf_hi,
    float cf_lo,
    int ck) {
  if (df_is_nan_bits(hi) || df_is_nan_bits(lo) || df_is_nan_bits(cf_hi) || df_is_nan_bits(cf_lo)) {
    hi = NAN;
    lo = 0.0f;
    return;
  }
  if ((df_is_zero_bits(cf_hi) && df_is_zero_bits(cf_lo)) ||
      (df_is_zero_bits(hi) && df_is_zero_bits(lo))) {
    hi = 0.0f;
    lo = 0.0f;
    return;
  }
  if (!isfinite(hi) || !isfinite(cf_hi)) {
    hi = hi * cf_hi;
    lo = 0.0f;
    return;
  }
  int e_val = 0;
  float m_hi;
  float m_lo;
  if (!df_is_zero_bits(hi)) {
    m_hi = df_unpack_finite_f32(hi, e_val);
    m_lo = df_safe_ldexp(lo, -e_val);
  } else {
    m_hi = df_unpack_finite_f32(lo, e_val);
    m_lo = 0.0f;
  }
  int e_cf = 0;
  float c_hi;
  float c_lo;
  if (!df_is_zero_bits(cf_hi)) {
    c_hi = df_unpack_finite_f32(cf_hi, e_cf);
    c_lo = df_safe_ldexp(cf_lo, -e_cf);
  } else {
    c_hi = df_unpack_finite_f32(cf_lo, e_cf);
    c_lo = 0.0f;
  }
  const float2 p = df_two_prod(m_hi, c_hi);
  const float2 res = df_two_sum(p.x, fma(m_hi, c_lo, fma(m_lo, c_hi, p.y)));
  const int tot_k = e_val + e_cf + ck;
  hi = df_safe_ldexp(res.x, tot_k);
  lo = df_safe_ldexp(res.y, tot_k);
}

inline bool df_gt(float a_hi, float a_lo, float b_hi, float b_lo) {
  return (a_hi > b_hi) || (a_hi == b_hi && a_lo > b_lo);
}

inline bool df_lt(float a_hi, float a_lo, float b_hi, float b_lo) {
  return (a_hi < b_hi) || (a_hi == b_hi && a_lo < b_lo);
}

inline float2 df_sub_df(float a_hi, float a_lo, float b_hi, float b_lo) {
  if (df_is_nan_bits(a_hi) || df_is_nan_bits(b_hi)) {
    return float2(NAN, 0.0f);
  }
  if (df_is_inf_bits(a_hi) || df_is_inf_bits(b_hi)) {
    return float2(a_hi - b_hi, 0.0f);
  }
  const float diff_hi = a_hi - b_hi;
  if (df_is_inf_bits(diff_hi)) {
    return float2(diff_hi, 0.0f);
  }
  float hi = a_hi;
  float lo = a_lo;
  df_add_df(hi, lo, -b_hi, -b_lo);
  return float2(hi, lo);
}

inline float df_sub_f32(float a_hi, float a_lo, float b_hi, float b_lo) {
  const float2 d = df_sub_df(a_hi, a_lo, b_hi, b_lo);
  return d.x + d.y;
}

// 41+-bit double-float exponential of natural-log difference `d_nat`, returning
// `(out_hi + out_lo) * 2^out_k` with `shift_l2_int` applied strictly in the integer exponent.
inline void df_exp_split(
    float2 d_nat,
    int shift_l2_int,
    thread float& out_hi,
    thread float& out_lo,
    thread int& out_k) {
  if (df_is_nan_bits(d_nat.x) || df_is_nan_bits(d_nat.y)) {
    out_hi = NAN;
    out_lo = 0.0f;
    out_k = 0;
    return;
  }
  if (d_nat.x < -250.0f) {
    out_hi = 0.0f;
    out_lo = 0.0f;
    out_k = 0;
    return;
  }
  if (d_nat.x > 250.0f) {
    out_hi = INFINITY;
    out_lo = 0.0f;
    out_k = 0;
    return;
  }
  if (df_is_zero_bits(d_nat.x) && df_is_zero_bits(d_nat.y)) {
    out_hi = 1.0f;
    out_lo = 0.0f;
    out_k = shift_l2_int;
    return;
  }
  const int k16 = int(rint(d_nat.x * LOG2E_16));
  const int k_int = (k16 >= 0) ? (k16 >> 4) : -((-k16 + 15) >> 4);
  const int j = k16 - (k_int << 4);
  const float fk = float(k16);
  const float2 p_hi = df_two_prod(fk, LN2_16_HI);
  float r_hi = d_nat.x;
  float r_lo = d_nat.y;
  df_add_df(r_hi, r_lo, -p_hi.x, -p_hi.y);
  const float2 p_mid = df_two_prod(fk, LN2_16_MID);
  df_add_df(r_hi, r_lo, -p_mid.x, -p_mid.y);
  df_add_df(r_hi, r_lo, -fk * LN2_16_LO, 0.0f);

  const float2 r2_p = df_two_prod(r_hi, r_hi);
  const float2 r2 = df_two_sum(r2_p.x, fma(2.0f * r_hi, r_lo, r2_p.y));
  const float2 r3_p = df_two_prod(r2.x, r_hi);
  const float2 r3 = df_two_sum(r3_p.x, fma(r2.x, r_lo, fma(r2.y, r_hi, r3_p.y)));
  const float r4 = r2.x * r2.x;
  const float tail =
      r4 * fma(r_hi,
               fma(r_hi, fma(r_hi, 1.0f / 5040.0f, 1.0f / 720.0f), 1.0f / 120.0f),
               1.0f / 24.0f);
  float em1_hi = r_hi;
  float em1_lo = r_lo;
  df_add_df(em1_hi, em1_lo, 0.5f * r2.x, 0.5f * r2.y);
  const float2 t3_p = df_two_prod(r3.x, 0x1.555556p-3f);
  const float2 t3 = df_two_sum(
      t3_p.x, fma(r3.x, -0x1.555556p-28f, fma(r3.y, 0x1.555556p-3f, t3_p.y)));
  df_add_df(em1_hi, em1_lo, t3.x, t3.y);
  df_add_df(em1_hi, em1_lo, tail, 0.0f);

  float er_hi = 1.0f;
  float er_lo = 0.0f;
  df_add_df(er_hi, er_lo, em1_hi, em1_lo);
  const float2 tb = EXP2_16[j];
  const float2 prod = df_two_prod(er_hi, tb.x);
  const float2 fin = df_two_sum(prod.x, fma(er_hi, tb.y, fma(er_lo, tb.x, prod.y)));
  out_hi = fin.x;
  out_lo = fin.y;
  out_k = k_int + shift_l2_int;
}

// Extended-exponent double-float logit score representing (hi + lo) * 2^exp.
// Normal scores (|x| < 2^120) keep exp == 0; huge finite scores (|x| >= 2^120)
// store |hi| in [2^63, 2^64) with exp >= 57 so finite logits > FLT_MAX never
// overflow to +-inf before softmax max subtraction.
struct DfScore {
  float hi;
  float lo;
  int exp;
};

inline DfScore df_score_from_f32(float x) {
  return {x, 0.0f, 0};
}

inline DfScore df_score_neg_inf() {
  return {-INFINITY, 0.0f, 0};
}

inline DfScore df_score_pos_inf() {
  return {INFINITY, 0.0f, 0};
}

inline DfScore df_score_nan() {
  return {NAN, 0.0f, 0};
}

inline bool df_score_is_nan(DfScore s) {
  return df_is_nan_bits(s.hi) || df_is_nan_bits(s.lo);
}

inline bool df_score_is_finite(DfScore s) {
  return ((as_type<uint>(s.hi) & 0x7FFFFFFFu) < 0x7F800000u) && !df_is_nan_bits(s.lo);
}

inline bool df_score_is_neg_inf(DfScore s) {
  return s.exp == 0 && s.hi == -INFINITY;
}

inline bool df_score_is_pos_inf(DfScore s) {
  return s.exp == 0 && s.hi == INFINITY;
}

inline DfScore df_score_from_df_ldexp(float hi, float lo, int shift) {
  const float2 norm = df_two_sum(hi, lo);
  if (df_is_nan_bits(norm.x) || df_is_nan_bits(norm.y)) {
    return df_score_nan();
  }
  if (df_is_inf_bits(norm.x) || df_is_zero_bits(norm.x)) {
    return {norm.x, 0.0f, 0};
  }
  int em = 0;
  (void)df_unpack_finite_f32(norm.x, em);
  const int cshift = clamp(shift, -10000, 10000);
  const int total_e = em + cshift;
  if (total_e <= 120) {
    return {df_safe_ldexp(norm.x, cshift), df_safe_ldexp(norm.y, cshift), 0};
  }
  const int extra = total_e - 64;
  const int adj = 64 - em;
  return {df_safe_ldexp(norm.x, adj), df_safe_ldexp(norm.y, adj), extra};
}

inline DfScore df_score_from_df_mul(float d_hi, float d_lo, float qs) {
  const float2 p = df_two_prod(d_hi, qs);
  const float2 res = df_two_sum(p.x, fma(d_lo, qs, p.y));
  return df_score_from_df_ldexp(res.x, res.y, 0);
}

inline bool df_score_gt(DfScore a, DfScore b) {
  if (df_score_is_nan(a) || df_score_is_nan(b)) {
    return false;
  }
  if (!df_score_is_finite(a) || !df_score_is_finite(b)) {
    return a.hi > b.hi;
  }
  if (a.exp == b.exp) {
    return df_gt(a.hi, a.lo, b.hi, b.lo);
  }
  if (a.exp > b.exp) {
    const int diff_e = a.exp - b.exp;
    if (diff_e > 120) {
      return a.hi > 0.0f;
    }
    return df_gt(a.hi, a.lo, df_safe_ldexp(b.hi, -diff_e), df_safe_ldexp(b.lo, -diff_e));
  }
  const int diff_e = b.exp - a.exp;
  if (diff_e > 120) {
    return b.hi < 0.0f;
  }
  return df_gt(df_safe_ldexp(a.hi, -diff_e), df_safe_ldexp(a.lo, -diff_e), b.hi, b.lo);
}

inline bool df_score_lt(DfScore a, DfScore b) {
  return df_score_gt(b, a);
}

inline bool df_score_eq(DfScore a, DfScore b) {
  if (df_score_is_nan(a) || df_score_is_nan(b)) {
    return false;
  }
  if (!df_score_is_finite(a) || !df_score_is_finite(b)) {
    return a.hi == b.hi;
  }
  if (a.exp == b.exp) {
    return a.hi == b.hi && a.lo == b.lo;
  }
  if (a.exp > b.exp) {
    const int diff_e = a.exp - b.exp;
    if (diff_e > 120) {
      return false;
    }
    return a.hi == df_safe_ldexp(b.hi, -diff_e) && a.lo == df_safe_ldexp(b.lo, -diff_e);
  }
  const int diff_e = b.exp - a.exp;
  if (diff_e > 120) {
    return false;
  }
  return df_safe_ldexp(a.hi, -diff_e) == b.hi && df_safe_ldexp(a.lo, -diff_e) == b.lo;
}

inline float2 df_score_sub_df(DfScore a, DfScore b) {
  if (df_score_is_nan(a) || df_score_is_nan(b)) {
    return float2(NAN, 0.0f);
  }
  if (!df_score_is_finite(a) || !df_score_is_finite(b)) {
    return float2(a.hi - b.hi, 0.0f);
  }
  if (a.exp == b.exp) {
    const float2 d = df_sub_df(a.hi, a.lo, b.hi, b.lo);
    return float2(df_safe_ldexp(d.x, a.exp), df_safe_ldexp(d.y, a.exp));
  }
  if (a.exp > b.exp) {
    const int diff_e = a.exp - b.exp;
    if (diff_e > 120) {
      return float2((a.hi > 0.0f) ? INFINITY : -INFINITY, 0.0f);
    }
    const float2 d = df_sub_df(
        a.hi, a.lo, df_safe_ldexp(b.hi, -diff_e), df_safe_ldexp(b.lo, -diff_e));
    return float2(df_safe_ldexp(d.x, a.exp), df_safe_ldexp(d.y, a.exp));
  }
  const int diff_e = b.exp - a.exp;
  if (diff_e > 120) {
    return float2((b.hi > 0.0f) ? -INFINITY : INFINITY, 0.0f);
  }
  const float2 d = df_sub_df(
      df_safe_ldexp(a.hi, -diff_e), df_safe_ldexp(a.lo, -diff_e), b.hi, b.lo);
  return float2(df_safe_ldexp(d.x, b.exp), df_safe_ldexp(d.y, b.exp));
}

inline float df_score_sub_f32(DfScore a, DfScore b) {
  const float2 d = df_score_sub_df(a, b);
  return d.x + d.y;
}

inline void df_score_simd_max(thread DfScore& s) {
  for (ushort delta = 16; delta >= 1; delta >>= 1) {
    const DfScore o = {
        simd_shuffle_xor(s.hi, delta),
        simd_shuffle_xor(s.lo, delta),
        simd_shuffle_xor(s.exp, delta),
    };
    if (df_score_gt(o, s)) {
      s = o;
    }
  }
}

inline void df_score_simd_min(thread DfScore& s) {
  for (ushort delta = 16; delta >= 1; delta >>= 1) {
    const DfScore o = {
        simd_shuffle_xor(s.hi, delta),
        simd_shuffle_xor(s.lo, delta),
        simd_shuffle_xor(s.exp, delta),
    };
    if (df_score_lt(o, s)) {
      s = o;
    }
  }
}

// Exact 19-limb fixed-point Kulisch superaccumulator covering the full
// FP32 query * FP32 key_scale * INT8 key dynamic range (bits [-320, +287]).
inline void df_kulisch_add_term(thread long acc[19], float q_d, float ks_d, int ki) {
  const uint bits_q = as_type<uint>(q_d);
  const uint bits_ks = as_type<uint>(ks_d);
  const uint exp_q_bits = (bits_q >> 23) & 0xFFu;
  const uint frac_q = bits_q & 0x7FFFFFu;
  const uint mant_q = (exp_q_bits == 0u) ? frac_q : ((1u << 23) | frac_q);
  const int e_q = (exp_q_bits == 0u) ? -149 : (int(exp_q_bits) - 150);

  const uint exp_ks_bits = (bits_ks >> 23) & 0xFFu;
  const uint frac_ks = bits_ks & 0x7FFFFFu;
  const uint mant_ks = (exp_ks_bits == 0u) ? frac_ks : ((1u << 23) | frac_ks);
  const int e_ks = (exp_ks_bits == 0u) ? -149 : (int(exp_ks_bits) - 150);

  const uint abs_k = uint(ki < 0 ? -ki : ki);
  const ulong prod_u = (ulong(mant_q) * ulong(mant_ks)) * ulong(abs_k);
  const int bit = e_q + e_ks + 320;
  const int w = bit >> 5;
  const uint sh = uint(bit & 31);
  const ulong lo32 = (prod_u << sh) & 0xFFFFFFFFUL;
  const ulong mid32 = (prod_u >> (32u - sh)) & 0xFFFFFFFFUL;
  const ulong hi32 = (sh == 0u) ? 0UL : (prod_u >> (64u - sh));
  const bool neg_term = ((((bits_q ^ bits_ks) & 0x80000000u) != 0u) != (ki < 0));
  const long sgn = neg_term ? -1L : 1L;
  acc[w] += sgn * long(lo32);
  acc[w + 1] += sgn * long(mid32);
  acc[w + 2] += sgn * long(hi32);
}

inline long df_simd_sum_long(long v) {
  for (ushort delta = 16; delta >= 1; delta >>= 1) {
    const ulong u = as_type<ulong>(v);
    const uint lo = simd_shuffle_xor(uint(u & 0xFFFFFFFFUL), delta);
    const uint hi = simd_shuffle_xor(uint(u >> 32), delta);
    v += as_type<long>((ulong(hi) << 32) | ulong(lo));
  }
  return v;
}

inline DfScore df_kulisch_finalize(thread long acc[19], float ms, int es) {
  long carry = 0L;
  for (int i = 0; i < 18; ++i) {
    const long v = acc[i] + carry;
    const long rem = v & 0xFFFFFFFFL;
    acc[i] = rem;
    carry = (v - rem) >> 32;
  }
  acc[18] += carry;
  const bool neg = acc[18] < 0L;
  if (neg) {
    long ncarry = 0L;
    for (int i = 0; i < 18; ++i) {
      const long v = -acc[i] + ncarry;
      const long rem = v & 0xFFFFFFFFL;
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
    return df_score_from_f32(0.0f);
  }
  const ulong w0 = ulong(acc[top]);
  const ulong w1 = (top >= 1) ? ulong(acc[top - 1]) : 0UL;
  const ulong w2 = (top >= 2) ? ulong(acc[top - 2]) : 0UL;
  const uint s = uint(clz(w0));
  ulong top64;
  if (s >= 32u) {
    top64 = (w0 << s) | (w1 << (s - 32u)) | ((s == 32u) ? 0UL : (w2 >> (64u - s)));
  } else {
    top64 = (w0 << s) | ((s == 0u) ? 0UL : (w1 >> (32u - s)));
  }
  const int exp_lsb = -320 + top * 32 - int(s);
  const uint hi24 = uint(top64 >> 40);
  const uint lo24 = uint((top64 >> 16) & 0xFFFFFFUL) + uint((top64 >> 15) & 1UL);
  float s_hi = ldexp(float(hi24), -24);
  float s_lo = ldexp(float(lo24), -48);
  const int e_sum = exp_lsb + 64;
  if (neg) {
    s_hi = -s_hi;
    s_lo = -s_lo;
  }
  const float2 p_hi = df_two_prod(s_hi, ms);
  const float2 r = df_two_sum(p_hi.x, fma(s_lo, ms, p_hi.y));
  return df_score_from_df_ldexp(r.x, r.y, e_sum + es);
}

constant constexpr uint DF_KULISCH_FINITE = 0u;
constant constexpr uint DF_KULISCH_POS_INF = 1u;
constant constexpr uint DF_KULISCH_NEG_INF = 2u;
constant constexpr uint DF_KULISCH_NAN = 3u;

struct DfKulisch {
  uint limbs[19];
  uint kind;
};

inline DfKulisch df_kulisch_zero() {
  DfKulisch out;
  for (int i = 0; i < 19; ++i) {
    out.limbs[i] = 0u;
  }
  out.kind = DF_KULISCH_FINITE;
  return out;
}

inline DfKulisch df_kulisch_neg_inf() {
  DfKulisch out = df_kulisch_zero();
  out.kind = DF_KULISCH_NEG_INF;
  return out;
}

inline DfKulisch df_kulisch_pos_inf() {
  DfKulisch out = df_kulisch_zero();
  out.kind = DF_KULISCH_POS_INF;
  return out;
}

inline DfKulisch df_kulisch_nan() {
  DfKulisch out = df_kulisch_zero();
  out.kind = DF_KULISCH_NAN;
  return out;
}

inline bool df_kulisch_is_nan(DfKulisch k) {
  return k.kind == DF_KULISCH_NAN;
}

inline bool df_kulisch_is_finite(DfKulisch k) {
  return k.kind == DF_KULISCH_FINITE;
}

inline bool df_kulisch_is_neg_inf(DfKulisch k) {
  return k.kind == DF_KULISCH_NEG_INF;
}

inline bool df_kulisch_is_pos_inf(DfKulisch k) {
  return k.kind == DF_KULISCH_POS_INF;
}

inline DfKulisch df_kulisch_from_acc(thread const long acc_in[19], bool neg_scale) {
  DfKulisch out;
  long carry = 0L;
  for (int i = 0; i < 18; ++i) {
    const long v = (neg_scale ? -acc_in[i] : acc_in[i]) + carry;
    const long rem = v & 0xFFFFFFFFL;
    out.limbs[i] = uint(ulong(rem));
    carry = (v - rem) >> 32;
  }
  const long top = (neg_scale ? -acc_in[18] : acc_in[18]) + carry;
  out.limbs[18] = as_type<uint>(int(top));
  out.kind = DF_KULISCH_FINITE;
  return out;
}

inline DfKulisch df_kulisch_load(const device uint* ptr) {
  DfKulisch out;
  for (int i = 0; i < 19; ++i) {
    out.limbs[i] = ptr[i];
  }
  out.kind = ptr[19];
  return out;
}

inline void df_kulisch_store(device uint* ptr, DfKulisch k) {
  for (int i = 0; i < 19; ++i) {
    ptr[i] = k.limbs[i];
  }
  ptr[19] = k.kind;
}

inline DfKulisch df_kulisch_load_tg(const threadgroup uint* ptr) {
  DfKulisch out;
  for (int i = 0; i < 19; ++i) {
    out.limbs[i] = ptr[i];
  }
  out.kind = ptr[19];
  return out;
}

inline void df_kulisch_store_tg(threadgroup uint* ptr, DfKulisch k) {
  for (int i = 0; i < 19; ++i) {
    ptr[i] = k.limbs[i];
  }
  ptr[19] = k.kind;
}

inline bool df_kulisch_gt(DfKulisch a, DfKulisch b) {
  if (a.kind == DF_KULISCH_NAN || b.kind == DF_KULISCH_NAN) {
    return false;
  }
  if (a.kind != b.kind) {
    const int ra = (a.kind == DF_KULISCH_NEG_INF) ? -1 : ((a.kind == DF_KULISCH_POS_INF) ? 1 : 0);
    const int rb = (b.kind == DF_KULISCH_NEG_INF) ? -1 : ((b.kind == DF_KULISCH_POS_INF) ? 1 : 0);
    return ra > rb;
  }
  if (a.kind != DF_KULISCH_FINITE) {
    return false;
  }
  const int ta = as_type<int>(a.limbs[18]);
  const int tb = as_type<int>(b.limbs[18]);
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

inline bool df_kulisch_lt(DfKulisch a, DfKulisch b) {
  return df_kulisch_gt(b, a);
}

inline bool df_kulisch_eq(DfKulisch a, DfKulisch b) {
  if (a.kind == DF_KULISCH_NAN || b.kind == DF_KULISCH_NAN) {
    return false;
  }
  if (a.kind != b.kind) {
    return false;
  }
  if (a.kind != DF_KULISCH_FINITE) {
    return true;
  }
  for (int i = 0; i < 19; ++i) {
    if (a.limbs[i] != b.limbs[i]) {
      return false;
    }
  }
  return true;
}

inline float2 df_kulisch_diff_df(DfKulisch a, DfKulisch b, float ms_abs, int es) {
  if (a.kind == DF_KULISCH_NAN || b.kind == DF_KULISCH_NAN) {
    return float2(NAN, 0.0f);
  }
  if (a.kind != DF_KULISCH_FINITE || b.kind != DF_KULISCH_FINITE) {
    const float fa = (a.kind == DF_KULISCH_POS_INF) ? INFINITY
        : ((a.kind == DF_KULISCH_NEG_INF) ? -INFINITY : 0.0f);
    const float fb = (b.kind == DF_KULISCH_POS_INF) ? INFINITY
        : ((b.kind == DF_KULISCH_NEG_INF) ? -INFINITY : 0.0f);
    return float2(fa - fb, 0.0f);
  }
  if (df_is_zero_bits(ms_abs)) {
    return float2(0.0f, 0.0f);
  }
  long diff[19];
  for (int i = 0; i < 18; ++i) {
    diff[i] = long(ulong(a.limbs[i])) - long(ulong(b.limbs[i]));
  }
  diff[18] = long(as_type<int>(a.limbs[18])) - long(as_type<int>(b.limbs[18]));
  const DfScore s = df_kulisch_finalize(diff, ms_abs, es);
  if (df_score_is_nan(s)) {
    return float2(NAN, 0.0f);
  }
  if (!df_score_is_finite(s)) {
    return float2(s.hi, 0.0f);
  }
  if (s.exp > 0) {
    return float2(((as_type<uint>(s.hi) & 0x80000000u) != 0u) ? -INFINITY : INFINITY, 0.0f);
  }
  return float2(s.hi, s.lo);
}

inline float df_kulisch_diff_f32(DfKulisch a, DfKulisch b, float ms_abs, int es) {
  const float2 d = df_kulisch_diff_df(a, b, ms_abs, es);
  return d.x + d.y;
}

inline void df_mul_df(thread float& a_hi, thread float& a_lo, float b_hi, float b_lo) {
  const float2 p = df_two_prod(a_hi, b_hi);
  const float err = fma(a_hi, b_lo, fma(a_lo, b_hi, p.y));
  const float2 r = df_two_sum(p.x, err);
  a_hi = r.x;
  a_lo = r.y;
}

// Normalized exponent-scaled double-float: (hi + lo) * 2^exp with |hi| in [0.5, 1) or exact zero.
inline void df_exp_norm(thread float& hi, thread float& lo, thread int& exp) {
  const float2 s = df_two_sum(hi, lo);
  if (df_is_nan_bits(s.x) || df_is_nan_bits(s.y)) {
    hi = NAN;
    lo = 0.0f;
    exp = 0;
    return;
  }
  if (df_is_inf_bits(s.x)) {
    hi = s.x;
    lo = 0.0f;
    exp = 0;
    return;
  }
  if (df_is_zero_bits(s.x)) {
    hi = 0.0f;
    lo = 0.0f;
    exp = 0;
    return;
  }
  int e_s = 0;
  const float m_hi = df_unpack_finite_f32(s.x, e_s);
  const float m_lo = df_safe_ldexp(s.y, -e_s);
  hi = m_hi;
  lo = m_lo;
  exp += e_s;
}

inline void df_exp_add(
    thread float& a_hi,
    thread float& a_lo,
    thread int& a_exp,
    float b_hi,
    float b_lo,
    int b_exp) {
  if (df_is_nan_bits(a_hi) || df_is_nan_bits(b_hi)) {
    a_hi = NAN;
    a_lo = 0.0f;
    a_exp = 0;
    return;
  }
  if (df_is_inf_bits(a_hi) || df_is_inf_bits(b_hi)) {
    if (df_is_inf_bits(a_hi) && df_is_inf_bits(b_hi)
        && ((as_type<uint>(a_hi) ^ as_type<uint>(b_hi)) & 0x80000000u) != 0u) {
      a_hi = NAN;
    } else {
      a_hi = df_is_inf_bits(a_hi) ? a_hi : b_hi;
    }
    a_lo = 0.0f;
    a_exp = 0;
    return;
  }
  if (df_is_zero_bits(b_hi)) {
    return;
  }
  if (df_is_zero_bits(a_hi)) {
    a_hi = b_hi;
    a_lo = b_lo;
    a_exp = b_exp;
    return;
  }
  if (b_exp > a_exp) {
    const float th = a_hi;
    const float tl = a_lo;
    const int te = a_exp;
    a_hi = b_hi;
    a_lo = b_lo;
    a_exp = b_exp;
    b_hi = th;
    b_lo = tl;
    b_exp = te;
  }
  const int shift = a_exp - b_exp;
  if (shift > 60) {
    return;
  }
  const float sb_hi = df_safe_ldexp(b_hi, -shift);
  const float sb_lo = df_safe_ldexp(b_lo, -shift);
  df_add_df(a_hi, a_lo, sb_hi, sb_lo);
  df_exp_norm(a_hi, a_lo, a_exp);
}

inline void df_exp_mul_df(
    thread float& a_hi,
    thread float& a_lo,
    thread int& a_exp,
    float b_hi,
    float b_lo,
    int b_exp) {
  if (df_is_nan_bits(a_hi) || df_is_nan_bits(b_hi)) {
    a_hi = NAN;
    a_lo = 0.0f;
    a_exp = 0;
    return;
  }
  if (df_is_inf_bits(a_hi) || df_is_inf_bits(b_hi)) {
    if (df_is_zero_bits(a_hi) || df_is_zero_bits(b_hi)) {
      a_hi = NAN;
    } else {
      const uint sgn = (as_type<uint>(a_hi) ^ as_type<uint>(b_hi)) & 0x80000000u;
      a_hi = as_type<float>(sgn | 0x7F800000u);
    }
    a_lo = 0.0f;
    a_exp = 0;
    return;
  }
  if (df_is_zero_bits(a_hi) || df_is_zero_bits(b_hi)) {
    a_hi = 0.0f;
    a_lo = 0.0f;
    a_exp = 0;
    return;
  }
  const float2 p = df_two_prod(a_hi, b_hi);
  const float err = fma(a_hi, b_lo, fma(a_lo, b_hi, p.y));
  a_hi = p.x;
  a_lo = err;
  a_exp += b_exp;
  df_exp_norm(a_hi, a_lo, a_exp);
}

inline void df_exp_add_scaled_f32(
    thread float& a_hi,
    thread float& a_lo,
    thread int& a_exp,
    float w_hi,
    float w_lo,
    int w_exp,
    float v) {
  if (df_is_nan_bits(v) || df_is_nan_bits(w_hi)
      || (df_is_inf_bits(w_hi) && df_is_zero_bits(v))) {
    a_hi = NAN;
    a_lo = 0.0f;
    a_exp = 0;
    return;
  }
  if (df_is_zero_bits(v) || df_is_zero_bits(w_hi)) {
    return;
  }
  int e_v = 0;
  const float m_v = df_unpack_finite_f32(v, e_v);
  float t_hi = w_hi;
  float t_lo = w_lo;
  int t_exp = w_exp;
  df_exp_mul_df(t_hi, t_lo, t_exp, m_v, 0.0f, e_v);
  df_exp_add(a_hi, a_lo, a_exp, t_hi, t_lo, t_exp);
}

inline void df_exp_inv(
    float a_hi,
    float a_lo,
    int a_exp,
    thread float& inv_hi,
    thread float& inv_lo,
    thread int& inv_exp) {
  const float q1 = 1.0f / a_hi;
  const float2 p = df_two_prod(q1, a_hi);
  const float rem = ((1.0f - p.x) - p.y) - q1 * a_lo;
  inv_hi = q1;
  inv_lo = rem * q1;
  inv_exp = -a_exp;
  df_exp_norm(inv_hi, inv_lo, inv_exp);
}

// 48-bit accuracy exp(x.x + x.y) = (hi + lo) * 2^exp2_k with hi in [0.5, 1) (or 0 / inf / NaN).
inline void df_exp_scaled(
    float2 x,
    thread float& hi,
    thread float& lo,
    thread int& exp2_k) {
  if (df_is_nan_bits(x.x) || df_is_nan_bits(x.y)) {
    hi = NAN;
    lo = 0.0f;
    exp2_k = 0;
    return;
  }
  if (df_is_zero_bits(x.x) && df_is_zero_bits(x.y)) {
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
  const int k = int(rint(x.x * LOG2E));
  const float fk = float(k);
  constexpr float LN2_HI = 6.931471825e-01f;
  constexpr float LN2_MID = -1.904654212e-09f;
  constexpr float LN2_LO = -8.783183739e-17f;
  float r_hi = x.x;
  float r_lo = x.y;
  const float2 p1 = df_two_prod(fk, LN2_HI);
  df_add_df(r_hi, r_lo, -p1.x, -p1.y);
  const float2 p2 = df_two_prod(fk, LN2_MID);
  df_add_df(r_hi, r_lo, -p2.x, -p2.y);
  df_add_df(r_hi, r_lo, -(fk * LN2_LO), 0.0f);

  float e_hi = 1.0f;
  float e_lo = 0.0f;
  if (fabs(r_hi) < 1e-16f) {
    df_add_df(e_hi, e_lo, r_hi, r_lo);
  } else {
    float p_hi = 1.605904437e-10f;
    float p_lo = -5.352526512e-18f;
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 2.087675588e-09f, 1.108283915e-16f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 2.505210794e-08f, 4.417623045e-16f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 2.755731998e-07f, -7.575112209e-15f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 2.755731884e-06f, 3.793571224e-14f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 2.480158764e-05f, -3.406996094e-13f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 1.984127011e-04f, -2.725596875e-12f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 1.388888923e-03f, -3.363109444e-11f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 8.333333768e-03f, -4.346172033e-10f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 4.166666791e-02f, -1.241763470e-09f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 1.666666716e-01f, -4.967053879e-09f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 5.000000000e-01f, 0.0f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(p_hi, p_lo, 1.0f, 0.0f);
    df_mul_df(p_hi, p_lo, r_hi, r_lo);
    df_add_df(e_hi, e_lo, p_hi, p_lo);
  }
  exp2_k = k;
  df_exp_norm(e_hi, e_lo, exp2_k);
  hi = e_hi;
  lo = e_lo;
}

// Exact 320-bit fixed-point ln(2) = floor(ln(2) * 2^320), little-endian limbs ([0]=2^-320 .. [9]=2^-32).
constant uint DF_LN2_320[10] = {
    0x6DEBAC98u, 0xE7B87620u, 0x8BAAFA2Bu, 0x8A0D175Bu, 0x7298B62Du,
    0x40F34326u, 0x03F2F6AFu, 0xC9E3B398u, 0xD1CF79ABu, 0xB17217F7u,
};

inline void df_fp320_mul_11x10(
    const thread uint a[11],
    const thread uint b[10],
    thread uint out[11]) {
  ulong prod[22] = {};
  for (int i = 0; i < 11; ++i) {
    const uint ai = a[i];
    if (ai == 0u) {
      continue;
    }
    for (int j = 0; j < 10; ++j) {
      const ulong p = ulong(ai) * ulong(b[j]);
      prod[i + j] += p & 0xFFFFFFFFUL;
      prod[i + j + 1] += p >> 32;
    }
  }
  ulong carry = 0UL;
  for (int k = 0; k < 21; ++k) {
    const ulong s = prod[k] + carry;
    prod[k] = s & 0xFFFFFFFFUL;
    carry = s >> 32;
  }
  carry = (prod[9] >> 31) & 1UL;
  for (int i = 0; i < 11; ++i) {
    const ulong s = prod[i + 10] + carry;
    out[i] = uint(s & 0xFFFFFFFFUL);
    carry = s >> 32;
  }
}

inline void df_fp320_mul_11x11(
    const thread uint a[11],
    const thread uint b[11],
    thread uint out[11]) {
  ulong prod[23] = {};
  for (int i = 0; i < 11; ++i) {
    const uint ai = a[i];
    if (ai == 0u) {
      continue;
    }
    for (int j = 0; j < 11; ++j) {
      const ulong p = ulong(ai) * ulong(b[j]);
      prod[i + j] += p & 0xFFFFFFFFUL;
      prod[i + j + 1] += p >> 32;
    }
  }
  ulong carry = 0UL;
  for (int k = 0; k < 22; ++k) {
    const ulong s = prod[k] + carry;
    prod[k] = s & 0xFFFFFFFFUL;
    carry = s >> 32;
  }
  carry = (prod[9] >> 31) & 1UL;
  for (int i = 0; i < 11; ++i) {
    const ulong s = prod[i + 10] + carry;
    out[i] = uint(s & 0xFFFFFFFFUL);
    carry = s >> 32;
  }
}

inline void df_fp320_div_11_u32(thread uint a[11], uint d) {
  ulong rem = 0UL;
  for (int i = 10; i >= 0; --i) {
    const ulong cur = (rem << 32) | ulong(a[i]);
    a[i] = uint(cur / ulong(d));
    rem = cur % ulong(d);
  }
}

inline bool df_fp320_ge_11(const thread uint a[11], const thread uint b[11]) {
  for (int i = 10; i >= 0; --i) {
    if (a[i] != b[i]) {
      return a[i] > b[i];
    }
  }
  return true;
}

inline void df_fp320_mul_ln2(uint k, thread uint out[11]) {
  ulong carry = 0UL;
  for (int i = 0; i < 10; ++i) {
    const ulong s = ulong(DF_LN2_320[i]) * ulong(k) + carry;
    out[i] = uint(s & 0xFFFFFFFFUL);
    carry = s >> 32;
  }
  out[10] = uint(carry);
}

inline void df_fp320_sub_11(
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
inline void df_fp320_exp_neg(const thread uint x[11], thread uint ws[12]) {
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
  const float x_approx = float(x[10]) + ldexp(float(x[9]), -32);
  const int k_est = int(floor(x_approx * 1.4426950408889634f)) + 1;
  uint k = uint(clamp(k_est, 1, 370));
  uint kl[11];
  df_fp320_mul_ln2(k, kl);
  while (!df_fp320_ge_11(kl, x)) {
    k += 1u;
    df_fp320_mul_ln2(k, kl);
  }
  uint t[11];
  df_fp320_sub_11(kl, x, t);
  uint ln2_11[11];
  for (int i = 0; i < 10; ++i) {
    ln2_11[i] = DF_LN2_320[i];
  }
  ln2_11[10] = 0u;
  while (k > 0u && df_fp320_ge_11(t, ln2_11)) {
    k -= 1u;
    df_fp320_sub_11(t, ln2_11, t);
  }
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
    df_fp320_mul_11x10(acc, u, tmp);
    df_fp320_div_11_u32(tmp, n);
    tmp[10] += 1u;
    for (int i = 0; i < 11; ++i) {
      acc[i] = tmp[i];
    }
  }
  for (int s = 0; s < 6; ++s) {
    uint tmp[11];
    df_fp320_mul_11x11(acc, acc, tmp);
    for (int i = 0; i < 11; ++i) {
      acc[i] = tmp[i];
    }
  }
  for (int i = 0; i < 11; ++i) {
    const uint wi = acc[i];
    if (wi == 0u) {
      continue;
    }
    const int rel = 32 * i + 32 - int(k);
    if (rel + 32 <= 0) {
      continue;
    }
    if (rel < 0) {
      ws[0] |= wi >> uint(-rel);
      continue;
    }
    const int idx = rel >> 5;
    const uint sh = uint(rel & 31);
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
inline bool df_kulisch_exp_neg_diff(
    DfKulisch dot_k,
    DfKulisch max_k,
    float ms_abs,
    int es,
    thread uint ws[12]) {
  if (dot_k.kind != DF_KULISCH_FINITE || max_k.kind != DF_KULISCH_FINITE) {
    return false;
  }
  if (df_is_zero_bits(ms_abs)) {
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
  const long top_d =
      long(as_type<int>(max_k.limbs[18])) - long(as_type<int>(dot_k.limbs[18])) - borrow;
  if (top_d < 0L) {
    for (int i = 0; i < 11; ++i) {
      ws[i] = 0u;
    }
    ws[11] = 1u;
    return true;
  }
  u[18] = uint(ulong(top_d));
  const uint m24 = (as_type<uint>(ms_abs) & 0x7FFFFFu) | 0x800000u;
  ulong d_acc[11] = {};
  for (int i = 0; i < 19; ++i) {
    const uint ui = u[i];
    if (ui == 0u) {
      continue;
    }
    ulong p = ulong(ui) * ulong(m24);
    int rel = 32 * i + es - 24;
    const int top_bit = 63 - int(clz(p));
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
    const int wi = rel >> 5;
    const uint sh = uint(rel & 31);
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
    const ulong s = d_acc[i] + carry;
    x[i] = uint(s & 0xFFFFFFFFUL);
    carry = s >> 32;
  }
  const ulong top_x = d_acc[10] + carry;
  if (top_x >= 256UL) {
    return false;
  }
  x[10] = uint(top_x);
  df_fp320_exp_neg(x, ws);
  return true;
}

struct DfPvKulisch {
  long limbs[14];
};

inline DfPvKulisch df_pv_kulisch_zero() {
  DfPvKulisch acc;
  for (int i = 0; i < 14; ++i) {
    acc.limbs[i] = 0L;
  }
  return acc;
}

inline void df_pv_kulisch_add_int8(
    thread DfPvKulisch& acc,
    const thread uint ws[12],
    int v) {
  if (v == 0) {
    return;
  }
  const long lv = long(v);
  for (int i = 0; i < 12; ++i) {
    const uint wi = ws[i];
    if (wi == 0u) {
      continue;
    }
    const long p = lv * long(ulong(wi));
    const long lo = p & 0xFFFFFFFFL;
    acc.limbs[i] += lo;
    acc.limbs[i + 1] += (p - lo) >> 32;
  }
}

inline void df_pv_kulisch_to_exp_df(
    DfPvKulisch acc,
    thread float& out_hi,
    thread float& out_lo,
    thread int& out_exp) {
  long carry = 0L;
  uint mag[14];
  for (int i = 0; i < 13; ++i) {
    const long v = acc.limbs[i] + carry;
    const long lo = v & 0xFFFFFFFFL;
    mag[i] = uint(ulong(lo));
    carry = (v - lo) >> 32;
  }
  const long top_signed = acc.limbs[13] + carry;
  const bool neg = top_signed < 0L;
  mag[13] = uint(ulong(top_signed) & 0xFFFFFFFFUL);
  if (neg) {
    uint c = 1u;
    for (int i = 0; i < 14; ++i) {
      const uint inv = ~mag[i];
      const uint s = inv + c;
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
  const uint lz = clz(mag[top]);
  const int msb = top * 32 + int(31u - lz);
  const uint w0 = mag[top];
  const uint w1 = (top >= 1) ? mag[top - 1] : 0u;
  const uint w2 = (top >= 2) ? mag[top - 2] : 0u;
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
  const uint hi24 = uint(mant48 >> 24);
  const uint lo24 = uint(mant48 & 0xFFFFFFul);
  float hi_f = ldexp(float(hi24), -24);
  float lo_f = ldexp(float(lo24), -48);
  if (neg) {
    hi_f = -hi_f;
    lo_f = -lo_f;
  }
  df_exp_norm(hi_f, lo_f, exp_val);
  out_hi = hi_f;
  out_lo = lo_f;
  out_exp = exp_val;
}

inline DfScore safe_qk_dot_df(
    const device half* qrow_raw,
    const device float* ks,
    const device int8_t* krow,
    float scale) {
  const bool s_nan = df_is_nan_bits(scale);
  const bool s_inf = df_is_inf_bits(scale);
  int es = 0;
  const float ms = (!s_nan && !s_inf && !df_is_zero_bits(scale))
      ? df_unpack_finite_f32(scale, es)
      : 0.0f;
  bool has_nan = false;
  bool has_pinf = false;
  bool has_ninf = false;
  bool has_fin = false;
  long acc[19] = {};
  for (int d = 0; d < D; ++d) {
    const float qv = float(qrow_raw[d]);
    const float ksd = ks[d];
    const int ki = int(krow[d]);
    const bool c_nan = s_nan || df_is_nan_bits(ksd) || df_is_nan_bits(qv);
    const bool c_inf = s_inf || df_is_inf_bits(ksd) || df_is_inf_bits(qv);
    const bool c_zero =
        df_is_zero_bits(scale) || df_is_zero_bits(ksd) || df_is_zero_bits(qv) || (ki == 0);
    if (c_nan || (c_inf && c_zero)) {
      has_nan = true;
    } else if (c_inf) {
      const uint sign = (as_type<uint>(scale) ^ as_type<uint>(ksd)
                         ^ as_type<uint>(qv) ^ ((ki < 0) ? 0x80000000u : 0u))
          & 0x80000000u;
      if (sign != 0u) {
        has_ninf = true;
      } else {
        has_pinf = true;
      }
    } else if (!c_zero) {
      df_kulisch_add_term(acc, qv, ksd, ki);
      has_fin = true;
    }
  }
  if (has_nan || (has_pinf && has_ninf)) {
    return df_score_nan();
  }
  if (has_pinf) {
    return df_score_pos_inf();
  }
  if (has_ninf) {
    return df_score_neg_inf();
  }
  if (!has_fin) {
    return df_score_from_f32(0.0f);
  }
  return df_kulisch_finalize(acc, ms, es);
}

inline DfScore simd_safe_qk_dot_df(
    const device half* qrow_raw,
    const device float* ks,
    const device int8_t* krow,
    float scale,
    uint lane) {
  constexpr int E = D / 32;
  const bool s_nan = df_is_nan_bits(scale);
  const bool s_inf = df_is_inf_bits(scale);
  int es = 0;
  const float ms = (!s_nan && !s_inf && !df_is_zero_bits(scale))
      ? df_unpack_finite_f32(scale, es)
      : 0.0f;
  bool l_nan = false;
  bool l_pinf = false;
  bool l_ninf = false;
  bool l_fin = false;
  long acc[19] = {};
  for (int j = 0; j < E; ++j) {
    const uint d = lane * E + j;
    const float qv = float(qrow_raw[d]);
    const float ksd = ks[d];
    const int ki = int(krow[d]);
    const bool c_nan = s_nan || df_is_nan_bits(ksd) || df_is_nan_bits(qv);
    const bool c_inf = s_inf || df_is_inf_bits(ksd) || df_is_inf_bits(qv);
    const bool c_zero =
        df_is_zero_bits(scale) || df_is_zero_bits(ksd) || df_is_zero_bits(qv) || (ki == 0);
    if (c_nan || (c_inf && c_zero)) {
      l_nan = true;
    } else if (c_inf) {
      const uint sign = (as_type<uint>(scale) ^ as_type<uint>(ksd)
                         ^ as_type<uint>(qv) ^ ((ki < 0) ? 0x80000000u : 0u))
          & 0x80000000u;
      if (sign != 0u) {
        l_ninf = true;
      } else {
        l_pinf = true;
      }
    } else if (!c_zero) {
      df_kulisch_add_term(acc, qv, ksd, ki);
      l_fin = true;
    }
  }
  const bool g_nan = simd_any(l_nan);
  const bool g_pinf = simd_any(l_pinf);
  const bool g_ninf = simd_any(l_ninf);
  const bool g_fin = simd_any(l_fin);
  if (g_nan || (g_pinf && g_ninf)) {
    return df_score_nan();
  }
  if (g_pinf) {
    return df_score_pos_inf();
  }
  if (g_ninf) {
    return df_score_neg_inf();
  }
  if (!g_fin) {
    return df_score_from_f32(0.0f);
  }
  for (int i = 0; i < 19; ++i) {
    acc[i] = df_simd_sum_long(acc[i]);
  }
  return df_kulisch_finalize(acc, ms, es);
}

inline DfKulisch simd_safe_qk_dot_kulisch(
    const device half* qrow_raw,
    const device float* ks,
    const device int8_t* krow,
    float scale,
    uint lane) {
  constexpr int E = D / 32;
  const bool s_nan = df_is_nan_bits(scale);
  const bool s_inf = df_is_inf_bits(scale);
  const bool s_neg = (as_type<uint>(scale) & 0x80000000u) != 0u;
  bool l_nan = false;
  bool l_pinf = false;
  bool l_ninf = false;
  bool l_fin = false;
  long acc[19] = {};
  for (int j = 0; j < E; ++j) {
    const uint d = lane * E + j;
    const float qv = float(qrow_raw[d]);
    const float ksd = ks[d];
    const int ki = int(krow[d]);
    const bool c_nan = s_nan || df_is_nan_bits(ksd) || df_is_nan_bits(qv);
    const bool c_inf = s_inf || df_is_inf_bits(ksd) || df_is_inf_bits(qv);
    const bool c_zero =
        df_is_zero_bits(scale) || df_is_zero_bits(ksd) || df_is_zero_bits(qv) || (ki == 0);
    if (c_nan || (c_inf && c_zero)) {
      l_nan = true;
    } else if (c_inf) {
      const uint sign = (as_type<uint>(scale) ^ as_type<uint>(ksd)
                         ^ as_type<uint>(qv) ^ ((ki < 0) ? 0x80000000u : 0u))
          & 0x80000000u;
      if (sign != 0u) {
        l_ninf = true;
      } else {
        l_pinf = true;
      }
    } else if (!c_zero) {
      df_kulisch_add_term(acc, qv, ksd, ki);
      l_fin = true;
    }
  }
  const bool g_nan = simd_any(l_nan);
  const bool g_pinf = simd_any(l_pinf);
  const bool g_ninf = simd_any(l_ninf);
  const bool g_fin = simd_any(l_fin);
  if (g_nan || (g_pinf && g_ninf)) {
    return df_kulisch_nan();
  }
  if (g_pinf) {
    return df_kulisch_pos_inf();
  }
  if (g_ninf) {
    return df_kulisch_neg_inf();
  }
  if (!g_fin) {
    return df_kulisch_zero();
  }
  for (int i = 0; i < 19; ++i) {
    acc[i] = df_simd_sum_long(acc[i]);
  }
  return df_kulisch_from_acc(acc, s_neg);
}
}  // namespace

struct Int8DecodeNaxParams {
  int nq;
  int table_width;
  int partitions;
  int scatter_inplace;
  int conditional_overlay;
  float scale;
  int record_pv_stats;
};

struct Int8PrefillNaxParams {
  int nq;
  int nq_pad;
  int table_width;
  int scatter_inplace;
  int conditional_overlay;
  float scale;
  int record_pv_stats;
};

// =========================================================================
// Byte copy helper for aligning lazy unaligned input views to 16B on GPU.
// =========================================================================
kernel void ort_mlx_copy_bytes(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ulong& nbytes [[buffer(2)]],
    uint idx [[thread_position_in_grid]],
    uint grid [[threads_per_grid]]) {
  for (ulong i = ulong(idx); i < nbytes; i += ulong(grid)) {
    dst[i] = src[i];
  }
}

// =========================================================================
// GPU KV Scatter: copy new_key/new_value [nq, 4, 256] directly into paged
// keys/values [num_blocks, 256, 4, 256] via block_table on GPU using 16B uint4.
// =========================================================================
kernel void ort_mlx_int8_scatter_kv(
    device int8_t* keys [[buffer(0)]],
    device int8_t* values [[buffer(1)]],
    const device int* table [[buffer(2)]],
    const device int8_t* new_key [[buffer(3)]],
    const device int8_t* new_value [[buffer(4)]],
    const constant int* position [[buffer(5)]],
    constant int& nq [[buffer(6)]],
    constant int& table_width [[buffer(7)]],
    uint idx [[thread_position_in_grid]]) {
  constexpr int VECS_PER_ROW = (KV * D) / 16;  // 1024 / 16 = 64
  const int r = int(idx) / VECS_PER_ROW;
  if (r >= nq) return;
  const int v = int(idx) % VECS_PER_ROW;
  const int past = position[0];
  const device int* row_table = table + size_t(position[1]) * table_width;
  const int tok = past + r;
  const size_t dst_row = size_t(row_table[tok / PAGE]) * PAGE + size_t(tok % PAGE);
  reinterpret_cast<device uint4*>(keys + dst_row * (KV * D))[v] =
      reinterpret_cast<const device uint4*>(new_key + size_t(r) * (KV * D))[v];
  reinterpret_cast<device uint4*>(values + dst_row * (KV * D))[v] =
      reinterpret_cast<const device uint4*>(new_value + size_t(r) * (KV * D))[v];
}

// =========================================================================
// DECODE (NQ in [1..8]): Prescale Q [24, NQ, 256] -> [4, 48, 256] + [4, 48]
// Row mapping inside each KV head kh: r = g * 8 + q_idx (g in 0..5, q_idx in 0..7)
// Rows with q_idx >= nq are zero-padded so M=48 NAX tile stays constant.
// Normalizes each row by its FP32 amax into [-1, 1] half and stores the
// FP32 row multiplier amax * scale (natural-log units) in query_row_scale,
// or -1.0f to request overflow-safe FP32 QK evaluation.
// =========================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_dec_prescale_q(
    const device half* query [[buffer(0)]],
    const device float* key_scales [[buffer(1)]],
    const device float* value_scales [[buffer(2)]],
    device half* query_scaled [[buffer(3)]],
    device float* query_row_scale [[buffer(4)]],
    device uchar* need_exact_row [[buffer(5)]],
    constant Int8DecodeNaxParams& params [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int kh = int(gid.x);
  const int r = int(gid.y) * 8 + int(simd);
  if (r >= 48) return;
  const int row_all = kh * 48 + r;
  const int g = r / 8;
  const int q_idx = r % 8;
  constexpr size_t plane_stride = size_t(KV) * 48 * D;
  device half* out0 = query_scaled + size_t(row_all) * D;
  device half* out1 = out0 + plane_stride;
  device half* out2 = out1 + plane_stride;
  if (q_idx >= params.nq) {
    if (lane == 0) query_row_scale[row_all] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      out0[int(lane) + i * 32] = half(0);
      out1[int(lane) + i * 32] = half(0);
      out2[int(lane) + i * 32] = half(0);
    }
    return;
  }
  const int h = kh * G + g;
  const int channel = kh * D;
  const device half* qrow = query + (size_t(h) * params.nq + q_idx) * D;
  float vx[8];
  float vy[8];
  float amax = 0.0f;
  float l1_prod = 0.0f;
  float max_vs = 0.0f;
  bool local_bad = false;
  bool local_nonfin_vs = false;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = int(lane) + i * 32;
    const float qv = float(qrow[d]);
    const float ks = key_scales[channel + d];
    const float2 vp = df_two_prod(qv, ks);
    const float prod = vp.x;
    vx[i] = vp.x;
    vy[i] = vp.y;
    if (df_is_nan_bits(qv) || df_is_inf_bits(qv) || df_is_subnormal_bits(qv)
        || df_is_nan_bits(ks) || df_is_inf_bits(ks) || df_is_subnormal_bits(ks)
        || df_is_nan_bits(prod) || df_is_inf_bits(prod) || df_is_subnormal_bits(prod)
        || df_is_nan_bits(vp.y) || df_is_inf_bits(vp.y)
        || (!df_is_zero_bits(qv) && !df_is_zero_bits(ks)
            && (df_is_zero_bits(prod) || fabs(prod) < 1e-35f))) {
      local_bad = true;
    } else {
      const float ap = fabs(prod);
      amax = max(amax, ap);
      l1_prod += ap;
    }
    const float vs = value_scales[channel + d];
    if (!isfinite(vs) || df_is_subnormal_bits(vs)
        || (!df_is_zero_bits(vs) && fabs(vs) < 1e-30f)) {
      local_nonfin_vs = true;
    } else {
      max_vs = max(max_vs, fabs(vs));
    }
  }
  const bool any_bad = simd_any(local_bad) || !isfinite(params.scale)
      || df_is_subnormal_bits(params.scale);
  const bool nonfin_vs = simd_any(local_nonfin_vs);
  amax = simd_max(amax);
  max_vs = simd_max(max_vs);
  const bool valid = (!any_bad && amax > 0.0f && isfinite(amax));
  int e_hi = 0;
  if (valid) {
    (void)df_unpack_finite_f32(amax, e_hi);
  }
  // Exact 3-term radix-512 integer decomposition in [-256, +256]: each NAX
  // half*int8 -> float dot product over D=256 has |sum| <= 256*256*128 = 2^23
  // (< 2^24 exact FP32 integer bound), eliminating QK rounding and ordering drift.
  const bool exp_ok = valid && (e_hi >= -90) && (e_hi <= 120);
  float tot_err = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = int(lane) + i * 32;
    float i0 = 0.0f;
    float i1 = 0.0f;
    float i2 = 0.0f;
    if (exp_ok) {
      i0 = clamp(rint(df_safe_ldexp(vx[i], 8 - e_hi)), -256.0f, 256.0f);
      float r1_hi = vx[i];
      float r1_lo = vy[i];
      df_add_df(r1_hi, r1_lo, -df_safe_ldexp(i0, e_hi - 8), 0.0f);
      i1 = clamp(
          rint(df_safe_ldexp(r1_hi, 17 - e_hi) + df_safe_ldexp(r1_lo, 17 - e_hi)),
          -256.0f,
          256.0f);
      float r2_hi = r1_hi;
      float r2_lo = r1_lo;
      df_add_df(r2_hi, r2_lo, -df_safe_ldexp(i1, e_hi - 17), 0.0f);
      i2 = clamp(
          rint(df_safe_ldexp(r2_hi, 26 - e_hi) + df_safe_ldexp(r2_lo, 26 - e_hi)),
          -256.0f,
          256.0f);
      float r3_hi = r2_hi;
      float r3_lo = r2_lo;
      df_add_df(r3_hi, r3_lo, -df_safe_ldexp(i2, e_hi - 26), 0.0f);
      tot_err += fabs(r3_hi) + fabs(r3_lo);
    }
    out0[d] = half(i0);
    out1[d] = half(i1);
    out2[d] = half(i2);
  }
  const float row_scale = exp_ok ? df_safe_ldexp(params.scale, e_hi - 26) : 0.0f;
  const float s_abs = 128.0f * fabs(params.scale);
  const float l1_score_bound = s_abs * simd_sum(l1_prod);
  const float tot_score_bound =
      s_abs * simd_sum(tot_err) + l1_score_bound * (1.0f / 17592186044416.0f);
  const bool qk_err_too_large = !isfinite(l1_score_bound) || (l1_score_bound > 1e20f) ||
      !isfinite(tot_score_bound) || (tot_score_bound > 0.001f) ||
      (tot_score_bound > 0.0f &&
       (max_vs > 1e35f || (tot_score_bound * 128.0f * max_vs) > 0.001f));
  const bool need_fp32_qk = any_bad ||
      (valid && (!exp_ok || qk_err_too_large || nonfin_vs || !(params.scale > 0.0f) ||
                 !isfinite(row_scale) || df_is_subnormal_bits(row_scale) ||
                 fabs(row_scale) < 1e-24f || fabs(row_scale) > 1e20f));
  if (lane == 0) {
    query_row_scale[row_all] = need_fp32_qk ? -1.0f : row_scale;
    if (params.conditional_overlay != 0) {
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(q_idx)] =
          (need_fp32_qk || nonfin_vs || max_vs > 1.0f) ? uchar(1) : uchar(0);
    }
  }
}

// =========================================================================
// DECODE (NQ in [1..8]): Metal 4.0 MPP NAX dec_8sg_128
// 8 simdgroups, BK=64, 24 KiB union double-float score / prob, exact 3-term
// integer NAX QK -> DfScore softmax.
// Reads live past = position[0] and batch_row = position[1] directly on GPU.
// =========================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_dec_nax_8sg_128(
    const device half* query_scaled [[buffer(0)]],
    const device float* query_row_scale [[buffer(1)]],
    const device int8_t* keys [[buffer(2)]],
    const device int8_t* values [[buffer(3)]],
    const device int* table [[buffer(4)]],
    const device int8_t* new_key [[buffer(5)]],
    const device int8_t* new_value [[buffer(6)]],
    const constant int* position [[buffer(7)]],
    device float* output [[buffer(8)]],
    device float* partial_sums [[buffer(9)]],
    device float* partial_maxima [[buffer(10)]],
    const device half* query [[buffer(11)]],
    const device float* key_scales [[buffer(12)]],
    const device float* value_scales [[buffer(13)]],
    device float* partial_maxima_lo [[buffer(14)]],
    device int* partial_maxima_exp [[buffer(15)]],
    device float* output_lo [[buffer(16)]],
    device float* partial_sums_lo [[buffer(17)]],
    constant Int8DecodeNaxParams& params [[buffer(18)]],
    device uint* pv_stats [[buffer(19)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NSG = 8;
  constexpr int M = 48;
  constexpr int BK = 64;
  constexpr int BKS = BK / 32;
  constexpr size_t plane_stride = size_t(KV) * M * D;
  constexpr auto qk_desc = matmul2d_descriptor(M, BK, D, false, true, false);
  constexpr auto pv_desc = matmul2d_descriptor(M, D, BK, false, false, false);
  matmul2d<qk_desc, execution_simdgroups<NSG>> qk;
  matmul2d<pv_desc, execution_simdgroups<NSG>> pv;

  const int kh = int(gid.x);
  const int partition = int(gid.z);
  const int past = position[0];
  const device int* row_table = table + size_t(position[1]) * params.table_width;
  const int nq = params.nq;
  const int total = past + nq;
  const int channel = kh * D;

  const int total_pages = max(1, (total + PAGE - 1) / PAGE);
  const int pages_per_part = max(1, (total_pages + params.partitions - 1) / params.partitions);
  const int begin = partition * pages_per_part * PAGE;
  const int end = min(begin + pages_per_part * PAGE, total);
  if (begin >= end) {
    if (tid < M) {
      const int g = int(tid) / 8;
      const int q_idx = int(tid) % 8;
      if (q_idx < nq) {
        const int h = kh * G + g;
        const size_t idx = size_t(h * nq + q_idx) * params.partitions + partition;
        partial_sums[idx] = 0.0f;
        partial_sums_lo[idx] = 0.0f;
        partial_maxima[idx] = -INFINITY;
        partial_maxima_lo[idx] = 0.0f;
        partial_maxima_exp[idx] = 0;
      }
    }
    for (int r = 0; r < M; ++r) {
      const int g = r / 8;
      const int q_idx = r % 8;
      if (q_idx < nq) {
        const int h = kh * G + g;
        const size_t idx = size_t(h * nq + q_idx) * params.partitions + partition;
        output[idx * D + int(tid)] = 0.0f;
        output_lo[idx * D + int(tid)] = 0.0f;
      }
    }
    if (params.record_pv_stats != 0 && tid == 0) {
      const size_t st = size_t(kh * params.partitions + partition) * 3;
      pv_stats[st + 0] = 0u;
      pv_stats[st + 1] = 0u;
      pv_stats[st + 2] = 0u;
    }
    return;
  }

  alignas(16) threadgroup union {
    struct {
      float hi[M * BK];
      float lo[M * BK];
    } score;
    struct {
      float hi[M * BK];
      float lo[M * BK];
    } fprob;
    half prob[M * BK * 2];
  } sp_tg;
  threadgroup float q_sc_tg[M];
  threadgroup float carry_tg[M];
  threadgroup float carry_lo_tg[M];
  threadgroup int carry_k_tg[M];
  threadgroup int post_k_tg[M];
  threadgroup float peak_tg[M];
  threadgroup float peak_lo_tg[M];
  threadgroup int peak_exp_tg[M];
  threadgroup float min_pk_tg[M];
  threadgroup float min_pk_lo_tg[M];
  threadgroup int min_pk_exp_tg[M];
  threadgroup float sum_tg[M];
  threadgroup float sum_lo_tg[M];
  threadgroup uchar bias_tg[M];
  threadgroup uchar nan_tg[M];
  threadgroup uchar row_fp32_pv[M];
  threadgroup uint sg_pre_rescale[NSG];
  threadgroup uint sg_post_rescale[NSG];
  threadgroup uint sg_fp32_pv[NSG];

  if (tid < M) {
    q_sc_tg[tid] = query_row_scale[kh * M + int(tid)];
    peak_tg[tid] = -INFINITY;
    peak_lo_tg[tid] = 0.0f;
    peak_exp_tg[tid] = 0;
    min_pk_tg[tid] = INFINITY;
    min_pk_lo_tg[tid] = 0.0f;
    min_pk_exp_tg[tid] = 0;
    sum_tg[tid] = 0.0f;
    sum_lo_tg[tid] = 0.0f;
    bias_tg[tid] = 0;
    nan_tg[tid] = 0;
  }
  const float vs_lane = fabs(value_scales[channel + int(tid)]);
  const bool sg_high_vs = simd_any(!isfinite(vs_lane) || vs_lane > 0.004f);
  if (lane == 0) {
    sg_fp32_pv[simd] = sg_high_vs ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint high_vs_u = 0u;
  #pragma unroll
  for (int s = 0; s < NSG; ++s) {
    high_vs_u |= sg_fp32_pv[s];
  }
  const bool high_vs = (high_vs_u != 0u);

  auto ta0 = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half*>(query_scaled) + kh * M * D,
      dextents<int, 2>(D, M),
      array<int, 2>{1, D});
  auto ta1 = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half*>(query_scaled) + plane_stride + kh * M * D,
      dextents<int, 2>(D, M),
      array<int, 2>{1, D});
  auto ta2 = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half*>(query_scaled) + 2 * plane_stride + kh * M * D,
      dextents<int, 2>(D, M),
      array<int, 2>{1, D});
  auto t_scores_hi = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
      sp_tg.score.hi, dextents<int, 2>(BK, M), array<int, 2>{1, BK});
  auto t_scores_lo = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
      sp_tg.score.lo, dextents<int, 2>(BK, M), array<int, 2>{1, BK});
  auto t_prob = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob, dextents<int, 2>(BK, M), array<int, 2>{1, 2 * BK});
  auto t_prob_lo = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob + BK, dextents<int, 2>(BK, M), array<int, 2>{1, 2 * BK});
  auto dummy_v = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(values),
      dextents<int, 2>(D, BK),
      array<int, 2>{1, KV * D});
  auto out = pv.template get_destination_cooperative_tensor<
      decltype(t_prob), decltype(dummy_v), float>();
  auto out_lo = pv.template get_destination_cooperative_tensor<
      decltype(t_prob), decltype(dummy_v), float>();
  #pragma unroll
  for (uint i = 0; i < out.get_capacity(); ++i) {
    out[i] = 0.0f;
    out_lo[i] = 0.0f;
  }

  uint stat_nax_1pass = 0u;
  uint stat_nax_2pass = 0u;
  uint stat_scalar = 0u;
  for (int pos = begin; pos < end; pos += BK) {
    const bool full = (params.scatter_inplace != 0)
        || ((pos + BK <= past) && ((pos / PAGE) == ((pos + BK - 1) / PAGE)));
    const size_t page_base = full
        ? (size_t(row_table[pos / PAGE]) * PAGE + (pos % PAGE)) * KV * D + channel
        : 0;

    if (full) {
      auto tk = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
          const_cast<device int8_t*>(keys) + page_base,
          dextents<int, 2>(D, BK),
          array<int, 2>{1, KV * D});
      auto p0 = qk.template get_destination_cooperative_tensor<
          decltype(ta0), decltype(tk), float>();
      auto p1 = qk.template get_destination_cooperative_tensor<
          decltype(ta1), decltype(tk), float>();
      qk.run(ta0, tk, p0);
      qk.run(ta1, tk, p1);
      #pragma unroll
      for (uint i = 0; i < p0.get_capacity(); ++i) {
        if (p0.is_valid_element(i)) {
          const float2 s01 = df_two_sum(p0[i] * 262144.0f, p1[i] * 512.0f);
          p0[i] = s01.x;
          p1[i] = s01.y;
        }
      }
      auto p2 = qk.template get_destination_cooperative_tensor<
          decltype(ta2), decltype(tk), float>();
      qk.run(ta2, tk, p2);
      #pragma unroll
      for (uint i = 0; i < p0.get_capacity(); ++i) {
        if (p0.is_valid_element(i)) {
          const float2 d = df_two_sum(p0[i], p1[i] + p2[i]);
          p0[i] = d.x;
          p1[i] = d.y;
        }
      }
      p0.store(t_scores_hi);
      p1.store(t_scores_lo);
    } else {
      for (int r = int(simd); r < M; r += NSG) {
        if (q_sc_tg[r] < 0.0f) continue;
        const int q_idx = r % 8;
        const device half* qrow0 = query_scaled + (kh * M + r) * D;
        const device half* qrow1 = qrow0 + plane_stride;
        const device half* qrow2 = qrow1 + plane_stride;
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          const int tok = pos + col;
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          float acc2 = 0.0f;
          if (q_idx < nq && tok < end) {
            const device int8_t* krow = tok < past
                ? keys + (size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel
                : new_key + size_t(tok - past) * KV * D + channel;
            for (int d = 0; d < D; d += 4) {
              const float4 kv = float4(*reinterpret_cast<const device char4*>(krow + d));
              acc0 += dot(float4(*reinterpret_cast<const device half4*>(qrow0 + d)), kv);
              acc1 += dot(float4(*reinterpret_cast<const device half4*>(qrow1 + d)), kv);
              acc2 += dot(float4(*reinterpret_cast<const device half4*>(qrow2 + d)), kv);
            }
          }
          const float2 s01 = df_two_sum(acc0 * 262144.0f, acc1 * 512.0f);
          const float2 d = df_two_sum(s01.x, s01.y + acc2);
          sp_tg.score.hi[r * BK + col] = d.x;
          sp_tg.score.lo[r * BK + col] = d.y;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool local_pre = false;
    bool local_post = false;
    bool local_fp32_pv = false;
    for (int r = int(simd); r < M; r += NSG) {
      const int g = r / 8;
      const int q_idx = r % 8;
      const int visible = (q_idx < nq) ? (past + q_idx + 1) : 0;
      const bool df_q = (q_sc_tg[r] < 0.0f);
      const float qs = df_q ? 1.0f : q_sc_tg[r];
      const int h = kh * G + g;
      const device half* qrow_raw = query + (size_t(h) * nq + q_idx) * D;
      DfScore s[BKS];
      DfScore lmax = df_score_neg_inf();
      DfScore lmin = df_score_pos_inf();
      bool lane_nan = false;
      #pragma unroll
      for (int b = 0; b < BKS; ++b) {
        const int col = b * 32 + int(lane);
        const int tok = pos + col;
        const bool vis = tok < visible;
        DfScore sv = df_score_neg_inf();
        if (vis) {
          if (df_q) {
            const device int8_t* krow = (params.scatter_inplace != 0 || tok < past)
                ? keys + (size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel
                : new_key + size_t(tok - past) * KV * D + channel;
            sv = safe_qk_dot_df(qrow_raw, key_scales + channel, krow, params.scale);
          } else {
            sv = df_score_from_df_mul(
                sp_tg.score.hi[r * BK + col],
                sp_tg.score.lo[r * BK + col],
                qs);
          }
        }
        s[b] = sv;
        if (vis && (df_score_is_nan(sv) || df_score_is_pos_inf(sv))) {
          lane_nan = true;
        } else if (vis) {
          if (df_score_gt(sv, lmax)) {
            lmax = sv;
          }
          if (df_score_lt(sv, lmin)) {
            lmin = sv;
          }
        }
      }
      const bool row_nan = (nan_tg[r] != 0) || simd_any(lane_nan);
      if (row_nan) {
        if (lane == 0) {
          nan_tg[r] = 1;
          carry_tg[r] = 1.0f;
          carry_k_tg[r] = 0;
          post_k_tg[r] = 0;
          row_fp32_pv[r] = 0;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          sp_tg.prob[r * (2 * BK) + col] = half(0);
          if (high_vs) {
            sp_tg.prob[r * (2 * BK) + BK + col] = half(0);
          }
        }
        continue;
      }
      DfScore row_max = lmax;
      DfScore row_min = lmin;
      df_score_simd_max(row_max);
      df_score_simd_min(row_min);
      const bool has_vis = !df_score_is_neg_inf(row_max);
      const DfScore pk = {peak_tg[r], peak_lo_tg[r], peak_exp_tg[r]};
      const int old_bias = int(bias_tg[r]);
      DfScore min_pk = {min_pk_tg[r], min_pk_lo_tg[r], min_pk_exp_tg[r]};
      if (has_vis && df_score_lt(row_min, min_pk)) {
        min_pk = row_min;
      }
      DfScore true_max = pk;
      if (has_vis && df_score_gt(row_max, true_max)) {
        true_max = row_max;
      }
      int new_bias = old_bias;
      if (has_vis && old_bias == 0 && df_score_is_finite(true_max) && df_score_is_finite(min_pk)
          && df_score_sub_f32(true_max, min_pk) > NAT_SPAN_64) {
        new_bias = 80;
      }
      const float rm_minus_pk = df_score_sub_f32(row_max, pk);
      DfScore new_pk = pk;
      if (has_vis &&
          (df_score_is_neg_inf(pk) || rm_minus_pk > NAT_SHIFT_8 ||
           (new_bias != 0 && df_score_gt(row_max, pk)))) {
        new_pk = row_max;
      }
      float pre = 1.0f;
      float pre_lo = 0.0f;
      int pre_k = 0;
      int post_k = 0;
      int shift_l2_int = 0;
      bool sum_pre_scale = false;
      if (new_bias != 0) {
        shift_l2_int = new_bias;
        if (df_score_is_neg_inf(pk)) {
          pre = 0.0f;
          local_pre = true;
          sum_pre_scale = true;
        } else {
          const float2 d_nat = df_score_sub_df(pk, new_pk);
          const int bias_delta = new_bias - old_bias;
          if (!df_is_zero_bits(d_nat.x) || !df_is_zero_bits(d_nat.y) || bias_delta != 0) {
            if (d_nat.x * LOG2E + float(bias_delta) <= -250.0f) {
              pre = 0.0f;
              pre_lo = 0.0f;
              pre_k = 0;
            } else {
              df_exp_split(d_nat, bias_delta, pre, pre_lo, pre_k);
            }
            local_pre = true;
            sum_pre_scale = true;
          }
        }
      } else if (has_vis && (df_score_is_neg_inf(pk) || rm_minus_pk > NAT_SHIFT_8)) {
        if (df_score_is_neg_inf(pk)) {
          pre = 0.0f;
        } else {
          df_exp_split(df_score_sub_df(pk, row_max), 0, pre, pre_lo, pre_k);
        }
        local_pre = true;
        sum_pre_scale = true;
      } else if (has_vis && df_score_is_finite(pk) && df_score_is_finite(row_max)
                 && df_score_sub_f32(pk, row_max) > NAT_SHIFT_10) {
        const float pk_minus_rm = df_score_sub_f32(pk, row_max);
        const int k = min(64, int(floor(min(pk_minus_rm * LOG2E, 64.0f))));
        post_k = -k;
        shift_l2_int = k;
        local_post = true;
      }
      if (lane == 0) {
        carry_tg[r] = pre;
        carry_lo_tg[r] = pre_lo;
        carry_k_tg[r] = pre_k;
        post_k_tg[r] = post_k;
        peak_tg[r] = new_pk.hi;
        peak_lo_tg[r] = new_pk.lo;
        peak_exp_tg[r] = new_pk.exp;
        min_pk_tg[r] = min_pk.hi;
        min_pk_lo_tg[r] = min_pk.lo;
        min_pk_exp_tg[r] = min_pk.exp;
        bias_tg[r] = uchar(new_bias);
        if (sum_pre_scale) {
          float s_hi = sum_tg[r];
          float s_lo = sum_lo_tg[r];
          df_scale_df_ldexp(s_hi, s_lo, pre, pre_lo, pre_k);
          sum_tg[r] = s_hi;
          sum_lo_tg[r] = s_lo;
        }
      }
      float p_hi_arr[BKS];
      float p_lo_arr[BKS];
      float lsum_hi = 0.0f;
      float lsum_lo = 0.0f;
      bool need_fp32 = (new_bias != 0);
      #pragma unroll
      for (int b = 0; b < BKS; ++b) {
        const int col = b * 32 + int(lane);
        const bool vis = (pos + col) < visible;
        float pv_hi = 0.0f;
        float pv_lo = 0.0f;
        if (vis && has_vis && !df_score_is_neg_inf(s[b])) {
          const float2 d_nat = df_score_sub_df(s[b], new_pk);
          if (d_nat.x > -250.0f) {
            float e_hi = 0.0f;
            float e_lo = 0.0f;
            int e_k = 0;
            df_exp_split(d_nat, shift_l2_int, e_hi, e_lo, e_k);
            pv_hi = df_safe_ldexp(e_hi, e_k);
            pv_lo = df_safe_ldexp(e_lo, e_k);
          }
        }
        p_hi_arr[b] = pv_hi;
        p_lo_arr[b] = pv_lo;
        df_add_df(lsum_hi, lsum_lo, pv_hi, pv_lo);
        if (pv_hi > 0.0f && pv_hi < 6.103515625e-5f) {
          need_fp32 = true;
        }
      }
      const bool r_fp32 = simd_any(need_fp32);
      if (r_fp32) local_fp32_pv = true;
      for (ushort off = 16; off > 0; off >>= 1) {
        const float o_hi = simd_shuffle_down(lsum_hi, off);
        const float o_lo = simd_shuffle_down(lsum_lo, off);
        df_add_df(lsum_hi, lsum_lo, o_hi, o_lo);
      }
      if (lane == 0) {
        float s_hi = sum_tg[r];
        float s_lo = sum_lo_tg[r];
        df_add_df(s_hi, s_lo, df_safe_ldexp(lsum_hi, post_k), df_safe_ldexp(lsum_lo, post_k));
        sum_tg[r] = s_hi;
        sum_lo_tg[r] = s_lo;
        row_fp32_pv[r] = r_fp32 ? uchar(1) : uchar(0);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (r_fp32) {
        #pragma unroll
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          sp_tg.fprob.hi[r * BK + col] = p_hi_arr[b];
          sp_tg.fprob.lo[r * BK + col] = p_lo_arr[b];
        }
      } else {
        #pragma unroll
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          const half p_hi = half(p_hi_arr[b]);
          sp_tg.prob[r * (2 * BK) + col] = p_hi;
          if (high_vs) {
            sp_tg.prob[r * (2 * BK) + BK + col] =
                half(((p_hi_arr[b] - float(p_hi)) + p_lo_arr[b]) * 16384.0f);
          }
        }
      }
    }
    if (lane == 0) {
      sg_pre_rescale[simd] = local_pre ? 1u : 0u;
      sg_post_rescale[simd] = local_post ? 1u : 0u;
      sg_fp32_pv[simd] = local_fp32_pv ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint any_pre = 0u;
    uint any_post = 0u;
    uint any_fp32_pv = 0u;
    #pragma unroll
    for (int s = 0; s < NSG; ++s) {
      any_pre |= sg_pre_rescale[s];
      any_post |= sg_post_rescale[s];
      any_fp32_pv |= sg_fp32_pv[s];
    }
    if (any_pre != 0u) {
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          const int r = out.get_multidimensional_index(i)[1];
          const float sc = carry_tg[r];
          const float sc_lo = carry_lo_tg[r];
          const int ck = carry_k_tg[r];
          if (ck != 0 || sc != 1.0f || sc_lo != 0.0f) {
            float hi = out[i];
            float lo = out_lo[i];
            df_scale_df_ldexp(hi, lo, sc, sc_lo, ck);
            out[i] = hi;
            out_lo[i] = lo;
          }
        }
      }
    }
    if (full && any_fp32_pv == 0u) {
      if (tid == 0) {
        if (high_vs) {
          ++stat_nax_2pass;
        } else {
          ++stat_nax_1pass;
        }
      }
      auto tv = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
          const_cast<device int8_t*>(values) + page_base,
          dextents<int, 2>(D, BK),
          array<int, 2>{1, KV * D});
      auto tile_out = pv.template get_destination_cooperative_tensor<
          decltype(t_prob), decltype(tv), float>();
      pv.run(t_prob, tv, tile_out);
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          float t_val = tile_out[i];
          if (any_post != 0u) {
            const int pk_shift = post_k_tg[out.get_multidimensional_index(i)[1]];
            if (pk_shift != 0) t_val = df_safe_ldexp(t_val, pk_shift);
          }
          float hi = out[i];
          float lo = out_lo[i];
          df_add_df(hi, lo, t_val, 0.0f);
          out[i] = hi;
          out_lo[i] = lo;
        }
      }
      if (high_vs) {
        pv.run(t_prob_lo, tv, tile_out);
        #pragma unroll
        for (uint i = 0; i < out.get_capacity(); ++i) {
          if (out.is_valid_element(i)) {
            const int pk_shift = (any_post != 0u)
                ? post_k_tg[out.get_multidimensional_index(i)[1]]
                : 0;
            const float t_val = (pk_shift != 0)
                ? df_safe_ldexp(tile_out[i], pk_shift - 14)
                : (tile_out[i] * (1.0f / 16384.0f));
            float hi = out[i];
            float lo = out_lo[i];
            df_add_df(hi, lo, t_val, 0.0f);
            out[i] = hi;
            out_lo[i] = lo;
          }
        }
      }
    } else {
      if (tid == 0) {
        ++stat_scalar;
      }
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          auto coord = out.get_multidimensional_index(i);
          const int d = coord[0];
          const int r = coord[1];
          const int q_idx = r % 8;
          if (q_idx < nq) {
            const bool fp32_row = (row_fp32_pv[r] != 0);
            float t_hi = 0.0f;
            float t_lo = 0.0f;
            const int k_lim = min(BK, end - pos);
            for (int k = 0; k < k_lim; ++k) {
              const int tok = pos + k;
              const int8_t v = (params.scatter_inplace != 0 || tok < past)
                  ? values[(size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel + d]
                  : new_value[size_t(tok - past) * KV * D + channel + d];
              const float vf = float(v);
              if (fp32_row) {
                df_add_prod(t_hi, t_lo, sp_tg.fprob.hi[r * BK + k], vf);
                df_add_prod(t_hi, t_lo, sp_tg.fprob.lo[r * BK + k], vf);
              } else {
                df_add_prod(t_hi, t_lo, float(sp_tg.prob[r * (2 * BK) + k]), vf);
                if (high_vs) {
                  df_add_prod(
                      t_hi,
                      t_lo,
                      float(sp_tg.prob[r * (2 * BK) + BK + k]) * (1.0f / 16384.0f),
                      vf);
                }
              }
            }
            if (any_post != 0u) {
              const int pk_shift = post_k_tg[r];
              if (pk_shift != 0) {
                t_hi = df_safe_ldexp(t_hi, pk_shift);
                t_lo = df_safe_ldexp(t_lo, pk_shift);
              }
            }
            float hi = out[i];
            float lo = out_lo[i];
            df_add_df(hi, lo, t_hi, t_lo);
            out[i] = hi;
            out_lo[i] = lo;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (params.record_pv_stats != 0 && tid == 0) {
    const size_t st = size_t(kh * params.partitions + partition) * 3;
    pv_stats[st + 0] = stat_nax_1pass;
    pv_stats[st + 1] = stat_nax_2pass;
    pv_stats[st + 2] = stat_scalar;
  }

  if (tid < M) {
    const int g = int(tid) / 8;
    const int q_idx = int(tid) % 8;
    if (q_idx < nq) {
      const int h = kh * G + g;
      const size_t idx = size_t(h * nq + q_idx) * params.partitions + partition;
      if (nan_tg[tid] != 0) {
        partial_sums[idx] = NAN;
        partial_sums_lo[idx] = 0.0f;
        partial_maxima[idx] = NAN;
        partial_maxima_lo[idx] = 0.0f;
        partial_maxima_exp[idx] = 0;
      } else {
        const bool biased = (bias_tg[tid] != 0);
        partial_sums[idx] = biased ? -sum_tg[tid] : sum_tg[tid];
        partial_sums_lo[idx] = biased ? -sum_lo_tg[tid] : sum_lo_tg[tid];
        partial_maxima[idx] = peak_tg[tid];
        partial_maxima_lo[idx] = peak_lo_tg[tid];
        partial_maxima_exp[idx] = peak_exp_tg[tid];
      }
    }
  }
  #pragma unroll
  for (uint i = 0; i < out.get_capacity(); ++i) {
    if (out.is_valid_element(i)) {
      auto coord = out.get_multidimensional_index(i);
      const int d = coord[0];
      const int r = coord[1];
      const int g = r / 8;
      const int q_idx = r % 8;
      if (q_idx < nq) {
        const int h = kh * G + g;
        const size_t idx = size_t(h * nq + q_idx) * params.partitions + partition;
        if (nan_tg[r] != 0) {
          output[idx * D + d] = NAN;
          output_lo[idx * D + d] = 0.0f;
        } else {
          output[idx * D + d] = out[i];
          output_lo[idx * D + d] = out_lo[i];
        }
      }
    }
  }
}

// =========================================================================
// DECODE: Fast 256-thread, 1-barrier, 100%-coalesced partials reduction
// supporting up to 64 partitions, hoisting value_scales and writing direct
// [row, H, D] layout (eliminating post-attention transpose copy).
// Preserves full 48-bit (partials, partials_lo) and (sums, sums_lo) across
// partition boundaries and applies integer bias shifts strictly in ldexp.
// =========================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_dec_reduce_any(
    const device float* partials [[buffer(0)]],
    const device float* partials_lo [[buffer(1)]],
    const device float* sums [[buffer(2)]],
    const device float* sums_lo [[buffer(3)]],
    const device float* maxima [[buffer(4)]],
    const device float* maxima_lo [[buffer(5)]],
    const device int* maxima_exp [[buffer(6)]],
    const device float* value_scales [[buffer(7)]],
    device half* output [[buffer(8)]],
    constant Int8DecodeNaxParams& params [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = gid.x;
  const uint row = gid.y;
  const int nq = params.nq;
  const int parts = params.partitions;
  const size_t base = (size_t(h) * nq + row) * parts;
  threadgroup float fac_tg[64];
  threadgroup float fac_lo_tg[64];
  threadgroup int k_tot_tg[64];
  threadgroup float diff_true_tg[64];
  threadgroup float sum_tg;
  threadgroup float inv_m_sum_tg;
  threadgroup int e_sum_tg;
  threadgroup uint need_exact_tg;
  threadgroup uint row_nan_tg;

  if (sg == 0) {
    DfScore maximum = df_score_neg_inf();
    bool local_nan = false;
    for (int p = int(lane); p < parts; p += 32) {
      const float raw_sp = sums[base + p];
      const float raw_sp_lo = sums_lo[base + p];
      const DfScore mx = {maxima[base + p], maxima_lo[base + p], maxima_exp[base + p]};
      if (df_is_nan_bits(raw_sp) || df_is_nan_bits(raw_sp_lo)
          || (!df_is_zero_bits(raw_sp) && df_score_is_nan(mx))) {
        local_nan = true;
      } else if (!df_is_zero_bits(raw_sp) && df_score_gt(mx, maximum)) {
        maximum = mx;
      }
    }
    bool any_nan = simd_any(local_nan);
    df_score_simd_max(maximum);
    const bool max_fin = df_score_is_finite(maximum);
    float sum_hi = 0.0f;
    float sum_lo = 0.0f;
    bool local_deep = false;
    for (int p = int(lane); p < parts; p += 32) {
      const float raw_sp = sums[base + p];
      const float raw_sp_lo = sums_lo[base + p];
      const bool p_active = (!any_nan && !df_is_zero_bits(raw_sp));
      const bool p_biased = (raw_sp < 0.0f);
      const float sp_hi = p_biased ? -raw_sp : raw_sp;
      const float sp_lo = p_biased ? -raw_sp_lo : raw_sp_lo;
      const int bias_shift = p_biased ? -80 : 0;
      const DfScore mx = {maxima[base + p], maxima_lo[base + p], maxima_exp[base + p]};
      const float2 d_nat = (p_active && !df_score_is_neg_inf(mx) && max_fin)
          ? df_score_sub_df(mx, maximum)
          : float2(-INFINITY, 0.0f);
      const float dl2_true = d_nat.x * LOG2E;
      diff_true_tg[p] = dl2_true;
      if (p_active && (p_biased || dl2_true < -64.0f)) {
        local_deep = true;
      }
      float fac_hi = 0.0f;
      float fac_lo = 0.0f;
      int k_tot = 0;
      if (p_active && dl2_true > -260.0f) {
        df_exp_split(d_nat, bias_shift, fac_hi, fac_lo, k_tot);
        float t_hi = sp_hi;
        float t_lo = sp_lo;
        df_scale_df_ldexp(t_hi, t_lo, fac_hi, fac_lo, k_tot);
        df_add_df(sum_hi, sum_lo, t_hi, t_lo);
      }
      fac_tg[p] = fac_hi;
      fac_lo_tg[p] = fac_lo;
      k_tot_tg[p] = k_tot;
    }
    const bool any_deep = simd_any(local_deep);
    for (ushort off = 16; off > 0; off >>= 1) {
      const float o_hi = simd_shuffle_down(sum_hi, off);
      const float o_lo = simd_shuffle_down(sum_lo, off);
      df_add_df(sum_hi, sum_lo, o_hi, o_lo);
    }
    sum_hi = simd_broadcast_first(sum_hi);
    sum_lo = simd_broadcast_first(sum_lo);
    const float sum = sum_hi + sum_lo;
    if (!isfinite(sum) || !(sum > 0.0f)) {
      any_nan = true;
    }
    int es = 0;
    const float ms = any_nan ? 0.0f : df_unpack_finite_f32(sum, es);
    const bool exact = any_deep || (abs(es) > 32);
    if (lane == 0) {
      row_nan_tg = any_nan ? 1u : 0u;
      sum_tg = any_nan ? 0.0f : sum;
      inv_m_sum_tg = (!any_nan && ms > 0.0f) ? (1.0f / ms) : 0.0f;
      e_sum_tg = es;
      need_exact_tg = exact ? 1u : 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int d = int(tid);
  const int kh = int(h) / G;
  const float vs = value_scales[kh * D + d];
  if (row_nan_tg != 0u || df_is_nan_bits(vs)) {
    output[(size_t(row) * H + h) * D + d] = half(NAN);
    return;
  }
  if (df_is_inf_bits(vs)) {
    float acc_hi = 0.0f;
    float acc_lo = 0.0f;
    for (int p = 0; p < parts; ++p) {
      const float p_hi = partials[(base + p) * D + d];
      const float p_lo = partials_lo[(base + p) * D + d];
      if (df_is_nan_bits(p_hi) || df_is_nan_bits(p_lo)) {
        output[(size_t(row) * H + h) * D + d] = half(NAN);
        return;
      }
      if (diff_true_tg[p] > -260.0f && (!df_is_zero_bits(p_hi) || !df_is_zero_bits(p_lo))) {
        float t_hi = p_hi;
        float t_lo = p_lo;
        df_scale_df_ldexp(t_hi, t_lo, fac_tg[p], fac_lo_tg[p], k_tot_tg[p] - e_sum_tg);
        df_add_df(acc_hi, acc_lo, t_hi, t_lo);
      }
    }
    output[(size_t(row) * H + h) * D + d] = half((acc_hi + acc_lo) * vs);
    return;
  }
  int e_vs = 0;
  const float m_vs = df_unpack_finite_f32(vs, e_vs);
  if (need_exact_tg == 0u && abs(e_vs) <= 32) {
    float acc_hi = 0.0f;
    float acc_lo = 0.0f;
    for (int p = 0; p < parts; ++p) {
      if (diff_true_tg[p] > -260.0f) {
        const float p_hi = partials[(base + p) * D + d];
        const float p_lo = partials_lo[(base + p) * D + d];
        if (df_is_nan_bits(p_hi) || df_is_nan_bits(p_lo)) {
          output[(size_t(row) * H + h) * D + d] = half(NAN);
          return;
        }
        if (!df_is_zero_bits(p_hi) || !df_is_zero_bits(p_lo)) {
          float t_hi = p_hi;
          float t_lo = p_lo;
          df_scale_df_ldexp(t_hi, t_lo, fac_tg[p], fac_lo_tg[p], k_tot_tg[p]);
          df_add_df(acc_hi, acc_lo, t_hi, t_lo);
        }
      }
    }
    output[(size_t(row) * H + h) * D + d] = half(((acc_hi + acc_lo) / sum_tg) * vs);
  } else {
    float res = 0.0f;
    if (!df_is_zero_bits(m_vs) && !df_is_zero_bits(inv_m_sum_tg)) {
      const int e_sum = e_sum_tg;
      const int e_shift = (e_vs > 0) ? min(e_vs, 80) : 0;
      float acc_hi = 0.0f;
      float acc_lo = 0.0f;
      for (int p = 0; p < parts; ++p) {
        if (diff_true_tg[p] > -260.0f) {
          const float p_hi = partials[(base + p) * D + d];
          const float p_lo = partials_lo[(base + p) * D + d];
          if (df_is_nan_bits(p_hi) || df_is_nan_bits(p_lo)) {
            output[(size_t(row) * H + h) * D + d] = half(NAN);
            return;
          }
          if (!df_is_zero_bits(p_hi) || !df_is_zero_bits(p_lo)) {
            float t_hi = p_hi;
            float t_lo = p_lo;
            df_scale_df_ldexp(
                t_hi, t_lo, fac_tg[p], fac_lo_tg[p], k_tot_tg[p] - e_sum + e_shift);
            df_add_df(acc_hi, acc_lo, t_hi, t_lo);
          }
        }
      }
      res = df_safe_ldexp((acc_hi + acc_lo) * (m_vs * inv_m_sum_tg), e_vs - e_shift);
    }
    output[(size_t(row) * H + h) * D + d] = half(res);
  }
}

// =========================================================================
// PREFILL (NQ > 8): Direct-Paged-INT8 NAX (FP16 Q/P x INT8 K/V)
// Per-row FP32 prescale normalization + FP32 online softmax & PV accum.
// =========================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_pref_prescale_q_gqa6(
    const device half* query [[buffer(0)]],
    const device float* key_scales [[buffer(1)]],
    const device float* value_scales [[buffer(2)]],
    device half* query_scaled [[buffer(3)]],
    device float* query_row_scale [[buffer(4)]],
    device uchar* need_exact_row [[buffer(5)]],
    constant Int8PrefillNaxParams& params [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int h = int(gid.x);
  const int kh = h / G;
  const int g = h % G;
  const int r = int(gid.y) * 8 + int(simd);
  if (r >= params.nq_pad) return;
  const size_t dst_row = size_t(kh) * params.nq_pad * G + size_t(r) * G + g;
  const size_t plane_stride = size_t(KV) * size_t(params.nq_pad) * G * D;
  device half* out0 = query_scaled + dst_row * D;
  device half* out1 = out0 + plane_stride;
  device half* out2 = out1 + plane_stride;
  if (r >= params.nq) {
    if (lane == 0) query_row_scale[dst_row] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      out0[int(lane) + i * 32] = half(0);
      out1[int(lane) + i * 32] = half(0);
      out2[int(lane) + i * 32] = half(0);
    }
    return;
  }
  const int channel = kh * D;
  const device half* qrow = query + (size_t(h) * params.nq + r) * D;
  float vx[8];
  float vy[8];
  float amax = 0.0f;
  float l1_prod = 0.0f;
  float max_vs = 0.0f;
  bool local_bad = false;
  bool local_nonfin_vs = false;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = int(lane) + i * 32;
    const float qv = float(qrow[d]);
    const float ks = key_scales[channel + d];
    const float2 vp = df_two_prod(qv, ks);
    const float prod = vp.x;
    vx[i] = vp.x;
    vy[i] = vp.y;
    if (df_is_nan_bits(qv) || df_is_inf_bits(qv) || df_is_subnormal_bits(qv)
        || df_is_nan_bits(ks) || df_is_inf_bits(ks) || df_is_subnormal_bits(ks)
        || df_is_nan_bits(prod) || df_is_inf_bits(prod) || df_is_subnormal_bits(prod)
        || df_is_nan_bits(vp.y) || df_is_inf_bits(vp.y)
        || (!df_is_zero_bits(qv) && !df_is_zero_bits(ks)
            && (df_is_zero_bits(prod) || fabs(prod) < 1e-35f))) {
      local_bad = true;
    } else {
      const float ap = fabs(prod);
      amax = max(amax, ap);
      l1_prod += ap;
    }
    const float vs = value_scales[channel + d];
    if (!isfinite(vs) || df_is_subnormal_bits(vs)
        || (!df_is_zero_bits(vs) && fabs(vs) < 1e-30f)) {
      local_nonfin_vs = true;
    } else {
      max_vs = max(max_vs, fabs(vs));
    }
  }
  const bool any_bad = simd_any(local_bad) || !isfinite(params.scale)
      || df_is_subnormal_bits(params.scale);
  const bool nonfin_vs = simd_any(local_nonfin_vs);
  amax = simd_max(amax);
  max_vs = simd_max(max_vs);
  const bool valid = (!any_bad && amax > 0.0f && isfinite(amax));
  int e_hi = 0;
  if (valid) {
    (void)df_unpack_finite_f32(amax, e_hi);
  }
  const bool exp_ok = valid && (e_hi >= -90) && (e_hi <= 120);
  float tot_err = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = int(lane) + i * 32;
    float i0 = 0.0f;
    float i1 = 0.0f;
    float i2 = 0.0f;
    if (exp_ok) {
      i0 = clamp(rint(df_safe_ldexp(vx[i], 8 - e_hi)), -256.0f, 256.0f);
      float r1_hi = vx[i];
      float r1_lo = vy[i];
      df_add_df(r1_hi, r1_lo, -df_safe_ldexp(i0, e_hi - 8), 0.0f);
      i1 = clamp(
          rint(df_safe_ldexp(r1_hi, 17 - e_hi) + df_safe_ldexp(r1_lo, 17 - e_hi)),
          -256.0f,
          256.0f);
      float r2_hi = r1_hi;
      float r2_lo = r1_lo;
      df_add_df(r2_hi, r2_lo, -df_safe_ldexp(i1, e_hi - 17), 0.0f);
      i2 = clamp(
          rint(df_safe_ldexp(r2_hi, 26 - e_hi) + df_safe_ldexp(r2_lo, 26 - e_hi)),
          -256.0f,
          256.0f);
      float r3_hi = r2_hi;
      float r3_lo = r2_lo;
      df_add_df(r3_hi, r3_lo, -df_safe_ldexp(i2, e_hi - 26), 0.0f);
      tot_err += fabs(r3_hi) + fabs(r3_lo);
    }
    out0[d] = half(i0);
    out1[d] = half(i1);
    out2[d] = half(i2);
  }
  const float row_scale = exp_ok ? df_safe_ldexp(params.scale, e_hi - 26) : 0.0f;
  const float s_abs = 128.0f * fabs(params.scale);
  const float l1_score_bound = s_abs * simd_sum(l1_prod);
  const float tot_score_bound =
      s_abs * simd_sum(tot_err) + l1_score_bound * (1.0f / 17592186044416.0f);
  const bool qk_err_too_large = !isfinite(l1_score_bound) || (l1_score_bound > 1e20f) ||
      !isfinite(tot_score_bound) || (tot_score_bound > 0.001f) ||
      (tot_score_bound > 0.0f &&
       (max_vs > 1e35f || (tot_score_bound * 128.0f * max_vs) > 0.001f));
  const bool need_fp32_qk = any_bad ||
      (valid && (!exp_ok || qk_err_too_large || nonfin_vs || !(params.scale > 0.0f) ||
                 !isfinite(row_scale) || df_is_subnormal_bits(row_scale) ||
                 fabs(row_scale) < 1e-24f || fabs(row_scale) > 1e20f));
  if (lane == 0) {
    query_row_scale[dst_row] = need_fp32_qk ? -1.0f : row_scale;
    if (params.conditional_overlay != 0) {
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(r)] =
          (need_fp32_qk || nonfin_vs || max_vs > 1.0f) ? uchar(1) : uchar(0);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_pref_thalf_48x128_8sg(
    const device half* query_scaled [[buffer(0)]],
    const device float* query_row_scale [[buffer(1)]],
    const device int8_t* keys [[buffer(2)]],
    const device int8_t* values [[buffer(3)]],
    const device int* table [[buffer(4)]],
    const device int8_t* new_key [[buffer(5)]],
    const device int8_t* new_value [[buffer(6)]],
    const constant int* position [[buffer(7)]],
    const device float* value_scales [[buffer(8)]],
    device half* output [[buffer(9)]],
    const device half* query [[buffer(10)]],
    const device float* key_scales [[buffer(11)]],
    constant Int8PrefillNaxParams& params [[buffer(12)]],
    device uint* pv_stats [[buffer(13)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NSG = 8;
  constexpr int BQ_TOK = 8;
  constexpr int BQ = BQ_TOK * G;
  constexpr int BK = 64;
  constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false);
  constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false);
  matmul2d<qk_desc, execution_simdgroups<NSG>> qk;
  matmul2d<pv_desc, execution_simdgroups<NSG>> pv;

  const int q_blk = int(gid.x);
  const int kh = int(gid.y);
  const int qt_start = q_blk * BQ_TOK;
  if (qt_start >= params.nq) {
    if (params.record_pv_stats != 0 && tid == 0) {
      const size_t st = size_t(q_blk * KV + kh) * 3;
      pv_stats[st + 0] = 0u;
      pv_stats[st + 1] = 0u;
      pv_stats[st + 2] = 0u;
    }
    return;
  }
  const int qt_end = min(qt_start + BQ_TOK, params.nq);
  const int past = position[0];
  const device int* row_table = table + size_t(position[1]) * params.table_width;
  const int total_end = past + qt_end;
  const int channel = kh * D;
  const bool full_q = (qt_start + BQ_TOK <= params.nq);
  const size_t q_row_base = size_t(kh) * params.nq_pad * G + size_t(qt_start) * G;
  const size_t plane_stride = size_t(KV) * size_t(params.nq_pad) * G * D;

  alignas(16) threadgroup union {
    struct {
      float hi[BQ * BK];
      float lo[BQ * BK];
    } score;
    struct {
      float hi[BQ * BK];
      float lo[BQ * BK];
    } fprob;
    half prob[BQ * BK * 2];
  } sp_tg;
  threadgroup float q_sc_tg[BQ];
  threadgroup float carry_tg[BQ];
  threadgroup float carry_lo_tg[BQ];
  threadgroup int carry_k_tg[BQ];
  threadgroup int post_k_tg[BQ];
  threadgroup float peak_tg[BQ];
  threadgroup float peak_lo_tg[BQ];
  threadgroup int peak_exp_tg[BQ];
  threadgroup float min_pk_tg[BQ];
  threadgroup float min_pk_lo_tg[BQ];
  threadgroup int min_pk_exp_tg[BQ];
  threadgroup float sum_tg[BQ];
  threadgroup float sum_lo_tg[BQ];
  threadgroup uchar bias_tg[BQ];
  threadgroup uchar nan_tg[BQ];
  threadgroup uchar row_fp32_pv[BQ];
  threadgroup uint sg_pre_rescale[NSG];
  threadgroup uint sg_post_rescale[NSG];
  threadgroup uint sg_fp32_pv[NSG];

  for (int r = int(tid); r < BQ; r += NSG * 32) {
    q_sc_tg[r] = query_row_scale[q_row_base + r];
    peak_tg[r] = -INFINITY;
    peak_lo_tg[r] = 0.0f;
    peak_exp_tg[r] = 0;
    min_pk_tg[r] = INFINITY;
    min_pk_lo_tg[r] = 0.0f;
    min_pk_exp_tg[r] = 0;
    sum_tg[r] = 0.0f;
    sum_lo_tg[r] = 0.0f;
    bias_tg[r] = 0;
    nan_tg[r] = 0;
  }
  const float vs_lane = fabs(value_scales[channel + int(tid)]);
  const bool sg_high_vs = simd_any(!isfinite(vs_lane) || vs_lane > 0.004f);
  if (lane == 0) {
    sg_fp32_pv[simd] = sg_high_vs ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint high_vs_u = 0u;
  #pragma unroll
  for (int s = 0; s < NSG; ++s) {
    high_vs_u |= sg_fp32_pv[s];
  }
  const bool high_vs = (high_vs_u != 0u);

  auto ta0 = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half*>(query_scaled) + q_row_base * D,
      dextents<int, 2>(D, BQ),
      array<int, 2>{1, D});
  auto ta1 = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half*>(query_scaled) + plane_stride + q_row_base * D,
      dextents<int, 2>(D, BQ),
      array<int, 2>{1, D});
  auto ta2 = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half*>(query_scaled) + 2 * plane_stride + q_row_base * D,
      dextents<int, 2>(D, BQ),
      array<int, 2>{1, D});
  auto t_scores_hi = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
      sp_tg.score.hi, dextents<int, 2>(BK, BQ), array<int, 2>{1, BK});
  auto t_scores_lo = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
      sp_tg.score.lo, dextents<int, 2>(BK, BQ), array<int, 2>{1, BK});
  auto t_prob = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob, dextents<int, 2>(BK, BQ), array<int, 2>{1, 2 * BK});
  auto t_prob_lo = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob + BK, dextents<int, 2>(BK, BQ), array<int, 2>{1, 2 * BK});
  auto dummy_v = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(values),
      dextents<int, 2>(D, BK),
      array<int, 2>{1, KV * D});
  auto out = pv.template get_destination_cooperative_tensor<
      decltype(t_prob), decltype(dummy_v), float>();
  auto out_lo = pv.template get_destination_cooperative_tensor<
      decltype(t_prob), decltype(dummy_v), float>();
  #pragma unroll
  for (uint i = 0; i < out.get_capacity(); ++i) {
    out[i] = 0.0f;
    out_lo[i] = 0.0f;
  }

  uint stat_nax_1pass = 0u;
  uint stat_nax_2pass = 0u;
  uint stat_scalar = 0u;
  for (int pos = 0; pos < total_end; pos += BK) {
    const bool in_past_full = (params.scatter_inplace != 0)
        || ((pos + BK <= past) && ((pos / PAGE) == ((pos + BK - 1) / PAGE)));
    const bool in_new_full = (params.scatter_inplace == 0)
        && (pos >= past) && (pos + BK <= past + params.nq);
    const bool fast_tile = (params.scatter_inplace != 0) || (full_q && (in_past_full || in_new_full));

    const device int8_t* k_ptr = nullptr;
    const device int8_t* v_ptr = nullptr;
    if (in_past_full) {
      const size_t pb = (size_t(row_table[pos / PAGE]) * PAGE + (pos % PAGE)) * KV * D + channel;
      k_ptr = keys + pb;
      v_ptr = values + pb;
    } else if (in_new_full) {
      const size_t nb = size_t(pos - past) * KV * D + channel;
      k_ptr = new_key + nb;
      v_ptr = new_value + nb;
    }

    if (fast_tile) {
      auto tk = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
          const_cast<device int8_t*>(k_ptr),
          dextents<int, 2>(D, BK),
          array<int, 2>{1, KV * D});
      auto p0 = qk.template get_destination_cooperative_tensor<
          decltype(ta0), decltype(tk), float>();
      auto p1 = qk.template get_destination_cooperative_tensor<
          decltype(ta1), decltype(tk), float>();
      qk.run(ta0, tk, p0);
      qk.run(ta1, tk, p1);
      #pragma unroll
      for (uint i = 0; i < p0.get_capacity(); ++i) {
        if (p0.is_valid_element(i)) {
          const float2 s01 = df_two_sum(p0[i] * 262144.0f, p1[i] * 512.0f);
          p0[i] = s01.x;
          p1[i] = s01.y;
        }
      }
      auto p2 = qk.template get_destination_cooperative_tensor<
          decltype(ta2), decltype(tk), float>();
      qk.run(ta2, tk, p2);
      #pragma unroll
      for (uint i = 0; i < p0.get_capacity(); ++i) {
        if (p0.is_valid_element(i)) {
          const float2 d = df_two_sum(p0[i], p1[i] + p2[i]);
          p0[i] = d.x;
          p1[i] = d.y;
        }
      }
      p0.store(t_scores_hi);
      p1.store(t_scores_lo);
    } else {
      for (int r = int(simd); r < BQ; r += NSG) {
        if (q_sc_tg[r] < 0.0f) continue;
        const int qt = qt_start + (r / G);
        const device half* qrow0 = query_scaled + (q_row_base + r) * D;
        const device half* qrow1 = qrow0 + plane_stride;
        const device half* qrow2 = qrow1 + plane_stride;
        for (int col = int(lane); col < BK; col += 32) {
          const int tok = pos + col;
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          float acc2 = 0.0f;
          if (qt < params.nq && tok < total_end) {
            const device int8_t* krow = tok < past
                ? keys + (size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel
                : new_key + size_t(tok - past) * KV * D + channel;
            for (int d = 0; d < D; d += 4) {
              const float4 kv = float4(*reinterpret_cast<const device char4*>(krow + d));
              acc0 += dot(float4(*reinterpret_cast<const device half4*>(qrow0 + d)), kv);
              acc1 += dot(float4(*reinterpret_cast<const device half4*>(qrow1 + d)), kv);
              acc2 += dot(float4(*reinterpret_cast<const device half4*>(qrow2 + d)), kv);
            }
          }
          const float2 s01 = df_two_sum(acc0 * 262144.0f, acc1 * 512.0f);
          const float2 d = df_two_sum(s01.x, s01.y + acc2);
          sp_tg.score.hi[r * BK + col] = d.x;
          sp_tg.score.lo[r * BK + col] = d.y;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool local_pre = false;
    bool local_post = false;
    bool local_fp32_pv = false;
    constexpr int BKS = BK / 32;
    for (int r = int(simd); r < BQ; r += NSG) {
      const int qt = qt_start + (r / G);
      const int g = r % G;
      const int h = kh * G + g;
      const int visible = (qt < params.nq) ? (past + qt + 1) : 0;
      const bool df_q = (q_sc_tg[r] < 0.0f);
      const float qs = df_q ? 1.0f : q_sc_tg[r];
      const device half* qrow_raw = query + (size_t(h) * params.nq + qt) * D;
      DfScore s[BKS];
      DfScore lmax = df_score_neg_inf();
      DfScore lmin = df_score_pos_inf();
      bool lane_nan = false;
      #pragma unroll
      for (int b = 0; b < BKS; ++b) {
        const int col = b * 32 + int(lane);
        const int tok = pos + col;
        const bool vis = tok < visible;
        DfScore sv = df_score_neg_inf();
        if (vis) {
          if (df_q) {
            const device int8_t* krow = (params.scatter_inplace != 0 || tok < past)
                ? keys + (size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel
                : new_key + size_t(tok - past) * KV * D + channel;
            sv = safe_qk_dot_df(qrow_raw, key_scales + channel, krow, params.scale);
          } else {
            sv = df_score_from_df_mul(
                sp_tg.score.hi[r * BK + col],
                sp_tg.score.lo[r * BK + col],
                qs);
          }
        }
        s[b] = sv;
        if (vis && (df_score_is_nan(sv) || df_score_is_pos_inf(sv))) {
          lane_nan = true;
        } else if (vis) {
          if (df_score_gt(sv, lmax)) {
            lmax = sv;
          }
          if (df_score_lt(sv, lmin)) {
            lmin = sv;
          }
        }
      }
      const bool row_nan = (nan_tg[r] != 0) || simd_any(lane_nan);
      if (row_nan) {
        if (lane == 0) {
          nan_tg[r] = 1;
          carry_tg[r] = 1.0f;
          carry_k_tg[r] = 0;
          post_k_tg[r] = 0;
          row_fp32_pv[r] = 0;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          sp_tg.prob[r * (2 * BK) + col] = half(0);
          if (high_vs) {
            sp_tg.prob[r * (2 * BK) + BK + col] = half(0);
          }
        }
        continue;
      }
      DfScore row_max = lmax;
      DfScore row_min = lmin;
      df_score_simd_max(row_max);
      df_score_simd_min(row_min);
      const bool has_vis = !df_score_is_neg_inf(row_max);
      const DfScore pk = {peak_tg[r], peak_lo_tg[r], peak_exp_tg[r]};
      const int old_bias = int(bias_tg[r]);
      DfScore min_pk = {min_pk_tg[r], min_pk_lo_tg[r], min_pk_exp_tg[r]};
      if (has_vis && df_score_lt(row_min, min_pk)) {
        min_pk = row_min;
      }
      DfScore true_max = pk;
      if (has_vis && df_score_gt(row_max, true_max)) {
        true_max = row_max;
      }
      int new_bias = old_bias;
      if (has_vis && old_bias == 0 && df_score_is_finite(true_max) && df_score_is_finite(min_pk)
          && df_score_sub_f32(true_max, min_pk) > NAT_SPAN_64) {
        new_bias = 80;
      }
      const float rm_minus_pk = df_score_sub_f32(row_max, pk);
      DfScore new_pk = pk;
      if (has_vis &&
          (df_score_is_neg_inf(pk) || rm_minus_pk > NAT_SHIFT_8 ||
           (new_bias != 0 && df_score_gt(row_max, pk)))) {
        new_pk = row_max;
      }
      float pre = 1.0f;
      float pre_lo = 0.0f;
      int pre_k = 0;
      int post_k = 0;
      int shift_l2_int = 0;
      bool sum_pre_scale = false;
      if (new_bias != 0) {
        shift_l2_int = new_bias;
        if (df_score_is_neg_inf(pk)) {
          pre = 0.0f;
          local_pre = true;
          sum_pre_scale = true;
        } else {
          const float2 d_nat = df_score_sub_df(pk, new_pk);
          const int bias_delta = new_bias - old_bias;
          if (!df_is_zero_bits(d_nat.x) || !df_is_zero_bits(d_nat.y) || bias_delta != 0) {
            if (d_nat.x * LOG2E + float(bias_delta) <= -250.0f) {
              pre = 0.0f;
              pre_lo = 0.0f;
              pre_k = 0;
            } else {
              df_exp_split(d_nat, bias_delta, pre, pre_lo, pre_k);
            }
            local_pre = true;
            sum_pre_scale = true;
          }
        }
      } else if (has_vis && (df_score_is_neg_inf(pk) || rm_minus_pk > NAT_SHIFT_8)) {
        if (df_score_is_neg_inf(pk)) {
          pre = 0.0f;
        } else {
          df_exp_split(df_score_sub_df(pk, row_max), 0, pre, pre_lo, pre_k);
        }
        local_pre = true;
        sum_pre_scale = true;
      } else if (has_vis && df_score_is_finite(pk) && df_score_is_finite(row_max)
                 && df_score_sub_f32(pk, row_max) > NAT_SHIFT_10) {
        const float pk_minus_rm = df_score_sub_f32(pk, row_max);
        const int k = min(64, int(floor(min(pk_minus_rm * LOG2E, 64.0f))));
        post_k = -k;
        shift_l2_int = k;
        local_post = true;
      }
      if (lane == 0) {
        carry_tg[r] = pre;
        carry_lo_tg[r] = pre_lo;
        carry_k_tg[r] = pre_k;
        post_k_tg[r] = post_k;
        peak_tg[r] = new_pk.hi;
        peak_lo_tg[r] = new_pk.lo;
        peak_exp_tg[r] = new_pk.exp;
        min_pk_tg[r] = min_pk.hi;
        min_pk_lo_tg[r] = min_pk.lo;
        min_pk_exp_tg[r] = min_pk.exp;
        bias_tg[r] = uchar(new_bias);
        if (sum_pre_scale) {
          float s_hi = sum_tg[r];
          float s_lo = sum_lo_tg[r];
          df_scale_df_ldexp(s_hi, s_lo, pre, pre_lo, pre_k);
          sum_tg[r] = s_hi;
          sum_lo_tg[r] = s_lo;
        }
      }
      float p_hi_arr[BKS];
      float p_lo_arr[BKS];
      float lsum_hi = 0.0f;
      float lsum_lo = 0.0f;
      bool need_fp32 = (new_bias != 0);
      #pragma unroll
      for (int b = 0; b < BKS; ++b) {
        const int col = b * 32 + int(lane);
        const bool vis = (pos + col) < visible;
        float pv_hi = 0.0f;
        float pv_lo = 0.0f;
        if (vis && has_vis && !df_score_is_neg_inf(s[b])) {
          const float2 d_nat = df_score_sub_df(s[b], new_pk);
          if (d_nat.x > -250.0f) {
            float e_hi = 0.0f;
            float e_lo = 0.0f;
            int e_k = 0;
            df_exp_split(d_nat, shift_l2_int, e_hi, e_lo, e_k);
            pv_hi = df_safe_ldexp(e_hi, e_k);
            pv_lo = df_safe_ldexp(e_lo, e_k);
          }
        }
        p_hi_arr[b] = pv_hi;
        p_lo_arr[b] = pv_lo;
        df_add_df(lsum_hi, lsum_lo, pv_hi, pv_lo);
        if (pv_hi > 0.0f && pv_hi < 6.103515625e-5f) {
          need_fp32 = true;
        }
      }
      const bool r_fp32 = simd_any(need_fp32);
      if (r_fp32) local_fp32_pv = true;
      for (ushort off = 16; off > 0; off >>= 1) {
        const float o_hi = simd_shuffle_down(lsum_hi, off);
        const float o_lo = simd_shuffle_down(lsum_lo, off);
        df_add_df(lsum_hi, lsum_lo, o_hi, o_lo);
      }
      if (lane == 0) {
        float s_hi = sum_tg[r];
        float s_lo = sum_lo_tg[r];
        df_add_df(s_hi, s_lo, df_safe_ldexp(lsum_hi, post_k), df_safe_ldexp(lsum_lo, post_k));
        sum_tg[r] = s_hi;
        sum_lo_tg[r] = s_lo;
        row_fp32_pv[r] = r_fp32 ? uchar(1) : uchar(0);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (r_fp32) {
        #pragma unroll
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          sp_tg.fprob.hi[r * BK + col] = p_hi_arr[b];
          sp_tg.fprob.lo[r * BK + col] = p_lo_arr[b];
        }
      } else {
        #pragma unroll
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          const half p_hi = half(p_hi_arr[b]);
          sp_tg.prob[r * (2 * BK) + col] = p_hi;
          if (high_vs) {
            sp_tg.prob[r * (2 * BK) + BK + col] =
                half(((p_hi_arr[b] - float(p_hi)) + p_lo_arr[b]) * 16384.0f);
          }
        }
      }
    }
    if (lane == 0) {
      sg_pre_rescale[simd] = local_pre ? 1u : 0u;
      sg_post_rescale[simd] = local_post ? 1u : 0u;
      sg_fp32_pv[simd] = local_fp32_pv ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint any_pre = 0u;
    uint any_post = 0u;
    uint any_fp32_pv = 0u;
    #pragma unroll
    for (int s = 0; s < NSG; ++s) {
      any_pre |= sg_pre_rescale[s];
      any_post |= sg_post_rescale[s];
      any_fp32_pv |= sg_fp32_pv[s];
    }
    if (any_pre != 0u) {
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          const int r = out.get_multidimensional_index(i)[1];
          const float sc = carry_tg[r];
          const float sc_lo = carry_lo_tg[r];
          const int ck = carry_k_tg[r];
          if (ck != 0 || sc != 1.0f || sc_lo != 0.0f) {
            float hi = out[i];
            float lo = out_lo[i];
            df_scale_df_ldexp(hi, lo, sc, sc_lo, ck);
            out[i] = hi;
            out_lo[i] = lo;
          }
        }
      }
    }
    if (fast_tile && any_fp32_pv == 0u) {
      if (tid == 0) {
        if (high_vs) {
          ++stat_nax_2pass;
        } else {
          ++stat_nax_1pass;
        }
      }
      auto tv = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
          const_cast<device int8_t*>(v_ptr),
          dextents<int, 2>(D, BK),
          array<int, 2>{1, KV * D});
      auto tile_out = pv.template get_destination_cooperative_tensor<
          decltype(t_prob), decltype(tv), float>();
      pv.run(t_prob, tv, tile_out);
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          float t_val = tile_out[i];
          if (any_post != 0u) {
            const int pk_shift = post_k_tg[out.get_multidimensional_index(i)[1]];
            if (pk_shift != 0) t_val = df_safe_ldexp(t_val, pk_shift);
          }
          float hi = out[i];
          float lo = out_lo[i];
          df_add_df(hi, lo, t_val, 0.0f);
          out[i] = hi;
          out_lo[i] = lo;
        }
      }
      if (high_vs) {
        pv.run(t_prob_lo, tv, tile_out);
        #pragma unroll
        for (uint i = 0; i < out.get_capacity(); ++i) {
          if (out.is_valid_element(i)) {
            const int pk_shift = (any_post != 0u)
                ? post_k_tg[out.get_multidimensional_index(i)[1]]
                : 0;
            const float t_val = (pk_shift != 0)
                ? df_safe_ldexp(tile_out[i], pk_shift - 14)
                : (tile_out[i] * (1.0f / 16384.0f));
            float hi = out[i];
            float lo = out_lo[i];
            df_add_df(hi, lo, t_val, 0.0f);
            out[i] = hi;
            out_lo[i] = lo;
          }
        }
      }
    } else {
      if (tid == 0) {
        ++stat_scalar;
      }
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          auto coord = out.get_multidimensional_index(i);
          const int d = coord[0];
          const int r = coord[1];
          const int qt = qt_start + (r / G);
          if (qt < params.nq) {
            const bool fp32_row = (row_fp32_pv[r] != 0);
            float t_hi = 0.0f;
            float t_lo = 0.0f;
            const int k_lim = min(BK, total_end - pos);
            for (int k = 0; k < k_lim; ++k) {
              const int tok = pos + k;
              const int8_t v = (params.scatter_inplace != 0 || tok < past)
                  ? values[(size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel + d]
                  : new_value[size_t(tok - past) * KV * D + channel + d];
              const float vf = float(v);
              if (fp32_row) {
                df_add_prod(t_hi, t_lo, sp_tg.fprob.hi[r * BK + k], vf);
                df_add_prod(t_hi, t_lo, sp_tg.fprob.lo[r * BK + k], vf);
              } else {
                df_add_prod(t_hi, t_lo, float(sp_tg.prob[r * (2 * BK) + k]), vf);
                if (high_vs) {
                  df_add_prod(
                      t_hi,
                      t_lo,
                      float(sp_tg.prob[r * (2 * BK) + BK + k]) * (1.0f / 16384.0f),
                      vf);
                }
              }
            }
            if (any_post != 0u) {
              const int pk_shift = post_k_tg[r];
              if (pk_shift != 0) {
                t_hi = df_safe_ldexp(t_hi, pk_shift);
                t_lo = df_safe_ldexp(t_lo, pk_shift);
              }
            }
            float hi = out[i];
            float lo = out_lo[i];
            df_add_df(hi, lo, t_hi, t_lo);
            out[i] = hi;
            out_lo[i] = lo;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (params.record_pv_stats != 0 && tid == 0) {
    const size_t st = size_t(q_blk * KV + kh) * 3;
    pv_stats[st + 0] = stat_nax_1pass;
    pv_stats[st + 1] = stat_nax_2pass;
    pv_stats[st + 2] = stat_scalar;
  }

  #pragma unroll
  for (uint i = 0; i < out.get_capacity(); ++i) {
    if (out.is_valid_element(i)) {
      auto coord = out.get_multidimensional_index(i);
      const int d = coord[0];
      const int r = coord[1];
      const int qt = qt_start + (r / G);
      const int g = r % G;
      if (qt < params.nq) {
        const float vs = value_scales[channel + d];
        const float s_val = sum_tg[r] + sum_lo_tg[r];
        const float o_val = out[i] + out_lo[i];
        float res;
        if (nan_tg[r] != 0 || isnan(vs) || isnan(o_val) || !(s_val > 0.0f) || !isfinite(s_val)) {
          res = NAN;
        } else if (isinf(vs)) {
          res = o_val * vs;
        } else if (df_is_zero_bits(o_val) || df_is_zero_bits(vs)) {
          res = 0.0f;
        } else {
          int e_o = 0;
          int e_s = 0;
          int e_v = 0;
          const float m_o = df_unpack_finite_f32(o_val, e_o);
          const float m_s = df_unpack_finite_f32(s_val, e_s);
          const float m_v = df_unpack_finite_f32(vs, e_v);
          res = df_safe_ldexp((m_o / m_s) * m_v, (e_o - e_s) + e_v);
        }
        const int h = kh * G + g;
        output[(size_t(qt) * H + h) * D + d] = half(res);
      }
    }
  }
}

// =========================================================================
// COMPENSATED DOUBLE-FLOAT EXACT-PV PATHS (dispatched when
// |value_scales| > 1.0 or non-finite, or as a GPU-conditional row overlay
// when scales are lazy or large, so the NAX hot path stays on tensor ops for
// real serving scales with zero extra host syncs).
// =========================================================================

[[kernel, max_total_threads_per_threadgroup(32)]]
void ort_mlx_int8_dec_exact_df(
    const device half* query [[buffer(0)]],
    const device int8_t* keys [[buffer(1)]],
    const device int8_t* values [[buffer(2)]],
    const device int* table [[buffer(3)]],
    const device int8_t* new_key [[buffer(4)]],
    const device int8_t* new_value [[buffer(5)]],
    const device int* position [[buffer(6)]],
    const device float* key_scales [[buffer(7)]],
    const device float* value_scales [[buffer(8)]],
    device float* partials [[buffer(9)]],
    device float* partials_lo [[buffer(10)]],
    device int* partials_exp [[buffer(11)]],
    device float* sums [[buffer(12)]],
    device float* sums_lo [[buffer(13)]],
    device int* sums_exp [[buffer(14)]],
    device uint* maxima_acc [[buffer(15)]],
    device uint* minima_acc [[buffer(16)]],
    const device uchar* need_exact_row [[buffer(17)]],
    device uchar* partial_cancelled [[buffer(18)]],
    constant Int8DecodeNaxParams& params [[buffer(19)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int E = D / 32;
  const int h = int(tgid.x);
  const int q_idx = int(tgid.y);
  const int part = int(tgid.z);
  if (params.conditional_overlay != 0
      && need_exact_row[size_t(h) * size_t(params.nq) + size_t(q_idx)] == 0u) {
    return;
  }
  const int kh = h / G;
  const int past = position[0];
  const int batch_row = position[1];
  const int total = past + q_idx + 1;
  const size_t table_base = size_t(batch_row) * size_t(params.table_width);
  const size_t p_index = (size_t(h) * size_t(params.nq) + size_t(q_idx)) * size_t(params.partitions) +
      size_t(part);

  const int chunk = (total + params.partitions - 1) / params.partitions;
  const int t_begin = min(part * chunk, total);
  const int t_end = min(t_begin + chunk, total);

  const device half* qrow = query + (size_t(h) * size_t(params.nq) + size_t(q_idx)) * D;
  const device float* ks = key_scales + size_t(kh) * D;

  const bool s_nan = df_is_nan_bits(params.scale);
  const bool s_inf = df_is_inf_bits(params.scale);
  int es_scale = 0;
  const float ms_abs = (!s_nan && !s_inf && !df_is_zero_bits(params.scale))
      ? fabs(df_unpack_finite_f32(params.scale, es_scale))
      : 0.0f;

  threadgroup uint max_acc_tg[20];
  threadgroup uint min_acc_tg[20];
  if (lane == 0) {
    df_kulisch_store_tg(max_acc_tg, df_kulisch_neg_inf());
    df_kulisch_store_tg(min_acc_tg, df_kulisch_pos_inf());
  }

  float out_hi[E] = {};
  float out_lo[E] = {};
  int out_exp[E] = {};
  float max_term_log2[E] = {};
  uchar has_nz_term[E] = {};
  uchar v_flags[E] = {};
  float sum_hi = 0.0f;
  float sum_lo = 0.0f;
  int sum_exp = 0;
  bool has_nan = false;

  for (int t = t_begin; t < t_end; ++t) {
    const device int8_t* k_ptr;
    const device int8_t* v_ptr;
    if (t < past || params.scatter_inplace != 0) {
      const int page = table[table_base + size_t(t / PAGE)];
      const size_t off = ((size_t(page) * PAGE + size_t(t % PAGE)) * KV + size_t(kh)) * D;
      k_ptr = keys + off;
      v_ptr = values + off;
    } else {
      const size_t off = (size_t(t - past) * KV + size_t(kh)) * D;
      k_ptr = new_key + off;
      v_ptr = new_value + off;
    }
    const DfKulisch qk_k = simd_safe_qk_dot_kulisch(qrow, ks, k_ptr, params.scale, lane);
    if (has_nan || df_kulisch_is_nan(qk_k) || df_kulisch_is_pos_inf(qk_k)) {
      has_nan = true;
      continue;
    }
    if (df_kulisch_is_neg_inf(qk_k)) {
      for (int j = 0; j < E; ++j) {
        v_flags[j] |= 1u;
      }
      continue;
    }
    float v[E];
    for (int j = 0; j < E; ++j) {
      v[j] = float(v_ptr[lane * E + j]);
    }
    float l_span_nat = 0.0f;
    float l_diff_hi = 0.0f;
    float l_diff_lo = 0.0f;
    float l_prev_diff_hi = 0.0f;
    float l_prev_diff_lo = 0.0f;
    int l_flags = 0;
    if (lane == 0) {
      const DfKulisch prev_max = df_kulisch_load_tg(max_acc_tg);
      const DfKulisch prev_min = df_kulisch_load_tg(min_acc_tg);
      const DfKulisch next_max = df_kulisch_gt(qk_k, prev_max) ? qk_k : prev_max;
      const DfKulisch next_min = df_kulisch_lt(qk_k, prev_min) ? qk_k : prev_min;
      const bool next_max_fin = df_kulisch_is_finite(next_max);
      const bool next_min_fin = df_kulisch_is_finite(next_min);
      const bool prev_neg_inf = df_kulisch_is_neg_inf(prev_max);
      l_span_nat = (next_max_fin && next_min_fin)
          ? df_kulisch_diff_f32(next_max, next_min, ms_abs, es_scale)
          : 0.0f;
      const float2 l_diff = df_kulisch_diff_df(qk_k, next_max, ms_abs, es_scale);
      l_diff_hi = l_diff.x;
      l_diff_lo = l_diff.y;
      const float2 l_prev_diff = prev_neg_inf
          ? float2(0.0f, 0.0f)
          : df_kulisch_diff_df(prev_max, next_max, ms_abs, es_scale);
      l_prev_diff_hi = l_prev_diff.x;
      l_prev_diff_lo = l_prev_diff.y;
      l_flags = (prev_neg_inf ? 1 : 0)
          | ((next_max_fin && next_min_fin) ? 2 : 0)
          | (df_kulisch_eq(prev_max, next_max) ? 4 : 0);
      if (!df_is_nan_bits(l_diff_hi) && !df_is_nan_bits(l_diff_lo)) {
        df_kulisch_store_tg(max_acc_tg, next_max);
        df_kulisch_store_tg(min_acc_tg, next_min);
      }
    }
    const float span_nat = simd_broadcast(l_span_nat, 0);
    const float2 diff_df = float2(
        simd_broadcast(l_diff_hi, 0),
        simd_broadcast(l_diff_lo, 0));
    const float2 prev_diff_df = float2(
        simd_broadcast(l_prev_diff_hi, 0),
        simd_broadcast(l_prev_diff_lo, 0));
    const int flags = simd_broadcast(l_flags, 0);
    const bool prev_neg_inf = (flags & 1) != 0;
    const bool both_fin = (flags & 2) != 0;
    const bool eq_max = (flags & 4) != 0;
    if (df_is_nan_bits(diff_df.x) || df_is_nan_bits(diff_df.y)) {
      has_nan = true;
      continue;
    }
    const bool zero_weight = (diff_df.x < -745.133219f) || (both_fin && span_nat > 745.133219f);
    for (int j = 0; j < E; ++j) {
      v_flags[j] |= zero_weight ? 1u : ((v[j] > 0.0f) ? 2u : ((v[j] < 0.0f) ? 4u : 1u));
    }
    float w_hi = 0.0f;
    float w_lo = 0.0f;
    int w_exp = 0;
    df_exp_scaled(diff_df, w_hi, w_lo, w_exp);
    if (prev_neg_inf) {
      sum_hi = w_hi;
      sum_lo = w_lo;
      sum_exp = w_exp;
      for (int j = 0; j < E; ++j) {
        out_hi[j] = 0.0f;
        out_lo[j] = 0.0f;
        out_exp[j] = 0;
        if (!df_is_zero_bits(w_hi) && v[j] != 0.0f) {
          max_term_log2[j] = float(w_exp) + log2(w_hi * fabs(v[j]));
          has_nz_term[j] = 1u;
        } else {
          max_term_log2[j] = 0.0f;
          has_nz_term[j] = 0u;
        }
        df_exp_add_scaled_f32(out_hi[j], out_lo[j], out_exp[j], w_hi, w_lo, w_exp, v[j]);
      }
    } else {
      if (!eq_max) {
        if (df_is_nan_bits(prev_diff_df.x) || df_is_nan_bits(prev_diff_df.y)) {
          has_nan = true;
          continue;
        }
        float f_hi = 0.0f;
        float f_lo = 0.0f;
        int f_exp = 0;
        df_exp_scaled(prev_diff_df, f_hi, f_lo, f_exp);
        df_exp_mul_df(sum_hi, sum_lo, sum_exp, f_hi, f_lo, f_exp);
        const float shift_log2 = prev_diff_df.x * 1.4426950408889634f;
        for (int j = 0; j < E; ++j) {
          df_exp_mul_df(out_hi[j], out_lo[j], out_exp[j], f_hi, f_lo, f_exp);
          if (has_nz_term[j] != 0u) {
            max_term_log2[j] += shift_log2;
          }
        }
      }
      df_exp_add(sum_hi, sum_lo, sum_exp, w_hi, w_lo, w_exp);
      for (int j = 0; j < E; ++j) {
        if (!df_is_zero_bits(w_hi) && v[j] != 0.0f) {
          const float t_log2 = float(w_exp) + log2(w_hi * fabs(v[j]));
          max_term_log2[j] = (has_nz_term[j] != 0u) ? max(max_term_log2[j], t_log2) : t_log2;
          if (has_nz_term[j] < 3u) {
            has_nz_term[j] += 1u;
          }
        }
        df_exp_add_scaled_f32(out_hi[j], out_lo[j], out_exp[j], w_hi, w_lo, w_exp, v[j]);
        if (!df_is_zero_bits(out_hi[j]) && !df_is_nan_bits(out_hi[j])) {
          const float o_log2 = float(out_exp[j]) + log2(fabs(out_hi[j]));
          max_term_log2[j] = (has_nz_term[j] != 0u) ? max(max_term_log2[j], o_log2) : o_log2;
        }
      }
    }
  }

  if (lane == 0) {
    if (has_nan) {
      sums[p_index] = NAN;
      sums_lo[p_index] = 0.0f;
      sums_exp[p_index] = 0;
      df_kulisch_store(maxima_acc + p_index * 20, df_kulisch_nan());
      df_kulisch_store(minima_acc + p_index * 20, df_kulisch_pos_inf());
    } else {
      sums[p_index] = sum_hi;
      sums_lo[p_index] = sum_lo;
      sums_exp[p_index] = sum_exp;
      df_kulisch_store(maxima_acc + p_index * 20, df_kulisch_load_tg(max_acc_tg));
      df_kulisch_store(minima_acc + p_index * 20, df_kulisch_load_tg(min_acc_tg));
    }
  }
  bool local_cancel = false;
  for (int j = 0; j < E; ++j) {
    const uint d = lane * E + j;
    const float vs_d = value_scales[size_t(kh) * D + d];
    if (has_nan) {
      partials[p_index * D + d] = NAN;
      partials_lo[p_index * D + d] = 0.0f;
      partials_exp[p_index * D + d] = 0;
    } else if (df_is_inf_bits(vs_d)) {
      const uchar vf = v_flags[j];
      if (vf == 0u) {
        partials[p_index * D + d] = 0.0f;
      } else if ((vf & 1u) != 0u || (vf & 6u) == 6u) {
        partials[p_index * D + d] = NAN;
      } else if ((vf & 2u) != 0u) {
        partials[p_index * D + d] = 1.0f;
      } else {
        partials[p_index * D + d] = -1.0f;
      }
      partials_lo[p_index * D + d] = 0.0f;
      partials_exp[p_index * D + d] = 0;
    } else {
      partials[p_index * D + d] = out_hi[j];
      partials_lo[p_index * D + d] = out_lo[j];
      partials_exp[p_index * D + d] = out_exp[j];
      if (!df_is_nan_bits(vs_d) && !df_is_zero_bits(vs_d)
          && !df_is_nan_bits(out_hi[j]) && !df_is_nan_bits(out_lo[j])
          && has_nz_term[j] >= 2u && max_term_log2[j] > -350.0f) {
        if (df_is_zero_bits(out_hi[j])
            || (max_term_log2[j] - (float(out_exp[j]) + log2(fabs(out_hi[j]))) > 20.0f)) {
          local_cancel = true;
        }
      }
    }
  }
  const bool any_cancel = simd_any(local_cancel);
  if (lane == 0) {
    partial_cancelled[p_index] = uchar(any_cancel ? 1u : 0u);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_dec_reduce_exact_df(
    const device float* partials [[buffer(0)]],
    const device float* partials_lo [[buffer(1)]],
    const device int* partials_exp [[buffer(2)]],
    const device float* sums [[buffer(3)]],
    const device float* sums_lo [[buffer(4)]],
    const device int* sums_exp [[buffer(5)]],
    const device uint* maxima_acc [[buffer(6)]],
    const device uint* minima_acc [[buffer(7)]],
    const device float* value_scales [[buffer(8)]],
    device half* output [[buffer(9)]],
    const device uchar* need_exact_row [[buffer(10)]],
    const device uchar* partial_cancelled [[buffer(11)]],
    device uchar* need_kulisch_row [[buffer(12)]],
    constant Int8DecodeNaxParams& params [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int h = int(tgid.x);
  const int q_idx = int(tgid.y);
  const int d = int(tid.x);
  const size_t row_idx = size_t(h) * size_t(params.nq) + size_t(q_idx);
  if (params.conditional_overlay != 0 && need_exact_row[row_idx] == 0u) {
    if (d == 0) {
      need_kulisch_row[row_idx] = 0u;
    }
    return;
  }
  const int kh = h / G;
  const int parts = params.partitions;
  const size_t base = row_idx * size_t(parts);

  const bool s_nan = df_is_nan_bits(params.scale);
  const bool s_inf = df_is_inf_bits(params.scale);
  int es_scale = 0;
  const float ms_abs = (!s_nan && !s_inf && !df_is_zero_bits(params.scale))
      ? fabs(df_unpack_finite_f32(params.scale, es_scale))
      : 0.0f;

  threadgroup uint max_acc_tg[20];
  threadgroup float inv_sum_hi_tg;
  threadgroup float inv_sum_lo_tg;
  threadgroup int inv_sum_exp_tg;
  threadgroup float sum_hi_tg;
  threadgroup int sum_exp_tg;
  threadgroup uint row_nan_tg;
  threadgroup uchar sg_cancel_tg[8];

  if (sg == 0) {
    if (lane == 0) {
      DfKulisch maximum = df_kulisch_neg_inf();
      bool exact_nan = false;
      for (int p = 0; p < parts; ++p) {
        const float sp_hi = sums[base + size_t(p)];
        const DfKulisch mx = df_kulisch_load(maxima_acc + (base + size_t(p)) * 20);
        if (df_is_nan_bits(sp_hi) || (!df_is_zero_bits(sp_hi) && df_kulisch_is_nan(mx))) {
          exact_nan = true;
        } else if (!df_is_zero_bits(sp_hi) && df_kulisch_gt(mx, maximum)) {
          maximum = mx;
        }
      }
      df_kulisch_store_tg(max_acc_tg, maximum);
      row_nan_tg = exact_nan ? 1u : 0u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    bool any_nan = (row_nan_tg != 0u);
    const DfKulisch maximum = df_kulisch_load_tg(max_acc_tg);
    const bool max_fin = df_kulisch_is_finite(maximum);
    float s_hi = 0.0f;
    float s_lo = 0.0f;
    int s_exp = 0;
    for (int p = int(lane); p < parts; p += 32) {
      const float sp_hi = sums[base + size_t(p)];
      const bool p_active = (!any_nan && !df_is_zero_bits(sp_hi));
      if (p_active && max_fin) {
        const DfKulisch mx = df_kulisch_load(maxima_acc + (base + size_t(p)) * 20);
        if (!df_kulisch_is_neg_inf(mx)) {
          const float2 diff_df = df_kulisch_diff_df(mx, maximum, ms_abs, es_scale);
          if (df_is_nan_bits(diff_df.x) || df_is_nan_bits(diff_df.y)) {
            any_nan = true;
          } else if (diff_df.x > -100000.0f) {
            float f_hi = 0.0f;
            float f_lo = 0.0f;
            int f_exp = 0;
            df_exp_scaled(diff_df, f_hi, f_lo, f_exp);
            float t_hi = sp_hi;
            float t_lo = sums_lo[base + size_t(p)];
            int t_exp = sums_exp[base + size_t(p)];
            df_exp_mul_df(t_hi, t_lo, t_exp, f_hi, f_lo, f_exp);
            df_exp_add(s_hi, s_lo, s_exp, t_hi, t_lo, t_exp);
          }
        }
      }
    }
    any_nan = simd_any(any_nan);
    for (ushort off = 16; off > 0; off >>= 1) {
      const float o_hi = simd_shuffle_down(s_hi, off);
      const float o_lo = simd_shuffle_down(s_lo, off);
      const int o_exp = simd_shuffle_down(s_exp, off);
      df_exp_add(s_hi, s_lo, s_exp, o_hi, o_lo, o_exp);
    }
    if (lane == 0) {
      if (any_nan || df_is_nan_bits(s_hi) || df_is_inf_bits(s_hi) || !(s_hi > 0.0f)) {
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
        df_exp_inv(s_hi, s_lo, s_exp, inv_hi, inv_lo, inv_exp);
        row_nan_tg = 0u;
        inv_sum_hi_tg = inv_hi;
        inv_sum_lo_tg = inv_lo;
        inv_sum_exp_tg = inv_exp;
        sum_hi_tg = s_hi;
        sum_exp_tg = s_exp;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float vs = value_scales[size_t(kh) * D + size_t(d)];
  const size_t out_idx = (size_t(q_idx) * H + size_t(h)) * D + size_t(d);
  if (row_nan_tg != 0u) {
    output[out_idx] = half(NAN);
    if (d == 0) {
      need_kulisch_row[row_idx] = 0u;
    }
    return;
  }

  bool dim_cancel = false;
  const DfKulisch maximum = df_kulisch_load_tg(max_acc_tg);
  if (df_is_nan_bits(vs)) {
    output[out_idx] = half(NAN);
  } else if (df_is_inf_bits(vs)) {
    const float ln_sum = (float(sum_exp_tg) + log2(sum_hi_tg)) * 0.69314718f;
    bool seen_pos = false;
    bool seen_neg = false;
    bool inf_nan = false;
    for (int p = 0; p < parts; ++p) {
      const float val = partials[(base + size_t(p)) * D + size_t(d)];
      if (df_is_nan_bits(val)) {
        inf_nan = true;
        break;
      }
      if (!df_is_zero_bits(sums[base + size_t(p)])) {
        const DfKulisch p_min = df_kulisch_load(minima_acc + (base + size_t(p)) * 20);
        if (df_kulisch_diff_f32(p_min, maximum, ms_abs, es_scale) - ln_sum < -745.133219f) {
          inf_nan = true;
          break;
        }
      }
      if (val > 0.0f) {
        seen_pos = true;
      } else if (val < 0.0f) {
        seen_neg = true;
      }
    }
    if (inf_nan || (seen_pos && seen_neg) || (!seen_pos && !seen_neg)) {
      output[out_idx] = half(NAN);
    } else {
      output[out_idx] = half((seen_pos ? 1.0f : -1.0f) * vs);
    }
  } else {
    int e_vs = 0;
    const float m_vs = df_unpack_finite_f32(vs, e_vs);
    float res = 0.0f;
    bool val_nan = false;
    if (!df_is_zero_bits(m_vs) && !df_is_zero_bits(inv_sum_hi_tg)) {
      float acc_hi = 0.0f;
      float acc_lo = 0.0f;
      int acc_exp = 0;
      float max_part_log2 = 0.0f;
      bool has_nz_part = false;
      for (int p = 0; p < parts; ++p) {
        const float sp_hi = sums[base + size_t(p)];
        if (!df_is_zero_bits(sp_hi)) {
          const bool p_cancel = (partial_cancelled[base + size_t(p)] != 0u);
          float val_hi = partials[(base + size_t(p)) * D + size_t(d)];
          float val_lo = partials_lo[(base + size_t(p)) * D + size_t(d)];
          if (df_is_nan_bits(val_hi) || df_is_nan_bits(val_lo)) {
            val_nan = true;
            break;
          }
          if (p_cancel || !df_is_zero_bits(val_hi)) {
            const DfKulisch mx = df_kulisch_load(maxima_acc + (base + size_t(p)) * 20);
            const float2 diff_df = df_kulisch_diff_df(mx, maximum, ms_abs, es_scale);
            if (diff_df.x > -100000.0f) {
              float f_hi = 0.0f;
              float f_lo = 0.0f;
              int f_exp = 0;
              df_exp_scaled(diff_df, f_hi, f_lo, f_exp);
              if (p_cancel && !df_is_zero_bits(f_hi) && (f_exp - sum_exp_tg + e_vs >= -200)) {
                dim_cancel = true;
              }
              if (!df_is_zero_bits(val_hi)) {
                int val_exp = partials_exp[(base + size_t(p)) * D + size_t(d)];
                if (!df_is_zero_bits(f_hi) && (val_exp + f_exp) - sum_exp_tg + e_vs >= -170) {
                  df_exp_mul_df(val_hi, val_lo, val_exp, f_hi, f_lo, f_exp);
                  if (!df_is_zero_bits(val_hi) && !df_is_nan_bits(val_hi)) {
                    const float p_log2 = float(val_exp) + log2(fabs(val_hi));
                    max_part_log2 = has_nz_part ? max(max_part_log2, p_log2) : p_log2;
                    has_nz_part = true;
                  }
                  df_exp_add(acc_hi, acc_lo, acc_exp, val_hi, val_lo, val_exp);
                  if (!df_is_zero_bits(acc_hi) && !df_is_nan_bits(acc_hi)) {
                    const float a_log2 = float(acc_exp) + log2(fabs(acc_hi));
                    max_part_log2 = has_nz_part ? max(max_part_log2, a_log2) : a_log2;
                  }
                }
              }
            }
          }
        }
      }
      if (val_nan) {
        dim_cancel = false;
      } else {
        if (has_nz_part && max_part_log2 > -350.0f
            && (df_is_zero_bits(acc_hi)
                || (max_part_log2 - (float(acc_exp) + log2(fabs(acc_hi))) > 20.0f))) {
          dim_cancel = true;
        }
        if (!df_is_zero_bits(acc_hi)) {
          df_exp_mul_df(acc_hi, acc_lo, acc_exp, inv_sum_hi_tg, inv_sum_lo_tg, inv_sum_exp_tg);
          df_exp_mul_df(acc_hi, acc_lo, acc_exp, m_vs, 0.0f, e_vs);
          res = df_safe_ldexp(acc_hi + acc_lo, acc_exp);
        }
      }
    }
    output[out_idx] = val_nan ? half(NAN) : half(res);
  }

  const bool sg_c = simd_any(dim_cancel);
  if (lane == 0) {
    sg_cancel_tg[sg] = uchar(sg_c ? 1u : 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d == 0) {
    uchar any_c = 0u;
    for (int s = 0; s < 8; ++s) {
      any_c |= sg_cancel_tg[s];
    }
    need_kulisch_row[row_idx] = any_c;
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void ort_mlx_int8_pref_exact_df(
    const device half* query [[buffer(0)]],
    const device int8_t* keys [[buffer(1)]],
    const device int8_t* values [[buffer(2)]],
    const device int* table [[buffer(3)]],
    const device int8_t* new_key [[buffer(4)]],
    const device int8_t* new_value [[buffer(5)]],
    const device int* position [[buffer(6)]],
    const device float* key_scales [[buffer(7)]],
    const device float* value_scales [[buffer(8)]],
    device half* output [[buffer(9)]],
    const device uchar* need_exact_row [[buffer(10)]],
    constant Int8PrefillNaxParams& params [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tgrid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int E = D / 32;
  const int h = int(tgid.x);
  if (params.conditional_overlay != 0) {
    // Vectorized 32-lane scan across this threadgroup's strided rows so normal
    // zero-exact dispatches return immediately while fallback scales across up to
    // 1,536 TGs in prefill and 24 * nq TGs in decode.
    const size_t row_base = size_t(h) * size_t(params.nq);
    uint any_flagged = 0u;
    for (int r = int(tgid.y) + int(lane) * int(tgrid.y); r < params.nq;
         r += 32 * int(tgrid.y)) {
      any_flagged |= uint(need_exact_row[row_base + size_t(r)]);
    }
    if (simd_or(any_flagged) == 0u) {
      return;
    }
  }
  const int kh = h / G;
  const int past = position[0];
  const int batch_row = position[1];
  const size_t table_base = size_t(batch_row) * size_t(params.table_width);
  const device float* ks = key_scales + size_t(kh) * D;

  const bool s_nan = df_is_nan_bits(params.scale);
  const bool s_inf = df_is_inf_bits(params.scale);
  int es_scale = 0;
  const float ms_abs = (!s_nan && !s_inf && !df_is_zero_bits(params.scale))
      ? fabs(df_unpack_finite_f32(params.scale, es_scale))
      : 0.0f;

  threadgroup uint max_acc_tg[20];
  threadgroup uint min_acc_tg[20];

  for (int q_idx = int(tgid.y); q_idx < params.nq; q_idx += int(tgrid.y)) {
    if (params.conditional_overlay != 0
        && need_exact_row[size_t(h) * size_t(params.nq) + size_t(q_idx)] == 0u) {
      continue;
    }
    const int total = past + q_idx + 1;
    const device half* qrow = query + (size_t(h) * size_t(params.nq) + size_t(q_idx)) * D;
    if (lane == 0) {
      df_kulisch_store_tg(max_acc_tg, df_kulisch_neg_inf());
      df_kulisch_store_tg(min_acc_tg, df_kulisch_pos_inf());
    }

  float out_hi[E] = {};
  float out_lo[E] = {};
  int out_exp[E] = {};
  float max_term_log2[E] = {};
  uchar has_nz_term[E] = {};
  uchar v_flags[E] = {};
  float sum_hi = 0.0f;
  float sum_lo = 0.0f;
  int sum_exp = 0;
  bool has_nan = false;

  for (int t = 0; t < total; ++t) {
    const device int8_t* k_ptr;
    const device int8_t* v_ptr;
    if (t < past || params.scatter_inplace != 0) {
      const int page = table[table_base + size_t(t / PAGE)];
      const size_t off = ((size_t(page) * PAGE + size_t(t % PAGE)) * KV + size_t(kh)) * D;
      k_ptr = keys + off;
      v_ptr = values + off;
    } else {
      const size_t off = (size_t(t - past) * KV + size_t(kh)) * D;
      k_ptr = new_key + off;
      v_ptr = new_value + off;
    }
    const DfKulisch qk_k = simd_safe_qk_dot_kulisch(qrow, ks, k_ptr, params.scale, lane);
    if (has_nan || df_kulisch_is_nan(qk_k) || df_kulisch_is_pos_inf(qk_k)) {
      has_nan = true;
      continue;
    }
    if (df_kulisch_is_neg_inf(qk_k)) {
      for (int j = 0; j < E; ++j) {
        v_flags[j] |= 1u;
      }
      continue;
    }
    float v[E];
    for (int j = 0; j < E; ++j) {
      v[j] = float(v_ptr[lane * E + j]);
    }
    float l_span_nat = 0.0f;
    float l_diff_hi = 0.0f;
    float l_diff_lo = 0.0f;
    float l_prev_diff_hi = 0.0f;
    float l_prev_diff_lo = 0.0f;
    int l_flags = 0;
    if (lane == 0) {
      const DfKulisch prev_max = df_kulisch_load_tg(max_acc_tg);
      const DfKulisch prev_min = df_kulisch_load_tg(min_acc_tg);
      const DfKulisch next_max = df_kulisch_gt(qk_k, prev_max) ? qk_k : prev_max;
      const DfKulisch next_min = df_kulisch_lt(qk_k, prev_min) ? qk_k : prev_min;
      const bool next_max_fin = df_kulisch_is_finite(next_max);
      const bool next_min_fin = df_kulisch_is_finite(next_min);
      const bool prev_neg_inf = df_kulisch_is_neg_inf(prev_max);
      l_span_nat = (next_max_fin && next_min_fin)
          ? df_kulisch_diff_f32(next_max, next_min, ms_abs, es_scale)
          : 0.0f;
      const float2 l_diff = df_kulisch_diff_df(qk_k, next_max, ms_abs, es_scale);
      l_diff_hi = l_diff.x;
      l_diff_lo = l_diff.y;
      const float2 l_prev_diff = prev_neg_inf
          ? float2(0.0f, 0.0f)
          : df_kulisch_diff_df(prev_max, next_max, ms_abs, es_scale);
      l_prev_diff_hi = l_prev_diff.x;
      l_prev_diff_lo = l_prev_diff.y;
      l_flags = (prev_neg_inf ? 1 : 0)
          | ((next_max_fin && next_min_fin) ? 2 : 0)
          | (df_kulisch_eq(prev_max, next_max) ? 4 : 0);
      if (!df_is_nan_bits(l_diff_hi) && !df_is_nan_bits(l_diff_lo)) {
        df_kulisch_store_tg(max_acc_tg, next_max);
        df_kulisch_store_tg(min_acc_tg, next_min);
      }
    }
    const float span_nat = simd_broadcast(l_span_nat, 0);
    const float2 diff_df = float2(
        simd_broadcast(l_diff_hi, 0),
        simd_broadcast(l_diff_lo, 0));
    const float2 prev_diff_df = float2(
        simd_broadcast(l_prev_diff_hi, 0),
        simd_broadcast(l_prev_diff_lo, 0));
    const int flags = simd_broadcast(l_flags, 0);
    const bool prev_neg_inf = (flags & 1) != 0;
    const bool both_fin = (flags & 2) != 0;
    const bool eq_max = (flags & 4) != 0;
    if (df_is_nan_bits(diff_df.x) || df_is_nan_bits(diff_df.y)) {
      has_nan = true;
      continue;
    }
    const bool zero_weight = (diff_df.x < -745.133219f) || (both_fin && span_nat > 745.133219f);
    for (int j = 0; j < E; ++j) {
      v_flags[j] |= zero_weight ? 1u : ((v[j] > 0.0f) ? 2u : ((v[j] < 0.0f) ? 4u : 1u));
    }
    float w_hi = 0.0f;
    float w_lo = 0.0f;
    int w_exp = 0;
    df_exp_scaled(diff_df, w_hi, w_lo, w_exp);
    if (prev_neg_inf) {
      sum_hi = w_hi;
      sum_lo = w_lo;
      sum_exp = w_exp;
      for (int j = 0; j < E; ++j) {
        out_hi[j] = 0.0f;
        out_lo[j] = 0.0f;
        out_exp[j] = 0;
        if (!df_is_zero_bits(w_hi) && v[j] != 0.0f) {
          max_term_log2[j] = float(w_exp) + log2(w_hi * fabs(v[j]));
          has_nz_term[j] = 1u;
        } else {
          max_term_log2[j] = 0.0f;
          has_nz_term[j] = 0u;
        }
        df_exp_add_scaled_f32(out_hi[j], out_lo[j], out_exp[j], w_hi, w_lo, w_exp, v[j]);
      }
    } else {
      if (!eq_max) {
        if (df_is_nan_bits(prev_diff_df.x) || df_is_nan_bits(prev_diff_df.y)) {
          has_nan = true;
          continue;
        }
        float f_hi = 0.0f;
        float f_lo = 0.0f;
        int f_exp = 0;
        df_exp_scaled(prev_diff_df, f_hi, f_lo, f_exp);
        df_exp_mul_df(sum_hi, sum_lo, sum_exp, f_hi, f_lo, f_exp);
        const float shift_log2 = prev_diff_df.x * 1.4426950408889634f;
        for (int j = 0; j < E; ++j) {
          df_exp_mul_df(out_hi[j], out_lo[j], out_exp[j], f_hi, f_lo, f_exp);
          if (has_nz_term[j] != 0u) {
            max_term_log2[j] += shift_log2;
          }
        }
      }
      df_exp_add(sum_hi, sum_lo, sum_exp, w_hi, w_lo, w_exp);
      for (int j = 0; j < E; ++j) {
        if (!df_is_zero_bits(w_hi) && v[j] != 0.0f) {
          const float t_log2 = float(w_exp) + log2(w_hi * fabs(v[j]));
          max_term_log2[j] = (has_nz_term[j] != 0u) ? max(max_term_log2[j], t_log2) : t_log2;
          if (has_nz_term[j] < 3u) {
            has_nz_term[j] += 1u;
          }
        }
        df_exp_add_scaled_f32(out_hi[j], out_lo[j], out_exp[j], w_hi, w_lo, w_exp, v[j]);
        if (!df_is_zero_bits(out_hi[j]) && !df_is_nan_bits(out_hi[j])) {
          const float o_log2 = float(out_exp[j]) + log2(fabs(out_hi[j]));
          max_term_log2[j] = (has_nz_term[j] != 0u) ? max(max_term_log2[j], o_log2) : o_log2;
        }
      }
    }
  }

  const bool row_bad = has_nan || df_is_nan_bits(sum_hi) || df_is_inf_bits(sum_hi)
      || !(sum_hi > 0.0f);
  if (!row_bad) {
    uint cancel_mask = 0u;
    for (int j = 0; j < E; ++j) {
      const uint d = lane * E + j;
      const float vs = value_scales[size_t(kh) * D + d];
      if (!df_is_nan_bits(vs) && !df_is_inf_bits(vs) && !df_is_zero_bits(vs)
          && !df_is_nan_bits(out_hi[j]) && !df_is_nan_bits(out_lo[j])
          && has_nz_term[j] >= 2u && max_term_log2[j] > -350.0f) {
        if (df_is_zero_bits(out_hi[j])
            || (max_term_log2[j] - (float(out_exp[j]) + log2(fabs(out_hi[j]))) > 20.0f)) {
          cancel_mask |= (1u << j);
        }
      }
    }
    for (int j = 0; j < E; ++j) {
      const bool need_j = ((cancel_mask >> j) & 1u) != 0u;
      if (!simd_any(need_j)) {
        continue;
      }
      DfPvKulisch pv_acc = df_pv_kulisch_zero();
      for (int t = 0; t < total; ++t) {
        const device int8_t* k_ptr;
        const device int8_t* v_ptr;
        if (t < past || params.scatter_inplace != 0) {
          const int page = table[table_base + size_t(t / PAGE)];
          const size_t off = ((size_t(page) * PAGE + size_t(t % PAGE)) * KV + size_t(kh)) * D;
          k_ptr = keys + off;
          v_ptr = values + off;
        } else {
          const size_t off = (size_t(t - past) * KV + size_t(kh)) * D;
          k_ptr = new_key + off;
          v_ptr = new_value + off;
        }
        const DfKulisch qk_k = simd_safe_qk_dot_kulisch(qrow, ks, k_ptr, params.scale, lane);
        if (df_kulisch_is_neg_inf(qk_k)) {
          continue;
        }
        uint l_ws[12] = {};
        int l_has_w = 0;
        if (lane == 0) {
          l_has_w = df_kulisch_exp_neg_diff(
              qk_k, df_kulisch_load_tg(max_acc_tg), ms_abs, es_scale, l_ws) ? 1 : 0;
        }
        if (simd_broadcast(l_has_w, 0) == 0) {
          continue;
        }
        uint ws[12];
        for (int i = 0; i < 12; ++i) {
          ws[i] = simd_broadcast(l_ws[i], 0);
        }
        if (need_j) {
          const int vj = int(v_ptr[lane * E + j]);
          df_pv_kulisch_add_int8(pv_acc, ws, vj);
        }
      }
      if (need_j) {
        df_pv_kulisch_to_exp_df(pv_acc, out_hi[j], out_lo[j], out_exp[j]);
      }
    }
  }
  float inv_sum_hi = 0.0f;
  float inv_sum_lo = 0.0f;
  int inv_sum_exp = 0;
  if (!row_bad) {
    df_exp_inv(sum_hi, sum_lo, sum_exp, inv_sum_hi, inv_sum_lo, inv_sum_exp);
  }
  const float ln_sum = (!row_bad) ? ((float(sum_exp) + log2(sum_hi)) * 0.69314718f) : 0.0f;
  float l_min_minus_max = 0.0f;
  if (lane == 0 && !row_bad) {
    l_min_minus_max = df_kulisch_diff_f32(
        df_kulisch_load_tg(min_acc_tg), df_kulisch_load_tg(max_acc_tg), ms_abs, es_scale);
  }
  const float min_minus_max = simd_broadcast(l_min_minus_max, 0);
  const bool row_zero_weight = !row_bad && (min_minus_max - ln_sum < -745.133219f);
  for (int j = 0; j < E; ++j) {
    const uint d = lane * E + j;
    const float vs = value_scales[size_t(kh) * D + d];
    const size_t out_idx = (size_t(q_idx) * H + size_t(h)) * D + d;
    if (row_bad || df_is_nan_bits(vs)) {
      output[out_idx] = half(NAN);
      continue;
    }
    if (df_is_inf_bits(vs)) {
      const uchar vf = v_flags[j];
      if (row_zero_weight || vf == 0u || (vf & 1u) != 0u || (vf & 6u) == 6u) {
        output[out_idx] = half(NAN);
      } else {
        output[out_idx] = half(((vf & 2u) != 0u ? 1.0f : -1.0f) * vs);
      }
      continue;
    }
    int e_vs = 0;
    const float m_vs = df_unpack_finite_f32(vs, e_vs);
    float res = 0.0f;
    if (!df_is_zero_bits(m_vs) && !df_is_zero_bits(inv_sum_hi) && !df_is_zero_bits(out_hi[j])) {
      float r_hi = out_hi[j];
      float r_lo = out_lo[j];
      int r_exp = out_exp[j];
      df_exp_mul_df(r_hi, r_lo, r_exp, inv_sum_hi, inv_sum_lo, inv_sum_exp);
      df_exp_mul_df(r_hi, r_lo, r_exp, m_vs, 0.0f, e_vs);
      res = df_safe_ldexp(r_hi + r_lo, r_exp);
    }
    output[out_idx] = half(res);
  }
  }
}

// =========================================================================
// Default-on single-pass FP16/FP32 Metal 4.0 NAX fast path (pv_mode == 3;
// disable with session option ep.mlx.int8_nax_fast=0 or
// ONNXRUNTIME_EP_MLX_INT8_NAX_FAST=0).
// Uses 1-plane FP16 QK and 1-pass log2-shifted FP16 PV, with per-row prescale
// output-error and post-PV underflow/cancellation guards routing edge rows to
// `ort_mlx_int8_pref_exact_df`. Compensated NAX (pv_mode == 0/2) stays intact
// above for explicit opt-out.
// =========================================================================
namespace {
inline float fast_safe_exp2(float x) {
  return (x <= -126.0f) ? 0.0f : fast::exp2(x);
}

inline float4 fast_safe_exp2_4(float4 x) {
  return select(fast::exp2(x), float4(0.0f), x <= float4(-126.0f));
}
}  // namespace

struct Int8DecodeNaxFastParams {
  int nq;
  int table_width;
  int partitions;
  int scatter_inplace;
  float scale;
  float scale_log2e;
  int record_fast_stats;
};

struct Int8PrefillNaxFastParams {
  int nq;
  int nq_pad;
  int table_width;
  int scatter_inplace;
  float scale;
  float scale_log2e;
  int record_fast_stats;
};

[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_dec_prescale_q_fast(
    const device half* query [[buffer(0)]],
    const device float* key_scales [[buffer(1)]],
    const device float* value_scales [[buffer(2)]],
    device int8_t* query_scaled [[buffer(3)]],
    device float2* q_row_scale [[buffer(4)]],
    device uchar* need_exact_row [[buffer(5)]],
    constant Int8DecodeNaxFastParams& params [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int BQ = 48;
  const int kh = int(gid.x);
  const int g = int(gid.y);
  const int q_idx = int(simd);
  const int row_in_kh = q_idx * G + g;
  if (row_in_kh >= BQ) return;

  const size_t tile_base = size_t(kh) * size_t(3 * BQ) * D;
  device int8_t* out_p0 = query_scaled + tile_base + size_t(row_in_kh) * D;
  device int8_t* out_p1 = query_scaled + tile_base + size_t(BQ + row_in_kh) * D;
  device int8_t* out_p2 = query_scaled + tile_base + size_t(2 * BQ + row_in_kh) * D;
  const size_t scale_idx = size_t(kh) * size_t(BQ) + size_t(row_in_kh);

  if (q_idx >= params.nq) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_p0[d] = int8_t(0);
      out_p1[d] = int8_t(0);
      out_p2[d] = int8_t(0);
    }
    if (lane == 0) {
      q_row_scale[scale_idx] = float2(0.0f, 0.0f);
    }
    return;
  }

  const int h = kh * G + g;
  const int channel = kh * D;
  const device half* qrow = query + (size_t(h) * params.nq + q_idx) * D;

  float vals[8];
  float lmax = 0.0f;
  float l1_prod = 0.0f;
  float ks_max = 0.0f;
  float ks_min_nz = FLT_MAX;
  float max_vs = 0.0f;
  uint bad = 0u;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = int(lane) + i * 32;
    const float qv = float(qrow[d]);
    const float ks = key_scales[channel + d];
    const float vs = value_scales[channel + d];
    const float v = qv * ks;
    vals[i] = v;
    if (!isfinite(qv) || df_is_subnormal_bits(qv)
        || !isfinite(ks) || df_is_subnormal_bits(ks)
        || !isfinite(v) || df_is_subnormal_bits(v)
        || (!df_is_zero_bits(qv) && !df_is_zero_bits(ks)
            && (df_is_zero_bits(v) || fabs(v) < 1e-35f))
        || !isfinite(vs) || df_is_subnormal_bits(vs)
        || (!df_is_zero_bits(vs) && fabs(vs) < 1e-30f)) {
      bad = 1u;
    } else {
      const float av = fabs(v);
      lmax = max(lmax, av);
      l1_prod += av;
      const float aks = fabs(ks);
      if (aks > 0.0f) {
        ks_max = max(ks_max, aks);
        ks_min_nz = min(ks_min_nz, aks);
      }
      max_vs = max(max_vs, fabs(vs));
    }
  }
  const float amax = simd_max(lmax);
  const float l1_sum = simd_sum(l1_prod);
  const float ks_hi = simd_max(ks_max);
  const float ks_lo = simd_min(ks_min_nz);
  const float vs_hi = simd_max(max_vs);
  const uint any_bad = simd_or(bad);
  const float l1_score_bound = 128.0f * fabs(params.scale) * l1_sum;

  const uint amax_exp = (amax > 0.0f) ? ((as_type<uint>(amax) >> 23) & 0xFFu) : 0u;
  const bool exp_ok = (amax == 0.0f) || (amax_exp >= 9u && amax_exp <= 253u);
  uint scale_exp = 0u;
  if (amax > 0.0f && exp_ok) {
    const uint base_exp = amax_exp - 6u;
    const float base_sc = as_type<float>(base_exp << 23);
    scale_exp = (amax >= 126.0f * base_sc) ? (base_exp + 1u) : base_exp;
  }
  const float scale_p2 = (amax > 0.0f && exp_ok) ? as_type<float>(scale_exp << 23) : 0.0f;
  const float inv_scale_p2 =
      (amax > 0.0f && exp_ok) ? as_type<float>((254u - scale_exp) << 23) : 0.0f;
  const float row_scale = scale_p2 * params.scale_log2e;

  const bool need_exact = (any_bad != 0u)
      || !isfinite(params.scale) || df_is_subnormal_bits(params.scale)
      || !(params.scale > 0.0f)
      || !isfinite(amax) || !exp_ok
      || !isfinite(l1_score_bound) || (l1_score_bound > 2048.0f)
      || (vs_hi > 1.0f)
      || (ks_hi > 0.0f && ks_lo < FLT_MAX && ks_hi > ks_lo * 1024.0f)
      || (amax > 0.0f && (!isfinite(row_scale) || df_is_subnormal_bits(row_scale)
          || fabs(row_scale) < 1e-24f || fabs(row_scale) > 1e20f));

  if (need_exact || amax == 0.0f) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_p0[d] = int8_t(0);
      out_p1[d] = int8_t(0);
      out_p2[d] = int8_t(0);
    }
    if (lane == 0) {
      q_row_scale[scale_idx] = float2(0.0f, 0.0f);
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(q_idx)] =
          need_exact ? uchar(1) : uchar(0);
    }
    return;
  }

  int8_t q0_vals[8];
  int8_t q1_vals[8];
  int8_t q2_vals[8];
  float q_err_l1 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float u64k = vals[i] * inv_scale_p2 * FAST_Q3_RADIX2;
    const int qi = int(rint(u64k));
    const float r2 = (u64k - float(qi)) * FAST_Q3_INV_RADIX2;
    const int f2 = ((qi + 128) & 255) - 128;
    const int q1 = (qi - f2) >> 8;
    const int f1 = ((q1 + 128) & 255) - 128;
    const int f0 = (q1 - f1) >> 8;
    q0_vals[i] = int8_t(f0);
    q1_vals[i] = int8_t(f1);
    q2_vals[i] = int8_t(f2);
    q_err_l1 += fabs(r2) * scale_p2;
  }
  const float q_err_sum = simd_sum(q_err_l1);
  const float qk_err_bound = 128.0f * fabs(params.scale) * q_err_sum;
  const float qk_out_err = 128.0f * vs_hi * qk_err_bound;
  if (!isfinite(qk_err_bound) || (qk_err_bound > 0.05f)
      || !isfinite(qk_out_err) || (qk_out_err > 0.025f)) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_p0[d] = int8_t(0);
      out_p1[d] = int8_t(0);
      out_p2[d] = int8_t(0);
    }
    if (lane == 0) {
      q_row_scale[scale_idx] = float2(0.0f, 0.0f);
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(q_idx)] = uchar(1);
    }
    return;
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = int(lane) + i * 32;
    out_p0[d] = q0_vals[i];
    out_p1[d] = q1_vals[i];
    out_p2[d] = q2_vals[i];
  }
  if (lane == 0) {
    q_row_scale[scale_idx] = float2(row_scale, fast_qk_err_norm(qk_err_bound));
    need_exact_row[size_t(h) * size_t(params.nq) + size_t(q_idx)] = uchar(0);
  }
}

[[kernel]]
void ort_mlx_int8_dec_nax_fast_8sg_128(
    const device int8_t* query_scaled [[buffer(0)]],
    const device float2* q_row_scale [[buffer(1)]],
    const device int8_t* keys [[buffer(2)]],
    const device int8_t* values [[buffer(3)]],
    const device int* table [[buffer(4)]],
    const device int8_t* new_key [[buffer(5)]],
    const device int8_t* new_value [[buffer(6)]],
    const constant int* position [[buffer(7)]],
    device float* output [[buffer(8)]],
    device float* partial_sums [[buffer(9)]],
    device float* partial_maxima [[buffer(10)]],
    device float* partial_underflow [[buffer(11)]],
    device float* partial_prob_err [[buffer(12)]],
    const device float* value_scales [[buffer(13)]],
    constant Int8DecodeNaxFastParams& params [[buffer(14)]],
    device uint* fast_stats [[buffer(15)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NSG = 8;
  constexpr int R = 48;
  constexpr int ROWS_PER_SG = R / NSG;
  constexpr int BK = 128;
  constexpr int BKS = BK / 32;
  constexpr float PROB_SHIFT = FAST_PROB_SHIFT;
  constexpr float HALF_RNE_ERR = 0.00048828125f;
  constexpr float HALF_SUBNORM_TILE_ERR = 3.8146973e-6f;
  constexpr auto qk_mul_desc = matmul2d_descriptor(
      R, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(
      R, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_mul_desc, execution_simdgroups<NSG>> qk_mul;
  matmul2d<pv_desc, execution_simdgroups<NSG>> pv;

  const int kh = int(gid.x);
  const int partition = int(gid.z);
  const int nq = params.nq;
  const int past = position[0];
  const device int* row_table = table + size_t(position[1]) * params.table_width;
  const int total_end = past + nq;
  const int tiles = (total_end + BK - 1) / BK;
  const int tiles_per_part = (tiles + params.partitions - 1) / params.partitions;
  const int begin = partition * tiles_per_part * BK;
  const int end = min(total_end, (partition + 1) * tiles_per_part * BK);
  const int channel = kh * D;

  if (begin >= end) {
    if (params.record_fast_stats != 0 && tid == 0) {
      const size_t stat_base = (size_t(kh) * size_t(params.partitions) + size_t(partition)) * 3;
      fast_stats[stat_base + 0] = 0u;
      fast_stats[stat_base + 1] = 0u;
      fast_stats[stat_base + 2] = 0u;
    }
    if (tid < R) {
      const int row_in_kh = int(tid);
      const int q_idx = row_in_kh / G;
      const int g = row_in_kh % G;
      if (q_idx < nq) {
        const int h = kh * G + g;
        const size_t idx = size_t(h * nq + q_idx) * params.partitions + partition;
        partial_sums[idx] = 0.0f;
        partial_maxima[idx] = -INFINITY;
        partial_underflow[idx] = 0.0f;
        partial_prob_err[idx] = 0.0f;
      }
    }
    for (int r = 0; r < nq * G; ++r) {
      const int q_idx = r / G;
      const int g = r % G;
      const int h = kh * G + g;
      const size_t idx = size_t(h * nq + q_idx) * params.partitions + partition;
      output[idx * D + int(tid)] = 0.0f;
    }
    return;
  }

  threadgroup union {
    int4 align_vec[1];
    int iscore[R * BK];
    half prob[R * BK * 2];
  } sp_tg;
  threadgroup float q_sc_tg[R];
  threadgroup float carry_tg[R];
  threadgroup float peak_tg[R];
  threadgroup float sum_tg[R];
  threadgroup float underflow_tg[R];
  threadgroup float prob_err_tg[R];
  threadgroup float outlier_skip_err_tg[R];
  threadgroup float row_err_diff_tg[R];
  threadgroup float outlier_tg[R][2];
  threadgroup float t_outlier_tg[R][2];
  threadgroup uchar low_pv_cand_tg[R];
  threadgroup uchar row_big_tg[R];
  threadgroup uchar rescale_sg[NSG];
  threadgroup uchar pv2_sg[NSG];
  threadgroup float vs_sg_val[NSG];
  threadgroup int vs_sg_idx[NSG];

  const float avs = fabs(value_scales[channel + int(tid)]);
  {
    const float sg_max = simd_max(avs);
    const int sg_idx = simd_min((avs == sg_max) ? int(tid) : 256);
    if (lane == 0) {
      vs_sg_val[simd] = sg_max;
      vs_sg_idx[simd] = sg_idx;
    }
  }
  const size_t q_scale_base = size_t(kh) * size_t(R);
  if (tid < R) {
    q_sc_tg[tid] = q_row_scale[q_scale_base + tid].x;
    peak_tg[tid] = -INFINITY;
    sum_tg[tid] = 0.0f;
    underflow_tg[tid] = 0.0f;
    prob_err_tg[tid] = 0.0f;
    outlier_skip_err_tg[tid] = 0.0f;
    row_err_diff_tg[tid] = 0.0f;
    outlier_tg[tid][0] = 0.0f;
    outlier_tg[tid][1] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float kh_vs_hi = vs_sg_val[0];
  int out_c0 = vs_sg_idx[0];
  #pragma unroll
  for (int s = 1; s < NSG; ++s) {
    if (vs_sg_val[s] > kh_vs_hi || (vs_sg_val[s] == kh_vs_hi && vs_sg_idx[s] < out_c0)) {
      kh_vs_hi = vs_sg_val[s];
      out_c0 = vs_sg_idx[s];
    }
  }
  int out_c1 = -1;
  float vs_rest_hi = kh_vs_hi;
  if (kh_vs_hi > 0.075f) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m = (int(tid) == out_c0) ? -1.0f : avs;
    const float sg_max = simd_max(m);
    const int sg_idx = simd_min((m == sg_max) ? int(tid) : 256);
    if (lane == 0) {
      vs_sg_val[simd] = sg_max;
      vs_sg_idx[simd] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = vs_sg_val[0];
    out_c1 = vs_sg_idx[0];
    #pragma unroll
    for (int s = 1; s < NSG; ++s) {
      if (vs_sg_val[s] > v1 || (vs_sg_val[s] == v1 && vs_sg_idx[s] < out_c1)) {
        v1 = vs_sg_val[s];
        out_c1 = vs_sg_idx[s];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r_vs = (int(tid) == out_c0 || int(tid) == out_c1) ? 0.0f : avs;
    const float sg_rest = simd_max(r_vs);
    if (lane == 0) vs_sg_val[simd] = sg_rest;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vs_rest_hi = 0.0f;
    #pragma unroll
    for (int s = 0; s < NSG; ++s) {
      vs_rest_hi = max(vs_rest_hi, vs_sg_val[s]);
    }
  }

  const bool use_outlier_pv = (kh_vs_hi > 0.075f) && (vs_rest_hi <= 0.14f);
  const float pv_scale_hi = use_outlier_pv ? vs_rest_hi : kh_vs_hi;
  const bool need_pv2 = (pv_scale_hi > 0.075f);
  uint stat_total_tiles = 0u;
  uint stat_pv2_tiles = 0u;

  const size_t q_tile_base = size_t(kh) * size_t(3 * R) * D;
  auto ta0 = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(query_scaled) + q_tile_base,
      dextents<int, 2>(D, R),
      array<int, 2>{1, D});
  auto ta1 = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(query_scaled) + q_tile_base + size_t(R) * D,
      dextents<int, 2>(D, R),
      array<int, 2>{1, D});
  auto ta2 = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(query_scaled) + q_tile_base + size_t(2 * R) * D,
      dextents<int, 2>(D, R),
      array<int, 2>{1, D});
  auto t_iscore = tensor<threadgroup int, dextents<int, 2>, tensor_inline>(
      sp_tg.iscore, dextents<int, 2>(BK, R), array<int, 2>{1, BK});
  auto t_prob = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob, dextents<int, 2>(BK, R), array<int, 2>{1, 2 * BK});
  auto t_prob_lo = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob + BK, dextents<int, 2>(BK, R), array<int, 2>{1, 2 * BK});
  auto dummy_v = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(values),
      dextents<int, 2>(D, BK),
      array<int, 2>{1, KV * D});
  auto out = pv.template get_destination_cooperative_tensor<
      decltype(t_prob), decltype(dummy_v), float>();
  #pragma unroll
  for (uint i = 0; i < out.get_capacity(); ++i) out[i] = 0.0f;

  for (int pos = begin; pos < end; pos += BK) {
    stat_total_tiles += 1u;
    const bool full = (params.scatter_inplace != 0)
        || ((pos + BK <= past) && ((pos / PAGE) == ((pos + BK - 1) / PAGE)));
    const size_t page_base = full
        ? (size_t(row_table[pos / PAGE]) * PAGE + (pos % PAGE)) * KV * D + channel
        : 0;

    if (full) {
      auto tk = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
          const_cast<device int8_t*>(keys) + page_base,
          dextents<int, 2>(D, BK),
          array<int, 2>{1, KV * D});
      auto p = qk_mul.template get_destination_cooperative_tensor<
          decltype(ta0), decltype(tk), int>();
      auto fbits = qk_mul.template get_destination_cooperative_tensor<
          decltype(ta0), decltype(tk), int>();
      qk_mul.run(ta2, tk, p);
      #pragma unroll
      for (uint i = 0; i < p.get_capacity(); ++i) {
        fbits[i] = as_type<int>(float(p[i]) * FAST_Q3_INV_RADIX2);
      }
      qk_mul.run(ta1, tk, p);
      #pragma unroll
      for (uint i = 0; i < p.get_capacity(); ++i) {
        fbits[i] = as_type<int>(fma(float(p[i]), FAST_Q3_INV_RADIX1, as_type<float>(fbits[i])));
      }
      qk_mul.run(ta0, tk, p);
      #pragma unroll
      for (uint i = 0; i < p.get_capacity(); ++i) {
        fbits[i] = as_type<int>(float(p[i]) + as_type<float>(fbits[i]));
      }
      fbits.store(t_iscore);
    } else {
      for (int r = int(simd); r < R; r += NSG) {
        const int q_idx = r / G;
        const device int8_t* qp0 = query_scaled + q_tile_base + size_t(r) * D;
        const device int8_t* qp1 = query_scaled + q_tile_base + size_t(R + r) * D;
        const device int8_t* qp2 = query_scaled + q_tile_base + size_t(2 * R + r) * D;
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          const int tok = pos + col;
          float raw = 0.0f;
          if (q_idx < nq && tok < end) {
            const device int8_t* krow = tok < past
                ? keys + (size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel
                : new_key + size_t(tok - past) * KV * D + channel;
            const int s0 = int8_qk_dot_256(qp0, krow);
            const int s1 = int8_qk_dot_256(qp1, krow);
            const int s2 = int8_qk_dot_256(qp2, krow);
            raw = float(s0)
                + fma(float(s2), FAST_Q3_INV_RADIX2, float(s1) * FAST_Q3_INV_RADIX1);
          }
          sp_tg.iscore[r * BK + col] = as_type<int>(raw);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool needs_causal = (pos + BK > past);
    bool local_rescale = false;
    uchar local_pv2 = uchar(0);
    for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
      const int r = int(simd) + ri * NSG;
      const int q_idx = r / G;
      const int visible = (q_idx < nq) ? (past + q_idx + 1) : 0;
      const float qs = q_sc_tg[r];
      const bool row_nan = !isfinite(qs);
      float s[BKS];
      float lmax = -INFINITY;
      #pragma unroll
      for (int b = 0; b < BKS; ++b) {
        const int col = b * 32 + int(lane);
        const bool vis = needs_causal ? ((pos + col) < visible) : (q_idx < nq);
        const float raw = as_type<float>(sp_tg.iscore[r * BK + col]);
        s[b] = (!row_nan && vis) ? (raw * qs) : -INFINITY;
        lmax = max(lmax, s[b]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float row_max = simd_max(lmax);
      float pk = peak_tg[r];
      float c = 1.0f;
      if (!row_nan && row_max > pk + (pk > -INFINITY ? 5.0f : 0.0f)) {
        c = (pk > -INFINITY) ? fast_safe_exp2(pk - row_max) : 0.0f;
        pk = row_max;
        if (lane == 0) {
          peak_tg[r] = pk;
          sum_tg[r] *= c;
          underflow_tg[r] *= c;
          prob_err_tg[r] *= c;
          outlier_skip_err_tg[r] *= c;
          outlier_tg[r][0] *= c;
          outlier_tg[r][1] *= c;
        }
        local_rescale = true;
      }
      if (lane == 0) carry_tg[r] = c;
      const float pk_shifted = pk - PROB_SHIFT;
      float p_reg[BKS];
      float lsum = 0.0f;
      float luf = 0.0f;
      float lerr1 = 0.0f;
      const bool write_lo_eager = need_pv2 || !full;
      #pragma unroll
      for (int b = 0; b < BKS; ++b) {
        const int col = b * 32 + int(lane);
        const bool vis = needs_causal ? ((pos + col) < visible) : (q_idx < nq);
        const float p = (!row_nan && vis && pk > -INFINITY)
            ? fast_safe_exp2(s[b] - pk_shifted)
            : 0.0f;
        const half ph = half(p);
        p_reg[b] = p;
        lsum += p;
        const bool uf = (p > 0.0f && ph == half(0));
        if (uf) {
          luf += p;
        }
        sp_tg.prob[r * (2 * BK) + col] = ph;
        if (write_lo_eager) {
          const float rem = p - float(ph);
          if (!uf) {
            lerr1 += fabs(rem);
          }
          sp_tg.prob[r * (2 * BK) + BK + col] = half(rem);
        }
      }
      const float row_sum = simd_sum(lsum);
      const float row_uf = simd_sum(luf);
      const float prev_sum_s = sum_tg[r];
      const float new_sum_s = prev_sum_s + row_sum;
      const bool row_low_concentrated =
          !write_lo_eager && new_sum_s > 0.0f && new_sum_s <= 8.0f * exp2(PROB_SHIFT);
      if (row_low_concentrated) {
        #pragma unroll
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          const half ph = half(p_reg[b]);
          const float rem = p_reg[b] - float(ph);
          if (!(p_reg[b] > 0.0f && ph == half(0))) {
            lerr1 += fabs(rem);
          }
          sp_tg.prob[r * (2 * BK) + BK + col] = half(rem);
        }
      }
      const float row_err1_exact =
          (write_lo_eager || row_low_concentrated) ? simd_sum(lerr1) : 0.0f;
      const float row_sum_nz = max(0.0f, row_sum - row_uf);
      const float row_err_1p = (write_lo_eager || row_low_concentrated)
          ? row_err1_exact
          : min(row_sum_nz, fma(HALF_RNE_ERR, row_sum_nz, HALF_SUBNORM_TILE_ERR));
      const float row_err_2p =
          min(row_err_1p, fma(HALF_RNE_ERR, row_err_1p, HALF_SUBNORM_TILE_ERR));
      if (full && use_outlier_pv) {
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (row_sum > 0.0f) {
          const float skip_base = outlier_skip_err_tg[r];
          if (127.0f * kh_vs_hi * (skip_base + row_err_1p) > 5.0e-6f * new_sum_s) {
            #pragma unroll
            for (int b = 0; b < BKS; ++b) {
              const int col = b * 32 + int(lane);
              const float rem = p_reg[b] - float(half(p_reg[b]));
              const device int8_t* vp = values + page_base + size_t(col) * KV * D;
              t0 = fma(rem, float(vp[out_c0]), t0);
              t1 = fma(rem, float(vp[out_c1]), t1);
            }
          } else if (lane == 0) {
            outlier_skip_err_tg[r] = skip_base + row_err_1p;
          }
        }
        const float s0 = simd_sum(t0);
        const float s1 = simd_sum(t1);
        if (lane == 0) {
          t_outlier_tg[r][0] = s0;
          t_outlier_tg[r][1] = s1;
        }
      }
      if (lane == 0) {
        float base_err = prob_err_tg[r];
        if (row_sum_nz > 0.0f && prev_sum_s > 0.0f) {
          base_err += min(row_sum_nz, 6.0e-8f * new_sum_s);
        }
        sum_tg[r] = new_sum_s;
        underflow_tg[r] += row_uf;
        if (full) {
          low_pv_cand_tg[r] = uchar(0);
          row_big_tg[r] = uchar(0);
          if (row_err_1p > row_err_2p && new_sum_s > 0.0f) {
            if (fast_pv_tile_needs_residual(need_pv2, base_err, row_err_1p, pv_scale_hi, new_sum_s)) {
              local_pv2 |= uchar(1);
            } else if (fast_pv_low_scale_candidate(
                need_pv2, new_sum_s, pv_scale_hi, row_err_1p)) {
              low_pv_cand_tg[r] = uchar(1);
              local_pv2 |= uchar(2);
            }
          }
          prob_err_tg[r] = base_err + row_err_1p;
          row_err_diff_tg[r] = row_err_1p - row_err_2p;
        } else {
          low_pv_cand_tg[r] = uchar(0);
          prob_err_tg[r] = base_err + row_err_2p;
          row_err_diff_tg[r] = 0.0f;
          if (use_outlier_pv) {
            outlier_skip_err_tg[r] += row_err_2p;
          }
        }
      }
    }
    if (lane == 0) {
      rescale_sg[simd] = local_rescale ? uchar(1) : uchar(0);
      pv2_sg[simd] = local_pv2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uchar rescale_or = uchar(0);
    uchar pv2_flags = uchar(0);
    #pragma unroll
    for (int s = 0; s < NSG; ++s) {
      rescale_or |= rescale_sg[s];
      pv2_flags |= pv2_sg[s];
    }
    if (rescale_or != uchar(0)) {
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          out[i] *= carry_tg[out.get_multidimensional_index(i)[1]];
        }
      }
    }
    if (full) {
      auto tv = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
          const_cast<device int8_t*>(values) + page_base,
          dextents<int, 2>(D, BK),
          array<int, 2>{1, KV * D});
      pv.run(t_prob, tv, out);
      bool do_pv2 = ((pv2_flags & uchar(1)) != uchar(0));
      if (!do_pv2 && (pv2_flags & uchar(2)) != uchar(0)) {
        #pragma unroll
        for (uint i = 0; i < out.get_capacity(); ++i) {
          if (out.is_valid_element(i)) {
            const int r = out.get_multidimensional_index(i)[1];
            if (low_pv_cand_tg[r] != uchar(0)
                && fabs(out[i]) > 21.0f * 127.0f * prob_err_tg[r]) {
              row_big_tg[r] = uchar(1);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uchar local_cancel = uchar(0);
        if (tid < R && low_pv_cand_tg[tid] != uchar(0) && row_big_tg[tid] == uchar(0)) {
          local_cancel = uchar(1);
        }
        const uchar sg_cancel = uchar(simd_or(uint(local_cancel)));
        if (lane == 0) pv2_sg[simd] = sg_cancel;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uchar cancel_or = uchar(0);
        #pragma unroll
        for (int s = 0; s < NSG; ++s) cancel_or |= pv2_sg[s];
        do_pv2 = (cancel_or != uchar(0));
      }
      if (do_pv2) {
        if (!need_pv2) {
          for (int r = int(simd); r < R; r += NSG) {
            if (low_pv_cand_tg[r] == uchar(0)) {
              #pragma unroll
              for (int b = 0; b < BKS; ++b) {
                sp_tg.prob[r * (2 * BK) + BK + b * 32 + int(lane)] = half(0);
              }
              if (lane == 0) row_err_diff_tg[r] = 0.0f;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        stat_pv2_tiles += 1u;
        pv.run(t_prob_lo, tv, out);
        if (tid < R) {
          prob_err_tg[tid] = max(0.0f, prob_err_tg[tid] - row_err_diff_tg[tid]);
        }
      }
      if (use_outlier_pv && tid < R) {
        const bool row_got_pv2 = do_pv2 && (need_pv2 || low_pv_cand_tg[tid] != uchar(0));
        if (!row_got_pv2) {
          outlier_tg[tid][0] += t_outlier_tg[tid][0];
          outlier_tg[tid][1] += t_outlier_tg[tid][1];
        }
      }
    } else {
      stat_pv2_tiles += 1u;
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          auto coord = out.get_multidimensional_index(i);
          const int d = coord[0];
          const int r = coord[1];
          const int q_idx = r / G;
          if (q_idx < nq) {
            float acc = out[i];
            const int k_lim = min(BK, end - pos);
            for (int k = 0; k < k_lim; ++k) {
              const int tok = pos + k;
              const int8_t v = tok < past
                  ? values[(size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel + d]
                  : new_value[size_t(tok - past) * KV * D + channel + d];
              const float pw = float(sp_tg.prob[r * (2 * BK) + k])
                  + float(sp_tg.prob[r * (2 * BK) + BK + k]);
              acc += pw * float(v);
            }
            out[i] = acc;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (params.record_fast_stats != 0 && tid == 0) {
    const size_t stat_base = (size_t(kh) * size_t(params.partitions) + size_t(partition)) * 3;
    fast_stats[stat_base + 0] = stat_total_tiles;
    fast_stats[stat_base + 1] = 0u;
    fast_stats[stat_base + 2] = stat_pv2_tiles;
  }

  if (tid < R) {
    const int row_in_kh = int(tid);
    const int q_idx = row_in_kh / G;
    const int g = row_in_kh % G;
    if (q_idx < nq) {
      const int h = kh * G + g;
      const size_t idx = size_t(h * nq + q_idx) * params.partitions + partition;
      if (!isfinite(q_sc_tg[tid])) {
        partial_sums[idx] = NAN;
        partial_maxima[idx] = NAN;
        partial_underflow[idx] = 0.0f;
        partial_prob_err[idx] = 0.0f;
      } else {
        partial_sums[idx] = sum_tg[tid];
        partial_maxima[idx] = peak_tg[tid];
        partial_underflow[idx] = underflow_tg[tid];
        partial_prob_err[idx] = prob_err_tg[tid];
      }
    }
  }
  #pragma unroll
  for (uint i = 0; i < out.get_capacity(); ++i) {
    if (out.is_valid_element(i)) {
      auto coord = out.get_multidimensional_index(i);
      const int d = coord[0];
      const int r = coord[1];
      const int q_idx = r / G;
      const int g = r % G;
      if (q_idx < nq) {
        const int h = kh * G + g;
        const size_t idx = size_t(h * nq + q_idx) * params.partitions + partition;
        float val = out[i];
        if (use_outlier_pv) {
          if (d == out_c0) {
            val += outlier_tg[r][0];
          } else if (d == out_c1) {
            val += outlier_tg[r][1];
          }
        }
        output[idx * D + d] = val;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_dec_reduce_fast(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxima [[buffer(2)]],
    const device float* partial_underflow [[buffer(3)]],
    const device float* partial_prob_err [[buffer(4)]],
    const device float* value_scales [[buffer(5)]],
    device half* output [[buffer(6)]],
    device uchar* need_exact_row [[buffer(7)]],
    constant Int8DecodeNaxFastParams& params [[buffer(8)]],
    const device float2* q_row_scale [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NSG = 8;
  const uint h = gid.x;
  const uint row = gid.y;
  const int nq = params.nq;
  const int parts = params.partitions;
  const int kh = int(h) / G;
  const size_t base = (size_t(h) * nq + row) * parts;
  threadgroup float weights_tg[64];
  threadgroup uint row_nan_tg[1];
  threadgroup float u_norm_tg[1];
  threadgroup float e_norm_tg[1];
  threadgroup bool concentrated_tg[1];
  threadgroup uint sg_flag[NSG];
  threadgroup float sg_vs_max[NSG];
  threadgroup int sg_vs_idx[NSG];
  threadgroup float sg_vs_max2[NSG];
  threadgroup int sg_vs_idx2[NSG];
  threadgroup float sg_vs_rest[NSG];
  threadgroup float sg_out_max[NSG];
  threadgroup float sg_abs_max[NSG];

  if (sg == 0) {
    float maximum = -INFINITY;
    uint local_nan = 0u;
    for (int p = int(lane); p < parts; p += 32) {
      const float mx = maxima[base + p];
      const float sm = sums[base + p];
      if (isnan(mx) || isnan(sm)) {
        local_nan = 1u;
      } else {
        maximum = max(maximum, mx);
      }
    }
    const uint any_nan = simd_or(local_nan);
    maximum = simd_max(maximum);
    float sum = 0.0f;
    for (int p = int(lane); p < parts; p += 32) {
      const float mx = maxima[base + p];
      const float f = (any_nan == 0u && mx > -INFINITY)
          ? fast_safe_exp2(mx - maximum)
          : 0.0f;
      weights_tg[p] = f;
      sum += f * sums[base + p];
    }
    sum = simd_sum(sum);
    const float inv_sum = (sum == 0.0f) ? 0.0f : (1.0f / sum);
    float u_norm = 0.0f;
    float e_norm = 0.0f;
    for (int p = int(lane); p < parts; p += 32) {
      const float w = weights_tg[p] * inv_sum;
      weights_tg[p] = w;
      u_norm += w * partial_underflow[base + p];
      e_norm += w * partial_prob_err[base + p];
    }
    u_norm = simd_sum(u_norm);
    e_norm = simd_sum(e_norm);
    if (lane == 0) {
      row_nan_tg[0] = any_nan;
      u_norm_tg[0] = u_norm;
      e_norm_tg[0] = e_norm;
      concentrated_tg[0] = inv_sum > 0.125f * exp2(-FAST_PROB_SHIFT);
    }
  }

  const int d = int(tid);
  const float vs = value_scales[kh * D + d];
  const float abs_vs = fabs(vs);
  {
    const float sg_max = simd_max(abs_vs);
    const int sg_idx = simd_min((abs_vs == sg_max) ? d : 256);
    if (lane == 0) {
      sg_vs_max[sg] = sg_max;
      sg_vs_idx[sg] = sg_idx;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (row_nan_tg[0] != 0u) {
    output[(size_t(row) * H + h) * D + d] = half(NAN);
    return;
  }

  float kh_vs_hi = sg_vs_max[0];
  int out_c0 = sg_vs_idx[0];
  #pragma unroll
  for (int s = 1; s < NSG; ++s) {
    if (sg_vs_max[s] > kh_vs_hi || (sg_vs_max[s] == kh_vs_hi && sg_vs_idx[s] < out_c0)) {
      kh_vs_hi = sg_vs_max[s];
      out_c0 = sg_vs_idx[s];
    }
  }
  int out_c1 = -1;
  float vs_rest_hi = kh_vs_hi;
  if (kh_vs_hi > 0.075f) {
    const float m = (d == out_c0) ? -1.0f : abs_vs;
    const float sg_max = simd_max(m);
    const int sg_idx = simd_min((m == sg_max) ? d : 256);
    if (lane == 0) {
      sg_vs_max2[sg] = sg_max;
      sg_vs_idx2[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = sg_vs_max2[0];
    out_c1 = sg_vs_idx2[0];
    #pragma unroll
    for (int s = 1; s < NSG; ++s) {
      if (sg_vs_max2[s] > v1 || (sg_vs_max2[s] == v1 && sg_vs_idx2[s] < out_c1)) {
        v1 = sg_vs_max2[s];
        out_c1 = sg_vs_idx2[s];
      }
    }
    const float r_vs = (d == out_c0 || d == out_c1) ? 0.0f : abs_vs;
    const float sg_rest = simd_max(r_vs);
    if (lane == 0) sg_vs_rest[sg] = sg_rest;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vs_rest_hi = 0.0f;
    #pragma unroll
    for (int s = 0; s < NSG; ++s) {
      vs_rest_hi = max(vs_rest_hi, sg_vs_rest[s]);
    }
  }
  const bool use_outlier_pv = (kh_vs_hi > 0.075f) && (vs_rest_hi <= 0.14f);
  const float pv_scale_hi = use_outlier_pv ? vs_rest_hi : kh_vs_hi;

  float acc = 0.0f;
  float abs_acc = 0.0f;
  for (int p = 0; p < parts; ++p) {
    const float w = weights_tg[p];
    if (w != 0.0f) {
      const float term = w * partials[(base + p) * D + d];
      acc += term;
      abs_acc += fabs(term);
    }
  }
  const float out_val = acc * vs;
  output[(size_t(row) * H + h) * D + d] = half(out_val);

  const float abs_out = fabs(out_val);
  const float u_err_d = 127.0f * abs_vs * u_norm_tg[0];
  const bool is_outlier = use_outlier_pv && (d == out_c0 || d == out_c1);
  const float p_err_d = is_outlier ? 5.0e-6f : (127.0f * abs_vs * e_norm_tg[0]);
  const float c_err_d = 1e-5f * abs_acc * abs_vs;
  const uint bad_d = (!isfinite(abs_out) || !isfinite(u_err_d) || (u_err_d > 1e-4f)
      || fast_pv_channel_uncertain(p_err_d, abs_out)
      || !isfinite(c_err_d) || (c_err_d > 1e-4f && c_err_d > 0.005f * abs_out)) ? 1u : 0u;
  const uint sg_bad = simd_or(bad_d);
  const float out_m = simd_max(abs_out);
  const float abs_m = simd_max(abs_acc * abs_vs);
  if (lane == 0) {
    sg_flag[sg] = sg_bad;
    sg_out_max[sg] = out_m;
    sg_abs_max[sg] = abs_m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint any_bad = 0u;
    float out_amax = 0.0f;
    float abs_amax = 0.0f;
    #pragma unroll
    for (int s = 0; s < NSG; ++s) {
      any_bad |= sg_flag[s];
      out_amax = max(out_amax, sg_out_max[s]);
      abs_amax = max(abs_amax, sg_abs_max[s]);
    }
    const int g = int(h) % G;
    const float qk_err_norm =
        q_row_scale[size_t(kh) * size_t(48) + size_t(int(row) * G + g)].y;
    const float qk_out_err = 127.0f * kh_vs_hi * qk_err_norm;
    const float p_err = max(max(127.0f * pv_scale_hi * e_norm_tg[0],
        use_outlier_pv ? 5.0e-6f : 0.0f), qk_out_err);
    const float c_err = 1e-5f * abs_amax;
    const float p_err_floor = ((pv_scale_hi > 0.075f) || concentrated_tg[0]) ? 1e-5f : 5e-3f;
    if (any_bad != 0u
        || !isfinite(p_err) || (p_err > p_err_floor && p_err > 0.05f * out_amax)
        || !isfinite(c_err) || (c_err > 1e-7f && c_err > 0.005f * out_amax)) {
      need_exact_row[size_t(h) * size_t(nq) + size_t(row)] = uchar(1);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_pref_prescale_q_fast_gqa6(
    const device half* query [[buffer(0)]],
    const device float* key_scales [[buffer(1)]],
    const device float* value_scales [[buffer(2)]],
    device int8_t* query_scaled [[buffer(3)]],
    device float2* q_row_scale [[buffer(4)]],
    device uchar* need_exact_row [[buffer(5)]],
    constant Int8PrefillNaxFastParams& params [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int BQ = 48;
  const int h = int(gid.x);
  const int kh = h / G;
  const int g = h % G;
  const int r_tile = int(gid.y);
  const int r = r_tile * 8 + int(simd);
  const int q_tiles = (params.nq + 7) / 8;
  if (r_tile >= q_tiles) return;

  const int r_local = int(simd) * G + g;
  const size_t tile_base = (size_t(kh) * size_t(q_tiles) + size_t(r_tile)) * size_t(3 * BQ) * D;
  device int8_t* out_p0 = query_scaled + tile_base + size_t(r_local) * D;
  device int8_t* out_p1 = query_scaled + tile_base + size_t(BQ + r_local) * D;
  device int8_t* out_p2 = query_scaled + tile_base + size_t(2 * BQ + r_local) * D;
  const size_t scale_idx = size_t(kh) * size_t(q_tiles * BQ) + size_t(r_tile * BQ + r_local);

  if (r >= params.nq) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_p0[d] = int8_t(0);
      out_p1[d] = int8_t(0);
      out_p2[d] = int8_t(0);
    }
    if (lane == 0) {
      q_row_scale[scale_idx] = float2(0.0f, 0.0f);
    }
    return;
  }

  const int channel = kh * D;
  const device half* qrow = query + (size_t(h) * params.nq + r) * D;
  float vals[8];
  float lmax = 0.0f;
  float l1_prod = 0.0f;
  float ks_max = 0.0f;
  float ks_min_nz = FLT_MAX;
  float max_vs = 0.0f;
  uint bad = 0u;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = int(lane) + i * 32;
    const float qv = float(qrow[d]);
    const float ks = key_scales[channel + d];
    const float vs = value_scales[channel + d];
    const float v = qv * ks;
    vals[i] = v;
    if (!isfinite(qv) || df_is_subnormal_bits(qv)
        || !isfinite(ks) || df_is_subnormal_bits(ks)
        || !isfinite(v) || df_is_subnormal_bits(v)
        || (!df_is_zero_bits(qv) && !df_is_zero_bits(ks)
            && (df_is_zero_bits(v) || fabs(v) < 1e-35f))
        || !isfinite(vs) || df_is_subnormal_bits(vs)
        || (!df_is_zero_bits(vs) && fabs(vs) < 1e-30f)) {
      bad = 1u;
    } else {
      const float av = fabs(v);
      lmax = max(lmax, av);
      l1_prod += av;
      const float aks = fabs(ks);
      if (aks > 0.0f) {
        ks_max = max(ks_max, aks);
        ks_min_nz = min(ks_min_nz, aks);
      }
      max_vs = max(max_vs, fabs(vs));
    }
  }
  const float amax = simd_max(lmax);
  const float l1_sum = simd_sum(l1_prod);
  const float ks_hi = simd_max(ks_max);
  const float ks_lo = simd_min(ks_min_nz);
  const float vs_hi = simd_max(max_vs);
  const uint any_bad = simd_or(bad);
  const float l1_score_bound = 128.0f * fabs(params.scale) * l1_sum;

  const uint amax_exp = (amax > 0.0f) ? ((as_type<uint>(amax) >> 23) & 0xFFu) : 0u;
  const bool exp_ok = (amax == 0.0f) || (amax_exp >= 9u && amax_exp <= 253u);
  uint scale_exp = 0u;
  if (amax > 0.0f && exp_ok) {
    const uint base_exp = amax_exp - 6u;
    const float base_sc = as_type<float>(base_exp << 23);
    scale_exp = (amax >= 126.0f * base_sc) ? (base_exp + 1u) : base_exp;
  }
  const float scale_p2 = (amax > 0.0f && exp_ok) ? as_type<float>(scale_exp << 23) : 0.0f;
  const float inv_scale_p2 =
      (amax > 0.0f && exp_ok) ? as_type<float>((254u - scale_exp) << 23) : 0.0f;
  const float row_scale = scale_p2 * params.scale_log2e;

  const bool need_exact = (any_bad != 0u)
      || !isfinite(params.scale) || df_is_subnormal_bits(params.scale)
      || !(params.scale > 0.0f)
      || !isfinite(amax) || !exp_ok
      || !isfinite(l1_score_bound) || (l1_score_bound > 2048.0f)
      || (vs_hi > 1.0f)
      || (ks_hi > 0.0f && ks_lo < FLT_MAX && ks_hi > ks_lo * 1024.0f)
      || (amax > 0.0f && (!isfinite(row_scale) || df_is_subnormal_bits(row_scale)
          || fabs(row_scale) < 1e-24f || fabs(row_scale) > 1e20f));

  if (need_exact || amax == 0.0f) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_p0[d] = int8_t(0);
      out_p1[d] = int8_t(0);
      out_p2[d] = int8_t(0);
    }
    if (lane == 0) {
      q_row_scale[scale_idx] = float2(0.0f, 0.0f);
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(r)] =
          need_exact ? uchar(1) : uchar(0);
    }
    return;
  }

  int8_t q0_vals[8];
  int8_t q1_vals[8];
  int8_t q2_vals[8];
  float q_err_l1 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float u64k = vals[i] * inv_scale_p2 * FAST_Q3_RADIX2;
    const int qi = int(rint(u64k));
    const float r2 = (u64k - float(qi)) * FAST_Q3_INV_RADIX2;
    const int f2 = ((qi + 128) & 255) - 128;
    const int q1 = (qi - f2) >> 8;
    const int f1 = ((q1 + 128) & 255) - 128;
    const int f0 = (q1 - f1) >> 8;
    q0_vals[i] = int8_t(f0);
    q1_vals[i] = int8_t(f1);
    q2_vals[i] = int8_t(f2);
    q_err_l1 += fabs(r2) * scale_p2;
  }
  const float q_err_sum = simd_sum(q_err_l1);
  const float qk_err_bound = 128.0f * fabs(params.scale) * q_err_sum;
  const float qk_out_err = 128.0f * vs_hi * qk_err_bound;
  if (!isfinite(qk_err_bound) || (qk_err_bound > 0.05f)
      || !isfinite(qk_out_err) || (qk_out_err > 0.025f)) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_p0[d] = int8_t(0);
      out_p1[d] = int8_t(0);
      out_p2[d] = int8_t(0);
    }
    if (lane == 0) {
      q_row_scale[scale_idx] = float2(0.0f, 0.0f);
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(r)] = uchar(1);
    }
    return;
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = int(lane) + i * 32;
    out_p0[d] = q0_vals[i];
    out_p1[d] = q1_vals[i];
    out_p2[d] = q2_vals[i];
  }
  if (lane == 0) {
    q_row_scale[scale_idx] = float2(row_scale, fast_qk_err_norm(qk_err_bound));
    need_exact_row[size_t(h) * size_t(params.nq) + size_t(r)] = uchar(0);
  }
}

[[kernel]]
void ort_mlx_int8_pref_fast_48x128_8sg(
    const device int8_t* query_scaled [[buffer(0)]],
    const device float2* q_row_scale [[buffer(1)]],
    const device int8_t* keys [[buffer(2)]],
    const device int8_t* values [[buffer(3)]],
    const device int* table [[buffer(4)]],
    const device int8_t* new_key [[buffer(5)]],
    const device int8_t* new_value [[buffer(6)]],
    const constant int* position [[buffer(7)]],
    const device float* value_scales [[buffer(8)]],
    device half* output [[buffer(9)]],
    device uchar* need_exact_row [[buffer(10)]],
    constant Int8PrefillNaxFastParams& params [[buffer(11)]],
    device uint* fast_stats [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NSG = 8;
  constexpr int R = 48;
  constexpr int ROWS_PER_SG = R / NSG;
  constexpr int BK = 128;
  constexpr int BKS = BK / 32;
  constexpr float PROB_SHIFT = FAST_PROB_SHIFT;
  constexpr float HALF_RNE_ERR = 0.00048828125f;
  constexpr float HALF_SUBNORM_TILE_ERR = 3.8146973e-6f;
  constexpr auto qk_mul_desc = matmul2d_descriptor(
      R, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(
      R, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_mul_desc, execution_simdgroups<NSG>> qk_mul;
  matmul2d<pv_desc, execution_simdgroups<NSG>> pv;

  const int r_tile = int(gid.x);
  const int kh = int(gid.y);
  const int q_tiles = (params.nq + 7) / 8;
  const int row_base = r_tile * R;
  const int qt_start = r_tile * 8;
  if (qt_start >= params.nq) {
    if (params.record_fast_stats != 0 && tid == 0) {
      const size_t stat_base = (size_t(r_tile) * size_t(KV) + size_t(kh)) * 3;
      fast_stats[stat_base + 0] = 0u;
      fast_stats[stat_base + 1] = 0u;
      fast_stats[stat_base + 2] = 0u;
    }
    return;
  }
  const int qt_end = min(qt_start + 8, params.nq);
  const int past = position[0];
  const device int* row_table = table + size_t(position[1]) * params.table_width;
  const int total_end = past + qt_end;
  const int channel = kh * D;
  const size_t q_tile_base = (size_t(kh) * size_t(q_tiles) + size_t(r_tile)) * size_t(3 * R) * D;
  const size_t q_scale_base = size_t(kh) * size_t(q_tiles * R) + size_t(row_base);

  threadgroup union {
    int4 align_vec[1];
    int iscore[R * BK];
    half prob[R * BK * 2];
  } sp_tg;
  threadgroup float q_sc_tg[R];
  threadgroup float carry_tg[R];
  threadgroup float peak_tg[R];
  threadgroup float sum_tg[R];
  threadgroup float underflow_tg[R];
  threadgroup float prob_err_tg[R];
  threadgroup float fp32_err_tg[R];
  threadgroup float outlier_skip_err_tg[R];
  threadgroup float row_err_diff_tg[R];
  threadgroup float outlier_tg[R][2];
  threadgroup float t_outlier_tg[R][2];
  threadgroup uchar low_pv_cand_tg[R];
  threadgroup uchar row_big_tg[R];
  threadgroup uchar rescale_sg[NSG];
  threadgroup uchar pv2_sg[NSG];
  threadgroup float vs_sg_val[NSG];
  threadgroup int vs_sg_idx[NSG];

  const float avs = fabs(value_scales[channel + int(tid)]);
  {
    const float sg_max = simd_max(avs);
    const int sg_idx = simd_min((avs == sg_max) ? int(tid) : 256);
    if (lane == 0) {
      vs_sg_val[simd] = sg_max;
      vs_sg_idx[simd] = sg_idx;
    }
  }
  if (tid < R) {
    q_sc_tg[tid] = q_row_scale[q_scale_base + tid].x;
    peak_tg[tid] = -INFINITY;
    sum_tg[tid] = 0.0f;
    underflow_tg[tid] = 0.0f;
    prob_err_tg[tid] = 0.0f;
    fp32_err_tg[tid] = 0.0f;
    outlier_skip_err_tg[tid] = 0.0f;
    row_err_diff_tg[tid] = 0.0f;
    outlier_tg[tid][0] = 0.0f;
    outlier_tg[tid][1] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float kh_vs_hi = vs_sg_val[0];
  int out_c0 = vs_sg_idx[0];
  #pragma unroll
  for (int s = 1; s < NSG; ++s) {
    if (vs_sg_val[s] > kh_vs_hi || (vs_sg_val[s] == kh_vs_hi && vs_sg_idx[s] < out_c0)) {
      kh_vs_hi = vs_sg_val[s];
      out_c0 = vs_sg_idx[s];
    }
  }
  int out_c1 = -1;
  float vs_rest_hi = kh_vs_hi;
  if (kh_vs_hi > 0.075f) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m = (int(tid) == out_c0) ? -1.0f : avs;
    const float sg_max = simd_max(m);
    const int sg_idx = simd_min((m == sg_max) ? int(tid) : 256);
    if (lane == 0) {
      vs_sg_val[simd] = sg_max;
      vs_sg_idx[simd] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = vs_sg_val[0];
    out_c1 = vs_sg_idx[0];
    #pragma unroll
    for (int s = 1; s < NSG; ++s) {
      if (vs_sg_val[s] > v1 || (vs_sg_val[s] == v1 && vs_sg_idx[s] < out_c1)) {
        v1 = vs_sg_val[s];
        out_c1 = vs_sg_idx[s];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r_vs = (int(tid) == out_c0 || int(tid) == out_c1) ? 0.0f : avs;
    const float sg_rest = simd_max(r_vs);
    if (lane == 0) vs_sg_val[simd] = sg_rest;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vs_rest_hi = 0.0f;
    #pragma unroll
    for (int s = 0; s < NSG; ++s) {
      vs_rest_hi = max(vs_rest_hi, vs_sg_val[s]);
    }
  }

  const bool use_outlier_pv = (kh_vs_hi > 0.075f) && (vs_rest_hi <= 0.14f);
  const float pv_scale_hi = use_outlier_pv ? vs_rest_hi : kh_vs_hi;
  const bool need_pv2 = (pv_scale_hi > 0.075f);
  uint stat_total_tiles = 0u;
  uint stat_pv2_tiles = 0u;

  auto ta0 = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(query_scaled) + q_tile_base,
      dextents<int, 2>(D, R),
      array<int, 2>{1, D});
  auto ta1 = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(query_scaled) + q_tile_base + size_t(R) * D,
      dextents<int, 2>(D, R),
      array<int, 2>{1, D});
  auto ta2 = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(query_scaled) + q_tile_base + size_t(2 * R) * D,
      dextents<int, 2>(D, R),
      array<int, 2>{1, D});
  auto t_iscore = tensor<threadgroup int, dextents<int, 2>, tensor_inline>(
      sp_tg.iscore, dextents<int, 2>(BK, R), array<int, 2>{1, BK});
  auto t_prob = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob, dextents<int, 2>(BK, R), array<int, 2>{1, 2 * BK});
  auto t_prob_lo = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob + BK, dextents<int, 2>(BK, R), array<int, 2>{1, 2 * BK});
  auto dummy_v = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(values),
      dextents<int, 2>(D, BK),
      array<int, 2>{1, KV * D});
  auto out = pv.template get_destination_cooperative_tensor<
      decltype(t_prob), decltype(dummy_v), float>();
  #pragma unroll
  for (uint i = 0; i < out.get_capacity(); ++i) out[i] = 0.0f;

  for (int pos = 0; pos < total_end; pos += BK) {
    stat_total_tiles += 1u;
    const bool in_past_full = (params.scatter_inplace != 0)
        || ((pos + BK <= past) && ((pos / PAGE) == ((pos + BK - 1) / PAGE)));
    const bool in_new_full = (params.scatter_inplace == 0)
        && (pos >= past) && (pos + BK <= past + params.nq);
    const bool fast_tile = (params.scatter_inplace != 0) || in_past_full || in_new_full;
    const size_t page_base = in_past_full
        ? (size_t(row_table[pos / PAGE]) * PAGE + (pos % PAGE)) * KV * D + channel
        : 0;
    const device int8_t* k_tile_ptr = in_past_full
        ? (keys + page_base)
        : (in_new_full ? (new_key + size_t(pos - past) * KV * D + channel) : nullptr);
    const device int8_t* v_tile_ptr = in_past_full
        ? (values + page_base)
        : (in_new_full ? (new_value + size_t(pos - past) * KV * D + channel) : nullptr);

    if (fast_tile) {
      auto tk = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
          const_cast<device int8_t*>(k_tile_ptr),
          dextents<int, 2>(D, BK),
          array<int, 2>{1, KV * D});
      auto p = qk_mul.template get_destination_cooperative_tensor<
          decltype(ta0), decltype(tk), int>();
      auto fbits = qk_mul.template get_destination_cooperative_tensor<
          decltype(ta0), decltype(tk), int>();
      qk_mul.run(ta2, tk, p);
      #pragma unroll
      for (uint i = 0; i < p.get_capacity(); ++i) {
        fbits[i] = as_type<int>(float(p[i]) * FAST_Q3_INV_RADIX2);
      }
      qk_mul.run(ta1, tk, p);
      #pragma unroll
      for (uint i = 0; i < p.get_capacity(); ++i) {
        fbits[i] = as_type<int>(fma(float(p[i]), FAST_Q3_INV_RADIX1, as_type<float>(fbits[i])));
      }
      qk_mul.run(ta0, tk, p);
      #pragma unroll
      for (uint i = 0; i < p.get_capacity(); ++i) {
        fbits[i] = as_type<int>(float(p[i]) + as_type<float>(fbits[i]));
      }
      fbits.store(t_iscore);
    } else {
      for (int r = int(simd); r < R; r += NSG) {
        const int row_in_kh = row_base + r;
        const int qt = row_in_kh / G;
        const device int8_t* qp0 = query_scaled + q_tile_base + size_t(r) * D;
        const device int8_t* qp1 = query_scaled + q_tile_base + size_t(R + r) * D;
        const device int8_t* qp2 = query_scaled + q_tile_base + size_t(2 * R + r) * D;
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          const int tok = pos + col;
          float raw = 0.0f;
          if (qt < params.nq && tok < total_end) {
            const device int8_t* krow = tok < past
                ? keys + (size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel
                : new_key + size_t(tok - past) * KV * D + channel;
            const int s0 = int8_qk_dot_256(qp0, krow);
            const int s1 = int8_qk_dot_256(qp1, krow);
            const int s2 = int8_qk_dot_256(qp2, krow);
            raw = float(s0)
                + fma(float(s2), FAST_Q3_INV_RADIX2, float(s1) * FAST_Q3_INV_RADIX1);
          }
          sp_tg.iscore[r * BK + col] = as_type<int>(raw);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool needs_causal = (pos + BK > past + qt_start);
    bool local_rescale = false;
    uchar local_pv2 = uchar(0);
    for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
      const int r = int(simd) + ri * NSG;
      const int row_in_kh = row_base + r;
      const int qt = row_in_kh / G;
      const int visible = (qt < params.nq) ? (past + qt + 1) : 0;
      const float qs = q_sc_tg[r];
      const bool row_nan = !isfinite(qs);
      float s[BKS];
      float lmax = -INFINITY;
      #pragma unroll
      for (int b = 0; b < BKS; ++b) {
        const int col = b * 32 + int(lane);
        const bool vis = needs_causal ? ((pos + col) < visible) : (qt < params.nq);
        const float raw = as_type<float>(sp_tg.iscore[r * BK + col]);
        s[b] = (!row_nan && vis) ? (raw * qs) : -INFINITY;
        lmax = max(lmax, s[b]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float row_max = simd_max(lmax);
      float pk = peak_tg[r];
      float c = 1.0f;
      if (!row_nan && row_max > pk + (pk > -INFINITY ? 5.0f : 0.0f)) {
        c = (pk > -INFINITY) ? fast_safe_exp2(pk - row_max) : 0.0f;
        pk = row_max;
        if (lane == 0) {
          peak_tg[r] = pk;
          sum_tg[r] *= c;
          underflow_tg[r] *= c;
          prob_err_tg[r] *= c;
          fp32_err_tg[r] *= c;
          outlier_skip_err_tg[r] *= c;
          outlier_tg[r][0] *= c;
          outlier_tg[r][1] *= c;
        }
        local_rescale = true;
      }
      if (lane == 0) carry_tg[r] = c;
      const float pk_shifted = pk - PROB_SHIFT;
      float p_reg[BKS];
      float lsum = 0.0f;
      float luf = 0.0f;
      float lerr1 = 0.0f;
      const bool write_lo_eager = need_pv2 || !fast_tile;
      #pragma unroll
      for (int b = 0; b < BKS; ++b) {
        const int col = b * 32 + int(lane);
        const bool vis = needs_causal ? ((pos + col) < visible) : (qt < params.nq);
        const float p = (!row_nan && vis && pk > -INFINITY)
            ? fast_safe_exp2(s[b] - pk_shifted)
            : 0.0f;
        const half ph = half(p);
        p_reg[b] = p;
        lsum += p;
        const bool uf = (p > 0.0f && ph == half(0));
        if (uf) {
          luf += p;
        }
        sp_tg.prob[r * (2 * BK) + col] = ph;
        if (write_lo_eager) {
          const float rem = p - float(ph);
          if (!uf) {
            lerr1 += fabs(rem);
          }
          sp_tg.prob[r * (2 * BK) + BK + col] = half(rem);
        }
      }
      const float row_sum = simd_sum(lsum);
      const float row_uf = simd_sum(luf);
      const float prev_sum_s = sum_tg[r];
      const float new_sum_s = prev_sum_s + row_sum;
      const bool row_low_concentrated =
          !write_lo_eager && new_sum_s > 0.0f && new_sum_s <= 8.0f * exp2(PROB_SHIFT);
      if (row_low_concentrated) {
        #pragma unroll
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          const half ph = half(p_reg[b]);
          const float rem = p_reg[b] - float(ph);
          if (!(p_reg[b] > 0.0f && ph == half(0))) {
            lerr1 += fabs(rem);
          }
          sp_tg.prob[r * (2 * BK) + BK + col] = half(rem);
        }
      }
      const float row_err1_exact =
          (write_lo_eager || row_low_concentrated) ? simd_sum(lerr1) : 0.0f;
      const float row_sum_nz = max(0.0f, row_sum - row_uf);
      const float row_err_1p = (write_lo_eager || row_low_concentrated)
          ? row_err1_exact
          : min(row_sum_nz, fma(HALF_RNE_ERR, row_sum_nz, HALF_SUBNORM_TILE_ERR));
      const float row_err_2p =
          min(row_err_1p, fma(HALF_RNE_ERR, row_err_1p, HALF_SUBNORM_TILE_ERR));
      if (fast_tile && use_outlier_pv) {
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (row_sum > 0.0f) {
          const float skip_base = outlier_skip_err_tg[r];
          if (127.0f * kh_vs_hi * (skip_base + row_err_1p) > 5.0e-6f * new_sum_s) {
            #pragma unroll
            for (int b = 0; b < BKS; ++b) {
              const int col = b * 32 + int(lane);
              const float rem = p_reg[b] - float(half(p_reg[b]));
              const device int8_t* vp = v_tile_ptr + size_t(col) * KV * D;
              t0 = fma(rem, float(vp[out_c0]), t0);
              t1 = fma(rem, float(vp[out_c1]), t1);
            }
          } else if (lane == 0) {
            outlier_skip_err_tg[r] = skip_base + row_err_1p;
          }
        }
        const float s0 = simd_sum(t0);
        const float s1 = simd_sum(t1);
        if (lane == 0) {
          t_outlier_tg[r][0] = s0;
          t_outlier_tg[r][1] = s1;
        }
      }
      if (lane == 0) {
        if (row_sum_nz > 0.0f && prev_sum_s > 0.0f) {
          // BK=128 performs 8 inner K=16 NAX MMA accumulation steps into FP32 `out`.
          fp32_err_tg[r] += min(row_sum_nz, 4.8e-7f * new_sum_s);
        }
        sum_tg[r] = new_sum_s;
        underflow_tg[r] += row_uf;
        const float base_err = prob_err_tg[r];
        if (fast_tile) {
          low_pv_cand_tg[r] = uchar(0);
          row_big_tg[r] = uchar(0);
          if (row_err_1p > row_err_2p && new_sum_s > 0.0f) {
            if (fast_pv_tile_needs_residual(need_pv2, base_err, row_err_1p, pv_scale_hi, new_sum_s)) {
              local_pv2 |= uchar(1);
            } else if (fast_pv_low_scale_candidate(
                need_pv2, new_sum_s, pv_scale_hi, row_err_1p)) {
              low_pv_cand_tg[r] = uchar(1);
              local_pv2 |= uchar(2);
            }
          }
          prob_err_tg[r] = base_err + row_err_1p;
          row_err_diff_tg[r] = row_err_1p - row_err_2p;
        } else {
          low_pv_cand_tg[r] = uchar(0);
          prob_err_tg[r] = base_err + row_err_2p;
          row_err_diff_tg[r] = 0.0f;
          if (use_outlier_pv) {
            outlier_skip_err_tg[r] += row_err_2p;
          }
        }
      }
    }
    if (lane == 0) {
      rescale_sg[simd] = local_rescale ? uchar(1) : uchar(0);
      pv2_sg[simd] = local_pv2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uchar rescale_or = uchar(0);
    uchar pv2_flags = uchar(0);
    #pragma unroll
    for (int s = 0; s < NSG; ++s) {
      rescale_or |= rescale_sg[s];
      pv2_flags |= pv2_sg[s];
    }
    if (rescale_or != uchar(0)) {
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          out[i] *= carry_tg[out.get_multidimensional_index(i)[1]];
        }
      }
    }
    if (fast_tile) {
      auto tv = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
          const_cast<device int8_t*>(v_tile_ptr),
          dextents<int, 2>(D, BK),
          array<int, 2>{1, KV * D});
      pv.run(t_prob, tv, out);
      bool do_pv2 = ((pv2_flags & uchar(1)) != uchar(0));
      if (!do_pv2 && (pv2_flags & uchar(2)) != uchar(0)) {
        #pragma unroll
        for (uint i = 0; i < out.get_capacity(); ++i) {
          if (out.is_valid_element(i)) {
            const int r = out.get_multidimensional_index(i)[1];
            if (low_pv_cand_tg[r] != uchar(0)
                && fabs(out[i]) > 21.0f * 127.0f * prob_err_tg[r]) {
              row_big_tg[r] = uchar(1);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uchar local_cancel = uchar(0);
        if (tid < R && low_pv_cand_tg[tid] != uchar(0) && row_big_tg[tid] == uchar(0)) {
          local_cancel = uchar(1);
        }
        const uchar sg_cancel = uchar(simd_or(uint(local_cancel)));
        if (lane == 0) pv2_sg[simd] = sg_cancel;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uchar cancel_or = uchar(0);
        #pragma unroll
        for (int s = 0; s < NSG; ++s) cancel_or |= pv2_sg[s];
        do_pv2 = (cancel_or != uchar(0));
      }
      if (do_pv2) {
        if (!need_pv2) {
          for (int r = int(simd); r < R; r += NSG) {
            if (low_pv_cand_tg[r] == uchar(0)) {
              #pragma unroll
              for (int b = 0; b < BKS; ++b) {
                sp_tg.prob[r * (2 * BK) + BK + b * 32 + int(lane)] = half(0);
              }
              if (lane == 0) row_err_diff_tg[r] = 0.0f;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        stat_pv2_tiles += 1u;
        pv.run(t_prob_lo, tv, out);
        if (tid < R) {
          prob_err_tg[tid] = max(0.0f, prob_err_tg[tid] - row_err_diff_tg[tid]);
        }
      }
      if (use_outlier_pv && tid < R) {
        const bool row_got_pv2 = do_pv2 && (need_pv2 || low_pv_cand_tg[tid] != uchar(0));
        if (!row_got_pv2) {
          outlier_tg[tid][0] += t_outlier_tg[tid][0];
          outlier_tg[tid][1] += t_outlier_tg[tid][1];
        }
      }
    } else {
      stat_pv2_tiles += 1u;
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          auto coord = out.get_multidimensional_index(i);
          const int d = coord[0];
          const int r = coord[1];
          const int qt = (row_base + r) / G;
          if (qt < params.nq) {
            float acc = out[i];
            const int k_lim = min(BK, total_end - pos);
            for (int k = 0; k < k_lim; ++k) {
              const int tok = pos + k;
              const int8_t v = tok < past
                  ? values[(size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel + d]
                  : new_value[size_t(tok - past) * KV * D + channel + d];
              const float pw = float(sp_tg.prob[r * (2 * BK) + k])
                  + float(sp_tg.prob[r * (2 * BK) + BK + k]);
              acc += pw * float(v);
            }
            out[i] = acc;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (params.record_fast_stats != 0 && tid == 0) {
    const size_t stat_base = (size_t(r_tile) * size_t(KV) + size_t(kh)) * 3;
    fast_stats[stat_base + 0] = stat_total_tiles;
    fast_stats[stat_base + 1] = 0u;
    fast_stats[stat_base + 2] = stat_pv2_tiles;
  }

  #pragma unroll
  for (uint i = 0; i < out.get_capacity(); ++i) {
    if (out.is_valid_element(i)) {
      auto coord = out.get_multidimensional_index(i);
      const int d = coord[0];
      const int r = coord[1];
      const int row_in_kh = row_base + r;
      const int qt = row_in_kh / G;
      const int g = row_in_kh % G;
      if (qt < params.nq) {
        const int h = kh * G + g;
        float val = out[i];
        if (use_outlier_pv) {
          if (d == out_c0) {
            val += outlier_tg[r][0];
          } else if (d == out_c1) {
            val += outlier_tg[r][1];
          }
        }
        const float res = !isfinite(q_sc_tg[r])
            ? NAN
            : (val * (sum_tg[r] > 0.0f ? (1.0f / sum_tg[r]) : 0.0f) * value_scales[channel + d]);
        output[(size_t(qt) * H + h) * D + d] = half(res);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  for (int r = int(simd); r < R; r += NSG) {
    const int row_in_kh = row_base + r;
    const int qt = row_in_kh / G;
    if (qt >= params.nq || !isfinite(q_sc_tg[r]) || !(sum_tg[r] > 0.0f)) {
      continue;
    }
    const int g = row_in_kh % G;
    const int h = kh * G + g;
    const float inv_sum = 1.0f / sum_tg[r];
    const bool concentrated = inv_sum > 0.125f * exp2(-PROB_SHIFT);
    const float u_norm = underflow_tg[r] * inv_sum;
    const float e_norm = prob_err_tg[r] * inv_sum;
    const float out_skip_norm = outlier_skip_err_tg[r] * inv_sum;
    const size_t row_off = (size_t(qt) * H + h) * D;
    uint local_bad = (!isfinite(u_norm) || !isfinite(e_norm) || !isfinite(out_skip_norm)) ? 1u : 0u;
    float local_out_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      const float abs_vs = fabs(value_scales[channel + d]);
      const float abs_out = fabs(float(output[row_off + d]));
      local_out_max = max(local_out_max, abs_out);
      const float u_err_d = 127.0f * abs_vs * u_norm;
      const bool is_outlier = use_outlier_pv && (d == out_c0 || d == out_c1);
      const float p_err_d = is_outlier
          ? (127.0f * abs_vs * out_skip_norm)
          : (127.0f * abs_vs * e_norm);
      if (!isfinite(abs_out) || !isfinite(u_err_d) || (u_err_d > 1e-4f)
          || fast_pv_channel_uncertain(p_err_d, abs_out)) {
        local_bad = 1u;
      }
    }
    const uint row_bad = simd_or(local_bad);
    const float out_amax = simd_max(local_out_max);
    const float p_err_out = use_outlier_pv ? (127.0f * kh_vs_hi * out_skip_norm) : 0.0f;
    const float qk_out_err = 127.0f * kh_vs_hi * q_row_scale[q_scale_base + r].y;
    const float p_err = max(max(127.0f * pv_scale_hi * e_norm, p_err_out), qk_out_err);
    const float f_err = 127.0f * kh_vs_hi * (fp32_err_tg[r] * inv_sum);
    const float p_err_floor = (need_pv2 || concentrated) ? 1e-5f : 5e-3f;
    if (lane == 0
        && (row_bad != 0u || !isfinite(p_err) || (p_err > p_err_floor && p_err > 0.05f * out_amax)
            || !isfinite(f_err) || (f_err > 1e-5f && f_err > 0.05f * out_amax))) {
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(qt)] = uchar(1);
    }
  }
}
