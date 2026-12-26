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
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int E = D / 32;
  const int h = int(tgid.x);
  const int q_idx = int(tgid.y);
  if (params.conditional_overlay != 0
      && need_exact_row[size_t(h) * size_t(params.nq) + size_t(q_idx)] == 0u) {
    return;
  }
  const int kh = h / G;
  const int past = position[0];
  const int batch_row = position[1];
  const int total = past + q_idx + 1;
  const size_t table_base = size_t(batch_row) * size_t(params.table_width);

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

// =========================================================================
// Default single-pass FP16/FP32 Metal 4.0 NAX fast path (pv_mode == 0).
// Dispatched by default for standard LLM scale
// regimes without double-float / Kulisch multi-plane cancellation passes.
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
};

struct Int8PrefillNaxFastParams {
  int nq;
  int nq_pad;
  int table_width;
  int scatter_inplace;
  float scale;
  float scale_log2e;
};

// =========================================================================
// DECODE (NQ in [1..8]): Prescale Q [24, NQ, 256] -> [4, 48, 256]
// Normalizes each row by its FP32 max-abs so query_scaled stays in [-1, 1]
// regardless of key_scales magnitude, preserving FP16 precision without
// overflow/underflow. Per-row scale (amax * scale * log2(e)) is applied in FP32.
// Flags ill-conditioned / non-finite / out-of-range rows in `need_exact_row`
// so `pref_exact_df` overlays only those rows without penalizing normal LLM rows.
// Row mapping inside each KV head kh: r = g * 8 + q_idx (g in 0..5, q_idx in 0..7).
// =========================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_dec_prescale_q_fast(
    const device half* query [[buffer(0)]],
    const device float* key_scales [[buffer(1)]],
    const device float* value_scales [[buffer(2)]],
    device half* query_scaled_hi [[buffer(3)]],
    device half* query_scaled_lo [[buffer(4)]],
    device float* q_row_scale_hi [[buffer(5)]],
    device float* q_row_scale_lo [[buffer(6)]],
    device uchar* need_exact_row [[buffer(7)]],
    constant Int8DecodeNaxFastParams& params [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int kh = int(gid.x);
  const int g = int(gid.y);
  const int q_idx = int(simd);
  const int r = g * 8 + q_idx;
  const int row_all = kh * 48 + r;
  device half* out_hi = query_scaled_hi + size_t(row_all) * D;
  device half* out_lo = query_scaled_lo + size_t(row_all) * D;

  if (q_idx >= params.nq) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_hi[d] = half(0);
      out_lo[d] = half(0);
    }
    if (lane == 0) {
      q_row_scale_hi[row_all] = 0.0f;
      q_row_scale_lo[row_all] = 0.0f;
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
  const bool exp_ok = (amax == 0.0f) || (amax_exp >= 2u && amax_exp <= 253u);
  const float amax_p2 = (amax > 0.0f && exp_ok) ? as_type<float>(amax_exp << 23) : 0.0f;
  const float inv_amax_p2 = (amax > 0.0f && exp_ok) ? as_type<float>((254u - amax_exp) << 23) : 0.0f;
  const float row_scale_hi = amax_p2 * params.scale_log2e;

  bool need_exact = (any_bad != 0u)
      || !isfinite(params.scale) || df_is_subnormal_bits(params.scale)
      || !(params.scale > 0.0f)
      || !isfinite(amax) || !exp_ok
      || !isfinite(l1_score_bound) || (l1_score_bound > 2048.0f)
      || (vs_hi > 1.0f)
      || (ks_hi > 0.0f && ks_lo < FLT_MAX && ks_hi > ks_lo * 1024.0f)
      || (amax > 0.0f && (!isfinite(row_scale_hi) || df_is_subnormal_bits(row_scale_hi)
          || fabs(row_scale_hi) < 1e-24f || fabs(row_scale_hi) > 1e20f));

  if (need_exact || amax == 0.0f) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_hi[d] = half(0);
      out_lo[d] = half(0);
    }
    if (lane == 0) {
      q_row_scale_hi[row_all] = 0.0f;
      q_row_scale_lo[row_all] = 0.0f;
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(q_idx)] =
          need_exact ? uchar(1) : uchar(0);
    }
    return;
  }

  // Exact power-of-two 2-plane decomposition: 22 exact mantissa bits for Q * key_scales.
  // Route small channels (|sv| < 2^-11) into the low plane without widening lo_amax
  // (large-channel half rounding remainders are already <= 2^-11), so tiny channels are
  // isolated from FP32 accumulation rounding against large canceling channels in prod_hi.
  half qh_vals[8];
  float rems[8];
  float lo_lmax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float sv = vals[i] * inv_amax_p2;
    const half qh = (fabs(sv) >= 0.00048828125f) ? half(sv) : half(0);
    qh_vals[i] = qh;
    const float rem = fma(-float(qh), amax_p2, vals[i]);
    rems[i] = rem;
    lo_lmax = max(lo_lmax, fabs(rem));
  }
  const float lo_amax = simd_max(lo_lmax);
  const uint lo_exp = (lo_amax > 0.0f) ? ((as_type<uint>(lo_amax) >> 23) & 0xFFu) : 0u;
  const bool use_lo = (lo_amax > 0.0f) && (lo_exp >= 2u && lo_exp <= 253u);
  const float lo_p2_cand = use_lo ? as_type<float>(lo_exp << 23) : 0.0f;
  const float lo_scale_cand = lo_p2_cand * params.scale_log2e;
  const bool lo_active = use_lo && isfinite(lo_scale_cand)
      && !df_is_subnormal_bits(lo_scale_cand)
      && fabs(lo_scale_cand) >= 1e-24f && fabs(lo_scale_cand) <= 1e20f;
  const float lo_amax_p2 = lo_active ? lo_p2_cand : 0.0f;
  const float inv_lo_amax_p2 = lo_active ? as_type<float>((254u - lo_exp) << 23) : 0.0f;
  const float row_scale_lo = lo_active ? lo_scale_cand : 0.0f;

  half ql_vals[8];
  float q_err_l1 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const half ql = lo_active ? half(rems[i] * inv_lo_amax_p2) : half(0);
    ql_vals[i] = ql;
    q_err_l1 += fabs(lo_active ? fma(-float(ql), lo_amax_p2, rems[i]) : rems[i]);
  }
  const float q_err_sum = simd_sum(q_err_l1);
  // Include both 2-plane quantization error and worst-case FP32 partial-sum rounding
  // (<= 0.5 * ulp(0.5 * l1_score_bound) = 2^-25 * l1_score_bound) scaled by value range.
  const float qk_err_bound =
      128.0f * fabs(params.scale) * q_err_sum + 2.9802322e-8f * l1_score_bound;
  if (!isfinite(qk_err_bound) || (qk_err_bound * 128.0f * vs_hi > 5e-3f)) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_hi[d] = half(0);
      out_lo[d] = half(0);
    }
    if (lane == 0) {
      q_row_scale_hi[row_all] = 0.0f;
      q_row_scale_lo[row_all] = 0.0f;
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(q_idx)] = uchar(1);
    }
    return;
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = int(lane) + i * 32;
    out_hi[d] = qh_vals[i];
    out_lo[d] = ql_vals[i];
  }
  if (lane == 0) {
    q_row_scale_hi[row_all] = row_scale_hi;
    q_row_scale_lo[row_all] = row_scale_lo;
    need_exact_row[size_t(h) * size_t(params.nq) + size_t(q_idx)] = uchar(0);
  }
}

// =========================================================================
// DECODE (NQ in [1..8]): Metal 4.0 MPP NAX dec_8sg_128
// 8 simdgroups, BK=128, 24 KiB union score/prob, 2-plane QK (hi+lo) + 1-pass PV.
// Reads live past = position[0] and batch_row = position[1] directly on GPU.
// =========================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_dec_nax_fast_8sg_128(
    const device half* query_scaled_hi [[buffer(0)]],
    const device half* query_scaled_lo [[buffer(1)]],
    const device float* q_row_scale_hi [[buffer(2)]],
    const device float* q_row_scale_lo [[buffer(3)]],
    const device int8_t* keys [[buffer(4)]],
    const device int8_t* values [[buffer(5)]],
    const device int* table [[buffer(6)]],
    const device int8_t* new_key [[buffer(7)]],
    const device int8_t* new_value [[buffer(8)]],
    const constant int* position [[buffer(9)]],
    device float* output [[buffer(10)]],
    device float* partial_sums [[buffer(11)]],
    device float* partial_maxima [[buffer(12)]],
    device float* partial_lost [[buffer(13)]],
    constant Int8DecodeNaxFastParams& params [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NSG = 8;
  constexpr int M = 48;
  constexpr int BK = 128;
  constexpr int BKS = BK / 32;
  constexpr auto qk_desc = matmul2d_descriptor(M, BK, D, false, true, false);
  constexpr auto pv_desc = matmul2d_descriptor(
      M, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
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
        partial_maxima[idx] = -INFINITY;
        partial_lost[idx] = 0.0f;
      }
    }
    return;
  }

  threadgroup union {
    float4 align_vec[1];
    float score[M * BK];
    half prob[M * BK * 2];
  } sp_tg;
  threadgroup float q_sc_hi_tg[M];
  threadgroup float q_sc_lo_tg[M];
  threadgroup float carry_tg[M];
  threadgroup float peak_tg[M];
  threadgroup float sum_tg[M];
  threadgroup float lost_tg[M];
  threadgroup float tile_rem_tg[M];
  threadgroup float tile_lost_tg[M];
  threadgroup uchar rescale_sg[NSG];
  threadgroup uchar prob_lo_sg[NSG];

  if (tid < M) {
    q_sc_hi_tg[tid] = q_row_scale_hi[kh * M + int(tid)];
    q_sc_lo_tg[tid] = q_row_scale_lo[kh * M + int(tid)];
    peak_tg[tid] = -INFINITY;
    sum_tg[tid] = 0.0f;
    lost_tg[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bool has_q_lo = false;
  for (int r = 0; r < M; ++r) {
    if (q_sc_lo_tg[r] != 0.0f) {
      has_q_lo = true;
      break;
    }
  }

  auto ta_hi = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half*>(query_scaled_hi) + kh * M * D,
      dextents<int, 2>(D, M),
      array<int, 2>{1, D});
  auto ta_lo = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half*>(query_scaled_lo) + kh * M * D,
      dextents<int, 2>(D, M),
      array<int, 2>{1, D});
  auto t_scores = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
      sp_tg.score, dextents<int, 2>(BK, M), array<int, 2>{1, BK});
  auto t_prob_hi = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob, dextents<int, 2>(BK, M), array<int, 2>{1, 2 * BK});
  auto t_prob_lo = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob + BK, dextents<int, 2>(BK, M), array<int, 2>{1, 2 * BK});
  auto dummy_v = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(values),
      dextents<int, 2>(D, BK),
      array<int, 2>{1, KV * D});
  auto out = pv.template get_destination_cooperative_tensor<
      decltype(t_prob_hi), decltype(dummy_v), float>();
  #pragma unroll
  for (uint i = 0; i < out.get_capacity(); ++i) out[i] = 0.0f;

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
      {
        auto prod_hi = qk.template get_destination_cooperative_tensor<
            decltype(ta_hi), decltype(tk), float>();
        qk.run(ta_hi, tk, prod_hi);
        #pragma unroll
        for (uint i = 0; i < prod_hi.get_capacity(); ++i) {
          if (prod_hi.is_valid_element(i)) {
            prod_hi[i] *= q_sc_hi_tg[prod_hi.get_multidimensional_index(i)[1]];
          }
        }
        prod_hi.store(t_scores);
      }
      if (has_q_lo) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto prod_lo = qk.template get_destination_cooperative_tensor<
            decltype(ta_lo), decltype(tk), float>();
        qk.run(ta_lo, tk, prod_lo);
        #pragma unroll
        for (uint i = 0; i < prod_lo.get_capacity(); ++i) {
          if (prod_lo.is_valid_element(i)) {
            auto coord = prod_lo.get_multidimensional_index(i);
            const int col = coord[0];
            const int r = coord[1];
            sp_tg.score[r * BK + col] =
                fma(prod_lo[i], q_sc_lo_tg[r], sp_tg.score[r * BK + col]);
          }
        }
      }
    } else {
      for (int r = int(simd); r < M; r += NSG) {
        const int q_idx = r % 8;
        const device half* qrow_hi = query_scaled_hi + (kh * M + r) * D;
        const device half* qrow_lo = query_scaled_lo + (kh * M + r) * D;
        const float qs_hi = q_sc_hi_tg[r];
        const float qs_lo = q_sc_lo_tg[r];
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          const int tok = pos + col;
          float acc_hi = 0.0f;
          float acc_lo = 0.0f;
          if (q_idx < nq && tok < end) {
            const device int8_t* krow = tok < past
                ? keys + (size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel
                : new_key + size_t(tok - past) * KV * D + channel;
            for (int d = 0; d < D; d += 4) {
              const float4 kv = float4(*reinterpret_cast<const device char4*>(krow + d));
              acc_hi += dot(
                  float4(*reinterpret_cast<const device half4*>(qrow_hi + d)), kv);
              if (qs_lo != 0.0f) {
                acc_lo += dot(
                    float4(*reinterpret_cast<const device half4*>(qrow_lo + d)), kv);
              }
            }
          }
          sp_tg.score[r * BK + col] = fma(acc_lo, qs_lo, acc_hi * qs_hi);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool local_rescale = false;
    bool local_prob_lo = false;
    for (int r = int(simd); r < M; r += NSG) {
      const int q_idx = r % 8;
      const int visible = (q_idx < nq) ? (past + q_idx + 1) : 0;
      const bool row_nan = !isfinite(q_sc_hi_tg[r]) || !isfinite(q_sc_lo_tg[r]);
      float s[BKS];
      float lmax = -INFINITY;
      #pragma unroll
      for (int b = 0; b < BKS; ++b) {
        const int col = b * 32 + int(lane);
        const bool vis = (pos + col) < visible;
        s[b] = (!row_nan && vis) ? sp_tg.score[r * BK + col] : -INFINITY;
        lmax = max(lmax, s[b]);
      }
      // Ensure all lanes finish reading sp_tg.score for row r before overwriting sp_tg.prob.
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float row_max = simd_max(lmax);
      float pk = peak_tg[r];
      float c = 1.0f;
      if (!row_nan && row_max > pk + (pk > -INFINITY ? 8.0f : 0.0f)) {
        c = (pk > -INFINITY) ? fast_safe_exp2(pk - row_max) : 0.0f;
        pk = row_max;
        if (lane == 0) {
          peak_tg[r] = pk;
          sum_tg[r] *= c;
          lost_tg[r] *= c;
        }
        local_rescale = true;
      }
      if (lane == 0) carry_tg[r] = c;
      float lsum = 0.0f;
      float lrem = 0.0f;
      float llost = 0.0f;
      #pragma unroll
      for (int b = 0; b < BKS; ++b) {
        const int col = b * 32 + int(lane);
        const bool vis = (pos + col) < visible;
        const float p = (!row_nan && vis && pk > -INFINITY)
            ? fast_safe_exp2(s[b] - pk)
            : 0.0f;
        const half ph = half(p);
        const float p_rem = p - float(ph);
        const half pl = half(p_rem);
        lsum += p;
        lrem += fabs(p_rem);
        llost += fabs(p_rem - float(pl));
        sp_tg.prob[r * (2 * BK) + col] = ph;
        sp_tg.prob[r * (2 * BK) + BK + col] = pl;
      }
      const float row_sum = simd_sum(lsum);
      const float row_rem = simd_sum(lrem);
      const float row_lost = simd_sum(llost);
      if (lane == 0) {
        const float new_sum = sum_tg[r] + row_sum;
        sum_tg[r] = new_sum;
        tile_rem_tg[r] = row_rem;
        tile_lost_tg[r] = row_lost;
        // vs_hi <= 1.0f is enforced by prescale; only run the 2nd PV plane when
        // skipping prob_lo would push the cumulative row error above 1.5e-3.
        if (row_rem > 0.0f
            && ((lost_tg[r] + row_rem) * 128.0f > 1.5e-3f * max(new_sum, 1.0f))) {
          local_prob_lo = true;
        }
      }
    }
    if (lane == 0) {
      rescale_sg[simd] = local_rescale ? uchar(1) : uchar(0);
      prob_lo_sg[simd] = local_prob_lo ? uchar(1) : uchar(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool any_rescale = ((rescale_sg[0] | rescale_sg[1] | rescale_sg[2] | rescale_sg[3]
        | rescale_sg[4] | rescale_sg[5] | rescale_sg[6] | rescale_sg[7]) != uchar(0));
    const bool any_prob_lo = ((prob_lo_sg[0] | prob_lo_sg[1] | prob_lo_sg[2] | prob_lo_sg[3]
        | prob_lo_sg[4] | prob_lo_sg[5] | prob_lo_sg[6] | prob_lo_sg[7]) != uchar(0));
    if (tid < M) {
      lost_tg[tid] += any_prob_lo ? tile_lost_tg[tid] : tile_rem_tg[tid];
    }
    if (any_rescale) {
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
      pv.run(t_prob_hi, tv, out);
      if (any_prob_lo) {
        pv.run(t_prob_lo, tv, out);
      }
    } else {
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          auto coord = out.get_multidimensional_index(i);
          const int d = coord[0];
          const int r = coord[1];
          const int q_idx = r % 8;
          if (q_idx < nq) {
            float acc = out[i];
            const int k_lim = min(BK, end - pos);
            for (int k = 0; k < k_lim; ++k) {
              const int tok = pos + k;
              const int8_t v = tok < past
                  ? values[(size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel + d]
                  : new_value[size_t(tok - past) * KV * D + channel + d];
              const float prob = any_prob_lo
                  ? (float(sp_tg.prob[r * (2 * BK) + k])
                      + float(sp_tg.prob[r * (2 * BK) + BK + k]))
                  : float(sp_tg.prob[r * (2 * BK) + k]);
              acc += prob * float(v);
            }
            out[i] = acc;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid < M) {
    const int g = int(tid) / 8;
    const int q_idx = int(tid) % 8;
    if (q_idx < nq) {
      const int h = kh * G + g;
      const size_t idx = size_t(h * nq + q_idx) * params.partitions + partition;
      if (!isfinite(q_sc_hi_tg[tid]) || !isfinite(q_sc_lo_tg[tid])) {
        partial_sums[idx] = NAN;
        partial_maxima[idx] = NAN;
        partial_lost[idx] = 0.0f;
      } else {
        partial_sums[idx] = sum_tg[tid];
        partial_maxima[idx] = peak_tg[tid];
        partial_lost[idx] = lost_tg[tid];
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
        output[idx * D + d] = out[i];
      }
    }
  }
}

// =========================================================================
// DECODE: Fast 256-thread, 1-barrier, 100%-coalesced partials reduction
// supporting up to 64 partitions, hoisting value_scales and writing direct
// [row, H, D] layout (eliminating post-attention transpose copy).
// =========================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_dec_reduce_fast(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxima [[buffer(2)]],
    const device float* partial_lost [[buffer(3)]],
    const device float* value_scales [[buffer(4)]],
    device half* output [[buffer(5)]],
    device uchar* need_exact_row [[buffer(6)]],
    constant Int8DecodeNaxFastParams& params [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = gid.x;
  const uint row = gid.y;
  const int nq = params.nq;
  const int parts = params.partitions;
  const int kh = int(h) / G;
  const size_t base = (size_t(h) * nq + row) * parts;
  threadgroup float weights_tg[64];
  threadgroup uint row_nan_tg[1];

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
    float lost = 0.0f;
    for (int p = int(lane); p < parts; p += 32) {
      const float mx = maxima[base + p];
      const float f = (any_nan == 0u && mx > -INFINITY)
          ? fast_safe_exp2(mx - maximum)
          : 0.0f;
      weights_tg[p] = f;
      sum += f * sums[base + p];
      lost += f * partial_lost[base + p];
    }
    sum = simd_sum(sum);
    lost = simd_sum(lost);
    const float inv_sum = (sum == 0.0f) ? 0.0f : (1.0f / sum);
    for (int p = int(lane); p < parts; p += 32) {
      weights_tg[p] *= inv_sum;
    }
    float lvs = 0.0f;
    for (int d = int(lane); d < D; d += 32) {
      lvs = max(lvs, fabs(value_scales[kh * D + d]));
    }
    const float vs_hi = simd_max(lvs);
    if (lane == 0) {
      row_nan_tg[0] = any_nan;
      if (any_nan == 0u && (lost * inv_sum) * 128.0f * vs_hi > 4e-3f) {
        need_exact_row[size_t(h) * size_t(nq) + size_t(row)] = uchar(1);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int d = int(tid);
  if (row_nan_tg[0] != 0u) {
    output[(size_t(row) * H + h) * D + d] = half(NAN);
    return;
  }
  float acc = 0.0f;
  for (int p = 0; p < parts; ++p) {
    const float w = weights_tg[p];
    if (w != 0.0f) {
      acc = fma(w, partials[(base + p) * D + d], acc);
    }
  }
  output[(size_t(row) * H + h) * D + d] = half(acc * value_scales[kh * D + d]);
}

// =========================================================================
// PREFILL (NQ > 8): Direct-Paged-INT8 NAX (prescale_q_gqa6 + thalf_48x128_8sg)
// 2-plane QK (hi+lo) + 1-pass PV, BK=128, exact power-of-two query normalization.
// =========================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_pref_prescale_q_fast_gqa6(
    const device half* query [[buffer(0)]],
    const device float* key_scales [[buffer(1)]],
    const device float* value_scales [[buffer(2)]],
    device half* query_scaled_hi [[buffer(3)]],
    device half* query_scaled_lo [[buffer(4)]],
    device float* q_row_scale_hi [[buffer(5)]],
    device float* q_row_scale_lo [[buffer(6)]],
    device uchar* need_exact_row [[buffer(7)]],
    constant Int8PrefillNaxFastParams& params [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int h = int(gid.x);
  const int kh = h / G;
  const int g = h % G;
  const int r = int(gid.y) * 8 + int(simd);
  if (r >= params.nq_pad) return;

  const int channel = kh * D;
  const size_t row_all = size_t(kh) * params.nq_pad * G + size_t(r) * G + g;
  device half* out_hi = query_scaled_hi + row_all * D;
  device half* out_lo = query_scaled_lo + row_all * D;

  if (r >= params.nq) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_hi[d] = half(0);
      out_lo[d] = half(0);
    }
    if (lane == 0) {
      q_row_scale_hi[row_all] = 0.0f;
      q_row_scale_lo[row_all] = 0.0f;
    }
    return;
  }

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
  const bool exp_ok = (amax == 0.0f) || (amax_exp >= 2u && amax_exp <= 253u);
  const float amax_p2 = (amax > 0.0f && exp_ok) ? as_type<float>(amax_exp << 23) : 0.0f;
  const float inv_amax_p2 = (amax > 0.0f && exp_ok) ? as_type<float>((254u - amax_exp) << 23) : 0.0f;
  const float row_scale_hi = amax_p2 * params.scale_log2e;

  const bool need_exact = (any_bad != 0u)
      || !isfinite(params.scale) || df_is_subnormal_bits(params.scale)
      || !(params.scale > 0.0f)
      || !isfinite(amax) || !exp_ok
      || !isfinite(l1_score_bound) || (l1_score_bound > 2048.0f)
      || (vs_hi > 1.0f)
      || (ks_hi > 0.0f && ks_lo < FLT_MAX && ks_hi > ks_lo * 1024.0f)
      || (amax > 0.0f && (!isfinite(row_scale_hi) || df_is_subnormal_bits(row_scale_hi)
          || fabs(row_scale_hi) < 1e-24f || fabs(row_scale_hi) > 1e20f));

  if (need_exact || amax == 0.0f) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_hi[d] = half(0);
      out_lo[d] = half(0);
    }
    if (lane == 0) {
      q_row_scale_hi[row_all] = 0.0f;
      q_row_scale_lo[row_all] = 0.0f;
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(r)] =
          need_exact ? uchar(1) : uchar(0);
    }
    return;
  }

  // Route small channels (|sv| < 2^-11) into the low plane without widening lo_amax
  // (large-channel half rounding remainders are already <= 2^-11), so tiny channels are
  // isolated from FP32 accumulation rounding against large canceling channels in prod_hi.
  half qh_vals[8];
  float rems[8];
  float lo_lmax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float sv = vals[i] * inv_amax_p2;
    const half qh = (fabs(sv) >= 0.00048828125f) ? half(sv) : half(0);
    qh_vals[i] = qh;
    const float rem = fma(-float(qh), amax_p2, vals[i]);
    rems[i] = rem;
    lo_lmax = max(lo_lmax, fabs(rem));
  }
  const float lo_amax = simd_max(lo_lmax);
  const uint lo_exp = (lo_amax > 0.0f) ? ((as_type<uint>(lo_amax) >> 23) & 0xFFu) : 0u;
  const bool use_lo = (lo_amax > 0.0f) && (lo_exp >= 2u && lo_exp <= 253u);
  const float lo_p2_cand = use_lo ? as_type<float>(lo_exp << 23) : 0.0f;
  const float lo_scale_cand = lo_p2_cand * params.scale_log2e;
  const bool lo_active = use_lo && isfinite(lo_scale_cand)
      && !df_is_subnormal_bits(lo_scale_cand)
      && fabs(lo_scale_cand) >= 1e-24f && fabs(lo_scale_cand) <= 1e20f;
  const float lo_amax_p2 = lo_active ? lo_p2_cand : 0.0f;
  const float inv_lo_amax_p2 = lo_active ? as_type<float>((254u - lo_exp) << 23) : 0.0f;
  const float row_scale_lo = lo_active ? lo_scale_cand : 0.0f;

  half ql_vals[8];
  float q_err_l1 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const half ql = lo_active ? half(rems[i] * inv_lo_amax_p2) : half(0);
    ql_vals[i] = ql;
    q_err_l1 += fabs(lo_active ? fma(-float(ql), lo_amax_p2, rems[i]) : rems[i]);
  }
  const float q_err_sum = simd_sum(q_err_l1);
  // Include both 2-plane quantization error and worst-case FP32 partial-sum rounding
  // (<= 0.5 * ulp(0.5 * l1_score_bound) = 2^-25 * l1_score_bound) scaled by value range.
  const float qk_err_bound =
      128.0f * fabs(params.scale) * q_err_sum + 2.9802322e-8f * l1_score_bound;
  if (!isfinite(qk_err_bound) || (qk_err_bound * 128.0f * vs_hi > 5e-3f)) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = int(lane) + i * 32;
      out_hi[d] = half(0);
      out_lo[d] = half(0);
    }
    if (lane == 0) {
      q_row_scale_hi[row_all] = 0.0f;
      q_row_scale_lo[row_all] = 0.0f;
      need_exact_row[size_t(h) * size_t(params.nq) + size_t(r)] = uchar(1);
    }
    return;
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = int(lane) + i * 32;
    out_hi[d] = qh_vals[i];
    out_lo[d] = ql_vals[i];
  }
  if (lane == 0) {
    q_row_scale_hi[row_all] = row_scale_hi;
    q_row_scale_lo[row_all] = row_scale_lo;
    need_exact_row[size_t(h) * size_t(params.nq) + size_t(r)] = uchar(0);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void ort_mlx_int8_pref_fast_48x128_8sg(
    const device half* query_scaled_hi [[buffer(0)]],
    const device half* query_scaled_lo [[buffer(1)]],
    const device float* q_row_scale_hi [[buffer(2)]],
    const device float* q_row_scale_lo [[buffer(3)]],
    const device int8_t* keys [[buffer(4)]],
    const device int8_t* values [[buffer(5)]],
    const device int* table [[buffer(6)]],
    const device int8_t* new_key [[buffer(7)]],
    const device int8_t* new_value [[buffer(8)]],
    const constant int* position [[buffer(9)]],
    const device float* value_scales [[buffer(10)]],
    device half* output [[buffer(11)]],
    device uchar* need_exact_row [[buffer(12)]],
    constant Int8PrefillNaxFastParams& params [[buffer(13)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NSG = 8;
  constexpr int BQ_TOK = 8;
  constexpr int BQ = BQ_TOK * G;
  constexpr int BK = 128;
  constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false);
  constexpr auto pv_desc = matmul2d_descriptor(
      BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<NSG>> qk;
  matmul2d<pv_desc, execution_simdgroups<NSG>> pv;

  const int q_blk = int(gid.x);
  const int kh = int(gid.y);
  const int qt_start = q_blk * BQ_TOK;
  if (qt_start >= params.nq) return;
  const int qt_end = min(qt_start + BQ_TOK, params.nq);
  const int past = position[0];
  const device int* row_table = table + size_t(position[1]) * params.table_width;
  const int total_end = past + qt_end;
  const int channel = kh * D;
  const size_t q_row_base = size_t(kh) * params.nq_pad * G + size_t(qt_start) * G;

  threadgroup union {
    float4 align_vec[1];
    float fscore[BQ * BK];
    half prob[BQ * BK * 2];
  } sp_tg;
  threadgroup float q_sc_hi_tg[BQ];
  threadgroup float q_sc_lo_tg[BQ];
  threadgroup float carry_tg[BQ];
  threadgroup float peak_tg[BQ];
  threadgroup float sum_tg[BQ];
  threadgroup float lost_tg[BQ];
  threadgroup float tile_rem_tg[BQ];
  threadgroup float tile_lost_tg[BQ];
  threadgroup float vs_sg[NSG];
  threadgroup uchar rescale_sg[NSG];
  threadgroup uchar prob_lo_sg[NSG];

  const float vs_lane_max = simd_max(fabs(value_scales[channel + int(tid)]));
  if (lane == 0) vs_sg[simd] = vs_lane_max;
  for (int r = int(tid); r < BQ; r += NSG * 32) {
    q_sc_hi_tg[r] = q_row_scale_hi[q_row_base + r];
    q_sc_lo_tg[r] = q_row_scale_lo[q_row_base + r];
    peak_tg[r] = -INFINITY;
    sum_tg[r] = 0.0f;
    lost_tg[r] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float vs_hi = max(
      max(max(vs_sg[0], vs_sg[1]), max(vs_sg[2], vs_sg[3])),
      max(max(vs_sg[4], vs_sg[5]), max(vs_sg[6], vs_sg[7])));
  bool has_q_lo = false;
  for (int r = 0; r < BQ; ++r) {
    if (q_sc_lo_tg[r] != 0.0f) {
      has_q_lo = true;
      break;
    }
  }

  auto ta_hi = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half*>(query_scaled_hi) + q_row_base * D,
      dextents<int, 2>(D, BQ),
      array<int, 2>{1, D});
  auto ta_lo = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half*>(query_scaled_lo) + q_row_base * D,
      dextents<int, 2>(D, BQ),
      array<int, 2>{1, D});
  auto t_fscores = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
      sp_tg.fscore, dextents<int, 2>(BK, BQ), array<int, 2>{1, BK});
  auto t_prob_hi = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob, dextents<int, 2>(BK, BQ), array<int, 2>{1, 2 * BK});
  auto t_prob_lo = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      sp_tg.prob + BK, dextents<int, 2>(BK, BQ), array<int, 2>{1, 2 * BK});
  auto dummy_v = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t*>(values),
      dextents<int, 2>(D, BK),
      array<int, 2>{1, KV * D});
  auto out = pv.template get_destination_cooperative_tensor<
      decltype(t_prob_hi), decltype(dummy_v), float>();
  #pragma unroll
  for (uint i = 0; i < out.get_capacity(); ++i) out[i] = 0.0f;

  for (int pos = 0; pos < total_end; pos += BK) {
    const bool in_past_full = (params.scatter_inplace != 0)
        || ((pos + BK <= past) && ((pos / PAGE) == ((pos + BK - 1) / PAGE)));
    const bool in_new_full = (params.scatter_inplace == 0)
        && (pos >= past) && (pos + BK <= past + params.nq);
    const bool fast_tile = (params.scatter_inplace != 0) || in_past_full || in_new_full;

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
      {
        auto prod_hi = qk.template get_destination_cooperative_tensor<
            decltype(ta_hi), decltype(tk), float>();
        qk.run(ta_hi, tk, prod_hi);
        #pragma unroll
        for (uint i = 0; i < prod_hi.get_capacity(); ++i) {
          if (prod_hi.is_valid_element(i)) {
            prod_hi[i] *= q_sc_hi_tg[prod_hi.get_multidimensional_index(i)[1]];
          }
        }
        prod_hi.store(t_fscores);
      }
      if (has_q_lo) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto prod_lo = qk.template get_destination_cooperative_tensor<
            decltype(ta_lo), decltype(tk), float>();
        qk.run(ta_lo, tk, prod_lo);
        #pragma unroll
        for (uint i = 0; i < prod_lo.get_capacity(); ++i) {
          if (prod_lo.is_valid_element(i)) {
            auto coord = prod_lo.get_multidimensional_index(i);
            const int col = coord[0];
            const int r = coord[1];
            sp_tg.fscore[r * BK + col] =
                fma(prod_lo[i], q_sc_lo_tg[r], sp_tg.fscore[r * BK + col]);
          }
        }
      }
    } else {
      for (int r = int(simd); r < BQ; r += NSG) {
        const int qt = qt_start + (r / G);
        const device half* qrow_hi = query_scaled_hi + (q_row_base + r) * D;
        const device half* qrow_lo = query_scaled_lo + (q_row_base + r) * D;
        const float qs_hi = q_sc_hi_tg[r];
        const float qs_lo = q_sc_lo_tg[r];
        for (int col = int(lane); col < BK; col += 32) {
          const int tok = pos + col;
          float acc_hi = 0.0f;
          float acc_lo = 0.0f;
          if (qt < params.nq && tok < total_end) {
            const device int8_t* krow = tok < past
                ? keys + (size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel
                : new_key + size_t(tok - past) * KV * D + channel;
            for (int d = 0; d < D; d += 4) {
              const float4 kv = float4(*reinterpret_cast<const device char4*>(krow + d));
              acc_hi += dot(
                  float4(*reinterpret_cast<const device half4*>(qrow_hi + d)), kv);
              if (qs_lo != 0.0f) {
                acc_lo += dot(
                    float4(*reinterpret_cast<const device half4*>(qrow_lo + d)), kv);
              }
            }
          }
          sp_tg.fscore[r * BK + col] = fma(acc_lo, qs_lo, acc_hi * qs_hi);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool needs_causal = (pos + BK > past + qt_start);
    bool local_rescale = false;
    bool local_prob_lo = false;
    if (!needs_causal) {
      for (int r = int(simd); r < BQ; r += NSG) {
        const bool row_nan = !isfinite(q_sc_hi_tg[r]) || !isfinite(q_sc_lo_tg[r]);
        const float4 sv = row_nan
            ? float4(-INFINITY)
            : reinterpret_cast<threadgroup float4*>(sp_tg.fscore + r * 128)[lane];
        // Ensure all lanes finish reading sp_tg.fscore for row r before overwriting sp_tg.prob.
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = simd_max(max(max(sv.x, sv.y), max(sv.z, sv.w)));
        float pk = peak_tg[r];
        float c = 1.0f;
        if (!row_nan && row_max > pk + (pk > -INFINITY ? 8.0f : 0.0f)) {
          c = (pk > -INFINITY) ? fast_safe_exp2(pk - row_max) : 0.0f;
          pk = row_max;
          if (lane == 0) {
            peak_tg[r] = pk;
            sum_tg[r] *= c;
            lost_tg[r] *= c;
          }
          local_rescale = true;
        }
        if (lane == 0) carry_tg[r] = c;
        const float4 pv4 = row_nan ? float4(0.0f) : fast_safe_exp2_4(sv - pk);
        const half4 ph4 = half4(pv4);
        const float4 prem4 = pv4 - float4(ph4);
        const half4 pl4 = half4(prem4);
        const float4 rem4 = fabs(prem4);
        const float4 err4 = fabs(prem4 - float4(pl4));
        const float row_sum = simd_sum((pv4.x + pv4.y) + (pv4.z + pv4.w));
        const float row_rem = simd_sum((rem4.x + rem4.y) + (rem4.z + rem4.w));
        const float row_lost = simd_sum((err4.x + err4.y) + (err4.z + err4.w));
        if (lane == 0) {
          const float new_sum = sum_tg[r] + row_sum;
          sum_tg[r] = new_sum;
          tile_rem_tg[r] = row_rem;
          tile_lost_tg[r] = row_lost;
          if (row_rem > 0.0f
              && ((lost_tg[r] + row_rem) * 128.0f * vs_hi > 1.5e-3f * max(new_sum, 1.0f))) {
            local_prob_lo = true;
          }
        }
        reinterpret_cast<threadgroup half4*>(sp_tg.prob + r * 256)[lane] = ph4;
        reinterpret_cast<threadgroup half4*>(sp_tg.prob + r * 256 + BK)[lane] = pl4;
      }
    } else {
      constexpr int BKS = BK / 32;
      for (int r = int(simd); r < BQ; r += NSG) {
        const int qt = qt_start + (r / G);
        const int visible = (qt < params.nq) ? (past + qt + 1) : 0;
        const bool row_nan = !isfinite(q_sc_hi_tg[r]) || !isfinite(q_sc_lo_tg[r]);
        float s[BKS];
        float lmax = -INFINITY;
        #pragma unroll
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          const bool vis = (pos + col) < visible;
          s[b] = (!row_nan && vis) ? sp_tg.fscore[r * BK + col] : -INFINITY;
          lmax = max(lmax, s[b]);
        }
        // Ensure all lanes finish reading sp_tg.fscore for row r before overwriting sp_tg.prob.
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = simd_max(lmax);
        float pk = peak_tg[r];
        float c = 1.0f;
        if (!row_nan && row_max > pk + (pk > -INFINITY ? 8.0f : 0.0f)) {
          c = (pk > -INFINITY) ? fast_safe_exp2(pk - row_max) : 0.0f;
          pk = row_max;
          if (lane == 0) {
            peak_tg[r] = pk;
            sum_tg[r] *= c;
            lost_tg[r] *= c;
          }
          local_rescale = true;
        }
        if (lane == 0) carry_tg[r] = c;
        float lsum = 0.0f;
        float lrem = 0.0f;
        float llost = 0.0f;
        #pragma unroll
        for (int b = 0; b < BKS; ++b) {
          const int col = b * 32 + int(lane);
          const bool vis = (pos + col) < visible;
          const float p = (!row_nan && vis && pk > -INFINITY)
              ? fast_safe_exp2(s[b] - pk)
              : 0.0f;
          const half ph = half(p);
          const float p_rem = p - float(ph);
          const half pl = half(p_rem);
          lsum += p;
          lrem += fabs(p_rem);
          llost += fabs(p_rem - float(pl));
          sp_tg.prob[r * (2 * BK) + col] = ph;
          sp_tg.prob[r * (2 * BK) + BK + col] = pl;
        }
        const float row_sum = simd_sum(lsum);
        const float row_rem = simd_sum(lrem);
        const float row_lost = simd_sum(llost);
        if (lane == 0) {
          const float new_sum = sum_tg[r] + row_sum;
          sum_tg[r] = new_sum;
          tile_rem_tg[r] = row_rem;
          tile_lost_tg[r] = row_lost;
          if (row_rem > 0.0f
              && ((lost_tg[r] + row_rem) * 128.0f * vs_hi > 1.5e-3f * max(new_sum, 1.0f))) {
            local_prob_lo = true;
          }
        }
      }
    }
    if (lane == 0) {
      rescale_sg[simd] = local_rescale ? uchar(1) : uchar(0);
      prob_lo_sg[simd] = local_prob_lo ? uchar(1) : uchar(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool any_rescale = ((rescale_sg[0] | rescale_sg[1] | rescale_sg[2] | rescale_sg[3]
        | rescale_sg[4] | rescale_sg[5] | rescale_sg[6] | rescale_sg[7]) != uchar(0));
    const bool any_prob_lo = ((prob_lo_sg[0] | prob_lo_sg[1] | prob_lo_sg[2] | prob_lo_sg[3]
        | prob_lo_sg[4] | prob_lo_sg[5] | prob_lo_sg[6] | prob_lo_sg[7]) != uchar(0));
    if (tid < BQ) {
      lost_tg[tid] += any_prob_lo ? tile_lost_tg[tid] : tile_rem_tg[tid];
    }
    if (any_rescale) {
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          out[i] *= carry_tg[out.get_multidimensional_index(i)[1]];
        }
      }
    }
    if (fast_tile) {
      auto tv = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
          const_cast<device int8_t*>(v_ptr),
          dextents<int, 2>(D, BK),
          array<int, 2>{1, KV * D});
      pv.run(t_prob_hi, tv, out);
      if (any_prob_lo) {
        pv.run(t_prob_lo, tv, out);
      }
    } else {
      #pragma unroll
      for (uint i = 0; i < out.get_capacity(); ++i) {
        if (out.is_valid_element(i)) {
          auto coord = out.get_multidimensional_index(i);
          const int d = coord[0];
          const int r = coord[1];
          const int qt = qt_start + (r / G);
          if (qt < params.nq) {
            float acc = out[i];
            const int k_lim = min(BK, total_end - pos);
            for (int k = 0; k < k_lim; ++k) {
              const int tok = pos + k;
              const int8_t v = tok < past
                  ? values[(size_t(row_table[tok / PAGE]) * PAGE + (tok % PAGE)) * KV * D + channel + d]
                  : new_value[size_t(tok - past) * KV * D + channel + d];
              const float prob = any_prob_lo
                  ? (float(sp_tg.prob[r * (2 * BK) + k])
                      + float(sp_tg.prob[r * (2 * BK) + BK + k]))
                  : float(sp_tg.prob[r * (2 * BK) + k]);
              acc += prob * float(v);
            }
            out[i] = acc;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid < BQ) {
    const int qt = qt_start + (int(tid) / G);
    const int g = int(tid) % G;
    if (qt < params.nq && sum_tg[tid] > 0.0f && isfinite(q_sc_hi_tg[tid]) && isfinite(q_sc_lo_tg[tid])) {
      if ((lost_tg[tid] / sum_tg[tid]) * 128.0f * vs_hi > 4e-3f) {
        const int h = kh * G + g;
        need_exact_row[size_t(h) * size_t(params.nq) + size_t(qt)] = uchar(1);
      }
    }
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
        const int h = kh * G + g;
        const float res = (!isfinite(q_sc_hi_tg[r]) || !isfinite(q_sc_lo_tg[r]))
            ? NAN
            : (out[i] * (sum_tg[r] > 0.0f ? (1.0f / sum_tg[r]) : 0.0f) * value_scales[channel + d]);
        output[(size_t(qt) * H + h) * D + d] = half(res);
      }
    }
  }
}
