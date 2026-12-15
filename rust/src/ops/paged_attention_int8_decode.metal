constexpr int D = 256, KV = 4, H = 24, BLOCK = 256;
constexpr int E = D / 32, GROUP = 2, TILE = 16;
uint h = threadgroup_position_in_grid.x * GROUP;
uint row = thread_position_in_grid.y;
uint local_row = thread_position_in_threadgroup.y;
bool active_row = row < uint(NQ);
uint partition = threadgroup_position_in_grid.z;
uint lane = thread_index_in_simdgroup;
uint kh = h / (H / KV);
int past = position[0];
int total = active_row ? (past + int(row) + 1) : 0;
size_t table_base = size_t(position[1]) * table_shape[1];
float q[GROUP][E], out[GROUP][E] = {}, out_lo[GROUP][E] = {};
int out_exp[GROUP][E] = {};
float max_term_log2[GROUP][E] = {};
uchar has_nz_term[GROUP][E] = {};
uchar v_flags[GROUP][E] = {};
OrtScore maximum[GROUP] = {ort_score_neg_inf(), ort_score_neg_inf()};
OrtScore minimum[GROUP] = {ort_score_pos_inf(), ort_score_pos_inf()};
float sum_hi[GROUP] = {}, sum_lo[GROUP] = {};
int sum_exp[GROUP] = {};
bool has_nan[GROUP] = {false, false};
float scale_val = as_type<float>(SCALE_BITS);
bool local_unsafe = ((as_type<uint>(scale_val) & 0x7FFFFFFFu) >= 0x7F800000u)
    || ort_is_subnormal_bits(scale_val)
    || (fabs(scale_val) > 1e18f)
    || (!ort_is_zero_bits(scale_val) && fabs(scale_val) < 1e-18f);
float local_max_vs = 0.0f;
float local_l1[GROUP] = {0.0f, 0.0f};
if (active_row) {
    for (int j = 0; j < E; ++j) {
        uint d = lane * E + j;
        float ks_d = key_scales[kh * D + d];
        float vs_d = value_scales[kh * D + d];
        if (((as_type<uint>(ks_d) & 0x7FFFFFFFu) >= 0x7F800000u)
            || ort_is_subnormal_bits(ks_d)
            || fabs(ks_d) > 1e18f
            || (!ort_is_zero_bits(ks_d) && fabs(ks_d) < 1e-18f)) {
            local_unsafe = true;
        }
        if (((as_type<uint>(vs_d) & 0x7FFFFFFFu) >= 0x7F800000u)
            || ort_is_subnormal_bits(vs_d)) {
            local_unsafe = true;
        } else {
            local_max_vs = max(local_max_vs, fabs(vs_d));
        }
        float ks = ks_d * scale_val;
        for (uint r = 0; r < GROUP; ++r) {
            float qv = float(query[((h + r) * NQ + row) * D + d]);
            if (((as_type<uint>(qv) & 0x7FFFFFFFu) >= 0x7F800000u)
                || ort_is_subnormal_bits(qv)) {
                local_unsafe = true;
            }
            float prod = ks * qv;
            q[r][j] = prod;
            float ap = fabs(prod);
            local_l1[r] += ap;
            if (((as_type<uint>(prod) & 0x7FFFFFFFu) >= 0x7F800000u)
                || ort_is_subnormal_bits(prod)
                || ap > 16.0f
                || (!ort_is_zero_bits(ks_d) && !ort_is_zero_bits(scale_val)
                    && !ort_is_zero_bits(qv)
                    && (ort_is_zero_bits(prod) || ap < 1e-18f))) {
                local_unsafe = true;
            }
        }
    }
}
float max_vs = simd_max(local_max_vs);
if (max_vs > 0.5f) {
    local_unsafe = true;
}
for (uint r = 0; r < GROUP; ++r) {
    float row_l1 = 127.0f * simd_sum(local_l1[r]);
    if (row_l1 > 2048.0f || (row_l1 * max_vs) > 256.0f) {
        local_unsafe = true;
    }
}
bool safe_prescale = !simd_any(local_unsafe);
threadgroup char cached_k[TILE * D], cached_v[TILE * D];
threadgroup uint max_acc_tg[TG_ROWS][GROUP][20];
threadgroup uint min_acc_tg[TG_ROWS][GROUP][20];
bool s_nan = ort_is_nan_bits(scale_val);
bool s_inf = ort_is_inf_bits(scale_val);
bool s_neg = (as_type<uint>(scale_val) & 0x80000000u) != 0u;
int es_scale = 0;
float ms_abs = 0.0f;
if (!safe_prescale && active_row) {
    if (!s_nan && !s_inf && !ort_is_zero_bits(scale_val)) {
        ms_abs = fabs(ort_unpack_finite_f32(scale_val, es_scale));
    }
    if (lane == 0) {
        for (uint r = 0; r < GROUP; ++r) {
            ort_kulisch_store_tg(max_acc_tg[local_row][r], ort_kulisch_neg_inf());
            ort_kulisch_store_tg(min_acc_tg[local_row][r], ort_kulisch_pos_inf());
        }
    }
}
constexpr int stride = CONTIGUOUS ? 1 : PARTITIONS;
int max_row_in_tg = min(int(threadgroup_position_in_grid.y) * TG_ROWS + TG_ROWS - 1, NQ - 1);
int begin = CONTIGUOUS ? int(partition) * BLOCK : int(partition);
int end = CONTIGUOUS ? min(begin + BLOCK, past + max_row_in_tg + 1) : past + max_row_in_tg + 1;
for (int start = begin; start < end; start += TILE * stride) {
    int count = min(int(TILE), (end - 1 - start) / stride + 1);
    for (int t = int(local_row); t < count; t += TG_ROWS) {
        int token = start + t * stride;
        if (token < past) {
            int page = table[table_base + token / BLOCK];
            size_t offset = ((size_t(page) * BLOCK + token % BLOCK) * KV + kh) * D;
            for (int j = 0; j < E; ++j) {
                uint d = lane * E + j;
                cached_k[t * D + d] = keys[offset + d];
                cached_v[t * D + d] = values[offset + d];
            }
        } else {
            size_t offset = (size_t(token - past) * KV + kh) * D;
            for (int j = 0; j < E; ++j) {
                uint d = lane * E + j;
                cached_k[t * D + d] = new_key[offset + d];
                cached_v[t * D + d] = new_value[offset + d];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active_row) {
        for (int t = 0; t < count && start + t * stride < total; ++t) {
            float v[E];
            for (int j = 0; j < E; ++j) {
                v[j] = float(cached_v[t * D + lane * E + j]);
            }
            if (safe_prescale) {
                float score[GROUP] = {};
                for (int j = 0; j < E; ++j) {
                    float k = float(cached_k[t * D + lane * E + j]);
                    for (uint r = 0; r < GROUP; ++r) {
                        score[r] += q[r][j] * k;
                    }
                }
                for (uint r = 0; r < GROUP; ++r) {
                    bool lane_nan = ort_is_nan_bits(score[r]);
                    float dot_f = simd_sum(score[r]);
                    bool dot_nan = simd_any(lane_nan) || ort_is_nan_bits(dot_f);
                    if (has_nan[r] || dot_nan) {
                        has_nan[r] = true;
                        continue;
                    }
                    OrtScore dot = ort_score_from_f32(dot_f);
                    if (ort_score_is_neg_inf(dot)) {
                        for (int j = 0; j < E; ++j) {
                            v_flags[r][j] |= 1u;
                        }
                        continue;
                    }
                    OrtScore prev_max = maximum[r];
                    OrtScore next_max = ort_score_gt(dot, prev_max) ? dot : prev_max;
                    OrtScore next_min = ort_score_lt(dot, minimum[r]) ? dot : minimum[r];
                    bool next_max_fin = ort_score_is_finite(next_max);
                    bool next_min_fin = ort_score_is_finite(next_min);
                    float span_nat = (next_max_fin && next_min_fin)
                        ? ort_score_sub_f32(next_max, next_min)
                        : 0.0f;
                    float2 diff_df = ort_score_sub_df(dot, next_max);
                    if (ort_is_nan_bits(diff_df.x) || ort_is_nan_bits(diff_df.y)) {
                        has_nan[r] = true;
                        continue;
                    }
                    bool zero_weight = (diff_df.x < -745.133219f)
                        || (next_max_fin && next_min_fin && span_nat > 745.133219f);
                    for (int j = 0; j < E; ++j) {
                        v_flags[r][j] |= zero_weight
                            ? 1u
                            : ((v[j] > 0.0f) ? 2u : ((v[j] < 0.0f) ? 4u : 1u));
                    }
                    float w_hi = 0.0f, w_lo = 0.0f;
                    int w_exp = 0;
                    ort_exp_scaled_df(diff_df, w_hi, w_lo, w_exp);
                    if (ort_score_is_neg_inf(prev_max)) {
                        sum_hi[r] = w_hi;
                        sum_lo[r] = w_lo;
                        sum_exp[r] = w_exp;
                        for (int j = 0; j < E; ++j) {
                            out[r][j] = 0.0f;
                            out_lo[r][j] = 0.0f;
                            out_exp[r][j] = 0;
                            if (!ort_is_zero_bits(w_hi) && v[j] != 0.0f) {
                                max_term_log2[r][j] = float(w_exp) + log2(w_hi * fabs(v[j]));
                                has_nz_term[r][j] = 1u;
                            } else {
                                max_term_log2[r][j] = 0.0f;
                                has_nz_term[r][j] = 0u;
                            }
                            ort_exp_df_add_scaled_f32(
                                out[r][j], out_lo[r][j], out_exp[r][j], w_hi, w_lo, w_exp, v[j]);
                        }
                    } else {
                        if (!ort_score_eq(prev_max, next_max)) {
                            float2 prev_diff_df = ort_score_sub_df(prev_max, next_max);
                            if (ort_is_nan_bits(prev_diff_df.x) || ort_is_nan_bits(prev_diff_df.y)) {
                                has_nan[r] = true;
                                continue;
                            }
                            float f_hi = 0.0f, f_lo = 0.0f;
                            int f_exp = 0;
                            ort_exp_scaled_df(prev_diff_df, f_hi, f_lo, f_exp);
                            ort_exp_df_mul_df(
                                sum_hi[r], sum_lo[r], sum_exp[r], f_hi, f_lo, f_exp);
                            float shift_log2 = prev_diff_df.x * 1.4426950408889634f;
                            for (int j = 0; j < E; ++j) {
                                ort_exp_df_mul_df(
                                    out[r][j], out_lo[r][j], out_exp[r][j], f_hi, f_lo, f_exp);
                                if (has_nz_term[r][j] != 0u) {
                                    max_term_log2[r][j] += shift_log2;
                                }
                            }
                        }
                        ort_exp_df_add(sum_hi[r], sum_lo[r], sum_exp[r], w_hi, w_lo, w_exp);
                        for (int j = 0; j < E; ++j) {
                            if (!ort_is_zero_bits(w_hi) && v[j] != 0.0f) {
                                float t_log2 = float(w_exp) + log2(w_hi * fabs(v[j]));
                                max_term_log2[r][j] = (has_nz_term[r][j] != 0u)
                                    ? max(max_term_log2[r][j], t_log2)
                                    : t_log2;
                                if (has_nz_term[r][j] < 3u) {
                                    has_nz_term[r][j] += 1u;
                                }
                            }
                            ort_exp_df_add_scaled_f32(
                                out[r][j], out_lo[r][j], out_exp[r][j], w_hi, w_lo, w_exp, v[j]);
                            if (!ort_is_zero_bits(out[r][j]) && !ort_is_nan_bits(out[r][j])) {
                                float o_log2 = float(out_exp[r][j]) + log2(fabs(out[r][j]));
                                max_term_log2[r][j] = (has_nz_term[r][j] != 0u)
                                    ? max(max_term_log2[r][j], o_log2)
                                    : o_log2;
                            }
                        }
                    }
                    maximum[r] = next_max;
                    minimum[r] = next_min;
                }
            } else {
                for (uint r = 0; r < GROUP; ++r) {
                    if (has_nan[r]) {
                        continue;
                    }
                    bool l_nan = false;
                    bool l_pinf = false;
                    bool l_ninf = false;
                    bool l_fin = false;
                    long acc[19] = {};
                    for (int j = 0; j < E; ++j) {
                        uint d = lane * E + j;
                        int ki = int(cached_k[t * D + d]);
                        float ks_d = key_scales[kh * D + d];
                        float qv = float(query[((h + r) * NQ + row) * D + d]);
                        bool c_nan = s_nan || ort_is_nan_bits(ks_d) || ort_is_nan_bits(qv);
                        bool c_inf = s_inf || ort_is_inf_bits(ks_d) || ort_is_inf_bits(qv);
                        bool c_zero = ort_is_zero_bits(scale_val) || ort_is_zero_bits(ks_d)
                            || ort_is_zero_bits(qv) || (ki == 0);
                        if (c_nan || (c_inf && c_zero)) {
                            l_nan = true;
                        } else if (c_inf) {
                            uint sign = (as_type<uint>(scale_val) ^ as_type<uint>(ks_d)
                                         ^ as_type<uint>(qv) ^ ((ki < 0) ? 0x80000000u : 0u))
                                & 0x80000000u;
                            if (sign != 0u) {
                                l_ninf = true;
                            } else {
                                l_pinf = true;
                            }
                        } else if (!c_zero) {
                            ort_kulisch_add_term(acc, qv, ks_d, ki);
                            l_fin = true;
                        }
                    }
                    bool g_nan = simd_any(l_nan);
                    bool g_pinf = simd_any(l_pinf);
                    bool g_ninf = simd_any(l_ninf);
                    bool g_fin = simd_any(l_fin);
                    if (g_nan || (g_pinf && g_ninf)) {
                        has_nan[r] = true;
                        continue;
                    }
                    if (g_ninf) {
                        for (int j = 0; j < E; ++j) {
                            v_flags[r][j] |= 1u;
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
                        OrtKulisch prev_max_k = ort_kulisch_load_tg(max_acc_tg[local_row][r]);
                        OrtKulisch prev_min_k = ort_kulisch_load_tg(min_acc_tg[local_row][r]);
                        OrtKulisch next_max_k = ort_kulisch_gt(dot_k, prev_max_k) ? dot_k : prev_max_k;
                        OrtKulisch next_min_k = ort_kulisch_lt(dot_k, prev_min_k) ? dot_k : prev_min_k;
                        bool next_max_fin = ort_kulisch_is_finite(next_max_k);
                        bool next_min_fin = ort_kulisch_is_finite(next_min_k);
                        l_span_nat = (next_max_fin && next_min_fin)
                            ? ort_kulisch_diff_f32(next_max_k, next_min_k, ms_abs, es_scale)
                            : 0.0f;
                        float2 l_diff = ort_kulisch_diff_df(dot_k, next_max_k, ms_abs, es_scale);
                        l_diff_hi = l_diff.x;
                        l_diff_lo = l_diff.y;
                        bool prev_neg_inf = ort_kulisch_is_neg_inf(prev_max_k);
                        float2 l_prev_diff = prev_neg_inf
                            ? float2(0.0f, 0.0f)
                            : ort_kulisch_diff_df(prev_max_k, next_max_k, ms_abs, es_scale);
                        l_prev_diff_hi = l_prev_diff.x;
                        l_prev_diff_lo = l_prev_diff.y;
                        l_flags = (prev_neg_inf ? 1 : 0)
                            | ((next_max_fin && next_min_fin) ? 2 : 0)
                            | (ort_kulisch_eq(prev_max_k, next_max_k) ? 4 : 0);
                        if (!ort_is_nan_bits(l_diff_hi) && !ort_is_nan_bits(l_diff_lo)) {
                            ort_kulisch_store_tg(max_acc_tg[local_row][r], next_max_k);
                            ort_kulisch_store_tg(min_acc_tg[local_row][r], next_min_k);
                        }
                    }
                    float span_nat = simd_broadcast(l_span_nat, 0);
                    float2 diff_df = float2(
                        simd_broadcast(l_diff_hi, 0),
                        simd_broadcast(l_diff_lo, 0));
                    float2 prev_diff_df = float2(
                        simd_broadcast(l_prev_diff_hi, 0),
                        simd_broadcast(l_prev_diff_lo, 0));
                    int flags = simd_broadcast(l_flags, 0);
                    bool prev_neg_inf = (flags & 1) != 0;
                    bool both_fin = (flags & 2) != 0;
                    bool eq_max = (flags & 4) != 0;
                    if (ort_is_nan_bits(diff_df.x) || ort_is_nan_bits(diff_df.y)) {
                        has_nan[r] = true;
                        continue;
                    }
                    bool zero_weight = (diff_df.x < -745.133219f)
                        || (both_fin && span_nat > 745.133219f);
                    for (int j = 0; j < E; ++j) {
                        v_flags[r][j] |= zero_weight
                            ? 1u
                            : ((v[j] > 0.0f) ? 2u : ((v[j] < 0.0f) ? 4u : 1u));
                    }
                    float w_hi = 0.0f, w_lo = 0.0f;
                    int w_exp = 0;
                    ort_exp_scaled_df(diff_df, w_hi, w_lo, w_exp);
                    if (prev_neg_inf) {
                        sum_hi[r] = w_hi;
                        sum_lo[r] = w_lo;
                        sum_exp[r] = w_exp;
                        for (int j = 0; j < E; ++j) {
                            out[r][j] = 0.0f;
                            out_lo[r][j] = 0.0f;
                            out_exp[r][j] = 0;
                            if (!ort_is_zero_bits(w_hi) && v[j] != 0.0f) {
                                max_term_log2[r][j] = float(w_exp) + log2(w_hi * fabs(v[j]));
                                has_nz_term[r][j] = 1u;
                            } else {
                                max_term_log2[r][j] = 0.0f;
                                has_nz_term[r][j] = 0u;
                            }
                            ort_exp_df_add_scaled_f32(
                                out[r][j], out_lo[r][j], out_exp[r][j], w_hi, w_lo, w_exp, v[j]);
                        }
                    } else {
                        if (!eq_max) {
                            if (ort_is_nan_bits(prev_diff_df.x) || ort_is_nan_bits(prev_diff_df.y)) {
                                has_nan[r] = true;
                                continue;
                            }
                            float f_hi = 0.0f, f_lo = 0.0f;
                            int f_exp = 0;
                            ort_exp_scaled_df(prev_diff_df, f_hi, f_lo, f_exp);
                            ort_exp_df_mul_df(
                                sum_hi[r], sum_lo[r], sum_exp[r], f_hi, f_lo, f_exp);
                            float shift_log2 = prev_diff_df.x * 1.4426950408889634f;
                            for (int j = 0; j < E; ++j) {
                                ort_exp_df_mul_df(
                                    out[r][j], out_lo[r][j], out_exp[r][j], f_hi, f_lo, f_exp);
                                if (has_nz_term[r][j] != 0u) {
                                    max_term_log2[r][j] += shift_log2;
                                }
                            }
                        }
                        ort_exp_df_add(sum_hi[r], sum_lo[r], sum_exp[r], w_hi, w_lo, w_exp);
                        for (int j = 0; j < E; ++j) {
                            if (!ort_is_zero_bits(w_hi) && v[j] != 0.0f) {
                                float t_log2 = float(w_exp) + log2(w_hi * fabs(v[j]));
                                max_term_log2[r][j] = (has_nz_term[r][j] != 0u)
                                    ? max(max_term_log2[r][j], t_log2)
                                    : t_log2;
                                if (has_nz_term[r][j] < 3u) {
                                    has_nz_term[r][j] += 1u;
                                }
                            }
                            ort_exp_df_add_scaled_f32(
                                out[r][j], out_lo[r][j], out_exp[r][j], w_hi, w_lo, w_exp, v[j]);
                            if (!ort_is_zero_bits(out[r][j]) && !ort_is_nan_bits(out[r][j])) {
                                float o_log2 = float(out_exp[r][j]) + log2(fabs(out[r][j]));
                                max_term_log2[r][j] = (has_nz_term[r][j] != 0u)
                                    ? max(max_term_log2[r][j], o_log2)
                                    : o_log2;
                            }
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (active_row) {
    for (uint r = 0; r < GROUP; ++r) {
        size_t index = (size_t(h + r) * NQ + row) * PARTITIONS + partition;
        if (lane == 0) {
            if (safe_prescale) {
                partial_maxima_acc[index * 20 + 19] = ORT_KULISCH_FAST_SENTINEL;
                if (has_nan[r]) {
                    partial_sums[index] = as_type<float>(0x7FC00000u);
                    partial_sums_lo[index] = 0.0f;
                    partial_sums_exp[index] = 0;
                    partial_maxima[index] = as_type<float>(0x7FC00000u);
                    partial_maxima_lo[index] = 0.0f;
                    partial_maxima_exp[index] = 0;
                    partial_minima[index] = INFINITY;
                    partial_minima_lo[index] = 0.0f;
                    partial_minima_exp[index] = 0;
                } else {
                    partial_sums[index] = sum_hi[r];
                    partial_sums_lo[index] = sum_lo[r];
                    partial_sums_exp[index] = sum_exp[r];
                    partial_maxima[index] = maximum[r].hi;
                    partial_maxima_lo[index] = maximum[r].lo;
                    partial_maxima_exp[index] = maximum[r].exp;
                    partial_minima[index] = minimum[r].hi;
                    partial_minima_lo[index] = minimum[r].lo;
                    partial_minima_exp[index] = minimum[r].exp;
                }
            } else {
                partial_maxima[index] = 0.0f;
                partial_maxima_lo[index] = 0.0f;
                partial_maxima_exp[index] = 0;
                partial_minima[index] = 0.0f;
                partial_minima_lo[index] = 0.0f;
                partial_minima_exp[index] = 0;
                if (has_nan[r]) {
                    partial_sums[index] = as_type<float>(0x7FC00000u);
                    partial_sums_lo[index] = 0.0f;
                    partial_sums_exp[index] = 0;
                    ort_kulisch_store(partial_maxima_acc + index * 20, ort_kulisch_nan());
                    ort_kulisch_store(partial_minima_acc + index * 20, ort_kulisch_pos_inf());
                } else {
                    partial_sums[index] = sum_hi[r];
                    partial_sums_lo[index] = sum_lo[r];
                    partial_sums_exp[index] = sum_exp[r];
                    ort_kulisch_store(
                        partial_maxima_acc + index * 20,
                        ort_kulisch_load_tg(max_acc_tg[local_row][r]));
                    ort_kulisch_store(
                        partial_minima_acc + index * 20,
                        ort_kulisch_load_tg(min_acc_tg[local_row][r]));
                }
            }
        }
        bool local_cancel = false;
        for (int j = 0; j < E; ++j) {
            uint d = lane * E + j;
            float vs_d = value_scales[kh * D + d];
            bool vs_inf = ort_is_inf_bits(vs_d);
            if (has_nan[r]) {
                output[index * D + d] = as_type<float>(0x7FC00000u);
                output_lo[index * D + d] = 0.0f;
                output_exp[index * D + d] = 0;
            } else if (vs_inf) {
                uchar vf = v_flags[r][j];
                if (vf == 0u) {
                    output[index * D + d] = 0.0f;
                } else if ((vf & 1u) != 0u || (vf & 6u) == 6u) {
                    output[index * D + d] = as_type<float>(0x7FC00000u);
                } else if ((vf & 2u) != 0u) {
                    output[index * D + d] = 1.0f;
                } else {
                    output[index * D + d] = -1.0f;
                }
                output_lo[index * D + d] = 0.0f;
                output_exp[index * D + d] = 0;
            } else {
                output[index * D + d] = out[r][j];
                output_lo[index * D + d] = out_lo[r][j];
                output_exp[index * D + d] = out_exp[r][j];
                constexpr float CANCEL_THRESH = (sizeof(*query) == 2) ? 20.0f : 14.0f;
                if (!ort_is_nan_bits(vs_d) && !ort_is_zero_bits(vs_d)
                    && !ort_is_nan_bits(out[r][j]) && !ort_is_nan_bits(out_lo[r][j])
                    && has_nz_term[r][j] >= 2u && max_term_log2[r][j] > -350.0f) {
                    if (ort_is_zero_bits(out[r][j])
                        || (max_term_log2[r][j] - (float(out_exp[r][j]) + log2(fabs(out[r][j])))
                            > CANCEL_THRESH)) {
                        local_cancel = true;
                    }
                }
            }
        }
        bool any_cancel = simd_any(local_cancel);
        if (lane == 0) {
            partial_cancelled[index] = uchar(any_cancel ? 1u : 0u);
        }
    }
}
