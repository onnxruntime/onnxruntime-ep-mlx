threadgroup float4 states[PARTITIONS][D / 4];
threadgroup float maxima[PARTITIONS], sums[PARTITIONS], factors[PARTITIONS], mass;
threadgroup uint merge_state;
const uint col = partition * 32 + lane;
#pragma unroll
for (int g = 0; g < H_GROUP; ++g) {
    if (g > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        maxima[partition] = maximum[g];
        sums[partition] = saw_valid[g] ? sum[g] : -1.0f;
    }
    states[partition][d >> 2] = o0[g];
    states[partition][(d >> 2) + 1] = o1[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (partition == 0) {
        const bool selected = lane < PARTITIONS && !(sums[lane] < 0.0f);
        const bool has_mass = lane < PARTITIONS && !(sums[lane] <= 0.0f);
        const bool any_selected = simd_any(selected);
        const bool any_mass = simd_any(has_mass);
        const bool any_nan = simd_any(has_mass && (isnan(sums[lane]) || isnan(maxima[lane])));
        const float part_max = has_mass ? maxima[lane] : -FLT_MAX;
        const float peak = any_nan ? NAN : simd_max(part_max);
        const float factor = has_mass
            ? ((maxima[lane] == peak && isfinite(maxima[lane])) ? 1.0f : fast::exp(maxima[lane] - peak))
            : (selected ? 1.0f : 0.0f);
        const float total = simd_sum(has_mass ? sums[lane] * factor : 0.0f);
        if (lane < PARTITIONS) factors[lane] = factor;
        if (lane == 0) {
            mass = total;
            merge_state = !any_selected ? 0u : (!any_mass ? 1u : 2u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (merge_state == 0u) {
        output[((h_base + g) * nq + row) * D + col] = half(0.0h);
    } else if (merge_state == 1u) {
        output[((h_base + g) * nq + row) * D + col] = half(NAN);
    } else {
        float value = 0.0f;
        for (int p = 0; p < PARTITIONS; ++p) value += factors[p] * states[p][col >> 2][col & 3];
        output[((h_base + g) * nq + row) * D + col] = half(value / mass);
    }
}
