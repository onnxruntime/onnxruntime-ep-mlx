threadgroup float4 states[PARTITIONS][D / 4];
threadgroup float maxima[PARTITIONS], sums[PARTITIONS], factors[PARTITIONS], mass;
const uint col = partition * 32 + lane;
#pragma unroll
for (int g = 0; g < H_GROUP; ++g) {
    if (g > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        maxima[partition] = maximum[g];
        sums[partition] = sum[g];
    }
    states[partition][d >> 2] = o0[g];
    states[partition][(d >> 2) + 1] = o1[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (partition == 0) {
        const bool active = lane < PARTITIONS && sums[lane] != 0.0f;
        const bool any_nan = simd_any(active && (isnan(sums[lane]) || isnan(maxima[lane])));
        const float part_max = active ? maxima[lane] : -FLT_MAX;
        const float peak = any_nan ? NAN : simd_max(part_max);
        const float factor = active ? fast::exp(part_max - peak) : 0.0f;
        const float total = simd_sum(active ? sums[lane] * factor : 0.0f);
        if (lane < PARTITIONS) factors[lane] = factor;
        if (lane == 0) mass = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float value = 0.0f;
    for (int p = 0; p < PARTITIONS; ++p) value += factors[p] * states[p][col >> 2][col & 3];
    output[((h_base + g) * nq + row) * D + col] = half(mass == 0.0f ? 0.0f : value / mass);
}
