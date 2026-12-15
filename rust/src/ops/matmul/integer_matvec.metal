uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n0 = threadgroup_position_in_grid.x * 128 + lane * 4;
uint split = threadgroup_position_in_grid.y;
int sums[M][4];
for (uint row = 0; row < M; ++row) {
    for (uint j = 0; j < 4; ++j) { sums[row][j] = 0; }
}
for (uint k = split * SIMDGROUPS + sg; k < K; k += SPLIT * SIMDGROUPS) {
    int av[M];
    for (uint row = 0; row < M; ++row) {
        int zero = AZ_MODE == 0 ? 0 : int(az[AZ_MODE == 1 ? 0 : row]);
        av[row] = int(a[size_t(row) * K + k]) - zero;
    }
    for (uint j = 0; j < 4; ++j) {
        uint col = n0 + j;
        if (col < N) {
            int zero = BZ_MODE == 0 ? 0 : int(bz[BZ_MODE == 1 ? 0 : col]);
            int bv = int(b[size_t(k) * N + col]) - zero;
            for (uint row = 0; row < M; ++row) { sums[row][j] += av[row] * bv; }
        }
    }
}
threadgroup int partial[SIMDGROUPS * 128];
for (uint row = 0; row < M; ++row) {
    for (uint j = 0; j < 4; ++j) {
        partial[sg * 128 + lane * 4 + j] = sums[row][j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint j = 0; j < 4; ++j) {
            uint col = n0 + j;
            if (col < N) {
                int sum = 0;
                for (uint g = 0; g < SIMDGROUPS; ++g) {
                    sum += partial[g * 128 + lane * 4 + j];
                }
                y[(size_t(split) * M + row) * N + col] = sum;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
