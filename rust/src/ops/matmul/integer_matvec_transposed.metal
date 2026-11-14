uint col = thread_position_in_grid.x / 32;
uint lane = thread_index_in_simdgroup;
if (col >= N) { return; }
int bzero = BZ_MODE == 0 ? 0 : int(bz[BZ_MODE == 1 ? 0 : col]);
int azero[M];
int sums[M];
for (uint row = 0; row < M; ++row) {
    azero[row] = AZ_MODE == 0 ? 0 : int(az[AZ_MODE == 1 ? 0 : row]);
    sums[row] = 0;
}
for (uint k = lane; k < K; k += 32) {
    int bv = int(b[size_t(col) * K + k]) - bzero;
    for (uint row = 0; row < M; ++row) {
        sums[row] += (int(a[size_t(row) * K + k]) - azero[row]) * bv;
    }
}
for (uint row = 0; row < M; ++row) {
    int sum = simd_sum(sums[row]);
    if (lane == 0) { y[size_t(row) * N + col] = sum; }
}
