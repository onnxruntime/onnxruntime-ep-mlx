const uint lane = thread_index_in_simdgroup;
const uint route = threadgroup_position_in_grid.z;
const uint expert = uint(ids[route]);
const uint row = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
if (expert >= 256) {
    if (lane == 0) {
        for (uint j = 0; j < 4; ++j) {
            y[route * N + row + j] = WT(NAN);
        }
    }
    return;
}
const device WT* a = x + (route / REPEAT) * K + lane * 16;
const device uint32_t* w = codes + (expert * N + row) * (K / 8) + lane * 2;
const device WT* s = scales + (expert * N + row) * (K / 32) + lane / 2;
float acc[4] = {0, 0, 0, 0};
for (uint k = 0; k < K; k += 512) {
    float ax[16];
    float sum = 0;
    for (uint j = 0; j < 16; j += 4) {
        sum += float(a[j]) + float(a[j + 1]) + float(a[j + 2]) + float(a[j + 3]);
        ax[j] = a[j];
        ax[j + 1] = a[j + 1] / 16.0f;
        ax[j + 2] = a[j + 2] / 256.0f;
        ax[j + 3] = a[j + 3] / 4096.0f;
    }
    for (uint j = 0; j < 4; ++j) {
        const device uint16_t* words = (const device uint16_t*)(w + j * (K / 8));
        float dot = 0;
        for (uint i = 0; i < 4; ++i) {
            uint16_t q = words[i];
            dot += ax[i * 4] * (q & 0x000f) + ax[i * 4 + 1] * (q & 0x00f0)
                 + ax[i * 4 + 2] * (q & 0x0f00) + ax[i * 4 + 3] * (q & 0xf000);
        }
        float scale = float(s[j * (K / 32)]);
        acc[j] = fma(scale, dot - 8.0f * sum, acc[j]);
    }
    a += 512;
    w += 64;
    s += 16;
}
for (uint j = 0; j < 4; ++j) {
    float value = simd_sum(acc[j]);
    if (lane == 0) {
        y[route * N + row + j] = WT(value);
    }
}
