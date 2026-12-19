const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.y;
const device half* inputs = logits + row * 256;
device int* result = y + row * 264;
uint keys[8];
bool has_nan = false;
for (uint i = 0; i < 8; ++i) {
    const uint expert = i * 32 + lane;
    uint bits = as_type<ushort>(inputs[expert]);
    const uint magnitude = bits & 0x7fffu;
    has_nan |= magnitude > 0x7c00u;
    if (magnitude == 0) {
        bits = 0;
    }
    const uint ordered = bits >= 0x8000u ? 0xffffu - bits : 0x8000u + bits;
    keys[i] = (ordered << 8) | expert;
}
// MLX's FP32 max propagates NaN. No experts are eligible in that row.
if (simd_any(has_nan)) {
    if (lane < 8) {
        result[lane] = -1;
    }
    for (uint i = 0; i < 8; ++i) {
        result[8 + i * 32 + lane] = 0;
    }
    return;
}
for (uint pick = 0; pick < 8; ++pick) {
    uint best = 0;
    for (uint i = 0; i < 8; ++i) {
        best = max(best, keys[i]);
    }
    best = simd_max(best);
    if (lane == pick) {
        result[pick] = best & 0xffu;
    }
    for (uint i = 0; i < 8; ++i) {
        if (keys[i] == best) {
            keys[i] = 0;
        }
    }
}
for (uint i = 0; i < 8; ++i) {
    result[8 + i * 32 + lane] = (keys[i] == 0);
}
