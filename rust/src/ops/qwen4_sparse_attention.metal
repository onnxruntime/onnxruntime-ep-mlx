const uint hg = threadgroup_position_in_grid.x;
const uint h_base = hg * H_GROUP;
const uint row = threadgroup_position_in_grid.y;
const uint partition = FUSED ? simdgroup_index_in_threadgroup : threadgroup_position_in_grid.z;
const uint lane = thread_index_in_simdgroup;
const uint kh = h_base / 8;
const int past = position[0];
const uint nq = position[1];
const int visible = past + int(row) + 1;
const int entries = clamp(counts[row], 0, CAPACITY);
constexpr int E = D / 32;
const uint d = lane * E;
const float scale = as_type<float>(SCALE_BITS);

float4 q0[H_GROUP], q1[H_GROUP], o0[H_GROUP], o1[H_GROUP];
float maximum[H_GROUP], sum[H_GROUP];
bool saw_valid[H_GROUP], has_finite[H_GROUP];
#pragma unroll
for (int g = 0; g < H_GROUP; ++g) {
    const device half* qp = query + ((h_base + g) * nq + row) * D + d;
    q0[g] = float4(*reinterpret_cast<const device half4*>(qp));
    q1[g] = float4(*reinterpret_cast<const device half4*>(qp + 4));
    o0[g] = float4(0.0f);
    o1[g] = float4(0.0f);
    maximum[g] = -INFINITY;
    sum[g] = 0.0f;
    saw_valid[g] = false;
    has_finite[g] = false;
}

for (int i = int(partition); i < entries; i += PARTITIONS) {
    const int token = ids[row * CAPACITY + i];
    if (token < 0 || token >= visible) {
        continue;
    }
    const device half* k;
    const device half* v;
    if (token < past) {
        const uint page = table[token / BLOCK];
        const size_t slot = size_t(page) * BLOCK + token % BLOCK;
        const size_t offset = (slot * 2 + kh) * D + d;
        k = keys + offset;
        v = values + offset;
    } else {
        const size_t offset = (kh * nq + token - past) * D + d;
        k = new_key + offset;
        v = new_value + offset;
    }
    const float4 k0 = float4(*reinterpret_cast<const device half4*>(k));
    const float4 k1 = float4(*reinterpret_cast<const device half4*>(k + 4));
    const float4 v0 = float4(*reinterpret_cast<const device half4*>(v));
    const float4 v1 = float4(*reinterpret_cast<const device half4*>(v + 4));
#pragma unroll
    for (int g = 0; g < H_GROUP; ++g) {
        saw_valid[g] = true;
        const float score = simd_sum(dot(q0[g], k0) + dot(q1[g], k1)) * scale;
        if (isnan(score) || score == INFINITY || isnan(maximum[g])) {
            has_finite[g] = true;
            maximum[g] = NAN;
            sum[g] = NAN;
            o0[g] = float4(NAN);
            o1[g] = float4(NAN);
        } else if (score == -INFINITY) {
            o0[g] += 0.0f * v0;
            o1[g] += 0.0f * v1;
        } else if (!has_finite[g]) {
            has_finite[g] = true;
            maximum[g] = score;
            sum[g] = 1.0f;
            o0[g] += v0;
            o1[g] += v1;
        } else if (score > maximum[g]) {
            const float factor = fast::exp(maximum[g] - score);
            maximum[g] = score;
            sum[g] = sum[g] * factor + 1.0f;
            o0[g] = o0[g] * factor + v0;
            o1[g] = o1[g] * factor + v1;
        } else {
            const float weight = fast::exp(score - maximum[g]);
            sum[g] += weight;
            o0[g] += weight * v0;
            o1[g] += weight * v1;
        }
    }
}
