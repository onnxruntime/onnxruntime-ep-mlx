    constexpr int E = D / 32, GROUP = 2, TILE = 16;
    uint head = threadgroup_position_in_grid.x * GROUP;
    uint row = thread_position_in_threadgroup.y;
    uint partition = threadgroup_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    uint kh = head / (H / KV);
    int past = position[0], total = past + int(row) + 1;
    float q[GROUP][E], o[GROUP][E] = {};
    float maximum[GROUP], sum[GROUP] = {};
    #pragma unroll
    for (uint r = 0; r < GROUP; ++r) {
        maximum[r] = -FLT_MAX;
        for (int j = 0; j < E; ++j)
            q[r][j] = as_type<float>(SCALE_BITS) *
                float(query[((head + r) * NQ + row) * D + lane * E + j]);
    }

    // Share each past tile across all query rows without reordering the
    // strided softmax accumulation within any row.
    threadgroup half cached_k[TILE * D], cached_v[TILE * D];
    int i = int(partition);
    for (; i < past;) {
        int count = min(int(TILE), (past - 1 - i) / PARTITIONS + 1);
        for (int t = int(row); t < count; t += NQ) {
            int token = i + t * PARTITIONS;
            size_t offset = ((size_t(table[size_t(position[1]) * table_shape[1] +
                token / BLOCK]) * BLOCK + token % BLOCK) * KV + kh) * D;
            for (int j = 0; j < E; ++j) {
                uint d = lane * E + j;
                cached_k[t * D + d] = keys[offset + d];
                cached_v[t * D + d] = values[offset + d];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = 0; t < count; ++t) {
            float score[GROUP] = {}, v[E];
            for (int j = 0; j < E; ++j) {
                uint d = lane * E + j;
                float k = float(cached_k[t * D + d]);
                v[j] = float(cached_v[t * D + d]);
                #pragma unroll
                for (uint r = 0; r < GROUP; ++r)
                    score[r] += q[r][j] * k;
            }
            #pragma unroll
            for (uint r = 0; r < GROUP; ++r) {
                float dot = simd_sum(score[r]);
                float next = max(maximum[r], dot);
                float factor = fast::exp(maximum[r] - next), weight = fast::exp(dot - next);
                maximum[r] = next;
                sum[r] = sum[r] * factor + weight;
                for (int j = 0; j < E; ++j)
                    o[r][j] = o[r][j] * factor + weight * v[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        i += count * PARTITIONS;
    }
    for (; i < total; i += PARTITIONS) {
        size_t offset = (kh * NQ + i - past) * D;
        float score[GROUP] = {}, v[E];
        for (int j = 0; j < E; ++j) {
            uint d = lane * E + j;
            float k = float(new_key[offset + d]);
            v[j] = float(new_value[offset + d]);
            #pragma unroll
            for (uint r = 0; r < GROUP; ++r)
                score[r] += q[r][j] * k;
        }
        #pragma unroll
        for (uint r = 0; r < GROUP; ++r) {
            float dot = simd_sum(score[r]);
            float next = max(maximum[r], dot);
            float factor = fast::exp(maximum[r] - next), weight = fast::exp(dot - next);
            maximum[r] = next;
            sum[r] = sum[r] * factor + weight;
            for (int j = 0; j < E; ++j)
                o[r][j] = o[r][j] * factor + weight * v[j];
        }
    }
    #pragma unroll
    for (uint r = 0; r < GROUP; ++r) {
        size_t index = ((head + r) * NQ + row) * PARTITIONS + partition;
        if (lane == 0) {
            partial_sums[index] = sum[r];
            partial_maxima[index] = maximum[r];
        }
        for (int j = 0; j < E; ++j)
            output[index * D + lane * E + j] = o[r][j];
    }
