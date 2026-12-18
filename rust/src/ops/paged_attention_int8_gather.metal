constexpr int D = 256, KV = 4, BLOCK = 256;
uint x = thread_position_in_grid.x;
uint token = thread_position_in_grid.y;
if (x >= uint(D * KV) || token >= uint(LENGTH))
    return;
int d = int(x % uint(D));
int kh = int(x / uint(D));
int past = position[0];
size_t source;
float k, v;
if (int(token) < past) {
    int page = table[size_t(position[1]) * table_shape[1] + token / uint(BLOCK)];
    source = ((size_t(page) * BLOCK + token % uint(BLOCK)) * KV + kh) * D + d;
    k = float(keys[source]);
    v = float(values[source]);
} else {
    source = (size_t(int(token) - past) * KV + kh) * D + d;
    k = float(new_key[source]);
    v = float(new_value[source]);
}
ulong out_idx = (ulong(kh) * ulong(LENGTH) + ulong(token)) * ulong(D) + ulong(d);
out_key[out_idx] = T(k * key_scales[kh * D + d]);
out_value[out_idx] = T(v);
