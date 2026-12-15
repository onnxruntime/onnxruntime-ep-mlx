// Single-query grouped-query attention over a past K/V view plus one new K/V row.
//
// Compiled decode receives the valid past prefix as a strided view of the caller's KV buffer and
// computes the new row in the graph. Concatenating them for MLX SDPA copies the whole prefix every
// token, which dominates long-context decode. These kernels follow MLX's two-pass sdpa_vector
// (online softmax over key blocks, FP32 accumulation, then a cross-block merge), seed block 0 with
// the new row, and read the past through its strides, so no K/V is copied.
//
// Each simdgroup reads a K/V row once and scores all query heads sharing that KV head. Like
// ExactQGemv, the primitives supply output_shapes for shapeless mlx_compile; grids depend only on
// the head layout, and batch and key counts are read from input shapes at run time.

#include <mlx/c/array.h>
#include <mlx/c/stream.h>
#include <mlx/fast.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace {

constexpr int kBlocks = 128;

// Templates: T dtype, D head size, G query heads per KV head, BLOCKS key blocks, SCALE float bits.
constexpr const char* kPartials = R"(
  constexpr int PT = D / 32;
  const float scale = as_type<float>(SCALE);
  uint lane = thread_index_in_simdgroup;
  int kvh = threadgroup_position_in_grid.x, blk = threadgroup_position_in_grid.y;
  int batch = q_shape[0], hkv = k_shape[1], n = k_shape[2], hq = hkv * G;
  const int64_t ks = k_strides[2], vs = v_strides[2], kd = k_strides[3], vd = v_strides[3];
  for (int b = 0; b < batch; b++) {
    float qv[G][PT], o[G][PT], m[G], s[G];
    for (int g = 0; g < G; g++) {
      auto qp = q + b * q_strides[0] + (kvh * G + g) * q_strides[1] + lane * PT * q_strides[3];
      for (int j = 0; j < PT; j++) {
        qv[g][j] = scale * float(qp[j * q_strides[3]]);
        o[g][j] = 0;
      }
      m[g] = -3.402823466e38f;
      s[g] = 0;
    }
    if (blk == 0) {
      auto kp = kn + b * kn_strides[0] + kvh * kn_strides[1] + lane * PT * kn_strides[3];
      auto vp = vn + b * vn_strides[0] + kvh * vn_strides[1] + lane * PT * vn_strides[3];
      float kr[PT], vr[PT];
      for (int j = 0; j < PT; j++) {
        kr[j] = float(kp[j * kn_strides[3]]);
        vr[j] = float(vp[j * vn_strides[3]]);
      }
      for (int g = 0; g < G; g++) {
        float score = 0;
        for (int j = 0; j < PT; j++) score += qv[g][j] * kr[j];
        m[g] = simd_sum(score);
        s[g] = 1;
        for (int j = 0; j < PT; j++) o[g][j] = vr[j];
      }
    }
    auto kb = k + b * k_strides[0] + kvh * k_strides[1] + lane * PT * kd;
    auto vb = v + b * v_strides[0] + kvh * v_strides[1] + lane * PT * vd;
#define ACCUMULATE(KD, VD)                                                     \
    for (int i = blk; i < n; i += BLOCKS) {                                    \
      T kr[PT], vr[PT];                                                        \
      for (int j = 0; j < PT; j++) kr[j] = kb[i * ks + j * (KD)];              \
      for (int j = 0; j < PT; j++) vr[j] = vb[i * vs + j * (VD)];              \
      for (int g = 0; g < G; g++) {                                            \
        float score = 0;                                                       \
        for (int j = 0; j < PT; j++) score += qv[g][j] * float(kr[j]);         \
        score = simd_sum(score);                                               \
        float mx = max(m[g], score);                                           \
        float f = fast::exp(m[g] - mx), e = fast::exp(score - mx);             \
        m[g] = mx;                                                             \
        s[g] = s[g] * f + e;                                                   \
        for (int j = 0; j < PT; j++) o[g][j] = o[g][j] * f + e * float(vr[j]); \
      }                                                                        \
    }
    if (kd == 1 && vd == 1) {
      ACCUMULATE(1, 1)
    } else {
      ACCUMULATE(kd, vd)
    }
#undef ACCUMULATE
    for (int g = 0; g < G; g++) {
      int row = (b * hq + kvh * G + g) * BLOCKS + blk;
      if (lane == 0) {
        sums[row] = s[g];
        maxs[row] = m[g];
      }
      for (int j = 0; j < PT; j++) part[row * D + lane * PT + j] = o[g][j];
    }
  }
)";

// One 1024-thread group per query head: simdgroups split the blocks, then reduce through
// threadgroup memory. Every row has a nonzero sum because block 0 holds the new key.
constexpr const char* kMerge = R"(
  constexpr int PT = D / 32;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  int head = threadgroup_position_in_grid.x, batch = part_shape[0], hq = part_shape[1];
  threadgroup float red[32 * 32];
  for (int b = 0; b < batch; b++) {
    int row = b * hq + head;
    float mx = -3.402823466e38f;
    for (int i = lane; i < BLOCKS; i += 32) mx = max(mx, maxs[row * BLOCKS + i]);
    mx = simd_max(mx);
    float total = 0;
    for (int i = lane; i < BLOCKS; i += 32) {
      total += fast::exp(maxs[row * BLOCKS + i] - mx) * sums[row * BLOCKS + i];
    }
    total = simd_sum(total);
    float o[PT];
    for (int j = 0; j < PT; j++) o[j] = 0;
    for (int i = sg; i < BLOCKS; i += 32) {
      float f = fast::exp(maxs[row * BLOCKS + i] - mx);
      for (int j = 0; j < PT; j++) o[j] += f * part[(row * BLOCKS + i) * D + lane * PT + j];
    }
    for (int j = 0; j < PT; j++) {
      red[sg * 32 + lane] = o[j];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float t = simd_sum(red[lane * 32 + sg]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) out[row * D + sg * PT + j] = static_cast<T>(t / total);
    }
  }
)";

class Wrapped : public mx::Primitive {
 public:
  Wrapped(mx::Stream stream, std::shared_ptr<mx::Primitive> inner, bool partials, int blocks)
      : mx::Primitive(stream), inner_(std::move(inner)), partials_(partials), blocks_(blocks) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("DecodeAttention runs only on a GPU stream");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    inner_->eval_gpu(inputs, outputs);
  }
  const char* name() const override {
    return partials_ ? "DecodeAttentionPartials" : "DecodeAttentionMerge";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    auto* same = dynamic_cast<const Wrapped*>(&other);
    return same && same->inner_ == inner_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    // inputs[0] is q for the partials and the [B, Hq, BLOCKS, D] partial outputs for the merge.
    const auto& q = inputs[0].shape();
    if (!partials_) {
      return {{q[0], q[1], 1, q[3]}};
    }
    return {{q[0], q[1], blocks_, q[3]}, {q[0], q[1], blocks_}, {q[0], q[1], blocks_}};
  }

 private:
  std::shared_ptr<mx::Primitive> inner_;
  bool partials_;
  int blocks_;
};

using Key = std::tuple<int, int, int, int, int, int, int>;

std::pair<std::shared_ptr<Wrapped>, std::shared_ptr<Wrapped>> primitives(
    int hkv, int g, int d, uint32_t scale_bits, mx::Dtype t, const mx::Stream& stream) {
  static std::mutex mutex;
  static std::map<Key, std::pair<std::weak_ptr<Wrapped>, std::weak_ptr<Wrapped>>> cache;
  static auto partials = mx::fast::metal_kernel(
      "onnxruntime_mlx_decode_attention_partials", {"q", "k", "v", "kn", "vn"},
      {"part", "sums", "maxs"}, kPartials, "", false);
  static auto merge = mx::fast::metal_kernel("onnxruntime_mlx_decode_attention_merge",
                                             {"part", "sums", "maxs"}, {"out"}, kMerge, "", true);
  Key key{stream.index, static_cast<int>(stream.device.type), hkv, g, d,
          static_cast<int>(scale_bits), static_cast<int>(t.val())};
  std::lock_guard<std::mutex> lock(mutex);
  if (auto found = cache.find(key); found != cache.end()) {
    auto partials = found->second.first.lock();
    auto merge = found->second.second.lock();
    if (partials && merge) {
      return {std::move(partials), std::move(merge)};
    }
  }
  std::erase_if(cache, [](const auto& entry) {
    return entry.second.first.expired() && entry.second.second.expired();
  });
  // Placeholders are never evaluated. They must exceed metal_kernel's constant-buffer size limit
  // so every input is declared in the device address space, as live K/V views require.
  int hq = hkv * g;
  auto q = mx::zeros({1, hq, 1, d}, t, stream);
  auto row = mx::zeros({1, hkv, 1, d}, t, stream);
  auto past = mx::zeros({1, hkv, kBlocks, d}, t, stream);
  std::vector<std::pair<std::string, mx::fast::TemplateArg>> args{
      {"T", t}, {"D", d}, {"G", g}, {"BLOCKS", kBlocks}, {"SCALE", static_cast<int>(scale_bits)}};
  auto traced = partials({q, past, past, row, row},
                         {{1, hq, kBlocks, d}, {1, hq, kBlocks}, {1, hq, kBlocks}},
                         {mx::float32, mx::float32, mx::float32}, {32 * hkv, kBlocks, 1},
                         {32, 1, 1}, args, std::nullopt, false, stream);
  auto merged = merge({traced[0], traced[1], traced[2]}, {{1, hq, 1, d}}, {t}, {1024 * hq, 1, 1},
                      {1024, 1, 1}, {{"T", t}, {"D", d}, {"BLOCKS", kBlocks}}, std::nullopt,
                      false, stream);
  auto made = std::make_pair(
      std::make_shared<Wrapped>(stream, traced[0].primitive_ptr(), true, kBlocks),
      std::make_shared<Wrapped>(stream, merged[0].primitive_ptr(), false, kBlocks));
  cache.insert_or_assign(key, made);
  return made;
}

mx::array& unwrap(mlx_array a) {
  if (!a.ctx) {
    throw std::invalid_argument("received an empty mlx_array");
  }
  return *static_cast<mx::array*>(a.ctx);
}

}  // namespace

// Computes softmax(q K^T * scale) V for one query row per head, where K = concat(k, kn) and
// V = concat(v, vn) along the sequence axis, without materializing K or V. q is [B, Hq, 1, D];
// k and v are [B, Hkv, N, D] (any strides); kn and vn are [B, Hkv, 1, D]. Returns 0, or 1 with a
// NUL-terminated message in `error`.
extern "C" int onnxruntime_mlx_decode_attention(mlx_array* res, mlx_array q, mlx_array k,
                                                mlx_array v, mlx_array kn, mlx_array vn,
                                                float scale, mlx_stream stream, char* error,
                                                size_t error_len) {
  try {
    if (!stream.ctx) {
      throw std::invalid_argument("received an empty mlx_stream");
    }
    auto& s = *static_cast<mx::Stream*>(stream.ctx);
    auto& qa = unwrap(q);
    auto& ka = unwrap(k);
    auto& va = unwrap(v);
    auto& kna = unwrap(kn);
    auto& vna = unwrap(vn);
    if (qa.ndim() != 4 || ka.ndim() != 4 || va.ndim() != 4 || kna.ndim() != 4 ||
        vna.ndim() != 4) {
      throw std::invalid_argument("q, k, v and the new k/v rows must be rank 4 [B, H, S, D]");
    }
    int b = qa.shape(0), hq = qa.shape(1), d = qa.shape(3), hkv = ka.shape(1);
    mx::Shape row{b, hkv, 1, d};
    if (qa.shape(2) != 1 || hkv == 0 || hq % hkv != 0 || ka.shape(0) != b || ka.shape(3) != d ||
        va.shape() != ka.shape() || kna.shape() != row || vna.shape() != row) {
      throw std::invalid_argument(
          "expected q [B, Hq, 1, D], k/v [B, Hkv, N, D] and new rows [B, Hkv, 1, D] with Hq a "
          "multiple of Hkv");
    }
    auto t = qa.dtype();
    if ((t != mx::float16 && t != mx::bfloat16 && t != mx::float32) || ka.dtype() != t ||
        va.dtype() != t || kna.dtype() != t || vna.dtype() != t) {
      throw std::invalid_argument(
          "q, k, v and the new rows must share a float16/bfloat16/float32 dtype");
    }
    int g = hq / hkv;
    if (d % 32 != 0 || d > 256 || g * (d / 32) > 64) {
      throw std::invalid_argument("requires head size a multiple of 32 up to 256 and G * D <= 2048");
    }
    auto [partials, merge] = primitives(hkv, g, d, std::bit_cast<uint32_t>(scale), t, s);
    auto parts = mx::array::make_arrays({{b, hq, kBlocks, d}, {b, hq, kBlocks}, {b, hq, kBlocks}},
                                        {mx::float32, mx::float32, mx::float32}, partials,
                                        {qa, ka, va, kna, vna});
    mx::array out({b, hq, 1, d}, t, merge, {parts[0], parts[1], parts[2]});
    if (res->ctx) {
      *static_cast<mx::array*>(res->ctx) = std::move(out);
    } else {
      res->ctx = new mx::array(std::move(out));
    }
    return 0;
  } catch (const std::exception& e) {
    if (error && error_len) {
      std::strncpy(error, e.what(), error_len - 1);
      error[error_len - 1] = '\0';
    }
    return 1;
  }
}
