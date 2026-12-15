// Exact large-block affine GEMV for MatMulNBits decode.
//
// Each weight is dequantized exactly as mlx::core::dequantize computes it (`scale * code + bias` in
// the parameter dtype, rounded to the activation dtype) and accumulated in fp32, so it preserves the
// dense dequantize + matmul route's per-element semantics without materializing the weight.
//
// mlx::fast::metal_kernel's CustomKernel cannot infer output shapes, which shapeless mlx_compile
// requires. ExactQGemv supplies output_shapes and delegates eval_gpu to the CustomKernel. Its grid
// depends only on N and the kernel reads M from x_shape, so one primitive serves every row count.

#include <mlx/c/array.h>
#include <mlx/c/stream.h>
#include <mlx/fast.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace mx = mlx::core;

namespace {

constexpr const char* kSource = R"(
  constexpr int RPS = 4;
  constexpr int WPC = BITS / 2;
  constexpr int VPW = 32 / BITS;
  constexpr uint MASK = (1u << BITS) - 1u;
  const int words = K * BITS / 32, groups = K / GROUP;
  uint lane = thread_index_in_simdgroup;
  uint row0 = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * RPS;
  int rows = x_shape[0];
  for (int m = 0; m < rows; m++) {
    float acc[RPS] = {0, 0, 0, 0};
    for (int c = lane; c < K / 16; c += 32) {
      float xv[16];
      for (int j = 0; j < 16; j++) xv[j] = float(x[m * K + c * 16 + j]);
      int g = (c * 16) / GROUP;
      for (int r = 0; r < RPS; r++) {
        uint row = row0 + r;
        if (row >= N) break;
        P s = scales[row * groups + g], b = biases[row * groups + g];
        float a = 0;
        for (int wi = 0; wi < WPC; wi++) {
          uint v = w[row * words + c * WPC + wi];
          for (int j = 0; j < VPW; j++) {
            uint8_t d = (v >> (BITS * j)) & MASK;
            a += xv[wi * VPW + j] * float(static_cast<T>(s * d + b));
          }
        }
        acc[r] += a;
      }
    }
    for (int r = 0; r < RPS; r++) {
      float t = simd_sum(acc[r]);
      if (lane == 0 && row0 + r < N) y[m * N + row0 + r] = static_cast<T>(t);
    }
  }
)";

class ExactQGemv : public mx::Primitive {
 public:
  ExactQGemv(mx::Stream stream, std::shared_ptr<mx::Primitive> inner, int n)
      : mx::Primitive(stream), inner_(std::move(inner)), n_(n) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("ExactQuantizedGemv runs only on a GPU stream");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    inner_->eval_gpu(inputs, outputs);
  }
  const char* name() const override { return "ExactQuantizedGemv"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    auto* same = dynamic_cast<const ExactQGemv*>(&other);
    return same && same->inner_ == inner_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {{inputs[0].shape(0), n_}};
  }

 private:
  std::shared_ptr<mx::Primitive> inner_;
  int n_;
};

using Key = std::tuple<int, int, int, int, int, int, int, int>;

std::shared_ptr<ExactQGemv> primitive(int k, int n, int bits, int group, mx::Dtype t, mx::Dtype p,
                                      const mx::Stream& stream) {
  static std::mutex mutex;
  static std::map<Key, std::weak_ptr<ExactQGemv>> cache;
  static auto kernel = mx::fast::metal_kernel("onnxruntime_mlx_exact_qgemv",
                                              {"x", "w", "scales", "biases"}, {"y"}, kSource);
  Key key{stream.index, static_cast<int>(stream.device.type), k, n, bits, group,
          static_cast<int>(t.val()), static_cast<int>(p.val())};
  std::lock_guard<std::mutex> lock(mutex);
  if (auto found = cache.find(key); found != cache.end()) {
    if (auto live = found->second.lock()) {
      return live;
    }
  }
  std::erase_if(cache, [](const auto& entry) { return entry.second.expired(); });
  // Placeholder inputs are never evaluated; they only let metal_kernel build the CustomKernel.
  auto params = mx::zeros({n, k / group}, p, stream);
  auto traced = kernel({mx::zeros({1, k}, t, stream), mx::zeros({n, k * bits / 32}, mx::uint32, stream),
                        params, params},
                       {{1, n}}, {t}, {64, (n + 7) / 8, 1}, {64, 1, 1},
                       {{"T", t}, {"P", p}, {"K", k}, {"N", n}, {"BITS", bits}, {"GROUP", group}},
                       std::nullopt, false, stream);
  auto made = std::make_shared<ExactQGemv>(stream, traced[0].primitive_ptr(), n);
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

// Computes res = x @ dequantize(w, scales, biases)^T for x [M, K] and returns 0. On failure writes a
// NUL-terminated message into `error` and returns 1.
extern "C" int onnxruntime_mlx_exact_qgemv(mlx_array* res, mlx_array x, mlx_array w,
                                           mlx_array scales, mlx_array biases, int n, int bits,
                                           int group, mlx_stream stream, char* error,
                                           size_t error_len) {
  try {
    auto& xa = unwrap(x);
    if (!stream.ctx) {
      throw std::invalid_argument("received an empty mlx_stream");
    }
    auto& s = *static_cast<mx::Stream*>(stream.ctx);
    if (xa.ndim() != 2) {
      throw std::invalid_argument("activation must be rank 2 [M, K]");
    }
    int k = xa.shape(1);
    auto& sa = unwrap(scales);
    auto& wa = unwrap(w);
    auto& ba = unwrap(biases);
    if ((bits != 2 && bits != 4 && bits != 8) || group % 16 != 0 || k % group != 0) {
      throw std::invalid_argument("requires bits 2/4/8 and K divisible by a multiple-of-16 group");
    }
    if (wa.dtype() != mx::uint32 || wa.shape() != mx::Shape{n, k * bits / 32} ||
        sa.shape() != mx::Shape{n, k / group} || ba.shape() != sa.shape() ||
        ba.dtype() != sa.dtype() || (sa.dtype() != xa.dtype() && sa.dtype() != mx::float32) ||
        !mx::issubdtype(xa.dtype(), mx::floating)) {
      throw std::invalid_argument(
          "weight/scale/bias shapes or dtypes do not match [N, K] with float activations");
    }
    auto prim = primitive(k, n, bits, group, xa.dtype(), sa.dtype(), s);
    mx::array out({xa.shape(0), n}, xa.dtype(), prim, {xa, wa, sa, ba});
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
