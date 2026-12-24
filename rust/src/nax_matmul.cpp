// Metal 4.0 NAX (Neural Accelerator) quantized MatMul primitives for:
//   1. Standard `com.microsoft::MatMulNBits` (FP16 symmetric group-32 INT4 split-K decode), and
//   2. Custom op `com.ort.mlx::PackedInt4MatMul` (lane-packed INT4/INT3 decode + prefill).
//
// Compiles cleanly on both Metal 4.0 SDKs (ORT_MLX_HAS_METAL4_NAX defined by build.rs)
// and older macOS SDKs (where onnxrt_mlx_supports_nax_matmul returns 0 and callers fall
// back to standard MLX quantized_matmul).

#include "nax_support.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/c/array.h>
#include <mlx/c/stream.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef ORT_MLX_HAS_METAL4_NAX
#include <dispatch/dispatch.h>
#endif

namespace mx = mlx::core;

namespace {

void write_error(char* error, size_t error_len, const char* msg) {
  if (error && error_len) {
    std::strncpy(error, msg, error_len - 1);
    error[error_len - 1] = '\0';
  }
}

bool is_aligned(const mx::array& a, size_t alignment) {
  if ((a.offset() % alignment) != 0) {
    return false;
  }
  if (!a.data_shared_ptr()) {
    return false;
  }
  const auto addr = reinterpret_cast<uintptr_t>(a.data<void>());
  return (addr % alignment) == 0;
}

#ifdef ORT_MLX_HAS_METAL4_NAX

constexpr unsigned char kNaxMatMulMetallib[] = {
#include "nax_matmul.inc"
};

struct NaxMatMulParams {
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint32_t Groups;
};

struct NaxQwen4QMoEParams {
  uint32_t T;
  uint32_t max_tiles;
  uint32_t bm;
  uint32_t _pad;
};

struct NaxMatMulPipelines {
  MTL::ComputePipelineState* copy_bytes = nullptr;
  // Cooperative threadgroup-staged standard-INT4 NAX decode (KS=8, double-buffered):
  //   ks8p:      K_BLK=8  (9.0 KB smem, 16B coalesced loads; optimal for N < 32768)
  //   ks8_k16v2: K_BLK=16 (18 KB smem, 32B dual-uint4 loads; optimal for wide N >= 32768)
  MTL::ComputePipelineState* std_int4_ks8p_m8 = nullptr;
  MTL::ComputePipelineState* std_int4_ks8p_m16 = nullptr;
  MTL::ComputePipelineState* std_int4_ks8p_unaligned_m8 = nullptr;
  MTL::ComputePipelineState* std_int4_ks8p_unaligned_m16 = nullptr;
  MTL::ComputePipelineState* std_int4_ks8_k16_v2_m8 = nullptr;
  MTL::ComputePipelineState* std_int4_ks8_k16_v2_m16 = nullptr;

  MTL::ComputePipelineState* packed_int4_ks1_m8 = nullptr;
  MTL::ComputePipelineState* packed_int4_ks1_m16 = nullptr;
  MTL::ComputePipelineState* packed_int4_ks2_m8 = nullptr;
  MTL::ComputePipelineState* packed_int4_ks2_m16 = nullptr;
  MTL::ComputePipelineState* packed_int4_ks4_m8 = nullptr;

  MTL::ComputePipelineState* packed_int3_ks1_m8 = nullptr;
  MTL::ComputePipelineState* packed_int3_ks1_m16 = nullptr;
  MTL::ComputePipelineState* packed_int3_ks2_m8 = nullptr;
  MTL::ComputePipelineState* packed_int3_ks2_m16 = nullptr;
  MTL::ComputePipelineState* packed_int3_ks4_m8 = nullptr;
  MTL::ComputePipelineState* packed_int3_ks4_m16 = nullptr;
  MTL::ComputePipelineState* packed_int3_ks8_m8 = nullptr;

  MTL::ComputePipelineState* prefill_int4_sm32 = nullptr;
  MTL::ComputePipelineState* prefill_int4_sm64 = nullptr;
  MTL::ComputePipelineState* prefill_int3_sm32 = nullptr;
  MTL::ComputePipelineState* prefill_int3_sm64 = nullptr;
};

struct NaxQMoEPipelines {
  MTL::ComputePipelineState* qmoe_route = nullptr;
  MTL::ComputePipelineState* qmoe_build_tiles = nullptr;
  MTL::ComputePipelineState* qmoe_route_and_build_tiles = nullptr;
  MTL::ComputePipelineState* qmoe_smallm_fc1 = nullptr;
  MTL::ComputePipelineState* qmoe_smallm_fc2 = nullptr;
  MTL::ComputePipelineState* qmoe_fc1_bm8 = nullptr;
  MTL::ComputePipelineState* qmoe_fc1_bm16 = nullptr;
  MTL::ComputePipelineState* qmoe_fc1_bm32 = nullptr;
  MTL::ComputePipelineState* qmoe_fc2_bm8 = nullptr;
  MTL::ComputePipelineState* qmoe_fc2_bm16 = nullptr;
  MTL::ComputePipelineState* qmoe_fc2_bm32 = nullptr;
  MTL::ComputePipelineState* qmoe_reduce8 = nullptr;
};

MTL::Library* load_nax_matmul_library(mx::metal::Device& device) {
  static const auto library = [&device] {
    auto data = dispatch_data_create(
        kNaxMatMulMetallib, sizeof(kNaxMatMulMetallib), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NS::Error* error = nullptr;
    auto lib = NS::TransferPtr(device.mtl_device()->newLibrary(data, &error));
    dispatch_release(data);
    if (!lib) {
      throw std::runtime_error(
          error ? error->localizedDescription()->utf8String()
                : "Failed to load NAX MatMul Metal 4.0 library");
    }
    return lib;
  }();
  return library.get();
}

const NaxMatMulPipelines& load_nax_matmul_pipelines(mx::metal::Device& device) {
  static const NaxMatMulPipelines pipelines = [&device] {
    auto* lib = load_nax_matmul_library(device);
    NaxMatMulPipelines p;
    auto req = [&](const char* name) {
      auto* k = device.get_kernel(name, lib);
      if (!k) {
        throw std::runtime_error(std::string("Failed to resolve NAX MatMul kernel: ") + name);
      }
      return k;
    };
    p.copy_bytes = req("ort_mlx_nax_copy_bytes");
    p.std_int4_ks8p_m8 = req("ort_mlx_nax_std_int4_coop_ks8_k8p_m8");
    p.std_int4_ks8p_m16 = req("ort_mlx_nax_std_int4_coop_ks8_k8p_m16");
    p.std_int4_ks8p_unaligned_m8 = req("ort_mlx_nax_std_int4_coop_ks8_k8p_unaligned_m8");
    p.std_int4_ks8p_unaligned_m16 = req("ort_mlx_nax_std_int4_coop_ks8_k8p_unaligned_m16");
    p.std_int4_ks8_k16_v2_m8 = req("ort_mlx_nax_std_int4_coop_ks8_k16_v2_m8");
    p.std_int4_ks8_k16_v2_m16 = req("ort_mlx_nax_std_int4_coop_ks8_k16_v2_m16");

    p.packed_int4_ks1_m8 = req("ort_mlx_nax_packed_int4_ks1_m8");
    p.packed_int4_ks1_m16 = req("ort_mlx_nax_packed_int4_ks1_m16");
    p.packed_int4_ks2_m8 = req("ort_mlx_nax_packed_int4_ks2_m8");
    p.packed_int4_ks2_m16 = req("ort_mlx_nax_packed_int4_ks2_m16");
    p.packed_int4_ks4_m8 = req("ort_mlx_nax_packed_int4_ks4_m8");

    p.packed_int3_ks1_m8 = req("ort_mlx_nax_packed_int3_ks1_m8");
    p.packed_int3_ks1_m16 = req("ort_mlx_nax_packed_int3_ks1_m16");
    p.packed_int3_ks2_m8 = req("ort_mlx_nax_packed_int3_ks2_m8");
    p.packed_int3_ks2_m16 = req("ort_mlx_nax_packed_int3_ks2_m16");
    p.packed_int3_ks4_m8 = req("ort_mlx_nax_packed_int3_ks4_m8");
    p.packed_int3_ks4_m16 = req("ort_mlx_nax_packed_int3_ks4_m16");
    p.packed_int3_ks8_m8 = req("ort_mlx_nax_packed_int3_ks8_m8");

    p.prefill_int4_sm32 = req("ort_mlx_nax_packed_prefill_int4_sm32");
    p.prefill_int4_sm64 = req("ort_mlx_nax_packed_prefill_int4_sm64");
    p.prefill_int3_sm32 = req("ort_mlx_nax_packed_prefill_int3_sm32");
    p.prefill_int3_sm64 = req("ort_mlx_nax_packed_prefill_int3_sm64");
    return p;
  }();
  return pipelines;
}

// QMoE pipelines are loaded lazily on first QMoE evaluation so models without
// QMoE never pay the pipeline-compilation cost during supports_nax_matmul().
const NaxQMoEPipelines& load_nax_qmoe_pipelines(mx::metal::Device& device) {
  static const NaxQMoEPipelines pipelines = [&device] {
    auto* lib = load_nax_matmul_library(device);
    NaxQMoEPipelines p;
    auto req = [&](const char* name) {
      auto* k = device.get_kernel(name, lib);
      if (!k) {
        throw std::runtime_error(std::string("Failed to resolve NAX QMoE kernel: ") + name);
      }
      return k;
    };
    p.qmoe_route = req("ort_qwen4_qmoe_route");
    p.qmoe_build_tiles = req("ort_qwen4_qmoe_build_tiles");
    p.qmoe_route_and_build_tiles = req("ort_qwen4_qmoe_route_and_build_tiles");
    p.qmoe_smallm_fc1 = req("ort_qwen4_qmoe_smallm_fc1_swiglu");
    p.qmoe_smallm_fc2 = req("ort_qwen4_qmoe_smallm_fc2_weighted");
    p.qmoe_fc1_bm8 = req("ort_qwen4_qmoe_nax_fc1_swiglu_bm8");
    p.qmoe_fc1_bm16 = req("ort_qwen4_qmoe_nax_fc1_swiglu_bm16");
    p.qmoe_fc1_bm32 = req("ort_qwen4_qmoe_nax_fc1_swiglu_bm32");
    p.qmoe_fc2_bm8 = req("ort_qwen4_qmoe_nax_fc2_weighted_bm8");
    p.qmoe_fc2_bm16 = req("ort_qwen4_qmoe_nax_fc2_weighted_bm16");
    p.qmoe_fc2_bm32 = req("ort_qwen4_qmoe_nax_fc2_weighted_bm32");
    p.qmoe_reduce8 = req("ort_qwen4_qmoe_reduce8");
    return p;
  }();
  return pipelines;
}

mx::array materialize_aligned(
    mx::metal::CommandEncoder& encoder,
    const NaxMatMulPipelines& pipelines,
    const mx::array& a,
    size_t alignment,
    bool& copied) {
  if (is_aligned(a, alignment)) {
    return a;
  }
  mx::array tmp(a.shape(), a.dtype(), nullptr, {});
  tmp.set_data(mx::allocator::malloc(tmp.nbytes()));
  encoder.add_temporary(tmp);
  const uint64_t nbytes = static_cast<uint64_t>(tmp.nbytes());
  if (nbytes > 0) {
    encoder.set_compute_pipeline_state(pipelines.copy_bytes);
    encoder.set_input_array(a, 0);
    encoder.set_output_array(tmp, 1);
    encoder.set_bytes(nbytes, 2);
    const size_t threads = std::min<size_t>(nbytes, 65536);
    const size_t groups = (threads + 255) / 256;
    encoder.dispatch_threadgroups({groups, 1, 1}, {256, 1, 1});
    copied = true;
  }
  return tmp;
}

class NaxStdInt4MatMul : public mx::Primitive {
 public:
  NaxStdInt4MatMul(mx::Stream stream, int n, int k) : Primitive(stream), n_(n), k_(k) {}

  const char* name() const override { return "OrtMlxNaxStdInt4MatMul"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NaxStdInt4MatMul*>(&other);
    return rhs && n_ == rhs->n_ && k_ == rhs->k_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {{inputs[0].shape(0), n_}};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("OrtMlxNaxStdInt4MatMul is GPU-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    if (inputs.size() != 3) {
      throw std::runtime_error("OrtMlxNaxStdInt4MatMul expects 3 inputs");
    }
    if (n_ <= 0 || (n_ % 4) != 0 || k_ <= 0 || (k_ % 32) != 0) {
      throw std::runtime_error(
          "OrtMlxNaxStdInt4MatMul requires n > 0 (n % 4 == 0) and k > 0 (k % 32 == 0)");
    }
    const auto& a = inputs[0];
    const auto& w = inputs[1];
    const auto& s = inputs[2];
    if (a.ndim() != 2 || a.dtype() != mx::float16 || a.shape(1) != k_ || !a.flags().row_contiguous ||
        w.ndim() != 2 || w.dtype() != mx::uint32 || w.shape(0) != n_ || w.shape(1) != k_ / 8 ||
        !w.flags().row_contiguous || s.ndim() != 2 || s.dtype() != mx::float16 || s.shape(0) != n_ ||
        s.shape(1) != k_ / 32 || !s.flags().row_contiguous) {
      throw std::runtime_error("OrtMlxNaxStdInt4MatMul invalid input tensor contract");
    }

    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const int m = a.shape(0);
    if (m == 0) {
      return;
    }

    auto& st = stream();
    auto& device = mx::metal::device(st.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(st);

    bool copied = false;
    mx::array a_al = materialize_aligned(encoder, pipelines, a, 8, copied);
    mx::array w_al = materialize_aligned(encoder, pipelines, w, 16, copied);
    if (copied) {
      encoder.barrier();
    }

    const uint32_t groups = static_cast<uint32_t>(k_ / 32);
    const NaxMatMulParams params{
        static_cast<uint32_t>(m),
        static_cast<uint32_t>(k_),
        static_cast<uint32_t>(n_),
        groups};

    const bool m_gt_8 = (m > 8);
    const bool aligned_n = (n_ % 32) == 0;
    const bool use_vec2 = (aligned_n && n_ >= 32768 && groups >= 16);
    constexpr size_t ks = 8u;
    MTL::ComputePipelineState* pipe = !aligned_n
        ? (m_gt_8 ? pipelines.std_int4_ks8p_unaligned_m16 : pipelines.std_int4_ks8p_unaligned_m8)
        : (use_vec2
               ? (m_gt_8 ? pipelines.std_int4_ks8_k16_v2_m16 : pipelines.std_int4_ks8_k16_v2_m8)
               : (m_gt_8 ? pipelines.std_int4_ks8p_m16 : pipelines.std_int4_ks8p_m8));

    const size_t grid_x = static_cast<size_t>((n_ + 31) / 32);
    const size_t grid_y = m_gt_8 ? static_cast<size_t>((m + 15) / 16) : 1;

    encoder.set_compute_pipeline_state(pipe);
    encoder.set_input_array(a_al, 0);
    encoder.set_input_array(w_al, 1);
    encoder.set_input_array(s, 2);
    encoder.set_output_array(out, 3);
    encoder.set_bytes(params, 4);
    encoder.dispatch_threadgroups({grid_x, grid_y, 1}, {32 * ks, 1, 1});
  }

 private:
  int n_;
  int k_;
};

class NaxPackedMatMul : public mx::Primitive {
 public:
  NaxPackedMatMul(mx::Stream stream, int n, int k, bool is_int3)
      : Primitive(stream), n_(n), k_(k), is_int3_(is_int3) {}

  const char* name() const override { return "OrtMlxNaxPackedMatMul"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NaxPackedMatMul*>(&other);
    return rhs && n_ == rhs->n_ && k_ == rhs->k_ && is_int3_ == rhs->is_int3_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    auto out_shape = inputs[0].shape();
    out_shape.back() = n_;
    return {std::move(out_shape)};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("OrtMlxNaxPackedMatMul is GPU-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    if (inputs.size() != 3) {
      throw std::runtime_error("OrtMlxNaxPackedMatMul expects 3 inputs");
    }
    const auto& a = inputs[0];
    const auto& w = inputs[1];
    const auto& s = inputs[2];
    const int tiles = n_ / 32;
    const int groups = k_ / 32;
    const int words = is_int3_ ? 3 : 4;
    if (a.ndim() < 1 || a.dtype() != mx::float16 || a.shape(-1) != k_ || !a.flags().row_contiguous ||
        w.ndim() != 4 || w.dtype() != mx::uint32 || w.shape(0) != tiles || w.shape(1) != groups ||
        w.shape(2) != 32 || w.shape(3) != words || !w.flags().row_contiguous || s.ndim() != 4 ||
        s.dtype() != mx::float16 || s.shape(0) != tiles || s.shape(1) != groups || s.shape(2) != 8 ||
        s.shape(3) != 4 || !s.flags().row_contiguous) {
      throw std::runtime_error("OrtMlxNaxPackedMatMul invalid input tensor contract");
    }

    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const size_t m_size = a.size() / static_cast<size_t>(k_);
    if (m_size == 0) {
      return;
    }
    if (m_size > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::runtime_error("OrtMlxNaxPackedMatMul activation row count overflow");
    }
    const uint32_t m = static_cast<uint32_t>(m_size);

    auto& st = stream();
    auto& device = mx::metal::device(st.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(st);

    bool copied = false;
    mx::array a_al = materialize_aligned(encoder, pipelines, a, 8, copied);
    mx::array w_al = materialize_aligned(encoder, pipelines, w, 16, copied);
    mx::array s_al = materialize_aligned(encoder, pipelines, s, 8, copied);
    if (copied) {
      encoder.barrier();
    }

    const NaxMatMulParams params{
        m,
        static_cast<uint32_t>(k_),
        static_cast<uint32_t>(n_),
        static_cast<uint32_t>(groups)};

    if (m > 16u) {
      const bool wide_m = (m > 64u);
      const size_t bm = wide_m ? 128u : 64u;
      MTL::ComputePipelineState* pipe = is_int3_
          ? (wide_m ? pipelines.prefill_int3_sm64 : pipelines.prefill_int3_sm32)
          : (wide_m ? pipelines.prefill_int4_sm64 : pipelines.prefill_int4_sm32);
      const size_t grid_x = static_cast<size_t>((tiles + 1) / 2);
      const size_t grid_y = (m_size + bm - 1u) / bm;
      encoder.set_compute_pipeline_state(pipe);
      encoder.set_input_array(a_al, 0);
      encoder.set_input_array(w_al, 1);
      encoder.set_input_array(s_al, 2);
      encoder.set_output_array(out, 3);
      encoder.set_bytes(params, 4);
      encoder.dispatch_threadgroups({grid_x, grid_y, 1}, {128, 1, 1});
      return;
    }

    const bool m_gt_8 = (m > 8u);
    uint32_t ks = 1;
    MTL::ComputePipelineState* pipe = nullptr;
    if (is_int3_) {
      if (m_gt_8) {
        ks = (groups >= 4) ? 4u : (groups >= 2 ? 2u : 1u);
      } else if (groups >= 8 && n_ >= 16384) {
        ks = 8u;
      } else if (groups >= 4) {
        ks = 4u;
      } else if (groups >= 2) {
        ks = 2u;
      } else {
        ks = 1u;
      }
      switch (ks) {
        case 8:
          pipe = pipelines.packed_int3_ks8_m8;
          break;
        case 4:
          pipe = m_gt_8 ? pipelines.packed_int3_ks4_m16 : pipelines.packed_int3_ks4_m8;
          break;
        case 2:
          pipe = m_gt_8 ? pipelines.packed_int3_ks2_m16 : pipelines.packed_int3_ks2_m8;
          break;
        default:
          pipe = m_gt_8 ? pipelines.packed_int3_ks1_m16 : pipelines.packed_int3_ks1_m8;
          break;
      }
    } else {
      if (groups < 2) {
        ks = 1u;
      } else if (m_gt_8) {
        ks = 2u;
      } else if (k_ == 5120 && n_ == 10240) {
        ks = 1u;
      } else if (groups >= 4 && k_ <= 5120 && n_ >= 14336 && n_ <= 65536) {
        ks = 4u;
      } else {
        ks = 2u;
      }
      switch (ks) {
        case 4:
          pipe = pipelines.packed_int4_ks4_m8;
          break;
        case 2:
          pipe = m_gt_8 ? pipelines.packed_int4_ks2_m16 : pipelines.packed_int4_ks2_m8;
          break;
        default:
          pipe = m_gt_8 ? pipelines.packed_int4_ks1_m16 : pipelines.packed_int4_ks1_m8;
          break;
      }
    }

    encoder.set_compute_pipeline_state(pipe);
    encoder.set_input_array(a_al, 0);
    encoder.set_input_array(w_al, 1);
    encoder.set_input_array(s_al, 2);
    encoder.set_output_array(out, 3);
    encoder.set_bytes(params, 4);
    encoder.dispatch_threadgroups(
        {static_cast<size_t>(tiles), 1, 1}, {static_cast<size_t>(32 * ks), 1, 1});
  }

 private:
  int n_;
  int k_;
  bool is_int3_;
};


class NaxQwen4QMoE : public mx::Primitive {
 public:
  explicit NaxQwen4QMoE(mx::Stream stream) : Primitive(stream) {}

  const char* name() const override { return "OrtMlxNaxQwen4QMoE"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const NaxQwen4QMoE*>(&other) != nullptr;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {{inputs[0].shape(0), 2048}};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("OrtMlxNaxQwen4QMoE is GPU-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    if (inputs.size() != 6) {
      throw std::runtime_error("OrtMlxNaxQwen4QMoE expects 6 inputs");
    }
    const auto& x = inputs[0];
    const auto& router = inputs[1];
    const auto& fc1_w = inputs[2];
    const auto& fc1_s = inputs[3];
    const auto& fc2_w = inputs[4];
    const auto& fc2_s = inputs[5];
    const int t = x.shape(0);
    if (x.ndim() != 2 || x.dtype() != mx::float16 || x.shape(1) != 2048 ||
        !x.flags().row_contiguous || router.ndim() != 2 || router.dtype() != mx::float16 ||
        router.shape(0) != t || router.shape(1) != 256 || !router.flags().row_contiguous ||
        fc1_w.ndim() != 3 || fc1_w.dtype() != mx::uint32 || fc1_w.shape(0) != 256 ||
        fc1_w.shape(1) != 1024 || fc1_w.shape(2) != 256 || !fc1_w.flags().row_contiguous ||
        fc1_s.ndim() != 3 || fc1_s.dtype() != mx::float16 || fc1_s.shape(0) != 256 ||
        fc1_s.shape(1) != 1024 || fc1_s.shape(2) != 64 || !fc1_s.flags().row_contiguous ||
        fc2_w.ndim() != 3 || fc2_w.dtype() != mx::uint32 || fc2_w.shape(0) != 256 ||
        fc2_w.shape(1) != 2048 || fc2_w.shape(2) != 64 || !fc2_w.flags().row_contiguous ||
        fc2_s.ndim() != 3 || fc2_s.dtype() != mx::float16 || fc2_s.shape(0) != 256 ||
        fc2_s.shape(1) != 2048 || fc2_s.shape(2) != 16 || !fc2_s.flags().row_contiguous) {
      throw std::runtime_error("OrtMlxNaxQwen4QMoE invalid input tensor contract");
    }

    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (t == 0) {
      return;
    }

    auto& st = stream();
    auto& device = mx::metal::device(st.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& qmoe_pipelines = load_nax_qmoe_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(st);

    bool copied = false;
    mx::array x_al = materialize_aligned(encoder, pipelines, x, 8, copied);
    mx::array fc1_w_al = materialize_aligned(encoder, pipelines, fc1_w, 16, copied);
    mx::array fc2_w_al = materialize_aligned(encoder, pipelines, fc2_w, 16, copied);
    if (copied) {
      encoder.barrier();
    }

    const uint32_t tu = static_cast<uint32_t>(t);
    const uint32_t routes = tu * 8u;
    const uint32_t bm = (tu <= 8u) ? 8u : ((tu <= 16u) ? 16u : 32u);
    const uint32_t max_tiles =
        (tu <= bm) ? routes : (std::min<uint32_t>(256u, routes) + routes / bm);

    const NaxQwen4QMoEParams params{tu, max_tiles, bm, 0u};

    const char* smallm_env = std::getenv("ORT_MLX_QMOE_SMALLM");
    const bool use_smallm = (smallm_env && smallm_env[0] == '1' && smallm_env[1] == '\0');

    if (tu <= 8u) {
      // Single packed 256-byte-aligned scratch buffer (replaces 9 separate GPU mallocs)
      // + fused top-8 router/histogram/tile-builder for both smallm and NAX bm8 paths.
      auto align256 = [](int64_t n) -> int64_t { return (n + 255) & ~int64_t(255); };
      int64_t off = 0;
      const int64_t off_route_exp = off;
      off = align256(off + int64_t(routes) * 4);
      const int64_t off_tile_cnt = off;
      off = align256(off + 4);
      const int64_t off_tile_meta = off;
      off = align256(off + int64_t(max_tiles) * 16);
      const int64_t off_sorted_tok = off;
      off = align256(off + int64_t(routes) * 4);
      const int64_t off_sorted_slot = off;
      off = align256(off + int64_t(routes) * 4);
      const int64_t off_sorted_gate = off;
      off = align256(off + int64_t(routes) * 2);
      const int64_t off_a2 = off;
      off = align256(off + int64_t(routes) * 512 * 2);
      const int64_t off_c2 = off;
      off = align256(off + int64_t(routes) * 2048 * 2);

      mx::array scratch({static_cast<int>(off)}, mx::uint8, nullptr, {});
      scratch.set_data(mx::allocator::malloc(static_cast<size_t>(off)));
      encoder.add_temporary(scratch);

      // 1. Fused exact top-8 routing + FP32 softmax + expert histogram + tile metadata + scatter
      encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_route_and_build_tiles);
      encoder.set_input_array(router, 0);
      encoder.set_output_array(scratch, 1, off_route_exp);
      encoder.set_output_array(scratch, 2, off_tile_cnt);
      encoder.set_output_array(scratch, 3, off_tile_meta);
      encoder.set_output_array(scratch, 4, off_sorted_tok);
      encoder.set_output_array(scratch, 5, off_sorted_slot);
      encoder.set_output_array(scratch, 6, off_sorted_gate);
      encoder.set_bytes(params, 7);
      encoder.dispatch_threadgroups({1, 1, 1}, {256, 1, 1});
      encoder.barrier();

      if (use_smallm) {
        // 2. Zero-barrier SIMD-register FC1 + fused SwiGLU
        encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_smallm_fc1);
        encoder.set_input_array(x_al, 0);
        encoder.set_input_array(fc1_w_al, 1);
        encoder.set_input_array(fc1_s, 2);
        encoder.set_input_array(scratch, 3, off_tile_cnt);
        encoder.set_input_array(scratch, 4, off_tile_meta);
        encoder.set_input_array(scratch, 5, off_sorted_tok);
        encoder.set_output_array(scratch, 6, off_a2);
        encoder.dispatch_threadgroups({64, static_cast<size_t>(max_tiles), 1}, {128, 1, 1});
        encoder.barrier();

        // 3. Zero-barrier 16-lane half-warp SIMD-register FC2 + weighted scatter
        encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_smallm_fc2);
        encoder.set_input_array(scratch, 0, off_a2);
        encoder.set_input_array(fc2_w_al, 1);
        encoder.set_input_array(fc2_s, 2);
        encoder.set_input_array(scratch, 3, off_tile_cnt);
        encoder.set_input_array(scratch, 4, off_tile_meta);
        encoder.set_input_array(scratch, 5, off_sorted_slot);
        encoder.set_input_array(scratch, 6, off_sorted_gate);
        encoder.set_output_array(scratch, 7, off_c2);
        encoder.dispatch_threadgroups({64, static_cast<size_t>(max_tiles), 1}, {128, 1, 1});
        encoder.barrier();
      } else {
        // 2. Grouped NAX FC1 + fused SwiGLU (bm=8)
        encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_fc1_bm8);
        encoder.set_input_array(x_al, 0);
        encoder.set_input_array(fc1_w_al, 1);
        encoder.set_input_array(fc1_s, 2);
        encoder.set_input_array(scratch, 3, off_tile_cnt);
        encoder.set_input_array(scratch, 4, off_tile_meta);
        encoder.set_input_array(scratch, 5, off_sorted_tok);
        encoder.set_output_array(scratch, 6, off_a2);
        encoder.dispatch_threadgroups({32, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
        encoder.barrier();

        // 3. Grouped NAX FC2 + weighted scatter (bm=8)
        encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_fc2_bm8);
        encoder.set_input_array(scratch, 0, off_a2);
        encoder.set_input_array(fc2_w_al, 1);
        encoder.set_input_array(fc2_s, 2);
        encoder.set_input_array(scratch, 3, off_tile_cnt);
        encoder.set_input_array(scratch, 4, off_tile_meta);
        encoder.set_input_array(scratch, 5, off_sorted_slot);
        encoder.set_input_array(scratch, 6, off_sorted_gate);
        encoder.set_output_array(scratch, 7, off_c2);
        encoder.dispatch_threadgroups({64, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
        encoder.barrier();
      }

      // 4. Reduce k=0..7 weighted expert outputs
      encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_reduce8);
      encoder.set_input_array(scratch, 0, off_route_exp);
      encoder.set_input_array(scratch, 1, off_c2);
      encoder.set_output_array(out, 2);
      encoder.dispatch_threadgroups({2, static_cast<size_t>(t), 1}, {256, 1, 1});
      return;
    }

    auto make_tmp = [&](mx::Shape shape, mx::Dtype dt) {
      mx::array arr(std::move(shape), dt, nullptr, {});
      arr.set_data(mx::allocator::malloc(arr.nbytes()));
      encoder.add_temporary(arr);
      return arr;
    };

    const int ri = static_cast<int>(routes);
    const int mti = static_cast<int>(max_tiles);
    mx::array route_expert = make_tmp({ri}, mx::int32);
    mx::array route_gate = make_tmp({ri}, mx::float16);
    mx::array tile_count = make_tmp({1}, mx::uint32);
    mx::array tile_meta = make_tmp({mti, 4}, mx::uint32);
    mx::array sorted_token = make_tmp({ri}, mx::uint32);
    mx::array sorted_slot = make_tmp({ri}, mx::uint32);
    mx::array sorted_gate = make_tmp({ri}, mx::float16);
    mx::array a2 = make_tmp({ri, 512}, mx::float16);
    mx::array c2 = make_tmp({ri, 2048}, mx::float16);

    // 1. Exact top-8 routing + FP32 softmax
    encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_route);
    encoder.set_input_array(router, 0);
    encoder.set_output_array(route_expert, 1);
    encoder.set_output_array(route_gate, 2);
    encoder.dispatch_threadgroups({1, static_cast<size_t>(t), 1}, {32, 1, 1});
    encoder.barrier();

    // 2. Expert-major histogram + tile metadata + route scatter
    encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_build_tiles);
    encoder.set_input_array(route_expert, 0);
    encoder.set_input_array(route_gate, 1);
    encoder.set_output_array(tile_count, 2);
    encoder.set_output_array(tile_meta, 3);
    encoder.set_output_array(sorted_token, 4);
    encoder.set_output_array(sorted_slot, 5);
    encoder.set_output_array(sorted_gate, 6);
    encoder.set_bytes(params, 7);
    encoder.dispatch_threadgroups({1, 1, 1}, {256, 1, 1});
    encoder.barrier();

    // 3. Grouped NAX FC1 + fused SwiGLU
    MTL::ComputePipelineState* fc1_pipe =
        (bm == 8u) ? qmoe_pipelines.qmoe_fc1_bm8
                   : ((bm == 16u) ? qmoe_pipelines.qmoe_fc1_bm16 : qmoe_pipelines.qmoe_fc1_bm32);
    encoder.set_compute_pipeline_state(fc1_pipe);
    encoder.set_input_array(x_al, 0);
    encoder.set_input_array(fc1_w_al, 1);
    encoder.set_input_array(fc1_s, 2);
    encoder.set_input_array(tile_count, 3);
    encoder.set_input_array(tile_meta, 4);
    encoder.set_input_array(sorted_token, 5);
    encoder.set_output_array(a2, 6);
    encoder.dispatch_threadgroups({32, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
    encoder.barrier();

    // 4. Grouped NAX FC2 + weighted scatter
    MTL::ComputePipelineState* fc2_pipe =
        (bm == 8u) ? qmoe_pipelines.qmoe_fc2_bm8
                   : ((bm == 16u) ? qmoe_pipelines.qmoe_fc2_bm16 : qmoe_pipelines.qmoe_fc2_bm32);
    encoder.set_compute_pipeline_state(fc2_pipe);
    encoder.set_input_array(a2, 0);
    encoder.set_input_array(fc2_w_al, 1);
    encoder.set_input_array(fc2_s, 2);
    encoder.set_input_array(tile_count, 3);
    encoder.set_input_array(tile_meta, 4);
    encoder.set_input_array(sorted_slot, 5);
    encoder.set_input_array(sorted_gate, 6);
    encoder.set_output_array(c2, 7);
    encoder.dispatch_threadgroups({64, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
    encoder.barrier();

    // 5. Reduce k=0..7 weighted expert outputs
    encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_reduce8);
    encoder.set_input_array(route_expert, 0);
    encoder.set_input_array(c2, 1);
    encoder.set_output_array(out, 2);
    encoder.dispatch_threadgroups({2, static_cast<size_t>(t), 1}, {256, 1, 1});
  }
};

#endif  // ORT_MLX_HAS_METAL4_NAX

}  // namespace

extern "C" int onnxrt_mlx_array_is_aligned(mlx_array a_in, size_t alignment) {
  if (!a_in.ctx || alignment == 0) {
    return 0;
  }
  const auto& a = *static_cast<const mx::array*>(a_in.ctx);
  return is_aligned(a, alignment) ? 1 : 0;
}

extern "C" int onnxrt_mlx_copy_to_aligned(
    mlx_array* result,
    mlx_array src_in,
    size_t alignment,
    mlx_stream stream,
    char* error,
    size_t error_len) {
  try {
    if (!result || !src_in.ctx || !stream.ctx || alignment == 0) {
      throw std::invalid_argument("onnxrt_mlx_copy_to_aligned requires valid array, stream, and alignment");
    }
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    auto c = mx::contiguous(*static_cast<const mx::array*>(src_in.ctx), false, execution);
    c.eval();
    mx::array out = c;
    if (!is_aligned(c, alignment) && c.nbytes() > 0) {
      // Allocate a fresh MLX buffer (offset 0, 256-byte aligned on Metal) instead of mx::copy,
      // which shares the input buffer when buffer_size <= nbytes + 16384.
      mx::array fresh(mx::allocator::malloc(c.nbytes()), c.shape(), c.dtype());
      std::memcpy(fresh.data<void>(), c.data<void>(), c.nbytes());
      out = std::move(fresh);
    }
    if (result->ctx) {
      *static_cast<mx::array*>(result->ctx) = std::move(out);
    } else {
      result->ctx = new mx::array(std::move(out));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
}

extern "C" int onnxrt_mlx_supports_nax_matmul(mlx_stream stream) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    if (execution.device.type != mx::Device::gpu) {
      return 0;
    }
    auto& device = mx::metal::device(execution.device);
    if (!ort_mlx::device_supports_metal4_nax(device.mtl_device())) {
      return 0;
    }
    (void)load_nax_matmul_pipelines(device);
    return 1;
  } catch (...) {
    return 0;
  }
#else
  (void)stream;
  return 0;
#endif
}

extern "C" int onnxrt_mlx_nax_std_int4_matmul(
    mlx_array* result,
    mlx_array a_in,
    mlx_array w_in,
    mlx_array s_in,
    int n,
    int k,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    if (n <= 0 || (n % 4) != 0 || k <= 0 || (k % 32) != 0) {
      throw std::invalid_argument(
          "OrtMlxNaxStdInt4MatMul requires n > 0 (n % 4 == 0) and k > 0 (k % 32 == 0)");
    }
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    auto a = mx::contiguous(*static_cast<const mx::array*>(a_in.ctx), false, execution);
    auto w = mx::contiguous(*static_cast<const mx::array*>(w_in.ctx), false, execution);
    auto s = mx::contiguous(*static_cast<const mx::array*>(s_in.ctx), false, execution);
    if (a.ndim() != 2 || a.dtype() != mx::float16 || a.shape(1) != k || w.ndim() != 2 ||
        w.dtype() != mx::uint32 || w.shape(0) != n || w.shape(1) != k / 8 || s.ndim() != 2 ||
        s.dtype() != mx::float16 || s.shape(0) != n || s.shape(1) != k / 32) {
      throw std::invalid_argument("OrtMlxNaxStdInt4MatMul invalid input tensor contract");
    }
    const mx::Shape out_shape{a.shape(0), n};
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<NaxStdInt4MatMul>(execution, n, k),
        {std::move(a), std::move(w), std::move(s)});
    if (result->ctx) {
      *static_cast<mx::array*>(result->ctx) = std::move(out);
    } else {
      result->ctx = new mx::array(std::move(out));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result;
  (void)a_in;
  (void)w_in;
  (void)s_in;
  (void)n;
  (void)k;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX MatMul was not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_nax_packed_matmul(
    mlx_array* result,
    mlx_array a_in,
    mlx_array w_in,
    mlx_array s_in,
    int n,
    int k,
    int is_int3,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    auto a = mx::contiguous(*static_cast<const mx::array*>(a_in.ctx), false, execution);
    auto w = mx::contiguous(*static_cast<const mx::array*>(w_in.ctx), false, execution);
    auto s = mx::contiguous(*static_cast<const mx::array*>(s_in.ctx), false, execution);
    if (a.ndim() < 1 || a.shape(-1) != k) {
      throw std::invalid_argument("OrtMlxNaxPackedMatMul activation rank/K mismatch");
    }
    auto out_shape = a.shape();
    out_shape.back() = n;
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<NaxPackedMatMul>(execution, n, k, is_int3 != 0),
        {std::move(a), std::move(w), std::move(s)});
    if (result->ctx) {
      *static_cast<mx::array*>(result->ctx) = std::move(out);
    } else {
      result->ctx = new mx::array(std::move(out));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result;
  (void)a_in;
  (void)w_in;
  (void)s_in;
  (void)n;
  (void)k;
  (void)is_int3;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX packed MatMul was not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_nax_qwen4_qmoe(
    mlx_array* result,
    mlx_array x_in,
    mlx_array router_in,
    mlx_array fc1_w_in,
    mlx_array fc1_s_in,
    mlx_array fc2_w_in,
    mlx_array fc2_s_in,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    auto x = mx::contiguous(*static_cast<const mx::array*>(x_in.ctx), false, execution);
    auto router = mx::contiguous(*static_cast<const mx::array*>(router_in.ctx), false, execution);
    auto fc1_w = mx::contiguous(*static_cast<const mx::array*>(fc1_w_in.ctx), false, execution);
    auto fc1_s = mx::contiguous(*static_cast<const mx::array*>(fc1_s_in.ctx), false, execution);
    auto fc2_w = mx::contiguous(*static_cast<const mx::array*>(fc2_w_in.ctx), false, execution);
    auto fc2_s = mx::contiguous(*static_cast<const mx::array*>(fc2_s_in.ctx), false, execution);
    if (x.ndim() != 2 || x.dtype() != mx::float16 || x.shape(1) != 2048 || router.ndim() != 2 ||
        router.dtype() != mx::float16 || router.shape(0) != x.shape(0) || router.shape(1) != 256 ||
        fc1_w.ndim() != 3 || fc1_w.dtype() != mx::uint32 || fc1_w.shape(0) != 256 ||
        fc1_w.shape(1) != 1024 || fc1_w.shape(2) != 256 || fc1_s.ndim() != 3 ||
        fc1_s.dtype() != mx::float16 || fc1_s.shape(0) != 256 || fc1_s.shape(1) != 1024 ||
        fc1_s.shape(2) != 64 || fc2_w.ndim() != 3 || fc2_w.dtype() != mx::uint32 ||
        fc2_w.shape(0) != 256 || fc2_w.shape(1) != 2048 || fc2_w.shape(2) != 64 ||
        fc2_s.ndim() != 3 || fc2_s.dtype() != mx::float16 || fc2_s.shape(0) != 256 ||
        fc2_s.shape(1) != 2048 || fc2_s.shape(2) != 16) {
      throw std::invalid_argument("OrtMlxNaxQwen4QMoE invalid input tensor contract");
    }
    const mx::Shape out_shape{x.shape(0), 2048};
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<NaxQwen4QMoE>(execution),
        {std::move(x),
         std::move(router),
         std::move(fc1_w),
         std::move(fc1_s),
         std::move(fc2_w),
         std::move(fc2_s)});
    if (result->ctx) {
      *static_cast<mx::array*>(result->ctx) = std::move(out);
    } else {
      result->ctx = new mx::array(std::move(out));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result;
  (void)x_in;
  (void)router_in;
  (void)fc1_w_in;
  (void)fc1_s_in;
  (void)fc2_w_in;
  (void)fc2_s_in;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX Qwen4 QMoE was not compiled into this build");
  return 1;
#endif
}
