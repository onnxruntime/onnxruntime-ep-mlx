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

struct CopyStrided4F16Params {
  uint32_t d1;
  uint32_t d2;
  uint32_t d3;
  uint32_t _pad;
  int64_t base_byte_offset;
  int64_t s1;
  int64_t s2;
  int64_t s3;
};

struct NaxMatMulPipelines {
  MTL::ComputePipelineState* copy_bytes = nullptr;
  MTL::ComputePipelineState* copy_strided4_f16 = nullptr;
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

struct NaxQwen4SparsePipelines {
  // GQA-8 SparsePagedAttention and fused QSA PackedSparseAttentionIndexer.
  MTL::ComputePipelineState* qwen4_sparse_attn_gqa8_partials = nullptr;
  MTL::ComputePipelineState* qwen4_sparse_attn_gqa8_reduce = nullptr;
  MTL::ComputePipelineState* qwen4_qsa_prep_keys = nullptr;
  MTL::ComputePipelineState* qwen4_qsa_prep_queries = nullptr;
  MTL::ComputePipelineState* qwen4_qsa_score = nullptr;
  MTL::ComputePipelineState* qwen4_qsa_topk_expand = nullptr;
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
    p.copy_strided4_f16 = req("ort_mlx_copy_strided4_f16");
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

// Qwen4 sparse attention and QSA pipelines are loaded lazily on first use.
const NaxQwen4SparsePipelines& load_nax_qwen4_sparse_pipelines(mx::metal::Device& device) {
  static const NaxQwen4SparsePipelines pipelines = [&device] {
    auto* lib = load_nax_matmul_library(device);
    NaxQwen4SparsePipelines p;
    auto req = [&](const char* name) {
      auto* k = device.get_kernel(name, lib);
      if (!k) {
        throw std::runtime_error(
            std::string("Failed to resolve NAX Qwen4 sparse kernel: ") + name);
      }
      return k;
    };
    p.qwen4_sparse_attn_gqa8_partials = req("ort_qwen4_sparse_attn_gqa8_partials");
    p.qwen4_sparse_attn_gqa8_reduce = req("ort_qwen4_sparse_attn_gqa8_reduce");
    p.qwen4_qsa_prep_keys = req("ort_qwen4_qsa_prep_keys");
    p.qwen4_qsa_prep_queries = req("ort_qwen4_qsa_prep_queries");
    p.qwen4_qsa_score = req("ort_qwen4_qsa_score");
    p.qwen4_qsa_topk_expand = req("ort_qwen4_qsa_topk_expand");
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

struct Qwen4SparseAttnParams {
  int32_t past;
  uint32_t nq;
  uint32_t block_size;
  uint32_t capacity;
  float scale;
  uint32_t partitions;
  uint32_t q_head_stride4;
  uint32_t q_row_stride4;
  uint32_t k_head_stride4;
  uint32_t k_row_stride4;
  uint32_t v_head_stride4;
  uint32_t v_row_stride4;
};

class Qwen4SparseAttnGqa8Prim : public mx::Primitive {
 public:
  Qwen4SparseAttnGqa8Prim(
      mx::Stream stream,
      int32_t past,
      uint32_t nq,
      uint32_t block_size,
      uint32_t capacity,
      float scale)
      : Primitive(stream),
        past_(past),
        nq_(nq),
        block_size_(block_size),
        capacity_(capacity),
        scale_(scale) {}

  const char* name() const override { return "OrtMlxQwen4SparseAttnGqa8"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const Qwen4SparseAttnGqa8Prim*>(&other);
    return o != nullptr && past_ == o->past_ && nq_ == o->nq_ &&
        block_size_ == o->block_size_ && capacity_ == o->capacity_ && scale_ == o->scale_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>&) override {
    return {mx::Shape{static_cast<int>(nq_), 16 * 256}};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4SparseAttnGqa8 only supports Metal GPU");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (nq_ == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& sparse_pipelines = load_nax_qwen4_sparse_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };

    // inputs: 0=q [1,16,nq,256], 1=k_cache, 2=v_cache, 3=table, 4=new_k, 5=new_v, 6=ids, 7=counts
    auto prep_strided4_gpu = [&](const mx::array& a, bool& copied) -> mx::array {
      if (a.ndim() == 4 && a.strides(3) == 1 && a.strides(1) >= 0 && a.strides(2) >= 0 &&
          (a.strides(1) % 4) == 0 && (a.strides(2) % 4) == 0 && is_aligned(a, 8)) {
        return a;
      }
      mx::array tmp(a.shape(), mx::float16, nullptr, {});
      tmp.set_data(mx::allocator::malloc(tmp.nbytes()));
      encoder.add_temporary(tmp);
      const uint32_t d1 = static_cast<uint32_t>(a.shape(1));
      const uint32_t d2 = static_cast<uint32_t>(a.shape(2));
      const uint32_t d3 = static_cast<uint32_t>(a.shape(3));
      const uint32_t total = d1 * d2 * d3;
      if (total > 0) {
        CopyStrided4F16Params cp{};
        cp.d1 = d1;
        cp.d2 = d2;
        cp.d3 = d3;
        cp.base_byte_offset = static_cast<int64_t>(a.offset());
        cp.s1 = static_cast<int64_t>(a.strides(1));
        cp.s2 = static_cast<int64_t>(a.strides(2));
        cp.s3 = static_cast<int64_t>(a.strides(3));
        encoder.set_compute_pipeline_state(pipelines.copy_strided4_f16);
        encoder.set_input_array(a, 0, -static_cast<int64_t>(a.offset()));
        encoder.set_output_array(tmp, 1);
        encoder.set_bytes(cp, 2);
        const size_t groups = (static_cast<size_t>(total) + 255u) / 256u;
        encoder.dispatch_threadgroups({groups, 1, 1}, {256, 1, 1});
        copied = true;
      }
      return tmp;
    };

    bool c0 = false, c1 = false, c2 = false, c3 = false, c4 = false, c5 = false, c6 = false,
         c7 = false;
    auto q_in = prep_strided4_gpu(inputs[0], c0);
    auto kc = materialize_aligned(encoder, pipelines, inputs[1], 8, c1);
    auto vc = materialize_aligned(encoder, pipelines, inputs[2], 8, c2);
    auto tb = materialize_aligned(encoder, pipelines, inputs[3], 4, c3);
    auto nk_in = prep_strided4_gpu(inputs[4], c4);
    auto nv_in = prep_strided4_gpu(inputs[5], c5);
    auto ids = materialize_aligned(encoder, pipelines, inputs[6], 4, c6);
    auto cnt = materialize_aligned(encoder, pipelines, inputs[7], 4, c7);
    if (c0 || c1 || c2 || c3 || c4 || c5 || c6 || c7) {
      encoder.barrier();
    }

    const uint32_t partitions = (nq_ <= 8u) ? 10u : ((nq_ <= 16u) ? 4u : 1u);
    Qwen4SparseAttnParams p{};
    p.past = past_;
    p.nq = nq_;
    p.block_size = block_size_;
    p.capacity = capacity_;
    p.scale = scale_;
    p.partitions = partitions;
    p.q_head_stride4 = static_cast<uint32_t>(q_in.strides(1) / 4);
    p.q_row_stride4 = static_cast<uint32_t>(q_in.strides(2) / 4);
    p.k_head_stride4 = static_cast<uint32_t>(nk_in.strides(1) / 4);
    p.k_row_stride4 = static_cast<uint32_t>(nk_in.strides(2) / 4);
    p.v_head_stride4 = static_cast<uint32_t>(nv_in.strides(1) / 4);
    p.v_row_stride4 = static_cast<uint32_t>(nv_in.strides(2) / 4);

    if (partitions == 1u) {
      encoder.set_compute_pipeline_state(sparse_pipelines.qwen4_sparse_attn_gqa8_partials);
      encoder.set_input_array(q_in, 0);
      encoder.set_input_array(kc, 1);
      encoder.set_input_array(vc, 2);
      encoder.set_input_array(tb, 3);
      encoder.set_input_array(nk_in, 4);
      encoder.set_input_array(nv_in, 5);
      encoder.set_input_array(ids, 6);
      encoder.set_input_array(cnt, 7);
      encoder.set_output_array(out, 8);
      encoder.set_output_array(out, 9);
      encoder.set_output_array(out, 10);
      encoder.set_output_array(out, 11);
      encoder.set_bytes(p, 12);
      encoder.dispatch_threadgroups({2u, nq_, 1u}, {256u, 1u, 1u});
      return;
    }

    const size_t n_parts = static_cast<size_t>(16u) * nq_ * partitions;
    const size_t off_partials = 0u;
    const size_t off_sums = align256(off_partials + n_parts * 256u * sizeof(float));
    const size_t off_max = align256(off_sums + n_parts * sizeof(float));
    const size_t total_bytes = align256(off_max + n_parts * sizeof(float));
    if (total_bytes > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("Qwen4SparseAttnGqa8 scratch size exceeds INT_MAX");
    }

    mx::array scratch(mx::Shape{static_cast<int>(total_bytes)}, mx::uint8, nullptr, {});
    scratch.set_data(mx::allocator::malloc(total_bytes));
    encoder.add_temporary(scratch);

    encoder.set_compute_pipeline_state(sparse_pipelines.qwen4_sparse_attn_gqa8_partials);
    encoder.set_input_array(q_in, 0);
    encoder.set_input_array(kc, 1);
    encoder.set_input_array(vc, 2);
    encoder.set_input_array(tb, 3);
    encoder.set_input_array(nk_in, 4);
    encoder.set_input_array(nv_in, 5);
    encoder.set_input_array(ids, 6);
    encoder.set_input_array(cnt, 7);
    encoder.set_output_array(scratch, 8, off_partials);
    encoder.set_output_array(scratch, 9, off_sums);
    encoder.set_output_array(scratch, 10, off_max);
    encoder.set_output_array(out, 11);
    encoder.set_bytes(p, 12);
    encoder.dispatch_threadgroups({2u, nq_, partitions}, {256u, 1u, 1u});
    encoder.barrier();

    encoder.set_compute_pipeline_state(sparse_pipelines.qwen4_sparse_attn_gqa8_reduce);
    encoder.set_input_array(scratch, 0, off_partials);
    encoder.set_input_array(scratch, 1, off_sums);
    encoder.set_input_array(scratch, 2, off_max);
    encoder.set_output_array(out, 3);
    encoder.set_bytes(p, 4);
    encoder.dispatch_threadgroups({16u, nq_, 1u}, {64u, 1u, 1u});
  }

 private:
  int32_t past_;
  uint32_t nq_;
  uint32_t block_size_;
  uint32_t capacity_;
  float scale_;
};

// Wave 2G-2b: Fused QSA PackedSparseAttentionIndexer primitive.
struct Qwen4QsaIndexerParams {
  uint32_t rows;
  uint32_t row_offset;
  uint32_t chunk_rows;
  uint32_t old_len;
  uint32_t old_blocks;
  uint32_t old_tail;
  uint32_t blocks;
  uint32_t closed;
  uint32_t new_tail;
  uint32_t pending_cap;
  uint32_t positions;
  uint32_t budget_blocks;
  uint32_t width;
  uint32_t capture;
  uint32_t capture_count;
  float epsilon;
  float scale;
};

class Qwen4QsaIndexerPrim final : public mx::Primitive {
 public:
  Qwen4QsaIndexerPrim(mx::Stream stream, Qwen4QsaIndexerParams params)
      : mx::Primitive(stream), params_(params) {}

  const char* name() const override { return "OrtMlxQwen4QsaIndexer"; }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>&) override {
    return {
        mx::Shape{static_cast<int>(params_.rows), static_cast<int>(params_.width)},
        mx::Shape{static_cast<int>(params_.rows)},
        mx::Shape{static_cast<int>(params_.closed), 128},
        mx::Shape{1, static_cast<int>(params_.pending_cap), 128},
        mx::Shape{1, static_cast<int>(params_.capture), 128},
    };
  }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const Qwen4QsaIndexerPrim*>(&other);
    return o != nullptr &&
           params_.rows == o->params_.rows &&
           params_.old_len == o->params_.old_len &&
           params_.blocks == o->params_.blocks &&
           params_.pending_cap == o->params_.pending_cap &&
           params_.positions == o->params_.positions &&
           params_.budget_blocks == o->params_.budget_blocks &&
           params_.width == o->params_.width &&
           params_.capture == o->params_.capture &&
           params_.capture_count == o->params_.capture_count &&
           params_.epsilon == o->params_.epsilon &&
           params_.scale == o->params_.scale;
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4QsaIndexer is Metal GPU-only");
  }

  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override {
    const auto& query = inputs[0];
    const auto& key = inputs[1];
    const auto& q_norm = inputs[2];
    const auto& k_norm = inputs[3];
    const auto& cos_buf = inputs[4];
    const auto& sin_buf = inputs[5];
    const auto& state = inputs[6];
    const auto& pending = inputs[7];

    auto& ids = outputs[0];
    auto& counts = outputs[1];
    auto& stored_keys = outputs[2];
    auto& new_pending = outputs[3];
    auto& updates = outputs[4];

    for (auto& out : outputs) {
      out.set_data(mx::allocator::malloc(out.nbytes()));
    }
    if (params_.rows == 0u) {
      return;
    }

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& sparse_pipelines = load_nax_qwen4_sparse_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false, c1 = false, c2 = false, c3 = false;
    bool c4 = false, c5 = false, c6 = false, c7 = false;
    auto q_al = materialize_aligned(encoder, pipelines, query, 8, c0);
    auto k_al = materialize_aligned(encoder, pipelines, key, 8, c1);
    auto qn_al = materialize_aligned(encoder, pipelines, q_norm, 8, c2);
    auto kn_al = materialize_aligned(encoder, pipelines, k_norm, 8, c3);
    auto cos_al = materialize_aligned(encoder, pipelines, cos_buf, 8, c4);
    auto sin_al = materialize_aligned(encoder, pipelines, sin_buf, 8, c5);
    auto st_al = materialize_aligned(encoder, pipelines, state, 8, c6);
    auto pend_al = materialize_aligned(encoder, pipelines, pending, 8, c7);
    if (c0 || c1 || c2 || c3 || c4 || c5 || c6 || c7) {
      encoder.barrier();
    }

    Qwen4QsaIndexerParams p = params_;
    auto& stored_bind = (stored_keys.nbytes() > 0) ? stored_keys : new_pending;
    auto& updates_bind = (updates.nbytes() > 0) ? updates : new_pending;

    // 1. Key pooling + RMSNorm + RoPE + pending + updates
    encoder.set_compute_pipeline_state(sparse_pipelines.qwen4_qsa_prep_keys);
    encoder.set_input_array(k_al, 0);
    encoder.set_input_array(kn_al, 1);
    encoder.set_input_array(cos_al, 2);
    encoder.set_input_array(sin_al, 3);
    encoder.set_input_array(pend_al, 4);
    encoder.set_output_array(stored_bind, 5);
    encoder.set_output_array(new_pending, 6);
    encoder.set_output_array(updates_bind, 7);
    encoder.set_bytes(p, 8);
    encoder.dispatch_threadgroups({p.closed + 1u, 1u, 1u}, {32u, 1u, 1u});

    const uint32_t max_visible = (p.old_len + p.rows) >> 2u;
    const bool need_score = (p.blocks > 0u) && (max_visible > 0u);
    if (!need_score) {
      p.row_offset = 0u;
      p.chunk_rows = p.rows;
      encoder.set_compute_pipeline_state(sparse_pipelines.qwen4_qsa_topk_expand);
      encoder.set_input_array(new_pending, 0);
      encoder.set_output_array(ids, 1);
      encoder.set_output_array(counts, 2);
      encoder.set_bytes(p, 3);
      encoder.dispatch_threadgroups({p.rows, 1u, 1u}, {256u, 1u, 1u});
      return;
    }

    // Cap scores scratch at <= 16 MiB across 4K-260K prefill & decode.
    const uint32_t max_chunk_rows =
        std::max<uint32_t>(1u, std::min<uint32_t>(p.rows, (4u * 1024u * 1024u) / std::max<uint32_t>(1u, p.blocks)));
    const size_t q_rot_bytes = static_cast<size_t>(p.rows) * 4u * 128u * sizeof(float);
    const size_t scores_bytes = static_cast<size_t>(max_chunk_rows) * p.blocks * sizeof(float);
    const size_t off_scores = (q_rot_bytes + 255u) & ~size_t(255u);
    const size_t total_scratch = off_scores + scores_bytes;
    if (total_scratch < off_scores ||
        total_scratch > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("Qwen4QsaIndexer scratch size exceeds INT_MAX");
    }
    mx::array scratch(
        mx::allocator::malloc(total_scratch),
        mx::Shape{static_cast<int>(total_scratch)},
        mx::uint8);
    encoder.add_temporary(scratch);

    // 2. Query RMSNorm + RoPE (all rows)
    encoder.set_compute_pipeline_state(sparse_pipelines.qwen4_qsa_prep_queries);
    encoder.set_input_array(q_al, 0);
    encoder.set_input_array(qn_al, 1);
    encoder.set_input_array(cos_al, 2);
    encoder.set_input_array(sin_al, 3);
    encoder.set_output_array(scratch, 4, 0);
    encoder.set_bytes(p, 5);
    encoder.dispatch_threadgroups({p.rows, 1u, 1u}, {128u, 1u, 1u});
    encoder.barrier();

    // 3 & 4. Score + Radix Top-K Expand in bounded row chunks
    const uint32_t block_tgs = (p.blocks + 7u) / 8u;
    for (uint32_t r_off = 0u; r_off < p.rows; r_off += max_chunk_rows) {
      const uint32_t r_cnt = std::min<uint32_t>(max_chunk_rows, p.rows - r_off);
      p.row_offset = r_off;
      p.chunk_rows = r_cnt;

      encoder.set_compute_pipeline_state(sparse_pipelines.qwen4_qsa_score);
      encoder.set_input_array(scratch, 0, 0);
      encoder.set_input_array(st_al, 1);
      encoder.set_input_array(stored_bind, 2);
      encoder.set_output_array(scratch, 3, off_scores);
      encoder.set_bytes(p, 4);
      encoder.dispatch_threadgroups({block_tgs, (r_cnt + 7u) / 8u, 1u}, {256u, 1u, 1u});
      encoder.barrier();

      encoder.set_compute_pipeline_state(sparse_pipelines.qwen4_qsa_topk_expand);
      encoder.set_input_array(scratch, 0, off_scores);
      encoder.set_output_array(ids, 1);
      encoder.set_output_array(counts, 2);
      encoder.set_bytes(p, 3);
      encoder.dispatch_threadgroups({r_cnt, 1u, 1u}, {256u, 1u, 1u});
      if (r_off + r_cnt < p.rows) {
        encoder.barrier();
      }
    }
  }

 private:
  Qwen4QsaIndexerParams params_;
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

static void store_mlx_array(mlx_array* dst, mx::array&& src) {
  if (dst->ctx) {
    *static_cast<mx::array*>(dst->ctx) = std::move(src);
  } else {
    dst->ctx = new mx::array(std::move(src));
  }
}

extern "C" int onnxrt_mlx_qwen4_sparse_attn_gqa8(
    mlx_array* result,
    mlx_array q_in,
    mlx_array k_cache_in,
    mlx_array v_cache_in,
    mlx_array block_table_in,
    mlx_array new_k_in,
    mlx_array new_v_in,
    mlx_array ids_in,
    mlx_array counts_in,
    int32_t past,
    uint32_t nq,
    uint32_t block_size,
    uint32_t capacity,
    float scale,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    // Pass q/nk/nv without inspecting strides/alignment pre-eval; Qwen4SparseAttnGqa8Prim::eval_gpu
    // validates post-eval strides/alignment and materializes contiguous GPU copies if needed.
    auto q = *static_cast<const mx::array*>(q_in.ctx);
    auto kc = mx::contiguous(*static_cast<const mx::array*>(k_cache_in.ctx), false, execution);
    auto vc = mx::contiguous(*static_cast<const mx::array*>(v_cache_in.ctx), false, execution);
    auto tb = mx::contiguous(*static_cast<const mx::array*>(block_table_in.ctx), false, execution);
    auto nk = *static_cast<const mx::array*>(new_k_in.ctx);
    auto nv = *static_cast<const mx::array*>(new_v_in.ctx);
    auto ids = mx::contiguous(*static_cast<const mx::array*>(ids_in.ctx), false, execution);
    auto cnt = mx::contiguous(*static_cast<const mx::array*>(counts_in.ctx), false, execution);
    const uint64_t required_pages =
        (past > 0 && block_size > 0u)
            ? ((static_cast<uint64_t>(past) + static_cast<uint64_t>(block_size) - 1u) /
               static_cast<uint64_t>(block_size))
            : 0u;
    if (past < 0 || block_size == 0u || capacity == 0u ||
        static_cast<uint64_t>(nq) > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
        static_cast<uint64_t>(past) + static_cast<uint64_t>(nq) >
            static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
        q.ndim() != 4 || q.dtype() != mx::float16 || q.shape(0) != 1 || q.shape(1) != 16 ||
        q.shape(2) != static_cast<int>(nq) || q.shape(3) != 256 || nk.ndim() != 4 ||
        nk.dtype() != mx::float16 || nk.shape(0) != 1 || nk.shape(1) != 2 ||
        nk.shape(2) != static_cast<int>(nq) || nk.shape(3) != 256 || nv.ndim() != 4 ||
        nv.dtype() != mx::float16 || nv.shape(0) != 1 || nv.shape(1) != 2 ||
        nv.shape(2) != static_cast<int>(nq) || nv.shape(3) != 256 || kc.ndim() != 4 ||
        vc.ndim() != 4 || kc.dtype() != mx::float16 || vc.dtype() != mx::float16 ||
        kc.shape() != vc.shape() || kc.shape(1) != static_cast<int>(block_size) ||
        kc.shape(2) != 2 || kc.shape(3) != 256 || tb.dtype() != mx::int32 ||
        tb.size() < required_pages || ids.dtype() != mx::int32 || cnt.dtype() != mx::int32 ||
        ids.size() < static_cast<size_t>(nq) * capacity ||
        cnt.size() < static_cast<size_t>(nq)) {
      throw std::invalid_argument("OrtMlxQwen4SparseAttnGqa8 invalid input tensor contract");
    }
    mx::array out(
        mx::Shape{static_cast<int>(nq), 16 * 256},
        mx::float16,
        std::make_shared<Qwen4SparseAttnGqa8Prim>(execution, past, nq, block_size, capacity, scale),
        {std::move(q), std::move(kc), std::move(vc), std::move(tb),
         std::move(nk), std::move(nv), std::move(ids), std::move(cnt)});
    store_mlx_array(result, std::move(out));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result; (void)q_in; (void)k_cache_in; (void)v_cache_in; (void)block_table_in;
  (void)new_k_in; (void)new_v_in; (void)ids_in; (void)counts_in;
  (void)past; (void)nq; (void)block_size; (void)capacity; (void)scale; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_qwen4_qsa_indexer(
    mlx_array* out_ids,
    mlx_array* out_counts,
    mlx_array* out_stored_keys,
    mlx_array* out_new_pending,
    mlx_array* out_updates,
    mlx_array query_in,
    mlx_array key_in,
    mlx_array q_norm_in,
    mlx_array k_norm_in,
    mlx_array cos_in,
    mlx_array sin_in,
    mlx_array state_in,
    mlx_array pending_in,
    uint32_t rows,
    uint32_t old_len,
    uint32_t positions,
    uint32_t budget_blocks,
    uint32_t width,
    uint32_t capture,
    uint32_t capture_count,
    float epsilon,
    float scale,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    auto query = mx::contiguous(*static_cast<const mx::array*>(query_in.ctx), false, execution);
    auto key = mx::contiguous(*static_cast<const mx::array*>(key_in.ctx), false, execution);
    auto q_norm = mx::contiguous(*static_cast<const mx::array*>(q_norm_in.ctx), false, execution);
    auto k_norm = mx::contiguous(*static_cast<const mx::array*>(k_norm_in.ctx), false, execution);
    auto cos_b = mx::contiguous(*static_cast<const mx::array*>(cos_in.ctx), false, execution);
    auto sin_b = mx::contiguous(*static_cast<const mx::array*>(sin_in.ctx), false, execution);
    auto state = mx::contiguous(*static_cast<const mx::array*>(state_in.ctx), false, execution);
    auto pending = mx::contiguous(*static_cast<const mx::array*>(pending_in.ctx), false, execution);

    const uint64_t total64 = static_cast<uint64_t>(old_len) + static_cast<uint64_t>(rows);
    if (total64 >= static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("OrtMlxQwen4QsaIndexer total length overflows int32");
    }
    const uint32_t total = static_cast<uint32_t>(total64);
    const uint32_t old_blocks = old_len >> 2u;
    const uint32_t old_tail = old_len & 3u;
    const uint32_t blocks = total >> 2u;
    const uint32_t closed = blocks - old_blocks;
    const uint32_t new_tail = total & 3u;
    const bool cos_rank_ok =
        cos_b.ndim() == 2 || (cos_b.ndim() == 3 && cos_b.shape(0) == 1);
    const bool sin_rank_ok =
        sin_b.ndim() == 2 || (sin_b.ndim() == 3 && sin_b.shape(0) == 1);
    if (budget_blocks == 0u || budget_blocks > 1024u || positions == 0u ||
        width < budget_blocks * 4u + 3u ||
        width > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
        capture > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
        capture_count > capture || capture_count > rows ||
        query.ndim() != 2 || query.dtype() != mx::float16 ||
        query.shape(0) != static_cast<int>(rows) || query.shape(1) != 512 || key.ndim() != 2 ||
        key.dtype() != mx::float16 || key.shape(0) != static_cast<int>(rows) ||
        key.shape(1) != 128 || q_norm.ndim() != 1 || q_norm.dtype() != mx::float16 ||
        q_norm.shape(0) != 128 || k_norm.ndim() != 1 || k_norm.dtype() != mx::float16 ||
        k_norm.shape(0) != 128 || !cos_rank_ok || !sin_rank_ok ||
        cos_b.dtype() != mx::float16 || sin_b.dtype() != mx::float16 ||
        cos_b.shape(-1) != 64 || sin_b.shape(-1) != 64 ||
        cos_b.shape(-2) != static_cast<int>(positions) ||
        sin_b.shape(-2) != static_cast<int>(positions) || state.ndim() != 3 ||
        state.dtype() != mx::float16 || state.shape(0) != 1 ||
        state.shape(1) < static_cast<int>(blocks) || state.shape(2) != 128 ||
        pending.ndim() != 3 || pending.dtype() != mx::float16 || pending.shape(0) != 1 ||
        pending.shape(1) < 3 || pending.shape(2) != 128) {
      throw std::invalid_argument("OrtMlxQwen4QsaIndexer invalid input tensor contract");
    }
    const uint32_t pending_cap = static_cast<uint32_t>(pending.shape(1));

    Qwen4QsaIndexerParams params{
        rows,
        0u,
        rows,
        old_len,
        old_blocks,
        old_tail,
        blocks,
        closed,
        new_tail,
        pending_cap,
        positions,
        budget_blocks,
        width,
        capture,
        capture_count,
        epsilon,
        scale,
    };

    auto outs = mx::array::make_arrays(
        {
            mx::Shape{static_cast<int>(rows), static_cast<int>(width)},
            mx::Shape{static_cast<int>(rows)},
            mx::Shape{static_cast<int>(closed), 128},
            mx::Shape{1, static_cast<int>(pending_cap), 128},
            mx::Shape{1, static_cast<int>(capture), 128},
        },
        {mx::int32, mx::int32, mx::float16, mx::float16, mx::float16},
        std::make_shared<Qwen4QsaIndexerPrim>(execution, params),
        {
            std::move(query),
            std::move(key),
            std::move(q_norm),
            std::move(k_norm),
            std::move(cos_b),
            std::move(sin_b),
            std::move(state),
            std::move(pending),
        });
    store_mlx_array(out_ids, std::move(outs[0]));
    store_mlx_array(out_counts, std::move(outs[1]));
    store_mlx_array(out_stored_keys, std::move(outs[2]));
    store_mlx_array(out_new_pending, std::move(outs[3]));
    store_mlx_array(out_updates, std::move(outs[4]));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_ids; (void)out_counts; (void)out_stored_keys; (void)out_new_pending; (void)out_updates;
  (void)query_in; (void)key_in; (void)q_norm_in; (void)k_norm_in; (void)cos_in; (void)sin_in;
  (void)state_in; (void)pending_in; (void)rows; (void)old_len; (void)positions;
  (void)budget_blocks; (void)width; (void)capture; (void)capture_count;
  (void)epsilon; (void)scale; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}
