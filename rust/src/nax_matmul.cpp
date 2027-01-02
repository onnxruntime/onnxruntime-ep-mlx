// Metal 4.0 NAX (Neural Accelerator) quantized MatMul primitives for:
//   1. Standard `com.microsoft::MatMulNBits` (FP16 symmetric group-32 INT4 split-K decode), and
//   2. Custom op `com.ort.mlx::PackedInt4MatMul` (lane-packed INT4/INT3 decode + prefill).
//
// Compiles cleanly on both Metal 4.0 SDKs (ORT_MLX_HAS_METAL4_NAX defined by build.rs)
// and older macOS SDKs (where onnxrt_mlx_supports_nax_matmul returns 0 and callers fall
// back to standard MLX quantized_matmul).

#include "nax_support.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/backend/metal/metal.h>
#include <mlx/c/array.h>
#include <mlx/c/stream.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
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

struct NaxWeightErrParams {
  uint32_t total_rows;
  uint32_t Groups;
  uint32_t k_split;
  uint32_t _pad;
};

struct NaxRowNormParams {
  uint32_t M;
  uint32_t K;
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

struct LazyKernel {
  const char* name = nullptr;
  mutable std::once_flag once;
  mutable MTL::ComputePipelineState* pso = nullptr;

  explicit LazyKernel(const char* kernel_name) : name(kernel_name) {}

  MTL::ComputePipelineState* get(mx::metal::Device& device, MTL::Library* lib) const {
    std::call_once(once, [&] {
      auto* k = device.get_kernel(name, lib);
      if (!k) {
        throw std::runtime_error(std::string("Failed to resolve NAX kernel: ") + name);
      }
      pso = k;
    });
    return pso;
  }
};

struct NaxMatMulPipelines {
  MTL::Library* lib = nullptr;
  MTL::ComputePipelineState* copy_bytes = nullptr;
  MTL::ComputePipelineState* copy_strided4_f16 = nullptr;
  // Cooperative threadgroup-staged standard-INT4 NAX decode (KS=8, double-buffered):
  //   ks8p:      K_BLK=8  (9.0 KB smem, 16B coalesced loads; optimal for N < 32768)
  //   ks8_k16v2: K_BLK=16 (18 KB smem, 32B dual-uint4 loads; optimal for wide N >= 32768)
  // Loaded lazily per variant so unused prescale/postscale or M-tile PSOs are never compiled.
  LazyKernel std_int4_ks8p_m8{"ort_mlx_nax_std_int4_coop_ks8_k8p_m8"};
  LazyKernel std_int4_ks8p_m16{"ort_mlx_nax_std_int4_coop_ks8_k8p_m16"};
  LazyKernel std_int4_ks8p_unaligned_m8{"ort_mlx_nax_std_int4_coop_ks8_k8p_unaligned_m8"};
  LazyKernel std_int4_ks8p_unaligned_m16{"ort_mlx_nax_std_int4_coop_ks8_k8p_unaligned_m16"};
  LazyKernel std_int4_ks8_k16_v2_m8{"ort_mlx_nax_std_int4_coop_ks8_k16_v2_m8"};
  LazyKernel std_int4_ks8_k16_v2_m16{"ort_mlx_nax_std_int4_coop_ks8_k16_v2_m16"};
  LazyKernel std_int4_ks8p_m8_prescale{"ort_mlx_nax_std_int4_coop_ks8_k8p_m8_prescale"};
  LazyKernel std_int4_ks8p_m16_prescale{"ort_mlx_nax_std_int4_coop_ks8_k8p_m16_prescale"};
  LazyKernel std_int4_ks8p_unaligned_m8_prescale{
      "ort_mlx_nax_std_int4_coop_ks8_k8p_unaligned_m8_prescale"};
  LazyKernel std_int4_ks8p_unaligned_m16_prescale{
      "ort_mlx_nax_std_int4_coop_ks8_k8p_unaligned_m16_prescale"};
  LazyKernel std_int4_ks8_k16_v2_m8_prescale{"ort_mlx_nax_std_int4_coop_ks8_k16_v2_m8_prescale"};
  LazyKernel std_int4_ks8_k16_v2_m16_prescale{"ort_mlx_nax_std_int4_coop_ks8_k16_v2_m16_prescale"};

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

  explicit NaxMatMulPipelines(mx::metal::Device& device, MTL::Library* library) : lib(library) {
    auto req = [&](const char* name) {
      auto* k = device.get_kernel(name, lib);
      if (!k) {
        throw std::runtime_error(std::string("Failed to resolve NAX MatMul kernel: ") + name);
      }
      return k;
    };
    copy_bytes = req("ort_mlx_nax_copy_bytes");
    copy_strided4_f16 = req("ort_mlx_copy_strided4_f16");
    packed_int4_ks1_m8 = req("ort_mlx_nax_packed_int4_ks1_m8");
    packed_int4_ks1_m16 = req("ort_mlx_nax_packed_int4_ks1_m16");
    packed_int4_ks2_m8 = req("ort_mlx_nax_packed_int4_ks2_m8");
    packed_int4_ks2_m16 = req("ort_mlx_nax_packed_int4_ks2_m16");
    packed_int4_ks4_m8 = req("ort_mlx_nax_packed_int4_ks4_m8");
    packed_int3_ks1_m8 = req("ort_mlx_nax_packed_int3_ks1_m8");
    packed_int3_ks1_m16 = req("ort_mlx_nax_packed_int3_ks1_m16");
    packed_int3_ks2_m8 = req("ort_mlx_nax_packed_int3_ks2_m8");
    packed_int3_ks2_m16 = req("ort_mlx_nax_packed_int3_ks2_m16");
    packed_int3_ks4_m8 = req("ort_mlx_nax_packed_int3_ks4_m8");
    packed_int3_ks4_m16 = req("ort_mlx_nax_packed_int3_ks4_m16");
    packed_int3_ks8_m8 = req("ort_mlx_nax_packed_int3_ks8_m8");
    prefill_int4_sm32 = req("ort_mlx_nax_packed_prefill_int4_sm32");
    prefill_int4_sm64 = req("ort_mlx_nax_packed_prefill_int4_sm64");
    prefill_int3_sm32 = req("ort_mlx_nax_packed_prefill_int3_sm32");
    prefill_int3_sm64 = req("ort_mlx_nax_packed_prefill_int3_sm64");
  }
};

struct NaxQMoEPipelines {
  MTL::Library* lib = nullptr;
  MTL::ComputePipelineState* qmoe_route = nullptr;
  MTL::ComputePipelineState* qmoe_build_tiles = nullptr;
  MTL::ComputePipelineState* qmoe_route_and_build_tiles = nullptr;
  MTL::ComputePipelineState* qmoe_smallm_fc1 = nullptr;
  MTL::ComputePipelineState* qmoe_smallm_fc2 = nullptr;
  LazyKernel qmoe_fc1_bm8{"ort_qwen4_qmoe_nax_fc1_swiglu_bm8"};
  LazyKernel qmoe_fc1_bm16{"ort_qwen4_qmoe_nax_fc1_swiglu_bm16"};
  LazyKernel qmoe_fc1_bm32{"ort_qwen4_qmoe_nax_fc1_swiglu_bm32"};
  LazyKernel qmoe_fc1_bm8_prescale{"ort_qwen4_qmoe_nax_fc1_swiglu_bm8_prescale"};
  LazyKernel qmoe_fc1_bm16_prescale{"ort_qwen4_qmoe_nax_fc1_swiglu_bm16_prescale"};
  LazyKernel qmoe_fc1_bm32_prescale{"ort_qwen4_qmoe_nax_fc1_swiglu_bm32_prescale"};
  LazyKernel qmoe_fc2_bm8{"ort_qwen4_qmoe_nax_fc2_weighted_bm8"};
  LazyKernel qmoe_fc2_bm16{"ort_qwen4_qmoe_nax_fc2_weighted_bm16"};
  LazyKernel qmoe_fc2_bm32{"ort_qwen4_qmoe_nax_fc2_weighted_bm32"};
  LazyKernel qmoe_fc2_bm8_prescale{"ort_qwen4_qmoe_nax_fc2_weighted_bm8_prescale"};
  LazyKernel qmoe_fc2_bm16_prescale{"ort_qwen4_qmoe_nax_fc2_weighted_bm16_prescale"};
  LazyKernel qmoe_fc2_bm32_prescale{"ort_qwen4_qmoe_nax_fc2_weighted_bm32_prescale"};
  MTL::ComputePipelineState* qmoe_reduce8 = nullptr;

  explicit NaxQMoEPipelines(mx::metal::Device& device, MTL::Library* library) : lib(library) {
    auto req = [&](const char* name) {
      auto* k = device.get_kernel(name, lib);
      if (!k) {
        throw std::runtime_error(std::string("Failed to resolve NAX QMoE kernel: ") + name);
      }
      return k;
    };
    qmoe_route = req("ort_qwen4_qmoe_route");
    qmoe_build_tiles = req("ort_qwen4_qmoe_build_tiles");
    qmoe_route_and_build_tiles = req("ort_qwen4_qmoe_route_and_build_tiles");
    qmoe_smallm_fc1 = req("ort_qwen4_qmoe_smallm_fc1_swiglu");
    qmoe_smallm_fc2 = req("ort_qwen4_qmoe_smallm_fc2_weighted");
    qmoe_reduce8 = req("ort_qwen4_qmoe_reduce8");
  }
};

struct NaxQwen4SparsePipelines {
  // GQA-8 SparsePagedAttention, fused QSA PackedSparseAttentionIndexer, and
  // zero-sync FP32 sparse SDPA non-finite sanitize/fixup helpers.
  MTL::ComputePipelineState* qwen4_sparse_attn_gqa8_partials = nullptr;
  MTL::ComputePipelineState* qwen4_sparse_attn_gqa8_partials_fast = nullptr;
  MTL::ComputePipelineState* qwen4_sparse_attn_gqa8_reduce = nullptr;
  MTL::ComputePipelineState* qwen4_qsa_prep_keys = nullptr;
  MTL::ComputePipelineState* qwen4_qsa_prep_queries = nullptr;
  MTL::ComputePipelineState* qwen4_qsa_score = nullptr;
  MTL::ComputePipelineState* qwen4_qsa_topk_expand = nullptr;
  MTL::ComputePipelineState* qwen4_qsa_topk_expand_asc = nullptr;
  MTL::ComputePipelineState* sparse_sdpa_sanitize_init = nullptr;
  MTL::ComputePipelineState* sparse_sdpa_sanitize_f32 = nullptr;
  MTL::ComputePipelineState* sparse_sdpa_sanitize_f16 = nullptr;
  MTL::ComputePipelineState* sparse_sdpa_nonfin_fixup_f32 = nullptr;
  MTL::ComputePipelineState* sparse_sdpa_nonfin_fixup_f16 = nullptr;
};

struct NaxQwen4FusionPipelines {
  MTL::Library* lib = nullptr;
  // Wave 2E + 2F + 2G-1: Qwen4 hyper-connection, SwiGLU, DFlash2 DynConv, and GatedRMSNorm.
  MTL::ComputePipelineState* qwen4_hc_norm = nullptr;
  MTL::ComputePipelineState* qwen4_hc_down_act = nullptr;
  MTL::ComputePipelineState* qwen4_hc_pre_mix_mean = nullptr;
  MTL::ComputePipelineState* qwen4_hc_inject = nullptr;
  MTL::ComputePipelineState* qwen4_hc_inject_and_norm = nullptr;
  MTL::ComputePipelineState* qwen4_split_swiglu = nullptr;
  MTL::ComputePipelineState* dflash2_dynconv_fp16 = nullptr;
  MTL::ComputePipelineState* dflash2_dynconv_fp32 = nullptr;
  MTL::ComputePipelineState* qwen4_gated_rms_norm = nullptr;
  MTL::ComputePipelineState* qwen4_gated_add_hc_inject = nullptr;
  MTL::ComputePipelineState* qwen4_gated_add_hc_inject_and_norm = nullptr;
  MTL::ComputePipelineState* qwen4_sigmoid_mul = nullptr;

  // Wave 2G-3c: fused NAX MHC pre-stage and fused Qwen4 MoE block (lazy prescale/postscale PSOs).
  LazyKernel qwen4_mhc_down_act_m8{"ort_qwen4_mhc_down_act_nax_m8"};
  LazyKernel qwen4_mhc_down_act_m16{"ort_qwen4_mhc_down_act_nax_m16"};
  LazyKernel qwen4_mhc_down_act_m8_prescale{"ort_qwen4_mhc_down_act_nax_m8_prescale"};
  LazyKernel qwen4_mhc_down_act_m16_prescale{"ort_qwen4_mhc_down_act_nax_m16_prescale"};
  LazyKernel qwen4_mhc_up_premix_m8{"ort_qwen4_mhc_up_premix_nax_m8"};
  LazyKernel qwen4_mhc_up_premix_m16{"ort_qwen4_mhc_up_premix_nax_m16"};
  LazyKernel qwen4_mhc_up_premix_m8_prescale{"ort_qwen4_mhc_up_premix_nax_m8_prescale"};
  LazyKernel qwen4_mhc_up_premix_m16_prescale{"ort_qwen4_mhc_up_premix_nax_m16_prescale"};
  LazyKernel qwen4_mhc_up_premix_m8_down_prescale{"ort_qwen4_mhc_up_premix_nax_m8_down_prescale"};
  LazyKernel qwen4_mhc_up_premix_m16_down_prescale{
      "ort_qwen4_mhc_up_premix_nax_m16_down_prescale"};
  LazyKernel qwen4_mhc_up_premix_m8_both_prescale{"ort_qwen4_mhc_up_premix_nax_m8_both_prescale"};
  LazyKernel qwen4_mhc_up_premix_m16_both_prescale{
      "ort_qwen4_mhc_up_premix_nax_m16_both_prescale"};
  LazyKernel qwen4_moe_pre_m8{"ort_qwen4_moe_pre_nax_m8"};
  LazyKernel qwen4_moe_pre_m16{"ort_qwen4_moe_pre_nax_m16"};
  LazyKernel qwen4_moe_pre_m8_prescale{"ort_qwen4_moe_pre_nax_m8_prescale"};
  LazyKernel qwen4_moe_pre_m16_prescale{"ort_qwen4_moe_pre_nax_m16_prescale"};
  MTL::ComputePipelineState* qwen4_qmoe_reduce8_gated_inject = nullptr;
  MTL::ComputePipelineState* qwen4_qmoe_reduce8_gated_inject_and_norm = nullptr;

  explicit NaxQwen4FusionPipelines(mx::metal::Device& device, MTL::Library* library)
      : lib(library) {
    auto req = [&](const char* name) {
      auto* k = device.get_kernel(name, lib);
      if (!k) {
        throw std::runtime_error(
            std::string("Failed to resolve NAX Qwen4 fusion kernel: ") + name);
      }
      return k;
    };
    qwen4_hc_norm = req("ort_qwen4_hc_norm");
    qwen4_hc_down_act = req("ort_qwen4_hc_down_act");
    qwen4_hc_pre_mix_mean = req("ort_qwen4_hc_pre_mix_mean");
    qwen4_hc_inject = req("ort_qwen4_hc_inject");
    qwen4_hc_inject_and_norm = req("ort_qwen4_hc_inject_and_norm");
    qwen4_split_swiglu = req("ort_qwen4_split_swiglu");
    dflash2_dynconv_fp16 = req("ort_dflash2_dynconv_fp16");
    dflash2_dynconv_fp32 = req("ort_dflash2_dynconv_fp32");
    qwen4_gated_rms_norm = req("ort_qwen4_gated_rms_norm");
    qwen4_gated_add_hc_inject = req("ort_qwen4_gated_add_hc_inject");
    qwen4_gated_add_hc_inject_and_norm = req("ort_qwen4_gated_add_hc_inject_and_norm");
    qwen4_sigmoid_mul = req("ort_qwen4_sigmoid_mul");
    qwen4_qmoe_reduce8_gated_inject = req("ort_qwen4_qmoe_reduce8_gated_inject");
    qwen4_qmoe_reduce8_gated_inject_and_norm =
        req("ort_qwen4_qmoe_reduce8_gated_inject_and_norm");
  }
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
  static const NaxMatMulPipelines pipelines(device, load_nax_matmul_library(device));
  return pipelines;
}

// Standalone byte-copy PSO for alignment materialization so ops that don't use
// packed-matmul kernels can preflight copy_bytes without compiling them.
MTL::ComputePipelineState* load_nax_copy_bytes_pso(mx::metal::Device& device) {
  static MTL::ComputePipelineState* pso = [&device] {
    auto* lib = load_nax_matmul_library(device);
    auto* k = device.get_kernel("ort_mlx_nax_copy_bytes", lib);
    if (!k) {
      throw std::runtime_error("Failed to resolve NAX kernel: ort_mlx_nax_copy_bytes");
    }
    return k;
  }();
  return pso;
}

MTL::ComputePipelineState* load_nax_weight_err_pso(mx::metal::Device& device) {
  static MTL::ComputePipelineState* pso = [&device] {
    auto* lib = load_nax_matmul_library(device);
    auto* k = device.get_kernel("ort_mlx_nax_compute_weight_err", lib);
    if (!k) {
      throw std::runtime_error("Failed to resolve NAX kernel: ort_mlx_nax_compute_weight_err");
    }
    return k;
  }();
  return pso;
}

MTL::ComputePipelineState* load_nax_row_norm2_pso(mx::metal::Device& device) {
  static MTL::ComputePipelineState* pso = [&device] {
    auto* lib = load_nax_matmul_library(device);
    auto* k = device.get_kernel("ort_mlx_nax_row_norm2", lib);
    if (!k) {
      throw std::runtime_error("Failed to resolve NAX kernel: ort_mlx_nax_row_norm2");
    }
    return k;
  }();
  return pso;
}

inline void dispatch_row_norm2(
    mx::metal::CommandEncoder& encoder,
    MTL::ComputePipelineState* pso,
    const mx::array& a,
    int64_t a_offset,
    mx::array& out_norm,
    int64_t out_offset,
    uint32_t m,
    uint32_t k) {
  const NaxRowNormParams p{m, k};
  encoder.set_compute_pipeline_state(pso);
  encoder.set_input_array(a, 0, a_offset);
  encoder.set_output_array(out_norm, 1, out_offset);
  encoder.set_bytes(p, 2);
  encoder.dispatch_threadgroups({static_cast<size_t>(m), 1u, 1u}, {256u, 1u, 1u});
}

// Process-wide 4-byte shared Metal counter for cold-branch NAX prescale fixups.
// Bound via `encoder.set_buffer` (bypassing MLX's output hazard tracker) so
// concurrent projections never serialize on telemetry; atomic increments execute
// only inside cold `noinline` exact-recomputation helpers.
MTL::Buffer* get_prescale_fixup_counter_buf(mx::metal::Device& device) {
  static auto buf = [&device]() {
    auto b = NS::TransferPtr(
        device.mtl_device()->newBuffer(sizeof(uint32_t), MTL::ResourceStorageModeShared));
    if (!b) {
      throw std::runtime_error("Failed to allocate NAX prescale fixup counter buffer");
    }
    *reinterpret_cast<uint32_t*>(b->contents()) = 0u;
    return b;
  }();
  return buf.get();
}

// QMoE pipelines are loaded lazily on first QMoE evaluation so models without
// QMoE never pay the pipeline-compilation cost during supports_nax_matmul().
const NaxQMoEPipelines& load_nax_qmoe_pipelines(mx::metal::Device& device) {
  static const NaxQMoEPipelines pipelines(device, load_nax_matmul_library(device));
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
    p.qwen4_sparse_attn_gqa8_partials_fast =
        req("ort_qwen4_sparse_attn_gqa8_partials_fast");
    p.qwen4_sparse_attn_gqa8_reduce = req("ort_qwen4_sparse_attn_gqa8_reduce");
    p.qwen4_qsa_prep_keys = req("ort_qwen4_qsa_prep_keys");
    p.qwen4_qsa_prep_queries = req("ort_qwen4_qsa_prep_queries");
    p.qwen4_qsa_score = req("ort_qwen4_qsa_score");
    p.qwen4_qsa_topk_expand = req("ort_qwen4_qsa_topk_expand");
    p.qwen4_qsa_topk_expand_asc = req("ort_qwen4_qsa_topk_expand_asc");
    p.sparse_sdpa_sanitize_init = req("ort_sparse_sdpa_sanitize_init");
    p.sparse_sdpa_sanitize_f32 = req("ort_sparse_sdpa_sanitize_f32");
    p.sparse_sdpa_sanitize_f16 = req("ort_sparse_sdpa_sanitize_f16");
    p.sparse_sdpa_nonfin_fixup_f32 = req("ort_sparse_sdpa_nonfin_fixup_f32");
    p.sparse_sdpa_nonfin_fixup_f16 = req("ort_sparse_sdpa_nonfin_fixup_f16");
    return p;
  }();
  return pipelines;
}

// Qwen4 graph-fusion pipelines are loaded lazily on first fused kernel evaluation.
const NaxQwen4FusionPipelines& load_nax_qwen4_fusion_pipelines(mx::metal::Device& device) {
  static const NaxQwen4FusionPipelines pipelines(device, load_nax_matmul_library(device));
  return pipelines;
}

constexpr uint32_t kMhcPrePrescaleDown = 1u << 0;
constexpr uint32_t kMhcPrePrescaleUp = 1u << 1;
constexpr uint32_t kMhcPrePrescaleAll = kMhcPrePrescaleDown | kMhcPrePrescaleUp;

constexpr uint32_t kMoeBlockPrescalePre = 1u << 0;
constexpr uint32_t kMoeBlockPrescaleShDn = 1u << 1;
constexpr uint32_t kMoeBlockPrescaleFc1 = 1u << 2;
constexpr uint32_t kMoeBlockPrescaleFc2 = 1u << 3;
constexpr uint32_t kMoeBlockPrescaleAll =
    kMoeBlockPrescalePre | kMoeBlockPrescaleShDn | kMoeBlockPrescaleFc1 | kMoeBlockPrescaleFc2;

inline bool qmoe_use_smallm() {
  const char* smallm_env = std::getenv("ORT_MLX_QMOE_SMALLM");
  return smallm_env && smallm_env[0] == '1' && smallm_env[1] == '\0';
}

inline MTL::ComputePipelineState* resolve_std_int4_pso(
    mx::metal::Device& device,
    const NaxMatMulPipelines& pipelines,
    int m,
    int n,
    int k,
    bool prescale) {
  const bool m_gt_8 = (m > 8);
  const bool aligned_n = (n % 32) == 0;
  const uint32_t groups = static_cast<uint32_t>(k / 32);
  const bool use_vec2 = (aligned_n && n >= 32768 && groups >= 16);
  const LazyKernel& pipe_k = !aligned_n
      ? (prescale
             ? (m_gt_8 ? pipelines.std_int4_ks8p_unaligned_m16_prescale
                       : pipelines.std_int4_ks8p_unaligned_m8_prescale)
             : (m_gt_8 ? pipelines.std_int4_ks8p_unaligned_m16
                       : pipelines.std_int4_ks8p_unaligned_m8))
      : (use_vec2
             ? (prescale
                    ? (m_gt_8 ? pipelines.std_int4_ks8_k16_v2_m16_prescale
                              : pipelines.std_int4_ks8_k16_v2_m8_prescale)
                    : (m_gt_8 ? pipelines.std_int4_ks8_k16_v2_m16
                              : pipelines.std_int4_ks8_k16_v2_m8))
             : (prescale
                    ? (m_gt_8 ? pipelines.std_int4_ks8p_m16_prescale
                              : pipelines.std_int4_ks8p_m8_prescale)
                    : (m_gt_8 ? pipelines.std_int4_ks8p_m16 : pipelines.std_int4_ks8p_m8)));
  return pipe_k.get(device, pipelines.lib);
}

struct QmoeStagePsos {
  MTL::ComputePipelineState* copy_bytes = nullptr;
  MTL::ComputePipelineState* fc1 = nullptr;
  MTL::ComputePipelineState* fc2 = nullptr;
};

inline QmoeStagePsos resolve_qmoe_psos(
    mx::metal::Device& device,
    const NaxQMoEPipelines& qmoe_pipelines,
    uint32_t tu,
    bool use_smallm,
    bool fc1_prescale,
    bool fc2_prescale) {
  auto* copy_bytes = load_nax_copy_bytes_pso(device);
  if (tu <= 8u && use_smallm) {
    return {copy_bytes, qmoe_pipelines.qmoe_smallm_fc1, qmoe_pipelines.qmoe_smallm_fc2};
  }
  const uint32_t bm = (tu <= 8u) ? 8u : ((tu <= 16u) ? 16u : 32u);
  const LazyKernel& fc1_k = fc1_prescale
      ? ((bm == 8u) ? qmoe_pipelines.qmoe_fc1_bm8_prescale
                    : ((bm == 16u) ? qmoe_pipelines.qmoe_fc1_bm16_prescale
                                   : qmoe_pipelines.qmoe_fc1_bm32_prescale))
      : ((bm == 8u) ? qmoe_pipelines.qmoe_fc1_bm8
                    : ((bm == 16u) ? qmoe_pipelines.qmoe_fc1_bm16 : qmoe_pipelines.qmoe_fc1_bm32));
  const LazyKernel& fc2_k = fc2_prescale
      ? ((bm == 8u) ? qmoe_pipelines.qmoe_fc2_bm8_prescale
                    : ((bm == 16u) ? qmoe_pipelines.qmoe_fc2_bm16_prescale
                                   : qmoe_pipelines.qmoe_fc2_bm32_prescale))
      : ((bm == 8u) ? qmoe_pipelines.qmoe_fc2_bm8
                    : ((bm == 16u) ? qmoe_pipelines.qmoe_fc2_bm16 : qmoe_pipelines.qmoe_fc2_bm32));
  return {
      copy_bytes,
      fc1_k.get(device, qmoe_pipelines.lib),
      fc2_k.get(device, qmoe_pipelines.lib)};
}

struct MhcPreStagePsos {
  MTL::ComputePipelineState* copy_bytes = nullptr;
  MTL::ComputePipelineState* down = nullptr;
  MTL::ComputePipelineState* up = nullptr;
};

inline MhcPreStagePsos resolve_mhc_pre_psos(
    mx::metal::Device& device,
    const NaxQwen4FusionPipelines& fusion_pipelines,
    size_t t,
    uint32_t prescale_mask) {
  auto* copy_bytes = load_nax_copy_bytes_pso(device);
  const bool m_gt_8 = t > 8u;
  const bool down_prescale = (prescale_mask & kMhcPrePrescaleDown) != 0u;
  const bool up_prescale = (prescale_mask & kMhcPrePrescaleUp) != 0u;
  const LazyKernel& down_k = down_prescale
      ? (m_gt_8 ? fusion_pipelines.qwen4_mhc_down_act_m16_prescale
                : fusion_pipelines.qwen4_mhc_down_act_m8_prescale)
      : (m_gt_8 ? fusion_pipelines.qwen4_mhc_down_act_m16
                : fusion_pipelines.qwen4_mhc_down_act_m8);
  const LazyKernel& up_k = down_prescale
      ? (up_prescale ? (m_gt_8 ? fusion_pipelines.qwen4_mhc_up_premix_m16_both_prescale
                               : fusion_pipelines.qwen4_mhc_up_premix_m8_both_prescale)
                     : (m_gt_8 ? fusion_pipelines.qwen4_mhc_up_premix_m16_down_prescale
                               : fusion_pipelines.qwen4_mhc_up_premix_m8_down_prescale))
      : (up_prescale ? (m_gt_8 ? fusion_pipelines.qwen4_mhc_up_premix_m16_prescale
                               : fusion_pipelines.qwen4_mhc_up_premix_m8_prescale)
                     : (m_gt_8 ? fusion_pipelines.qwen4_mhc_up_premix_m16
                               : fusion_pipelines.qwen4_mhc_up_premix_m8));
  return {
      copy_bytes,
      down_k.get(device, fusion_pipelines.lib),
      up_k.get(device, fusion_pipelines.lib)};
}

struct MoeBlockStagePsos {
  MTL::ComputePipelineState* pre = nullptr;
  MTL::ComputePipelineState* sh_dn = nullptr;
  MTL::ComputePipelineState* fc1 = nullptr;
  MTL::ComputePipelineState* fc2 = nullptr;
};

inline MoeBlockStagePsos resolve_moe_block_psos(
    mx::metal::Device& device,
    const NaxMatMulPipelines& pipelines,
    const NaxQMoEPipelines& qmoe_pipelines,
    const NaxQwen4FusionPipelines& fusion_pipelines,
    uint32_t tu,
    bool use_smallm,
    uint32_t prescale_mask) {
  const bool m_gt_8 = tu > 8u;
  const bool pre_prescale = (prescale_mask & kMoeBlockPrescalePre) != 0u;
  const bool sh_dn_prescale = (prescale_mask & kMoeBlockPrescaleShDn) != 0u;
  const bool fc1_prescale = (prescale_mask & kMoeBlockPrescaleFc1) != 0u;
  const bool fc2_prescale = (prescale_mask & kMoeBlockPrescaleFc2) != 0u;
  const LazyKernel& pre_k = pre_prescale
      ? (m_gt_8 ? fusion_pipelines.qwen4_moe_pre_m16_prescale
                : fusion_pipelines.qwen4_moe_pre_m8_prescale)
      : (m_gt_8 ? fusion_pipelines.qwen4_moe_pre_m16 : fusion_pipelines.qwen4_moe_pre_m8);
  const LazyKernel& sh_dn_k = sh_dn_prescale
      ? (m_gt_8 ? pipelines.std_int4_ks8p_m16_prescale : pipelines.std_int4_ks8p_m8_prescale)
      : (m_gt_8 ? pipelines.std_int4_ks8p_m16 : pipelines.std_int4_ks8p_m8);
  const auto qmoe =
      resolve_qmoe_psos(device, qmoe_pipelines, tu, use_smallm, fc1_prescale, fc2_prescale);
  return {
      pre_k.get(device, fusion_pipelines.lib),
      sh_dn_k.get(device, pipelines.lib),
      qmoe.fc1,
      qmoe.fc2};
}
mx::array materialize_aligned(
    mx::metal::CommandEncoder& encoder,
    MTL::ComputePipelineState* copy_bytes_pso,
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
    encoder.set_compute_pipeline_state(copy_bytes_pso);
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

mx::array materialize_aligned(
    mx::metal::CommandEncoder& encoder,
    const NaxMatMulPipelines& pipelines,
    const mx::array& a,
    size_t alignment,
    bool& copied) {
  return materialize_aligned(encoder, pipelines.copy_bytes, a, alignment, copied);
}

constexpr uint32_t kWeightErrIncludeNormFlag = 1u << 31;

class NaxWeightErrPrim : public mx::Primitive {
 public:
  NaxWeightErrPrim(mx::Stream stream, uint32_t k_split, bool include_norm = false)
      : Primitive(stream),
        k_split_(std::max<uint32_t>(k_split, 1u)),
        include_norm_(include_norm) {}

  const char* name() const override { return "OrtMlxNaxWeightErr"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NaxWeightErrPrim*>(&other);
    return rhs && k_split_ == rhs->k_split_ && include_norm_ == rhs->include_norm_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    const auto& s_shape = inputs[1].shape();
    mx::Shape out;
    if (include_norm_) {
      out.push_back(2);
    }
    out.insert(out.end(), s_shape.begin(), s_shape.end() - 1);
    return {std::move(out)};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("OrtMlxNaxWeightErr is GPU-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    if (inputs.size() != 2) {
      throw std::runtime_error("OrtMlxNaxWeightErr expects 2 inputs");
    }
    const auto& w = inputs[0];
    const auto& s = inputs[1];
    if (w.ndim() != s.ndim() || w.ndim() < 2 || w.dtype() != mx::uint32 ||
        s.dtype() != mx::float16 || !w.flags().row_contiguous || !s.flags().row_contiguous ||
        s.shape(-1) <= 0 || w.shape(-1) != s.shape(-1) * 4) {
      throw std::runtime_error("OrtMlxNaxWeightErr invalid input tensor contract");
    }
    for (int i = 0; i < w.ndim() - 1; ++i) {
      if (w.shape(i) != s.shape(i)) {
        throw std::runtime_error("OrtMlxNaxWeightErr leading shape mismatch");
      }
    }

    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const size_t total_rows = include_norm_ ? (out.size() / 2) : out.size();
    if (total_rows == 0) {
      return;
    }
    if (total_rows > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::runtime_error("OrtMlxNaxWeightErr row count overflow");
    }

    auto& st = stream();
    auto& device = mx::metal::device(st.device);
    auto* copy_pso = load_nax_copy_bytes_pso(device);
    auto* err_pso = load_nax_weight_err_pso(device);
    auto& encoder = mx::metal::get_command_encoder(st);

    bool copied = false;
    mx::array w_al = materialize_aligned(encoder, copy_pso, w, 16, copied);
    if (copied) {
      encoder.barrier();
    }

    const NaxWeightErrParams params{
        static_cast<uint32_t>(total_rows),
        static_cast<uint32_t>(s.shape(-1)),
        k_split_,
        include_norm_ ? 1u : 0u};
    encoder.set_compute_pipeline_state(err_pso);
    encoder.set_input_array(w_al, 0);
    encoder.set_input_array(s, 1);
    encoder.set_output_array(out, 2);
    encoder.set_bytes(params, 3);
    encoder.dispatch_threadgroups({total_rows, 1, 1}, {64, 1, 1});
  }

 private:
  uint32_t k_split_;
  bool include_norm_;
};

mx::array make_weight_err_array(
    const mx::array& w,
    const mx::array& s,
    uint32_t k_split,
    mx::Stream execution) {
  if (w.ndim() != s.ndim() || w.ndim() < 2 || w.dtype() != mx::uint32 ||
      s.dtype() != mx::float16 || s.shape(-1) <= 0 || w.shape(-1) != s.shape(-1) * 4) {
    throw std::invalid_argument("OrtMlxNaxWeightErr invalid input tensor contract");
  }
  for (int i = 0; i < w.ndim() - 1; ++i) {
    if (w.shape(i) != s.shape(i)) {
      throw std::invalid_argument("OrtMlxNaxWeightErr leading shape mismatch");
    }
  }
  if (execution.device == mx::Device::gpu) {
    auto& device = mx::metal::device(execution.device);
    load_nax_weight_err_pso(device);
  }
  const bool include_norm = (k_split & kWeightErrIncludeNormFlag) != 0u;
  const uint32_t split = k_split & ~kWeightErrIncludeNormFlag;
  mx::Shape out_shape;
  if (include_norm) {
    out_shape.push_back(2);
  }
  out_shape.insert(out_shape.end(), s.shape().begin(), s.shape().end() - 1);
  return mx::array(
      std::move(out_shape),
      mx::float16,
      std::make_shared<NaxWeightErrPrim>(execution, split, include_norm),
      {w, s});
}

mx::array resolve_optional_weight_err(
    mlx_array cw_in,
    const mx::array& w,
    const mx::array& s,
    uint32_t k_split,
    bool prescale,
    mx::Stream execution,
    const char* op_name) {
  if (!prescale) {
    return s;
  }
  const bool allow_norm = (k_split & kWeightErrIncludeNormFlag) != 0u;
  if (cw_in.ctx != nullptr) {
    auto cw = mx::contiguous(*static_cast<const mx::array*>(cw_in.ctx), false, execution);
    if (cw.dtype() != mx::float16) {
      throw std::invalid_argument(std::string(op_name) + ": invalid c_w dtype");
    }
    const bool is_with_norm = allow_norm && cw.ndim() == s.ndim() && cw.shape(0) == 2;
    const int offset = is_with_norm ? 1 : 0;
    if (!is_with_norm && cw.ndim() != s.ndim() - 1) {
      throw std::invalid_argument(std::string(op_name) + ": invalid c_w rank");
    }
    for (int i = 0; i < s.ndim() - 1; ++i) {
      if (cw.shape(i + offset) != s.shape(i)) {
        throw std::invalid_argument(std::string(op_name) + ": c_w shape mismatch");
      }
    }
    return cw;
  }
  return make_weight_err_array(w, s, k_split, execution);
}

class NaxStdInt4MatMul : public mx::Primitive {
 public:
  NaxStdInt4MatMul(mx::Stream stream, int n, int k, bool prescale)
      : Primitive(stream), n_(n), k_(k), prescale_(prescale) {}

  const char* name() const override { return "OrtMlxNaxStdInt4MatMul"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NaxStdInt4MatMul*>(&other);
    return rhs && n_ == rhs->n_ && k_ == rhs->k_ && prescale_ == rhs->prescale_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {{inputs[0].shape(0), n_}};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("OrtMlxNaxStdInt4MatMul is GPU-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    const size_t expected_inputs = prescale_ ? 4u : 3u;
    if (inputs.size() < expected_inputs || inputs.size() > 4u) {
      throw std::runtime_error("OrtMlxNaxStdInt4MatMul unexpected input count");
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
    if (prescale_) {
      const auto& cw = inputs[3];
      if (cw.ndim() != 1 || cw.dtype() != mx::float16 || cw.shape(0) != n_ ||
          !cw.flags().row_contiguous) {
        throw std::runtime_error("OrtMlxNaxStdInt4MatMul invalid c_w tensor contract");
      }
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
    MTL::ComputePipelineState* pipe = resolve_std_int4_pso(device, pipelines, m, n_, k_, prescale_);
    auto* fixup_buf = get_prescale_fixup_counter_buf(device);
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
    constexpr size_t ks = 8u;

    const size_t grid_x = static_cast<size_t>((n_ + 31) / 32);
    const size_t grid_y = m_gt_8 ? static_cast<size_t>((m + 15) / 16) : 1;

    encoder.set_compute_pipeline_state(pipe);
    encoder.set_input_array(a_al, 0);
    encoder.set_input_array(w_al, 1);
    encoder.set_input_array(s, 2);
    encoder.set_output_array(out, 3);
    encoder.set_bytes(params, 4);
    encoder.set_input_array(prescale_ ? inputs[3] : s, 5);
    encoder.set_buffer(fixup_buf, 6);
    encoder.dispatch_threadgroups({grid_x, grid_y, 1}, {32 * ks, 1, 1});
  }

 private:
  int n_;
  int k_;
  bool prescale_;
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
  NaxQwen4QMoE(mx::Stream stream, bool fc1_prescale, bool fc2_prescale)
      : Primitive(stream), fc1_prescale_(fc1_prescale), fc2_prescale_(fc2_prescale) {}

  const char* name() const override { return "OrtMlxNaxQwen4QMoE"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NaxQwen4QMoE*>(&other);
    return rhs && fc1_prescale_ == rhs->fc1_prescale_ && fc2_prescale_ == rhs->fc2_prescale_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {{inputs[0].shape(0), 2048}};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("OrtMlxNaxQwen4QMoE is GPU-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    if (inputs.size() != 8) {
      throw std::runtime_error("OrtMlxNaxQwen4QMoE expects 8 inputs");
    }
    const auto& x = inputs[0];
    const auto& router = inputs[1];
    const auto& fc1_w = inputs[2];
    const auto& fc1_s = inputs[3];
    const auto& fc2_w = inputs[4];
    const auto& fc2_s = inputs[5];
    const auto& fc1_cw = inputs[6];
    const auto& fc2_cw = inputs[7];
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
    if (fc1_prescale_ &&
        (fc1_cw.ndim() != 2 || fc1_cw.dtype() != mx::float16 || fc1_cw.shape(0) != 256 ||
         fc1_cw.shape(1) != 1024 || !fc1_cw.flags().row_contiguous)) {
      throw std::runtime_error("OrtMlxNaxQwen4QMoE invalid fc1_cw tensor contract");
    }
    if (fc2_prescale_ &&
        (fc2_cw.ndim() != 2 || fc2_cw.dtype() != mx::float16 || fc2_cw.shape(0) != 256 ||
         fc2_cw.shape(1) != 2048 || !fc2_cw.flags().row_contiguous)) {
      throw std::runtime_error("OrtMlxNaxQwen4QMoE invalid fc2_cw tensor contract");
    }

    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (t == 0) {
      return;
    }

    const uint32_t tu = static_cast<uint32_t>(t);
    const uint32_t routes = tu * 8u;
    const uint32_t bm = (tu <= 8u) ? 8u : ((tu <= 16u) ? 16u : 32u);
    const uint32_t max_tiles =
        (tu <= bm) ? routes : (std::min<uint32_t>(256u, routes) + routes / bm);

    const NaxQwen4QMoEParams params{tu, max_tiles, bm, 0u};
    const bool use_smallm = qmoe_use_smallm();

    auto& st = stream();
    auto& device = mx::metal::device(st.device);
    const auto& qmoe_pipelines = load_nax_qmoe_pipelines(device);
    const auto qmoe_psos =
        resolve_qmoe_psos(device, qmoe_pipelines, tu, use_smallm, fc1_prescale_, fc2_prescale_);
    const bool need_fc1_norm = !use_smallm && fc1_prescale_;
    MTL::ComputePipelineState* norm_pso =
        need_fc1_norm ? load_nax_row_norm2_pso(device) : nullptr;
    auto* fixup_buf = get_prescale_fixup_counter_buf(device);
    auto& encoder = mx::metal::get_command_encoder(st);

    bool copied = false;
    mx::array x_al = materialize_aligned(encoder, qmoe_psos.copy_bytes, x, 8, copied);
    mx::array fc1_w_al = materialize_aligned(encoder, qmoe_psos.copy_bytes, fc1_w, 16, copied);
    mx::array fc2_w_al = materialize_aligned(encoder, qmoe_psos.copy_bytes, fc2_w, 16, copied);
    if (copied) {
      encoder.barrier();
    }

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
      const int64_t off_x_norm = off;
      if (need_fc1_norm) {
        off = align256(off + int64_t(t) * 4);
      }

      mx::array scratch({static_cast<int>(off)}, mx::uint8, nullptr, {});
      scratch.set_data(mx::allocator::malloc(static_cast<size_t>(off)));
      encoder.add_temporary(scratch);

      // 1. Fused exact top-8 routing + FP32 softmax + expert histogram + tile metadata + scatter
      //    (concurrent with x_norm when fc1_prescale_ is active — disjoint scratch subranges).
      {
        auto concurrent = encoder.start_concurrent();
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
        if (need_fc1_norm) {
          dispatch_row_norm2(encoder, norm_pso, x_al, 0, scratch, off_x_norm, tu, 2048u);
        }
      }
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
        encoder.set_compute_pipeline_state(qmoe_psos.fc1);
        encoder.set_input_array(x_al, 0);
        encoder.set_input_array(fc1_w_al, 1);
        encoder.set_input_array(fc1_s, 2);
        encoder.set_input_array(scratch, 3, off_tile_cnt);
        encoder.set_input_array(scratch, 4, off_tile_meta);
        encoder.set_input_array(scratch, 5, off_sorted_tok);
        encoder.set_output_array(scratch, 6, off_a2);
        encoder.set_input_array(fc1_prescale_ ? fc1_cw : fc1_s, 7);
        encoder.set_buffer(fixup_buf, 8);
        if (need_fc1_norm) {
          encoder.set_input_array(scratch, 9, off_x_norm);
        } else {
          encoder.set_input_array(x_al, 9);
        }
        encoder.dispatch_threadgroups({32, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
        encoder.barrier();

        // 3. Grouped NAX FC2 + weighted scatter (bm=8); a2 norm2 computed in-kernel.
        encoder.set_compute_pipeline_state(qmoe_psos.fc2);
        encoder.set_input_array(scratch, 0, off_a2);
        encoder.set_input_array(fc2_w_al, 1);
        encoder.set_input_array(fc2_s, 2);
        encoder.set_input_array(scratch, 3, off_tile_cnt);
        encoder.set_input_array(scratch, 4, off_tile_meta);
        encoder.set_input_array(scratch, 5, off_sorted_slot);
        encoder.set_input_array(scratch, 6, off_sorted_gate);
        encoder.set_output_array(scratch, 7, off_c2);
        encoder.set_input_array(fc2_prescale_ ? fc2_cw : fc2_s, 8);
        encoder.set_buffer(fixup_buf, 9);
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
    mx::array x_norm = fc1_prescale_ ? make_tmp({t}, mx::float32) : x_al;

    // 1. Exact top-8 routing + FP32 softmax (concurrent with x_norm when fc1_prescale_)
    encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_route);
    encoder.set_input_array(router, 0);
    encoder.set_output_array(route_expert, 1);
    encoder.set_output_array(route_gate, 2);
    encoder.dispatch_threadgroups({1, static_cast<size_t>(t), 1}, {32, 1, 1});
    if (fc1_prescale_) {
      dispatch_row_norm2(encoder, norm_pso, x_al, 0, x_norm, 0, tu, 2048u);
    }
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
    encoder.set_compute_pipeline_state(qmoe_psos.fc1);
    encoder.set_input_array(x_al, 0);
    encoder.set_input_array(fc1_w_al, 1);
    encoder.set_input_array(fc1_s, 2);
    encoder.set_input_array(tile_count, 3);
    encoder.set_input_array(tile_meta, 4);
    encoder.set_input_array(sorted_token, 5);
    encoder.set_output_array(a2, 6);
    encoder.set_input_array(fc1_prescale_ ? fc1_cw : fc1_s, 7);
    encoder.set_buffer(fixup_buf, 8);
    encoder.set_input_array(x_norm, 9);
    encoder.dispatch_threadgroups({32, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
    encoder.barrier();

    // 4. Grouped NAX FC2 + weighted scatter (a2 norm2 computed in-kernel).
    encoder.set_compute_pipeline_state(qmoe_psos.fc2);
    encoder.set_input_array(a2, 0);
    encoder.set_input_array(fc2_w_al, 1);
    encoder.set_input_array(fc2_s, 2);
    encoder.set_input_array(tile_count, 3);
    encoder.set_input_array(tile_meta, 4);
    encoder.set_input_array(sorted_slot, 5);
    encoder.set_input_array(sorted_gate, 6);
    encoder.set_output_array(c2, 7);
    encoder.set_input_array(fc2_prescale_ ? fc2_cw : fc2_s, 8);
    encoder.set_buffer(fixup_buf, 9);
    encoder.dispatch_threadgroups({64, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
    encoder.barrier();

    // 5. Reduce k=0..7 weighted expert outputs
    encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_reduce8);
    encoder.set_input_array(route_expert, 0);
    encoder.set_input_array(c2, 1);
    encoder.set_output_array(out, 2);
    encoder.dispatch_threadgroups({2, static_cast<size_t>(t), 1}, {256, 1, 1});
  }

 private:
  bool fc1_prescale_;
  bool fc2_prescale_;
};

struct Qwen4HcNormParams {
  uint32_t T;
  float eps;
};

struct Qwen4HcSimpleParams {
  uint32_t T;
  uint32_t H;
};

struct Dflash2DynConvParams {
  uint32_t T;
  uint32_t delta_pair;
};

static mx::Shape replace_last_dim(const mx::Shape& s, int last_dim) {
  mx::Shape out = s;
  if (out.empty()) {
    out.push_back(last_dim);
  } else {
    out.back() = last_dim;
  }
  return out;
}

static size_t leading_rows(const mx::array& a, size_t last_dim) {
  if (last_dim == 0 || a.size() == 0) return 0;
  return a.size() / last_dim;
}

class Qwen4HcNormPrim final : public mx::Primitive {
 public:
  Qwen4HcNormPrim(mx::Stream stream, float eps) : mx::Primitive(stream), eps_(eps) {}
  const char* name() const override { return "Qwen4HcNorm"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const Qwen4HcNormPrim*>(&other);
    return o && o->eps_ == eps_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {mx::Shape{static_cast<int>(inputs[0].size() / 8192), 8192}};
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4HcNorm only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const size_t t = inputs[0].size() / 8192;
    if (t == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false, c1 = false, c2 = false;
    auto st = materialize_aligned(encoder, pipelines, inputs[0], 8, c0);
    auto sc = materialize_aligned(encoder, pipelines, inputs[1], 8, c1);
    auto wt = materialize_aligned(encoder, pipelines, inputs[2], 8, c2);
    if (c0 || c1 || c2) {
      encoder.barrier();
    }

    Qwen4HcNormParams params{static_cast<uint32_t>(t), eps_};
    encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_hc_norm);
    encoder.set_input_array(st, 0);
    encoder.set_input_array(sc, 1);
    encoder.set_input_array(wt, 2);
    encoder.set_output_array(out, 3);
    encoder.set_bytes(params, 4);
    encoder.dispatch_threadgroups({4, t, 1}, {256, 1, 1});
  }
 private:
  float eps_;
};

class Qwen4HcDownActPrim final : public mx::Primitive {
 public:
  explicit Qwen4HcDownActPrim(mx::Stream stream) : mx::Primitive(stream) {}
  const char* name() const override { return "Qwen4HcDownAct"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const Qwen4HcDownActPrim*>(&other) != nullptr;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {
        replace_last_dim(inputs[0].shape(), 256),
        replace_last_dim(inputs[0].shape(), 4),
    };
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4HcDownAct only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out_down = outputs[0];
    auto& out_inj = outputs[1];
    out_down.set_data(mx::allocator::malloc(out_down.nbytes()));
    out_inj.set_data(mx::allocator::malloc(out_inj.nbytes()));
    const size_t t = leading_rows(inputs[0], 260);
    if (t == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    Qwen4HcSimpleParams params{static_cast<uint32_t>(t), 260u};
    encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_hc_down_act);
    encoder.set_input_array(inputs[0], 0);
    encoder.set_output_array(out_down, 1);
    encoder.set_output_array(out_inj, 2);
    encoder.set_bytes(params, 3);
    encoder.dispatch_threadgroups({t, 1, 1}, {288, 1, 1});
  }
};

class Qwen4HcPreMixMeanPrim final : public mx::Primitive {
 public:
  explicit Qwen4HcPreMixMeanPrim(mx::Stream stream) : mx::Primitive(stream) {}
  const char* name() const override { return "Qwen4HcPreMixMean"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const Qwen4HcPreMixMeanPrim*>(&other) != nullptr;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {mx::Shape{static_cast<int>(inputs[0].size() / 8192), 2048}};
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4HcPreMixMean only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const size_t t = inputs[0].size() / 8192;
    if (t == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false, c1 = false;
    auto hn = materialize_aligned(encoder, pipelines, inputs[0], 8, c0);
    auto ur = materialize_aligned(encoder, pipelines, inputs[1], 8, c1);
    if (c0 || c1) {
      encoder.barrier();
    }

    Qwen4HcSimpleParams params{static_cast<uint32_t>(t), 2048u};
    encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_hc_pre_mix_mean);
    encoder.set_input_array(hn, 0);
    encoder.set_input_array(ur, 1);
    encoder.set_output_array(out, 2);
    encoder.set_bytes(params, 3);
    encoder.dispatch_threadgroups({2, t, 1}, {256, 1, 1});
  }
};

class Qwen4HcInjectPrim final : public mx::Primitive {
 public:
  explicit Qwen4HcInjectPrim(mx::Stream stream) : mx::Primitive(stream) {}
  const char* name() const override { return "Qwen4HcInject"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const Qwen4HcInjectPrim*>(&other) != nullptr;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4HcInject only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const size_t t = leading_rows(inputs[0], 8192);
    if (t == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false, c1 = false;
    auto st = materialize_aligned(encoder, pipelines, inputs[0], 8, c0);
    auto bo = materialize_aligned(encoder, pipelines, inputs[1], 8, c1);
    if (c0 || c1) {
      encoder.barrier();
    }

    Qwen4HcSimpleParams params{static_cast<uint32_t>(t), 2048u};
    encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_hc_inject);
    encoder.set_input_array(st, 0);
    encoder.set_input_array(bo, 1);
    encoder.set_input_array(inputs[2], 2);
    encoder.set_output_array(out, 3);
    encoder.set_bytes(params, 4);
    encoder.dispatch_threadgroups({4, t, 1}, {256, 1, 1});
  }
};

class Qwen4HcInjectAndNormPrim final : public mx::Primitive {
 public:
  Qwen4HcInjectAndNormPrim(mx::Stream stream, float eps) : mx::Primitive(stream), eps_(eps) {}
  const char* name() const override { return "Qwen4HcInjectAndNorm"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const Qwen4HcInjectAndNormPrim*>(&other);
    return o && o->eps_ == eps_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {
        inputs[0].shape(),
        mx::Shape{static_cast<int>(leading_rows(inputs[0], 8192)), 8192},
    };
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4HcInjectAndNorm only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out_st = outputs[0];
    auto& out_nm = outputs[1];
    out_st.set_data(mx::allocator::malloc(out_st.nbytes()));
    out_nm.set_data(mx::allocator::malloc(out_nm.nbytes()));
    const size_t t = leading_rows(inputs[0], 8192);
    if (t == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false, c1 = false, c3 = false, c4 = false;
    auto st = materialize_aligned(encoder, pipelines, inputs[0], 8, c0);
    auto bo = materialize_aligned(encoder, pipelines, inputs[1], 8, c1);
    auto sc = materialize_aligned(encoder, pipelines, inputs[3], 8, c3);
    auto nw = materialize_aligned(encoder, pipelines, inputs[4], 8, c4);
    if (c0 || c1 || c3 || c4) {
      encoder.barrier();
    }

    Qwen4HcNormParams params{static_cast<uint32_t>(t), eps_};
    encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_hc_inject_and_norm);
    encoder.set_input_array(st, 0);
    encoder.set_input_array(bo, 1);
    encoder.set_input_array(inputs[2], 2);
    encoder.set_input_array(sc, 3);
    encoder.set_input_array(nw, 4);
    encoder.set_output_array(out_st, 5);
    encoder.set_output_array(out_nm, 6);
    encoder.set_bytes(params, 7);
    encoder.dispatch_threadgroups({4, t, 1}, {256, 1, 1});
  }
 private:
  float eps_;
};

class Qwen4SplitSwigluPrim final : public mx::Primitive {
 public:
  explicit Qwen4SplitSwigluPrim(mx::Stream stream) : mx::Primitive(stream) {}
  const char* name() const override { return "Qwen4SplitSwiglu"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const Qwen4SplitSwigluPrim*>(&other) != nullptr;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    const int half_last = inputs[0].shape(-1) / 2;
    return {replace_last_dim(inputs[0].shape(), half_last)};
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4SplitSwiglu only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const size_t two_h = static_cast<size_t>(inputs[0].shape(-1));
    const size_t h = two_h / 2;
    const size_t t = leading_rows(inputs[0], two_h);
    if (t == 0 || h == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false;
    auto x = materialize_aligned(encoder, pipelines, inputs[0], 8, c0);
    if (c0) {
      encoder.barrier();
    }

    const size_t h4 = h / 4;
    const size_t grid_x = (h4 + 255) / 256;
    Qwen4HcSimpleParams params{static_cast<uint32_t>(t), static_cast<uint32_t>(h)};
    encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_split_swiglu);
    encoder.set_input_array(x, 0);
    encoder.set_output_array(out, 1);
    encoder.set_bytes(params, 2);
    encoder.dispatch_threadgroups({grid_x, t, 1}, {256, 1, 1});
  }
};

class Dflash2DynConvPrim final : public mx::Primitive {
 public:
  Dflash2DynConvPrim(mx::Stream stream, uint32_t delta_pair, bool out_fp32)
      : mx::Primitive(stream), delta_pair_(delta_pair), out_fp32_(out_fp32) {}
  const char* name() const override { return "Dflash2DynConv"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const Dflash2DynConvPrim*>(&other);
    return o && o->delta_pair_ == delta_pair_ && o->out_fp32_ == out_fp32_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Dflash2DynConv only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const size_t t = leading_rows(inputs[0], 2048);
    if (t == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false, c2 = false, c3 = false;
    auto x = materialize_aligned(encoder, pipelines, inputs[0], 8, c0);
    auto b0 = materialize_aligned(encoder, pipelines, inputs[2], 8, c2);
    auto b1 = materialize_aligned(encoder, pipelines, inputs[3], 8, c3);
    if (c0 || c2 || c3) {
      encoder.barrier();
    }

    Dflash2DynConvParams params{static_cast<uint32_t>(t), delta_pair_};
    encoder.set_compute_pipeline_state(
        out_fp32_ ? fusion_pipelines.dflash2_dynconv_fp32 : fusion_pipelines.dflash2_dynconv_fp16);
    encoder.set_input_array(x, 0);
    encoder.set_input_array(inputs[1], 1);
    encoder.set_input_array(b0, 2);
    encoder.set_input_array(b1, 3);
    encoder.set_input_array(inputs[4], 4);
    encoder.set_output_array(out, 5);
    encoder.set_bytes(params, 6);
    encoder.dispatch_threadgroups({2, t, 1}, {256, 1, 1});
  }
 private:
  uint32_t delta_pair_;
  bool out_fp32_;
};

struct Qwen4GatedRmsNormParams {
  uint32_t rows;
  uint32_t C;
  float eps;
  uint32_t use_silu;
};

class Qwen4GatedRmsNormPrim : public mx::Primitive {
 public:
  Qwen4GatedRmsNormPrim(mx::Stream stream, uint32_t c, float eps, bool use_silu)
      : Primitive(stream), c_(c), eps_(eps), use_silu_(use_silu) {}
  const char* name() const override { return "OrtMlxQwen4GatedRmsNorm"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4GatedRmsNormPrim*>(&other);
    return rhs && c_ == rhs->c_ && eps_ == rhs->eps_ && use_silu_ == rhs->use_silu_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4GatedRmsNorm only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const size_t total = inputs[0].size();
    if (total == 0 || c_ == 0) return;
    const uint32_t rows = static_cast<uint32_t>(total / c_);

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false, c1 = false, c2 = false;
    auto x = materialize_aligned(encoder, pipelines, inputs[0], 8, c0);
    auto sc = materialize_aligned(encoder, pipelines, inputs[1], 8, c1);
    auto gt = materialize_aligned(encoder, pipelines, inputs[2], 8, c2);
    if (c0 || c1 || c2) {
      encoder.barrier();
    }

    Qwen4GatedRmsNormParams params{rows, c_, eps_, use_silu_ ? 1u : 0u};
    encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_gated_rms_norm);
    encoder.set_input_array(x, 0);
    encoder.set_input_array(sc, 1);
    encoder.set_input_array(gt, 2);
    encoder.set_output_array(out, 3);
    encoder.set_bytes(params, 4);
    encoder.dispatch_threadgroups({(rows + 3u) / 4u, 1, 1}, {128, 1, 1});
  }
 private:
  uint32_t c_;
  float eps_;
  bool use_silu_;
};

class Qwen4GatedAddHcInjectPrim : public mx::Primitive {
 public:
  explicit Qwen4GatedAddHcInjectPrim(mx::Stream stream) : Primitive(stream) {}
  const char* name() const override { return "OrtMlxQwen4GatedAddHcInject"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const Qwen4GatedAddHcInjectPrim*>(&other) != nullptr;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4GatedAddHcInject only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const size_t t = leading_rows(inputs[0], 8192);
    if (t == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false, c1 = false, c2 = false;
    auto st = materialize_aligned(encoder, pipelines, inputs[0], 8, c0);
    auto x = materialize_aligned(encoder, pipelines, inputs[1], 8, c1);
    auto y = materialize_aligned(encoder, pipelines, inputs[2], 8, c2);
    if (c0 || c1 || c2) {
      encoder.barrier();
    }

    Qwen4HcSimpleParams params{static_cast<uint32_t>(t), 2048u};
    encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_gated_add_hc_inject);
    encoder.set_input_array(st, 0);
    encoder.set_input_array(x, 1);
    encoder.set_input_array(y, 2);
    encoder.set_input_array(inputs[3], 3);
    encoder.set_input_array(inputs[4], 4);
    encoder.set_output_array(out, 5);
    encoder.set_bytes(params, 6);
    encoder.dispatch_threadgroups({4, t, 1}, {256, 1, 1});
  }
};

class Qwen4GatedAddHcInjectAndNormPrim : public mx::Primitive {
 public:
  Qwen4GatedAddHcInjectAndNormPrim(mx::Stream stream, float eps) : Primitive(stream), eps_(eps) {}
  const char* name() const override { return "OrtMlxQwen4GatedAddHcInjectAndNorm"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4GatedAddHcInjectAndNormPrim*>(&other);
    return rhs && eps_ == rhs->eps_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {
        inputs[0].shape(),
        mx::Shape{static_cast<int>(leading_rows(inputs[0], 8192)), 8192},
    };
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4GatedAddHcInjectAndNorm only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out_st = outputs[0];
    auto& out_nm = outputs[1];
    out_st.set_data(mx::allocator::malloc(out_st.nbytes()));
    out_nm.set_data(mx::allocator::malloc(out_nm.nbytes()));
    const size_t t = leading_rows(inputs[0], 8192);
    if (t == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false, c1 = false, c2 = false, c5 = false, c6 = false;
    auto st = materialize_aligned(encoder, pipelines, inputs[0], 8, c0);
    auto x = materialize_aligned(encoder, pipelines, inputs[1], 8, c1);
    auto y = materialize_aligned(encoder, pipelines, inputs[2], 8, c2);
    auto sc = materialize_aligned(encoder, pipelines, inputs[5], 8, c5);
    auto nw = materialize_aligned(encoder, pipelines, inputs[6], 8, c6);
    if (c0 || c1 || c2 || c5 || c6) {
      encoder.barrier();
    }

    Qwen4HcNormParams params{static_cast<uint32_t>(t), eps_};
    encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_gated_add_hc_inject_and_norm);
    encoder.set_input_array(st, 0);
    encoder.set_input_array(x, 1);
    encoder.set_input_array(y, 2);
    encoder.set_input_array(inputs[3], 3);
    encoder.set_input_array(inputs[4], 4);
    encoder.set_input_array(sc, 5);
    encoder.set_input_array(nw, 6);
    encoder.set_output_array(out_st, 7);
    encoder.set_output_array(out_nm, 8);
    encoder.set_bytes(params, 9);
    encoder.dispatch_threadgroups({4, t, 1}, {256, 1, 1});
  }
 private:
  float eps_;
};

class Qwen4SigmoidMulPrim : public mx::Primitive {
 public:
  explicit Qwen4SigmoidMulPrim(mx::Stream stream) : Primitive(stream) {}
  const char* name() const override { return "OrtMlxQwen4SigmoidMul"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const Qwen4SigmoidMulPrim*>(&other) != nullptr;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4SigmoidMul only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const uint32_t n4 = static_cast<uint32_t>(inputs[0].size() / 4);
    if (n4 == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c0 = false, c1 = false;
    auto x = materialize_aligned(encoder, pipelines, inputs[0], 8, c0);
    auto g = materialize_aligned(encoder, pipelines, inputs[1], 8, c1);
    if (c0 || c1) {
      encoder.barrier();
    }

    encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_sigmoid_mul);
    encoder.set_input_array(x, 0);
    encoder.set_input_array(g, 1);
    encoder.set_output_array(out, 2);
    encoder.set_bytes(n4, 3);
    encoder.dispatch_threadgroups({(n4 + 255u) / 256u, 1, 1}, {256, 1, 1});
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

    // Use branchless score_acc finiteness tracking when |scale| <= 1e12 so finite
    // FP16 Q/K scores (|score| <= 1.1e24) cannot overflow score_acc.
    const bool fast_score = std::isfinite(scale_) && std::fabs(scale_) <= 1e12f;
    auto* partials_pso = fast_score
        ? sparse_pipelines.qwen4_sparse_attn_gqa8_partials_fast
        : sparse_pipelines.qwen4_sparse_attn_gqa8_partials;

    if (partitions == 1u) {
      encoder.set_compute_pipeline_state(partials_pso);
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

    encoder.set_compute_pipeline_state(partials_pso);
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
    encoder.set_input_array(q_in, 5);
    encoder.set_input_array(kc, 6);
    encoder.set_input_array(vc, 7);
    encoder.set_input_array(tb, 8);
    encoder.set_input_array(nk_in, 9);
    encoder.set_input_array(nv_in, 10);
    encoder.set_input_array(ids, 11);
    encoder.set_input_array(cnt, 12);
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
  Qwen4QsaIndexerPrim(mx::Stream stream, Qwen4QsaIndexerParams params, bool sort_descending)
      : mx::Primitive(stream), params_(params), sort_descending_(sort_descending) {}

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
           sort_descending_ == o->sort_descending_ &&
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
    auto* topk_pso = sort_descending_
        ? sparse_pipelines.qwen4_qsa_topk_expand
        : sparse_pipelines.qwen4_qsa_topk_expand_asc;
    const bool need_score =
        (p.blocks > 0u) && (max_visible > 0u) && (sort_descending_ || max_visible > p.budget_blocks);
    if (!need_score) {
      p.row_offset = 0u;
      p.chunk_rows = p.rows;
      encoder.set_compute_pipeline_state(topk_pso);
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

      encoder.set_compute_pipeline_state(topk_pso);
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
  bool sort_descending_;
};

struct SparseSdpaSanitizeParams {
  uint32_t q_n;
  uint32_t kv_n;
  uint32_t m_n;
  uint32_t init_flag;
};

struct SparseSdpaFixupParams {
  uint32_t num_heads;
  uint32_t kh_heads;
  uint32_t nq;
  uint32_t s_len;
  uint32_t head_dim;
  float scale;
};

class SparseSdpaSanitizePrim final : public mx::Primitive {
 public:
  SparseSdpaSanitizePrim(mx::Stream stream, SparseSdpaSanitizeParams params)
      : mx::Primitive(stream), params_(params) {}

  const char* name() const override { return "OrtMlxSparseSdpaSanitize"; }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[1].shape(), inputs[2].shape(), mx::Shape{1}};
  }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const SparseSdpaSanitizePrim*>(&other);
    return o != nullptr &&
           params_.q_n == o->params_.q_n &&
           params_.kv_n == o->params_.kv_n &&
           params_.m_n == o->params_.m_n &&
           params_.init_flag == o->params_.init_flag;
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("SparseSdpaSanitize is Metal GPU-only");
  }

  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override {
    auto& k_clean = outputs[0];
    auto& v_clean = outputs[1];
    auto& bad_flag = outputs[2];
    k_clean.set_data(mx::allocator::malloc(k_clean.nbytes()));
    v_clean.set_data(mx::allocator::malloc(v_clean.nbytes()));
    bad_flag.set_data(mx::allocator::malloc(bad_flag.nbytes()));

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    auto* copy_pso = load_nax_copy_bytes_pso(device);
    const auto& sparse_pipelines = load_nax_qwen4_sparse_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    const bool is_f16 = (inputs[0].dtype() == mx::float16);
    const size_t align_bytes = is_f16 ? 2u : 4u;
    bool c0 = false, c1 = false, c2 = false, c3 = false;
    auto q_al = materialize_aligned(encoder, copy_pso, inputs[0], align_bytes, c0);
    auto k_al = materialize_aligned(encoder, copy_pso, inputs[1], align_bytes, c1);
    auto v_al = materialize_aligned(encoder, copy_pso, inputs[2], align_bytes, c2);
    auto m_al = materialize_aligned(encoder, copy_pso, inputs[3], align_bytes, c3);
    if (c0 || c1 || c2 || c3) {
      encoder.barrier();
    }

    encoder.set_compute_pipeline_state(sparse_pipelines.sparse_sdpa_sanitize_init);
    encoder.set_output_array(bad_flag, 0);
    encoder.set_bytes(params_, 1);
    encoder.dispatch_threadgroups({1u, 1u, 1u}, {1u, 1u, 1u});
    encoder.barrier();

    const uint32_t max_n = std::max(std::max(params_.q_n, params_.kv_n), params_.m_n);
    const size_t tgs = (static_cast<size_t>(max_n) + 255u) / 256u;
    encoder.set_compute_pipeline_state(
        is_f16 ? sparse_pipelines.sparse_sdpa_sanitize_f16
               : sparse_pipelines.sparse_sdpa_sanitize_f32);
    encoder.set_input_array(q_al, 0);
    encoder.set_input_array(k_al, 1);
    encoder.set_input_array(v_al, 2);
    encoder.set_input_array(m_al, 3);
    encoder.set_output_array(k_clean, 4);
    encoder.set_output_array(v_clean, 5);
    encoder.set_output_array(bad_flag, 6);
    encoder.set_bytes(params_, 7);
    encoder.dispatch_threadgroups({tgs, 1u, 1u}, {256u, 1u, 1u});
  }

 private:
  SparseSdpaSanitizeParams params_;
};

class SparseSdpaFixupPrim final : public mx::Primitive {
 public:
  SparseSdpaFixupPrim(mx::Stream stream, SparseSdpaFixupParams params)
      : mx::Primitive(stream), params_(params) {}

  const char* name() const override { return "OrtMlxSparseSdpaNonfinFixup"; }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[4].shape()};
  }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const SparseSdpaFixupPrim*>(&other);
    return o != nullptr &&
           params_.num_heads == o->params_.num_heads &&
           params_.kh_heads == o->params_.kh_heads &&
           params_.nq == o->params_.nq &&
           params_.s_len == o->params_.s_len &&
           params_.head_dim == o->params_.head_dim &&
           params_.scale == o->params_.scale;
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("SparseSdpaNonfinFixup is Metal GPU-only");
  }

  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override {
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    auto* copy_pso = load_nax_copy_bytes_pso(device);
    const auto& sparse_pipelines = load_nax_qwen4_sparse_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    const bool is_f16 = (inputs[0].dtype() == mx::float16);
    const size_t align_bytes = is_f16 ? 2u : 4u;
    bool c0 = false, c1 = false, c2 = false, c3 = false, c4 = false, c5 = false;
    auto q_al = materialize_aligned(encoder, copy_pso, inputs[0], align_bytes, c0);
    auto k_al = materialize_aligned(encoder, copy_pso, inputs[1], align_bytes, c1);
    auto v_al = materialize_aligned(encoder, copy_pso, inputs[2], align_bytes, c2);
    auto m_al = materialize_aligned(encoder, copy_pso, inputs[3], align_bytes, c3);
    auto fo_al = materialize_aligned(encoder, copy_pso, inputs[4], align_bytes, c4);
    auto bf_al = materialize_aligned(encoder, copy_pso, inputs[5], 4, c5);
    if (c0 || c1 || c2 || c3 || c4 || c5) {
      encoder.barrier();
    }

    encoder.set_compute_pipeline_state(
        is_f16 ? sparse_pipelines.sparse_sdpa_nonfin_fixup_f16
               : sparse_pipelines.sparse_sdpa_nonfin_fixup_f32);
    encoder.set_input_array(q_al, 0);
    encoder.set_input_array(k_al, 1);
    encoder.set_input_array(v_al, 2);
    encoder.set_input_array(m_al, 3);
    encoder.set_input_array(fo_al, 4);
    encoder.set_input_array(bf_al, 5);
    encoder.set_output_array(out, 6);
    encoder.set_bytes(params_, 7);
    encoder.dispatch_threadgroups({params_.num_heads, params_.nq, 1u}, {32u, 1u, 1u});
  }

 private:
  SparseSdpaFixupParams params_;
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
    (void)load_nax_matmul_library(device);
    return 1;
  } catch (...) {
    return 0;
  }
#else
  (void)stream;
  return 0;
#endif
}

extern "C" int onnxrt_mlx_nax_compute_weight_err(
    mlx_array* result,
    mlx_array w_in,
    mlx_array s_in,
    uint32_t k_split,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    auto w = mx::contiguous(*static_cast<const mx::array*>(w_in.ctx), false, execution);
    auto s = mx::contiguous(*static_cast<const mx::array*>(s_in.ctx), false, execution);
    auto out = make_weight_err_array(w, s, k_split, execution);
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
  (void)w_in;
  (void)s_in;
  (void)k_split;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX MatMul was not compiled into this build");
  return 1;
#endif
}

extern "C" uint32_t onnxrt_mlx_nax_prescale_fixup_count(mlx_stream stream) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    if (execution.device != mx::Device::gpu) {
      return 0u;
    }
    mx::synchronize(execution);
    auto& device = mx::metal::device(execution.device);
    auto* buf = get_prescale_fixup_counter_buf(device);
    return __atomic_load_n(static_cast<const uint32_t*>(buf->contents()), __ATOMIC_ACQUIRE);
  } catch (...) {
    return 0u;
  }
#else
  (void)stream;
  return 0u;
#endif
}

extern "C" void onnxrt_mlx_nax_prescale_fixup_count_reset(mlx_stream stream) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    if (execution.device != mx::Device::gpu) {
      return;
    }
    mx::synchronize(execution);
    auto& device = mx::metal::device(execution.device);
    auto* buf = get_prescale_fixup_counter_buf(device);
    __atomic_store_n(static_cast<uint32_t*>(buf->contents()), 0u, __ATOMIC_RELEASE);
  } catch (...) {
  }
#else
  (void)stream;
#endif
}

extern "C" int onnxrt_mlx_nax_prescale_occupancy_probe(
    uint32_t* out_max_threads,
    uint32_t* out_simd_width,
    uint32_t* out_tg_mem_bytes,
    int variant,
    mlx_stream stream) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    if (execution.device != mx::Device::gpu) {
      return 1;
    }
    auto& device = mx::metal::device(execution.device);
    MTL::ComputePipelineState* pso = nullptr;
    switch (variant) {
      case 0: {
        const auto& p = load_nax_matmul_pipelines(device);
        pso = p.std_int4_ks8p_m8_prescale.get(device, p.lib);
        break;
      }
      case 1: {
        const auto& p = load_nax_matmul_pipelines(device);
        pso = p.std_int4_ks8_k16_v2_m8_prescale.get(device, p.lib);
        break;
      }
      case 2: {
        const auto& p = load_nax_qmoe_pipelines(device);
        pso = p.qmoe_fc1_bm8_prescale.get(device, p.lib);
        break;
      }
      case 3: {
        const auto& p = load_nax_qmoe_pipelines(device);
        pso = p.qmoe_fc2_bm8_prescale.get(device, p.lib);
        break;
      }
      case 4: {
        const auto& p = load_nax_qwen4_fusion_pipelines(device);
        pso = p.qwen4_mhc_down_act_m8_prescale.get(device, p.lib);
        break;
      }
      case 5: {
        const auto& p = load_nax_qwen4_fusion_pipelines(device);
        pso = p.qwen4_mhc_up_premix_m8_prescale.get(device, p.lib);
        break;
      }
      case 6: {
        const auto& p = load_nax_qwen4_fusion_pipelines(device);
        pso = p.qwen4_moe_pre_m8_prescale.get(device, p.lib);
        break;
      }
      case 7: {
        const auto& p = load_nax_matmul_pipelines(device);
        pso = p.std_int4_ks8p_m16_prescale.get(device, p.lib);
        break;
      }
      case 8: {
        const auto& p = load_nax_matmul_pipelines(device);
        pso = p.std_int4_ks8_k16_v2_m16_prescale.get(device, p.lib);
        break;
      }
      case 9: {
        const auto& p = load_nax_qmoe_pipelines(device);
        pso = p.qmoe_fc1_bm32_prescale.get(device, p.lib);
        break;
      }
      case 10: {
        const auto& p = load_nax_qmoe_pipelines(device);
        pso = p.qmoe_fc2_bm32_prescale.get(device, p.lib);
        break;
      }
      case 11: {
        const auto& p = load_nax_qwen4_fusion_pipelines(device);
        pso = p.qwen4_mhc_down_act_m16_prescale.get(device, p.lib);
        break;
      }
      case 12: {
        const auto& p = load_nax_qwen4_fusion_pipelines(device);
        pso = p.qwen4_mhc_up_premix_m16_prescale.get(device, p.lib);
        break;
      }
      case 13: {
        const auto& p = load_nax_qwen4_fusion_pipelines(device);
        pso = p.qwen4_moe_pre_m16_prescale.get(device, p.lib);
        break;
      }
      default:
        return 1;
    }
    if (!pso) {
      return 1;
    }
    if (out_max_threads) {
      *out_max_threads = static_cast<uint32_t>(pso->maxTotalThreadsPerThreadgroup());
    }
    if (out_simd_width) {
      *out_simd_width = static_cast<uint32_t>(pso->threadExecutionWidth());
    }
    if (out_tg_mem_bytes) {
      *out_tg_mem_bytes = static_cast<uint32_t>(pso->staticThreadgroupMemoryLength());
    }
    return 0;
  } catch (...) {
    return 1;
  }
#else
  (void)out_max_threads;
  (void)out_simd_width;
  (void)out_tg_mem_bytes;
  (void)variant;
  (void)stream;
  return 1;
#endif
}

extern "C" int onnxrt_mlx_nax_std_int4_matmul(
    mlx_array* result,
    mlx_array a_in,
    mlx_array w_in,
    mlx_array s_in,
    int n,
    int k,
    int prescale,
    mlx_array c_w_in,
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
    if (execution.device == mx::Device::gpu && a.shape(0) > 0) {
      auto& device = mx::metal::device(execution.device);
      const auto& pipelines = load_nax_matmul_pipelines(device);
      resolve_std_int4_pso(device, pipelines, a.shape(0), n, k, prescale != 0);
    }
    std::vector<mx::array> prim_inputs;
    if (prescale != 0) {
      auto cw = resolve_optional_weight_err(
          c_w_in, w, s, 8u, true, execution, "OrtMlxNaxStdInt4MatMul");
      prim_inputs = {std::move(a), std::move(w), std::move(s), std::move(cw)};
    } else {
      prim_inputs = {std::move(a), std::move(w), std::move(s)};
    }
    const mx::Shape out_shape{prim_inputs[0].shape(0), n};
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<NaxStdInt4MatMul>(execution, n, k, prescale != 0),
        std::move(prim_inputs));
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
  (void)prescale;
  (void)c_w_in;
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
    int fc1_prescale,
    int fc2_prescale,
    mlx_array fc1_cw_in,
    mlx_array fc2_cw_in,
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
    if (execution.device == mx::Device::gpu && x.shape(0) > 0) {
      auto& device = mx::metal::device(execution.device);
      const auto& qmoe_pipelines = load_nax_qmoe_pipelines(device);
      resolve_qmoe_psos(
          device,
          qmoe_pipelines,
          static_cast<uint32_t>(x.shape(0)),
          qmoe_use_smallm(),
          fc1_prescale != 0,
          fc2_prescale != 0);
    }
    auto fc1_cw = resolve_optional_weight_err(
        fc1_cw_in, fc1_w, fc1_s, 8u, fc1_prescale != 0, execution, "OrtMlxNaxQwen4QMoE");
    auto fc2_cw = resolve_optional_weight_err(
        fc2_cw_in, fc2_w, fc2_s, 8u, fc2_prescale != 0, execution, "OrtMlxNaxQwen4QMoE");
    const mx::Shape out_shape{x.shape(0), 2048};
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<NaxQwen4QMoE>(execution, fc1_prescale != 0, fc2_prescale != 0),
        {std::move(x),
         std::move(router),
         std::move(fc1_w),
         std::move(fc1_s),
         std::move(fc2_w),
         std::move(fc2_s),
         std::move(fc1_cw),
         std::move(fc2_cw)});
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
  (void)fc1_prescale;
  (void)fc2_prescale;
  (void)fc1_cw_in;
  (void)fc2_cw_in;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX Qwen4 QMoE was not compiled into this build");
  return 1;
#endif
}

#ifdef ORT_MLX_HAS_METAL4_NAX
static void store_mlx_array(mlx_array* dst, mx::array&& src) {
  if (dst->ctx) {
    *static_cast<mx::array*>(dst->ctx) = std::move(src);
  } else {
    dst->ctx = new mx::array(std::move(src));
  }
}

static void require_gpu_stream(const mx::Stream& execution, const char* op_name) {
  if (execution.device.type != mx::Device::gpu) {
    throw std::invalid_argument(std::string(op_name) + " requires a Metal GPU stream");
  }
}

static size_t require_fp16_rows(
    const mx::array& arr,
    int expected_last_dim,
    const char* op_name,
    const char* tensor_name) {
  if (arr.dtype() != mx::float16 || arr.ndim() < 1 || arr.shape(-1) != expected_last_dim) {
    throw std::invalid_argument(
        std::string(op_name) + ": " + tensor_name + " must be FP16 with rank >= 1 and last dim " +
        std::to_string(expected_last_dim));
  }
  return leading_rows(arr, static_cast<size_t>(expected_last_dim));
}

static size_t require_fp16_total_rows(
    const mx::array& arr,
    size_t row_elems,
    const char* op_name,
    const char* tensor_name) {
  if (arr.dtype() != mx::float16 || (arr.size() % row_elems) != 0) {
    throw std::invalid_argument(
        std::string(op_name) + ": " + tensor_name + " must be FP16 with size divisible by " +
        std::to_string(row_elems));
  }
  const size_t t = arr.size() / row_elems;
  if (t > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(
        std::string(op_name) + ": " + tensor_name + " row count exceeds int32 range");
  }
  return t;
}

static void require_fp16_1d(
    const mx::array& arr,
    int expected_len,
    const char* op_name,
    const char* tensor_name) {
  if (arr.dtype() != mx::float16 || arr.ndim() != 1 || arr.shape(0) != expected_len) {
    throw std::invalid_argument(
        std::string(op_name) + ": " + tensor_name + " must be FP16 1-D with length " +
        std::to_string(expected_len));
  }
}

static void require_2d(
    const mx::array& arr,
    mx::Dtype dtype,
    int d0,
    int d1,
    const char* op_name,
    const char* tensor_name) {
  if (arr.dtype() != dtype || arr.ndim() != 2 || arr.shape(0) != d0 || arr.shape(1) != d1) {
    throw std::invalid_argument(
        std::string(op_name) + ": " + tensor_name + " shape/dtype mismatch");
  }
}

static void require_3d(
    const mx::array& arr,
    mx::Dtype dtype,
    int d0,
    int d1,
    int d2,
    const char* op_name,
    const char* tensor_name) {
  if (arr.dtype() != dtype || arr.ndim() != 3 || arr.shape(0) != d0 || arr.shape(1) != d1 ||
      arr.shape(2) != d2) {
    throw std::invalid_argument(
        std::string(op_name) + ": " + tensor_name + " shape/dtype mismatch");
  }
}
#endif

extern "C" int onnxrt_mlx_has_qwen4_fused_kernels() {
#ifdef ORT_MLX_HAS_METAL4_NAX
  static const int supported = []() -> int {
    try {
      if (!mx::metal::is_available()) {
        return 0;
      }
      auto& device = mx::metal::device(mx::Device::gpu);
      if (!ort_mlx::device_supports_metal4_nax(device.mtl_device())) {
        return 0;
      }
      (void)load_nax_matmul_library(device);
      return 1;
    } catch (...) {
      return 0;
    }
  }();
  return supported;
#else
  return 0;
#endif
}

extern "C" int onnxrt_mlx_qwen4_hc_norm(
    mlx_array* result,
    mlx_array streams_in,
    mlx_array scale_in,
    mlx_array weight_in,
    float eps,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4HcNorm");
    auto st = mx::contiguous(*static_cast<const mx::array*>(streams_in.ctx), false, execution);
    auto sc = mx::contiguous(*static_cast<const mx::array*>(scale_in.ctx), false, execution);
    auto wt = mx::contiguous(*static_cast<const mx::array*>(weight_in.ctx), false, execution);
    const size_t t = require_fp16_total_rows(st, 8192, "Qwen4HcNorm", "streams");
    require_fp16_1d(sc, 2048, "Qwen4HcNorm", "scale");
    require_fp16_1d(wt, 8192, "Qwen4HcNorm", "weight");
    const mx::Shape out_shape{static_cast<int>(t), 8192};
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<Qwen4HcNormPrim>(execution, eps),
        {std::move(st), std::move(sc), std::move(wt)});
    store_mlx_array(result, std::move(out));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result; (void)streams_in; (void)scale_in; (void)weight_in; (void)eps; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_qwen4_hc_down_act(
    mlx_array* out_down,
    mlx_array* out_inj,
    mlx_array raw260_in,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4HcDownAct");
    auto raw = mx::contiguous(*static_cast<const mx::array*>(raw260_in.ctx), false, execution);
    (void)require_fp16_rows(raw, 260, "Qwen4HcDownAct", "raw260");
    auto s0 = replace_last_dim(raw.shape(), 256);
    auto s1 = replace_last_dim(raw.shape(), 4);
    auto outs = mx::array::make_arrays(
        {std::move(s0), std::move(s1)},
        {mx::float16, mx::float16},
        std::make_shared<Qwen4HcDownActPrim>(execution),
        {std::move(raw)});
    store_mlx_array(out_down, std::move(outs[0]));
    store_mlx_array(out_inj, std::move(outs[1]));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_down; (void)out_inj; (void)raw260_in; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_qwen4_hc_pre_mix_mean(
    mlx_array* result,
    mlx_array hc_norm_in,
    mlx_array up_raw_in,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4HcPreMixMean");
    auto hn = mx::contiguous(*static_cast<const mx::array*>(hc_norm_in.ctx), false, execution);
    auto ur = mx::contiguous(*static_cast<const mx::array*>(up_raw_in.ctx), false, execution);
    const size_t t_hn = require_fp16_total_rows(hn, 8192, "Qwen4HcPreMixMean", "hc_norm");
    const size_t t_ur = require_fp16_total_rows(ur, 8192, "Qwen4HcPreMixMean", "up_raw");
    if (t_hn != t_ur) {
      throw std::invalid_argument("Qwen4HcPreMixMean: leading token count mismatch");
    }
    const mx::Shape out_shape{static_cast<int>(t_hn), 2048};
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<Qwen4HcPreMixMeanPrim>(execution),
        {std::move(hn), std::move(ur)});
    store_mlx_array(result, std::move(out));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result; (void)hc_norm_in; (void)up_raw_in; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_qwen4_hc_inject(
    mlx_array* result,
    mlx_array streams_in,
    mlx_array block_out_in,
    mlx_array inject_w_in,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4HcInject");
    auto st = mx::contiguous(*static_cast<const mx::array*>(streams_in.ctx), false, execution);
    auto bo = mx::contiguous(*static_cast<const mx::array*>(block_out_in.ctx), false, execution);
    auto iw = mx::contiguous(*static_cast<const mx::array*>(inject_w_in.ctx), false, execution);
    const size_t t = require_fp16_rows(st, 8192, "Qwen4HcInject", "streams");
    if (require_fp16_rows(bo, 2048, "Qwen4HcInject", "block_out") != t ||
        require_fp16_rows(iw, 4, "Qwen4HcInject", "inject_w") != t) {
      throw std::invalid_argument("Qwen4HcInject: leading token count mismatch");
    }
    const auto out_shape = st.shape();
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<Qwen4HcInjectPrim>(execution),
        {std::move(st), std::move(bo), std::move(iw)});
    store_mlx_array(result, std::move(out));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result; (void)streams_in; (void)block_out_in; (void)inject_w_in; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_qwen4_hc_inject_and_norm(
    mlx_array* out_streams,
    mlx_array* out_norm,
    mlx_array streams_in,
    mlx_array block_out_in,
    mlx_array inject_w_in,
    mlx_array next_scale_in,
    mlx_array next_weight_in,
    float eps,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4HcInjectAndNorm");
    auto st = mx::contiguous(*static_cast<const mx::array*>(streams_in.ctx), false, execution);
    auto bo = mx::contiguous(*static_cast<const mx::array*>(block_out_in.ctx), false, execution);
    auto iw = mx::contiguous(*static_cast<const mx::array*>(inject_w_in.ctx), false, execution);
    auto sc = mx::contiguous(*static_cast<const mx::array*>(next_scale_in.ctx), false, execution);
    auto nw = mx::contiguous(*static_cast<const mx::array*>(next_weight_in.ctx), false, execution);
    const size_t t = require_fp16_rows(st, 8192, "Qwen4HcInjectAndNorm", "streams");
    if (require_fp16_rows(bo, 2048, "Qwen4HcInjectAndNorm", "block_out") != t ||
        require_fp16_rows(iw, 4, "Qwen4HcInjectAndNorm", "inject_w") != t) {
      throw std::invalid_argument("Qwen4HcInjectAndNorm: leading token count mismatch");
    }
    require_fp16_1d(sc, 2048, "Qwen4HcInjectAndNorm", "next_scale");
    require_fp16_1d(nw, 8192, "Qwen4HcInjectAndNorm", "next_weight");
    const auto out_shape = st.shape();
    const mx::Shape norm_shape{static_cast<int>(t), 8192};
    auto outs = mx::array::make_arrays(
        {out_shape, norm_shape},
        {mx::float16, mx::float16},
        std::make_shared<Qwen4HcInjectAndNormPrim>(execution, eps),
        {std::move(st), std::move(bo), std::move(iw), std::move(sc), std::move(nw)});
    store_mlx_array(out_streams, std::move(outs[0]));
    store_mlx_array(out_norm, std::move(outs[1]));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_streams; (void)out_norm; (void)streams_in; (void)block_out_in;
  (void)inject_w_in; (void)next_scale_in; (void)next_weight_in; (void)eps; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_qwen4_split_swiglu(
    mlx_array* result,
    mlx_array x_in,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4SplitSwiglu");
    auto x = mx::contiguous(*static_cast<const mx::array*>(x_in.ctx), false, execution);
    if (x.dtype() != mx::float16 || x.ndim() < 1 || x.shape(-1) < 8 || (x.shape(-1) % 8) != 0) {
      throw std::invalid_argument(
          "Qwen4SplitSwiglu: input must be FP16 with rank >= 1 and last dim >= 8 divisible by 8");
    }
    const int half_last = x.shape(-1) / 2;
    auto out_shape = replace_last_dim(x.shape(), half_last);
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<Qwen4SplitSwigluPrim>(execution),
        {std::move(x)});
    store_mlx_array(result, std::move(out));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result; (void)x_in; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_dflash2_dynconv(
    mlx_array* result,
    mlx_array x_in,
    mlx_array kp_in,
    mlx_array base0_in,
    mlx_array base1_in,
    mlx_array mask_in,
    int delta_pair,
    int out_fp32,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Dflash2DynConv");
    if (delta_pair != 0 && delta_pair != 1) {
      throw std::invalid_argument("Dflash2DynConv: delta_pair must be 0 or 1");
    }
    auto x = mx::contiguous(*static_cast<const mx::array*>(x_in.ctx), false, execution);
    auto kp = mx::contiguous(*static_cast<const mx::array*>(kp_in.ctx), false, execution);
    auto b0 = mx::contiguous(*static_cast<const mx::array*>(base0_in.ctx), false, execution);
    auto b1 = mx::contiguous(*static_cast<const mx::array*>(base1_in.ctx), false, execution);
    auto mk = mx::contiguous(*static_cast<const mx::array*>(mask_in.ctx), false, execution);
    if (x.dtype() != mx::float16 || x.ndim() != 2 || x.shape(1) != 2048) {
      throw std::invalid_argument("Dflash2DynConv: x must be 2D FP16 [T, 2048]");
    }
    const size_t t = static_cast<size_t>(x.shape(0));
    if (require_fp16_total_rows(kp, 512, "Dflash2DynConv", "kp") != t) {
      throw std::invalid_argument("Dflash2DynConv: kp leading token count mismatch");
    }
    if (b0.dtype() != mx::float16 || b0.size() != 2048 || b1.dtype() != mx::float16 ||
        b1.size() != 2048 || mk.dtype() != mx::float16 || mk.size() != t) {
      throw std::invalid_argument("Dflash2DynConv: base/mask dtype or size mismatch");
    }
    const auto out_shape = x.shape();
    mx::array out(
        out_shape,
        out_fp32 ? mx::float32 : mx::float16,
        std::make_shared<Dflash2DynConvPrim>(
            execution, static_cast<uint32_t>(delta_pair), out_fp32 != 0),
        {std::move(x), std::move(kp), std::move(b0), std::move(b1), std::move(mk)});
    store_mlx_array(result, std::move(out));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result; (void)x_in; (void)kp_in; (void)base0_in; (void)base1_in;
  (void)mask_in; (void)delta_pair; (void)out_fp32; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_qwen4_gated_rms_norm(
    mlx_array* result,
    mlx_array x_in,
    mlx_array scale_in,
    mlx_array gate_in,
    int c,
    float eps,
    int use_silu,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4GatedRmsNorm");
    if (c <= 0 || (c % 4) != 0) {
      throw std::invalid_argument("Qwen4GatedRmsNorm: c must be positive and divisible by 4");
    }
    auto x = mx::contiguous(*static_cast<const mx::array*>(x_in.ctx), false, execution);
    auto sc = mx::contiguous(*static_cast<const mx::array*>(scale_in.ctx), false, execution);
    auto gt = mx::contiguous(*static_cast<const mx::array*>(gate_in.ctx), false, execution);
    if (x.dtype() != mx::float16 || x.ndim() < 1 || (x.shape(-1) % c) != 0 ||
        gt.dtype() != mx::float16 || gt.shape() != x.shape()) {
      throw std::invalid_argument("Qwen4GatedRmsNorm: x/gate shape or dtype mismatch");
    }
    require_fp16_1d(sc, c, "Qwen4GatedRmsNorm", "scale");
    const auto out_shape = x.shape();
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<Qwen4GatedRmsNormPrim>(
            execution, static_cast<uint32_t>(c), eps, use_silu != 0),
        {std::move(x), std::move(sc), std::move(gt)});
    store_mlx_array(result, std::move(out));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result; (void)x_in; (void)scale_in; (void)gate_in; (void)c; (void)eps; (void)use_silu;
  (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_qwen4_gated_add_hc_inject(
    mlx_array* result,
    mlx_array streams_in,
    mlx_array x_in,
    mlx_array y_in,
    mlx_array gate_raw_in,
    mlx_array inject_w_in,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4GatedAddHcInject");
    auto st = mx::contiguous(*static_cast<const mx::array*>(streams_in.ctx), false, execution);
    auto x = mx::contiguous(*static_cast<const mx::array*>(x_in.ctx), false, execution);
    auto y = mx::contiguous(*static_cast<const mx::array*>(y_in.ctx), false, execution);
    auto gr = mx::contiguous(*static_cast<const mx::array*>(gate_raw_in.ctx), false, execution);
    auto iw = mx::contiguous(*static_cast<const mx::array*>(inject_w_in.ctx), false, execution);
    const size_t t = require_fp16_rows(st, 8192, "Qwen4GatedAddHcInject", "streams");
    if (require_fp16_rows(x, 2048, "Qwen4GatedAddHcInject", "x") != t ||
        require_fp16_rows(y, 2048, "Qwen4GatedAddHcInject", "y") != t ||
        require_fp16_rows(iw, 4, "Qwen4GatedAddHcInject", "inject_w") != t ||
        gr.dtype() != mx::float16 || gr.size() != t) {
      throw std::invalid_argument("Qwen4GatedAddHcInject: input shape or dtype mismatch");
    }
    const auto out_shape = st.shape();
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<Qwen4GatedAddHcInjectPrim>(execution),
        {std::move(st), std::move(x), std::move(y), std::move(gr), std::move(iw)});
    store_mlx_array(result, std::move(out));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result; (void)streams_in; (void)x_in; (void)y_in; (void)gate_raw_in; (void)inject_w_in;
  (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_qwen4_gated_add_hc_inject_and_norm(
    mlx_array* out_streams,
    mlx_array* out_norm,
    mlx_array streams_in,
    mlx_array x_in,
    mlx_array y_in,
    mlx_array gate_raw_in,
    mlx_array inject_w_in,
    mlx_array next_scale_in,
    mlx_array next_weight_in,
    float eps,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4GatedAddHcInjectAndNorm");
    auto st = mx::contiguous(*static_cast<const mx::array*>(streams_in.ctx), false, execution);
    auto x = mx::contiguous(*static_cast<const mx::array*>(x_in.ctx), false, execution);
    auto y = mx::contiguous(*static_cast<const mx::array*>(y_in.ctx), false, execution);
    auto gr = mx::contiguous(*static_cast<const mx::array*>(gate_raw_in.ctx), false, execution);
    auto iw = mx::contiguous(*static_cast<const mx::array*>(inject_w_in.ctx), false, execution);
    auto sc = mx::contiguous(*static_cast<const mx::array*>(next_scale_in.ctx), false, execution);
    auto nw = mx::contiguous(*static_cast<const mx::array*>(next_weight_in.ctx), false, execution);
    const size_t t = require_fp16_rows(st, 8192, "Qwen4GatedAddHcInjectAndNorm", "streams");
    if (require_fp16_rows(x, 2048, "Qwen4GatedAddHcInjectAndNorm", "x") != t ||
        require_fp16_rows(y, 2048, "Qwen4GatedAddHcInjectAndNorm", "y") != t ||
        require_fp16_rows(iw, 4, "Qwen4GatedAddHcInjectAndNorm", "inject_w") != t ||
        gr.dtype() != mx::float16 || gr.size() != t) {
      throw std::invalid_argument("Qwen4GatedAddHcInjectAndNorm: input shape or dtype mismatch");
    }
    require_fp16_1d(sc, 2048, "Qwen4GatedAddHcInjectAndNorm", "next_scale");
    require_fp16_1d(nw, 8192, "Qwen4GatedAddHcInjectAndNorm", "next_weight");
    const auto out_shape = st.shape();
    const mx::Shape norm_shape{static_cast<int>(t), 8192};
    auto outs = mx::array::make_arrays(
        {out_shape, norm_shape},
        {mx::float16, mx::float16},
        std::make_shared<Qwen4GatedAddHcInjectAndNormPrim>(execution, eps),
        {std::move(st), std::move(x), std::move(y), std::move(gr), std::move(iw),
         std::move(sc), std::move(nw)});
    store_mlx_array(out_streams, std::move(outs[0]));
    store_mlx_array(out_norm, std::move(outs[1]));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_streams; (void)out_norm; (void)streams_in; (void)x_in; (void)y_in; (void)gate_raw_in;
  (void)inject_w_in; (void)next_scale_in; (void)next_weight_in; (void)eps; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_qwen4_sigmoid_mul(
    mlx_array* result,
    mlx_array x_in,
    mlx_array g_in,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4SigmoidMul");
    auto x = mx::contiguous(*static_cast<const mx::array*>(x_in.ctx), false, execution);
    auto g = mx::contiguous(*static_cast<const mx::array*>(g_in.ctx), false, execution);
    if (x.dtype() != mx::float16 || g.dtype() != mx::float16 || g.shape() != x.shape() ||
        (x.size() % 4) != 0) {
      throw std::invalid_argument(
          "Qwen4SigmoidMul: x and g must be matching-shape FP16 with size divisible by 4");
    }
    const auto out_shape = x.shape();
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<Qwen4SigmoidMulPrim>(execution),
        {std::move(x), std::move(g)});
    store_mlx_array(result, std::move(out));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)result; (void)x_in; (void)g_in; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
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
    uint32_t sort_descending,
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
        std::make_shared<Qwen4QsaIndexerPrim>(execution, params, sort_descending != 0u),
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
  (void)epsilon; (void)scale; (void)sort_descending; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_sparse_sdpa_sanitize(
    mlx_array* out_k_clean,
    mlx_array* out_v_clean,
    mlx_array* out_bad_flag,
    mlx_array q_in,
    mlx_array k_in,
    mlx_array v_in,
    mlx_array mask_in,
    float scale,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "SparseSdpaSanitize");
    auto& device = mx::metal::device(execution.device);
    (void)load_nax_copy_bytes_pso(device);
    (void)load_nax_qwen4_sparse_pipelines(device);
    auto q = mx::contiguous(*static_cast<const mx::array*>(q_in.ctx), false, execution);
    auto k = mx::contiguous(*static_cast<const mx::array*>(k_in.ctx), false, execution);
    auto v = mx::contiguous(*static_cast<const mx::array*>(v_in.ctx), false, execution);
    auto mask = mx::contiguous(*static_cast<const mx::array*>(mask_in.ctx), false, execution);
    const auto dt = q.dtype();
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || mask.ndim() != 4 ||
        (dt != mx::float32 && dt != mx::float16) || k.dtype() != dt || v.dtype() != dt ||
        mask.dtype() != dt || q.shape(0) != 1 || k.shape(0) != 1 || v.shape(0) != 1 ||
        mask.shape(0) != 1 || mask.shape(1) != 1 || k.shape() != v.shape() ||
        q.shape(2) != mask.shape(2) || k.shape(2) != mask.shape(3) ||
        q.shape(3) != k.shape(3) || q.size() == 0 || k.size() == 0 || mask.size() == 0 ||
        q.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
        k.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
        mask.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument("SparseSdpaSanitize: invalid input tensor contract");
    }
    SparseSdpaSanitizeParams params{
        static_cast<uint32_t>(q.size()),
        static_cast<uint32_t>(k.size()),
        static_cast<uint32_t>(mask.size()),
        (std::isfinite(scale) && std::fabs(scale) <= 1e4f) ? 0u : 1u,
    };
    const auto kv_shape = k.shape();
    auto outs = mx::array::make_arrays(
        {kv_shape, kv_shape, mx::Shape{1}},
        {dt, dt, mx::uint32},
        std::make_shared<SparseSdpaSanitizePrim>(execution, params),
        {std::move(q), std::move(k), std::move(v), std::move(mask)});
    store_mlx_array(out_k_clean, std::move(outs[0]));
    store_mlx_array(out_v_clean, std::move(outs[1]));
    store_mlx_array(out_bad_flag, std::move(outs[2]));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_k_clean; (void)out_v_clean; (void)out_bad_flag;
  (void)q_in; (void)k_in; (void)v_in; (void)mask_in; (void)scale; (void)stream;
  write_error(error, error_len, "Sparse SDPA Metal kernels not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_sparse_sdpa_nonfin_fixup(
    mlx_array* out_result,
    mlx_array q_in,
    mlx_array k_in,
    mlx_array v_in,
    mlx_array mask_in,
    mlx_array fast_o_in,
    mlx_array bad_flag_in,
    float scale,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "SparseSdpaNonfinFixup");
    auto& device = mx::metal::device(execution.device);
    (void)load_nax_copy_bytes_pso(device);
    (void)load_nax_qwen4_sparse_pipelines(device);
    auto q = mx::contiguous(*static_cast<const mx::array*>(q_in.ctx), false, execution);
    auto k = mx::contiguous(*static_cast<const mx::array*>(k_in.ctx), false, execution);
    auto v = mx::contiguous(*static_cast<const mx::array*>(v_in.ctx), false, execution);
    auto mask = mx::contiguous(*static_cast<const mx::array*>(mask_in.ctx), false, execution);
    auto fast_o = mx::contiguous(*static_cast<const mx::array*>(fast_o_in.ctx), false, execution);
    auto bad_flag =
        mx::contiguous(*static_cast<const mx::array*>(bad_flag_in.ctx), false, execution);
    const auto dt = q.dtype();
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || mask.ndim() != 4 ||
        fast_o.ndim() != 4 || bad_flag.ndim() != 1 || bad_flag.size() != 1 ||
        (dt != mx::float32 && dt != mx::float16) || k.dtype() != dt || v.dtype() != dt ||
        mask.dtype() != dt || fast_o.dtype() != dt ||
        bad_flag.dtype() != mx::uint32 || q.shape(0) != 1 || k.shape(0) != 1 ||
        v.shape(0) != 1 || mask.shape(0) != 1 || mask.shape(1) != 1 ||
        k.shape() != v.shape() || fast_o.shape() != q.shape() ||
        q.shape(2) != mask.shape(2) || k.shape(2) != mask.shape(3) ||
        q.shape(3) != k.shape(3) || k.shape(1) <= 0 || q.shape(1) <= 0 ||
        (q.shape(1) % k.shape(1)) != 0 || q.shape(2) <= 0 || k.shape(2) <= 0 ||
        q.shape(3) <= 0 || q.shape(3) > 512) {
      throw std::invalid_argument("SparseSdpaNonfinFixup: invalid input tensor contract");
    }
    SparseSdpaFixupParams params{
        static_cast<uint32_t>(q.shape(1)),
        static_cast<uint32_t>(k.shape(1)),
        static_cast<uint32_t>(q.shape(2)),
        static_cast<uint32_t>(k.shape(2)),
        static_cast<uint32_t>(q.shape(3)),
        scale,
    };
    const auto out_shape = fast_o.shape();
    mx::array out(
        out_shape,
        dt,
        std::make_shared<SparseSdpaFixupPrim>(execution, params),
        {std::move(q), std::move(k), std::move(v), std::move(mask), std::move(fast_o),
         std::move(bad_flag)});
    store_mlx_array(out_result, std::move(out));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_result; (void)q_in; (void)k_in; (void)v_in; (void)mask_in; (void)fast_o_in;
  (void)bad_flag_in; (void)scale; (void)stream;
  write_error(error, error_len, "Sparse SDPA Metal kernels not compiled into this build");
  return 1;
#endif
}

#ifdef ORT_MLX_HAS_METAL4_NAX
class Qwen4MhcPrePrim final : public mx::Primitive {
 public:
  Qwen4MhcPrePrim(mx::Stream stream, uint32_t prescale_mask)
      : mx::Primitive(stream),
        prescale_mask_(prescale_mask & (kMhcPrePrescaleDown | kMhcPrePrescaleUp)) {}
  const char* name() const override { return "Qwen4MhcPre"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4MhcPrePrim*>(&other);
    return rhs && prescale_mask_ == rhs->prescale_mask_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {
        mx::Shape{static_cast<int>(leading_rows(inputs[0], 8192)), 2048},
        replace_last_dim(inputs[0].shape(), 4),
    };
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4MhcPre only supports Metal GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    if (inputs.size() != 7) {
      throw std::runtime_error("Qwen4MhcPre expects 7 inputs");
    }
    const bool down_prescale = (prescale_mask_ & kMhcPrePrescaleDown) != 0u;
    const bool up_prescale = (prescale_mask_ & kMhcPrePrescaleUp) != 0u;
    if (down_prescale &&
        (inputs[5].ndim() != 1 || inputs[5].dtype() != mx::float16 || inputs[5].shape(0) != 260 ||
         !inputs[5].flags().row_contiguous)) {
      throw std::runtime_error("Qwen4MhcPre invalid c_w_down tensor contract");
    }
    const bool has_w_up_norm =
        inputs[6].ndim() == 2 && inputs[6].dtype() == mx::float16 &&
        inputs[6].shape(0) == 2 && inputs[6].shape(1) == 8192 &&
        inputs[6].flags().row_contiguous;
    const bool has_cw_up =
        has_w_up_norm ||
        (inputs[6].ndim() == 1 && inputs[6].dtype() == mx::float16 &&
         inputs[6].shape(0) == 8192 && inputs[6].flags().row_contiguous);
    if (up_prescale && !has_cw_up) {
      throw std::runtime_error("Qwen4MhcPre invalid c_w_up tensor contract");
    }
    auto& out_mixed = outputs[0];
    auto& out_inj = outputs[1];
    out_mixed.set_data(mx::allocator::malloc(out_mixed.nbytes()));
    out_inj.set_data(mx::allocator::malloc(out_inj.nbytes()));
    const size_t t = leading_rows(inputs[0], 8192);
    if (t == 0) return;

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    const auto mhc_psos = resolve_mhc_pre_psos(device, fusion_pipelines, t, prescale_mask_);
    auto* fixup_buf = get_prescale_fixup_counter_buf(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool c_hn = false, c_wd = false, c_wu = false;
    auto hn = materialize_aligned(encoder, mhc_psos.copy_bytes, inputs[0], 8, c_hn);
    auto w_down = materialize_aligned(encoder, mhc_psos.copy_bytes, inputs[1], 16, c_wd);
    auto w_up = materialize_aligned(encoder, mhc_psos.copy_bytes, inputs[3], 16, c_wu);
    if (c_hn || c_wd || c_wu) {
      encoder.barrier();
    }

    const bool m_gt_8 = t > 8u;
    const size_t m_tiles = m_gt_8 ? ((t + 15u) / 16u) : 1u;
    const size_t split_k = m_gt_8 ? 4u : 8u;
    const size_t down_threads = m_gt_8 ? 256u : 128u;

    // Small [split_k, T, 264] FP32 split-K partials (~67 KB at T=8, stays in L2 cache);
    // slot 260 carries partial ||hc_norm||_2^2 written by tile 8 when down_prescale is active.
    mx::array part_buf({static_cast<int>(split_k * t * 264u)}, mx::float32, nullptr, {});
    part_buf.set_data(mx::allocator::malloc(part_buf.nbytes()));
    encoder.add_temporary(part_buf);

    NaxMatMulParams p_down{static_cast<uint32_t>(t), 8192u, 260u, 256u};
    encoder.set_compute_pipeline_state(mhc_psos.down);
    encoder.set_input_array(hn, 0);
    encoder.set_input_array(w_down, 1);
    encoder.set_input_array(inputs[2], 2);
    encoder.set_output_array(part_buf, 3);
    encoder.set_bytes(p_down, 4);
    encoder.dispatch_threadgroups({9u, split_k, m_tiles}, {down_threads, 1u, 1u});
    encoder.barrier();

    const uint32_t up_flags =
        (down_prescale ? 1u : 0u) | ((down_prescale && has_w_up_norm) ? 2u : 0u);
    NaxMatMulParams p_up{static_cast<uint32_t>(t), up_flags, 8192u, 8u};
    encoder.set_compute_pipeline_state(mhc_psos.up);
    encoder.set_input_array(hn, 0);
    encoder.set_input_array(part_buf, 1);
    encoder.set_input_array(w_up, 2);
    encoder.set_input_array(inputs[4], 3);
    encoder.set_output_array(out_mixed, 4);
    encoder.set_output_array(out_inj, 5);
    encoder.set_bytes(p_up, 6);
    encoder.set_input_array(w_down, 7);
    encoder.set_input_array(inputs[2], 8);
    encoder.set_input_array(down_prescale ? inputs[5] : inputs[2], 9);
    encoder.set_input_array(
        (up_prescale || (down_prescale && has_w_up_norm)) ? inputs[6] : inputs[4], 10);
    encoder.set_buffer(fixup_buf, 11);
    encoder.dispatch_threadgroups({64u, m_tiles, 1u}, {256u, 1u, 1u});
  }

 private:
  uint32_t prescale_mask_;
};
#endif

extern "C" int onnxrt_mlx_qwen4_mhc_pre(
    mlx_array* out_mixed,
    mlx_array* out_inj,
    mlx_array hc_norm_in,
    mlx_array w_down_in,
    mlx_array s_down_in,
    mlx_array w_up_in,
    mlx_array s_up_in,
    uint32_t prescale_mask,
    mlx_array c_w_down_in,
    mlx_array c_w_up_in,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4MhcPre");
    auto hn = mx::contiguous(*static_cast<const mx::array*>(hc_norm_in.ctx), false, execution);
    auto wd = mx::contiguous(*static_cast<const mx::array*>(w_down_in.ctx), false, execution);
    auto sd = mx::contiguous(*static_cast<const mx::array*>(s_down_in.ctx), false, execution);
    auto wu = mx::contiguous(*static_cast<const mx::array*>(w_up_in.ctx), false, execution);
    auto su = mx::contiguous(*static_cast<const mx::array*>(s_up_in.ctx), false, execution);
    const size_t t = require_fp16_rows(hn, 8192, "Qwen4MhcPre", "hc_norm");
    require_2d(wd, mx::uint32, 260, 1024, "Qwen4MhcPre", "w_down");
    require_2d(sd, mx::float16, 260, 256, "Qwen4MhcPre", "s_down");
    require_2d(wu, mx::uint32, 8192, 32, "Qwen4MhcPre", "w_up");
    require_2d(su, mx::float16, 8192, 8, "Qwen4MhcPre", "s_up");
    prescale_mask &= kMhcPrePrescaleAll;
    if (t > 0) {
      auto& device = mx::metal::device(execution.device);
      const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
      resolve_mhc_pre_psos(device, fusion_pipelines, t, prescale_mask);
    }
    const bool down_prescale = (prescale_mask & kMhcPrePrescaleDown) != 0u;
    const bool up_prescale = (prescale_mask & kMhcPrePrescaleUp) != 0u;
    auto cw_down = resolve_optional_weight_err(
        c_w_down_in, wd, sd, 32u, down_prescale, execution, "Qwen4MhcPre");
    auto cw_up = resolve_optional_weight_err(
        c_w_up_in,
        wu,
        su,
        (down_prescale || c_w_up_in.ctx != nullptr) ? (2u | kWeightErrIncludeNormFlag) : 2u,
        up_prescale || down_prescale,
        execution,
        "Qwen4MhcPre");
    mx::Shape s0{static_cast<int>(t), 2048};
    auto s1 = replace_last_dim(hn.shape(), 4);
    auto outs = mx::array::make_arrays(
        {std::move(s0), std::move(s1)},
        {mx::float16, mx::float16},
        std::make_shared<Qwen4MhcPrePrim>(execution, prescale_mask),
        {std::move(hn),
         std::move(wd),
         std::move(sd),
         std::move(wu),
         std::move(su),
         std::move(cw_down),
         std::move(cw_up)});
    store_mlx_array(out_mixed, std::move(outs[0]));
    store_mlx_array(out_inj, std::move(outs[1]));
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_mixed; (void)out_inj; (void)hc_norm_in; (void)w_down_in; (void)s_down_in;
  (void)w_up_in; (void)s_up_in; (void)prescale_mask; (void)c_w_down_in; (void)c_w_up_in; (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

#ifdef ORT_MLX_HAS_METAL4_NAX
namespace {

// Wave 2G-3c Step 2: Single-primitive Qwen4 MoE Block (40x/forward).
// Fuses 8 ops into 1 MLX primitive & 5 Metal stages (with stage 2a/2b concurrent):
//   Stage 1 : ort_qwen4_moe_pre_nax (sh_gu + SplitSwiGLU, router, sh_gate)
//   Stage 2a: qmoe_route_and_build_tiles (T<=8) / qmoe_route (T>8)
//   Stage 2b: std_int4_ks8p (sh_dn: [T,512] -> [T,2048]) -- CONCURRENT with 2a!
//   Stage 3 : qmoe_fc1_bm8|16|32 (or smallm_fc1 if ORT_MLX_QMOE_SMALLM=1)
//   Stage 4 : qmoe_fc2_bm8|16|32 (or smallm_fc2 if ORT_MLX_QMOE_SMALLM=1)
//   Stage 5 : ort_qwen4_qmoe_reduce8_gated_inject[_and_norm]
class Qwen4MoeBlockPrim : public mx::Primitive {
 public:
  Qwen4MoeBlockPrim(mx::Stream stream, bool and_norm, float eps, uint32_t prescale_mask)
      : Primitive(stream),
        and_norm_(and_norm),
        eps_(eps),
        prescale_mask_(prescale_mask & kMoeBlockPrescaleAll) {}

  const char* name() const override {
    return and_norm_ ? "OrtQwen4MoeBlockAndNorm" : "OrtQwen4MoeBlock";
  }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4MoeBlockPrim*>(&other);
    return rhs && and_norm_ == rhs->and_norm_ && eps_ == rhs->eps_ &&
           prescale_mask_ == rhs->prescale_mask_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    if (and_norm_) {
      return {
          inputs[1].shape(),
          mx::Shape{static_cast<int>(leading_rows(inputs[1], 8192)), 8192},
      };
    }
    return {inputs[1].shape()};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Qwen4MoeBlockPrim is GPU-only");
  }

  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override {
    // Inputs:
    //  [0]  x          [.., 2048]  f16
    //  [1]  streams    [.., 8192]  f16
    //  [2]  inject_w   [.., 4]     f16
    //  [3]  sh_gu_w    [1024, 256] u32
    //  [4]  sh_gu_s    [1024, 64]  f16
    //  [5]  sh_dn_w    [2048, 64]  u32
    //  [6]  sh_dn_s    [2048, 16]  f16
    //  [7]  sh_gate_w  [1, 256]    u32
    //  [8]  sh_gate_s  [1, 64]     f16
    //  [9]  router_w   [256, 256]  u32
    //  [10] router_s   [256, 64]   f16
    //  [11] fc1_w      [256,1024,256] u32
    //  [12] fc1_s      [256,1024,64]  f16
    //  [13] fc2_w      [256,2048,64]  u32
    //  [14] fc2_s      [256,2048,16]  f16
    //  [15] sh_gu_cw   [1024]         f16 (or dummy when pre_prescale=false)
    //  [16] router_cw  [256]          f16 (or dummy when pre_prescale=false)
    //  [17] sh_dn_cw   [2048]         f16 (or dummy when sh_dn_prescale=false)
    //  [18] fc1_cw     [256, 1024]    f16 (or dummy when fc1_prescale=false)
    //  [19] fc2_cw     [256, 2048]    f16 (or dummy when fc2_prescale=false)
    //  if and_norm_:
    //  [20] next_scale  [2048]        f16
    //  [21] next_weight [8192]        f16
    const size_t expected_inputs = and_norm_ ? 22u : 20u;
    if (inputs.size() != expected_inputs) {
      throw std::runtime_error("Qwen4MoeBlockPrim unexpected input count");
    }
    const auto& x = inputs[0];
    const auto& streams = inputs[1];
    const auto& inject_w = inputs[2];
    const auto& sh_gu_w = inputs[3];
    const auto& sh_gu_s = inputs[4];
    const auto& sh_dn_w = inputs[5];
    const auto& sh_dn_s = inputs[6];
    const auto& sh_gate_w = inputs[7];
    const auto& sh_gate_s = inputs[8];
    const auto& router_w = inputs[9];
    const auto& router_s = inputs[10];
    const auto& fc1_w = inputs[11];
    const auto& fc1_s = inputs[12];
    const auto& fc2_w = inputs[13];
    const auto& fc2_s = inputs[14];
    const auto& sh_gu_cw = inputs[15];
    const auto& sh_dn_cw = inputs[17];
    const auto& fc1_cw = inputs[18];
    const auto& fc2_cw = inputs[19];

    const bool pre_prescale = (prescale_mask_ & kMoeBlockPrescalePre) != 0u;
    const bool sh_dn_prescale = (prescale_mask_ & kMoeBlockPrescaleShDn) != 0u;
    const bool fc1_prescale = (prescale_mask_ & kMoeBlockPrescaleFc1) != 0u;
    const bool fc2_prescale = (prescale_mask_ & kMoeBlockPrescaleFc2) != 0u;
    if (pre_prescale &&
        (sh_gu_cw.ndim() != 1 || sh_gu_cw.dtype() != mx::float16 || sh_gu_cw.shape(0) != 1024 ||
         !sh_gu_cw.flags().row_contiguous)) {
      throw std::runtime_error("Qwen4MoeBlockPrim invalid pre c_w tensor contract");
    }
    if (sh_dn_prescale &&
        (sh_dn_cw.ndim() != 1 || sh_dn_cw.dtype() != mx::float16 || sh_dn_cw.shape(0) != 2048 ||
         !sh_dn_cw.flags().row_contiguous)) {
      throw std::runtime_error("Qwen4MoeBlockPrim invalid sh_dn_cw tensor contract");
    }
    if (fc1_prescale &&
        (fc1_cw.ndim() != 2 || fc1_cw.dtype() != mx::float16 || fc1_cw.shape(0) != 256 ||
         fc1_cw.shape(1) != 1024 || !fc1_cw.flags().row_contiguous)) {
      throw std::runtime_error("Qwen4MoeBlockPrim invalid fc1_cw tensor contract");
    }
    if (fc2_prescale &&
        (fc2_cw.ndim() != 2 || fc2_cw.dtype() != mx::float16 || fc2_cw.shape(0) != 256 ||
         fc2_cw.shape(1) != 2048 || !fc2_cw.flags().row_contiguous)) {
      throw std::runtime_error("Qwen4MoeBlockPrim invalid fc2_cw tensor contract");
    }

    auto& out_streams = outputs[0];
    out_streams.set_data(mx::allocator::malloc(out_streams.nbytes()));
    if (and_norm_) {
      outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
    }

    const int64_t t = static_cast<int64_t>(x.size()) / 2048;
    if (t == 0) {
      return;
    }

    const uint32_t tu = static_cast<uint32_t>(t);
    const uint32_t routes = tu * 8u;
    const uint32_t bm = (tu <= 8u) ? 8u : ((tu <= 16u) ? 16u : 32u);
    const uint32_t max_tiles =
        (tu <= bm) ? routes : (std::min<uint32_t>(256u, routes) + routes / bm);

    const NaxQwen4QMoEParams qparams{tu, max_tiles, bm, 0u};
    const NaxMatMulParams dn_params{tu, 512u, 2048u, 16u};
    const bool use_smallm = qmoe_use_smallm();

    const auto& s = stream();
    auto& device = mx::metal::device(s.device);
    const auto& pipelines = load_nax_matmul_pipelines(device);
    const auto& qmoe_pipelines = load_nax_qmoe_pipelines(device);
    const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
    const auto moe_psos = resolve_moe_block_psos(
        device, pipelines, qmoe_pipelines, fusion_pipelines, tu, use_smallm, prescale_mask_);
    // When pre_prescale is active, moe_pre_nax's sh_gate TG (tgid.x == 24) writes x_norm_out
    // for qmoe_fc1 inside the existing Stage 1 dispatch (zero extra dispatches/barriers).
    // Only when !pre_prescale && need_fc1_x_norm do we run row_norm2 concurrently with Stage 2a.
    const bool need_fc1_x_norm = !(tu <= 8u && use_smallm) && fc1_prescale;
    const bool need_x_norm_buf = pre_prescale || need_fc1_x_norm;
    const bool need_fallback_x_norm = !pre_prescale && need_fc1_x_norm;
    MTL::ComputePipelineState* norm_pso =
        need_fallback_x_norm ? load_nax_row_norm2_pso(device) : nullptr;
    auto* fixup_buf = get_prescale_fixup_counter_buf(device);
    auto& encoder = mx::metal::get_command_encoder(s);

    bool copied = false;
    mx::array x_al = materialize_aligned(encoder, pipelines, x, 16, copied);
    mx::array streams_al = materialize_aligned(encoder, pipelines, streams, 8, copied);
    mx::array sh_gu_w_al = materialize_aligned(encoder, pipelines, sh_gu_w, 16, copied);
    mx::array sh_dn_w_al = materialize_aligned(encoder, pipelines, sh_dn_w, 16, copied);
    mx::array router_w_al = materialize_aligned(encoder, pipelines, router_w, 16, copied);
    mx::array fc1_w_al = materialize_aligned(encoder, pipelines, fc1_w, 16, copied);
    mx::array fc2_w_al = materialize_aligned(encoder, pipelines, fc2_w, 16, copied);
    mx::array next_scale_al = and_norm_
        ? materialize_aligned(encoder, pipelines, inputs[20], 8, copied)
        : x_al;
    mx::array next_weight_al = and_norm_
        ? materialize_aligned(encoder, pipelines, inputs[21], 8, copied)
        : x_al;
    if (copied) {
      encoder.barrier();
    }

    if (tu <= 8u) {
      // Single packed 256-byte-aligned scratch buffer for all intermediates:
      // sh_act [T,512], router_out [T,256], gate_raw [T], sh_out [T,2048],
      // route_exp [routes], tile_cnt [1], tile_meta [max_tiles,4],
      // sorted_tok/slot/gate [routes], a2 [routes,512], c2 [routes,2048].
      auto align256 = [](int64_t n) -> int64_t { return (n + 255) & ~int64_t(255); };
      int64_t off = 0;
      const int64_t off_sh_act = off;
      off = align256(off + t * 512 * 2);
      const int64_t off_router_out = off;
      off = align256(off + t * 256 * 2);
      const int64_t off_gate_raw = off;
      off = align256(off + t * 2);
      const int64_t off_sh_out = off;
      off = align256(off + t * 2048 * 2);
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
      const int64_t off_x_norm = off;
      if (need_x_norm_buf) {
        off = align256(off + t * 4);
      }

      mx::array scratch({static_cast<int>(off)}, mx::uint8, nullptr, {});
      scratch.set_data(mx::allocator::malloc(scratch.nbytes()));
      encoder.add_temporary(scratch);

      // Stage 1: sh_gu+SwiGLU + router + sh_gate [+ x_norm_out when pre_prescale] (1 dispatch, 25 TGs)
      encoder.set_compute_pipeline_state(moe_psos.pre);
      encoder.set_input_array(x_al, 0);
      encoder.set_input_array(sh_gu_w_al, 1);
      encoder.set_input_array(sh_gu_s, 2);
      encoder.set_input_array(router_w_al, 3);
      encoder.set_input_array(router_s, 4);
      encoder.set_input_array(sh_gate_w, 5);
      encoder.set_input_array(sh_gate_s, 6);
      encoder.set_output_array(scratch, 7, off_sh_act);
      encoder.set_output_array(scratch, 8, off_router_out);
      encoder.set_output_array(scratch, 9, off_gate_raw);
      encoder.set_bytes(tu, 10);
      encoder.set_input_array(pre_prescale ? sh_gu_cw : sh_gu_s, 11);
      encoder.set_input_array(router_s, 12);
      encoder.set_buffer(fixup_buf, 13);
      if (pre_prescale) {
        encoder.set_output_array(scratch, 14, off_x_norm);
      } else {
        encoder.set_output_array(scratch, 14, off_gate_raw);
      }
      encoder.dispatch_threadgroups({25, 1, 1}, {256, 1, 1});
      encoder.barrier();

      // Stage 2a: Fused top-8 routing + tile builder (1 TG), concurrent with fallback x_norm
      // in the rare !pre_prescale && need_fc1_x_norm case (0 extra barriers).
      {
        auto concurrent = encoder.start_concurrent();
        encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_route_and_build_tiles);
        encoder.set_input_array(scratch, 0, off_router_out);
        encoder.set_output_array(scratch, 1, off_route_exp);
        encoder.set_output_array(scratch, 2, off_tile_cnt);
        encoder.set_output_array(scratch, 3, off_tile_meta);
        encoder.set_output_array(scratch, 4, off_sorted_tok);
        encoder.set_output_array(scratch, 5, off_sorted_slot);
        encoder.set_output_array(scratch, 6, off_sorted_gate);
        encoder.set_bytes(qparams, 7);
        encoder.dispatch_threadgroups({1, 1, 1}, {256, 1, 1});
        if (need_fallback_x_norm) {
          dispatch_row_norm2(encoder, norm_pso, x_al, 0, scratch, off_x_norm, tu, 2048u);
        }
      }
      encoder.barrier();

      // Stage 2b & Stage 3 CONCURRENT (sh_dn writes sh_out, fc1 writes a2 — disjoint subranges
      // of `scratch`). Use `start_concurrent()` so MLX's buffer-level hazard tracker does not
      // serialize them on the shared `scratch` MTLBuffer; the explicit barrier afterward covers
      // both outputs before Stage 4/5.
      {
        auto concurrent = encoder.start_concurrent();

        // 2b: Shared expert down projection [T, 512] @ [2048, 512]^T -> sh_out [T, 2048] (64 TGs)
        encoder.set_compute_pipeline_state(moe_psos.sh_dn);
        encoder.set_input_array(scratch, 0, off_sh_act);
        encoder.set_input_array(sh_dn_w_al, 1);
        encoder.set_input_array(sh_dn_s, 2);
        encoder.set_output_array(scratch, 3, off_sh_out);
        encoder.set_bytes(dn_params, 4);
        encoder.set_input_array(sh_dn_prescale ? sh_dn_cw : sh_dn_s, 5);
        encoder.set_buffer(fixup_buf, 6);
        encoder.dispatch_threadgroups({64, 1, 1}, {256, 1, 1});

        // Stage 3: QMoE FC1 + SwiGLU
        if (use_smallm) {
          encoder.set_compute_pipeline_state(moe_psos.fc1);
          encoder.set_input_array(x_al, 0);
          encoder.set_input_array(fc1_w_al, 1);
          encoder.set_input_array(fc1_s, 2);
          encoder.set_input_array(scratch, 3, off_tile_cnt);
          encoder.set_input_array(scratch, 4, off_tile_meta);
          encoder.set_input_array(scratch, 5, off_sorted_tok);
          encoder.set_output_array(scratch, 6, off_a2);
          encoder.dispatch_threadgroups({64, static_cast<size_t>(max_tiles), 1}, {128, 1, 1});
        } else {
          encoder.set_compute_pipeline_state(moe_psos.fc1);
          encoder.set_input_array(x_al, 0);
          encoder.set_input_array(fc1_w_al, 1);
          encoder.set_input_array(fc1_s, 2);
          encoder.set_input_array(scratch, 3, off_tile_cnt);
          encoder.set_input_array(scratch, 4, off_tile_meta);
          encoder.set_input_array(scratch, 5, off_sorted_tok);
          encoder.set_output_array(scratch, 6, off_a2);
          encoder.set_input_array(fc1_prescale ? fc1_cw : fc1_s, 7);
          encoder.set_buffer(fixup_buf, 8);
          if (need_fc1_x_norm) {
            encoder.set_input_array(scratch, 9, off_x_norm);
          } else {
            encoder.set_input_array(x_al, 9);
          }
          encoder.dispatch_threadgroups({32, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
        }
      }
      encoder.barrier();

      // Stage 4: QMoE FC2 + weighted scatter (a2 norm2 computed in-kernel).
      if (use_smallm) {
        encoder.set_compute_pipeline_state(moe_psos.fc2);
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
        encoder.set_compute_pipeline_state(moe_psos.fc2);
        encoder.set_input_array(scratch, 0, off_a2);
        encoder.set_input_array(fc2_w_al, 1);
        encoder.set_input_array(fc2_s, 2);
        encoder.set_input_array(scratch, 3, off_tile_cnt);
        encoder.set_input_array(scratch, 4, off_tile_meta);
        encoder.set_input_array(scratch, 5, off_sorted_slot);
        encoder.set_input_array(scratch, 6, off_sorted_gate);
        encoder.set_output_array(scratch, 7, off_c2);
        encoder.set_input_array(fc2_prescale ? fc2_cw : fc2_s, 8);
        encoder.set_buffer(fixup_buf, 9);
        encoder.dispatch_threadgroups({64, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
        encoder.barrier();
      }

      // Stage 5: Fused reduce8 + gated_add + hc_inject [+ next-layer RMSNorm]
      if (and_norm_) {
        const Qwen4HcNormParams np{tu, eps_};
        encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_qmoe_reduce8_gated_inject_and_norm);
        encoder.set_input_array(streams_al, 0);
        encoder.set_input_array(scratch, 1, off_route_exp);
        encoder.set_input_array(scratch, 2, off_c2);
        encoder.set_input_array(scratch, 3, off_sh_out);
        encoder.set_input_array(scratch, 4, off_gate_raw);
        encoder.set_input_array(inject_w, 5);
        encoder.set_input_array(next_scale_al, 6);
        encoder.set_input_array(next_weight_al, 7);
        encoder.set_output_array(out_streams, 8);
        encoder.set_output_array(outputs[1], 9);
        encoder.set_bytes(np, 10);
        encoder.dispatch_threadgroups({4, static_cast<size_t>(t), 1}, {256, 1, 1});
      } else {
        encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_qmoe_reduce8_gated_inject);
        encoder.set_input_array(streams_al, 0);
        encoder.set_input_array(scratch, 1, off_route_exp);
        encoder.set_input_array(scratch, 2, off_c2);
        encoder.set_input_array(scratch, 3, off_sh_out);
        encoder.set_input_array(scratch, 4, off_gate_raw);
        encoder.set_input_array(inject_w, 5);
        encoder.set_output_array(out_streams, 6);
        encoder.set_bytes(tu, 7);
        encoder.dispatch_threadgroups({4, static_cast<size_t>(t), 1}, {256, 1, 1});
      }
      return;
    }

    // T > 8 (prefill / wider batches): separate temporaries + m16 pre/down + bm16/bm32 QMoE.
    auto make_tmp = [&](mx::Shape shape, mx::Dtype dt) {
      mx::array arr(std::move(shape), dt, nullptr, {});
      arr.set_data(mx::allocator::malloc(arr.nbytes()));
      encoder.add_temporary(arr);
      return arr;
    };
    const int ti = static_cast<int>(t);
    const int ri = static_cast<int>(routes);
    const int mti = static_cast<int>(max_tiles);
    const size_t m_tiles = (static_cast<size_t>(t) + 15u) / 16u;

    mx::array sh_act = make_tmp({ti, 512}, mx::float16);
    mx::array router_out = make_tmp({ti, 256}, mx::float16);
    mx::array gate_raw = make_tmp({ti}, mx::float16);
    mx::array sh_out = make_tmp({ti, 2048}, mx::float16);
    mx::array route_expert = make_tmp({ri}, mx::int32);
    mx::array route_gate = make_tmp({ri}, mx::float16);
    mx::array tile_count = make_tmp({1}, mx::uint32);
    mx::array tile_meta = make_tmp({mti, 4}, mx::uint32);
    mx::array sorted_token = make_tmp({ri}, mx::uint32);
    mx::array sorted_slot = make_tmp({ri}, mx::uint32);
    mx::array sorted_gate = make_tmp({ri}, mx::float16);
    mx::array a2 = make_tmp({ri, 512}, mx::float16);
    mx::array c2 = make_tmp({ri, 2048}, mx::float16);
    mx::array x_norm = need_x_norm_buf ? make_tmp({ti}, mx::float32) : gate_raw;

    // Stage 1: sh_gu+SwiGLU + router + sh_gate [+ x_norm_out when pre_prescale] (m16)
    encoder.set_compute_pipeline_state(moe_psos.pre);
    encoder.set_input_array(x_al, 0);
    encoder.set_input_array(sh_gu_w_al, 1);
    encoder.set_input_array(sh_gu_s, 2);
    encoder.set_input_array(router_w_al, 3);
    encoder.set_input_array(router_s, 4);
    encoder.set_input_array(sh_gate_w, 5);
    encoder.set_input_array(sh_gate_s, 6);
    encoder.set_output_array(sh_act, 7);
    encoder.set_output_array(router_out, 8);
    encoder.set_output_array(gate_raw, 9);
    encoder.set_bytes(tu, 10);
    encoder.set_input_array(pre_prescale ? sh_gu_cw : sh_gu_s, 11);
    encoder.set_input_array(router_s, 12);
    encoder.set_buffer(fixup_buf, 13);
    encoder.set_output_array(x_norm, 14);
    encoder.dispatch_threadgroups({25, m_tiles, 1}, {256, 1, 1});
    encoder.barrier();

    // Stage 2a: qmoe_route (concurrent with fallback x_norm if !pre_prescale && fc1_prescale)
    encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_route);
    encoder.set_input_array(router_out, 0);
    encoder.set_output_array(route_expert, 1);
    encoder.set_output_array(route_gate, 2);
    encoder.dispatch_threadgroups({1, static_cast<size_t>(t), 1}, {32, 1, 1});
    if (need_fallback_x_norm) {
      dispatch_row_norm2(encoder, norm_pso, x_al, 0, x_norm, 0, tu, 2048u);
    }
    encoder.barrier();

    // Stage 2b & 2c CONCURRENT: qmoe_build_tiles + sh_dn (std_int4_ks8p_m16)
    encoder.set_compute_pipeline_state(qmoe_pipelines.qmoe_build_tiles);
    encoder.set_input_array(route_expert, 0);
    encoder.set_input_array(route_gate, 1);
    encoder.set_output_array(tile_count, 2);
    encoder.set_output_array(tile_meta, 3);
    encoder.set_output_array(sorted_token, 4);
    encoder.set_output_array(sorted_slot, 5);
    encoder.set_output_array(sorted_gate, 6);
    encoder.set_bytes(qparams, 7);
    encoder.dispatch_threadgroups({1, 1, 1}, {256, 1, 1});

    encoder.set_compute_pipeline_state(moe_psos.sh_dn);
    encoder.set_input_array(sh_act, 0);
    encoder.set_input_array(sh_dn_w_al, 1);
    encoder.set_input_array(sh_dn_s, 2);
    encoder.set_output_array(sh_out, 3);
    encoder.set_bytes(dn_params, 4);
    encoder.set_input_array(sh_dn_prescale ? sh_dn_cw : sh_dn_s, 5);
    encoder.set_buffer(fixup_buf, 6);
    encoder.dispatch_threadgroups({64, m_tiles, 1}, {256, 1, 1});
    encoder.barrier();

    // Stage 3: Grouped NAX FC1 + fused SwiGLU
    encoder.set_compute_pipeline_state(moe_psos.fc1);
    encoder.set_input_array(x_al, 0);
    encoder.set_input_array(fc1_w_al, 1);
    encoder.set_input_array(fc1_s, 2);
    encoder.set_input_array(tile_count, 3);
    encoder.set_input_array(tile_meta, 4);
    encoder.set_input_array(sorted_token, 5);
    encoder.set_output_array(a2, 6);
    encoder.set_input_array(fc1_prescale ? fc1_cw : fc1_s, 7);
    encoder.set_buffer(fixup_buf, 8);
    encoder.set_input_array(x_norm, 9);
    encoder.dispatch_threadgroups({32, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
    encoder.barrier();

    // Stage 4: Grouped NAX FC2 + weighted scatter (a2 norm2 computed in-kernel).
    encoder.set_compute_pipeline_state(moe_psos.fc2);
    encoder.set_input_array(a2, 0);
    encoder.set_input_array(fc2_w_al, 1);
    encoder.set_input_array(fc2_s, 2);
    encoder.set_input_array(tile_count, 3);
    encoder.set_input_array(tile_meta, 4);
    encoder.set_input_array(sorted_slot, 5);
    encoder.set_input_array(sorted_gate, 6);
    encoder.set_output_array(c2, 7);
    encoder.set_input_array(fc2_prescale ? fc2_cw : fc2_s, 8);
    encoder.set_buffer(fixup_buf, 9);
    encoder.dispatch_threadgroups({64, static_cast<size_t>(max_tiles), 1}, {256, 1, 1});
    encoder.barrier();

    // Stage 5: Fused reduce8 + gated_add + hc_inject [+ next-layer RMSNorm]
    if (and_norm_) {
      const Qwen4HcNormParams np{tu, eps_};
      encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_qmoe_reduce8_gated_inject_and_norm);
      encoder.set_input_array(streams_al, 0);
      encoder.set_input_array(route_expert, 1);
      encoder.set_input_array(c2, 2);
      encoder.set_input_array(sh_out, 3);
      encoder.set_input_array(gate_raw, 4);
      encoder.set_input_array(inject_w, 5);
      encoder.set_input_array(next_scale_al, 6);
      encoder.set_input_array(next_weight_al, 7);
      encoder.set_output_array(out_streams, 8);
      encoder.set_output_array(outputs[1], 9);
      encoder.set_bytes(np, 10);
      encoder.dispatch_threadgroups({4, static_cast<size_t>(t), 1}, {256, 1, 1});
    } else {
      encoder.set_compute_pipeline_state(fusion_pipelines.qwen4_qmoe_reduce8_gated_inject);
      encoder.set_input_array(streams_al, 0);
      encoder.set_input_array(route_expert, 1);
      encoder.set_input_array(c2, 2);
      encoder.set_input_array(sh_out, 3);
      encoder.set_input_array(gate_raw, 4);
      encoder.set_input_array(inject_w, 5);
      encoder.set_output_array(out_streams, 6);
      encoder.set_bytes(tu, 7);
      encoder.dispatch_threadgroups({4, static_cast<size_t>(t), 1}, {256, 1, 1});
    }
  }

 private:
  bool and_norm_;
  float eps_;
  uint32_t prescale_mask_;
};

}  // namespace
#endif  // ORT_MLX_HAS_METAL4_NAX

extern "C" int onnxrt_mlx_qwen4_moe_block(
    mlx_array* out_streams,
    mlx_array* out_norm,
    mlx_array x_in,
    mlx_array streams_in,
    mlx_array inject_w_in,
    mlx_array sh_gu_w_in,
    mlx_array sh_gu_s_in,
    mlx_array sh_dn_w_in,
    mlx_array sh_dn_s_in,
    mlx_array sh_gate_w_in,
    mlx_array sh_gate_s_in,
    mlx_array router_w_in,
    mlx_array router_s_in,
    mlx_array fc1_w_in,
    mlx_array fc1_s_in,
    mlx_array fc2_w_in,
    mlx_array fc2_s_in,
    mlx_array next_scale_in,
    mlx_array next_weight_in,
    int and_norm,
    float eps,
    uint32_t prescale_mask,
    mlx_array sh_gu_cw_in,
    mlx_array router_cw_in,
    mlx_array sh_dn_cw_in,
    mlx_array fc1_cw_in,
    mlx_array fc2_cw_in,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    require_gpu_stream(execution, "Qwen4MoeBlock");
    auto to_contig = [&](mlx_array a) {
      return mx::contiguous(*static_cast<const mx::array*>(a.ctx), false, execution);
    };
    mx::array x = to_contig(x_in);
    mx::array streams = to_contig(streams_in);
    mx::array inject_w = to_contig(inject_w_in);
    mx::array sh_gu_w = to_contig(sh_gu_w_in);
    mx::array sh_gu_s = to_contig(sh_gu_s_in);
    mx::array sh_dn_w = to_contig(sh_dn_w_in);
    mx::array sh_dn_s = to_contig(sh_dn_s_in);
    mx::array sh_gate_w = to_contig(sh_gate_w_in);
    mx::array sh_gate_s = to_contig(sh_gate_s_in);
    mx::array router_w = to_contig(router_w_in);
    mx::array router_s = to_contig(router_s_in);
    mx::array fc1_w = to_contig(fc1_w_in);
    mx::array fc1_s = to_contig(fc1_s_in);
    mx::array fc2_w = to_contig(fc2_w_in);
    mx::array fc2_s = to_contig(fc2_s_in);

    const size_t t = require_fp16_rows(x, 2048, "Qwen4MoeBlock", "x");
    if (require_fp16_rows(streams, 8192, "Qwen4MoeBlock", "streams") != t ||
        require_fp16_rows(inject_w, 4, "Qwen4MoeBlock", "inject_w") != t) {
      throw std::invalid_argument("Qwen4MoeBlock: leading token count mismatch");
    }
    require_2d(sh_gu_w, mx::uint32, 1024, 256, "Qwen4MoeBlock", "sh_gu_w");
    require_2d(sh_gu_s, mx::float16, 1024, 64, "Qwen4MoeBlock", "sh_gu_s");
    require_2d(sh_dn_w, mx::uint32, 2048, 64, "Qwen4MoeBlock", "sh_dn_w");
    require_2d(sh_dn_s, mx::float16, 2048, 16, "Qwen4MoeBlock", "sh_dn_s");
    require_2d(sh_gate_w, mx::uint32, 1, 256, "Qwen4MoeBlock", "sh_gate_w");
    require_2d(sh_gate_s, mx::float16, 1, 64, "Qwen4MoeBlock", "sh_gate_s");
    require_2d(router_w, mx::uint32, 256, 256, "Qwen4MoeBlock", "router_w");
    require_2d(router_s, mx::float16, 256, 64, "Qwen4MoeBlock", "router_s");
    require_3d(fc1_w, mx::uint32, 256, 1024, 256, "Qwen4MoeBlock", "fc1_w");
    require_3d(fc1_s, mx::float16, 256, 1024, 64, "Qwen4MoeBlock", "fc1_s");
    require_3d(fc2_w, mx::uint32, 256, 2048, 64, "Qwen4MoeBlock", "fc2_w");
    require_3d(fc2_s, mx::float16, 256, 2048, 16, "Qwen4MoeBlock", "fc2_s");
    if (t > 0) {
      auto& device = mx::metal::device(execution.device);
      const auto& pipelines = load_nax_matmul_pipelines(device);
      const auto& qmoe_pipelines = load_nax_qmoe_pipelines(device);
      const auto& fusion_pipelines = load_nax_qwen4_fusion_pipelines(device);
      resolve_moe_block_psos(
          device,
          pipelines,
          qmoe_pipelines,
          fusion_pipelines,
          static_cast<uint32_t>(t),
          qmoe_use_smallm(),
          prescale_mask);
    }

    const bool pre_prescale = (prescale_mask & kMoeBlockPrescalePre) != 0u;
    const bool sh_dn_prescale = (prescale_mask & kMoeBlockPrescaleShDn) != 0u;
    const bool fc1_prescale = (prescale_mask & kMoeBlockPrescaleFc1) != 0u;
    const bool fc2_prescale = (prescale_mask & kMoeBlockPrescaleFc2) != 0u;
    auto sh_gu_cw = resolve_optional_weight_err(
        sh_gu_cw_in, sh_gu_w, sh_gu_s, 8u, pre_prescale, execution, "Qwen4MoeBlock");
    (void)router_cw_in;
    auto router_cw = router_s;
    auto sh_dn_cw = resolve_optional_weight_err(
        sh_dn_cw_in, sh_dn_w, sh_dn_s, 8u, sh_dn_prescale, execution, "Qwen4MoeBlock");
    auto fc1_cw = resolve_optional_weight_err(
        fc1_cw_in, fc1_w, fc1_s, 8u, fc1_prescale, execution, "Qwen4MoeBlock");
    auto fc2_cw = resolve_optional_weight_err(
        fc2_cw_in, fc2_w, fc2_s, 8u, fc2_prescale, execution, "Qwen4MoeBlock");

    std::vector<mx::array> prim_inputs = {
        std::move(x), std::move(streams), std::move(inject_w),
        std::move(sh_gu_w), std::move(sh_gu_s),
        std::move(sh_dn_w), std::move(sh_dn_s),
        std::move(sh_gate_w), std::move(sh_gate_s),
        std::move(router_w), std::move(router_s),
        std::move(fc1_w), std::move(fc1_s),
        std::move(fc2_w), std::move(fc2_s),
        std::move(sh_gu_cw), std::move(router_cw), std::move(sh_dn_cw),
        std::move(fc1_cw), std::move(fc2_cw),
    };
    const mx::Shape out_shape = prim_inputs[1].shape();
    if (and_norm != 0) {
      mx::array ns = to_contig(next_scale_in);
      mx::array nw = to_contig(next_weight_in);
      require_fp16_1d(ns, 2048, "Qwen4MoeBlockAndNorm", "next_scale");
      require_fp16_1d(nw, 8192, "Qwen4MoeBlockAndNorm", "next_weight");
      prim_inputs.push_back(std::move(ns));
      prim_inputs.push_back(std::move(nw));
      const mx::Shape norm_shape{static_cast<int>(t), 8192};
      auto outs = mx::array::make_arrays(
          {out_shape, norm_shape},
          {mx::float16, mx::float16},
          std::make_shared<Qwen4MoeBlockPrim>(execution, true, eps, prescale_mask),
          std::move(prim_inputs));
      store_mlx_array(out_streams, std::move(outs[0]));
      store_mlx_array(out_norm, std::move(outs[1]));
    } else {
      auto outs = mx::array::make_arrays(
          {out_shape},
          {mx::float16},
          std::make_shared<Qwen4MoeBlockPrim>(execution, false, eps, prescale_mask),
          std::move(prim_inputs));
      store_mlx_array(out_streams, std::move(outs[0]));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_streams; (void)out_norm; (void)x_in; (void)streams_in; (void)inject_w_in;
  (void)sh_gu_w_in; (void)sh_gu_s_in; (void)sh_dn_w_in; (void)sh_dn_s_in;
  (void)sh_gate_w_in; (void)sh_gate_s_in; (void)router_w_in; (void)router_s_in;
  (void)fc1_w_in; (void)fc1_s_in; (void)fc2_w_in; (void)fc2_s_in;
  (void)next_scale_in; (void)next_weight_in; (void)and_norm; (void)eps; (void)prescale_mask;
  (void)sh_gu_cw_in; (void)router_cw_in; (void)sh_dn_cw_in; (void)fc1_cw_in; (void)fc2_cw_in;
  (void)stream;
  write_error(error, error_len, "Qwen4 fused Metal kernels not compiled into this build");
  return 1;
#endif
}

