// Metal 4.0 NAX (Neural Accelerator) INT8 paged-KV attention primitives.
//
// Compiles cleanly on both Metal 4.0 SDKs (ORT_MLX_HAS_METAL4_NAX defined by build.rs)
// and older macOS SDKs (where onnxrt_mlx_supports_metal4_nax returns 0 and callers use
// the Metal 3.x paged_attention_int8_{gather,decode}.metal paths).

#include "nax_support.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/c/array.h>
#include <mlx/c/stream.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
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

#ifdef ORT_MLX_HAS_METAL4_NAX

constexpr int kQueryHeads = 24;
constexpr int kKvHeads = 4;
constexpr int kHeadDim = 256;
constexpr int kBlockSize = 256;
constexpr int kMaxDecodeQueries = 8;
constexpr int kMaxDecodePartitions = 64;
constexpr float kLog2E = 1.4426950408889634f;

constexpr unsigned char kNaxMetallib[] = {
#include "int8_paged_nax.inc"
};

struct Int8DecodeNaxParams {
  int nq;
  int table_width;
  int partitions;
  int scatter_inplace;
  int conditional_overlay;
  float scale;
  int record_pv_stats;
};

struct Int8PrefillNaxParams {
  int nq;
  int nq_pad;
  int table_width;
  int scatter_inplace;
  int conditional_overlay;
  float scale;
  int record_pv_stats;
};

struct Int8DecodeNaxFastParams {
  int nq;
  int table_width;
  int partitions;
  int scatter_inplace;
  float scale;
  float scale_log2e;
  int record_fast_stats;
};

struct Int8PrefillNaxFastParams {
  int nq;
  int nq_pad;
  int table_width;
  int scatter_inplace;
  float scale;
  float scale_log2e;
  int record_fast_stats;
};

struct NaxPipelines {
  MTL::ComputePipelineState* copy_bytes = nullptr;
  MTL::ComputePipelineState* scatter_kv = nullptr;
  MTL::ComputePipelineState* dec_prescale_q = nullptr;
  MTL::ComputePipelineState* dec_nax = nullptr;
  MTL::ComputePipelineState* dec_reduce = nullptr;
  MTL::ComputePipelineState* dec_exact_df = nullptr;
  MTL::ComputePipelineState* dec_reduce_exact_df = nullptr;
  MTL::ComputePipelineState* pref_prescale_q = nullptr;
  MTL::ComputePipelineState* pref_nax = nullptr;
  MTL::ComputePipelineState* pref_exact_df = nullptr;
};

struct NaxFastPipelines {
  MTL::ComputePipelineState* dec_prescale_q_fast = nullptr;
  MTL::ComputePipelineState* dec_nax_fast = nullptr;
  MTL::ComputePipelineState* dec_reduce_fast = nullptr;
  MTL::ComputePipelineState* pref_prescale_q_fast = nullptr;
  MTL::ComputePipelineState* pref_nax_fast = nullptr;
  bool valid = false;
};

MTL::Library* load_nax_library(mx::metal::Device& device) {
  static const auto library = [&device] {
    auto data = dispatch_data_create(
        kNaxMetallib, sizeof(kNaxMetallib), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NS::Error* error = nullptr;
    auto lib = NS::TransferPtr(device.mtl_device()->newLibrary(data, &error));
    dispatch_release(data);
    if (!lib) {
      throw std::runtime_error(
          error ? error->localizedDescription()->utf8String()
                : "Failed to load INT8 NAX paged attention Metal 4.0 library");
    }
    return lib;
  }();
  return library.get();
}

const NaxPipelines& load_nax_pipelines(mx::metal::Device& device) {
  static const NaxPipelines pipelines = [&device] {
    auto* library = load_nax_library(device);
    NaxPipelines p;
    p.copy_bytes = device.get_kernel("ort_mlx_copy_bytes", library);
    p.scatter_kv = device.get_kernel("ort_mlx_int8_scatter_kv", library);
    p.dec_prescale_q = device.get_kernel("ort_mlx_int8_dec_prescale_q", library);
    p.dec_nax = device.get_kernel("ort_mlx_int8_dec_nax_8sg_128", library);
    p.dec_reduce = device.get_kernel("ort_mlx_int8_dec_reduce_any", library);
    p.dec_exact_df = device.get_kernel("ort_mlx_int8_dec_exact_df", library);
    p.dec_reduce_exact_df = device.get_kernel("ort_mlx_int8_dec_reduce_exact_df", library);
    p.pref_prescale_q = device.get_kernel("ort_mlx_int8_pref_prescale_q_gqa6", library);
    p.pref_nax = device.get_kernel("ort_mlx_int8_pref_thalf_48x128_8sg", library);
    p.pref_exact_df = device.get_kernel("ort_mlx_int8_pref_exact_df", library);
    if (!p.copy_bytes || !p.scatter_kv || !p.dec_prescale_q || !p.dec_nax || !p.dec_reduce ||
        !p.dec_exact_df || !p.dec_reduce_exact_df || !p.pref_prescale_q || !p.pref_nax ||
        !p.pref_exact_df) {
      throw std::runtime_error("Failed to resolve all INT8 NAX Metal 4.0 compute pipelines");
    }
    return p;
  }();
  return pipelines;
}

std::atomic<bool> g_force_nax_fast_load_failure{false};

const NaxFastPipelines* try_load_nax_fast_pipelines(mx::metal::Device& device) {
  if (g_force_nax_fast_load_failure.load(std::memory_order_acquire)) {
    return nullptr;
  }
  static const NaxFastPipelines pipelines = [&device] {
    NaxFastPipelines p;
    try {
      auto* library = load_nax_library(device);
      p.dec_prescale_q_fast = device.get_kernel("ort_mlx_int8_dec_prescale_q_fast", library);
      p.dec_nax_fast = device.get_kernel("ort_mlx_int8_dec_nax_fast_8sg_128", library);
      p.dec_reduce_fast = device.get_kernel("ort_mlx_int8_dec_reduce_fast", library);
      p.pref_prescale_q_fast =
          device.get_kernel("ort_mlx_int8_pref_prescale_q_fast_gqa6", library);
      p.pref_nax_fast = device.get_kernel("ort_mlx_int8_pref_fast_48x128_8sg", library);
      p.valid = p.dec_prescale_q_fast && p.dec_nax_fast && p.dec_reduce_fast &&
          p.pref_prescale_q_fast && p.pref_nax_fast;
    } catch (...) {
      p.valid = false;
    }
    return p;
  }();
  return pipelines.valid ? &pipelines : nullptr;
}

bool is_aligned_16(const mx::array& a) {
  // mx::array::offset() is already in bytes.
  if ((a.offset() % 16) != 0) {
    return false;
  }
  if (a.is_available()) {
    const auto addr = reinterpret_cast<uintptr_t>(a.data<void>());
    if ((addr % 16) != 0) {
      return false;
    }
  }
  return true;
}

mx::array ensure_aligned_16(const mx::array& a, mx::Stream s) {
  return is_aligned_16(a) ? a : mx::copy(a, s);
}

mx::array materialize_aligned_16(
    mx::metal::CommandEncoder& encoder,
    const NaxPipelines& pipelines,
    const mx::array& a,
    bool& copied) {
  if (is_aligned_16(a)) {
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

void validate_nax_inputs(const std::vector<mx::array>& inputs, bool is_decode) {
  if (inputs.size() != 9) {
    throw std::runtime_error("INT8 NAX paged attention expects 9 inputs");
  }
  for (const auto& input : inputs) {
    if (!input.flags().row_contiguous) {
      throw std::runtime_error("INT8 NAX paged attention requires row-contiguous inputs");
    }
  }
  const auto& query = inputs[0];
  const auto& keys = inputs[1];
  const auto& values = inputs[2];
  const auto& table = inputs[3];
  const auto& new_key = inputs[4];
  const auto& new_value = inputs[5];
  const auto& position = inputs[6];
  const auto& key_scales = inputs[7];
  const auto& value_scales = inputs[8];

  if (query.ndim() != 4 || query.dtype() != mx::float16 || query.shape(0) != 1 ||
      query.shape(1) != kQueryHeads || query.shape(3) != kHeadDim) {
    throw std::runtime_error("INT8 NAX paged attention query must be float16 [1, 24, nq, 256]");
  }
  const int nq = query.shape(2);
  if (nq < 1 || (is_decode && nq > kMaxDecodeQueries)) {
    throw std::runtime_error(
        is_decode ? "INT8 NAX paged decode requires 1 <= nq <= 8"
                  : "INT8 NAX paged prefill requires nq >= 1");
  }
  if (keys.ndim() != 4 || values.ndim() != 4 || keys.dtype() != mx::int8 ||
      values.dtype() != mx::int8 || keys.shape() != values.shape() ||
      keys.shape(1) != kBlockSize || keys.shape(2) != kKvHeads || keys.shape(3) != kHeadDim) {
    throw std::runtime_error(
        "INT8 NAX paged attention keys/values must be matching int8 [blocks, 256, 4, 256]");
  }
  if (table.ndim() != 2 || table.dtype() != mx::int32 || table.shape(0) < 1 ||
      table.shape(1) < 1) {
    throw std::runtime_error("INT8 NAX paged attention block table must be non-empty int32 2D");
  }
  const size_t expected_new = static_cast<size_t>(nq) * kKvHeads * kHeadDim;
  if (new_key.dtype() != mx::int8 || new_value.dtype() != mx::int8 ||
      new_key.size() != expected_new || new_value.size() != expected_new) {
    throw std::runtime_error(
        "INT8 NAX paged attention new_key/new_value must be int8 with nq * 4 * 256 elements");
  }
  if (position.dtype() != mx::int32 || position.size() < 2) {
    throw std::runtime_error("INT8 NAX paged attention position must be int32 with >= 2 elements");
  }
  const size_t expected_scales = static_cast<size_t>(kKvHeads) * kHeadDim;
  if (key_scales.dtype() != mx::float32 || value_scales.dtype() != mx::float32 ||
      key_scales.size() != expected_scales || value_scales.size() != expected_scales) {
    throw std::runtime_error(
        "INT8 NAX paged attention key/value scales must be float32 with 4 * 256 elements");
  }
}

void encode_inplace_kv_scatter(
    mx::metal::CommandEncoder& encoder,
    const NaxPipelines& pipelines,
    const std::vector<mx::array>& inputs,
    int nq,
    int table_width) {
  auto& keys_mut = const_cast<mx::array&>(inputs[1]);
  auto& vals_mut = const_cast<mx::array&>(inputs[2]);
  encoder.set_compute_pipeline_state(pipelines.scatter_kv);
  encoder.set_output_array(keys_mut, 0);
  encoder.set_output_array(vals_mut, 1);
  encoder.set_input_array(inputs[3], 2);
  encoder.set_input_array(inputs[4], 3);
  encoder.set_input_array(inputs[5], 4);
  encoder.set_input_array(inputs[6], 5);
  encoder.set_bytes(nq, 6);
  encoder.set_bytes(table_width, 7);
  const size_t total_vecs = static_cast<size_t>(nq) * ((kKvHeads * kHeadDim) / 16);
  encoder.dispatch_threadgroups({(total_vecs + 255) / 256, 1, 1}, {256, 1, 1});
  encoder.barrier();
}

class Int8PagedDecodeNax : public mx::Primitive {
 public:
  Int8PagedDecodeNax(
      mx::Stream stream,
      float scale,
      int partitions,
      bool scatter_inplace,
      int pv_mode,
      bool record_pv_stats = false,
      bool record_need_exact = false,
      bool record_fast_stats = false)
      : Primitive(stream),
        scale_(scale),
        partitions_(partitions),
        scatter_inplace_(scatter_inplace),
        pv_mode_(pv_mode),
        record_pv_stats_(record_pv_stats),
        record_need_exact_(record_need_exact),
        record_fast_stats_(record_fast_stats) {}

  const char* name() const override { return "OrtMlxInt8PagedDecodeNax"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* dec = dynamic_cast<const Int8PagedDecodeNax*>(&other);
    return dec && dec->scale_ == scale_ && dec->partitions_ == partitions_ &&
           dec->scatter_inplace_ == scatter_inplace_ && dec->pv_mode_ == pv_mode_ &&
           dec->record_pv_stats_ == record_pv_stats_ &&
           dec->record_need_exact_ == record_need_exact_ &&
           dec->record_fast_stats_ == record_fast_stats_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    const mx::Shape out_shape{inputs[0].shape(2), inputs[0].shape(1) * inputs[0].shape(3)};
    if (record_pv_stats_) {
      return {out_shape, {kKvHeads * partitions_, 3}, {kQueryHeads, inputs[0].shape(2)}};
    }
    if (record_fast_stats_) {
      return {out_shape, {kQueryHeads, inputs[0].shape(2)}, {kKvHeads * partitions_, 3}};
    }
    if (record_need_exact_) {
      return {out_shape, {kQueryHeads, inputs[0].shape(2)}};
    }
    return {out_shape};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("INT8 NAX paged decode is Metal-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    validate_nax_inputs(inputs, /*is_decode=*/true);
    if (partitions_ < 1 || partitions_ > kMaxDecodePartitions) {
      throw std::runtime_error("INT8 NAX paged decode partitions must be in [1, 64]");
    }
    if (pv_mode_ < 0 || pv_mode_ > 3) {
      throw std::runtime_error("INT8 NAX paged decode pv_mode must be in [0, 3]");
    }
    if (record_pv_stats_ && (pv_mode_ != 0 || outputs.size() != 3 || record_need_exact_)) {
      throw std::runtime_error("INT8 NAX paged decode pv_stats requires pv_mode == 0 and 3 outputs");
    }
    if (record_fast_stats_ && (pv_mode_ != 3 || outputs.size() != 3 || !record_need_exact_)) {
      throw std::runtime_error(
          "INT8 NAX paged decode fast_stats requires pv_mode == 3, record_need_exact, and 3 outputs");
    }
    if (record_need_exact_ && !record_fast_stats_ && (pv_mode_ != 3 || outputs.size() != 2)) {
      throw std::runtime_error(
          "INT8 NAX paged decode fast probe requires pv_mode == 3 and 2 outputs");
    }
    if (scatter_inplace_ && (!is_aligned_16(inputs[1]) || !is_aligned_16(inputs[2]))) {
      throw std::runtime_error(
          "INT8 NAX in-place KV scatter requires 16-byte aligned cache buffers");
    }
    const int nq = inputs[0].shape(2);
    const int table_width = inputs[3].shape(1);
    const auto execution = stream();
    auto& device = mx::metal::device(execution.device);
    const auto& pipelines = load_nax_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(execution);

    // Lazy inputs only materialize their backing buffer and byte offset at eval_gpu time;
    // copy any unaligned read-only input into a 16-byte aligned temporary before vector/NAX loads.
    std::vector<mx::array> aligned;
    aligned.reserve(9);
    bool copied = false;
    for (int i = 0; i < 9; ++i) {
      if (scatter_inplace_ && (i == 1 || i == 2)) {
        aligned.push_back(inputs[i]);
      } else {
        aligned.push_back(materialize_aligned_16(encoder, pipelines, inputs[i], copied));
      }
    }
    if (copied) {
      encoder.barrier();
    }

    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));

    const int conditional_overlay = (pv_mode_ != 1) ? 1 : 0;
    const Int8DecodeNaxParams params{
        nq,
        table_width,
        partitions_,
        scatter_inplace_ ? 1 : 0,
        conditional_overlay,
        scale_,
        record_pv_stats_ ? 1 : 0};

    mx::array need_exact_tmp({kQueryHeads, nq}, mx::uint8, nullptr, {});
    if (record_pv_stats_) {
      outputs[2].set_data(mx::allocator::malloc(outputs[2].nbytes()));
    } else if (record_need_exact_) {
      outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
    } else {
      need_exact_tmp.set_data(mx::allocator::malloc(need_exact_tmp.nbytes()));
      encoder.add_temporary(need_exact_tmp);
    }
    mx::array& need_exact_row =
        record_pv_stats_ ? outputs[2] : (record_need_exact_ ? outputs[1] : need_exact_tmp);

    auto dispatch_exact_df = [&](mx::array& partials,
                                 mx::array& partials_lo,
                                 mx::array& partials_exp,
                                 mx::array& sums,
                                 mx::array& sums_lo,
                                 mx::array& sums_exp,
                                 mx::array& maxima_acc,
                                 mx::array& minima_acc) {
      mx::array partial_cancelled({kQueryHeads, nq, partitions_}, mx::uint8, nullptr, {});
      partial_cancelled.set_data(mx::allocator::malloc(partial_cancelled.nbytes()));
      encoder.add_temporary(partial_cancelled);

      mx::array need_kulisch_row({kQueryHeads, nq}, mx::uint8, nullptr, {});
      need_kulisch_row.set_data(mx::allocator::malloc(need_kulisch_row.nbytes()));
      encoder.add_temporary(need_kulisch_row);

      encoder.set_compute_pipeline_state(pipelines.dec_exact_df);
      encoder.set_input_array(aligned[0], 0);
      encoder.set_input_array(aligned[1], 1);
      encoder.set_input_array(aligned[2], 2);
      encoder.set_input_array(aligned[3], 3);
      encoder.set_input_array(aligned[4], 4);
      encoder.set_input_array(aligned[5], 5);
      encoder.set_input_array(aligned[6], 6);
      encoder.set_input_array(aligned[7], 7);
      encoder.set_input_array(aligned[8], 8);
      encoder.set_output_array(partials, 9);
      encoder.set_output_array(partials_lo, 10);
      encoder.set_output_array(partials_exp, 11);
      encoder.set_output_array(sums, 12);
      encoder.set_output_array(sums_lo, 13);
      encoder.set_output_array(sums_exp, 14);
      encoder.set_output_array(maxima_acc, 15);
      encoder.set_output_array(minima_acc, 16);
      encoder.set_input_array(need_exact_row, 17);
      encoder.set_output_array(partial_cancelled, 18);
      encoder.set_bytes(params, 19);
      encoder.dispatch_threadgroups(
          {kQueryHeads, static_cast<size_t>(nq), static_cast<size_t>(partitions_)}, {32, 1, 1});

      encoder.barrier();

      encoder.set_compute_pipeline_state(pipelines.dec_reduce_exact_df);
      encoder.set_input_array(partials, 0);
      encoder.set_input_array(partials_lo, 1);
      encoder.set_input_array(partials_exp, 2);
      encoder.set_input_array(sums, 3);
      encoder.set_input_array(sums_lo, 4);
      encoder.set_input_array(sums_exp, 5);
      encoder.set_input_array(maxima_acc, 6);
      encoder.set_input_array(minima_acc, 7);
      encoder.set_input_array(aligned[8], 8);
      encoder.set_output_array(out, 9);
      encoder.set_input_array(need_exact_row, 10);
      encoder.set_input_array(partial_cancelled, 11);
      encoder.set_output_array(need_kulisch_row, 12);
      encoder.set_bytes(params, 13);
      encoder.dispatch_threadgroups({kQueryHeads, static_cast<size_t>(nq), 1}, {256, 1, 1});

      encoder.barrier();

      const Int8PrefillNaxParams overlay_params{
          nq, ((nq + 7) / 8) * 8, table_width, scatter_inplace_ ? 1 : 0, 1, scale_, 0};
      encoder.set_compute_pipeline_state(pipelines.pref_exact_df);
      encoder.set_input_array(aligned[0], 0);
      encoder.set_input_array(aligned[1], 1);
      encoder.set_input_array(aligned[2], 2);
      encoder.set_input_array(aligned[3], 3);
      encoder.set_input_array(aligned[4], 4);
      encoder.set_input_array(aligned[5], 5);
      encoder.set_input_array(aligned[6], 6);
      encoder.set_input_array(aligned[7], 7);
      encoder.set_input_array(aligned[8], 8);
      encoder.set_output_array(out, 9);
      encoder.set_input_array(need_kulisch_row, 10);
      encoder.set_bytes(overlay_params, 11);
      encoder.dispatch_threadgroups({kQueryHeads, static_cast<size_t>(nq), 1}, {32, 1, 1});
    };

    if (pv_mode_ == 1) {
      if (scatter_inplace_) {
        encode_inplace_kv_scatter(encoder, pipelines, aligned, nq, table_width);
      }

      mx::array partials({kQueryHeads, nq, partitions_, kHeadDim}, mx::float32, nullptr, {});
      mx::array partials_lo({kQueryHeads, nq, partitions_, kHeadDim}, mx::float32, nullptr, {});
      mx::array partials_exp({kQueryHeads, nq, partitions_, kHeadDim}, mx::int32, nullptr, {});
      mx::array sums({kQueryHeads, nq, partitions_}, mx::float32, nullptr, {});
      mx::array sums_lo({kQueryHeads, nq, partitions_}, mx::float32, nullptr, {});
      mx::array sums_exp({kQueryHeads, nq, partitions_}, mx::int32, nullptr, {});
      mx::array maxima_acc({kQueryHeads, nq, partitions_, 20}, mx::uint32, nullptr, {});
      mx::array minima_acc({kQueryHeads, nq, partitions_, 20}, mx::uint32, nullptr, {});
      partials.set_data(mx::allocator::malloc(partials.nbytes()));
      encoder.add_temporary(partials);
      partials_lo.set_data(mx::allocator::malloc(partials_lo.nbytes()));
      encoder.add_temporary(partials_lo);
      partials_exp.set_data(mx::allocator::malloc(partials_exp.nbytes()));
      encoder.add_temporary(partials_exp);
      sums.set_data(mx::allocator::malloc(sums.nbytes()));
      encoder.add_temporary(sums);
      sums_lo.set_data(mx::allocator::malloc(sums_lo.nbytes()));
      encoder.add_temporary(sums_lo);
      sums_exp.set_data(mx::allocator::malloc(sums_exp.nbytes()));
      encoder.add_temporary(sums_exp);
      maxima_acc.set_data(mx::allocator::malloc(maxima_acc.nbytes()));
      encoder.add_temporary(maxima_acc);
      minima_acc.set_data(mx::allocator::malloc(minima_acc.nbytes()));
      encoder.add_temporary(minima_acc);

      dispatch_exact_df(
          partials, partials_lo, partials_exp, sums, sums_lo, sums_exp, maxima_acc, minima_acc);
      return;
    }

    int effective_pv_mode = pv_mode_;
    if (effective_pv_mode == 3) {
      if (const auto* fast = try_load_nax_fast_pipelines(device)) {
        const Int8DecodeNaxFastParams fast_params{
            nq,
            table_width,
            partitions_,
            scatter_inplace_ ? 1 : 0,
            scale_,
            scale_ * kLog2E,
            record_fast_stats_ ? 1 : 0};
        mx::array q_scaled({kKvHeads, 3, 48, kHeadDim}, mx::int8, nullptr, {});
        mx::array q_row_scale({kKvHeads, 48, 2}, mx::float32, nullptr, {});
        mx::array partials({kQueryHeads, nq, partitions_, kHeadDim}, mx::float32, nullptr, {});
        mx::array sums({kQueryHeads, nq, partitions_}, mx::float32, nullptr, {});
        mx::array maxima({kQueryHeads, nq, partitions_}, mx::float32, nullptr, {});
        mx::array partial_underflow({kQueryHeads, nq, partitions_}, mx::float32, nullptr, {});
        mx::array partial_prob_err({kQueryHeads, nq, partitions_}, mx::float32, nullptr, {});
        mx::array fast_stats_tmp({4}, mx::uint32, nullptr, {});
        if (record_fast_stats_) {
          outputs[2].set_data(mx::allocator::malloc(outputs[2].nbytes()));
        } else {
          fast_stats_tmp.set_data(mx::allocator::malloc(fast_stats_tmp.nbytes()));
          encoder.add_temporary(fast_stats_tmp);
        }
        mx::array& fast_stats = record_fast_stats_ ? outputs[2] : fast_stats_tmp;
        q_scaled.set_data(mx::allocator::malloc(q_scaled.nbytes()));
        encoder.add_temporary(q_scaled);
        q_row_scale.set_data(mx::allocator::malloc(q_row_scale.nbytes()));
        encoder.add_temporary(q_row_scale);
        partials.set_data(mx::allocator::malloc(partials.nbytes()));
        encoder.add_temporary(partials);
        sums.set_data(mx::allocator::malloc(sums.nbytes()));
        encoder.add_temporary(sums);
        maxima.set_data(mx::allocator::malloc(maxima.nbytes()));
        encoder.add_temporary(maxima);
        partial_underflow.set_data(mx::allocator::malloc(partial_underflow.nbytes()));
        encoder.add_temporary(partial_underflow);
        partial_prob_err.set_data(mx::allocator::malloc(partial_prob_err.nbytes()));
        encoder.add_temporary(partial_prob_err);

        encoder.set_compute_pipeline_state(fast->dec_prescale_q_fast);
        encoder.set_input_array(aligned[0], 0);
        encoder.set_input_array(aligned[7], 1);
        encoder.set_input_array(aligned[8], 2);
        encoder.set_output_array(q_scaled, 3);
        encoder.set_output_array(q_row_scale, 4);
        encoder.set_output_array(need_exact_row, 5);
        encoder.set_bytes(fast_params, 6);
        encoder.dispatch_threadgroups({kKvHeads, 6, 1}, {256, 1, 1});

        if (scatter_inplace_) {
          encode_inplace_kv_scatter(encoder, pipelines, aligned, nq, table_width);
        } else {
          encoder.barrier();
        }

        encoder.set_compute_pipeline_state(fast->dec_nax_fast);
        encoder.set_input_array(q_scaled, 0);
        encoder.set_input_array(q_row_scale, 1);
        encoder.set_input_array(aligned[1], 2);
        encoder.set_input_array(aligned[2], 3);
        encoder.set_input_array(aligned[3], 4);
        encoder.set_input_array(aligned[4], 5);
        encoder.set_input_array(aligned[5], 6);
        encoder.set_input_array(aligned[6], 7);
        encoder.set_output_array(partials, 8);
        encoder.set_output_array(sums, 9);
        encoder.set_output_array(maxima, 10);
        encoder.set_output_array(partial_underflow, 11);
        encoder.set_output_array(partial_prob_err, 12);
        encoder.set_input_array(aligned[8], 13);
        encoder.set_bytes(fast_params, 14);
        encoder.set_output_array(fast_stats, 15);
        encoder.dispatch_threadgroups(
            {kKvHeads, 1, static_cast<size_t>(partitions_)}, {256, 1, 1});

        encoder.set_compute_pipeline_state(fast->dec_reduce_fast);
        encoder.set_input_array(partials, 0);
        encoder.set_input_array(sums, 1);
        encoder.set_input_array(maxima, 2);
        encoder.set_input_array(partial_underflow, 3);
        encoder.set_input_array(partial_prob_err, 4);
        encoder.set_input_array(aligned[8], 5);
        encoder.set_output_array(out, 6);
        encoder.set_output_array(need_exact_row, 7);
        encoder.set_bytes(fast_params, 8);
        encoder.set_input_array(q_row_scale, 9);
        encoder.dispatch_threadgroups({kQueryHeads, static_cast<size_t>(nq), 1}, {256, 1, 1});

        encoder.barrier();
        const Int8PrefillNaxParams overlay_params{
            nq, ((nq + 7) / 8) * 8, table_width, scatter_inplace_ ? 1 : 0, 1, scale_, 0};
        encoder.set_compute_pipeline_state(pipelines.pref_exact_df);
        encoder.set_input_array(aligned[0], 0);
        encoder.set_input_array(aligned[1], 1);
        encoder.set_input_array(aligned[2], 2);
        encoder.set_input_array(aligned[3], 3);
        encoder.set_input_array(aligned[4], 4);
        encoder.set_input_array(aligned[5], 5);
        encoder.set_input_array(aligned[6], 6);
        encoder.set_input_array(aligned[7], 7);
        encoder.set_input_array(aligned[8], 8);
        encoder.set_output_array(out, 9);
        encoder.set_input_array(need_exact_row, 10);
        encoder.set_bytes(overlay_params, 11);
        encoder.dispatch_threadgroups({kQueryHeads, static_cast<size_t>(nq), 1}, {32, 1, 1});
        return;
      }
      if (record_fast_stats_) {
        throw std::runtime_error("INT8 NAX fast stats unavailable because fast pipeline failed to load");
      }
      // Fast pipeline unavailable: fall through to compensated NAX (mode 0) so flagged rows
      // still receive the exact DF overlay below.
      effective_pv_mode = 0;
    }

    mx::array q_scaled({3, kKvHeads, 48, kHeadDim}, mx::float16, nullptr, {});
    mx::array q_row_scale({kKvHeads, 48}, mx::float32, nullptr, {});
    mx::array partials({kQueryHeads, nq, partitions_, kHeadDim}, mx::float32, nullptr, {});
    mx::array partials_lo({kQueryHeads, nq, partitions_, kHeadDim}, mx::float32, nullptr, {});
    mx::array sums({kQueryHeads, nq, partitions_}, mx::float32, nullptr, {});
    mx::array sums_lo({kQueryHeads, nq, partitions_}, mx::float32, nullptr, {});
    mx::array maxima({kQueryHeads, nq, partitions_}, mx::float32, nullptr, {});
    mx::array maxima_lo({kQueryHeads, nq, partitions_}, mx::float32, nullptr, {});
    mx::array maxima_exp({kQueryHeads, nq, partitions_}, mx::int32, nullptr, {});
    q_scaled.set_data(mx::allocator::malloc(q_scaled.nbytes()));
    encoder.add_temporary(q_scaled);
    q_row_scale.set_data(mx::allocator::malloc(q_row_scale.nbytes()));
    encoder.add_temporary(q_row_scale);
    partials.set_data(mx::allocator::malloc(partials.nbytes()));
    encoder.add_temporary(partials);
    partials_lo.set_data(mx::allocator::malloc(partials_lo.nbytes()));
    encoder.add_temporary(partials_lo);
    sums.set_data(mx::allocator::malloc(sums.nbytes()));
    encoder.add_temporary(sums);
    sums_lo.set_data(mx::allocator::malloc(sums_lo.nbytes()));
    encoder.add_temporary(sums_lo);
    maxima.set_data(mx::allocator::malloc(maxima.nbytes()));
    encoder.add_temporary(maxima);
    maxima_lo.set_data(mx::allocator::malloc(maxima_lo.nbytes()));
    encoder.add_temporary(maxima_lo);
    maxima_exp.set_data(mx::allocator::malloc(maxima_exp.nbytes()));
    encoder.add_temporary(maxima_exp);

    encoder.set_compute_pipeline_state(pipelines.dec_prescale_q);
    encoder.set_input_array(aligned[0], 0);
    encoder.set_input_array(aligned[7], 1);
    encoder.set_input_array(aligned[8], 2);
    encoder.set_output_array(q_scaled, 3);
    encoder.set_output_array(q_row_scale, 4);
    encoder.set_output_array(need_exact_row, 5);
    encoder.set_bytes(params, 6);
    encoder.dispatch_threadgroups({kKvHeads, 6, 1}, {256, 1, 1});

    if (scatter_inplace_) {
      encode_inplace_kv_scatter(encoder, pipelines, aligned, nq, table_width);
    }

    mx::array pv_stats_tmp({4}, mx::uint32, nullptr, {});
    if (record_pv_stats_) {
      outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
    } else {
      pv_stats_tmp.set_data(mx::allocator::malloc(pv_stats_tmp.nbytes()));
      encoder.add_temporary(pv_stats_tmp);
    }
    mx::array& pv_stats = record_pv_stats_ ? outputs[1] : pv_stats_tmp;

    encoder.set_compute_pipeline_state(pipelines.dec_nax);
    encoder.set_input_array(q_scaled, 0);
    encoder.set_input_array(q_row_scale, 1);
    encoder.set_input_array(aligned[1], 2);
    encoder.set_input_array(aligned[2], 3);
    encoder.set_input_array(aligned[3], 4);
    encoder.set_input_array(aligned[4], 5);
    encoder.set_input_array(aligned[5], 6);
    encoder.set_input_array(aligned[6], 7);
    encoder.set_output_array(partials, 8);
    encoder.set_output_array(sums, 9);
    encoder.set_output_array(maxima, 10);
    encoder.set_input_array(aligned[0], 11);
    encoder.set_input_array(aligned[7], 12);
    encoder.set_input_array(aligned[8], 13);
    encoder.set_output_array(maxima_lo, 14);
    encoder.set_output_array(maxima_exp, 15);
    encoder.set_output_array(partials_lo, 16);
    encoder.set_output_array(sums_lo, 17);
    encoder.set_bytes(params, 18);
    encoder.set_output_array(pv_stats, 19);
    encoder.dispatch_threadgroups({kKvHeads, 1, static_cast<size_t>(partitions_)}, {256, 1, 1});

    encoder.set_compute_pipeline_state(pipelines.dec_reduce);
    encoder.set_input_array(partials, 0);
    encoder.set_input_array(partials_lo, 1);
    encoder.set_input_array(sums, 2);
    encoder.set_input_array(sums_lo, 3);
    encoder.set_input_array(maxima, 4);
    encoder.set_input_array(maxima_lo, 5);
    encoder.set_input_array(maxima_exp, 6);
    encoder.set_input_array(aligned[8], 7);
    encoder.set_output_array(out, 8);
    encoder.set_bytes(params, 9);
    encoder.dispatch_threadgroups({kQueryHeads, static_cast<size_t>(nq), 1}, {256, 1, 1});

    if (effective_pv_mode == 0) {
      // Overlay only rows flagged by `dec_prescale_q` (`need_fp32_qk` / extreme L1 /
      // non-finite scales). Normal rows exit immediately with zero extra scratch allocation.
      encoder.barrier();
      const Int8PrefillNaxParams overlay_params{
          nq, ((nq + 7) / 8) * 8, table_width, scatter_inplace_ ? 1 : 0, 1, scale_, 0};
      encoder.set_compute_pipeline_state(pipelines.pref_exact_df);
      encoder.set_input_array(aligned[0], 0);
      encoder.set_input_array(aligned[1], 1);
      encoder.set_input_array(aligned[2], 2);
      encoder.set_input_array(aligned[3], 3);
      encoder.set_input_array(aligned[4], 4);
      encoder.set_input_array(aligned[5], 5);
      encoder.set_input_array(aligned[6], 6);
      encoder.set_input_array(aligned[7], 7);
      encoder.set_input_array(aligned[8], 8);
      encoder.set_output_array(out, 9);
      encoder.set_input_array(need_exact_row, 10);
      encoder.set_bytes(overlay_params, 11);
      encoder.dispatch_threadgroups({kQueryHeads, static_cast<size_t>(nq), 1}, {32, 1, 1});
    } else if (effective_pv_mode == 2) {
      encoder.barrier();
      mx::array partials_exp({kQueryHeads, nq, partitions_, kHeadDim}, mx::int32, nullptr, {});
      mx::array sums_exp({kQueryHeads, nq, partitions_}, mx::int32, nullptr, {});
      mx::array maxima_acc({kQueryHeads, nq, partitions_, 20}, mx::uint32, nullptr, {});
      mx::array minima_acc({kQueryHeads, nq, partitions_, 20}, mx::uint32, nullptr, {});
      partials_exp.set_data(mx::allocator::malloc(partials_exp.nbytes()));
      encoder.add_temporary(partials_exp);
      sums_exp.set_data(mx::allocator::malloc(sums_exp.nbytes()));
      encoder.add_temporary(sums_exp);
      maxima_acc.set_data(mx::allocator::malloc(maxima_acc.nbytes()));
      encoder.add_temporary(maxima_acc);
      minima_acc.set_data(mx::allocator::malloc(minima_acc.nbytes()));
      encoder.add_temporary(minima_acc);

      dispatch_exact_df(
          partials, partials_lo, partials_exp, sums, sums_lo, sums_exp, maxima_acc, minima_acc);
    }
  }

 private:
  float scale_;
  int partitions_;
  bool scatter_inplace_;
  int pv_mode_;
  bool record_pv_stats_;
  bool record_need_exact_;
  bool record_fast_stats_;
};

class Int8PagedPrefillNax : public mx::Primitive {
 public:
  Int8PagedPrefillNax(
      mx::Stream stream,
      float scale,
      bool scatter_inplace,
      int pv_mode,
      bool record_pv_stats = false,
      bool record_need_exact = false,
      bool record_fast_stats = false)
      : Primitive(stream),
        scale_(scale),
        scatter_inplace_(scatter_inplace),
        pv_mode_(pv_mode),
        record_pv_stats_(record_pv_stats),
        record_need_exact_(record_need_exact),
        record_fast_stats_(record_fast_stats) {}

  const char* name() const override { return "OrtMlxInt8PagedPrefillNax"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* pref = dynamic_cast<const Int8PagedPrefillNax*>(&other);
    return pref && pref->scale_ == scale_ && pref->scatter_inplace_ == scatter_inplace_ &&
           pref->pv_mode_ == pv_mode_ && pref->record_pv_stats_ == record_pv_stats_ &&
           pref->record_need_exact_ == record_need_exact_ &&
           pref->record_fast_stats_ == record_fast_stats_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    const mx::Shape out_shape{inputs[0].shape(2), inputs[0].shape(1) * inputs[0].shape(3)};
    if (record_pv_stats_) {
      const int nq_pad = ((inputs[0].shape(2) + 7) / 8) * 8;
      return {out_shape, {(nq_pad / 8) * kKvHeads, 3}, {kQueryHeads, inputs[0].shape(2)}};
    }
    if (record_fast_stats_) {
      const int q_tiles = (inputs[0].shape(2) + 7) / 8;
      return {out_shape, {kQueryHeads, inputs[0].shape(2)}, {q_tiles * kKvHeads, 3}};
    }
    if (record_need_exact_) {
      return {out_shape, {kQueryHeads, inputs[0].shape(2)}};
    }
    return {out_shape};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("INT8 NAX paged prefill is Metal-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    validate_nax_inputs(inputs, /*is_decode=*/false);
    if (pv_mode_ < 0 || pv_mode_ > 3) {
      throw std::runtime_error("INT8 NAX paged prefill pv_mode must be in [0, 3]");
    }
    if (record_pv_stats_ && (pv_mode_ != 0 || outputs.size() != 3 || record_need_exact_)) {
      throw std::runtime_error(
          "INT8 NAX paged prefill pv_stats requires pv_mode == 0 and 3 outputs");
    }
    if (record_fast_stats_ && (pv_mode_ != 3 || outputs.size() != 3 || !record_need_exact_)) {
      throw std::runtime_error(
          "INT8 NAX paged prefill fast_stats requires pv_mode == 3, record_need_exact, and 3 outputs");
    }
    if (record_need_exact_ && !record_fast_stats_ && (pv_mode_ != 3 || outputs.size() != 2)) {
      throw std::runtime_error(
          "INT8 NAX paged prefill fast probe requires pv_mode == 3 and 2 outputs");
    }
    if (scatter_inplace_ && (!is_aligned_16(inputs[1]) || !is_aligned_16(inputs[2]))) {
      throw std::runtime_error(
          "INT8 NAX in-place KV scatter requires 16-byte aligned cache buffers");
    }
    const int nq = inputs[0].shape(2);
    const int nq_pad = ((nq + 7) / 8) * 8;
    const int table_width = inputs[3].shape(1);
    const auto execution = stream();
    auto& device = mx::metal::device(execution.device);
    const auto& pipelines = load_nax_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(execution);

    std::vector<mx::array> aligned;
    aligned.reserve(9);
    bool copied = false;
    for (int i = 0; i < 9; ++i) {
      if (scatter_inplace_ && (i == 1 || i == 2)) {
        aligned.push_back(inputs[i]);
      } else {
        aligned.push_back(materialize_aligned_16(encoder, pipelines, inputs[i], copied));
      }
    }
    if (copied) {
      encoder.barrier();
    }

    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));

    const int conditional_overlay = (pv_mode_ != 1) ? 1 : 0;
    const Int8PrefillNaxParams params{
        nq,
        nq_pad,
        table_width,
        scatter_inplace_ ? 1 : 0,
        conditional_overlay,
        scale_,
        record_pv_stats_ ? 1 : 0};

    mx::array need_exact_tmp({kQueryHeads, nq}, mx::uint8, nullptr, {});
    if (record_pv_stats_) {
      outputs[2].set_data(mx::allocator::malloc(outputs[2].nbytes()));
    } else if (record_need_exact_) {
      outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
    } else {
      need_exact_tmp.set_data(mx::allocator::malloc(need_exact_tmp.nbytes()));
      encoder.add_temporary(need_exact_tmp);
    }
    mx::array& need_exact_row =
        record_pv_stats_ ? outputs[2] : (record_need_exact_ ? outputs[1] : need_exact_tmp);

    if (scatter_inplace_) {
      encode_inplace_kv_scatter(encoder, pipelines, aligned, nq, table_width);
    }

    auto dispatch_pref_exact_df = [&](size_t y_tiles) {
      encoder.set_compute_pipeline_state(pipelines.pref_exact_df);
      encoder.set_input_array(aligned[0], 0);
      encoder.set_input_array(aligned[1], 1);
      encoder.set_input_array(aligned[2], 2);
      encoder.set_input_array(aligned[3], 3);
      encoder.set_input_array(aligned[4], 4);
      encoder.set_input_array(aligned[5], 5);
      encoder.set_input_array(aligned[6], 6);
      encoder.set_input_array(aligned[7], 7);
      encoder.set_input_array(aligned[8], 8);
      encoder.set_output_array(out, 9);
      encoder.set_input_array(need_exact_row, 10);
      encoder.set_bytes(params, 11);
      encoder.dispatch_threadgroups({kQueryHeads, y_tiles, 1}, {32, 1, 1});
    };

    if (pv_mode_ == 1) {
      dispatch_pref_exact_df(static_cast<size_t>(nq));
      return;
    }

    int effective_pv_mode = pv_mode_;
    if (effective_pv_mode == 3) {
      if (const auto* fast = try_load_nax_fast_pipelines(device)) {
        const Int8PrefillNaxFastParams fast_params{
            nq,
            nq_pad,
            table_width,
            scatter_inplace_ ? 1 : 0,
            scale_,
            scale_ * kLog2E,
            record_fast_stats_ ? 1 : 0};
        const int q_tiles = nq_pad / 8;
        mx::array q_scaled({kKvHeads, q_tiles, 3, 48, kHeadDim}, mx::int8, nullptr, {});
        mx::array q_row_scale({kKvHeads, q_tiles * 48, 2}, mx::float32, nullptr, {});
        mx::array fast_stats_tmp({4}, mx::uint32, nullptr, {});
        if (record_fast_stats_) {
          outputs[2].set_data(mx::allocator::malloc(outputs[2].nbytes()));
        } else {
          fast_stats_tmp.set_data(mx::allocator::malloc(fast_stats_tmp.nbytes()));
          encoder.add_temporary(fast_stats_tmp);
        }
        mx::array& fast_stats = record_fast_stats_ ? outputs[2] : fast_stats_tmp;
        q_scaled.set_data(mx::allocator::malloc(q_scaled.nbytes()));
        encoder.add_temporary(q_scaled);
        q_row_scale.set_data(mx::allocator::malloc(q_row_scale.nbytes()));
        encoder.add_temporary(q_row_scale);

        const size_t q_blks = static_cast<size_t>(nq_pad / 8);

        encoder.set_compute_pipeline_state(fast->pref_prescale_q_fast);
        encoder.set_input_array(aligned[0], 0);
        encoder.set_input_array(aligned[7], 1);
        encoder.set_input_array(aligned[8], 2);
        encoder.set_output_array(q_scaled, 3);
        encoder.set_output_array(q_row_scale, 4);
        encoder.set_output_array(need_exact_row, 5);
        encoder.set_bytes(fast_params, 6);
        encoder.dispatch_threadgroups({kQueryHeads, q_blks, 1}, {256, 1, 1});
        encoder.barrier();

        encoder.set_compute_pipeline_state(fast->pref_nax_fast);
        encoder.set_input_array(q_scaled, 0);
        encoder.set_input_array(q_row_scale, 1);
        encoder.set_input_array(aligned[1], 2);
        encoder.set_input_array(aligned[2], 3);
        encoder.set_input_array(aligned[3], 4);
        encoder.set_input_array(aligned[4], 5);
        encoder.set_input_array(aligned[5], 6);
        encoder.set_input_array(aligned[6], 7);
        encoder.set_input_array(aligned[8], 8);
        encoder.set_output_array(out, 9);
        encoder.set_output_array(need_exact_row, 10);
        encoder.set_bytes(fast_params, 11);
        encoder.set_output_array(fast_stats, 12);
        encoder.dispatch_threadgroups({static_cast<size_t>(q_tiles), kKvHeads, 1}, {256, 1, 1});

        encoder.barrier();
        dispatch_pref_exact_df(std::min<size_t>(static_cast<size_t>(nq), 64));
        return;
      }
      if (record_fast_stats_) {
        throw std::runtime_error("INT8 NAX fast stats unavailable because fast pipeline failed to load");
      }
      // Fast pipeline unavailable: fall through to compensated NAX (mode 0) so flagged rows
      // still receive the exact DF overlay below.
      effective_pv_mode = 0;
    }

    mx::array q_scaled({3, kKvHeads, nq_pad * 6, kHeadDim}, mx::float16, nullptr, {});
    mx::array q_row_scale({kKvHeads, nq_pad * 6}, mx::float32, nullptr, {});
    q_scaled.set_data(mx::allocator::malloc(q_scaled.nbytes()));
    encoder.add_temporary(q_scaled);
    q_row_scale.set_data(mx::allocator::malloc(q_row_scale.nbytes()));
    encoder.add_temporary(q_row_scale);

    const size_t q_blks = static_cast<size_t>(nq_pad / 8);

    encoder.set_compute_pipeline_state(pipelines.pref_prescale_q);
    encoder.set_input_array(aligned[0], 0);
    encoder.set_input_array(aligned[7], 1);
    encoder.set_input_array(aligned[8], 2);
    encoder.set_output_array(q_scaled, 3);
    encoder.set_output_array(q_row_scale, 4);
    encoder.set_output_array(need_exact_row, 5);
    encoder.set_bytes(params, 6);
    encoder.dispatch_threadgroups({kQueryHeads, q_blks, 1}, {256, 1, 1});

    mx::array pv_stats_tmp({4}, mx::uint32, nullptr, {});
    if (record_pv_stats_) {
      outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
    } else {
      pv_stats_tmp.set_data(mx::allocator::malloc(pv_stats_tmp.nbytes()));
      encoder.add_temporary(pv_stats_tmp);
    }
    mx::array& pv_stats = record_pv_stats_ ? outputs[1] : pv_stats_tmp;

    encoder.set_compute_pipeline_state(pipelines.pref_nax);
    encoder.set_input_array(q_scaled, 0);
    encoder.set_input_array(q_row_scale, 1);
    encoder.set_input_array(aligned[1], 2);
    encoder.set_input_array(aligned[2], 3);
    encoder.set_input_array(aligned[3], 4);
    encoder.set_input_array(aligned[4], 5);
    encoder.set_input_array(aligned[5], 6);
    encoder.set_input_array(aligned[6], 7);
    encoder.set_input_array(aligned[8], 8);
    encoder.set_output_array(out, 9);
    encoder.set_input_array(aligned[0], 10);
    encoder.set_input_array(aligned[7], 11);
    encoder.set_bytes(params, 12);
    encoder.set_output_array(pv_stats, 13);
    encoder.dispatch_threadgroups({q_blks, kKvHeads, 1}, {256, 1, 1});

    if (effective_pv_mode == 0 || effective_pv_mode == 2) {
      encoder.barrier();
      dispatch_pref_exact_df(static_cast<size_t>(nq));
    }
  }

 private:
  float scale_;
  bool scatter_inplace_;
  int pv_mode_;
  bool record_pv_stats_;
  bool record_need_exact_;
  bool record_fast_stats_;
};

class Int8NaxPrescaleProbe : public mx::Primitive {
 public:
  Int8NaxPrescaleProbe(mx::Stream stream, float scale, bool is_prefill, bool fast_mode = false)
      : mx::Primitive(stream), scale_(scale), is_prefill_(is_prefill), fast_mode_(fast_mode) {}

  const char* name() const override { return "OrtMlxInt8NaxPrescaleProbe"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* probe = dynamic_cast<const Int8NaxPrescaleProbe*>(&other);
    return probe && probe->scale_ == scale_ && probe->is_prefill_ == is_prefill_ &&
           probe->fast_mode_ == fast_mode_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    const int nq = inputs[0].shape(2);
    if (fast_mode_) {
      const int q_tiles = is_prefill_ ? ((nq + 7) / 8) : 1;
      return {{kKvHeads, q_tiles * 48, 2}, {kQueryHeads, nq}};
    }
    const int nq_pad = is_prefill_ ? ((nq + 7) / 8) * 8 : 8;
    return {{kKvHeads, nq_pad * 6}, {kQueryHeads, nq}};
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("INT8 NAX prescale probe is Metal-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    if (inputs.size() != 3 || outputs.size() != 2) {
      throw std::runtime_error("INT8 NAX prescale probe expects 3 inputs and 2 outputs");
    }
    const auto& query = inputs[0];
    const auto& ks = inputs[1];
    const auto& vs = inputs[2];
    if (query.ndim() != 4 || query.dtype() != mx::float16 || query.shape(0) != 1 ||
        query.shape(1) != kQueryHeads || query.shape(3) != kHeadDim) {
      throw std::runtime_error("INT8 NAX prescale probe invalid query shape/dtype");
    }
    const int nq = query.shape(2);
    if (nq < 1 || (!is_prefill_ && nq > 8) || (is_prefill_ && nq <= 8)) {
      throw std::runtime_error("INT8 NAX prescale probe nq out of range for mode");
    }
    if (ks.ndim() != 4 || ks.dtype() != mx::float32 || ks.shape(0) != 1 || ks.shape(1) != 1 ||
        ks.shape(2) != kKvHeads || ks.shape(3) != kHeadDim || vs.ndim() != 4 ||
        vs.dtype() != mx::float32 || vs.shape(0) != 1 || vs.shape(1) != 1 ||
        vs.shape(2) != kKvHeads || vs.shape(3) != kHeadDim) {
      throw std::runtime_error("INT8 NAX prescale probe invalid scale shape/dtype");
    }
    const auto execution = stream();
    auto& device = mx::metal::device(execution.device);
    const auto& pipelines = load_nax_pipelines(device);
    auto& encoder = mx::metal::get_command_encoder(execution);

    std::vector<mx::array> aligned;
    aligned.reserve(3);
    bool copied = false;
    for (int i = 0; i < 3; ++i) {
      aligned.push_back(materialize_aligned_16(encoder, pipelines, inputs[i], copied));
    }
    if (copied) {
      encoder.barrier();
    }

    auto& q_row_scale = outputs[0];
    auto& need_exact_row = outputs[1];
    q_row_scale.set_data(mx::allocator::malloc(q_row_scale.nbytes()));
    need_exact_row.set_data(mx::allocator::malloc(need_exact_row.nbytes()));

    const int nq_pad = is_prefill_ ? ((nq + 7) / 8) * 8 : 8;
    const int q_tiles = is_prefill_ ? (nq_pad / 8) : 1;
    mx::array q_scaled(
        fast_mode_ ? mx::Shape{kKvHeads, q_tiles, 3, 48, kHeadDim}
                   : mx::Shape{3, kKvHeads, nq_pad * 6, kHeadDim},
        fast_mode_ ? mx::int8 : mx::float16,
        nullptr,
        {});
    q_scaled.set_data(mx::allocator::malloc(q_scaled.nbytes()));
    encoder.add_temporary(q_scaled);

    if (fast_mode_) {
      const auto* fast = try_load_nax_fast_pipelines(device);
      if (!fast) {
        throw std::runtime_error("INT8 NAX fast Metal 4.0 pipelines are unavailable");
      }
      if (is_prefill_) {
        const Int8PrefillNaxFastParams params{nq, nq_pad, 1, 0, scale_, scale_ * kLog2E, 0};
        const size_t q_blks = static_cast<size_t>(nq_pad / 8);
        encoder.set_compute_pipeline_state(fast->pref_prescale_q_fast);
        encoder.set_input_array(aligned[0], 0);
        encoder.set_input_array(aligned[1], 1);
        encoder.set_input_array(aligned[2], 2);
        encoder.set_output_array(q_scaled, 3);
        encoder.set_output_array(q_row_scale, 4);
        encoder.set_output_array(need_exact_row, 5);
        encoder.set_bytes(params, 6);
        encoder.dispatch_threadgroups({kQueryHeads, q_blks, 1}, {256, 1, 1});
      } else {
        const Int8DecodeNaxFastParams params{nq, 1, 1, 0, scale_, scale_ * kLog2E, 0};
        encoder.set_compute_pipeline_state(fast->dec_prescale_q_fast);
        encoder.set_input_array(aligned[0], 0);
        encoder.set_input_array(aligned[1], 1);
        encoder.set_input_array(aligned[2], 2);
        encoder.set_output_array(q_scaled, 3);
        encoder.set_output_array(q_row_scale, 4);
        encoder.set_output_array(need_exact_row, 5);
        encoder.set_bytes(params, 6);
        encoder.dispatch_threadgroups({kKvHeads, 6, 1}, {256, 1, 1});
      }
      return;
    }

    if (is_prefill_) {
      const Int8PrefillNaxParams params{nq, nq_pad, 1, 0, 1, scale_, 0};
      const size_t q_blks = static_cast<size_t>(nq_pad / 8);
      encoder.set_compute_pipeline_state(pipelines.pref_prescale_q);
      encoder.set_input_array(aligned[0], 0);
      encoder.set_input_array(aligned[1], 1);
      encoder.set_input_array(aligned[2], 2);
      encoder.set_output_array(q_scaled, 3);
      encoder.set_output_array(q_row_scale, 4);
      encoder.set_output_array(need_exact_row, 5);
      encoder.set_bytes(params, 6);
      encoder.dispatch_threadgroups({kQueryHeads, q_blks, 1}, {256, 1, 1});
    } else {
      const Int8DecodeNaxParams params{nq, 1, 1, 0, 1, scale_, 0};
      encoder.set_compute_pipeline_state(pipelines.dec_prescale_q);
      encoder.set_input_array(aligned[0], 0);
      encoder.set_input_array(aligned[1], 1);
      encoder.set_input_array(aligned[2], 2);
      encoder.set_output_array(q_scaled, 3);
      encoder.set_output_array(q_row_scale, 4);
      encoder.set_output_array(need_exact_row, 5);
      encoder.set_bytes(params, 6);
      encoder.dispatch_threadgroups({kKvHeads, 6, 1}, {256, 1, 1});
    }
  }

 private:
  float scale_;
  bool is_prefill_;
  bool fast_mode_;
};

#endif  // ORT_MLX_HAS_METAL4_NAX

}  // namespace

extern "C" int onnxrt_mlx_architecture_supports_nax(const char* arch_name) {
  return ort_mlx::architecture_supports_nax(arch_name) ? 1 : 0;
}

extern "C" int onnxrt_mlx_supports_metal4_nax(mlx_stream stream) {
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
    (void)load_nax_pipelines(device);
    return 1;
  } catch (...) {
    return 0;
  }
#else
  (void)stream;
  return 0;
#endif
}

extern "C" int onnxrt_mlx_int8_paged_decode_nax(
    mlx_array* result,
    const mlx_array* arrays,
    float scale,
    int partitions,
    int scatter_inplace,
    int pv_mode,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    std::vector<mx::array> inputs;
    inputs.reserve(9);
    for (int i = 0; i < 9; ++i) {
      const auto& raw = *static_cast<const mx::array*>(arrays[i].ctx);
      if (scatter_inplace != 0 && (i == 1 || i == 2)) {
        inputs.push_back(raw);
      } else {
        inputs.push_back(ensure_aligned_16(raw, execution));
      }
    }
    const mx::Shape out_shape{inputs[0].shape(2), inputs[0].shape(1) * inputs[0].shape(3)};
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<Int8PagedDecodeNax>(
            execution, scale, partitions, scatter_inplace != 0, pv_mode),
        std::move(inputs));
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
  (void)arrays;
  (void)scale;
  (void)partitions;
  (void)scatter_inplace;
  (void)pv_mode;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX INT8 paged decode was not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_int8_paged_prefill_nax(
    mlx_array* result,
    const mlx_array* arrays,
    float scale,
    int scatter_inplace,
    int pv_mode,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    std::vector<mx::array> inputs;
    inputs.reserve(9);
    for (int i = 0; i < 9; ++i) {
      const auto& raw = *static_cast<const mx::array*>(arrays[i].ctx);
      if (scatter_inplace != 0 && (i == 1 || i == 2)) {
        inputs.push_back(raw);
      } else {
        inputs.push_back(ensure_aligned_16(raw, execution));
      }
    }
    const mx::Shape out_shape{inputs[0].shape(2), inputs[0].shape(1) * inputs[0].shape(3)};
    mx::array out(
        out_shape,
        mx::float16,
        std::make_shared<Int8PagedPrefillNax>(execution, scale, scatter_inplace != 0, pv_mode),
        std::move(inputs));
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
  (void)arrays;
  (void)scale;
  (void)scatter_inplace;
  (void)pv_mode;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX INT8 paged prefill was not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_int8_nax_prescale_probe(
    mlx_array* out_row_scale,
    mlx_array* out_need_exact,
    mlx_array query,
    mlx_array key_scales,
    mlx_array value_scales,
    float scale,
    int is_prefill,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    std::vector<mx::array> inputs;
    inputs.reserve(3);
    inputs.push_back(ensure_aligned_16(*static_cast<const mx::array*>(query.ctx), execution));
    inputs.push_back(ensure_aligned_16(*static_cast<const mx::array*>(key_scales.ctx), execution));
    inputs.push_back(ensure_aligned_16(*static_cast<const mx::array*>(value_scales.ctx), execution));
    const int nq = inputs[0].shape(2);
    const bool pref = (is_prefill != 0);
    const int nq_pad = pref ? ((nq + 7) / 8) * 8 : 8;
    auto outs = mx::array::make_arrays(
        {{kKvHeads, nq_pad * 6}, {kQueryHeads, nq}},
        {mx::float32, mx::uint8},
        std::make_shared<Int8NaxPrescaleProbe>(execution, scale, pref),
        std::move(inputs));
    if (out_row_scale->ctx) {
      *static_cast<mx::array*>(out_row_scale->ctx) = std::move(outs[0]);
    } else {
      out_row_scale->ctx = new mx::array(std::move(outs[0]));
    }
    if (out_need_exact->ctx) {
      *static_cast<mx::array*>(out_need_exact->ctx) = std::move(outs[1]);
    } else {
      out_need_exact->ctx = new mx::array(std::move(outs[1]));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_row_scale;
  (void)out_need_exact;
  (void)query;
  (void)key_scales;
  (void)value_scales;
  (void)scale;
  (void)is_prefill;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX prescale probe was not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_int8_nax_pv_stats_probe(
    mlx_array* out_result,
    mlx_array* out_pv_stats,
    mlx_array* out_need_exact,
    const mlx_array* arrays,
    float scale,
    int partitions,
    int scatter_inplace,
    int is_prefill,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    std::vector<mx::array> inputs;
    inputs.reserve(9);
    for (int i = 0; i < 9; ++i) {
      const auto& raw = *static_cast<const mx::array*>(arrays[i].ctx);
      if (scatter_inplace != 0 && (i == 1 || i == 2)) {
        inputs.push_back(raw);
      } else {
        inputs.push_back(ensure_aligned_16(raw, execution));
      }
    }
    const int nq = inputs[0].shape(2);
    const mx::Shape out_shape{nq, inputs[0].shape(1) * inputs[0].shape(3)};
    std::vector<mx::array> outs;
    if (is_prefill != 0) {
      const int nq_pad = ((nq + 7) / 8) * 8;
      outs = mx::array::make_arrays(
          {out_shape, {(nq_pad / 8) * kKvHeads, 3}, {kQueryHeads, nq}},
          {mx::float16, mx::uint32, mx::uint8},
          std::make_shared<Int8PagedPrefillNax>(
              execution, scale, scatter_inplace != 0, /*pv_mode=*/0, /*record_pv_stats=*/true),
          std::move(inputs));
    } else {
      outs = mx::array::make_arrays(
          {out_shape, {kKvHeads * partitions, 3}, {kQueryHeads, nq}},
          {mx::float16, mx::uint32, mx::uint8},
          std::make_shared<Int8PagedDecodeNax>(
              execution,
              scale,
              partitions,
              scatter_inplace != 0,
              /*pv_mode=*/0,
              /*record_pv_stats=*/true),
          std::move(inputs));
    }
    if (out_result->ctx) {
      *static_cast<mx::array*>(out_result->ctx) = std::move(outs[0]);
    } else {
      out_result->ctx = new mx::array(std::move(outs[0]));
    }
    if (out_pv_stats->ctx) {
      *static_cast<mx::array*>(out_pv_stats->ctx) = std::move(outs[1]);
    } else {
      out_pv_stats->ctx = new mx::array(std::move(outs[1]));
    }
    if (out_need_exact->ctx) {
      *static_cast<mx::array*>(out_need_exact->ctx) = std::move(outs[2]);
    } else {
      out_need_exact->ctx = new mx::array(std::move(outs[2]));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_result;
  (void)out_pv_stats;
  (void)out_need_exact;
  (void)arrays;
  (void)scale;
  (void)partitions;
  (void)scatter_inplace;
  (void)is_prefill;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX pv_stats probe was not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_int8_nax_prescale_probe_fast(
    mlx_array* out_row_scale,
    mlx_array* out_need_exact,
    mlx_array query,
    mlx_array key_scales,
    mlx_array value_scales,
    float scale,
    int is_prefill,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    std::vector<mx::array> inputs;
    inputs.reserve(3);
    inputs.push_back(ensure_aligned_16(*static_cast<const mx::array*>(query.ctx), execution));
    inputs.push_back(ensure_aligned_16(*static_cast<const mx::array*>(key_scales.ctx), execution));
    inputs.push_back(ensure_aligned_16(*static_cast<const mx::array*>(value_scales.ctx), execution));
    const int nq = inputs[0].shape(2);
    const bool pref = (is_prefill != 0);
    const int nq_pad = pref ? ((nq + 7) / 8) * 8 : 8;
    const int q_tiles = pref ? (nq_pad / 8) : 1;
    auto outs = mx::array::make_arrays(
        {{kKvHeads, q_tiles * 48, 2}, {kQueryHeads, nq}},
        {mx::float32, mx::uint8},
        std::make_shared<Int8NaxPrescaleProbe>(execution, scale, pref, /*fast_mode=*/true),
        std::move(inputs));
    if (out_row_scale->ctx) {
      *static_cast<mx::array*>(out_row_scale->ctx) = std::move(outs[0]);
    } else {
      out_row_scale->ctx = new mx::array(std::move(outs[0]));
    }
    if (out_need_exact->ctx) {
      *static_cast<mx::array*>(out_need_exact->ctx) = std::move(outs[1]);
    } else {
      out_need_exact->ctx = new mx::array(std::move(outs[1]));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_row_scale;
  (void)out_need_exact;
  (void)query;
  (void)key_scales;
  (void)value_scales;
  (void)scale;
  (void)is_prefill;
  (void)stream;
  write_error(
      error, error_len, "Metal 4.0 NAX fast prescale probe was not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_int8_nax_fast_probe(
    mlx_array* out_result,
    mlx_array* out_need_exact,
    const mlx_array* arrays,
    float scale,
    int partitions,
    int scatter_inplace,
    int is_prefill,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    std::vector<mx::array> inputs;
    inputs.reserve(9);
    for (int i = 0; i < 9; ++i) {
      const auto& raw = *static_cast<const mx::array*>(arrays[i].ctx);
      if (scatter_inplace != 0 && (i == 1 || i == 2)) {
        inputs.push_back(raw);
      } else {
        inputs.push_back(ensure_aligned_16(raw, execution));
      }
    }
    const int nq = inputs[0].shape(2);
    const mx::Shape out_shape{nq, inputs[0].shape(1) * inputs[0].shape(3)};
    std::vector<mx::array> outs;
    if (is_prefill != 0) {
      outs = mx::array::make_arrays(
          {out_shape, {kQueryHeads, nq}},
          {mx::float16, mx::uint8},
          std::make_shared<Int8PagedPrefillNax>(
              execution,
              scale,
              scatter_inplace != 0,
              /*pv_mode=*/3,
              /*record_pv_stats=*/false,
              /*record_need_exact=*/true),
          std::move(inputs));
    } else {
      outs = mx::array::make_arrays(
          {out_shape, {kQueryHeads, nq}},
          {mx::float16, mx::uint8},
          std::make_shared<Int8PagedDecodeNax>(
              execution,
              scale,
              partitions,
              scatter_inplace != 0,
              /*pv_mode=*/3,
              /*record_pv_stats=*/false,
              /*record_need_exact=*/true),
          std::move(inputs));
    }
    if (out_result->ctx) {
      *static_cast<mx::array*>(out_result->ctx) = std::move(outs[0]);
    } else {
      out_result->ctx = new mx::array(std::move(outs[0]));
    }
    if (out_need_exact->ctx) {
      *static_cast<mx::array*>(out_need_exact->ctx) = std::move(outs[1]);
    } else {
      out_need_exact->ctx = new mx::array(std::move(outs[1]));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_result;
  (void)out_need_exact;
  (void)arrays;
  (void)scale;
  (void)partitions;
  (void)scatter_inplace;
  (void)is_prefill;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX fast probe was not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_int8_nax_fast_stats_probe(
    mlx_array* out_result,
    mlx_array* out_need_exact,
    mlx_array* out_fast_stats,
    const mlx_array* arrays,
    float scale,
    int partitions,
    int scatter_inplace,
    int is_prefill,
    mlx_stream stream,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    auto& device = mx::metal::device(execution.device);
    if (!try_load_nax_fast_pipelines(device)) {
      write_error(error, error_len, "INT8 NAX fast stats unavailable: fast pipeline failed to load");
      return 1;
    }
    std::vector<mx::array> inputs;
    inputs.reserve(9);
    for (int i = 0; i < 9; ++i) {
      const auto& raw = *static_cast<const mx::array*>(arrays[i].ctx);
      if (scatter_inplace != 0 && (i == 1 || i == 2)) {
        inputs.push_back(raw);
      } else {
        inputs.push_back(ensure_aligned_16(raw, execution));
      }
    }
    const int nq = inputs[0].shape(2);
    const int q_tiles = (is_prefill != 0) ? ((nq + 7) / 8) : 1;
    const mx::Shape out_shape{nq, inputs[0].shape(1) * inputs[0].shape(3)};
    std::vector<mx::array> outs;
    if (is_prefill != 0) {
      outs = mx::array::make_arrays(
          {out_shape, {kQueryHeads, nq}, {q_tiles * kKvHeads, 3}},
          {mx::float16, mx::uint8, mx::uint32},
          std::make_shared<Int8PagedPrefillNax>(
              execution,
              scale,
              scatter_inplace != 0,
              /*pv_mode=*/3,
              /*record_pv_stats=*/false,
              /*record_need_exact=*/true,
              /*record_fast_stats=*/true),
          std::move(inputs));
    } else {
      outs = mx::array::make_arrays(
          {out_shape, {kQueryHeads, nq}, {kKvHeads * partitions, 3}},
          {mx::float16, mx::uint8, mx::uint32},
          std::make_shared<Int8PagedDecodeNax>(
              execution,
              scale,
              partitions,
              scatter_inplace != 0,
              /*pv_mode=*/3,
              /*record_pv_stats=*/false,
              /*record_need_exact=*/true,
              /*record_fast_stats=*/true),
          std::move(inputs));
    }
    if (out_result->ctx) {
      *static_cast<mx::array*>(out_result->ctx) = std::move(outs[0]);
    } else {
      out_result->ctx = new mx::array(std::move(outs[0]));
    }
    if (out_need_exact->ctx) {
      *static_cast<mx::array*>(out_need_exact->ctx) = std::move(outs[1]);
    } else {
      out_need_exact->ctx = new mx::array(std::move(outs[1]));
    }
    if (out_fast_stats->ctx) {
      *static_cast<mx::array*>(out_fast_stats->ctx) = std::move(outs[2]);
    } else {
      out_fast_stats->ctx = new mx::array(std::move(outs[2]));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)out_result;
  (void)out_need_exact;
  (void)out_fast_stats;
  (void)arrays;
  (void)scale;
  (void)partitions;
  (void)scatter_inplace;
  (void)is_prefill;
  (void)stream;
  write_error(error, error_len, "Metal 4.0 NAX fast stats probe was not compiled into this build");
  return 1;
#endif
}

extern "C" int onnxrt_mlx_int8_nax_fast_occupancy_probe(
    mlx_stream stream,
    uint32_t* out_dec_max_threads,
    uint32_t* out_dec_static_tg_bytes,
    uint32_t* out_pref_max_threads,
    uint32_t* out_pref_static_tg_bytes,
    char* error,
    size_t error_len) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    auto& device = mx::metal::device(execution.device);
    const auto* fast = try_load_nax_fast_pipelines(device);
    if (!fast || !fast->dec_nax_fast || !fast->pref_nax_fast) {
      write_error(error, error_len, "INT8 NAX fast pipelines unavailable");
      return 1;
    }
    if (out_dec_max_threads) {
      *out_dec_max_threads =
          static_cast<uint32_t>(fast->dec_nax_fast->maxTotalThreadsPerThreadgroup());
    }
    if (out_dec_static_tg_bytes) {
      *out_dec_static_tg_bytes =
          static_cast<uint32_t>(fast->dec_nax_fast->staticThreadgroupMemoryLength());
    }
    if (out_pref_max_threads) {
      *out_pref_max_threads =
          static_cast<uint32_t>(fast->pref_nax_fast->maxTotalThreadsPerThreadgroup());
    }
    if (out_pref_static_tg_bytes) {
      *out_pref_static_tg_bytes =
          static_cast<uint32_t>(fast->pref_nax_fast->staticThreadgroupMemoryLength());
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(error, error_len, e.what());
    return 1;
  }
#else
  (void)stream;
  (void)out_dec_max_threads;
  (void)out_dec_static_tg_bytes;
  (void)out_pref_max_threads;
  (void)out_pref_static_tg_bytes;
  write_error(error, error_len, "Metal 4.0 NAX occupancy probe was not compiled into this build");
  return 1;
#endif
}

extern "C" void onnxrt_mlx_int8_nax_set_force_fast_load_failure(int enable) {
#ifdef ORT_MLX_HAS_METAL4_NAX
  g_force_nax_fast_load_failure.store(enable != 0, std::memory_order_release);
#else
  (void)enable;
#endif
}
