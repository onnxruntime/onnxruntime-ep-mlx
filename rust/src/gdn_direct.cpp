#include <mlx/backend/metal/device.h>
#include <mlx/c/array.h>
#include <mlx/c/stream.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>

#include <dispatch/dispatch.h>

#include <cstring>
#include <stdexcept>
#include <vector>

namespace mx = mlx::core;

namespace {

constexpr unsigned char kGdnDirectMetallib[] = {
#include "gdn_direct.inc"
};

struct GdnDirectParams {
  int B;
  int N;
  int H;
  int HQ;
  int K;
  int V;
  int WIDTH;
  int CAP;
  int ACTIVE;
  int DECAY;
  int BETA;
  int RETRIEVE;
  int SOFTPLUS;
  int SIGMOID;
  int NORM;
  int WRITE_SENTINEL;
  int DECAY_F16;
  int BETA_F16;
  float scale;
};

struct CausalConvDirectParams {
  int B;
  int N;
  int C;
  int K;
  int L;
  int D;
  int BIAS;
  int CAP;
  int SILU;
  int WRITE_SENTINEL;
};

MTL::Library* load_gdn_direct_library(mx::metal::Device& device) {
  static const auto library = [&device] {
    auto data = dispatch_data_create(
        kGdnDirectMetallib, sizeof(kGdnDirectMetallib), nullptr,
        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NS::Error* error = nullptr;
    auto lib = NS::TransferPtr(device.mtl_device()->newLibrary(data, &error));
    dispatch_release(data);
    if (!lib) {
      throw std::runtime_error(
          error ? error->localizedDescription()->utf8String()
                : "Failed to load GDN direct Metal library");
    }
    return lib;
  }();
  return library.get();
}

class GatedDeltaNetDirect : public mx::Primitive {
 public:
  GatedDeltaNetDirect(
      mx::Stream stream,
      int hq,
      int cap,
      int active,
      int decay,
      int beta,
      int retrieve,
      int softplus,
      int sigmoid,
      int norm,
      int paired,
      int direct_state,
      int direct_updates,
      float scale)
      : Primitive(stream),
        hq_(hq),
        cap_(cap),
        active_(active),
        decay_(decay),
        beta_(beta),
        retrieve_(retrieve),
        softplus_(softplus),
        sigmoid_(sigmoid),
        norm_(norm),
        paired_(paired),
        direct_state_(direct_state),
        direct_updates_(direct_updates),
        scale_(scale) {}

  const char* name() const override { return "OrtMlxGatedDeltaNetDirect"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* g = dynamic_cast<const GatedDeltaNetDirect*>(&other);
    return g && g->hq_ == hq_ && g->cap_ == cap_ && g->active_ == active_ &&
           g->decay_ == decay_ && g->beta_ == beta_ && g->retrieve_ == retrieve_ &&
           g->softplus_ == softplus_ && g->sigmoid_ == sigmoid_ && g->norm_ == norm_ &&
           g->paired_ == paired_ && g->direct_state_ == direct_state_ &&
           g->direct_updates_ == direct_updates_ && g->scale_ == scale_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    const int n = inputs[0].shape(0);
    const int b = inputs[2].shape(0);
    const int h = inputs[2].shape(1);
    const int v = inputs[2].shape(2);
    const int k = inputs[2].shape(3);
    std::vector<mx::Shape> out = {{n, h, v}};
    out.push_back(direct_state_ ? mx::Shape{1} : mx::Shape{b, h, v, k});
    if (cap_ > 0) {
      out.push_back(direct_updates_ ? mx::Shape{1}
                                    : mx::Shape{b, cap_ * (h + hq_ * k + h * v)});
    }
    return out;
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("OrtMlxGatedDeltaNetDirect is Metal-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    // inputs: [0:qkv, 1:offsets, 2:initial, 3:decay, 4:beta, 5:a_log, 6:dt_bias,
    //          7:counts, 8:active, 9:dst_state, 10:dst_updates]
    if (inputs.size() != 11) {
      throw std::runtime_error("OrtMlxGatedDeltaNetDirect expects 11 inputs");
    }
    for (int i = 0; i < 9; ++i) {
      if (!inputs[i].flags().row_contiguous) {
        throw std::runtime_error("OrtMlxGatedDeltaNetDirect requires row-contiguous inputs");
      }
    }
    const auto& qkv = inputs[0];
    const auto& initial = inputs[2];
    const auto& dst_state = inputs[9];
    const auto& dst_updates = inputs[10];
    if (qkv.dtype() != mx::float16 || initial.dtype() != mx::float32) {
      throw std::runtime_error("OrtMlxGatedDeltaNetDirect requires f16 qkv and f32 state");
    }
    const int n = qkv.shape(0);
    const int width = qkv.shape(1);
    const int b = initial.shape(0);
    const int h = initial.shape(1);
    const int v = initial.shape(2);
    const int k = initial.shape(3);
    const bool use_tg = (k == 128) && (v % 16 == 0) && (n <= 8) && (cap_ <= 8);
    if (k != 128 || (!use_tg && paired_ && (v % 2 != 0))) {
      throw std::runtime_error("OrtMlxGatedDeltaNetDirect requires K=128 (and even V when paired)");
    }
    if (direct_state_) {
      if (!dst_state.flags().row_contiguous || dst_state.dtype() != mx::float32 ||
          dst_state.shape() != initial.shape()) {
        throw std::runtime_error("OrtMlxGatedDeltaNetDirect dst_state mismatch");
      }
      if (dst_state.data<void>() == initial.data<void>()) {
        throw std::runtime_error("OrtMlxGatedDeltaNetDirect forbids aliasing initial and dst_state");
      }
    }
    const bool direct_upd = (cap_ > 0) && (direct_updates_ != 0);
    if (direct_upd) {
      const mx::Shape expected_upd = {b, cap_ * (h + hq_ * k + h * v)};
      if (!dst_updates.flags().row_contiguous || dst_updates.dtype() != mx::float32 ||
          dst_updates.shape() != expected_upd) {
        throw std::runtime_error("OrtMlxGatedDeltaNetDirect dst_updates mismatch");
      }
      if (dst_updates.data<void>() == initial.data<void>() ||
          (direct_state_ && dst_updates.data<void>() == dst_state.data<void>())) {
        throw std::runtime_error(
            "OrtMlxGatedDeltaNetDirect forbids aliasing dst_updates with initial or dst_state");
      }
    }

    outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
    if (cap_ > 0) {
      if (direct_state_ && direct_upd) {
        outputs[2].copy_shared_buffer(outputs[1]);
      } else {
        outputs[2].set_data(mx::allocator::malloc(outputs[2].nbytes()));
      }
    }

    if (decay_ && inputs[3].dtype() != mx::float16 && inputs[3].dtype() != mx::float32) {
      throw std::runtime_error("OrtMlxGatedDeltaNetDirect requires f16 or f32 decay");
    }
    if (beta_ && inputs[4].dtype() != mx::float16 && inputs[4].dtype() != mx::float32) {
      throw std::runtime_error("OrtMlxGatedDeltaNetDirect requires f16 or f32 beta");
    }
    const int write_sentinel = (direct_state_ || direct_upd) ? 1 : 0;
    const int decay_f16 = (decay_ && inputs[3].dtype() == mx::float16) ? 1 : 0;
    const int beta_f16 = (beta_ && inputs[4].dtype() == mx::float16) ? 1 : 0;
    const GdnDirectParams params{
        b, n, h, hq_, k, v, width, cap_, active_,
        decay_, beta_, retrieve_, softplus_, sigmoid_, norm_, write_sentinel,
        decay_f16, beta_f16, scale_};
    const auto execution = stream();
    auto& device = mx::metal::device(execution.device);
    auto* library = load_gdn_direct_library(device);
    const char* kname = nullptr;
    if (use_tg) {
      kname = cap_ > 0 ? "ort_mlx_gdn_direct_f16_k128_tg_cap"
                       : "ort_mlx_gdn_direct_f16_k128_tg_nocap";
    } else {
      kname = cap_ > 0 ? (paired_ ? "ort_mlx_gdn_direct_f16_k128_cap_paired"
                                  : "ort_mlx_gdn_direct_f16_k128_cap")
                       : (paired_ ? "ort_mlx_gdn_direct_f16_k128_nocap_paired"
                                  : "ort_mlx_gdn_direct_f16_k128_nocap");
    }
    auto* kernel = device.get_kernel(kname, library);
    auto& encoder = mx::metal::get_command_encoder(execution);
    encoder.set_compute_pipeline_state(kernel);
    for (int i = 0; i < 9; ++i) {
      encoder.set_input_array(inputs[i], i);
    }
    encoder.set_output_array(outputs[0], 9);
    if (direct_state_) {
      encoder.set_output_array(outputs[1], 10);
    } else if (direct_upd) {
      encoder.set_output_array(outputs[2], 10);
    } else {
      encoder.set_output_array(outputs[0], 10);
    }
    if (direct_state_) {
      encoder.set_output_array(const_cast<mx::array&>(dst_state), 11);
    } else {
      encoder.set_output_array(outputs[1], 11);
    }
    if (cap_ > 0) {
      if (direct_upd) {
        encoder.set_output_array(const_cast<mx::array&>(dst_updates), 12);
      } else {
        encoder.set_output_array(outputs[2], 12);
      }
    } else {
      encoder.set_output_array(outputs[0], 12);
    }
    encoder.set_bytes(params, 13);

    const size_t tg = 256;
    if (use_tg) {
      const size_t groups = size_t(b) * size_t(h) * (size_t(v) / 16);
      encoder.dispatch_threadgroups({groups, 1, 1}, {tg, 1, 1});
    } else {
      const size_t total_threads =
          (size_t(b) * size_t(h) * size_t(v) * 32) / (paired_ ? 2 : 1);
      const size_t groups = (total_threads + tg - 1) / tg;
      encoder.dispatch_threadgroups({groups, 1, 1}, {tg, 1, 1});
    }
  }

 private:
  int hq_;
  int cap_;
  int active_;
  int decay_;
  int beta_;
  int retrieve_;
  int softplus_;
  int sigmoid_;
  int norm_;
  int paired_;
  int direct_state_;
  int direct_updates_;
  float scale_;
};

class VarlenCausalConvDirect : public mx::Primitive {
 public:
  VarlenCausalConvDirect(
      mx::Stream stream,
      int dilation,
      int has_bias,
      int cap,
      int silu,
      int direct_final,
      int direct_updates)
      : Primitive(stream),
        dilation_(dilation),
        has_bias_(has_bias),
        cap_(cap),
        silu_(silu),
        direct_final_(direct_final),
        direct_updates_(direct_updates) {}

  const char* name() const override { return "OrtMlxCausalConvDirect"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* c = dynamic_cast<const VarlenCausalConvDirect*>(&other);
    return c && c->dilation_ == dilation_ && c->has_bias_ == has_bias_ && c->cap_ == cap_ &&
           c->silu_ == silu_ && c->direct_final_ == direct_final_ &&
           c->direct_updates_ == direct_updates_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    const int n = inputs[0].shape(0);
    const int ch = inputs[0].shape(1);
    const int b = inputs[3].shape(0);
    const int l = inputs[3].shape(2);
    std::vector<mx::Shape> out = {{n, ch}};
    out.push_back(direct_final_ ? mx::Shape{1} : mx::Shape{b, ch, l});
    if (cap_ > 0) {
      out.push_back(direct_updates_ ? mx::Shape{1} : mx::Shape{b, cap_, ch});
    }
    return out;
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("OrtMlxCausalConvDirect is Metal-only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    // inputs: [0:input, 1:weight, 2:offsets, 3:initial, 4:bias, 5:counts,
    //          6:dst_final, 7:dst_updates]
    if (inputs.size() != 8) {
      throw std::runtime_error("OrtMlxCausalConvDirect expects 8 inputs");
    }
    for (int i = 0; i < 6; ++i) {
      if (!inputs[i].flags().row_contiguous) {
        throw std::runtime_error("OrtMlxCausalConvDirect requires row-contiguous inputs");
      }
    }
    const auto& input = inputs[0];
    const auto& weight = inputs[1];
    const auto& initial = inputs[3];
    const auto& bias = inputs[4];
    const auto& dst_final = inputs[6];
    const auto& dst_updates = inputs[7];
    if (input.dtype() != mx::float16 || weight.dtype() != mx::float16 ||
        initial.dtype() != mx::float16 || bias.dtype() != mx::float16) {
      throw std::runtime_error("OrtMlxCausalConvDirect requires float16 tensors");
    }
    const int n = input.shape(0);
    const int ch = input.shape(1);
    const int k = weight.shape(2);
    const int b = initial.shape(0);
    const int l = initial.shape(2);
    if (direct_final_) {
      if (!dst_final.flags().row_contiguous || dst_final.dtype() != mx::float16 ||
          dst_final.shape() != initial.shape()) {
        throw std::runtime_error("OrtMlxCausalConvDirect dst_final mismatch");
      }
      if (dst_final.data<void>() == initial.data<void>() ||
          dst_final.data<void>() == input.data<void>()) {
        throw std::runtime_error(
            "OrtMlxCausalConvDirect forbids aliasing dst_final with input or initial");
      }
    }
    const bool direct_upd = (cap_ > 0) && (direct_updates_ != 0);
    if (direct_upd) {
      const mx::Shape expected_upd = {b, cap_, ch};
      if (!dst_updates.flags().row_contiguous || dst_updates.dtype() != mx::float16 ||
          dst_updates.shape() != expected_upd) {
        throw std::runtime_error("OrtMlxCausalConvDirect dst_updates mismatch");
      }
      if (dst_updates.data<void>() == initial.data<void>() ||
          dst_updates.data<void>() == input.data<void>() ||
          (direct_final_ && dst_updates.data<void>() == dst_final.data<void>())) {
        throw std::runtime_error(
            "OrtMlxCausalConvDirect forbids aliasing dst_updates with input, initial or dst_final");
      }
    }

    outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
    if (cap_ > 0) {
      if (direct_final_ && direct_upd) {
        outputs[2].copy_shared_buffer(outputs[1]);
      } else {
        outputs[2].set_data(mx::allocator::malloc(outputs[2].nbytes()));
      }
    }

    const int write_sentinel = (direct_final_ || direct_upd) ? 1 : 0;
    const CausalConvDirectParams params{
        b, n, ch, k, l, dilation_, has_bias_, cap_, silu_, write_sentinel};
    const auto execution = stream();
    auto& device = mx::metal::device(execution.device);
    auto* library = load_gdn_direct_library(device);
    const char* kname = cap_ > 0 ? "ort_mlx_causal_conv_direct_f16_cap"
                                 : "ort_mlx_causal_conv_direct_f16_nocap";
    auto* kernel = device.get_kernel(kname, library);
    auto& encoder = mx::metal::get_command_encoder(execution);
    encoder.set_compute_pipeline_state(kernel);
    for (int i = 0; i < 6; ++i) {
      encoder.set_input_array(inputs[i], i);
    }
    encoder.set_output_array(outputs[0], 6);
    if (direct_final_) {
      encoder.set_output_array(outputs[1], 7);
    } else if (direct_upd) {
      encoder.set_output_array(outputs[2], 7);
    } else {
      encoder.set_output_array(outputs[0], 7);
    }
    if (direct_final_) {
      encoder.set_output_array(const_cast<mx::array&>(dst_final), 8);
    } else {
      encoder.set_output_array(outputs[1], 8);
    }
    if (cap_ > 0) {
      if (direct_upd) {
        encoder.set_output_array(const_cast<mx::array&>(dst_updates), 9);
      } else {
        encoder.set_output_array(outputs[2], 9);
      }
    } else {
      encoder.set_output_array(outputs[0], 9);
    }
    encoder.set_bytes(params, 10);

    const size_t total_threads = size_t(b) * size_t(ch);
    const size_t tg = 256;
    const size_t groups = (total_threads + tg - 1) / tg;
    encoder.dispatch_threadgroups({groups, 1, 1}, {tg, 1, 1});
  }

 private:
  int dilation_;
  int has_bias_;
  int cap_;
  int silu_;
  int direct_final_;
  int direct_updates_;
};

}  // namespace

extern "C" int ort_mlx_gated_delta_direct(
    mlx_array* out_output,
    mlx_array* out_state,
    mlx_array* out_updates,
    const mlx_array* arrays,
    int hq,
    int cap,
    int active,
    int decay,
    int beta,
    int retrieve,
    int softplus,
    int sigmoid,
    int norm,
    int paired,
    int direct_state,
    int direct_updates,
    float scale,
    mlx_stream stream,
    char* error,
    size_t error_len) {
  auto store = [](mlx_array* dst, mx::array&& src) {
    if (dst->ctx) {
      *static_cast<mx::array*>(dst->ctx) = std::move(src);
    } else {
      dst->ctx = new mx::array(std::move(src));
    }
  };
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    std::vector<mx::array> inputs;
    inputs.reserve(11);
    for (int i = 0; i < 9; ++i) {
      const auto& a = *static_cast<const mx::array*>(arrays[i].ctx);
      inputs.push_back(mx::contiguous(a, false, execution));
    }
    inputs.push_back(
        direct_state ? *static_cast<const mx::array*>(arrays[9].ctx) : inputs[2]);
    inputs.push_back(
        (cap > 0 && direct_updates) ? *static_cast<const mx::array*>(arrays[10].ctx) : inputs[2]);
    const int n = inputs[0].shape(0);
    const int b = inputs[2].shape(0);
    const int h = inputs[2].shape(1);
    const int v = inputs[2].shape(2);
    const int k = inputs[2].shape(3);
    std::vector<mx::Shape> shapes = {{n, h, v}};
    std::vector<mx::Dtype> dtypes = {mx::float16};
    if (direct_state) {
      shapes.push_back({1});
      dtypes.push_back(mx::uint8);
    } else {
      shapes.push_back({b, h, v, k});
      dtypes.push_back(mx::float32);
    }
    if (cap > 0) {
      if (direct_updates) {
        shapes.push_back({1});
        dtypes.push_back(mx::uint8);
      } else {
        shapes.push_back({b, cap * (h + hq * k + h * v)});
        dtypes.push_back(mx::float32);
      }
    }
    auto outs = mx::array::make_arrays(
        shapes,
        dtypes,
        std::make_shared<GatedDeltaNetDirect>(
            execution, hq, cap, active, decay, beta, retrieve, softplus, sigmoid, norm, paired,
            direct_state, direct_updates, scale),
        std::move(inputs));
    store(out_output, std::move(outs[0]));
    store(out_state, std::move(outs[1]));
    if (cap > 0 && out_updates != nullptr) {
      store(out_updates, std::move(outs[2]));
    }
    return 0;
  } catch (const std::exception& e) {
    if (error && error_len > 0) {
      std::strncpy(error, e.what(), error_len - 1);
      error[error_len - 1] = '\0';
    }
    return 1;
  } catch (...) {
    if (error && error_len > 0) {
      std::strncpy(error, "unknown error in ort_mlx_gated_delta_direct", error_len - 1);
      error[error_len - 1] = '\0';
    }
    return 1;
  }
}

extern "C" int ort_mlx_causal_conv_direct(
    mlx_array* out_output,
    mlx_array* out_final,
    mlx_array* out_updates,
    const mlx_array* arrays,
    int dilation,
    int has_bias,
    int cap,
    int silu,
    int direct_final,
    int direct_updates,
    mlx_stream stream,
    char* error,
    size_t error_len) {
  auto store = [](mlx_array* dst, mx::array&& src) {
    if (dst->ctx) {
      *static_cast<mx::array*>(dst->ctx) = std::move(src);
    } else {
      dst->ctx = new mx::array(std::move(src));
    }
  };
  try {
    const auto execution = *static_cast<const mx::Stream*>(stream.ctx);
    std::vector<mx::array> inputs;
    inputs.reserve(8);
    for (int i = 0; i < 6; ++i) {
      const auto& a = *static_cast<const mx::array*>(arrays[i].ctx);
      inputs.push_back(mx::contiguous(a, false, execution));
    }
    inputs.push_back(
        direct_final ? *static_cast<const mx::array*>(arrays[6].ctx) : inputs[3]);
    inputs.push_back(
        (cap > 0 && direct_updates) ? *static_cast<const mx::array*>(arrays[7].ctx) : inputs[3]);
    const int n = inputs[0].shape(0);
    const int ch = inputs[0].shape(1);
    const int b = inputs[3].shape(0);
    const int l = inputs[3].shape(2);
    std::vector<mx::Shape> shapes = {{n, ch}};
    std::vector<mx::Dtype> dtypes = {mx::float16};
    if (direct_final) {
      shapes.push_back({1});
      dtypes.push_back(mx::uint8);
    } else {
      shapes.push_back({b, ch, l});
      dtypes.push_back(mx::float16);
    }
    if (cap > 0) {
      if (direct_updates) {
        shapes.push_back({1});
        dtypes.push_back(mx::uint8);
      } else {
        shapes.push_back({b, cap, ch});
        dtypes.push_back(mx::float16);
      }
    }
    auto outs = mx::array::make_arrays(
        shapes,
        dtypes,
        std::make_shared<VarlenCausalConvDirect>(
            execution, dilation, has_bias, cap, silu, direct_final, direct_updates),
        std::move(inputs));
    store(out_output, std::move(outs[0]));
    store(out_final, std::move(outs[1]));
    if (cap > 0 && out_updates != nullptr) {
      store(out_updates, std::move(outs[2]));
    }
    return 0;
  } catch (const std::exception& e) {
    if (error && error_len > 0) {
      std::strncpy(error, e.what(), error_len - 1);
      error[error_len - 1] = '\0';
    }
    return 1;
  } catch (...) {
    if (error && error_len > 0) {
      std::strncpy(error, "unknown error in ort_mlx_causal_conv_direct", error_len - 1);
      error[error_len - 1] = '\0';
    }
    return 1;
  }
}
