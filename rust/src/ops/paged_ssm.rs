//! Device-resident packed SSM kernels. Metadata stays on the GPU across decode calls.
//! Contracts follow ORT CUDA's `gated_delta_net_impl.cu` and
//! `varlen_causal_conv_with_state_impl.cu`, including compact transition capture.

use std::ffi::{CStr, c_char};

use crate::engine::{MlxError, NodeDesc, Src, TranslationContext};
use crate::mlx::Array;
use crate::registry::{
    ClaimResult, K_ANY_OPSET, NodeView, OpRegistration, OpRegistry, is_mlx_float,
};
use crate::sys::{mlx, ort};
use crate::{deny, require};

unsafe extern "C" {
    fn ort_mlx_gated_delta_direct(
        out_output: *mut mlx::mlx_array,
        out_state: *mut mlx::mlx_array,
        out_updates: *mut mlx::mlx_array,
        inputs: *const mlx::mlx_array,
        hq: i32,
        cap: i32,
        has_active: i32,
        decay: i32,
        beta: i32,
        retrieve: i32,
        softplus: i32,
        sigmoid: i32,
        norm: i32,
        paired: i32,
        direct_state: i32,
        direct_updates: i32,
        scale: f32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;

    fn ort_mlx_causal_conv_direct(
        out_output: *mut mlx::mlx_array,
        out_final: *mut mlx::mlx_array,
        out_updates: *mut mlx::mlx_array,
        inputs: *const mlx::mlx_array,
        dilation: i32,
        has_bias: i32,
        cap: i32,
        silu: i32,
        direct_final: i32,
        direct_updates: i32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
}

const FLOAT: ort::ONNXTensorElementDataType =
    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
const FLOAT16: ort::ONNXTensorElementDataType =
    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
const INT32: ort::ONNXTensorElementDataType =
    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;

fn compatible(actual: &[i64], expected: &[i64]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(&a, &b)| a < 0 || b < 0 || a == b)
}

const CONV: &str = r#"
    uint c = thread_position_in_grid.x % C;
    uint b = thread_position_in_grid.x / C;
    if (b >= B) return;
    int start = offsets[b], end = offsets[b + 1];
    if (offsets[0] != 0 || offsets[B] != N ||
        start < 0 || end < start || end > N) return;
    // CAPTURE_INIT
    for (int t = start; t < end; ++t) {
        // CAPTURE_STEP
        float sum = BIAS ? float(bias[c]) : 0.0f;
        for (int j = 0; j < K; ++j) {
            int local = t - start - (K - 1 - j) * D;
            float x = local >= 0 ? float(input[(start + local) * C + c])
                                : float(initial[(b * C + c) * L + L + local]);
            sum += x * float(weight[c * K + j]);
        }
        if (SILU) sum = sum / (1.0f + precise::exp(-sum));
        output[t * C + c] = T(sum);
    }
    for (int j = 0; j < L; ++j) {
        int local = end - start - L + j;
        final[(b * C + c) * L + j] = local >= 0
            ? input[(start + local) * C + c]
            : initial[(b * C + c) * L + L + local];
    }
"#;

const CONV_CAPTURE_INIT: &str = r#"
    int captured = max(0, min(min(counts[b], CAP), end - start));
    for (int i = 0; i < CAP; ++i) updates[(size_t(b) * CAP + i) * C + c] = T(0);
"#;

const CONV_CAPTURE_STEP: &str = r#"
    if (t - start < captured)
        updates[(size_t(b) * CAP + t - start) * C + c] = input[size_t(t) * C + c];
"#;

const DELTA_PREPARE: &str = r#"
    uint lane = thread_position_in_grid.x % 32;
    uint index = thread_position_in_grid.x / 32;
    if (index >= size_t(N) * H) return;
    uint h = index % H, t = index / H;
    if (h < HQ) {
        float q[(K + 31) / 32], k[(K + 31) / 32];
        float nq = 0.0f, nk = 0.0f;
        for (uint j = 0; j < (K + 31) / 32; ++j) {
            uint ki = lane + 32 * j;
            q[j] = ki < K ? float(qkv[size_t(t) * WIDTH + h * K + ki]) : 0.0f;
            k[j] = ki < K ? float(qkv[size_t(t) * WIDTH + HQ * K + h * K + ki]) : 0.0f;
            nq += q[j] * q[j];
            nk += k[j] * k[j];
        }
        float rq = NORM ? rsqrt(simd_sum(nq) + 1e-12f) : 1.0f;
        float rk = NORM ? rsqrt(simd_sum(nk) + 1e-12f) : 1.0f;
        for (uint j = 0; j < (K + 31) / 32; ++j) {
            uint ki = lane + 32 * j;
            if (ki < K) {
                output[(size_t(t) * HQ + h) * K + ki] = q[j] * rq;
                output[((size_t(N) + t) * HQ + h) * K + ki] = k[j] * rk;
            }
        }
    }
    if (lane == 0) {
        float g = 1.0f;
        if (DECAY) {
            float x = decay[t * H + h];
            if (SOFTPLUS) {
                x += dt_bias[h];
                x = -precise::exp(a_log[h]) *
                    (max(x, 0.0f) + precise::log(1.0f + precise::exp(-abs(x))));
            }
            g = precise::exp(x);
        }
        final[size_t(t) * H + h] = g;
        float rate = BETA ? beta[t * H + h] : 1.0f;
        if (BETA && SIGMOID) rate = 1.0f / (1.0f + precise::exp(-rate));
        final[(size_t(N) + t) * H + h] = rate;
    }
"#;

const DELTA: &str = r#"
    size_t column = thread_position_in_grid.x / 32;
    uint lane = thread_position_in_grid.x % 32;
    if (column >= size_t(B) * H * V) return;
    uint vi = column % V, h = (column / V) % H, b = column / (V * H);
    uint kh = h / (H / HQ);
    int start = offsets[b], end = offsets[b + 1];
    if (offsets[0] != 0 || offsets[B] != N ||
        start < 0 || end < start || end > N) return;
    float state[(K + 31) / 32];
    for (uint j = 0; j < (K + 31) / 32; ++j) {
        uint ki = lane + 32 * j;
        state[j] = ki < K ? initial[column * K + ki] : 0.0f;
    }
    // CAPTURE_INIT
    for (int t = start; t < end; ++t) {
        float q[(K + 31) / 32], k[(K + 31) / 32];
        float rq = 1.0f, rk = 1.0f, g = 1.0f;
        if (PREPARED) {
            for (uint j = 0; j < (K + 31) / 32; ++j) {
                uint ki = lane + 32 * j;
                q[j] = ki < K ? normalized_qk[(size_t(t) * HQ + kh) * K + ki] : 0.0f;
                k[j] = ki < K ? normalized_qk[((size_t(N) + t) * HQ + kh) * K + ki] : 0.0f;
            }
            g = gates_rates[size_t(t) * H + h];
        } else {
            float nq = 0.0f, nk = 0.0f;
            for (uint j = 0; j < (K + 31) / 32; ++j) {
                uint ki = lane + 32 * j;
                q[j] = ki < K ? float(qkv[size_t(t) * WIDTH + kh * K + ki]) : 0.0f;
                k[j] = ki < K ? float(qkv[size_t(t) * WIDTH + HQ * K + kh * K + ki]) : 0.0f;
                nq += q[j] * q[j];
                nk += k[j] * k[j];
            }
            rq = NORM ? rsqrt(simd_sum(nq) + 1e-12f) : 1.0f;
            rk = NORM ? rsqrt(simd_sum(nk) + 1e-12f) : 1.0f;
            if (DECAY) {
                float x = decay[t * H + h];
                if (SOFTPLUS) {
                    x += dt_bias[h];
                    x = -precise::exp(a_log[h]) *
                        (max(x, 0.0f) + precise::log(1.0f + precise::exp(-abs(x))));
                }
                g = precise::exp(x);
            }
        }
        float retrieval = 0.0f;
        for (uint j = 0; j < (K + 31) / 32; ++j) {
            k[j] *= rk;
            state[j] *= g;
            retrieval += k[j] * state[j];
        }
        float delta = float(qkv[size_t(t) * WIDTH + 2 * HQ * K + h * V + vi]);
        if (RETRIEVE) delta -= simd_sum(retrieval);
        if (BETA) {
            float rate = PREPARED ? gates_rates[(size_t(N) + t) * H + h] : beta[t * H + h];
            if (!PREPARED && SIGMOID) rate = 1.0f / (1.0f + precise::exp(-rate));
            delta *= rate;
        }
        // CAPTURE_STEP
        float readout = 0.0f;
        for (uint j = 0; j < (K + 31) / 32; ++j) {
            uint ki = lane + 32 * j;
            if (ki < K) {
                state[j] += k[j] * delta;
                readout += q[j] * rq * state[j];
            }
        }
        float result = simd_sum(readout);
        if (lane == 0) output[(size_t(t) * H + h) * V + vi] =
            T(result * as_type<float>(uint(SCALE_BITS)));
    }
    for (uint j = 0; j < (K + 31) / 32; ++j) {
        uint ki = lane + 32 * j;
        if (ki < K) final[column * K + ki] = state[j];
    }
"#;

const DELTA_CAPTURE_INIT: &str = r#"
    int captured = (ACTIVE && active[0] == 0) ? 0
        : max(0, min(min(counts[b], CAP), end - start));
    size_t base = size_t(b) * CAP * (H + HQ * K + H * V);
    for (int i = 0; i < CAP; ++i) {
        if (vi == 0 && lane == 0) updates[base + i * H + h] = 0.0f;
        if (vi == 0 && h == kh * (H / HQ)) {
            for (uint j = 0; j < (K + 31) / 32; ++j) {
                uint ki = lane + 32 * j;
                if (ki < K) updates[base + CAP * H + (i * HQ + kh) * K + ki] = 0.0f;
            }
        }
        if (lane == 0) updates[base + CAP * (H + HQ * K) + (i * H + h) * V + vi] = 0.0f;
    }
"#;

const CHUNK_CAPTURE_INIT: &str = r#"
    int captured = (ACTIVE && active[0] == 0) ? 0
        : max(0, min(min(counts[b], CAP), end - start));
    size_t capsule_base = size_t(b) * CAP * (H + HQ * K + H * V);
    for (int i = 0; i < CAP; ++i) {
        if (vb == 0 && lane == 0) updates[capsule_base + i * H + h] = 0.0f;
        if (vb == 0 && h == kh * (H / HQ)) {
            for (uint ki = lane; ki < K; ki += 32)
                updates[capsule_base + CAP * H + (i * HQ + kh) * K + ki] = 0.0f;
        }
        if (lane < 8)
            updates[capsule_base + CAP * (H + HQ * K) + (i * H + h) * V + vb + lane] = 0.0f;
    }
"#;

const CHUNK_CAPTURE_STEP: &str = r#"
    int slot = t - start + fm;
    if (slot < captured) {
        if (vb == 0 && fn == 0)
            updates[capsule_base + slot * H + h] = gates_rates[size_t(t + fm) * H + h];
        if (vb == 0 && h == kh * (H / HQ)) {
            for (uint ki = 0; ki < K; ki += 8) {
                size_t src = ((size_t(N) + t + fm) * HQ + kh) * K + ki + fn;
                size_t dst = capsule_base + CAP * H + (slot * HQ + kh) * K + ki + fn;
                updates[dst] = normalized_qk[src];
                updates[dst + 1] = normalized_qk[src + 1];
            }
        }
        size_t dst = capsule_base + CAP * (H + HQ * K) + (slot * H + h) * V + vb + fn;
        updates[dst] = delta.thread_elements()[0];
        updates[dst + 1] = delta.thread_elements()[1];
    }
"#;

const DELTA_CAPTURE_STEP: &str = r#"
    int slot = t - start;
    if (slot < captured) {
        if (vi == 0 && lane == 0) updates[base + slot * H + h] = g;
        if (vi == 0 && h == kh * (H / HQ)) {
            for (uint j = 0; j < (K + 31) / 32; ++j) {
                uint ki = lane + 32 * j;
                if (ki < K) updates[base + CAP * H + (slot * HQ + kh) * K + ki] = k[j];
            }
        }
        if (lane == 0) updates[base + CAP * (H + HQ * K) + (slot * H + h) * V + vi] = delta;
    }
"#;

fn capture_source(source: &str, init: &str, step: &str, capacity: i32) -> String {
    source
        .replace("// CAPTURE_INIT", if capacity > 0 { init } else { "" })
        .replace("// CAPTURE_STEP", if capacity > 0 { step } else { "" })
}

fn present(n: &NodeDesc, index: usize) -> bool {
    n.inputs
        .get(index)
        .is_some_and(|input| input.source != Src::Absent && !input.name.is_empty())
}

#[allow(clippy::too_many_arguments)]
fn kernel(
    ctx: &mut TranslationContext,
    name: &CStr,
    source: &str,
    names: &[&str],
    arguments: &[mlx::mlx_array],
    ints: &[(&CStr, i32)],
    scale: Option<f32>,
    shapes: &[Vec<i32>],
    dtypes: &[mlx::mlx_dtype],
    threads: i32,
) -> Result<Vec<mlx::mlx_array>, MlxError> {
    let k = crate::mlx::metal::cached_fast_metal_kernel(
        name,
        names,
        &["output", "final", "updates"][..shapes.len()],
        source,
        "#include <metal_simdgroup_matrix>\n",
        true,
        false,
    )?;
    let config = unsafe { mlx::mlx_fast_metal_kernel_config_new() };
    let mut rc = unsafe {
        mlx::mlx_fast_metal_kernel_config_add_template_arg_dtype(config, c"T".as_ptr(), dtypes[0])
    };
    for &(key, value) in ints {
        rc |= unsafe {
            mlx::mlx_fast_metal_kernel_config_add_template_arg_int(config, key.as_ptr(), value)
        };
    }
    if let Some(scale) = scale {
        rc |= unsafe {
            mlx::mlx_fast_metal_kernel_config_add_template_arg_int(
                config,
                c"SCALE_BITS".as_ptr(),
                scale.to_bits() as i32,
            )
        };
    }
    for (shape, &dtype) in shapes.iter().zip(dtypes) {
        rc |= unsafe {
            mlx::mlx_fast_metal_kernel_config_add_output_arg(
                config,
                shape.as_ptr(),
                shape.len(),
                dtype,
            )
        };
    }
    rc |= unsafe { mlx::mlx_fast_metal_kernel_config_set_grid(config, threads, 1, 1) };
    rc |= unsafe {
        mlx::mlx_fast_metal_kernel_config_set_thread_group(config, threads.min(128), 1, 1)
    };
    let mut args = crate::mlx::VectorArray::new();
    for &array in arguments {
        args.append(array);
    }
    let mut results = crate::mlx::VectorArray::new();
    if rc == 0 {
        rc = unsafe {
            mlx::mlx_fast_metal_kernel_apply(
                results.as_mut_ptr(),
                k,
                args.as_raw(),
                config,
                ctx.stream(),
            )
        };
    }
    unsafe {
        mlx::mlx_fast_metal_kernel_config_free(config);
    }
    if rc != 0 || results.size() != shapes.len() {
        return Err(
            "Packed SSM: Metal dispatch failed; verify input geometry and GPU availability".into(),
        );
    }
    Ok((0..shapes.len())
        .map(|i| ctx.keep(results.get(i)))
        .collect())
}

fn conv(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let w = ctx.resolve(&n.inputs[1])?;
    let offsets = ctx.resolve(&n.inputs[2])?;
    let state = ctx.resolve(&n.inputs[4])?;
    let xs = ctx.shape_of(x);
    let ws = ctx.shape_of(w);
    let ss = ctx.shape_of(state);
    let dilation = n.ints.get("dilation").copied().unwrap_or(1) as i32;
    let length = (ws[2] - 1)
        .checked_mul(dilation)
        .ok_or("Packed convolution: receptive field overflow")?;
    if xs.len() != 2
        || ss.len() != 3
        || xs[1] != ws[0]
        || ss[1..] != [xs[1], length]
        || ctx.shape_of(offsets) != [ss[0] + 1]
    {
        return Err(
            "VarlenCausalConvWithState: input, state and offsets have incompatible shapes".into(),
        );
    }
    let bias = if present(n, 3) {
        ctx.resolve(&n.inputs[3])?
    } else {
        w
    };
    let activation = n
        .strings
        .get("activation")
        .map(String::as_str)
        .unwrap_or("none");
    let threads = ss[0]
        .checked_mul(xs[1])
        .filter(|&v| v > 0)
        .ok_or("VarlenCausalConvWithState: empty or oversized dispatch")?;
    let dtype = ctx.dtype_of(x);
    let capacity = n.ints.get("state_update_capacity").copied().unwrap_or(0) as i32;
    let silu = activation == "silu" || activation == "swish";
    let counts_raw = if capacity > 0 {
        let counts = ctx.resolve(&n.inputs[5])?;
        if ctx.shape_of(counts) != [ss[0]] {
            return Err("VarlenCausalConvWithState: capture_count must have shape [batch]".into());
        }
        counts
    } else {
        offsets
    };
    if !ctx.shapeless_compile()
        && xs[0] <= 16
        && dtype == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(w) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(state) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(bias) == mlx::mlx_dtype__MLX_FLOAT16
        && super::paged_attention::gpu_stream(ctx)?
    {
        let dst_final = if n.outputs.len() > 1 && !n.outputs[1].name.is_empty() {
            ctx.try_prepare_direct_output(&n.outputs[1], &ss, FLOAT16, mlx::mlx_dtype__MLX_FLOAT16)?
        } else {
            None
        };
        let dst_updates = if capacity > 0 && n.outputs.len() > 2 && !n.outputs[2].name.is_empty() {
            ctx.try_prepare_direct_output(
                &n.outputs[2],
                &[ss[0], capacity, xs[1]],
                FLOAT16,
                mlx::mlx_dtype__MLX_FLOAT16,
            )?
        } else {
            None
        };
        let raw_inputs = [
            x,
            w,
            offsets,
            state,
            bias,
            counts_raw,
            dst_final.unwrap_or(state),
            dst_updates.unwrap_or(state),
        ];
        let mut out_output = unsafe { mlx::mlx_array_new() };
        let mut out_final = unsafe { mlx::mlx_array_new() };
        let mut out_updates = unsafe { mlx::mlx_array_new() };
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            ort_mlx_causal_conv_direct(
                &mut out_output,
                &mut out_final,
                &mut out_updates,
                raw_inputs.as_ptr(),
                dilation,
                i32::from(present(n, 3)),
                capacity,
                i32::from(silu),
                i32::from(dst_final.is_some()),
                i32::from(dst_updates.is_some()),
                ctx.stream(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        let out_output = Array::from_raw(out_output);
        let out_final = Array::from_raw(out_final);
        let out_updates = Array::from_raw(out_updates);
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            return Err(format!("VarlenCausalConvWithState direct failed: {msg}"));
        }
        let o0 = ctx.keep(out_output);
        let o1 = ctx.keep(out_final);
        ctx.bind(&n.outputs[0], o0);
        ctx.bind(&n.outputs[1], o1);
        if capacity > 0 {
            let o2 = ctx.keep(out_updates);
            ctx.bind(&n.outputs[2], o2);
        }
        ctx.mark_fast("mlx_varlen_causal_conv_direct");
        return Ok(());
    }
    let mut inputs = vec![x, w, offsets, state, bias];
    let mut names = vec!["input", "weight", "offsets", "initial", "bias"];
    let mut shapes = vec![xs.clone(), ss.clone()];
    let mut dtypes = vec![dtype, dtype];
    if capacity > 0 {
        inputs.push(counts_raw);
        names.push("counts");
        shapes.push(vec![ss[0], capacity, xs[1]]);
        dtypes.push(dtype);
    }
    static CONV_SRC_CAP: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    static CONV_SRC_NOCAP: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let source = if capacity > 0 {
        CONV_SRC_CAP.get_or_init(|| capture_source(CONV, CONV_CAPTURE_INIT, CONV_CAPTURE_STEP, 1))
    } else {
        CONV_SRC_NOCAP.get_or_init(|| capture_source(CONV, CONV_CAPTURE_INIT, CONV_CAPTURE_STEP, 0))
    };
    let out = kernel(
        ctx,
        c"onnxrt_mlx_varlen_causal_conv",
        source,
        &names,
        &inputs,
        &[
            (c"B", ss[0]),
            (c"N", xs[0]),
            (c"C", xs[1]),
            (c"K", ws[2]),
            (c"L", length),
            (c"D", dilation),
            (c"BIAS", present(n, 3) as i32),
            (c"CAP", capacity),
            (c"SILU", silu as i32),
        ],
        None,
        &shapes,
        &dtypes,
        threads,
    )?;
    ctx.bind(&n.outputs[0], out[0]);
    ctx.bind(&n.outputs[1], out[1]);
    if capacity > 0 {
        ctx.bind(&n.outputs[2], out[2]);
    }
    ctx.mark_fast("mlx_varlen_causal_conv");
    Ok(())
}

fn delta(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let qkv = ctx.resolve(&n.inputs[0])?;
    let offsets = ctx.resolve(&n.inputs[3])?;
    let state = ctx.resolve(&n.inputs[6])?;
    let qs = ctx.shape_of(qkv);
    let ss = ctx.shape_of(state);
    if qs.len() != 2 || ss.len() != 4 || ctx.shape_of(offsets) != [ss[0] + 1] {
        return Err(
            "GatedDeltaNet: packed QKV, offsets and state have incompatible ranks/shapes".into(),
        );
    }
    let (b, h, v, k) = (ss[0], ss[1], ss[2], ss[3]);
    let qwidth = qs[1] - h * v;
    if b <= 0
        || h <= 0
        || v <= 0
        || k <= 0
        || k > 256
        || qwidth <= 0
        || qwidth % (2 * k) != 0
        || h % (qwidth / (2 * k)) != 0
    {
        return Err(
            "GatedDeltaNet: require positive packed head geometry with key width <= 256".into(),
        );
    }
    let hq = qwidth / (2 * k);
    let attr = |name: &str, default| n.strings.get(name).map(String::as_str).unwrap_or(default);
    let rule = attr("update_rule", "gated_delta");
    let decay = present(n, 4) && (rule == "gated" || rule == "gated_delta");
    let retrieve = rule == "delta" || rule == "gated_delta";
    let beta = present(n, 5);
    let softplus = matches!(attr("gate_activation", "none"), "softplus" | "qwen");
    let dtype = ctx.dtype_of(qkv);
    let direct_gate_f16 = !ctx.shapeless_compile()
        && (1..=8).contains(&qs[0])
        && k == 128
        && dtype == mlx::mlx_dtype__MLX_FLOAT16;
    let mut inputs = vec![qkv, offsets, state];
    for (index, needed, shape) in [
        (4, decay, vec![qs[0], h]),
        (5, beta, vec![qs[0], h]),
        (7, decay && softplus, vec![h]),
        (8, decay && softplus, vec![h]),
    ] {
        let array = if needed {
            let a = ctx.resolve(&n.inputs[index])?;
            if ctx.shape_of(a) != shape {
                return Err(format!(
                    "GatedDeltaNet: input {index} must have shape {shape:?}"
                ));
            }
            if direct_gate_f16
                && (index == 4 || index == 5)
                && ctx.dtype_of(a) == mlx::mlx_dtype__MLX_FLOAT16
            {
                ctx.contiguous(a)?
            } else {
                ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT32)?
            }
        } else {
            state
        };
        inputs.push(array);
    }
    let scale = n.floats.get("scale").copied().unwrap_or(0.0);
    let scale = if scale == 0.0 {
        1.0 / (k as f32).sqrt()
    } else {
        scale
    };
    let threads = b
        .checked_mul(h)
        .and_then(|x| x.checked_mul(v))
        .and_then(|x| x.checked_mul(32))
        .ok_or("GatedDeltaNet: dispatch size exceeds int32")?;
    let capacity = n.ints.get("state_update_capacity").copied().unwrap_or(0) as i32;
    let (counts_raw, active_raw) = if capacity > 0 {
        let counts = ctx.resolve(&n.inputs[9])?;
        if ctx.shape_of(counts) != [b] {
            return Err("GatedDeltaNet: capture_count must have shape [batch]".into());
        }
        let active = if present(n, 10) {
            let a = ctx.resolve(&n.inputs[10])?;
            if ctx.shape_of(a) != [1] {
                return Err("GatedDeltaNet: state_update_active must have shape [1]".into());
            }
            a
        } else {
            offsets
        };
        (counts, active)
    } else {
        (offsets, offsets)
    };
    let prepared = qs[0] > 8
        && v >= 32
        && !std::env::var_os("ONNXRUNTIME_EP_MLX_NO_GDN_PREPARE").is_some_and(|value| value != "0");
    let sigmoid_flag = attr("beta_activation", "none") == "sigmoid";
    let norm_flag = n.ints.get("qk_l2_norm").copied().unwrap_or(0) as i32;
    let state_shape = [b, h, v, k];
    if !prepared
        && !ctx.shapeless_compile()
        && (1..=8).contains(&qs[0])
        && k == 128
        && dtype == mlx::mlx_dtype__MLX_FLOAT16
        && super::paged_attention::gpu_stream(ctx)?
    {
        let dst_state = if n.outputs.len() > 1 && !n.outputs[1].name.is_empty() {
            ctx.try_prepare_direct_output(
                &n.outputs[1],
                &state_shape,
                FLOAT,
                mlx::mlx_dtype__MLX_FLOAT32,
            )?
        } else {
            None
        };
        let updates_width = if capacity > 0 {
            Some(
                capacity
                    .checked_mul(h + hq * k + h * v)
                    .ok_or("GatedDeltaNet: compact capsule width exceeds int32")?,
            )
        } else {
            None
        };
        let dst_updates = if let Some(width) = updates_width
            && n.outputs.len() > 2
            && !n.outputs[2].name.is_empty()
        {
            ctx.try_prepare_direct_output(
                &n.outputs[2],
                &[b, width],
                FLOAT,
                mlx::mlx_dtype__MLX_FLOAT32,
            )?
        } else {
            None
        };
        let use_tg = v % 16 == 0 && capacity <= 8;
        if dst_state.is_some() || dst_updates.is_some() || use_tg {
            let paired = v % 2 == 0;
            let raw_inputs = [
                inputs[0],
                inputs[1],
                inputs[2],
                inputs[3],
                inputs[4],
                inputs[5],
                inputs[6],
                counts_raw,
                active_raw,
                dst_state.unwrap_or(state),
                dst_updates.unwrap_or(state),
            ];
            let mut out_output = unsafe { mlx::mlx_array_new() };
            let mut out_state = unsafe { mlx::mlx_array_new() };
            let mut out_updates = unsafe { mlx::mlx_array_new() };
            let mut err = [0 as c_char; 512];
            let rc = unsafe {
                ort_mlx_gated_delta_direct(
                    &mut out_output,
                    &mut out_state,
                    &mut out_updates,
                    raw_inputs.as_ptr(),
                    hq,
                    capacity,
                    i32::from(present(n, 10)),
                    i32::from(decay),
                    i32::from(beta),
                    i32::from(retrieve),
                    i32::from(softplus),
                    i32::from(sigmoid_flag),
                    norm_flag,
                    i32::from(paired),
                    i32::from(dst_state.is_some()),
                    i32::from(dst_updates.is_some()),
                    scale,
                    ctx.stream(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            let out_output = Array::from_raw(out_output);
            let out_state = Array::from_raw(out_state);
            let out_updates = Array::from_raw(out_updates);
            if rc != 0 {
                let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
                return Err(format!("GatedDeltaNet direct failed: {msg}"));
            }
            let o0 = ctx.keep(out_output);
            let o1 = ctx.keep(out_state);
            ctx.bind(&n.outputs[0], o0);
            if n.outputs.len() > 1 && !n.outputs[1].name.is_empty() {
                ctx.bind(&n.outputs[1], o1);
            }
            if capacity > 0 {
                let o2 = ctx.keep(out_updates);
                ctx.bind(&n.outputs[2], o2);
            }
            ctx.mark_fast(if use_tg {
                "mlx_packed_gated_delta_direct_tg"
            } else if paired {
                "mlx_packed_gated_delta_direct_paired"
            } else {
                "mlx_packed_gated_delta_direct"
            });
            return Ok(());
        }
    }
    if decay && ctx.dtype_of(inputs[3]) != mlx::mlx_dtype__MLX_FLOAT32 {
        inputs[3] = ctx.astype(inputs[3], mlx::mlx_dtype__MLX_FLOAT32)?;
    }
    if beta && ctx.dtype_of(inputs[4]) != mlx::mlx_dtype__MLX_FLOAT32 {
        inputs[4] = ctx.astype(inputs[4], mlx::mlx_dtype__MLX_FLOAT32)?;
    }
    let mut names = vec![
        "qkv", "offsets", "initial", "decay", "beta", "a_log", "dt_bias",
    ];
    let mut shapes = vec![vec![qs[0], h, v], ss];
    let mut dtypes = vec![dtype, mlx::mlx_dtype__MLX_FLOAT32];
    if capacity > 0 {
        inputs.extend([counts_raw, active_raw]);
        names.extend(["counts", "active"]);
        let width = capacity
            .checked_mul(h + hq * k + h * v)
            .ok_or("GatedDeltaNet: compact capsule width exceeds int32")?;
        shapes.push(vec![b, width]);
        dtypes.push(mlx::mlx_dtype__MLX_FLOAT32);
    }
    let ints = [
        (c"B", b),
        (c"N", qs[0]),
        (c"H", h),
        (c"HQ", hq),
        (c"K", k),
        (c"V", v),
        (c"WIDTH", qs[1]),
        (c"CAP", capacity),
        (c"PREPARED", prepared as i32),
        (c"ACTIVE", present(n, 10) as i32),
        (c"DECAY", decay as i32),
        (c"BETA", beta as i32),
        (c"RETRIEVE", retrieve as i32),
        (c"SOFTPLUS", softplus as i32),
        (c"SIGMOID", sigmoid_flag as i32),
        (c"NORM", norm_flag),
    ];
    let coefficients = if prepared {
        let prepare_threads = qs[0]
            .checked_mul(h)
            .and_then(|x| x.checked_mul(32))
            .ok_or("GatedDeltaNet: coefficient dispatch size exceeds int32")?;
        kernel(
            ctx,
            c"onnxrt_mlx_gated_delta_coefficients",
            DELTA_PREPARE,
            &names[..7],
            &inputs[..7],
            &ints,
            None,
            &[vec![2, qs[0], hq, k], vec![2, qs[0], h]],
            &[mlx::mlx_dtype__MLX_FLOAT32; 2],
            prepare_threads,
        )?
    } else {
        vec![state, state]
    };
    names.extend(["normalized_qk", "gates_rates"]);
    inputs.extend(coefficients);
    let chunked = prepared
        && qs[0] >= 32
        && k % 8 == 0
        && v % 8 == 0
        && decay
        && retrieve
        && beta
        && softplus
        && sigmoid_flag
        && norm_flag == 1
        && std::env::var_os("ONNXRUNTIME_EP_MLX_CHUNKED_PREFILL").is_none_or(|value| value == "1");
    let (body, init, step) = if chunked {
        (
            include_str!("paged_ssm_chunked.metal"),
            CHUNK_CAPTURE_INIT,
            CHUNK_CAPTURE_STEP,
        )
    } else {
        (DELTA, DELTA_CAPTURE_INIT, DELTA_CAPTURE_STEP)
    };
    let source = capture_source(body, init, step, capacity);
    let out = kernel(
        ctx,
        if chunked {
            c"onnxrt_mlx_chunked_gated_delta"
        } else {
            c"onnxrt_mlx_packed_gated_delta"
        },
        &source,
        &names,
        &inputs,
        &ints,
        Some(scale),
        &shapes,
        &dtypes,
        if chunked { threads / 8 } else { threads },
    )?;
    ctx.bind(&n.outputs[0], out[0]);
    if n.outputs.len() > 1 && !n.outputs[1].name.is_empty() {
        ctx.bind(&n.outputs[1], out[1]);
    }
    if capacity > 0 {
        ctx.bind(&n.outputs[2], out[2]);
    }
    ctx.mark_fast(if chunked {
        "mlx_chunked_gated_delta"
    } else {
        "mlx_packed_gated_delta"
    });
    Ok(())
}

fn common_claim(n: &NodeView, offsets: usize) -> ClaimResult {
    require!(
        (0..=8).contains(&n.int_attr("state_update_capacity", 0)),
        "state_update_capacity must be in [0,8]"
    );
    let x = n.input_info(0).ok_or("missing input type/shape")?;
    require!(
        is_mlx_float(x.dtype) && x.shape.len() == 2,
        "requires packed rank-2 float input"
    );
    let cu = n
        .input_info(offsets)
        .ok_or("missing cumulative sequence lengths")?;
    require!(
        cu.dtype == INT32 && cu.shape.len() == 1,
        "cumulative sequence lengths must be rank-1 int32"
    );
    require!(
        (1..=i32::MAX as i64).contains(&x.shape[1]),
        "packed channel width must be a static positive int32"
    );
    Ok(())
}

fn capture_claim(
    n: &NodeView,
    count_index: usize,
    batch: i64,
    shape: &[i64],
    dtype: ort::ONNXTensorElementDataType,
) -> ClaimResult {
    if n.int_attr("state_update_capacity", 0) == 0 {
        return Ok(());
    }
    require!(
        n.input_info(count_index)
            .is_some_and(|t| t.dtype == INT32 && compatible(&t.shape, &[batch])),
        "capture_count must be int32 [batch] when state_update_capacity is positive"
    );
    if let Some(active) = n.input_info(count_index + 1) {
        require!(
            active.dtype == INT32 && active.shape == [1],
            "state_update_active must be int32 [1]"
        );
    }
    require!(
        n.output_info(2)
            .is_some_and(|t| t.dtype == dtype && compatible(&t.shape, shape)),
        "compact transition output must have the declared capacity, geometry and dtype"
    );
    Ok(())
}

fn conv_claim(n: &NodeView) -> ClaimResult {
    common_claim(n, 2)?;
    let capacity = n.int_attr("state_update_capacity", 0);
    require!(
        if capacity == 0 {
            n.num_inputs() == 5 && n.num_outputs() == 2
        } else {
            n.num_inputs() == 6 && n.num_outputs() == 3
        },
        "expects five base inputs/two outputs; capture requires a count input and third output"
    );
    let x = n.input_info(0).unwrap();
    let w = n.input_info(1).ok_or("missing convolution weight")?;
    let s = n.input_info(4).ok_or("missing convolution state")?;
    let d = n.int_attr("dilation", 1);
    require!(
        d > 0 && d <= i32::MAX as i64,
        "dilation must be positive int32"
    );
    require!(
        w.dtype == x.dtype
            && w.shape.len() == 3
            && w.shape[0] == x.shape[1]
            && w.shape[1] == 1
            && w.shape[2] > 0,
        "weight must have activation dtype and shape [channels,1,kernel]"
    );
    let l = (w.shape[2] - 1)
        .checked_mul(d)
        .filter(|&v| v < i32::MAX as i64)
        .ok_or("convolution receptive field exceeds int32")?;
    require!(
        s.dtype == x.dtype && s.shape.len() == 3 && s.shape[1..] == [x.shape[1], l],
        "state must have shape [batch,channels,receptive_field]"
    );
    let cu = n.input_info(2).unwrap();
    require!(
        s.shape[0] < 0 || cu.shape[0] < 0 || cu.shape[0] == s.shape[0] + 1,
        "offsets must have batch+1 entries"
    );
    for (index, shape) in [(0, &x.shape), (1, &s.shape)] {
        require!(
            n.output_info(index)
                .is_some_and(|o| o.dtype == x.dtype && compatible(&o.shape, shape)),
            "convolution outputs must preserve input/state shape and activation dtype"
        );
    }
    if let Some(bias) = n.input_info(3) {
        require!(
            bias.dtype == x.dtype && bias.shape == [x.shape[1]],
            "bias must have activation dtype and shape [channels]"
        );
    }
    require!(
        matches!(
            n.string_attr("activation", "none").as_str(),
            "none" | "silu" | "swish"
        ),
        "activation must be none, silu or swish"
    );
    capture_claim(
        n,
        5,
        s.shape[0],
        &[s.shape[0], capacity, x.shape[1]],
        x.dtype,
    )?;
    Ok(())
}

fn delta_claim(n: &NodeView) -> ClaimResult {
    common_claim(n, 3)?;
    let capacity = n.int_attr("state_update_capacity", 0);
    require!(
        if capacity == 0 {
            (7..=9).contains(&n.num_inputs()) && (1..=2).contains(&n.num_outputs())
        } else {
            (10..=11).contains(&n.num_inputs()) && n.num_outputs() == 3
        },
        "expects packed QKV, offsets, gates and FP32 state; capture also requires count, optional active and capsule output"
    );
    require!(
        !n.input_present(1) && !n.input_present(2),
        "currently supports packed QKV; separate query/key/value is not implemented"
    );
    let s = n.input_info(6).ok_or("missing FP32 recurrent state")?;
    require!(
        s.dtype == FLOAT && s.shape.len() == 4 && s.shape[1..].iter().all(|&d| d > 0),
        "state must be FP32 [batch,value_heads,value_width,key_width] with static head geometry"
    );
    require!(
        s.shape[3] <= 256,
        "packed recurrence supports key width up to 256"
    );
    let x = n.input_info(0).unwrap();
    let value_width = s.shape[1]
        .checked_mul(s.shape[2])
        .filter(|&v| v < x.shape[1])
        .ok_or("state value width must fit packed input width")?;
    let remaining = x.shape[1] - value_width;
    require!(
        remaining > 0
            && remaining % (2 * s.shape[3]) == 0
            && s.shape[1] % (remaining / (2 * s.shape[3])) == 0,
        "packed QKV width must match state and inverse grouped heads"
    );
    let capsule_width = capacity
        .checked_mul(s.shape[1] + remaining / 2 + value_width)
        .filter(|&v| v <= i32::MAX as i64)
        .ok_or("compact recurrent capsule width exceeds int32")?;
    capture_claim(n, 9, s.shape[0], &[s.shape[0], capsule_width], FLOAT)?;
    let rule = n.string_attr("update_rule", "gated_delta");
    require!(
        matches!(rule.as_str(), "linear" | "gated" | "delta" | "gated_delta"),
        "update_rule must be linear, gated, delta or gated_delta"
    );
    let gate = n.string_attr("gate_activation", "none");
    require!(
        matches!(gate.as_str(), "none" | "qwen" | "softplus"),
        "unsupported gate activation"
    );
    require!(
        matches!(
            n.string_attr("beta_activation", "none").as_str(),
            "none" | "sigmoid"
        ),
        "beta activation must be none or sigmoid"
    );
    require!(
        (0..=1).contains(&n.int_attr("qk_l2_norm", 0)),
        "qk_l2_norm must be 0 or 1"
    );
    let cu = n.input_info(3).unwrap();
    require!(
        s.shape[0] < 0 || cu.shape[0] < 0 || cu.shape[0] == s.shape[0] + 1,
        "offsets must have batch+1 entries"
    );
    require!(
        n.output_info(0)
            .is_some_and(|o| o.dtype == x.dtype
                && compatible(&o.shape, &[x.shape[0], s.shape[1], s.shape[2]])),
        "output must have activation dtype and shape [tokens,value_heads,value_width]"
    );
    if let Some(output) = n.output_info(1) {
        require!(
            output.dtype == FLOAT && compatible(&output.shape, &s.shape),
            "final state must preserve the FP32 V-major initial-state shape"
        );
    }
    for (index, needed) in [
        (4, false),
        (5, false),
        (7, gate != "none" && n.input_present(4)),
        (8, gate != "none" && n.input_present(4)),
    ] {
        if needed && !n.input_present(index) {
            deny!("missing required gate input {index}");
        }
        if let Some(t) = n.input_info(index) {
            require!(
                if index >= 7 {
                    t.dtype == FLOAT
                } else {
                    t.dtype == FLOAT || t.dtype == x.dtype
                },
                "gate inputs must be FP32 or activation dtype; gate parameters must be FP32"
            );
            let expected = if index >= 7 {
                vec![s.shape[1]]
            } else {
                vec![x.shape[0], s.shape[1]]
            };
            require!(
                t.shape.len() == expected.len()
                    && t.shape
                        .iter()
                        .zip(expected)
                        .all(|(&a, b)| a < 0 || b < 0 || a == b),
                "only scalar-per-head gates are implemented"
            );
        }
    }
    Ok(())
}

pub fn register(registry: &mut OpRegistry) {
    for (op_type, handler, claim) in [
        (
            "VarlenCausalConvWithState",
            conv as crate::registry::OpHandler,
            conv_claim as crate::registry::ClaimPredicate,
        ),
        (
            "GatedDeltaNet",
            delta as crate::registry::OpHandler,
            delta_claim as crate::registry::ClaimPredicate,
        ),
    ] {
        registry.register_shape_keyed(
            OpRegistration {
                semantic_state: crate::registry::SemanticState::Unknown,
                domain: "com.microsoft",
                op_type,
                min_opset: 1,
                max_opset: K_ANY_OPSET,
                handler,
                claim,
            },
            "emits Metal CustomKernel without Primitive::output_shapes",
        );
    }
}

#[cfg(test)]
mod gdn_direct_tests {
    use super::*;
    use crate::engine::{NodeDesc, OutRef, Plan, Src, TensorRef, TranslationContext};
    use crate::mlx::{Array, Stream, VectorArray};
    use crate::sys::ort;
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    struct AlignedF32Buf {
        ptr: *mut f32,
        len: usize,
        layout: Layout,
    }

    impl AlignedF32Buf {
        fn new_zeroed(len: usize) -> Self {
            let bytes = (len * std::mem::size_of::<f32>()).max(16384);
            let padded = bytes.div_ceil(16384) * 16384;
            let layout = Layout::from_size_align(padded, 16384).unwrap();
            let ptr = unsafe { alloc_zeroed(layout) as *mut f32 };
            assert!(!ptr.is_null());
            Self { ptr, len, layout }
        }

        fn as_slice(&self) -> &[f32] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl Drop for AlignedF32Buf {
        fn drop(&mut self) {
            unsafe { dealloc(self.ptr as *mut u8, self.layout) };
        }
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x7f_ffff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h as u32) & 0x8000) << 16;
        let exp = ((h >> 10) & 0x1f) as i32;
        let mant = (h & 0x03ff) as u32;
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let val = (mant as f32) * 2.0f32.powi(-24);
                if sign != 0 { -val } else { val }
            }
        } else if exp == 31 {
            f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
        }
    }

    fn make_gdn_node(capacity: i64) -> NodeDesc {
        let tref = |name: &str| TensorRef {
            name: name.to_string(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };
        let empty = || TensorRef {
            name: String::new(),
            source: Src::Absent,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };
        let mut inputs = vec![
            tref("qkv"),
            empty(),
            empty(),
            tref("cu_seqlens"),
            tref("g"),
            tref("beta"),
            tref("state"),
            tref("a_log"),
            tref("dt_bias"),
        ];
        if capacity > 0 {
            inputs.push(tref("capture_count"));
            inputs.push(tref("capture_active"));
        }
        let mut outputs = vec![
            OutRef {
                name: "out".to_string(),
                external: true,
                ctx_index: 0,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            },
            OutRef {
                name: "present_state".to_string(),
                external: true,
                ctx_index: 1,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            },
        ];
        if capacity > 0 {
            outputs.push(OutRef {
                name: "updates".to_string(),
                external: true,
                ctx_index: 2,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            });
        }
        let mut n = NodeDesc::new(
            "GatedDeltaNet".to_string(),
            "com.microsoft".to_string(),
            1,
            crate::registry::CompileShapeSafety::ShapeKeyedOnly { reason: "test" },
        );
        n.inputs = inputs;
        n.outputs = outputs;
        n.strings
            .insert("update_rule".to_string(), "gated_delta".to_string());
        n.strings
            .insert("gate_activation".to_string(), "qwen".to_string());
        n.strings
            .insert("beta_activation".to_string(), "sigmoid".to_string());
        n.ints.insert("qk_l2_norm".to_string(), 1);
        n.ints.insert("state_update_capacity".to_string(), capacity);
        n
    }

    fn run_gdn_direct_parity(
        n_tokens: i32,
        h: i32,
        hq: i32,
        v: i32,
        capacity: i32,
        capture_active: i32,
    ) {
        crate::mlx::install_error_handler();
        let k = 128i32;
        let b = 1i32;
        let width = 2 * hq * k + h * v;
        let qkv_u16: Vec<u16> = (0..(n_tokens * width) as usize)
            .map(|i| {
                let val = (((i * 37 + 11) % 97) as f32 - 48.0) * 0.015;
                f32_to_f16_bits(val)
            })
            .collect();
        let g_u16: Vec<u16> = (0..(n_tokens * h) as usize)
            .map(|i| f32_to_f16_bits((((i * 19 + 3) % 41) as f32 - 20.0) * 0.05))
            .collect();
        let beta_u16: Vec<u16> = (0..(n_tokens * h) as usize)
            .map(|i| f32_to_f16_bits((((i * 23 + 7) % 31) as f32 - 15.0) * 0.08))
            .collect();
        let state_f32: Vec<f32> = (0..(b * h * v * k) as usize)
            .map(|i| (((i * 13 + 5) % 89) as f32 - 44.0) * 0.005)
            .collect();
        let a_log_f32: Vec<f32> = (0..h as usize).map(|i| -0.5 - 0.1 * i as f32).collect();
        let dt_bias_f32: Vec<f32> = (0..h as usize).map(|i| 0.2 * i as f32 - 0.3).collect();
        let cu_seqlens = [0i32, n_tokens];
        let capture_count = [capacity.min(n_tokens)];
        let active_arr = [capture_active];

        let stream = Stream::new_default_gpu();
        let node = make_gdn_node(i64::from(capacity));

        let seed_common = |ctx: &mut TranslationContext| {
            let qkv = ctx.keep(Array::from_data(
                qkv_u16.as_ptr().cast(),
                &[n_tokens, width],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let cu = ctx.keep(Array::from_data(
                cu_seqlens.as_ptr().cast(),
                &[2],
                mlx::mlx_dtype__MLX_INT32,
            ));
            let g = ctx.keep(Array::from_data(
                g_u16.as_ptr().cast(),
                &[n_tokens, h],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let beta = ctx.keep(Array::from_data(
                beta_u16.as_ptr().cast(),
                &[n_tokens, h],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let state = ctx.keep(Array::from_data(
                state_f32.as_ptr().cast(),
                &[b, h, v, k],
                mlx::mlx_dtype__MLX_FLOAT32,
            ));
            let a_log = ctx.keep(Array::from_data(
                a_log_f32.as_ptr().cast(),
                &[h],
                mlx::mlx_dtype__MLX_FLOAT32,
            ));
            let dt_bias = ctx.keep(Array::from_data(
                dt_bias_f32.as_ptr().cast(),
                &[h],
                mlx::mlx_dtype__MLX_FLOAT32,
            ));
            ctx.seed("qkv".into(), qkv);
            ctx.seed("cu_seqlens".into(), cu);
            ctx.seed("g".into(), g);
            ctx.seed("beta".into(), beta);
            ctx.seed("state".into(), state);
            ctx.seed("a_log".into(), a_log);
            ctx.seed("dt_bias".into(), dt_bias);
            if capacity > 0 {
                let cc = ctx.keep(Array::from_data(
                    capture_count.as_ptr().cast(),
                    &[1],
                    mlx::mlx_dtype__MLX_INT32,
                ));
                let ca = ctx.keep(Array::from_data(
                    active_arr.as_ptr().cast(),
                    &[1],
                    mlx::mlx_dtype__MLX_INT32,
                ));
                ctx.seed("capture_count".into(), cc);
                ctx.seed("capture_active".into(), ca);
            }
        };

        // 1) Reference run via standard `onnxrt_mlx_packed_gated_delta` (shapeless_compile forces
        //    the reference kernel even when `use_tg` would otherwise take the direct path).
        let mut plan_ref = Plan::new(Vec::new());
        let mut ctx_ref = TranslationContext::new(
            &mut plan_ref,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        ctx_ref.set_shape_keyed_compile(false);
        seed_common(&mut ctx_ref);
        delta(&mut ctx_ref, &node).expect("reference delta");
        let ref_out = ctx_ref.env_get("out").unwrap();
        let ref_state = ctx_ref.env_get("present_state").unwrap();
        let ref_upd = (capacity > 0).then(|| ctx_ref.env_get("updates").unwrap());
        let mut outs_ref = VectorArray::new();
        outs_ref.append(ref_out);
        outs_ref.append(ref_state);
        if let Some(u) = ref_upd {
            outs_ref.append(u);
        }
        crate::mlx::eval(&outs_ref).unwrap();

        // 2) Direct-write run via `ort_mlx_gated_delta_direct` into page-aligned host buffers
        //    for both `dst_state` and (when capacity > 0) `dst_updates`.
        let dst_buf = AlignedF32Buf::new_zeroed((b * h * v * k) as usize);
        for x in unsafe { std::slice::from_raw_parts_mut(dst_buf.ptr, dst_buf.len) } {
            *x = -999.0;
        }
        let cap_width = (capacity * (h + hq * k + h * v)) as usize;
        let upd_buf = (capacity > 0).then(|| {
            let buf = AlignedF32Buf::new_zeroed((b as usize) * cap_width);
            for x in unsafe { std::slice::from_raw_parts_mut(buf.ptr, buf.len) } {
                *x = -777.0;
            }
            buf
        });
        let mut plan_dir = Plan::new(vec![node.clone()]);
        let mut ctx_dir = TranslationContext::new(
            &mut plan_dir,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        ctx_dir.set_general_trace();
        seed_common(&mut ctx_dir);
        let dst_arr = ctx_dir.keep(Array::from_data_managed(
            dst_buf.ptr.cast(),
            &[b, h, v, k],
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        ctx_dir.seed(crate::engine::direct_gdn_dst_key("present_state"), dst_arr);
        if let Some(ref ub) = upd_buf {
            let upd_arr = ctx_dir.keep(Array::from_data_managed(
                ub.ptr.cast(),
                &[b, cap_width as i32],
                mlx::mlx_dtype__MLX_FLOAT32,
            ));
            ctx_dir.seed(crate::engine::direct_gdn_dst_key("updates"), upd_arr);
        }
        delta(&mut ctx_dir, &node).expect("direct delta");
        let dir_out = ctx_dir.env_get("out").unwrap();
        let dir_sentinel = ctx_dir.env_get("present_state").unwrap();
        let dir_upd = (capacity > 0).then(|| ctx_dir.env_get("updates").unwrap());
        assert_eq!(
            ctx_dir.dtype_of(dir_sentinel),
            mlx::mlx_dtype__MLX_UINT8,
            "direct GDN must emit UINT8 sentinel"
        );
        assert_eq!(ctx_dir.shape_of(dir_sentinel), vec![1]);
        if let Some(u) = dir_upd {
            assert_eq!(
                ctx_dir.dtype_of(u),
                mlx::mlx_dtype__MLX_UINT8,
                "direct GDN updates must emit UINT8 sentinel"
            );
            assert_eq!(ctx_dir.shape_of(u), vec![1]);
        }
        let mut outs_dir = VectorArray::new();
        outs_dir.append(dir_out);
        outs_dir.append(dir_sentinel);
        if let Some(u) = dir_upd {
            outs_dir.append(u);
        }
        crate::mlx::eval(&outs_dir).unwrap();
        unsafe { mlx::mlx_synchronize(stream.as_raw()) };

        // Verify output FP16 parity.
        let n_out = (n_tokens * h * v) as usize;
        let ref_out_s = unsafe {
            std::slice::from_raw_parts(mlx::mlx_array_data_float16(ref_out) as *const u16, n_out)
        };
        let dir_out_s = unsafe {
            std::slice::from_raw_parts(mlx::mlx_array_data_float16(dir_out) as *const u16, n_out)
        };
        let mut max_out_err = 0.0f32;
        for i in 0..n_out {
            let err = (f16_bits_to_f32(ref_out_s[i]) - f16_bits_to_f32(dir_out_s[i])).abs();
            max_out_err = max_out_err.max(err);
        }
        assert!(
            max_out_err <= 1e-3,
            "output mismatch (v={v}, cap={capacity}, active={capture_active}): max_err={max_out_err}"
        );

        // Verify direct-written FP32 state parity in host dst_buf.
        let ref_state_s = unsafe {
            std::slice::from_raw_parts(mlx::mlx_array_data_float32(ref_state), dst_buf.len)
        };
        let dir_state_s = dst_buf.as_slice();
        let mut max_state_err = 0.0f32;
        for i in 0..dst_buf.len {
            let err = (ref_state_s[i] - dir_state_s[i]).abs();
            max_state_err = max_state_err.max(err);
        }
        assert!(
            max_state_err <= 1e-5,
            "direct dst_state mismatch (v={v}, cap={capacity}, active={capture_active}): max_err={max_state_err}"
        );

        // Verify direct-written updates capsule parity when capture is active.
        if capacity > 0 && capture_active != 0 {
            let ref_upd_s = unsafe {
                std::slice::from_raw_parts(mlx::mlx_array_data_float32(ref_upd.unwrap()), cap_width)
            };
            let dir_upd_s = upd_buf.as_ref().unwrap().as_slice();
            let mut max_upd_err = 0.0f32;
            for i in 0..cap_width {
                let err = (ref_upd_s[i] - dir_upd_s[i]).abs();
                max_upd_err = max_upd_err.max(err);
            }
            assert!(
                max_upd_err <= 1e-5,
                "direct dst_updates mismatch (v={v}, cap={capacity}): max_err={max_upd_err}"
            );
        }
        drop(ctx_dir);
        drop(upd_buf);
        drop(dst_buf);
    }

    #[test]
    fn gdn_direct_tg_paired_and_unpaired_match_reference_on_gpu() {
        run_gdn_direct_parity(8, 4, 2, 128, 8, 1);
        run_gdn_direct_parity(8, 4, 2, 128, 8, 0);
        run_gdn_direct_parity(6, 4, 2, 14, 8, 1);
        run_gdn_direct_parity(4, 2, 1, 3, 4, 1);
        run_gdn_direct_parity(1, 4, 2, 128, 0, 0);
    }

    #[test]
    fn gdn_direct_fp16_strided_mixed_and_fallback_match_reference_on_gpu() {
        crate::mlx::install_error_handler();
        let stream = Stream::new_default_gpu();
        let k = 128i32;
        let b = 1i32;
        let h = 4i32;
        let hq = 2i32;
        let n_tokens = 4i32;

        // Exercise:
        // (v, g_f16, beta_f16, strided_gates, bind_direct_dst)
        for (v, g_f16, beta_f16, strided, bind_direct) in [
            (16, true, true, true, true),   // TG + strided FP16 gates
            (16, true, false, false, true), // TG + mixed FP16/FP32 gates
            (16, false, true, false, true), // TG + mixed FP32/FP16 gates
            (18, true, true, true, true),   // paired-v + strided FP16 gates
            (18, true, true, false, false), // non-direct fallback (v%16 != 0, no dst_state)
        ] {
            let width = 2 * hq * k + h * v;
            let qkv_u16: Vec<u16> = (0..(n_tokens * width) as usize)
                .map(|i| f32_to_f16_bits((((i * 37 + 11) % 97) as f32 - 48.0) * 0.015))
                .collect();
            let g_f32: Vec<f32> = (0..(n_tokens * h) as usize)
                .map(|i| {
                    f16_bits_to_f32(f32_to_f16_bits((((i * 19 + 3) % 41) as f32 - 20.0) * 0.05))
                })
                .collect();
            let beta_f32: Vec<f32> = (0..(n_tokens * h) as usize)
                .map(|i| {
                    f16_bits_to_f32(f32_to_f16_bits((((i * 23 + 7) % 31) as f32 - 15.0) * 0.08))
                })
                .collect();
            let g_u16: Vec<u16> = g_f32.iter().map(|&x| f32_to_f16_bits(x)).collect();
            let beta_u16: Vec<u16> = beta_f32.iter().map(|&x| f32_to_f16_bits(x)).collect();
            // Transposed [h, n_tokens] backing so transposing back to [n_tokens, h] yields a
            // genuinely non-contiguous FP16 view.
            let mut g_u16_t = vec![0u16; (h * n_tokens) as usize];
            let mut beta_u16_t = vec![0u16; (h * n_tokens) as usize];
            for t in 0..n_tokens as usize {
                for hi in 0..h as usize {
                    g_u16_t[hi * n_tokens as usize + t] = g_u16[t * h as usize + hi];
                    beta_u16_t[hi * n_tokens as usize + t] = beta_u16[t * h as usize + hi];
                }
            }
            let state_f32: Vec<f32> = (0..(b * h * v * k) as usize)
                .map(|i| (((i * 13 + 5) % 89) as f32 - 44.0) * 0.005)
                .collect();
            let a_log_f32: Vec<f32> = (0..h as usize).map(|i| -0.5 - 0.1 * i as f32).collect();
            let dt_bias_f32: Vec<f32> = (0..h as usize).map(|i| 0.2 * i as f32 - 0.3).collect();
            let cu_seqlens = [0i32, n_tokens];
            let node = make_gdn_node(0);

            let seed = |ctx: &mut TranslationContext, use_strided: bool| {
                let qkv = ctx.keep(Array::from_data(
                    qkv_u16.as_ptr().cast(),
                    &[n_tokens, width],
                    mlx::mlx_dtype__MLX_FLOAT16,
                ));
                let cu = ctx.keep(Array::from_data(
                    cu_seqlens.as_ptr().cast(),
                    &[2],
                    mlx::mlx_dtype__MLX_INT32,
                ));
                let g = if g_f16 {
                    if use_strided {
                        let gt = ctx.keep(Array::from_data(
                            g_u16_t.as_ptr().cast(),
                            &[h, n_tokens],
                            mlx::mlx_dtype__MLX_FLOAT16,
                        ));
                        ctx.transpose(gt, &[1, 0]).unwrap()
                    } else {
                        ctx.keep(Array::from_data(
                            g_u16.as_ptr().cast(),
                            &[n_tokens, h],
                            mlx::mlx_dtype__MLX_FLOAT16,
                        ))
                    }
                } else {
                    ctx.keep(Array::from_data(
                        g_f32.as_ptr().cast(),
                        &[n_tokens, h],
                        mlx::mlx_dtype__MLX_FLOAT32,
                    ))
                };
                let beta = if beta_f16 {
                    if use_strided {
                        let bt = ctx.keep(Array::from_data(
                            beta_u16_t.as_ptr().cast(),
                            &[h, n_tokens],
                            mlx::mlx_dtype__MLX_FLOAT16,
                        ));
                        ctx.transpose(bt, &[1, 0]).unwrap()
                    } else {
                        ctx.keep(Array::from_data(
                            beta_u16.as_ptr().cast(),
                            &[n_tokens, h],
                            mlx::mlx_dtype__MLX_FLOAT16,
                        ))
                    }
                } else {
                    ctx.keep(Array::from_data(
                        beta_f32.as_ptr().cast(),
                        &[n_tokens, h],
                        mlx::mlx_dtype__MLX_FLOAT32,
                    ))
                };
                let state = ctx.keep(Array::from_data(
                    state_f32.as_ptr().cast(),
                    &[b, h, v, k],
                    mlx::mlx_dtype__MLX_FLOAT32,
                ));
                let a_log = ctx.keep(Array::from_data(
                    a_log_f32.as_ptr().cast(),
                    &[h],
                    mlx::mlx_dtype__MLX_FLOAT32,
                ));
                let dt_bias = ctx.keep(Array::from_data(
                    dt_bias_f32.as_ptr().cast(),
                    &[h],
                    mlx::mlx_dtype__MLX_FLOAT32,
                ));
                ctx.seed("qkv".into(), qkv);
                ctx.seed("cu_seqlens".into(), cu);
                ctx.seed("g".into(), g);
                ctx.seed("beta".into(), beta);
                ctx.seed("state".into(), state);
                ctx.seed("a_log".into(), a_log);
                ctx.seed("dt_bias".into(), dt_bias);
            };

            let mut plan_ref = Plan::new(Vec::new());
            let mut ctx_ref = TranslationContext::new(
                &mut plan_ref,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            ctx_ref.set_shape_keyed_compile(false);
            seed(&mut ctx_ref, false);
            delta(&mut ctx_ref, &node).expect("reference delta");
            let ref_out = ctx_ref.env_get("out").unwrap();
            let ref_state = ctx_ref.env_get("present_state").unwrap();
            let mut outs_ref = VectorArray::new();
            outs_ref.append(ref_out);
            outs_ref.append(ref_state);
            crate::mlx::eval(&outs_ref).unwrap();

            let dst_buf = bind_direct.then(|| AlignedF32Buf::new_zeroed((b * h * v * k) as usize));
            let mut plan_cand = Plan::new(vec![node.clone()]);
            let mut ctx_cand = TranslationContext::new(
                &mut plan_cand,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            ctx_cand.set_general_trace();
            seed(&mut ctx_cand, strided);
            if let Some(ref db) = dst_buf {
                let dst_arr = ctx_cand.keep(Array::from_data_managed(
                    db.ptr.cast(),
                    &[b, h, v, k],
                    mlx::mlx_dtype__MLX_FLOAT32,
                ));
                ctx_cand.seed(crate::engine::direct_gdn_dst_key("present_state"), dst_arr);
            }
            delta(&mut ctx_cand, &node).expect("candidate delta");
            let cand_out = ctx_cand.env_get("out").unwrap();
            let cand_state = ctx_cand.env_get("present_state").unwrap();
            if bind_direct {
                assert_eq!(ctx_cand.dtype_of(cand_state), mlx::mlx_dtype__MLX_UINT8);
            } else {
                assert_eq!(ctx_cand.dtype_of(cand_state), mlx::mlx_dtype__MLX_FLOAT32);
            }
            let mut outs_cand = VectorArray::new();
            outs_cand.append(cand_out);
            outs_cand.append(cand_state);
            crate::mlx::eval(&outs_cand).unwrap();
            unsafe { mlx::mlx_synchronize(stream.as_raw()) };

            let n_out = (n_tokens * h * v) as usize;
            let ref_out_s = unsafe {
                std::slice::from_raw_parts(
                    mlx::mlx_array_data_float16(ref_out) as *const u16,
                    n_out,
                )
            };
            let cand_out_s = unsafe {
                std::slice::from_raw_parts(
                    mlx::mlx_array_data_float16(cand_out) as *const u16,
                    n_out,
                )
            };
            for i in 0..n_out {
                let err = (f16_bits_to_f32(ref_out_s[i]) - f16_bits_to_f32(cand_out_s[i])).abs();
                assert!(
                    err <= 1e-3,
                    "output mismatch (v={v}, g_f16={g_f16}, beta_f16={beta_f16}, strided={strided}, bind_direct={bind_direct}): err={err}"
                );
            }
            let n_state = (b * h * v * k) as usize;
            let ref_state_s = unsafe {
                std::slice::from_raw_parts(mlx::mlx_array_data_float32(ref_state), n_state)
            };
            let cand_state_s = if let Some(ref db) = dst_buf {
                db.as_slice()
            } else {
                unsafe {
                    std::slice::from_raw_parts(mlx::mlx_array_data_float32(cand_state), n_state)
                }
            };
            for i in 0..n_state {
                let err = (ref_state_s[i] - cand_state_s[i]).abs();
                assert!(
                    err <= 1e-5,
                    "state mismatch (v={v}, g_f16={g_f16}, beta_f16={beta_f16}, strided={strided}, bind_direct={bind_direct}): err={err}"
                );
            }
            drop(ctx_cand);
            drop(dst_buf);
        }
    }

    struct AlignedU16Buf {
        ptr: *mut u16,
        len: usize,
        layout: std::alloc::Layout,
    }
    impl AlignedU16Buf {
        fn new_poisoned(len: usize, poison: u16) -> Self {
            let bytes = (len * std::mem::size_of::<u16>()).max(16384);
            let padded = (bytes + 16383) & !16383;
            let layout = std::alloc::Layout::from_size_align(padded, 16384).unwrap();
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut u16 };
            assert!(!ptr.is_null());
            for x in unsafe { std::slice::from_raw_parts_mut(ptr, len) } {
                *x = poison;
            }
            Self { ptr, len, layout }
        }
        fn as_slice(&self) -> &[u16] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
    impl Drop for AlignedU16Buf {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.ptr.cast(), self.layout) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_causal_conv_direct_parity(
        n_tokens: i32,
        channels: i32,
        k: i32,
        dilation: i32,
        has_bias: bool,
        silu: bool,
        capacity: i32,
        cap_count: i32,
    ) {
        crate::mlx::install_error_handler();
        let b = 1i32;
        let l = (k - 1) * dilation;
        let x_u16: Vec<u16> = (0..(n_tokens * channels) as usize)
            .map(|i| f32_to_f16_bits((((i * 29 + 7) % 83) as f32 - 41.0) * 0.03))
            .collect();
        let w_u16: Vec<u16> = (0..(channels * k) as usize)
            .map(|i| f32_to_f16_bits((((i * 17 + 5) % 53) as f32 - 26.0) * 0.02))
            .collect();
        let state_u16: Vec<u16> = (0..(b * channels * l) as usize)
            .map(|i| f32_to_f16_bits((((i * 11 + 3) % 61) as f32 - 30.0) * 0.025))
            .collect();
        let bias_u16: Vec<u16> = (0..channels as usize)
            .map(|i| f32_to_f16_bits((((i * 7 + 1) % 37) as f32 - 18.0) * 0.01))
            .collect();
        let cu_seqlens = [0i32, n_tokens];
        let capture_count = [cap_count];

        let tref = |name: &str| TensorRef {
            name: name.to_string(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };
        let empty = || TensorRef {
            name: String::new(),
            source: Src::Absent,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };
        let mut inputs = vec![
            tref("x"),
            tref("w"),
            tref("cu_seqlens"),
            if has_bias { tref("bias") } else { empty() },
            tref("state"),
        ];
        let mut outputs = vec![
            OutRef {
                name: "out".to_string(),
                external: true,
                ctx_index: 0,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            },
            OutRef {
                name: "present_conv".to_string(),
                external: true,
                ctx_index: 1,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            },
        ];
        if capacity > 0 {
            inputs.push(tref("capture_count"));
            outputs.push(OutRef {
                name: "conv_updates".to_string(),
                external: true,
                ctx_index: 2,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            });
        }
        let mut node = NodeDesc::new(
            "VarlenCausalConvWithState".to_string(),
            "com.microsoft".to_string(),
            1,
            crate::registry::CompileShapeSafety::ShapeKeyedOnly { reason: "test" },
        );
        node.inputs = inputs;
        node.outputs = outputs;
        node.ints
            .insert("dilation".to_string(), i64::from(dilation));
        node.ints
            .insert("state_update_capacity".to_string(), i64::from(capacity));
        node.strings.insert(
            "activation".to_string(),
            if silu { "silu" } else { "none" }.to_string(),
        );

        let seed_common = |ctx: &mut TranslationContext| {
            let x = ctx.keep(Array::from_data(
                x_u16.as_ptr().cast(),
                &[n_tokens, channels],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let w = ctx.keep(Array::from_data(
                w_u16.as_ptr().cast(),
                &[channels, 1, k],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            let cu = ctx.keep(Array::from_data(
                cu_seqlens.as_ptr().cast(),
                &[2],
                mlx::mlx_dtype__MLX_INT32,
            ));
            let st = ctx.keep(Array::from_data(
                state_u16.as_ptr().cast(),
                &[b, channels, l],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            ctx.seed("x".into(), x);
            ctx.seed("w".into(), w);
            ctx.seed("cu_seqlens".into(), cu);
            ctx.seed("state".into(), st);
            if has_bias {
                let bi = ctx.keep(Array::from_data(
                    bias_u16.as_ptr().cast(),
                    &[channels],
                    mlx::mlx_dtype__MLX_FLOAT16,
                ));
                ctx.seed("bias".into(), bi);
            }
            if capacity > 0 {
                let cc = ctx.keep(Array::from_data(
                    capture_count.as_ptr().cast(),
                    &[1],
                    mlx::mlx_dtype__MLX_INT32,
                ));
                ctx.seed("capture_count".into(), cc);
            }
        };

        let stream = Stream::new_default_gpu();
        let mut plan_ref = Plan::new(Vec::new());
        let mut ctx_ref = TranslationContext::new(
            &mut plan_ref,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        ctx_ref.set_shape_keyed_compile(false);
        seed_common(&mut ctx_ref);
        conv(&mut ctx_ref, &node).expect("reference conv");
        let ref_out = ctx_ref.env_get("out").unwrap();
        let ref_st = ctx_ref.env_get("present_conv").unwrap();
        let ref_upd = (capacity > 0).then(|| ctx_ref.env_get("conv_updates").unwrap());
        let mut outs_ref = VectorArray::new();
        outs_ref.append(ref_out);
        outs_ref.append(ref_st);
        if let Some(u) = ref_upd {
            outs_ref.append(u);
        }
        crate::mlx::eval(&outs_ref).unwrap();

        let dst_st_buf = AlignedU16Buf::new_poisoned((b * channels * l) as usize, 0x7bff);
        let dst_upd_buf = (capacity > 0)
            .then(|| AlignedU16Buf::new_poisoned((b * capacity * channels) as usize, 0x7bff));
        let mut plan_dir = Plan::new(vec![node.clone()]);
        let mut ctx_dir = TranslationContext::new(
            &mut plan_dir,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        ctx_dir.set_general_trace();
        seed_common(&mut ctx_dir);
        let dst_st_arr = ctx_dir.keep(Array::from_data_managed(
            dst_st_buf.ptr.cast(),
            &[b, channels, l],
            mlx::mlx_dtype__MLX_FLOAT16,
        ));
        ctx_dir.seed(
            crate::engine::direct_gdn_dst_key("present_conv"),
            dst_st_arr,
        );
        if let Some(ref ub) = dst_upd_buf {
            let dst_upd_arr = ctx_dir.keep(Array::from_data_managed(
                ub.ptr.cast(),
                &[b, capacity, channels],
                mlx::mlx_dtype__MLX_FLOAT16,
            ));
            ctx_dir.seed(
                crate::engine::direct_gdn_dst_key("conv_updates"),
                dst_upd_arr,
            );
        }
        conv(&mut ctx_dir, &node).expect("direct conv");
        let dir_out = ctx_dir.env_get("out").unwrap();
        let dir_st = ctx_dir.env_get("present_conv").unwrap();
        let dir_upd = (capacity > 0).then(|| ctx_dir.env_get("conv_updates").unwrap());
        assert_eq!(ctx_dir.dtype_of(dir_st), mlx::mlx_dtype__MLX_UINT8);
        assert_eq!(ctx_dir.shape_of(dir_st), vec![1]);
        if let Some(u) = dir_upd {
            assert_eq!(ctx_dir.dtype_of(u), mlx::mlx_dtype__MLX_UINT8);
            assert_eq!(ctx_dir.shape_of(u), vec![1]);
        }
        let mut outs_dir = VectorArray::new();
        outs_dir.append(dir_out);
        outs_dir.append(dir_st);
        if let Some(u) = dir_upd {
            outs_dir.append(u);
        }
        crate::mlx::eval(&outs_dir).unwrap();
        unsafe { mlx::mlx_synchronize(stream.as_raw()) };

        let n_out = (n_tokens * channels) as usize;
        let ref_out_s = unsafe {
            std::slice::from_raw_parts(mlx::mlx_array_data_float16(ref_out) as *const u16, n_out)
        };
        let dir_out_s = unsafe {
            std::slice::from_raw_parts(mlx::mlx_array_data_float16(dir_out) as *const u16, n_out)
        };
        for i in 0..n_out {
            let err = (f16_bits_to_f32(ref_out_s[i]) - f16_bits_to_f32(dir_out_s[i])).abs();
            assert!(
                err <= 1e-3,
                "conv output mismatch at {i} (k={k}, d={dilation}, silu={silu}): err={err}"
            );
        }
        let ref_st_s = unsafe {
            std::slice::from_raw_parts(
                mlx::mlx_array_data_float16(ref_st) as *const u16,
                dst_st_buf.len,
            )
        };
        assert_eq!(
            ref_st_s,
            dst_st_buf.as_slice(),
            "direct conv final state mismatch"
        );
        if let Some(ref ub) = dst_upd_buf {
            let ref_upd_s = unsafe {
                std::slice::from_raw_parts(
                    mlx::mlx_array_data_float16(ref_upd.unwrap()) as *const u16,
                    ub.len,
                )
            };
            assert_eq!(ref_upd_s, ub.as_slice(), "direct conv updates mismatch");
        }
        drop(ctx_dir);
        drop(dst_upd_buf);
        drop(dst_st_buf);
    }

    #[test]
    fn causal_conv_direct_matches_reference_on_gpu() {
        run_causal_conv_direct_parity(8, 128, 4, 1, true, true, 8, 8);
        run_causal_conv_direct_parity(8, 128, 4, 1, false, true, 8, 3);
        run_causal_conv_direct_parity(1, 64, 4, 1, true, false, 0, 0);
        run_causal_conv_direct_parity(5, 64, 3, 2, false, false, 8, 5);
    }
}
