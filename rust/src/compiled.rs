//! Unified compiled fast path (`mlx_compile`) — ONE parameterised core for every compiled strategy.
//!
//! The eager translator (`engine::TranslationContext::execute`) rebuilds and dispatches EVERY node
//! of a claimed subgraph as separate unfused MLX primitive launches on every Compute call. For a
//! decoder that is ~393 kernels per token; for a CNN/audio graph it is hundreds per inference —
//! dominating runtime. This module traces the WHOLE claimed subgraph translation into an
//! `mlx_closure` over its dynamic (non-constant) ctx inputs ONCE, compiles it with `mlx_compile`
//! (kernel fusion), caches the compiled closure on the plan, and on each subsequent call just
//! applies the compiled closure to the freshly-wrapped inputs.
//!
//! Historically this lived in two modules — a decode-only shapeless path and a general static-shape
//! path. They are now a single [`crate::engine::CompiledSubgraph`] core parameterised by a
//! [`crate::engine::CompiledConfig`] (`shape_mode` + the opt-in `kv_alias` / `rope_as_data` /
//! `delta_copyout` / `contiguous_outputs` features). The strategies are just configurations:
//!   * **decode**  = `{ Shapeless,  kv_alias, rope_as_data, delta_copyout }` — shapeless so a growing
//!     KV length never retraces; RoPE position + valid-past fed as DATA; delta KV copy-out.
//!   * **general** = `{ ShapeKeyed, contiguous_outputs }` — retraces on a shape change; no KV aliasing.
//!   * **prefill** = `{ ShapeKeyed, kv_alias, rope_as_data, delta_copyout }` (Phase 2) — the SAME
//!     decoder subgraph as decode but with a variable query length S>1, so it is shape-keyed.
//!
//! Two shapeless-compile tricks carried by `rope_as_data` (ported verbatim from the C++ blueprint):
//!   * **RoPE rotate-half via a `[hd,hd]` matmul** (only when `rotary_dim == head_dim`) so the
//!     compiled graph carries no Slice (which shapeless compile cannot shape-infer).
//!   * **Pre-sliced cos/sin rows fed as synthetic closure inputs**, so the position offset is DATA
//!     (not baked) and the compiled graph never slices a cos/sin cache at a runtime position.
//!
//! Ineligible plans and trace/apply failures fall back to the eager translator. Device evaluation
//! failures abort Run: published outputs may already alias inputs, making eager replay unsafe.

use std::collections::{HashMap, HashSet};
use std::os::raw::c_void;
use std::panic::AssertUnwindSafe;

use crate::engine::{
    DeltaWrite, DirectGdnOutput, DynInput, MlxError, NodeDesc, OutRef, PendingCopyBatch, Plan,
    ShapeMode, Slot, Src, SynthRope, TracePayload, TranslationContext, attention_cross_kv,
    attention_past_key, dim_i32, is_separate_qkv_attention, mlx_dtype_from_onnx,
    publish_device_output, read_ctx_input_metadata, read_ctx_input_raw, read_ctx_input_value,
    rope_row_key,
};
use crate::mlx::{self, Array, Closure, VectorArray};
use crate::registry::CompileShapeSafety;
use crate::sys::mlx as mlxsys;
use crate::sys::ort;

/// Shared metadata-specialization bound; not a memory credit or a data/owner key.
pub(crate) const MAX_COMPILED_SPECIALIZATIONS: usize = 16;

/// Decide whether a compiled fast path is allowed for this plan. The caller passes whether that
/// particular route has an unsupported graph-structure dependency. Static control flow is allowed
/// on the general route and specialized below.
pub fn compile_enabled(has_control_flow: bool) -> bool {
    let killed = std::env::var_os("ONNXRUNTIME_EP_MLX_NO_COMPILE")
        .map(|v| v != "0" && !v.is_empty())
        .unwrap_or(false);
    !has_control_flow && !killed
}

fn node_compile_shape_safety(node: &NodeDesc) -> CompileShapeSafety {
    node.compile_shape_safety
}

fn compile_shape_mode_supported(nodes: &[NodeDesc], shapeless: bool) -> bool {
    nodes.iter().all(|node| {
        (if shapeless {
            node_compile_shape_safety(node).allows_shapeless()
        } else {
            node_compile_shape_safety(node).allows_shape_keyed()
        }) && node
            .subgraphs
            .iter()
            .all(|subgraph| compile_shape_mode_supported(&subgraph.nodes, shapeless))
    })
}

/// Decode has no host-value specialization key. Shape/Size literals and host-read parameters
/// must therefore be proven safe independently of MLX's primitive output-shape inference.
pub fn decode_enabled(has_control_flow: bool, nodes: &[NodeDesc]) -> bool {
    compile_enabled(has_control_flow)
        && compile_shape_mode_supported(nodes, true)
        && !nodes.iter().any(reads_data_dependent_parameter)
}

/// Op types whose subgraphs keep their existing (eager / compiled-decode) routes because they are
/// incompatible with a single static-shape fused trace:
///   * cached attention ops carry KV-cache aliasing + delta copy-out semantics not modelled by the
///     general config (they take the decode/prefill configs instead); cache-free standard Attention
///     can use ordinary shape-keyed capture;
///   * host-computed ops GPU-eval their DYNAMIC input DATA mid-translate (`contiguous_eval`) and/or
///     emit a data-dependent output shape — both illegal inside an `mlx_compile` trace (the
///     placeholder has no data), so a subgraph containing one is never general-compiled.
fn is_general_compile_unsafe(n: &NodeDesc) -> bool {
    let cache_free_attention = n.domain.is_empty()
        && n.op_type == "Attention"
        && n.inputs
            .iter()
            .skip(4)
            .all(|input| input.source == Src::Absent)
        && n.outputs
            .iter()
            .skip(1)
            .all(|output| output.name.is_empty());
    (is_separate_qkv_attention(n) && !cache_free_attention)
        || matches!(
            n.op_type.as_str(),
            "GroupQueryAttention"
                | "PagedAttention"
                | "SparseAttention"
                | "Det"
                | "ImageDecoder"
                | "NonMaxSuppression"
                | "NonZero"
                | "TfIdfVectorizer"
                | "Unique"
        )
        || n.subgraphs
            .iter()
            .any(|sg| sg.nodes.iter().any(is_general_compile_unsafe))
}

pub(crate) fn host_parameter_indices(n: &NodeDesc) -> &'static [usize] {
    if n.domain == "pkg.onnax" && n.op_type == "SumToShape" {
        return &[1];
    }
    match n.op_type.as_str() {
        "Reshape" | "Expand" | "AffineGrid" | "Squeeze" | "Unsqueeze" => &[1],
        "ConstantOfShape" => &[0],
        "Slice" => &[1, 2, 3, 4],
        "Range" => &[0, 1, 2],
        "DFT" => &[1, 2],
        "STFT" => &[1, 3],
        "HannWindow" | "HammingWindow" | "BlackmanWindow" => &[0],
        "MelWeightMatrix" => &[0, 1, 2, 3, 4],
        "MaxUnpool" => &[1, 2],
        "TensorScatter" => &[2],
        "Col2Im" => &[1, 2],
        "CumSum" | "CumProd" => &[1],
        "RNN" | "GRU" | "LSTM" => &[4],
        "TopK" | "Split" => &[1],
        "Pad" => &[1, 3],
        "ReduceSum" | "ReduceMean" | "ReduceMax" | "ReduceMin" | "ReduceProd"
        | "ReduceSumSquare" | "ReduceL1" | "ReduceL2" | "ReduceLogSum" | "ReduceLogSumExp" => &[1],
        _ => &[],
    }
}

fn guarded_boundary_parameter(n: &NodeDesc, r: &crate::engine::TensorRef) -> bool {
    if n.domain == "pkg.onnax" && n.op_type == "SumToShape" {
        return r.source == Src::CtxInput;
    }
    matches!(
        n.op_type.as_str(),
        "Reshape"
            | "Expand"
            | "AffineGrid"
            | "Slice"
            | "ConstantOfShape"
            | "DFT"
            | "STFT"
            | "HannWindow"
            | "HammingWindow"
            | "BlackmanWindow"
            | "RNN"
            | "GRU"
            | "LSTM"
            | "TopK"
            | "Split"
            | "Pad"
            | "Squeeze"
            | "Unsqueeze"
    ) && r.source == Src::CtxInput
}

pub fn boundary_shape_inputs(nodes: &[NodeDesc]) -> Vec<usize> {
    let mut inputs = Vec::new();
    for node in nodes {
        for &i in host_parameter_indices(node) {
            if let Some(r) = node.inputs.get(i)
                && !r.constant
                && !r.shape_const
                && guarded_boundary_parameter(node, r)
                && !inputs.contains(&r.ctx_index)
            {
                inputs.push(r.ctx_index);
            }
        }
        for subgraph in &node.subgraphs {
            for index in boundary_shape_inputs(&subgraph.nodes) {
                if !inputs.contains(&index) {
                    inputs.push(index);
                }
            }
        }
    }
    inputs
}

/// Returns `Ok(Some(key))` when all boundary inputs are integer specialization values,
/// `Ok(None)` when specialization is cleanly declined (caller may fall back to eager), or
/// `Err(...)` when a fatal shadow materialization/quarantine error occurred (must NOT fall back).
fn boundary_shape_specialization_key(
    indices: &[usize],
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    shadow: Option<&crate::shadow::ShadowPipeline>,
) -> Result<Option<String>, MlxError> {
    if shadow.is_some_and(crate::shadow::ShadowPipeline::is_quarantined) {
        return Err(
            "onnxruntime-mlx: shadow pipeline quarantined after device completion failure; \
             recreate the InferenceSession"
                .into(),
        );
    }
    let mut key = String::new();
    for &index in indices {
        let Ok((data, shape, dtype)) = read_ctx_input_raw(api, kctx, index) else {
            return Ok(None);
        };
        if let Some(shadow) = shadow {
            let byte_len = crate::shadow::tensor_byte_len(&shape, dtype);
            shadow.materialize_if_present(data as usize, byte_len)?;
        }
        let count = shape.iter().try_fold(1usize, |count, &dim| {
            usize::try_from(dim)
                .ok()
                .and_then(|dim| count.checked_mul(dim))
        });
        let Some(count) = count.filter(|&count| count > 0 && count <= 64) else {
            return Ok(None);
        };
        if data.is_null() {
            return Ok(None);
        }
        let values: Vec<i64> = match dtype {
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => unsafe {
                std::slice::from_raw_parts(data as *const i64, count).to_vec()
            },
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 => unsafe {
                std::slice::from_raw_parts(data as *const i32, count)
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect()
            },
            _ => return Ok(None),
        };
        key.push_str(&format!("P{index}:{dtype}:{shape:?}={values:?};"));
    }
    Ok(Some(key))
}

/// Shape-keyed MLX caches do not observe input values. Only initializers, proven shape-constant
/// intermediates, or explicitly value-guarded general-route boundary parameters are safe.
fn reads_data_dependent_parameter(n: &NodeDesc) -> bool {
    reads_unguarded_parameter(n, false)
}

fn reads_unguarded_parameter(n: &NodeDesc, guard_boundary_values: bool) -> bool {
    if n.subgraphs.iter().any(|sg| {
        sg.nodes
            .iter()
            .any(|n| reads_unguarded_parameter(n, guard_boundary_values))
    }) {
        return true;
    }
    host_parameter_indices(n).iter().any(|&i| {
        n.inputs.get(i).is_some_and(|tr| {
            !matches!(tr.source, Src::Initializer | Src::Absent)
                && !tr.constant
                && !tr.shape_const
                && !(guard_boundary_values && guarded_boundary_parameter(n, tr))
        })
    })
}

/// General capture shares NO_COMPILE and also honors NO_GENERAL_COMPILE for eager A/B validation.
pub fn general_enabled(has_control_flow: bool, nodes: &[NodeDesc]) -> bool {
    if !compile_enabled(has_control_flow) {
        return false;
    }
    if std::env::var_os("ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE")
        .map(|v| v != "0" && !v.is_empty())
        .unwrap_or(false)
    {
        return false;
    }
    !nodes
        .iter()
        .any(|n| is_general_compile_unsafe(n) || reads_unguarded_parameter(n, true))
        && compile_shape_mode_supported(nodes, false)
}

/// Validate scalar metadata before touching control bytes. Shape [] is one
/// scalar; zero, negative and multi-element dimensions are rejected first.
///
/// # Safety
/// If metadata describes the requested one-element dtype, data must point to
/// that live element. Invalid metadata may use a null/unreadable pointer: it is
/// rejected without dereferencing it. Byte copying requires no i64 alignment.
unsafe fn checked_control_bytes<const N: usize>(
    data: *const std::ffi::c_void,
    shape: &[i64],
    dtype: ort::ONNXTensorElementDataType,
    expected: ort::ONNXTensorElementDataType,
    name: &str,
) -> Result<[u8; N], MlxError> {
    if dtype != expected {
        return Err(format!(
            "MLX control-flow input {name}: incorrect dtype {dtype}; supply the declared scalar control dtype {expected}"
        ));
    }
    if shape.iter().any(|&dimension| dimension != 1) {
        return Err(format!(
            "MLX control-flow input {name}: shape {shape:?} must contain exactly one element; supply a scalar or singleton tensor"
        ));
    }
    if data.is_null() {
        return Err(format!(
            "MLX control-flow input {name}: scalar control has null data; supply its live bytes"
        ));
    }
    let mut bytes = [0; N];
    unsafe { std::ptr::copy_nonoverlapping(data.cast::<u8>(), bytes.as_mut_ptr(), N) };
    Ok(bytes)
}

fn host_control_bytes<const N: usize>(
    r: &crate::engine::TensorRef,
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    expected: ort::ONNXTensorElementDataType,
) -> Result<[u8; N], MlxError> {
    let (data, shape, dtype) = match r.source {
        Src::Initializer => {
            let init = r
                .init
                .as_ref()
                .ok_or_else(|| format!("control-flow initializer {} has no data", r.name))?;
            if init.count != 1 {
                return Err(format!(
                    "MLX control-flow initializer {} has {} elements; supply exactly one scalar control",
                    r.name, init.count
                ));
            }
            (init.data, init.shape.clone(), init.dtype)
        }
        Src::CtxInput => read_ctx_input_raw(api, kctx, r.ctx_index)?,
        _ => {
            return Err(format!(
                "control-flow input {} is not host-readable; use eager execution for body-local controls",
                r.name
            ));
        }
    };
    // Source metadata and the dtype/shape guard establish N readable bytes for
    // these two typed call sites; no cast to an aligned i64 pointer is used.
    unsafe { checked_control_bytes(data, &shape, dtype, expected, &r.name) }
}

fn host_scalar_i64(
    r: &crate::engine::TensorRef,
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
) -> Result<i64, MlxError> {
    Ok(i64::from_ne_bytes(host_control_bytes(
        r,
        api,
        kctx,
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    )?))
}

fn host_scalar_bool(
    r: &crate::engine::TensorRef,
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
) -> Result<bool, MlxError> {
    let [value] = host_control_bytes(
        r,
        api,
        kctx,
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
    )?;
    Ok(value != 0)
}

/// Values that change the graph emitted by the eager Rust translator. MLX's shape-keyed cache only
/// observes tensor shapes/dtypes, so specialize the general closure explicitly when these scalar
/// values change. Scan needs no data key: its unroll count is the scan input's shape and therefore
/// already participates in MLX's native shape key.
pub fn control_flow_specialization_key(
    nodes: &[NodeDesc],
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
) -> Result<String, MlxError> {
    fn append(
        nodes: &[NodeDesc],
        api: *const ort::OrtApi,
        kctx: *mut ort::OrtKernelContext,
        out: &mut String,
        ordinal: &mut usize,
    ) -> Result<(), MlxError> {
        for node in nodes {
            match node.op_type.as_str() {
                "If" => {
                    let cond_ref = node
                        .inputs
                        .first()
                        .ok_or_else(|| "control-flow If has no condition input".to_string())?;
                    let cond = host_scalar_bool(cond_ref, api, kctx)?;
                    let current = *ordinal;
                    *ordinal += 1;
                    out.push_str(&format!("I{current}={};", u8::from(cond)));
                    let branch = if cond { "then_branch" } else { "else_branch" };
                    if let Some(sg) = node.subgraphs.iter().find(|sg| sg.attr_name == branch) {
                        append(&sg.nodes, api, kctx, out, ordinal)?;
                    }
                }
                "Loop" => {
                    let trip_ref = node
                        .inputs
                        .first()
                        .ok_or_else(|| "control-flow Loop has no trip-count input".to_string())?;
                    let cond_ref = node
                        .inputs
                        .get(1)
                        .ok_or_else(|| "control-flow Loop has no condition input".to_string())?;
                    let trip = host_scalar_i64(trip_ref, api, kctx)?;
                    let cond = host_scalar_bool(cond_ref, api, kctx)?;
                    let current = *ordinal;
                    *ordinal += 1;
                    out.push_str(&format!("L{current}={trip},{};", u8::from(cond)));
                    if cond
                        && trip > 0
                        && let Some(sg) = node.subgraphs.iter().find(|sg| sg.attr_name == "body")
                    {
                        append(&sg.nodes, api, kctx, out, ordinal)?;
                    }
                }
                "Scan" => {
                    if let Some(sg) = node.subgraphs.iter().find(|sg| sg.attr_name == "body") {
                        append(&sg.nodes, api, kctx, out, ordinal)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    let mut key = String::new();
    let mut ordinal = 0;
    append(nodes, api, kctx, &mut key, &mut ordinal)?;
    Ok(key)
}

/// Decide whether the compiled-PREFILL fast path (Phase 2) is allowed for this plan. Prefill is the
/// same decoder subgraph as decode but at query length S>1, so it needs a `GroupQueryAttention` node
/// (the RoPE/KV machinery build declines otherwise) and no control-flow.
///
/// DEFAULT ON. The shape-keyed prefill trace statically narrows attention to the valid prefix
/// `[0, valid_past+S)` (S and valid_past are fixed per shape key), so it no longer runs SDPA over the
/// full KV capacity — the compute-bound waste that made it a ~15-20% TTFT regression. With the
/// narrowing it is byte-identical to eager AND beats eager TTFT, so it is enabled by default. The
/// kill-switch `ONNXRUNTIME_EP_MLX_NO_PREFILL_COMPILE=1` forces eager prefill (A/B numerical validation / safety)
/// without touching the decode path. Also honours the global compile kill-switch. The build itself
/// falls back to eager for any non-decoder / partial-rotary shape.
pub fn prefill_enabled(has_control_flow: bool, nodes: &[NodeDesc]) -> bool {
    if !compile_enabled(has_control_flow) {
        return false;
    }
    if std::env::var_os("ONNXRUNTIME_EP_MLX_NO_PREFILL_COMPILE")
        .map(|v| v != "0" && !v.is_empty())
        .unwrap_or(false)
    {
        return false;
    }
    compile_shape_mode_supported(nodes, false)
        && !nodes.iter().any(reads_data_dependent_parameter)
        && nodes.iter().any(|n| n.op_type == "GroupQueryAttention")
}

/// Query sequence length S = trailing dim of the `input_ids` dynamic ctx input (decode => 1, prefill
/// => prompt length). Scans the plan nodes directly so it works before the compiled closure's
/// `dyn_inputs` list is built. Returns `None` if the input is not found / has no shape.
pub fn detect_seq_len(
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    plan: &Plan,
) -> Option<i32> {
    for node in &plan.nodes {
        for inp in &node.inputs {
            if inp.source == Src::CtxInput
                && !inp.constant
                && inp.name == "input_ids"
                && let Ok((shape, _t)) = read_ctx_input_metadata(api, kctx, inp.ctx_index)
            {
                return shape.last().map(|&d| d as i32);
            }
        }
    }
    if plan
        .nodes
        .iter()
        .any(|node| is_separate_qkv_attention(node) || node.op_type == "GroupQueryAttention")
    {
        // Decoder partitions may consume embeddings directly, or a dynamic position-id island may
        // split `input_ids` away from the main partition. The attention partition still receives a
        // rank-3 token-state boundary tensor [B,S,H], whose middle dimension is the query length.
        let mut seen = HashSet::new();
        for inp in plan.nodes.iter().flat_map(|n| n.inputs.iter()) {
            if inp.source == Src::CtxInput
                && !inp.constant
                && seen.insert(inp.ctx_index)
                && let Ok((shape, _t)) = read_ctx_input_metadata(api, kctx, inp.ctx_index)
                && shape.len() == 3
                && shape[1] > 0
            {
                return Some(shape[1] as i32);
            }
        }
    }
    None
}

/// Compiled GQA and RoPE traces assume one sequence: GQA ignores per-batch lengths and its batched
/// fallback reads host values. Symbolic-batch decoders therefore replay compiled only at batch 1.
fn compiled_attention_contract_holds(
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    plan: &Plan,
    slot: Slot,
) -> Result<bool, MlxError> {
    let guarded = |n: &&crate::engine::NodeDesc| {
        n.op_type == "GroupQueryAttention"
            || (slot == Slot::Decode && n.op_type == "RotaryEmbedding")
    };
    // GQA's past KV and lengths carry its batch, so unrelated partition inputs may batch
    // independently. A RoPE-only plan has no such anchor and checks every boundary input.
    if !plan.nodes.iter().any(|n| guarded(&n)) {
        return Ok(true);
    }
    let has_gqa = plan
        .nodes
        .iter()
        .any(|n| n.op_type == "GroupQueryAttention");
    // Compiled GQA ignores seqlens_k values, so the lengths must match the batch-1 contract that
    // eager validates: one element equal to total_sequence_length - 1. Unreadable lengths decline.
    // Replay shares one offset across the partition, and shape-keyed traces derive their static
    // past from the attention_mask width, so every total and that width must agree.
    let mask = plan
        .nodes
        .iter()
        .flat_map(|n| n.inputs.iter())
        .find(|inp| inp.source == Src::CtxInput && inp.name == "attention_mask");
    let mask_width = match mask {
        Some(mask) => read_ctx_input_metadata(api, kctx, mask.ctx_index)?
            .0
            .get(1)
            .copied(),
        None => None,
    };
    let mut shared_total = None;
    for n in plan
        .nodes
        .iter()
        .filter(|n| n.op_type == "GroupQueryAttention")
    {
        let (Some(lengths), Some(total)) = (n.inputs.get(5), n.inputs.get(6)) else {
            continue;
        };
        let value = |t| host_int_tensor(api, kctx, plan, t, 0);
        let (Some((lengths, _)), Some((total, _))) = (value(lengths)?, value(total)?) else {
            return Ok(false);
        };
        if lengths.len() != 1 || total.len() != 1 || lengths[0] != total[0] - 1 {
            return Ok(false);
        }
        let live_total = n.inputs[6].source == Src::CtxInput && !n.inputs[6].constant;
        if *shared_total.get_or_insert(total[0]) != total[0]
            || (mask.is_some() && mask_width != Some(total[0]))
            || (mask.is_none() && !live_total)
        {
            return Ok(false);
        }
    }
    let mut seen = HashSet::new();
    for inp in plan
        .nodes
        .iter()
        .filter(|n| !has_gqa || guarded(n))
        .flat_map(|node| node.inputs.iter())
    {
        let inp = match inp.source {
            Src::CtxInput => inp,
            Src::Intermediate => {
                match crate::ops::attention::reshaped_boundary_input(&plan.nodes, &inp.name) {
                    Some(input) => input,
                    None => continue,
                }
            }
            _ => continue,
        };
        if !inp.constant && seen.insert(inp.ctx_index) {
            let (shape, _dtype) = read_ctx_input_metadata(api, kctx, inp.ctx_index)?;
            if shape.len() >= 2 && shape[0] != 1 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Shapeless replay broadcasts skip normalization's residual Add, while eager rejects incompatible
/// input/skip extents. Boundary operands are checked live; in decode slots an in-plan operand
/// inherits the query's [1,S] token extent, and elsewhere it cannot be proven and declines.
fn skip_norm_shapes_hold(
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    plan: &Plan,
    slot: Slot,
) -> Result<bool, MlxError> {
    let seq_len = (slot == Slot::Decode)
        .then(|| detect_seq_len(api, kctx, plan))
        .flatten()
        .map(i64::from);
    for n in plan.nodes.iter().filter(|n| {
        matches!(
            n.op_type.as_str(),
            "SkipLayerNormalization" | "SkipSimplifiedLayerNormalization"
        )
    }) {
        let mut shapes = Vec::with_capacity(2);
        for inp in n.inputs.iter().take(2) {
            shapes.push(match inp.source {
                Src::CtxInput if !inp.constant => {
                    Some(read_ctx_input_metadata(api, kctx, inp.ctx_index)?.0)
                }
                Src::Intermediate => None,
                _ => continue,
            });
        }
        match (&shapes[..], seq_len) {
            ([Some(input), Some(skip)], _) => {
                if !crate::ops::norm::skip_shapes_compatible(input, skip) {
                    return Ok(false);
                }
            }
            (operands, _) if operands.iter().all(Option::is_none) => {}
            (operands, Some(s)) => {
                let token = |shape: &Vec<i64>| match shape.len() {
                    1 => true,
                    2 => shape[0] == s,
                    3 => shape[0] == 1 && shape[1] == s,
                    _ => false,
                };
                if !operands.iter().flatten().all(token) {
                    return Ok(false);
                }
            }
            (_, None) => return Ok(false),
        }
    }
    Ok(true)
}

/// Host value and shape of a small integer tensor, following value-exact integer chains such as
/// GenAI's `Cast(ReduceSum(mask) - 1)` and `Cast(Gather(Shape(mask), 1))`. `None` when the chain
/// leaves those ops or exceeds the element budget.
type HostInts = Option<(Vec<i64>, Vec<i64>)>;

const MAX_HOST_INTS: usize = 1 << 20;

fn host_integer_layout(
    shape: &[i64],
    dtype: ort::ONNXTensorElementDataType,
    certified: Option<&crate::engine::InitData>,
    name: &str,
) -> Result<Option<(usize, usize, usize)>, MlxError> {
    if shape.iter().any(|&dim| dim < 0) {
        return Err(format!(
            "MLX host integer input {name}: negative dimension in {shape:?}; supply a concrete nonnegative shape"
        ));
    }
    let count = if shape.contains(&0) {
        0
    } else {
        shape.iter().try_fold(1usize, |count, &dim| usize::try_from(dim).ok().and_then(|dim| count.checked_mul(dim))).ok_or_else(|| format!("MLX host integer input {name}: element count overflows for {shape:?}; reduce the input shape"))?
    };
    if let Some(metadata) = certified
        && (metadata.dtype != dtype || metadata.shape != shape || metadata.count != count)
    {
        return Err(format!(
            "MLX host integer input {name}: live dtype/shape/count differ from the certified initializer; keep the compiled initializer binding immutable"
        ));
    }
    let width = match dtype {
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 => 4,
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => 8,
        _ => return Ok(None),
    };
    if count > MAX_HOST_INTS {
        return Ok(None);
    }
    let bytes = count.checked_mul(width).ok_or_else(|| {
        format!("MLX host integer input {name}: byte count overflows; reduce the input shape")
    })?;
    Ok(Some((count, width, bytes)))
}

/// Validate all metadata and the actual span before reading even one byte.
/// # Safety
/// A nonempty, admitted span must reference `actual_bytes` live readable bytes.
unsafe fn checked_host_integer_values(
    data: *const c_void,
    shape: &[i64],
    dtype: ort::ONNXTensorElementDataType,
    actual_bytes: usize,
    certified: Option<&crate::engine::InitData>,
    name: &str,
) -> Result<HostInts, MlxError> {
    let Some((count, width, bytes)) = host_integer_layout(shape, dtype, certified, name)? else {
        return Ok(None);
    };
    if actual_bytes != bytes {
        return Err(format!(
            "MLX host integer input {name}: storage has {actual_bytes} bytes, expected {bytes} for {shape:?}; supply a complete tensor span"
        ));
    }
    if count == 0 {
        return Ok(Some((Vec::new(), shape.to_vec())));
    }
    if data.is_null() {
        return Err(format!(
            "MLX host integer input {name}: nonempty tensor has null storage; supply its live bytes"
        ));
    }
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes) };
    let values = if width == 4 {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i64::from(i32::from_ne_bytes(*b)))
            .collect()
    } else {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_ne_bytes(*b))
            .collect()
    };
    Ok(Some((values, shape.to_vec())))
}

fn host_int_tensor(
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    plan: &Plan,
    t: &crate::engine::TensorRef,
    depth: usize,
) -> Result<HostInts, MlxError> {
    if t.source == Src::CtxInput {
        let value = read_ctx_input_value(api, kctx, t.ctx_index)?;
        let api = unsafe { &*api };
        let (shape, dtype) = crate::engine::read_ort_tensor_metadata(api, value)?;
        let certified = t
            .is_constant_initializer()
            .then_some(t.init.as_ref())
            .flatten();
        let Some((count, _, expected_bytes)) =
            host_integer_layout(&shape, dtype, certified, &t.name)?
        else {
            return Ok(None);
        };
        let get_size = api.GetTensorSizeInBytes.ok_or("MLX host integer inputs require ORT GetTensorSizeInBytes; rebuild with the matching SDK")?;
        let mut bytes = 0;
        crate::engine::ort_status(
            api,
            unsafe { get_size(value, &mut bytes) },
            "GetTensorSizeInBytes for host integer input",
        )?;
        if bytes != expected_bytes {
            return Err(format!(
                "MLX host integer input {}: storage has {bytes} bytes, expected {expected_bytes}; supply a complete tensor span",
                t.name
            ));
        }
        // Zero tensors may legally expose null data; never construct a null slice.
        let data = if count == 0 {
            std::ptr::null()
        } else if let Some(data) = crate::device::host_data(api, value)? {
            data
        } else {
            let get_data = api
                .GetTensorData
                .ok_or("MLX host integer inputs require ORT GetTensorData")?;
            let mut data = std::ptr::null();
            crate::engine::ort_status(
                api,
                unsafe { get_data(value, &mut data) },
                "GetTensorData for host integer input",
            )?;
            data
        };
        return unsafe {
            checked_host_integer_values(data, &shape, dtype, bytes, certified, &t.name)
        };
    }
    if let Some(init) = &t.init {
        let Some((count, _, _)) =
            host_integer_layout(&init.shape, init.dtype, Some(init), &t.name)?
        else {
            return Ok(None);
        };
        let bytes = match &init.owned {
            Some(storage) => {
                if count != 0 && init.data != storage.as_ptr().cast() {
                    return Err(format!(
                        "MLX host integer initializer {}: data does not reference its retained owner; rebuild the initializer binding",
                        t.name
                    ));
                }
                storage.len()
            }
            None if count == 0 => 0,
            None => {
                return Err(format!(
                    "MLX host integer initializer {} has no retained payload owner; bind live context storage or retain owned bytes",
                    t.name
                ));
            }
        };
        return unsafe {
            checked_host_integer_values(
                init.data,
                &init.shape,
                init.dtype,
                bytes,
                Some(init),
                &t.name,
            )
        };
    }
    if t.source != Src::Intermediate || depth > 16 {
        return Ok(None);
    }
    let Some(node) = plan
        .nodes
        .iter()
        .find(|n| n.outputs.first().is_some_and(|o| o.name == t.name))
    else {
        return Ok(None);
    };
    if !matches!(node.domain.as_str(), "" | "ai.onnx") {
        return Ok(None);
    }
    let input = |i: usize| -> Result<HostInts, MlxError> {
        match node.inputs.get(i).filter(|t| !t.name.is_empty()) {
            Some(t) => host_int_tensor(api, kctx, plan, t, depth + 1),
            None => Ok(None),
        }
    };
    Ok(match node.op_type.as_str() {
        "Identity" => input(0)?,
        "Cast" => match node.ints.get("to").map(|&to| to as u32) {
            Some(ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) => input(0)?,
            Some(ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) => input(0)?
                .map(|(values, shape)| {
                    (values.iter().map(|&v| i64::from(v as i32)).collect(), shape)
                }),
            _ => None,
        },
        "Add" | "Sub" => match (input(0)?, input(1)?) {
            (Some((a, a_shape)), Some((b, b_shape))) => {
                let sub = node.op_type == "Sub";
                let apply = |x: i64, y: i64| {
                    if sub {
                        x.wrapping_sub(y)
                    } else {
                        x.wrapping_add(y)
                    }
                };
                if b.len() == 1 && a_shape.len() >= b_shape.len() {
                    Some((a.iter().map(|&x| apply(x, b[0])).collect(), a_shape))
                } else if a.len() == 1 && b_shape.len() >= a_shape.len() {
                    Some((b.iter().map(|&y| apply(a[0], y)).collect(), b_shape))
                } else if a_shape == b_shape {
                    Some((
                        a.iter().zip(&b).map(|(&x, &y)| apply(x, y)).collect(),
                        a_shape,
                    ))
                } else {
                    None
                }
            }
            _ => None,
        },
        "Shape" => node
            .inputs
            .first()
            .filter(|t| t.source == Src::CtxInput && !t.constant)
            .map(|t| read_ctx_input_metadata(api, kctx, t.ctx_index))
            .transpose()?
            .map(|(shape, _)| {
                let rank = shape.len() as i64;
                let clamp = |v: i64| (if v < 0 { v + rank } else { v }).clamp(0, rank) as usize;
                let start = clamp(node.ints.get("start").copied().unwrap_or(0));
                let end = clamp(node.ints.get("end").copied().unwrap_or(rank));
                let dims = shape[start..end.max(start)].to_vec();
                let len = dims.len() as i64;
                (dims, vec![len])
            }),
        "Gather" => match (input(0)?, input(1)?) {
            (Some((data, data_shape)), Some((indices, indices_shape)))
                if data_shape.len() == 1 && node.ints.get("axis").copied().unwrap_or(0) == 0 =>
            {
                let n = data.len() as i64;
                indices
                    .iter()
                    .map(|&i| {
                        let i = if i < 0 { i + n } else { i };
                        (0..n).contains(&i).then(|| data[i as usize])
                    })
                    .collect::<Option<Vec<_>>>()
                    .map(|values| (values, indices_shape))
            }
            _ => None,
        },
        "ReduceSum" => {
            let Some((values, shape)) = input(0)? else {
                return Ok(None);
            };
            let rank = shape.len() as i64;
            let axes = if node.since_version >= 13 {
                match input(1)? {
                    Some((axes, _)) => Some(axes),
                    None if node.inputs.get(1).is_none_or(|t| t.name.is_empty()) => None,
                    None => return Ok(None),
                }
            } else {
                node.int_arrays.get("axes").cloned()
            };
            let axes: Vec<usize> = match axes {
                Some(axes) if !axes.is_empty() => {
                    match axes
                        .iter()
                        .map(|&a| {
                            let a = if a < 0 { a + rank } else { a };
                            (0..rank).contains(&a).then_some(a as usize)
                        })
                        .collect::<Option<Vec<_>>>()
                    {
                        Some(axes) => axes,
                        None => return Ok(None),
                    }
                }
                _ if node.ints.get("noop_with_empty_axes").copied().unwrap_or(0) != 0 => {
                    return Ok(Some((values, shape)));
                }
                _ => (0..shape.len()).collect(),
            };
            let keep = node.ints.get("keepdims").copied().unwrap_or(1) != 0;
            let out_dims: Vec<i64> = shape
                .iter()
                .enumerate()
                .map(|(i, &d)| if axes.contains(&i) { 1 } else { d })
                .collect();
            let Some(count) = out_dims
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
                .filter(|&n| n <= MAX_HOST_INTS)
            else {
                return Ok(None);
            };
            let mut out = vec![0i64; count];
            for (flat, &v) in values.iter().enumerate() {
                let (mut rem, mut index, mut stride) = (flat, 0usize, 1usize);
                for axis in (0..shape.len()).rev() {
                    let coord = rem % shape[axis] as usize;
                    rem /= shape[axis] as usize;
                    if !axes.contains(&axis) {
                        index += coord * stride;
                    }
                    stride *= out_dims[axis] as usize;
                }
                out[index] = out[index].wrapping_add(v);
            }
            let out_shape = if keep {
                out_dims
            } else {
                (0..shape.len())
                    .filter(|i| !axes.contains(i))
                    .map(|i| shape[i])
                    .collect()
            };
            Some((out, out_shape))
        }
        _ => None,
    })
}

/// Smallest positive non-sliding GQA window. Compiled GQA attends to the whole valid prefix, which
/// equals the windowed result only while every query sees at most `local_window_size` keys.
fn compiled_gqa_window(plan: &Plan) -> i32 {
    plan.nodes
        .iter()
        .filter(|n| {
            n.op_type == "GroupQueryAttention"
                && n.ints.get("sliding_window_cache").copied().unwrap_or(0) == 0
        })
        .filter_map(|n| n.ints.get("local_window_size").copied())
        .filter(|&w| w > 0)
        .min()
        .map_or(i32::MAX, |w| w.min(i64::from(i32::MAX)) as i32)
}

pub fn detect_batch_size(
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    plan: &Plan,
) -> Option<i32> {
    let mut seen = HashSet::new();
    for inp in plan.nodes.iter().flat_map(|node| node.inputs.iter()) {
        if inp.source == Src::CtxInput
            && !inp.constant
            && seen.insert(inp.ctx_index)
            && let Ok((shape, _dtype)) = read_ctx_input_metadata(api, kctx, inp.ctx_index)
            && inp.name == "input_ids"
        {
            return shape.first().map(|&dim| dim as i32);
        }
    }
    None
}

fn kv_sequence_length(shape: &[i64]) -> Option<i64> {
    match shape.len() {
        3 => shape.get(1).copied(),
        4 => shape.get(2).copied(),
        _ => None,
    }
}

/// Sequence length of the first self-attention past-K cache. A zero-length self cache marks a new
/// generation and invalidates cached cross K/V for both contrib MHA and native ONNX Attention.
pub fn detect_attention_self_past_len(
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    plan: &Plan,
) -> Option<i64> {
    for node in &plan.nodes {
        let Some(past) = attention_past_key(node) else {
            continue;
        };
        if past.source != Src::CtxInput {
            continue;
        }
        let (shape, _dtype) = read_ctx_input_metadata(api, kctx, past.ctx_index).ok()?;
        return shape.get(2).copied();
    }
    None
}

/// Stable identity for the active attention generation: the first long cross-attention K boundary
/// buffer. Interleaved generators have different buffers, so a key change invalidates private MLX
/// input reuse instead of accidentally sharing one generator's cache with another.
pub fn detect_attention_generation_key(
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    plan: &Plan,
) -> Option<usize> {
    for node in &plan.nodes {
        let Some((key, _value)) = attention_cross_kv(node) else {
            continue;
        };
        let (data, shape, _dtype) = read_ctx_input_raw(api, kctx, key.ctx_index).ok()?;
        if kv_sequence_length(&shape).is_some_and(|length| length > 1) {
            return Some(data as usize);
        }
    }
    None
}

/// Detect whether this session drives a fixed-capacity SHARED KV buffer (present aliased onto past at
/// a runtime-owned max length) as opposed to the growing past/present contract. Reads live ctx once
/// at compiled-closure build time: `cap` = a GQA past-KV cache's seq-axis (2) length, and `total` =
/// valid keys after this step (= `total_sequence_length[0]`, or the `attention_mask` width when that
/// scalar is computed in-subgraph). Shared iff `cap > total - S` (the buffer holds more than the
/// valid past). Returns `(shared, mask_ctx_index, total_seq_ctx_index)`. `None` when the shape is not
/// a recognizable decoder GQA or GQAs mix shared and growing caches.
fn detect_shared_kv(
    plan: &Plan,
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
) -> Option<(bool, i32, i32)> {
    let s = detect_seq_len(api, kctx, plan).unwrap_or(1);
    let mask_ctx_index = plan
        .nodes
        .iter()
        .flat_map(|n| n.inputs.iter())
        .find(|inp| inp.source == Src::CtxInput && inp.name == "attention_mask")
        .map(|inp| inp.ctx_index as i32)
        .unwrap_or(-1);
    let mut detected = None;
    for node in &plan.nodes {
        if node.op_type != "GroupQueryAttention" || node.inputs.len() < 7 {
            continue;
        }
        // Capacity from the past-KV cache (input[3], a ctx input) seq axis.
        let past_k = &node.inputs[3];
        if past_k.source != Src::CtxInput {
            continue;
        }
        let cap = match read_ctx_input_raw(api, kctx, past_k.ctx_index) {
            Ok((_d, shape, _t)) => *shape.get(2)? as i32,
            Err(_) => continue,
        };
        // Valid keys after this step. Prefer total_sequence_length (input[6]) when it arrives as a
        // ctx input; otherwise recover it from the attention_mask width (the in-subgraph scalar is
        // Cast(Gather(Shape(attention_mask),1))).
        let ts = &node.inputs[6];
        let mut total_seq_ctx_index = -1;
        let total = if ts.source == Src::CtxInput && !ts.constant {
            total_seq_ctx_index = ts.ctx_index as i32;
            match read_ctx_input_raw(api, kctx, ts.ctx_index) {
                Ok((data, _shape, _t)) if !data.is_null() => unsafe { *(data as *const i32) },
                _ => continue,
            }
        } else if mask_ctx_index >= 0 {
            match read_ctx_input_raw(api, kctx, mask_ctx_index as usize) {
                Ok((_d, shape, _t)) => *shape.get(1)? as i32,
                Err(_) => continue,
            }
        } else {
            continue;
        };
        if s <= 0 || total < s || total - s > cap {
            return None;
        }
        let found = (cap > total - s, mask_ctx_index, total_seq_ctx_index);
        // One closure traces one cache contract; mixed shared and growing caches run eagerly.
        if detected.is_some_and(|d: (bool, i32, i32)| d.0 != found.0) {
            return None;
        }
        detected.get_or_insert(found);
    }
    detected
}

/// The live valid past length when this apply feeds GQA past K/V as valid-prefix views (see
/// [`Plan::narrow_shared_kv`]); `None` when the slot keeps full-capacity inputs.
fn narrow_kv_valid_past(
    plan_ptr: *mut Plan,
    slot: Slot,
    cfg: crate::engine::CompiledConfig,
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
) -> Result<Option<i32>, MlxError> {
    let plan = unsafe { &*plan_ptr };
    let c = slot.get(plan);
    if !plan.narrow_shared_kv || !c.shared_kv || cfg.shape_mode != ShapeMode::Shapeless {
        return Ok(None);
    }
    let s = detect_seq_len(api, kctx, plan).unwrap_or(1);
    let total = if c.total_seq_ctx_index >= 0 {
        let (data, _, _) = read_ctx_input_raw(api, kctx, c.total_seq_ctx_index as usize)?;
        if data.is_null() {
            return Ok(Some(0));
        }
        unsafe { *(data as *const i32) }
    } else if c.mask_ctx_index >= 0 {
        let (shape, _) = read_ctx_input_metadata(api, kctx, c.mask_ctx_index as usize)?;
        shape.get(1).copied().unwrap_or(0) as i32
    } else {
        return Ok(Some(0));
    };
    Ok(Some((total - s).max(0)))
}

/// The valid past length of a shared-buffer slot this apply, from `total_sequence_length` or the
/// `attention_mask` width; `None` when neither is a readable context input.
fn shared_valid_past(
    plan: &Plan,
    slot: Slot,
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    s: i32,
) -> Result<Option<i32>, MlxError> {
    let c = slot.get(plan);
    let total = if c.total_seq_ctx_index >= 0 {
        let (data, _, _) = read_ctx_input_raw(api, kctx, c.total_seq_ctx_index as usize)?;
        if data.is_null() {
            return Ok(None);
        }
        unsafe { *(data as *const i32) }
    } else if c.mask_ctx_index >= 0 {
        let (shape, _) = read_ctx_input_metadata(api, kctx, c.mask_ctx_index as usize)?;
        *shape.get(1).unwrap_or(&0) as i32
    } else {
        return Ok(None);
    };
    Ok(Some(total - s))
}

/// Metal page size used to round valid-prefix KV wraps and size classes.
const KV_PAGE: usize = 16384;

/// Wrap only the valid `[0, valid_past)` rows of each `[cap, hd]` slab of a borrowed
/// `[B,kv,cap,hd]` KV buffer. A GPU kernel that binds a no-copy wrap maps the whole buffer, so
/// importing the full fixed-capacity cache costs O(capacity) per token even when attention reads
/// only the prefix. Each slab wrap is rounded up to whole Metal pages within its slab. A buffer that
/// stays in place reuses a persistent whole-buffer wrap instead (see [`crate::input_wrap`]).
fn kv_prefix_input(
    data: *const std::os::raw::c_void,
    shape: &[i32],
    dtype: ort::ONNXTensorElementDataType,
    valid_past: i32,
    stream: mlxsys::mlx_stream,
    arena: &mut Vec<Array>,
) -> Result<Array, MlxError> {
    let (cap, hd) = (shape[2], shape[3]);
    let mdt = mlx_dtype_from_onnx(dtype);
    let row = hd as usize * unsafe { mlxsys::mlx_dtype_size(mdt) };
    let wrap_rows = if row > 0 && KV_PAGE.is_multiple_of(row) {
        let per_page = (KV_PAGE / row) as i32;
        (valid_past.saturating_add(per_page - 1) / per_page)
            .max(1)
            .saturating_mul(per_page)
            .min(cap)
    } else {
        valid_past.max(1).min(cap)
    };
    let slabs = shape[0] as usize * shape[1] as usize;
    let mut parts = VectorArray::new();
    let mut views = Vec::with_capacity(slabs);
    for slab in 0..slabs {
        let ptr = unsafe { data.cast::<u8>().add(slab * cap as usize * row) };
        let wrap = Array::from_data_managed(ptr.cast(), &[1, 1, wrap_rows, hd], mdt);
        let view = mk_slice(wrap.as_raw(), &[0; 4], &[1, 1, valid_past, hd], stream)?;
        parts.append(view.as_raw());
        arena.push(wrap);
        views.push(view);
    }
    if slabs == 1 {
        return Ok(views.pop().expect("one slab view"));
    }
    let mut joined = unsafe { mlxsys::mlx_array_new() };
    if unsafe { mlxsys::mlx_concatenate_axis(&mut joined, parts.as_raw(), 1, stream) } != 0 {
        return Err(format!(
            "MLX: failed to gather the valid KV prefix ({valid_past} of {cap} rows, shape {shape:?})"
        ));
    }
    let joined = Array::from_raw(joined);
    arena.extend(views);
    let target = [shape[0], shape[1], valid_past, hd];
    let mut out = unsafe { mlxsys::mlx_array_new() };
    if unsafe { mlxsys::mlx_reshape(&mut out, joined.as_raw(), target.as_ptr(), 4, stream) } != 0 {
        return Err(format!(
            "MLX: failed to reshape the valid KV prefix to {target:?}"
        ));
    }
    arena.push(joined);
    Ok(Array::from_raw(out))
}

/// A contiguous unit-stride slice `[start, stop)` -> owning [`Array`].
fn mk_slice(
    a: mlxsys::mlx_array,
    start: &[i32],
    stop: &[i32],
    stream: mlxsys::mlx_stream,
) -> Result<Array, MlxError> {
    let stride = vec![1i32; start.len()];
    let mut res = unsafe { mlxsys::mlx_array_new() };
    let rc = unsafe {
        mlxsys::mlx_slice(
            &mut res,
            a,
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            stride.as_ptr(),
            stride.len(),
            stream,
        )
    };
    if rc != 0 {
        unsafe { mlxsys::mlx_array_free(res) };
        return Err("mlx_slice failed".to_string());
    }
    Ok(Array::from_raw(res))
}

/// Concatenate two arrays along `axis` -> owning [`Array`].
fn mk_concat(
    a: mlxsys::mlx_array,
    b: mlxsys::mlx_array,
    axis: i32,
    stream: mlxsys::mlx_stream,
) -> Result<Array, MlxError> {
    let mut v = VectorArray::new();
    v.append(a);
    v.append(b);
    let mut res = unsafe { mlxsys::mlx_array_new() };
    let rc = unsafe { mlxsys::mlx_concatenate_axis(&mut res, v.as_raw(), axis, stream) };
    if rc != 0 {
        unsafe { mlxsys::mlx_array_free(res) };
        return Err("mlx_concatenate_axis failed".to_string());
    }
    Ok(Array::from_raw(res))
}

/// Shape (as `i32`) of a borrowed raw array handle.
fn shape_of(a: mlxsys::mlx_array) -> Vec<i32> {
    let nd = unsafe { mlxsys::mlx_array_ndim(a) };
    let sh = unsafe { mlxsys::mlx_array_shape(a) };
    (0..nd).map(|i| unsafe { *sh.add(i) }).collect()
}

struct LiveTraceContext<'a> {
    payload: *mut TracePayload,
    _resources: std::marker::PhantomData<&'a crate::resources::OperationResources>,
}
impl<'a> LiveTraceContext<'a> {
    // The caller keeps this stable payload Box alive until the guard drops.
    unsafe fn new(
        payload: *mut TracePayload,
        kctx: *mut ort::OrtKernelContext,
        resources: &'a crate::resources::OperationResources,
        shadow: Option<&'a crate::shadow::ShadowPipeline>,
    ) -> Self {
        unsafe {
            (*payload).kctx = kctx;
            (*payload).resources = resources;
            (*payload).shadow = shadow.map_or(std::ptr::null(), |s| s as *const _);
        }
        Self {
            payload,
            _resources: std::marker::PhantomData,
        }
    }
}
impl Drop for LiveTraceContext<'_> {
    fn drop(&mut self) {
        unsafe {
            (*self.payload).shadow = std::ptr::null();
            (*self.payload).resources = std::ptr::null();
            (*self.payload).kctx = std::ptr::null_mut();
        }
    }
}

/// The same actual-view validation is required by whole and internal capture.
pub(crate) fn needs_preflight(node: &NodeDesc) -> bool {
    crate::ops::vision::needs_roi_validation(node)
        || crate::ops::attention::needs_rotary_position_validation(node)
        || crate::ops::quant::needs_matmul_integer_validation(node)
}

fn preflight_producer(node: &NodeDesc, all: &[NodeDesc]) -> bool {
    matches!(
        node.op_type.as_str(),
        "Reshape" | "Squeeze" | "Unsqueeze" | "Flatten" | "Identity"
    ) && node.outputs.iter().any(|output| {
        all.iter()
            .filter(|n| crate::ops::attention::needs_rotary_position_validation(n))
            .any(|n| n.inputs.iter().any(|i| i.name == output.name))
    })
}

pub(crate) fn validate_preflight(
    ctx: &mut TranslationContext<'_>,
    region_nodes: &[NodeDesc],
    plan_nodes: &[NodeDesc],
) -> Result<bool, MlxError> {
    if region_nodes
        .iter()
        .any(crate::ops::vision::needs_roi_validation)
    {
        let nodes: Vec<_> = region_nodes
            .iter()
            .filter(|n| crate::ops::vision::needs_roi_validation(n))
            .cloned()
            .collect();
        if !crate::ops::vision::validate_compiled_rois(ctx, &nodes)? {
            return Ok(false);
        }
    }
    if region_nodes
        .iter()
        .any(crate::ops::attention::needs_rotary_position_validation)
    {
        let nodes: Vec<_> = region_nodes
            .iter()
            .filter(|n| crate::ops::attention::needs_rotary_position_validation(n))
            .cloned()
            .collect();
        if !crate::ops::attention::validate_compiled_rotary_positions(ctx, &nodes, plan_nodes)? {
            return Ok(false);
        }
    }
    if region_nodes
        .iter()
        .any(crate::ops::quant::needs_matmul_integer_validation)
    {
        let nodes: Vec<_> = region_nodes
            .iter()
            .filter(|n| crate::ops::quant::needs_matmul_integer_validation(n))
            .cloned()
            .collect();
        if !crate::ops::quant::validate_compiled_matmul_integer(ctx, &nodes)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The compiled fast path for the given `slot`. Returns:
///   * `Ok(true)`  — the call was handled by the compiled closure (outputs already copied out).
///   * `Ok(false)` — the plan is not compile-eligible (caller must fall back to the eager path).
///   * `Err(_)`    — a hard failure copying results out.
///
/// The plan is accessed through `plan_ptr` (raw) so that NO Rust `&mut Plan` is alive across
/// `mlx_closure_apply` — the trace thunk (invoked synchronously on the first apply / a retrace)
/// needs its own `&mut Plan`, so only one mutable access is ever live at a time (single-threaded,
/// reentrant via FFI, exactly like the C++ EP).
pub fn try_compiled(
    plan_ptr: *mut Plan,
    slot: Slot,
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    stream: mlxsys::mlx_stream,
    resources: &crate::resources::OperationResources,
    shadow: Option<&crate::shadow::ShadowPipeline>,
) -> Result<bool, MlxError> {
    let mut cfg = slot.get(unsafe { &*plan_ptr }).config;
    if !slot.get(unsafe { &*plan_ptr }).enabled {
        return Ok(false);
    }
    let preflight = unsafe { &*plan_ptr }.nodes.iter().any(needs_preflight);
    if preflight {
        let all = &unsafe { &*plan_ptr }.nodes;
        let nodes: Vec<_> = all
            .iter()
            .filter(|node| needs_preflight(node) || preflight_producer(node, all))
            .cloned()
            .collect();
        let mut ctx =
            TranslationContext::new(unsafe { &mut *plan_ptr }, api, kctx, stream, resources)
                .with_shadow_opt(shadow);
        if !validate_preflight(&mut ctx, &nodes, &nodes)? {
            return Ok(false);
        }
    }
    let general = &unsafe { &*plan_ptr }.general;
    let host_specialization_token = if slot == Slot::General
        && (general.control_flow_specialization_enabled
            || !general.boundary_shape_inputs.is_empty())
    {
        let mut key = if general.control_flow_specialization_enabled {
            match control_flow_specialization_key(&unsafe { &*plan_ptr }.nodes, api, kctx) {
                Ok(key) => key,
                Err(_) => return Ok(false),
            }
        } else {
            String::new()
        };
        match boundary_shape_specialization_key(&general.boundary_shape_inputs, api, kctx, shadow)?
        {
            Some(parameters) => key.push_str(&parameters),
            None => {
                log::debug!("boundary shape specialization declined; using eager");
                return Ok(false);
            }
        }
        if key.is_empty() {
            None
        } else {
            let general = slot.get_mut(unsafe { &mut *plan_ptr });
            if let Some(&token) = general.host_specializations.get(&key) {
                general.host_specialization_key = Some(key);
                Some(token)
            } else if general.host_specializations.len() >= MAX_COMPILED_SPECIALIZATIONS {
                log::debug!("host-value specialization limit reached; using eager for new values");
                return Ok(false);
            } else {
                let token = general.host_specializations.len() as i32 + 1;
                general.host_specializations.insert(key.clone(), token);
                general.host_specialization_key = Some(key);
                Some(token)
            }
        }
    } else {
        None
    };
    {
        let plan = unsafe { &*plan_ptr };
        let has_gqa = plan
            .nodes
            .iter()
            .any(|n| n.op_type == "GroupQueryAttention");
        let has_separate_attention = plan.nodes.iter().any(is_separate_qkv_attention);
        let has_fused_gqa_rope = plan.nodes.iter().any(|n| {
            n.op_type == "GroupQueryAttention" && n.ints.get("do_rotary").copied().unwrap_or(0) != 0
        });
        if has_gqa && !has_fused_gqa_rope {
            // Qwen exports standalone RotaryEmbedding nodes and sets GQA do_rotary=0. Keep the
            // compiled KV-cache machinery, but do not require or synthesize GQA cos/sin inputs.
            cfg.rope_as_data = false;
            slot.get_mut(unsafe { &mut *plan_ptr }).config = cfg;
        }
        if matches!(cfg.shape_mode, ShapeMode::Shapeless) && has_separate_attention && !has_gqa {
            // Separate-QKV Attention decode has no RoPE inputs and uses growing (non-aliased) KV
            // outputs. Its current-token Q/K/V shapes stay fixed at S=1 while concat carries the
            // dynamic past extent inside MLX, so shapeless compile can replay it without GQA's
            // synthetic RoPE or shared-buffer machinery.
            cfg.rope_as_data = false;
            cfg.kv_alias = false;
            cfg.delta_copyout = false;
            cfg.contiguous_outputs = true;
            slot.get_mut(unsafe { &mut *plan_ptr }).config = cfg;
        }
    }
    if (slot != Slot::General
        && (!compiled_attention_contract_holds(api, kctx, unsafe { &*plan_ptr }, slot)?
            || (!(cfg.rope_as_data || cfg.kv_alias)
                && compiled_gqa_window(unsafe { &*plan_ptr }) < i32::MAX)))
        || (cfg.shape_mode == ShapeMode::Shapeless
            && !skip_norm_shapes_hold(api, kctx, unsafe { &*plan_ptr }, slot)?)
    {
        return Ok(false);
    }
    // One-time discovery + compile. `build_closure` returns `false` for a TRANSIENT decline (the
    // constant cos/sin cache is not resident yet — it is only populated during the first eager
    // translation, which for prefill is the very first Compute call); in that case we leave
    // `attempted` unset so a later call retries once the cache is warm. Every other outcome (compiled,
    // or a permanent ineligibility / compile failure) is terminal and marks `attempted`.
    if !slot.get(unsafe { &*plan_ptr }).attempted {
        // Timing attribution: the one-time trace + `mlx_compile` (compile) phase.
        let shadow_active = shadow.is_some_and(crate::shadow::ShadowPipeline::may_shadow);
        let terminal = {
            let _phase = crate::trace::tracer().phase("compile");
            build_closure(plan_ptr, slot, api, kctx, stream, shadow_active)
        };
        if terminal {
            slot.get_mut(unsafe { &mut *plan_ptr }).attempted = true;
        }
    }
    if !slot.get(unsafe { &*plan_ptr }).valid {
        return Ok(false);
    }
    if cfg.kv_alias {
        let Some((shared, _, _)) = detect_shared_kv(unsafe { &*plan_ptr }, api, kctx) else {
            return Ok(false);
        };
        if shared != slot.get(unsafe { &*plan_ptr }).shared_kv {
            // Equal-shaped live lengths may switch growing versus fixed-capacity cache semantics.
            // Reuse the closure only for the cache contract it traced.
            return Ok(false);
        }
    }

    // Skip shape-keyed tracing for empty or native-unrepresentable input geometry on EVERY call.
    // Empty traces can abort inside MLX; dimensions beyond i32 cannot be wrapped as MLX arrays.
    // Metadata-only eager consumers need neither operation.
    if cfg.shape_mode == ShapeMode::ShapeKeyed {
        let plan = unsafe { &*plan_ptr };
        for di in &slot.get(plan).dyn_inputs {
            let (shape, _dtype) = read_ctx_input_metadata(api, kctx, di.ctx_index)?;
            if shape.contains(&0) || shape.iter().any(|&dim| dim > i32::MAX as i64) {
                return Ok(false);
            }
        }
    }

    // Gather the dynamic ctx inputs in closure order. Cross-attention K/V are immutable for one
    // generation and very large, so separate-QKV attention decoders copy them into MLX once and
    // reuse them for both contrib MHA and native ONNX Attention.
    let mut arena: Vec<Array> = Vec::new();
    // Unowned `Array::from_data_managed` / `unmanaged_kv` / `unmanaged_slots` / `kv_prefix_input`
    // wrappers: kept alive across synchronous `eval` + `synchronize` and NEVER passed into
    // process-global quarantine.
    let mut unowned_arena: Vec<Array> = Vec::new();
    let mut unowned_borrowed_ranges: Vec<(usize, usize)> = Vec::new();
    let mut unowned_borrow_unknown_len = false;
    let mut borrowed_inputs = false;
    let mut direct_written_map: HashMap<String, (usize, usize)> = HashMap::new();
    let mut consumed_shadow_tokens: Vec<crate::shadow::ShadowToken> = Vec::new();
    let mut consumed_shadow_ctx_indices: std::collections::HashSet<usize> =
        std::collections::HashSet::new();
    let mut kv_prefix_bytes = 0usize;
    // Bytes per valid row of the full-capacity shared K/V inputs a shape-keyed trace narrows itself.
    let mut kv_row_bytes = 0usize;
    let mut input = VectorArray::new();
    let shadow_active = shadow.is_some_and(crate::shadow::ShadowPipeline::is_run_active);
    let narrow_past = narrow_kv_valid_past(plan_ptr, slot, cfg, api, kctx)?;
    let sync_zero_copy = unsafe { &*plan_ptr }.uses_synchronous_zero_copy_inputs();
    let must_own_unregistered = shadow_active && !sync_zero_copy;
    let can_shadow_emit = shadow_active
        && narrow_past.is_none()
        && !unsafe { &*plan_ptr }.requires_cpu_stream
        && !unsafe { &*plan_ptr }.narrow_shared_kv
        && !sync_zero_copy;
    {
        let dyn_inputs = slot.get(unsafe { &*plan_ptr }).dyn_inputs.clone();
        let direct_gdn_outputs = slot.get(unsafe { &*plan_ptr }).direct_gdn_outputs.clone();
        let mut input_ranges: Vec<(usize, usize)> = Vec::with_capacity(dyn_inputs.len());
        let mut input_range_unknown = false;
        let record_unowned = |ptr: *const c_void,
                              bytes: Option<usize>,
                              ranges: &mut Vec<(usize, usize)>,
                              unknown: &mut bool| match bytes {
            Some(len) if !ptr.is_null() && len > 0 => {
                let r = (ptr as usize, len);
                if !ranges.contains(&r) {
                    ranges.push(r);
                }
            }
            Some(_) => {}
            None => *unknown = true,
        };
        // Native ONNX Attention supports empty past caches without freezing output geometry.
        // GQA append/writeback and integer-matmul zero outputs require eager empty calls.
        let reject_empty = cfg.shape_mode == ShapeMode::Shapeless
            && unsafe { &*plan_ptr }.nodes.iter().any(|n| {
                matches!(
                    n.op_type.as_str(),
                    "GroupQueryAttention"
                        | "MatMulInteger"
                        | "SkipLayerNormalization"
                        | "SkipSimplifiedLayerNormalization"
                )
            });
        let stable_cross_indices = if unsafe { &*plan_ptr }.stable_cross_cache_enabled {
            unsafe { &*plan_ptr }.stable_cross_ctx_indices.clone()
        } else {
            Vec::new()
        };
        for di in &dyn_inputs {
            let value = read_ctx_input_value(api, kctx, di.ctx_index)?;
            if let Some(array) = crate::device::array(unsafe { &*api }, value)? {
                if reject_empty && array.shape().contains(&0) {
                    return Ok(false);
                }
                input.append(array.as_raw());
                arena.push(array);
                continue;
            }
            if stable_cross_indices.contains(&di.ctx_index)
                && let Some(arr) = slot
                    .get(unsafe { &*plan_ptr })
                    .stable_cross_inputs
                    .get(&di.ctx_index)
            {
                input.append(arr.as_raw());
                continue;
            }
            let (data, shape, dtype) = read_ctx_input_raw(api, kctx, di.ctx_index)?;
            if crate::engine::packed4_signed(dtype).is_some() {
                return Ok(false);
            }
            // Empty boundaries can become read-only K/V through intermediate elementwise ops.
            // Never replay the decoder trace's total-S append or delta writeback for that call.
            if reject_empty && shape.contains(&0) {
                return Ok(false);
            }
            let ishape: Vec<i32> = shape
                .iter()
                .map(|&d| dim_i32(d))
                .collect::<Result<_, _>>()?;
            let byte_len = crate::shadow::tensor_byte_len_i32(&ishape, dtype);
            let checked_byte_len = crate::engine::checked_i32_tensor_storage_bytes(&ishape, dtype);
            if !data.is_null() {
                match checked_byte_len {
                    Some(len) if len > 0 => input_ranges.push((data as usize, len)),
                    Some(_) => {}
                    None => input_range_unknown = true,
                }
            }
            if stable_cross_indices.contains(&di.ctx_index)
                && kv_sequence_length(&shape).is_some_and(|length| length > 1)
            {
                if let Some(shadow) = shadow {
                    shadow.materialize_if_present(data as usize, byte_len)?;
                }
                let arr = resources.with_scope(crate::resources::Class::Kv, || {
                    let array = Array::from_data(data, &ishape, mlx_dtype_from_onnx(dtype));
                    if unsafe { mlxsys::mlx_array_eval(array.as_raw()) } != 0 { return Err("MLX: generation-bound KV cache copy failed; check KvCache arena capacity".into()); }
                    Ok(array)
                })?;
                input.append(arr.as_raw());
                slot.get_mut(unsafe { &mut *plan_ptr })
                    .stable_cross_inputs
                    .insert(di.ctx_index, arr);
                continue;
            }
            let narrow_input = unsafe { &*plan_ptr }.narrow_kv_past(di.ctx_index);
            if let Some(shadow) = shadow
                && shadow_active
            {
                if let Some((arr, token)) =
                    shadow.lookup(data as usize, byte_len, &ishape, mlx_dtype_from_onnx(dtype))?
                {
                    if let Some(vp) = narrow_past
                        && narrow_input
                    {
                        if ishape.len() != 4 || vp >= ishape[2] {
                            return Ok(false);
                        }
                        kv_prefix_bytes = kv_prefix_bytes.max(
                            ishape[0] as usize
                                * ishape[1] as usize
                                * vp as usize
                                * ishape[3] as usize
                                * unsafe { mlxsys::mlx_dtype_size(mlx_dtype_from_onnx(dtype)) },
                        );
                        let view = mk_slice(
                            arr.as_raw(),
                            &[0; 4],
                            &[ishape[0], ishape[1], vp, ishape[3]],
                            stream,
                        )?;
                        consumed_shadow_tokens.push(token);
                        consumed_shadow_ctx_indices.insert(di.ctx_index);
                        input.append(view.as_raw());
                        arena.push(arr);
                        arena.push(view);
                        continue;
                    }
                    consumed_shadow_tokens.push(token);
                    consumed_shadow_ctx_indices.insert(di.ctx_index);
                    input.append(arr.as_raw());
                    arena.push(arr);
                    continue;
                }
                shadow.materialize_if_present(data as usize, byte_len)?;
            }
            // Zero-copy wrap of the live ORT input buffer: MLX borrows it (no-op deallocator) for
            // this apply only. `arena` keeps the wrapper alive until after eval + copy-out, and the
            // ORT tensor is valid for the whole Compute call, so the borrow never dangles. In
            // shared-buffer mode this is the per-token past K/V full [B,kv,cap,hd] buffer whose
            // memcpy dominated decode. (ORT KV buffers are 16 KB page-aligned, so Metal takes the
            // true no-copy path; small unaligned inputs fall back to MLX's internal copy.)
            if let Some(imported) = resources.try_import_immutable_input(
                di.ctx_index,
                &ishape,
                mlx_dtype_from_onnx(dtype),
                &mut unsafe { &mut *plan_ptr }.immutable_inputs,
            )? {
                input.append(imported);
                continue;
            }
            let wrap = if must_own_unregistered {
                // Mutable caller buffers (`InputOwner` guarantees lifetime, not immutability) must
                // be copied into MLX-owned storage while shadow pipelining is active so async
                // batches and failed-sync quarantine never read caller memory after `Session::Run`
                // returns.
                None
            } else if resources.has_input_backing_api() {
                unsafe { &mut *plan_ptr }.input_wraps.registered(
                    di.ctx_index,
                    data,
                    &ishape,
                    mlx_dtype_from_onnx(dtype),
                    resources,
                )?
            } else if narrow_past.is_some() && narrow_input {
                // Only the existing stock-ORT unshadowed shared-K/V path uses VM pinning.
                unsafe { &mut *plan_ptr }.input_wraps.unmanaged_kv(
                    di.ctx_index,
                    data,
                    &ishape,
                    mlx_dtype_from_onnx(dtype),
                )
            } else if sync_zero_copy
                && checked_byte_len.is_some_and(|b| b >= 16384)
                && !data.is_null()
                && (data as usize).is_multiple_of(16384)
            {
                unsafe { &mut *plan_ptr }.input_wraps.unmanaged_slots(
                    di.ctx_index,
                    data,
                    &ishape,
                    mlx_dtype_from_onnx(dtype),
                    2,
                )
            } else {
                None
            };
            if resources.has_input_backing_api() {
                crate::trace::tracer()
                    .record_input_wrap(di.ctx_index, wrap.as_ref().map(|&(_, created)| created));
            }
            if let Some(vp) = narrow_past
                && narrow_input
            {
                if shadow_active {
                    return Ok(false);
                }
                // Mutable owner retention grants lifetime, not permission to return before GPU reads complete.
                borrowed_inputs = true;
                record_unowned(
                    data,
                    checked_byte_len,
                    &mut unowned_borrowed_ranges,
                    &mut unowned_borrow_unknown_len,
                );
                // A shared buffer always has capacity beyond the valid past; equality is a growing
                // cache, whose present must not be returned as new rows only.
                if ishape.len() != 4 || vp >= ishape[2] {
                    return Ok(false);
                }
                kv_prefix_bytes = kv_prefix_bytes.max(
                    ishape[0] as usize
                        * ishape[1] as usize
                        * vp as usize
                        * ishape[3] as usize
                        * unsafe { mlxsys::mlx_dtype_size(mlx_dtype_from_onnx(dtype)) },
                );
                crate::trace::tracer().record_kv_wrap(wrap.as_ref().map(|&(_, created)| created));
                let view = match wrap {
                    Some((full, _)) => {
                        let slice = mk_slice(
                            full.as_raw(),
                            &[0; 4],
                            &[ishape[0], ishape[1], vp, ishape[3]],
                            stream,
                        )?;
                        input.append(slice.as_raw());
                        unowned_arena.push(full.retained()?);
                        unowned_arena.push(slice);
                        continue;
                    }
                    None => kv_prefix_input(data, &ishape, dtype, vp, stream, &mut unowned_arena)?,
                };
                input.append(view.as_raw());
                unowned_arena.push(view);
                continue;
            }
            if let Some((array, _)) = wrap {
                borrowed_inputs = true;
                let retained = array.retained()?;
                let wrapped_ptr: *const c_void = retained.data_bytes().cast();
                record_unowned(
                    data,
                    checked_byte_len,
                    &mut unowned_borrowed_ranges,
                    &mut unowned_borrow_unknown_len,
                );
                if !wrapped_ptr.is_null() && !std::ptr::eq(wrapped_ptr, data) {
                    record_unowned(
                        wrapped_ptr,
                        checked_byte_len,
                        &mut unowned_borrowed_ranges,
                        &mut unowned_borrow_unknown_len,
                    );
                }
                input.append(retained.as_raw());
                // Synchronous caller-backed wraps stay in `unowned_arena` so failed eval proves
                // stream sync before returning to the caller and never quarantines mutable buffers.
                unowned_arena.push(retained);
                continue;
            }
            if ishape.len() == 4 && narrow_input {
                kv_row_bytes = kv_row_bytes.max(
                    ishape[0] as usize
                        * ishape[1] as usize
                        * ishape[3] as usize
                        * unsafe { mlxsys::mlx_dtype_size(mlx_dtype_from_onnx(dtype)) },
                );
            }
            let exact_byte_len = ishape
                .iter()
                .try_fold(1usize, |acc, &d| {
                    usize::try_from(d).ok().and_then(|dim| acc.checked_mul(dim))
                })
                .and_then(|count| {
                    onnx_runtime_ir::DataType::from_onnx(dtype as i32)
                        .and_then(|dt| dt.checked_storage_bytes(count))
                });
            // While a non-zero-copy shadowed run is active, ALWAYS copy unregistered host inputs
            // into MLX-owned storage so async batches and failure quarantine never reference
            // unowned caller memory.
            if must_own_unregistered || exact_byte_len.is_some_and(|b| b <= 4096) {
                let arr = Array::from_data(data, &ishape, mlx_dtype_from_onnx(dtype));
                input.append(arr.as_raw());
                arena.push(arr);
            } else {
                let arr = Array::from_data_managed(data, &ishape, mlx_dtype_from_onnx(dtype));
                input.append(arr.as_raw());
                if !data.is_null() && std::ptr::eq(arr.data_bytes().cast(), data) {
                    borrowed_inputs = true;
                    record_unowned(
                        data,
                        exact_byte_len,
                        &mut unowned_borrowed_ranges,
                        &mut unowned_borrow_unknown_len,
                    );
                    unowned_arena.push(arr);
                } else {
                    arena.push(arr);
                }
            }
        }
        // Synthetic destination inputs for direct-write packed SSM outputs (state & capture),
        // appended right after `dyn_inputs` so `trace_body` reads them at `[ndyn..ndyn+ndirect)`.
        if !direct_gdn_outputs.is_empty() {
            let mut seen_dst_ranges: Vec<(usize, usize)> = Vec::new();
            for dg in &direct_gdn_outputs {
                let mut prepared: Option<(Array, usize, usize)> = None;
                let width_ok = match dg.kind {
                    crate::engine::DirectOutputKind::GdnState
                    | crate::engine::DirectOutputKind::GdnUpdates { .. } => {
                        match dg.offsets_ctx_index {
                            Some(cu_idx) => read_ctx_input_raw(api, kctx, cu_idx)
                                .ok()
                                .filter(|(p, sh, dt)| {
                                    !p.is_null()
                                        && *dt
                                            == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                                        && sh.len() == 1
                                        && sh[0] >= 2
                                })
                                .map(|(p, sh, _)| {
                                    let n_tok =
                                        unsafe { *(p as *const i32).add(sh[0] as usize - 1) };
                                    (1..=8).contains(&n_tok)
                                })
                                .unwrap_or(false),
                            None => false,
                        }
                    }
                    crate::engine::DirectOutputKind::ConvState
                    | crate::engine::DirectOutputKind::ConvUpdates { .. } => true,
                };
                if width_ok
                    && !crate::device::enabled()
                    && !input_range_unknown
                    && let Ok((_, st_shape, st_dtype)) =
                        read_ctx_input_raw(api, kctx, dg.state_ctx_index)
                    && st_shape.iter().all(|&d| d > 0)
                {
                    let target_spec: Option<(
                        Vec<i64>,
                        ort::ONNXTensorElementDataType,
                        mlxsys::mlx_dtype,
                    )> = match dg.kind {
                        crate::engine::DirectOutputKind::GdnState => {
                            (st_dtype
                                == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                                && st_shape.len() == 4
                                && st_shape[3] == 128)
                                .then(|| {
                                    (
                                        st_shape.clone(),
                                        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                        mlxsys::mlx_dtype__MLX_FLOAT32,
                                    )
                                })
                        }
                        crate::engine::DirectOutputKind::GdnUpdates { cols } => {
                            (st_dtype
                                == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                                && st_shape.len() == 4
                                && st_shape[3] == 128
                                && cols > 0)
                                .then(|| {
                                    (
                                        vec![st_shape[0], cols],
                                        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                        mlxsys::mlx_dtype__MLX_FLOAT32,
                                    )
                                })
                        }
                        crate::engine::DirectOutputKind::ConvState => {
                            (st_dtype
                                == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                                && st_shape.len() == 3)
                                .then(|| {
                                    (
                                        st_shape.clone(),
                                        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                                        mlxsys::mlx_dtype__MLX_FLOAT16,
                                    )
                                })
                        }
                        crate::engine::DirectOutputKind::ConvUpdates { cap } => {
                            (st_dtype
                                == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                                && st_shape.len() == 3
                                && cap > 0)
                                .then(|| {
                                    (
                                        vec![st_shape[0], i64::from(cap), st_shape[1]],
                                        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                                        mlxsys::mlx_dtype__MLX_FLOAT16,
                                    )
                                })
                        }
                    };
                    if let Some((out_shape, out_otype, out_mlx_dt)) = target_spec
                        && let Ok(out_ishape) = out_shape
                            .iter()
                            .map(|&d| dim_i32(d))
                            .collect::<Result<Vec<i32>, _>>()
                        && let Some(dst_bytes) =
                            crate::engine::checked_i32_tensor_storage_bytes(&out_ishape, out_otype)
                        && dst_bytes > 0
                    {
                        let ort_api = unsafe { &*api };
                        let mut out_val: *mut ort::OrtValue = std::ptr::null_mut();
                        let st = unsafe {
                            ort_api.KernelContext_GetOutput.unwrap()(
                                kctx,
                                dg.output.ctx_index,
                                out_shape.as_ptr(),
                                out_shape.len(),
                                &mut out_val,
                            )
                        };
                        if st.is_null() {
                            let mut dst_ptr: *mut c_void = std::ptr::null_mut();
                            let st = unsafe {
                                ort_api.GetTensorMutableData.unwrap()(out_val, &mut dst_ptr)
                            };
                            if st.is_null() {
                                let dst_addr = dst_ptr as usize;
                                let overlaps_input =
                                    input_ranges.iter().any(|&(in_ptr, in_len)| {
                                        crate::shadow::ranges_overlap(
                                            dst_addr, dst_bytes, in_ptr, in_len,
                                        )
                                    });
                                let overlaps_dst =
                                    seen_dst_ranges.iter().any(|&(other_ptr, other_len)| {
                                        crate::shadow::ranges_overlap(
                                            dst_addr, dst_bytes, other_ptr, other_len,
                                        )
                                    });
                                if !dst_ptr.is_null()
                                    && dst_addr.is_multiple_of(16384)
                                    && !overlaps_input
                                    && !overlaps_dst
                                {
                                    let wrapped = if let Some((array, _)) =
                                        unsafe { &mut *plan_ptr }.output_wraps.unmanaged_slots(
                                            dg.output.ctx_index,
                                            dst_ptr as *const c_void,
                                            &out_ishape,
                                            out_mlx_dt,
                                            2,
                                        ) {
                                        array.retained().ok()
                                    } else {
                                        let arr = Array::from_data_managed(
                                            dst_ptr as *const c_void,
                                            &out_ishape,
                                            out_mlx_dt,
                                        );
                                        if std::ptr::eq(
                                            arr.data_bytes().cast(),
                                            dst_ptr as *const c_void,
                                        ) {
                                            Some(arr)
                                        } else {
                                            None
                                        }
                                    };
                                    if let Some(arr) = wrapped {
                                        seen_dst_ranges.push((dst_addr, dst_bytes));
                                        prepared = Some((arr, dst_addr, dst_bytes));
                                    }
                                }
                            } else {
                                unsafe { ort_api.ReleaseStatus.unwrap()(st) };
                            }
                        } else {
                            unsafe { ort_api.ReleaseStatus.unwrap()(st) };
                        }
                    }
                }
                if let Some((arr, dst_addr, dst_bytes)) = prepared {
                    borrowed_inputs = true;
                    let wrapped_ptr: *const c_void = arr.data_bytes().cast();
                    record_unowned(
                        dst_addr as *const c_void,
                        Some(dst_bytes),
                        &mut unowned_borrowed_ranges,
                        &mut unowned_borrow_unknown_len,
                    );
                    if !wrapped_ptr.is_null() && wrapped_ptr as usize != dst_addr {
                        record_unowned(
                            wrapped_ptr,
                            Some(dst_bytes),
                            &mut unowned_borrowed_ranges,
                            &mut unowned_borrow_unknown_len,
                        );
                    }
                    input.append(arr.as_raw());
                    unowned_arena.push(arr);
                    direct_written_map.insert(dg.output.name.clone(), (dst_addr, dst_bytes));
                } else {
                    let dummy: [u8; 1] = [0u8];
                    let arr = Array::from_data(
                        dummy.as_ptr() as *const c_void,
                        &[1],
                        mlxsys::mlx_dtype__MLX_UINT8,
                    );
                    input.append(arr.as_raw());
                    arena.push(arr);
                }
            }
        }
        if let Some(token) = host_specialization_token {
            let zeros = vec![0u8; token as usize];
            let arr = Array::from_data(
                zeros.as_ptr() as *const std::os::raw::c_void,
                &[token],
                mlxsys::mlx_dtype__MLX_UINT8,
            );
            input.append(arr.as_raw());
            arena.push(arr);
        }
    }

    // ---- decode/prefill prologue: position + valid_past fed as DATA ------------------------------
    // `past` = RoPE start = position of the new query rows, and `s` = number of new rows (1 for
    // decode, S for prefill). Both the synth cos/sin rows and the KV delta below use them.
    let mut past: i32 = 0;
    let mut s_new: i32 = 0;
    if cfg.rope_as_data || cfg.kv_alias {
        let s = detect_seq_len(api, kctx, unsafe { &*plan_ptr }).unwrap_or(1);
        s_new = s;
        // Current RoPE start. In the growing contract this is the past-KV sequence length (past_k's
        // seq axis). In the shared-buffer contract past_k's seq axis is the fixed capacity, so the
        // true position is the VALID past = attention_mask width - S. Fed as DATA via the rows below.
        past = {
            let plan = unsafe { &*plan_ptr };
            let c = slot.get(plan);
            if c.shared_kv && (c.total_seq_ctx_index >= 0 || c.mask_ctx_index >= 0) {
                match shared_valid_past(plan, slot, api, kctx, s)? {
                    Some(vp) => vp,
                    None => return Ok(false),
                }
            } else {
                if c.rope_past_ctx_index < 0 {
                    return Ok(false);
                }
                let idx = c.rope_past_ctx_index as usize;
                let axis = c.rope_past_axis as usize;
                let (shape, _t) = read_ctx_input_metadata(api, kctx, idx)?;
                if axis < shape.len() {
                    shape[axis] as i32
                } else {
                    0
                }
            }
        };

        if cfg.rope_as_data {
            // Pre-slice each fused-GQA RoPE cos/sin cache outside the compiled graph.
            let synth = slot.get(unsafe { &*plan_ptr }).synth_ropes.clone();
            for sr in &synth {
                let cache_raw = match unsafe { &*plan_ptr }.cache.get(&sr.cache_name) {
                    Some(a) => a.as_raw(),
                    None => return Ok(false),
                };
                let half = shape_of(cache_raw).get(1).copied().unwrap_or(0);
                if half == 0 {
                    return Ok(false);
                }
                let row = mk_slice(cache_raw, &[past, 0], &[past + s, half], stream)?;
                let full = mk_concat(row.as_raw(), row.as_raw(), 1, stream)?;
                input.append(full.as_raw());
                arena.push(row);
                arena.push(full);
            }
        }

        if past
            .checked_add(s)
            .is_none_or(|total| total > compiled_gqa_window(unsafe { &*plan_ptr }))
        {
            return Ok(false);
        }

        // Shared-buffer contract: append the live `valid_past` (= `past`) as a [1] int32 closure
        // input AFTER the synth RoPE rows. The compiled GQA op reads it to place the in-place K/V
        // write and build the causal mask — as pure per-step data, so shapeless compile never freezes
        // the growing offset. Kept in the arena for the apply's life.
        if slot.get(unsafe { &*plan_ptr }).shared_kv {
            let vp = [past];
            let arr = Array::from_data(
                vp.as_ptr() as *const std::os::raw::c_void,
                &[1],
                mlxsys::mlx_dtype__MLX_INT32,
            );
            input.append(arr.as_raw());
            arena.push(arr);
            if cfg.shape_mode == ShapeMode::ShapeKeyed && past >= 0 {
                // A shape-keyed trace bakes `valid_past` (see `build`); this `[valid_past + 1]`
                // token makes MLX retrace when it changes even if no input shape encodes it.
                let zeros = vec![0u8; past as usize + 1];
                let token = Array::from_data(
                    zeros.as_ptr() as *const std::os::raw::c_void,
                    &[past + 1],
                    mlxsys::mlx_dtype__MLX_UINT8,
                );
                input.append(token.as_raw());
                arena.push(token);
                // Its in-graph prefix transients grow with `valid_past` like decode's views.
                kv_prefix_bytes = kv_prefix_bytes.max(kv_row_bytes * past as usize);
            }
        }
    }

    // Take the compiled closure OUT of the plan so no `&mut Plan` field is borrowed across apply
    // (the trace thunk mutates the plan through `plan_ptr`).
    let closure = match slot.get_mut(unsafe { &mut *plan_ptr }).closure.take() {
        Some(c) => c,
        None => return Ok(false),
    };
    let payload = slot
        .get_mut(unsafe { &mut *plan_ptr })
        .payload
        .as_deref_mut()
        .ok_or("MLX: compiled closure has no trace payload; rebuild its plan")?
        as *mut TracePayload;
    // The Box stays stable through apply; retraces mutate caches, not payload ownership.
    // RAII clears borrowed callback state on success, error and Rust unwinding.
    let live = unsafe { LiveTraceContext::new(payload, kctx, resources, shadow) };
    let apply_res = closure.apply(&input);
    drop(live);
    slot.get_mut(unsafe { &mut *plan_ptr }).closure = Some(closure);

    let outs = match apply_res {
        Ok(v) => v,
        Err(e) => {
            let plan = unsafe { &mut *plan_ptr };
            slot.get_mut(plan).valid = false; // disable, fall back to eager
            if slot.get(plan).used_fast_topk {
                plan.fast_topk_disabled = true;
                slot.get_mut(plan).used_fast_topk = false;
            }
            if shadow.is_some_and(crate::shadow::ShadowPipeline::is_quarantined) {
                return Err(e);
            }
            if crate::trace::tracer().active() {
                log::debug!("compiled closure apply failed ({e}); falling back to eager");
            }
            return Ok(false);
        }
    };
    // Timing attribution: the synchronous GPU-inclusive eval phase of the compiled closure.
    let tr = crate::trace::tracer();
    let eval_t0 = if tr.active() {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let compiled = slot.get(unsafe { &*plan_ptr });
    let ext_len = compiled.ext_outputs.len();
    let guard_count = compiled.workspace_guards;
    if outs.size() != ext_len + guard_count {
        return Err("MLX compiled closure returned an unexpected output count".into());
    }
    for i in 0..guard_count {
        if !crate::ops::quant::matmul_integer_partial_fits(&outs.get(ext_len + i).shape()) {
            log::debug!("MatMulInteger: compiled workspace exceeds the limit; using eager");
            return Ok(false);
        }
    }
    let outs = if guard_count == 0 {
        outs
    } else {
        let mut values = VectorArray::new();
        for i in 0..ext_len {
            values.append(outs.get(i).as_raw());
        }
        // Do not keep guard-only partials alive across evaluation and copy-out.
        drop(outs);
        values
    };
    let mut device_outputs = !borrowed_inputs && ext_len > 0 && direct_written_map.is_empty();
    let mut published_device_output = false;
    if device_outputs {
        for i in 0..ext_len {
            let output = &slot.get(unsafe { &*plan_ptr }).ext_outputs[i];
            let published = publish_device_output(api, kctx, output, &outs.get(i))?;
            published_device_output |= published;
            device_outputs &= published;
        }
    }
    // A captured boundary must finish before its guard stops Metal capture.
    let capture = tr.begin_gpu_capture();
    // Async cross-subgraph shadow pipeline fast path for compiled subgraphs.
    if let Some(shadow) = shadow
        && can_shadow_emit
        && unowned_arena.is_empty()
        && !device_outputs
        && capture.is_none()
        && direct_written_map.is_empty()
        && ext_len > 0
        && kv_prefix_bytes == 0
        && !slot.get(unsafe { &*plan_ptr }).used_fast_topk
    {
        let kv_present: Vec<(String, usize)> = if cfg.delta_copyout {
            slot.get(unsafe { &*plan_ptr }).kv_present_names.clone()
        } else {
            Vec::new()
        };
        let ext_outputs: Vec<OutRef> = slot.get(unsafe { &*plan_ptr }).ext_outputs.clone();
        let deltas: Vec<Option<DeltaWrite>> = ext_outputs
            .iter()
            .map(
                |o| match kv_present.iter().find(|(name, _)| *name == o.name) {
                    Some((_, past_ctx)) => match read_ctx_input_raw(api, kctx, *past_ctx) {
                        Ok((p, _, _)) => Some(DeltaWrite {
                            axis: 2,
                            offset: past as i64,
                            count: s_new as i64,
                            alias_ptr: p as usize,
                            full_len: 0,
                        }),
                        Err(_) => None,
                    },
                    None => None,
                },
            )
            .collect();
        shadow.emit_outputs(
            api,
            kctx,
            unsafe { &*plan_ptr },
            stream,
            &ext_outputs,
            &outs,
            &deltas,
            arena,
            Vec::new(),
            consumed_shadow_tokens,
            &consumed_shadow_ctx_indices,
        )?;
        drop(outs);
        return Ok(true);
    }
    // Invalidate/materialize any overlapping shadow entries BEFORE launching GPU kernels that
    // write directly into ORT output buffers; doing so after `mlx::eval` would allow a
    // partial-overlap materialization or pending async batch to overwrite fresh GPU bytes.
    if let Some(shadow) = shadow {
        for &(dst_ptr, dst_bytes) in direct_written_map.values() {
            if dst_ptr != 0 && dst_bytes > 0 {
                shadow.invalidate_overlap(dst_ptr, dst_bytes)?;
            }
        }
    }
    let eval_result = if device_outputs && capture.is_none() {
        let result = unsafe { mlxsys::mlx_async_eval(outs.as_raw()) };
        if result == 0 {
            Ok(())
        } else {
            Err("MLX compiled device evaluation failed; inspect GPU availability".into())
        }
    } else {
        let _eval_region = tr.eval_region();
        mlx::eval(&outs)
    };
    if let Err(error) = eval_result {
        let plan = unsafe { &mut *plan_ptr };
        let used_fast_topk = slot.get(plan).used_fast_topk;
        slot.get_mut(plan).valid = false;
        if used_fast_topk {
            plan.fast_topk_disabled = true;
            slot.get_mut(plan).used_fast_topk = false;
        }
        let sync_ok = if let Some(shadow) = shadow {
            shadow.sync_or_quarantine_failed_eval(stream, outs, arena, Vec::new())
        } else {
            crate::shadow::sync_or_quarantine_unowned_eval(stream, outs, arena, Vec::new())
        };
        crate::shadow::verify_unowned_sync_or_abort(
            stream,
            sync_ok,
            &unowned_arena,
            "compiled evaluation",
        );
        // Drop unowned wrappers ONLY after stream synchronization above has been proven —
        // never pass them into `GLOBAL_QUARANTINE`.
        drop(unowned_arena);
        if !sync_ok || shadow.is_some_and(crate::shadow::ShadowPipeline::is_quarantined) {
            return Err(error);
        }
        if crate::device::enabled() && !(used_fast_topk && !published_device_output) {
            return Err(format!(
                "MLX compiled evaluation failed: {error}; device state may have changed, so reinitialize bound state tensors before retrying with sufficient GPU memory"
            ));
        }
        return Ok(false);
    }
    if let Some(t0) = eval_t0 {
        tr.record_phase("eval", t0.elapsed());
    }

    let ext_len = slot.get(unsafe { &*plan_ptr }).ext_outputs.len();
    if outs.size() != ext_len {
        slot.get_mut(unsafe { &mut *plan_ptr }).valid = false;
        return Ok(false);
    }

    let is_direct_sentinel =
        |a: &Array| a.dtype() == mlxsys::mlx_dtype__MLX_UINT8 && a.shape() == [1];

    // For synchronous zero-copy plans (`PagedAttention` / `GatedDeltaNet`), KV caches and
    // recurrent states stay zero-copy outside `ShadowPipeline` during synchronous `mlx::eval`.
    // Once eval completes and all non-direct outputs are verified disjoint from borrowed host
    // ranges, release synchronous input/output wraps and publish MLX-owned outputs (e.g.
    // `hidden_states`, feature taps, `attn_out`) into `ShadowPipeline` so the next partition
    // avoids GPU->host->GPU copies.
    let outs_disjoint_from_unowned = crate::engine::outputs_disjoint_from_unowned(
        &outs,
        ext_len,
        &unowned_borrowed_ranges,
        unowned_borrow_unknown_len,
    );
    if let Some(shadow) = shadow
        && shadow_active
        && sync_zero_copy
        && !unsafe { &*plan_ptr }.requires_cpu_stream
        && !unsafe { &*plan_ptr }.narrow_shared_kv
        && narrow_past.is_none()
        && !device_outputs
        && capture.is_none()
        && ext_len > 0
        && kv_prefix_bytes == 0
        && outs_disjoint_from_unowned
    {
        drop(unowned_arena);
        drop(arena);
        let kv_present: Vec<(String, usize)> = if cfg.delta_copyout {
            slot.get(unsafe { &*plan_ptr }).kv_present_names.clone()
        } else {
            Vec::new()
        };
        let ext_outputs: Vec<OutRef> = slot.get(unsafe { &*plan_ptr }).ext_outputs.clone();
        let mut filtered_ext: Vec<OutRef> = Vec::with_capacity(ext_len);
        let mut filtered_outs = VectorArray::new();
        let mut filtered_deltas: Vec<Option<DeltaWrite>> = Vec::with_capacity(ext_len);
        for (i, o) in ext_outputs.iter().enumerate() {
            let a = outs.get(i);
            if direct_written_map.contains_key(&o.name) && is_direct_sentinel(&a) {
                continue;
            }
            filtered_ext.push(o.clone());
            filtered_outs.append(a.as_raw());
            let delta = match kv_present.iter().find(|(name, _)| *name == o.name) {
                Some((_, past_ctx)) => match read_ctx_input_raw(api, kctx, *past_ctx) {
                    Ok((p, _, _)) => Some(DeltaWrite {
                        axis: 2,
                        offset: past as i64,
                        count: s_new as i64,
                        alias_ptr: p as usize,
                        full_len: 0,
                    }),
                    Err(_) => None,
                },
                None => None,
            };
            filtered_deltas.push(delta);
        }
        if !filtered_ext.is_empty() {
            shadow.emit_outputs(
                api,
                kctx,
                unsafe { &*plan_ptr },
                stream,
                &filtered_ext,
                &filtered_outs,
                &filtered_deltas,
                Vec::new(),
                Vec::new(),
                consumed_shadow_tokens,
                &consumed_shadow_ctx_indices,
            )?;
        } else {
            shadow.release_all_consumed_inputs(
                api,
                kctx,
                unsafe { &*plan_ptr },
                &consumed_shadow_ctx_indices,
                &mut consumed_shadow_tokens,
            );
        }
        drop(outs);
        return Ok(true);
    }

    // Shared-buffer KV `present` outputs alias `past` in ORT memory, so their per-call copy-out is a
    // delta write of only the `S` new rows at axis-2 offset `past` instead of the whole
    // [B,kv,cap,hd] buffer (the O(1) copy-out win). The write is gated on the present buffer actually
    // matching the recorded `past` pointer, so a non-aliasing runtime safely takes the full copy.
    // Empty set (growing / non-delta paths) => every output takes the full copy.
    let kv_present: Vec<(String, usize)> = if cfg.delta_copyout {
        slot.get(unsafe { &*plan_ptr }).kv_present_names.clone()
    } else {
        Vec::new()
    };
    let mut copy_batch = PendingCopyBatch::new();
    for i in 0..ext_len {
        let a = outs.get(i);
        // Clone the small OutRef so we don't hold a plan borrow across the copy-out FFI.
        let o: OutRef = slot.get(unsafe { &*plan_ptr }).ext_outputs[i].clone();
        if direct_written_map.contains_key(&o.name) && is_direct_sentinel(&a) {
            continue;
        }
        let narrow = unsafe { &*plan_ptr }.narrow_shared_kv;
        let delta = match kv_present.iter().find(|(name, _)| *name == o.name) {
            Some((_, past_ctx)) => match read_ctx_input_raw(api, kctx, *past_ctx) {
                Ok((p, shape, _)) => Some(DeltaWrite {
                    axis: 2,
                    offset: past as i64,
                    count: s_new as i64,
                    alias_ptr: p as usize,
                    full_len: if narrow {
                        shape.get(2).copied().unwrap_or(0)
                    } else {
                        0
                    },
                }),
                // A valid-prefix present cannot take the full-shape fallback copy.
                Err(e) if narrow => return Err(e),
                Err(_) => None,
            },
            None => None,
        };
        let retain_src = shadow.is_some_and(crate::shadow::ShadowPipeline::is_run_active)
            && unowned_arena.is_empty();
        copy_batch.push_or_copy(api, kctx, &o, a.as_raw(), delta, stream, shadow, retain_src)?;
    }
    copy_batch.finish();
    // Release consumed input shadow tokens AFTER copy-out so any delta/prefix materialization of a
    // single-consumer shadowed `past` buffer still finds the shadow entry live.
    if let Some(shadow) = shadow {
        shadow.release_all_consumed_inputs(
            api,
            kctx,
            unsafe { &*plan_ptr },
            &consumed_shadow_ctx_indices,
            &mut consumed_shadow_tokens,
        );
    }
    // `arena` and `unowned_arena` (transient per-call inputs) drop here — after eval + copy-out
    // have consumed them.
    drop(unowned_arena);
    drop(arena);
    drop(outs);
    if kv_prefix_bytes > 0 {
        // MLX reuses a cached buffer only within two pages of the request, so valid-prefix
        // transients that grow each token would strand their predecessors in the cache. Release
        // it whenever their size class moves (every 32 KiB of prefix per K/V buffer).
        let bucket = kv_prefix_bytes / (2 * KV_PAGE);
        let plan = unsafe { &mut *plan_ptr };
        if plan.narrow_kv_bucket != bucket {
            if plan.narrow_kv_bucket != 0 {
                unsafe { mlxsys::mlx_clear_cache() };
            }
            plan.narrow_kv_bucket = bucket;
        }
    }
    Ok(true)
}

/// One-time discovery + compile of the closure for `slot`. Populates the slot's `dyn_inputs`
/// (ordered dynamic ctx inputs = closure inputs) and `ext_outputs` (boundary outputs in append
/// order); for `rope_as_data` slots it also discovers `synth_ropes`, the RoPE-start source, and the
/// shared-KV contract. Compiles the closure (shapeless iff `shape_mode == Shapeless`). Leaves
/// `valid = false` (=> caller falls back to eager) if the plan is not eligible or the compile fails.
///
/// Returns whether the outcome is TERMINAL: `true` after a successful compile or a permanent
/// ineligibility, `false` for a transient decline (the constant cos/sin cache is not resident yet)
/// so the caller retries on a later call once the constants have been warmed by an eager translation.
fn build_closure(
    plan_ptr: *mut Plan,
    slot: Slot,
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    stream: mlxsys::mlx_stream,
    shadow_active: bool,
) -> bool {
    let cfg = slot.get(unsafe { &*plan_ptr }).config;
    if !compile_shape_mode_supported(
        &unsafe { &*plan_ptr }.nodes,
        cfg.shape_mode == ShapeMode::Shapeless,
    ) {
        return true;
    }

    let mut dyn_inputs: Vec<DynInput> = Vec::new();
    let mut direct_gdn_outputs: Vec<DirectGdnOutput> = Vec::new();
    let mut ext_outputs: Vec<OutRef> = Vec::new();
    let mut synth_ropes: Vec<SynthRope> = Vec::new();
    let mut rope_past: i32 = -1;
    {
        let plan = unsafe { &*plan_ptr };
        // Ordered, de-duplicated dynamic (non-constant) ctx inputs = the closure input vector.
        let mut seen: HashSet<String> = HashSet::new();
        fn collect_body_inputs(
            nodes: &[NodeDesc],
            seen: &mut HashSet<String>,
            dyn_inputs: &mut Vec<DynInput>,
        ) {
            for node in nodes {
                for (i, inp) in node.inputs.iter().enumerate() {
                    if node.op_type == "CastLike" && i == 1 {
                        // Only the statically declared dtype is used, never target data or shape.
                        continue;
                    }
                    if inp.source == Src::CtxInput && !inp.constant && seen.insert(inp.name.clone())
                    {
                        dyn_inputs.push(DynInput {
                            name: inp.name.clone(),
                            ctx_index: inp.ctx_index,
                        });
                    }
                }
                if matches!(node.op_type.as_str(), "If" | "Loop" | "Scan") {
                    for sg in &node.subgraphs {
                        collect_body_inputs(&sg.nodes, seen, dyn_inputs);
                    }
                }
            }
        }
        for node in &plan.nodes {
            for (i, inp) in node.inputs.iter().enumerate() {
                if node.op_type == "CastLike" && i == 1 {
                    // Other consumers still collect this input if they need its live data.
                    continue;
                }
                if inp.source == Src::CtxInput && !inp.constant && seen.insert(inp.name.clone()) {
                    dyn_inputs.push(DynInput {
                        name: inp.name.clone(),
                        ctx_index: inp.ctx_index,
                    });
                    if (cfg.rope_as_data || cfg.kv_alias)
                        && rope_past < 0
                        && inp.name.contains(".key")
                    {
                        rope_past = inp.ctx_index as i32;
                    }
                }
            }
            if rope_past < 0 {
                rope_past = plan
                    .nodes
                    .iter()
                    .find(|n| n.op_type == "GroupQueryAttention" && n.inputs.len() > 3)
                    .map(|n| &n.inputs[3])
                    .filter(|inp| inp.source == Src::CtxInput && !inp.constant)
                    .map(|inp| inp.ctx_index as i32)
                    .unwrap_or(-1);
            }
            if slot == Slot::General && matches!(node.op_type.as_str(), "If" | "Loop" | "Scan") {
                for sg in &node.subgraphs {
                    collect_body_inputs(&sg.nodes, &mut seen, &mut dyn_inputs);
                }
            }
        }
        // External boundary outputs, in stable node/output order.
        for node in &plan.nodes {
            for o in &node.outputs {
                if o.external {
                    ext_outputs.push(o.clone());
                }
            }
            if slot == Slot::General && !cfg.rope_as_data && !cfg.kv_alias {
                let mut try_push_direct =
                    |out: &OutRef,
                     expected_otype: ort::ONNXTensorElementDataType,
                     kind: crate::engine::DirectOutputKind,
                     state_ctx_index: usize,
                     offsets_ctx_index: Option<usize>| {
                        if plan.scatter_stats.can_direct_write_output(out)
                            && out.otype == expected_otype
                            && (!shadow_active
                                || (plan.graph_output_ctx_indices.contains(&out.ctx_index)
                                    && plan
                                        .output_consumer_counts
                                        .get(&out.ctx_index)
                                        .copied()
                                        .unwrap_or(0)
                                        == 0))
                            && !direct_gdn_outputs.iter().any(|d| {
                                d.output.ctx_index == out.ctx_index || d.output.name == out.name
                            })
                        {
                            direct_gdn_outputs.push(DirectGdnOutput {
                                key: crate::engine::direct_gdn_dst_key(&out.name),
                                kind,
                                state_ctx_index,
                                offsets_ctx_index,
                                output: out.clone(),
                            });
                        }
                    };
                if node.op_type == "GatedDeltaNet"
                    && node.inputs.len() > 6
                    && node.outputs.len() > 1
                    && node.inputs[6].source == Src::CtxInput
                {
                    let state_idx = node.inputs[6].ctx_index;
                    let off_idx = (node.inputs[3].source == Src::CtxInput)
                        .then_some(node.inputs[3].ctx_index);
                    try_push_direct(
                        &node.outputs[1],
                        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                        crate::engine::DirectOutputKind::GdnState,
                        state_idx,
                        off_idx,
                    );
                    let cap = node.ints.get("state_update_capacity").copied().unwrap_or(0);
                    if cap > 0
                        && node.outputs.len() > 2
                        && let Some(cols) = node.gdn_updates_cols
                    {
                        try_push_direct(
                            &node.outputs[2],
                            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                            crate::engine::DirectOutputKind::GdnUpdates { cols },
                            state_idx,
                            off_idx,
                        );
                    }
                } else if node.op_type == "VarlenCausalConvWithState"
                    && node.inputs.len() > 4
                    && node.outputs.len() > 1
                    && node.inputs[4].source == Src::CtxInput
                {
                    let state_idx = node.inputs[4].ctx_index;
                    try_push_direct(
                        &node.outputs[1],
                        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        crate::engine::DirectOutputKind::ConvState,
                        state_idx,
                        None,
                    );
                    let cap = node.ints.get("state_update_capacity").copied().unwrap_or(0);
                    if cap > 0 && node.outputs.len() > 2 {
                        try_push_direct(
                            &node.outputs[2],
                            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                            crate::engine::DirectOutputKind::ConvUpdates { cap: cap as i32 },
                            state_idx,
                            None,
                        );
                    }
                }
            }
        }
        // Distinct RoPE cos/sin caches (GQA inputs[7]/[8] when do_rotary). Their per-step rows are
        // fed as synthetic closure inputs so the compiled graph never slices a cache at runtime.
        if cfg.rope_as_data {
            let mut synth_seen: HashSet<String> = HashSet::new();
            for node in &plan.nodes {
                if node.op_type != "GroupQueryAttention" || node.inputs.len() < 9 {
                    continue;
                }
                let do_rotary = node.ints.get("do_rotary").copied().unwrap_or(0) != 0;
                if !do_rotary {
                    continue;
                }
                for idx in [7usize, 8usize] {
                    let nm = &node.inputs[idx].name;
                    if synth_seen.insert(nm.clone()) {
                        synth_ropes.push(SynthRope {
                            key: rope_row_key(nm),
                            cache_name: node.inputs[idx].cache_key(),
                        });
                    }
                }
            }
        }
    }

    // Need at least one dynamic input (else the graph is fully constant — cheap to leave eager) and
    // at least one boundary output. `rope_as_data` slots additionally need the decoder RoPE shape.
    if dyn_inputs.is_empty() || ext_outputs.is_empty() {
        if crate::trace::tracer().active() {
            log::debug!(
                "compiled closure declined: {} dynamic inputs, {} external outputs",
                dyn_inputs.len(),
                ext_outputs.len()
            );
        }
        return true;
    }
    if cfg.rope_as_data && (rope_past < 0 || synth_ropes.is_empty()) {
        return true; // not the expected decoder shape; stay on the eager path
    }

    let mut shared_kv = false;
    let mut mask_ctx_index = -1;
    let mut total_seq_ctx_index = -1;
    if cfg.rope_as_data {
        // The compiled RoPE uses a [hd,hd] rotate-half matmul, which requires rotary_dim == head_dim
        // (rot == hd). Validate from the live ctx (head dim = last axis of the past-KV cache) vs the
        // cos cache width (half); fall back to eager for a partial-rotary head.
        let hd = match read_ctx_input_raw(api, kctx, rope_past as usize) {
            Ok((_d, shape, _t)) => shape.last().copied().unwrap_or(0) as i32,
            Err(_) => 0,
        };
        // The cos/sin cache is a constant only loaded into `plan.cache` during an eager translation.
        // On the very first Compute call (prefill) it is not resident yet — a TRANSIENT condition, so
        // return non-terminal and retry once the constants are warm (the apply prologue needs them
        // too). A resident cache with the wrong width is a PERMANENT decline (partial-rotary head).
        let (half, cache_resident) = {
            let plan = unsafe { &*plan_ptr };
            match plan.cache.get(&synth_ropes[0].cache_name) {
                Some(a) => {
                    let sh = a.shape();
                    (if sh.len() >= 2 { sh[1] as i32 } else { 0 }, true)
                }
                None => (0, false),
            }
        };
        if !cache_resident {
            if crate::trace::tracer().active() {
                log::debug!("compiled closure deferred: RoPE cache is not resident");
            }
            return false; // transient — constants not warmed yet
        }
        if hd == 0 || half == 0 || 2 * half != hd {
            if crate::trace::tracer().active() {
                log::debug!(
                    "compiled closure declined: unsupported RoPE width (head={hd}, half={half})"
                );
            }
            return true; // partial-rotary head not supported by the compiled path
        }
    }
    if cfg.kv_alias {
        // Detect a fixed-capacity shared KV buffer once from live ctx. In that contract GQA writes
        // the new K/V in place at the (data-dependent) valid-past offset and emits present at the
        // buffer's full capacity — the trace handles both via a data start index + a static-shape
        // additive mask, so the compiled fast path still applies.
        let detected =
            detect_shared_kv(unsafe { &*plan_ptr }, api, kctx).unwrap_or((false, -1, -1));
        shared_kv = detected.0;
        mask_ctx_index = detected.1;
        total_seq_ctx_index = detected.2;
    }

    // Publish the discovered schema + a stable trace payload onto the slot.
    unsafe {
        let c = slot.get_mut(&mut *plan_ptr);
        c.config = cfg;
        c.shared_kv = shared_kv;
        c.mask_ctx_index = mask_ctx_index;
        c.total_seq_ctx_index = total_seq_ctx_index;
        c.dyn_inputs = dyn_inputs;
        c.direct_gdn_outputs = direct_gdn_outputs;
        c.ext_outputs = ext_outputs;
        c.synth_ropes = synth_ropes;
        c.rope_past_ctx_index = rope_past;
        c.rope_past_axis = 2;
        c.payload = Some(Box::new(TracePayload {
            plan: plan_ptr,
            resources: std::ptr::null(),
            ort_api: api,
            kctx,
            stream,
            shadow: std::ptr::null(),
            slot,
        }));
    }

    let payload_ptr: *mut c_void = unsafe {
        slot.get_mut(&mut *plan_ptr)
            .payload
            .as_mut()
            .unwrap()
            .as_mut() as *mut TracePayload as *mut c_void
    };
    // Shapeless (decode) so the growing KV length never triggers a recompile; shape-keyed (general /
    // prefill) so a changed input shape safely retraces (re-invokes the thunk) rather than
    // miscomputes. The trace thunk runs lazily on the first `apply`.
    let shapeless = matches!(cfg.shape_mode, ShapeMode::Shapeless);
    let base = Closure::new_func_payload(trace_thunk, payload_ptr);
    match Closure::compile(&base, shapeless) {
        Ok(compiled) => {
            let c = slot.get_mut(unsafe { &mut *plan_ptr });
            c.closure = Some(compiled);
            c.valid = true;
        }
        Err(e) => {
            if crate::trace::tracer().active() {
                log::debug!("compiled closure creation failed ({e}); falling back to eager");
            }
        }
    }
    true
}

/// `mlx_closure` trace thunk (payload = [`TracePayload`]): seed each dynamic ctx input (+ pre-sliced
/// RoPE row / valid_past for `rope_as_data`) from the closure input vector, translate the whole
/// subgraph, and return the cast external boundary outputs. Invoked lazily by mlx on the first
/// `apply` and again after any input shape change (shape-keyed slots). Never unwinds across the FFI
/// boundary.
extern "C" fn trace_thunk(
    out: *mut mlxsys::mlx_vector_array,
    input: mlxsys::mlx_vector_array,
    payload: *mut c_void,
) -> std::os::raw::c_int {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let pl = unsafe { &*(payload as *const TracePayload) };
        let resources = unsafe { pl.resources.as_ref() }
            .ok_or("MLX: compiled trace has no live operation resource view")?;
        resources.with_scope(crate::resources::Class::Session, || {
            trace_body(out, input, payload)
        })
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            // Correctness fallback (compiled trace failed → eager). Env-gated so a traced-off run
            // stays silent; the eager path still produces the correct result.
            if crate::trace::tracer().active() {
                log::debug!("compiled trace failed ({e}); falling back to eager");
            }
            1
        }
        Err(payload) => {
            // A panic inside the trace thunk is unexpected (a bug), unlike the benign trace-failed
            // decline above — never keep it silent, even with tracing off. The eager path below
            // still produces a correct result.
            let detail = crate::panic_payload_message(&payload);
            log::warn!(
                "compiled trace panicked ({detail}); falling back to the eager path (result still correct)"
            );
            1
        }
    }
}

fn trace_body(
    out: *mut mlxsys::mlx_vector_array,
    input: mlxsys::mlx_vector_array,
    payload: *mut c_void,
) -> Result<(), MlxError> {
    let pl = unsafe { &mut *(payload as *mut TracePayload) };
    let plan_ptr = pl.plan;
    let api = pl.ort_api;
    let kctx = pl.kctx;
    let stream = pl.stream;
    let slot = pl.slot;

    // Snapshot the closure schema (clone the small metadata) so no plan borrow overlaps translation.
    let (cfg, dyn_inputs, direct_gdn_outputs, synth_ropes, ext_outputs, shared_kv) = {
        let c = slot.get(unsafe { &*plan_ptr });
        (
            c.config,
            c.dyn_inputs.clone(),
            c.direct_gdn_outputs.clone(),
            c.synth_ropes.clone(),
            c.ext_outputs.clone(),
            c.shared_kv,
        )
    };

    // Shape-keyed (prefill) shared-buffer traces know `valid_past` statically: apply feeds a
    // `[valid_past + 1]` shape token, so each value has its own trace. Narrow the compiled attention
    // to the valid prefix `[0, valid_past+S)` instead of masking the full KV capacity.
    // Shapeless (decode) traces feed valid_past as data.
    let mut narrow = false;
    let mut static_valid_past = 0i32;
    if matches!(cfg.shape_mode, ShapeMode::ShapeKeyed) && shared_kv {
        let s = detect_seq_len(api, kctx, unsafe { &*plan_ptr }).unwrap_or(1);
        if let Some(vp) = shared_valid_past(unsafe { &*plan_ptr }, slot, api, kctx, s)?
            && vp >= 0
        {
            narrow = true;
            static_valid_past = vp;
        }
    }

    let (res_raw, kv_present, workspace_guards, used_fast_topk) = {
        let plan = unsafe { &mut *plan_ptr };
        let native_attention_decode = plan.native_attention_decode;
        let mut tc = TranslationContext::new(plan, api, kctx, stream, unsafe { &*pl.resources })
            .with_shadow_opt(unsafe { pl.shadow.as_ref() });
        // Independent of the branch below: record ShapeKeyed-ness alone (general/prefill vs decode),
        // for opt-in fast kernels that must never run during (Shapeless) decode.
        tc.set_shape_keyed_compile(matches!(cfg.shape_mode, ShapeMode::ShapeKeyed));
        if (matches!(cfg.shape_mode, ShapeMode::Shapeless) && native_attention_decode)
            || cfg.rope_as_data
            || cfg.kv_alias
        {
            // RoPE uses the pre-sliced cos/sin ROW placeholders + a matmul rotate-half, so the graph
            // carries no dynamic Slice (which shapeless `mlx_compile` cannot shape-infer).
            tc.set_compiled_trace(shared_kv, narrow, static_valid_past);
        } else {
            // General trace: dynamic inputs are shapeless placeholders with no host data, so any
            // mid-graph host eval must fail the trace cleanly (=> eager) rather than eval a tracer.
            tc.set_general_trace();
        }

        // Seed the dynamic ctx input placeholders (closure inputs [0..ndyn)).
        let ndyn = dyn_inputs.len();
        for (i, di) in dyn_inputs.iter().enumerate() {
            let mut a = unsafe { mlxsys::mlx_array_new() };
            unsafe { mlxsys::mlx_vector_array_get(&mut a, input, i) };
            let raw = tc.keep(Array::from_raw(a));
            tc.seed(di.name.clone(), raw);
        }
        // Seed direct-write `GatedDeltaNet` destination placeholders (`[ndyn..ndyn+ndirect)`).
        for (j, dg) in direct_gdn_outputs.iter().enumerate() {
            let mut a = unsafe { mlxsys::mlx_array_new() };
            unsafe { mlxsys::mlx_vector_array_get(&mut a, input, ndyn + j) };
            let raw = tc.keep(Array::from_raw(a));
            tc.seed(dg.key.clone(), raw);
        }
        let synth_base = ndyn + direct_gdn_outputs.len();
        if cfg.rope_as_data {
            // Seed the pre-sliced RoPE cos/sin row placeholders.
            for (j, sr) in synth_ropes.iter().enumerate() {
                let mut a = unsafe { mlxsys::mlx_array_new() };
                unsafe { mlxsys::mlx_vector_array_get(&mut a, input, synth_base + j) };
                let raw = tc.keep(Array::from_raw(a));
                tc.seed(sr.key.clone(), raw);
            }
        }
        // Shared-buffer: seed the live `valid_past` scalar after any synthetic RoPE rows.
        if shared_kv {
            let mut a = unsafe { mlxsys::mlx_array_new() };
            unsafe { mlxsys::mlx_vector_array_get(&mut a, input, synth_base + synth_ropes.len()) };
            let raw = tc.keep(Array::from_raw(a));
            tc.seed(crate::engine::GQA_VALID_PAST_KEY.to_string(), raw);
        }

        let res = tc.run_trace(&ext_outputs, cfg.contiguous_outputs)?;
        let kv_present = tc.take_compiled_kv_present();
        let workspace_guards = tc.compiled_workspace_guard_count();
        let used_fast_topk = tc.used_fast_topk();
        (res.into_raw(), kv_present, workspace_guards, used_fast_topk)
        // Owning outputs and MLX specialization tape retain reachable arrays.
        // Drop transient C wrappers with this translation, including failed retraces.
    };

    // Publish only output ownership and discovered KV metadata; the compiler
    // receives owning arrays, not borrowed handles into TranslationContext.
    unsafe {
        let c = slot.get_mut(&mut *plan_ptr);
        c.workspace_guards = workspace_guards;
        c.used_fast_topk |= used_fast_topk;
        if cfg.delta_copyout {
            c.kv_present_names = kv_present;
        }
        *out = res_raw;
    }
    Ok(())
}

#[cfg(test)]
mod shape_inference_tests {
    use super::*;
    use crate::engine::TensorRef;

    #[test]
    fn host_integer_inputs_reject_bad_geometry_and_short_spans_before_reading() {
        let int64 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        let unreadable = std::ptr::dangling::<u8>().cast();
        for shape in [&[-1][..], &[-1, 0][..], &[i64::MAX, 4][..]] {
            let error =
                unsafe { checked_host_integer_values(unreadable, shape, int64, 0, None, "axes") }
                    .unwrap_err();
            assert!(error.contains("axes"), "{error}");
            assert!(
                error.contains("negative") || error.contains("overflows"),
                "{error}"
            );
        }
        let error =
            unsafe { checked_host_integer_values(unreadable, &[2], int64, 8, None, "short") }
                .unwrap_err();
        assert!(error.contains("expected 16"), "{error}");
        assert!(
            unsafe { checked_host_integer_values(std::ptr::null(), &[1], int64, 8, None, "null") }
                .is_err()
        );
    }

    #[test]
    fn host_integer_inputs_preserve_empty_and_unaligned_values_and_validate_certification() {
        let int64 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        let int32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
        assert_eq!(
            unsafe {
                checked_host_integer_values(
                    std::ptr::null(),
                    &[0, i64::MAX, i64::MAX],
                    int64,
                    0,
                    None,
                    "empty",
                )
            }
            .unwrap(),
            Some((vec![], vec![0, i64::MAX, i64::MAX]))
        );
        #[repr(C, align(8))]
        struct AlignedBytes([u8; 17]);
        let mut storage = AlignedBytes([0; 17]);
        let bytes = &mut storage.0;
        assert_eq!(bytes.as_ptr() as usize % 8, 0);
        bytes[1..9].copy_from_slice(&(-7i64).to_ne_bytes());
        bytes[9..17].copy_from_slice(&i64::MAX.to_ne_bytes());
        let data = unsafe { bytes.as_ptr().add(1) }.cast();
        assert_eq!(
            unsafe { checked_host_integer_values(data, &[2], int64, 16, None, "unaligned") }
                .unwrap(),
            Some((vec![-7, i64::MAX], vec![2]))
        );
        let metadata = crate::engine::InitData {
            data: std::ptr::null(),
            shape: vec![2],
            dtype: int64,
            count: 2,
            owned: None,
        };
        for (shape, dtype) in [(&[1, 2][..], int64), (&[2][..], int32)] {
            assert!(
                unsafe {
                    checked_host_integer_values(
                        std::ptr::dangling::<u8>().cast(),
                        shape,
                        dtype,
                        16,
                        Some(&metadata),
                        "certified",
                    )
                }
                .unwrap_err()
                .contains("certified initializer")
            );
        }
        let bad_count = crate::engine::InitData {
            count: 3,
            ..metadata
        };
        assert!(
            unsafe {
                checked_host_integer_values(
                    std::ptr::dangling::<u8>().cast(),
                    &[2],
                    int64,
                    16,
                    Some(&bad_count),
                    "count",
                )
            }
            .is_err()
        );
        assert_eq!(
            host_integer_layout(&[(MAX_HOST_INTS + 1) as i64], int64, None, "bounded").unwrap(),
            None
        );
        assert_eq!(
            host_integer_layout(
                &[2],
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                None,
                "float"
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn host_integer_owned_initializer_rejects_short_or_unowned_payloads() {
        let int64 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        let owned = std::sync::Arc::new(crate::host_bytes::HostBytes::from(vec![0u8; 8]));
        let mut tensor = input("owned", Src::Initializer);
        tensor.init = Some(crate::engine::InitData {
            data: owned.as_ptr().cast(),
            shape: vec![2],
            dtype: int64,
            count: 2,
            owned: Some(owned),
        });
        let plan = Plan::new(vec![]);
        let error =
            host_int_tensor(std::ptr::null(), std::ptr::null_mut(), &plan, &tensor, 0).unwrap_err();
        assert!(error.contains("expected 16"), "{error}");
        tensor.init.as_mut().unwrap().owned = None;
        assert!(
            host_int_tensor(std::ptr::null(), std::ptr::null_mut(), &plan, &tensor, 0)
                .unwrap_err()
                .contains("payload owner")
        );
    }

    #[test]
    fn semantic_control_specialization_rejects_bad_metadata_before_reading_bytes() {
        let int64 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        let boolean = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
        // An unreadable non-null sentinel proves invalid metadata is checked
        // before any attempted payload access; it must never be dereferenced.
        let unreadable = std::ptr::dangling::<u8>().cast();
        for shape in [&[0][..], &[2][..], &[-1][..], &[1, 0][..]] {
            assert!(
                unsafe { checked_control_bytes::<8>(unreadable, shape, int64, int64, "trip") }
                    .is_err()
            );
        }
        assert!(
            unsafe { checked_control_bytes::<8>(unreadable, &[], boolean, int64, "trip") }.is_err()
        );
        assert!(
            unsafe { checked_control_bytes::<1>(unreadable, &[], int64, boolean, "condition") }
                .is_err()
        );
        assert!(
            unsafe { checked_control_bytes::<8>(std::ptr::null(), &[], int64, int64, "trip") }
                .is_err()
        );
        let mut initializer = input("trip", Src::Initializer);
        initializer.init = Some(crate::engine::InitData {
            data: unreadable,
            shape: vec![],
            dtype: int64,
            count: 0,
            owned: None,
        });
        assert!(host_scalar_i64(&initializer, std::ptr::null(), std::ptr::null_mut()).is_err());
        initializer.init.as_mut().unwrap().count = 2;
        assert!(host_scalar_i64(&initializer, std::ptr::null(), std::ptr::null_mut()).is_err());
    }

    #[test]
    fn semantic_control_specialization_preserves_unaligned_exact_i64_and_bool_bytes() {
        let int64 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        let boolean = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
        let mut storage = [0u8; 16];
        let offset = usize::from(storage.as_ptr().align_offset(std::mem::align_of::<i64>()) == 0);
        assert_ne!(
            (storage.as_ptr() as usize + offset) % std::mem::align_of::<i64>(),
            0
        );
        for value in [i64::MIN, -(1i64 << 53) - 1, 0, (1i64 << 53) + 1, i64::MAX] {
            storage[offset..offset + 8].copy_from_slice(&value.to_ne_bytes());
            for shape in [&[][..], &[1][..], &[1, 1][..]] {
                let bytes = unsafe {
                    checked_control_bytes(
                        storage.as_ptr().add(offset).cast(),
                        shape,
                        int64,
                        int64,
                        "trip",
                    )
                }
                .unwrap();
                assert_eq!(i64::from_ne_bytes(bytes), value);
            }
        }
        for value in [0u8, 1, 255] {
            let bytes = unsafe {
                checked_control_bytes::<1>(
                    (&value as *const u8).cast(),
                    &[],
                    boolean,
                    boolean,
                    "condition",
                )
            }
            .unwrap();
            assert_eq!(bytes[0] != 0, value != 0);
        }
    }

    fn input(name: &str, source: Src) -> TensorRef {
        TensorRef {
            name: name.to_string(),
            source,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        }
    }

    fn cumulative(op_type: &str, axis_source: Src, reason: &'static str) -> NodeDesc {
        let mut node = NodeDesc::new(
            op_type.to_string(),
            String::new(),
            14,
            CompileShapeSafety::ShapeKeyedOnly { reason },
        );
        node.inputs = vec![input("data", Src::CtxInput), input("axis", axis_source)];
        node
    }

    #[test]
    fn general_capture_allows_only_cache_free_standard_attention() {
        let mut node = NodeDesc::new(
            "Attention".to_string(),
            String::new(),
            23,
            CompileShapeSafety::Shapeless,
        );
        node.inputs = ["q", "k", "v", "mask"]
            .into_iter()
            .map(|name| input(name, Src::CtxInput))
            .collect();
        assert!(!is_general_compile_unsafe(&node));
        node.inputs.push(input("", Src::Absent));
        node.inputs.push(input("", Src::Absent));
        assert!(!is_general_compile_unsafe(&node));
        node.inputs[4] = input("past_key", Src::CtxInput);
        assert!(is_general_compile_unsafe(&node));
        node.inputs[4] = input("", Src::Absent);
        node.inputs[5] = input("past_value", Src::CtxInput);
        assert!(is_general_compile_unsafe(&node));
        node.inputs[5] = input("", Src::Absent);
        node.outputs = vec![
            OutRef {
                name: "output".to_string(),
                external: true,
                ctx_index: 0,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            },
            OutRef {
                name: "present_key".to_string(),
                external: true,
                ctx_index: 1,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            },
        ];
        assert!(is_general_compile_unsafe(&node));
        node.outputs.pop();
        assert!(!is_general_compile_unsafe(&node));
        node.op_type = "MultiHeadAttention".to_string();
        node.domain = "com.microsoft".to_string();
        assert!(is_general_compile_unsafe(&node));
        node.op_type = "Attention".to_string();
        node.domain.clear();
        node.compile_shape_safety = CompileShapeSafety::EagerOnly {
            reason: "composed attention form",
        };
        assert!(!compile_shape_mode_supported(&[node], false));
    }

    #[test]
    fn missing_output_shape_emitters_require_shape_specialized_compile() {
        for node in [
            NodeDesc::new(
                "CumSum".to_string(),
                String::new(),
                14,
                CompileShapeSafety::ShapeKeyedOnly {
                    reason: crate::registry::MLX_SCAN_SHAPE_REASON,
                },
            ),
            NodeDesc::new(
                "CumProd".to_string(),
                String::new(),
                26,
                CompileShapeSafety::ShapeKeyedOnly {
                    reason: crate::registry::MLX_SCAN_SHAPE_REASON,
                },
            ),
            NodeDesc::new(
                "Slice".to_string(),
                String::new(),
                14,
                CompileShapeSafety::ShapeKeyedOnly {
                    reason: crate::registry::MLX_SLICE_SHAPE_REASON,
                },
            ),
            NodeDesc::new(
                "LinearAttention".to_string(),
                "com.microsoft".to_string(),
                1,
                CompileShapeSafety::ShapeKeyedOnly {
                    reason: "emits MLX Slice, Pad, and Scan",
                },
            ),
            NodeDesc::new(
                "QMoE".to_string(),
                "com.microsoft".to_string(),
                1,
                CompileShapeSafety::ShapeKeyedOnly {
                    reason: crate::registry::MLX_SLICE_SHAPE_REASON,
                },
            ),
        ] {
            assert!(!node_compile_shape_safety(&node).allows_shapeless());
        }
        assert!(
            node_compile_shape_safety(&NodeDesc::new(
                "Add".to_string(),
                String::new(),
                14,
                CompileShapeSafety::Shapeless,
            ))
            .allows_shapeless()
        );
        assert!(compile_shape_mode_supported(
            &[NodeDesc::new(
                "CumSum".to_string(),
                String::new(),
                14,
                CompileShapeSafety::ShapeKeyedOnly {
                    reason: crate::registry::MLX_SCAN_SHAPE_REASON,
                },
            )],
            false
        ));
        assert!(!compile_shape_mode_supported(
            &[NodeDesc::new(
                "CumSum".to_string(),
                String::new(),
                14,
                CompileShapeSafety::ShapeKeyedOnly {
                    reason: crate::registry::MLX_SCAN_SHAPE_REASON,
                },
            )],
            true
        ));
        let eager_only_gqa = NodeDesc::new(
            "GroupQueryAttention".to_string(),
            "com.microsoft".to_string(),
            1,
            CompileShapeSafety::EagerOnly {
                reason: "attention-bias form",
            },
        );
        assert!(!compile_shape_mode_supported(
            std::slice::from_ref(&eager_only_gqa),
            false
        ));
        assert!(!compile_shape_mode_supported(&[eager_only_gqa], true));
    }

    #[test]
    fn constant_of_shape_guards_the_first_input() {
        let mut node = NodeDesc::new(
            "ConstantOfShape".to_string(),
            String::new(),
            23,
            CompileShapeSafety::ShapeKeyedOnly {
                reason: "runtime fill shape requires shape/value guards",
            },
        );
        let mut shape = input("shape", Src::CtxInput);
        shape.ctx_index = 3;
        node.inputs = vec![shape];
        assert!(reads_data_dependent_parameter(&node));
        assert!(!reads_unguarded_parameter(&node, true));
        assert_eq!(boundary_shape_inputs(std::slice::from_ref(&node)), vec![3]);
        assert!(!compile_shape_mode_supported(
            std::slice::from_ref(&node),
            true
        ));
        node.inputs[0].source = Src::Intermediate;
        assert!(reads_unguarded_parameter(&node, true));
        node.inputs[0].shape_const = true;
        assert!(!reads_unguarded_parameter(&node, true));
    }

    #[test]
    fn affine_grid_size_values_guard_general_capture_only() {
        let mut node = NodeDesc::new(
            "AffineGrid".to_string(),
            String::new(),
            20,
            CompileShapeSafety::ShapeKeyedOnly {
                reason: "host-generated homogeneous grid",
            },
        );
        let mut size = input("size", Src::CtxInput);
        size.ctx_index = 1;
        node.inputs = vec![input("theta", Src::CtxInput), size];
        assert!(reads_data_dependent_parameter(&node));
        assert!(!reads_unguarded_parameter(&node, true));
        assert_eq!(boundary_shape_inputs(std::slice::from_ref(&node)), vec![1]);
        assert!(!compile_shape_mode_supported(
            std::slice::from_ref(&node),
            true
        ));
        node.inputs[1].source = Src::Intermediate;
        assert!(reads_unguarded_parameter(&node, true));
        assert!(boundary_shape_inputs(std::slice::from_ref(&node)).is_empty());
        node.inputs[1].shape_const = true;
        assert!(!reads_data_dependent_parameter(&node));
        node.inputs[1].shape_const = false;
        node.inputs[1].source = Src::Initializer;
        assert!(!reads_data_dependent_parameter(&node));
    }

    #[test]
    fn max_unpool_host_reads_require_constant_indices_and_output_shape() {
        let mut node = NodeDesc::new(
            "MaxUnpool".to_string(),
            String::new(),
            22,
            CompileShapeSafety::ShapeKeyedOnly {
                reason: "host-validated indices and output shape",
            },
        );
        node.inputs = vec![
            input("x", Src::CtxInput),
            input("indices", Src::Initializer),
            input("shape", Src::Initializer),
        ];
        assert!(!reads_unguarded_parameter(&node, true));
        for index in [1, 2] {
            for source in [Src::CtxInput, Src::Intermediate] {
                node.inputs[index].source = source;
                assert!(reads_unguarded_parameter(&node, true));
                assert!(reads_data_dependent_parameter(&node));
            }

            node.inputs[index].source = Src::Initializer;
        }
    }

    #[test]
    fn col2im_host_geometry_requires_constant_controls() {
        let mut node = NodeDesc::new(
            "Col2Im".to_string(),
            String::new(),
            18,
            CompileShapeSafety::ShapeKeyedOnly {
                reason: "host-read image and block shapes",
            },
        );
        node.inputs = vec![
            input("x", Src::CtxInput),
            input("image", Src::Initializer),
            input("block", Src::Initializer),
        ];
        assert!(!reads_unguarded_parameter(&node, true));
        for index in [1, 2] {
            for source in [Src::CtxInput, Src::Intermediate] {
                node.inputs[index].source = source;
                assert!(reads_unguarded_parameter(&node, true));
                assert!(reads_data_dependent_parameter(&node));
            }
            node.inputs[index].source = Src::Initializer;
        }
    }

    #[test]
    fn tensor_scatter_never_captures_live_write_indices() {
        let mut node = NodeDesc::new(
            "TensorScatter".to_string(),
            String::new(),
            24,
            CompileShapeSafety::ShapeKeyedOnly {
                reason: crate::registry::MLX_SLICE_SHAPE_REASON,
            },
        );
        node.inputs = vec![
            input("past", Src::CtxInput),
            input("update", Src::CtxInput),
            input("indices", Src::Initializer),
        ];
        assert!(!reads_data_dependent_parameter(&node));
        for source in [Src::CtxInput, Src::Intermediate] {
            node.inputs[2].source = source;
            assert!(reads_data_dependent_parameter(&node));
            assert!(reads_unguarded_parameter(&node, true));
            assert!(boundary_shape_inputs(std::slice::from_ref(&node)).is_empty());
            assert!(!general_enabled(false, std::slice::from_ref(&node)));
        }
        node.inputs[2].source = Src::Absent;
        assert!(!reads_data_dependent_parameter(&node));
    }

    #[test]
    fn reduction_axes_are_guarded_for_all_compile_routes() {
        for op in [
            "ReduceSum",
            "ReduceMean",
            "ReduceMax",
            "ReduceMin",
            "ReduceProd",
            "ReduceSumSquare",
            "ReduceL1",
            "ReduceL2",
            "ReduceLogSum",
            "ReduceLogSumExp",
        ] {
            for source in [Src::CtxInput, Src::Intermediate] {
                let mut node = cumulative(op, source, "runtime reduction axes");
                assert!(reads_data_dependent_parameter(&node));
                assert!(reads_unguarded_parameter(&node, true));
                assert!(!compile_shape_mode_supported(
                    std::slice::from_ref(&node),
                    true
                ));
                assert!(compile_shape_mode_supported(
                    std::slice::from_ref(&node),
                    false
                ));
                if source == Src::Intermediate {
                    node.inputs[1].shape_const = true;
                    assert!(!reads_unguarded_parameter(&node, true));
                }
            }
            let node = cumulative(op, Src::Initializer, "runtime reduction axes");
            assert!(!reads_data_dependent_parameter(&node));
        }
    }

    #[test]
    fn signal_parameters_require_value_keys_or_eager_execution() {
        for (op, parameters) in [
            ("DFT", vec![1, 2]),
            ("STFT", vec![1, 3]),
            ("HannWindow", vec![0]),
            ("HammingWindow", vec![0]),
            ("BlackmanWindow", vec![0]),
        ] {
            let mut node = NodeDesc::new(
                op.to_string(),
                String::new(),
                20,
                CompileShapeSafety::ShapeKeyedOnly {
                    reason: "host-read signal controls",
                },
            );
            node.inputs = (0..4)
                .map(|i| {
                    let mut r = input(&format!("input{i}"), Src::CtxInput);
                    r.ctx_index = i;
                    r
                })
                .collect();
            assert!(reads_data_dependent_parameter(&node));
            assert!(!reads_unguarded_parameter(&node, true));
            assert_eq!(
                boundary_shape_inputs(std::slice::from_ref(&node)),
                parameters
            );
            for &i in &parameters {
                node.inputs[i].source = Src::Intermediate;
            }
            assert!(reads_unguarded_parameter(&node, true));
            for &i in &parameters {
                node.inputs[i].source = Src::Initializer;
            }
            assert!(!reads_data_dependent_parameter(&node));
        }
        let mut mel = NodeDesc::new(
            "MelWeightMatrix".to_string(),
            String::new(),
            17,
            CompileShapeSafety::ShapeKeyedOnly {
                reason: "host-computed weights",
            },
        );
        mel.inputs = (0..5)
            .map(|i| input(&format!("input{i}"), Src::CtxInput))
            .collect();
        assert!(reads_unguarded_parameter(&mel, true));
        assert!(boundary_shape_inputs(&[mel]).is_empty());
    }

    #[test]
    fn runtime_cumsum_axis_is_not_a_shape_key() {
        assert!(
            reads_data_dependent_parameter(&cumulative(
                "CumSum",
                Src::CtxInput,
                crate::registry::MLX_SCAN_SHAPE_REASON,
            )),
            "a runtime axis value must not be baked into a shape-keyed closure"
        );
        assert!(
            !reads_data_dependent_parameter(&cumulative(
                "CumSum",
                Src::Initializer,
                crate::registry::MLX_SCAN_SHAPE_REASON,
            )),
            "an initializer axis is compile-time data"
        );
    }

    #[test]
    fn runtime_cumprod_axis_is_not_a_shape_key() {
        assert!(
            reads_data_dependent_parameter(&cumulative(
                "CumProd",
                Src::CtxInput,
                crate::registry::MLX_SCAN_SHAPE_REASON,
            )),
            "a runtime axis value must not be baked into a shape-keyed closure"
        );
        assert!(
            !reads_data_dependent_parameter(&cumulative(
                "CumProd",
                Src::Initializer,
                crate::registry::MLX_SCAN_SHAPE_REASON,
            )),
            "an initializer axis is compile-time data"
        );
    }

    #[test]
    fn direct_runtime_shape_parameter_is_value_guarded() {
        let mut reshape = NodeDesc::new(
            "Reshape".to_string(),
            String::new(),
            14,
            CompileShapeSafety::Shapeless,
        );
        reshape.inputs = vec![input("data", Src::CtxInput), input("shape", Src::CtxInput)];
        assert!(reads_data_dependent_parameter(&reshape));
        assert!(!reads_unguarded_parameter(&reshape, true));
        assert_eq!(
            boundary_shape_inputs(std::slice::from_ref(&reshape)),
            vec![0]
        );

        reshape.inputs[1].source = Src::Intermediate;
        assert!(reads_data_dependent_parameter(&reshape));
        reshape.inputs[1].shape_const = true;
        assert!(
            !reads_data_dependent_parameter(&reshape),
            "Shape/Size-derived parameters change with the shape-keyed cache key"
        );
    }

    #[test]
    fn specialized_routes_do_not_exempt_general_route_boundary_guards() {
        for op in [
            "Reshape",
            "Expand",
            "Slice",
            "TopK",
            "Split",
            "Pad",
            "Squeeze",
            "Unsqueeze",
        ] {
            let mut parameterized = NodeDesc::new(
                op.to_string(),
                String::new(),
                14,
                CompileShapeSafety::Shapeless,
            );
            parameterized.inputs = vec![
                input("data", Src::CtxInput),
                input("parameter", Src::CtxInput),
                input("end", Src::CtxInput),
            ];
            assert!(reads_data_dependent_parameter(&parameterized));
            assert!(!reads_unguarded_parameter(&parameterized, true));
            assert!(!decode_enabled(false, std::slice::from_ref(&parameterized)));
            let gqa = NodeDesc::new(
                "GroupQueryAttention".to_string(),
                "com.microsoft".to_string(),
                1,
                CompileShapeSafety::Shapeless,
            );
            assert!(!prefill_enabled(false, &[gqa, parameterized]));
        }
    }

    #[test]
    fn recurrent_lengths_require_value_guards_for_validation() {
        for op in ["RNN", "GRU", "LSTM"] {
            let mut node = NodeDesc::new(
                op.to_string(),
                String::new(),
                22,
                CompileShapeSafety::ShapeKeyedOnly {
                    reason: crate::registry::MLX_SLICE_SHAPE_REASON,
                },
            );
            node.inputs = vec![crate::engine::TensorRef::absent(); 5];
            node.inputs[4] = input("lengths", Src::CtxInput);
            node.inputs[4].ctx_index = 4;
            assert!(reads_data_dependent_parameter(&node));
            assert!(!reads_unguarded_parameter(&node, true));
            assert_eq!(boundary_shape_inputs(std::slice::from_ref(&node)), vec![4]);
            node.inputs[4].source = Src::Intermediate;
            assert!(reads_unguarded_parameter(&node, true));
            node.inputs[4].shape_const = true;
            assert!(!reads_unguarded_parameter(&node, true));
        }
    }
}
