//! Engine core: the plan description (`NodeDesc`/`TensorRef`/`OutRef`) and the `TranslationContext`
//! a handler uses to Resolve inputs, Bind outputs, and emit MLX ops. It supports eager translation,
//! compiled decode/prefill/general closures, and recursively inlined control-flow subgraphs.

use std::collections::{HashMap, HashSet};
use std::os::raw::c_void;

use crate::mlx::{self, Array, VectorArray};
use crate::sys::mlx as mlxsys;
use crate::sys::ort;

fn parse_stream_qmoe_every(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.parse::<usize>().ok()).unwrap_or(20)
}

/// Returns the number of `QMoE` nodes between mid-partition asynchronous MLX flushes during
/// full-partition eager execution (`0` disables streaming). Defaults to `20`, keeping peak memory
/// bounded on large unsplit `QMoE` clusters without introducing ORT host synchronization barriers
/// between layer partitions. Read per session/plan rather than cached globally so environment
/// changes before later sessions are honored.
pub(crate) fn stream_qmoe_every() -> usize {
    parse_stream_qmoe_every(
        std::env::var("ONNXRUNTIME_EP_MLX_STREAM_QMOE_EVERY")
            .ok()
            .as_deref(),
    )
}

/// Returns true iff `node` is a `QMoE`-family operator whose outputs can serve as a
/// mid-partition asynchronous streaming flush boundary.
pub(crate) fn is_qmoe_streaming_node(node: &NodeDesc) -> bool {
    matches!(
        node.op_type.as_str(),
        "QMoE" | "Qwen4MoeBlock" | "Qwen4MoeBlockAndNorm"
    )
}

/// Returns true iff an unfused capability cluster is guaranteed to emit at least one
/// mid-partition `QMoE` flush even after plan-time fusions (such as `qwen4_fusion`) collapse
/// non-`QMoE` nodes.
///
/// Plan-time fusions preserve the count of `QMoE`-family nodes 1-to-1 (`QMoE` ->
/// `Qwen4MoeBlock` / `Qwen4MoeBlockAndNorm`), while arbitrary non-`QMoE` prologue/tail nodes
/// can collapse below the 128-node / 32-tail heuristic. Requiring strictly more than
/// `stream_every` `QMoE` nodes makes capability-time layer-partition deferral 100% consistent
/// with post-fusion runtime streaming.
pub(crate) fn unfused_cluster_will_stream_qmoe<T>(
    nodes: &[T],
    stream_every: usize,
    is_qmoe: impl Fn(&T) -> bool,
) -> bool {
    if stream_every == 0 {
        return false;
    }
    let mut seen = 0usize;
    for node in nodes {
        if is_qmoe(node) {
            seen += 1;
            if seen > stream_every {
                return true;
            }
        }
    }
    false
}

/// Returns true iff a post-fusion node list will emit at least one mid-partition `QMoE`
/// asynchronous flush (`stream_every > 0`, and either strictly more than `stream_every`
/// `QMoE`-family nodes exist, or the partition has at least 128 nodes and the `stream_every`-th
/// `QMoE` leaves more than 32 trailing nodes).
pub(crate) fn nodes_will_stream_qmoe<T>(
    nodes: &[T],
    stream_every: usize,
    is_qmoe: impl Fn(&T) -> bool,
) -> bool {
    if stream_every == 0 {
        return false;
    }
    let mut seen = 0usize;
    let mut flush_tail_ok = false;
    for (idx, node) in nodes.iter().enumerate() {
        if is_qmoe(node) {
            seen += 1;
            if seen == stream_every {
                flush_tail_ok = nodes.len() >= 128 && idx + 32 < nodes.len();
                if flush_tail_ok {
                    return true;
                }
            } else if seen > stream_every {
                return true;
            }
        }
    }
    flush_tail_ok
}

/// Where a node input resolves from (mirrors the C++ `Src`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Src {
    CtxInput,
    Initializer,
    Intermediate,
    Absent,
}

struct InputWriteback {
    destination: *mut c_void,
    array: mlxsys::mlx_array,
    copies: Vec<(std::ops::Range<usize>, usize)>,
}

/// A constant initializer payload surfaced at compile time (session-owned storage). For a
/// control-flow BODY initializer the bytes are COPIED into `owned` (the subgraph handle is released
/// after the compile-time walk), and `data` points into that owned buffer; for an ordinary
/// compile-time sidecar `owned` may be `None` and `data` borrowed from ORT.
/// Plans retain an owned payload, or metadata-only null data for a real runtime
/// context initializer; no Compile-time borrowed address survives in a plan.
/// String metadata has no raw payload; array resolution must not interpret it as numeric bytes.
#[derive(Clone)]
pub struct InitData {
    pub data: *const c_void,
    pub shape: Vec<i64>,
    pub dtype: ort::ONNXTensorElementDataType,
    /// ORT-reported element count, used to bound typed initializer reads safely.
    pub count: usize,
    /// Owned heap copy or read-only file window, keeping `data` valid.
    #[allow(dead_code)]
    // RAII: backs the `data` pointer above; must outlive it even if not read.
    pub owned: Option<std::sync::Arc<crate::host_bytes::HostBytes>>,
}

pub(crate) fn packed4_signed(dtype: ort::ONNXTensorElementDataType) -> Option<bool> {
    match dtype {
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4 => Some(true),
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4 => Some(false),
        _ => None,
    }
}

/// Packed storage is never an ordinary MLX tensor of the logical ONNX shape.
pub(crate) struct Packed4 {
    pub data: mlxsys::mlx_array,
    pub shape: Vec<i32>,
    pub signed: bool,
}

/// A single node input reference.
#[derive(Clone)]
pub struct TensorRef {
    pub name: String,
    pub source: Src,
    pub ctx_index: usize,
    /// True when a CtxInput is a hoisted constant initializer (wrapped/cached once).
    pub constant: bool,
    /// True when this tensor's VALUE derives purely from input SHAPES + constants (a `Shape`/`Size`
    /// output, or a deterministic chain over such) — independent of runtime DATA. Such a value is a
    /// genuine constant inside a shape-keyed `mlx_compile` trace (no tracer dependency), so it can be
    /// eval'd mid-trace to feed a static reshape/expand/slice/range target.
    pub shape_const: bool,
    pub init: Option<InitData>,
}

/// A fact is valid only while this Plan retains its immutable bindings. Owned
/// nodes (including fused descriptors) keep their Arc payload alive until the
/// Plan and its memo are dropped; this key never dereferences an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BinaryScaleBindingKey {
    Context(usize),
    Owned {
        owner: usize,
        data: usize,
        dtype: ort::ONNXTensorElementDataType,
        count: usize,
    },
}

impl TensorRef {
    /// Immutable value semantics, distinct from physical initializer ownership.
    pub(crate) fn is_constant_initializer(&self) -> bool {
        self.source == Src::Initializer || (self.source == Src::CtxInput && self.constant)
    }

    pub(crate) fn binary_scale_binding_key(&self) -> Option<BinaryScaleBindingKey> {
        match self.source {
            Src::CtxInput if self.constant => Some(BinaryScaleBindingKey::Context(self.ctx_index)),
            Src::Initializer => {
                let init = self.init.as_ref()?;
                let owned = init.owned.as_ref()?;
                Some(BinaryScaleBindingKey::Owned {
                    owner: std::sync::Arc::as_ptr(owned) as usize,
                    data: init.data as usize,
                    dtype: init.dtype,
                    count: init.count,
                })
            }
            _ => None,
        }
    }

    pub(crate) fn cache_key(&self) -> String {
        if self.source == Src::Initializer
            && let Some(init) = &self.init
            && init.owned.is_some()
        {
            format!("{}\0{:p}", self.name, init.data)
        } else {
            self.name.clone()
        }
    }

    pub fn absent() -> Self {
        TensorRef {
            name: String::new(),
            source: Src::Absent,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        }
    }
}

/// Metadata can originate from the ONNX boundary or an existing MLX array.
/// Keep that representation explicit instead of guessing an inverse dtype map.
pub(crate) enum TensorDtype {
    Onnx(ort::ONNXTensorElementDataType),
    Mlx(mlxsys::mlx_dtype),
}
impl TensorDtype {
    pub(crate) fn matches_onnx(&self, expected: ort::ONNXTensorElementDataType) -> bool {
        match self {
            Self::Onnx(actual) => *actual == expected,
            Self::Mlx(actual) => {
                crate::registry::is_movable(expected) && *actual == mlx_dtype_from_onnx(expected)
            }
        }
    }
}

/// A single node output reference.
#[derive(Clone)]
pub struct OutRef {
    pub name: String,
    /// A subgraph boundary output routed to `KernelContext_GetOutput(ctx_index)`.
    pub external: bool,
    pub ctx_index: usize,
    pub otype: ort::ONNXTensorElementDataType,
}

/// A partial copy-out descriptor for a shared-buffer KV `present` output. In shared-buffer mode
/// `present` is bound to the SAME ORT buffer as `past`, so the rows outside `[offset, offset+count)`
/// on `axis` are already correct (they are last step's `past`); only the `count` newly written rows
/// need to be copied back. This turns the per-token copy-out from O(capacity) into O(new-tokens).
///
/// `alias_ptr` is the ORT `past` input buffer address this `present` is expected to alias. The
/// partial write is applied ONLY when the actual `present` output buffer equals `alias_ptr` — i.e.
/// the runtime really bound `present` onto `past` (share-buffer IoBinding). When they differ (e.g.
/// the op-test harness, or any non-aliasing runtime) the full copy is used, so correctness never
/// depends on an assumption about ORT's binding.
#[derive(Clone, Copy)]
pub struct DeltaWrite {
    pub axis: usize,
    pub offset: i64,
    pub count: i64,
    pub alias_ptr: usize,
    /// ORT output length along `axis` when the MLX result holds only the trailing rows of a
    /// fixed-capacity cache prefix — the whole valid prefix or just the `count` new rows (0 = the
    /// MLX result's own length). Other rows come from `alias_ptr`.
    pub full_len: i64,
}

/// A TENSOR-valued attribute payload (Constant `value`, ConstantOfShape `value`) surfaced at compile
/// time. Raw host bytes are copied into `data` (owned, kept alive for the plan's lifetime) so the
/// handler can materialize an MLX array from it. Mirrors the C++ `CopyScalarAttrs` TENSOR path.
#[derive(Clone)]
#[allow(dead_code)] // Populated for TENSOR-valued attributes; consumed by upcoming handler waves.
pub struct ConstTensor {
    pub data: Vec<u8>,
    pub shape: Vec<i64>,
    pub dtype: ort::ONNXTensorElementDataType,
    pub count: usize,
}

impl ConstTensor {
    /// Raw bytes of a single-element tensor, for one-element attributes such as
    /// `ConstantOfShape`'s `value`. Returns `None` unless the tensor holds exactly one element.
    pub fn single_element_bytes(&self) -> Option<&[u8]> {
        if self.count != 1 || self.data.is_empty() {
            return None;
        }
        Some(self.data.as_slice())
    }
}

/// A control-flow node's body subgraph (If then/else branch, Scan/Loop body), captured recursively so
/// the translator can realize the control flow by translating the body inline. `input_names` /
/// `output_names` are the body graph's FORMAL inputs/outputs (positional). `nodes` are the body's
/// nodes in topological order, whose input TensorRefs already resolve against the body scope with a
/// fall-through to the enclosing scope (implicit inputs). Faithful port of the C++ `SubgraphDesc`.
#[derive(Clone)]
pub struct SubgraphDesc {
    /// Local declarations, including unused/direct-return initializers. These
    /// shadow enclosing names independently of which node operands mention them.
    pub local_initializer_names: Vec<String>,
    pub attr_name: String,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    pub nodes: Vec<NodeDesc>,
}

/// One ONNX node with just the metadata the MLX translator needs.
#[derive(Clone)]
pub struct NodeDesc {
    pub node_id: usize,
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub since_version: i32,
    pub compile_shape_safety: crate::registry::CompileShapeSafety,
    pub ints: HashMap<String, i64>,
    pub floats: HashMap<String, f32>,
    pub int_arrays: HashMap<String, Vec<i64>>,
    pub float_arrays: HashMap<String, Vec<f32>>,
    pub strings: HashMap<String, String>,
    pub string_arrays: HashMap<String, Vec<String>>,
    /// TENSOR-valued attributes (Constant/ConstantOfShape `value`), keyed by attribute name.
    #[allow(dead_code)] // Consumed by upcoming Constant/ConstantOfShape handler waves.
    pub tensors: HashMap<String, ConstTensor>,
    pub inputs: Vec<TensorRef>,
    pub outputs: Vec<OutRef>,
    /// Body subgraphs for a control-flow node (If/Scan/Loop). Empty for every ordinary op.
    pub subgraphs: Vec<SubgraphDesc>,
    /// Recognized DQ operands for a private quantized kernel, never a public ONNX op.
    pub(crate) qdq: Option<Box<crate::ops::qdq::QuantizedMatMul>>,
    pub(crate) lut4: Option<Box<crate::ops::lut4::LookupMatMul>>,
    pub(crate) packed_weight: Option<Box<crate::ops::packed::FusedWeight>>,
    /// Static output column width for `GatedDeltaNet` output 2 (`[B, cols]`), if known.
    pub gdn_updates_cols: Option<i64>,
}

impl NodeDesc {
    /// Values actually consumed at runtime, including private fusion metadata.
    /// Certified grouped packed kernels cannot fall back to decoded weights.
    /// Other products retain ordinary inputs because their dense fallback is legal.
    pub(crate) fn visit_runtime_dependencies<'a>(&'a self, visit: &mut dyn FnMut(&'a TensorRef)) {
        for (index, input) in self.inputs.iter().enumerate() {
            if self.packed_weight.is_some() && self.op_type == "GroupedMatMul" && index == 1 {
                continue;
            }
            if input.source != Src::Absent {
                visit(input);
            }
        }
        if let Some(pattern) = &self.packed_weight {
            pattern.visit_dependencies(visit);
        }
        if let Some(pattern) = &self.qdq {
            pattern.visit_dependencies(visit);
        }
        if let Some(pattern) = &self.lut4 {
            pattern.visit_dependencies(visit);
        }
    }

    /// The mutable counterpart is used only while constructing an independent
    /// capture template: every external physical ref is parameterized together.
    pub(crate) fn visit_runtime_dependencies_mut(&mut self, visit: &mut dyn FnMut(&mut TensorRef)) {
        let strict_packed = self.packed_weight.is_some() && self.op_type == "GroupedMatMul";
        for (index, input) in self.inputs.iter_mut().enumerate() {
            if strict_packed && index == 1 {
                continue;
            }
            if input.source != Src::Absent {
                visit(input);
            }
        }
        if let Some(pattern) = &mut self.packed_weight {
            pattern.visit_dependencies_mut(visit);
        }
        if let Some(pattern) = &mut self.qdq {
            pattern.visit_dependencies_mut(visit);
        }
        if let Some(pattern) = &mut self.lut4 {
            pattern.visit_dependencies_mut(visit);
        }
    }

    pub fn new(
        op_type: String,
        domain: String,
        since_version: i32,
        compile_shape_safety: crate::registry::CompileShapeSafety,
    ) -> Self {
        NodeDesc {
            node_id: 0,
            name: String::new(),
            op_type,
            domain,
            since_version,
            compile_shape_safety,
            ints: HashMap::new(),
            floats: HashMap::new(),
            int_arrays: HashMap::new(),
            float_arrays: HashMap::new(),
            strings: HashMap::new(),
            string_arrays: HashMap::new(),
            tensors: HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            subgraphs: Vec::new(),
            qdq: None,
            lut4: None,
            packed_weight: None,
            gdn_updates_cols: None,
        }
    }
}

/// A per-token dynamic subgraph input (non-constant `CtxInput`) fed as a compiled-closure argument.
#[derive(Clone)]
pub struct DynInput {
    pub name: String,
    pub ctx_index: usize,
}

/// A distinct RoPE cos/sin cache whose per-step row is pre-sliced OUTSIDE the compiled graph and fed
/// as a synthetic closure input (so the compiled graph never slices a cache at a runtime position —
/// which shapeless `mlx_compile` cannot shape-infer). `key` is the placeholder env key.
#[derive(Clone)]
pub struct SynthRope {
    pub key: String,
    pub cache_name: String,
}

/// Placeholder env key for the pre-sliced cos/sin row of the cache named `cache_name`.
pub fn rope_row_key(cache_name: &str) -> String {
    format!("__rope_row__{cache_name}")
}

/// Placeholder env key for the shared-buffer `valid_past` scalar. In the compiled shared-buffer
/// contract the number of valid past keys (`total_sequence_length - S`) is DATA that advances every
/// step, so it is fed as a live `[1]` int32 closure input (appended after the synth RoPE rows)
/// instead of being resolved from the in-graph `total_sequence_length` — which shapeless compile
/// would freeze at trace time. The GQA op reads it to drive the in-place write offset + causal mask.
pub const GQA_VALID_PAST_KEY: &str = "__gqa_valid_past";

/// Opaque payload handed to the `mlx_closure` trace thunk. Holds the raw pointers the thunk needs to
/// (re)build a `TranslationContext` over the plan for the ONE-TIME shapeless trace: the plan itself
/// (nodes + constant cache), the live ORT api/kernel-context (for constant host reads during the
/// trace), and the mlx stream. `kctx` is refreshed before every apply (only read during the trace).
///
/// It lives in a stable `Box` on the plan (`CompiledSubgraph::payload`) so its address — captured by
/// the base closure at build time — stays valid for the plan's lifetime.
pub struct TracePayload {
    pub resources: *const crate::resources::OperationResources,
    pub plan: *mut Plan,
    pub ort_api: *const ort::OrtApi,
    pub kctx: *mut ort::OrtKernelContext,
    pub stream: mlxsys::mlx_stream,
    /// Session-scoped shadow pipeline borrowed for the duration of one `Compute` callback.
    pub shadow: *const crate::shadow::ShadowPipeline,
    /// Which `CompiledSubgraph` slot on the plan this closure is tracing (so the unified core writes
    /// its discovered schema / transient handles back to the right slot).
    pub slot: Slot,
}

/// Selects one of the plan's `CompiledSubgraph` slots. Each slot carries a distinct [`CompiledConfig`]
/// and its own compiled closure + schema, but shares the ONE core in [`crate::compiled`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Slot {
    /// Decode (`plan.compiled`): shapeless, all decode features.
    Decode,
    /// Prefill (`plan.prefill`): shape-keyed, all decode features (Phase 2).
    Prefill,
    /// General static-shape subgraph (`plan.general`): shape-keyed, no attention.
    General,
}

impl Slot {
    #[inline]
    pub fn get(self, plan: &Plan) -> &CompiledSubgraph {
        match self {
            Slot::Decode => &plan.compiled,
            Slot::Prefill => &plan.prefill,
            Slot::General => &plan.general,
        }
    }
    #[inline]
    pub fn get_mut(self, plan: &mut Plan) -> &mut CompiledSubgraph {
        match self {
            Slot::Decode => &mut plan.compiled,
            Slot::Prefill => &mut plan.prefill,
            Slot::General => &mut plan.general,
        }
    }
}

/// How `mlx_compile` keys the fused closure — the single knob that used to distinguish the two
/// historical fast-path modules.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ShapeMode {
    /// Compile SHAPELESS: a growing/changing input shape never retraces (decode's growing KV length,
    /// which would otherwise recompile every token). One closure serves every step.
    Shapeless,
    /// Compile SHAPE-KEYED: `mlx_compile` keys on the input shapes/dtypes and transparently retraces
    /// (re-invokes the thunk) when they change, so a different shape recompiles rather than
    /// miscomputes (general static-shape subgraphs; prefill's varying query length).
    ShapeKeyed,
}

/// Static configuration selecting how a [`CompiledSubgraph`] traces, compiles, and applies. The two
/// historical fast paths — and the new prefill path — are now expressed as configurations of this
/// ONE core (the point of the unification: one place to trace → compile → cache → apply, with the
/// decode specialisations as composable opt-in features rather than a separate module):
///   * decode  = `{ Shapeless,  kv_alias, rope_as_data, delta_copyout }`
///   * general = `{ ShapeKeyed, contiguous_outputs }`
///   * prefill = `{ ShapeKeyed, kv_alias, rope_as_data, delta_copyout }` (Phase 2)
#[derive(Clone, Copy)]
pub struct CompiledConfig {
    /// Shapeless vs shape-keyed `mlx_compile` (see [`ShapeMode`]).
    pub shape_mode: ShapeMode,
    /// Support a fixed-capacity SHARED KV buffer (`present` aliased onto `past` at a runtime-owned max
    /// length): GQA writes the new K/V in place at a data-driven valid-past offset and masks the
    /// buffer tail, instead of the growing past/present concat. Detected per session at build time.
    pub kv_alias: bool,
    /// Feed the RoPE cos/sin rows (pre-sliced OUTSIDE the graph) and the `valid_past` offset as DATA
    /// closure inputs, and trace RoPE in its slice-free `[hd,hd]` matmul form (`rope_dynamic`), so the
    /// per-step position never bakes into the graph. Requires the decoder GQA shape (RoPE == head_dim).
    pub rope_as_data: bool,
    /// Copy back only the `S` new KV rows of a shared-buffer `present` (O(new-tokens) delta copy-out)
    /// rather than the whole `[B,kv,cap,hd]` buffer.
    pub delta_copyout: bool,
    /// Materialise each boundary output to row-major contiguous in the trace (so a general
    /// static-shape copy-out is a straight typed memcpy). The RoPE/KV paths leave it unset (they mirror
    /// the decode trace exactly).
    pub contiguous_outputs: bool,
}

impl CompiledConfig {
    /// Decode: shapeless (growing KV never retraces) with all decode specialisations on.
    pub const fn decode() -> Self {
        CompiledConfig {
            shape_mode: ShapeMode::Shapeless,
            kv_alias: true,
            rope_as_data: true,
            delta_copyout: true,
            contiguous_outputs: false,
        }
    }
    /// General static-shape subgraph: shape-keyed, no attention/KV specialisation, contiguous outputs.
    pub const fn general() -> Self {
        CompiledConfig {
            shape_mode: ShapeMode::ShapeKeyed,
            kv_alias: false,
            rope_as_data: false,
            delta_copyout: false,
            contiguous_outputs: true,
        }
    }
    /// Prefill (Phase 2): the SAME decoder subgraph as decode with EVERY decode specialisation
    /// (`kv_alias` / `rope_as_data` / `delta_copyout`), but a variable query length S>1. The causal
    /// mask's query-position `arange(0, S)` extent and the KV write width are read as Rust ints during
    /// the trace, so `S` bakes into the graph as a constant — a single shapeless closure traced at one
    /// S would miscompute at another. Shape-keyed compilation retraces per distinct S (re-baking it
    /// correctly) while replaying the fused closure for repeated prompt lengths.
    pub const fn prefill() -> Self {
        CompiledConfig {
            shape_mode: ShapeMode::ShapeKeyed,
            kv_alias: true,
            rope_as_data: true,
            delta_copyout: true,
            contiguous_outputs: false,
        }
    }
}

/// Kind of SSM output eligible for direct GPU writeback into an ORT output tensor.
#[derive(Clone, Copy)]
pub enum DirectOutputKind {
    /// `GatedDeltaNet` output 1 (`present_recurrent`, FP32 `[B, H, V, K]`).
    GdnState,
    /// `GatedDeltaNet` output 2 (`recurrent_capsule`, FP32 `[B, cols]`).
    GdnUpdates { cols: i64 },
    /// `VarlenCausalConvWithState` output 1 (`present_conv`, FP16 `[B, C, L]`).
    ConvState,
    /// `VarlenCausalConvWithState` output 2 (`conv_value`, FP16 `[B, cap, C]`).
    ConvUpdates { cap: i32 },
}

/// Metadata for a packed SSM output eligible for direct GPU writeback
/// into the ORT output tensor (eliminating the host copy-out round-trip).
#[derive(Clone)]
pub struct DirectGdnOutput {
    /// Synthetic `TranslationContext::env` key seeding the wrapped output destination buffer.
    pub key: String,
    /// Output shape/dtype rule and decode-width eligibility.
    pub kind: DirectOutputKind,
    /// ORT ctx input index of the corresponding past state input (`past_recurrent` or `past_conv`).
    pub state_ctx_index: usize,
    /// Optional ORT ctx input index of `cu_seqlens` (cumulative sequence lengths `[B+1] int32`).
    pub offsets_ctx_index: Option<usize>,
    /// External boundary output descriptor for the direct-written output.
    pub output: OutRef,
}

/// Synthetic `TranslationContext::env` key for a direct-write `GatedDeltaNet` state destination.
pub(crate) fn direct_gdn_dst_key(output_name: &str) -> String {
    format!("__mlx_direct_gdn_dst_{output_name}")
}

/// Unified compiled fast-path state: ONE parameterised core (`config`) plus the trace/compile/cache
/// machinery that every mode shares. What used to be the decode-only `CompiledDecode` and the
/// static-shape `GeneralCompiled` structs are now just two [`CompiledConfig`]s of this type (plus the
/// Phase 2 prefill config). The RoPE/KV fields below are only populated when the matching feature
/// flag is set; they stay empty/default for a plain general subgraph. Any doubt at build or apply
/// time flips `valid` off and the caller falls back to the always-correct eager translator.
pub struct CompiledSubgraph {
    /// Static mode + opt-in features (see [`CompiledConfig`]).
    pub config: CompiledConfig,
    /// Kill-switch off and no route-specific compile barrier.
    pub enabled: bool,
    /// Have we tried to build the compiled closure yet? (one-shot; failure => eager forever).
    pub attempted: bool,
    /// Is `closure` usable?
    pub valid: bool,
    /// True if any traced specialization of this closure emitted the fast Metal TopK kernel.
    pub used_fast_topk: bool,
    /// Host decisions baked into the current general trace: control flow and boundary shape values.
    /// MLX's native shape-keyed cache does not observe changes to their data.
    pub host_specialization_key: Option<String>,
    /// Whether this general plan contains static control flow and therefore needs a host-decision
    /// specialization key. False for ordinary graphs, avoiding a full node walk on every call.
    pub control_flow_specialization_enabled: bool,
    /// Boundary parameters read by Reshape/Expand/Slice, checked on EVERY general apply.
    pub boundary_shape_inputs: Vec<usize>,
    /// Stable synthetic shape token per host-value specialization. The token is appended as an
    /// unused closure input so MLX's native shape-keyed cache retains every visited branch/trip
    /// combination and can replay it when execution returns to that decision.
    pub host_specializations: HashMap<String, i32>,
    /// The compiled closure.
    pub closure: Option<crate::mlx::Closure>,
    /// Ordered, de-duplicated dynamic ctx inputs = closure inputs `[0..n)`.
    pub dyn_inputs: Vec<DynInput>,
    /// Direct-write `GatedDeltaNet` recurrent state outputs appended after `dyn_inputs` on
    /// `Slot::General` closures.
    pub direct_gdn_outputs: Vec<DirectGdnOutput>,
    /// External boundary outputs, in closure append order.
    pub ext_outputs: Vec<OutRef>,
    /// Extra partial outputs checked for workspace size before compiled evaluation.
    pub workspace_guards: usize,
    /// Stable payload for the trace thunk (self-referential to the enclosing plan).
    pub payload: Option<Box<TracePayload>>,
    // ---- rope_as_data / kv_alias state (empty/default when those features are off) ----
    /// Pre-sliced RoPE cos/sin row inputs, appended AFTER `dyn_inputs` (`rope_as_data`).
    pub synth_ropes: Vec<SynthRope>,
    /// Ctx input to read the RoPE start (past KV length) from, and its sequence axis (`rope_as_data`).
    pub rope_past_ctx_index: i32,
    pub rope_past_axis: i32,
    /// This session drives a fixed-capacity SHARED KV buffer (detected once at build time; `kv_alias`).
    pub shared_kv: bool,
    /// Ctx index of `attention_mask` — its width gives the valid-keys count used to derive the RoPE
    /// start (valid_past) at apply time in shared-buffer mode. `-1` when not shared / not found.
    pub mask_ctx_index: i32,
    /// Ctx index of GQA `total_sequence_length`; preferred over the mask width when available.
    pub total_seq_ctx_index: i32,
    /// GQA `present` KV outputs (shared-buffer mode) as `(present_output_name, past_input_ctx_index)`;
    /// their copy-out is a delta write of only the `S` new rows (`delta_copyout`).
    pub kv_present_names: Vec<(String, usize)>,
    /// Cross-attention K/V boundary inputs copied once per generation and reused for every token.
    /// Keyed by ORT KernelContext input index; cleared when a new self-attention sequence starts.
    pub stable_cross_inputs: HashMap<usize, Array>,
    /// Address of the first cross-attention K tensor for the active generation.
    pub stable_generation_key: Option<usize>,
}

impl CompiledSubgraph {
    pub fn new(config: CompiledConfig) -> Self {
        CompiledSubgraph {
            config,
            enabled: false,
            attempted: false,
            valid: false,
            used_fast_topk: false,
            host_specialization_key: None,
            control_flow_specialization_enabled: false,
            boundary_shape_inputs: Vec::new(),
            host_specializations: HashMap::new(),
            closure: None,
            dyn_inputs: Vec::new(),
            direct_gdn_outputs: Vec::new(),
            ext_outputs: Vec::new(),
            workspace_guards: 0,
            payload: None,
            synth_ropes: Vec::new(),
            rope_past_ctx_index: -1,
            rope_past_axis: 2,
            shared_kv: false,
            mask_ctx_index: -1,
            total_seq_ctx_index: -1,
            kv_present_names: Vec::new(),
            stable_cross_inputs: HashMap::new(),
            stable_generation_key: None,
        }
    }
}

/// Persistent per-subgraph MLX state: the topo-ordered nodes plus the persistent cache of
/// wrapped/repacked constant arrays (keyed by name, reused across runs — freed with the plan).
pub struct Plan {
    pub(crate) immutable_inputs: crate::resources::ImmutableInputCache,
    /// One immutable mathematical fact per binding. Declared before `nodes`
    /// so keys are dropped before the nodes' retained owned payloads.
    pub(crate) binary_scale_facts: HashMap<BinaryScaleBindingKey, bool>,
    /// Memoized NAX FP16 prescale eligibility (`isfinite(s) && |s| <= 1.0`) per
    /// immutable binding. Declared before `nodes` for the same drop-order reason.
    pub(crate) nax_prescale_facts: HashMap<BinaryScaleBindingKey, bool>,
    pub nodes: Vec<NodeDesc>,
    pub cache: HashMap<String, Array>,
    /// Keeps shared immutable storage alive while per-plan handles may be used or traced.
    pub(crate) shared_initializers:
        Vec<std::sync::Arc<crate::shared_initializers::SharedInitializer>>,
    pub native_attention_decode: bool,
    pub dedicated_decode_stream: bool,
    /// This subgraph carries float64 tensors or computes float64 statistics and must run on an MLX
    /// CPU stream. GetCapability isolates CPU-required nodes from ordinary GPU work.
    pub requires_cpu_stream: bool,
    pub stable_cross_cache_enabled: bool,
    /// Boundary K/V inputs used directly by cross-attention MHA nodes.
    pub stable_cross_ctx_indices: Vec<usize>,
    /// Shared-buffer GQA past/present caches are touched by GQA alone, so attention may read and
    /// rebuild only their valid prefix instead of the whole fixed-capacity buffer.
    pub narrow_shared_kv: bool,
    /// True when any node in this plan (including nested subgraphs) is `PagedAttention`.
    /// Paged KV cache buffers stay zero-copy outside async `ShadowPipeline` batches so large
    /// unregistered caches are neither copied nor exposed to batch quarantine, while freshly
    /// evaluated attention outputs can still be published to `ShadowPipeline` after `mlx::eval`.
    pub has_paged_attention: bool,
    /// True when any node in this plan (including nested subgraphs) is `GatedDeltaNet`.
    /// Recurrent state buffers stay zero-copy outside async `ShadowPipeline` batches (persistent
    /// two-slot VM wraps + direct GPU state writeback), while non-direct outputs are published to
    /// `ShadowPipeline` after synchronous `mlx::eval`.
    pub has_gated_delta_net: bool,
    /// Ctx indices of the GQA past K/V inputs covered by `narrow_shared_kv`.
    pub narrow_kv_inputs: Vec<usize>,
    /// Size bucket of the last valid-prefix decode transients (see `compiled::apply`).
    pub narrow_kv_bucket: usize,
    /// Persistent whole-buffer wraps of the `narrow_kv_inputs` and multi-slot synchronous inputs.
    pub input_wraps: crate::input_wrap::InputWraps,
    /// Persistent two-slot wraps of direct-written `GatedDeltaNet` recurrent state output buffers.
    pub output_wraps: crate::input_wrap::InputWraps,
    /// Compiled-decode fast-path state (shapeless + decode features; see [`CompiledConfig::decode`]).
    pub compiled: CompiledSubgraph,
    /// Compiled-prefill fast-path state (shape-keyed + decode features; see [`CompiledConfig::prefill`]).
    pub prefill: CompiledSubgraph,
    /// General static-shape compiled fast-path state (see [`CompiledConfig::general`]).
    pub general: CompiledSubgraph,
    /// Cold internal array schedule; never an ORT boundary or a second executor.
    pub(crate) regional: Option<crate::regional::Schedule>,
    /// Per-plan `ONNXRUNTIME_EP_MLX_STREAM_QMOE_EVERY` cadence captured at compile time (`0` = off).
    pub(crate) stream_qmoe_every: usize,
    /// Set if the custom Metal TopK kernel fails at evaluation time so recovery rebuilds with argsort.
    pub fast_topk_disabled: bool,
    /// Ctx output indices that map directly to root ONNX graph outputs (copied before Compute returns).
    pub(crate) graph_output_ctx_indices: HashSet<usize>,
    /// Downstream fused-cluster consumer count per ctx output index (for shadow lifetime tracking).
    pub(crate) output_consumer_counts: HashMap<usize, usize>,
    /// Ctx input indices produced by another compiled MLX cluster (including metadata-only inputs).
    pub(crate) shadow_consumer_input_indices: Vec<usize>,
    /// Precomputed operand occurrence counts for GPU in-place KV scatter checks (persists even
    /// while `execute()` temporarily takes `self.plan.nodes`).
    pub(crate) scatter_stats: ScatterPlanStats,
    /// Precomputed top-level value-preserving reshape outputs (`output_name -> boundary CtxInput`),
    /// kept available even while `execute()` temporarily takes `self.plan.nodes`.
    pub(crate) reshaped_boundary_inputs: HashMap<String, TensorRef>,
    /// Optional per-session override for `ep.mlx.int8_nax_fast` (`None` defers to env/default-on).
    pub(crate) int8_nax_fast_override: Option<bool>,
    /// Optional per-session override for `ep.mlx.nax_prescale` (`None` defers to env/default-on).
    pub(crate) nax_prescale_override: Option<bool>,
}

#[derive(Default)]
pub(crate) struct ScatterPlanStats {
    input_name_uses: HashMap<String, usize>,
    ctx_input_uses: HashMap<usize, usize>,
    ext_output_ctx_uses: HashMap<usize, usize>,
    ctx_input_indices: Vec<usize>,
    has_paged_attention: bool,
    has_gated_delta_net: bool,
}

impl ScatterPlanStats {
    fn from_nodes(nodes: &[NodeDesc]) -> Self {
        fn collect(nodes: &[NodeDesc], stats: &mut ScatterPlanStats, ctx_set: &mut HashSet<usize>) {
            for node in nodes {
                if matches!(
                    node.op_type.as_str(),
                    "PagedAttention" | "SparsePagedAttention"
                ) {
                    stats.has_paged_attention = true;
                }
                if node.op_type == "GatedDeltaNet" {
                    stats.has_gated_delta_net = true;
                }
                for input in &node.inputs {
                    if input.source == Src::Absent {
                        continue;
                    }
                    if !input.name.is_empty() {
                        *stats.input_name_uses.entry(input.name.clone()).or_insert(0) += 1;
                    }
                    if input.source == Src::CtxInput {
                        *stats.ctx_input_uses.entry(input.ctx_index).or_insert(0) += 1;
                        ctx_set.insert(input.ctx_index);
                    }
                }
                let mut visit_dep = |dep: &TensorRef| {
                    if dep.source == Src::Absent {
                        return;
                    }
                    if !dep.name.is_empty() {
                        *stats.input_name_uses.entry(dep.name.clone()).or_insert(0) += 1;
                    }
                    if dep.source == Src::CtxInput {
                        *stats.ctx_input_uses.entry(dep.ctx_index).or_insert(0) += 1;
                        ctx_set.insert(dep.ctx_index);
                    }
                };
                if let Some(pattern) = &node.packed_weight {
                    pattern.visit_dependencies(&mut visit_dep);
                }
                if let Some(pattern) = &node.qdq {
                    pattern.visit_dependencies(&mut visit_dep);
                }
                if let Some(pattern) = &node.lut4 {
                    pattern.visit_dependencies(&mut visit_dep);
                }
                for output in &node.outputs {
                    if output.external {
                        *stats
                            .ext_output_ctx_uses
                            .entry(output.ctx_index)
                            .or_insert(0) += 1;
                    }
                }
                for sub in &node.subgraphs {
                    for out_name in &sub.output_names {
                        if !out_name.is_empty() {
                            *stats.input_name_uses.entry(out_name.clone()).or_insert(0) += 1;
                        }
                    }
                    collect(&sub.nodes, stats, ctx_set);
                }
            }
        }
        let mut stats = Self::default();
        let mut ctx_set = HashSet::new();
        collect(nodes, &mut stats, &mut ctx_set);
        let mut ctx_input_indices: Vec<usize> = ctx_set.into_iter().collect();
        ctx_input_indices.sort_unstable();
        stats.ctx_input_indices = ctx_input_indices;
        stats
    }

    /// True iff `out` is a unique external boundary output with no internal consumers in the
    /// partition (including nested subgraphs), making it safe to replace its in-graph array with a
    /// 1-byte sentinel when a direct Metal kernel writes the real tensor straight into ORT memory.
    pub(crate) fn can_direct_write_output(&self, out: &OutRef) -> bool {
        out.external
            && !out.name.is_empty()
            && self.input_name_uses.get(&out.name).copied().unwrap_or(0) == 0
            && self
                .ext_output_ctx_uses
                .get(&out.ctx_index)
                .copied()
                .unwrap_or(0)
                == 1
    }
}

impl Plan {
    /// Whether ctx input `index` is a GQA past K/V cache fed as a valid-prefix view.
    pub(crate) fn narrow_kv_past(&self, index: usize) -> bool {
        self.narrow_kv_inputs.contains(&index)
    }

    /// True when this plan executes synchronously with zero-copy persistent VM wraps for large
    /// page-aligned host buffers (KV caches and recurrent states) and publishes MLX-owned outputs
    /// to `ShadowPipeline` only after synchronous `mlx::eval`.
    pub(crate) fn uses_synchronous_zero_copy_inputs(&self) -> bool {
        self.has_paged_attention || self.has_gated_delta_net
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        crate::trace::forget_partition(&self.nodes);
    }
}

/// Whether shared-buffer GQA may operate on the valid prefix of its fixed-capacity K/V cache.
/// Requires every non-sliding GQA past cache to be a boundary input read only as that GQA's
/// past K/V, every present K/V to be consumed only outside the partition, no control flow, and
/// host (non-device) tensors, so no other consumer can observe the narrower prefix.
fn narrow_shared_kv_inputs(nodes: &[NodeDesc]) -> Vec<usize> {
    if crate::device::enabled()
        || std::env::var_os("ONNXRUNTIME_EP_MLX_NO_KV_PREFIX").is_some_and(|v| v != "0")
        || nodes.iter().any(|n| !n.subgraphs.is_empty())
    {
        return Vec::new();
    }
    let sliding = |n: &NodeDesc| n.ints.get("sliding_window_cache").copied().unwrap_or(0) != 0;
    let mut past = Vec::new();
    let mut present = HashSet::new();
    let mut narrowed = HashSet::new();
    for (index, node) in nodes.iter().enumerate() {
        if node.op_type != "GroupQueryAttention" || sliding(node) || node.inputs.len() < 5 {
            continue;
        }
        if node.inputs[3].source != Src::CtxInput {
            if node.inputs[4].source == Src::CtxInput {
                return Vec::new();
            }
            continue;
        }
        if !crate::ops::attention::gqa_kv_prefix_supported(node)
            || node.inputs[4].source != Src::CtxInput
        {
            return Vec::new();
        }
        past.extend([node.inputs[3].ctx_index, node.inputs[4].ctx_index]);
        present.extend(node.outputs.iter().skip(1).map(|o| o.name.as_str()));
        narrowed.insert(index);
    }
    let exclusive = nodes.iter().enumerate().all(|(index, node)| {
        let gqa = narrowed.contains(&index);
        node.inputs.iter().enumerate().all(|(i, input)| {
            !present.contains(input.name.as_str())
                && ((gqa && (i == 3 || i == 4))
                    || input.source != Src::CtxInput
                    || !past.contains(&input.ctx_index))
        })
    });
    if exclusive { past } else { Vec::new() }
}

pub(crate) fn is_separate_qkv_attention_op(domain: &str, op_type: &str) -> bool {
    op_type == "MultiHeadAttention" || (domain.is_empty() && op_type == "Attention")
}

pub(crate) fn is_separate_qkv_attention(node: &NodeDesc) -> bool {
    is_separate_qkv_attention_op(&node.domain, &node.op_type)
}

pub(crate) fn attention_past_key(node: &NodeDesc) -> Option<&TensorRef> {
    let index = if node.op_type == "MultiHeadAttention" {
        6
    } else if node.domain.is_empty() && node.op_type == "Attention" {
        4
    } else {
        return None;
    };
    node.inputs.get(index)
}

pub(crate) fn attention_cross_kv(node: &NodeDesc) -> Option<(&TensorRef, &TensorRef)> {
    if !is_separate_qkv_attention(node) {
        return None;
    }
    let [key, value] = node.inputs.get(1..3)? else {
        return None;
    };
    (key.source == Src::CtxInput && value.source == Src::CtxInput).then_some((key, value))
}

impl Plan {
    /// Cold declaration for this compiled plan. Reconstructible layout/weight
    /// caches do not change semantics; unaudited value-sensitive cross-Run modes do.
    #[cfg(any(nxrt_resources, test))]
    pub(crate) fn semantic_state(&self) -> (crate::registry::SemanticState, String) {
        use crate::registry::SemanticState;
        if self.native_attention_decode
            || self.narrow_shared_kv
            || !self.narrow_kv_inputs.is_empty()
            || (self.stable_cross_cache_enabled && !self.stable_cross_ctx_indices.is_empty())
            || !self.compiled.stable_cross_inputs.is_empty()
            || !self.prefill.stable_cross_inputs.is_empty()
            || !self.general.stable_cross_inputs.is_empty()
            || [&self.compiled, &self.prefill, &self.general]
                .into_iter()
                .any(|compiled| {
                    compiled.shared_kv
                        || !compiled.kv_present_names.is_empty()
                        || !compiled.synth_ropes.is_empty()
                })
        {
            return (SemanticState::Unknown, "MLX plan uses unaudited cross-Run attention/KV value caches; select a replay contract that owns their semantic state".into());
        }
        fn walk_nodes(nodes: &[NodeDesc]) -> Option<String> {
            for node in nodes {
                // Walk children even when the parent is conservatively Unknown,
                // so a nested RNG never disappears behind a pure outer graph.
                for body in &node.subgraphs {
                    if let Some(cause) = walk_nodes(&body.nodes) {
                        return Some(cause);
                    }
                }
                if crate::registry::semantic_state(node) != SemanticState::Stateless {
                    return Some(format!(
                        "MLX lowering {}::{} at opset {} has no stateless semantic audit; keep an explicit semantic-state owner or reject replay",
                        node.domain, node.op_type, node.since_version
                    ));
                }
            }
            None
        }
        match walk_nodes(&self.nodes) {
            Some(cause) => (SemanticState::Unknown, cause),
            None => (SemanticState::Stateless, String::new()),
        }
    }

    pub fn new(nodes: Vec<NodeDesc>) -> Self {
        let dynamic_ranges: Vec<&NodeDesc> = nodes
            .iter()
            .filter(|node| {
                node.op_type == "Range" && node.inputs.iter().any(|input| !input.constant)
            })
            .collect();
        let dynamic_tiles: Vec<&NodeDesc> = nodes
            .iter()
            .filter(|node| {
                node.op_type == "Tile" && node.inputs.get(1).is_some_and(|input| !input.constant)
            })
            .collect();
        let position_graph = match (dynamic_ranges.as_slice(), dynamic_tiles.as_slice()) {
            ([range], [tile]) => {
                let producer = |name: &str| {
                    nodes
                        .iter()
                        .find(|node| node.outputs.iter().any(|output| output.name == name))
                };
                let limit_is_start_plus_len = producer(&range.inputs[1].name).is_some_and(|add| {
                    add.op_type == "Add"
                        && add
                            .inputs
                            .iter()
                            .any(|input| input.name == range.inputs[0].name)
                });
                let tile_uses_range = producer(&tile.inputs[0].name).is_some_and(|expand| {
                    expand.op_type == "Expand"
                        && expand.inputs.first().is_some_and(|input| {
                            producer(&input.name).is_some_and(|unsqueeze| {
                                unsqueeze.op_type == "Unsqueeze"
                                    && unsqueeze
                                        .inputs
                                        .first()
                                        .is_some_and(|input| input.name == range.outputs[0].name)
                            })
                        })
                });
                let repeats_are_built =
                    producer(&tile.inputs[1].name).is_some_and(|concat| concat.op_type == "Concat");
                range.inputs[2].constant
                    && limit_is_start_plus_len
                    && tile_uses_range
                    && repeats_are_built
            }
            _ => false,
        };
        let optimized_position_graph = match (dynamic_ranges.as_slice(), dynamic_tiles.as_slice()) {
            ([range], [tile]) => {
                let producer = |name: &str| {
                    nodes
                        .iter()
                        .find(|node| node.outputs.iter().any(|output| output.name == name))
                };
                let limit_is_start_plus_len = producer(&range.inputs[1].name).is_some_and(|add| {
                    add.op_type == "Add"
                        && add
                            .inputs
                            .iter()
                            .any(|input| input.name == range.inputs[0].name)
                });
                let tile_uses_range = producer(&tile.inputs[0].name).is_some_and(|unsqueeze| {
                    unsqueeze.op_type == "Unsqueeze"
                        && unsqueeze
                            .inputs
                            .first()
                            .is_some_and(|input| input.name == range.outputs[0].name)
                });
                let repeats_are_built =
                    producer(&tile.inputs[1].name).is_some_and(|concat| concat.op_type == "Concat");
                limit_is_start_plus_len && tile_uses_range && repeats_are_built
            }
            _ => false,
        };
        let has_separate_qkv_attention = nodes.iter().any(is_separate_qkv_attention);
        let native_attention_decode = position_graph
            && nodes.len() > 32
            && has_separate_qkv_attention
            && nodes.iter().any(|node| {
                node.op_type == "MatMulNBits" && node.ints.get("bits").copied().unwrap_or(4) == 8
            });
        let dedicated_decode_stream = (native_attention_decode || optimized_position_graph)
            && nodes.len() > 32
            && has_separate_qkv_attention
            && nodes.iter().any(|node| {
                node.op_type == "MatMulNBits" && node.ints.get("bits").copied().unwrap_or(4) == 8
            });
        let mut stable_cross_ctx_indices = Vec::new();
        for (key, value) in nodes.iter().filter_map(attention_cross_kv) {
            for input in [key, value] {
                if !stable_cross_ctx_indices.contains(&input.ctx_index) {
                    stable_cross_ctx_indices.push(input.ctx_index);
                }
            }
        }
        let has_self_past_reset = nodes.iter().any(|node| {
            attention_past_key(node).is_some_and(|input| input.source == Src::CtxInput)
        });
        if !has_self_past_reset {
            stable_cross_ctx_indices.clear();
        }
        let stable_cross_cache_enabled =
            !std::env::var_os("ONNXRUNTIME_EP_MLX_NO_STABLE_CROSS_CACHE")
                .map(|value| value != "0" && !value.is_empty())
                .unwrap_or(false);
        // Best-effort fp64 detection from descriptors (outputs, initializers, and stash precision).
        // `build_plan` ORs in the authoritative claim-time answer, which also sees
        // input dtypes; this covers the plans built directly in tests and control-flow bodies.
        let requires_cpu_stream = nodes.iter().any(|node| {
            crate::registry::uses_float64_statistics(
                &node.domain,
                &node.op_type,
                node.ints.get("stash_type").copied().unwrap_or(1),
            ) || node
                .outputs
                .iter()
                .any(|o| crate::registry::is_float64(o.otype))
                || node.inputs.iter().any(|i| {
                    i.init
                        .as_ref()
                        .is_some_and(|init| crate::registry::is_float64(init.dtype))
                })
        });
        let narrow_kv_inputs = narrow_shared_kv_inputs(&nodes);
        let scatter_stats = ScatterPlanStats::from_nodes(&nodes);
        let has_paged_attention = scatter_stats.has_paged_attention;
        let has_gated_delta_net = scatter_stats.has_gated_delta_net;
        let mut reshaped_boundary_inputs = HashMap::new();
        for node in &nodes {
            if matches!(node.domain.as_str(), "" | "ai.onnx")
                && matches!(
                    node.op_type.as_str(),
                    "Reshape" | "Squeeze" | "Unsqueeze" | "Flatten" | "Identity"
                )
                && let Some(input) = node.inputs.first().filter(|i| i.source == Src::CtxInput)
            {
                for out in &node.outputs {
                    if !out.name.is_empty() {
                        reshaped_boundary_inputs.insert(out.name.clone(), input.clone());
                    }
                }
            }
        }
        Plan {
            nodes,
            cache: HashMap::new(),
            binary_scale_facts: HashMap::new(),
            nax_prescale_facts: HashMap::new(),
            shared_initializers: Vec::new(),
            immutable_inputs: Default::default(),
            native_attention_decode,
            dedicated_decode_stream: dedicated_decode_stream && !requires_cpu_stream,
            requires_cpu_stream,
            stable_cross_cache_enabled,
            stable_cross_ctx_indices,
            narrow_shared_kv: !narrow_kv_inputs.is_empty(),
            has_paged_attention,
            has_gated_delta_net,
            narrow_kv_inputs,
            narrow_kv_bucket: 0,
            input_wraps: Default::default(),
            output_wraps: Default::default(),
            compiled: CompiledSubgraph::new(CompiledConfig::decode()),
            prefill: CompiledSubgraph::new(CompiledConfig::prefill()),
            general: CompiledSubgraph::new(CompiledConfig::general()),
            regional: None,
            stream_qmoe_every: stream_qmoe_every(),
            fast_topk_disabled: false,
            graph_output_ctx_indices: HashSet::new(),
            output_consumer_counts: HashMap::new(),
            shadow_consumer_input_indices: Vec::new(),
            scatter_stats,
            reshaped_boundary_inputs,
            int8_nax_fast_override: None,
            nax_prescale_override: None,
        }
    }
}

pub(crate) fn initializer_array(
    input: &TensorRef,
    data: *const c_void,
    shape: &[i32],
    dtype: mlxsys::mlx_dtype,
    retain_for_shadow: bool,
) -> Array {
    if !crate::device::enabled() && !retain_for_shadow {
        return Array::from_data_managed(data, shape, dtype);
    }
    // Lazy device outputs and quarantined shadow batches can outlive the plan that originally
    // owned the initializer, so retain the backing storage (zero-copy) or copy unowned pointers.
    if let Some(storage) = input
        .init
        .as_ref()
        .and_then(|init| init.owned.as_ref())
        .filter(|storage| std::ptr::eq(storage.as_ptr().cast(), data))
    {
        Array::from_owned_data(storage.clone(), shape, dtype)
    } else {
        Array::from_data(data, shape, dtype)
    }
}

/// ONNX tensor element type -> MLX dtype (faithful port of `MlxDtypeFromOnnx`). Unknown types fall
/// back to fp32 so a stray dtype never crashes the wrap.
pub fn mlx_dtype_from_onnx(t: ort::ONNXTensorElementDataType) -> mlxsys::mlx_dtype {
    use ort::*;
    #[allow(non_upper_case_globals)]
    match t {
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
            mlxsys::mlx_dtype__MLX_FLOAT32
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
            mlxsys::mlx_dtype__MLX_FLOAT16
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
            mlxsys::mlx_dtype__MLX_BFLOAT16
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE => {
            mlxsys::mlx_dtype__MLX_FLOAT64
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 => mlxsys::mlx_dtype__MLX_INT8,
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 => {
            mlxsys::mlx_dtype__MLX_INT16
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 => {
            mlxsys::mlx_dtype__MLX_INT32
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => {
            mlxsys::mlx_dtype__MLX_INT64
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 => {
            mlxsys::mlx_dtype__MLX_UINT8
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 => {
            mlxsys::mlx_dtype__MLX_UINT16
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32 => {
            mlxsys::mlx_dtype__MLX_UINT32
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64 => {
            mlxsys::mlx_dtype__MLX_UINT64
        }
        ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL => mlxsys::mlx_dtype__MLX_BOOL,
        _ => mlxsys::mlx_dtype__MLX_FLOAT32,
    }
}

/// A translation/runtime error (mirrors the C++ `MlxError`, caught in `RunPlan`).
pub type MlxError = String;

/// Narrow an ONNX i64 dimension to MLX's 32-bit `int` shape type, erroring on
/// overflow instead of silently wrapping (`as i32`). ONNX shape/dim values are
/// i64; MLX's C ABI uses `const int*` for shapes, so a dimension that does not
/// fit i32 cannot be represented — real tensors never approach this, so this is
/// defense-in-depth against corrupt/absurd dims. Sentinels `-1` (reshape infer)
/// and `0` (copy/allowzero) fit i32 and pass through unchanged.
pub(crate) fn dim_i32(d: i64) -> Result<i32, MlxError> {
    i32::try_from(d).map_err(|_| format!("MLX: dimension {d} does not fit MLX's i32 shape range"))
}

/// Human-readable MLX dtype name for trace Args (e.g. `"float32"`, `"bfloat16"`).
pub fn dtype_name(dt: mlxsys::mlx_dtype) -> &'static str {
    #[allow(non_upper_case_globals)]
    match dt {
        mlxsys::mlx_dtype__MLX_BOOL => "bool",
        mlxsys::mlx_dtype__MLX_UINT8 => "uint8",
        mlxsys::mlx_dtype__MLX_UINT16 => "uint16",
        mlxsys::mlx_dtype__MLX_UINT32 => "uint32",
        mlxsys::mlx_dtype__MLX_UINT64 => "uint64",
        mlxsys::mlx_dtype__MLX_INT8 => "int8",
        mlxsys::mlx_dtype__MLX_INT16 => "int16",
        mlxsys::mlx_dtype__MLX_INT32 => "int32",
        mlxsys::mlx_dtype__MLX_INT64 => "int64",
        mlxsys::mlx_dtype__MLX_FLOAT16 => "float16",
        mlxsys::mlx_dtype__MLX_FLOAT32 => "float32",
        mlxsys::mlx_dtype__MLX_FLOAT64 => "float64",
        mlxsys::mlx_dtype__MLX_BFLOAT16 => "bfloat16",
        mlxsys::mlx_dtype__MLX_COMPLEX64 => "complex64",
        _ => "unknown",
    }
}

/// Raw host bytes for a constant (initializer / constant-ctx-input) tensor, surfaced at translate
/// time so shape/axes/indices operands (Reshape shape, Slice starts/ends/axes/steps, Pad pads, …)
/// can be read as plain host integers. Faithful port of the C++ `HostBytes` / `RawHost`.
pub struct HostBytes {
    pub data: *const c_void,
    #[allow(dead_code)] // Retained for symmetry/debugging; reads use `count`+`dtype`.
    pub shape: Vec<i64>,
    pub count: usize,
    pub dtype: ort::ONNXTensorElementDataType,
}

/// A trace can legitimately require eager Host data for one concrete shape.
/// This is separate from native compilation/device failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaptureDeferral {
    HostData,
}

/// Per-Compute execution context: builds the MLX graph for one forward pass, evals once, copies out.
/// Handlers receive `&mut TranslationContext` and use Resolve/Bind + the MLX op helpers.
pub struct TranslationContext<'a> {
    resources: &'a crate::resources::OperationResources,
    plan: &'a mut Plan,
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    stream: mlxsys::mlx_stream,
    /// name -> raw handle (borrowed; owned by `arena` or the plan cache).
    env: HashMap<String, mlxsys::mlx_array>,
    float8_formats: HashMap<String, crate::ops::float8::Format>,
    /// Arrays produced during translation. Boundary roots retain their own references before
    /// these handles are released, allowing MLX to recycle intermediates during eager eval.
    arena: Vec<Array>,
    /// Owned or `InputOwner`-retained runtime input arrays stay referenced through eval/shadow
    /// batches and can safely enter quarantine if completion cannot be proven.
    input_arena: Vec<Array>,
    /// Unowned zero-copy `Array::from_data_managed` input wrappers (only populated on unshadowed
    /// synchronous runs). Kept alive across synchronous `eval` + `synchronize`, and never placed
    /// into process-global quarantine.
    unowned_input_arena: Vec<Array>,
    /// Per-translation cast CSE. This is intentionally scoped to one graph build: runtime inputs
    /// must never be retained across Compute calls, while repeated Q/K/V and gate/up projections
    /// should share one explicit activation cast inside the compiled closure.
    astype_cache: HashMap<(usize, u32), mlxsys::mlx_array>,
    /// Fused-handler intermediates shared only within this graph translation.
    temporary_arrays: HashMap<String, mlxsys::mlx_array>,
    shape_stream: Option<mlx::Stream>,
    /// Immutable Cast/Transpose/Identity provenance; runtime data never enters this map.
    frozen_views: HashMap<String, String>,
    /// Path a handler declared for the CURRENT node (fast vs composed); the dispatcher
    /// resets this before each handler and reads it after (see `registry::translate`).
    path_mark: Option<crate::trace::PathMark>,
    /// Cached tracing-enabled gate so `mark_fast`/`mark_composed` are a cheap no-op (and
    /// never allocate a reason string) when tracing is off.
    trace_enabled: bool,
    /// True while translating INSIDE the compiled-decode closure trace. In this mode RoPE uses the
    /// pre-sliced cos/sin ROW placeholders (fed as extra closure inputs) + a matmul rotate-half, so
    /// the graph carries no dynamic Slice (which shapeless `mlx_compile` cannot shape-infer).
    rope_dynamic: bool,
    /// True when the compiled-decode trace is for a fixed-capacity SHARED KV buffer session (GQA
    /// writes the new K/V in place at the valid-past offset and masks the buffer tail). Mirrors
    /// `plan.compiled.shared_kv`; only meaningful while `rope_dynamic` is set.
    shared_kv: bool,
    /// True when the compiled trace is SHAPE-KEYED (prefill) rather than shapeless (decode). In this
    /// mode the query length `S` and `valid_past` are fixed for the shape key, so the shared-buffer
    /// attention can be STATICALLY narrowed to the valid prefix `[0, valid_past+S)` (a static slice +
    /// causal SDPA) instead of masking over the full KV capacity. Only meaningful with `rope_dynamic`.
    compiled_shape_keyed: bool,
    /// The static `valid_past` (number of already-valid KV rows) for a shape-keyed compiled trace —
    /// known per shape key because the `attention_mask` width (= `valid_past + S`) is part of the key.
    /// Only meaningful when `compiled_shape_keyed` is set.
    compiled_valid_past: i32,
    /// Shared-buffer KV `present` outputs (name -> delta) for the EAGER path: only the `count` new
    /// rows at `offset` need copying back (the rest already alias correct `past` rows). Empty on the
    /// growing path so its copy-out stays a full, bit-for-bit-unchanged memcpy.
    kv_deltas: HashMap<String, DeltaWrite>,
    /// Evaluated MLX arrays that must be copied back into mutable ORT input buffers for
    /// side-effecting ops such as PagedAttention's in-place KV-cache update.
    input_writebacks: Vec<InputWriteback>,
    patched_alias_outputs: HashSet<String>,
    /// Aliased KV outputs updated directly on GPU via in-place scatter (`ort_mlx_int8_scatter_kv`),
    /// completed synchronously in `mlx::eval` before returning from `finish_boundary`.
    gpu_scattered_outputs: HashSet<String>,
    /// Lazy attention outputs that own an in-place GPU KV scatter; rooted at `finish_boundary`
    /// so the scatter still executes even if no external output depends on the attention node.
    gpu_scatter_roots: Vec<mlxsys::mlx_array>,
    /// External `GatedDeltaNet` recurrent state outputs written directly into ORT output memory
    /// on GPU (`output_name -> (dst_ptr, byte_len)`). Their MLX boundary outputs are `[1] uint8`
    /// completion sentinels skipped during copy-out and `ShadowPipeline::emit_outputs`.
    direct_written_outputs: HashMap<String, (usize, usize)>,
    /// Destination pointers already claimed by `direct_written_outputs` in this translation.
    direct_written_dst_ptrs: HashSet<usize>,
    borrowed_runtime_inputs: bool,
    /// Unowned host byte ranges wrapped via `Array::from_data_managed` during synchronous
    /// translation, used to verify post-eval outputs do not alias caller memory before
    /// publishing them to `ShadowPipeline`.
    unowned_borrowed_ranges: Vec<(usize, usize)>,
    unowned_borrow_unknown_len: bool,
    /// True while translating inside the GENERAL compiled-subgraph closure trace. In this mode the
    /// dynamic inputs are shapeless tracer placeholders with no host data, so any mid-graph host eval
    /// (`contiguous_eval` — the host-computed Det/NonZero/Unique ops) is illegal and must fail the
    /// trace cleanly so the caller falls back to the eager translator instead of eval-ing a tracer.
    in_general_trace: bool,
    capture_deferral: Option<CaptureDeferral>,
    /// Shared-buffer KV `present` outputs discovered during a COMPILED trace (`rope_dynamic`), as
    /// `(present_output_name, past_input_ctx_index)`. Collected here (not written straight to a plan
    /// slot) so the unified core can hand them to whichever `CompiledSubgraph` slot it is tracing.
    compiled_kv_present: Vec<(String, usize)>,
    /// Lazy partial outputs used for compiled workspace checks.
    compiled_workspace_guards: Vec<mlxsys::mlx_array>,
    /// True while translating inside ANY SHAPE-KEYED compiled subgraph trace (`CompiledConfig::general`
    /// or `CompiledConfig::prefill` — both `ShapeMode::ShapeKeyed`), as opposed to a SHAPELESS decode
    /// trace or plain eager (non-compiled) translation. Set once, unconditionally, from `cfg.shape_mode`
    /// right after `TranslationContext::new` — independent of `compiled_shape_keyed` (which additionally
    /// requires the RoPE-as-data shared-buffer "narrow" detection to have succeeded). Multi-token
    /// matrix-matrix compiled prefill work (M>1) always shows up here; decode (M==1, Shapeless) never
    /// does. Used to gate opt-in fast kernels that must never run during decode.
    shape_keyed_compile: bool,
    /// True only while translating any compiled closure; eager translation leaves this false.
    in_compiled_trace: bool,
    /// Shape templates for a zero-trip Scan are not real body iterations.
    empty_scan_template: bool,
    /// True when this translation emitted the fast Metal TopK kernel (enables eval-time recovery).
    used_fast_topk: bool,
    /// True once external ORT outputs have been published or mutated during this execution.
    outputs_mutated: bool,
    /// True once mid-translation `mlx_async_eval` has submitted work on `self.stream` that must
    /// be synchronized before returning an error and releasing unowned caller buffers.
    has_in_flight_async_eval: bool,
    /// Roots submitted to mid-translation `mlx_async_eval`, bounded to at most one in-flight
    /// batch (previous batches are retired as each new chunk is enqueued).
    async_eval_batches: Vec<VectorArray>,
    /// Number of mid-translation `mlx_async_eval` flushes submitted during this execution.
    async_eval_flush_count: usize,
    /// Optional session-scoped cross-subgraph GPU shadow pipeline.
    shadow: Option<&'a crate::shadow::ShadowPipeline>,
    /// Shadowed host input tokens consumed during this translation.
    consumed_shadow_tokens: Vec<crate::shadow::ShadowToken>,
    /// Ctx input indices whose shadow tokens were already recorded via `lookup`.
    consumed_shadow_ctx_indices: HashSet<usize>,
    /// Rotary position bounds already verified for `(ctx_index, cache_rows, span)` in this call.
    validated_rotary_bounds: HashSet<(usize, i64, i64)>,
    /// Nesting depth inside `run_subgraph` (top-level plan execution is 0).
    subgraph_depth: usize,
    /// Cached `(ctx_index, base_addr, byte_len)` of every non-null ctx input in this call for
    /// zero-copy direct-write and GPU KV scatter overlap checks (`None` = uncomputed, `Some(None)` =
    /// unsafe/unknown input).
    ctx_input_addr_ranges: Option<Option<Vec<(usize, usize, usize)>>>,
    /// Host-known int64 tensor values propagated across `Shape`/`Size`/`Gather`/`Range` so
    /// `read_ints_eval` avoids synchronous mid-graph MLX evals for shape scalars.
    host_i64: HashMap<String, Vec<i64>>,
    /// Cached `(stream_ctx_addr, is_gpu)` result for `is_gpu_stream`.
    is_gpu_stream_cache: std::cell::Cell<Option<(usize, bool)>>,
}

impl<'a> TranslationContext<'a> {
    pub fn new(
        plan: &'a mut Plan,
        ort_api: *const ort::OrtApi,
        kctx: *mut ort::OrtKernelContext,
        stream: mlxsys::mlx_stream,
        resources: &'a crate::resources::OperationResources,
    ) -> Self {
        TranslationContext {
            resources,
            plan,
            ort_api,
            kctx,
            stream,
            env: HashMap::new(),
            float8_formats: HashMap::new(),
            arena: Vec::new(),
            input_arena: Vec::new(),
            unowned_input_arena: Vec::new(),
            astype_cache: HashMap::new(),
            temporary_arrays: HashMap::new(),
            shape_stream: None,
            frozen_views: HashMap::new(),
            path_mark: None,
            trace_enabled: crate::trace::tracer().is_enabled(),
            rope_dynamic: false,
            shared_kv: false,
            compiled_shape_keyed: false,
            compiled_valid_past: 0,
            kv_deltas: HashMap::new(),
            input_writebacks: Vec::new(),
            patched_alias_outputs: HashSet::new(),
            gpu_scattered_outputs: HashSet::new(),
            gpu_scatter_roots: Vec::new(),
            direct_written_outputs: HashMap::new(),
            direct_written_dst_ptrs: HashSet::new(),
            borrowed_runtime_inputs: false,
            unowned_borrowed_ranges: Vec::new(),
            unowned_borrow_unknown_len: false,
            in_general_trace: false,
            capture_deferral: None,
            compiled_kv_present: Vec::new(),
            compiled_workspace_guards: Vec::new(),
            shape_keyed_compile: false,
            in_compiled_trace: false,
            empty_scan_template: false,
            used_fast_topk: false,
            outputs_mutated: false,
            has_in_flight_async_eval: false,
            async_eval_batches: Vec::new(),
            async_eval_flush_count: 0,
            shadow: None,
            consumed_shadow_tokens: Vec::new(),
            consumed_shadow_ctx_indices: HashSet::new(),
            validated_rotary_bounds: HashSet::new(),
            subgraph_depth: 0,
            ctx_input_addr_ranges: None,
            host_i64: HashMap::new(),
            is_gpu_stream_cache: std::cell::Cell::new(None),
        }
    }

    pub(crate) fn is_gpu_stream(&self) -> Result<bool, MlxError> {
        let key = self.stream.ctx as usize;
        if let Some((cached_key, is_gpu)) = self.is_gpu_stream_cache.get()
            && cached_key == key
        {
            return Ok(is_gpu);
        }
        let mut device = unsafe { mlxsys::mlx_device_new() };
        let mut kind = mlxsys::mlx_device_type__MLX_CPU;
        let mut rc = unsafe { mlxsys::mlx_stream_get_device(&mut device, self.stream) };
        if rc == 0 {
            rc = unsafe { mlxsys::mlx_device_get_type(&mut kind, device) };
        }
        unsafe { mlxsys::mlx_device_free(device) };
        if rc != 0 {
            return Err(format!(
                "PagedAttention: cannot inspect MLX stream device (status {rc}); verify MLX runtime and stream initialization"
            ));
        }
        let is_gpu = kind == mlxsys::mlx_device_type__MLX_GPU;
        self.is_gpu_stream_cache.set(Some((key, is_gpu)));
        Ok(is_gpu)
    }

    pub(crate) fn int8_nax_fast_override(&self) -> Option<bool> {
        self.plan.int8_nax_fast_override
    }

    pub(crate) fn nax_prescale_override(&self) -> Option<bool> {
        self.plan.nax_prescale_override
    }

    fn ensure_ctx_input_addr_ranges(&mut self) -> Option<&[(usize, usize, usize)]> {
        if self.ctx_input_addr_ranges.is_none() {
            let api = unsafe { &*self.ort_api };
            let mut out = Vec::with_capacity(self.plan.scatter_stats.ctx_input_indices.len());
            let mut ok = true;
            for &in_idx in &self.plan.scatter_stats.ctx_input_indices {
                let Ok(val) = read_ctx_input_value(self.ort_api, self.kctx, in_idx) else {
                    ok = false;
                    break;
                };
                if val.is_null() {
                    continue;
                }
                let mut is_tensor: std::ffi::c_int = 0;
                if ort_status(
                    api,
                    unsafe { (api.IsTensor.unwrap())(val, &mut is_tensor) },
                    "IsTensor for ctx input ranges",
                )
                .is_err()
                    || is_tensor == 0
                {
                    ok = false;
                    break;
                }
                let Ok((in_ptr, in_shape, in_dtype)) = read_ort_tensor_raw(api, val) else {
                    ok = false;
                    break;
                };
                if in_ptr.is_null() {
                    continue;
                }
                let Some(in_bytes) = checked_tensor_storage_bytes(&in_shape, in_dtype) else {
                    ok = false;
                    break;
                };
                out.push((in_idx, in_ptr as usize, in_bytes));
            }
            self.ctx_input_addr_ranges = Some(if ok { Some(out) } else { None });
        }
        self.ctx_input_addr_ranges
            .as_ref()
            .and_then(|o| o.as_deref())
    }

    pub(crate) fn rotary_bounds_validated(&self, ctx_index: usize, rows: i64, span: i64) -> bool {
        self.validated_rotary_bounds
            .contains(&(ctx_index, rows, span))
    }

    pub(crate) fn mark_rotary_bounds_validated(&mut self, ctx_index: usize, rows: i64, span: i64) {
        self.validated_rotary_bounds.insert((ctx_index, rows, span));
    }

    pub(crate) fn reshaped_boundary_input(&self, name: &str) -> Option<&TensorRef> {
        (self.subgraph_depth == 0)
            .then(|| self.plan.reshaped_boundary_inputs.get(name))
            .flatten()
    }

    pub(crate) fn with_shadow(mut self, shadow: &'a crate::shadow::ShadowPipeline) -> Self {
        self.shadow = Some(shadow);
        self
    }

    pub(crate) fn with_shadow_opt(
        mut self,
        shadow: Option<&'a crate::shadow::ShadowPipeline>,
    ) -> Self {
        self.shadow = shadow;
        self
    }

    fn with_shape_stream<T>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> Result<T, MlxError>,
    ) -> Result<T, MlxError> {
        let saved = self.stream;
        self.stream = self
            .shape_stream
            .get_or_insert_with(mlx::Stream::new_default_cpu)
            .as_raw();
        let result = operation(self);
        self.stream = saved;
        result
    }

    fn host_shape_ops_enabled(&self) -> bool {
        !self.in_compiled_trace && !self.in_general_trace && !self.rope_dynamic
    }

    pub(crate) fn translate_shape_aware(
        &mut self,
        node: &NodeDesc,
        handler: crate::registry::OpHandler,
    ) -> Result<(), MlxError> {
        // Shape-derived integers stay on the host until a GPU consumer needs them.
        // Live payloads and compiled traces retain their existing execution streams.
        let candidate = self.host_shape_ops_enabled()
            && matches!(node.domain.as_str(), "" | "ai.onnx")
            && matches!(
                node.op_type.as_str(),
                "Equal"
                    | "Greater"
                    | "Less"
                    | "GreaterOrEqual"
                    | "LessOrEqual"
                    | "Not"
                    | "And"
                    | "Or"
                    | "Squeeze"
                    | "Unsqueeze"
                    | "Reshape"
                    | "Concat"
                    | "Gather"
                    | "Slice"
                    | "Add"
                    | "Sub"
                    | "Mul"
                    | "Div"
                    | "Cast"
                    | "Identity"
                    | "NonZero"
            )
            && node.inputs.iter().any(|i| i.shape_const)
            && node.inputs.iter().all(|i| {
                i.shape_const || i.constant || matches!(i.source, Src::Absent | Src::Initializer)
            })
            && node.outputs.iter().all(|o| {
                matches!(
                    o.otype,
                    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                        | ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                        | ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL
                )
            });
        if candidate {
            let mut small = true;
            for input in &node.inputs {
                if input.source == Src::Absent {
                    continue;
                }
                let a = self.resolve(input)?;
                small &= self.size_of(a) <= 64
                    && matches!(
                        self.dtype_of(a),
                        mlxsys::mlx_dtype__MLX_INT64
                            | mlxsys::mlx_dtype__MLX_INT32
                            | mlxsys::mlx_dtype__MLX_BOOL
                    );
            }
            if small {
                let result = self.with_shape_stream(|ctx| handler(ctx, node));
                if result.is_ok() {
                    self.mark_fast("mlx_cpu_shape");
                }
                return result;
            }
        }
        handler(self, node)
    }

    /// Declare that the current node took its **fused MLX kernel** fast path (green/normal).
    /// `kernel` is the MLX kernel name (e.g. `"mlx_fast_sdpa"`). Cheap no-op when tracing is off.
    #[inline]
    pub fn mark_fast(&mut self, kernel: &'static str) {
        if self.trace_enabled {
            self.path_mark = Some(crate::trace::PathMark::Fast(kernel));
        }
    }

    /// Declare that the current node fell back to a slower **composed/generic** path even though
    /// a fused MLX kernel exists — this is flagged prominently in the trace. `reason` explains why
    /// (e.g. `"block_size 16 → dequant+dense matmul"`). Cheap no-op (no string alloc) when tracing
    /// is off.
    #[inline]
    pub fn mark_composed(&mut self, reason: impl Into<String>) {
        if self.trace_enabled {
            self.path_mark = Some(crate::trace::PathMark::Composed(reason.into()));
        }
    }

    /// Clear the per-node path slot before dispatching a handler.
    #[inline]
    pub fn reset_path_mark(&mut self) {
        self.path_mark = None;
    }

    /// Take the path a handler declared for the node just dispatched (see `mark_fast`/`mark_composed`).
    #[inline]
    pub fn take_path_mark(&mut self) -> Option<crate::trace::PathMark> {
        self.path_mark.take()
    }

    #[cfg(test)]
    pub(crate) fn set_trace_enabled_for_test(&mut self, enabled: bool) {
        self.trace_enabled = enabled;
    }

    #[inline]
    #[allow(dead_code)]
    pub fn stream(&self) -> mlxsys::mlx_stream {
        self.stream
    }

    pub(crate) fn empty_scan_template(&self) -> bool {
        self.empty_scan_template
    }

    /// Register a freshly produced array for teardown at end of run; returns its raw handle.
    pub fn keep(&mut self, a: Array) -> mlxsys::mlx_array {
        let raw = a.as_raw();
        self.arena.push(a);
        raw
    }

    fn keep_input(&mut self, a: Array) -> mlxsys::mlx_array {
        let raw = a.as_raw();
        self.input_arena.push(a);
        raw
    }

    /// Look up a persistent (plan-cached) array by key — the borrowed raw handle if present. Used by
    /// weight-repack handlers (MatMulNBits) to reuse a once-built constant across runs.
    pub fn cache_get(&self, key: &str) -> Option<mlxsys::mlx_array> {
        self.plan.cache.get(key).map(|a| a.as_raw())
    }

    pub fn build_cached(
        &mut self,
        key: String,
        class: crate::resources::Class,
        build: impl FnOnce(&mut Self) -> Result<Array, MlxError>,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        if let Some(array) = self.plan.cache.get(&key) {
            return Ok(array.as_raw());
        }
        let resources = self.resources;
        let array = resources.with_scope(class, || {
            let array = build(self)?;
            let status = unsafe { mlxsys::mlx_array_eval(array.as_raw()) };
            if status != 0 { return Err(format!("MLX: evaluation of persistent cache {key:?} in {class:?} scope failed; check arena capacity and the source tensor")); }
            Ok(array)
        })?;
        let raw = array.as_raw();
        self.plan.cache.insert(key, array);
        Ok(raw)
    }

    pub(crate) fn resolve_scoped_mapped_initializer(
        &mut self,
        input: &TensorRef,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let init = input
            .init
            .as_ref()
            .filter(|_| input.source == Src::Initializer)
            .ok_or("MLX: scoped initializer requires a plan-owned initializer")?;
        let owner = init
            .owned
            .as_ref()
            .filter(|bytes| bytes.window().is_some())
            .ok_or("MLX: scoped initializer requires a file mapping")?;
        let shape = init
            .shape
            .iter()
            .map(|&d| dim_i32(d))
            .collect::<Result<Vec<_>, _>>()?;
        let array = self
            .resources
            .with_scope(crate::resources::Class::Weights, || {
                let array =
                    Array::from_owned_data(owner.clone(), &shape, mlx_dtype_from_onnx(init.dtype));
                if unsafe { mlxsys::mlx_array_eval(array.as_raw()) } != 0 {
                    return Err("MLX: scoped initializer could not be evaluated".into());
                }
                Ok(array)
            })?;
        Ok(self.keep(array))
    }

    fn must_own_unregistered_inputs(&self) -> bool {
        self.shadow
            .is_some_and(crate::shadow::ShadowPipeline::is_run_active)
            && !self.plan.uses_synchronous_zero_copy_inputs()
    }

    fn can_shadow_emit_inputs(&self) -> bool {
        self.must_own_unregistered_inputs()
            && !self.plan.narrow_shared_kv
            && !self.plan.uses_synchronous_zero_copy_inputs()
            && !self.plan.requires_cpu_stream
    }

    /// Prepare a zero-copy GPU destination array for a packed SSM output (state or capture).
    /// In a general compiled trace, reads the synthetic destination closure input supplied by
    /// `compiled::apply`. In eager execution, wraps ORT's page-aligned output tensor (reusing a
    /// persistent 2-slot VM wrap once warm) into `unowned_input_arena`.
    pub(crate) fn try_prepare_direct_output(
        &mut self,
        output: &OutRef,
        shape: &[i32],
        expected_otype: ort::ONNXTensorElementDataType,
        expected_mlx_dt: mlxsys::mlx_dtype,
    ) -> Result<Option<mlxsys::mlx_array>, MlxError> {
        if self.subgraph_depth != 0 || !self.plan.scatter_stats.can_direct_write_output(output) {
            return Ok(None);
        }
        if self.in_general_trace {
            let key = direct_gdn_dst_key(&output.name);
            let Some(dst) = self.env_get(&key) else {
                return Ok(None);
            };
            if self.dtype_of(dst) == expected_mlx_dt && self.shape_of(dst) == shape {
                self.direct_written_outputs
                    .insert(output.name.clone(), (0, 0));
                return Ok(Some(dst));
            }
            return Ok(None);
        }
        let shadow_active = self
            .shadow
            .is_some_and(crate::shadow::ShadowPipeline::may_shadow);
        if self.in_compiled_trace
            || self.ort_api.is_null()
            || self.kctx.is_null()
            || crate::device::enabled()
            || output.otype != expected_otype
            || (shadow_active
                && (!self
                    .plan
                    .graph_output_ctx_indices
                    .contains(&output.ctx_index)
                    || self
                        .plan
                        .output_consumer_counts
                        .get(&output.ctx_index)
                        .copied()
                        .unwrap_or(0)
                        != 0))
            || self.direct_written_outputs.contains_key(&output.name)
        {
            return Ok(None);
        }
        let Some(byte_len) = checked_i32_tensor_storage_bytes(shape, output.otype) else {
            return Ok(None);
        };
        if byte_len == 0 {
            return Ok(None);
        }
        let api = unsafe { &*self.ort_api };
        let shape64: Vec<i64> = shape.iter().map(|&d| i64::from(d)).collect();
        let mut out_val: *mut ort::OrtValue = std::ptr::null_mut();
        let st = unsafe {
            api.KernelContext_GetOutput.unwrap()(
                self.kctx,
                output.ctx_index,
                shape64.as_ptr(),
                shape64.len(),
                &mut out_val,
            )
        };
        if !st.is_null() {
            unsafe { api.ReleaseStatus.unwrap()(st) };
            return Ok(None);
        }
        let mut dst_ptr: *mut c_void = std::ptr::null_mut();
        let st = unsafe { api.GetTensorMutableData.unwrap()(out_val, &mut dst_ptr) };
        if !st.is_null() {
            unsafe { api.ReleaseStatus.unwrap()(st) };
            return Ok(None);
        }
        let dst_addr = dst_ptr as usize;
        let overlaps_direct =
            self.direct_written_outputs
                .values()
                .any(|&(other_addr, other_len)| {
                    other_len > 0
                        && crate::shadow::ranges_overlap(dst_addr, byte_len, other_addr, other_len)
                });
        if dst_ptr.is_null()
            || !dst_addr.is_multiple_of(16384)
            || self.direct_written_dst_ptrs.contains(&dst_addr)
            || overlaps_direct
        {
            return Ok(None);
        }
        // Never write directly into a buffer that overlaps any input of this subgraph.
        // Cache input address ranges once per Compute call to avoid O(layers * inputs) ORT FFI calls.
        let Some(ranges) = self.ensure_ctx_input_addr_ranges() else {
            return Ok(None);
        };
        if ranges.iter().any(|&(_, in_addr, in_bytes)| {
            crate::shadow::ranges_overlap(dst_addr, byte_len, in_addr, in_bytes.max(1))
        }) {
            return Ok(None);
        }
        // Invalidate/materialize any overlapping shadow entries BEFORE exposing the destination
        // buffer to the lazy primitive: an eager mid-graph consumer such as `NonZero` on output 0
        // can trigger evaluation during translation, before `finish_boundary` runs. Doing this only
        // at `finish_boundary` would allow a partial-overlap shadow materialization to clobber the
        // already-evaluated direct write.
        if let Some(shadow) = self.shadow {
            shadow.invalidate_overlap(dst_addr, byte_len)?;
        }
        let retained = if let Some((array, _)) = self.plan.output_wraps.unmanaged_slots(
            output.ctx_index,
            dst_ptr as *const c_void,
            shape,
            expected_mlx_dt,
            2,
        ) {
            array.retained()?
        } else {
            let arr = Array::from_data_managed(dst_ptr as *const c_void, shape, expected_mlx_dt);
            if !std::ptr::eq(arr.data_bytes().cast(), dst_ptr as *const c_void) {
                return Ok(None);
            }
            arr
        };
        let raw = self.retain_registered_input_wrap(
            dst_ptr as *const c_void,
            shape,
            output.otype,
            retained,
        );
        self.direct_written_outputs
            .insert(output.name.clone(), (dst_addr, byte_len));
        self.direct_written_dst_ptrs.insert(dst_addr);
        Ok(Some(raw))
    }

    fn retain_initializers_for_shadow(&self) -> bool {
        self.shadow
            .is_some_and(crate::shadow::ShadowPipeline::may_shadow)
    }

    fn record_unowned_borrow(&mut self, data: *const c_void, bytes: Option<usize>) {
        self.borrowed_runtime_inputs = true;
        match bytes {
            Some(byte_len) if !data.is_null() && byte_len > 0 => {
                let range = (data as usize, byte_len);
                if !self.unowned_borrowed_ranges.contains(&range) {
                    self.unowned_borrowed_ranges.push(range);
                }
            }
            Some(_) => {}
            None => {
                self.unowned_borrow_unknown_len = true;
            }
        }
    }

    fn retain_registered_input_wrap(
        &mut self,
        data: *const c_void,
        ishape: &[i32],
        dtype: u32,
        retained: Array,
    ) -> mlxsys::mlx_array {
        let bytes = checked_i32_tensor_storage_bytes(ishape, dtype);
        let wrapped_ptr: *const c_void = retained.data_bytes().cast();
        let raw = retained.as_raw();
        // Synchronous caller-backed wraps stay in `unowned_input_arena` so failed
        // eval proves stream sync before returning to the caller and never
        // quarantines mutable buffers.
        self.record_unowned_borrow(data, bytes);
        if !wrapped_ptr.is_null() && !std::ptr::eq(wrapped_ptr, data) {
            self.record_unowned_borrow(wrapped_ptr, bytes);
        }
        self.unowned_input_arena.push(retained);
        raw
    }

    fn keep_runtime_input(
        &mut self,
        data: *const c_void,
        shape: &[i32],
        dtype: u32,
    ) -> mlxsys::mlx_array {
        let bytes = checked_i32_tensor_storage_bytes(shape, dtype);
        // While a non-PagedAttention shadowed run is active, ALWAYS copy unregistered host inputs
        // into MLX-owned storage so async batches and failure quarantine never reference unowned
        // caller memory. PagedAttention plans stay synchronous (`!can_shadow_emit_inputs()`) and
        // keep large zero-copy KV buffers in `unowned_input_arena` (never quarantined).
        if self.must_own_unregistered_inputs() || bytes.is_some_and(|b| b <= 4096) {
            let arr = Array::from_data(data, shape, mlx_dtype_from_onnx(dtype));
            self.keep_input(arr)
        } else {
            let arr = Array::from_data_managed(data, shape, mlx_dtype_from_onnx(dtype));
            let raw = arr.as_raw();
            if !data.is_null() && std::ptr::eq(arr.data_bytes().cast(), data) {
                self.record_unowned_borrow(data, bytes);
                self.unowned_input_arena.push(arr);
            } else {
                self.input_arena.push(arr);
            }
            raw
        }
    }

    pub(crate) fn initializer_view(
        &mut self,
        input: &TensorRef,
        data: *const c_void,
        shape: &[i32],
        dtype: mlxsys::mlx_dtype,
    ) -> Result<Array, MlxError> {
        if input.source == Src::Initializer
            && let Some(init) = &input.init
            && let Some(shared) =
                crate::shared_initializers::get_view(init, shape, dtype, self.resources)?
        {
            let handle = shared.array.retained()?;
            self.plan.shared_initializers.push(shared);
            return Ok(handle);
        }
        let retain = self.retain_initializers_for_shadow();
        self.resources
            .with_scope(crate::resources::Class::Weights, || {
                Ok(initializer_array(input, data, shape, dtype, retain))
            })
    }

    pub(crate) fn derived_initializer_array(
        &mut self,
        input: &TensorRef,
        data: &[u8],
        shape: &[i32],
        dtype: u32,
    ) -> Result<Array, MlxError> {
        if input.source == Src::Initializer
            && let Some(shared) =
                crate::shared_initializers::get_derived(data, shape, dtype, self.resources)?
        {
            let handle = shared.array.retained()?;
            self.plan.shared_initializers.push(shared);
            return Ok(handle);
        }
        self.resources
            .with_scope(crate::resources::Class::Weights, || {
                Ok(Array::from_data(
                    data.as_ptr().cast(),
                    shape,
                    mlx_dtype_from_onnx(dtype),
                ))
            })
    }

    /// Borrow an arena-owned intermediate from this graph translation.
    pub fn temporary_get(&self, key: &str) -> Option<mlxsys::mlx_array> {
        self.temporary_arrays.get(key).copied()
    }

    /// Share an already arena-owned intermediate until the evaluation boundary.
    pub fn temporary_put(&mut self, key: String, value: mlxsys::mlx_array) {
        self.temporary_arrays.insert(key, value);
    }

    /// Bind a node output name to a produced MLX array (visible to downstream nodes and CopyOut).
    pub fn bind(&mut self, o: &OutRef, a: mlxsys::mlx_array) {
        self.env.insert(o.name.clone(), a);
        if let Some(format) = crate::ops::float8::Format::from_onnx(o.otype) {
            self.float8_formats.insert(o.name.clone(), format);
        } else {
            self.float8_formats.remove(&o.name);
        }
        self.frozen_views.remove(&o.name);
        self.host_i64.remove(&o.name);
    }

    /// Bind a node output name to a host-known int64 array and retain its host values so
    /// downstream shape ops (`Gather`, `Range`, etc.) avoid synchronous mid-graph MLX evals.
    pub fn bind_host_i64(&mut self, o: &OutRef, values: Vec<i64>, shape: &[i32]) {
        let out = self.from_host_i64(&values, shape);
        self.bind(o, out);
        if !o.name.is_empty() {
            self.host_i64.insert(o.name.clone(), values);
        }
    }

    /// Return cached host-known int64 values for an intermediate produced by `bind_host_i64`.
    pub fn host_i64(&self, r: &TensorRef) -> Option<&[i64]> {
        if matches!(r.source, Src::Intermediate) {
            self.host_i64.get(&r.name).map(Vec::as_slice)
        } else {
            None
        }
    }

    fn boundary_array(
        &mut self,
        o: &OutRef,
        a: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        if let Some(format) = crate::ops::float8::Format::from_onnx(o.otype) {
            if self.float8_formats.get(&o.name) != Some(&format)
                || self.dtype_of(a) != mlxsys::mlx_dtype__MLX_UINT8
            {
                return Err(format!(
                    "MLX: FP8 output {} is not a matching byte payload; route encoded outputs through the FP8 quantizer",
                    o.name
                ));
            }
            Ok(a)
        } else {
            self.astype(a, mlx_dtype_from_onnx(o.otype))
        }
    }

    pub(crate) fn binary_scale_fact(&self, input: &TensorRef) -> Option<bool> {
        self.plan
            .binary_scale_facts
            .get(&input.binary_scale_binding_key()?)
            .copied()
    }
    pub(crate) fn remember_binary_scale_fact(&mut self, input: &TensorRef, value: bool) {
        if let Some(key) = input.binary_scale_binding_key() {
            self.plan.binary_scale_facts.insert(key, value);
        }
    }
    pub(crate) fn nax_prescale_fact(&self, input: &TensorRef) -> Option<bool> {
        self.plan
            .nax_prescale_facts
            .get(&input.binary_scale_binding_key()?)
            .copied()
    }
    pub(crate) fn remember_nax_prescale_fact(&mut self, input: &TensorRef, value: bool) {
        if let Some(key) = input.binary_scale_binding_key() {
            self.plan.nax_prescale_facts.insert(key, value);
        }
    }
    /// Validate the actual runtime storage before a handler borrows host bytes.
    pub(crate) fn validate_host_input_extent(
        &self,
        input: &TensorRef,
        expected: usize,
        operation: &str,
    ) -> Result<(), MlxError> {
        if input.source == Src::Initializer
            && let Some(storage) = input.init.as_ref().and_then(|init| init.owned.as_ref())
            && storage.len() != expected
        {
            return Err(format!(
                "{operation}: owned initializer {} has {} bytes, expected {expected}",
                input.name,
                storage.len()
            ));
        }
        if input.source == Src::CtxInput {
            let value = read_ctx_input_value(self.ort_api, self.kctx, input.ctx_index)?;
            let api = unsafe { &*self.ort_api };
            let size = api.GetTensorSizeInBytes.ok_or_else(|| {
                format!("{operation}: live immutable inputs require GetTensorSizeInBytes")
            })?;
            let mut actual = 0;
            ort_status(api, unsafe { size(value, &mut actual) }, operation)?;
            if actual != expected {
                return Err(format!(
                    "{operation}: input {} has {actual} bytes, expected {expected}",
                    input.name
                ));
            }
        }
        Ok(())
    }

    /// Prove that a value comes from immutable initializer data, excluding shape-derived data.
    pub fn frozen_key(&self, input: &TensorRef) -> Option<String> {
        if input.is_constant_initializer() {
            Some(format!("leaf:{:?}", input.cache_key()))
        } else if input.source == Src::Intermediate {
            self.frozen_views.get(&input.name).cloned()
        } else {
            None
        }
    }

    /// Propagate only unary views with immutable data and fixed operator attributes.
    pub fn track_frozen_view(&mut self, node: &NodeDesc) {
        if !matches!(node.domain.as_str(), "" | "ai.onnx")
            || node.inputs.len() != 1
            || node.outputs.len() != 1
        {
            return;
        }
        if !matches!(node.op_type.as_str(), "Identity" | "Cast" | "Transpose") {
            return;
        }
        let Some(origin) = self.frozen_key(&node.inputs[0]) else {
            return;
        };
        let key = match node.op_type.as_str() {
            "Identity" => origin,
            "Cast" => format!("cast({origin},{})", node.outputs[0].otype),
            "Transpose" => format!("transpose({origin},{:?})", node.int_arrays.get("perm")),
            _ => unreachable!(),
        };
        self.frozen_views.insert(node.outputs[0].name.clone(), key);
    }

    /// Retain one contiguous layout of proven immutable data for repeated executions.
    pub fn cache_contiguous(
        &mut self,
        key: String,
        a: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        if let Some(cached) = self.cache_get(&key) {
            return Ok(cached);
        }
        self.build_cached(key, crate::resources::Class::Weights, |ctx| {
            let mut raw = unsafe { mlxsys::mlx_array_new() };
            let rc = unsafe { mlxsys::mlx_contiguous(&mut raw, a, false, ctx.stream) };
            let packed = Array::from_raw(raw);
            if rc != 0 {
                return Err("MLX frozen layout packing failed".into());
            }
            Ok(packed)
        })
    }

    pub fn write_back_input_rows(
        &mut self,
        input: &TensorRef,
        a: mlxsys::mlx_array,
        axis: usize,
        rows: &[usize],
        output: Option<&OutRef>,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let a = self.contiguous(a)?;
        self.env.insert(input.name.clone(), a);
        self.frozen_views.remove(&input.name);
        if input.source == Src::CtxInput {
            let value = read_ctx_input_value(self.ort_api, self.kctx, input.ctx_index)?;
            let array = std::mem::ManuallyDrop::new(Array::from_raw(a));
            if crate::device::assign(unsafe { &*self.ort_api }, value, &array)? {
                return Ok(a);
            }
        }
        match input.source {
            Src::CtxInput => {
                let (data, shape, _) = self.read_ctx_input(input.ctx_index)?;
                let arr = std::mem::ManuallyDrop::new(Array::from_raw(a));
                let ranges = input_writeback_ranges(&shape, arr.itemsize(), axis, rows)?;
                if arr.shape() != shape {
                    return Err(format!(
                        "MLX: input writeback {} shape {:?} differs from input {shape:?}; preserve input geometry for in-place updates",
                        input.name,
                        arr.shape()
                    ));
                }
                if let Some(output) = output.filter(|out| !out.name.is_empty())
                    && !rows.is_empty()
                {
                    let axis_len = shape[axis] as usize;
                    let first = rows.iter().map(|row| row % axis_len).min().unwrap();
                    let last = rows.iter().map(|row| row % axis_len).max().unwrap();
                    // Copy the enclosing row interval in every slab only when ORT actually
                    // aliases this output to the input. All other rows are unchanged.
                    self.kv_deltas.insert(
                        output.name.clone(),
                        DeltaWrite {
                            axis,
                            offset: first as i64,
                            count: (last - first + 1) as i64,
                            alias_ptr: data as usize,
                            full_len: 0,
                        },
                    );
                }
                self.input_writebacks.push(InputWriteback {
                    destination: data as *mut c_void,
                    array: a,
                    copies: ranges.into_iter().map(|r| (r.clone(), r.start)).collect(),
                });
            }
            Src::Intermediate => {}
            _ => return Err("MLX: cannot write back an immutable input".to_string()),
        }
        Ok(a)
    }

    /// Publish small packed cache updates without rooting a full functional scatter.
    pub fn write_back_input_patches(
        &mut self,
        input: &TensorRef,
        updated: mlxsys::mlx_array,
        patches: mlxsys::mlx_array,
        rows: &[usize],
        output: Option<&OutRef>,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.env.insert(input.name.clone(), updated);
        self.frozen_views.remove(&input.name);
        if input.source == Src::Intermediate {
            return Ok(updated);
        }
        if input.source != Src::CtxInput {
            return Err("MLX: cache patches require a mutable runtime input".into());
        }
        let value = read_ctx_input_value(self.ort_api, self.kctx, input.ctx_index)?;
        let array = std::mem::ManuallyDrop::new(Array::from_raw(updated));
        if crate::device::assign(unsafe { &*self.ort_api }, value, &array)? {
            return Ok(updated);
        }
        let (data, shape, dtype) = self.read_ctx_input(input.ctx_index)?;
        let patches = self.contiguous(patches)?;
        let array = std::mem::ManuallyDrop::new(Array::from_raw(patches));
        if !(shape.len() == 3 || shape.len() == 4) || array.dtype() != mlx_dtype_from_onnx(dtype) {
            return Err(
                "MLX: cache patches must preserve the rank-3/rank-4 input dtype and geometry"
                    .into(),
            );
        }
        let row_bytes = if shape.len() == 4 {
            (shape[2] as usize)
                .checked_mul(shape[3] as usize)
                .and_then(|v| v.checked_mul(array.itemsize()))
        } else {
            (shape[2] as usize).checked_mul(array.itemsize())
        }
        .ok_or("MLX: cache patch row size exceeds address space")?;
        if rows.len().checked_mul(row_bytes) != Some(array.size() * array.itemsize()) {
            return Err("MLX: cache patch storage must contain one complete row per slot".into());
        }
        let slots = (shape[0] as usize)
            .checked_mul(shape[1] as usize)
            .ok_or("MLX: cache slot count exceeds address space")?;
        if rows.iter().any(|&r| r >= slots) {
            return Err("MLX: cache patch slot exceeds the input cache capacity".into());
        }
        if let Some(output) = output.filter(|o| o.external && !o.name.is_empty()) {
            let api = unsafe { &*self.ort_api };
            let mut value = std::ptr::null_mut();
            ort_status(
                api,
                unsafe {
                    (api.KernelContext_GetOutput.unwrap())(
                        self.kctx,
                        output.ctx_index,
                        shape.as_ptr(),
                        shape.len(),
                        &mut value,
                    )
                },
                "KernelContext_GetOutput for cache patches",
            )?;
            if value.is_null() {
                return Err(
                    "MLX: ORT returned no requested cache output; check output bindings".into(),
                );
            }
            let (destination, output_shape, output_dtype) = read_ort_tensor_raw(api, value)?;
            if output_shape != shape || output_dtype != dtype {
                return Err(
                    "MLX: cache output binding must preserve the input shape and dtype".into(),
                );
            }
            if destination == data {
                self.patched_alias_outputs.insert(output.name.clone());
            }
        }
        let copies: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, &row)| (i * row_bytes..(i + 1) * row_bytes, row * row_bytes))
            .collect();
        if !copies.is_empty() {
            self.input_writebacks.push(InputWriteback {
                destination: data as *mut c_void,
                array: patches,
                copies,
            });
        }
        Ok(updated)
    }

    /// Return true when a `PagedAttention` KV cache input is exclusively consumed by this node
    /// and its sole output aliases the host input buffer, so `write_back_input_patches` will
    /// patch the host buffer directly and never read or copy out a full-cache `mlx_scatter_single`.
    pub fn can_skip_scattered_cache(
        &self,
        input: &TensorRef,
        output: Option<&OutRef>,
    ) -> Result<bool, MlxError> {
        if self.in_compiled_trace
            || self.in_general_trace
            || input.constant
            || self.ort_api.is_null()
            || self.kctx.is_null()
            || input.source != Src::CtxInput
        {
            return Ok(false);
        }
        let Some(output) = output.filter(|o| o.external && !o.name.is_empty()) else {
            return Ok(false);
        };
        let stats = &self.plan.scatter_stats;
        if stats.input_name_uses.get(&input.name).copied().unwrap_or(0) != 1
            || stats
                .ctx_input_uses
                .get(&input.ctx_index)
                .copied()
                .unwrap_or(0)
                != 1
            || stats
                .input_name_uses
                .get(&output.name)
                .copied()
                .unwrap_or(0)
                != 0
            || stats
                .ext_output_ctx_uses
                .get(&output.ctx_index)
                .copied()
                .unwrap_or(0)
                != 1
        {
            return Ok(false);
        }
        let api = unsafe { &*self.ort_api };
        let input_value = read_ctx_input_value(self.ort_api, self.kctx, input.ctx_index)?;
        if crate::device::enabled() && crate::device::array(api, input_value)?.is_some() {
            return Ok(false);
        }
        let (data, shape, dtype) = self.read_ctx_input(input.ctx_index)?;
        if data.is_null() || !(shape.len() == 3 || shape.len() == 4) {
            return Ok(false);
        }
        let mut out_val = std::ptr::null_mut();
        ort_status(
            api,
            unsafe {
                (api.KernelContext_GetOutput.unwrap())(
                    self.kctx,
                    output.ctx_index,
                    shape.as_ptr(),
                    shape.len(),
                    &mut out_val,
                )
            },
            "KernelContext_GetOutput for cache scatter skip",
        )?;
        if out_val.is_null() {
            return Ok(false);
        }
        let (destination, output_shape, output_dtype) = read_ort_tensor_raw(api, out_val)?;
        Ok(destination == data && output_shape == shape && output_dtype == dtype)
    }

    /// Return true when an INT8 paged KV cache input is a zero-copy unified-memory view of its
    /// ORT host buffer and the corresponding output aliases that exact buffer, making an in-place
    /// GPU scatter (`ort_mlx_int8_scatter_kv`) sound without a host writeback.
    pub fn can_gpu_scatter_kv_inplace(
        &mut self,
        input: &TensorRef,
        array: mlxsys::mlx_array,
        rows: &[usize],
        output: Option<&OutRef>,
    ) -> Result<bool, MlxError> {
        if self.in_compiled_trace
            || self.in_general_trace
            || input.constant
            || self.ort_api.is_null()
            || self.kctx.is_null()
            || input.source != Src::CtxInput
            || rows.is_empty()
        {
            return Ok(false);
        }
        let Some(output) = output.filter(|o| o.external && !o.name.is_empty()) else {
            return Ok(false);
        };
        if self.patched_alias_outputs.contains(&output.name) {
            return Ok(false);
        }
        let stats = &self.plan.scatter_stats;
        let input_name_uses = stats.input_name_uses.get(&input.name).copied().unwrap_or(0);
        let ctx_input_uses = stats
            .ctx_input_uses
            .get(&input.ctx_index)
            .copied()
            .unwrap_or(0);
        let output_internal_uses = stats
            .input_name_uses
            .get(&output.name)
            .copied()
            .unwrap_or(0);
        let ext_output_uses = stats
            .ext_output_ctx_uses
            .get(&output.ctx_index)
            .copied()
            .unwrap_or(0);
        if input_name_uses != 1
            || ctx_input_uses != 1
            || output_internal_uses != 0
            || ext_output_uses != 1
        {
            return Ok(false);
        }
        let api = unsafe { &*self.ort_api };
        let input_value = read_ctx_input_value(self.ort_api, self.kctx, input.ctx_index)?;
        if crate::device::enabled() && crate::device::array(api, input_value)?.is_some() {
            return Ok(false);
        }
        let (data, shape, dtype) = self.read_ctx_input(input.ctx_index)?;
        if data.is_null()
            || !(data as usize).is_multiple_of(16)
            || shape.len() != 4
            || shape[0] <= 0
            || shape[1] != 256
            || shape[2] != 4
            || shape[3] != 256
            || dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
            || self.dtype_of(array) != mlxsys::mlx_dtype__MLX_INT8
        {
            return Ok(false);
        }
        let mut available = false;
        let mut row_contiguous = false;
        if unsafe { mlxsys::_mlx_array_is_available(&mut available, array) } != 0
            || !available
            || unsafe { mlxsys::_mlx_array_is_row_contiguous(&mut row_contiguous, array) } != 0
            || !row_contiguous
        {
            return Ok(false);
        }
        let arr_ptr = unsafe { mlxsys::mlx_array_data_int8(array) as *const c_void };
        if arr_ptr != data {
            return Ok(false);
        }
        let Some(slots) = (shape[0] as usize).checked_mul(shape[1] as usize) else {
            return Ok(false);
        };
        if rows.iter().any(|&r| r >= slots) {
            return Ok(false);
        }
        let Some(input_bytes) = checked_tensor_storage_bytes(&shape, dtype) else {
            return Ok(false);
        };
        // Ensure no other ctx input in this partition aliases or overlaps the cache host buffer.
        let Some(ranges) = self.ensure_ctx_input_addr_ranges() else {
            return Ok(false);
        };
        if ranges
            .iter()
            .any(|&(other_ctx_idx, other_addr, other_bytes)| {
                other_ctx_idx != input.ctx_index
                    && other_bytes > 0
                    && crate::shadow::ranges_overlap(
                        data as usize,
                        input_bytes,
                        other_addr,
                        other_bytes,
                    )
            })
        {
            return Ok(false);
        }
        let api = unsafe { &*self.ort_api };
        let mut value = std::ptr::null_mut();
        ort_status(
            api,
            unsafe {
                (api.KernelContext_GetOutput.unwrap())(
                    self.kctx,
                    output.ctx_index,
                    shape.as_ptr(),
                    shape.len(),
                    &mut value,
                )
            },
            "KernelContext_GetOutput for GPU KV scatter",
        )?;
        if value.is_null() {
            return Ok(false);
        }
        let (destination, output_shape, output_dtype) = read_ort_tensor_raw(api, value)?;
        Ok(destination == data && output_shape == shape && output_dtype == dtype)
    }

    /// Record that `input` (and its aliased `output`) is being updated in place on the GPU by
    /// `root`, synchronizing shadow overlaps and tracking the borrowed host range.
    pub fn mark_gpu_scattered_kv(
        &mut self,
        input: &TensorRef,
        array: mlxsys::mlx_array,
        output: Option<&OutRef>,
        root: mlxsys::mlx_array,
    ) -> Result<(), MlxError> {
        self.env.insert(input.name.clone(), array);
        self.frozen_views.remove(&input.name);
        self.borrowed_runtime_inputs = true;
        if !self.gpu_scatter_roots.iter().any(|r| r.ctx == root.ctx) {
            self.gpu_scatter_roots.push(root);
        }
        let (data, shape, dtype) = self.read_ctx_input(input.ctx_index)?;
        let bytes = checked_tensor_storage_bytes(&shape, dtype);
        if let Some(byte_len) = bytes
            && !data.is_null()
            && byte_len > 0
            && let Some(shadow) = self.shadow
        {
            shadow.invalidate_overlap(data as usize, byte_len)?;
        }
        self.record_unowned_borrow(data, bytes);
        if let Some(output) = output.filter(|o| o.external && !o.name.is_empty()) {
            self.patched_alias_outputs.insert(output.name.clone());
            self.gpu_scattered_outputs.insert(output.name.clone());
        }
        Ok(())
    }

    /// Emit the per-op trace detail for the node just translated (only when tracing is on).
    ///
    /// Reads each output's shape/dtype/size from the (lazy) bound arrays — shape and dtype
    /// are graph metadata available WITHOUT eval, so the normal (fine-off) path stays fully
    /// fused. When [`fine_enabled`](crate::trace::MlxTracer::fine_enabled) is set, additionally
    /// forces an `mlx_array_eval` of this node's outputs to time it individually — a
    /// GPU-inclusive per-op bar that BREAKS fusion (debug-only, slower).
    pub fn trace_node(
        &mut self,
        _op_type: &str,
        node: &NodeDesc,
        start: Option<std::time::Instant>,
    ) {
        if !self.trace_enabled {
            return;
        }
        let Some(start) = start else {
            return;
        };
        let tr = crate::trace::tracer();

        // Output metadata (shapes / dtype / elements / bytes) — from whatever is materialized.
        let mut out_shapes: Vec<String> = Vec::new();
        let mut dtype = "";
        let mut elements: u64 = 0;
        let mut bytes: u64 = 0;
        for o in &node.outputs {
            if o.name.is_empty() {
                continue;
            }
            if let Some(&raw) = self.env.get(&o.name) {
                // Borrow the handle for metadata; do NOT free it (owned by arena/cache).
                let arr = std::mem::ManuallyDrop::new(Array::from_raw(raw));
                let sh = arr.shape();
                let cnt: u64 = sh.iter().map(|&d| d.max(0) as u64).product();
                out_shapes.push(format!("{sh:?}"));
                dtype = dtype_name(arr.dtype());
                elements += cnt;
                bytes += cnt * arr.itemsize() as u64;
            }
        }
        // Input shapes, best-effort from whatever is already materialized in the env.
        let mut in_shapes: Vec<String> = Vec::new();
        for inp in &node.inputs {
            if inp.name.is_empty() {
                continue;
            }
            if let Some(&raw) = self.env.get(&inp.name) {
                let arr = std::mem::ManuallyDrop::new(Array::from_raw(raw));
                in_shapes.push(format!("{:?}", arr.shape()));
            }
        }
        let out_s = out_shapes.join(";");
        let in_s = in_shapes.join(";");

        // A build-time span with resource metadata. The fused subgraph runs as a single
        // `mlx.eval` (see finish_boundary); per-kernel GPU detail is the Xcode GPU capture.
        tr.record_op_meta(
            node,
            start,
            start.elapsed(),
            &out_s,
            &in_s,
            dtype,
            elements,
            bytes,
        );
    }

    /// Resolve a node input to a raw MLX array handle (intermediate env / wrapped ctx input /
    /// cached-or-wrapped initializer). Faithful port of `TranslationContext::Resolve`.
    pub fn resolve(&mut self, r: &TensorRef) -> Result<mlxsys::mlx_array, MlxError> {
        match r.source {
            Src::Intermediate => self
                .env
                .get(&r.name)
                .copied()
                .ok_or_else(|| format!("MLX: missing intermediate {}", r.name)),
            Src::CtxInput => {
                if r.constant
                    && let Some(a) = self.plan.cache.get(&r.name)
                {
                    return Ok(a.as_raw());
                }
                if let Some(a) = self.env.get(&r.name) {
                    return Ok(*a);
                }
                let value = read_ctx_input_value(self.ort_api, self.kctx, r.ctx_index)?;
                if let Some(array) = crate::device::array(unsafe { &*self.ort_api }, value)? {
                    if r.constant {
                        let raw = array.as_raw();
                        self.plan.cache.insert(r.name.clone(), array);
                        return Ok(raw);
                    }
                    let raw = self.keep_input(array);
                    self.env.insert(r.name.clone(), raw);
                    return Ok(raw);
                }
                let (data, shape, dtype) = self.read_ctx_input(r.ctx_index)?;
                if !crate::registry::is_movable(dtype) {
                    return Err(format!(
                        "MLX: tensor payload dtype {dtype} has no MLX representation"
                    ));
                }
                let ishape: Vec<i32> = shape
                    .iter()
                    .map(|&d| dim_i32(d))
                    .collect::<Result<_, _>>()?;
                if let Some(imported) = self.resources.try_import_immutable_input(
                    r.ctx_index,
                    &ishape,
                    mlx_dtype_from_onnx(dtype),
                    &mut self.plan.immutable_inputs,
                )? {
                    if r.constant {
                        // The ABI classified this boundary as an immutable
                        // initializer. Preserve the ordinary constant cache used
                        // by compiled prologues, retaining the imported owner
                        // rather than copying its payload or re-querying each run.
                        let borrowed = std::mem::ManuallyDrop::new(Array::from_raw(imported));
                        self.plan.cache.insert(r.name.clone(), borrowed.retained()?);
                    } else {
                        self.env.insert(r.name.clone(), imported);
                    }
                    return Ok(imported);
                }
                if r.constant {
                    if r.init.is_some() && !self.resources.has_native_scopes() {
                        let count = shape
                            .iter()
                            .try_fold(1usize, |count, &dim| {
                                usize::try_from(dim)
                                    .ok()
                                    .and_then(|dim| count.checked_mul(dim))
                            })
                            .ok_or("MLX: invalid immutable initializer shape")?;
                        let bytes = onnx_runtime_ir::DataType::from_onnx(dtype as i32)
                            .and_then(|dtype| dtype.checked_storage_bytes(count))
                            .ok_or("MLX: immutable initializer storage size overflows")?;
                        if bytes != 0 && data.is_null() {
                            return Err("MLX: immutable initializer has null storage".into());
                        }
                        self.validate_host_input_extent(
                            r,
                            bytes,
                            "MLX immutable initializer storage",
                        )?;
                        let payload = if bytes == 0 {
                            &[][..]
                        } else {
                            unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes) }
                        };
                        let owned = crate::shared_initializers::own(payload, dtype, &shape)?;
                        let init = InitData {
                            data: owned.as_ptr().cast(),
                            shape: shape.clone(),
                            dtype,
                            count,
                            owned: Some(owned),
                        };
                        if let Some(shared) =
                            crate::shared_initializers::get(&init, &ishape, self.resources)?
                        {
                            let handle = shared.array.retained()?;
                            let raw = handle.as_raw();
                            self.plan.shared_initializers.push(shared);
                            self.plan.cache.insert(r.name.clone(), handle);
                            return Ok(raw);
                        }
                    }
                    // Runtime ctx-input buffers are valid only for this Compute call. Keep the
                    // defensive copy for compatibility with plans built by older ORT behavior.
                    self.build_cached(r.name.clone(), crate::resources::Class::Weights, |_| {
                        Ok(Array::from_data(data, &ishape, mlx_dtype_from_onnx(dtype)))
                    })
                } else {
                    let byte_len = crate::shadow::tensor_byte_len_i32(&ishape, dtype);
                    let shadow_active = self
                        .shadow
                        .is_some_and(crate::shadow::ShadowPipeline::is_run_active);
                    if let Some(shadow) = self.shadow
                        && shadow_active
                    {
                        if let Some((arr, token)) = shadow.lookup(
                            data as usize,
                            byte_len,
                            &ishape,
                            mlx_dtype_from_onnx(dtype),
                        )? {
                            self.consumed_shadow_tokens.push(token);
                            self.consumed_shadow_ctx_indices.insert(r.ctx_index);
                            let raw = self.keep_input(arr);
                            self.env.insert(r.name.clone(), raw);
                            return Ok(raw);
                        }
                        shadow.materialize_if_present(data as usize, byte_len)?;
                    }
                    let wrap = if self.must_own_unregistered_inputs() {
                        // Mutable caller buffers (`InputOwner` guarantees lifetime, not
                        // immutability) must be copied into MLX-owned storage while shadow
                        // pipelining is active so async batches and failed-sync quarantine never
                        // read caller memory after `Session::Run` returns.
                        None
                    } else if self.resources.has_input_backing_api() {
                        self.plan.input_wraps.registered(
                            r.ctx_index,
                            data,
                            &ishape,
                            mlx_dtype_from_onnx(dtype),
                            self.resources,
                        )?
                    } else if self.plan.uses_synchronous_zero_copy_inputs()
                        && checked_i32_tensor_storage_bytes(&ishape, dtype)
                            .is_some_and(|b| b >= 16384)
                        && !data.is_null()
                        && (data as usize).is_multiple_of(16384)
                    {
                        self.plan.input_wraps.unmanaged_slots(
                            r.ctx_index,
                            data,
                            &ishape,
                            mlx_dtype_from_onnx(dtype),
                            2,
                        )
                    } else {
                        None
                    };
                    if self.resources.has_input_backing_api() {
                        crate::trace::tracer().record_input_wrap(
                            r.ctx_index,
                            wrap.as_ref().map(|&(_, created)| created),
                        );
                    }
                    if let Some((array, _)) = wrap {
                        let retained = array.retained()?;
                        let raw = self.retain_registered_input_wrap(data, &ishape, dtype, retained);
                        self.env.insert(r.name.clone(), raw);
                        return Ok(raw);
                    }
                    // Owned small inputs (and unregistered inputs while a shadowed run is active)
                    // can outlive Compute; unshadowed synchronous runs may borrow large inputs
                    // zero-copy inside `unowned_input_arena`.
                    let raw = self.keep_runtime_input(data, &ishape, dtype);
                    self.env.insert(r.name.clone(), raw);
                    Ok(raw)
                }
            }
            Src::Initializer => {
                let init = r
                    .init
                    .as_ref()
                    .ok_or_else(|| format!("MLX: initializer {} has no data", r.name))?;
                if !crate::registry::is_movable(init.dtype) {
                    return Err(format!(
                        "MLX: initializer payload dtype {} has no MLX representation",
                        init.dtype,
                    ));
                }
                // Body-local initializers may legally shadow an outer/other-branch name. Qualify
                // copied body constants by their stable owned allocation so branch specialization
                // cannot reuse a same-named constant from another scope.
                let cache_key = r.cache_key();
                if let Some(a) = self.plan.cache.get(&cache_key) {
                    return Ok(a.as_raw());
                }
                let ishape: Vec<i32> = init
                    .shape
                    .iter()
                    .map(|&d| dim_i32(d))
                    .collect::<Result<_, _>>()?;
                if let Some(shared) =
                    crate::shared_initializers::get(init, &ishape, self.resources)?
                {
                    let handle = shared.array.retained()?;
                    let raw = handle.as_raw();
                    self.plan.shared_initializers.push(shared);
                    self.plan.cache.insert(cache_key, handle);
                    return Ok(raw);
                }
                let retain = self.retain_initializers_for_shadow();
                self.build_cached(cache_key, crate::resources::Class::Weights, |_| {
                    Ok(initializer_array(
                        r,
                        init.data,
                        &ishape,
                        mlx_dtype_from_onnx(init.dtype),
                        retain,
                    ))
                })
            }
            Src::Absent => Err("MLX: absent input".to_string()),
        }
    }

    pub(crate) fn packed4_host(&self, r: &TensorRef) -> Result<Option<HostBytes>, MlxError> {
        if !matches!(r.source, Src::Initializer | Src::CtxInput) {
            return Ok(None);
        }
        if self.in_general_trace || self.in_compiled_trace {
            if r.init
                .as_ref()
                .is_some_and(|init| packed4_signed(init.dtype).is_some())
            {
                return Err("MLX: packed tensor transport cannot be captured".into());
            }
            return Ok(None);
        }
        let host = self.raw_host(r)?;
        Ok(packed4_signed(host.dtype).map(|_| host))
    }

    pub(crate) fn resolve_packed4(&mut self, r: &TensorRef) -> Result<Option<Packed4>, MlxError> {
        let Some(host) = self.packed4_host(r)? else {
            return Ok(None);
        };
        let Some(signed) = packed4_signed(host.dtype) else {
            return Err("MLX: packed tensor metadata lost its logical type".into());
        };
        let shape = host
            .shape
            .iter()
            .map(|&d| dim_i32(d))
            .collect::<Result<Vec<_>, _>>()?;
        let count = if shape.contains(&0) {
            0
        } else {
            shape.iter().try_fold(1usize, |n, &d| {
                n.checked_mul(d as usize)
                    .ok_or("MLX: packed tensor element count overflows")
            })?
        };
        if count != host.count || count > (i32::MAX - 1) as usize {
            return Err(
                "MLX: packed tensor logical count is inconsistent or exceeds int32 limits".into(),
            );
        }
        let bytes = onnx_runtime_ir::DataType::from_onnx(host.dtype as i32)
            .and_then(|dtype| dtype.checked_storage_bytes(count))
            .ok_or("MLX: packed tensor byte count overflows")?;
        if r.source == Src::CtxInput {
            let value = read_ctx_input_value(self.ort_api, self.kctx, r.ctx_index)?;
            let api = unsafe { &*self.ort_api };
            let mut actual_bytes = 0;
            let size_in_bytes = api
                .GetTensorSizeInBytes
                .ok_or("MLX: packed tensors require ORT GetTensorSizeInBytes")?;
            ort_status(
                api,
                unsafe { size_in_bytes(value, &mut actual_bytes) },
                "GetTensorSizeInBytes",
            )?;
            if actual_bytes != bytes {
                return Err("MLX: packed ORT storage size does not match logical shape".into());
            }
        }
        if let Some(owned) = r.init.as_ref().and_then(|init| init.owned.as_ref())
            && owned.len() != bytes
        {
            return Err("MLX: packed initializer byte count does not match logical shape".into());
        }
        if bytes != 0 && host.data.is_null() {
            return Err("MLX: nonempty packed tensor has no payload".into());
        }
        let storage_shape = [bytes as i32];
        let cache_key = format!("{}\0packed4", r.cache_key());
        let data = if let Some(array) = self.plan.cache.get(&cache_key) {
            array.as_raw()
        } else if bytes == 0 {
            self.zeros(&storage_shape, mlxsys::mlx_dtype__MLX_UINT8)?
        } else if r.source == Src::Initializer || r.constant {
            self.build_cached(cache_key, crate::resources::Class::Weights, |_| {
                Ok(Array::from_data(
                    host.data,
                    &storage_shape,
                    mlxsys::mlx_dtype__MLX_UINT8,
                ))
            })?
        } else {
            self.keep_runtime_input(
                host.data,
                &storage_shape,
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
            )
        };
        Ok(Some(Packed4 {
            data,
            shape,
            signed,
        }))
    }

    /// FP8 payloads as uint8 bit patterns of the logical shape. Only decoders may consume them.
    pub(crate) fn resolve_float8(
        &mut self,
        r: &TensorRef,
    ) -> Result<Option<(mlxsys::mlx_array, crate::ops::float8::Format)>, MlxError> {
        if let Some(&format) = self.float8_formats.get(&r.name)
            && let Some(&array) = self.env.get(&r.name)
        {
            return Ok(Some((array, format)));
        }
        if !matches!(r.source, Src::Initializer | Src::CtxInput) {
            return Ok(None);
        }
        if self.in_general_trace || self.in_compiled_trace {
            if r.init
                .as_ref()
                .is_some_and(|init| crate::ops::float8::Format::from_onnx(init.dtype).is_some())
            {
                return Err("MLX: FP8 tensor transport cannot be captured".into());
            }
            return Ok(None);
        }
        let host = self.raw_host(r)?;
        let Some(format) = crate::ops::float8::Format::from_onnx(host.dtype) else {
            return Ok(None);
        };
        let shape = host
            .shape
            .iter()
            .map(|&d| dim_i32(d))
            .collect::<Result<Vec<_>, _>>()?;
        let count = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d as usize))
            .ok_or("MLX: FP8 tensor element count overflows")?;
        if count != host.count
            || r.init
                .as_ref()
                .and_then(|init| init.owned.as_ref())
                .is_some_and(|owned| owned.len() != count)
        {
            return Err(format!(
                "MLX: FP8 tensor {} has {} payload bytes for shape {:?}; supply one byte per element",
                r.name, host.count, host.shape
            ));
        }
        if count != 0 && host.data.is_null() {
            return Err(format!(
                "MLX: nonempty FP8 tensor {} has a null data pointer; supply its FP8 bytes in the initializer or input buffer",
                r.name
            ));
        }
        let uint8 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        // Fused FP8 kernels use vector loads; copy rare unaligned payloads into MLX storage.
        let misaligned = !(host.data as usize).is_multiple_of(16);
        let cache_key = format!("{}\0float8", r.cache_key());
        let data = if let Some(array) = self.plan.cache.get(&cache_key) {
            array.as_raw()
        } else if count == 0 {
            self.zeros(&shape, mlxsys::mlx_dtype__MLX_UINT8)?
        } else if r.source == Src::Initializer || r.constant {
            let retain = self.retain_initializers_for_shadow();
            self.build_cached(cache_key, crate::resources::Class::Weights, |_| {
                Ok(if r.source == Src::Initializer && !misaligned {
                    initializer_array(r, host.data, &shape, mlxsys::mlx_dtype__MLX_UINT8, retain)
                } else {
                    Array::from_data(host.data, &shape, mlxsys::mlx_dtype__MLX_UINT8)
                })
            })?
        } else if misaligned {
            let array = Array::from_data(host.data, &shape, mlxsys::mlx_dtype__MLX_UINT8);
            self.keep_input(array)
        } else {
            self.keep_runtime_input(host.data, &shape, uint8)
        };
        Ok(Some((data, format)))
    }

    /// Read a constant/parameter input's HOST bytes at translate time (shape/axes/indices operands).
    /// Handles both a compile-time `Initializer` and a constant/dynamic `CtxInput` (read live from
    /// the kernel context each run). Faithful port of `TranslationContext::RawHost`.
    pub fn raw_host(&self, r: &TensorRef) -> Result<HostBytes, MlxError> {
        match r.source {
            Src::Initializer => {
                let init = r
                    .init
                    .as_ref()
                    .ok_or_else(|| format!("MLX: initializer {} has no data", r.name))?;
                Ok(HostBytes {
                    data: init.data,
                    shape: init.shape.clone(),
                    count: init.count,
                    dtype: init.dtype,
                })
            }

            Src::CtxInput => {
                let (data, shape, dtype) = self.read_ctx_input(r.ctx_index)?;
                if let Some(shadow) = self.shadow {
                    let byte_len = crate::shadow::tensor_byte_len(&shape, dtype);
                    shadow.materialize_if_present(data as usize, byte_len)?;
                }
                if r.is_constant_initializer()
                    && let Some(metadata) = &r.init
                    && (metadata.dtype != dtype || metadata.shape != shape)
                {
                    return Err(format!(
                        "MLX: immutable initializer {} changed dtype/shape from {:?}/{} to {:?}/{}; keep initializer bindings immutable for the compiled plan",
                        r.name, metadata.shape, metadata.dtype, shape, dtype
                    ));
                }
                let count = if shape.contains(&0) {
                    0
                } else {
                    shape.iter().try_fold(1usize, |count, &dim| {
                        usize::try_from(dim)
                            .ok()
                            .and_then(|dim| count.checked_mul(dim))
                            .ok_or_else(|| "MLX: invalid host tensor element count".to_string())
                    })?
                };
                Ok(HostBytes {
                    data,
                    shape,
                    count,
                    dtype,
                })
            }
            _ => Err(format!("MLX: RawHost on non-constant input {}", r.name)),
        }
    }

    pub fn tensor_shape(&mut self, r: &TensorRef) -> Result<Vec<i64>, MlxError> {
        self.tensor_metadata(r).map(|(shape, _)| shape)
    }

    /// Metadata only: never wraps/copies a context payload or evaluates an array.
    pub(crate) fn tensor_metadata(
        &mut self,
        r: &TensorRef,
    ) -> Result<(Vec<i64>, TensorDtype), MlxError> {
        match r.source {
            Src::CtxInput => {
                if r.constant
                    && let Some(init) = &r.init
                {
                    return Ok((init.shape.clone(), TensorDtype::Onnx(init.dtype)));
                }
                if let Some(&array) = self.env.get(&r.name) {
                    return Ok((
                        self.shape_of(array).into_iter().map(i64::from).collect(),
                        TensorDtype::Mlx(self.dtype_of(array)),
                    ));
                }
                if self.in_general_trace || self.in_compiled_trace {
                    return Err(format!(
                        "MLX: missing traced tensor metadata input {}",
                        r.name
                    ));
                }
                let value = read_ctx_input_value(self.ort_api, self.kctx, r.ctx_index)?;
                let (shape, dtype) = read_ort_tensor_metadata(unsafe { &*self.ort_api }, value)?;
                Ok((shape, TensorDtype::Onnx(dtype)))
            }
            Src::Initializer => r
                .init
                .as_ref()
                .map(|init| (init.shape.clone(), TensorDtype::Onnx(init.dtype)))
                .ok_or_else(|| format!("MLX: initializer {} has no metadata", r.name)),
            Src::Intermediate => {
                let array = self.resolve(r)?;
                Ok((
                    self.shape_of(array).into_iter().map(i64::from).collect(),
                    TensorDtype::Mlx(self.dtype_of(array)),
                ))
            }
            Src::Absent => Err("MLX: absent tensor metadata input".into()),
        }
    }

    /// Whether an optional tensor reaches this fused node's input boundary.
    ///
    /// ORT 1.29 may return a non-null placeholder for an empty optional, so pointer-nullness alone
    /// is insufficient. Only a present optional(tensor) can yield tensor shape information.
    pub fn ctx_input_is_present(&self, index: usize) -> Result<bool, MlxError> {
        unsafe {
            let api = &*self.ort_api;
            let mut value: *const ort::OrtValue = std::ptr::null();
            let st = (api.KernelContext_GetInput.unwrap())(self.kctx, index, &mut value);
            if !st.is_null() {
                (api.ReleaseStatus.unwrap())(st);
                return Err(format!("MLX: KernelContext_GetInput({index}) failed"));
            }
            if value.is_null() {
                return Ok(false);
            }
            let mut info: *mut ort::OrtTensorTypeAndShapeInfo = std::ptr::null_mut();
            let st = (api.GetTensorTypeAndShape.unwrap())(value, &mut info);
            if !st.is_null() || info.is_null() {
                if !st.is_null() {
                    (api.ReleaseStatus.unwrap())(st);
                }
                return Ok(false);
            }
            (api.ReleaseTensorTypeAndShapeInfo.unwrap())(info);
            Ok(true)
        }
    }

    fn sequence_input(&self, r: &TensorRef) -> Result<*const ort::OrtValue, MlxError> {
        if r.source != Src::CtxInput {
            return Err("MLX: sequence input must cross the ORT kernel boundary".into());
        }
        unsafe {
            let api = &*self.ort_api;
            let value = read_ctx_input_value(self.ort_api, self.kctx, r.ctx_index)?;
            let mut kind = 0;
            ort_status(
                api,
                (api.GetValueType.unwrap())(value, &mut kind),
                "GetValueType(sequence)",
            )?;
            if kind != ort::ONNXType_ONNX_TYPE_SEQUENCE {
                return Err("MLX: expected an ORT sequence input".into());
            }
            Ok(value)
        }
    }

    pub fn sequence_len(&self, r: &TensorRef) -> Result<usize, MlxError> {
        let value = self.sequence_input(r)?;
        unsafe {
            let api = &*self.ort_api;
            let mut count = 0;
            ort_status(
                api,
                (api.GetValueCount.unwrap())(value, &mut count),
                "GetValueCount(sequence)",
            )?;
            Ok(count)
        }
    }

    pub fn sequence_element(
        &mut self,
        r: &TensorRef,
        index: usize,
        expected_dtype: ort::ONNXTensorElementDataType,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let value = self.sequence_input(r)?;
        let index = i32::try_from(index)
            .map_err(|_| "MLX: sequence index exceeds the ORT GetValue range".to_string())?;
        unsafe {
            let api = &*self.ort_api;
            let mut allocator = std::ptr::null_mut();
            ort_status(
                api,
                (api.GetAllocatorWithDefaultOptions.unwrap())(&mut allocator),
                "GetAllocatorWithDefaultOptions",
            )?;
            if allocator.is_null() {
                return Err("MLX: ORT returned a null sequence allocator".into());
            }
            let mut element = std::ptr::null_mut();
            let result = ort_status(
                api,
                (api.GetValue.unwrap())(value, index, allocator, &mut element),
                "GetValue(sequence)",
            )
            .and_then(|()| {
                if element.is_null() {
                    return Err("MLX: ORT returned a null sequence element".into());
                }
                let (data, shape, dtype) = read_ort_tensor_raw(api, element)?;
                if dtype != expected_dtype {
                    return Err("MLX: sequence element dtype differs from the output dtype".into());
                }
                let shape = shape
                    .into_iter()
                    .map(dim_i32)
                    .collect::<Result<Vec<_>, _>>()?;
                // GetValue owns a temporary OrtValue: copy before releasing it, never borrow.
                Ok(Array::from_data(data, &shape, mlx_dtype_from_onnx(dtype)))
            });
            if !element.is_null() {
                (api.ReleaseValue.unwrap())(element);
            }
            result.map(|array| self.keep(array))
        }
    }

    /// Read an int32/int64 host parameter exactly, widening int32 values before use.
    pub fn read_ints(&self, r: &TensorRef) -> Result<Vec<i64>, MlxError> {
        let h = self.raw_host(r)?;
        if !matches!(
            h.dtype,
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                | ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
        ) {
            return Err(format!(
                "MLX: integer parameter {} must be int32/int64",
                r.name
            ));
        }
        if h.count == 0 {
            return Ok(Vec::new());
        }
        if h.data.is_null() {
            return Err(format!("MLX: integer parameter {} has null data", r.name));
        }
        if h.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 {
            return Ok(
                unsafe { std::slice::from_raw_parts(h.data as *const i32, h.count) }
                    .iter()
                    .map(|&value| i64::from(value))
                    .collect(),
            );
        }
        let p = h.data as *const i64;
        Ok(unsafe { std::slice::from_raw_parts(p, h.count) }.to_vec())
    }

    fn read_ctx_input(
        &self,
        index: usize,
    ) -> Result<(*const c_void, Vec<i64>, ort::ONNXTensorElementDataType), MlxError> {
        read_ctx_input_raw(self.ort_api, self.kctx, index)
    }

    // ---- MLX op helpers (each keeps and returns the raw result) --------------------------------

    /// Apply a unary `mlx_*(res, a, stream)` op.
    pub fn unary(
        &mut self,
        op: unsafe extern "C" fn(
            *mut mlxsys::mlx_array,
            mlxsys::mlx_array,
            mlxsys::mlx_stream,
        ) -> i32,
        a: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let mut res = Array::new();
        let mut raw = res.as_raw();
        let rc = unsafe { op(&mut raw, a, self.stream) };
        // The op may replace the handle; re-wrap whatever it produced.
        res = Array::from_raw(raw);
        if rc != 0 {
            return Err("mlx unary op failed".to_string());
        }
        Ok(self.keep(res))
    }

    /// Apply a binary `mlx_*(res, a, b, stream)` op.
    pub fn binary(
        &mut self,
        op: unsafe extern "C" fn(
            *mut mlxsys::mlx_array,
            mlxsys::mlx_array,
            mlxsys::mlx_array,
            mlxsys::mlx_stream,
        ) -> i32,
        a: mlxsys::mlx_array,
        b: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let mut res = Array::new();
        let mut raw = res.as_raw();
        let rc = unsafe { op(&mut raw, a, b, self.stream) };
        res = Array::from_raw(raw);
        if rc != 0 {
            return Err("mlx binary op failed".to_string());
        }
        Ok(self.keep(res))
    }

    /// `astype(a, t)` — cast to another dtype.
    pub fn astype(
        &mut self,
        a: mlxsys::mlx_array,
        t: mlxsys::mlx_dtype,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let mut res = Array::new();
        let mut raw = res.as_raw();
        let rc = unsafe { mlxsys::mlx_astype(&mut raw, a, t, self.stream) };
        res = Array::from_raw(raw);
        if rc != 0 {
            return Err("mlx_astype failed".to_string());
        }
        Ok(self.keep(res))
    }

    /// Cast once per source handle and target dtype during this graph translation.
    pub fn astype_once(
        &mut self,
        a: mlxsys::mlx_array,
        t: mlxsys::mlx_dtype,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let key = (a.ctx as usize, t);
        if let Some(&casted) = self.astype_cache.get(&key) {
            return Ok(casted);
        }
        let casted = self.astype(a, t)?;
        self.astype_cache.insert(key, casted);
        Ok(casted)
    }

    /// Materialize and retain a cast of a genuinely constant array in the plan cache.
    pub fn cache_astype(
        &mut self,
        key: String,
        a: mlxsys::mlx_array,
        t: mlxsys::mlx_dtype,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        if let Some(casted) = self.cache_get(&key) {
            return Ok(casted);
        }
        self.build_cached(key, crate::resources::Class::Weights, |ctx| {
            let mut raw = unsafe { mlxsys::mlx_array_new() };
            let rc = unsafe { mlxsys::mlx_astype(&mut raw, a, t, ctx.stream) };
            let array = Array::from_raw(raw);
            if rc != 0 {
                return Err("MLX: persistent constant cast failed".into());
            }
            Ok(array)
        })
    }

    /// `zeros_like(a)`.
    pub fn zeros_like(&mut self, a: mlxsys::mlx_array) -> Result<mlxsys::mlx_array, MlxError> {
        let mut res = Array::new();
        let mut raw = res.as_raw();
        let rc = unsafe { mlxsys::mlx_zeros_like(&mut raw, a, self.stream) };
        res = Array::from_raw(raw);
        if rc != 0 {
            return Err("mlx_zeros_like failed".to_string());
        }
        Ok(self.keep(res))
    }

    /// Generic result-producing MLX op runner: builds a fresh result array, invokes the closure with
    /// `(&mut result, stream)`, re-wraps whatever handle the op produced (RAII), errors on non-zero
    /// return, and keeps + returns the raw result. This replaces the per-signature helper boilerplate
    /// so each op handler is a one-liner regardless of the underlying `mlx_*` arity.
    pub fn emit<F>(&mut self, f: F) -> Result<mlxsys::mlx_array, MlxError>
    where
        F: FnOnce(*mut mlxsys::mlx_array, mlxsys::mlx_stream) -> i32,
    {
        let mut res = Array::new();
        let mut raw = res.as_raw();
        let rc = f(&mut raw, self.stream);
        res = Array::from_raw(raw);
        if rc != 0 {
            return Err("mlx op failed".to_string());
        }
        Ok(self.keep(res))
    }

    /// Shape-preserving cumulative reduction.
    ///
    /// MLX 0.32's backing `Scan` primitive lacks `Primitive::output_shapes`, so every registered
    /// handler that can reach this helper must declare `CompileShapeSafety::ShapeKeyedOnly`.
    pub fn cumsum(
        &mut self,
        a: mlxsys::mlx_array,
        axis: i32,
        reverse: bool,
        inclusive: bool,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let dtype = mlxsys::mlx_optional_dtype {
            value: mlxsys::mlx_dtype__MLX_BOOL,
            has_value: false,
        };
        self.emit(|res, stream| unsafe {
            mlxsys::mlx_cumsum_axis(res, a, axis, reverse, inclusive, dtype, stream)
        })
    }

    /// Shape-preserving cumulative product with the same MLX Scan shape-inference constraint.
    pub fn cumprod(
        &mut self,
        a: mlxsys::mlx_array,
        axis: i32,
        reverse: bool,
        inclusive: bool,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let dtype = mlxsys::mlx_optional_dtype {
            value: mlxsys::mlx_dtype__MLX_BOOL,
            has_value: false,
        };
        self.emit(|res, stream| unsafe {
            mlxsys::mlx_cumprod_axis(res, a, axis, reverse, inclusive, dtype, stream)
        })
    }

    // ---- array introspection (borrowed raw handles; ownership stays with the arena/cache) ---------

    pub fn shape_of(&self, a: mlxsys::mlx_array) -> Vec<i32> {
        let nd = unsafe { mlxsys::mlx_array_ndim(a) };
        let sh = unsafe { mlxsys::mlx_array_shape(a) };
        (0..nd).map(|i| unsafe { *sh.add(i) }).collect()
    }

    pub fn ndim(&self, a: mlxsys::mlx_array) -> usize {
        unsafe { mlxsys::mlx_array_ndim(a) }
    }

    pub fn dim(&self, a: mlxsys::mlx_array, i: i32) -> i32 {
        unsafe { mlxsys::mlx_array_dim(a, i) }
    }

    pub fn size_of(&self, a: mlxsys::mlx_array) -> usize {
        unsafe { mlxsys::mlx_array_size(a) }
    }

    pub fn dtype_of(&self, a: mlxsys::mlx_array) -> mlxsys::mlx_dtype {
        unsafe { mlxsys::mlx_array_dtype(a) }
    }

    // ---- constant materialization helpers ---------------------------------------------------------

    /// A kept 0-d float32 scalar array.
    pub fn scalar_f32(&mut self, v: f32) -> mlxsys::mlx_array {
        self.keep(Array::from_raw(unsafe { mlxsys::mlx_array_new_float32(v) }))
    }

    /// A kept 0-d float64 scalar array. Used by the fp64 CPU-stream path so a constant like Selu's
    /// alpha is not first rounded through fp32.
    pub fn scalar_f64(&mut self, v: f64) -> mlxsys::mlx_array {
        let sh: [i32; 0] = [];
        self.keep(Array::from_data(
            &v as *const f64 as *const c_void,
            &sh,
            mlxsys::mlx_dtype__MLX_FLOAT64,
        ))
    }

    /// A kept 0-d int32 scalar array.
    pub fn scalar_i32(&mut self, v: i32) -> mlxsys::mlx_array {
        self.keep(Array::from_raw(unsafe { mlxsys::mlx_array_new_int(v) }))
    }

    /// A kept 0-d int64 scalar array.
    pub fn scalar_i64(&mut self, v: i64) -> mlxsys::mlx_array {
        let sh: [i32; 0] = [];
        self.keep(Array::from_data(
            &v as *const i64 as *const c_void,
            &sh,
            mlxsys::mlx_dtype__MLX_INT64,
        ))
    }

    /// A kept 0-d scalar built byte-exactly from host data of the given MLX dtype.
    ///
    /// Deliberately does not widen through FLOAT64 as a transport: the EP runs on a GPU stream and
    /// MLX rejects float64 there, so a widening round-trip would abort the process.
    pub fn scalar_from_bytes(
        &mut self,
        bytes: &[u8],
        dtype: mlxsys::mlx_dtype,
    ) -> mlxsys::mlx_array {
        let sh: [i32; 0] = [];
        self.keep(Array::from_data(
            bytes.as_ptr() as *const c_void,
            &sh,
            dtype,
        ))
    }

    /// A kept 1-D (or 0-D) int64 array wrapping host values (Shape/Size outputs).
    // builder-style: constructs an mlx_array from host data into the ctx arena.
    #[allow(clippy::wrong_self_convention)]
    pub fn from_host_i64(&mut self, data: &[i64], shape: &[i32]) -> mlxsys::mlx_array {
        self.keep(Array::from_data(
            data.as_ptr() as *const c_void,
            shape,
            mlxsys::mlx_dtype__MLX_INT64,
        ))
    }

    // ---- common data-movement helpers -------------------------------------------------------------

    pub fn reshape(
        &mut self,
        a: mlxsys::mlx_array,
        shape: &[i32],
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.emit(|res, s| unsafe { mlxsys::mlx_reshape(res, a, shape.as_ptr(), shape.len(), s) })
    }

    pub fn transpose(
        &mut self,
        a: mlxsys::mlx_array,
        axes: &[i32],
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.emit(|res, s| unsafe {
            mlxsys::mlx_transpose_axes(res, a, axes.as_ptr(), axes.len(), s)
        })
    }

    /// Force a (possibly strided/broadcast) view to row-major contiguous — required before a boundary
    /// output produced by a view op (transpose/slice/expand/split) is memcpy'd across the ORT boundary.
    pub fn contiguous(&mut self, a: mlxsys::mlx_array) -> Result<mlxsys::mlx_array, MlxError> {
        self.emit(|res, s| unsafe { mlxsys::mlx_contiguous(res, a, false, s) })
    }

    pub fn zeros(
        &mut self,
        shape: &[i32],
        dtype: mlxsys::mlx_dtype,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.emit(|res, s| unsafe { mlxsys::mlx_zeros(res, shape.as_ptr(), shape.len(), dtype, s) })
    }

    /// Softmax over the last axis (precise), used by the Softmax handler.
    /// Softmax over a single (already-normalized, or negative) axis via `mlx_softmax_axis`.
    ///
    /// The `precise` flag asks MLX to accumulate in float32. That is what we want for fp16/bf16, but
    /// for a float64 input it is a *down*cast: an input near float32's max (3.4e38 is a perfectly
    /// ordinary float64) overflows to inf and the result comes back NaN. Ask for the precise path
    /// only when the input is actually narrower than float32.
    pub fn softmax_axis(
        &mut self,
        a: mlxsys::mlx_array,
        axis: i32,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let precise = self.dtype_of(a) != mlxsys::mlx_dtype__MLX_FLOAT64;
        let mut res = Array::new();
        let mut raw = res.as_raw();
        let rc = unsafe { mlxsys::mlx_softmax_axis(&mut raw, a, axis, precise, self.stream) };
        res = Array::from_raw(raw);
        if rc != 0 {
            return Err("mlx_softmax_axis failed".to_string());
        }
        Ok(self.keep(res))
    }

    // ---- extra op helpers shared by the signal/random/recurrent/ssm/misc/controlflow ops ---------

    /// `a * b` (elementwise, with MLX broadcast).
    pub fn mul(
        &mut self,
        a: mlxsys::mlx_array,
        b: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.binary(mlxsys::mlx_multiply, a, b)
    }

    /// `a + b`.
    pub fn add(
        &mut self,
        a: mlxsys::mlx_array,
        b: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.binary(mlxsys::mlx_add, a, b)
    }

    /// `a - b`.
    pub fn sub(
        &mut self,
        a: mlxsys::mlx_array,
        b: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.binary(mlxsys::mlx_subtract, a, b)
    }

    /// `a @ b` (matmul).
    pub fn matmul(
        &mut self,
        a: mlxsys::mlx_array,
        b: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.emit(|res, s| unsafe { mlxsys::mlx_matmul(res, a, b, s) })
    }

    /// Concatenate two arrays along `axis`.
    pub fn concat2(
        &mut self,
        a: mlxsys::mlx_array,
        b: mlxsys::mlx_array,
        axis: i32,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let mut vec = VectorArray::new();
        vec.append(a);
        vec.append(b);
        self.emit(|res, s| unsafe { mlxsys::mlx_concatenate_axis(res, vec.as_raw(), axis, s) })
    }

    /// Contiguous strided slice with unit stride (`start`/`stop` per axis).
    pub fn slice(
        &mut self,
        a: mlxsys::mlx_array,
        start: &[i32],
        stop: &[i32],
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let stride = vec![1i32; start.len()];
        self.emit(|res, s| unsafe {
            mlxsys::mlx_slice(
                res,
                a,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                stride.as_ptr(),
                stride.len(),
                s,
            )
        })
    }

    /// `expand_dims(a, axis)`.
    pub fn expand_dims(
        &mut self,
        a: mlxsys::mlx_array,
        axis: i32,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.emit(|res, s| unsafe { mlxsys::mlx_expand_dims(res, a, axis, s) })
    }

    /// `arange(start, stop, step)` of the given dtype.
    pub fn arange(
        &mut self,
        start: f64,
        stop: f64,
        step: f64,
        dtype: mlxsys::mlx_dtype,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.emit(|res, s| unsafe { mlxsys::mlx_arange(res, start, stop, step, dtype, s) })
    }

    /// Elementwise `a <= b` (broadcasting), producing a bool array.
    pub fn less_equal(
        &mut self,
        a: mlxsys::mlx_array,
        b: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.binary(mlxsys::mlx_less_equal, a, b)
    }

    /// `where(cond, x, y)` (elementwise select with broadcasting).
    pub fn where_(
        &mut self,
        cond: mlxsys::mlx_array,
        x: mlxsys::mlx_array,
        y: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.emit(|res, s| unsafe { mlxsys::mlx_where(res, cond, x, y, s) })
    }

    /// Functional `slice_update` with a DATA start offset (an int array giving the start index for
    /// each of `axes`; unspecified axes start at 0). Returns the full-shape updated `src`.
    pub fn slice_update_dynamic(
        &mut self,
        src: mlxsys::mlx_array,
        update: mlxsys::mlx_array,
        start: mlxsys::mlx_array,
        axes: &[i32],
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.emit(|res, s| unsafe {
            mlxsys::mlx_slice_update_dynamic(res, src, update, start, axes.as_ptr(), axes.len(), s)
        })
    }

    /// `squeeze(a, axis)`.
    pub fn squeeze(
        &mut self,
        a: mlxsys::mlx_array,
        axis: i32,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.emit(|res, s| unsafe { mlxsys::mlx_squeeze_axis(res, a, axis, s) })
    }

    /// Stack a list of same-shaped arrays along a new `axis`.
    pub fn stack(
        &mut self,
        parts: &[mlxsys::mlx_array],
        axis: i32,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let mut vec = VectorArray::new();
        for &p in parts {
            vec.append(p);
        }
        self.emit(|res, s| unsafe { mlxsys::mlx_stack_axis(res, vec.as_raw(), axis, s) })
    }

    /// A kept 0-d complex64 scalar array (real, imag).
    pub fn scalar_complex(&mut self, re: f32, im: f32) -> mlxsys::mlx_array {
        self.keep(Array::from_raw(unsafe {
            mlxsys::mlx_array_new_complex(re, im)
        }))
    }

    /// A kept 0-d bool scalar array.
    pub fn scalar_bool(&mut self, v: bool) -> mlxsys::mlx_array {
        self.keep(Array::from_raw(unsafe { mlxsys::mlx_array_new_bool(v) }))
    }

    /// A kept array wrapping host bytes of the given `dtype` and `shape`.
    // builder-style: constructs an mlx_array from host data into the ctx arena.
    #[allow(clippy::wrong_self_convention)]
    pub fn from_host(
        &mut self,
        data: *const c_void,
        shape: &[i32],
        dtype: mlxsys::mlx_dtype,
    ) -> mlxsys::mlx_array {
        self.keep(Array::from_data(data, shape, dtype))
    }

    /// Handle a failed `mlx::eval` / `mlx_async_eval` (either mid-graph or at the boundary):
    /// synchronize or quarantine pinned inputs/handles, then prove stream synchronization before
    /// releasing any caller-owned buffers in `self.unowned_input_arena`.
    pub(crate) fn handle_failed_eval(
        &mut self,
        stream: mlxsys::mlx_stream,
        eval_handles: VectorArray,
        context: &str,
    ) {
        let pinned = std::mem::take(&mut self.input_arena);
        let unowned = std::mem::take(&mut self.unowned_input_arena);
        let sync_ok = if let Some(shadow) = self.shadow {
            shadow.sync_or_quarantine_failed_eval(stream, eval_handles, pinned, Vec::new())
        } else {
            crate::shadow::sync_or_quarantine_unowned_eval(stream, eval_handles, pinned, Vec::new())
        };
        crate::shadow::verify_unowned_sync_or_abort(stream, sync_ok, &unowned, context);
        drop(unowned);
    }

    /// Force `a` contiguous, evaluate it, and return `(kept handle, shape, dtype)` so a handler can
    /// read its host bytes mid-graph (the host-computed ops: Det / NonZero / Unique). The kept handle
    /// stays alive for the rest of the run.
    pub fn contiguous_eval(&mut self, a: mlxsys::mlx_array) -> Result<mlxsys::mlx_array, MlxError> {
        if self.in_general_trace {
            self.capture_deferral = Some(CaptureDeferral::HostData);
            // A host-computed op (Det/NonZero/Unique) needs the input's DATA, but in a general
            // compiled trace the inputs are shapeless tracer placeholders with no data. Fail the
            // trace so `try_compiled_general` falls back to the eager translator (which evals real
            // data). Never eval a tracer here — that would abort inside MLX.
            return Err("MLX: host eval not permitted in general compiled trace".to_string());
        }
        let r = self.contiguous(a)?;
        let mut v = VectorArray::new();
        v.append(r);
        if let Err(err) = mlx::eval(&v) {
            self.handle_failed_eval(self.stream, v, "mid-graph contiguous evaluation");
            return Err(err);
        }
        Ok(r)
    }

    /// Raw host byte pointer of an (evaluated) array — valid until the array is freed.
    pub fn host_ptr(&self, a: mlxsys::mlx_array) -> *const u8 {
        unsafe { mlxsys::mlx_array_data_uint8(a) }
    }

    /// Like [`Self::contiguous_eval`] but permitted inside a general trace. ONLY call when the array
    /// is provably shape-const (a `Shape`/`Size`-derived value or a chain over constants): it has no
    /// tracer dependency, so eval computes a genuine constant rather than aborting on a tracer.
    fn contiguous_eval_const(
        &mut self,
        a: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let r = self.contiguous(a)?;
        let mut v = VectorArray::new();
        v.append(r);
        if let Err(err) = mlx::eval(&v) {
            self.handle_failed_eval(self.stream, v, "mid-graph constant evaluation");
            return Err(err);
        }
        Ok(r)
    }

    /// Read an int64 vector honoring the ref's SOURCE. Constant initializers / subgraph boundary
    /// inputs are read from host bytes (cheap). A dynamic intermediate is materialized by a mid-graph
    /// eval — permitted inside a general trace ONLY when the ref is `shape_const` (no tracer
    /// dependency); a data-dependent runtime value in a general trace fails so the plan falls back to
    /// eager (where real data exists).
    pub fn read_ints_eval(&mut self, r: &TensorRef) -> Result<Vec<i64>, MlxError> {
        if !matches!(r.source, Src::Intermediate) {
            return self.read_ints(r);
        }
        if self.in_general_trace && !r.shape_const {
            self.capture_deferral = Some(CaptureDeferral::HostData);
            return Err(
                "MLX: data-dependent runtime shape cannot be read in a general trace".to_string(),
            );
        }
        if let Some(values) = self.host_i64.get(&r.name) {
            return Ok(values.clone());
        }
        let a = self.resolve(r)?;
        if r.shape_const && self.host_shape_ops_enabled() && self.size_of(a) <= 64 {
            return self.with_shape_stream(|ctx| ctx.read_ints_array(a));
        }
        self.read_ints_array(a)
    }

    fn read_ints_array(&mut self, a: mlxsys::mlx_array) -> Result<Vec<i64>, MlxError> {
        let a = self.astype(a, mlxsys::mlx_dtype__MLX_INT64)?;
        let a = self.contiguous_eval_const(a)?;
        let n = self.size_of(a);
        if n == 0 {
            return Ok(Vec::new());
        }
        let p = unsafe { mlxsys::mlx_array_data_int64(a) };
        if p.is_null() {
            return Ok(Vec::new());
        }
        Ok(unsafe { std::slice::from_raw_parts(p, n) }.to_vec())
    }

    /// Evaluate a 0-d/1-element integer array and read its scalar value host-side (int32 or int64).
    /// Used by the eager GQA path to recover `total_sequence_length` (an in-graph scalar) so the
    /// valid-past length becomes a known integer for static slice bounds. This forces a small
    /// mid-graph eval, mirroring the host-computed ops (Det/NonZero/Unique via `contiguous_eval`).
    pub fn read_scalar_i64(&mut self, a: mlxsys::mlx_array) -> Result<i64, MlxError> {
        let dt = self.dtype_of(a);
        let a = if dt == mlxsys::mlx_dtype__MLX_INT64 {
            a
        } else {
            self.astype(a, mlxsys::mlx_dtype__MLX_INT64)?
        };
        let a = self.contiguous_eval(a)?;
        let mut v: i64 = 0;
        let rc = unsafe { mlxsys::mlx_array_item_int64(&mut v, a) };
        if rc != 0 {
            return Err("mlx_array_item_int64 failed".to_string());
        }
        Ok(v)
    }

    /// In-place KV write: functional `slice_update` of `update` into `src` over `[start, stop)`
    /// (unit stride). Returns the full-shape updated buffer (the untouched region carries `src`'s
    /// data through), matching the runtime's fixed-capacity shared KV buffer contract.
    pub fn slice_update(
        &mut self,
        src: mlxsys::mlx_array,
        update: mlxsys::mlx_array,
        start: &[i32],
        stop: &[i32],
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let strides = vec![1i32; start.len()];
        self.emit(|res, s| unsafe {
            mlxsys::mlx_slice_update(
                res,
                src,
                update,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                s,
            )
        })
    }

    pub(crate) fn run_empty_scan_template(
        &mut self,
        body: &SubgraphDesc,
        inputs: &[mlxsys::mlx_array],
    ) -> Result<Vec<mlxsys::mlx_array>, MlxError> {
        let previous = std::mem::replace(&mut self.empty_scan_template, true);
        let result = self.run_subgraph(body, inputs);
        self.empty_scan_template = previous;
        result
    }

    /// Translate a control-flow body subgraph inline: bind its formal inputs to `inputs` (positional),
    /// dispatch every body node through the registry (implicit inputs fall through to the enclosing
    /// env), collect + return the arrays bound to the body's formal outputs, then restore the env.
    /// Faithful port of the C++ `TranslationContext::RunSubgraph`.
    pub fn run_subgraph(
        &mut self,
        sg: &SubgraphDesc,
        inputs: &[mlxsys::mlx_array],
    ) -> Result<Vec<mlxsys::mlx_array>, MlxError> {
        if inputs.len() != sg.input_names.len() {
            return Err(format!(
                "MLX RunSubgraph: input arity mismatch for body '{}'",
                sg.attr_name
            ));
        }
        // Names this body binds (formal inputs + every produced output); snapshot shadowed outer ones.
        let mut body_names: std::collections::HashSet<String> = std::collections::HashSet::new();
        for nm in &sg.input_names {
            if !nm.is_empty() {
                body_names.insert(nm.clone());
            }
        }
        for node in &sg.nodes {
            for o in &node.outputs {
                if !o.name.is_empty() {
                    body_names.insert(o.name.clone());
                }
            }
        }
        let mut saved: HashMap<String, mlxsys::mlx_array> = HashMap::new();
        for nm in &body_names {
            if let Some(&a) = self.env.get(nm) {
                saved.insert(nm.clone(), a);
            }
        }
        // Formal inputs shadow outer bindings and must not inherit frozen or host-int64 provenance.
        let mut saved_frozen = HashMap::new();
        let mut saved_host_i64 = HashMap::new();
        for name in &body_names {
            if let Some(key) = self.frozen_views.remove(name) {
                saved_frozen.insert(name.clone(), key);
            }
            if let Some(values) = self.host_i64.remove(name) {
                saved_host_i64.insert(name.clone(), values);
            }
        }
        // Bind formal inputs, then translate the body in topological order.
        for (i, nm) in sg.input_names.iter().enumerate() {
            if !nm.is_empty() {
                self.env.insert(nm.clone(), inputs[i]);
            }
        }
        self.subgraph_depth += 1;
        let body_result = (|| -> Result<Vec<mlxsys::mlx_array>, MlxError> {
            for node in &sg.nodes {
                crate::registry::translate(self, node)?;
            }
            // Collect the body's formal outputs (before restoring the env).
            let mut outs = Vec::with_capacity(sg.output_names.len());
            for on in &sg.output_names {
                match self.env.get(on) {
                    Some(&a) => outs.push(a),
                    None => {
                        return Err(format!(
                            "MLX RunSubgraph: body '{}' did not produce output {on}",
                            sg.attr_name
                        ));
                    }
                }
            }
            Ok(outs)
        })();
        self.subgraph_depth -= 1;
        // Restore the enclosing scope (even if a body node returned an error).
        for nm in &body_names {
            self.env.remove(nm);
            self.frozen_views.remove(nm);
            self.host_i64.remove(nm);
        }
        self.frozen_views.extend(saved_frozen);
        self.host_i64.extend(saved_host_i64);
        for (k, v) in saved {
            self.env.insert(k, v);
        }
        body_result
    }

    // ---- compiled decode support ---------------------------------------------------------------

    /// True while translating inside the compiled-decode closure trace (see [`Self::rope_dynamic`]).
    #[inline]
    pub fn rope_dynamic(&self) -> bool {
        self.rope_dynamic
    }

    /// True when the compiled-decode trace is for a fixed-capacity shared KV buffer session.
    #[inline]
    pub fn shared_kv(&self) -> bool {
        self.shared_kv
    }

    /// Register a shared-buffer KV `present` output for delta copy-out. `offset`/`count` are the new
    /// K/V rows written this step (axis 2 of `[B,kv,cap,hd]`) and `past_ctx_index` is the ctx index
    /// of the matching `past` input (whose buffer `present` should alias). In the EAGER path this
    /// records the live per-run delta (including the `past` pointer) consumed by `copy_out`. In the
    /// COMPILED trace (`rope_dynamic`) `offset` is still the capacity placeholder, so we only remember
    /// `(name, past_ctx_index)` on the plan; the real per-token offset/count/pointer are supplied at
    /// apply time by `try_compiled_decode`. `full_len` is the ORT capacity when the MLX present
    /// holds only the valid prefix (0 when it already has the full capacity).
    pub fn record_kv_present(
        &mut self,
        out_name: &str,
        offset: i64,
        count: i64,
        past_ctx_index: usize,
        full_len: i64,
    ) {
        if self.rope_dynamic {
            if !self.compiled_kv_present.iter().any(|(n, _)| n == out_name) {
                self.compiled_kv_present
                    .push((out_name.to_string(), past_ctx_index));
            }
        } else {
            let alias_ptr = self
                .read_ctx_input(past_ctx_index)
                .map(|(p, _, _)| p as usize)
                .unwrap_or(0);
            self.kv_deltas.insert(
                out_name.to_string(),
                DeltaWrite {
                    axis: 2,
                    offset,
                    count,
                    alias_ptr,
                    full_len,
                },
            );
        }
    }

    /// The live `[1]` int32 `valid_past` array seeded into the compiled shared-buffer trace (see
    /// [`GQA_VALID_PAST_KEY`]). `None` outside the compiled shared-buffer path.
    #[inline]
    pub fn shared_valid_past(&self) -> Option<mlxsys::mlx_array> {
        self.env.get(GQA_VALID_PAST_KEY).copied()
    }

    /// Put this context into the compiled-decode/prefill TRACE mode (`rope_dynamic = true`), recording
    /// whether the session drives a shared KV buffer. Used by the unified core while building the
    /// closure body (replaces the old decode-only `new_trace`). `shape_keyed` marks a prefill trace
    /// (static shapes for the key); `valid_past` is the static valid-past for that key (only used when
    /// `shape_keyed` is set, to statically narrow the shared-buffer attention to the valid prefix).
    pub(crate) fn set_compiled_trace(
        &mut self,
        shared_kv: bool,
        shape_keyed: bool,
        valid_past: i32,
    ) {
        self.rope_dynamic = true;
        self.shared_kv = shared_kv;
        self.compiled_shape_keyed = shape_keyed;
        self.compiled_valid_past = valid_past;
    }

    /// True while translating inside a SHAPE-KEYED compiled (prefill) trace — the shared-buffer
    /// attention can be statically narrowed to the valid prefix. Only meaningful with `rope_dynamic`.
    #[inline]
    pub fn compiled_shape_keyed(&self) -> bool {
        self.compiled_shape_keyed
    }

    /// The static `valid_past` for a shape-keyed compiled (prefill) trace (see `compiled_shape_keyed`).
    #[inline]
    pub fn compiled_valid_past(&self) -> i32 {
        self.compiled_valid_past
    }

    /// Mark this context as a GENERAL compiled-subgraph trace (see [`Self::in_general_trace`]).
    pub(crate) fn capture_deferral(&self) -> Option<CaptureDeferral> {
        self.capture_deferral
    }

    pub(crate) fn set_general_trace(&mut self) {
        self.in_general_trace = true;
    }

    /// Record whether this translation is happening inside a `ShapeMode::ShapeKeyed` compiled
    /// subgraph (`general` or `prefill`) as opposed to a `Shapeless` (decode) one or plain eager
    /// translation. Call once, right after `TranslationContext::new`, from the closure's
    /// `CompiledConfig::shape_mode` (see [`Self::shape_keyed_compile`]).
    pub(crate) fn set_shape_keyed_compile(&mut self, shape_keyed: bool) {
        self.in_compiled_trace = true;
        self.shape_keyed_compile = shape_keyed;
    }

    /// True while translating inside ANY shape-keyed compiled subgraph (general or prefill) — i.e. a
    /// multi-token, matrix-matrix compiled pass, never decode. See the field doc for the distinction
    /// from [`Self::compiled_shape_keyed`] (which is additionally scoped to the RoPE-as-data
    /// shared-buffer narrowing feature).
    #[inline]
    pub fn shape_keyed_compile(&self) -> bool {
        self.shape_keyed_compile
    }

    /// True while tracing the shape-polymorphic token-at-a-time decode closure.
    #[inline]
    pub fn shapeless_compile(&self) -> bool {
        self.in_compiled_trace && !self.shape_keyed_compile
    }

    pub(crate) fn native_attention_decode(&self) -> bool {
        self.plan.native_attention_decode
    }

    /// See [`Plan::narrow_shared_kv`].
    pub(crate) fn narrow_shared_kv(&self) -> bool {
        self.plan.narrow_shared_kv
    }

    pub(crate) fn is_capturing(&self) -> bool {
        self.in_general_trace || self.in_compiled_trace || self.rope_dynamic
    }

    /// Take the shared-buffer KV `present` outputs discovered during the compiled trace, handing them
    /// to the core so it can store them on the traced `CompiledSubgraph` slot. Leaves the list empty.
    pub(crate) fn take_compiled_kv_present(&mut self) -> Vec<(String, usize)> {
        std::mem::take(&mut self.compiled_kv_present)
    }

    pub(crate) fn guard_compiled_workspace(&mut self, partial: mlxsys::mlx_array) {
        self.compiled_workspace_guards.push(partial);
    }

    pub(crate) fn compiled_workspace_guard_count(&self) -> usize {
        self.compiled_workspace_guards.len()
    }

    /// Seed an env binding (the compiled-closure placeholders: dynamic ctx inputs + pre-sliced RoPE
    /// rows). `raw` is a borrowed handle owned by the trace arena.
    pub(crate) fn seed(&mut self, name: String, raw: mlxsys::mlx_array) {
        self.frozen_views.remove(&name);
        self.host_i64.remove(&name);
        self.env.insert(name, raw);
    }

    /// The raw handle bound to `name` in the env, if any (compiled-closure output collection).
    pub(crate) fn env_get(&self, name: &str) -> Option<mlxsys::mlx_array> {
        self.env.get(name).copied()
    }

    /// Translate every node into MLX ops (no eval) and return the cast external boundary outputs as
    /// a fresh vector — the body of a compiled closure trace (decode, prefill, or general). Unlike
    /// [`Self::execute`] this does NOT eval or copy out; the compiled closure defers evaluation to the
    /// single per-step eval. When `contiguous` is set each boundary output is additionally
    /// materialised to row-major contiguous (mirroring [`Self::finish_boundary`]) so a general
    /// static-shape copy-out is a straight typed memcpy; the RoPE/KV paths leave it unset to mirror
    /// the decode trace exactly.
    pub(crate) fn run_trace(
        &mut self,
        ext_outputs: &[OutRef],
        contiguous: bool,
    ) -> Result<VectorArray, MlxError> {
        self.translate_plan_nodes()?;
        // Cast each boundary output to its ORT output dtype so the per-step copy-out is a straight
        // typed memcpy (mirrors `finish_boundary`), and append in the fixed closure output order.
        let mut res = VectorArray::new();
        for o in ext_outputs {
            let a = self
                .env_get(&o.name)
                .ok_or_else(|| format!("MLX: compiled trace missing output {}", o.name))?;
            let casted = if self.direct_written_outputs.contains_key(&o.name) {
                a
            } else {
                let casted = self.boundary_array(o, a)?;
                if contiguous {
                    self.contiguous(casted)?
                } else {
                    casted
                }
            };
            res.append(casted);
        }
        for &partial in &self.compiled_workspace_guards {
            res.append(partial);
        }
        Ok(res)
    }

    /// Only emit operations. Internal region boundaries do not cast, make
    /// contiguous, publish device tensors, evaluate, or copy to ORT.
    pub(crate) fn run_array_trace(&mut self, outputs: &[String]) -> Result<VectorArray, MlxError> {
        self.translate_plan_nodes()?;
        let mut arrays = VectorArray::new();
        for name in outputs {
            arrays.append(
                self.env_get(name).ok_or_else(|| {
                    format!("MLX region trace did not produce live output {name}")
                })?,
            );
        }
        // Keep the existing guard protocol observable. The initial regional
        // adapter declines before publication if any guard is emitted.
        for &guard in &self.compiled_workspace_guards {
            arrays.append(guard);
        }
        Ok(arrays)
    }

    fn translate_plan_nodes(&mut self) -> Result<(), MlxError> {
        let nodes = std::mem::take(&mut self.plan.nodes);
        let result = self.translate_nodes(&nodes);
        self.plan.nodes = nodes;
        result
    }

    pub(crate) fn translate_nodes(&mut self, nodes: &[NodeDesc]) -> Result<(), MlxError> {
        // Partial-slice callers (e.g. `Schedule::execute`, region traces, and subgraphs) only
        // pass a sub-range of the partition, so intra-slice liveness pruning would drop
        // intermediates consumed by later regions or external outputs produced earlier.
        self.translate_nodes_with_streaming(nodes, false)
    }

    fn translate_nodes_with_streaming(
        &mut self,
        nodes: &[NodeDesc],
        allow_streaming: bool,
    ) -> Result<(), MlxError> {
        self.translate_nodes_inner(nodes, allow_streaming, self.plan.stream_qmoe_every)
    }

    fn translate_nodes_inner(
        &mut self,
        nodes: &[NodeDesc],
        allow_streaming: bool,
        stream_every: usize,
    ) -> Result<(), MlxError> {
        // Stream during full-partition eager execution (both decode and prefill, never while
        // tracing compiled closures or translating partial slices from `Schedule::execute`) so
        // mid-translation `mlx_async_eval` bounds peak memory and overlaps CPU translation behind
        // GPU work after pruning dead intermediates from `env`, `astype_cache`, and `arena`.
        let total_qmoe = if allow_streaming && !self.is_capturing() && stream_every > 0 {
            nodes.iter().filter(|n| is_qmoe_streaming_node(n)).count()
        } else {
            0
        };
        let stream_enabled = stream_every > 0
            && (total_qmoe > stream_every || (total_qmoe >= stream_every && nodes.len() >= 128));
        let mut qmoe_seen: usize = 0;
        let mut chunk_start: usize = 0;
        let mut scatter_flushed: usize = self.gpu_scatter_roots.len();
        let mut invalidated_direct_ptrs: Vec<(usize, usize)> = Vec::new();

        for (idx, node) in nodes.iter().enumerate() {
            crate::registry::translate(self, node)?;
            if stream_enabled && is_qmoe_streaming_node(node) {
                qmoe_seen += 1;
                let has_remaining_work =
                    qmoe_seen < total_qmoe || (nodes.len() >= 128 && idx + 32 < nodes.len());
                if qmoe_seen.is_multiple_of(stream_every) && has_remaining_work {
                    if let Some(shadow) = self.shadow {
                        for &(dst_ptr, dst_bytes) in self.direct_written_outputs.values() {
                            if dst_ptr != 0
                                && dst_bytes > 0
                                && !invalidated_direct_ptrs.contains(&(dst_ptr, dst_bytes))
                            {
                                shadow.invalidate_overlap(dst_ptr, dst_bytes)?;
                                invalidated_direct_ptrs.push((dst_ptr, dst_bytes));
                            }
                        }
                    }
                    // Compute the live set across the cut FIRST so `chunk_outs` evaluates every
                    // newly produced live tensor crossing the boundary (including QMoE outputs,
                    // external outputs, and fan-in / skip-branch intermediates consumed later),
                    // preventing unevaluated branches from pinning dead ancestors across cuts.
                    fn collect_live_node_deps<'b>(
                        nodes: &'b [NodeDesc],
                        live: &mut HashSet<&'b str>,
                        data_live: &mut HashSet<&'b str>,
                    ) {
                        for rem in nodes {
                            let metadata_only = matches!(rem.domain.as_str(), "" | "ai.onnx")
                                && matches!(rem.op_type.as_str(), "Shape" | "Size")
                                && rem.packed_weight.is_none()
                                && rem.qdq.is_none()
                                && rem.lut4.is_none();
                            rem.visit_runtime_dependencies(&mut |dep| {
                                if !dep.name.is_empty() {
                                    live.insert(dep.name.as_str());
                                    if !metadata_only {
                                        data_live.insert(dep.name.as_str());
                                    }
                                }
                            });
                            for sg in &rem.subgraphs {
                                for out_name in &sg.output_names {
                                    if !out_name.is_empty() {
                                        live.insert(out_name.as_str());
                                        data_live.insert(out_name.as_str());
                                    }
                                }
                                collect_live_node_deps(&sg.nodes, live, data_live);
                            }
                        }
                    }
                    let mut live_names: HashSet<&str> = HashSet::new();
                    let mut data_live_names: HashSet<&str> = HashSet::new();
                    collect_live_node_deps(
                        &nodes[idx + 1..],
                        &mut live_names,
                        &mut data_live_names,
                    );
                    for prev in &nodes[..=idx] {
                        for o in &prev.outputs {
                            if o.external && !self.patched_alias_outputs.contains(&o.name) {
                                live_names.insert(o.name.as_str());
                                data_live_names.insert(o.name.as_str());
                            }
                        }
                    }
                    let mut chunk_outs = VectorArray::new();
                    let mut chunk_out_ptrs: HashSet<usize> = HashSet::new();
                    for prev in &nodes[chunk_start..=idx] {
                        for o in &prev.outputs {
                            if data_live_names.contains(o.name.as_str())
                                && let Some(&a) = self.env.get(&o.name)
                                && chunk_out_ptrs.insert(a.ctx as usize)
                            {
                                chunk_outs.append(a);
                            }
                        }
                    }
                    let has_new_scatters = scatter_flushed < self.gpu_scatter_roots.len();
                    for root in &self.gpu_scatter_roots[scatter_flushed..] {
                        if chunk_out_ptrs.insert(root.ctx as usize) {
                            chunk_outs.append(*root);
                        }
                    }
                    scatter_flushed = self.gpu_scatter_roots.len();
                    chunk_start = idx + 1;
                    // Prune dead intermediates from `env`, `astype_cache`, and `arena` BEFORE
                    // submitting `mlx_async_eval` so MLX can immediately recycle GPU memory as
                    // each chunk completes instead of pinning every intermediate until the end
                    // of the partition.
                    self.env
                        .retain(|name, _| live_names.contains(name.as_str()));
                    self.astype_cache.clear();
                    let mut live_ptrs: HashSet<usize> = HashSet::with_capacity(
                        self.env.len()
                            + self.temporary_arrays.len()
                            + self.input_writebacks.len()
                            + self.gpu_scatter_roots.len()
                            + self.compiled_workspace_guards.len(),
                    );
                    for &arr in self.env.values() {
                        live_ptrs.insert(arr.ctx as usize);
                    }
                    for &arr in self.temporary_arrays.values() {
                        live_ptrs.insert(arr.ctx as usize);
                    }
                    for wb in &self.input_writebacks {
                        live_ptrs.insert(wb.array.ctx as usize);
                    }
                    for &root in &self.gpu_scatter_roots {
                        live_ptrs.insert(root.ctx as usize);
                    }
                    for &guard in &self.compiled_workspace_guards {
                        live_ptrs.insert(guard.ctx as usize);
                    }
                    self.arena
                        .retain(|arr| live_ptrs.contains(&(arr.as_raw().ctx as usize)));
                    if chunk_outs.size() > 0 {
                        if !self.direct_written_outputs.is_empty() || has_new_scatters {
                            self.outputs_mutated = true;
                        }
                        let status = unsafe { mlxsys::mlx_async_eval(chunk_outs.as_raw()) };
                        if status != 0 {
                            let mut failed = self.take_in_flight_async_eval_roots();
                            for i in 0..chunk_outs.size() {
                                failed.append(chunk_outs.get(i).as_raw());
                            }
                            self.handle_failed_eval(
                                self.stream,
                                failed,
                                "intra-partition asynchronous evaluation",
                            );
                            return Err(
                                "MLX: intra-partition asynchronous evaluation failed".into()
                            );
                        }
                        self.async_eval_flush_count += 1;
                        // Enqueue the new chunk first so GPU stays overlapped with zero bubble,
                        // then retire any previously in-flight batch so at most one chunk stays
                        // pinned in `async_eval_batches` and completed intermediates are freed
                        // promptly during long prefills.
                        let prior_batches = std::mem::take(&mut self.async_eval_batches);
                        self.has_in_flight_async_eval = true;
                        self.async_eval_batches.push(chunk_outs);
                        self.retire_prior_async_eval_batches(prior_batches, mlx::eval)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn retire_prior_async_eval_batches<F>(
        &mut self,
        prior_batches: Vec<VectorArray>,
        mut eval_batch: F,
    ) -> Result<(), MlxError>
    where
        F: FnMut(&VectorArray) -> Result<(), MlxError>,
    {
        let mut prior_iter = prior_batches.into_iter();
        while let Some(prev_batch) = prior_iter.next() {
            if eval_batch(&prev_batch).is_err() {
                let mut failed = VectorArray::new();
                for i in 0..prev_batch.size() {
                    failed.append(prev_batch.get(i).as_raw());
                }
                for rem in prior_iter {
                    for i in 0..rem.size() {
                        failed.append(rem.get(i).as_raw());
                    }
                }
                let active = self.take_in_flight_async_eval_roots();
                for i in 0..active.size() {
                    failed.append(active.get(i).as_raw());
                }
                self.handle_failed_eval(
                    self.stream,
                    failed,
                    "intra-partition asynchronous evaluation retirement",
                );
                return Err(
                    "MLX: intra-partition asynchronous evaluation retirement failed".into(),
                );
            }
        }
        Ok(())
    }

    fn take_in_flight_async_eval_roots(&mut self) -> VectorArray {
        self.has_in_flight_async_eval = false;
        let mut combined = VectorArray::new();
        for batch in self.async_eval_batches.drain(..) {
            for i in 0..batch.size() {
                combined.append(batch.get(i).as_raw());
            }
        }
        combined
    }

    pub(crate) fn region_call_context(
        &self,
    ) -> (
        *const ort::OrtApi,
        *mut ort::OrtKernelContext,
        mlxsys::mlx_stream,
        &crate::resources::OperationResources,
        Option<&crate::shadow::ShadowPipeline>,
    ) {
        (
            self.ort_api,
            self.kctx,
            self.stream,
            self.resources,
            self.shadow,
        )
    }

    /// The pre-sliced full-width cos/sin RoPE row placeholder for `cache_name`, reshaped to
    /// `[1,1,S,2*half]` for broadcast over `[B,H,S,2*half]`. Compiled-decode trace only.
    pub fn rope_row_full(
        &mut self,
        cache_name: &str,
        seq: i32,
        half: i32,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let key = rope_row_key(cache_name);
        let row = self
            .env
            .get(&key)
            .copied()
            .ok_or_else(|| format!("MLX: missing RoPE row placeholder for {cache_name}"))?;
        self.reshape(row, &[1, 1, seq, 2 * half])
    }

    /// Constant `[hd,hd]` matrix `M` such that `x @ M == rotate_half(x)` for non-interleaved RoPE,
    /// i.e. `rotate_half([x1,x2]) = [-x2, x1]` with `half = hd/2`. Built once (fp32) and cached on the
    /// plan. Lets the compiled decode graph do rotate-half with a matmul instead of a Slice (which
    /// shapeless `mlx_compile` cannot shape-infer). The caller casts it to the operand dtype.
    pub fn rotate_half_matrix(
        &mut self,
        hd: i32,
        half: i32,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let key = format!("__rope_rotate_half_{hd}");
        self.build_cached(key, crate::resources::Class::Session, |_| {
            let n = (hd as usize) * (hd as usize);
            let mut m = vec![0.0f32; n];
            for i in 0..(half as usize) {
                let hd_u = hd as usize;
                let half_u = half as usize;
                m[(i + half_u) * hd_u + i] = -1.0; // col i (<half) picks -x[i+half]
                m[i * hd_u + (i + half_u)] = 1.0; // col i+half picks  x[i]
            }
            let shp = [hd, hd];
            let arr = Array::from_data(
                m.as_ptr() as *const c_void,
                &shp,
                mlxsys::mlx_dtype__MLX_FLOAT32,
            );
            Ok(arr)
        })
    }

    pub(crate) fn fast_topk_disabled(&self) -> bool {
        self.plan.fast_topk_disabled
    }

    pub(crate) fn mark_used_fast_topk(&mut self) {
        self.used_fast_topk = true;
    }

    pub(crate) fn used_fast_topk(&self) -> bool {
        self.used_fast_topk
    }

    /// Translate every node, cast+collect boundary outputs, one `mlx_eval`, copy each output back
    /// across the ORT boundary. Faithful port of `ExecuteEager`.
    pub fn execute(&mut self) -> Result<(), MlxError> {
        let result = self.execute_once(true);
        if result.is_err()
            && self.used_fast_topk
            && !self.plan.fast_topk_disabled
            && !self.outputs_mutated
            && !self
                .shadow
                .is_some_and(crate::shadow::ShadowPipeline::is_quarantined)
        {
            self.plan.fast_topk_disabled = true;
            self.plan.regional = None;
            let mut retry = TranslationContext::new(
                self.plan,
                self.ort_api,
                self.kctx,
                self.stream,
                self.resources,
            );
            if let Some(shadow) = self.shadow {
                retry = retry.with_shadow(shadow);
            }
            return retry.execute_once(false);
        }
        result
    }

    fn execute_once(&mut self, allow_regional: bool) -> Result<(), MlxError> {
        let nodes = std::mem::take(&mut self.plan.nodes);
        // Prefer full-partition QMoE streaming over regional schedule execution whenever eager
        // execution runs on a QMoE-streaming partition (for example, when a prefill-compiled plan
        // falls back to eager on 1-token decode).
        let will_stream_qmoe =
            nodes_will_stream_qmoe(&nodes, self.plan.stream_qmoe_every, is_qmoe_streaming_node);
        // Detach the schedule while its independent templates may trace. No
        // callback reaches this ParentPlan or borrows this TranslationContext.
        let mut schedule = if allow_regional && !will_stream_qmoe {
            self.plan.regional.take()
        } else {
            None
        };
        let tr = crate::trace::tracer();
        let mut result = {
            let _phase = tr.phase("translate");
            if let Some(schedule) = &mut schedule {
                schedule.execute(self, &nodes)
            } else {
                self.translate_nodes_with_streaming(&nodes, true)
            }
        };
        if let Some(schedule) = schedule {
            self.plan.regional = Some(schedule);
        }
        if result.is_ok() {
            result = self.finish_boundary(&nodes);
        }
        if result.is_err() && self.has_in_flight_async_eval {
            let pending = self.take_in_flight_async_eval_roots();
            self.handle_failed_eval(
                self.stream,
                pending,
                "post-async-eval error synchronization",
            );
        }
        // Restore the plan's node list (we only borrowed it).
        self.plan.nodes = nodes;
        result
    }

    fn finish_boundary(&mut self, nodes: &[NodeDesc]) -> Result<(), MlxError> {
        // Collect boundary outputs, cast each to its ORT output dtype BEFORE eval so copy-out is a
        // straight typed memcpy, then eval the whole graph in one shot.
        let mut outs = VectorArray::new();
        let mut ext: Vec<OutRef> = Vec::new();
        for node in nodes {
            for o in &node.outputs {
                if o.external
                    && !self.patched_alias_outputs.contains(&o.name)
                    && let Some(&a) = self.env.get(&o.name)
                {
                    let casted = if self.direct_written_outputs.contains_key(&o.name) {
                        a
                    } else {
                        let casted = self.boundary_array(o, a)?;
                        // Materialise to row-major contiguous HERE (once, at the boundary) so the
                        // flat copy_out memcpy is valid. Intermediate view ops (transpose/slice/
                        // expand/split) therefore stay zero-copy strided views that MLX folds into
                        // consuming kernels; only actual subgraph outputs pay a contiguous copy.
                        self.contiguous(casted)?
                    };
                    outs.append(casted);
                    ext.push(o.clone());
                }
            }
        }
        let mut writebacks = Vec::with_capacity(self.input_writebacks.len());
        for writeback in self.input_writebacks.drain(..) {
            let index = outs.size();
            outs.append(writeback.array);
            writebacks.push((writeback.destination, index, writeback.copies));
        }
        let mut scatter_outs = VectorArray::new();
        for root in self.gpu_scatter_roots.drain(..) {
            scatter_outs.append(root);
        }
        // VectorArray owns references to every boundary root, whose lazy graphs keep their
        // dependencies alive. Per-node handles must not pin every intermediate allocation
        // after its final consumer has executed (notably large unpacked lookup matrices).
        self.env.clear();
        self.astype_cache.clear();
        self.temporary_arrays.clear();
        self.frozen_views.clear();
        self.input_writebacks.clear();
        self.arena.clear();
        let mut device_outputs = !ext.is_empty()
            && writebacks.is_empty()
            && scatter_outs.size() == 0
            && self.direct_written_outputs.is_empty()
            && !self.borrowed_runtime_inputs;
        if device_outputs {
            for (index, output) in ext.iter().enumerate() {
                let array = outs.get(index);
                let published = publish_device_output(self.ort_api, self.kctx, output, &array)?;
                if published {
                    self.outputs_mutated = true;
                }
                device_outputs &= published;
            }
        }
        let tr = crate::trace::tracer();
        // A captured boundary must finish before its guard stops Metal capture.
        let capture = tr.begin_gpu_capture();
        if device_outputs {
            if let Some(shadow) = self.shadow {
                shadow.release_all_consumed_inputs(
                    self.ort_api,
                    self.kctx,
                    self.plan,
                    &self.consumed_shadow_ctx_indices,
                    &mut self.consumed_shadow_tokens,
                );
            }
            if capture.is_some() {
                if self.has_in_flight_async_eval {
                    let prior = self.take_in_flight_async_eval_roots();
                    for i in 0..prior.size() {
                        outs.append(prior.get(i).as_raw());
                    }
                }
                let _eval = tr.eval_region();
                if let Err(err) = mlx::eval(&outs) {
                    self.handle_failed_eval(self.stream, outs, "captured device evaluation");
                    return Err(err);
                }
                return Ok(());
            }
            let result = unsafe { mlxsys::mlx_async_eval(outs.as_raw()) };
            if result != 0 {
                if self.has_in_flight_async_eval {
                    let prior = self.take_in_flight_async_eval_roots();
                    for i in 0..prior.size() {
                        outs.append(prior.get(i).as_raw());
                    }
                }
                self.handle_failed_eval(self.stream, outs, "asynchronous device evaluation");
                return Err(
                    "MLX: asynchronous device output evaluation failed; inspect GPU availability"
                        .into(),
                );
            }
            return Ok(());
        }
        // Async cross-subgraph shadow pipeline fast path: pure inter-subgraph float intermediates
        // execute asynchronously on GPU while root graph outputs and non-shadowable intermediates
        // are copied to their ORT host buffers before Compute returns.
        let has_kv_prefix_delta = ext.iter().enumerate().any(|(index, o)| {
            self.kv_deltas.get(&o.name).is_some_and(|d| {
                let shape = outs.get(index).shape();
                d.axis < shape.len() && d.full_len > shape[d.axis]
            })
        });
        let all_patched_gpu_scattered = self
            .patched_alias_outputs
            .iter()
            .all(|name| self.gpu_scattered_outputs.contains(name));
        if let Some(shadow) = self.shadow
            && self.can_shadow_emit_inputs()
            && self.unowned_input_arena.is_empty()
            && capture.is_none()
            && writebacks.is_empty()
            && self.patched_alias_outputs.is_empty()
            && self.direct_written_outputs.is_empty()
            && scatter_outs.size() == 0
            && !ext.is_empty()
            && !has_kv_prefix_delta
            && !self.used_fast_topk
        {
            self.outputs_mutated = true;
            let ext_outputs: Vec<OutRef> = ext.iter().map(|o| (*o).clone()).collect();
            let deltas: Vec<Option<DeltaWrite>> = ext
                .iter()
                .map(|o| self.kv_deltas.get(&o.name).copied())
                .collect();
            let pinned = std::mem::take(&mut self.input_arena);
            let consumed = std::mem::take(&mut self.consumed_shadow_tokens);
            shadow.emit_outputs(
                self.ort_api,
                self.kctx,
                self.plan,
                self.stream,
                &ext_outputs,
                &outs,
                &deltas,
                pinned,
                Vec::new(),
                consumed,
                &self.consumed_shadow_ctx_indices,
            )?;
            return Ok(());
        }
        let mut eval_outs = VectorArray::new();
        for i in 0..outs.size() {
            eval_outs.append(outs.get(i).as_raw());
        }
        for i in 0..scatter_outs.size() {
            eval_outs.append(scatter_outs.get(i).as_raw());
        }
        // Invalidate/materialize any overlapping shadow entries BEFORE launching GPU kernels that
        // write directly into ORT output buffers; doing so after `mlx::eval` would allow a
        // partial-overlap materialization or pending async batch to overwrite fresh GPU bytes.
        if let Some(shadow) = self.shadow {
            for &(dst_ptr, dst_bytes) in self.direct_written_outputs.values() {
                if dst_ptr != 0 && dst_bytes > 0 {
                    shadow.invalidate_overlap(dst_ptr, dst_bytes)?;
                }
            }
        }
        if self.has_in_flight_async_eval {
            let prior = self.take_in_flight_async_eval_roots();
            for i in 0..prior.size() {
                eval_outs.append(prior.get(i).as_raw());
            }
        }
        // The single synchronous `mlx_eval` boundary: with tracing on this is wrapped
        // in the `mlx.eval` (cat "gpu") span, whose CPU wall time is the GPU-inclusive
        // time of the whole fused subgraph (MLX blocks here until the GPU work lands).
        // Sample GPU-memory counters just before and after so the curve shows the eval.
        tr.sample_gpu_counters();
        let eval_t0 = if tr.active() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        if scatter_outs.size() > 0 {
            self.outputs_mutated = true;
        }
        {
            let _eval = tr.eval_region();
            if let Err(err) = mlx::eval(&eval_outs) {
                self.handle_failed_eval(self.stream, eval_outs, "synchronous evaluation");
                return Err(err);
            }
        }
        if let Some(t0) = eval_t0 {
            // Timing attribution: the synchronous GPU-inclusive eval phase (summary).
            tr.record_phase("eval", t0.elapsed());
        }
        tr.sample_gpu_counters();
        if !ext.is_empty() || !writebacks.is_empty() {
            self.outputs_mutated = true;
        }
        // For `PagedAttention` plans, KV caches stay zero-copy outside `ShadowPipeline` during
        // `mlx::eval`. Once evaluation and any in-place GPU KV scatter have completed, publish
        // MLX-owned outputs (e.g. `attn_out`) into `ShadowPipeline` so the next partition avoids
        // a GPU->host->GPU round-trip without ever placing unowned borrows into `ShadowPipeline`.
        let outs_disjoint_from_unowned = outputs_disjoint_from_unowned(
            &outs,
            ext.len(),
            &self.unowned_borrowed_ranges,
            self.unowned_borrow_unknown_len,
        );
        if let Some(shadow) = self.shadow
            && shadow.is_run_active()
            && self.plan.uses_synchronous_zero_copy_inputs()
            && !self.plan.requires_cpu_stream
            && !self.plan.narrow_shared_kv
            && capture.is_none()
            && writebacks.is_empty()
            && all_patched_gpu_scattered
            && !ext.is_empty()
            && !has_kv_prefix_delta
            && outs_disjoint_from_unowned
        {
            // All published outputs are verified disjoint from borrowed inputs; release synchronous
            // input wrappers before emitting outputs to `ShadowPipeline`.
            self.unowned_input_arena.clear();
            self.input_arena.clear();
            let mut filtered_ext: Vec<OutRef> = Vec::with_capacity(ext.len());
            let mut filtered_outs = VectorArray::new();
            let mut filtered_deltas: Vec<Option<DeltaWrite>> = Vec::with_capacity(ext.len());
            for (index, o) in ext.iter().enumerate() {
                if self.direct_written_outputs.contains_key(&o.name) {
                    continue;
                }
                filtered_ext.push(o.clone());
                filtered_outs.append(outs.get(index).as_raw());
                filtered_deltas.push(self.kv_deltas.get(&o.name).copied());
            }
            let mut consumed = std::mem::take(&mut self.consumed_shadow_tokens);
            if !filtered_ext.is_empty() {
                shadow.emit_outputs(
                    self.ort_api,
                    self.kctx,
                    self.plan,
                    self.stream,
                    &filtered_ext,
                    &filtered_outs,
                    &filtered_deltas,
                    Vec::new(),
                    Vec::new(),
                    consumed,
                    &self.consumed_shadow_ctx_indices,
                )?;
            } else {
                shadow.release_all_consumed_inputs(
                    self.ort_api,
                    self.kctx,
                    self.plan,
                    &self.consumed_shadow_ctx_indices,
                    &mut consumed,
                );
            }
            return Ok(());
        }
        let mut copy_batch = PendingCopyBatch::new();
        for (index, o) in ext.iter().enumerate() {
            if self.direct_written_outputs.contains_key(&o.name) {
                continue;
            }
            let a = outs.get(index);
            let delta = self.kv_deltas.get(&o.name).copied();
            let retain_src =
                self.must_own_unregistered_inputs() && self.unowned_input_arena.is_empty();
            copy_batch.push_or_copy(
                self.ort_api,
                self.kctx,
                o,
                a.as_raw(),
                delta,
                self.stream,
                self.shadow,
                retain_src,
            )?;
        }
        copy_batch.finish();
        for (dst, index, copies) in writebacks {
            let raw_arr = outs.get(index);
            let contig = crate::shadow::ensure_row_contiguous_array(
                &raw_arr,
                Some(self.stream),
                self.shadow,
                self.must_own_unregistered_inputs() && self.unowned_input_arena.is_empty(),
            )?;
            let arr = contig.as_ref().unwrap_or(&raw_arr);
            let started = tr.active().then(std::time::Instant::now);
            let mut bytes = 0;
            for (range, offset) in copies {
                if let Some(shadow) = self.shadow {
                    shadow.invalidate_overlap((dst as usize).wrapping_add(offset), range.len())?;
                }
                bytes += range.len();
                unsafe {
                    std::ptr::copy(
                        arr.data_bytes().add(range.start),
                        (dst as *mut u8).add(offset),
                        range.len(),
                    );
                }
            }
            if let Some(started) = started {
                tr.record_copyout(true, bytes as u64, started.elapsed());
            }
        }
        // Release consumed input shadow tokens AFTER copy_out and writebacks so any delta/prefix
        // materialization of a single-consumer shadowed `past` buffer still sees the entry live.
        if let Some(shadow) = self.shadow {
            shadow.release_all_consumed_inputs(
                self.ort_api,
                self.kctx,
                self.plan,
                &self.consumed_shadow_ctx_indices,
                &mut self.consumed_shadow_tokens,
            );
        }
        Ok(())
    }
}

fn checked_tensor_storage_bytes(
    shape: &[i64],
    dtype: ort::ONNXTensorElementDataType,
) -> Option<usize> {
    let count = shape.iter().try_fold(1usize, |acc, &d| {
        usize::try_from(d).ok().and_then(|dim| acc.checked_mul(dim))
    })?;
    onnx_runtime_ir::DataType::from_onnx(dtype as i32)?.checked_storage_bytes(count)
}

pub(crate) fn checked_i32_tensor_storage_bytes(shape: &[i32], dtype: u32) -> Option<usize> {
    let count = shape.iter().try_fold(1usize, |acc, &d| {
        usize::try_from(d).ok().and_then(|dim| acc.checked_mul(dim))
    })?;
    onnx_runtime_ir::DataType::from_onnx(dtype as i32)?.checked_storage_bytes(count)
}

/// Read a ctx input's `(data ptr, shape, dtype)` directly from the kernel context (no
/// `TranslationContext` needed — used by the compiled-decode path).
pub(crate) fn ort_status(
    api: &ort::OrtApi,
    status: *mut ort::OrtStatus,
    operation: &str,
) -> Result<(), MlxError> {
    if status.is_null() {
        return Ok(());
    }
    unsafe {
        let detail = std::ffi::CStr::from_ptr((api.GetErrorMessage.unwrap())(status))
            .to_string_lossy()
            .into_owned();
        (api.ReleaseStatus.unwrap())(status);
        Err(format!("MLX: {operation} failed: {detail}"))
    }
}

pub(crate) fn read_ort_tensor_metadata(
    api: &ort::OrtApi,
    value: *const ort::OrtValue,
) -> Result<(Vec<i64>, ort::ONNXTensorElementDataType), MlxError> {
    unsafe {
        let mut info = std::ptr::null_mut();
        let result = ort_status(
            api,
            (api.GetTensorTypeAndShape.unwrap())(value, &mut info),
            "GetTensorTypeAndShape",
        )
        .and_then(|()| {
            if info.is_null() {
                return Err("MLX: ORT returned null tensor metadata".into());
            }
            let mut rank = 0;
            ort_status(
                api,
                (api.GetDimensionsCount.unwrap())(info, &mut rank),
                "GetDimensionsCount",
            )?;
            let mut shape = vec![0; rank];
            ort_status(
                api,
                (api.GetDimensions.unwrap())(info, shape.as_mut_ptr(), rank),
                "GetDimensions",
            )?;
            let mut dtype = 0;
            ort_status(
                api,
                (api.GetTensorElementType.unwrap())(info, &mut dtype),
                "GetTensorElementType",
            )?;
            Ok((shape, dtype))
        });
        if !info.is_null() {
            (api.ReleaseTensorTypeAndShapeInfo.unwrap())(info);
        }
        result
    }
}

fn read_ort_tensor_raw(
    api: &ort::OrtApi,
    value: *const ort::OrtValue,
) -> Result<(*const c_void, Vec<i64>, ort::ONNXTensorElementDataType), MlxError> {
    let (shape, dtype) = read_ort_tensor_metadata(api, value)?;
    if let Some(data) = crate::device::host_data(api, value)? {
        return Ok((data, shape, dtype));
    }
    let mut data = std::ptr::null();
    ort_status(
        api,
        unsafe { (api.GetTensorData.unwrap())(value, &mut data) },
        "GetTensorData",
    )?;
    if !shape.contains(&0) && data.is_null() {
        return Err("MLX: ORT returned null data for a nonempty tensor".into());
    }
    Ok((data, shape, dtype))
}

pub(crate) fn read_ctx_input_value(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    index: usize,
) -> Result<*const ort::OrtValue, MlxError> {
    unsafe {
        let api = &*ort_api;
        let mut val: *const ort::OrtValue = std::ptr::null();
        ort_status(
            api,
            (api.KernelContext_GetInput.unwrap())(kctx, index, &mut val),
            "KernelContext_GetInput",
        )?;
        if val.is_null() {
            return Err(format!(
                "MLX: KernelContext_GetInput({index}) returned no value"
            ));
        }
        Ok(val)
    }
}

pub(crate) fn read_ctx_input_metadata(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    index: usize,
) -> Result<(Vec<i64>, ort::ONNXTensorElementDataType), MlxError> {
    let value = read_ctx_input_value(ort_api, kctx, index)?;
    read_ort_tensor_metadata(unsafe { &*ort_api }, value)
}

pub(crate) fn publish_device_output(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    output: &OutRef,
    array: &Array,
) -> Result<bool, MlxError> {
    if !crate::device::enabled() {
        return Ok(false);
    }
    let api = unsafe { &*ort_api };
    let shape = array.shape();
    let mut value = std::ptr::null_mut();
    ort_status(
        api,
        unsafe {
            (api.KernelContext_GetOutput.unwrap())(
                kctx,
                output.ctx_index,
                shape.as_ptr(),
                shape.len(),
                &mut value,
            )
        },
        "KernelContext_GetOutput for device tensor",
    )?;
    if value.is_null() {
        return Err("MLX: ORT returned no requested device output; check output bindings".into());
    }
    crate::device::assign(api, value, array)
}

pub(crate) fn read_ctx_input_raw(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    index: usize,
) -> Result<(*const c_void, Vec<i64>, ort::ONNXTensorElementDataType), MlxError> {
    let value = read_ctx_input_value(ort_api, kctx, index)?;
    read_ort_tensor_raw(unsafe { &*ort_api }, value)
}

/// Allocate the ORT output tensor matching `arr`'s shape and return its mutable host pointer,
/// shape, and byte length without evaluating `arr` or copying data yet.
pub(crate) fn prepare_ort_output_buffer(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    o: &OutRef,
    arr: &Array,
) -> Result<(*mut c_void, Vec<i64>, usize), MlxError> {
    let shape = arr.shape();
    let count: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|dim| acc.checked_mul(dim))
        })
        .ok_or_else(|| {
            format!(
                "MLX: output {} shape {shape:?} overflows element count",
                o.name
            )
        })?;
    let byte_len = count.checked_mul(arr.itemsize()).ok_or_else(|| {
        format!(
            "MLX: output {} shape {shape:?} overflows byte length",
            o.name
        )
    })?;
    unsafe {
        let api = &*ort_api;
        let mut out: *mut ort::OrtValue = std::ptr::null_mut();
        ort_status(
            api,
            (api.KernelContext_GetOutput.unwrap())(
                kctx,
                o.ctx_index,
                shape.as_ptr(),
                shape.len(),
                &mut out,
            ),
            "KernelContext_GetOutput",
        )?;
        if out.is_null() {
            return Err(format!(
                "MLX: KernelContext_GetOutput({}) returned null",
                o.ctx_index
            ));
        }
        let mut dst: *mut c_void = std::ptr::null_mut();
        ort_status(
            api,
            (api.GetTensorMutableData.unwrap())(out, &mut dst),
            "GetTensorMutableData",
        )?;
        if byte_len > 0 && dst.is_null() {
            return Err(format!(
                "MLX: GetTensorMutableData({}) returned null for {byte_len}-byte output",
                o.ctx_index
            ));
        }
        Ok((dst, shape, byte_len))
    }
}

#[derive(Clone, Copy)]
struct CopyJob {
    src: usize,
    dst: usize,
    len: usize,
}

fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    a_len > 0
        && b_len > 0
        && a_start < b_start.saturating_add(b_len)
        && b_start < a_start.saturating_add(a_len)
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
    fn dispatch_apply_f(
        iterations: usize,
        queue: *mut c_void,
        context: *mut c_void,
        work: unsafe extern "C" fn(*mut c_void, usize),
    );
}

#[cfg(target_os = "macos")]
unsafe extern "C" fn copy_job_worker(ctx: *mut c_void, idx: usize) {
    let job = unsafe { *(ctx as *const CopyJob).add(idx) };
    unsafe {
        std::ptr::copy_nonoverlapping(job.src as *const u8, job.dst as *mut u8, job.len);
    }
}

/// Parallelizes disjoint contiguous output copies on unified memory when total volume is large
/// enough to saturate multiple performance cores (e.g. 48x FP32 SSM states = ~151 MiB per step).
pub(crate) struct PendingCopyBatch {
    jobs: Vec<CopyJob>,
    kept_contigs: Vec<Array>,
    total_bytes: usize,
}

impl PendingCopyBatch {
    pub(crate) fn new() -> Self {
        Self {
            jobs: Vec::new(),
            kept_contigs: Vec::new(),
            total_bytes: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_or_copy(
        &mut self,
        ort_api: *const ort::OrtApi,
        kctx: *mut ort::OrtKernelContext,
        o: &OutRef,
        a: mlxsys::mlx_array,
        delta: Option<DeltaWrite>,
        stream: mlxsys::mlx_stream,
        shadow: Option<&crate::shadow::ShadowPipeline>,
        retain_src: bool,
    ) -> Result<(), MlxError> {
        let raw_arr = std::mem::ManuallyDrop::new(Array::from_raw(a));
        let shape = raw_arr.shape();
        let count: usize = shape.iter().map(|&d| d as usize).product();
        let itemsize = raw_arr.itemsize();
        let prefix = delta.filter(|d| d.axis < shape.len() && d.full_len > shape[d.axis]);
        if let Some(d) = prefix {
            self.finish();
            let contig = crate::shadow::ensure_row_contiguous_array(
                &raw_arr,
                Some(stream),
                shadow,
                retain_src,
            )?;
            let arr: &Array = contig.as_ref().unwrap_or(&raw_arr);
            return copy_out_kv_prefix(ort_api, kctx, o, arr, &shape, d, shadow);
        }
        if publish_device_output(ort_api, kctx, o, &raw_arr)? {
            return Ok(());
        }
        let contig =
            crate::shadow::ensure_row_contiguous_array(&raw_arr, Some(stream), shadow, retain_src)?;
        let arr: &Array = contig.as_ref().unwrap_or(&raw_arr);
        unsafe {
            let api = &*ort_api;
            let mut out: *mut ort::OrtValue = std::ptr::null_mut();
            let st = (api.KernelContext_GetOutput.unwrap())(
                kctx,
                o.ctx_index,
                shape.as_ptr(),
                shape.len(),
                &mut out,
            );
            if !st.is_null() || out.is_null() {
                return Err(format!(
                    "MLX: KernelContext_GetOutput({}) failed",
                    o.ctx_index
                ));
            }
            let mut dst: *mut c_void = std::ptr::null_mut();
            (api.GetTensorMutableData.unwrap())(out, &mut dst);
            let src = arr.data_bytes();
            if src.is_null() || dst.is_null() {
                return Ok(());
            }
            let total_bytes = count.saturating_mul(itemsize);
            let is_in_place_delta = delta.is_some_and(|d| {
                d.count > 0
                    && d.axis < shape.len()
                    && d.alias_ptr != 0
                    && d.alias_ptr == dst as usize
            });
            if let Some(shadow) = shadow
                && total_bytes > 0
            {
                if is_in_place_delta {
                    shadow.materialize_if_present(dst as usize, total_bytes)?;
                } else {
                    shadow.invalidate_overlap(dst as usize, total_bytes)?;
                }
            }
            if src == dst as *const u8 {
                let tr = crate::trace::tracer();
                if tr.active() {
                    tr.record_copyout(false, 0, std::time::Duration::ZERO);
                }
                return Ok(());
            }
            if is_in_place_delta {
                self.finish();
                let d = delta.unwrap();
                let tr = crate::trace::tracer();
                let t0 = tr.active().then(std::time::Instant::now);
                let axis_len = shape[d.axis].max(0) as usize;
                let offset = d.offset.max(0) as usize;
                let n_rows = (d.count as usize).min(axis_len.saturating_sub(offset));
                if n_rows == 0 {
                    return Ok(());
                }
                let outer: usize = shape[..d.axis]
                    .iter()
                    .map(|&x| x as usize)
                    .product::<usize>()
                    .max(1);
                let inner: usize = shape[d.axis + 1..]
                    .iter()
                    .map(|&x| x as usize)
                    .product::<usize>()
                    .max(1);
                let run = n_rows * inner * itemsize;
                let stride = axis_len * inner * itemsize;
                let start = offset * inner * itemsize;
                for o_idx in 0..outer {
                    let byte_off = o_idx * stride + start;
                    std::ptr::copy_nonoverlapping(
                        src.add(byte_off),
                        (dst as *mut u8).add(byte_off),
                        run,
                    );
                }
                if let Some(t0) = t0 {
                    tr.record_copyout(true, (outer * run) as u64, t0.elapsed());
                }
                return Ok(());
            }
            if total_bytes == 0 {
                return Ok(());
            }
            let src_addr = src as usize;
            let dst_addr = dst as usize;
            let disjoint = !ranges_overlap(src_addr, total_bytes, dst_addr, total_bytes)
                && self.jobs.iter().all(|prev| {
                    !ranges_overlap(dst_addr, total_bytes, prev.dst, prev.len)
                        && !ranges_overlap(dst_addr, total_bytes, prev.src, prev.len)
                        && !ranges_overlap(src_addr, total_bytes, prev.dst, prev.len)
                });
            if disjoint {
                if let Some(c) = contig {
                    self.kept_contigs.push(c);
                }
                self.jobs.push(CopyJob {
                    src: src_addr,
                    dst: dst_addr,
                    len: total_bytes,
                });
                self.total_bytes = self.total_bytes.saturating_add(total_bytes);
            } else {
                self.finish();
                let tr = crate::trace::tracer();
                let t0 = tr.active().then(std::time::Instant::now);
                std::ptr::copy(src, dst as *mut u8, total_bytes);
                if let Some(t0) = t0 {
                    tr.record_copyout(false, total_bytes as u64, t0.elapsed());
                }
            }
        }
        Ok(())
    }

    pub(crate) fn finish(&mut self) {
        if self.jobs.is_empty() {
            self.kept_contigs.clear();
            self.total_bytes = 0;
            return;
        }
        let tr = crate::trace::tracer();
        let t0 = tr.active().then(std::time::Instant::now);
        execute_copy_jobs(&self.jobs, self.total_bytes);
        if let Some(t0) = t0 {
            tr.record_copyout(false, self.total_bytes as u64, t0.elapsed());
        }
        self.jobs.clear();
        self.kept_contigs.clear();
        self.total_bytes = 0;
    }
}

impl Drop for PendingCopyBatch {
    fn drop(&mut self) {
        self.finish();
    }
}

fn execute_copy_jobs(jobs: &[CopyJob], total_bytes: usize) {
    const PARALLEL_THRESHOLD: usize = 2 * 1024 * 1024;
    const CHUNK_BYTES: usize = 2 * 1024 * 1024;

    #[cfg(target_os = "macos")]
    if total_bytes >= PARALLEL_THRESHOLD {
        let mut chunks: Vec<CopyJob> = Vec::with_capacity(jobs.len());
        for &job in jobs {
            if job.len <= CHUNK_BYTES {
                chunks.push(job);
            } else {
                let mut off = 0usize;
                while off < job.len {
                    let take = CHUNK_BYTES.min(job.len - off);
                    chunks.push(CopyJob {
                        src: job.src + off,
                        dst: job.dst + off,
                        len: take,
                    });
                    off += take;
                }
            }
        }
        if chunks.len() >= 2 {
            // QOS_CLASS_USER_INTERACTIVE (0x21) targets performance cores for low-latency copy-out.
            unsafe {
                let queue = dispatch_get_global_queue(0x21, 0);
                dispatch_apply_f(
                    chunks.len(),
                    queue,
                    chunks.as_ptr() as *mut c_void,
                    copy_job_worker,
                );
            }
            return;
        }
    }

    let _ = (PARALLEL_THRESHOLD, CHUNK_BYTES, total_bytes);
    for &job in jobs {
        unsafe {
            std::ptr::copy_nonoverlapping(job.src as *const u8, job.dst as *mut u8, job.len);
        }
    }
}

/// Copy out a shared-buffer K/V `present` whose MLX result holds only the valid prefix
/// `[0, prefix)` of the `[.., full_len, ..]` ORT output. The new rows `[offset, offset+count)` are
/// written into the output; when ORT did not alias `present` to `past`, the remaining rows are first
/// copied from `past` (`alias_ptr`), which has the output's full geometry.
fn copy_out_kv_prefix(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    o: &OutRef,
    arr: &Array,
    shape: &[i64],
    d: DeltaWrite,
    shadow: Option<&crate::shadow::ShadowPipeline>,
) -> Result<(), MlxError> {
    let prefix = shape[d.axis] as usize;
    let full = d.full_len as usize;
    let mut out_shape = shape.to_vec();
    out_shape[d.axis] = d.full_len;
    let outer: usize = shape[..d.axis].iter().map(|&x| x as usize).product();
    let inner: usize = shape[d.axis + 1..].iter().map(|&x| x as usize).product();
    let itemsize = arr.itemsize();
    let rows = d.count.max(0) as usize;
    if d.alias_ptr == 0 || d.offset < 0 || rows > prefix || d.offset as usize + rows > full {
        return Err(format!(
            "MLX: K/V present {} holds {prefix} of {full} rows but its past buffer is unavailable or {rows} rows at offset {} do not fit; set ONNXRUNTIME_EP_MLX_NO_KV_PREFIX=1 to copy full caches",
            o.name, d.offset
        ));
    }
    unsafe {
        let api = &*ort_api;
        let mut out: *mut ort::OrtValue = std::ptr::null_mut();
        let st = (api.KernelContext_GetOutput.unwrap())(
            kctx,
            o.ctx_index,
            out_shape.as_ptr(),
            out_shape.len(),
            &mut out,
        );
        if !st.is_null() || out.is_null() {
            return Err(format!(
                "MLX: KernelContext_GetOutput({}) failed for K/V present {} with shape {out_shape:?}",
                o.ctx_index, o.name
            ));
        }
        let mut dst: *mut c_void = std::ptr::null_mut();
        (api.GetTensorMutableData.unwrap())(out, &mut dst);
        let mut src = arr.data_bytes();
        if src.is_null() || dst.is_null() {
            return Ok(());
        }
        let full_len = outer * full * inner * itemsize;
        if let Some(shadow) = shadow
            && full_len > 0
        {
            if d.alias_ptr == dst as usize {
                shadow.materialize_if_present(dst as usize, full_len)?;
            } else {
                shadow.invalidate_overlap(dst as usize, full_len)?;
                shadow.materialize_if_present(d.alias_ptr, full_len)?;
            }
        }
        let tr = crate::trace::tracer();
        let t0 = tr.active().then(std::time::Instant::now);
        // The result may borrow input storage that overlaps the output or past buffer; snapshot it
        // before any output write so the new rows survive.
        let src_len = outer * prefix * inner * itemsize;
        let overlaps =
            |base: usize| (src as usize) < base + full_len && base < src as usize + src_len;
        let snapshot;
        if overlaps(dst as usize) || overlaps(d.alias_ptr) {
            snapshot = std::slice::from_raw_parts(src, src_len).to_vec();
            src = snapshot.as_ptr();
        }
        let mut moved = 0usize;
        if d.alias_ptr != dst as usize {
            moved = outer * full * inner * itemsize;
            std::ptr::copy(d.alias_ptr as *const u8, dst as *mut u8, moved);
        }
        let offset = d.offset as usize;
        // The new rows end the MLX result in both the valid-prefix and new-rows-only layouts.
        let src_row = prefix - rows;
        let run = rows * inner * itemsize;
        for slab in 0..outer {
            std::ptr::copy_nonoverlapping(
                src.add((slab * prefix + src_row) * inner * itemsize),
                (dst as *mut u8).add((slab * full + offset) * inner * itemsize),
                run,
            );
        }
        moved += outer * run;
        if let Some(t0) = t0 {
            tr.record_copyout(d.alias_ptr == dst as usize, moved as u64, t0.elapsed());
        }
    }
    Ok(())
}

fn input_writeback_ranges(
    shape: &[i64],
    itemsize: usize,
    axis: usize,
    rows: &[usize],
) -> Result<Vec<std::ops::Range<usize>>, MlxError> {
    let invalid = || {
        format!(
            "MLX: input writeback rows exceed shape {shape:?} at axis {axis} with {itemsize}-byte elements; check cache geometry and slot mapping"
        )
    };
    if axis >= shape.len() || itemsize == 0 {
        return Err(invalid());
    }
    let dims = shape
        .iter()
        .map(|&dim| usize::try_from(dim).map_err(|_| invalid()))
        .collect::<Result<Vec<_>, _>>()?;
    let row_count = dims[..=axis]
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .ok_or_else(invalid)?;
    let row_bytes = dims[axis + 1..]
        .iter()
        .try_fold(itemsize, |n, &dim| n.checked_mul(dim))
        .ok_or_else(invalid)?;
    row_count.checked_mul(row_bytes).ok_or_else(invalid)?;
    let mut rows = rows.to_vec();
    rows.sort_unstable();
    rows.dedup();
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    for row in rows {
        if row >= row_count {
            return Err(invalid());
        }
        if row_bytes == 0 {
            continue;
        }
        let start = row * row_bytes;
        let end = start + row_bytes;
        if let Some(last) = ranges.last_mut()
            && last.end == start
        {
            last.end = end;
        } else {
            ranges.push(start..end);
        }
    }
    Ok(ranges)
}

pub(crate) fn outputs_disjoint_from_unowned(
    outs: &VectorArray,
    ext_len: usize,
    unowned_borrowed_ranges: &[(usize, usize)],
    unowned_borrow_unknown_len: bool,
) -> bool {
    if unowned_borrow_unknown_len {
        return false;
    }
    (0..ext_len).all(|index| {
        let arr = outs.get(index);
        let mut available = false;
        if unsafe { mlxsys::_mlx_array_is_available(&mut available, arr.as_raw()) } != 0
            || !available
        {
            return false;
        }
        let arr_ptr = arr.data_bytes() as usize;
        let arr_bytes = arr.size().saturating_mul(arr.itemsize());
        arr_ptr == 0
            || !unowned_borrowed_ranges.iter().any(|&(b_ptr, b_len)| {
                crate::shadow::ranges_overlap(
                    arr_ptr,
                    arr_bytes.max(1),
                    b_ptr,
                    b_len.saturating_add(1),
                )
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_writeback_rows_are_checked_sorted_and_coalesced() {
        let ranges = input_writeback_ranges(&[3, 4, 2, 8], 2, 1, &[9, 2, 1, 2]).unwrap();
        assert_eq!(ranges, vec![32..96, 288..320]);
        assert_eq!(
            input_writeback_ranges(&[2, 3], 4, 0, &[1]).unwrap(),
            vec![12..24]
        );
        assert!(
            input_writeback_ranges(&[3, 4, 2, 8], 2, 1, &[])
                .unwrap()
                .is_empty()
        );
        assert!(input_writeback_ranges(&[3, 4, 2, 8], 2, 1, &[12]).is_err());
        assert!(input_writeback_ranges(&[3, 4], 2, 2, &[0]).is_err());
        assert!(input_writeback_ranges(&[3, -1], 2, 0, &[0]).is_err());
        assert!(input_writeback_ranges(&[i64::MAX, 4], 8, 0, &[0]).is_err());
    }

    fn empty_context(plan: &mut Plan) -> TranslationContext<'_> {
        TranslationContext::new(
            plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            mlxsys::mlx_stream {
                ctx: std::ptr::null_mut(),
            },
            &crate::resources::OperationResources::UNMANAGED,
        )
    }

    #[test]
    fn empty_scan_template_restores_scope_on_success_and_error() {
        let mut plan = Plan::new(vec![]);
        let mut ctx = empty_context(&mut plan);
        let mut body = SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "body".into(),
            input_names: vec![],
            output_names: vec![],
            nodes: vec![],
        };
        assert!(ctx.run_empty_scan_template(&body, &[]).is_ok());
        assert!(!ctx.empty_scan_template());
        body.input_names.push("missing".into());
        assert!(ctx.run_empty_scan_template(&body, &[]).is_err());
        assert!(!ctx.empty_scan_template());
        ctx.empty_scan_template = true;
        assert!(ctx.run_empty_scan_template(&body, &[]).is_err());
        assert!(ctx.empty_scan_template());
        body.input_names.clear();
        assert!(ctx.run_empty_scan_template(&body, &[]).is_ok());
        assert!(ctx.empty_scan_template());
    }

    #[test]
    fn owned_initializer_cache_keys_preserve_storage_identity() {
        let mut first = ctx_input("cos", 0);
        let data = std::sync::Arc::new(crate::host_bytes::HostBytes::from(vec![0u8; 4]));
        first.source = Src::Initializer;
        first.init = Some(InitData {
            data: data.as_ptr().cast(),
            shape: vec![1],
            dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            count: 1,
            owned: Some(data),
        });
        assert_eq!(first.cache_key(), first.clone().cache_key());
        assert_ne!(first.cache_key(), ctx_input("cos", 0).cache_key());
        let mut second = first.clone();
        let data = std::sync::Arc::new(crate::host_bytes::HostBytes::from(vec![0u8; 4]));
        second.init.as_mut().unwrap().data = data.as_ptr().cast();
        second.init.as_mut().unwrap().owned = Some(data);
        assert_ne!(first.cache_key(), second.cache_key());
    }

    fn input(name: &str) -> TensorRef {
        TensorRef {
            name: name.to_string(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        }
    }

    fn ctx_input(name: &str, ctx_index: usize) -> TensorRef {
        TensorRef {
            name: name.to_string(),
            source: Src::CtxInput,
            ctx_index,
            constant: false,
            shape_const: false,
            init: None,
        }
    }

    fn output(name: &str) -> OutRef {
        OutRef {
            name: name.to_string(),
            external: false,
            ctx_index: 0,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        }
    }

    fn node(op_type: &str, inputs: &[&str], output_name: &str) -> NodeDesc {
        let mut node = NodeDesc::new(
            op_type.to_string(),
            String::new(),
            17,
            crate::registry::CompileShapeSafety::Shapeless,
        );
        node.inputs = inputs.iter().map(|name| input(name)).collect();
        node.outputs = vec![output(output_name)];
        node
    }

    fn optimized_whisper_nodes(hidden_size: i64) -> Vec<NodeDesc> {
        let mut nodes = vec![
            node("Add", &["start", "length"], "limit"),
            node("Range", &["start", "limit", "step"], "range"),
            node("Unsqueeze", &["range", "axes"], "positions"),
            node("Concat", &["one", "batch"], "repeats"),
            node("Tile", &["positions", "repeats"], "tiled"),
            node("MultiHeadAttention", &["q", "k", "v"], "attention"),
        ];
        let mut vocab = node("MatMulNBits", &["hidden", "w", "s", "z"], "logits");
        vocab.ints.insert("bits".to_string(), 8);
        vocab.ints.insert("K".to_string(), hidden_size);
        vocab.ints.insert("N".to_string(), 51_865);
        nodes.push(vocab);
        while nodes.len() <= 32 {
            let index = nodes.len();
            nodes.push(node("Add", &["a", "b"], &format!("filler_{index}")));
        }
        nodes
    }

    #[test]
    fn optimized_decoder_position_graph_gets_dedicated_stream() {
        let tiny = Plan::new(optimized_whisper_nodes(384));
        assert!(!tiny.native_attention_decode);
        assert!(tiny.dedicated_decode_stream);

        let base = Plan::new(optimized_whisper_nodes(512));
        assert!(!base.native_attention_decode);
        assert!(base.dedicated_decode_stream);

        let mut ambiguous = optimized_whisper_nodes(384);
        ambiguous.push(node("Range", &["x", "y", "z"], "another_range"));
        assert!(!Plan::new(ambiguous).dedicated_decode_stream);

        let no_attention = optimized_whisper_nodes(384)
            .into_iter()
            .filter(|node| node.op_type != "MultiHeadAttention")
            .collect();
        assert!(!Plan::new(no_attention).dedicated_decode_stream);

        let mut native_attention = optimized_whisper_nodes(384);
        native_attention
            .iter_mut()
            .find(|node| node.op_type == "MultiHeadAttention")
            .unwrap()
            .op_type = "Attention".to_string();
        assert!(Plan::new(native_attention).dedicated_decode_stream);
    }

    #[test]
    fn stable_cross_inputs_require_a_boundary_kv_pair() {
        let mut cross = node("MultiHeadAttention", &["q", "k", "v"], "attention");
        cross.inputs[1] = ctx_input("k", 4);
        cross.inputs[2] = ctx_input("v", 5);
        let mut self_attention = node(
            "MultiHeadAttention",
            &["q", "k", "v", "bias", "mask", "rel", "past_k", "past_v"],
            "self_attention",
        );
        self_attention.inputs[6] = ctx_input("past_k", 6);
        self_attention.inputs[7] = ctx_input("past_v", 7);
        assert_eq!(
            Plan::new(vec![self_attention, cross]).stable_cross_ctx_indices,
            vec![4, 5]
        );

        let mut partial = node("MultiHeadAttention", &["q", "k", "v"], "attention");
        partial.inputs[1] = ctx_input("k", 4);
        assert!(Plan::new(vec![partial]).stable_cross_ctx_indices.is_empty());

        let mut native = node("Attention", &["q", "k", "v"], "attention");
        native.inputs[1] = ctx_input("k", 8);
        native.inputs[2] = ctx_input("v", 9);
        let mut native_self = node(
            "Attention",
            &["q", "k", "v", "mask", "past_k", "past_v"],
            "self_attention",
        );
        native_self.inputs[4] = ctx_input("past_k", 10);
        native_self.inputs[5] = ctx_input("past_v", 11);
        assert_eq!(
            Plan::new(vec![native_self, native]).stable_cross_ctx_indices,
            vec![8, 9]
        );

        let mut contrib = node("Attention", &["q", "w", "bias"], "attention");
        contrib.domain = "com.microsoft".to_string();
        contrib.inputs[1] = ctx_input("w", 8);
        contrib.inputs[2] = ctx_input("bias", 9);
        assert!(Plan::new(vec![contrib]).stable_cross_ctx_indices.is_empty());
    }

    #[test]
    fn active_shadow_run_copies_unregistered_inputs_and_separates_unowned_wrappers() {
        use crate::shadow::{CompiledClusterBoundary, RootGraphProposal, ShadowPipeline};
        use std::collections::{HashMap, HashSet};

        let shadow = ShadowPipeline::new();
        let mut counts = HashMap::new();
        counts.insert("mid".to_string(), 1);
        shadow.record_root_graph(RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 2,
            has_subgraphs: false,
            root_outputs: HashSet::from(["out".to_string()]),
            consumer_cluster_counts: counts,
        });
        let c0_in = HashMap::from([("in".to_string(), 0)]);
        let c0_out = HashMap::from([("mid".to_string(), 0)]);
        let c1_in = HashMap::from([("mid".to_string(), 0)]);
        let c1_out = HashMap::from([("out".to_string(), 0)]);
        shadow.confirm_compiled(
            &[
                CompiledClusterBoundary {
                    ctx_input_names: &c0_in,
                    ctx_output_names: &c0_out,
                    raw_node_count: 1,
                },
                CompiledClusterBoundary {
                    ctx_input_names: &c1_in,
                    ctx_output_names: &c1_out,
                    raw_node_count: 1,
                },
            ],
            false,
        );
        shadow.on_run_start().unwrap();

        // Even if a plan disables shadow emission (e.g. `narrow_shared_kv`), an active shadowed
        // run must copy unregistered host inputs (>4 KiB) into MLX-owned storage (`input_arena`),
        // never borrowing unowned caller pointers into quarantine.
        let large = vec![3.0f32; 4096];
        let mut plan = Plan::new(vec![]);
        plan.narrow_shared_kv = true;
        let mut ctx = empty_context(&mut plan).with_shadow(&shadow);
        let raw = ctx.keep_runtime_input(
            large.as_ptr().cast(),
            &[4096],
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        );
        assert_eq!(ctx.input_arena.len(), 1);
        assert!(ctx.unowned_input_arena.is_empty());
        assert!(!std::ptr::eq(
            unsafe { mlxsys::mlx_array_data_uint8(raw).cast() },
            large.as_ptr()
        ));
        shadow.on_run_end().unwrap();

        // Outside an active shadowed run, any zero-copy `Array::from_data_managed` wrapper is kept
        // in `unowned_input_arena` (never `input_arena`) so quarantine never retains unowned views.
        let mut unshadowed_plan = Plan::new(vec![]);
        let mut unshadowed_ctx = empty_context(&mut unshadowed_plan);
        let raw2 = unshadowed_ctx.keep_runtime_input(
            large.as_ptr().cast(),
            &[4096],
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        );
        let aliased = std::ptr::eq(
            unsafe { mlxsys::mlx_array_data_uint8(raw2).cast() },
            large.as_ptr(),
        );
        if aliased {
            assert!(unshadowed_ctx.input_arena.is_empty());
            assert_eq!(unshadowed_ctx.unowned_input_arena.len(), 1);
        } else {
            assert_eq!(unshadowed_ctx.input_arena.len(), 1);
            assert!(unshadowed_ctx.unowned_input_arena.is_empty());
        }
    }

    #[test]
    fn paged_attention_keeps_large_inputs_zero_copy_when_shadow_is_active() {
        use crate::shadow::{CompiledClusterBoundary, RootGraphProposal, ShadowPipeline};

        let mut plan = Plan::new(vec![node("PagedAttention", &["q", "k", "v"], "out")]);
        assert!(plan.has_paged_attention);

        let shadow = ShadowPipeline::new();
        let mut consumer_cluster_counts = HashMap::new();
        consumer_cluster_counts.insert("h".to_string(), 1);
        shadow.record_root_graph(RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 2,
            has_subgraphs: false,
            root_outputs: ["y".to_string()].into_iter().collect(),
            consumer_cluster_counts,
        });
        let c0_in = HashMap::from([("x".to_string(), 0)]);
        let c0_out = HashMap::from([("h".to_string(), 0)]);
        let c1_in = HashMap::from([("h".to_string(), 0)]);
        let c1_out = HashMap::from([("y".to_string(), 0)]);
        shadow.confirm_compiled(
            &[
                CompiledClusterBoundary {
                    ctx_input_names: &c0_in,
                    ctx_output_names: &c0_out,
                    raw_node_count: 1,
                },
                CompiledClusterBoundary {
                    ctx_input_names: &c1_in,
                    ctx_output_names: &c1_out,
                    raw_node_count: 1,
                },
            ],
            false,
        );
        shadow.on_run_start().unwrap();
        assert!(shadow.is_run_active());

        // Even while cross-partition shadow is active for sibling partitions,
        // a PagedAttention partition executes synchronously and keeps large
        // caller KV cache inputs zero-copy in unowned_input_arena.
        let large = vec![1.0f32; 4096];
        let mut ctx = empty_context(&mut plan).with_shadow(&shadow);
        assert!(!ctx.must_own_unregistered_inputs());
        assert!(!ctx.can_shadow_emit_inputs());
        let raw = ctx.keep_runtime_input(
            large.as_ptr().cast(),
            &[4096],
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        );
        let aliased = std::ptr::eq(
            unsafe { mlxsys::mlx_array_data_uint8(raw).cast() },
            large.as_ptr(),
        );
        if aliased {
            assert!(ctx.input_arena.is_empty());
            assert_eq!(ctx.unowned_input_arena.len(), 1);
        }
        shadow.on_run_end().unwrap();
    }

    #[test]
    fn mid_graph_failed_eval_verifies_unowned_sync_and_drains_arenas() {
        let mut plan = Plan::new(vec![]);
        let large = vec![3.0f32; 4096];
        let gpu = crate::mlx::Stream::new_default_gpu();
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        let raw = ctx.keep_runtime_input(
            large.as_ptr().cast(),
            &[4096],
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        );
        let aliased = std::ptr::eq(
            unsafe { mlxsys::mlx_array_data_uint8(raw).cast() },
            large.as_ptr(),
        );
        let mut eval_handles = VectorArray::new();
        eval_handles.append(raw);
        let stream = ctx.stream;
        if aliased {
            assert_eq!(ctx.unowned_input_arena.len(), 1);
            // Fault-injected sync failure with unowned caller buffers bound must fail the sync check.
            let err = crate::shadow::check_unowned_sync_streams(
                stream,
                false,
                ctx.unowned_input_arena.len(),
                "mid-graph contiguous evaluation",
            )
            .expect_err("failed sync with bound unowned inputs must trigger abort guard");
            assert!(err.contains("mid-graph contiguous evaluation"));
        }
        // Live stream synchronization drains both arenas safely before caller memory drops.
        ctx.handle_failed_eval(stream, eval_handles, "mid-graph contiguous evaluation");
        assert!(ctx.unowned_input_arena.is_empty());
        assert!(ctx.input_arena.is_empty());
        drop(ctx);
        drop(large);
    }

    #[test]
    fn registered_wrap_borrow_blocks_aliased_output_from_skipping_sync() {
        let mut plan = Plan::new(vec![]);
        let gpu = crate::mlx::Stream::new_default_gpu();
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        let backing = vec![7.0f32; 4096];
        let aliased = Array::from_data_managed(
            backing.as_ptr().cast(),
            &[4096],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let owned = Array::from_data(
            backing.as_ptr().cast(),
            &[4096],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let raw = ctx.retain_registered_input_wrap(
            backing.as_ptr().cast(),
            &[4096],
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            aliased.retained().expect("retain aliased"),
        );
        assert_eq!(ctx.unowned_input_arena.len(), 1);

        let mut outs_aliased = VectorArray::new();
        outs_aliased.append(raw);
        assert!(
            !outputs_disjoint_from_unowned(
                &outs_aliased,
                1,
                &ctx.unowned_borrowed_ranges,
                ctx.unowned_borrow_unknown_len,
            ),
            "output aliasing a registered caller-backed wrap must not bypass stream sync"
        );

        let mut outs_owned = VectorArray::new();
        outs_owned.append(owned.as_raw());
        assert!(
            outputs_disjoint_from_unowned(
                &outs_owned,
                1,
                &ctx.unowned_borrowed_ranges,
                ctx.unowned_borrow_unknown_len,
            ),
            "distinct MLX-owned output should remain disjoint from caller-backed wrap"
        );

        // Unrepresentable shape byte length must conservatively force stream sync.
        ctx.retain_registered_input_wrap(
            backing.as_ptr().cast(),
            &[-1],
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            aliased.retained().expect("retain aliased unknown len"),
        );
        assert!(
            !outputs_disjoint_from_unowned(
                &outs_owned,
                1,
                &ctx.unowned_borrowed_ranges,
                ctx.unowned_borrow_unknown_len,
            ),
            "unknown borrow length must conservatively force stream sync"
        );
        drop(outs_aliased);
        drop(outs_owned);
        drop(aliased);
        drop(owned);
        drop(ctx);
        drop(backing);
    }

    #[test]
    fn partial_slice_translate_nodes_preserves_cross_region_intermediates_and_external_outputs() {
        let gpu = crate::mlx::Stream::new_default_gpu();
        let make_nodes = || {
            let mut qmoe = node(
                "QMoE",
                &["x", "router", "fc1w", "fc1s", "", "fc2w", "fc2s"],
                "qmoe_out",
            );
            qmoe.domain = "com.microsoft".into();
            qmoe.inputs[4] = TensorRef::absent();
            qmoe.outputs[0].external = false;
            qmoe.outputs[0].otype =
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
            qmoe.ints.insert("k".into(), 1);
            qmoe.ints.insert("expert_weight_bits".into(), 4);
            qmoe.ints.insert("normalize_routing_weights".into(), 1);
            qmoe.ints.insert("swiglu_fusion".into(), 0);
            qmoe.ints.insert("block_size".into(), 32);
            qmoe.strings.insert("activation_type".into(), "relu".into());

            let mut nodes = Vec::with_capacity(140);
            let mut dead_prod = node("Identity", &["x"], "dead_before_qmoe");
            dead_prod.outputs[0].external = false;
            nodes.push(dead_prod);
            nodes.push(qmoe);
            let mut prev = "qmoe_out".to_string();
            for i in 0..130 {
                let out_name = format!("tail_{i}");
                let mut id = node("Identity", &[&prev], &out_name);
                id.outputs[0].external = i == 129;
                nodes.push(id);
                prev = out_name;
            }
            nodes
        };

        let seed_env = |ctx: &mut TranslationContext<'_>| {
            let x_data = [1.0f32; 32];
            let r_data = [1.0f32, 0.0f32];
            let w_data = vec![0x99u8; 2 * 32 * 16];
            // 0x99 unpacks to +1 per 4-bit weight (symmetric offset 8); scaling by 1/32
            // keeps 20 chained QMoE layers well within finite non-zero FP32 range.
            let mut s_data = Vec::with_capacity(2 * 32);
            s_data.extend(std::iter::repeat_n(1.0f32 / 32.0, 32));
            s_data.extend(std::iter::repeat_n(0.95f32 / 32.0, 32));
            let earlier_ext_data = [42.0f32; 4];
            let cross_region_data = [7.0f32; 4];

            let x = ctx.keep(Array::from_data(
                x_data.as_ptr().cast(),
                &[1, 32],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            ));
            let r = ctx.keep(Array::from_data(
                r_data.as_ptr().cast(),
                &[1, 2],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            ));
            let w = ctx.keep(Array::from_data(
                w_data.as_ptr().cast(),
                &[2, 32, 16],
                mlxsys::mlx_dtype__MLX_UINT8,
            ));
            let s = ctx.keep(Array::from_data(
                s_data.as_ptr().cast(),
                &[2, 32, 1],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            ));
            let earlier_ext = ctx.keep(Array::from_data(
                earlier_ext_data.as_ptr().cast(),
                &[4],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            ));
            let cross_region = ctx.keep(Array::from_data(
                cross_region_data.as_ptr().cast(),
                &[4],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            ));
            ctx.env.insert("x".into(), x);
            ctx.env.insert("router".into(), r);
            ctx.env.insert("fc1w".into(), w);
            ctx.env.insert("fc1s".into(), s);
            ctx.env.insert("fc2w".into(), w);
            ctx.env.insert("fc2s".into(), s);
            ctx.env
                .insert("earlier_region_external".into(), earlier_ext);
            ctx.env
                .insert("later_region_intermediate".into(), cross_region);
        };

        // Partial-slice execution (as called by `Schedule::execute`) must NOT stream/prune,
        // preserving earlier-region external outputs and cross-region intermediates.
        let nodes_partial = make_nodes();
        let mut plan_partial = Plan::new(vec![]);
        let mut ctx_partial = TranslationContext::new(
            &mut plan_partial,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_partial);
        ctx_partial
            .translate_nodes_inner(&nodes_partial, false, 1)
            .expect("partial-slice translation must succeed");
        assert!(
            ctx_partial.env.contains_key("earlier_region_external"),
            "partial-slice translation must preserve external outputs from earlier regions"
        );
        assert!(
            ctx_partial.env.contains_key("later_region_intermediate"),
            "partial-slice translation must preserve intermediates needed by later regions"
        );
        assert!(!ctx_partial.has_in_flight_async_eval);
        drop(ctx_partial);

        // Full-partition streaming (from `execute_eager`) DOES prune dead intermediates
        // while retaining downstream dependencies and external outputs.
        let nodes_full = make_nodes();
        let mut plan_full = Plan::new(vec![]);
        let mut ctx_full = TranslationContext::new(
            &mut plan_full,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_full);
        ctx_full
            .translate_nodes_inner(&nodes_full, true, 1)
            .expect("full-partition streaming translation must succeed");
        assert!(
            !ctx_full.env.contains_key("dead_before_qmoe"),
            "full-partition streaming should prune dead pre-chunk intermediates"
        );
        assert!(
            ctx_full.env.contains_key("tail_129"),
            "full-partition streaming must retain partition external output"
        );
        assert!(ctx_full.has_in_flight_async_eval);
        let pending = ctx_full.take_in_flight_async_eval_roots();
        unsafe { mlxsys::mlx_synchronize(gpu.as_raw()) };
        drop(pending);
        drop(ctx_full);

        let mut metadata_nodes = make_nodes();
        for name in ["shape_only_product", "data_product"] {
            let mut prod = node("MatMul", &["x", "column"], name);
            prod.outputs[0].external = false;
            metadata_nodes.insert(0, prod);
        }
        let mut shape = node("Shape", &["shape_only_product"], "product_shape");
        shape.outputs[0].otype = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        metadata_nodes.push(shape);
        let mut size = node("Size", &["shape_only_product"], "product_size");
        size.outputs[0].otype = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        metadata_nodes.push(size);
        metadata_nodes.push(node("Neg", &["data_product"], "negative_product"));
        let mut plan_metadata = Plan::new(vec![]);
        let mut ctx_metadata = TranslationContext::new(
            &mut plan_metadata,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_metadata);
        let column = ctx_metadata.keep(Array::from_data(
            [2.0f32; 32].as_ptr().cast(),
            &[32, 1],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        ));
        ctx_metadata.env.insert("column".into(), column);
        ctx_metadata
            .translate_nodes_inner(&metadata_nodes, true, 1)
            .unwrap();
        assert_eq!(ctx_metadata.async_eval_flush_count, 1);
        crate::mlx::synchronize(gpu.as_raw()).unwrap();
        let pending = ctx_metadata.take_in_flight_async_eval_roots();
        for (name, expected_available) in [("shape_only_product", false), ("data_product", true)] {
            let mut available = false;
            let value = ctx_metadata.env[name];
            assert_eq!(
                unsafe { mlxsys::_mlx_array_is_available(&mut available, value) },
                0
            );
            assert_eq!(available, expected_available, "{name}");
        }
        let mut outputs = VectorArray::new();
        outputs.append(ctx_metadata.env["product_shape"]);
        outputs.append(ctx_metadata.env["product_size"]);
        outputs.append(ctx_metadata.env["negative_product"]);
        crate::mlx::eval(&outputs).unwrap();
        unsafe {
            let shape = mlxsys::mlx_array_data_int64(ctx_metadata.env["product_shape"]);
            assert_eq!(std::slice::from_raw_parts(shape, 2), &[1, 1]);
            let size = mlxsys::mlx_array_data_int64(ctx_metadata.env["product_size"]);
            assert_eq!(*size, 1);
            let neg = mlxsys::mlx_array_data_float32(ctx_metadata.env["negative_product"]);
            assert_eq!(*neg, -64.0);
        }
        drop(pending);
        drop(ctx_metadata);

        // Default cadence (`stream_qmoe_every() == 20`): 20 QMoE nodes + >32 tail nodes
        // (>= 128 total) triggers a mid-graph flush and matches non-streaming output exactly.
        let make_default_cadence_nodes = |inject_error_after_flush: bool| {
            let mut nodes = Vec::new();
            let mut dead_prod = node("Identity", &["x"], "dead_before_qmoe");
            dead_prod.outputs[0].external = false;
            nodes.push(dead_prod);
            let mut cur = "x".to_string();
            for q in 0..20 {
                let q_out = format!("qmoe_out_{q}");
                let mut qmoe = node(
                    "QMoE",
                    &[&cur, "router", "fc1w", "fc1s", "", "fc2w", "fc2s"],
                    &q_out,
                );
                qmoe.domain = "com.microsoft".into();
                qmoe.inputs[4] = TensorRef::absent();
                qmoe.outputs[0].external = false;
                qmoe.outputs[0].otype =
                    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
                qmoe.ints.insert("k".into(), 1);
                qmoe.ints.insert("expert_weight_bits".into(), 4);
                qmoe.ints.insert("normalize_routing_weights".into(), 1);
                qmoe.ints.insert("swiglu_fusion".into(), 0);
                qmoe.ints.insert("block_size".into(), 32);
                qmoe.strings.insert("activation_type".into(), "relu".into());
                nodes.push(qmoe);
                cur = q_out;
            }
            if inject_error_after_flush {
                nodes.push(node(
                    "UnsupportedOpForStreamingErrorTest",
                    &[&cur],
                    "err_out",
                ));
                cur = "err_out".to_string();
            }
            for i in 0..115 {
                let out_name = format!("tail_{i}");
                let mut id = node("Identity", &[&cur], &out_name);
                id.outputs[0].external = i == 114;
                nodes.push(id);
                cur = out_name;
            }
            nodes
        };

        assert_eq!(parse_stream_qmoe_every(None), 20);
        assert_eq!(parse_stream_qmoe_every(Some("0")), 0);
        assert_eq!(parse_stream_qmoe_every(Some("8")), 8);
        assert_eq!(parse_stream_qmoe_every(Some("invalid")), 20);

        let default_cadence = parse_stream_qmoe_every(None);

        let eval_f32_vec = |arr: mlxsys::mlx_array, stream: mlxsys::mlx_stream| -> Vec<f32> {
            unsafe {
                let mut contiguous = mlxsys::mlx_array_new();
                assert_eq!(
                    mlxsys::mlx_contiguous(&mut contiguous, arr, false, stream),
                    0
                );
                assert_eq!(mlxsys::mlx_array_eval(contiguous), 0);
                let len = mlxsys::mlx_array_size(contiguous);
                let data =
                    std::slice::from_raw_parts(mlxsys::mlx_array_data_float32(contiguous), len)
                        .to_vec();
                mlxsys::mlx_array_free(contiguous);
                data
            }
        };

        let nodes_ref = make_default_cadence_nodes(false);
        let mut plan_ref = Plan::new(vec![]);
        let mut ctx_ref = TranslationContext::new(
            &mut plan_ref,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_ref);
        ctx_ref
            .translate_nodes_inner(&nodes_ref, true, 0)
            .expect("non-streaming reference translation must succeed");
        assert!(!ctx_ref.has_in_flight_async_eval);
        let ref_out = eval_f32_vec(ctx_ref.env["tail_114"], gpu.as_raw());
        drop(ctx_ref);

        let nodes_stream = make_default_cadence_nodes(false);
        let mut plan_stream = Plan::new(vec![]);
        let mut ctx_stream = TranslationContext::new(
            &mut plan_stream,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_stream);
        ctx_stream
            .translate_nodes_inner(&nodes_stream, true, default_cadence)
            .expect("default-cadence streaming translation must succeed");
        assert!(ctx_stream.has_in_flight_async_eval);
        assert!(!ctx_stream.env.contains_key("dead_before_qmoe"));
        let stream_out = eval_f32_vec(ctx_stream.env["tail_114"], gpu.as_raw());
        let pending = ctx_stream.take_in_flight_async_eval_roots();
        unsafe { mlxsys::mlx_synchronize(gpu.as_raw()) };
        drop(pending);
        drop(ctx_stream);
        assert!(
            ref_out.iter().all(|v| v.is_finite() && *v > 0.0),
            "decode reference output must stay finite and non-zero across 20 QMoE layers: {:?}",
            &ref_out[..ref_out.len().min(4)]
        );
        assert_eq!(
            stream_out, ref_out,
            "default-cadence streaming must match non-streaming output bit-for-bit"
        );

        // Multi-flush batch retirement: 4 flushes (`stream_every = 5` across 20 QMoE layers +
        // 115 tail nodes) must retire prior in-flight batches so `async_eval_batches` stays
        // bounded to at most 1 previous chunk while preserving bit-exact finite parity.
        let nodes_multi = make_default_cadence_nodes(false);
        let mut plan_multi = Plan::new(vec![]);
        let mut ctx_multi = TranslationContext::new(
            &mut plan_multi,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_multi);
        ctx_multi
            .translate_nodes_inner(&nodes_multi, true, 5)
            .expect("multi-flush streaming translation must succeed");
        assert_eq!(
            ctx_multi.async_eval_flush_count, 4,
            "expected 4 mid-graph flushes at QMoE 5, 10, 15, and 20"
        );
        assert_eq!(
            ctx_multi.async_eval_batches.len(),
            1,
            "completed async_eval batches must be retired so at most 1 batch stays in flight"
        );
        let multi_out = eval_f32_vec(ctx_multi.env["tail_114"], gpu.as_raw());
        let pending_multi = ctx_multi.take_in_flight_async_eval_roots();
        unsafe { mlxsys::mlx_synchronize(gpu.as_raw()) };
        drop(pending_multi);
        drop(ctx_multi);
        assert_eq!(
            multi_out, ref_out,
            "multi-flush streaming with batch retirement must match non-streaming output"
        );

        // Prefill-sized inputs (T > 16) must also stream and match non-streaming output.
        let seed_prefill_env = |ctx: &mut TranslationContext| {
            let x_data: Vec<f32> = (0..(24 * 32))
                .map(|i| ((i % 7) as f32) * 0.125 + 0.5)
                .collect();
            let mut r_data = Vec::with_capacity(24 * 2);
            for t in 0..24 {
                if t % 2 == 0 {
                    r_data.extend_from_slice(&[1.0f32, 0.0f32]);
                } else {
                    r_data.extend_from_slice(&[0.0f32, 1.0f32]);
                }
            }
            let w_data = vec![0x99u8; 2 * 32 * 16];
            let mut s_data = Vec::with_capacity(2 * 32);
            s_data.extend(std::iter::repeat_n(1.0f32 / 32.0, 32));
            s_data.extend(std::iter::repeat_n(0.95f32 / 32.0, 32));
            let x = ctx.keep(Array::from_data(
                x_data.as_ptr().cast(),
                &[24, 32],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            ));
            let r = ctx.keep(Array::from_data(
                r_data.as_ptr().cast(),
                &[24, 2],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            ));
            let w = ctx.keep(Array::from_data(
                w_data.as_ptr().cast(),
                &[2, 32, 16],
                mlxsys::mlx_dtype__MLX_UINT8,
            ));
            let s = ctx.keep(Array::from_data(
                s_data.as_ptr().cast(),
                &[2, 32, 1],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            ));
            ctx.env.insert("x".into(), x);
            ctx.env.insert("router".into(), r);
            ctx.env.insert("fc1w".into(), w);
            ctx.env.insert("fc1s".into(), s);
            ctx.env.insert("fc2w".into(), w);
            ctx.env.insert("fc2s".into(), s);
        };
        let nodes_pref_ref = make_default_cadence_nodes(false);
        let mut plan_pref_ref = Plan::new(vec![]);
        let mut ctx_pref_ref = TranslationContext::new(
            &mut plan_pref_ref,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_prefill_env(&mut ctx_pref_ref);
        ctx_pref_ref
            .translate_nodes_inner(&nodes_pref_ref, true, 0)
            .expect("non-streaming prefill reference translation must succeed");
        let pref_ref_out = eval_f32_vec(ctx_pref_ref.env["tail_114"], gpu.as_raw());
        drop(ctx_pref_ref);

        let nodes_pref_stream = make_default_cadence_nodes(false);
        let mut plan_pref_stream = Plan::new(vec![]);
        let mut ctx_pref_stream = TranslationContext::new(
            &mut plan_pref_stream,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_prefill_env(&mut ctx_pref_stream);
        ctx_pref_stream
            .translate_nodes_inner(&nodes_pref_stream, true, default_cadence)
            .expect("default-cadence prefill streaming translation must succeed");
        assert!(ctx_pref_stream.has_in_flight_async_eval);
        let pref_stream_out = eval_f32_vec(ctx_pref_stream.env["tail_114"], gpu.as_raw());
        let pending_pref = ctx_pref_stream.take_in_flight_async_eval_roots();
        unsafe { mlxsys::mlx_synchronize(gpu.as_raw()) };
        drop(pending_pref);
        drop(ctx_pref_stream);
        assert!(
            pref_ref_out.iter().all(|v| v.is_finite() && *v > 0.0),
            "prefill T=24 reference output must stay finite and non-zero across 20 QMoE layers"
        );
        assert_ne!(
            pref_ref_out[0], pref_ref_out[32],
            "distinct per-expert scales should produce distinct finite rows across experts"
        );
        assert_eq!(
            pref_stream_out, pref_ref_out,
            "prefill-sized streaming must match non-streaming output bit-for-bit"
        );

        // Structural precondition helpers: post-fusion `nodes_will_stream_qmoe` vs pre-fusion
        // fusion-invariant `unfused_cluster_will_stream_qmoe`.
        let mut short_cluster = vec![false; 127];
        short_cluster[..20].fill(true);
        assert!(!nodes_will_stream_qmoe(&short_cluster, 20, |&is_q| is_q));
        assert!(!unfused_cluster_will_stream_qmoe(
            &short_cluster,
            20,
            |&is_q| is_q
        ));

        let mut late_qmoe_cluster = vec![false; 128];
        late_qmoe_cluster[77..97].fill(true); // 20th QMoE at idx 96: 96 + 32 == 128 (not < 128)
        assert!(!nodes_will_stream_qmoe(&late_qmoe_cluster, 20, |&is_q| {
            is_q
        }));

        let mut eligible_cluster = vec![false; 129];
        eligible_cluster[77..97].fill(true); // 20th QMoE at idx 96: 96 + 32 == 128 < 129
        assert!(nodes_will_stream_qmoe(&eligible_cluster, 20, |&is_q| is_q));
        assert!(!nodes_will_stream_qmoe(&eligible_cluster, 0, |&is_q| is_q));
        assert!(!nodes_will_stream_qmoe(&eligible_cluster, 21, |&is_q| is_q));
        // Only 20 QMoEs in an unfused cluster: plan-time fusion could collapse the 32+ node tail
        // below 32 (or total below 128), so pre-fusion deferral must NOT assume streaming.
        assert!(!unfused_cluster_will_stream_qmoe(
            &eligible_cluster,
            20,
            |&is_q| is_q
        ));

        // Fusion-crossing case: 21 QMoEs in a cluster that fuses down below BOTH the 128-node
        // total threshold and the 32-node tail threshold (e.g. 21 QMoEs + 4 tail nodes = 25
        // fused nodes) MUST agree pre-fusion, post-fusion, and at runtime!
        let mut fused_21_qmoe_nodes = Vec::new();
        let mut dead_prod = node("Identity", &["x"], "dead_before_qmoe");
        dead_prod.outputs[0].external = false;
        fused_21_qmoe_nodes.push(dead_prod);
        let mut cur = "x".to_string();
        for q in 0..21 {
            let q_out = format!("f_qmoe_{q}");
            let mut qmoe = node(
                "QMoE",
                &[&cur, "router", "fc1w", "fc1s", "", "fc2w", "fc2s"],
                &q_out,
            );
            qmoe.domain = "com.microsoft".into();
            qmoe.inputs[4] = TensorRef::absent();
            qmoe.outputs[0].external = false;
            qmoe.outputs[0].otype =
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
            qmoe.ints.insert("k".into(), 1);
            qmoe.ints.insert("expert_weight_bits".into(), 4);
            qmoe.ints.insert("normalize_routing_weights".into(), 1);
            qmoe.ints.insert("swiglu_fusion".into(), 0);
            qmoe.ints.insert("block_size".into(), 32);
            qmoe.strings.insert("activation_type".into(), "relu".into());
            fused_21_qmoe_nodes.push(qmoe);
            cur = q_out;
        }
        for i in 0..4 {
            let out_name = format!("fused_tail_{i}");
            let mut id = node("Identity", &[&cur], &out_name);
            id.outputs[0].external = i == 3;
            fused_21_qmoe_nodes.push(id);
            cur = out_name;
        }
        assert!(fused_21_qmoe_nodes.len() < 128);
        assert!(unfused_cluster_will_stream_qmoe(
            &fused_21_qmoe_nodes,
            20,
            is_qmoe_streaming_node
        ));
        assert!(nodes_will_stream_qmoe(
            &fused_21_qmoe_nodes,
            20,
            is_qmoe_streaming_node
        ));
        let mut plan_fused_21 = Plan::new(vec![]);
        let mut ctx_fused_21 = TranslationContext::new(
            &mut plan_fused_21,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_fused_21);
        ctx_fused_21
            .translate_nodes_inner(&fused_21_qmoe_nodes, true, 20)
            .expect("post-fusion <128-node 21-QMoE partition must stream cleanly");
        assert_eq!(
            ctx_fused_21.async_eval_flush_count, 1,
            "21-QMoE post-fusion partition must flush at the 20th QMoE even with <128 total and <32 tail nodes"
        );
        assert!(!ctx_fused_21.env.contains_key("dead_before_qmoe"));
        let pending_f21 = ctx_fused_21.take_in_flight_async_eval_roots();
        unsafe { mlxsys::mlx_synchronize(gpu.as_raw()) };
        drop(pending_f21);
        drop(ctx_fused_21);

        // Fewer than 32 trailing nodes after the 20th QMoE must NOT trigger a mid-graph flush
        // even when total node count >= 128.
        let mut short_tail_nodes = Vec::new();
        let mut cur = "x".to_string();
        for i in 0..110 {
            let out_name = format!("pre_{i}");
            let mut id = node("Identity", &[&cur], &out_name);
            id.outputs[0].external = false;
            short_tail_nodes.push(id);
            cur = out_name;
        }
        for q in 0..20 {
            let q_out = format!("short_qmoe_{q}");
            let mut qmoe = node(
                "QMoE",
                &[&cur, "router", "fc1w", "fc1s", "", "fc2w", "fc2s"],
                &q_out,
            );
            qmoe.domain = "com.microsoft".into();
            qmoe.inputs[4] = TensorRef::absent();
            qmoe.outputs[0].external = false;
            qmoe.outputs[0].otype =
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
            qmoe.ints.insert("k".into(), 1);
            qmoe.ints.insert("expert_weight_bits".into(), 4);
            qmoe.ints.insert("normalize_routing_weights".into(), 1);
            qmoe.ints.insert("swiglu_fusion".into(), 0);
            qmoe.ints.insert("block_size".into(), 32);
            qmoe.strings.insert("activation_type".into(), "relu".into());
            short_tail_nodes.push(qmoe);
            cur = q_out;
        }
        for i in 0..10 {
            let out_name = format!("short_tail_{i}");
            let mut id = node("Identity", &[&cur], &out_name);
            id.outputs[0].external = i == 9;
            short_tail_nodes.push(id);
            cur = out_name;
        }
        let mut plan_short_tail = Plan::new(vec![]);
        let mut ctx_short_tail = TranslationContext::new(
            &mut plan_short_tail,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_short_tail);
        ctx_short_tail
            .translate_nodes_inner(&short_tail_nodes, true, default_cadence)
            .expect("short-tail translation must succeed");
        assert!(
            !ctx_short_tail.has_in_flight_async_eval,
            "trailing tail shorter than 32 nodes must not flush"
        );
        drop(ctx_short_tail);

        // Post-flush error recovery via `execute_once`: set `stream_qmoe_every` explicitly so
        // the test does not depend on ambient environment variables, and verify a mid-graph flush
        // actually executed before the injected downstream error and was cleanly drained.
        let nodes_err = make_default_cadence_nodes(true);
        let mut plan_err = Plan::new(nodes_err);
        plan_err.stream_qmoe_every = 20;
        let mut ctx_err = TranslationContext::new(
            &mut plan_err,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_err);
        let err = ctx_err
            .execute_once(false)
            .expect_err("expected translation error after mid-graph flush");
        assert_eq!(
            ctx_err.async_eval_flush_count, 1,
            "expected a mid-graph QMoE flush to have executed before the downstream error"
        );
        assert!(
            !ctx_err.env.contains_key("dead_before_qmoe"),
            "expected pre-flush dead-intermediate pruning before the downstream error"
        );
        assert!(
            err.to_string()
                .contains("UnsupportedOpForStreamingErrorTest"),
            "expected injected unsupported-op error, got: {err}"
        );
        assert!(
            !ctx_err.has_in_flight_async_eval,
            "execute_once must drain in-flight async eval roots on post-flush error"
        );
        assert!(ctx_err.async_eval_batches.is_empty());
        assert_eq!(ctx_err.take_in_flight_async_eval_roots().size(), 0);
        assert!(!ctx_err.plan.nodes.is_empty());
        drop(ctx_err);

        // Prefill-enabled compiled plan falling back to eager (e.g. 1-token decode) must choose
        // QMoE streaming over `plan.regional` even when a regional schedule is present.
        let nodes_prefill_fallback = make_default_cadence_nodes(true);
        let mut plan_fallback = Plan::new(nodes_prefill_fallback);
        plan_fallback.prefill.enabled = true;
        plan_fallback.stream_qmoe_every = 20;
        let regional_nodes = vec![node("Unique", &["x"], "u"), node("Relu", &["u"], "r"), {
            let mut n = node("Add", &["r", "u"], "y");
            n.outputs[0].external = true;
            n
        }];
        plan_fallback.regional = crate::regional::Schedule::build_for_test(&regional_nodes);
        assert!(
            plan_fallback.regional.is_some(),
            "test fixture must have a populated regional schedule"
        );
        let mut ctx_fallback = TranslationContext::new(
            &mut plan_fallback,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_fallback);
        let err = ctx_fallback
            .execute_once(true)
            .expect_err("expected injected error after QMoE streaming bypassed regional schedule");
        assert_eq!(
            ctx_fallback.async_eval_flush_count, 1,
            "eager fallback on a prefill-enabled plan must stream QMoE instead of running plan.regional"
        );
        assert!(
            !ctx_fallback.env.contains_key("dead_before_qmoe"),
            "QMoE streaming must prune dead intermediates during eager fallback"
        );
        assert!(
            err.to_string()
                .contains("UnsupportedOpForStreamingErrorTest"),
            "expected injected error after mid-graph flush, got: {err}"
        );
        assert!(
            !ctx_fallback.has_in_flight_async_eval && ctx_fallback.async_eval_batches.is_empty(),
            "in-flight batch must be drained on error"
        );
        assert!(
            ctx_fallback.plan.regional.is_some(),
            "skipping regional schedule for QMoE streaming must preserve plan.regional"
        );
        drop(ctx_fallback);

        // Fan-in / skip-branch graph: an earlier branch produced before the QMoE cut and only
        // consumed after the cut must be included in `chunk_outs` (so its dead ancestors are
        // evaluated and released at the cut rather than staying lazy across the boundary).
        let make_qmoe = |input: &str, out_name: &str| {
            let mut qmoe = node(
                "QMoE",
                &[input, "router", "fc1w", "fc1s", "", "fc2w", "fc2s"],
                out_name,
            );
            qmoe.domain = "com.microsoft".into();
            qmoe.inputs[4] = TensorRef::absent();
            qmoe.outputs[0].external = false;
            qmoe.outputs[0].otype =
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
            qmoe.ints.insert("k".into(), 1);
            qmoe.ints.insert("expert_weight_bits".into(), 4);
            qmoe.ints.insert("normalize_routing_weights".into(), 1);
            qmoe.ints.insert("swiglu_fusion".into(), 0);
            qmoe.ints.insert("block_size".into(), 32);
            qmoe.strings.insert("activation_type".into(), "relu".into());
            qmoe
        };
        let mut fanin_nodes = vec![
            node("Add", &["x", "x"], "branch_dead_ancestor"),
            node("Relu", &["branch_dead_ancestor"], "branch_live_skip"),
            make_qmoe("x", "qmoe_0"),
            node("Add", &["qmoe_0", "branch_live_skip"], "merged"),
            make_qmoe("merged", "qmoe_1"),
        ];
        fanin_nodes.last_mut().unwrap().outputs[0].external = true;
        let mut plan_fanin = Plan::new(vec![]);
        let mut ctx_fanin = TranslationContext::new(
            &mut plan_fanin,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_fanin);
        ctx_fanin
            .translate_nodes_inner(&fanin_nodes, true, 1)
            .expect("fan-in QMoE streaming translation must succeed");
        assert_eq!(ctx_fanin.async_eval_flush_count, 1);
        assert!(
            !ctx_fanin.env.contains_key("branch_dead_ancestor"),
            "dead ancestor of fan-in branch must be pruned at the cut"
        );
        let skip_arr = *ctx_fanin
            .env
            .get("branch_live_skip")
            .expect("live fan-in branch must remain in env");
        assert_eq!(ctx_fanin.async_eval_batches.len(), 1);
        let pending_fanin = ctx_fanin.take_in_flight_async_eval_roots();
        assert_eq!(
            pending_fanin.size(),
            2,
            "chunk_outs must include both the QMoE output and the live fan-in branch crossing the cut"
        );
        unsafe { mlxsys::mlx_synchronize(gpu.as_raw()) };
        let mut skip_available = false;
        let avail_status =
            unsafe { mlxsys::_mlx_array_is_available(&mut skip_available, skip_arr) };
        assert_eq!(avail_status, 0);
        assert!(
            skip_available,
            "live fan-in branch crossing the QMoE cut must be evaluated by mlx_async_eval"
        );
        let skip_data_ptr = unsafe { mlxsys::mlx_array_data_float32(skip_arr) };
        let flushed_has_skip = (0..pending_fanin.size())
            .any(|i| unsafe { mlxsys::mlx_array_data_float32(pending_fanin.get(i).as_raw()) } == skip_data_ptr);
        assert!(
            flushed_has_skip,
            "live fan-in branch backing buffer must match an evaluated root in chunk_outs"
        );
        drop(pending_fanin);
        drop(ctx_fanin);

        // Batch-retirement failure path: failing to retire a prior async eval batch must drain
        // both remaining prior batches and the newly queued active batch cleanly.
        let mut plan_retire_err = Plan::new(vec![]);
        let mut ctx_retire_err = TranslationContext::new(
            &mut plan_retire_err,
            std::ptr::null(),
            std::ptr::null_mut(),
            gpu.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        seed_env(&mut ctx_retire_err);
        let x_raw = *ctx_retire_err.env.get("x").unwrap();
        let mut prior_0 = VectorArray::new();
        prior_0.append(x_raw);
        let mut prior_1 = VectorArray::new();
        prior_1.append(x_raw);
        let mut active = VectorArray::new();
        active.append(x_raw);
        ctx_retire_err.has_in_flight_async_eval = true;
        ctx_retire_err.async_eval_batches.push(active);
        let retire_err = ctx_retire_err
            .retire_prior_async_eval_batches(vec![prior_0, prior_1], |_| {
                Err("injected retirement eval failure".into())
            })
            .expect_err("expected batch retirement failure");
        assert!(
            retire_err
                .to_string()
                .contains("intra-partition asynchronous evaluation retirement failed"),
            "unexpected retirement error: {retire_err}"
        );
        assert!(
            !ctx_retire_err.has_in_flight_async_eval,
            "retirement failure must clear has_in_flight_async_eval"
        );
        assert!(
            ctx_retire_err.async_eval_batches.is_empty(),
            "retirement failure must drain active async_eval_batches"
        );
        drop(ctx_retire_err);
    }
}

#[cfg(test)]
mod frozen_view_tests {
    use super::*;
    use crate::mlx::Stream;
    use crate::registry::CompileShapeSafety;

    #[test]
    fn subgraph_formals_shadow_frozen_views_and_restore_outer_provenance() {
        let stream = Stream::new_default_cpu();
        let mut plan = Plan::new(vec![]);
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        let mut cast = NodeDesc::new("Cast".into(), "".into(), 25, CompileShapeSafety::Shapeless);
        cast.inputs.push(TensorRef {
            name: "weight".into(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        });
        cast.outputs.push(OutRef {
            name: "rounded".into(),
            external: false,
            ctx_index: 0,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        });
        let body = SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "body".into(),
            input_names: vec!["weight".into()],
            output_names: vec!["rounded".into()],
            nodes: vec![cast],
        };
        ctx.frozen_views
            .insert("weight".into(), "outer immutable weight".into());
        for value in [1.0f32, 2.0] {
            let data = vec![value; 16384];
            let input = ctx.keep(Array::from_data(
                data.as_ptr().cast(),
                &[16384],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            ));
            let outputs = ctx.run_subgraph(&body, &[input]).unwrap();
            unsafe {
                assert_eq!(mlxsys::mlx_array_eval(outputs[0]), 0);
                assert_eq!(*mlxsys::mlx_array_data_float32(outputs[0]), value);
            }
            assert!(
                ctx.plan.cache.is_empty(),
                "a changing formal must not enter the frozen cache"
            );
            assert_eq!(
                ctx.frozen_views.get("weight").map(String::as_str),
                Some("outer immutable weight")
            );
            assert!(!ctx.frozen_views.contains_key("rounded"));
        }
    }

    #[test]
    fn scatter_plan_stats_persist_across_node_take_and_track_duplicates_and_subgraphs() {
        let make_ctx_in = |name: &str, ctx_index: usize| TensorRef {
            name: name.into(),
            source: Src::CtxInput,
            ctx_index,
            constant: false,
            shape_const: false,
            init: None,
        };
        let mut attn = NodeDesc::new(
            "PagedAttention".into(),
            "com.microsoft".into(),
            1,
            CompileShapeSafety::Shapeless,
        );
        // Same ctx input used twice in one node (e.g., aliased K/V slots) must count as 2.
        attn.inputs.push(make_ctx_in("k_cache", 3));
        attn.inputs.push(make_ctx_in("k_cache", 3));
        attn.inputs.push(make_ctx_in("v_cache", 4));
        attn.outputs.push(OutRef {
            name: "present_k".into(),
            external: true,
            ctx_index: 1,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
        });
        attn.outputs.push(OutRef {
            name: "present_v".into(),
            external: true,
            ctx_index: 2,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
        });
        // A nested subgraph reading `v_cache` must increment its count to 2.
        let mut sub_node = NodeDesc::new(
            "Identity".into(),
            "".into(),
            1,
            CompileShapeSafety::Shapeless,
        );
        sub_node.inputs.push(make_ctx_in("v_cache", 4));
        attn.subgraphs.push(SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "body".into(),
            input_names: Vec::new(),
            output_names: Vec::new(),
            nodes: vec![sub_node],
        });

        let mut plan = Plan::new(vec![attn]);
        // Mimic `execute()` taking `plan.nodes` before running node translators.
        let taken = std::mem::take(&mut plan.nodes);
        assert!(plan.nodes.is_empty());
        assert_eq!(plan.scatter_stats.input_name_uses.get("k_cache"), Some(&2));
        assert_eq!(plan.scatter_stats.ctx_input_uses.get(&3), Some(&2));
        assert_eq!(plan.scatter_stats.input_name_uses.get("v_cache"), Some(&2));
        assert_eq!(plan.scatter_stats.ctx_input_uses.get(&4), Some(&2));
        assert_eq!(plan.scatter_stats.ext_output_ctx_uses.get(&1), Some(&1));
        assert_eq!(plan.scatter_stats.ctx_input_indices, vec![3, 4]);
        plan.nodes = taken;
    }

    #[test]
    fn checked_tensor_storage_bytes_guards_overflow_negative_and_subbyte() {
        assert_eq!(
            checked_tensor_storage_bytes(
                &[4, 256, 4, 256],
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
            ),
            Some(4 * 256 * 4 * 256)
        );
        assert_eq!(
            checked_tensor_storage_bytes(
                &[-1, 256],
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
            ),
            None
        );
        assert_eq!(
            checked_tensor_storage_bytes(
                &[i64::MAX, 3],
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
            ),
            None
        );
        assert_eq!(
            checked_tensor_storage_bytes(
                &[4, 4],
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED
            ),
            None
        );
    }

    #[test]
    fn paged_attention_post_eval_shadow_disjointness_guards_unowned_kv_borrows() {
        let stream = Stream::new_default_cpu();
        let data = [1.0f32, 2.0, 3.0, 4.0];
        let owned = Array::from_data(data.as_ptr().cast(), &[4], mlxsys::mlx_dtype__MLX_FLOAT32);
        let mut owned_eval = VectorArray::new();
        owned_eval.append(owned.as_raw());
        crate::mlx::eval(&owned_eval).expect("eval owned array");

        // Disjoint unowned host KV buffer allows post-eval shadow publishing.
        let mut kv_host = vec![0i8; 64];
        let kv_range = (kv_host.as_mut_ptr() as usize, kv_host.len());
        assert!(outputs_disjoint_from_unowned(
            &owned_eval,
            1,
            &[kv_range],
            false
        ));

        // Unknown unowned borrow length conservatively disables publishing.
        assert!(!outputs_disjoint_from_unowned(
            &owned_eval,
            1,
            &[kv_range],
            true
        ));

        // An output aliasing an unowned borrowed KV range must never be published.
        let owned_ptr = owned.data_bytes() as usize;
        let owned_len = owned.size().saturating_mul(owned.itemsize());
        assert!(!outputs_disjoint_from_unowned(
            &owned_eval,
            1,
            &[(owned_ptr, owned_len)],
            false
        ));
        // Even a slice starting inside the unowned range or at its end pointer is rejected.
        assert!(!outputs_disjoint_from_unowned(
            &owned_eval,
            1,
            &[(owned_ptr.saturating_sub(4), 4)],
            false
        ));

        // An unmaterialized lazy output must not be treated as disjoint.
        let mut lazy_raw = unsafe { mlxsys::mlx_array_new() };
        let rc = unsafe {
            mlxsys::mlx_add(
                &mut lazy_raw,
                owned.as_raw(),
                owned.as_raw(),
                stream.as_raw(),
            )
        };
        assert_eq!(rc, 0);
        let lazy = Array::from_raw(lazy_raw);
        let mut lazy_vec = VectorArray::new();
        lazy_vec.append(lazy.as_raw());
        assert!(!outputs_disjoint_from_unowned(
            &lazy_vec,
            1,
            &[kv_range],
            false
        ));
    }

    #[test]
    fn write_back_input_patches_skips_kernel_context_output_for_internal_outputs() {
        struct MockTensor {
            data: *mut c_void,
            shape: [i64; 4],
            dtype: ort::ONNXTensorElementDataType,
        }
        struct MockKctx {
            input: MockTensor,
            output: MockTensor,
            get_output_calls: Vec<usize>,
        }

        unsafe extern "C" fn get_input(
            context: *const ort::OrtKernelContext,
            _index: usize,
            out: *mut *const ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let kctx = &*(context as *const MockKctx);
                *out = (&kctx.input as *const MockTensor).cast();
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_output(
            context: *mut ort::OrtKernelContext,
            index: usize,
            _dim_values: *const i64,
            _dim_count: usize,
            out: *mut *mut ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let kctx = &mut *(context as *mut MockKctx);
                kctx.get_output_calls.push(index);
                *out = (&mut kctx.output as *mut MockTensor).cast();
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_type_and_shape(
            value: *const ort::OrtValue,
            out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = value as *mut ort::OrtTensorTypeAndShapeInfo;
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_dims_count(
            _info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = 4;
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_dims(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            dim_values: *mut i64,
            dim_values_length: usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(info as *const MockTensor);
                for (i, &dim) in tensor.shape.iter().take(dim_values_length).enumerate() {
                    *dim_values.add(i) = dim;
                }
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_elem_type(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut ort::ONNXTensorElementDataType,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(info as *const MockTensor);
                *out = tensor.dtype;
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn release_type_and_shape(_info: *mut ort::OrtTensorTypeAndShapeInfo) {}

        unsafe extern "C" fn get_tensor_data(
            value: *const ort::OrtValue,
            out: *mut *const c_void,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(value as *const MockTensor);
                *out = tensor.data.cast_const();
            }
            std::ptr::null_mut()
        }

        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.KernelContext_GetInput = Some(get_input);
        api.KernelContext_GetOutput = Some(get_output);
        api.GetTensorTypeAndShape = Some(get_type_and_shape);
        api.GetDimensionsCount = Some(get_dims_count);
        api.GetDimensions = Some(get_dims);
        api.GetTensorElementType = Some(get_elem_type);
        api.ReleaseTensorTypeAndShapeInfo = Some(release_type_and_shape);
        api.GetTensorData = Some(get_tensor_data);

        let dtype = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
        let shape = [1i64, 4, 2, 4];
        let mut backing = vec![0i8; 32];
        let mut mock_kctx = MockKctx {
            input: MockTensor {
                data: backing.as_mut_ptr().cast(),
                shape,
                dtype,
            },
            output: MockTensor {
                data: backing.as_mut_ptr().cast(),
                shape,
                dtype,
            },
            get_output_calls: Vec::new(),
        };

        let stream = Stream::new_default_cpu();
        let mut plan = Plan::new(vec![]);
        let mut ctx = TranslationContext::new(
            &mut plan,
            &api,
            (&mut mock_kctx as *mut MockKctx).cast(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );

        let input_ref = TensorRef {
            name: "past_key".into(),
            source: Src::CtxInput,
            ctx_index: 1,
            constant: false,
            shape_const: false,
            init: None,
        };
        let patch_data = [1i8, 2, 3, 4, 5, 6, 7, 8];
        let updated = ctx.keep(Array::from_data(
            backing.as_ptr().cast(),
            &[1, 4, 2, 4],
            mlxsys::mlx_dtype__MLX_INT8,
        ));
        let patches = ctx.keep(Array::from_data(
            patch_data.as_ptr().cast(),
            &[1, 2, 4],
            mlxsys::mlx_dtype__MLX_INT8,
        ));

        // Internal fused-graph output (external == false, placeholder ctx_index == 0) must not
        // query KernelContext_GetOutput.
        let internal_out = OutRef {
            name: "internal_present_key".into(),
            external: false,
            ctx_index: 0,
            otype: dtype,
        };
        let res = ctx
            .write_back_input_patches(&input_ref, updated, patches, &[0], Some(&internal_out))
            .expect("internal output writeback succeeds without querying KernelContext_GetOutput");
        assert_eq!(res.ctx, updated.ctx);
        assert!(
            mock_kctx.get_output_calls.is_empty(),
            "internal output must not call KernelContext_GetOutput"
        );
        assert!(!ctx.patched_alias_outputs.contains("internal_present_key"));
        assert_eq!(ctx.input_writebacks.len(), 1);

        // External aliased output (external == true, ctx_index == 2) must query its exact index
        // and record the alias.
        let external_out = OutRef {
            name: "external_present_key".into(),
            external: true,
            ctx_index: 2,
            otype: dtype,
        };
        let res = ctx
            .write_back_input_patches(&input_ref, updated, patches, &[1], Some(&external_out))
            .expect("external output writeback queries KernelContext_GetOutput");
        assert_eq!(res.ctx, updated.ctx);
        assert_eq!(mock_kctx.get_output_calls, vec![2]);
        assert!(ctx.patched_alias_outputs.contains("external_present_key"));
        assert_eq!(ctx.input_writebacks.len(), 2);
    }

    struct PageAlignedBytes {
        ptr: *mut i8,
        layout: std::alloc::Layout,
    }

    impl PageAlignedBytes {
        fn zeroed(len: usize) -> Self {
            let layout = std::alloc::Layout::from_size_align(len, 16384).expect("valid layout");
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<i8>();
            assert!(!ptr.is_null(), "page-aligned allocation failed");
            Self { ptr, layout }
        }

        fn as_ptr(&self) -> *const i8 {
            self.ptr
        }

        fn as_mut_ptr(&mut self) -> *mut i8 {
            self.ptr
        }

        fn slice(&self) -> &[i8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
        }
    }

    impl Drop for PageAlignedBytes {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.ptr.cast::<u8>(), self.layout) };
        }
    }

    struct ScatterMockTensor {
        data: *mut c_void,
        shape: Vec<i64>,
        dtype: ort::ONNXTensorElementDataType,
    }

    struct ScatterMockKctx {
        inputs: Vec<ScatterMockTensor>,
        outputs: Vec<ScatterMockTensor>,
    }

    fn scatter_mock_api() -> ort::OrtApi {
        unsafe extern "C" fn get_input(
            context: *const ort::OrtKernelContext,
            index: usize,
            out: *mut *const ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let kctx = &*(context as *const ScatterMockKctx);
                *out = (&kctx.inputs[index] as *const ScatterMockTensor).cast();
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_output(
            context: *mut ort::OrtKernelContext,
            index: usize,
            _dim_values: *const i64,
            _dim_count: usize,
            out: *mut *mut ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let kctx = &mut *(context as *mut ScatterMockKctx);
                *out = (&mut kctx.outputs[index] as *mut ScatterMockTensor).cast();
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn is_tensor(
            _value: *const ort::OrtValue,
            out: *mut std::ffi::c_int,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = 1;
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_type_and_shape(
            value: *const ort::OrtValue,
            out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = value as *mut ort::OrtTensorTypeAndShapeInfo;
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_dims_count(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(info as *const ScatterMockTensor);
                *out = tensor.shape.len();
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_dims(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            dim_values: *mut i64,
            dim_values_length: usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(info as *const ScatterMockTensor);
                for (i, &dim) in tensor.shape.iter().take(dim_values_length).enumerate() {
                    *dim_values.add(i) = dim;
                }
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_elem_type(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut ort::ONNXTensorElementDataType,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(info as *const ScatterMockTensor);
                *out = tensor.dtype;
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn release_type_and_shape(_info: *mut ort::OrtTensorTypeAndShapeInfo) {}

        unsafe extern "C" fn get_tensor_data(
            value: *const ort::OrtValue,
            out: *mut *const c_void,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(value as *const ScatterMockTensor);
                *out = tensor.data.cast_const();
            }
            std::ptr::null_mut()
        }

        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.KernelContext_GetInput = Some(get_input);
        api.KernelContext_GetOutput = Some(get_output);
        api.IsTensor = Some(is_tensor);
        api.GetTensorTypeAndShape = Some(get_type_and_shape);
        api.GetDimensionsCount = Some(get_dims_count);
        api.GetDimensions = Some(get_dims);
        api.GetTensorElementType = Some(get_elem_type);
        api.ReleaseTensorTypeAndShapeInfo = Some(release_type_and_shape);
        api.GetTensorData = Some(get_tensor_data);
        api
    }

    #[test]
    fn can_gpu_scatter_kv_inplace_validates_alias_overlap_consumers_and_output() {
        let dtype = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
        let shape = vec![1i64, 256, 4, 256];
        let shape_i32 = [1i32, 256, 4, 256];
        let bytes = 256 * 4 * 256;

        let mut k_buf = PageAlignedBytes::zeroed(bytes);
        let mut v_buf = PageAlignedBytes::zeroed(bytes);
        let mut distinct_out_buf = PageAlignedBytes::zeroed(bytes);

        let k_ref = TensorRef {
            name: "past_k".into(),
            source: Src::CtxInput,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };
        let v_ref = TensorRef {
            name: "past_v".into(),
            source: Src::CtxInput,
            ctx_index: 1,
            constant: false,
            shape_const: false,
            init: None,
        };
        let k_out = OutRef {
            name: "present_k".into(),
            external: true,
            ctx_index: 0,
            otype: dtype,
        };
        let v_out = OutRef {
            name: "present_v".into(),
            external: true,
            ctx_index: 1,
            otype: dtype,
        };

        let make_attn_node = || {
            let mut attn = NodeDesc::new(
                "PagedAttention".into(),
                "com.microsoft".into(),
                1,
                CompileShapeSafety::Shapeless,
            );
            attn.inputs = vec![k_ref.clone(), v_ref.clone()];
            attn.outputs = vec![k_out.clone(), v_out.clone()];
            attn
        };

        let api = scatter_mock_api();
        let stream = Stream::new_default_gpu();
        let k_arr = Array::from_data_managed(
            k_buf.as_ptr().cast(),
            &shape_i32,
            mlxsys::mlx_dtype__MLX_INT8,
        );
        let v_arr = Array::from_data_managed(
            v_buf.as_ptr().cast(),
            &shape_i32,
            mlxsys::mlx_dtype__MLX_INT8,
        );
        assert_eq!(
            unsafe { mlxsys::mlx_array_data_int8(k_arr.as_raw()) },
            k_buf.as_ptr(),
            "page-aligned host KV buffer must produce a zero-copy managed MLX view"
        );

        // 1. Accepted aligned alias with disjoint K/V caches and single consumer.
        let mut mock_kctx = ScatterMockKctx {
            inputs: vec![
                ScatterMockTensor {
                    data: k_buf.as_mut_ptr().cast(),
                    shape: shape.clone(),
                    dtype,
                },
                ScatterMockTensor {
                    data: v_buf.as_mut_ptr().cast(),
                    shape: shape.clone(),
                    dtype,
                },
            ],
            outputs: vec![
                ScatterMockTensor {
                    data: k_buf.as_mut_ptr().cast(),
                    shape: shape.clone(),
                    dtype,
                },
                ScatterMockTensor {
                    data: v_buf.as_mut_ptr().cast(),
                    shape: shape.clone(),
                    dtype,
                },
            ],
        };
        let mut plan = Plan::new(vec![make_attn_node()]);
        {
            let mut ctx = TranslationContext::new(
                &mut plan,
                &api,
                (&mut mock_kctx as *mut ScatterMockKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            assert!(
                ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr.as_raw(), &[0, 3], Some(&k_out))
                    .unwrap()
            );
            assert!(
                ctx.can_gpu_scatter_kv_inplace(&v_ref, v_arr.as_raw(), &[0, 3], Some(&v_out))
                    .unwrap()
            );
        }

        // 2. Overlapping K/V host buffers must be rejected.
        mock_kctx.inputs[1].data = unsafe { k_buf.as_mut_ptr().add(16384) }.cast();
        mock_kctx.inputs[1].shape = vec![1, 128, 4, 256];
        {
            let mut ctx = TranslationContext::new(
                &mut plan,
                &api,
                (&mut mock_kctx as *mut ScatterMockKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            assert!(
                !ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr.as_raw(), &[0], Some(&k_out))
                    .unwrap()
            );
        }

        // 3. Non-aliased output buffer must be rejected.
        mock_kctx.inputs[1].data = v_buf.as_mut_ptr().cast();
        mock_kctx.inputs[1].shape = shape.clone();
        mock_kctx.outputs[0].data = distinct_out_buf.as_mut_ptr().cast();
        {
            let mut ctx = TranslationContext::new(
                &mut plan,
                &api,
                (&mut mock_kctx as *mut ScatterMockKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            assert!(
                !ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr.as_raw(), &[0], Some(&k_out))
                    .unwrap()
            );
        }

        // 4. Additional consumer reading `past_k` in the same partition must be rejected.
        mock_kctx.outputs[0].data = k_buf.as_mut_ptr().cast();
        let mut extra_reader = NodeDesc::new(
            "Identity".into(),
            String::new(),
            17,
            CompileShapeSafety::Shapeless,
        );
        extra_reader.inputs = vec![k_ref.clone()];
        extra_reader.outputs = vec![OutRef {
            name: "copied_k".into(),
            external: false,
            ctx_index: 0,
            otype: dtype,
        }];
        let mut multi_reader_plan = Plan::new(vec![make_attn_node(), extra_reader]);
        {
            let mut ctx = TranslationContext::new(
                &mut multi_reader_plan,
                &api,
                (&mut mock_kctx as *mut ScatterMockKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            assert!(
                !ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr.as_raw(), &[0], Some(&k_out))
                    .unwrap()
            );
            // V still has a single consumer and stays eligible.
            assert!(
                ctx.can_gpu_scatter_kv_inplace(&v_ref, v_arr.as_raw(), &[0], Some(&v_out))
                    .unwrap()
            );
        }

        // 5. Additional internal consumer reading `present_k` must also be rejected.
        let mut output_consumer = NodeDesc::new(
            "Identity".into(),
            String::new(),
            17,
            CompileShapeSafety::Shapeless,
        );
        output_consumer.inputs = vec![TensorRef {
            name: "present_k".into(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        }];
        let mut output_consumer_plan = Plan::new(vec![make_attn_node(), output_consumer]);
        {
            let mut ctx = TranslationContext::new(
                &mut output_consumer_plan,
                &api,
                (&mut mock_kctx as *mut ScatterMockKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            assert!(
                !ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr.as_raw(), &[0], Some(&k_out))
                    .unwrap()
            );
        }

        drop(k_arr);
        drop(v_arr);
    }

    #[test]
    fn finish_boundary_evaluates_retained_gpu_scatter_root_when_attention_output_is_unused() {
        let dtype = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
        let shape = vec![1i64, 256, 4, 256];
        let shape_i32 = [1i32, 256, 4, 256];
        let bytes = 256 * 4 * 256;

        let mut k_buf = PageAlignedBytes::zeroed(bytes);
        let k_ref = TensorRef {
            name: "past_k".into(),
            source: Src::CtxInput,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };
        let attn_out_ref = OutRef {
            name: "unused_attn_out".into(),
            external: false,
            ctx_index: 0,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        };
        let k_out = OutRef {
            name: "present_k".into(),
            external: true,
            ctx_index: 0,
            otype: dtype,
        };

        let mut attn = NodeDesc::new(
            "PagedAttention".into(),
            "com.microsoft".into(),
            1,
            CompileShapeSafety::Shapeless,
        );
        attn.inputs = vec![k_ref.clone()];
        attn.outputs = vec![attn_out_ref, k_out.clone()];

        let api = scatter_mock_api();
        let mut mock_kctx = ScatterMockKctx {
            inputs: vec![ScatterMockTensor {
                data: k_buf.as_mut_ptr().cast(),
                shape: shape.clone(),
                dtype,
            }],
            outputs: vec![ScatterMockTensor {
                data: k_buf.as_mut_ptr().cast(),
                shape,
                dtype,
            }],
        };

        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(vec![attn]);
        let nodes = std::mem::take(&mut plan.nodes);
        let mut ctx = TranslationContext::new(
            &mut plan,
            &api,
            (&mut mock_kctx as *mut ScatterMockKctx).cast(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );

        let k_arr = ctx.keep_runtime_input(k_buf.as_ptr().cast(), &shape_i32, dtype);
        assert_eq!(
            unsafe { mlxsys::mlx_array_data_int8(k_arr) },
            k_buf.as_ptr(),
            "page-aligned host KV buffer must produce a zero-copy managed MLX view"
        );
        assert!(
            ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr, &[0], Some(&k_out))
                .unwrap()
        );

        // Build a real lazy GPU kernel that writes sentinel bytes in-place into the aliased KV
        // cache and produces an unused attention output tensor as the scatter root.
        let name = std::ffi::CString::new("ort_test_inplace_kv_scatter_root").unwrap();
        let in_name = std::ffi::CString::new("kv").unwrap();
        let out_name = std::ffi::CString::new("attn").unwrap();
        let source = std::ffi::CString::new(
            "device int8_t* dst = const_cast<device int8_t*>(kv); \
             dst[0] = 42; \
             dst[1024] = -17; \
             attn[0] = 1.0f;",
        )
        .unwrap();
        let header = std::ffi::CString::new("").unwrap();
        let mut in_ptrs = [in_name.as_ptr()];
        let mut out_ptrs = [out_name.as_ptr()];
        let in_names = unsafe { mlxsys::mlx_vector_string_new_data(in_ptrs.as_mut_ptr(), 1) };
        let out_names = unsafe { mlxsys::mlx_vector_string_new_data(out_ptrs.as_mut_ptr(), 1) };
        let kernel = unsafe {
            mlxsys::mlx_fast_metal_kernel_new(
                name.as_ptr(),
                in_names,
                out_names,
                source.as_ptr(),
                header.as_ptr(),
                true,
                false,
            )
        };
        let cfg = unsafe { mlxsys::mlx_fast_metal_kernel_config_new() };
        unsafe {
            assert_eq!(
                mlxsys::mlx_fast_metal_kernel_config_add_output_arg(
                    cfg,
                    [1i32].as_ptr(),
                    1,
                    mlxsys::mlx_dtype__MLX_FLOAT32,
                ),
                0
            );
            assert_eq!(
                mlxsys::mlx_fast_metal_kernel_config_set_grid(cfg, 1, 1, 1),
                0
            );
            assert_eq!(
                mlxsys::mlx_fast_metal_kernel_config_set_thread_group(cfg, 1, 1, 1),
                0
            );
        }
        let mut inputs = VectorArray::new();
        inputs.append(k_arr);
        let mut raw_outputs = unsafe { mlxsys::mlx_vector_array_new() };
        let rc = unsafe {
            mlxsys::mlx_fast_metal_kernel_apply(
                &mut raw_outputs,
                kernel,
                inputs.as_raw(),
                cfg,
                stream.as_raw(),
            )
        };
        unsafe {
            mlxsys::mlx_fast_metal_kernel_config_free(cfg);
            mlxsys::mlx_fast_metal_kernel_free(kernel);
            mlxsys::mlx_vector_string_free(in_names);
            mlxsys::mlx_vector_string_free(out_names);
        }
        assert_eq!(rc, 0);
        let mut root_raw = unsafe { mlxsys::mlx_array_new() };
        assert_eq!(
            unsafe { mlxsys::mlx_vector_array_get(&mut root_raw, raw_outputs, 0) },
            0
        );
        unsafe { mlxsys::mlx_vector_array_free(raw_outputs) };
        let scatter_root = ctx.keep(Array::from_raw(root_raw));

        ctx.mark_gpu_scattered_kv(&k_ref, k_arr, Some(&k_out), scatter_root)
            .unwrap();
        // Bind the unused internal attention output and aliased cache output in `env`; neither is
        // collected into `ext` (`unused_attn_out` is internal and `present_k` is in
        // `patched_alias_outputs`), so `finish_boundary` must still evaluate `gpu_scatter_roots`.
        ctx.env.insert("unused_attn_out".into(), scatter_root);
        ctx.env.insert("present_k".into(), k_arr);

        assert_eq!(k_buf.slice()[0], 0);
        assert_eq!(k_buf.slice()[1024], 0);

        ctx.finish_boundary(&nodes).unwrap();
        assert!(ctx.outputs_mutated);
        assert_eq!(k_buf.slice()[0], 42);
        assert_eq!(k_buf.slice()[1024], -17);

        drop(ctx);
        plan.nodes = nodes;
    }

    #[test]
    fn pending_copy_batch_handles_large_parallel_and_overlapping_copies() {
        assert!(!ranges_overlap(100, 10, 110, 10));
        assert!(!ranges_overlap(100, 0, 100, 10));
        assert!(ranges_overlap(100, 11, 110, 10));
        assert!(ranges_overlap(105, 5, 100, 10));

        // Large non-overlapping buffers (> 2 MiB chunk size) trigger multi-chunk GCD dispatch.
        let len = 5 * 1024 * 1024 + 137;
        let src: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let mut dst = vec![0u8; len];
        let mut dst2 = vec![0u8; len];
        let jobs = [
            CopyJob {
                src: src.as_ptr() as usize,
                dst: dst.as_mut_ptr() as usize,
                len,
            },
            CopyJob {
                src: src.as_ptr() as usize,
                dst: dst2.as_mut_ptr() as usize,
                len,
            },
        ];
        execute_copy_jobs(&jobs, len * 2);
        assert_eq!(dst, src);
        assert_eq!(dst2, src);
    }

    struct TestOrtTensor {
        data: *mut c_void,
        shape: Vec<i64>,
        dtype: ort::ONNXTensorElementDataType,
        byte_len: usize,
    }

    struct TestOrtKctx {
        inputs: Vec<TestOrtTensor>,
        outputs: Vec<TestOrtTensor>,
    }

    fn make_test_ort_api() -> ort::OrtApi {
        unsafe extern "C" fn get_input(
            ctx: *const ort::OrtKernelContext,
            index: usize,
            out: *mut *const ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let k = &*(ctx as *const TestOrtKctx);
                *out = (&k.inputs[index] as *const TestOrtTensor).cast();
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_output(
            ctx: *mut ort::OrtKernelContext,
            index: usize,
            dim_values: *const i64,
            dim_count: usize,
            out: *mut *mut ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let k = &mut *(ctx as *mut TestOrtKctx);
                let tensor = &mut k.outputs[index];
                tensor.shape = if dim_count == 0 || dim_values.is_null() {
                    Vec::new()
                } else {
                    std::slice::from_raw_parts(dim_values, dim_count).to_vec()
                };
                *out = (tensor as *mut TestOrtTensor).cast();
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn is_tensor(
            _value: *const ort::OrtValue,
            out: *mut std::ffi::c_int,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = 1;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_type_and_shape(
            value: *const ort::OrtValue,
            out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = value as *mut ort::OrtTensorTypeAndShapeInfo;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_dims_count(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(info as *const TestOrtTensor);
                *out = t.shape.len();
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_dims(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut i64,
            len: usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(info as *const TestOrtTensor);
                for (i, &d) in t.shape.iter().take(len).enumerate() {
                    *out.add(i) = d;
                }
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_elem_type(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut ort::ONNXTensorElementDataType,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(info as *const TestOrtTensor);
                *out = t.dtype;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn release_type_and_shape(_: *mut ort::OrtTensorTypeAndShapeInfo) {}
        unsafe extern "C" fn get_tensor_data(
            value: *const ort::OrtValue,
            out: *mut *const c_void,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(value as *const TestOrtTensor);
                *out = t.data as *const c_void;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_tensor_mutable_data(
            value: *mut ort::OrtValue,
            out: *mut *mut c_void,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(value as *const TestOrtTensor);
                *out = t.data;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_tensor_size_in_bytes(
            value: *const ort::OrtValue,
            out: *mut usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(value as *const TestOrtTensor);
                *out = t.byte_len;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_tensor_memory_info(
            _value: *const ort::OrtValue,
            out: *mut *const ort::OrtMemoryInfo,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = std::ptr::dangling();
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn memory_info_get_device_type(
            _info: *const ort::OrtMemoryInfo,
            out: *mut ort::OrtMemoryInfoDeviceType,
        ) {
            unsafe {
                *out = ort::OrtMemoryInfoDeviceType_OrtMemoryInfoDeviceType_CPU;
            }
        }

        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.KernelContext_GetInput = Some(get_input);
        api.KernelContext_GetOutput = Some(get_output);
        api.IsTensor = Some(is_tensor);
        api.GetTensorTypeAndShape = Some(get_type_and_shape);
        api.GetDimensionsCount = Some(get_dims_count);
        api.GetDimensions = Some(get_dims);
        api.GetTensorElementType = Some(get_elem_type);
        api.ReleaseTensorTypeAndShapeInfo = Some(release_type_and_shape);
        api.GetTensorData = Some(get_tensor_data);
        api.GetTensorMutableData = Some(get_tensor_mutable_data);
        api.GetTensorSizeInBytes = Some(get_tensor_size_in_bytes);
        api.GetTensorMemoryInfo = Some(get_tensor_memory_info);
        api.MemoryInfoGetDeviceType = Some(memory_info_get_device_type);
        api
    }

    fn make_varlen_causal_conv_node(extra_state_consumer: bool) -> Vec<NodeDesc> {
        let mut conv = NodeDesc::new(
            "VarlenCausalConvWithState".into(),
            "com.microsoft".into(),
            1,
            CompileShapeSafety::ShapeKeyedOnly {
                reason: "test causal conv",
            },
        );
        conv.inputs = vec![
            TensorRef {
                name: "x".into(),
                source: Src::CtxInput,
                ctx_index: 0,
                constant: false,
                shape_const: false,
                init: None,
            },
            TensorRef {
                name: "w".into(),
                source: Src::CtxInput,
                ctx_index: 1,
                constant: false,
                shape_const: false,
                init: None,
            },
            TensorRef {
                name: "offsets".into(),
                source: Src::CtxInput,
                ctx_index: 2,
                constant: false,
                shape_const: false,
                init: None,
            },
            TensorRef::absent(),
            TensorRef {
                name: "state".into(),
                source: Src::CtxInput,
                ctx_index: 3,
                constant: false,
                shape_const: false,
                init: None,
            },
        ];
        conv.outputs = vec![
            OutRef {
                name: "y".into(),
                external: true,
                ctx_index: 0,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            },
            OutRef {
                name: "final_state".into(),
                external: true,
                ctx_index: 1,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            },
        ];
        let mut nodes = vec![conv];
        if extra_state_consumer {
            let mut id = NodeDesc::new(
                "Identity".into(),
                String::new(),
                14,
                CompileShapeSafety::Shapeless,
            );
            id.inputs = vec![TensorRef {
                name: "final_state".into(),
                source: Src::Intermediate,
                ctx_index: 0,
                constant: false,
                shape_const: false,
                init: None,
            }];
            id.outputs = vec![OutRef {
                name: "final_state_copy".into(),
                external: true,
                ctx_index: 2,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            }];
            nodes.push(id);
        }
        nodes
    }

    #[test]
    fn direct_write_invalidates_partially_overlapping_shadow_before_eval_on_gpu() {
        const FP16_ONE: u16 = 0x3C00; // 1.0f16
        const FP16_TWO: u16 = 0x4000; // 2.0f16
        const FP16_SEVEN: u16 = 0x4700; // 7.0f16 (stale shadow sentinel)
        const CHANNELS: usize = 4096;
        const STATE_ELEMS: usize = CHANNELS * 2; // 8,192 fp16 = 16,384 bytes (1 page)
        const SHADOW_ELEMS: usize = STATE_ELEMS * 2; // 16,384 fp16 = 32,768 bytes (2 pages)

        let api = make_test_ort_api();
        let stream = Stream::new_default_gpu();
        let mut x_buf = vec![FP16_TWO; CHANNELS];
        let mut w_buf = vec![FP16_ONE; CHANNELS * 3];
        let mut offsets_buf = [0i32, 1i32];
        let mut state_buf = vec![FP16_ONE; STATE_ELEMS];
        let mut y_buf = vec![0u16; CHANNELS];

        let layout = std::alloc::Layout::from_size_align(SHADOW_ELEMS * 2, 16384).unwrap();
        let aligned_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!aligned_ptr.is_null());
        struct AlignedGuard(*mut u8, std::alloc::Layout);
        impl Drop for AlignedGuard {
            fn drop(&mut self) {
                unsafe { std::alloc::dealloc(self.0, self.1) };
            }
        }
        let _guard = AlignedGuard(aligned_ptr, layout);

        for use_compiled in [false, true] {
            unsafe {
                std::ptr::write_bytes(aligned_ptr, 0, SHADOW_ELEMS * 2);
            }
            let shadow = crate::shadow::ShadowPipeline::new();
            shadow.record_root_graph(crate::shadow::RootGraphProposal {
                all_claimed: true,
                cluster_count: 2,
                total_nodes: 2,
                has_subgraphs: false,
                root_outputs: HashSet::from(["y".into(), "final_state".into()]),
                consumer_cluster_counts: HashMap::from([("x".into(), 1)]),
            });
            let c0_in = HashMap::new();
            let c0_out = HashMap::from([("x".into(), 0)]);
            let c1_in = HashMap::from([
                ("x".into(), 0),
                ("w".into(), 1),
                ("offsets".into(), 2),
                ("state".into(), 3),
            ]);
            let c1_out = HashMap::from([("y".into(), 0), ("final_state".into(), 1)]);
            let _ = shadow.confirm_compiled(
                &[
                    crate::shadow::CompiledClusterBoundary {
                        ctx_input_names: &c0_in,
                        ctx_output_names: &c0_out,
                        raw_node_count: 1,
                    },
                    crate::shadow::CompiledClusterBoundary {
                        ctx_input_names: &c1_in,
                        ctx_output_names: &c1_out,
                        raw_node_count: 1,
                    },
                ],
                false,
            );
            shadow.start_shadow_run_for_test().unwrap();
            assert!(
                shadow.is_run_active(),
                "test shadow pipeline must be active"
            );

            // Install a 32 KiB shadow entry covering [aligned_ptr, aligned_ptr + 32768) with stale
            // 7.0f16 values. Our direct-written `final_state` covers only the first 16 KiB
            // [aligned_ptr, aligned_ptr + 16384), creating a partial overlap. If `invalidate_overlap`
            // ran AFTER `mlx::eval`, materializing the partial shadow would clobber the freshly
            // direct-written first 16 KiB with 7.0f16.
            let stale_vals = vec![FP16_SEVEN; SHADOW_ELEMS];
            let stale_arr = Array::from_data(
                stale_vals.as_ptr().cast(),
                &[SHADOW_ELEMS as i32],
                mlxsys::mlx_dtype__MLX_FLOAT16,
            );
            shadow
                .put_shadow(
                    aligned_ptr as usize,
                    SHADOW_ELEMS * 2,
                    stale_arr,
                    vec![SHADOW_ELEMS as i32],
                    mlxsys::mlx_dtype__MLX_FLOAT16,
                    1,
                )
                .unwrap();

            let mut kctx = TestOrtKctx {
                inputs: vec![
                    TestOrtTensor {
                        data: x_buf.as_mut_ptr().cast(),
                        shape: vec![1, CHANNELS as i64],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: x_buf.len() * 2,
                    },
                    TestOrtTensor {
                        data: w_buf.as_mut_ptr().cast(),
                        shape: vec![CHANNELS as i64, 1, 3],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: w_buf.len() * 2,
                    },
                    TestOrtTensor {
                        data: offsets_buf.as_mut_ptr().cast(),
                        shape: vec![2],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                        byte_len: offsets_buf.len() * 4,
                    },
                    TestOrtTensor {
                        data: state_buf.as_mut_ptr().cast(),
                        shape: vec![1, CHANNELS as i64, 2],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: state_buf.len() * 2,
                    },
                ],
                outputs: vec![
                    TestOrtTensor {
                        data: y_buf.as_mut_ptr().cast(),
                        shape: Vec::new(),
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: y_buf.len() * 2,
                    },
                    TestOrtTensor {
                        data: aligned_ptr.cast(),
                        shape: Vec::new(),
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: STATE_ELEMS * 2,
                    },
                ],
            };

            let mut plan = Plan::new(make_varlen_causal_conv_node(false));
            plan.graph_output_ctx_indices = HashSet::from([0, 1]);
            if use_compiled {
                plan.general.enabled = crate::compiled::general_enabled(false, &plan.nodes);
                plan.general.boundary_shape_inputs =
                    crate::compiled::boundary_shape_inputs(&plan.nodes);
                let handled = crate::compiled::try_compiled(
                    &mut plan as *mut Plan,
                    Slot::General,
                    &api,
                    (&mut kctx as *mut TestOrtKctx).cast(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                    Some(&shadow),
                )
                .expect("compiled direct-write execution succeeds");
                assert!(handled, "expected compiled general route to handle conv");
                assert!(
                    !plan.general.direct_gdn_outputs.is_empty(),
                    "expected compiled direct-write plan for final_state"
                );
            } else {
                let mut ctx = TranslationContext::new(
                    &mut plan,
                    &api,
                    (&mut kctx as *mut TestOrtKctx).cast(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                )
                .with_shadow_opt(Some(&shadow));
                ctx.execute()
                    .expect("eager direct-write execution succeeds");
                assert!(
                    ctx.direct_written_outputs.contains_key("final_state"),
                    "expected eager direct-write path for final_state"
                );
            }

            let view =
                unsafe { std::slice::from_raw_parts(aligned_ptr as *const u16, SHADOW_ELEMS) };
            // First 16 KiB MUST contain freshly direct-written state [1.0, 2.0, 1.0, 2.0, ...],
            // NOT stale shadow sentinel 7.0f16.
            for c in 0..CHANNELS {
                assert_eq!(
                    view[c * 2],
                    FP16_ONE,
                    "use_compiled={use_compiled} channel {c} slot 0 was overwritten by stale shadow"
                );
                assert_eq!(
                    view[c * 2 + 1],
                    FP16_TWO,
                    "use_compiled={use_compiled} channel {c} slot 1 was overwritten by stale shadow"
                );
            }
            // Tail 16 KiB MUST still have been materialized from the partially-overlapping shadow
            // before the direct write ran.
            assert!(
                view[STATE_ELEMS..].iter().all(|&v| v == FP16_SEVEN),
                "use_compiled={use_compiled}: non-overlapping tail of partial shadow was not materialized"
            );
            assert!(
                shadow
                    .lookup(
                        aligned_ptr as usize,
                        SHADOW_ELEMS * 2,
                        &[SHADOW_ELEMS as i32],
                        mlxsys::mlx_dtype__MLX_FLOAT16,
                    )
                    .unwrap()
                    .is_none(),
                "use_compiled={use_compiled}: overlapping shadow entry must be evicted"
            );
            shadow.on_run_end().unwrap();
        }
    }

    #[test]
    fn direct_write_invalidates_partially_overlapping_shadow_before_mid_graph_nonzero_eval_on_gpu()
    {
        const FP16_ONE: u16 = 0x3C00; // 1.0f16
        const FP16_TWO: u16 = 0x4000; // 2.0f16
        const FP16_SEVEN: u16 = 0x4700; // 7.0f16 (stale shadow sentinel)
        const CHANNELS: usize = 4096;
        const STATE_ELEMS: usize = CHANNELS * 2; // 8,192 fp16 = 16,384 bytes (1 page)
        const SHADOW_ELEMS: usize = STATE_ELEMS * 2; // 16,384 fp16 = 32,768 bytes (2 pages)

        let api = make_test_ort_api();
        let stream = Stream::new_default_gpu();
        let mut x_buf = vec![FP16_TWO; CHANNELS];
        let mut w_buf = vec![FP16_ONE; CHANNELS * 3];
        let mut offsets_buf = [0i32, 1i32];
        let mut state_buf = vec![FP16_ONE; STATE_ELEMS];
        let mut y_buf = vec![0u16; CHANNELS];
        let mut nz_buf = vec![0i64; 2 * CHANNELS];

        let layout = std::alloc::Layout::from_size_align(SHADOW_ELEMS * 2, 16384).unwrap();
        let aligned_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!aligned_ptr.is_null());
        struct AlignedGuard(*mut u8, std::alloc::Layout);
        impl Drop for AlignedGuard {
            fn drop(&mut self) {
                unsafe { std::alloc::dealloc(self.0, self.1) };
            }
        }
        let _guard = AlignedGuard(aligned_ptr, layout);

        let shadow = crate::shadow::ShadowPipeline::new();
        shadow.record_root_graph(crate::shadow::RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 3,
            has_subgraphs: false,
            root_outputs: HashSet::from(["y".into(), "final_state".into(), "nz".into()]),
            consumer_cluster_counts: HashMap::from([("x".into(), 1)]),
        });
        let c0_in = HashMap::new();
        let c0_out = HashMap::from([("x".into(), 0)]);
        let c1_in = HashMap::from([
            ("x".into(), 0),
            ("w".into(), 1),
            ("offsets".into(), 2),
            ("state".into(), 3),
        ]);
        let c1_out = HashMap::from([("y".into(), 0), ("final_state".into(), 1), ("nz".into(), 2)]);
        let _ = shadow.confirm_compiled(
            &[
                crate::shadow::CompiledClusterBoundary {
                    ctx_input_names: &c0_in,
                    ctx_output_names: &c0_out,
                    raw_node_count: 1,
                },
                crate::shadow::CompiledClusterBoundary {
                    ctx_input_names: &c1_in,
                    ctx_output_names: &c1_out,
                    raw_node_count: 2,
                },
            ],
            false,
        );
        shadow.start_shadow_run_for_test().unwrap();
        assert!(
            shadow.is_run_active(),
            "test shadow pipeline must be active"
        );

        let stale_vals = vec![FP16_SEVEN; SHADOW_ELEMS];
        let stale_arr = Array::from_data(
            stale_vals.as_ptr().cast(),
            &[SHADOW_ELEMS as i32],
            mlxsys::mlx_dtype__MLX_FLOAT16,
        );
        shadow
            .put_shadow(
                aligned_ptr as usize,
                SHADOW_ELEMS * 2,
                stale_arr,
                vec![SHADOW_ELEMS as i32],
                mlxsys::mlx_dtype__MLX_FLOAT16,
                1,
            )
            .unwrap();

        let mut kctx = TestOrtKctx {
            inputs: vec![
                TestOrtTensor {
                    data: x_buf.as_mut_ptr().cast(),
                    shape: vec![1, CHANNELS as i64],
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: x_buf.len() * 2,
                },
                TestOrtTensor {
                    data: w_buf.as_mut_ptr().cast(),
                    shape: vec![CHANNELS as i64, 1, 3],
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: w_buf.len() * 2,
                },
                TestOrtTensor {
                    data: offsets_buf.as_mut_ptr().cast(),
                    shape: vec![2],
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                    byte_len: offsets_buf.len() * 4,
                },
                TestOrtTensor {
                    data: state_buf.as_mut_ptr().cast(),
                    shape: vec![1, CHANNELS as i64, 2],
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: state_buf.len() * 2,
                },
            ],
            outputs: vec![
                TestOrtTensor {
                    data: y_buf.as_mut_ptr().cast(),
                    shape: Vec::new(),
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: y_buf.len() * 2,
                },
                TestOrtTensor {
                    data: aligned_ptr.cast(),
                    shape: Vec::new(),
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: STATE_ELEMS * 2,
                },
                TestOrtTensor {
                    data: nz_buf.as_mut_ptr().cast(),
                    shape: Vec::new(),
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                    byte_len: nz_buf.len() * 8,
                },
            ],
        };

        // Append a `NonZero` consumer of `y` (output 0 of `VarlenCausalConvWithState`). During
        // eager translation, `NonZero` synchronously evaluates `y`, which executes the direct-write
        // conv primitive into `aligned_ptr` BEFORE `finish_boundary` runs.
        let mut nodes = make_varlen_causal_conv_node(false);
        let mut nz = NodeDesc::new(
            "NonZero".into(),
            String::new(),
            13,
            CompileShapeSafety::EagerOnly {
                reason: "test mid-graph eval",
            },
        );
        nz.inputs = vec![TensorRef {
            name: "y".into(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        }];
        nz.outputs = vec![OutRef {
            name: "nz".into(),
            external: true,
            ctx_index: 2,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        }];
        nodes.push(nz);

        let mut plan = Plan::new(nodes);
        plan.graph_output_ctx_indices = HashSet::from([0, 1, 2]);
        {
            let mut ctx = TranslationContext::new(
                &mut plan,
                &api,
                (&mut kctx as *mut TestOrtKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            )
            .with_shadow_opt(Some(&shadow));
            ctx.execute()
                .expect("eager direct-write with mid-graph NonZero succeeds");
            assert!(
                ctx.direct_written_outputs.contains_key("final_state"),
                "expected eager direct-write path for final_state"
            );
        }

        // Verify `NonZero` actually evaluated `y` (all CHANNELS elements are nonzero 4.0f16).
        assert_eq!(kctx.outputs[2].shape, vec![2, CHANNELS as i64]);
        assert!(nz_buf[..CHANNELS].iter().all(|&row| row == 0));
        assert_eq!(nz_buf[CHANNELS], 0);
        assert_eq!(nz_buf[2 * CHANNELS - 1], (CHANNELS - 1) as i64);

        // First 16 KiB MUST retain the freshly direct-written state [1.0, 2.0, ...], NOT the
        // stale 7.0f16 shadow materialized later at `finish_boundary`.
        let view = unsafe { std::slice::from_raw_parts(aligned_ptr as *const u16, SHADOW_ELEMS) };
        for c in 0..CHANNELS {
            assert_eq!(
                view[c * 2],
                FP16_ONE,
                "channel {c} slot 0 was overwritten by stale shadow after mid-graph NonZero eval"
            );
            assert_eq!(
                view[c * 2 + 1],
                FP16_TWO,
                "channel {c} slot 1 was overwritten by stale shadow after mid-graph NonZero eval"
            );
        }
        assert!(
            view[STATE_ELEMS..].iter().all(|&v| v == FP16_SEVEN),
            "non-overlapping tail of partial shadow was not materialized"
        );
        assert!(
            shadow
                .lookup(
                    aligned_ptr as usize,
                    SHADOW_ELEMS * 2,
                    &[SHADOW_ELEMS as i32],
                    mlxsys::mlx_dtype__MLX_FLOAT16,
                )
                .unwrap()
                .is_none(),
            "overlapping shadow entry must be evicted"
        );
        shadow.on_run_end().unwrap();
    }

    #[test]
    fn direct_write_declined_when_output_consumed_internally_or_duplicated_on_gpu() {
        const FP16_ONE: u16 = 0x3C00;
        const FP16_TWO: u16 = 0x4000;
        const CHANNELS: usize = 4096;
        const STATE_ELEMS: usize = CHANNELS * 2;

        // 1. Unit-check ScatterPlanStats::can_direct_write_output across all hazard shapes.
        let clean_nodes = make_varlen_causal_conv_node(false);
        let clean_stats = ScatterPlanStats::from_nodes(&clean_nodes);
        assert!(clean_stats.can_direct_write_output(&clean_nodes[0].outputs[1]));
        let non_ext = OutRef {
            name: "final_state".into(),
            external: false,
            ctx_index: 1,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
        };
        assert!(!clean_stats.can_direct_write_output(&non_ext));

        // Duplicate external ctx_index.
        let mut dup_nodes = make_varlen_causal_conv_node(false);
        dup_nodes[0].outputs[0].ctx_index = 1;
        let dup_stats = ScatterPlanStats::from_nodes(&dup_nodes);
        assert!(!dup_stats.can_direct_write_output(&dup_nodes[0].outputs[1]));

        // Subgraph output_names pass-through consumer of outer value.
        let mut sg_nodes = make_varlen_causal_conv_node(false);
        let mut if_node = NodeDesc::new(
            "If".into(),
            String::new(),
            13,
            CompileShapeSafety::ShapeKeyedOnly { reason: "test" },
        );
        if_node.subgraphs.push(SubgraphDesc {
            attr_name: "then_branch".into(),
            input_names: Vec::new(),
            output_names: vec!["final_state".into()],
            local_initializer_names: Vec::new(),
            nodes: Vec::new(),
        });
        sg_nodes.push(if_node);
        let sg_stats = ScatterPlanStats::from_nodes(&sg_nodes);
        assert!(!sg_stats.can_direct_write_output(&sg_nodes[0].outputs[1]));

        // 2. End-to-end GPU check: internal Identity consumer of `final_state` must force
        //    direct-write off in both eager and compiled routes so the consumer receives the real
        //    FP16 state tensor instead of a 1-byte UINT8 sentinel.
        let api = make_test_ort_api();
        let stream = Stream::new_default_gpu();
        let mut x_buf = vec![FP16_TWO; CHANNELS];
        let mut w_buf = vec![FP16_ONE; CHANNELS * 3];
        let mut offsets_buf = [0i32, 1i32];
        let mut state_buf = vec![FP16_ONE; STATE_ELEMS];
        let mut y_buf = vec![0u16; CHANNELS];
        let mut copy_buf = vec![0u16; STATE_ELEMS];

        let layout = std::alloc::Layout::from_size_align(STATE_ELEMS * 2, 16384).unwrap();
        let aligned_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!aligned_ptr.is_null());
        struct AlignedGuard(*mut u8, std::alloc::Layout);
        impl Drop for AlignedGuard {
            fn drop(&mut self) {
                unsafe { std::alloc::dealloc(self.0, self.1) };
            }
        }
        let _guard = AlignedGuard(aligned_ptr, layout);

        for use_compiled in [false, true] {
            unsafe { std::ptr::write_bytes(aligned_ptr, 0, STATE_ELEMS * 2) };
            copy_buf.fill(0);
            let mut kctx = TestOrtKctx {
                inputs: vec![
                    TestOrtTensor {
                        data: x_buf.as_mut_ptr().cast(),
                        shape: vec![1, CHANNELS as i64],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: x_buf.len() * 2,
                    },
                    TestOrtTensor {
                        data: w_buf.as_mut_ptr().cast(),
                        shape: vec![CHANNELS as i64, 1, 3],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: w_buf.len() * 2,
                    },
                    TestOrtTensor {
                        data: offsets_buf.as_mut_ptr().cast(),
                        shape: vec![2],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                        byte_len: offsets_buf.len() * 4,
                    },
                    TestOrtTensor {
                        data: state_buf.as_mut_ptr().cast(),
                        shape: vec![1, CHANNELS as i64, 2],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: state_buf.len() * 2,
                    },
                ],
                outputs: vec![
                    TestOrtTensor {
                        data: y_buf.as_mut_ptr().cast(),
                        shape: Vec::new(),
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: y_buf.len() * 2,
                    },
                    TestOrtTensor {
                        data: aligned_ptr.cast(),
                        shape: Vec::new(),
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: STATE_ELEMS * 2,
                    },
                    TestOrtTensor {
                        data: copy_buf.as_mut_ptr().cast(),
                        shape: Vec::new(),
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                        byte_len: copy_buf.len() * 2,
                    },
                ],
            };

            let mut plan = Plan::new(make_varlen_causal_conv_node(true));
            assert!(
                !plan
                    .scatter_stats
                    .can_direct_write_output(&plan.nodes[0].outputs[1])
            );
            if use_compiled {
                plan.general.enabled = crate::compiled::general_enabled(false, &plan.nodes);
                plan.general.boundary_shape_inputs =
                    crate::compiled::boundary_shape_inputs(&plan.nodes);
                let handled = crate::compiled::try_compiled(
                    &mut plan as *mut Plan,
                    Slot::General,
                    &api,
                    (&mut kctx as *mut TestOrtKctx).cast(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                    None,
                )
                .expect("compiled execution succeeds");
                assert!(handled);
                assert!(plan.general.direct_gdn_outputs.is_empty());
            } else {
                let mut ctx = TranslationContext::new(
                    &mut plan,
                    &api,
                    (&mut kctx as *mut TestOrtKctx).cast(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                );
                ctx.execute().expect("eager execution succeeds");
                assert!(ctx.direct_written_outputs.is_empty());
            }

            assert_eq!(kctx.outputs[1].shape, vec![1, CHANNELS as i64, 2]);
            assert_eq!(kctx.outputs[2].shape, vec![1, CHANNELS as i64, 2]);
            let direct_view =
                unsafe { std::slice::from_raw_parts(aligned_ptr as *const u16, STATE_ELEMS) };
            for c in 0..CHANNELS {
                assert_eq!(direct_view[c * 2], FP16_ONE);
                assert_eq!(direct_view[c * 2 + 1], FP16_TWO);
                assert_eq!(copy_buf[c * 2], FP16_ONE);
                assert_eq!(copy_buf[c * 2 + 1], FP16_TWO);
            }
        }
    }

    #[test]
    fn compiled_gather_of_shape_with_dynamic_ctx_index_does_not_freeze_first_value_on_gpu() {
        let mut shape_node = NodeDesc::new(
            "Shape".into(),
            String::new(),
            15,
            CompileShapeSafety::ShapeKeyedOnly {
                reason: "test shape",
            },
        );
        shape_node.inputs = vec![TensorRef {
            name: "x".into(),
            source: Src::CtxInput,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        }];
        shape_node.outputs = vec![OutRef {
            name: "s".into(),
            external: false,
            ctx_index: 0,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        }];

        let mut gather_node = NodeDesc::new(
            "Gather".into(),
            String::new(),
            13,
            CompileShapeSafety::Shapeless,
        );
        gather_node.inputs = vec![
            TensorRef {
                name: "s".into(),
                source: Src::Intermediate,
                ctx_index: 0,
                constant: false,
                shape_const: true,
                init: None,
            },
            TensorRef {
                name: "idx".into(),
                source: Src::CtxInput,
                ctx_index: 1,
                constant: false,
                shape_const: false,
                init: None,
            },
        ];
        gather_node.outputs = vec![OutRef {
            name: "y".into(),
            external: true,
            ctx_index: 0,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        }];

        let mut plan = Plan::new(vec![shape_node, gather_node]);
        plan.general.enabled = crate::compiled::general_enabled(false, &plan.nodes);
        plan.general.boundary_shape_inputs = crate::compiled::boundary_shape_inputs(&plan.nodes);
        assert!(plan.general.enabled);

        let api = make_test_ort_api();
        let stream = Stream::new_default_gpu();
        let mut x_buf = vec![0.0f32; 2 * 5 * 7];
        let mut idx_buf = [0i64];
        let mut y_buf = [-1i64];

        for (idx_val, expected) in [(0i64, 2i64), (2i64, 7i64), (-1i64, 7i64), (1i64, 5i64)] {
            idx_buf[0] = idx_val;
            y_buf[0] = -1;
            let mut kctx = TestOrtKctx {
                inputs: vec![
                    TestOrtTensor {
                        data: x_buf.as_mut_ptr().cast(),
                        shape: vec![2, 5, 7],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                        byte_len: x_buf.len() * 4,
                    },
                    TestOrtTensor {
                        data: idx_buf.as_mut_ptr().cast(),
                        shape: vec![1],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                        byte_len: 8,
                    },
                ],
                outputs: vec![TestOrtTensor {
                    data: y_buf.as_mut_ptr().cast(),
                    shape: Vec::new(),
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                    byte_len: 8,
                }],
            };
            let handled = crate::compiled::try_compiled(
                &mut plan as *mut Plan,
                Slot::General,
                &api,
                (&mut kctx as *mut TestOrtKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
                None,
            )
            .expect("compiled general execution succeeds");
            assert!(handled, "expected compiled general hit for idx={idx_val}");
            assert!(plan.general.valid);
            assert_eq!(
                y_buf[0], expected,
                "Gather(Shape([2,5,7]), [{idx_val}]) returned stale/wrong dim"
            );
        }
    }

    #[test]
    fn run_subgraph_scopes_host_i64_on_success_and_error() {
        let stream = Stream::new_default_cpu();
        let mut plan = Plan::new(vec![]);
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );

        let outer_shared_ref = TensorRef {
            name: "shared".into(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };
        let outer_only_ref = TensorRef {
            name: "outer_only".into(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };
        let inner_shape_ref = TensorRef {
            name: "inner_shape".into(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        };

        let outer_shared_out = OutRef {
            name: "shared".into(),
            external: false,
            ctx_index: 0,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        };
        let outer_only_out = OutRef {
            name: "outer_only".into(),
            external: false,
            ctx_index: 0,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        };
        let other_out = OutRef {
            name: "other".into(),
            external: false,
            ctx_index: 0,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        };
        let outer_shared_vals = [10i64, 20i64];
        let outer_shared_arr = ctx.keep(Array::from_data(
            outer_shared_vals.as_ptr().cast(),
            &[2],
            mlxsys::mlx_dtype__MLX_INT64,
        ));
        ctx.bind(&outer_shared_out, outer_shared_arr);
        ctx.bind_host_i64(&outer_shared_out, vec![10, 20], &[2]);
        ctx.bind_host_i64(&outer_only_out, vec![99], &[1]);

        let other_vals = [0.0f32; 3 * 7];
        let other_arr = ctx.keep(Array::from_data(
            other_vals.as_ptr().cast(),
            &[3, 7],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        ));
        ctx.bind(&other_out, other_arr);

        let inner_idx_val = [1i64];
        let inner_idx_arr = ctx.keep(Array::from_data(
            inner_idx_val.as_ptr().cast(),
            &[1],
            mlxsys::mlx_dtype__MLX_INT64,
        ));

        let mut shape_node = NodeDesc::new(
            "Shape".into(),
            String::new(),
            15,
            CompileShapeSafety::ShapeKeyedOnly { reason: "test" },
        );
        shape_node.inputs = vec![TensorRef {
            name: "other".into(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        }];
        shape_node.outputs = vec![OutRef {
            name: "inner_shape".into(),
            external: false,
            ctx_index: 0,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        }];

        let mut gather_node = NodeDesc::new(
            "Gather".into(),
            String::new(),
            13,
            CompileShapeSafety::Shapeless,
        );
        gather_node.inputs = vec![
            TensorRef {
                name: "inner_shape".into(),
                source: Src::Intermediate,
                ctx_index: 0,
                constant: false,
                shape_const: true,
                init: None,
            },
            TensorRef {
                name: "shared".into(),
                source: Src::Intermediate,
                ctx_index: 0,
                constant: false,
                shape_const: false,
                init: None,
            },
        ];
        gather_node.outputs = vec![OutRef {
            name: "picked".into(),
            external: false,
            ctx_index: 0,
            otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        }];

        // Success path: formal input "shared" = [1] shadows outer host_i64("shared") = [10, 20].
        // If outer host_i64 leaked into the body, Gather would index with [10, 20] and fail.
        let ok_body = SubgraphDesc {
            attr_name: "body".into(),
            input_names: vec!["shared".into()],
            output_names: vec!["picked".into()],
            local_initializer_names: Vec::new(),
            nodes: vec![shape_node.clone(), gather_node],
        };
        let outs = ctx
            .run_subgraph(&ok_body, &[inner_idx_arr])
            .expect("subgraph succeeds without seeing shadowed outer host_i64");
        assert_eq!(outs.len(), 1);
        let mut h = VectorArray::new();
        h.append(outs[0]);
        mlx::eval(&h).unwrap();
        let picked = unsafe { *(mlxsys::mlx_array_data_int64(outs[0])) };
        assert_eq!(picked, 7);
        assert_eq!(ctx.host_i64(&outer_shared_ref), Some(&[10i64, 20i64][..]));
        assert_eq!(ctx.host_i64(&outer_only_ref), Some(&[99i64][..]));
        assert_eq!(ctx.host_i64(&inner_shape_ref), None);

        // Error path: body binds "inner_shape" into host_i64, shadows "shared", then fails.
        let fail_node = NodeDesc::new(
            "UnsupportedTestFailOp".into(),
            String::new(),
            1,
            CompileShapeSafety::Shapeless,
        );
        let err_body = SubgraphDesc {
            attr_name: "body".into(),
            input_names: vec!["shared".into()],
            output_names: vec!["inner_shape".into()],
            local_initializer_names: Vec::new(),
            nodes: vec![shape_node, fail_node],
        };
        assert!(ctx.run_subgraph(&err_body, &[inner_idx_arr]).is_err());
        assert_eq!(ctx.host_i64(&outer_shared_ref), Some(&[10i64, 20i64][..]));
        assert_eq!(ctx.host_i64(&outer_only_ref), Some(&[99i64][..]));
        assert_eq!(ctx.host_i64(&inner_shape_ref), None);
    }
}
