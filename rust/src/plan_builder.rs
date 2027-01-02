//! Compile-time conversion from an owned [`OrtGraphSnapshot`] to an execution [`Plan`].
//!
//! The snapshot is the authority for graph structure.  The short-lived sidecars below only retain
//! ABI handles while `Compile` is executing, so they can read node attributes, classify concrete
//! forms, and copy required initializer bytes. Nothing borrowed from ORT reaches `Plan`;
//! root constants on real runtime input slots retain only metadata or owned small literals.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use onnx_runtime_ir::{NodeId, ValueId};

use crate::engine::{ConstTensor, InitData, NodeDesc, OutRef, Plan, Src, SubgraphDesc, TensorRef};
use crate::host_bytes::HostBytes;
use crate::ort_graph::{DimensionMetadata, OrtGraphSnapshot};
use crate::registry::NodeView;
use crate::sys::ort;

struct GraphSidecars {
    nodes: HashMap<NodeId, *const ort::OrtNode>,
    initializers: HashMap<ValueId, InitData>,
    subgraphs: HashMap<(NodeId, String), GraphSidecars>,
}

/// Output of [`build_plan`] carrying boundary metadata for `Compile`-time shadow confirmation.
pub(crate) struct CompiledPlanBundle {
    pub plan: Plan,
    pub ctx_input_names: HashMap<String, usize>,
    pub ctx_output_names: HashMap<String, usize>,
    pub raw_node_count: usize,
    pub has_control_flow: bool,
}

/// Build an execution plan while ORT's compile-time graph views are valid.
///
/// # Safety
/// `graph` and `fused_node` are live ORT objects for the duration of this call.
pub(crate) unsafe fn build_plan(
    api: &ort::OrtApi,
    graph: *const ort::OrtGraph,
    fused_node: *const ort::OrtNode,
    immutable_sources: bool,
) -> Result<CompiledPlanBundle, String> {
    let snapshot = unsafe { OrtGraphSnapshot::from_ort(api, graph)? };
    let raw_node_count = snapshot.nodes.len();
    let ctx_inputs = unsafe { fused_boundary_indices(api, fused_node, true, &snapshot)? };
    let ctx_outputs = unsafe { fused_boundary_indices(api, fused_node, false, &snapshot)? };
    let context_initializers = if immutable_sources {
        ctx_inputs.clone()
    } else {
        HashMap::new()
    };
    let sidecars = unsafe { GraphSidecars::capture(api, graph, &snapshot, &context_initializers)? };
    let ctx_input_names = boundary_names(&ctx_inputs, &snapshot);
    let ctx_output_names = boundary_names(&ctx_outputs, &snapshot);
    let no_enclosing_initializers = HashMap::new();
    let mut nodes = build_graph(
        api,
        &snapshot,
        &sidecars,
        &ctx_inputs,
        &ctx_input_names,
        &ctx_outputs,
        &HashSet::new(),
        &no_enclosing_initializers,
        true,
        immutable_sources,
    )?;

    let requires_cpu_stream = snapshot
        .ir
        .topological_order()
        .map_err(|error| format!("optimized graph IR has no topological order: {error}"))?
        .into_iter()
        .any(|id| crate::registry::node_uses_float64(&NodeView::new(api, sidecars.nodes[&id])));
    if !requires_cpu_stream {
        crate::ops::qwen4_fusion::fuse_plan_nodes(&mut nodes);
    }
    let root_dtypes: HashMap<String, u32> = snapshot
        .values
        .values()
        .filter_map(|value| {
            value
                .tensor
                .as_ref()?
                .dtype
                .map(|dtype| (value.name.clone(), dtype.to_onnx() as u32))
        })
        .collect();
    annotate_sparse_indexer_order(&mut nodes, &[], &root_dtypes);

    let has_control_flow = any_control_flow(&nodes);
    let has_compile_barrier = has_compile_barrier(&nodes);
    let mut plan = Plan::new(nodes);
    fence_live_shape_values(&mut plan);
    if requires_cpu_stream {
        plan.requires_cpu_stream = true;
        plan.dedicated_decode_stream = false;
    }
    plan.compiled.enabled =
        crate::compiled::decode_enabled(has_control_flow || has_compile_barrier, &plan.nodes);
    plan.prefill.enabled =
        crate::compiled::prefill_enabled(has_control_flow || has_compile_barrier, &plan.nodes);
    plan.general.enabled = crate::compiled::general_enabled(has_compile_barrier, &plan.nodes);
    plan.general.control_flow_specialization_enabled = has_control_flow;
    plan.general.boundary_shape_inputs = crate::compiled::boundary_shape_inputs(&plan.nodes);
    if plan.requires_cpu_stream {
        plan.compiled.enabled = false;
        plan.prefill.enabled = false;
        plan.general.enabled = false;
    }
    // Initial internal capture does not reinterpret whole-plan attention/KV
    // policies or mid-partition QMoE streaming plans. Keep their established
    // decode/prefill/eager routes unchanged even when compiled decode/prefill is
    // enabled, so eager fallback on mismatched shapes still streams QMoE.
    let streams_qmoe = crate::engine::nodes_will_stream_qmoe(
        &plan.nodes,
        plan.stream_qmoe_every,
        crate::engine::is_qmoe_streaming_node,
    );
    if !plan.requires_cpu_stream
        && !plan.native_attention_decode
        && !plan.dedicated_decode_stream
        && !plan.narrow_shared_kv
        && !streams_qmoe
        && plan.stable_cross_ctx_indices.is_empty()
    {
        plan.regional = crate::regional::Schedule::build(&plan.nodes);
    }
    Ok(CompiledPlanBundle {
        plan,
        ctx_input_names,
        ctx_output_names,
        raw_node_count,
        has_control_flow,
    })
}

fn fence_live_shape_values(plan: &mut Plan) {
    fn live_tile(node: &NodeDesc) -> bool {
        matches!(node.domain.as_str(), "" | "ai.onnx")
            && node.op_type == "Tile"
            && node.since_version >= 6
            && node.inputs.len() == 2
            && node.outputs.len() == 1
            && node.inputs[1].source != Src::Initializer
            && !node.inputs[1].constant
    }
    fn live_range(node: &NodeDesc) -> bool {
        matches!(node.domain.as_str(), "" | "ai.onnx")
            && node.op_type == "Range"
            && node.inputs.len() == 3
            && node.outputs.len() == 1
            && node.outputs[0].otype
                == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
            && node
                .inputs
                .iter()
                .any(|input| input.source != Src::Initializer && !input.constant)
    }
    fn fence(nodes: &mut [NodeDesc], native_owner: bool) -> bool {
        let mut contains_live = false;
        for node in nodes {
            let mut nested_live = false;
            for body in &mut node.subgraphs {
                nested_live |= fence(&mut body.nodes, false);
            }
            let live = live_tile(node) || live_range(node);
            if live && native_owner {
                node.compile_shape_safety = crate::registry::CompileShapeSafety::Shapeless;
            } else if live || nested_live {
                node.compile_shape_safety = crate::registry::CompileShapeSafety::EagerOnly {
                    reason: "Live Range bounds or Tile repeats, including nested bodies, must be reread eagerly",
                };
            }
            contains_live |= live || nested_live;
        }
        contains_live
    }
    // Plan::new's position proof owns exactly one top-level live Range/Tile pair.
    // Never pass that exemption into a body, or infer it from the broad capability override.
    fence(&mut plan.nodes, plan.native_attention_decode);
}

impl GraphSidecars {
    unsafe fn capture(
        api: &ort::OrtApi,
        graph: *const ort::OrtGraph,
        snapshot: &OrtGraphSnapshot,
        context_initializers: &HashMap<ValueId, usize>,
    ) -> Result<Self, String> {
        let mut count = 0;
        check(
            api,
            unsafe { (api.Graph_GetNumNodes.unwrap())(graph, &mut count) },
            "reading nodes",
        )?;
        let mut raw_nodes = vec![ptr::null(); count];
        if count != 0 {
            check(
                api,
                unsafe { (api.Graph_GetNodes.unwrap())(graph, raw_nodes.as_mut_ptr(), count) },
                "reading nodes",
            )?;
        }
        let mut nodes = HashMap::with_capacity(count);
        let mut subgraphs = HashMap::new();
        for raw in raw_nodes {
            let mut ort_id = 0;
            check(
                api,
                unsafe { (api.Node_GetId.unwrap())(raw, &mut ort_id) },
                "reading node ID",
            )?;
            let &id = snapshot
                .node_by_ort_id
                .get(&ort_id)
                .ok_or_else(|| format!("snapshot is missing raw node {ort_id}"))?;
            nodes.insert(id, raw);

            let mut sub_count = 0;
            check(
                api,
                unsafe { (api.Node_GetNumSubgraphs.unwrap())(raw, &mut sub_count) },
                "reading node subgraph count",
            )?;
            if sub_count != 0 {
                let mut graphs = vec![ptr::null(); sub_count];
                let mut names = vec![ptr::null(); sub_count];
                check(
                    api,
                    unsafe {
                        (api.Node_GetSubgraphs.unwrap())(
                            raw,
                            graphs.as_mut_ptr(),
                            sub_count,
                            names.as_mut_ptr(),
                        )
                    },
                    "reading node subgraphs",
                )?;
                for (raw_graph, raw_name) in graphs.into_iter().zip(names) {
                    let name = cstr(raw_name);
                    let child_snapshot = snapshot
                        .subgraphs
                        .get(&(id, name.clone()))
                        .ok_or_else(|| format!("snapshot is missing subgraph {name:?}"))?;
                    subgraphs.insert((id, name), unsafe {
                        Self::capture(api, raw_graph, child_snapshot, &HashMap::new())?
                    });
                }
            }
        }
        let raw_initializers =
            unsafe { collect_initializer_bytes(api, graph, snapshot, context_initializers)? };
        let mut initializers = HashMap::new();
        for &value in snapshot.initializers.keys() {
            let name = &snapshot.values[&value].name;
            if let Some((data, owned)) = raw_initializers.get(name) {
                let mut init = snapshot_initializer_data(snapshot, value, *data)?;
                init.owned = owned.clone();
                if context_initializers.contains_key(&value) && compile_literal(&init) {
                    init = unsafe { own_init_data(&init)? };
                }
                initializers.insert(value, init);
            }
        }
        Ok(Self {
            nodes,
            initializers,
            subgraphs,
        })
    }
}

unsafe fn fused_boundary_indices(
    api: &ort::OrtApi,
    fused_node: *const ort::OrtNode,
    inputs: bool,
    snapshot: &OrtGraphSnapshot,
) -> Result<HashMap<ValueId, usize>, String> {
    let mut count = 0;
    check(
        api,
        unsafe {
            if inputs {
                (api.Node_GetNumInputs.unwrap())(fused_node, &mut count)
            } else {
                (api.Node_GetNumOutputs.unwrap())(fused_node, &mut count)
            }
        },
        "reading fused-node boundary count",
    )?;
    let mut slots = vec![ptr::null(); count];
    if count != 0 {
        check(
            api,
            unsafe {
                if inputs {
                    (api.Node_GetInputs.unwrap())(fused_node, slots.as_mut_ptr(), count)
                } else {
                    (api.Node_GetOutputs.unwrap())(fused_node, slots.as_mut_ptr(), count)
                }
            },
            "reading fused-node boundary slots",
        )?;
    }
    let mut indices = HashMap::new();
    for (index, slot) in slots.into_iter().enumerate() {
        if slot.is_null() {
            continue;
        }
        let name = unsafe { value_name(api, slot)? };
        if name.is_empty() {
            continue;
        }
        let value = snapshot
            .value_by_name
            .get(&name)
            .copied()
            .ok_or_else(|| format!("snapshot is missing fused-node boundary {name:?}"))?;
        indices.insert(value, index);
    }
    Ok(indices)
}

fn boundary_names(
    indices: &HashMap<ValueId, usize>,
    snapshot: &OrtGraphSnapshot,
) -> HashMap<String, usize> {
    indices
        .iter()
        .map(|(&value, &index)| (snapshot.values[&value].name.clone(), index))
        .collect()
}

// Existing compile-time literal matchers inspect FLOAT/FLOAT16/BFLOAT16/INT64
// scalars and short axis/shape lists, at most 16 elements (LUT4/packed/Qwen4
// fusions). SelectiveScan's axis match succeeds only for one element;
// GatedDelta uses at most four. Larger host integer expressions are resolved
// live by compiled host decisions.
fn compile_literal(metadata: &InitData) -> bool {
    metadata.count <= 16
        && matches!(
            metadata.dtype,
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                | ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                | ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16
                | ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
        )
}

fn context_initializer_metadata(data: &InitData) -> InitData {
    if data.owned.is_some() {
        data.clone()
    } else {
        InitData {
            data: ptr::null(),
            owned: None,
            ..data.clone()
        }
    }
}

/// A lexical initializer's actual backing source, never inferred from its address.
#[derive(Clone)]
enum InitializerBinding {
    Owned(InitData),
    Context { index: usize, metadata: InitData },
}
impl InitializerBinding {
    fn tensor(&self, name: String) -> TensorRef {
        match self {
            Self::Owned(data) => tensor_ref(name, Src::Initializer, 0, Some(data.clone())),
            Self::Context { index, metadata } => {
                let mut tensor = tensor_ref(name, Src::CtxInput, *index, Some(metadata.clone()));
                tensor.constant = true;
                tensor
            }
        }
    }
}

fn initializer_scope(
    snapshot: &OrtGraphSnapshot,
    sidecars: &GraphSidecars,
    enclosing: &HashMap<String, InitializerBinding>,
) -> Result<HashMap<String, InitializerBinding>, String> {
    // Cloning bindings retains owned literals or exact root context slots. It
    // never turns a root context binding into a body-owned payload copy.
    let mut inits = enclosing.clone();
    for (&value, data) in &sidecars.initializers {
        inits.insert(
            snapshot.values[&value].name.clone(),
            InitializerBinding::Owned(unsafe { own_init_data(data)? }),
        );
    }
    Ok(inits)
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit graph snapshot and root/enclosing binding scopes"
)]
fn build_graph(
    api: &ort::OrtApi,
    snapshot: &OrtGraphSnapshot,
    sidecars: &GraphSidecars,
    ctx_inputs: &HashMap<ValueId, usize>,
    ctx_input_names: &HashMap<String, usize>,
    ctx_outputs: &HashMap<ValueId, usize>,
    enclosing_names: &HashSet<String>,
    enclosing_inits: &HashMap<String, InitializerBinding>,
    root: bool,
    immutable_sources: bool,
) -> Result<Vec<NodeDesc>, String> {
    let inits = if root {
        sidecars
            .initializers
            .iter()
            .map(|(&value, data)| {
                let binding =
                    if let Some(&index) = ctx_inputs.get(&value).filter(|_| immutable_sources) {
                        // The ABI certifies this initializer as constant and the fused
                        // node supplies this actual input slot. Only metadata or an
                        // owned small literal survives Compile; Compute reads the live
                        // slot and obtains its owner via
                        // the existing immutable-source API (or copies under stock ORT).
                        InitializerBinding::Context {
                            index,
                            metadata: context_initializer_metadata(data),
                        }
                    } else {
                        InitializerBinding::Owned(unsafe { own_init_data(data)? })
                    };
                Ok((snapshot.values[&value].name.clone(), binding))
            })
            .collect::<Result<HashMap<_, _>, String>>()?
    } else {
        initializer_scope(snapshot, sidecars, enclosing_inits)?
    };
    let formals = snapshot
        .graph_input_slots
        .iter()
        .flatten()
        .map(|value| snapshot.values[value].name.clone())
        .collect::<HashSet<_>>();
    let mut visible = enclosing_names.clone();
    visible.extend(formals.iter().cloned());
    for node in snapshot.nodes.values() {
        for value in node.output_slots.iter().flatten() {
            visible.insert(snapshot.values[value].name.clone());
        }
    }

    let order = snapshot
        .ir
        .topological_order()
        .map_err(|error| format!("optimized graph IR has no topological order: {error}"))?;
    let mut nodes = Vec::with_capacity(order.len());
    for id in order {
        let metadata = &snapshot.nodes[&id];
        let raw = sidecars.nodes[&id];
        let view = NodeView::new(api, raw);
        let mut node = NodeDesc::new(
            metadata.op_type.clone(),
            metadata.domain.clone(),
            metadata.since_version,
            crate::registry::compile_shape_safety(&view),
        );
        let tracer = crate::trace::tracer();
        if tracer.is_enabled() {
            node.node_id = metadata.ort_node_id;
            node.name = metadata.name.clone();
        }
        if node.op_type == "GatedDeltaNet"
            && let Some(info) = view.output_info(2)
            && info.shape.len() == 2
            && info.shape[1] > 0
        {
            node.gdn_updates_cols = Some(info.shape[1]);
        }
        unsafe { collect_attributes(api, raw, &mut node) };
        let _span = tracer.op_span(
            &node,
            metadata.input_slots.len(),
            metadata.output_slots.len(),
        );

        for (input_index, value) in metadata.input_slots.iter().enumerate() {
            node.inputs.push(match value {
                None => TensorRef::absent(),
                Some(value) => {
                    if !snapshot
                        .ir
                        .uses(*value)
                        .contains(&(id, input_index as u32))
                    {
                        return Err(format!(
                            "optimized graph IR is missing consumer link for {} input {input_index}",
                            metadata.name
                        ));
                    }
                    let name = snapshot.values[value].name.clone();
                    if snapshot.ir.value(*value).producer.is_some()
                        || (!root && formals.contains(&name))
                    {
                        tensor_ref(name, Src::Intermediate, 0, None)
                    } else if let Some(init) = inits.get(&name) {
                        init.tensor(name)
                    } else if let Some(&index) = if root {
                        ctx_inputs.get(value)
                    } else {
                        ctx_input_names.get(&name)
                    } {
                        tensor_ref(name, Src::CtxInput, index, None)
                    } else if enclosing_names.contains(&name) {
                        tensor_ref(name, Src::Intermediate, 0, None)
                    } else {
                        return Err(format!("MLX could not resolve subgraph input {name}"));
                    }
                }
            });
        }
        for value in &metadata.output_slots {
            node.outputs.push(match value {
                None => OutRef {
                    name: String::new(),
                    external: false,
                    ctx_index: 0,
                    otype: 0,
                },
                Some(value) => {
                    let name = snapshot.values[value].name.clone();
                    let external = root && ctx_outputs.contains_key(value);
                    OutRef {
                        otype: snapshot.values[value]
                            .tensor
                            .as_ref()
                            .and_then(|tensor| tensor.dtype)
                            .map_or(0, |dtype| dtype.to_onnx() as u32),
                        ctx_index: if external { ctx_outputs[value] } else { 0 },
                        name,
                        external,
                    }
                }
            });
        }
        let mut subgraphs = snapshot
            .subgraphs
            .iter()
            .filter(|((parent, _), _)| *parent == id)
            .collect::<Vec<_>>();
        subgraphs.sort_unstable_by(|((_, left), _), ((_, right), _)| left.cmp(right));
        for ((_, attr_name), child) in subgraphs {
            let child_sidecars = &sidecars.subgraphs[&(id, attr_name.clone())];
            let child_nodes = build_graph(
                api,
                child,
                child_sidecars,
                ctx_inputs,
                ctx_input_names,
                &HashMap::new(),
                &visible,
                &inits,
                false,
                immutable_sources,
            )?;
            let mut local_initializer_names = child
                .initializers
                .keys()
                .map(|value| child.values[value].name.clone())
                .collect::<Vec<_>>();
            local_initializer_names.sort();
            node.subgraphs.push(SubgraphDesc {
                local_initializer_names,
                attr_name: attr_name.clone(),
                input_names: child
                    .graph_input_slots
                    .iter()
                    .map(|slot| {
                        slot.map_or_else(String::new, |value| child.values[&value].name.clone())
                    })
                    .collect(),
                output_names: child
                    .graph_output_slots
                    .iter()
                    .map(|slot| {
                        slot.map_or_else(String::new, |value| child.values[&value].name.clone())
                    })
                    .collect(),
                nodes: child_nodes,
            });
        }
        nodes.push(node);
    }
    mark_shape_constants(&mut nodes, &inits.keys().cloned().collect());
    let dtypes = snapshot
        .values
        .values()
        .filter_map(|value| {
            value
                .tensor
                .as_ref()?
                .dtype
                .map(|dtype| (value.name.clone(), dtype.to_onnx() as u32))
        })
        .collect();
    crate::ops::qdq::recognize(&mut nodes, &dtypes);
    let graph_outputs = snapshot
        .graph_output_slots
        .iter()
        .flatten()
        .map(|value| snapshot.values[value].name.clone())
        .collect();
    crate::ops::lut4::recognize(&mut nodes, &graph_outputs);
    crate::ops::packed::recognize(&mut nodes, &graph_outputs)?;
    Ok(nodes)
}

fn tensor_ref(name: String, source: Src, ctx_index: usize, init: Option<InitData>) -> TensorRef {
    TensorRef {
        name,
        source,
        ctx_index,
        constant: false,
        shape_const: false,
        init,
    }
}

fn mark_shape_constants(nodes: &mut [NodeDesc], inherited: &HashSet<String>) {
    let mut constants = inherited.clone();
    for node in nodes {
        for input in &mut node.inputs {
            input.shape_const = !input.name.is_empty() && constants.contains(&input.name);
        }
        for subgraph in &mut node.subgraphs {
            let mut inner = constants.clone();
            for name in &subgraph.input_names {
                inner.remove(name);
            }
            for body_node in &subgraph.nodes {
                for output in &body_node.outputs {
                    inner.remove(&output.name);
                }
            }
            mark_shape_constants(&mut subgraph.nodes, &inner);
        }
        let random = matches!(
            node.op_type.as_str(),
            "RandomNormal"
                | "RandomUniform"
                | "RandomNormalLike"
                | "RandomUniformLike"
                | "Bernoulli"
                | "Multinomial"
                | "Dropout"
        );
        if node.subgraphs.is_empty()
            && (matches!(node.op_type.as_str(), "Shape" | "Size")
                || (!random
                    && node.inputs.iter().all(|input| {
                        matches!(input.source, Src::Absent | Src::Initializer)
                            || input.constant
                            || input.shape_const
                    })))
        {
            for output in &node.outputs {
                if !output.name.is_empty() {
                    constants.insert(output.name.clone());
                }
            }
        }
    }
}

fn subgraph_mentions_name(subgraphs: &[SubgraphDesc], name: &str) -> bool {
    for sg in subgraphs {
        if sg.output_names.iter().any(|o| o == name) {
            return true;
        }
        for n in &sg.nodes {
            if n.inputs
                .iter()
                .any(|inp| inp.source == Src::Intermediate && inp.name == name)
            {
                return true;
            }
            if subgraph_mentions_name(&n.subgraphs, name) {
                return true;
            }
        }
    }
    false
}

/// Marks `PackedSparseAttentionIndexer` nodes whose `indices` output (slot 0) is internal
/// (and not exposed as a subgraph output) and consumed exclusively by Qwen4 FP16 GQA-8
/// `SparsePagedAttention` at input slot 9 together with the same indexer's `counts` output
/// (slot 1) at input slot 10. All Qwen4 `SparsePagedAttention` execution paths (direct GQA-8,
/// gathered fallback, and dense-mask `sparse_safe_paged_sdpa`) are order-invariant, so
/// skipping the descending-score bitonic sort preserves exact semantics and streams KV pages
/// sequentially. Runtime override: `ONNXRUNTIME_EP_MLX_SPARSE_INDEXER_ASCENDING=0`.
fn annotate_sparse_indexer_order(
    nodes: &mut [NodeDesc],
    excluded_outputs: &[String],
    dtypes: &HashMap<String, u32>,
) {
    const FP16: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    let candidates: Vec<(usize, String, String)> = nodes
        .iter()
        .enumerate()
        .filter_map(|(idx, n)| {
            if n.op_type == "PackedSparseAttentionIndexer" && n.domain == "com.microsoft" {
                let out0 = n.outputs.first()?;
                let out1 = n.outputs.get(1)?;
                if !out0.external
                    && !out0.name.is_empty()
                    && !out1.name.is_empty()
                    && !excluded_outputs.iter().any(|o| o == &out0.name)
                {
                    return Some((idx, out0.name.clone(), out1.name.clone()));
                }
            }
            None
        })
        .collect();

    for (producer_idx, idx_name, cnt_name) in candidates {
        let mut spa_consumers = 0usize;
        let mut only_spa_slot9 = true;
        for (i, n) in nodes.iter().enumerate() {
            if i == producer_idx {
                continue;
            }
            if subgraph_mentions_name(&n.subgraphs, &idx_name) {
                only_spa_slot9 = false;
                break;
            }
            for (slot, inp) in n.inputs.iter().enumerate() {
                if inp.source == Src::Intermediate && inp.name == idx_name {
                    let counts_match = n
                        .inputs
                        .get(10)
                        .is_some_and(|c| c.source == Src::Intermediate && c.name == cnt_name);
                    let qwen4_fp16_gqa8 = n.ints.get("num_heads") == Some(&16)
                        && n.ints.get("kv_num_heads") == Some(&2)
                        && n.floats.get("softcap").copied().unwrap_or(0.0) == 0.0
                        && n.inputs
                            .get(11..)
                            .is_none_or(|rest| rest.iter().all(|r| r.source == Src::Absent))
                        && (0..=4).all(|k| {
                            n.inputs
                                .get(k)
                                .is_some_and(|t| dtypes.get(&t.name) == Some(&FP16))
                        });
                    if n.op_type == "SparsePagedAttention"
                        && n.domain == "com.microsoft"
                        && slot == 9
                        && counts_match
                        && qwen4_fp16_gqa8
                    {
                        spa_consumers += 1;
                    } else {
                        only_spa_slot9 = false;
                        break;
                    }
                }
            }
            if !only_spa_slot9 {
                break;
            }
        }
        if only_spa_slot9 && spa_consumers > 0 {
            nodes[producer_idx]
                .ints
                .insert("_ort_mlx_qsa_asc_order".to_string(), 1);
        }
    }

    let empty_dtypes = HashMap::new();
    for n in nodes.iter_mut() {
        for sg in &mut n.subgraphs {
            let sub_outs = sg.output_names.clone();
            annotate_sparse_indexer_order(&mut sg.nodes, &sub_outs, &empty_dtypes);
        }
    }
}

fn any_control_flow(nodes: &[NodeDesc]) -> bool {
    nodes.iter().any(|node| {
        matches!(
            node.op_type.as_str(),
            "If" | "Loop" | "Scan" | "SequenceMap"
        ) || node
            .subgraphs
            .iter()
            .any(|subgraph| any_control_flow(&subgraph.nodes))
    })
}

fn has_compile_barrier(nodes: &[NodeDesc]) -> bool {
    nodes.iter().any(|node| {
        node.op_type == "PackedMultiHeadAttention"
            || node
                .subgraphs
                .iter()
                .any(|subgraph| has_compile_barrier(&subgraph.nodes))
    })
}

fn snapshot_initializer_data(
    snapshot: &OrtGraphSnapshot,
    value: ValueId,
    data: *const c_void,
) -> Result<InitData, String> {
    let metadata = &snapshot.initializers[&value];
    let name = &snapshot.values[&value].name;
    let dtype = metadata
        .dtype
        .ok_or_else(|| format!("initializer {name} has no tensor dtype"))?
        .to_onnx() as u32;
    let shape = metadata
        .shape
        .as_ref()
        .ok_or_else(|| format!("initializer {name} has no tensor shape"))?
        .iter()
        .map(|dimension| match dimension {
            DimensionMetadata::Static(value) => i64::try_from(*value)
                .map_err(|_| format!("initializer {name} dimension overflows i64")),
            DimensionMetadata::Symbolic(_) => {
                Err(format!("initializer {name} has a symbolic dimension"))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let count = shape.iter().try_fold(1usize, |count, dimension| {
        usize::try_from(*dimension)
            .ok()
            .and_then(|dimension| count.checked_mul(dimension))
            .ok_or_else(|| format!("initializer {name} element count overflows"))
    })?;
    Ok(InitData {
        data,
        shape,
        dtype,
        count,
        owned: None,
    })
}

unsafe fn collect_initializer_bytes(
    api: &ort::OrtApi,
    graph: *const ort::OrtGraph,
    snapshot: &OrtGraphSnapshot,
    context_initializers: &HashMap<ValueId, usize>,
) -> Result<HashMap<String, RawInitializer>, String> {
    let model_dir = unsafe { model_directory(api, graph) };
    let mut count = 0;
    check(
        api,
        unsafe { (api.Graph_GetNumInitializers.unwrap())(graph, &mut count) },
        "reading initializers",
    )?;
    let mut infos = vec![ptr::null(); count];
    if count != 0 {
        check(
            api,
            unsafe { (api.Graph_GetInitializers.unwrap())(graph, infos.as_mut_ptr(), count) },
            "reading initializers",
        )?;
    }
    let mut result = HashMap::new();
    for info in infos {
        // An initializer may also be an overridable graph input. Its defaults belong to
        // ORT; the fused kernel must read the live input slot on every execution.
        let mut constant = false;
        check(
            api,
            unsafe { (api.ValueInfo_IsConstantInitializer.unwrap())(info, &mut constant) },
            "checking initializer mutability",
        )?;
        if !constant {
            continue;
        }
        let name = unsafe { value_name(api, info)? };
        let context_initializer = snapshot
            .value_by_name
            .get(&name)
            .copied()
            .filter(|value| context_initializers.contains_key(value));
        if let Some(value) = context_initializer {
            let metadata = snapshot_initializer_data(snapshot, value, ptr::null())?;
            if !compile_literal(&metadata) {
                // Do not map or ask for payload storage of runtime-bound banks.
                result.insert(name, (ptr::null(), None));
                continue;
            }
        }
        let string_metadata = snapshot
            .value_by_name
            .get(&name)
            .and_then(|id| snapshot.initializers.get(id))
            .and_then(|metadata| metadata.dtype)
            .is_some_and(|dtype| {
                dtype.to_onnx() as u32
                    == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING
            });
        if string_metadata {
            // String payloads have no raw tensor buffer; type-only consumers need only metadata.
            result.insert(name, (ptr::null(), None));
            continue;
        }
        if let Some(bytes) = context_initializer
            .is_none()
            .then(|| unsafe { map_external(api, info, model_dir.as_deref(), snapshot, &name) })
            .flatten()
        {
            result.insert(name, (bytes.as_ptr().cast(), Some(bytes)));
            continue;
        }
        let mut value = ptr::null();
        let status = unsafe { (api.ValueInfo_GetInitializerValue.unwrap())(info, &mut value) };
        if !status.is_null() {
            unsafe { release_status(api, status) };
            continue;
        }
        if value.is_null() {
            continue;
        }
        let mut data = ptr::null();
        check(
            api,
            unsafe { (api.GetTensorData.unwrap())(value, &mut data) },
            "reading initializer bytes",
        )?;
        result.insert(name, (data, None));
    }
    Ok(result)
}

type RawInitializer = (*const c_void, Option<Arc<HostBytes>>);

unsafe fn model_directory(api: &ort::OrtApi, graph: *const ort::OrtGraph) -> Option<PathBuf> {
    let mut path = ptr::null();
    let status = unsafe { (api.Graph_GetModelPath?)(graph, &mut path) };
    if !status.is_null() {
        unsafe { release_status(api, status) };
        return None;
    }
    PathBuf::from(cstr(path)).parent().map(Path::to_path_buf)
}

/// Map an external-data initializer read-only, without asking ORT to materialize it. Any
/// metadata ORT cannot resolve to a plain file range keeps ORT's own loading path.
unsafe fn map_external(
    api: &ort::OrtApi,
    value_info: *const ort::OrtValueInfo,
    model_dir: Option<&Path>,
    snapshot: &OrtGraphSnapshot,
    name: &str,
) -> Option<Arc<HostBytes>> {
    if !crate::host_bytes::mapping_enabled() {
        return None;
    }
    let metadata = snapshot
        .value_by_name
        .get(name)
        .and_then(|id| snapshot.initializers.get(id))?;
    let mut count = 1usize;
    for dimension in metadata.shape.as_ref()? {
        let DimensionMetadata::Static(value) = dimension else {
            return None;
        };
        count = count.checked_mul(*value)?;
    }
    let expected = metadata.dtype?.checked_storage_bytes(count)?;
    let mut info = ptr::null_mut();
    let status = unsafe { (api.ValueInfo_GetExternalInitializerInfo?)(value_info, &mut info) };
    if !status.is_null() {
        unsafe { release_status(api, status) };
        return None;
    }
    if info.is_null() {
        return None;
    }
    let (file, offset, bytes) = unsafe {
        let file = PathBuf::from(cstr((api.ExternalInitializerInfo_GetFilePath?)(info)));
        let offset = (api.ExternalInitializerInfo_GetFileOffset?)(info);
        let bytes = (api.ExternalInitializerInfo_GetByteSize?)(info);
        (api.ReleaseExternalInitializerInfo?)(info);
        (file, offset, bytes)
    };
    let path = if file.is_absolute() {
        file
    } else {
        model_dir?.join(file)
    };
    let offset = u64::try_from(offset).ok()?;
    // Host readers form typed slices from this pointer, so the file offset must keep element
    // alignment; packed sub-byte types are read bytewise.
    let element_align = if count != 0 && expected % count == 0 {
        expected / count
    } else {
        1
    };
    if bytes != expected || bytes < 4096 || !offset.is_multiple_of(element_align as u64) {
        return None;
    }
    let env_val = std::env::var("ONNXRUNTIME_EP_MLX_SHARED_MMAP_MIN_BYTES").ok();
    let shared_min_bytes = shared_mmap_min_bytes(env_val.as_deref());
    let shared = shared_min_bytes.is_some_and(|min_bytes| bytes >= min_bytes);
    if shared {
        log::debug!("MLX: shared read-only initializer {name} ({bytes} bytes)");
    }
    match crate::host_bytes::map_file_range(&path, offset, bytes, shared) {
        Ok(mapped) => mapped,
        Err(error) => {
            log::debug!("MLX: initializer {name} uses ORT loading: {error}");
            None
        }
    }
}

fn shared_mmap_min_bytes(env_val: Option<&str>) -> Option<usize> {
    match env_val.map(str::trim).filter(|s| !s.is_empty()) {
        None => Some(4096),
        Some(raw) => raw.parse::<usize>().ok().filter(|&v| v > 0),
    }
}

unsafe fn initializer_data(
    api: &ort::OrtApi,
    value: *const ort::OrtValue,
) -> Result<InitData, String> {
    let mut info = ptr::null_mut();
    check(
        api,
        unsafe { (api.GetTensorTypeAndShape.unwrap())(value, &mut info) },
        "reading initializer shape",
    )?;
    let result = (|| unsafe {
        let mut rank = 0;
        check(
            api,
            (api.GetDimensionsCount.unwrap())(info, &mut rank),
            "reading initializer rank",
        )?;
        let mut shape = vec![0; rank];
        if rank != 0 {
            check(
                api,
                (api.GetDimensions.unwrap())(info, shape.as_mut_ptr(), rank),
                "reading initializer dimensions",
            )?;
        }
        let mut dtype = 0;
        check(
            api,
            (api.GetTensorElementType.unwrap())(info, &mut dtype),
            "reading initializer type",
        )?;
        let mut count = 0;
        check(
            api,
            (api.GetTensorShapeElementCount.unwrap())(info, &mut count),
            "reading initializer count",
        )?;
        let mut data = ptr::null();
        if dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING {
            check(
                api,
                (api.GetTensorData.unwrap())(value, &mut data),
                "reading initializer data",
            )?;
        }
        Ok(InitData {
            data,
            shape,
            dtype,
            count,
            owned: None,
        })
    })();
    unsafe { (api.ReleaseTensorTypeAndShapeInfo.unwrap())(info) };
    result
}

unsafe fn own_init_data(source: &InitData) -> Result<InitData, String> {
    if source.owned.is_some() || source.data.is_null() {
        return Ok(source.clone());
    }
    let dtype = onnx_runtime_ir::DataType::from_onnx(source.dtype as i32)
        .ok_or_else(|| format!("initializer has unsupported dtype {}", source.dtype))?;
    let bytes = dtype
        .checked_storage_bytes(source.count)
        .ok_or_else(|| "initializer byte count overflows".to_string())?;
    let owned = crate::shared_initializers::own(
        unsafe { std::slice::from_raw_parts(source.data.cast::<u8>(), bytes) },
        source.dtype,
        &source.shape,
    )?;
    Ok(InitData {
        data: owned.as_ptr().cast(),
        shape: source.shape.clone(),
        dtype: source.dtype,
        count: source.count,
        owned: Some(owned),
    })
}

fn element_byte_size(dtype: ort::ONNXTensorElementDataType) -> usize {
    onnx_runtime_ir::DataType::from_onnx(dtype as i32).map_or(0, |dtype| dtype.byte_size())
}

unsafe fn collect_attributes(api: &ort::OrtApi, node: *const ort::OrtNode, desc: &mut NodeDesc) {
    let mut count = 0;
    unsafe { (api.Node_GetNumAttributes.unwrap())(node, &mut count) };
    let mut attrs = vec![ptr::null(); count];
    if count != 0 {
        unsafe { (api.Node_GetAttributes.unwrap())(node, attrs.as_mut_ptr(), count) };
    }
    for attr in attrs {
        if attr.is_null() {
            continue;
        }
        let mut name = ptr::null();
        unsafe { (api.OpAttr_GetName.unwrap())(attr, &mut name) };
        let name = cstr(name);
        let mut ty = 0;
        unsafe { (api.OpAttr_GetType.unwrap())(attr, &mut ty) };
        if ty == ort::OrtOpAttrType_ORT_OP_ATTR_INT {
            if let Some(value) = unsafe { read_scalar::<i64>(api, attr, ty) } {
                desc.ints.insert(name, value);
            }
        } else if ty == ort::OrtOpAttrType_ORT_OP_ATTR_FLOAT {
            if let Some(value) = unsafe { read_scalar::<f32>(api, attr, ty) } {
                desc.floats.insert(name, value);
            }
        } else if ty == ort::OrtOpAttrType_ORT_OP_ATTR_INTS {
            if let Some(value) = unsafe { read_array::<i64>(api, attr, ty) } {
                desc.int_arrays.insert(name, value);
            }
        } else if ty == ort::OrtOpAttrType_ORT_OP_ATTR_FLOATS {
            if let Some(value) = unsafe { read_array::<f32>(api, attr, ty) } {
                desc.float_arrays.insert(name, value);
            }
        } else if ty == ort::OrtOpAttrType_ORT_OP_ATTR_STRING {
            if let Some(value) = unsafe { read_string(api, attr, ty) } {
                desc.strings.insert(name, value);
            }
        } else if ty == ort::OrtOpAttrType_ORT_OP_ATTR_STRINGS {
            if let Some(value) = unsafe { read_string(api, attr, ty) } {
                desc.string_arrays.insert(
                    name,
                    value.split_terminator('\0').map(str::to_owned).collect(),
                );
            }
        } else if ty == ort::OrtOpAttrType_ORT_OP_ATTR_TENSOR
            && let Some(value) = unsafe { read_tensor_attr(api, attr) }
        {
            desc.tensors.insert(name, value);
        }
    }
}

unsafe fn read_scalar<T: Copy + Default>(
    api: &ort::OrtApi,
    attr: *const ort::OrtOpAttr,
    ty: ort::OrtOpAttrType,
) -> Option<T> {
    let mut value = T::default();
    let mut written = 0;
    let status = unsafe {
        (api.ReadOpAttr.unwrap())(
            attr,
            ty,
            (&mut value as *mut T).cast(),
            std::mem::size_of::<T>(),
            &mut written,
        )
    };
    if status.is_null() {
        Some(value)
    } else {
        unsafe { release_status(api, status) };
        None
    }
}

unsafe fn read_array<T: Copy + Default>(
    api: &ort::OrtApi,
    attr: *const ort::OrtOpAttr,
    ty: ort::OrtOpAttrType,
) -> Option<Vec<T>> {
    let mut bytes = 0;
    unsafe {
        release_status(
            api,
            (api.ReadOpAttr.unwrap())(attr, ty, ptr::null_mut(), 0, &mut bytes),
        )
    };
    let mut result = vec![T::default(); bytes / std::mem::size_of::<T>()];
    let mut written = 0;
    let status = unsafe {
        (api.ReadOpAttr.unwrap())(attr, ty, result.as_mut_ptr().cast(), bytes, &mut written)
    };
    if status.is_null() {
        Some(result)
    } else {
        unsafe { release_status(api, status) };
        None
    }
}

unsafe fn read_string(
    api: &ort::OrtApi,
    attr: *const ort::OrtOpAttr,
    ty: ort::OrtOpAttrType,
) -> Option<String> {
    let mut bytes = 0;
    unsafe {
        release_status(
            api,
            (api.ReadOpAttr.unwrap())(attr, ty, ptr::null_mut(), 0, &mut bytes),
        )
    };
    let mut result = vec![0; bytes];
    let mut written = 0;
    let status = unsafe {
        (api.ReadOpAttr.unwrap())(attr, ty, result.as_mut_ptr().cast(), bytes, &mut written)
    };
    if status.is_null() {
        result.truncate(written.min(bytes));
        String::from_utf8(result).ok()
    } else {
        unsafe { release_status(api, status) };
        None
    }
}

unsafe fn read_tensor_attr(api: &ort::OrtApi, attr: *const ort::OrtOpAttr) -> Option<ConstTensor> {
    let mut value = ptr::null_mut();
    let status = unsafe { (api.OpAttr_GetTensorAttributeAsOrtValue.unwrap())(attr, &mut value) };
    if !status.is_null() || value.is_null() {
        unsafe { release_status(api, status) };
        return None;
    }
    let result = unsafe { initializer_data(api, value) }
        .ok()
        .and_then(|data| {
            let width = element_byte_size(data.dtype);
            (!data.data.is_null())
                .then(|| data.count.checked_mul(width))
                .flatten()
                .filter(|_| width != 0)
                .map(|bytes| ConstTensor {
                    data: unsafe { std::slice::from_raw_parts(data.data.cast(), bytes) }.to_vec(),
                    shape: data.shape,
                    dtype: data.dtype,
                    count: data.count,
                })
        });
    unsafe { (api.ReleaseValue.unwrap())(value) };
    result
}

fn cstr(value: *const c_char) -> String {
    if value.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(value).to_string_lossy().into_owned() }
    }
}

unsafe fn value_name(api: &ort::OrtApi, value: *const ort::OrtValueInfo) -> Result<String, String> {
    let mut name = ptr::null();
    check(
        api,
        unsafe { (api.GetValueInfoName.unwrap())(value, &mut name) },
        "reading initializer name",
    )?;
    Ok(cstr(name))
}

fn check(api: &ort::OrtApi, status: *mut ort::OrtStatus, what: &str) -> Result<(), String> {
    if status.is_null() {
        return Ok(());
    }
    let message = unsafe { cstr((api.GetErrorMessage.unwrap())(status)) };
    unsafe { release_status(api, status) };
    Err(format!("{what}: {message}"))
}

unsafe fn release_status(api: &ort::OrtApi, status: *mut ort::OrtStatus) {
    if !status.is_null() {
        unsafe { (api.ReleaseStatus.unwrap())(status) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{DataType, Graph, Node};

    fn output(name: &str) -> OutRef {
        OutRef {
            name: name.to_string(),
            external: false,
            ctx_index: 0,
            otype: 0,
        }
    }

    fn node(op_type: &str, inputs: Vec<TensorRef>, outputs: Vec<OutRef>) -> NodeDesc {
        let mut node = NodeDesc::new(
            op_type.to_string(),
            String::new(),
            13,
            crate::registry::CompileShapeSafety::Shapeless,
        );
        node.inputs = inputs;
        node.outputs = outputs;
        node
    }

    fn test_node(op_type: &str, inputs: &[&str], name: &str) -> NodeDesc {
        node(
            op_type,
            inputs
                .iter()
                .map(|name| tensor_ref((*name).to_string(), Src::Intermediate, 0, None))
                .collect(),
            vec![output(name)],
        )
    }

    fn assert_no_capture(nodes: &[NodeDesc]) {
        assert!(!crate::compiled::decode_enabled(false, nodes));
        assert!(!crate::compiled::prefill_enabled(false, nodes));
        assert!(!crate::compiled::general_enabled(false, nodes));
    }

    #[test]
    fn shared_mmap_min_bytes_defaults_on_and_supports_opt_out() {
        assert_eq!(shared_mmap_min_bytes(None), Some(4096));
        assert_eq!(shared_mmap_min_bytes(Some("")), Some(4096));
        assert_eq!(shared_mmap_min_bytes(Some("   ")), Some(4096));
        assert_eq!(shared_mmap_min_bytes(Some("0")), None);
        assert_eq!(shared_mmap_min_bytes(Some("invalid")), None);
        assert_eq!(shared_mmap_min_bytes(Some("1048576")), Some(1_048_576));
    }

    #[test]
    fn initializer_integer_ranges_keep_their_compiled_route() {
        let mut range = test_node("Range", &["start", "limit", "delta"], "range");
        range.outputs[0].otype =
            crate::sys::ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        for input in &mut range.inputs {
            input.source = Src::Initializer;
            input.constant = false; // Initializer provenance is sufficient.
        }
        let mut plan = Plan::new(vec![range]);
        fence_live_shape_values(&mut plan);
        assert!(matches!(
            plan.nodes[0].compile_shape_safety,
            crate::registry::CompileShapeSafety::Shapeless
        ));
    }

    #[test]
    fn live_tiles_are_eager_regardless_of_source_or_shape_provenance() {
        for source in [Src::CtxInput, Src::Intermediate] {
            for shape_const in [false, true] {
                let mut tile = test_node("Tile", &["data", "repeats"], "tiled");
                tile.inputs[1].source = source;
                tile.inputs[1].shape_const = shape_const;
                let mut plan = Plan::new(vec![tile]);
                assert!(!plan.native_attention_decode);
                fence_live_shape_values(&mut plan);
                assert!(matches!(
                    plan.nodes[0].compile_shape_safety,
                    crate::registry::CompileShapeSafety::EagerOnly { .. }
                ));
                assert_no_capture(&plan.nodes);
            }
        }
    }

    #[test]
    fn live_tile_fences_recurse_without_inheriting_native_ownership() {
        for parent in ["If", "Loop", "Scan"] {
            let mut inner = test_node(parent, &[], "inner_output");
            inner.subgraphs.push(SubgraphDesc {
                local_initializer_names: Vec::new(),
                attr_name: "body".into(),
                input_names: vec![],
                output_names: vec!["tiled".into()],
                nodes: vec![test_node("Tile", &["data", "repeats"], "tiled")],
            });
            let mut outer = test_node("If", &["condition"], "outer_output");
            outer.subgraphs.push(SubgraphDesc {
                local_initializer_names: Vec::new(),
                attr_name: "then_branch".into(),
                input_names: vec![],
                output_names: vec!["inner_output".into()],
                nodes: vec![inner],
            });
            let mut nodes = native_position_nodes(true);
            nodes.push(outer);
            let mut plan = Plan::new(nodes);
            assert!(plan.native_attention_decode);
            fence_live_shape_values(&mut plan);
            let outer = plan.nodes.last().unwrap();
            let inner = &outer.subgraphs[0].nodes[0];
            let tile = &inner.subgraphs[0].nodes[0];
            for node in [outer, inner, tile] {
                assert!(matches!(
                    node.compile_shape_safety,
                    crate::registry::CompileShapeSafety::EagerOnly { .. }
                ));
            }
            assert_no_capture(&plan.nodes);
        }
    }

    fn native_position_nodes(expand: bool) -> Vec<NodeDesc> {
        let mut range = test_node("Range", &["start", "limit", "step"], "range");
        range.inputs[2].constant = true;
        let mut nodes = vec![
            test_node("Add", &["start", "length"], "limit"),
            range,
            test_node("Unsqueeze", &["range", "axes"], "positions"),
            test_node("Concat", &["one", "batch"], "repeats"),
        ];
        let positions = if expand {
            nodes.push(test_node("Expand", &["positions", "shape"], "expanded"));
            "expanded"
        } else {
            "positions"
        };
        nodes.push(test_node("Tile", &[positions, "repeats"], "tiled"));
        for node in &mut nodes {
            node.outputs[0].otype =
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        }
        nodes.push(test_node(
            "MultiHeadAttention",
            &["q", "k", "v"],
            "attention",
        ));
        let mut quantized = test_node("MatMulNBits", &["x", "w", "s"], "quantized");
        quantized.ints.insert("bits".into(), 8);
        nodes.push(quantized);
        while nodes.len() <= 32 {
            nodes.push(test_node(
                "Add",
                &["a", "b"],
                &format!("filler_{}", nodes.len()),
            ));
        }
        nodes
    }

    #[test]
    fn only_unchanged_exact_native_position_proof_exempts_live_tile() {
        for (exact, source, shape_const) in [
            (true, Src::CtxInput, false),
            (true, Src::CtxInput, true),
            (true, Src::Intermediate, false),
            (true, Src::Intermediate, true),
            (false, Src::CtxInput, false),
            (false, Src::CtxInput, true),
            (false, Src::Intermediate, false),
            (false, Src::Intermediate, true),
        ] {
            let mut nodes = native_position_nodes(exact);
            let tile = nodes
                .iter_mut()
                .find(|node| node.op_type == "Tile")
                .unwrap();
            tile.inputs[1].source = source;
            tile.inputs[1].shape_const = shape_const;
            let mut plan = Plan::new(nodes);
            assert_eq!(plan.native_attention_decode, exact);
            let previous_routes = (
                crate::compiled::decode_enabled(false, &plan.nodes),
                crate::compiled::prefill_enabled(false, &plan.nodes),
                crate::compiled::general_enabled(false, &plan.nodes),
            );
            // Reproduce the conservative registry descriptor before native context is known.
            let tile = plan
                .nodes
                .iter_mut()
                .find(|node| node.op_type == "Tile")
                .unwrap();
            assert_eq!(
                tile.outputs[0].otype,
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
            );
            tile.compile_shape_safety = crate::registry::CompileShapeSafety::EagerOnly {
                reason: "live Tile before native context",
            };
            fence_live_shape_values(&mut plan);
            let tile = plan
                .nodes
                .iter()
                .find(|node| node.op_type == "Tile")
                .unwrap();
            if exact {
                assert_eq!(
                    tile.compile_shape_safety,
                    crate::registry::CompileShapeSafety::Shapeless
                );
                assert_eq!(
                    (
                        crate::compiled::decode_enabled(false, &plan.nodes),
                        crate::compiled::prefill_enabled(false, &plan.nodes),
                        crate::compiled::general_enabled(false, &plan.nodes),
                    ),
                    previous_routes
                );
            } else {
                assert_no_capture(&plan.nodes);
            }
        }
        let mut ambiguous = native_position_nodes(true);
        ambiguous.push(test_node("Tile", &["data", "other_repeats"], "other_tile"));
        let mut plan = Plan::new(ambiguous);
        assert!(!plan.native_attention_decode);
        fence_live_shape_values(&mut plan);
        assert_no_capture(&plan.nodes);
    }

    #[test]
    fn live_integer_range_keeps_the_exact_native_position_exception() {
        for exact in [false, true] {
            let mut nodes = native_position_nodes(exact);
            nodes
                .iter_mut()
                .find(|node| node.op_type == "Range")
                .unwrap()
                .compile_shape_safety = crate::registry::CompileShapeSafety::EagerOnly {
                reason: "live integer Range",
            };
            let mut plan = Plan::new(nodes);
            assert_eq!(plan.native_attention_decode, exact);
            fence_live_shape_values(&mut plan);
            let range = plan
                .nodes
                .iter()
                .find(|node| node.op_type == "Range")
                .unwrap();
            assert_eq!(range.compile_shape_safety.allows_shapeless(), exact);
        }
    }

    #[test]
    fn constant_tiles_keep_their_geometry_specific_capture_policy() {
        for safety in [
            crate::registry::CompileShapeSafety::Shapeless,
            crate::registry::CompileShapeSafety::ShapeKeyedOnly {
                reason: "symbolic constant Tile",
            },
            crate::registry::CompileShapeSafety::EagerOnly {
                reason: "wide empty constant Tile",
            },
        ] {
            for hoisted in [false, true] {
                let mut tile = test_node("Tile", &["data", "repeats"], "tiled");
                tile.inputs[1].source = if hoisted {
                    Src::CtxInput
                } else {
                    Src::Initializer
                };
                tile.inputs[1].constant = hoisted;
                tile.compile_shape_safety = safety;
                let mut plan = Plan::new(vec![tile]);
                fence_live_shape_values(&mut plan);
                assert_eq!(plan.nodes[0].compile_shape_safety, safety);
            }
        }
    }

    #[test]
    fn native_position_near_misses_never_restore_live_tile_capture() {
        for mismatch in [
            "step",
            "repeat_producer",
            "range_input",
            "size",
            "bits",
            "attention",
        ] {
            let mut nodes = native_position_nodes(true);
            match mismatch {
                "step" => {
                    nodes
                        .iter_mut()
                        .find(|n| n.op_type == "Range")
                        .unwrap()
                        .inputs[2]
                        .constant = false
                }
                "repeat_producer" => {
                    nodes
                        .iter_mut()
                        .find(|n| n.op_type == "Concat")
                        .unwrap()
                        .op_type = "Identity".into()
                }
                "range_input" => {
                    nodes
                        .iter_mut()
                        .find(|n| n.op_type == "Unsqueeze")
                        .unwrap()
                        .inputs[0]
                        .name = "not_range".into()
                }
                "size" => nodes.truncate(7),
                "bits" => {
                    nodes
                        .iter_mut()
                        .find(|n| n.op_type == "MatMulNBits")
                        .unwrap()
                        .ints
                        .insert("bits".into(), 4);
                }
                "attention" => nodes.retain(|n| n.op_type != "MultiHeadAttention"),
                _ => unreachable!(),
            }
            let mut plan = Plan::new(nodes);
            assert!(!plan.native_attention_decode, "{mismatch}");
            fence_live_shape_values(&mut plan);
            assert_no_capture(&plan.nodes);
        }
    }

    #[test]
    fn boundaries_preserve_optional_slots_and_original_indices() {
        let input = ValueId(0);
        let output = ValueId(1);
        let snapshot = OrtGraphSnapshot {
            ir: Graph::new(),
            onnx_ir_version: 0,
            nodes: HashMap::new(),
            values: HashMap::from([
                (
                    input,
                    crate::ort_graph::ValueMetadata {
                        name: "input".to_string(),
                        type_kind: crate::ort_graph::ValueTypeKind::Unknown,
                        tensor: None,
                    },
                ),
                (
                    output,
                    crate::ort_graph::ValueMetadata {
                        name: "output".to_string(),
                        type_kind: crate::ort_graph::ValueTypeKind::Unknown,
                        tensor: None,
                    },
                ),
            ]),
            node_by_ort_id: HashMap::new(),
            value_by_name: HashMap::new(),
            graph_input_slots: vec![None, Some(input)],
            graph_output_slots: vec![None, Some(output)],
            initializers: HashMap::new(),
            node_schema_versions: HashMap::new(),
            subgraphs: HashMap::new(),
        };
        assert_eq!(snapshot.graph_input_slots, vec![None, Some(input)]);
        assert_eq!(snapshot.graph_output_slots, vec![None, Some(output)]);
    }

    #[test]
    fn constant_property_keeps_context_and_owned_origins_distinct() {
        let mut input = tensor_ref("shape".into(), Src::CtxInput, 0, None);
        assert!(!input.is_constant_initializer());
        input.constant = true;
        assert!(input.is_constant_initializer());
        input.source = Src::Intermediate;
        assert!(!input.is_constant_initializer());
        input.source = Src::Initializer;
        input.constant = false;
        assert!(input.is_constant_initializer());
    }

    #[test]
    fn context_initializer_bank_discards_compile_address() {
        let source = InitData {
            data: std::ptr::dangling::<u8>().cast(),
            shape: vec![4096],
            dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            count: 4096,
            owned: None,
        };
        assert!(!compile_literal(&source));
        let metadata = context_initializer_metadata(&source);
        let input = InitializerBinding::Context { index: 7, metadata }.tensor("bank".into());
        assert!(input.source == Src::CtxInput && input.constant);
        assert_eq!(input.ctx_index, 7);
        let metadata = input.init.unwrap();
        assert!(metadata.data.is_null() && metadata.owned.is_none());
        assert_eq!(metadata.shape, [4096]);
        assert_eq!(metadata.count, 4096);
    }

    #[test]
    fn context_initializer_literals_keep_owned_shape_data() {
        let bytes = vec![2i64, 3];
        let source = InitData {
            data: bytes.as_ptr().cast(),
            shape: vec![2],
            dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
            count: 2,
            owned: None,
        };
        assert!(compile_literal(&source));
        let owned = unsafe { own_init_data(&source) }.unwrap();
        drop(bytes);
        let input = InitializerBinding::Context {
            index: 4,
            metadata: context_initializer_metadata(&owned),
        }
        .tensor("shape".into());
        assert!(input.source == Src::CtxInput && input.constant);
        assert_eq!(input.ctx_index, 4);
        let metadata = input.init.unwrap();
        assert!(metadata.owned.is_some());
        assert_eq!(
            unsafe { std::ptr::read_unaligned(metadata.data.cast::<i64>()) },
            2
        );
        assert_eq!(
            unsafe { std::ptr::read_unaligned(metadata.data.cast::<i64>().add(1)) },
            3
        );
        let boundary = InitData {
            count: 16,
            ..source.clone()
        };
        assert!(compile_literal(&boundary));
        assert!(!compile_literal(&InitData {
            count: 17,
            ..boundary
        }));
    }

    #[test]
    fn context_initializer_lexical_binding_survives_scope_and_local_shadow() {
        let local = ValueId(0);
        let snapshot = OrtGraphSnapshot {
            ir: onnx_runtime_ir::Graph::new(),
            onnx_ir_version: 9,
            nodes: HashMap::new(),
            values: HashMap::from([(
                local,
                crate::ort_graph::ValueMetadata {
                    name: "bank".into(),
                    type_kind: crate::ort_graph::ValueTypeKind::Unknown,
                    tensor: None,
                },
            )]),
            node_by_ort_id: HashMap::new(),
            value_by_name: HashMap::new(),
            graph_input_slots: Vec::new(),
            graph_output_slots: Vec::new(),
            initializers: HashMap::new(),
            node_schema_versions: HashMap::new(),
            subgraphs: HashMap::new(),
        };
        let source = InitData {
            data: ptr::null(),
            shape: vec![4096],
            dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            count: 4096,
            owned: None,
        };
        let outer = HashMap::from([(
            "bank".into(),
            InitializerBinding::Context {
                index: 6,
                metadata: source,
            },
        )]);
        let mut sidecars = GraphSidecars {
            nodes: HashMap::new(),
            initializers: HashMap::new(),
            subgraphs: HashMap::new(),
        };
        let inherited = initializer_scope(&snapshot, &sidecars, &outer).unwrap();
        assert!(inherited["bank"].tensor("bank".into()).source == Src::CtxInput);
        assert_eq!(inherited["bank"].tensor("bank".into()).ctx_index, 6);
        let local_bytes = [1.0f32];
        sidecars.initializers.insert(
            local,
            InitData {
                data: local_bytes.as_ptr().cast(),
                shape: vec![1],
                dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                count: 1,
                owned: None,
            },
        );
        let shadowed = initializer_scope(&snapshot, &sidecars, &outer).unwrap();
        let local = shadowed["bank"].tensor("bank".into());
        assert!(local.source == Src::Initializer && !local.constant);
        assert!(local.init.unwrap().owned.is_some());
        assert!(outer["bank"].tensor("bank".into()).source == Src::CtxInput);
    }

    #[test]
    fn initializer_copy_owns_bytes() {
        let bytes = [1u8, 2, 3, 4];
        let source = InitData {
            data: bytes.as_ptr().cast(),
            shape: vec![4],
            dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
            count: bytes.len(),
            owned: None,
        };
        let copied = unsafe { own_init_data(&source) }.unwrap();
        assert_eq!(&copied.owned.as_deref().unwrap()[..], bytes);
        assert_ne!(copied.data, source.data);
    }

    #[test]
    fn shape_constants_flow_into_nested_enclosing_capture() {
        let outer = tensor_ref("outer_shape".to_string(), Src::Initializer, 0, None);
        let nested = node(
            "Cast",
            vec![tensor_ref(
                "outer_shape".to_string(),
                Src::Intermediate,
                0,
                None,
            )],
            vec![output("nested_out")],
        );
        let mut parent = node("If", vec![outer], vec![output("parent_out")]);
        parent.subgraphs.push(SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "then_branch".to_string(),
            input_names: vec!["formal".to_string()],
            output_names: vec!["nested_out".to_string()],
            nodes: vec![nested],
        });
        let mut nodes = vec![parent];
        mark_shape_constants(&mut nodes, &HashSet::from(["outer_shape".to_string()]));
        assert!(nodes[0].inputs[0].shape_const);
        assert!(nodes[0].subgraphs[0].nodes[0].inputs[0].shape_const);
    }

    #[test]
    fn ir_topological_order_is_stable_over_insertion_order() {
        let mut graph = Graph::new();
        let input = graph.create_named_value("input", DataType::Float32, vec![]);
        let intermediate = graph.create_named_value("intermediate", DataType::Float32, vec![]);
        let output = graph.create_named_value("output", DataType::Float32, vec![]);
        let consumer = graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(intermediate)],
            vec![output],
        ));
        let producer = graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(input)],
            vec![intermediate],
        ));
        assert_eq!(graph.topological_order().unwrap(), vec![producer, consumer]);
    }

    #[test]
    fn context_initializer_fp16_bf16_literals_feed_qwen4_hc_down_act() {
        const FP16: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        const BF16: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
        const I64: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;

        let make_ctx_literal =
            |name: &str, idx: usize, dtype: ort::ONNXTensorElementDataType, raw: &[u8]| {
                let count = raw.len() / if dtype == I64 { 8 } else { 2 };
                let source = InitData {
                    data: raw.as_ptr().cast(),
                    shape: vec![count as i64],
                    dtype,
                    count,
                    owned: None,
                };
                assert!(compile_literal(&source));
                let owned = unsafe { own_init_data(&source) }.unwrap();
                InitializerBinding::Context {
                    index: idx,
                    metadata: context_initializer_metadata(&owned),
                }
                .tensor(name.to_string())
            };

        // Both FP16 and BF16 scalar/small literals are retained; >16 elements are rejected.
        let bf16_four = half::bf16::from_f32(4.0).to_bits().to_le_bytes();
        let bf16_ref = make_ctx_literal("bf16_four", 1, BF16, &bf16_four);
        assert!(bf16_ref.init.as_ref().unwrap().owned.is_some());
        assert!(!compile_literal(&InitData {
            data: ptr::null(),
            shape: vec![17],
            dtype: FP16,
            count: 17,
            owned: None,
        }));
        assert!(!compile_literal(&InitData {
            data: ptr::null(),
            shape: vec![17],
            dtype: BF16,
            count: 17,
            owned: None,
        }));

        let fp16_four = half::f16::from_f32(4.0).to_bits().to_le_bytes();
        let fp16_two = half::f16::from_f32(2.0).to_bits().to_le_bytes();
        let split_sizes: Vec<u8> = [256i64, 4i64]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let c4 = make_ctx_literal("c4", 2, FP16, &fp16_four);
        let c2 = make_ctx_literal("c2", 3, FP16, &fp16_two);
        let sizes = make_ctx_literal("split_sizes", 4, I64, &split_sizes);

        let out = |name: &str, external: bool| OutRef {
            name: name.to_string(),
            otype: FP16,
            ctx_index: if external { 0 } else { usize::MAX },
            external,
        };
        let inter = |name: &str| tensor_ref(name.to_string(), Src::Intermediate, 0, None);

        let mut split = node(
            "Split",
            vec![tensor_ref("raw260".into(), Src::CtxInput, 0, None), sizes],
            vec![out("a", false), out("b", false)],
        );
        split.ints.insert("axis".into(), -1);
        split.compile_shape_safety = crate::registry::CompileShapeSafety::ShapeKeyedOnly {
            reason: "Split is shape-keyed",
        };
        let mut nodes = vec![
            split,
            node("Div", vec![inter("a"), c4.clone()], vec![out("d0", false)]),
            node("Sigmoid", vec![inter("d0")], vec![out("s0", false)]),
            node(
                "Mul",
                vec![inter("d0"), inter("s0")],
                vec![out("down_silu", true)],
            ),
            node("Div", vec![inter("b"), c4], vec![out("d1", false)]),
            node("Sigmoid", vec![inter("d1")], vec![out("s1", false)]),
            node("Mul", vec![inter("s1"), c2], vec![out("inject_w", true)]),
        ];
        crate::ops::qwen4_fusion::fuse_plan_nodes_unconditional(&mut nodes, false, false);
        assert!(
            nodes.iter().any(|n| n.op_type == "Qwen4HcDownAct"),
            "context-bound FP16 scalar initializers must fuse into Qwen4HcDownAct"
        );
    }

    #[test]
    fn annotate_sparse_indexer_order_marks_internal_spa_slot9_only() {
        const I32: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
        const FP16: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        const BF16: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
        let out_ref = |name: &str, external: bool| OutRef {
            name: name.to_string(),
            otype: I32,
            ctx_index: if external { 0 } else { usize::MAX },
            external,
        };
        let inter = |name: &str| tensor_ref(name.to_string(), Src::Intermediate, 0, None);
        let fp16_dtypes: HashMap<String, u32> =
            (0..=4).map(|i| (format!("in_{i}"), FP16)).collect();
        let bf16_dtypes: HashMap<String, u32> =
            (0..=4).map(|i| (format!("in_{i}"), BF16)).collect();
        let mk_indexer = |external: bool| {
            let mut n = node(
                "PackedSparseAttentionIndexer",
                vec![],
                vec![out_ref("idx", external), out_ref("cnt", false)],
            );
            n.domain = "com.microsoft".to_string();
            n
        };
        let mk_spa = |idx_slot: usize, cnt_ref: TensorRef| {
            let mut inputs = (0..11)
                .map(|i| tensor_ref(format!("in_{i}"), Src::CtxInput, i, None))
                .collect::<Vec<_>>();
            inputs[idx_slot] = inter("idx");
            if idx_slot != 10 {
                inputs[10] = cnt_ref;
            }
            let mut n = node("SparsePagedAttention", inputs, vec![out_ref("y", true)]);
            n.domain = "com.microsoft".to_string();
            n.ints.insert("num_heads".to_string(), 16);
            n.ints.insert("kv_num_heads".to_string(), 2);
            n
        };

        // Positive case: internal output consumed only by Qwen4 FP16 GQA-8 SparsePagedAttention
        // at slot 9 with slot 10 wired to the same indexer's counts output (slot 1).
        let mut nodes = vec![mk_indexer(false), mk_spa(9, inter("cnt"))];
        annotate_sparse_indexer_order(&mut nodes, &[], &fp16_dtypes);
        assert_eq!(nodes[0].ints.get("_ort_mlx_qsa_asc_order"), Some(&1));

        // BF16 SparsePagedAttention can take the order-sensitive gathered fallback -> keep descending.
        let mut nodes = vec![mk_indexer(false), mk_spa(9, inter("cnt"))];
        annotate_sparse_indexer_order(&mut nodes, &[], &bf16_dtypes);
        assert!(!nodes[0].ints.contains_key("_ort_mlx_qsa_asc_order"));

        // Non-GQA8 geometry can take the gathered fallback -> keep descending.
        let mut spa_other = mk_spa(9, inter("cnt"));
        spa_other.ints.insert("num_heads".to_string(), 8);
        let mut nodes = vec![mk_indexer(false), spa_other];
        annotate_sparse_indexer_order(&mut nodes, &[], &fp16_dtypes);
        assert!(!nodes[0].ints.contains_key("_ort_mlx_qsa_asc_order"));

        // Mismatched counts input at slot 10 could truncate a prefix -> keep descending order.
        let mut nodes = vec![
            mk_indexer(false),
            mk_spa(
                9,
                tensor_ref("ext_cnt".to_string(), Src::CtxInput, 10, None),
            ),
        ];
        annotate_sparse_indexer_order(&mut nodes, &[], &fp16_dtypes);
        assert!(!nodes[0].ints.contains_key("_ort_mlx_qsa_asc_order"));

        // External output must keep descending order.
        let mut nodes = vec![mk_indexer(true), mk_spa(9, inter("cnt"))];
        annotate_sparse_indexer_order(&mut nodes, &[], &fp16_dtypes);
        assert!(!nodes[0].ints.contains_key("_ort_mlx_qsa_asc_order"));

        // Subgraph output name matches idx (external=false in subgraph) -> keep descending order.
        let mut if_sub_out = node("If", vec![], vec![out_ref("if_out", true)]);
        if_sub_out.subgraphs.push(SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "then_branch".to_string(),
            input_names: Vec::new(),
            output_names: vec!["idx".to_string()],
            nodes: vec![mk_indexer(false), mk_spa(9, inter("cnt"))],
        });
        let mut nodes = vec![if_sub_out];
        annotate_sparse_indexer_order(&mut nodes, &[], &fp16_dtypes);
        assert!(
            !nodes[0].subgraphs[0].nodes[0]
                .ints
                .contains_key("_ort_mlx_qsa_asc_order")
        );

        // Consumer at wrong slot must keep descending order.
        let mut nodes = vec![mk_indexer(false), mk_spa(10, inter("cnt"))];
        annotate_sparse_indexer_order(&mut nodes, &[], &fp16_dtypes);
        assert!(!nodes[0].ints.contains_key("_ort_mlx_qsa_asc_order"));

        // Additional non-SPA consumer must keep descending order.
        let mut nodes = vec![
            mk_indexer(false),
            mk_spa(9, inter("cnt")),
            node("Identity", vec![inter("idx")], vec![out_ref("dup", true)]),
        ];
        annotate_sparse_indexer_order(&mut nodes, &[], &fp16_dtypes);
        assert!(!nodes[0].ints.contains_key("_ort_mlx_qsa_asc_order"));

        // Nested subgraph consumer must keep descending order.
        let mut if_node = node("If", vec![], vec![out_ref("if_out", true)]);
        if_node.subgraphs.push(SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "then_branch".to_string(),
            input_names: Vec::new(),
            output_names: vec!["sub_out".to_string()],
            nodes: vec![node(
                "Identity",
                vec![inter("idx")],
                vec![out_ref("sub_out", true)],
            )],
        });
        let mut nodes = vec![mk_indexer(false), mk_spa(9, inter("cnt")), if_node];
        annotate_sparse_indexer_order(&mut nodes, &[], &fp16_dtypes);
        assert!(!nodes[0].ints.contains_key("_ort_mlx_qsa_asc_order"));
    }
}
