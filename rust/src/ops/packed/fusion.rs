//! Private packed-weight consumers. Original decode/view nodes remain live for shared outputs.

use std::collections::HashMap;
use std::fmt::Write;

use super::super::matmul::fused::{self, KernelKind, Routing};
use super::{BFLOAT16, FLOAT, FLOAT16, INT64, PackedFormat, dequantize_input, gpu};
use crate::engine::{MlxError, NodeDesc, Src, TensorRef, TranslationContext, mlx_dtype_from_onnx};
use crate::registry::{CompileShapeSafety, NodeView};
use crate::sys::{mlx, ort};

#[derive(Clone)]
struct Permutation {
    dimensions: Vec<i32>,
    source_strides: Vec<usize>,
}

#[derive(Clone)]
pub(crate) struct FusedWeight {
    decode: NodeDesc,
    format: PackedFormat,
    shape: Vec<i32>,
    permutations: Vec<Permutation>,
    device_routes: Option<DeviceRouteProof>,
}

/// Sealed permission to construct lazy decode/view arrays inside a GPU region.
/// It never authorizes a decoded value as a region output.
#[derive(Clone, Copy)]
pub(crate) struct GpuLazyRegion(());

struct LazyPackedChain {
    producers: Vec<usize>,
    consumer: usize,
    expanded: Vec<String>,
}

/// Exclusive, scope-local producer chains proven to take the GPU-lazy decoder.
/// A shared/external/lexically captured value retains the old eager barrier.
pub(crate) struct LazyPackedProducers {
    chains: Vec<LazyPackedChain>,
}
impl LazyPackedProducers {
    pub(crate) fn certify(nodes: &[NodeDesc]) -> Self {
        let producers: HashMap<_, _> = nodes
            .iter()
            .enumerate()
            .flat_map(|(i, node)| node.outputs.iter().map(move |out| (out.name.as_str(), i)))
            .collect();
        let mut uses: HashMap<&str, Vec<(usize, usize)>> = HashMap::new();
        for (i, node) in nodes.iter().enumerate() {
            for (slot, input) in node
                .inputs
                .iter()
                .enumerate()
                .filter(|(_, input)| input.source != Src::Absent)
            {
                uses.entry(&input.name).or_default().push((i, slot));
            }
        }
        let mut chains = Vec::new();
        for (consumer, node) in nodes.iter().enumerate() {
            let Some(pattern) = &node.packed_weight else {
                continue;
            };
            if !pattern.supports_regional_capture(node) {
                continue;
            }
            let (root, mut value) = pattern.deferred_weight(node);
            let mut next = (consumer, 1);
            let mut path = Vec::new();
            let mut expanded = Vec::new();
            for _ in 0..=nodes.len() {
                let Some(&index) = producers.get(value) else {
                    break;
                };
                let producer = &nodes[index];
                if !producer.domain.is_empty()
                    || !producer.subgraphs.is_empty()
                    || !producer.tensors.is_empty()
                    || producer.outputs.len() != 1
                    || producer.outputs[0].external
                    || uses.get(value).is_none_or(|uses| uses.as_slice() != [next])
                    || nested_desc_captures_name(nodes, value)
                {
                    break;
                }
                path.push(index);
                expanded.push(value.to_string());
                if value == root {
                    if gpu_lazy_decode(producer) {
                        chains.push(LazyPackedChain {
                            producers: path,
                            consumer,
                            expanded,
                        });
                    }
                    break;
                }
                // Only actual Transpose views are certified here. Reshape has a
                // separate shape operand and deliberately keeps its old barrier.
                if producer.op_type != "Transpose" || producer.inputs.len() != 1 {
                    break;
                }
                next = (index, 0);
                value = &producer.inputs[0].name;
            }
        }
        Self { chains }
    }
    pub(crate) fn mask(&self, len: usize) -> Vec<bool> {
        let mut mask = vec![false; len];
        for chain in &self.chains {
            for &index in &chain.producers {
                mask[index] = true;
            }
        }
        mask
    }
    pub(crate) fn retain_same_span(&mut self, spans: &[Option<usize>]) -> bool {
        let before = self.chains.len();
        self.chains.retain(|chain| {
            spans[chain.consumer].is_some()
                && chain
                    .producers
                    .iter()
                    .all(|&index| spans[index] == spans[chain.consumer])
        });
        self.chains.len() != before
    }
    pub(crate) fn requirement(&self, range: std::ops::Range<usize>) -> Option<GpuLazyRegion> {
        self.chains
            .iter()
            .any(|chain| chain.producers.iter().any(|index| range.contains(index)))
            .then_some(GpuLazyRegion(()))
    }
    pub(crate) fn allows_outputs(&self, range: std::ops::Range<usize>, outputs: &[String]) -> bool {
        !self.chains.iter().any(|chain| {
            chain.producers.iter().any(|index| range.contains(index))
                && chain.expanded.iter().any(|name| outputs.contains(name))
        })
    }
}

fn gpu_lazy_decode(node: &NodeDesc) -> bool {
    if node.op_type != "DequantizePacked"
        || node.since_version != 29
        || node.inputs.len() != 1
        || node.outputs.len() != 1
        || !matches!(node.outputs[0].otype, FLOAT | FLOAT16 | BFLOAT16)
    {
        return false;
    }
    let Some(format) = node
        .strings
        .get("format")
        .and_then(|format| PackedFormat::parse(format).ok())
    else {
        return false;
    };
    if format.gpu_id().is_none() {
        return false;
    }
    let Some(shape) = node.int_arrays.get("shape") else {
        return false;
    };
    if shape.is_empty()
        || shape
            .iter()
            .any(|&dim| !(0..=i64::from(i32::MAX)).contains(&dim))
        || shape.last().unwrap() % format.geometry().0 as i64 != 0
    {
        return false;
    }
    let Ok(count) = super::element_count(shape, "GPU-lazy DequantizePacked") else {
        return false;
    };
    if count == 0 {
        return true;
    }
    let width = count.min(65536);
    // Same geometry as gpu::dequantize: this proves it cannot return None and
    // fall through to a Host decoder. Actual payload dtype/size still validate.
    i32::try_from(count.div_ceil(width)).is_ok()
}

/// Cold metadata adapter. Matching and live range arithmetic belong to shared IR.
struct RoutingGraph {
    graph: onnx_runtime_ir::Graph,
    values: HashMap<String, onnx_runtime_ir::ValueId>,
    references: HashMap<onnx_runtime_ir::ValueId, TensorRef>,
    region: std::collections::HashSet<onnx_runtime_ir::NodeId>,
}
impl RoutingGraph {
    fn new(producers: &HashMap<&str, &NodeDesc>) -> Self {
        use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef};
        let mut seen = std::collections::HashSet::new();
        let mut nodes: Vec<_> = producers
            .values()
            .copied()
            .filter(|node| seen.insert(*node as *const NodeDesc as usize))
            .collect();
        nodes.sort_by(|a, b| {
            let a = a
                .outputs
                .iter()
                .find(|out| !out.name.is_empty())
                .map_or("", |out| out.name.as_str());
            let b = b
                .outputs
                .iter()
                .find(|out| !out.name.is_empty())
                .map_or("", |out| out.name.as_str());
            a.cmp(b)
        });
        let mut result = Self {
            graph: Graph::new(),
            values: HashMap::new(),
            references: HashMap::new(),
            region: std::collections::HashSet::new(),
        };
        for node in &nodes {
            for output in node.outputs.iter().filter(|out| !out.name.is_empty()) {
                let id = result.graph.create_named_value(
                    &output.name,
                    DataType::from_onnx(output.otype as i32).unwrap_or(DataType::Undefined),
                    vec![],
                );
                result.graph.mark_value_shape_unknown(id);
                result.values.insert(output.name.clone(), id);
            }
        }
        for node in &nodes {
            for input in node
                .inputs
                .iter()
                .filter(|value| value.source != Src::Absent)
            {
                let id = if let Some(&id) = result.values.get(&input.name) {
                    id
                } else {
                    let id =
                        result
                            .graph
                            .create_named_value(&input.name, DataType::Undefined, vec![]);
                    result.graph.mark_value_shape_unknown(id);
                    result.values.insert(input.name.clone(), id);
                    id
                };
                result.references.entry(id).or_insert_with(|| input.clone());
                if input.is_constant_initializer() {
                    if let Some(init) = &input.init
                        && init.dtype == INT64
                        && init.count == 1
                        && !init.data.is_null()
                        && init.shape.iter().all(|&dim| dim == 1)
                    {
                        // SAFETY: InitData's captured count/dtype bound one live i64;
                        // the plan owns its bytes or a certified fixed context binding.
                        let value = unsafe { std::ptr::read_unaligned(init.data.cast::<i64>()) };
                        result.graph.value_mut(id).set_tensor_facts(
                            DataType::Int64,
                            onnx_runtime_ir::static_shape(init.shape.iter().map(|&d| d as usize)),
                        );
                        result.graph.set_initializer(
                            id,
                            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                                DataType::Int64,
                                init.shape.iter().map(|&d| d as usize).collect(),
                                value.to_le_bytes().to_vec(),
                            ))),
                        );
                    }
                } else if input.source != Src::Intermediate {
                    // A boundary value never borrows an enclosing producer's proof.
                    result.graph.add_input(id);
                }
            }
        }
        for source in nodes {
            let mut node = Node::new_with_output_slots(
                NodeId(0),
                &source.op_type,
                source
                    .inputs
                    .iter()
                    .map(|v| result.values.get(&v.name).copied())
                    .collect(),
                source
                    .outputs
                    .iter()
                    .map(|v| result.values.get(&v.name).copied())
                    .collect(),
            );
            node.domain = source.domain.clone();
            node.version = Some(i64::from(source.since_version));
            for (name, &value) in &source.ints {
                node.attributes.insert(name.clone(), Attribute::Int(value));
            }
            // Unknown attribute forms must not look absent to a semantic matcher.
            for name in source
                .floats
                .keys()
                .chain(source.int_arrays.keys())
                .chain(source.float_arrays.keys())
                .chain(source.strings.keys())
                .chain(source.string_arrays.keys())
                .chain(source.tensors.keys())
            {
                node.attributes
                    .entry(name.clone())
                    .or_insert(Attribute::String("non-integer attribute".into()));
            }
            let id = result.graph.insert_node(node);
            if source.subgraphs.is_empty() {
                result.region.insert(id);
            }
        }
        result
    }
}

#[derive(Clone)]
struct DeviceRouteProof {
    scores: TensorRef,
    proof: onnx_runtime_ir::index_provenance::TopKIndexProof,
}
impl DeviceRouteProof {
    fn decode_rows(&self, shape: &[i32], experts: i32) -> Option<i32> {
        let rows = self
            .proof
            .rows_per_index(shape, usize::try_from(experts).ok()?)
            .ok()?
            .get();
        let rows = i32::try_from(rows).ok()?;
        (1..=fused::SMALL_GROUP_ROWS)
            .contains(&rows)
            .then_some(rows)
    }
}
fn device_route_proof(input: &TensorRef, routing: &RoutingGraph) -> Option<DeviceRouteProof> {
    if input.source != Src::Intermediate {
        return None;
    }
    let proof = onnx_runtime_ir::index_provenance::TopKIndexProof::recognize(
        &routing.graph,
        *routing.values.get(&input.name)?,
        &routing.region,
    )
    .map_err(|reason| log::debug!("packed index provenance '{}': {reason}", input.name))
    .ok()?;
    let scores = routing.references.get(&proof.scores())?.clone();
    Some(DeviceRouteProof { scores, proof })
}

fn strides(shape: &[i32]) -> Option<Vec<usize>> {
    let mut result = vec![1; shape.len()];
    let mut size = 1usize;
    for (index, &dim) in shape.iter().enumerate().rev() {
        result[index] = size;
        size = size.checked_mul(usize::try_from(dim).ok()?)?;
    }
    Some(result)
}

fn literal_shape(value: &TensorRef, producers: &HashMap<&str, &NodeDesc>) -> Option<Vec<i64>> {
    if let Some(init) = &value.init
        && (value.source == Src::Initializer || value.constant)
        && init.dtype == INT64
        && init.shape.len() == 1
        && init.count <= 16
        && !init.data.is_null()
    {
        return Some(
            (0..init.count)
                .map(|index| unsafe {
                    std::ptr::read_unaligned(init.data.cast::<i64>().add(index))
                })
                .collect(),
        );
    }
    let node = producers.get(value.name.as_str())?;
    if !node.domain.is_empty() || node.op_type != "Constant" {
        return None;
    }
    let tensor = node.tensors.get("value")?;
    if tensor.dtype != INT64
        || tensor.shape.len() != 1
        || tensor.count > 16
        || tensor.data.len() != tensor.count * 8
    {
        return None;
    }
    Some(
        tensor
            .data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| i64::from_ne_bytes(*bytes))
            .collect(),
    )
}

fn reshape(shape: &[i32], requested: &[i64], allowzero: bool) -> Option<Vec<i32>> {
    let size = shape
        .iter()
        .try_fold(1i64, |size, &dim| size.checked_mul(i64::from(dim)))?;
    let mut inferred = None;
    let mut output = Vec::with_capacity(requested.len());
    let mut known = 1i64;
    for (index, &dim) in requested.iter().enumerate() {
        let dim = match dim {
            -1 if inferred.is_none() => {
                inferred = Some(index);
                1
            }
            0 if !allowzero => i64::from(*shape.get(index)?),
            dim if dim >= 0 => dim,
            _ => return None,
        };
        known = known.checked_mul(dim)?;
        output.push(i32::try_from(dim).ok()?);
    }
    if let Some(index) = inferred {
        if known == 0 || size % known != 0 {
            return None;
        }
        output[index] = i32::try_from(size / known).ok()?;
    } else if known != size {
        return None;
    }
    Some(output)
}

fn trace_weight(
    value: &TensorRef,
    producers: &HashMap<&str, &NodeDesc>,
    remaining: usize,
    zero_views: bool,
) -> Option<FusedWeight> {
    let node = *producers.get(value.name.as_str())?;
    if remaining == 0 || !node.domain.is_empty() || node.outputs.len() != 1 {
        return None;
    }
    if node.op_type == "DequantizePacked"
        && node.since_version == 29
        && node.inputs.len() == 1
        && matches!(node.outputs[0].otype, FLOAT | FLOAT16 | BFLOAT16)
    {
        let format = PackedFormat::parse(node.strings.get("format")?).ok()?;
        format.gpu_id()?;
        let shape = node
            .int_arrays
            .get("shape")?
            .iter()
            .map(|&dim| i32::try_from(dim).ok().filter(|&dim| dim >= 0))
            .collect::<Option<Vec<_>>>()?;
        if shape.is_empty()
            || *shape.last()? % format.geometry().0 as i32 != 0
            || strides(&shape).is_none()
        {
            return None;
        }
        return Some(FusedWeight {
            decode: node.clone(),
            format,
            shape,
            permutations: Vec::new(),
            device_routes: None,
        });
    }
    let input = node.inputs.first()?;
    let mut weight = trace_weight(input, producers, remaining - 1, zero_views)?;
    match node.op_type.as_str() {
        "Reshape" if node.inputs.len() == 2 => {
            weight.shape = reshape(
                &weight.shape,
                &literal_shape(&node.inputs[1], producers)?,
                node.ints.get("allowzero").copied().unwrap_or(0) != 0,
            )?;
        }
        "Transpose" if node.inputs.len() == 1 => {
            let rank = weight.shape.len();
            let default = (0..rank as i64).rev().collect::<Vec<_>>();
            let axes = node.int_arrays.get("perm").unwrap_or(&default);
            if axes.len() != rank {
                return None;
            }
            let mut sorted = axes.clone();
            sorted.sort_unstable();
            if sorted.iter().copied().ne(0..rank as i64)
                || (!zero_views && weight.shape.contains(&0))
            {
                return None;
            }
            let source = strides(&weight.shape)?;
            let shape = axes
                .iter()
                .map(|&axis| weight.shape[axis as usize])
                .collect();
            weight.permutations.push(Permutation {
                dimensions: shape,
                source_strides: axes.iter().map(|&axis| source[axis as usize]).collect(),
            });
            weight.shape = weight.permutations.last()?.dimensions.clone();
        }
        _ => return None,
    }
    Some(weight)
}

fn recognize_consumer(
    node: &NodeDesc,
    producers: &HashMap<&str, &NodeDesc>,
    routing: &RoutingGraph,
) -> Option<FusedWeight> {
    if !node.domain.is_empty()
        || !matches!(
            node.op_type.as_str(),
            "MatMul" | "Gemm" | "GroupedMatMul" | "Gather" | "Conv"
        )
        || (node.op_type == "GroupedMatMul" && node.since_version != 29)
        || node.outputs.len() != 1
    {
        return None;
    }
    let slot = usize::from(node.op_type != "Gather");
    let mut weight = trace_weight(
        node.inputs.get(slot)?,
        producers,
        producers.len() + 1,
        node.op_type == "GroupedMatMul",
    )?;
    if node.op_type == "GroupedMatMul" {
        weight.device_routes = device_route_proof(node.inputs.get(2)?, routing);
    }
    let shape_matches = if node.op_type == "Conv" {
        let shape = weight
            .shape
            .iter()
            .copied()
            .map(i64::from)
            .collect::<Vec<_>>();
        super::super::conv::packed_pointwise_profile(
            &shape,
            node.ints.get("group").copied().unwrap_or(1),
            node.int_arrays.get("strides").map(Vec::as_slice),
            node.int_arrays.get("pads").map(Vec::as_slice),
        )
    } else {
        weight.shape.len()
            == if node.op_type == "GroupedMatMul" {
                3
            } else {
                2
            }
    };
    (shape_matches
        && node.outputs[0].otype == weight.decode.outputs[0].otype
        && (node.op_type != "Gather"
            || matches!(node.ints.get("axis").copied().unwrap_or(0), 0 | -2)))
    .then_some(weight)
}

fn literal_shape_source(
    node: &NodeView,
    views: &[NodeView],
    supported: &[bool],
    producers: &HashMap<String, usize>,
) -> Option<Option<usize>> {
    let info = node.input_info(1)?;
    if info.dtype != INT64 || info.shape.len() != 1 || !(0..=16).contains(&info.shape[0]) {
        return None;
    }
    if node.is_const_int64(1) {
        return Some(None);
    }
    let source = *producers.get(node.input_names().get(1)?)?;
    let view = &views[source];
    (supported[source]
        && view.domain().is_empty()
        && view.op_type() == "Constant"
        && view.attr_tensor_dtype("value") == Some(INT64))
    .then_some(Some(source))
}

fn partition_region(
    consumer: usize,
    views: &[NodeView],
    supported: &[bool],
    producers: &HashMap<String, usize>,
) -> Option<Vec<usize>> {
    let node = &views[consumer];
    let op = node.op_type();
    if !supported[consumer]
        || !node.domain().is_empty()
        || node.num_outputs() != 1
        || !matches!(
            op.as_str(),
            "MatMul" | "Gemm" | "GroupedMatMul" | "Gather" | "Conv"
        )
        || (op == "GroupedMatMul" && node.since_version() != 29)
        || (op == "Gather" && !matches!(node.int_attr("axis", 0), 0 | -2))
    {
        return None;
    }
    let slot = usize::from(op != "Gather");
    let info = node.input_info(slot)?;
    let shape_matches = if op == "Conv" {
        let (have_strides, strides) = node.ints_attr("strides");
        let (have_pads, pads) = node.ints_attr("pads");
        super::super::conv::packed_pointwise_profile(
            &info.shape,
            node.int_attr("group", 1),
            have_strides.then_some(strides.as_slice()),
            have_pads.then_some(pads.as_slice()),
        )
    } else {
        info.shape.len() == if op == "GroupedMatMul" { 3 } else { 2 }
    };
    if !shape_matches
        || !matches!(info.dtype, FLOAT | FLOAT16 | BFLOAT16)
        || node.output_info(0)?.dtype != info.dtype
    {
        return None;
    }
    let mut value = node.input_names().get(slot)?.clone();
    let mut region = vec![consumer];
    for _ in 0..views.len() {
        let producer = *producers.get(&value)?;
        let view = &views[producer];
        if !supported[producer] || !view.domain().is_empty() || view.num_outputs() != 1 {
            return None;
        }
        region.push(producer);
        match view.op_type().as_str() {
            "DequantizePacked" if view.since_version() == 29 && gpu::has_decoder(view) => {
                if let Some(source) = view.input_names().first().and_then(|v| producers.get(v))
                    && supported[*source]
                    && views[*source].op_type() == "Constant"
                    && views[*source].domain().is_empty()
                {
                    region.push(*source);
                }
                region.sort_unstable();
                region.dedup();
                return Some(region);
            }
            "Transpose" if view.num_inputs() == 1 => {}
            "Reshape" if view.num_inputs() == 2 => {
                region.extend(literal_shape_source(view, views, supported, producers)?);
            }
            _ => return None,
        }
        value = view.input_names().first()?.clone();
    }
    None
}

pub(crate) fn fusion_enabled() -> bool {
    !std::env::var_os("ONNXRUNTIME_EP_MLX_NO_PACKED_FUSION")
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// Routed packed banks must never become decoded device boundary tensors.
/// Discover the complete source region even when its consumer was declined or
/// fusion was disabled: otherwise claiming only the decode expands every expert.
pub(crate) struct ProtectedRegion {
    pub nodes: Vec<usize>,
    pub internal_names: Vec<String>,
    pub certifiable: bool,
}

pub(crate) fn protected_grouped_regions(views: &[NodeView]) -> Vec<ProtectedRegion> {
    let producers: HashMap<_, _> = views
        .iter()
        .enumerate()
        .flat_map(|(index, view)| {
            view.output_names()
                .into_iter()
                .map(move |name| (name, index))
        })
        .collect();
    let capture_owners: Vec<_> = views
        .iter()
        .enumerate()
        .filter_map(|(index, view)| (!view.subgraphs().is_empty()).then_some(index))
        .collect();
    let all_supported = vec![true; views.len()];
    (0..views.len())
        .filter_map(|consumer| {
            let node = &views[consumer];
            if node.op_type() != "GroupedMatMul" || !node.domain().is_empty() {
                return None;
            }
            let mut name = node.input_names().get(1)?.clone();
            let mut region = vec![consumer];
            for _ in 0..views.len() {
                let producer = *producers.get(&name)?;
                let view = &views[producer];
                if !view.domain().is_empty() || view.num_outputs() != 1 {
                    return None;
                }
                region.push(producer);
                match view.op_type().as_str() {
                    "DequantizePacked" if view.since_version() == 29 && gpu::has_decoder(view) => {
                        let internal: Vec<_> = region
                            .iter()
                            .filter(|&&index| index != consumer)
                            .flat_map(|&index| views[index].output_names())
                            .collect();
                        let mut captured = false;
                        for &owner in &capture_owners {
                            if internal.iter().any(|name| {
                                nested_view_captures_name(std::slice::from_ref(&views[owner]), name)
                            }) {
                                captured = true;
                                region.push(owner);
                            }
                        }
                        region.sort_unstable();
                        region.dedup();
                        let certifiable = !captured
                            && partition_region(consumer, views, &all_supported, &producers)
                                .is_some();
                        return Some(ProtectedRegion {
                            nodes: region,
                            internal_names: internal,
                            certifiable,
                        });
                    }
                    "Transpose" | "Reshape" => {}
                    _ => return None,
                }
                name = view.input_names().first()?.clone();
            }
            None
        })
        .collect()
}

fn nested_view_captures_name(views: &[NodeView], name: &str) -> bool {
    let mut pending = views
        .iter()
        .flat_map(|node| node.subgraphs().into_iter().map(|(_, body)| body))
        .collect::<Vec<_>>();
    while let Some(body) = pending.pop() {
        let nodes = body.nodes();
        let shadowed =
            body.input_names().iter().any(|local| local == name)
                || nodes.iter().any(|node| {
                    node.output_names().iter().any(|local| local == name)
                        || node.input_names().iter().enumerate().any(|(slot, local)| {
                            local == name && node.is_constant_initializer(slot)
                        })
                });
        if shadowed {
            continue;
        }
        if body.output_names().iter().any(|value| value == name)
            || nodes
                .iter()
                .any(|node| node.input_names().iter().any(|value| value == name))
        {
            return true;
        }
        pending.extend(
            nodes
                .iter()
                .flat_map(|node| node.subgraphs().into_iter().map(|(_, body)| body)),
        );
    }
    false
}

fn nested_desc_captures_name(nodes: &[NodeDesc], name: &str) -> bool {
    let mut pending = nodes
        .iter()
        .flat_map(|node| node.subgraphs.iter())
        .collect::<Vec<_>>();
    while let Some(body) = pending.pop() {
        let shadowed = body.input_names.iter().any(|local| local == name)
            || body.nodes.iter().any(|node| {
                node.outputs.iter().any(|out| out.name == name)
                    || node
                        .inputs
                        .iter()
                        .any(|input| input.name == name && input.source == Src::Initializer)
            });
        if shadowed {
            continue;
        }
        if body.output_names.iter().any(|value| value == name)
            || body.nodes.iter().any(|node| {
                node.inputs
                    .iter()
                    .any(|input| input.source != Src::Absent && input.name == name)
            })
        {
            return true;
        }
        pending.extend(body.nodes.iter().flat_map(|node| node.subgraphs.iter()));
    }
    false
}

pub(crate) fn body_region_rejection(body: &crate::registry::GraphView) -> Option<String> {
    let regions = protected_grouped_regions(&body.nodes());
    let boundaries = body.output_names().into_iter().collect();
    // Region certification already includes recursive lexical capture owners.
    scoped_region_rejection(&regions, &boundaries, fusion_enabled())
}

fn scoped_region_rejection(
    regions: &[ProtectedRegion],
    boundaries: &std::collections::HashSet<String>,
    enabled: bool,
) -> Option<String> {
    regions.iter().find_map(|region| {
        (!enabled || !region.certifiable || region.internal_names.iter().any(|name| boundaries.contains(name)))
            .then(|| format!("body cannot retain a certified packed GroupedMatMul region (fusion enabled={enabled}, certifiable={}): decoded/view values {:?} must stay internal rather than become body outputs or lexical captures; enable packed fusion and preserve a complete encoded region, or leave the control-flow owner on the fallback provider", region.certifiable, region.internal_names))
    })
}

pub(crate) fn partition_regions(views: &[NodeView], supported: &[bool]) -> Vec<Vec<usize>> {
    if !fusion_enabled() || !views.iter().any(|v| v.op_type() == "DequantizePacked") {
        return Vec::new();
    }
    let producers = views
        .iter()
        .enumerate()
        .flat_map(|(index, view)| {
            view.output_names()
                .into_iter()
                .map(move |name| (name, index))
        })
        .collect();
    (0..views.len())
        .filter_map(|consumer| partition_region(consumer, views, supported, &producers))
        .collect()
}

fn routed_packed_source(
    node: &NodeDesc,
    producers: &HashMap<&str, &NodeDesc>,
    boundaries: &std::collections::HashSet<String>,
    scope_nodes: &[NodeDesc],
) -> Option<bool> {
    if node.op_type != "GroupedMatMul" || !node.domain.is_empty() {
        return None;
    }
    let mut input = node.inputs.get(1)?;
    let mut internal = true;
    for _ in 0..producers.len() {
        let source = producers.get(input.name.as_str())?;
        if !source.domain.is_empty() {
            return None;
        }
        internal &= source.outputs.iter().all(|out| {
            !out.external
                && !boundaries.contains(&out.name)
                && !nested_desc_captures_name(scope_nodes, &out.name)
        });
        match source.op_type.as_str() {
            "DequantizePacked" => {
                return (source.since_version == 29
                    && source
                        .outputs
                        .first()
                        .is_some_and(|out| matches!(out.otype, FLOAT | FLOAT16 | BFLOAT16))
                    && source
                        .strings
                        .get("format")
                        .and_then(|format| PackedFormat::parse(format).ok())
                        .is_some_and(|format| format.gpu_id().is_some()))
                .then_some(internal);
            }
            "Transpose" | "Reshape" => {
                input = source.inputs.first()?;
            }
            _ => return None,
        }
    }
    None
}

pub(crate) fn recognize(
    nodes: &mut [NodeDesc],
    boundaries: &std::collections::HashSet<String>,
) -> Result<(), MlxError> {
    recognize_in_scope(nodes, fusion_enabled(), boundaries)
}

#[cfg(test)]
fn recognize_with_policy(nodes: &mut [NodeDesc], enabled: bool) -> Result<(), MlxError> {
    recognize_in_scope(nodes, enabled, &std::collections::HashSet::new())
}

fn recognize_in_scope(
    nodes: &mut [NodeDesc],
    enabled: bool,
    boundaries: &std::collections::HashSet<String>,
) -> Result<(), MlxError> {
    let (found, required) = {
        let producers = nodes
            .iter()
            .flat_map(|node| {
                node.outputs
                    .iter()
                    .map(move |out| (out.name.as_str(), node))
            })
            .collect();
        let routing = RoutingGraph::new(&producers);
        (
            nodes
                .iter()
                .map(|node| recognize_consumer(node, &producers, &routing))
                .collect::<Vec<_>>(),
            nodes
                .iter()
                .map(|node| routed_packed_source(node, &producers, boundaries, nodes))
                .collect::<Vec<_>>(),
        )
    };
    // Validate the complete plan before installing any certificates. A changed
    // fusion setting between GetCapability and Compile must not select dense W.
    for ((node, weight), required) in nodes.iter().zip(&found).zip(required) {
        if let Some(internal) = required
            && (!enabled || weight.is_none() || !internal)
        {
            return Err(format!(
                "packed GroupedMatMul {:?} cannot certify a complete encoded-weight consumer (fusion enabled={enabled}, recognized={}, internal decoded values={internal}); retain its source region and static view metadata with packed fusion enabled and without expanded boundary outputs, or leave the complete region on the fallback provider",
                node.outputs.first().map(|out| &out.name),
                weight.is_some()
            ));
        }
    }
    if enabled {
        for (node, weight) in nodes.iter_mut().zip(found) {
            if let Some(weight) = weight {
                node.packed_weight = Some(Box::new(weight));
                node.compile_shape_safety = CompileShapeSafety::EagerOnly {
                    reason: "packed consumers validate live routing and specialize decoded weight tiles",
                };
            }
        }
    }
    Ok(())
}

impl FusedWeight {
    /// These lowerings can emit a pure array graph under exact shape-keyed
    /// capture. Grouped kernels retain the typed TopK proof and reject a live
    /// geometry needing host route validation before publishing any result.
    pub(crate) fn supports_regional_capture(&self, node: &NodeDesc) -> bool {
        match node.op_type.as_str() {
            "GroupedMatMul" => self.device_routes.is_some(),
            "MatMul" | "Gemm" => true,
            _ => false,
        }
    }

    pub(crate) fn visit_dependencies_mut(&mut self, visit: &mut dyn FnMut(&mut TensorRef)) {
        self.decode.visit_runtime_dependencies_mut(visit);
        if let Some(proof) = &mut self.device_routes {
            visit(&mut proof.scores);
        }
    }

    pub(crate) fn visit_dependencies<'a>(&'a self, visit: &mut dyn FnMut(&'a TensorRef)) {
        self.decode.visit_runtime_dependencies(visit);
        if let Some(proof) = &self.device_routes {
            visit(&proof.scores);
        }
    }

    /// The recognized decode root and original logical weight are lazy barriers,
    /// not capture outputs. Their views must never force a whole bank expansion.
    pub(crate) fn deferred_weight<'a>(&'a self, node: &'a NodeDesc) -> (&'a str, &'a str) {
        let index = usize::from(node.op_type != "Gather");
        (&self.decode.outputs[0].name, &node.inputs[index].name)
    }

    pub(crate) fn shape(&self) -> &[i32] {
        &self.shape
    }

    pub(crate) fn payload(&self, ctx: &mut TranslationContext) -> Result<mlx::mlx_array, MlxError> {
        let shape = self
            .decode
            .int_arrays
            .get("shape")
            .expect("recognized shape");
        dequantize_input(ctx, &self.decode, self.format, shape).map(|(packed, _, _)| packed)
    }

    pub(crate) fn matrix(
        &self,
        ctx: &mut TranslationContext,
        inputs: [mlx::mlx_array; 2],
        geometry: [i32; 3],
        shape: &[i32],
        trans_b: bool,
        routing: Option<&Routing>,
    ) -> Result<Option<mlx::mlx_array>, MlxError> {
        let [m, k, n] = geometry;
        let dtype = mlx_dtype_from_onnx(self.decode.outputs[0].otype);
        // No weight indexing/header is constructed for a zero-work matrix.
        // Legal zero-dimensional views can carry zero strides and dimensions.
        if shape.contains(&0) || k == 0 {
            return ctx.zeros(shape, dtype).map(Some);
        }
        if !gpu::is_gpu(ctx)? {
            return Ok(None);
        }
        let x = ctx.contiguous(inputs[0])?;
        if routing.is_none() && m > 4 {
            if let Some(transpose) = self.qmm_layout(k, n, trans_b)
                && let Some(y) = super::qmm::execute(
                    ctx,
                    &self.decode,
                    self.format,
                    [x, inputs[1]],
                    [m, k, n],
                    transpose,
                )?
            {
                return ctx.reshape(y, shape).map(Some);
            }
            // Dense tiled prefill lost to native GEMM in A/B measurements. Retain
            // the original GPU path until an equally accurate fused route wins.
            return Ok(None);
        }
        let one = ctx.scalar_f32(1.0);
        let zero = ctx.scalar_i32(0);
        let header = self.matmul_header(k, n, trans_b);
        let Some((y, kind)) = (fused::Matmul {
            operands: [x, inputs[1], one, one, zero, zero],
            m,
            k,
            n,
            routing,
            k_contiguous: self.k_contiguous(k, n, trans_b),
            header: &header,
            shape,
            dtype,
        })
        .run(ctx)?
        else {
            return Ok(None);
        };
        ctx.mark_fast(match kind {
            KernelKind::Matvec => "mlx_packed_matvec",
            KernelKind::Tiled => "mlx_packed_tiled_matmul",
        });
        Ok(Some(y))
    }

    fn header(&self) -> String {
        let mut header = format!(
            "#include <metal_simdgroup_matrix>\n{}\ninline size_t mlx_packed_source_index(size_t i) {{\n",
            gpu::DECODE
        );
        for permutation in self.permutations.iter().rev() {
            let output = strides(&permutation.dimensions).expect("validated dimensions");
            header.push_str("{ size_t mapped = 0;\n");
            for ((&dim, stride), &source) in permutation
                .dimensions
                .iter()
                .zip(output)
                .zip(&permutation.source_strides)
            {
                writeln!(
                    header,
                    "mapped += ((i / {stride}ul) % {dim}ul) * {source}ul;"
                )
                .expect("String writes cannot fail");
            }
            header.push_str("i = mapped; }\n");
        }
        header.push_str("return i;\n}\n");
        header
    }

    fn matmul_header(&self, k: i32, n: i32, trans_b: bool) -> String {
        let mut header = self.header();
        let logical = if trans_b {
            format!("(size_t(expert) * {n} + col) * {k} + k")
        } else {
            format!("(size_t(expert) * {k} + k) * {n} + col")
        };
        let rank = self.shape.len();
        let matrix_shape = (2..=3).contains(&rank)
            && self.shape[rank - 2 + usize::from(trans_b)] == k
            && self.shape[rank - 1 - usize::from(trans_b)] == n;
        // Final matrix transposes have affine coordinates, avoiding per-read uint64 division.
        let index = if matrix_shape
            && let [permutation] = self.permutations.as_slice()
            && permutation.dimensions == self.shape
        {
            let strides = &permutation.source_strides;
            let expert = if rank == 3 { strides[0] } else { 0 };
            let reduction = strides[rank - 2 + usize::from(trans_b)];
            let column = strides[rank - 1 - usize::from(trans_b)];
            format!(
                "size_t(expert) * {expert}ul + size_t(k) * {reduction}ul + size_t(col) * {column}ul"
            )
        } else {
            format!("mlx_packed_source_index({logical})")
        };
        let (block, bytes) = self.format.geometry();
        let format = self.format.gpu_id().expect("recognized format");
        write!(
            header,
            r#"
template <typename X, typename S, typename Z>
inline float mlx_weight_x(X x, S, Z, uint row, uint k) {{
    return float(x[size_t(row) * {k} + k]);
}}
template <typename W, typename S, typename Z>
inline float mlx_weight_w(W w, S, Z, uint expert, uint k, uint col) {{
    return mlx_packed_value<{format}, {block}, {bytes}>(w, {index});
}}
"#
        )
        .expect("String writes cannot fail");
        header
    }

    fn k_contiguous(&self, k: i32, n: i32, trans_b: bool) -> bool {
        if k <= 1 {
            return trans_b;
        }
        let mut i = if trans_b { 1 } else { n as usize };
        for permutation in self.permutations.iter().rev() {
            let output = strides(&permutation.dimensions).expect("validated dimensions");
            i = permutation
                .dimensions
                .iter()
                .zip(output)
                .zip(&permutation.source_strides)
                .map(|((&dim, stride), &source)| ((i / stride) % dim as usize) * source)
                .sum();
        }
        i == 1
    }

    fn qmm_layout(&self, k: i32, n: i32, trans_b: bool) -> Option<bool> {
        if self.permutations.is_empty() {
            return Some(trans_b);
        }
        let [permutation] = self.permutations.as_slice() else {
            return None;
        };
        if self.shape.len() != 2 || permutation.dimensions != self.shape {
            return None;
        }
        let reduction = permutation.source_strides[usize::from(trans_b)];
        let column = permutation.source_strides[usize::from(!trans_b)];
        if reduction == 1 && column == k as usize {
            Some(true)
        } else if reduction == n as usize && column == 1 {
            Some(false)
        } else {
            None
        }
    }
}

fn routing(
    ctx: &mut TranslationContext,
    node: &NodeDesc,
    xs: &[i32],
    ws: &[i32],
    bias: Option<mlx::mlx_array>,
) -> Result<Routing, MlxError> {
    let indices = ctx.resolve(&node.inputs[2])?;
    let shape = ctx.shape_of(indices);
    let wide = |shape: &[i32]| shape.iter().copied().map(i64::from).collect::<Vec<_>>();
    super::super::matmul::grouped_geometry(
        &wide(xs),
        &wide(ws),
        &wide(&shape),
        bias.map(|value| wide(&ctx.shape_of(value))).as_deref(),
        None,
    )?;
    fused::read_routing(ctx, &node.inputs[2], ws[0])
}

fn gather(
    ctx: &mut TranslationContext,
    node: &NodeDesc,
    pattern: &FusedWeight,
    packed: mlx::mlx_array,
) -> Result<bool, MlxError> {
    let indices = ctx.resolve(&node.inputs[1])?;
    if !matches!(
        ctx.dtype_of(indices),
        mlx::mlx_dtype__MLX_INT32 | mlx::mlx_dtype__MLX_INT64
    ) {
        return Err("Packed Gather: use int32 or int64 row indices".into());
    }
    let rows = i64::from(pattern.shape[0]);
    for (position, value) in ctx.read_ints_eval(&node.inputs[1])?.into_iter().enumerate() {
        if value < -rows || value >= rows {
            return Err(format!(
                "Packed Gather: indices[{position}]={value} is outside [-{rows},{rows}); select a row from the decoded table"
            ));
        }
    }
    let mut shape = ctx.shape_of(indices);
    let width = pattern.shape[1];
    shape.push(width);
    let Some(size) = shape
        .iter()
        .try_fold(1i32, |size, &dim| size.checked_mul(dim))
    else {
        return Ok(false);
    };
    let dtype = mlx_dtype_from_onnx(node.outputs[0].otype);
    let y = if size == 0 {
        ctx.zeros(&shape, dtype)?
    } else {
        let indices = ctx.contiguous(indices)?;
        let (block, bytes) = pattern.format.geometry();
        gpu::Kernel {
            name: c"mlx_packed_gather",
            source: include_str!("gather.metal"),
            header: &pattern.header(),
            templates: &[
                (
                    "FORMAT",
                    pattern.format.gpu_id().expect("recognized format"),
                ),
                ("BLOCK", block as i32),
                ("BYTES", bytes as i32),
                ("ROWS", pattern.shape[0]),
                ("WIDTH", width),
                ("SIZE", size),
            ],
            shape: &shape,
            dtype,
            grid: [size, 1, 1],
            group: [size.min(256), 1, 1],
        }
        .run(ctx, &[("packed", packed), ("indices", indices)])?
    };
    ctx.mark_fast("mlx_packed_gather");
    ctx.bind(&node.outputs[0], y);
    Ok(true)
}

fn product(
    ctx: &mut TranslationContext,
    node: &NodeDesc,
    pattern: &FusedWeight,
    packed: mlx::mlx_array,
) -> Result<bool, MlxError> {
    let grouped = node.op_type == "GroupedMatMul";
    let gemm = node.op_type == "Gemm";
    let trans_b = (grouped || gemm) && node.ints.get("transB").copied().unwrap_or(0) != 0;
    let mut x = ctx.resolve(&node.inputs[0])?;
    let dtype = mlx_dtype_from_onnx(node.outputs[0].otype);
    if ctx.dtype_of(x) != dtype || ctx.ndim(x) == 0 {
        return Ok(false);
    }
    if gemm && ctx.ndim(x) >= 2 && node.ints.get("transA").copied().unwrap_or(0) != 0 {
        let mut axes = (0..ctx.ndim(x) as i32).collect::<Vec<_>>();
        let rank = axes.len();
        axes.swap(rank - 2, rank - 1);
        x = ctx.transpose(x, &axes)?;
    }
    let xs = ctx.shape_of(x);
    let rank = pattern.shape.len();
    let n = pattern.shape[rank - 1 - usize::from(trans_b)];
    let k = pattern.shape[rank - 2 + usize::from(trans_b)];
    if xs.last() != Some(&k) {
        return Err(format!(
            "Packed {}: X shape {xs:?} does not match reduction dimension {k}; check the decoded shape and transA/transB",
            node.op_type
        ));
    }
    let Some(m) = xs[..xs.len() - 1]
        .iter()
        .try_fold(1i32, |m, &d| m.checked_mul(d))
    else {
        return Ok(false);
    };
    let bias = if grouped
        && node
            .inputs
            .get(3)
            .is_some_and(|value| value.source != Src::Absent)
    {
        let bias = ctx.resolve(&node.inputs[3])?;
        if ctx.dtype_of(bias) != dtype {
            return Err(
                "Packed GroupedMatMul: bias dtype must match X and the decoded weights".into(),
            );
        }
        Some(bias)
    } else {
        None
    };
    let device_route = if grouped && pattern.k_contiguous(k, n, trans_b) && gpu::is_gpu(ctx)? {
        if let Some(proof) = &pattern.device_routes {
            let scores = ctx.resolve(&proof.scores)?;
            proof.decode_rows(&ctx.shape_of(scores), pattern.shape[0])
        } else {
            None
        }
    } else {
        None
    };
    let routing = if let Some(rows_per_expert_bound) = device_route {
        let indices = ctx.resolve(&node.inputs[2])?;
        let shape = ctx.shape_of(indices);
        if !matches!(
            ctx.dtype_of(indices),
            mlx::mlx_dtype__MLX_INT32 | mlx::mlx_dtype__MLX_INT64
        ) {
            return Err("GroupedMatMul: supply int32 or int64 routing indices".into());
        }
        let wide = |s: &[i32]| s.iter().copied().map(i64::from).collect::<Vec<_>>();
        super::super::matmul::grouped_geometry(
            &wide(&xs),
            &wide(&[pattern.shape[0], k, n]),
            &wide(&shape),
            bias.map(|b| wide(&ctx.shape_of(b))).as_deref(),
            None,
        )?;
        if fused::device_decode_geometry(m, shape[1], n, true) {
            Some(Routing::proven_device(
                ctx.contiguous(indices)?,
                shape[1],
                rows_per_expert_bound,
            ))
        } else {
            Some(routing(ctx, node, &xs, &[pattern.shape[0], k, n], bias)?)
        }
    } else if grouped {
        Some(routing(ctx, node, &xs, &[pattern.shape[0], k, n], bias)?)
    } else {
        None
    };
    let selections = routing.as_ref().map_or(1, |routing| routing.selections);
    let Some(routes) = m.checked_mul(selections) else {
        return Ok(false);
    };
    let Some(total) = routes.checked_mul(n) else {
        return Ok(false);
    };
    let mut shape = xs[..xs.len() - 1].to_vec();
    if grouped {
        shape.push(selections);
    }
    shape.push(n);
    let Some(mut y) = pattern.matrix(
        ctx,
        [x, packed],
        [m, k, n],
        &shape,
        trans_b,
        routing.as_ref(),
    )?
    else {
        return Ok(false);
    };
    if grouped
        && total != 0
        && let Some(bias) = bias
    {
        let indices = routing.as_ref().expect("grouped routing").indices;
        let selected =
            ctx.emit(|out, stream| unsafe { mlx::mlx_take_axis(out, bias, indices, 0, stream) })?;
        y = ctx.binary(mlx::mlx_add, y, selected)?;
    }
    if gemm {
        y = super::super::matmul::gemm_epilogue(ctx, node, y)?;
    }
    ctx.bind(&node.outputs[0], y);
    Ok(true)
}

/// Derive the grouped output from metadata before touching packed bytes or
/// route values. Empty outputs are read-free; nonempty K=0 still validates IDs.
fn grouped_empty_output(
    ctx: &mut TranslationContext,
    node: &NodeDesc,
    pattern: &FusedWeight,
) -> Result<bool, MlxError> {
    let (xs, xdtype) = ctx.tensor_metadata(&node.inputs[0])?;
    let (indices, idtype) = ctx.tensor_metadata(&node.inputs[2])?;
    let trans_b = node.ints.get("transB").copied().unwrap_or(0) != 0;
    let mut ws = pattern
        .shape
        .iter()
        .copied()
        .map(i64::from)
        .collect::<Vec<_>>();
    if trans_b {
        ws.swap(1, 2);
    }
    let bias = if node
        .inputs
        .get(3)
        .is_some_and(|input| input.source != Src::Absent)
    {
        Some(ctx.tensor_metadata(&node.inputs[3])?)
    } else {
        None
    };
    let dtype = node.outputs[0].otype;
    if !xdtype.matches_onnx(dtype)
        || ![
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
            INT64,
        ]
        .into_iter()
        .any(|dtype| idtype.matches_onnx(dtype))
        || bias.as_ref().is_some_and(|(_, ty)| !ty.matches_onnx(dtype))
    {
        return Err("Packed GroupedMatMul: input/bias dtype must match output and route metadata must be INT32 or INT64; retain the declared tensor types".into());
    }
    super::super::matmul::grouped_geometry(
        &xs,
        &ws,
        &indices,
        bias.as_ref().map(|(shape, _)| shape.as_slice()),
        None,
    )?;
    let shape = [xs[0], indices[1], ws[2]];
    if !shape.contains(&0) {
        return Ok(false);
    }
    let shape = shape
        .into_iter()
        .map(crate::engine::dim_i32)
        .collect::<Result<Vec<_>, _>>()?;
    let y = ctx.zeros(&shape, mlx_dtype_from_onnx(dtype))?;
    ctx.bind(&node.outputs[0], y);
    Ok(true)
}

pub(crate) fn execute(ctx: &mut TranslationContext, node: &NodeDesc) -> Result<bool, MlxError> {
    let Some(pattern) = &node.packed_weight else {
        return Ok(false);
    };
    let routed = node.op_type == "GroupedMatMul";
    if routed && grouped_empty_output(ctx, node, pattern)? {
        return Ok(true);
    }
    if !gpu::is_gpu(ctx)? && !routed {
        return Ok(false);
    }
    let packed = pattern.payload(ctx)?;
    let executed = if node.op_type == "Gather" {
        gather(ctx, node, pattern, packed)?
    } else {
        product(ctx, node, pattern, packed)?
    };
    if routed && !executed {
        return Err("certified packed GroupedMatMul cannot execute this live geometry without expanding its entire weight bank; use supported input geometry or place the complete encoded region on the fallback provider".into());
    }
    Ok(executed)
}

#[cfg(test)]
mod certification_tests {
    use super::*;
    use crate::engine::OutRef;

    fn reference(name: &str) -> TensorRef {
        TensorRef {
            name: name.into(),
            source: Src::Intermediate,
            ..TensorRef::absent()
        }
    }
    fn node(op: &str, inputs: &[&str], output: &str) -> NodeDesc {
        let mut node = NodeDesc::new(
            op.into(),
            String::new(),
            29,
            CompileShapeSafety::EagerOnly {
                reason: "test encoded source",
            },
        );
        node.inputs = inputs.iter().map(|name| reference(name)).collect();
        node.outputs = vec![OutRef {
            name: output.into(),
            external: false,
            ctx_index: 0,
            otype: FLOAT,
        }];
        node
    }
    fn source(depth: i64) -> Vec<NodeDesc> {
        let mut decode = node("DequantizePacked", &["packed"], "decoded");
        decode.strings.insert("format".into(), "gguf:q4_k".into());
        decode.int_arrays.insert("shape".into(), vec![2, 4, depth]);
        let mut grouped = node("GroupedMatMul", &["x", "decoded", "indices"], "y");
        grouped.ints.insert("transB".into(), 1);
        vec![decode, grouped]
    }

    #[test]
    fn device_routes_require_local_topk_indices_and_preserving_views() {
        let mut topk = node("TopK", &["scores", "k"], "values");
        topk.outputs.push(crate::engine::OutRef {
            name: "indices".into(),
            external: false,
            ctx_index: 0,
            otype: INT64,
        });
        topk.ints.insert("axis".into(), -1);
        let mut nodes = vec![topk];
        for (op, input, output) in [
            ("Identity", "indices", "i"),
            ("Reshape", "i", "r"),
            ("Squeeze", "r", "s"),
            ("Unsqueeze", "s", "u"),
            ("Transpose", "u", "t"),
        ] {
            let mut view = node(op, &[input], output);
            view.outputs[0].otype = INT64;
            if op == "Reshape" {
                view.inputs.push(reference("view_shape"));
            }
            nodes.push(view);
        }
        let producers = nodes
            .iter()
            .flat_map(|n| n.outputs.iter().map(move |o| (o.name.as_str(), n)))
            .collect();
        let proof = device_route_proof(&reference("t"), &RoutingGraph::new(&producers)).unwrap();
        assert_eq!(proof.scores.name, "scores");
        assert_eq!(proof.decode_rows(&[1, 3], 3), Some(1));
        assert_eq!(proof.decode_rows(&[1, 4], 3), None);
        assert_eq!(proof.decode_rows(&[], 3), None);
        assert!(device_route_proof(&reference("values"), &RoutingGraph::new(&producers)).is_none());
        assert!(
            device_route_proof(&reference("outside"), &RoutingGraph::new(&producers)).is_none()
        );
        let local: HashMap<_, _> = producers
            .iter()
            .filter(|(name, _)| **name != "indices" && **name != "values")
            .map(|(&name, &node)| (name, node))
            .collect();
        assert!(device_route_proof(&reference("t"), &RoutingGraph::new(&local)).is_none());
        for op in ["Cast", "Add", "Gather", "If"] {
            let unsafe_view = node(op, &["indices"], "unsafe");
            let mut producers = producers.clone();
            producers.insert("unsafe", &unsafe_view);
            assert!(
                device_route_proof(&reference("unsafe"), &RoutingGraph::new(&producers)).is_none()
            );
        }
        let mut boundary = reference("indices");
        boundary.source = Src::CtxInput;
        assert!(device_route_proof(&boundary, &RoutingGraph::new(&producers)).is_none());
        let axis_proof = |axis| {
            let mut topk = node("TopK", &["scores", "k"], "values");
            topk.ints.insert("axis".into(), axis);
            topk.outputs.push(OutRef {
                name: "indices".into(),
                external: false,
                ctx_index: 0,
                otype: INT64,
            });
            let producers = HashMap::from([("indices", &topk)]);
            device_route_proof(&reference("indices"), &RoutingGraph::new(&producers)).unwrap()
        };
        let positive = axis_proof(1);
        assert_eq!(positive.decode_rows(&[2, 3, 2], 3), Some(4));
        assert_eq!(positive.decode_rows(&[2], 3), None);
        assert_eq!(positive.decode_rows(&[2, 3, 3], 3), None); // large R retains tiled routing
        assert_eq!(positive.decode_rows(&[i32::MAX, 3, 2], 3), None); // product overflow
        assert_eq!(positive.decode_rows(&[0, 3, 2], 3), None);
        assert_eq!(positive.decode_rows(&[-1, 3, 2], 3), None);
        let invalid_axis = axis_proof(i64::MIN);
        assert_eq!(invalid_axis.decode_rows(&[1, 3], 3), None);
    }

    #[test]
    fn device_routes_preserve_omitted_output_slots_without_empty_values() {
        let make_topk = |index: &str| {
            let mut topk = node("TopK", &["scores", "k"], "");
            topk.outputs.push(OutRef {
                name: index.into(),
                external: false,
                ctx_index: 0,
                otype: INT64,
            });
            topk
        };
        let first = make_topk("first_indices");
        let second = make_topk("second_indices");
        let producers = [&first, &second]
            .into_iter()
            .flat_map(|node| {
                node.outputs
                    .iter()
                    .map(move |output| (output.name.as_str(), node))
            })
            .collect();
        let routing = RoutingGraph::new(&producers);
        assert!(!routing.values.contains_key(""));
        assert_eq!(routing.graph.nodes.len(), 2);
        for name in ["first_indices", "second_indices"] {
            assert!(device_route_proof(&reference(name), &routing).is_some());
            let value = routing.values[name];
            let producer = routing.graph.value(value).producer.unwrap();
            assert_eq!(
                routing.graph.node(producer).outputs,
                vec![None, Some(value)]
            );
        }
    }

    #[test]
    fn device_routes_reflections_require_immutable_literals_and_live_extent() {
        let mut topk = node("TopK", &["scores"], "values");
        topk.since_version = 1;
        topk.ints.insert("k".into(), 2);
        topk.outputs.push(OutRef {
            name: "indices".into(),
            external: false,
            ctx_index: 0,
            otype: INT64,
        });
        let payload = std::sync::Arc::new(crate::host_bytes::HostBytes::from(
            2i64.to_ne_bytes().to_vec(),
        ));
        let mut reflected = node("Sub", &["last", "indices"], "routes");
        reflected.outputs[0].otype = INT64;
        reflected.inputs[0].source = Src::Initializer;
        reflected.inputs[0].init = Some(crate::engine::InitData {
            data: payload.as_ptr().cast(),
            dtype: INT64,
            shape: vec![1],
            count: 1,
            owned: Some(payload),
        });
        let prove = |reflected: &NodeDesc| {
            let producers = HashMap::from([("indices", &topk), ("routes", reflected)]);
            device_route_proof(&reference("routes"), &RoutingGraph::new(&producers))
        };
        let proof = prove(&reflected).unwrap();
        assert_eq!(proof.decode_rows(&[2, 3], 3), Some(2));
        assert_eq!(proof.decode_rows(&[2, 4], 4), None);
        assert_eq!(proof.decode_rows(&[5, 3], 3), None);
        let mut overridable = reflected.clone();
        overridable.inputs[0].source = Src::CtxInput;
        assert!(prove(&overridable).is_none());
        overridable.inputs[0].constant = true;
        assert!(prove(&overridable).is_some());
        overridable.inputs[0].init = None;
        assert!(prove(&overridable).is_none());
        let mut wrong = reflected.clone();
        wrong.inputs.swap(0, 1);
        assert!(prove(&wrong).is_none());
    }

    #[test]
    fn device_route_hidden_score_dependencies_allow_safe_regional_capture() {
        // Scores are otherwise private to a potentially compilable prefix. A regional split
        // must not hide them from the packed consumer's runtime expert-extent check.
        let mut topk = node("TopK", &["scores"], "values");
        topk.since_version = 1;
        topk.ints.insert("k".into(), 8);
        topk.outputs.push(OutRef {
            name: "indices".into(),
            external: false,
            ctx_index: 0,
            otype: INT64,
        });
        let mut nodes = vec![node("MatMul", &["router_x", "router_w"], "scores"), topk];
        nodes.extend(source(256));
        for node in &mut nodes {
            node.compile_shape_safety = CompileShapeSafety::Shapeless;
        }
        recognize_with_policy(&mut nodes, true).unwrap();
        let grouped = nodes.last().unwrap();
        assert_eq!(
            grouped
                .packed_weight
                .as_ref()
                .unwrap()
                .device_routes
                .as_ref()
                .unwrap()
                .scores
                .name,
            "scores"
        );
        assert!(matches!(
            grouped.compile_shape_safety,
            CompileShapeSafety::EagerOnly { .. }
        ));
        nodes.last_mut().unwrap().outputs[0].external = true;
        let mut plan = crate::engine::Plan::new(nodes);
        plan.general.enabled = crate::compiled::general_enabled(false, &plan.nodes);
        plan.regional = crate::regional::Schedule::build_for_test(&plan.nodes);
        assert!(
            !plan.general.enabled,
            "private runtime dependencies are not yet capture parameters"
        );
        assert!(
            plan.regional.is_some(),
            "private score dependencies are explicit region live-outs"
        );
        let outputs = plan.regional.as_ref().unwrap().captured_outputs();
        assert!(outputs.contains(&"y"));
        assert_eq!(
            plan.regional.as_ref().unwrap().captured_gpu_lazy_decodes(),
            1
        );
        assert!(!outputs.contains(&"decoded"));
        let mut dependencies = Vec::new();
        plan.nodes
            .last()
            .unwrap()
            .visit_runtime_dependencies(&mut |input| dependencies.push(input.name.as_str()));
        assert!(dependencies.contains(&"scores") && dependencies.contains(&"packed"));
        assert!(!dependencies.contains(&"decoded"));
        let mut split = plan.nodes.clone();
        let barrier = node("Identity", &["barrier_input"], "barrier");
        split.insert(2, barrier); // This test node retains its explicit EagerOnly safety.
        let schedule = crate::regional::Schedule::build_for_test(&split).unwrap();
        assert!(
            schedule.captured_outputs().contains(&"scores"),
            "a real cross-region private score remains an explicit liveout"
        );
    }

    #[test]
    fn regional_packed_views_remain_lazy_but_nonstrict_fallback_retains_logical_weight() {
        let mut nodes = source(256);
        let mut view = node("Transpose", &["decoded"], "view");
        view.int_arrays.insert("perm".into(), vec![0, 2, 1]);
        nodes.insert(1, view);
        nodes.last_mut().unwrap().inputs[1] = reference("view");
        nodes.last_mut().unwrap().ints.insert("transB".into(), 0);
        nodes.insert(0, node("Identity", &["input"], "x"));
        nodes.push(node("Identity", &["y"], "result"));
        nodes.last_mut().unwrap().outputs[0].external = true;
        for node in &mut nodes {
            node.compile_shape_safety = CompileShapeSafety::Shapeless;
        }
        recognize_with_policy(&mut nodes, true).unwrap();
        let schedule = crate::regional::Schedule::build_for_test(&nodes).unwrap();
        let outputs = schedule.captured_outputs();
        assert!(outputs.contains(&"result"));
        assert!(!outputs.contains(&"decoded") && !outputs.contains(&"view"));
        let mut product = nodes
            .iter()
            .find(|node| node.op_type == "GroupedMatMul")
            .unwrap()
            .clone();
        let mut strict = Vec::new();
        product.visit_runtime_dependencies(&mut |input| strict.push(input.name.clone()));
        assert!(!strict.iter().any(|name| name == "view"));
        product.op_type = "MatMul".into();
        let mut fallback = Vec::new();
        product.visit_runtime_dependencies(&mut |input| fallback.push(input.name.clone()));
        assert!(fallback.iter().any(|name| name == "view"));
        assert!(fallback.iter().any(|name| name == "packed"));
    }

    #[test]
    fn device_decode_geometry_uses_rows_layout_and_checked_grid_not_slot_threshold() {
        for slots in [1, 3, 8, 17] {
            assert!(fused::device_decode_geometry(1, slots, 256, true));
        }
        assert!(fused::device_decode_geometry(4, 8, 256, true));
        assert!(fused::device_decode_geometry(8, 1, 256, true));
        assert!(fused::device_decode_geometry(24, 1, 256, true));
        for (m, s, n, contiguous) in [
            (0, 8, 256, true),
            (1, 0, 256, true),
            (1, 8, 0, true),
            (1, 8, 256, false),
            (4, i32::MAX, 256, true),
        ] {
            assert!(!fused::device_decode_geometry(m, s, n, contiguous));
        }
    }

    fn device_routed_topk_case(
        topk_rows: i32,
        flatten_down: bool,
        expect_device: bool,
        regional: bool,
    ) {
        use crate::mlx::{Array, Stream, VectorArray};
        crate::mlx::install_error_handler(); // Match CreateEpFactories: fallible traces must return errors, not exit.
        let stream = Stream::new_default_gpu();
        let mut plan = crate::engine::Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        assert!(
            gpu::is_gpu(&ctx).unwrap(),
            "actual packed path fixture requires GPU execution"
        );
        let (experts, n, k, topk_slots) = (17, 5, 64, 8);
        let (m, slots) = if flatten_down {
            (topk_rows * topk_slots, 1)
        } else {
            (topk_rows, topk_slots)
        };
        let mut bytes = Vec::<u8>::new();
        let mut decoded = Vec::<f32>::new();
        for expert in 0..experts {
            for col in 0..n {
                for block in 0..k / 32 {
                    bytes.extend([0, 0x3c]); // Q4_0 scale = IEEE half 1.0
                    for i in 0..16 {
                        let low = (expert * 3 + col + block * 2 + i) % 16;
                        let high = (expert * 3 + col + block * 2 + i + 16) % 16;
                        bytes.push((low | (high << 4)) as u8);
                    }
                    for i in 0..32 {
                        decoded.push(((expert * 3 + col + block * 2 + i) % 16) as f32 - 8.0);
                    }
                }
            }
        }
        let xdata: Vec<f32> = (0..m * k).map(|i| (i % 11) as f32 * 0.01 - 0.03).collect();
        // Repeated experts and original slot order must survive without host grouping.
        let routes: Vec<i64> = (0..topk_rows)
            .flat_map(|_| (0..topk_slots).map(|slot| i64::from(experts - 1 - slot)))
            .collect();
        let x = ctx.keep(Array::from_data(
            xdata.as_ptr().cast(),
            &[m, k],
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let packed = ctx.keep(Array::from_data(
            bytes.as_ptr().cast(),
            &[bytes.len() as i32],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        let mut nodes = source(k as i64);
        nodes[0]
            .int_arrays
            .insert("shape".into(), vec![experts as i64, n as i64, k as i64]);
        nodes[0].strings.insert("format".into(), "gguf:q4_0".into());
        let scores: Vec<f32> = (0..topk_rows)
            .flat_map(|row| (0..experts).map(move |expert| (expert * (row + 1)) as f32))
            .collect();
        let scores = ctx.keep(Array::from_data(
            scores.as_ptr().cast(),
            &[topk_rows, experts],
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        for (name, array, otype) in [
            (
                if regional { "source_scores" } else { "scores" },
                scores,
                FLOAT,
            ),
            ("x", x, FLOAT),
            (
                "packed",
                packed,
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
            ),
        ] {
            ctx.bind(
                &OutRef {
                    name: name.into(),
                    external: false,
                    ctx_index: 0,
                    otype,
                },
                array,
            );
        }
        let mut topk = node("TopK", &["scores"], "top_values");
        topk.since_version = 1;
        topk.ints
            .extend([("axis".into(), -1), ("k".into(), i64::from(topk_slots))]);
        topk.outputs.push(OutRef {
            name: "top_indices".into(),
            external: false,
            ctx_index: 0,
            otype: INT64,
        });
        nodes.insert(0, topk);
        if flatten_down {
            let shape = [i64::from(m), i64::from(slots)];
            let shape = ctx.from_host_i64(&shape, &[2]);
            ctx.bind(
                &OutRef {
                    name: "route_shape".into(),
                    external: false,
                    ctx_index: 0,
                    otype: INT64,
                },
                shape,
            );
            let mut view = node("Reshape", &["top_indices", "route_shape"], "indices");
            // This shape was constructed from this fixture's concrete geometry,
            // independently of scores/routes; it is not data-dependent payload.
            view.inputs[1].shape_const = true;
            view.outputs[0].otype = INT64;
            nodes.insert(1, view);
        } else {
            let mut view = node("Identity", &["top_indices"], "indices");
            view.outputs[0].otype = INT64;
            nodes.insert(1, view);
        }
        if regional {
            // An unused decoded view may share a capture span with a live
            // activation. Prove compiled argument pruning does not evaluate it.
            let decode_index = nodes
                .iter()
                .position(|node| node.op_type == "DequantizePacked")
                .unwrap();
            let mut dead_view = node("Transpose", &["decoded"], "unused_bank_view");
            dead_view.int_arrays.insert("perm".into(), vec![0, 2, 1]);
            nodes.insert(decode_index + 1, dead_view);
            nodes.insert(decode_index + 2, node("Identity", &["x"], "activation"));
            nodes
                .iter_mut()
                .find(|node| node.op_type == "GroupedMatMul")
                .unwrap()
                .inputs[0] = reference("activation");
            nodes.insert(0, node("Identity", &["source_scores"], "scores"));
            nodes.push(node("Identity", &["y"], "result"));
            nodes.last_mut().unwrap().outputs[0].external = true;
            for node in &mut nodes {
                node.compile_shape_safety = CompileShapeSafety::Shapeless;
            }
        }
        recognize_with_policy(&mut nodes, true).unwrap();
        let grouped = nodes
            .iter()
            .find(|node| node.op_type == "GroupedMatMul")
            .unwrap();
        assert!(
            grouped
                .packed_weight
                .as_ref()
                .unwrap()
                .device_routes
                .is_some()
        );
        // A payload read of dynamic `indices` would fail in this mode. The product must
        // remain lazy and use its live TopK axis proof rather than reading route values.
        if expect_device && regional {
            ctx.set_general_trace();
        }
        let _ = fused::take_test_kernel_kind();
        if regional {
            let mut schedule = crate::regional::Schedule::build_for_test(&nodes).unwrap();
            let outputs = schedule.captured_outputs();
            assert!(outputs.contains(&"scores") && outputs.contains(&"result"));
            assert!(!outputs.contains(&"decoded"));
            schedule.execute(&mut ctx, &nodes).unwrap();
            let traces = schedule.trace_counts();
            assert!(traces.iter().all(|&count| count > 0));
            schedule.execute(&mut ctx, &nodes).unwrap();
            assert_eq!(
                schedule.trace_counts(),
                traces,
                "second run reuses captured regions"
            );
        } else {
            ctx.translate_nodes(&nodes[..2]).unwrap();
            if expect_device {
                ctx.set_general_trace();
            }
            assert!(execute(&mut ctx, grouped).unwrap());
        }
        let actual_path = fused::take_test_kernel_kind();
        let expected_path = if expect_device {
            KernelKind::Matvec
        } else {
            KernelKind::Tiled
        };
        assert_eq!(
            actual_path,
            Some(expected_path),
            "actual packed GPU path: TopK rows={topk_rows}, flattened={flatten_down}, M={m}, S={slots}, N={n}, K={k}"
        );
        let y = ctx
            .resolve(&reference(if regional { "result" } else { "y" }))
            .unwrap();
        let mut arrays = VectorArray::new();
        arrays.append(y);
        crate::mlx::eval(&arrays).unwrap();
        #[cfg(nxrt_resources)]
        if regional {
            let decoded = ctx.env_get("decoded").unwrap();
            let mut available = true;
            let status = unsafe { mlx::_mlx_array_is_available(&mut available, decoded) };
            assert_eq!(status, 0);
            assert!(
                !available,
                "unused decoded bank must remain unevaluated after successful output evaluation"
            );
        }
        let actual = unsafe {
            std::slice::from_raw_parts(mlx::mlx_array_data_float32(y), (m * slots * n) as usize)
        };
        for row in 0..m {
            for slot in 0..slots {
                for col in 0..n {
                    let expert = routes[(row * slots + slot) as usize] as i32;
                    let expected: f32 = (0..k)
                        .map(|ki| {
                            xdata[(row * k + ki) as usize]
                                * decoded[((expert * n + col) * k + ki) as usize]
                        })
                        .sum();
                    assert!(
                        (actual[((row * slots + slot) * n + col) as usize] - expected).abs() < 2e-5
                    );
                }
            }
        }
    }

    /// Inspect the real replay output DAG before eval. Public graph printing is
    /// metadata-only; a removed bank decode must not remain a CustomKernel input.
    fn output_has_decoded_kernel(output: mlx::mlx_array, shape: &[i32]) -> bool {
        struct File(*mut libc::FILE);
        impl Drop for File {
            fn drop(&mut self) {
                unsafe {
                    libc::fclose(self.0);
                }
            }
        }
        let file = File(unsafe { libc::tmpfile() });
        assert!(!file.0.is_null());
        let namer = unsafe { mlx::mlx_node_namer_new() };
        let mut outputs = crate::mlx::VectorArray::new();
        outputs.append(output);
        let status = unsafe { mlx::mlx_print_graph(file.0.cast(), namer, outputs.as_raw()) };
        unsafe {
            mlx::mlx_node_namer_free(namer);
        }
        assert_eq!(status, 0);
        assert_eq!(unsafe { libc::fflush(file.0) }, 0);
        assert_eq!(unsafe { libc::fseek(file.0, 0, libc::SEEK_END) }, 0);
        let length = unsafe { libc::ftell(file.0) };
        assert!(length >= 0);
        unsafe {
            libc::rewind(file.0);
        }
        let mut bytes = vec![0; length as usize];
        assert_eq!(
            unsafe { libc::fread(bytes.as_mut_ptr().cast(), 1, bytes.len(), file.0) },
            bytes.len()
        );
        let text = String::from_utf8(bytes).unwrap();
        let shape = format!(
            "[({}),",
            shape
                .iter()
                .map(i32::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
        text.lines()
            .filter(|line| line.starts_with("CustomKernel "))
            .any(|line| {
                line.split_once(" -> ")
                    .is_some_and(|(_, outputs)| outputs.contains(&shape))
            })
    }

    fn captured_shape_sequence(
        grouped: bool,
        force_dense_fallback: bool,
        shapes: &[i32],
        retrace_steps: &[usize],
    ) {
        use crate::mlx::{Array, Stream, VectorArray};
        crate::mlx::install_error_handler();
        let (experts, n, k, selections) = (
            if grouped { 7 } else { 1 },
            5,
            32,
            if grouped { 3 } else { 1 },
        );
        let mut bytes = Vec::new();
        let mut dense = Vec::new();
        for expert in 0..experts {
            for col in 0..n {
                bytes.extend([0u8, 0x3c]); // finite Q4_0 scale 1
                for i in 0..16 {
                    let low = (expert * 3 + col + i) % 16;
                    let high = (expert * 3 + col + i + 16) % 16;
                    bytes.push((low | (high << 4)) as u8);
                }
                dense.extend((0..k).map(|i| ((expert * 3 + col + i) % 16) as f32 - 8.0));
            }
        }
        let mut decode = node("DequantizePacked", &["packed"], "decoded");
        decode.strings.insert("format".into(), "gguf:q4_0".into());
        decode.int_arrays.insert(
            "shape".into(),
            if grouped {
                vec![experts, n, k]
            } else {
                vec![n, k]
            }
            .into_iter()
            .map(i64::from)
            .collect(),
        );
        let mut nodes = Vec::new();
        if grouped {
            nodes.push(node("Identity", &["raw_scores"], "scores"));
            let mut topk = node("TopK", &["scores"], "top_values");
            topk.since_version = 1;
            topk.ints
                .extend([("axis".into(), -1), ("k".into(), i64::from(selections))]);
            topk.outputs.push(OutRef {
                name: "indices".into(),
                external: false,
                ctx_index: 0,
                otype: INT64,
            });
            nodes.push(topk);
        }
        nodes.push(decode);
        let product = if grouped {
            let mut product = node("GroupedMatMul", &["x", "decoded", "indices"], "y");
            product.ints.insert("transB".into(), 1);
            product
        } else {
            let mut transpose = node("Transpose", &["decoded"], "weight_view");
            transpose.int_arrays.insert("perm".into(), vec![1, 0]);
            nodes.push(transpose);
            if force_dense_fallback {
                // Two genuine views exceed qmm_layout's single-view profile.
                // M>4 must consume the original small rank-2 W fallback.
                let mut restore = node("Transpose", &["weight_view"], "restored_weight");
                restore.int_arrays.insert("perm".into(), vec![1, 0]);
                nodes.push(restore);
                let mut gemm = node("Gemm", &["x", "restored_weight"], "y");
                gemm.ints.insert("transB".into(), 1);
                gemm
            } else {
                node("MatMul", &["x", "weight_view"], "y")
            }
        };
        nodes.push(product);
        nodes.push(node("Identity", &["y"], "result"));
        nodes.last_mut().unwrap().outputs[0].external = true;
        for node in &mut nodes {
            node.compile_shape_safety = CompileShapeSafety::Shapeless;
        }
        recognize_with_policy(&mut nodes, true).unwrap();
        assert!(
            !crate::compiled::general_enabled(false, &nodes),
            "whole-General must retain its original EagerOnly guard"
        );
        let mut schedule = crate::regional::Schedule::build_for_test(&nodes).unwrap();
        assert_eq!(
            schedule.captured_packed_nodes(),
            1,
            "the actual product must enter a shape-keyed template"
        );
        assert_eq!(
            schedule.captured_gpu_lazy_decodes(),
            1,
            "the complete decode/view/product chain must share a template"
        );
        assert!(
            !schedule.captured_outputs().iter().any(|name| [
                "decoded",
                "weight_view",
                "restored_weight"
            ]
            .contains(name)),
            "expanded weights must never be region liveouts"
        );

        let stream = Stream::new_default_gpu();
        let mut plan = crate::engine::Plan::new(Vec::new());
        let mut previous = Vec::new();
        let mut deferred_shapes = std::collections::HashSet::new();
        let mut packed_family_ready = false;
        for (step, &rows) in shapes.iter().enumerate() {
            // Fresh Compute arrays with the same retained executable cache.
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            if !grouped || rows <= fused::SMALL_GROUP_ROWS {
                ctx.set_general_trace(); // Supported paths cannot read Host payload/routes.
            }
            let packed = ctx.keep(Array::from_data(
                bytes.as_ptr().cast(),
                &[bytes.len() as i32],
                mlx::mlx_dtype__MLX_UINT8,
            ));
            ctx.seed("packed".into(), packed);
            let xdata: Vec<f32> = (0..rows * k)
                .map(|i| ((i + step as i32 * 2) % 11) as f32 * 0.02 - 0.05)
                .collect();
            let x = ctx.keep(Array::from_data(
                xdata.as_ptr().cast(),
                &[rows, k],
                mlx::mlx_dtype__MLX_FLOAT32,
            ));
            ctx.seed("x".into(), x);
            if grouped {
                let scores: Vec<f32> = (0..rows)
                    .flat_map(|row| {
                        (0..experts)
                            .map(move |expert| ((expert + row + step as i32) % experts) as f32)
                    })
                    .collect();
                let scores = ctx.keep(Array::from_data(
                    scores.as_ptr().cast(),
                    &[rows, experts],
                    mlx::mlx_dtype__MLX_FLOAT32,
                ));
                ctx.seed("raw_scores".into(), scores);
            }
            let _ = fused::take_test_kernel_kind();
            schedule.execute(&mut ctx, &nodes).unwrap();
            let witness = fused::take_test_kernel_kind();
            let counts = schedule.trace_counts();
            if retrace_steps.contains(&step) {
                assert_eq!(
                    witness,
                    if grouped && rows > fused::SMALL_GROUP_ROWS {
                        Some(KernelKind::Tiled)
                    } else if force_dense_fallback && rows > 4 {
                        None
                    } else {
                        Some(KernelKind::Matvec)
                    },
                    "cold/retrace must select the real live-shape path with S={rows}, dense fallback={force_dense_fallback}"
                );
                assert!(counts.iter().sum::<u64>() > previous.iter().sum::<u64>());
            } else {
                assert_eq!(
                    witness,
                    if grouped && rows > fused::SMALL_GROUP_ROWS {
                        Some(KernelKind::Tiled)
                    } else {
                        None
                    },
                    "cached traceable shapes replay compiled packed ops; deferred Host-route shapes remain eager"
                );
                assert_eq!(
                    counts, previous,
                    "S3 -> S1 -> S3 must reuse S3's exact grid specialization"
                );
            }
            previous = counts;
            if grouped && rows > fused::SMALL_GROUP_ROWS {
                if deferred_shapes.insert(rows) {
                    packed_family_ready = false;
                }
            } else {
                packed_family_ready = true;
            }
            assert_eq!(
                schedule.packed_native_families(),
                usize::from(packed_family_ready),
                "new Host-data failures must destroy only their native family; repeated known rejection must preserve the usable decode family"
            );
            let y = ctx.resolve(&reference("result")).unwrap();
            let decoded_shape = if grouped {
                vec![experts, n, k]
            } else {
                vec![n, k]
            };
            assert_eq!(
                output_has_decoded_kernel(y, &decoded_shape),
                force_dense_fallback && rows > 4,
                "actual replay graph must contain decoded W only for the legal small rank-2 fallback, S={rows}"
            );
            let mut outputs = VectorArray::new();
            outputs.append(y);
            crate::mlx::eval(&outputs).unwrap();
            let actual = unsafe {
                std::slice::from_raw_parts(
                    mlx::mlx_array_data_float32(y),
                    (rows * selections * n) as usize,
                )
            };
            for row in 0..rows {
                for slot in 0..selections {
                    let expert = if grouped {
                        (experts - 1 - slot - row - step as i32 + 2 * experts) % experts
                    } else {
                        0
                    };
                    for col in 0..n {
                        let expected: f32 = (0..k)
                            .map(|i| {
                                xdata[(row * k + i) as usize]
                                    * dense[((expert * n + col) * k + i) as usize]
                            })
                            .sum();
                        let tol = if force_dense_fallback && rows > 4 {
                            // Dense FP32 `mlx_matmul` fallback uses hardware TF32 (10-bit
                            // mantissa) on Apple M5 / Metal 4.0 NAX GPUs.
                            2e-3
                        } else {
                            2e-5
                        };
                        let got = actual[((row * selections + slot) * n + col) as usize];
                        assert!(
                            (got - expected).abs() < tol,
                            "S={rows}, step={step}, row={row}, slot={slot}, col={col}, got={got}, expected={expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn regional_gpu_lazy_producers_keep_shared_external_mixed_and_captured_weights_as_barriers() {
        let mut decode = node("DequantizePacked", &["packed"], "decoded");
        decode.strings.insert("format".into(), "gguf:q4_0".into());
        decode.int_arrays.insert("shape".into(), vec![5, 32]);
        let mut transpose = node("Transpose", &["decoded"], "weight");
        transpose.int_arrays.insert("perm".into(), vec![1, 0]);
        let mut product = node("MatMul", &["x", "weight"], "y");
        product.outputs[0].external = true;
        let mut base = vec![decode, transpose, product];
        for node in &mut base {
            node.compile_shape_safety = CompileShapeSafety::Shapeless;
        }
        recognize_with_policy(&mut base, true).unwrap();
        assert_eq!(
            crate::regional::Schedule::build_for_test(&base)
                .unwrap()
                .captured_gpu_lazy_decodes(),
            1
        );
        for variant in 0..5 {
            let mut nodes = base.clone();
            match variant {
                0 => {
                    // Two genuine packed consumers share W.
                    let mut other = nodes[2].clone();
                    other.outputs[0].name = "other".into();
                    nodes.push(other);
                }
                1 => nodes[0].outputs[0].external = true,
                2 => {
                    // An otherwise unused ordinary branch still owns a logical use.
                    nodes.insert(2, node("Identity", &["decoded"], "dead_view"));
                }
                3 => {
                    let mut branch = node("If", &["condition"], "branch_result");
                    branch.subgraphs.push(crate::engine::SubgraphDesc {
                        attr_name: "then_branch".into(),
                        input_names: vec![],
                        local_initializer_names: vec![],
                        output_names: vec!["decoded".into()],
                        nodes: vec![],
                    });
                    nodes.push(branch);
                }
                _ => {
                    // A legitimate constant Reshape remains deliberately outside
                    // this phase's GPU-lazy Transpose-only permission.
                    let payload: std::sync::Arc<crate::host_bytes::HostBytes> = std::sync::Arc::new(
                        [5i64, 32]
                            .into_iter()
                            .flat_map(i64::to_ne_bytes)
                            .collect::<Vec<_>>()
                            .into(),
                    );
                    let mut reshape = node("Reshape", &["decoded", "target_shape"], "reshaped");
                    reshape.inputs[1].source = Src::Initializer;
                    reshape.inputs[1].init = Some(crate::engine::InitData {
                        data: payload.as_ptr().cast(),
                        dtype: INT64,
                        shape: vec![2],
                        count: 2,
                        owned: Some(payload),
                    });
                    nodes[1].inputs[0] = reference("reshaped");
                    nodes.insert(1, reshape);
                    recognize_with_policy(&mut nodes, true).unwrap();
                }
            }
            let schedule = crate::regional::Schedule::build_for_test(&nodes).unwrap();
            assert_eq!(
                schedule.captured_gpu_lazy_decodes(),
                0,
                "variant {variant} must retain its old producer barriers"
            );
        }
        let mut cpu_only = base[0].clone();
        cpu_only
            .strings
            .insert("format".into(), "gguf:iq2_xxs".into());
        assert!(!gpu_lazy_decode(&cpu_only));
        let mut wrong_dtype = base[0].clone();
        wrong_dtype.outputs[0].otype = super::super::DOUBLE;
        assert!(!gpu_lazy_decode(&wrong_dtype));
        let mut wrong_block = base[0].clone();
        wrong_block.int_arrays.insert("shape".into(), vec![5, 31]);
        assert!(!gpu_lazy_decode(&wrong_block));
        let mut split = base.clone();
        split.insert(2, node("Identity", &["barrier_input"], "barrier"));
        assert_eq!(
            crate::regional::Schedule::build_for_test(&split)
                .unwrap()
                .captured_gpu_lazy_decodes(),
            0,
            "a producer may not escape across an eager span boundary"
        );
    }

    #[test]
    fn regional_gpu_lazy_permission_requires_the_actual_gpu_stream() {
        use crate::mlx::{Array, Stream, VectorArray};
        crate::mlx::install_error_handler();
        let mut decode = node("DequantizePacked", &["packed"], "decoded");
        decode.strings.insert("format".into(), "gguf:q4_0".into());
        decode.int_arrays.insert("shape".into(), vec![2, 32]);
        let mut transpose = node("Transpose", &["decoded"], "weight");
        transpose.int_arrays.insert("perm".into(), vec![1, 0]);
        let mut product = node("MatMul", &["x", "weight"], "y");
        product.outputs[0].external = true;
        let mut nodes = vec![decode, transpose, product];
        for node in &mut nodes {
            node.compile_shape_safety = CompileShapeSafety::Shapeless;
        }
        recognize_with_policy(&mut nodes, true).unwrap();
        let mut schedule = crate::regional::Schedule::build_for_test(&nodes).unwrap();
        assert_eq!(schedule.captured_gpu_lazy_decodes(), 1);
        let stream = Stream::new_default_cpu();
        let mut plan = crate::engine::Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        let mut bytes = Vec::new();
        for code in [0x98u8, 0xbau8] {
            bytes.extend([0, 0x3c]);
            bytes.extend([code; 16]);
        }
        let packed = ctx.keep(Array::from_data(
            bytes.as_ptr().cast(),
            &[bytes.len() as i32],
            mlx::mlx_dtype__MLX_UINT8,
        ));
        ctx.seed("packed".into(), packed);
        let values = [0.125f32; 32];
        let x = ctx.keep(Array::from_data(
            values.as_ptr().cast(),
            &[1, 32],
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        ctx.seed("x".into(), x);
        schedule.execute(&mut ctx, &nodes).unwrap();
        assert!(
            schedule.trace_counts().iter().all(|&count| count == 0),
            "a CPU stream must use the original eager lowering before any lazy GPU template trace"
        );
        let y = ctx.resolve(&reference("y")).unwrap();
        let mut outputs = VectorArray::new();
        outputs.append(y);
        crate::mlx::eval(&outputs).unwrap();
        let actual = unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(y), 2) };
        assert_eq!(actual, &[2.0, 10.0]);
    }

    #[test]
    fn regional_packed_shape_keyed_grids_retrace_and_reuse_on_gpu() {
        captured_shape_sequence(true, false, &[3, 1, 3], &[0, 1]);
        captured_shape_sequence(false, false, &[3, 1, 3], &[0, 1]);
    }

    #[test]
    fn regional_packed_nonstrict_unsupported_fastpath_uses_real_fallback_on_gpu() {
        captured_shape_sequence(false, true, &[5, 1, 5], &[0, 1]);
    }

    #[test]
    fn regional_packed_host_prefill_defers_only_its_signature_and_decode_still_captures_on_gpu() {
        captured_shape_sequence(true, false, &[5, 1, 5, 1, 6, 1, 1], &[0, 1, 4, 5]);
    }

    #[test]
    fn regional_packed_mutable_dependencies_cover_private_refs_and_preserve_fallback() {
        let mut topk = node("TopK", &["scores"], "values");
        topk.since_version = 1;
        topk.ints.insert("k".into(), 2);
        topk.outputs.push(OutRef {
            name: "indices".into(),
            external: false,
            ctx_index: 0,
            otype: INT64,
        });
        let mut nodes = vec![topk];
        nodes.extend(source(256));
        recognize_with_policy(&mut nodes, true).unwrap();
        let original = nodes.last().unwrap();
        let mut template = original.clone();
        template.visit_runtime_dependencies_mut(&mut |input| {
            input.ctx_index = 991;
            input.source = Src::CtxInput;
        });
        let mut names = Vec::new();
        template.visit_runtime_dependencies(&mut |input| {
            assert_eq!(input.ctx_index, 991);
            names.push(input.name.clone());
        });
        assert!(
            names.iter().any(|name| name == "packed") && names.iter().any(|name| name == "scores")
        );
        assert_eq!(
            template.inputs[1].source, original.inputs[1].source,
            "strict logical W is not a runtime dependency"
        );
        assert_eq!(template.inputs[1].ctx_index, original.inputs[1].ctx_index);
        template.op_type = "MatMul".into();
        template.visit_runtime_dependencies_mut(&mut |input| input.ctx_index = 992);
        assert_eq!(
            template.inputs[1].ctx_index, 992,
            "non-strict fallback still consumes the original decoded W"
        );
        original.visit_runtime_dependencies(&mut |input| assert_ne!(input.ctx_index, 991));
    }

    #[test]
    fn regional_packed_private_scores_and_fallback_match_scalar_on_gpu() {
        device_routed_topk_case(2, false, true, true);
        device_routed_topk_case(3, true, true, true);
        device_routed_topk_case(5, true, false, true);
    }

    #[test]
    fn device_routed_decode_matvec_matches_scalar_on_gpu() {
        device_routed_topk_case(2, false, true, false);
    }

    #[test]
    fn device_routed_flattened_down_uses_original_topk_rows_on_gpu() {
        for rows in [1, 3, 4] {
            device_routed_topk_case(rows, true, true, false);
        }
    }

    #[test]
    fn device_routed_large_original_topk_rows_preserve_tiled_fallback_on_gpu() {
        device_routed_topk_case(5, true, false, false);
    }

    #[test]
    fn packed_grouped_compile_certifies_encoded_and_zero_depth_banks() {
        for depth in [0, 256] {
            let mut nodes = source(depth);
            recognize_with_policy(&mut nodes, true).unwrap();
            assert!(nodes[1].packed_weight.is_some());
        }
    }

    #[test]
    fn packed_grouped_compile_rejects_disabled_fusion_but_preserves_standalone_decode() {
        let mut nodes = source(256);
        let error = recognize_with_policy(&mut nodes, false).unwrap_err();
        assert!(error.contains("cannot certify"), "{error}");
        assert!(nodes.iter().all(|node| node.packed_weight.is_none()));
        nodes.pop();
        recognize_with_policy(&mut nodes, false).unwrap();
        let mut plain = vec![node("GroupedMatMul", &["x", "float_bank", "indices"], "y")];
        recognize_with_policy(&mut plain, false).unwrap();
        assert!(plain[0].packed_weight.is_none());
    }

    #[test]
    fn packed_grouped_compile_rejects_an_uncertified_view_without_partial_publication() {
        let mut nodes = source(256);
        let mut view = node("Transpose", &["decoded"], "view");
        view.int_arrays.insert("perm".into(), vec![0, 0, 1]);
        let mut second = node("GroupedMatMul", &["x", "view", "indices"], "second");
        second.ints.insert("transB".into(), 1);
        // The first consumer is valid. Failure at the later shared consumer
        // must not leave an already published certificate on the first one.
        nodes.extend([view, second]);
        let error = recognize_with_policy(&mut nodes, true).unwrap_err();
        assert!(error.contains("cannot certify"), "{error}");
        assert!(nodes.iter().all(|node| node.packed_weight.is_none()));
    }

    #[test]
    fn packed_grouped_compile_rejects_expanded_boundaries_but_not_standalone_outputs() {
        let mut nodes = source(256);
        nodes[0].outputs[0].external = true;
        let error = recognize_with_policy(&mut nodes, true).unwrap_err();
        assert!(error.contains("internal decoded values=false"), "{error}");
        assert!(nodes.iter().all(|node| node.packed_weight.is_none()));
        nodes.pop();
        recognize_with_policy(&mut nodes, true).unwrap();
    }
    #[test]
    fn zero_transpose_and_reshape_certificates_execute_on_cpu_without_weight_headers() {
        use crate::engine::{ConstTensor, Plan};
        use crate::mlx::{Array, Stream};
        for (source_shape, transposed) in
            [([2, 0, 256], true), ([2, 4, 0], true), ([2, 4, 0], false)]
        {
            let mut nodes = source(source_shape[2]);
            nodes[0]
                .int_arrays
                .insert("shape".into(), source_shape.to_vec());
            let mut grouped = nodes.pop().unwrap();
            grouped.inputs[1] = reference("view");
            let mut view = if transposed {
                let mut view = node("Transpose", &["decoded"], "view");
                view.int_arrays.insert("perm".into(), vec![0, 2, 1]);
                view
            } else {
                let mut shape = node("Constant", &[], "shape");
                shape.outputs[0].otype = INT64;
                shape.tensors.insert(
                    "value".into(),
                    ConstTensor {
                        data: source_shape.iter().flat_map(|n| n.to_ne_bytes()).collect(),
                        shape: vec![3],
                        dtype: INT64,
                        count: 3,
                    },
                );
                nodes.push(shape);
                let mut view = node("Reshape", &["decoded", "shape"], "view");
                view.ints.insert("allowzero".into(), 1);
                view
            };
            view.outputs[0].external = false;
            nodes.extend([view, grouped]);
            recognize_with_policy(&mut nodes, true).unwrap();
            let grouped = nodes.last().unwrap();
            let pattern = grouped.packed_weight.as_ref().unwrap();
            let n = pattern.shape[1];
            let k = pattern.shape[2];
            let stream = Stream::new_default_cpu();
            let mut plan = Plan::new(vec![]);
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let packed = ctx.zeros(&[0], mlx::mlx_dtype__MLX_UINT8).unwrap();
            let mut packed_output = node("unused", &[], "packed").outputs.remove(0);
            packed_output.otype = super::super::UINT8;
            ctx.bind(&packed_output, packed);
            let x = ctx.zeros(&[1, k], mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            ctx.bind(&node("unused", &[], "x").outputs[0], x);
            let ids = [0i64, 1];
            let indices = ctx.keep(Array::from_data(
                ids.as_ptr().cast(),
                &[1, 2],
                mlx::mlx_dtype__MLX_INT64,
            ));
            let mut indices_output = node("unused", &[], "indices").outputs.remove(0);
            indices_output.otype = INT64;
            ctx.bind(&indices_output, indices);
            // No decoded/view tensor is bound. A dense fallback would fail.
            assert!(execute(&mut ctx, grouped).unwrap());
            let y = ctx.resolve(&reference("y")).unwrap();
            let y = ctx.contiguous_eval(y).unwrap();
            assert_eq!(ctx.shape_of(y), [1, 2, n]);
            let count = 2 * n as usize;
            if count != 0 {
                let values =
                    unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(y), count) };
                assert!(values.iter().all(|value| value.to_bits() == 0));
            }
            // A nonempty K=0 reduction validates IDs; empty Y reads none.
            let ids = [0i64, 2];
            let bad = ctx.keep(Array::from_data(
                ids.as_ptr().cast(),
                &[1, 2],
                mlx::mlx_dtype__MLX_INT64,
            ));
            ctx.bind(&indices_output, bad);
            if n == 0 {
                assert!(
                    execute(&mut ctx, grouped).unwrap(),
                    "empty output must not read invalid route values"
                );
            } else {
                assert!(
                    execute(&mut ctx, grouped)
                        .unwrap_err()
                        .contains("outside [0,2)")
                );
            }
        }
    }

    #[test]
    fn body_scope_outputs_and_disabled_fusion_are_refused_before_execution() {
        let region = ProtectedRegion {
            nodes: vec![0, 1],
            internal_names: vec!["decoded".into()],
            certifiable: true,
        };
        let decoded = std::collections::HashSet::from(["decoded".into()]);
        let y = std::collections::HashSet::from(["y".into()]);
        assert!(scoped_region_rejection(std::slice::from_ref(&region), &decoded, true).is_some());
        assert!(scoped_region_rejection(std::slice::from_ref(&region), &y, false).is_some());
        assert!(scoped_region_rejection(std::slice::from_ref(&region), &y, true).is_none());
        assert!(scoped_region_rejection(&[], &decoded, false).is_none());
        let mut nodes = source(256);
        assert!(
            !nodes[0].outputs[0].external,
            "nested body outputs lack root external flags"
        );
        assert!(
            recognize_in_scope(&mut nodes, true, &decoded)
                .unwrap_err()
                .contains("internal decoded values=false")
        );
        assert!(
            recognize_in_scope(&mut nodes, false, &y)
                .unwrap_err()
                .contains("cannot certify")
        );
        recognize_in_scope(&mut nodes, true, &y).unwrap();
    }
    #[test]
    fn empty_grouped_outputs_need_only_metadata_not_packed_or_route_payloads() {
        use crate::engine::{InitData, Plan};
        use crate::mlx::Stream;
        fn metadata(name: &str, dtype: ort::ONNXTensorElementDataType, shape: &[i64]) -> TensorRef {
            TensorRef {
                name: name.into(),
                source: Src::Initializer,
                init: Some(InitData {
                    data: std::ptr::null(),
                    shape: shape.to_vec(),
                    dtype,
                    count: shape.iter().product::<i64>() as usize,
                    owned: None,
                }),
                ..TensorRef::absent()
            }
        }
        for (shape, m, selections) in [
            ([2, 0, 256], 1, 2),
            ([2, 4, 256], 0, 2),
            ([2, 4, 256], 1, 0),
        ] {
            let mut nodes = source(256);
            nodes[0].int_arrays.insert("shape".into(), shape.to_vec());
            recognize_with_policy(&mut nodes, true).unwrap();
            let mut grouped = nodes.pop().unwrap();
            grouped.inputs[0] = metadata("unbound_x", FLOAT, &[m, shape[2]]);
            grouped.inputs[2] = metadata("unbound_routes", INT64, &[m, selections]);
            let stream = Stream::new_default_cpu();
            let mut plan = Plan::new(vec![]);
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            // Nothing binds packed, X, routes, decoded or view payloads.
            assert!(execute(&mut ctx, &grouped).unwrap());
            let y = ctx.resolve(&reference("y")).unwrap();
            assert_eq!(
                ctx.shape_of(y),
                [m as i32, selections as i32, shape[1] as i32]
            );
            assert_eq!(ctx.size_of(y), 0);
            grouped.inputs[0].init.as_mut().unwrap().dtype = INT64;
            assert!(
                execute(&mut ctx, &grouped)
                    .unwrap_err()
                    .contains("input/bias dtype")
            );
        }
    }

    #[test]
    fn nested_alias_captures_cannot_export_decoded_banks_and_shadowing_stays_legal() {
        use crate::engine::SubgraphDesc;
        let mut inner_if = node("If", &["inner_condition"], "middle_alias");
        inner_if.subgraphs.push(SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "then_branch".into(),
            input_names: vec![],
            output_names: vec!["outer_value".into()],
            nodes: vec![node("Identity", &["decoded"], "outer_value")],
        });
        let mut outer_if = node("If", &["condition"], "outer_alias");
        outer_if.subgraphs.push(SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "then_branch".into(),
            input_names: vec![],
            output_names: vec!["middle_alias".into()],
            nodes: vec![inner_if],
        });
        let mut nodes = source(256);
        nodes.push(outer_if);
        assert!(nested_desc_captures_name(&nodes, "decoded"));
        let outputs = std::collections::HashSet::from(["y".into(), "outer_alias".into()]);
        let error = recognize_in_scope(&mut nodes, true, &outputs).unwrap_err();
        assert!(error.contains("internal decoded values=false"), "{error}");
        assert!(nodes.iter().all(|node| node.packed_weight.is_none()));
        // A formal binding in the middle scope shadows the ancestor for all
        // deeper bodies, even when their aliases use the same spelling.
        nodes[2].subgraphs[0].input_names.push("decoded".into());
        assert!(!nested_desc_captures_name(&nodes, "decoded"));
        recognize_in_scope(&mut nodes, true, &outputs).unwrap();
    }
}
