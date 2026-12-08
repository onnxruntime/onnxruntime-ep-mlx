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

/// In-range provenance, not a cached observation of routing values. The TopK is in this
/// compiled scope; only integer value-preserving views may connect its index output.
#[derive(Clone)]
struct DeviceRouteProof {
    scores: TensorRef,
    axis: i64,
}

impl DeviceRouteProof {
    /// TopK selects distinct source positions in each axis slice, even when values tie.
    /// A value-preserving view cannot increase total occurrences of any expert. Therefore
    /// the product of non-axis dimensions bounds routes per expert after flattening too.
    fn decode_rows(&self, shape: &[i32], experts: i32) -> Option<i32> {
        let rank = i64::try_from(shape.len()).ok()?;
        let axis = if self.axis < 0 {
            self.axis.checked_add(rank)?
        } else {
            self.axis
        };
        let axis = usize::try_from(axis).ok()?;
        if experts <= 0 || shape.get(axis).copied()? != experts {
            return None;
        }
        let rows = shape
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != axis)
            .try_fold(1i32, |rows, (_, &dim)| {
                (dim > 0)
                    .then_some(dim)
                    .and_then(|dim| rows.checked_mul(dim))
            })?;
        (1..=fused::SMALL_GROUP_ROWS)
            .contains(&rows)
            .then_some(rows)
    }
}

fn device_route_proof<'a>(
    mut value: &'a TensorRef,
    producers: &HashMap<&str, &'a NodeDesc>,
    remaining: usize,
) -> Option<DeviceRouteProof> {
    for _ in 0..remaining {
        if value.source != Src::Intermediate {
            return None;
        }
        let node = *producers.get(value.name.as_str())?;
        if !node.domain.is_empty() {
            return None;
        }
        if node.op_type == "TopK" && node.outputs.get(1)?.name == value.name {
            return Some(DeviceRouteProof {
                scores: node.inputs.first()?.clone(),
                axis: *node.ints.get("axis").unwrap_or(&-1),
            });
        }
        if node.outputs.len() != 1
            || !matches!(
                node.op_type.as_str(),
                "Identity" | "Reshape" | "Squeeze" | "Unsqueeze" | "Transpose"
            )
        {
            return None;
        }
        value = node.inputs.first()?;
    }
    None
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
        weight.device_routes =
            device_route_proof(node.inputs.get(2)?, producers, producers.len() + 1);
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
        (
            nodes
                .iter()
                .map(|node| recognize_consumer(node, &producers))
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
            nodes.push(node(op, &[input], output));
        }
        let producers = nodes
            .iter()
            .flat_map(|n| n.outputs.iter().map(move |o| (o.name.as_str(), n)))
            .collect();
        let proof = device_route_proof(&reference("t"), &producers, nodes.len() + 1).unwrap();
        assert_eq!(proof.scores.name, "scores");
        assert_eq!(proof.decode_rows(&[1, 3], 3), Some(1));
        assert_eq!(proof.decode_rows(&[1, 4], 3), None);
        assert_eq!(proof.decode_rows(&[], 3), None);
        assert!(device_route_proof(&reference("values"), &producers, nodes.len() + 1).is_none());
        assert!(device_route_proof(&reference("outside"), &producers, nodes.len() + 1).is_none());
        assert!(device_route_proof(&reference("t"), &producers, 1).is_none());
        for op in ["Cast", "Add", "Gather", "If"] {
            let unsafe_view = node(op, &["indices"], "unsafe");
            let mut producers = producers.clone();
            producers.insert("unsafe", &unsafe_view);
            assert!(
                device_route_proof(&reference("unsafe"), &producers, nodes.len() + 1).is_none()
            );
        }
        let mut boundary = reference("indices");
        boundary.source = Src::CtxInput;
        assert!(device_route_proof(&boundary, &producers, nodes.len() + 1).is_none());
        let positive = DeviceRouteProof {
            scores: reference("scores"),
            axis: 1,
        };
        assert_eq!(positive.decode_rows(&[2, 3, 2], 3), Some(4));
        assert_eq!(positive.decode_rows(&[2], 3), None);
        assert_eq!(positive.decode_rows(&[2, 3, 3], 3), None); // large R retains tiled routing
        assert_eq!(positive.decode_rows(&[i32::MAX, 3, 2], 3), None); // product overflow
        assert_eq!(positive.decode_rows(&[0, 3, 2], 3), None);
        assert_eq!(positive.decode_rows(&[-1, 3, 2], 3), None);
        let invalid_axis = DeviceRouteProof {
            scores: reference("scores"),
            axis: i64::MIN,
        };
        assert_eq!(invalid_axis.decode_rows(&[1, 3], 3), None);
    }

    #[test]
    fn device_route_hidden_score_dependencies_keep_entire_claim_eager() {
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
        let mut plan = crate::engine::Plan::new(nodes);
        plan.general.enabled = crate::compiled::general_enabled(false, &plan.nodes);
        plan.regional = crate::regional::Schedule::build(&plan.nodes);
        assert!(
            !plan.general.enabled,
            "private runtime dependencies are not yet capture parameters"
        );
        assert!(
            plan.regional.is_none(),
            "private descriptors must block regional liveness splitting"
        );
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

    fn device_routed_topk_case(topk_rows: i32, flatten_down: bool, expect_device: bool) {
        use crate::mlx::{Array, Stream, VectorArray};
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
            ("scores", scores, FLOAT),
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
            nodes.insert(
                1,
                node("Reshape", &["top_indices", "route_shape"], "indices"),
            );
        } else {
            nodes.insert(1, node("Identity", &["top_indices"], "indices"));
        }
        recognize_with_policy(&mut nodes, true).unwrap();
        let grouped = nodes.last().unwrap();
        assert!(
            grouped
                .packed_weight
                .as_ref()
                .unwrap()
                .device_routes
                .is_some()
        );
        ctx.translate_nodes(&nodes[..2]).unwrap();
        // A payload read of dynamic `indices` would fail in this mode. The product must
        // remain lazy and use its live TopK axis proof rather than reading route values.
        if expect_device {
            ctx.set_general_trace();
        }
        let _ = fused::take_test_kernel_kind();
        assert!(execute(&mut ctx, grouped).unwrap());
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
        let y = ctx.resolve(&reference("y")).unwrap();
        let mut arrays = VectorArray::new();
        arrays.append(y);
        crate::mlx::eval(&arrays).unwrap();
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

    #[test]
    fn device_routed_decode_matvec_matches_scalar_on_gpu() {
        device_routed_topk_case(2, false, true);
    }

    #[test]
    fn device_routed_flattened_down_uses_original_topk_rows_on_gpu() {
        for rows in [1, 3, 4] {
            device_routed_topk_case(rows, true, true);
        }
    }

    #[test]
    fn device_routed_large_original_topk_rows_preserve_tiled_fallback_on_gpu() {
        device_routed_topk_case(5, true, false);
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
            attr_name: "then_branch".into(),
            input_names: vec![],
            output_names: vec!["outer_value".into()],
            nodes: vec![node("Identity", &["decoded"], "outer_value")],
        });
        let mut outer_if = node("If", &["condition"], "outer_alias");
        outer_if.subgraphs.push(SubgraphDesc {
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
