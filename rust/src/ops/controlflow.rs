//! Control-flow op handlers: If, Scan, Loop. Faithful port of the C++ `ops/controlflow.cc`.
//!
//! Unlike ordinary ops these carry their computation as a nested subgraph (GraphProto) ATTRIBUTE — a
//! body ORT surfaces to a plugin EP via `Node_GetSubgraphs` (`plan_builder` captures each body
//! as a `NodeDesc::subgraphs` entry). The MLX EP owns the control-flow node WHOLE (its body is
//! declined for independent offload in `ep::get_capability`) and realizes the control flow by
//! translating the body inline through `TranslationContext::run_subgraph`:
//!
//!   * If — HOST-READABLE `cond` (graph input / initializer / outer-scope); read host-side and
//!     translate the taken branch only. A data-dependent `cond` produced by another node is declined
//!     (runs on ORT's CPU control-flow kernels).
//!   * Scan — SHAPE-SPECIALIZED trip count (the runtime scan-axis extent is fixed while tracing a
//!     shape-keyed closure). Unroll the body over each input's configured axis/direction, carrying
//!     state and stacking each output along its configured axis/direction.
//!   * Loop — CURRENT host-readable trip count M and initial condition; the body condition is a
//!     pass-through of its cond input. Unroll this call's M iterations; all carried state is explicit.
//!
//! Anything outside these supported host-readable forms is left unclaimed and runs on ORT's CPU control-flow
//! kernels (with the body ops still offloaded to MLX via the ordinary flat path).

use crate::engine::{
    MlxError, NodeDesc, Src, SubgraphDesc, TensorRef, TranslationContext, mlx_dtype_from_onnx,
};
use crate::ops::{gated_delta_scan, host_scan, selective_scan};
use crate::registry::{
    ClaimPredicate, ClaimResult, GraphView, K_ANY_OPSET, NodeView, OpHandler, OpRegistration,
    OpRegistry, ValueKind, is_movable,
};
use crate::sys::mlx;
use crate::sys::ort;
use crate::{deny, require};

// ---- shared helpers -----------------------------------------------------------------------------

/// Find a body subgraph by attribute name.
fn find_body<'a>(n: &'a NodeDesc, attr: &str) -> Option<&'a SubgraphDesc> {
    n.subgraphs.iter().find(|sg| sg.attr_name == attr)
}

fn control_scalar_bytes<const N: usize>(
    data: &[u8],
    dtype: mlx::mlx_dtype,
    expected: mlx::mlx_dtype,
    op: &str,
) -> Result<[u8; N], MlxError> {
    if dtype != expected {
        return Err(format!("MLX {op}: control has incorrect dtype"));
    }
    data.try_into()
        .map_err(|_| format!("MLX {op}: control must contain exactly one element"))
}

fn read_host_control<const N: usize>(
    ctx: &mut TranslationContext,
    r: &TensorRef,
    dtype: ort::ONNXTensorElementDataType,
    op: &str,
) -> Result<[u8; N], MlxError> {
    let expected = mlx_dtype_from_onnx(dtype);
    if r.source == Src::Intermediate {
        let host = host_scan::read_live(ctx, r, op)?;
        return control_scalar_bytes(host.data, host.dtype, expected, op);
    }
    // Trace placeholders in env are not host-readable. Keep direct inputs/initializers on
    // raw_host so ordinary If/Loop host-value specializations can still be compiled.
    let host = ctx.raw_host(r)?;
    if host.dtype != dtype {
        return Err(format!("MLX {op}: control has incorrect dtype"));
    }
    if host.count != 1 || host_scan::layout(&host.shape, expected, op)?.0 != N {
        return Err(format!(
            "MLX {op}: control must contain exactly one element"
        ));
    }
    if host.data.is_null() {
        return Err(format!("MLX {op}: control has null data"));
    }
    // The exact dtype and single-element layout establish N readable bytes.
    let data = unsafe { std::slice::from_raw_parts(host.data.cast::<u8>(), N) };
    control_scalar_bytes(data, expected, expected, op)
}

fn read_host_bool(ctx: &mut TranslationContext, r: &TensorRef, op: &str) -> Result<bool, MlxError> {
    let [value] = read_host_control(
        ctx,
        r,
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
        op,
    )?;
    Ok(value != 0)
}

/// Every node in a control-flow body must be MLX-translatable (recursively via the registry claim),
/// and the body must be free of float64 payload computation.
fn body_claimable(body: &GraphView) -> bool {
    !body.body_uses_float64_data()
        && body.all_nodes_claimable()
        && super::packed::body_region_rejection(body).is_none()
}

/// Name the first body node the registry refuses, for a denial reason that can be acted on.
fn body_rejection(body: &GraphView) -> String {
    if body.body_uses_float64_data() {
        return "body carries float64, which MLX can only evaluate on a CPU stream — a \
                control-flow body is translated inside the parent's (GPU) plan, so it is left to \
                ORT CPU"
            .to_string();
    }
    if let Some(reason) = super::packed::body_region_rejection(body) {
        return reason;
    }
    match body.first_unclaimable_node() {
        Some((op_type, name, reason)) => {
            let label = if name.is_empty() {
                op_type
            } else {
                format!("{op_type} '{name}'")
            };
            format!("body contains an unclaimable operation: {label}: {reason}")
        }
        None => "body contains an unclaimable operation".to_string(),
    }
}

fn is_bool(node: &NodeView, i: usize) -> bool {
    matches!(node.input_info(i), Some(info)
        if info.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)
}

fn is_int64(node: &NodeView, i: usize) -> bool {
    matches!(node.input_info(i), Some(info)
        if info.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
}

pub(super) fn normalized_axis(axis: i64, rank: usize) -> Option<usize> {
    let rank = rank as i64;
    let axis = if axis < 0 { axis + rank } else { axis };
    (0..rank).contains(&axis).then_some(axis as usize)
}

/// Control-flow bodies execute inside one fused plugin-EP node. ORT 1.29 exposes only
/// `KernelContext_GetOutput(dimensions)` at that boundary, which creates tensors rather than
/// sequence/optional values. Keep every non-tensor control-flow boundary on CPU instead of
/// producing an invalid fused graph.
fn require_tensor_control_flow_boundary(node: &NodeView, op: &str) -> ClaimResult {
    for i in 0..node.num_inputs() {
        if !node.input_present(i) {
            continue;
        }
        match node.input_kind(i) {
            Some(ValueKind::Tensor(info)) if is_movable(info.dtype) => {}
            Some(ValueKind::Tensor(info)) => deny!(
                "{op}: tensor input[{i}] dtype {} cannot cross the MLX array boundary",
                crate::registry::ort_dtype_name(info.dtype)
            ),
            Some(kind) => deny!(
                "{op}: {} input[{i}] cannot cross the ORT 1.29 plugin EP tensor boundary",
                kind.description()
            ),
            None => deny!("{op}: input[{i}] type information is unavailable"),
        }
    }
    for i in 0..node.num_outputs() {
        match node.output_kind(i) {
            Some(ValueKind::Tensor(info)) if is_movable(info.dtype) => {}
            Some(ValueKind::Tensor(info)) => deny!(
                "{op}: tensor output[{i}] dtype {} cannot cross the MLX array boundary",
                crate::registry::ort_dtype_name(info.dtype)
            ),
            Some(kind) => deny!(
                "{op}: {} output[{i}] cannot cross the ORT 1.29 plugin EP tensor boundary",
                kind.description()
            ),
            None => deny!("{op}: output[{i}] type information is unavailable"),
        }
    }
    Ok(())
}

fn scan_attr(n: &NodeDesc, name: &str, len: usize) -> Result<Vec<i64>, MlxError> {
    match n.int_arrays.get(name) {
        Some(values) if values.len() == len => Ok(values.clone()),
        Some(values) => Err(format!(
            "MLX Scan: {name} has {} values, expected {len}",
            values.len()
        )),
        None => Ok(vec![0; len]),
    }
}

// ---- If -----------------------------------------------------------------------------------------

fn if_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let cond = read_host_bool(ctx, &n.inputs[0], "If condition")?;
    let attr = if cond { "then_branch" } else { "else_branch" };
    let branch = find_body(n, attr)
        .ok_or_else(|| "MLX If: missing branch subgraph".to_string())?
        .clone();
    let outs = ctx.run_subgraph(&branch, &[])?;
    if outs.len() != n.outputs.len() {
        return Err("MLX If: branch output arity mismatch".to_string());
    }
    for (i, o) in n.outputs.iter().enumerate() {
        ctx.bind(o, outs[i]);
    }
    Ok(())
}

fn if_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() > 0,
        "expects 1 condition input and at least 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    require_tensor_control_flow_boundary(node, "If")?;
    require!(is_bool(node, 0), "condition input must have bool dtype");
    // The branch is selected host-side at translate time (`if_op` reads the condition),
    // so the condition MUST be host-readable: a graph input, initializer, or outer-scope value.
    // A runtime intermediate (e.g. Phi-4's long-context `Greater(total_seq_len, 4096)` rotary-cache
    // selector) remains on ORT CPU. Already-bound body formals can be read eagerly, but this
    // does not broaden the claim to node-produced conditions.
    require!(
        node.input_is_host_readable(0),
        "condition must be a graph input/initializer (data-dependent conditions run on CPU)"
    );
    let subs = node.subgraphs();
    require!(
        subs.len() == 2,
        "expects then_branch and else_branch subgraphs"
    );
    let (mut have_then, mut have_else) = (false, false);
    for (name, body) in &subs {
        match name.as_str() {
            "then_branch" => have_then = true,
            "else_branch" => have_else = true,
            _ => deny!("unsupported subgraph attribute {:?}", name),
        }
        require!(
            body.input_names().is_empty(),
            "{} must have no formal inputs",
            name
        );
        require!(
            body.output_names().len() == node.num_outputs(),
            "{} has {} outputs but the If node has {}",
            name,
            body.output_names().len(),
            node.num_outputs()
        );
        require!(
            body_claimable(body),
            "{} contains an unclaimable operation",
            name
        );
    }
    require!(
        have_then && have_else,
        "requires both then_branch and else_branch"
    );
    Ok(())
}

// ---- Scan ---------------------------------------------------------------------------------------

fn scan_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let num_scan =
        *n.ints
            .get("num_scan_inputs")
            .ok_or_else(|| "MLX Scan: missing num_scan_inputs".to_string())? as usize;
    let num_state = n.inputs.len() - num_scan;
    let body = find_body(n, "body")
        .ok_or_else(|| "MLX Scan: missing body subgraph".to_string())?
        .clone();

    let mut state: Vec<mlx::mlx_array> = Vec::with_capacity(num_state);
    for input in &n.inputs[..num_state] {
        state.push(ctx.resolve(input)?);
    }
    let mut scans: Vec<mlx::mlx_array> = Vec::with_capacity(num_scan);
    for i in 0..num_scan {
        scans.push(ctx.resolve(&n.inputs[num_state + i])?);
    }

    let num_scan_out = body.output_names.len() as i64 - num_state as i64;
    if num_scan_out < 0 {
        return Err("MLX Scan: body output arity".to_string());
    }
    let num_scan_out = num_scan_out as usize;
    let input_axes = scan_attr(n, "scan_input_axes", num_scan)?;
    let input_directions = scan_attr(n, "scan_input_directions", num_scan)?;
    let output_axes = scan_attr(n, "scan_output_axes", num_scan_out)?;
    let output_directions = scan_attr(n, "scan_output_directions", num_scan_out)?;

    let scan_shapes: Vec<Vec<i32>> = scans.iter().map(|&scan| ctx.shape_of(scan)).collect();
    let scan_axes: Vec<usize> = input_axes
        .iter()
        .zip(&scan_shapes)
        .map(|(&axis, shape)| {
            normalized_axis(axis, shape.len()).ok_or_else(|| {
                format!(
                    "MLX Scan: input axis {axis} invalid for rank {}",
                    shape.len()
                )
            })
        })
        .collect::<Result<_, _>>()?;
    let trip = scan_shapes[0][scan_axes[0]];
    if scan_shapes
        .iter()
        .zip(&scan_axes)
        .any(|(shape, &axis)| shape[axis] != trip)
    {
        return Err("MLX Scan: scan input sequence lengths differ".to_string());
    }

    if trip == 0 {
        for (o, &s) in n.outputs[..num_state].iter().zip(&state[..num_state]) {
            ctx.bind(o, s);
        }
        if num_scan_out == 0 {
            return Ok(());
        }
        // Derive output templates from dummy slices; nested host controls may be evaluated.
        // Temporary body state updates are discarded; only scan-output shapes/dtypes are used.
        let mut bin = state.clone();
        for (i, &scan) in scans.iter().enumerate() {
            let mut element_shape = scan_shapes[i].clone();
            element_shape.remove(scan_axes[i]);
            let dtype = ctx.dtype_of(scan);
            bin.push(ctx.zeros(&element_shape, dtype)?);
        }
        let templates = ctx.run_empty_scan_template(&body, &bin)?;
        for i in 0..num_scan_out {
            let template = templates[num_state + i];
            let mut shape = ctx.shape_of(template);
            let axis = normalized_axis(output_axes[i], shape.len() + 1).ok_or_else(|| {
                format!(
                    "MLX Scan: output axis {} invalid for rank {}",
                    output_axes[i],
                    shape.len() + 1
                )
            })?;
            shape.insert(axis, 0);
            let dtype = ctx.dtype_of(template);
            let empty = ctx.zeros(&shape, dtype)?;
            ctx.bind(&n.outputs[num_state + i], empty);
        }
        return Ok(());
    }

    if let Some(history) = gated_delta_scan::match_state_body(&body, num_state, num_scan) {
        let covered = scan_axes.iter().all(|&axis| axis == 0)
            && output_axes.iter().all(|&axis| axis == 0)
            && input_directions.iter().all(|&d| d == input_directions[0])
            && output_directions.iter().all(|&d| d == output_directions[0]);
        if covered {
            let mut inputs = state[..num_state].to_vec();
            inputs.extend_from_slice(&scans[..num_scan]);
            if let Some(outputs) = gated_delta_scan::emit_state(
                ctx,
                &inputs,
                history,
                input_directions[0] == 1,
                output_directions.first().copied().unwrap_or(0) == 1,
            )? {
                for (reference, value) in n.outputs.iter().zip(outputs) {
                    ctx.bind(reference, value);
                }
                ctx.mark_fast(if history {
                    gated_delta_scan::REPLAY_KERNEL_NAME
                } else {
                    gated_delta_scan::STATE_KERNEL_NAME
                });
                return Ok(());
            }
            ctx.mark_composed("gated-delta state dtype/shape unsupported -> generic Scan");
        } else {
            ctx.mark_composed("gated-delta state axes/directions unsupported -> generic Scan");
        }
    }

    if let Some(scale) = gated_delta_scan::match_reverse_body(&body, num_state, num_scan) {
        let covered_form = scan_axes.iter().all(|&axis| axis == 0)
            && output_axes.iter().all(|&axis| axis == 0)
            && input_directions.iter().all(|&d| d == input_directions[0])
            && output_directions.iter().all(|&d| d == output_directions[0]);
        if gated_delta_scan::reverse_disabled() {
            ctx.mark_composed("gated-delta reverse disabled by kill-switch -> generic Scan");
        } else if covered_form {
            let mut inputs = state[..num_state].to_vec();
            inputs.extend_from_slice(&scans[..num_scan]);
            if let Some(outputs) = gated_delta_scan::emit_reverse(
                ctx,
                &inputs,
                scale,
                input_directions[0] == 1,
                output_directions[0] == 1,
            )? {
                for (reference, value) in n.outputs.iter().zip(outputs) {
                    ctx.bind(reference, value);
                }
                ctx.mark_fast(gated_delta_scan::REVERSE_KERNEL_NAME);
                return Ok(());
            }
            ctx.mark_composed("gated-delta reverse dtype/shape unsupported -> generic Scan");
        } else {
            ctx.mark_composed("gated-delta reverse axes/directions unsupported -> generic Scan");
        }
    }

    let mut collected: Vec<Vec<mlx::mlx_array>> = vec![Vec::new(); num_scan_out];

    // Fused Mamba-1 selective scan: replaces the whole unroll below with one custom Metal kernel
    // that keeps the running state in registers. Declines (falls through to the unroll) unless the
    // body matches exactly and the shapes/dtypes are covered. See `ops/selective_scan.rs`.
    //
    // A matched body that cannot take the kernel is recorded as composed so a supported-shape or
    // kill-switch regression is visible. An unrelated Scan body is simply the generic path; it
    // never had this kernel available and must not pollute the composed-path warning counter.
    let fusable_form = num_scan_out == 1
        && input_directions.iter().all(|&d| d == input_directions[0])
        && scan_axes.iter().all(|&ax| ax == 0)
        && output_axes[0] == 0;
    // Preserve a production signal when the real exporter drifts structurally, without warning on
    // ordinary Scan nodes that never resembled this two-state/four-input recurrence.
    let selective_candidate = num_state == 2 && num_scan == 4 && num_scan_out == 1;
    let decline_reason: Option<&'static str> =
        match selective_scan::match_body(&body, num_state, num_scan) {
            Some(_) if selective_scan::disabled() => {
                Some("fused selective scan disabled by kill-switch -> unrolled per timestep")
            }
            Some(_) if !fusable_form => {
                Some("selective-scan form (axes/directions/outputs) not fusable -> unrolled")
            }
            Some(m) => {
                let fused = selective_scan::emit(
                    ctx,
                    state[m.h_state],
                    state[m.a_state],
                    scans[m.dt],
                    scans[m.b],
                    scans[m.c],
                    scans[m.x],
                    input_directions[0] == 1,
                    output_directions[0] == 1,
                )?;
                match fused {
                    Some((h_final, y)) => {
                        let a_pass = state[m.a_state];
                        ctx.bind(&n.outputs[m.h_state], h_final);
                        ctx.bind(&n.outputs[m.a_state], a_pass);
                        ctx.bind(&n.outputs[m.out_y], y);
                        ctx.mark_fast(selective_scan::KERNEL_NAME);
                        return Ok(());
                    }
                    None => Some(
                        "selective-scan body matched but shape/dtype unsupported by the fused \
                         kernel -> unrolled",
                    ),
                }
            }
            None if selective_candidate => {
                Some("selective-scan-shaped body was not recognised -> unrolled per timestep")
            }
            None => None,
        };

    for t in 0..trip {
        let mut bin: Vec<mlx::mlx_array> = Vec::with_capacity(num_state + num_scan);
        bin.extend_from_slice(&state[..num_state]);
        for (i, scan) in scans[..num_scan].iter().enumerate() {
            let shp = &scan_shapes[i];
            let axis = scan_axes[i];
            let index = if input_directions[i] == 0 {
                t
            } else {
                trip - 1 - t
            };
            let mut start = vec![0i32; shp.len()];
            let mut stop = shp.clone();
            start[axis] = index;
            stop[axis] = index + 1;
            let sl = ctx.slice(*scan, &start, &stop)?;
            let sq = ctx.squeeze(sl, axis as i32)?;
            bin.push(sq);
        }
        let bout = ctx.run_subgraph(&body, &bin)?;
        state[..num_state].copy_from_slice(&bout[..num_state]);
        for (coll, b) in collected
            .iter_mut()
            .zip(&bout[num_state..num_state + num_scan_out])
        {
            coll.push(*b);
        }
    }

    for (o, &s) in n.outputs[..num_state].iter().zip(&state[..num_state]) {
        ctx.bind(o, s);
    }
    for (i, coll) in collected.iter().enumerate() {
        if coll.is_empty() {
            return Err("MLX Scan: cannot stack an empty scan output".to_string());
        }
        let rank = ctx.shape_of(coll[0]).len() + 1;
        let axis = normalized_axis(output_axes[i], rank).ok_or_else(|| {
            format!(
                "MLX Scan: output axis {} invalid for rank {rank}",
                output_axes[i]
            )
        })?;
        let parts: Vec<mlx::mlx_array> = if output_directions[i] == 0 {
            coll.clone()
        } else {
            coll.iter().rev().copied().collect()
        };
        let stacked = ctx.stack(&parts, axis as i32)?;
        ctx.bind(&n.outputs[num_state + i], stacked);
    }
    // Recorded AFTER the unroll: translating the body dispatches through the registry, which
    // resets the per-node path mark, so a mark set before the loop would be clobbered.
    if let Some(reason) = decline_reason {
        ctx.mark_composed(reason);
    }
    Ok(())
}

fn scan_claim(node: &NodeView) -> ClaimResult {
    let ninputs = node.num_inputs();
    let noutputs = node.num_outputs();
    require_tensor_control_flow_boundary(node, "Scan")?;
    let num_scan = node.int_attr("num_scan_inputs", -1);
    require!(
        num_scan > 0 && (ninputs as i64) >= num_scan,
        "num_scan_inputs must be positive and no greater than the {} inputs, got {}",
        ninputs,
        num_scan
    );
    let num_state = ninputs as i64 - num_scan;
    require!(num_state >= 0, "num_scan_inputs exceeds input count");

    let read_attr = |name: &str, len: usize| -> Result<Vec<i64>, String> {
        let (present, values) = node.ints_attr(name);
        if !present {
            return Ok(vec![0; len]);
        }
        if values.len() != len {
            return Err(format!(
                "{name} has {} values, expected {len}",
                values.len()
            ));
        }
        Ok(values)
    };
    let input_axes = read_attr("scan_input_axes", num_scan as usize)?;
    let input_directions = read_attr("scan_input_directions", num_scan as usize)?;
    require!(
        input_directions.iter().all(|&v| v == 0 || v == 1),
        "scan_input_directions values must be 0 or 1"
    );

    let mut trip = None;
    for (scan_index, i) in (num_state..ninputs as i64).enumerate() {
        let info = match node.input_info(i as usize) {
            Some(info) => info,
            None => deny!("scan input {} lacks tensor type/shape info", i),
        };
        let axis = match normalized_axis(input_axes[scan_index], info.shape.len()) {
            Some(axis) => axis,
            None => deny!(
                "scan input {} axis {} is invalid for rank {}",
                i,
                input_axes[scan_index],
                info.shape.len()
            ),
        };
        require!(
            info.shape[axis] == -1 || info.shape[axis] >= 1,
            "scan input {} axis {} must be non-empty or dynamic, got shape {:?}",
            i,
            input_axes[scan_index],
            info.shape
        );
        if info.shape[axis] >= 1 {
            if let Some(expected) = trip {
                require!(
                    info.shape[axis] == expected,
                    "scan inputs must have equal known sequence lengths, got {} and {}",
                    expected,
                    info.shape[axis]
                );
            } else {
                trip = Some(info.shape[axis]);
            }
        }
    }

    let subs = node.subgraphs();
    require!(
        subs.len() == 1 && subs[0].0 == "body",
        "requires exactly one body subgraph"
    );
    let body = &subs[0].1;
    require!(
        body.input_names().len() as i64 == num_state + num_scan,
        "body has {} inputs, expected {} carried-state plus scan inputs",
        body.input_names().len(),
        num_state + num_scan
    );
    require!(
        (body.output_names().len() as i64) >= num_state,
        "body has {} outputs but requires at least {} carried-state outputs",
        body.output_names().len(),
        num_state
    );
    require!(
        noutputs == body.output_names().len(),
        "Scan has {} outputs but body has {}",
        noutputs,
        body.output_names().len()
    );
    require!(body_claimable(body), "{}", body_rejection(body));
    let num_scan_out = body.output_names().len() - num_state as usize;
    let output_axes_present = node.ints_attr("scan_output_axes").0;
    let output_axes = read_attr("scan_output_axes", num_scan_out)?;
    let output_directions = read_attr("scan_output_directions", num_scan_out)?;
    require!(
        output_directions.iter().all(|&v| v == 0 || v == 1),
        "scan_output_directions values must be 0 or 1"
    );
    if output_axes_present {
        for (i, &axis) in output_axes.iter().enumerate() {
            let output_index = num_state as usize + i;
            let info = match node.output_info(output_index) {
                Some(info) => info,
                None => deny!("scan output {} lacks tensor type/shape info", output_index),
            };
            require!(
                normalized_axis(axis, info.shape.len()).is_some(),
                "scan output {} axis {} is invalid for rank {}",
                output_index,
                axis,
                info.shape.len()
            );
        }
    }
    Ok(())
}

// ---- Loop ---------------------------------------------------------------------------------------

/// True iff the body's cond output (body output 0) is a pass-through of the body's cond input (body
/// input 1): either a direct graph-output alias, or an Identity node copying it.
fn loop_cond_is_passthrough(body: &GraphView) -> bool {
    let bin = body.input_names();
    let bout = body.output_names();
    if bin.len() < 2 || bout.is_empty() {
        return false;
    }
    let cond_in = &bin[1];
    let cond_out = &bout[0];
    if cond_in.is_empty() || cond_out.is_empty() {
        return false;
    }
    if cond_in == cond_out {
        return true;
    }
    for node in body.nodes() {
        if node.op_type() != "Identity" {
            continue;
        }
        let ins = node.input_names();
        let outs = node.output_names();
        if ins.len() == 1 && outs.len() == 1 && &ins[0] == cond_in && &outs[0] == cond_out {
            return true;
        }
    }
    false
}

fn loop_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let body = find_body(n, "body")
        .ok_or_else(|| "MLX Loop: missing body subgraph".to_string())?
        .clone();
    let num_state = n.inputs.len() - 2; // inputs = [M, cond, state...]

    let trip_count = i64::from_ne_bytes(read_host_control(
        ctx,
        &n.inputs[0],
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        "Loop trip count",
    )?);
    let cond0 = read_host_bool(ctx, &n.inputs[1], "Loop condition")?;
    let trip = if cond0 { trip_count } else { 0 };

    let mut state: Vec<mlx::mlx_array> = Vec::with_capacity(num_state);
    for i in 0..num_state {
        state.push(ctx.resolve(&n.inputs[2 + i])?);
    }

    for t in 0..trip {
        let iter = ctx.scalar_i64(t);
        let condin = ctx.scalar_bool(true);
        let mut bin: Vec<mlx::mlx_array> = Vec::with_capacity(2 + num_state);
        bin.push(iter);
        bin.push(condin);
        bin.extend_from_slice(&state[..num_state]);
        let bout = ctx.run_subgraph(&body, &bin)?;
        // bout[0] = cond_out (pass-through, guaranteed true by claim); bout[1..] = carried state.
        state[..num_state].copy_from_slice(&bout[1..1 + num_state]);
    }

    for (o, &s) in n.outputs[..num_state].iter().zip(&state[..num_state]) {
        ctx.bind(o, s);
    }
    Ok(())
}

fn loop_claim(node: &NodeView) -> ClaimResult {
    const UNSUPPORTED: &str = "Loop: only host-readable trip-count/initial-condition loops with passthrough body cond and explicit carried state are unrolled; scan outputs and node-produced controls stay on CPU";
    let ninputs = node.num_inputs();
    require_tensor_control_flow_boundary(node, "Loop")?;
    require!(ninputs >= 2, "{}", UNSUPPORTED);
    let num_state = ninputs - 2;
    require!(is_int64(node, 0) && is_bool(node, 1), "{}", UNSUPPORTED);
    require!(
        node.input_is_host_readable(0) && node.input_is_host_readable(1),
        "Loop: trip count and initial condition must be graph inputs/initializers \
         (node-produced controls run on CPU)"
    );

    let subs = node.subgraphs();
    require!(subs.len() == 1 && subs[0].0 == "body", "{}", UNSUPPORTED);
    let body = &subs[0].1;
    require!(body.input_names().len() == 2 + num_state, "{}", UNSUPPORTED);
    require!(
        body.output_names().len() == 1 + num_state,
        "{}",
        UNSUPPORTED
    );
    require!(node.num_outputs() == num_state, "{}", UNSUPPORTED);
    require!(loop_cond_is_passthrough(body), "{}", UNSUPPORTED);
    require!(body_claimable(body), "{}", UNSUPPORTED);
    Ok(())
}

// ---- registration -------------------------------------------------------------------------------

fn shapeless(
    registry: &mut OpRegistry,
    op_type: &'static str,
    handler: OpHandler,
    claim: ClaimPredicate,
    semantic_state: crate::registry::SemanticState,
) {
    registry.register_shapeless(OpRegistration {
        semantic_state,
        domain: "",
        op_type,
        min_opset: K_ANY_OPSET,
        max_opset: K_ANY_OPSET,
        handler,
        claim,
    });
}

fn shape_keyed(
    registry: &mut OpRegistry,
    op_type: &'static str,
    handler: OpHandler,
    claim: ClaimPredicate,
    reason: &'static str,
) {
    registry.register_shape_keyed(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Unknown,
            domain: "",
            op_type,
            min_opset: K_ANY_OPSET,
            max_opset: K_ANY_OPSET,
            handler,
            claim,
        },
        reason,
    );
}

pub fn register(registry: &mut OpRegistry) {
    // Each call reads its current control and lexical inputs; branches bind only
    // explicit outputs. The actual Plan additionally audits every nested body.
    shapeless(
        registry,
        "If",
        if_op,
        if_claim,
        crate::registry::SemanticState::Stateless,
    );
    shape_keyed(
        registry,
        "Scan",
        scan_op,
        scan_claim,
        "emits MLX Slice and, for fused selective scans, CustomKernel; neither implements Primitive::output_shapes in MLX 0.32.2",
    );
    // Iteration state is local to this call and initialized from explicit inputs.
    // The compiled general route keys on current trip/cond, or declines to eager.
    shapeless(
        registry,
        "Loop",
        loop_op,
        loop_claim,
        crate::registry::SemanticState::Stateless,
    );
}

#[cfg(test)]
mod tests {
    use super::control_scalar_bytes;
    use crate::sys::mlx;

    #[test]
    fn control_scalars_keep_exact_bytes() {
        for value in [
            i64::MIN,
            -(1i64 << 53) - 1,
            -1,
            0,
            1,
            (1i64 << 53) + 1,
            i64::MAX,
        ] {
            let bytes = control_scalar_bytes(
                &value.to_ne_bytes(),
                mlx::mlx_dtype__MLX_INT64,
                mlx::mlx_dtype__MLX_INT64,
                "Loop trip count",
            )
            .unwrap();
            assert_eq!(i64::from_ne_bytes(bytes), value);
        }
        for value in [0u8, 1] {
            assert_eq!(
                control_scalar_bytes::<1>(
                    &[value],
                    mlx::mlx_dtype__MLX_BOOL,
                    mlx::mlx_dtype__MLX_BOOL,
                    "If condition",
                )
                .unwrap(),
                [value],
            );
        }
    }

    #[test]
    fn control_scalars_reject_wrong_dtype_and_element_count() {
        for data in [&[][..], &[0u8; 7][..], &[0u8; 16][..]] {
            assert!(
                control_scalar_bytes::<8>(
                    data,
                    mlx::mlx_dtype__MLX_INT64,
                    mlx::mlx_dtype__MLX_INT64,
                    "Loop trip count",
                )
                .is_err()
            );
        }
        for data in [&[][..], &[0u8; 2][..]] {
            assert!(
                control_scalar_bytes::<1>(
                    data,
                    mlx::mlx_dtype__MLX_BOOL,
                    mlx::mlx_dtype__MLX_BOOL,
                    "If condition",
                )
                .is_err()
            );
        }
        assert!(
            control_scalar_bytes::<8>(
                &[0; 8],
                mlx::mlx_dtype__MLX_FLOAT64,
                mlx::mlx_dtype__MLX_INT64,
                "Loop trip count",
            )
            .is_err()
        );
        assert!(
            control_scalar_bytes::<1>(
                &[1],
                mlx::mlx_dtype__MLX_UINT8,
                mlx::mlx_dtype__MLX_BOOL,
                "If condition",
            )
            .is_err()
        );
    }
}
