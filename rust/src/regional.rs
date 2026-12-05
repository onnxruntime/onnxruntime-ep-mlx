//! Internal, pure-array capture within ONE ordinary claim. Not an ORT boundary.
//!
//! Parent TranslationContext stays alive. Trace callbacks can touch only an
//! independently owned template, never the parent's Plan, cache or env.
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::ffi::c_void;
use std::ops::Range;
use std::panic::AssertUnwindSafe;
use std::rc::Rc;

use crate::engine::{MlxError, NodeDesc, Plan, Src, TensorRef, TranslationContext};
use crate::mlx::{Closure, VectorArray};
use crate::registry::SemanticState;
use crate::sys::{mlx as mlxsys, ort};

pub(crate) struct Schedule {
    regions: Vec<Region>,
}

struct Schema {
    range: Range<usize>,
    arguments: Vec<TensorRef>,
    fixed_initializers: Vec<TensorRef>,
    outputs: Vec<String>,
}
impl Schema {
    /// Retain only explicitly certified fixed bindings, not a copy of Parent's
    /// cache. Resolve all owners before publishing any into the template so a
    /// failed retain leaves binding retryable without partial template state.
    fn retain_fixed<T, E>(
        &self,
        mut retain: impl FnMut(&TensorRef) -> Result<T, E>,
    ) -> Result<Vec<(String, T)>, E> {
        self.fixed_initializers
            .iter()
            .map(|reference| retain(reference).map(|owner| (reference.name.clone(), owner)))
            .collect()
    }

    fn visit_arguments<E>(
        &self,
        mut resolve: impl FnMut(&TensorRef) -> Result<(), E>,
    ) -> Result<(), E> {
        for input in &self.arguments {
            resolve(input)?;
        }
        Ok(())
    }
}

struct Region {
    schema: Schema,
    needs_preflight: bool,
    state: RegionState,
}

// Field order matters: the closure's raw callback payload expires before the
// last Rc owner of that payload. Rc preserves shared provenance through moves;
// no Box unique reborrow or ParentPlan raw pointer is used during callback.
struct RegionState {
    closure: Option<Closure>,
    template: Rc<Template>,
    disabled: Option<String>,
    shapes: ShapeCache,
    fixed_bound: bool,
}
type ShapeSignature = Vec<(mlxsys::mlx_dtype, Vec<i64>)>;
#[derive(Default)]
struct ShapeCache {
    signatures: Vec<ShapeSignature>,
}
impl ShapeCache {
    fn admit(&mut self, key: ShapeSignature) -> bool {
        if self.signatures.contains(&key) {
            return true;
        }
        if self.signatures.len() >= crate::compiled::MAX_COMPILED_SPECIALIZATIONS {
            return false;
        }
        self.signatures.push(key);
        true
    }
}

impl RegionState {
    fn accept_outputs(
        &mut self,
        live: usize,
        returned: usize,
        guards: usize,
    ) -> Result<bool, MlxError> {
        if self.disabled.is_some() {
            return Ok(false);
        }
        let expected = live
            .checked_add(guards)
            .ok_or("MLX region output/guard count overflows")?;
        if returned != expected {
            return Err("MLX region closure returned an invalid live-output/guard count; rebuild its schema".into());
        }
        if guards != 0 {
            self.disabled = Some("workspace guards require eager execution".into());
            return Ok(false);
        }
        Ok(true)
    }
}

struct Template {
    plan: RefCell<Plan>,
    inputs: Vec<String>,
    outputs: Vec<String>,
    active: Cell<Option<Call>>,
    traces: Cell<u64>,
    guards: Cell<usize>,
    last_error: RefCell<Option<String>>,
}
#[derive(Clone, Copy)]
struct Call {
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    stream: mlxsys::mlx_stream,
    resources: *const crate::resources::OperationResources,
}
// The current operation lends resources ONLY across synchronous compile/apply.
// A stale/later callback sees None rather than dereferencing an expired owner.
struct ActiveCall<'a>(&'a Cell<Option<Call>>);
impl Drop for ActiveCall<'_> {
    fn drop(&mut self) {
        self.0.set(None);
    }
}

fn owned_initializer(input: &TensorRef) -> bool {
    input.source == Src::Initializer && input.init.as_ref().is_some_and(|data| data.owned.is_some())
}

/// Only Graph-certified, non-overridable initializers receive constant=true
/// plus InitData in plan_builder. Source-byte immutability alone does not mint
/// this fact: ordinary runtime/expert bindings remain explicit current arrays.
fn fixed_context_initializer(input: &TensorRef) -> bool {
    input.source == Src::CtxInput && input.constant && input.init.is_some()
}

/// Keep genuine owned and certified context initializers constant. Every other
/// external binding is parameterized so Parent's name cache cannot shadow it.
fn parameterized(nodes: &[NodeDesc]) -> (Vec<NodeDesc>, Vec<TensorRef>, Vec<TensorRef>) {
    let produced: HashSet<_> = nodes
        .iter()
        .flat_map(|n| n.outputs.iter().map(|o| o.name.as_str()))
        .collect();
    let mut seen = HashSet::new();
    let mut args = Vec::new();
    let mut fixed = Vec::new();
    let mut template = nodes.to_vec();
    for node in &mut template {
        for input in &mut node.inputs {
            if input.source == Src::Absent
                || owned_initializer(input)
                || produced.contains(input.name.as_str())
            {
                continue;
            }
            if fixed_context_initializer(input) {
                if seen.insert(input.name.clone()) {
                    fixed.push(input.clone());
                }
                continue;
            }
            if seen.insert(input.name.clone()) {
                let mut argument = input.clone();
                // Read a current context binding rather than a persistent
                // name-only Parent cache entry. Immutable source import still
                // uses the parent's exact per-source owner/offset cache.
                argument.constant = false;
                argument.shape_const = false;
                args.push(argument);
            }
            input.source = Src::Intermediate;
            input.ctx_index = 0;
            input.constant = false;
            input.shape_const = false;
            input.init = None;
        }
    }
    (template, args, fixed)
}

fn opaque_inputs(node: &NodeDesc) -> bool {
    node.qdq.is_some() || node.lut4.is_some() || node.packed_weight.is_some()
}
fn opaque_tree(node: &NodeDesc) -> bool {
    opaque_inputs(node)
        || node
            .subgraphs
            .iter()
            .any(|body| body.nodes.iter().any(opaque_tree))
}

// Inspect borrowed structure BEFORE cloning. Constant tensor attributes own
// Vec payloads, and nested bodies can contain arbitrarily large literals.
// They remain eager boundaries; genuine InitData owners use Arc instead.
fn structurally_eligible(node: &NodeDesc) -> bool {
    node.subgraphs.is_empty()
        && node.tensors.is_empty()
        && !opaque_inputs(node)
        && crate::registry::semantic_state(node) == SemanticState::Stateless
        && node.compile_shape_safety.allows_shape_keyed()
}
fn eligible(node: &NodeDesc) -> bool {
    structurally_eligible(node)
        && crate::compiled::general_enabled(false, std::slice::from_ref(node))
}
fn uses(nodes: &[NodeDesc], names: &mut HashSet<String>) {
    for node in nodes {
        names.extend(
            node.inputs
                .iter()
                .filter(|i| i.source != Src::Absent)
                .map(|i| i.name.clone()),
        );
        for body in &node.subgraphs {
            // An empty branch/body may return a lexical capture directly,
            // without any node input referencing that outer value.
            names.extend(body.output_names.iter().cloned());
            uses(&body.nodes, names);
        }
    }
}

impl Schedule {
    pub(crate) fn build(nodes: &[NodeDesc]) -> Option<Self> {
        // Private composite descriptors contain additional operand references.
        // Until those expose a canonical visitor, keep such plans on their
        // existing path rather than invent incomplete live-in/liveness facts.
        if nodes.iter().any(opaque_tree) {
            return None;
        }
        let safe: Vec<_> = nodes
            .iter()
            .map(|node| {
                if !structurally_eligible(node) {
                    return false;
                }
                let (template, _, _) = parameterized(std::slice::from_ref(node));
                eligible(&template[0])
            })
            .collect();
        // Preserve existing whole-compiled or wholly-eager plans unchanged.
        if safe.iter().all(|v| *v) || safe.iter().all(|v| !*v) {
            return None;
        }
        let mut regions = Vec::new();
        let mut start = 0;
        while start < nodes.len() {
            if !safe[start] {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < nodes.len() && safe[end] {
                end += 1;
            }
            let (template, arguments, fixed_initializers) = parameterized(&nodes[start..end]);
            // Recheck the entire parameterized region: outside values must not
            // inherit a host-parameter guard from a former CtxInput/constant.
            if !template.iter().all(eligible) {
                start = end;
                continue;
            }
            let mut live = HashSet::new();
            uses(&nodes[end..], &mut live);
            let outputs: Vec<_> = nodes[start..end]
                .iter()
                .flat_map(|n| &n.outputs)
                .filter(|o| o.external || live.contains(&o.name))
                .map(|o| o.name.clone())
                .collect();
            if !outputs.is_empty() {
                let input_names = arguments.iter().map(|i| i.name.clone()).collect();
                let owner = Rc::new(Template {
                    plan: RefCell::new(Plan::new(template)),
                    inputs: input_names,
                    outputs: outputs.clone(),
                    active: Cell::new(None),
                    traces: Cell::new(0),
                    guards: Cell::new(0),
                    last_error: RefCell::new(None),
                });
                regions.push(Region {
                    schema: Schema {
                        range: start..end,
                        arguments,
                        fixed_initializers,
                        outputs,
                    },
                    needs_preflight: nodes[start..end]
                        .iter()
                        .any(crate::compiled::needs_preflight),
                    state: RegionState {
                        closure: None,
                        template: owner,
                        disabled: None,
                        shapes: ShapeCache::default(),
                        fixed_bound: false,
                    },
                });
            }
            start = end;
        }
        (!regions.is_empty()).then_some(Self { regions })
    }

    pub(crate) fn execute(
        &mut self,
        parent: &mut TranslationContext<'_>,
        nodes: &[NodeDesc],
    ) -> Result<(), MlxError> {
        let mut cursor = 0;
        for (id, region) in self.regions.iter_mut().enumerate() {
            parent.translate_nodes(&nodes[cursor..region.schema.range.start])?;
            let original = &nodes[region.schema.range.clone()];
            if !region.apply(parent, original, id, nodes.as_ptr() as usize)? {
                parent.translate_nodes(original)?;
            }
            cursor = region.schema.range.end;
        }
        parent.translate_nodes(&nodes[cursor..])
    }
}

impl Region {
    fn apply(
        &mut self,
        parent: &mut TranslationContext<'_>,
        original: &[NodeDesc],
        id: usize,
        partition: usize,
    ) -> Result<bool, MlxError> {
        if let Some(reason) = self.state.disabled.as_deref() {
            crate::trace::tracer().record_region(partition, id, original.len(), "NA", Some(reason));
            return Ok(false);
        }
        if self.needs_preflight && !crate::compiled::validate_preflight(parent, original)? {
            crate::trace::tracer().record_region(
                partition,
                id,
                original.len(),
                "NA",
                Some("actual-view preflight declined"),
            );
            return Ok(false);
        }
        if !self.state.fixed_bound {
            // Parent resolves through its existing source import/shared pool or
            // safe compatibility fallback exactly once. An empty template's
            // import map must not trigger another large-bank fallback copy.
            // Array::retained shares the native Data owner (including imported
            // SourceOwner or managed HostBytes), never a borrowed ORT pointer.
            let bindings = self.schema.retain_fixed(|reference| {
                let context = |error| {
                    format!(
                        "MLX region fixed initializer {:?} (context input {}): {error}; \
                         preserve its owning source binding and retry Compute",
                        reference.name, reference.ctx_index
                    )
                };
                let raw = parent.resolve(reference).map_err(context)?;
                let borrowed = std::mem::ManuallyDrop::new(crate::mlx::Array::from_raw(raw));
                borrowed.retained().map_err(context)
            })?;
            let mut plan = self.state.template.plan.try_borrow_mut().map_err(|_| {
                "MLX region initializer binding reentered its template; serialize Compute calls"
                    .to_string()
            })?;
            for (name, array) in bindings {
                plan.cache.insert(name, array);
            }
            self.state.fixed_bound = true;
            if !self.schema.fixed_initializers.is_empty() {
                crate::trace::tracer().record_region_bindings(
                    partition,
                    id,
                    self.schema.fixed_initializers.len(),
                    self.schema.arguments.len(),
                );
            }
        }
        let mut input = VectorArray::new();
        self.schema.visit_arguments(|reference| {
            input.append(parent.resolve(reference)?);
            Ok::<_, MlxError>(())
        })?;
        // Initial regional capture is explicitly shape-keyed, not shapeless.
        // Key only shape+dtype, never contents/owner/expert identity. The native
        // closure only sees admitted signatures; old shapes remain reusable.
        let signature = (0..input.size())
            .map(|i| {
                let array = input.get(i);
                (array.dtype(), array.shape())
            })
            .collect();
        if !self.state.shapes.admit(signature) {
            crate::trace::tracer().record_region(
                partition,
                id,
                original.len(),
                "NA",
                Some("shape specialization limit"),
            );
            return Ok(false);
        }
        let (api, kctx, stream, resources) = parent.region_call_context();
        let template = Rc::clone(&self.state.template);
        if template.active.get().is_some() {
            return Err("MLX region apply reentered an active trace template; serialize this plan's Compute calls".into());
        }
        template.active.set(Some(Call {
            api,
            kctx,
            stream,
            resources,
        }));
        let live = ActiveCall(&template.active);
        *template.last_error.borrow_mut() = None;
        if self.state.closure.is_none() {
            let base = Closure::new_func_payload(trace, Rc::as_ptr(&template).cast_mut().cast());
            match Closure::compile(&base, false) {
                Ok(closure) => self.state.closure = Some(closure),
                Err(error) => {
                    self.state.disabled = Some(failure_reason(
                        "compilation",
                        error,
                        template.last_error.borrow_mut().take(),
                    ));
                    crate::trace::tracer().record_region(
                        partition,
                        id,
                        original.len(),
                        "NA",
                        self.state.disabled.as_deref(),
                    );
                    return Ok(false);
                }
            }
        }
        // No mutable template/Plan borrow crosses apply. The callback obtains
        // its own checked RefMut of the INDEPENDENT template only.
        let closure = self
            .state
            .closure
            .take()
            .ok_or("MLX region lost its compiled closure")?;
        let before = template.traces.get();
        let result = closure.apply(&input);
        self.state.closure = Some(closure);
        drop(live);
        let arrays = match result {
            Ok(arrays) => arrays,
            Err(error) => {
                self.state.disabled = Some(failure_reason(
                    "application",
                    error,
                    template.last_error.borrow_mut().take(),
                ));
                crate::trace::tracer().record_region(
                    partition,
                    id,
                    original.len(),
                    "NA",
                    self.state.disabled.as_deref(),
                );
                return Ok(false);
            }
        };
        // Internal workspace guards must never be silently treated as values.
        // Keep the old whole-compiled protocol intact; initially decline these
        // regions before publishing ANY result or evaluating it.
        if !self.state.accept_outputs(
            self.schema.outputs.len(),
            arrays.size(),
            template.guards.get(),
        )? {
            crate::trace::tracer().record_region(
                partition,
                id,
                original.len(),
                "NA",
                self.state.disabled.as_deref(),
            );
            return Ok(false);
        }
        let cache = if template.traces.get() == before {
            "HIT"
        } else if before == 0 {
            "MISS"
        } else {
            "RETRACE"
        };
        // Adopt owning handles before VectorArray teardown. Parent input_arena
        // remains live through its one final finish_boundary eval/copy.
        for (index, name) in self.schema.outputs.iter().enumerate() {
            let raw = parent.keep(arrays.get(index));
            parent.seed(name.clone(), raw);
        }
        crate::trace::tracer().record_region(partition, id, original.len(), cache, None);
        Ok(true)
    }
}

fn failure_reason(phase: &str, native: String, trace: Option<String>) -> String {
    match trace {
        Some(trace) => format!("MLX region {phase} failed: {native}; trace cause: {trace}"),
        None => format!("MLX region {phase} failed: {native}"),
    }
}

unsafe extern "C" fn trace(
    output: *mut mlxsys::mlx_vector_array,
    input: mlxsys::mlx_vector_array,
    payload: *mut c_void,
) -> std::os::raw::c_int {
    if output.is_null() || payload.is_null() {
        return 1;
    }
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| -> Result<VectorArray, MlxError> {
        // Rc owns this stable shared allocation until closure and apply end.
        // Interior mutation is checked; no &mut Template is ever manufactured.
        let template = unsafe { &*payload.cast::<Template>() };
        let call = template
            .active
            .get()
            .ok_or("MLX region trace has no live operation; apply synchronously within Compute")?;
        let resources = unsafe { call.resources.as_ref() }
            .ok_or("MLX region trace lost operation resources")?;
        let mut plan = template
            .plan
            .try_borrow_mut()
            .map_err(|_| "MLX region trace reentered its template Plan".to_string())?;
        template.traces.set(template.traces.get().saturating_add(1));
        resources.with_scope(crate::resources::Class::Session, || {
            let mut context =
                TranslationContext::new(&mut plan, call.api, call.kctx, call.stream, resources);
            context.set_shape_keyed_compile(true);
            context.set_general_trace();
            let input = std::mem::ManuallyDrop::new(VectorArray::from_raw(input));
            if input.size() != template.inputs.len() {
                return Err("MLX region trace argument count differs from its cold schema".into());
            }
            for (index, name) in template.inputs.iter().enumerate() {
                let raw = context.keep(input.get(index));
                context.seed(name.clone(), raw);
            }
            let arrays = context.run_array_trace(&template.outputs)?;
            template
                .guards
                .set(context.compiled_workspace_guard_count());
            Ok(arrays)
        })
    }));
    match result {
        Ok(Ok(arrays)) => {
            unsafe {
                *output = arrays.into_raw();
            }
            0
        }
        error => {
            let message = match error {
                Ok(Err(error)) => error,
                Err(panic) => format!("trace panicked: {}", crate::panic_payload_message(&panic)),
                Ok(Ok(_)) => unreachable!(),
            };
            // The callback is panic-fenced; error ownership is retained once
            // for the outer native failure, without parsing native text.
            let template = unsafe { &*payload.cast::<Template>() };
            if let Ok(mut error) = template.last_error.try_borrow_mut() {
                *error = Some(message);
            }
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::OutRef;
    use crate::registry::CompileShapeSafety;
    use std::collections::HashMap;

    fn input(name: &str, source: Src, index: usize) -> TensorRef {
        TensorRef {
            name: name.into(),
            source,
            ctx_index: index,
            constant: false,
            shape_const: false,
            init: None,
        }
    }
    fn node(op: &str, args: Vec<TensorRef>, outputs: &[(&str, bool)]) -> NodeDesc {
        let safety = if op == "Unique" {
            CompileShapeSafety::EagerOnly {
                reason: "data-dependent output shape",
            }
        } else {
            CompileShapeSafety::Shapeless
        };
        let mut node = NodeDesc::new(op.into(), String::new(), 18, safety);
        node.inputs = args;
        node.outputs = outputs
            .iter()
            .map(|(name, external)| OutRef {
                name: (*name).into(),
                external: *external,
                ctx_index: 0,
                otype: 1,
            })
            .collect();
        node
    }
    fn mixed() -> Vec<NodeDesc> {
        vec![
            node(
                "Unique",
                vec![input("X", Src::CtxInput, 0)],
                &[("U", false)],
            ),
            node(
                "MatMul",
                vec![
                    input("U", Src::Intermediate, 0),
                    input("W", Src::CtxInput, 1),
                ],
                &[("M", false)],
            ),
            node(
                "Relu",
                vec![input("M", Src::Intermediate, 0)],
                &[("R", false)],
            ),
            node(
                "Add",
                vec![
                    input("R", Src::Intermediate, 0),
                    input("U", Src::Intermediate, 0),
                ],
                &[("Y", true)],
            ),
        ]
    }

    #[test]
    fn regional_schema_retains_intermediate_weight_arguments_and_residual_liveouts() {
        let mut nodes = mixed();
        nodes.push(node(
            "Unique",
            vec![input("M", Src::Intermediate, 0)],
            &[("Z", true)],
        ));
        let schedule = Schedule::build(&nodes)
            .expect("pure mathematical suffix should form an internal region");
        assert_eq!(schedule.regions.len(), 1);
        let region = &schedule.regions[0];
        assert_eq!(region.schema.range, 1..4);
        assert_eq!(
            region
                .schema
                .arguments
                .iter()
                .map(|i| i.name.as_str())
                .collect::<Vec<_>>(),
            ["U", "W"]
        );
        assert_eq!(
            region.schema.outputs,
            ["M", "Y"],
            "retain the branch live-out but not dead internal R; U is a runtime residual input"
        );
        assert!(region.state.template.plan.borrow().cache.is_empty());
    }

    #[test]
    fn regional_liveness_keeps_a_direct_lexical_return_from_an_empty_branch() {
        let mut nodes = mixed();
        let mut branch = node(
            "If",
            vec![input("condition", Src::CtxInput, 2)],
            &[("Z", true)],
        );
        branch.subgraphs.push(crate::engine::SubgraphDesc {
            attr_name: "then_branch".into(),
            input_names: vec![],
            output_names: vec!["M".into()],
            nodes: vec![],
        });
        nodes.push(branch);
        let schedule = Schedule::build(&nodes).unwrap();
        assert_eq!(
            schedule.regions[0].schema.outputs,
            ["M", "Y"],
            "an implicit lexical return is a live use even when the branch has no nodes"
        );
    }

    #[test]
    fn regional_bindings_use_current_same_shape_x_weights_and_empty_arrays() {
        let schedule = Schedule::build(&mixed()).unwrap();
        let region = &schedule.regions[0];
        for (x, weight) in [
            (vec![1., 2.], vec![3., 4.]),
            (vec![5., 6.], vec![7., 8.]),
            (vec![], vec![9., 10.]),
        ] {
            let current = HashMap::from([("U", x.clone()), ("W", weight.clone())]);
            let mut arguments = Vec::new();
            region
                .schema
                .visit_arguments(|reference| {
                    arguments.push(current[reference.name.as_str()].clone());
                    Ok::<_, ()>(())
                })
                .unwrap();
            assert_eq!(
                arguments,
                [x, weight],
                "same-shape values never enter a persistent template key/cache"
            );
        }
        let plan = region.state.template.plan.borrow();
        assert!(
            plan.cache.is_empty()
                && plan.shared_initializers.is_empty()
                && plan.immutable_inputs.is_empty()
        );
        for reference in &plan.nodes[0].inputs {
            assert_eq!(reference.source, Src::Intermediate);
            assert!(!reference.constant && !reference.shape_const && reference.init.is_none());
        }
    }

    #[test]
    fn regional_runtime_context_without_initializer_metadata_remains_an_argument() {
        let nodes = mixed();
        // A runtime bank may have immutable bytes, but unlike a Graph
        // initializer its binding has not been certified constant by parsing.
        assert!(!nodes[1].inputs[1].constant);
        let schedule = Schedule::build(&nodes).unwrap();
        assert!(!schedule.regions[0].schema.arguments[1].constant);
        let template = schedule.regions[0].state.template.plan.borrow();
        let weight = &template.nodes[0].inputs[1];
        assert_eq!(weight.source, Src::Intermediate);
        assert!(!weight.constant && !weight.shape_const && weight.init.is_none());
    }

    fn fixed_metadata(reference: &mut TensorRef) {
        // Mirrors plan_builder's Graph-certified context initializer: a large
        // metadata-only binding retains no Compile-time borrowed payload.
        reference.constant = true;
        reference.init = Some(crate::engine::InitData {
            data: std::ptr::null(),
            shape: vec![4096, 4096],
            dtype: 1,
            count: 4096 * 4096,
            owned: None,
        });
    }

    #[test]
    fn regional_fixed_graph_initializer_is_constant_without_copying_large_payload() {
        let mut nodes = mixed();
        fixed_metadata(&mut nodes[1].inputs[1]);
        let schedule = Schedule::build(&nodes).unwrap();
        let region = &schedule.regions[0];
        assert_eq!(region.schema.arguments.len(), 1);
        assert_eq!(region.schema.arguments[0].name, "U");
        assert_eq!(region.schema.fixed_initializers.len(), 1);
        let template = region.state.template.plan.borrow();
        let weight = &template.nodes[0].inputs[1];
        assert_eq!(weight.source, Src::CtxInput);
        assert_eq!(weight.ctx_index, 1);
        assert!(weight.constant);
        let metadata = weight.init.as_ref().unwrap();
        assert!(metadata.data.is_null() && metadata.owned.is_none());
        assert!(template.cache.is_empty() && template.immutable_inputs.is_empty());
        assert!(
            !region.state.fixed_bound,
            "no source import occurs during planning"
        );
    }

    #[test]
    fn regional_overridable_or_runtime_bank_metadata_does_not_freeze_binding() {
        let mut nodes = mixed();
        fixed_metadata(&mut nodes[1].inputs[1]);
        // Metadata and an immutable source view are insufficient: only the
        // parser's constant-initializer certification makes the binding fixed.
        nodes[1].inputs[1].constant = false;
        let schedule = Schedule::build(&nodes).unwrap();
        let region = &schedule.regions[0];
        assert!(region.schema.fixed_initializers.is_empty());
        assert_eq!(region.schema.arguments.len(), 2);
        let template = region.state.template.plan.borrow();
        let weight = &template.nodes[0].inputs[1];
        assert_eq!(weight.source, Src::Intermediate);
        assert!(!weight.constant && weight.init.is_none());
        // The existing current-same-shape-X/W test exercises these arguments
        // with changed banks and upstream intermediate arrays on each visit.
    }

    #[test]
    fn regional_fixed_binding_retains_owners_and_retry_publishes_no_partial_state() {
        use std::sync::Arc;
        let mut nodes = mixed();
        fixed_metadata(&mut nodes[1].inputs[1]);
        let mut second = nodes[1].inputs[1].clone();
        second.name = "V".into();
        second.ctx_index = 2;
        nodes[3].inputs[1] = second;
        let schedule = Schedule::build(&nodes).unwrap();
        let region = &schedule.regions[0];
        let parent_owner = Arc::new(vec![7u8, 8, 9]);
        let weak = Arc::downgrade(&parent_owner);
        let failed: Result<Vec<_>, &str> = region.schema.retain_fixed(|reference| {
            if reference.ctx_index == 2 {
                Err("source retain refused")
            } else {
                Ok(Arc::clone(&parent_owner))
            }
        });
        assert_eq!(failed.unwrap_err(), "source retain refused");
        assert_eq!(Arc::strong_count(&parent_owner), 1);
        assert!(!region.state.fixed_bound);
        assert!(region.state.template.plan.borrow().cache.is_empty());
        let owners = region
            .schema
            .retain_fixed(|_| Ok::<_, &str>(Arc::clone(&parent_owner)))
            .unwrap();
        assert_eq!(
            owners
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            ["W", "V"]
        );
        assert!(
            owners
                .iter()
                .all(|(_, owner)| Arc::ptr_eq(owner, &parent_owner))
        );
        drop(parent_owner);
        assert_eq!(weak.upgrade().unwrap().as_slice(), [7, 8, 9]);
        drop(owners);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn regional_fixed_array_handle_keeps_managed_storage_after_parent_drop() {
        use std::sync::Arc;
        let mut nodes = mixed();
        fixed_metadata(&mut nodes[1].inputs[1]);
        let metadata = nodes[1].inputs[1].init.as_mut().unwrap();
        metadata.shape = vec![16];
        metadata.dtype = 2;
        metadata.count = 16;
        let schedule = Schedule::build(&nodes).unwrap();
        let schema = &schedule.regions[0].schema;
        let storage = Arc::new(crate::host_bytes::HostBytes::from(vec![11u8; 16]));
        let weak = Arc::downgrade(&storage);
        let parent_array = crate::mlx::Array::from_owned_data(
            Arc::clone(&storage),
            &[16],
            crate::engine::mlx_dtype_from_onnx(2), // UINT8, a host leaf; no GPU eval.
        );
        let retained = schema.retain_fixed(|_| parent_array.retained()).unwrap();
        drop(parent_array);
        drop(storage);
        assert!(
            weak.upgrade().is_some(),
            "retained native Data owns its managed payload"
        );
        assert_eq!(retained[0].1.shape(), [16]);
        assert_eq!(retained[0].1.size(), 16);
        drop(retained);
        assert!(
            weak.upgrade().is_none(),
            "last retained handle releases the payload"
        );
    }

    #[test]
    fn regional_tensor_attribute_is_an_eager_boundary_not_a_payload_copy() {
        let mut literal = node("Constant", vec![], &[("C", false)]);
        literal.tensors.insert(
            "value".into(),
            crate::engine::ConstTensor {
                data: vec![0u8; 4096],
                shape: vec![32, 32],
                dtype: 1,
                count: 1024,
            },
        );
        assert!(
            !structurally_eligible(&literal),
            "tensor payload is rejected before parameterized calls nodes.to_vec"
        );
        let matmul = node(
            "MatMul",
            vec![
                input("X", Src::CtxInput, 0),
                input("C", Src::Intermediate, 0),
            ],
            &[("Y", true)],
        );
        let nodes = vec![literal, matmul];
        let schedule = Schedule::build(&nodes).unwrap();
        let region = &schedule.regions[0];
        assert_eq!(region.schema.range, 1..2);
        assert_eq!(
            region
                .schema
                .arguments
                .iter()
                .map(|r| r.name.as_str())
                .collect::<Vec<_>>(),
            ["X", "C"]
        );
        assert!(
            region
                .state
                .template
                .plan
                .borrow()
                .nodes
                .iter()
                .all(|n| n.tensors.is_empty()),
            "current eager Constant result enters as an Array argument; the template never duplicates its payload"
        );
        assert_eq!(nodes[0].tensors["value"].data.len(), 4096);
    }

    #[test]
    fn regional_failure_reason_preserves_native_and_trace_diagnostics() {
        let message = failure_reason(
            "application",
            "mlx_closure_apply failed (37)".into(),
            Some("node Q input W shape [3,7] is invalid; bind [7,4]".into()),
        );
        assert!(
            message.contains("mlx_closure_apply failed (37)")
                && message.contains("node Q input W shape [3,7] is invalid; bind [7,4]")
        );
    }

    #[test]
    fn regional_guard_decline_is_permanent_and_precedes_output_publication() {
        let mut schedule = Schedule::build(&mixed()).unwrap();
        let state = &mut schedule.regions[0].state;
        assert!(
            state.accept_outputs(1, 3, 1).is_err(),
            "unexpected extra arrays are not ignored"
        );
        assert!(
            !state.accept_outputs(1, 2, 1).unwrap(),
            "a real workspace guard requires eager before any live-out is published"
        );
        assert_eq!(
            state.disabled.as_deref(),
            Some("workspace guards require eager execution")
        );
        assert!(
            !state.accept_outputs(1, 1, 0).unwrap(),
            "warm visits cannot clear a permanent guard decline or retrace repeatedly"
        );
        assert!(
            state.closure.is_none(),
            "host interface refusal does not need a compiled/GPU closure"
        );
    }

    #[test]
    fn regional_true_initializer_keeps_only_its_original_owned_payload() {
        let mut nodes = mixed();
        let storage = std::sync::Arc::new(crate::host_bytes::HostBytes::from(vec![0u8; 16]));
        let ptr = storage.as_ptr();
        nodes[1].inputs[1].source = Src::Initializer;
        nodes[1].inputs[1].constant = true;
        nodes[1].inputs[1].init = Some(crate::engine::InitData {
            data: ptr.cast(),
            shape: vec![2, 2],
            dtype: 1,
            count: 4,
            owned: Some(storage.clone()),
        });
        let schedule = Schedule::build(&nodes).unwrap();
        let region = &schedule.regions[0];
        assert_eq!(
            region.schema.arguments.len(),
            1,
            "genuine IR-owned initializer is not a runtime argument"
        );
        let template = region.state.template.plan.borrow();
        let weight = &template.nodes[0].inputs[1];
        assert_eq!(weight.source, Src::Initializer);
        assert!(std::sync::Arc::ptr_eq(
            weight.init.as_ref().unwrap().owned.as_ref().unwrap(),
            &storage
        ));
        assert!(
            template.cache.is_empty(),
            "sharing a payload owner is not cloning the parent's MLX array/cache"
        );
    }

    #[test]
    fn regional_shape_specializations_are_bounded_and_old_shapes_remain_usable() {
        let mut cache = ShapeCache::default();
        let key = |rows| {
            vec![
                (mlxsys::mlx_dtype__MLX_FLOAT32, vec![rows, 8]),
                (mlxsys::mlx_dtype__MLX_FLOAT32, vec![8, 8]),
            ]
        };
        // Zero extent is an ordinary shape, not an omitted/bogus argument.
        for rows in 0..crate::compiled::MAX_COMPILED_SPECIALIZATIONS {
            assert!(cache.admit(key(rows as i64)));
        }
        assert_eq!(cache.signatures.len(), 16);
        assert!(
            !cache.admit(key(16)),
            "17th shape declines before closure.apply"
        );
        assert!(
            cache.admit(key(0)) && cache.admit(key(7)),
            "existing shapes remain reusable after the cap"
        );
        assert_eq!(
            cache.signatures.len(),
            16,
            "same shape with new X/W contents has no new key component"
        );
        assert!(
            !cache.admit(vec![(mlxsys::mlx_dtype__MLX_FLOAT16, vec![0, 8])]),
            "dtype is a genuine specialization input"
        );
    }

    #[test]
    fn regional_planner_keeps_host_value_control_and_nested_bodies_eager() {
        let mut nodes = mixed();
        let reshape = node(
            "Reshape",
            vec![
                input("U", Src::Intermediate, 0),
                input("shape", Src::CtxInput, 2),
            ],
            &[("reshaped", true)],
        );
        nodes.push(reshape);
        let schedule = Schedule::build(&nodes).unwrap();
        assert!(schedule.regions.iter().all(|r| r.schema.range.end <= 4));
        assert!(Schedule::build(&[nodes[0].clone()]).is_none());
        assert!(
            Schedule::build(&nodes[1..4]).is_none(),
            "whole-safe graphs keep existing whole compilation"
        );
        let mut nested = nodes[1].clone();
        nested.subgraphs.push(crate::engine::SubgraphDesc {
            attr_name: "body".into(),
            input_names: vec![],
            output_names: vec![],
            nodes: vec![],
        });
        assert!(!eligible(&nested));
    }
}
