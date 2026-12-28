//! Internal, pure-array capture within ONE ordinary claim. Not an ORT boundary.
//!
//! Parent TranslationContext stays alive. Trace callbacks can touch only an
//! independently owned template, never the parent's Plan, cache or env.
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ops::Range;
use std::panic::AssertUnwindSafe;
use std::rc::Rc;

use crate::engine::{
    CaptureDeferral, MlxError, NodeDesc, Plan, Src, TensorRef, TranslationContext,
};
use crate::mlx::{Closure, VectorArray};
use crate::registry::SemanticState;
use crate::sys::{mlx as mlxsys, ort};

pub(crate) struct Schedule {
    regions: Vec<Region>,
}

/// Diagnostic structural cost gate, read once while constructing each schedule.
/// Counts ONNX nodes, including views/constants: this is an explicit A/B knob,
/// not an estimate of GPU work or a model-specific performance promise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RegionPolicy {
    minimum_nodes: usize,
}
impl Default for RegionPolicy {
    fn default() -> Self {
        Self { minimum_nodes: 1 }
    }
}
impl RegionPolicy {
    fn parse_minimum(value: &str) -> Result<Self, String> {
        let minimum_nodes = value.parse::<usize>().ok().filter(|n| (1..=4096).contains(n))
            .ok_or_else(|| "ONNXRUNTIME_EP_MLX_MIN_REGION_NODES must be an integer in 1..=4096; unset it to retain the default policy".to_string())?;
        Ok(Self { minimum_nodes })
    }
    fn from_environment() -> Result<Self, String> {
        match std::env::var("ONNXRUNTIME_EP_MLX_MIN_REGION_NODES") {
            Ok(value) => Self::parse_minimum(&value),
            Err(std::env::VarError::NotPresent) => Ok(Self::default()),
            Err(error) => Err(format!(
                "ONNXRUNTIME_EP_MLX_MIN_REGION_NODES is not valid UTF-8: {error}; unset it before constructing the plan"
            )),
        }
    }
}

struct Schema {
    range: Range<usize>,
    arguments: Vec<TensorRef>,
    fixed_initializers: Vec<TensorRef>,
    outputs: Vec<String>,
    /// Immutable count from the actual parameterized template, computed once.
    packed_nodes: usize,
    gpu_lazy: Option<crate::ops::packed::GpuLazyRegion>,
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
struct ShapeEntry {
    signature: ShapeSignature,
    traceable: bool,
}
#[derive(Default)]
struct ShapeCache {
    signatures: Vec<ShapeEntry>,
}
impl ShapeCache {
    fn admit(&mut self, key: &ShapeSignature) -> bool {
        if let Some(entry) = self.signatures.iter().find(|entry| &entry.signature == key) {
            return entry.traceable;
        }
        let entry = ShapeEntry {
            signature: key.clone(),
            traceable: true,
        };
        if self.signatures.len() < crate::compiled::MAX_COMPILED_SPECIALIZATIONS {
            self.signatures.push(entry);
            return true;
        }
        // Expected Host-data deferrals produced no executable. Reuse their
        // bounded slots before evicting or denying any usable specialization.
        if let Some(rejected) = self.signatures.iter_mut().find(|entry| !entry.traceable) {
            *rejected = entry;
            return true;
        }
        false
    }
    fn decline(&mut self, key: &ShapeSignature) {
        if let Some(entry) = self
            .signatures
            .iter_mut()
            .find(|entry| &entry.signature == key)
        {
            entry.traceable = false;
        }
    }
    fn retire_native_signatures(&mut self) {
        // Dropping this family's native closure invalidates every executable
        // key. Keep only bounded rejection facts, not fictitious native hits.
        self.signatures.retain(|entry| !entry.traceable);
    }
    fn is_declined(&self, key: &ShapeSignature) -> bool {
        self.signatures
            .iter()
            .any(|entry| &entry.signature == key && !entry.traceable)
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
    used_fast_topk: Cell<bool>,
    last_error: RefCell<Option<String>>,
    deferral: Cell<Option<CaptureDeferral>>,
}
#[derive(Clone, Copy)]
struct Call {
    api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    stream: mlxsys::mlx_stream,
    resources: *const crate::resources::OperationResources,
    shadow: Option<*const crate::shadow::ShadowPipeline>,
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
fn parameterized(
    nodes: &[NodeDesc],
    gpu_lazy: &[bool],
) -> (Vec<NodeDesc>, Vec<TensorRef>, Vec<TensorRef>) {
    let produced: HashSet<_> = nodes
        .iter()
        .flat_map(|n| n.outputs.iter().map(|o| o.name.as_str()))
        .collect();
    let mut seen = HashSet::new();
    let mut args = Vec::new();
    let mut fixed = Vec::new();
    let mut template = nodes.to_vec();
    for (index, node) in template.iter_mut().enumerate() {
        node.visit_runtime_dependencies_mut(&mut |input| {
            if input.source == Src::Absent
                || owned_initializer(input)
                || produced.contains(input.name.as_str())
            {
                return;
            }
            if fixed_context_initializer(input) {
                if seen.insert(input.name.clone()) {
                    fixed.push(input.clone());
                }
                return;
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
        });
        // Only the independent template gains this capability. The original
        // whole-plan descriptor remains EagerOnly and keeps its atomic proof.
        if gpu_lazy.get(index).copied().unwrap_or(false) {
            node.compile_shape_safety = crate::registry::CompileShapeSafety::ShapeKeyedOnly {
                reason: "exclusive GPU-lazy packed producer cannot escape this exact-shape template",
            };
        } else if packed_capture_candidate(node) {
            node.compile_shape_safety = crate::registry::CompileShapeSafety::ShapeKeyedOnly {
                reason: "packed Metal dispatch metadata is specialized to the full input shapes",
            };
        }
    }
    (template, args, fixed)
}

fn packed_capture_candidate(node: &NodeDesc) -> bool {
    node.qdq.is_none()
        && node.lut4.is_none()
        && node
            .packed_weight
            .as_ref()
            .is_some_and(|pattern| pattern.supports_regional_capture(node))
}

fn opaque_inputs(node: &NodeDesc) -> bool {
    node.qdq.is_some() || node.lut4.is_some() || node.packed_weight.is_some()
}
// Numeric list attributes own Vec payloads too. Bound their aggregate before
// any template clone; this is a cold major-copy guard, not runtime accounting.
// Larger literals retain their existing eager lowering.
const MAX_CAPTURE_NUMERIC_ATTRIBUTE_ELEMENTS: usize = 4096;
fn numeric_attribute_admission(node: &NodeDesc) -> Result<(), &'static str> {
    let elements = node
        .int_arrays
        .values()
        .map(Vec::len)
        .chain(node.float_arrays.values().map(Vec::len))
        .try_fold(0usize, |total, len| total.checked_add(len))
        .ok_or("numeric attribute element count overflows; keep this node eager")?;
    if elements > MAX_CAPTURE_NUMERIC_ATTRIBUTE_ELEMENTS {
        return Err(
            "numeric attributes exceed the 4096-element template-copy limit; keep this node eager",
        );
    }
    Ok(())
}

// Inspect borrowed structure BEFORE cloning. Constant tensor attributes own
// Vec payloads, and nested bodies can contain arbitrarily large literals.
// They remain eager boundaries; genuine InitData owners use Arc instead.
fn structurally_eligible(node: &NodeDesc, gpu_lazy: bool) -> bool {
    node.subgraphs.is_empty()
        && node.tensors.is_empty()
        && (!opaque_inputs(node) || packed_capture_candidate(node))
        && crate::registry::semantic_state(node) == SemanticState::Stateless
        && numeric_attribute_admission(node)
            .map_err(|reason| {
                log::debug!(
                    "regional capture boundary #{} {}: {reason}",
                    node.node_id,
                    node.op_type
                );
            })
            .is_ok()
        && (node.compile_shape_safety.allows_shape_keyed()
            || packed_capture_candidate(node)
            || gpu_lazy)
}
fn eligible(node: &NodeDesc) -> bool {
    structurally_eligible(node, false)
        && crate::compiled::general_enabled(false, std::slice::from_ref(node))
}
fn uses(nodes: &[NodeDesc], names: &mut HashSet<String>) {
    for node in nodes {
        node.visit_runtime_dependencies(&mut |input| {
            names.insert(input.name.clone());
        });
        for body in &node.subgraphs {
            // Only lexical captures escape a body scope. Local formals,
            // produced values and initializers can shadow outer names, even
            // inside private descriptors or a deeper nested body.
            let mut captures: HashSet<_> = body.output_names.iter().cloned().collect();
            uses(&body.nodes, &mut captures);
            for name in body.input_names.iter().chain(&body.local_initializer_names) {
                captures.remove(name);
            }
            for inner in &body.nodes {
                for output in &inner.outputs {
                    captures.remove(&output.name);
                }
                inner.visit_runtime_dependencies(&mut |input| {
                    if input.source == Src::Initializer {
                        captures.remove(&input.name);
                    }
                });
            }
            names.extend(captures);
        }
    }
}

impl Schedule {
    #[cfg(test)]
    pub(crate) fn captured_outputs(&self) -> Vec<&str> {
        self.regions
            .iter()
            .flat_map(|region| region.schema.outputs.iter().map(String::as_str))
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn captured_packed_nodes(&self) -> usize {
        self.regions
            .iter()
            .map(|region| region.schema.packed_nodes)
            .sum()
    }

    #[cfg(test)]
    pub(crate) fn captured_gpu_lazy_decodes(&self) -> usize {
        self.regions
            .iter()
            .filter(|region| region.schema.gpu_lazy.is_some())
            .map(|region| {
                region
                    .state
                    .template
                    .plan
                    .borrow()
                    .nodes
                    .iter()
                    .filter(|node| node.op_type == "DequantizePacked")
                    .count()
            })
            .sum()
    }

    #[cfg(test)]
    pub(crate) fn packed_native_families(&self) -> usize {
        self.regions
            .iter()
            .filter(|region| {
                region.state.closure.is_some()
                    && region
                        .state
                        .template
                        .plan
                        .borrow()
                        .nodes
                        .iter()
                        .any(|node| node.packed_weight.is_some())
            })
            .count()
    }

    #[cfg(test)]
    pub(crate) fn trace_counts(&self) -> Vec<u64> {
        self.regions
            .iter()
            .map(|region| region.state.template.traces.get())
            .collect()
    }

    pub(crate) fn build(nodes: &[NodeDesc]) -> Option<Self> {
        let policy = match RegionPolicy::from_environment() {
            Ok(policy) => policy,
            Err(error) => {
                log::warn!("MLX regional capture disabled: {error}");
                return None;
            }
        };
        Self::build_with_policy(nodes, policy)
    }

    #[cfg(test)]
    pub(crate) fn build_for_test(nodes: &[NodeDesc]) -> Option<Self> {
        Self::build_with_policy(nodes, RegionPolicy::default())
    }

    fn build_with_policy(nodes: &[NodeDesc], policy: RegionPolicy) -> Option<Self> {
        // Leave recognized decoded roots and their views lazy in the parent.
        // A compiled region output would evaluate a complete decoded bank even
        // though the strict grouped consumer only needs its encoded source.
        let producers: HashMap<_, _> = nodes
            .iter()
            .enumerate()
            .flat_map(|(index, node)| {
                node.outputs
                    .iter()
                    .map(move |out| (out.name.as_str(), index))
            })
            .collect();
        let mut deferred = HashSet::new();
        for node in nodes {
            if let Some(pattern) = &node.packed_weight {
                let (root, mut value) = pattern.deferred_weight(node);
                let mut remaining = nodes.len() + 1;
                loop {
                    if remaining == 0 {
                        return None;
                    }
                    remaining -= 1;
                    let &index = producers.get(value)?;
                    deferred.insert(index);
                    if value == root {
                        break;
                    }
                    // Recognition certifies a data-view chain: the first input
                    // carries the weight; shape/axes operands remain normal refs.
                    value = &nodes[index].inputs.first()?.name;
                }
            }
        }
        let mut producer_of: HashMap<&str, usize> = HashMap::new();
        for (index, node) in nodes.iter().enumerate() {
            for output in &node.outputs {
                if !output.name.is_empty() {
                    producer_of.insert(output.name.as_str(), index);
                }
            }
        }
        let is_host_shape_producer = |node: &NodeDesc| {
            node.subgraphs.is_empty()
                && (matches!(node.op_type.as_str(), "Shape" | "Size")
                    || node.inputs.iter().all(|input| {
                        input.shape_const
                            || input.constant
                            || matches!(input.source, Src::Absent | Src::Initializer)
                    }))
        };
        let mut lazy = crate::ops::packed::LazyPackedProducers::certify(nodes);
        let (safe, gpu_lazy) = loop {
            let gpu_lazy = lazy.mask(nodes.len());
            let mut safe: Vec<_> = nodes
                .iter()
                .enumerate()
                .map(|(index, node)| {
                    if (deferred.contains(&index) && !gpu_lazy[index])
                        || !structurally_eligible(node, gpu_lazy[index])
                    {
                        return false;
                    }
                    let (template, _, _) =
                        parameterized(std::slice::from_ref(node), &gpu_lazy[index..=index]);
                    eligible(&template[0])
                })
                .collect();
            // Keep host-shape arithmetic chains (e.g. Shape -> Gather -> eager Range) off GPU
            // regions so an eager host-parameter consumer reads them on the CPU shape stream
            // instead of forcing a mid-translation GPU eval of the preceding compiled region.
            let mut shape_worklist = Vec::new();
            for (index, node) in nodes.iter().enumerate() {
                if safe[index] {
                    continue;
                }
                for &slot in crate::compiled::host_parameter_indices(node) {
                    if let Some(input) = node.inputs.get(slot)
                        && input.shape_const
                        && let Some(&producer) = producer_of.get(input.name.as_str())
                        && safe[producer]
                        && is_host_shape_producer(&nodes[producer])
                    {
                        safe[producer] = false;
                        shape_worklist.push(producer);
                    }
                }
            }
            while let Some(index) = shape_worklist.pop() {
                for input in &nodes[index].inputs {
                    if input.shape_const
                        && let Some(&producer) = producer_of.get(input.name.as_str())
                        && safe[producer]
                        && is_host_shape_producer(&nodes[producer])
                    {
                        safe[producer] = false;
                        shape_worklist.push(producer);
                    }
                }
            }
            let mut span = 0;
            let mut previous = false;
            let spans: Vec<_> = safe
                .iter()
                .map(|&eligible| {
                    if eligible && !previous {
                        span += 1;
                    }
                    previous = eligible;
                    eligible.then_some(span)
                })
                .collect();
            // Revoking one chain can split another chain's span, so repeat
            // monotonically until every authorized producer shares its consumer.
            if !lazy.retain_same_span(&spans) {
                break (safe, gpu_lazy);
            }
        };
        // Keep ordinary whole-compiled graphs unchanged. A certified all-safe
        // packed graph still needs this internal route: whole-General stays off.
        if safe.iter().all(|v| !*v) || (safe.iter().all(|v| *v) && !gpu_lazy.iter().any(|v| *v)) {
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
            if end - start < policy.minimum_nodes {
                start = end;
                continue;
            }
            let (template, arguments, fixed_initializers) =
                parameterized(&nodes[start..end], &gpu_lazy[start..end]);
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
            if !lazy.allows_outputs(start..end, &outputs) {
                // A proof/liveness disagreement must never export a decoded bank.
                return None;
            }
            if !outputs.is_empty() {
                let gpu_lazy = lazy.requirement(start..end);
                let packed_nodes = template
                    .iter()
                    .filter(|node| node.packed_weight.is_some())
                    .count();
                let input_names = arguments.iter().map(|i| i.name.clone()).collect();
                let owner = Rc::new(Template {
                    plan: RefCell::new(Plan::new(template)),
                    inputs: input_names,
                    outputs: outputs.clone(),
                    active: Cell::new(None),
                    traces: Cell::new(0),
                    guards: Cell::new(0),
                    used_fast_topk: Cell::new(false),
                    last_error: RefCell::new(None),
                    deferral: Cell::new(None),
                });
                regions.push(Region {
                    schema: Schema {
                        range: start..end,
                        arguments,
                        fixed_initializers,
                        outputs,
                        packed_nodes,
                        gpu_lazy,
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
            if !region.apply(parent, original, nodes, id, nodes.as_ptr() as usize)? {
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
        plan_nodes: &[NodeDesc],
        id: usize,
        partition: usize,
    ) -> Result<bool, MlxError> {
        if let Some(reason) = self.state.disabled.as_deref() {
            crate::trace::tracer().record_region(partition, id, original.len(), "NA", Some(reason));
            return Ok(false);
        }
        if self.schema.gpu_lazy.is_some() && !crate::mlx::metal::is_gpu(parent)? {
            crate::trace::tracer().record_region(
                partition,
                id,
                original.len(),
                "NA",
                Some("GPU-lazy packed producers require the actual GPU execution stream"),
            );
            return Ok(false);
        }
        if self.needs_preflight
            && !crate::compiled::validate_preflight(parent, original, plan_nodes)?
        {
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
            plan.int8_nax_fast_override = parent.int8_nax_fast_override();
            plan.nax_prescale_override = parent.nax_prescale_override();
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
        let signature: ShapeSignature = (0..input.size())
            .map(|i| {
                let array = input.get(i);
                (array.dtype(), array.shape())
            })
            .collect();
        if !self.state.shapes.admit(&signature) {
            crate::trace::tracer().record_region(
                partition,
                id,
                original.len(),
                "NA",
                Some(if self.state.shapes.is_declined(&signature) {
                    "this shape requires eager Host data"
                } else {
                    "shape specialization limit"
                }),
            );
            return Ok(false);
        }
        let (api, kctx, stream, resources, shadow) = parent.region_call_context();
        let template = Rc::clone(&self.state.template);
        if template.active.get().is_some() {
            return Err("MLX region apply reentered an active trace template; serialize this plan's Compute calls".into());
        }
        template.active.set(Some(Call {
            api,
            kctx,
            stream,
            resources,
            shadow: shadow.map(std::ptr::from_ref),
        }));
        let live = ActiveCall(&template.active);
        *template.last_error.borrow_mut() = None;
        template.deferral.set(None);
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
                let reason = failure_reason(
                    "application",
                    error,
                    template.last_error.borrow_mut().take(),
                );
                if template.deferral.take() == Some(CaptureDeferral::HostData)
                    && template.guards.get() == 0
                {
                    self.state.shapes.decline(&signature);
                    // apply() and its synchronous trace have ended, and the
                    // ActiveCall was cleared above. Public MLX Closure teardown
                    // erases this family's fun_id, including its empty failed
                    // cache entry; never clear another region's native cache.
                    drop(self.state.closure.take());
                    self.state.shapes.retire_native_signatures();
                    crate::trace::tracer().record_region(
                        partition,
                        id,
                        original.len(),
                        "NA",
                        Some(&reason),
                    );
                } else {
                    self.state.disabled = Some(reason);
                    crate::trace::tracer().record_region(
                        partition,
                        id,
                        original.len(),
                        "NA",
                        self.state.disabled.as_deref(),
                    );
                }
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
        if template.used_fast_topk.get() {
            parent.mark_used_fast_topk();
        }
        crate::trace::tracer().record_region_success(partition, id, original.len(), cache, || {
            self.schema.packed_nodes
        });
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
                TranslationContext::new(&mut plan, call.api, call.kctx, call.stream, resources)
                    .with_shadow_opt(call.shadow.map(|p| unsafe { &*p }));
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
            let arrays = context.run_array_trace(&template.outputs);
            template.deferral.set(context.capture_deferral());
            template
                .guards
                .set(context.compiled_workspace_guard_count());
            if context.used_fast_topk() {
                template.used_fast_topk.set(true);
            }
            arrays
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
    fn session_compile_policy_disables_all_capture_without_changing_other_plans() {
        let planned = || {
            let mut plan = crate::engine::Plan::new(mixed());
            plan.regional = Schedule::build_for_test(&plan.nodes);
            assert!(
                plan.regional.is_some(),
                "the regression must start with a real captured region"
            );
            plan.compiled.enabled = true;
            plan.prefill.enabled = true;
            plan.general.enabled = true;
            plan
        };
        let mut disabled = planned();
        let mut independent = planned();
        crate::runtime::CompileOptions {
            enable_compile: false,
            int8_nax_fast: None,
            nax_prescale: None,
            shadow: std::sync::Arc::new(crate::shadow::ShadowPipeline::new()),
            quarantine: std::sync::Arc::new(crate::runtime::SessionQuarantine::new()),
            parallel_worker: None,
        }
        .apply(&mut disabled);
        assert!(
            !disabled.compiled.enabled && !disabled.prefill.enabled && !disabled.general.enabled
        );
        assert!(disabled.regional.is_none());
        assert!(independent.regional.is_some());
        // Enabling compilation must not promote a family rejected by its own guard.
        independent.compiled.enabled = false;
        crate::runtime::CompileOptions {
            enable_compile: true,
            int8_nax_fast: None,
            nax_prescale: None,
            shadow: std::sync::Arc::new(crate::shadow::ShadowPipeline::new()),
            quarantine: std::sync::Arc::new(crate::runtime::SessionQuarantine::new()),
            parallel_worker: None,
        }
        .apply(&mut independent);
        assert!(!independent.compiled.enabled);
        assert!(
            independent.prefill.enabled
                && independent.general.enabled
                && independent.regional.is_some()
        );
    }

    fn numeric_constant(elements: Option<usize>) -> NodeDesc {
        let mut constant = node("Constant", vec![], &[("C", false)]);
        if let Some(elements) = elements {
            constant
                .float_arrays
                .insert("value_floats".into(), vec![1.; elements]);
        } else {
            constant.floats.insert("value_float".into(), 1.);
        }
        constant
    }

    #[test]
    fn regional_numeric_constants_join_their_consumers() {
        for elements in [None, Some(0), Some(MAX_CAPTURE_NUMERIC_ATTRIBUTE_ELEMENTS)] {
            let constant = numeric_constant(elements);
            assert_eq!(
                crate::registry::semantic_state(&constant),
                SemanticState::Stateless
            );
            let mut nodes = mixed();
            nodes.insert(2, constant);
            nodes[4].inputs[1] = input("C", Src::Intermediate, 0);
            let schedule = Schedule::build_for_test(&nodes).unwrap();
            assert_eq!(schedule.regions.len(), 1);
            assert_eq!(schedule.regions[0].schema.range, 1..5);
            assert_eq!(schedule.captured_outputs(), ["Y"]);
            assert!(
                schedule.regions[0]
                    .state
                    .template
                    .plan
                    .borrow()
                    .nodes
                    .iter()
                    .any(|node| node.op_type == "Constant")
            );
        }
    }

    #[test]
    fn regional_large_numeric_literals_keep_only_the_literal_eager() {
        let mut nodes = mixed();
        nodes.insert(
            2,
            numeric_constant(Some(MAX_CAPTURE_NUMERIC_ATTRIBUTE_ELEMENTS + 1)),
        );
        nodes[4].inputs[1] = input("C", Src::Intermediate, 0);
        let schedule = Schedule::build_for_test(&nodes).unwrap();
        assert_eq!(
            schedule
                .regions
                .iter()
                .map(|region| region.schema.range.clone())
                .collect::<Vec<_>>(),
            [1..2, 3..5]
        );
        assert!(schedule.regions.iter().all(|region| {
            region
                .state
                .template
                .plan
                .borrow()
                .nodes
                .iter()
                .all(|node| node.op_type != "Constant")
        }));
        assert!(
            schedule.regions[1]
                .schema
                .arguments
                .iter()
                .any(|input| input.name == "C")
        );
        // Bound the aggregate, rather than independently admitting every list.
        let mut combined = numeric_constant(Some(MAX_CAPTURE_NUMERIC_ATTRIBUTE_ELEMENTS));
        combined.int_arrays.insert("extra".into(), vec![0]);
        assert!(numeric_attribute_admission(&combined).is_err());
        assert_eq!(
            Schedule::build_for_test(&mixed()).unwrap().regions[0]
                .schema
                .range,
            1..4,
            "large-literal rejection must not poison subsequent healthy schedules"
        );
    }

    #[test]
    fn regional_cost_policy_is_bounded_and_keeps_unsupported_work_eager() {
        for invalid in [
            "",
            "0",
            "-1",
            "4097",
            "999999999999999999999999999999",
            "16.0",
            " 16",
        ] {
            assert!(RegionPolicy::parse_minimum(invalid).is_err(), "{invalid:?}");
        }
        for count in [1, 8, 16, 32, 4096] {
            assert_eq!(
                RegionPolicy::parse_minimum(&count.to_string())
                    .unwrap()
                    .minimum_nodes,
                count
            );
        }
        assert_eq!(RegionPolicy::default().minimum_nodes, 1);
        let nodes = mixed();
        let keep = Schedule::build_with_policy(&nodes, RegionPolicy { minimum_nodes: 3 }).unwrap();
        assert_eq!(keep.regions[0].schema.range, 1..4);
        assert!(Schedule::build_with_policy(&nodes, RegionPolicy { minimum_nodes: 4 }).is_none());
    }

    #[test]
    fn regional_schema_retains_intermediate_weight_arguments_and_residual_liveouts() {
        let mut nodes = mixed();
        nodes.push(node(
            "Unique",
            vec![input("M", Src::Intermediate, 0)],
            &[("Z", true)],
        ));
        let schedule = Schedule::build_for_test(&nodes)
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
            local_initializer_names: Vec::new(),
            attr_name: "then_branch".into(),
            input_names: vec![],
            output_names: vec!["M".into()],
            nodes: vec![],
        });
        nodes.push(branch);
        let schedule = Schedule::build_for_test(&nodes).unwrap();
        assert_eq!(
            schedule.regions[0].schema.outputs,
            ["M", "Y"],
            "an implicit lexical return is a live use even when the branch has no nodes"
        );
    }

    #[test]
    fn regional_nested_lexical_captures_respect_each_scope_shadowing() {
        let mut nodes = mixed();
        let mut outer = node("If", vec![], &[("Z", true)]);
        let mut inner = node("If", vec![], &[("local_return", false)]);
        inner.subgraphs.push(crate::engine::SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "then_branch".into(),
            input_names: vec![],
            output_names: vec!["M".into()],
            nodes: vec![],
        });
        outer.subgraphs.push(crate::engine::SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "then_branch".into(),
            input_names: vec![],
            output_names: vec!["local_return".into()],
            nodes: vec![inner],
        });
        nodes.push(outer);
        assert!(
            Schedule::build_for_test(&nodes)
                .unwrap()
                .captured_outputs()
                .contains(&"M")
        );
        nodes.last_mut().unwrap().subgraphs[0]
            .input_names
            .push("M".into());
        assert!(
            !Schedule::build_for_test(&nodes)
                .unwrap()
                .captured_outputs()
                .contains(&"M")
        );
        let body = &mut nodes.last_mut().unwrap().subgraphs[0];
        body.input_names.clear();
        body.nodes.insert(
            0,
            node(
                "Identity",
                vec![input("local_input", Src::CtxInput, 0)],
                &[("M", false)],
            ),
        );
        assert!(
            !Schedule::build_for_test(&nodes)
                .unwrap()
                .captured_outputs()
                .contains(&"M")
        );
        let body = &mut nodes.last_mut().unwrap().subgraphs[0];
        body.nodes.remove(0);
        body.local_initializer_names.push("M".into());
        assert!(
            !Schedule::build_for_test(&nodes)
                .unwrap()
                .captured_outputs()
                .contains(&"M")
        );
    }

    #[test]
    fn regional_direct_initializer_return_does_not_capture_same_named_outer_value() {
        let mut nodes = mixed();
        let mut branch = node("If", vec![], &[("Z", true)]);
        branch.subgraphs.push(crate::engine::SubgraphDesc {
            attr_name: "then_branch".into(),
            input_names: vec![],
            local_initializer_names: vec!["M".into()],
            output_names: vec!["M".into()],
            nodes: vec![],
        });
        nodes.push(branch);
        assert!(
            !Schedule::build_for_test(&nodes)
                .unwrap()
                .captured_outputs()
                .contains(&"M")
        );
        nodes.last_mut().unwrap().subgraphs[0]
            .local_initializer_names
            .clear();
        assert!(
            Schedule::build_for_test(&nodes)
                .unwrap()
                .captured_outputs()
                .contains(&"M")
        );
    }

    #[test]
    fn regional_bindings_use_current_same_shape_x_weights_and_empty_arrays() {
        let schedule = Schedule::build_for_test(&mixed()).unwrap();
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
        let schedule = Schedule::build_for_test(&nodes).unwrap();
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
        let schedule = Schedule::build_for_test(&nodes).unwrap();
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
        let schedule = Schedule::build_for_test(&nodes).unwrap();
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
        let schedule = Schedule::build_for_test(&nodes).unwrap();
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
        let schedule = Schedule::build_for_test(&nodes).unwrap();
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
            !structurally_eligible(&literal, false),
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
        let schedule = Schedule::build_for_test(&nodes).unwrap();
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
        let mut schedule = Schedule::build_for_test(&mixed()).unwrap();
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
        let schedule = Schedule::build_for_test(&nodes).unwrap();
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
    fn regional_host_data_deferrals_retire_native_signatures_and_leave_decode_eligible() {
        let key = |rows| vec![(mlxsys::mlx_dtype__MLX_FLOAT32, vec![rows, 8])];
        let mut cache = ShapeCache::default();
        for rows in 5..100 {
            assert!(cache.admit(&key(1)));
            assert!(cache.admit(&key(rows)));
            cache.decline(&key(rows));
            cache.retire_native_signatures();
            assert!(
                !cache.admit(&key(rows)),
                "known rejection stays eager without another native attempt"
            );
            assert!(
                !cache
                    .signatures
                    .iter()
                    .any(|entry| entry.signature == key(1)),
                "a dropped native family cannot retain a fictitious executable key"
            );
        }
        assert!(
            cache.admit(&key(1)),
            "rejected prefill signatures cannot exhaust decode capture eligibility"
        );
        assert_eq!(
            cache.signatures.len(),
            crate::compiled::MAX_COMPILED_SPECIALIZATIONS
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
            assert!(cache.admit(&key(rows as i64)));
        }
        assert_eq!(cache.signatures.len(), 16);
        assert!(
            !cache.admit(&key(16)),
            "17th shape declines before closure.apply"
        );
        assert!(
            cache.admit(&key(0)) && cache.admit(&key(7)),
            "existing shapes remain reusable after the cap"
        );
        assert_eq!(
            cache.signatures.len(),
            16,
            "same shape with new X/W contents has no new key component"
        );
        assert!(
            !cache.admit(&vec![(mlxsys::mlx_dtype__MLX_FLOAT16, vec![0, 8])]),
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
        let schedule = Schedule::build_for_test(&nodes).unwrap();
        assert!(schedule.regions.iter().all(|r| r.schema.range.end <= 4));
        assert!(Schedule::build_for_test(&[nodes[0].clone()]).is_none());
        assert!(
            Schedule::build_for_test(&nodes[1..4]).is_none(),
            "whole-safe graphs keep existing whole compilation"
        );
        let mut nested = nodes[1].clone();
        nested.subgraphs.push(crate::engine::SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "body".into(),
            input_names: vec![],
            output_names: vec![],
            nodes: vec![],
        });
        assert!(!eligible(&nested));
    }

    #[test]
    fn regional_trace_with_shadow_retains_owned_initializer_across_plan_teardown() {
        use crate::mlx::{Array, Stream, VectorArray};
        use crate::shadow::{CompiledClusterBoundary, RootGraphProposal, ShadowPipeline};
        use std::collections::HashMap;
        use std::sync::Arc;

        // Build an owned initializer [10.0, 20.0, 30.0, 40.0] that lives on the template Plan.
        let init_vals = [10.0f32, 20.0, 30.0, 40.0];
        let mut init_bytes = Vec::with_capacity(16);
        for v in init_vals {
            init_bytes.extend_from_slice(&v.to_ne_bytes());
        }
        let storage = Arc::new(crate::host_bytes::HostBytes::from(init_bytes));
        let weak = Arc::downgrade(&storage);
        let init_ptr = storage.as_ptr();

        // Mixed graph: eager boundary NonZero -> regional Add(x, owned_init) -> Relu.
        let add = node(
            "Add",
            vec![
                input("A", Src::Intermediate, 0),
                TensorRef {
                    name: "B".into(),
                    source: Src::Initializer,
                    ctx_index: 0,
                    constant: true,
                    shape_const: false,
                    init: Some(crate::engine::InitData {
                        data: init_ptr.cast(),
                        shape: vec![4],
                        dtype: 1,
                        count: 4,
                        owned: Some(Arc::clone(&storage)),
                    }),
                },
            ],
            &[("C", false)],
        );
        let relu = node(
            "Relu",
            vec![input("C", Src::Intermediate, 0)],
            &[("Y", true)],
        );
        let boundary = node(
            "NonZero",
            vec![input("X", Src::CtxInput, 0)],
            &[("A", false)],
        );
        let nodes = vec![boundary, add, relu];
        let mut schedule = Schedule::build_for_test(&nodes).expect("regional schedule");
        assert_eq!(schedule.regions.len(), 1);
        assert_eq!(schedule.regions[0].schema.range, 1..3);

        // Confirm an eligible ShadowPipeline so `may_shadow()` is true.
        let shadow = ShadowPipeline::new();
        let mut consumers = HashMap::new();
        consumers.insert("h".to_string(), 1);
        shadow.record_root_graph(RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 2,
            has_subgraphs: false,
            root_outputs: ["y".to_string()].into_iter().collect(),
            consumer_cluster_counts: consumers,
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
        assert!(shadow.may_shadow());
        shadow.start_shadow_run_for_test().unwrap();

        // Execute the region under a parent TranslationContext attached to `shadow`.
        let stream = Stream::new_default_gpu();
        let mut parent_plan = Plan::new(vec![]);
        let retained_output = {
            let mut ctx = TranslationContext::new(
                &mut parent_plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            )
            .with_shadow(&shadow);
            let x_vals = [1.0f32, 2.0, 3.0, 4.0];
            let x_arr =
                Array::from_data(x_vals.as_ptr().cast(), &[4], mlxsys::mlx_dtype__MLX_FLOAT32);
            let x_raw = ctx.keep(x_arr);
            ctx.seed("A".into(), x_raw);
            let ran = schedule.regions[0]
                .apply(&mut ctx, &nodes[1..3], &nodes, 0, 0)
                .expect("regional shadow execute");
            assert!(ran, "region must execute through compiled closure");
            let y_raw = ctx.env_get("Y").expect("regional output Y");
            let y_borrow = std::mem::ManuallyDrop::new(Array::from_raw(y_raw));
            y_borrow.retained().expect("retain regional output")
        };

        // Simulate session teardown while a quarantined GPU batch still holds `retained_output`.
        drop(nodes);
        drop(schedule);
        drop(parent_plan);
        drop(storage);
        assert!(
            weak.upgrade().is_some(),
            "regional compiled closure must retain owned initializer backing after plan teardown"
        );

        let mut eval_v = VectorArray::new();
        eval_v.append(retained_output.as_raw());
        crate::mlx::eval(&eval_v).expect("eval retained regional output after teardown");
        let got =
            unsafe { std::slice::from_raw_parts(retained_output.data_bytes().cast::<f32>(), 4) };
        assert_eq!(got, &[11.0, 22.0, 33.0, 44.0]);

        drop(eval_v);
        drop(retained_output);
        shadow.on_run_end().unwrap();
    }

    #[test]
    fn regional_apply_propagates_nax_prescale_override_both_directions() {
        use crate::mlx::{Array, Stream, VectorArray};
        use std::collections::HashMap;
        use std::sync::Arc;

        const FLOAT16: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        const UINT8: ort::ONNXTensorElementDataType =
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;

        let stream = Stream::new_default_gpu();
        {
            let mut probe_plan = Plan::new(vec![]);
            let probe_ctx = TranslationContext::new(
                &mut probe_plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            if !crate::ops::packed_matmul::supports_nax_matmul(&probe_ctx) {
                return;
            }
        }

        // Cancellation witness at s = 1365/2048 (0x3955 <= 1.0), w = [3, -1], x = [1, 3]:
        //   - Exact FP32 post-scale (PRESCALE=false): 0.0
        //   - Prescaled NAX (PRESCALE=true):          +1/2048
        let (m, k, n_dim, block) = (8i32, 1024i32, 64i32, 32i32);
        let n_blocks = (k / block) as usize;
        let bytes_per_block = (block / 2) as usize;
        let scale_bits = half::f16::from_f32(1365.0 / 2048.0).to_bits();

        let mut w_bytes = vec![0x88u8; n_dim as usize * n_blocks * bytes_per_block];
        for row in 0..n_dim as usize {
            w_bytes[row * n_blocks * bytes_per_block] = 0x7B; // lane 0 = +3, lane 1 = -1
        }
        let w_owned = Arc::new(crate::host_bytes::HostBytes::from(w_bytes));

        let s_count = n_dim as usize * n_blocks;
        let mut s_raw = Vec::with_capacity(s_count * 2);
        for _ in 0..s_count {
            s_raw.extend_from_slice(&scale_bits.to_ne_bytes());
        }
        let s_owned = Arc::new(crate::host_bytes::HostBytes::from(s_raw));

        let mut x_bits = vec![0u16; (m * k) as usize];
        let x0_h = half::f16::from_f32(1.0).to_bits();
        let x1_h = half::f16::from_f32(3.0).to_bits();
        for row in 0..m as usize {
            x_bits[row * k as usize] = x0_h;
            x_bits[row * k as usize + 1] = x1_h;
        }

        let build_nodes = || {
            let boundary = node(
                "NonZero",
                vec![input("X_in", Src::CtxInput, 0)],
                &[("A", false)],
            );
            let mut ints = HashMap::new();
            ints.insert("K".to_string(), i64::from(k));
            ints.insert("N".to_string(), i64::from(n_dim));
            ints.insert("bits".to_string(), 4);
            ints.insert("block_size".to_string(), i64::from(block));
            let mmnb = NodeDesc {
                node_id: 1,
                name: "mmnb".to_string(),
                op_type: "MatMulNBits".to_string(),
                domain: "com.microsoft".to_string(),
                since_version: 1,
                compile_shape_safety: crate::registry::CompileShapeSafety::Shapeless,
                ints,
                floats: HashMap::new(),
                int_arrays: HashMap::new(),
                float_arrays: HashMap::new(),
                strings: HashMap::new(),
                string_arrays: HashMap::new(),
                tensors: HashMap::new(),
                inputs: vec![
                    input("A", Src::Intermediate, 0),
                    TensorRef {
                        name: "B".into(),
                        source: Src::Initializer,
                        ctx_index: 0,
                        constant: true,
                        shape_const: false,
                        init: Some(crate::engine::InitData {
                            data: w_owned.as_ptr().cast(),
                            shape: vec![i64::from(n_dim), n_blocks as i64, bytes_per_block as i64],
                            dtype: UINT8,
                            count: w_owned.len(),
                            owned: Some(Arc::clone(&w_owned)),
                        }),
                    },
                    TensorRef {
                        name: "S".into(),
                        source: Src::Initializer,
                        ctx_index: 0,
                        constant: true,
                        shape_const: false,
                        init: Some(crate::engine::InitData {
                            data: s_owned.as_ptr().cast(),
                            shape: vec![i64::from(n_dim), n_blocks as i64],
                            dtype: FLOAT16,
                            count: s_count,
                            owned: Some(Arc::clone(&s_owned)),
                        }),
                    },
                ],
                outputs: vec![OutRef {
                    name: "C".into(),
                    external: false,
                    ctx_index: 0,
                    otype: FLOAT16,
                }],
                subgraphs: Vec::new(),
                qdq: None,
                lut4: None,
                packed_weight: None,
                gdn_updates_cols: None,
            };
            let id = NodeDesc {
                node_id: 2,
                name: "id".to_string(),
                op_type: "Identity".to_string(),
                domain: String::new(),
                since_version: 1,
                compile_shape_safety: crate::registry::CompileShapeSafety::Shapeless,
                ints: HashMap::new(),
                floats: HashMap::new(),
                int_arrays: HashMap::new(),
                float_arrays: HashMap::new(),
                strings: HashMap::new(),
                string_arrays: HashMap::new(),
                tensors: HashMap::new(),
                inputs: vec![input("C", Src::Intermediate, 0)],
                outputs: vec![OutRef {
                    name: "Y".into(),
                    external: true,
                    ctx_index: 0,
                    otype: FLOAT16,
                }],
                subgraphs: Vec::new(),
                qdq: None,
                lut4: None,
                packed_weight: None,
                gdn_updates_cols: None,
            };
            vec![boundary, mmnb, id]
        };

        let run_case = |env_val: &str, session_override: Option<bool>| -> f32 {
            let _lock = crate::ops::quant::NAX_PRESCALE_ENV_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let prev = std::env::var_os("ONNXRUNTIME_EP_MLX_NAX_PRESCALE");
            unsafe { std::env::set_var("ONNXRUNTIME_EP_MLX_NAX_PRESCALE", env_val) };

            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let nodes = build_nodes();
                let mut schedule = Schedule::build_for_test(&nodes).expect("regional schedule");
                assert_eq!(schedule.regions.len(), 1);
                assert_eq!(schedule.regions[0].schema.range, 1..3);

                let mut parent_plan = Plan::new(vec![]);
                parent_plan.nax_prescale_override = session_override;
                let mut ctx = TranslationContext::new(
                    &mut parent_plan,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                );
                let x_arr = Array::from_data(
                    x_bits.as_ptr().cast(),
                    &[m, k],
                    mlxsys::mlx_dtype__MLX_FLOAT16,
                );
                let x_raw = ctx.keep(x_arr);
                ctx.seed("A".into(), x_raw);
                let ran = schedule.regions[0]
                    .apply(&mut ctx, &nodes[1..3], &nodes, 0, 0)
                    .expect("regional MatMulNBits execute");
                assert!(ran, "region must execute through compiled closure");

                let y_raw = ctx.env_get("Y").expect("regional output Y");
                let y_f32 = ctx
                    .astype(y_raw, mlxsys::mlx_dtype__MLX_FLOAT32)
                    .expect("cast Y to f32");
                let mut eval_v = VectorArray::new();
                eval_v.append(y_f32);
                crate::mlx::eval(&eval_v).expect("eval Y");
                unsafe { *mlxsys::mlx_array_data_float32(y_f32) }
            }));

            match prev {
                Some(v) => unsafe { std::env::set_var("ONNXRUNTIME_EP_MLX_NAX_PRESCALE", v) },
                None => unsafe { std::env::remove_var("ONNXRUNTIME_EP_MLX_NAX_PRESCALE") },
            }
            match result {
                Ok(v) => v,
                Err(p) => std::panic::resume_unwind(p),
            }
        };

        // 1. Session override Some(false) must override truthy env=1 inside compiled Region::apply.
        let v_off = run_case("1", Some(false));
        assert_eq!(
            v_off, 0.0,
            "Region::apply must propagate ep.mlx.nax_prescale=0 over env=1 (got {v_off})"
        );

        // 2. Session override Some(true) must override falsy env=0 inside compiled Region::apply.
        let v_on = run_case("0", Some(true));
        assert!(
            (v_on - (1.0 / 2048.0)).abs() <= 1e-6,
            "Region::apply must propagate ep.mlx.nax_prescale=1 over env=0 (got {v_on})"
        );
    }
}
