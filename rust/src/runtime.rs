//! Per-fused-subgraph compute runtime and its ORT callback state.
//!
//! A [`SubgraphComputeInfo`] owns exactly one [`Plan`]. Its run gate serializes
//! mutable plan/cache access and prevents MLX's thread-affine evaluator from being
//! called by a foreign thread. The plan contains no raw ORT pointer; ABI pointers
//! for individual graph/context views are used only during their callback;
//! negotiated immutable host API tables belong to the compiled callback owner.

use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::{Mutex, MutexGuard};
use std::thread::ThreadId;

use crate::engine::{Plan, Slot, TranslationContext};
use crate::factory::ORT_API_VERSION;
use crate::mlx::Stream;
use crate::plan_builder;
use crate::sys::ort;

/// Session-owned execution settings copied into each fused plan.
pub(crate) struct CompileOptions {
    pub enable_compile: bool,
}

impl CompileOptions {
    /// Apply the session-wide off switch to every capture family before publishing a plan.
    pub(crate) fn apply(&self, plan: &mut Plan) {
        if !self.enable_compile {
            plan.compiled.enabled = false;
            plan.prefill.enabled = false;
            plan.general.enabled = false;
            plan.regional = None;
        }
    }
}

/// Allocate ORT compute-info callback state for compiled fused subgraphs.
///
/// # Safety
/// Every pointer is borrowed from ORT for this Compile callback. On success, the
/// returned callbacks own their `Plan` until `release_node_compute_infos`.
pub(crate) unsafe fn compile(
    ort_api: *const ort::OrtApi,
    options: CompileOptions,
    graphs: *mut *const ort::OrtGraph,
    fused_nodes: *mut *const ort::OrtNode,
    count: usize,
    node_compute_infos: *mut *mut ort::OrtNodeComputeInfo,
) -> *mut ort::OrtStatus {
    unsafe {
        let api = &*ort_api;
        let host = match crate::resources::HostApis::negotiate(ort_api) {
            Ok(host) => host,
            Err(message) => return ep_fail_status(api, message),
        };
        for index in 0..count {
            let graph = *graphs.add(index);
            let fused_node = *fused_nodes.add(index);
            match plan_builder::build_plan(api, graph, fused_node, host.has_immutable_source_api())
            {
                Ok(mut plan) => {
                    options.apply(&mut plan);
                    *node_compute_infos.add(index) = SubgraphComputeInfo::new(ort_api, host, plan)
                        as *mut ort::OrtNodeComputeInfo;
                }
                Err(message) => {
                    let message = CString::new(message)
                        .unwrap_or_else(|_| CString::new("MLX compile error").unwrap());
                    return (api.CreateStatus.unwrap())(
                        ort::OrtErrorCode_ORT_EP_FAIL,
                        message.as_ptr(),
                    );
                }
            }
        }
        ptr::null_mut()
    }
}

/// Release callback state allocated by [`compile`].
///
/// # Safety
/// `infos` and `num` are returned by ORT from a successful Compile callback.
pub(crate) unsafe fn release_node_compute_infos(
    infos: *mut *mut ort::OrtNodeComputeInfo,
    num: usize,
) {
    unsafe {
        for index in 0..num {
            let info = *infos.add(index);
            if !info.is_null() {
                drop(Box::from_raw(info as *mut SubgraphComputeInfo));
            }
        }
    }
}

#[repr(C)]
struct SubgraphComputeInfo {
    base: ort::OrtNodeComputeInfo,
    ort_api: *const ort::OrtApi,
    host: crate::resources::HostApis,
    // MLX default streams are thread-local, so the run-owner thread resolves its own on first
    // Compute; a stream from the EP-construction thread fails to evaluate on any other thread.
    run_stream: Mutex<Option<Stream>>,
    decode_stream: Mutex<Option<Stream>>,
    run_gate: RunGate,
    // Held only while `run_gate` is held. This second lock makes the mutation
    // boundary explicit at the Plan owner and protects teardown assumptions.
    plan: Mutex<Plan>,
}

impl SubgraphComputeInfo {
    fn new(
        ort_api: *const ort::OrtApi,
        host: crate::resources::HostApis,
        plan: Plan,
    ) -> *mut SubgraphComputeInfo {
        let mut base: ort::OrtNodeComputeInfo = unsafe { std::mem::zeroed() };
        base.ort_version_supported = ORT_API_VERSION;
        base.CreateState = Some(create_state);
        base.Compute = Some(compute);
        base.ReleaseState = Some(release_state);
        Box::into_raw(Box::new(Self {
            base,
            ort_api,
            host,
            run_stream: Mutex::new(None),
            decode_stream: Mutex::new(None),
            run_gate: RunGate::new(),
            plan: Mutex::new(plan),
        }))
    }
}

/// Inspect this library's actual callback owner after Compile and before Run.
/// Never acquires the run gate or establishes evaluator thread ownership.
#[cfg(any(nxrt_resources, test))]
pub(crate) unsafe fn semantic_state(
    info: *const ort::OrtNodeComputeInfo,
) -> Result<(crate::registry::SemanticState, String), String> {
    let base = unsafe { info.as_ref() }.ok_or_else(|| "MLX semantic query: compute info is null; pass the live result of this plugin's Compile callback".to_string())?;
    type Compute = unsafe extern "C" fn(
        *mut ort::OrtNodeComputeInfo,
        *mut c_void,
        *mut ort::OrtKernelContext,
    ) -> *mut ort::OrtStatus;
    if !base
        .Compute
        .is_some_and(|callback| std::ptr::fn_addr_eq(callback, compute as Compute))
    {
        return Err("MLX semantic query: compute info belongs to a different callback implementation; query the plugin that compiled this partition".into());
    }
    // SAFETY: the host supplies a live Compile result. The callback check rejects
    // other providers before interpreting our repr(C) owner following its base.
    let owner = unsafe { &*info.cast::<SubgraphComputeInfo>() };
    let plan = owner.plan.try_lock().map_err(|_| "MLX semantic query: compiled plan is busy or poisoned; query only after Compile and before execution".to_string())?;
    Ok(plan.semantic_state())
}

/// Run ownership and serialization for one fused subgraph.
///
/// MLX 0.6.0 evaluation is thread-affine. A session may issue concurrent Run
/// calls, but a fused subgraph's cache and eager arena are mutable, so each call
/// first enters this gate and only then borrows the plan.
struct RunGate {
    owner_thread: Mutex<RunOwner>,
    serial: Mutex<()>,
}

enum RunOwner {
    Unbound,
    Bound(ThreadId),
    CompletionFailed,
}

impl RunGate {
    fn new() -> Self {
        Self {
            owner_thread: Mutex::new(RunOwner::Unbound),
            serial: Mutex::new(()),
        }
    }

    fn enter(&self) -> Result<MutexGuard<'_, ()>, String> {
        let current = std::thread::current().id();
        let mut owner = self
            .owner_thread
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        match *owner {
            RunOwner::CompletionFailed => return Err("onnxruntime-mlx: this compiled state is quarantined because device completion failed; recreate the InferenceSession before submitting more work".into()),
            RunOwner::Unbound => *owner = RunOwner::Bound(current),
            RunOwner::Bound(thread) if thread == current => {}
            RunOwner::Bound(thread) => {
                return Err(format!(
                    "onnxruntime-mlx: this InferenceSession first ran on thread {thread:?} but Run() \
                     was called from {current:?}. MLX eval is thread-affine — use one \
                     InferenceSession per thread for concurrent inference."
                ));
            }
        }
        drop(owner);
        Ok(self.acquire_serial())
    }

    fn invalidate_completion(&self) {
        *self
            .owner_thread
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = RunOwner::CompletionFailed;
    }

    fn acquire_serial(&self) -> MutexGuard<'_, ()> {
        self.serial
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
}

unsafe extern "C" fn create_state(
    this: *mut ort::OrtNodeComputeInfo,
    _compute_context: *mut ort::OrtNodeComputeContext,
    compute_state: *mut *mut c_void,
) -> *mut ort::OrtStatus {
    unsafe {
        *compute_state = this.cast();
        ptr::null_mut()
    }
}

unsafe extern "C" fn release_state(_this: *mut ort::OrtNodeComputeInfo, _state: *mut c_void) {}

unsafe extern "C" fn compute(
    _this: *mut ort::OrtNodeComputeInfo,
    state: *mut c_void,
    kctx: *mut ort::OrtKernelContext,
) -> *mut ort::OrtStatus {
    let api = unsafe { (*(state as *const SubgraphComputeInfo)).ort_api };
    unsafe { crate::guard_ffi_status(api, "compute", || compute_impl(state, kctx)) }
}

unsafe fn compute_impl(
    state: *mut c_void,
    kctx: *mut ort::OrtKernelContext,
) -> *mut ort::OrtStatus {
    unsafe {
        let info = &*(state as *const SubgraphComputeInfo);
        let api = info.ort_api;
        // Keep serialization and thread affinity through exception completion,
        // not merely until the evaluator returns its first error.
        let _run = match info.run_gate.enter() {
            Ok(guard) => guard,
            Err(message) => return ep_fail_status(&*api, message),
        };
        let resources = match crate::resources::OperationResources::from_context(&info.host, kctx) {
            Ok(resources) => resources,
            Err(error) => return ep_fail_status(&*api, error),
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            resources.with_scope(crate::resources::Class::Step, || {
                let status = compute_body(state, kctx, &resources);
                if status.is_null() {
                    return Ok(());
                }
                // Consume the body status before scope finalization can fail.
                let text = ((*api).GetErrorMessage.unwrap())(status);
                let message = if text.is_null() {
                    "MLX Compute returned an error without a diagnostic".into()
                } else {
                    std::ffi::CStr::from_ptr(text)
                        .to_string_lossy()
                        .into_owned()
                };
                ((*api).ReleaseStatus.unwrap())(status);
                Err(message)
            })
        }));
        let error = match outcome {
            Ok(Ok(())) => return ptr::null_mut(),
            Ok(Err(error)) => error,
            Err(payload) => format!(
                "MLX Compute panicked: {}",
                crate::panic_payload_message(&payload)
            ),
        };
        match complete_failed_compute(info) {
            Ok(()) => ep_fail_status(&*api, error),
            Err(completion) => {
                info.run_gate.invalidate_completion();
                let quarantine = resources
                    .invalidate_input_completion()
                    .err()
                    .map(|error| format!("; {error}"))
                    .unwrap_or_default();
                ep_fail_status(
                    &*api,
                    format!(
                        "{error}; {completion}; invalidation requested for every registered original input{quarantine}; unregistered storage has no host quarantine guarantee; recreate the provider and do not reuse storage with unproven completion"
                    ),
                )
            }
        }
    }
}

/// Failure-only barrier for the streams this EP can submit to. Never hold the
/// plan lock while waiting, and attempt every stream even after a failed join.
fn complete_failed_compute(info: &SubgraphComputeInfo) -> Result<(), String> {
    #[cfg(all(feature = "completion-test-probe", nxrt_resources))]
    if crate::completion_probe::fail_join() {
        return Err("injected completion join failure after async encode".into());
    }
    let mut failures = Vec::new();
    for (name, stream) in [("run", &info.run_stream), ("decode", &info.decode_stream)] {
        let stream = stream.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(stream) = stream.as_ref()
            && unsafe { crate::sys::mlx::mlx_synchronize(stream.as_raw()) } != 0
        {
            failures.push(name);
        }
    }
    // CPU import/fallback work and default GPU operations may precede work on
    // the dedicated decode stream. These defaults belong to this run thread.
    let cpu = Stream::new_default_cpu();
    if unsafe { crate::sys::mlx::mlx_synchronize(cpu.as_raw()) } != 0 {
        failures.push("default CPU");
    }
    let mut gpu_available = false;
    if unsafe { crate::sys::mlx::mlx_metal_is_available(&mut gpu_available) } != 0 {
        failures.push("Metal availability query");
    } else if gpu_available {
        let gpu = Stream::new_default_gpu();
        if unsafe { crate::sys::mlx::mlx_synchronize(gpu.as_raw()) } != 0 {
            failures.push("default GPU");
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "MLX could not prove completion on {} streams",
            failures.join(", ")
        ))
    }
}

unsafe fn compute_body(
    state: *mut c_void,
    kctx: *mut ort::OrtKernelContext,
    resources: &crate::resources::OperationResources,
) -> *mut ort::OrtStatus {
    unsafe {
        let info = &*(state as *const SubgraphComputeInfo);
        let api = &*info.ort_api;
        let mut plan = info.plan.lock().unwrap_or_else(|error| error.into_inner());
        plan.input_wraps.prune();
        let seq_len = crate::compiled::detect_seq_len(info.ort_api, kctx, &plan);
        let generation_key =
            crate::compiled::detect_attention_generation_key(info.ort_api, kctx, &plan);
        let new_generation =
            crate::compiled::detect_attention_self_past_len(info.ort_api, kctx, &plan) == Some(0)
                || generation_key != plan.compiled.stable_generation_key;
        if new_generation {
            reset_stable_cross_caches(&mut plan, generation_key);
        }
        let mut run_stream = info
            .run_stream
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let mut decode_stream = info
            .decode_stream
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let stream = if use_dedicated_decode_stream(plan.dedicated_decode_stream, seq_len) {
            decode_stream.get_or_insert_with(Stream::new_gpu).as_raw()
        } else {
            run_stream
                .get_or_insert_with(|| {
                    if plan.requires_cpu_stream {
                        Stream::new_default_cpu()
                    } else {
                        Stream::new_default_gpu()
                    }
                })
                .as_raw()
        };

        #[cfg(all(feature = "completion-test-probe", nxrt_resources))]
        {
            let probe_stream = Stream::retained(stream);
            let outcome = probe_stream.and_then(|stream| {
                crate::completion_probe::inject(resources, info.ort_api, kctx, &stream)
            });
            if let Err(error) = outcome {
                return ep_fail_status(api, error);
            }
        }
        let tr = crate::trace::tracer();
        tr.note_thread("mlx.ep.compute");
        let _region = tr.subgraph_region(plan.nodes.len());
        tr.sample_gpu_counters();
        let native_batch_supported = !plan.native_attention_decode
            || crate::compiled::detect_batch_size(info.ort_api, kctx, &plan) == Some(1);
        if plan.compiled.enabled && seq_len == Some(1) && native_batch_supported {
            let pre_valid = plan.compiled.valid;
            match crate::compiled::try_compiled(
                &mut *plan,
                Slot::Decode,
                info.ort_api,
                kctx,
                stream,
                resources,
            ) {
                Ok(true) => {
                    tr.record_compute_path(
                        crate::trace::ComputePath::Decode,
                        cache_state(pre_valid),
                        "",
                        &plan.nodes,
                    );
                    return ptr::null_mut();
                }
                Ok(false) => {}
                Err(message) => return compiled_failure(api, "decode", message),
            }
        }
        if plan.prefill.enabled && matches!(seq_len, Some(length) if length > 1) {
            let pre_valid = plan.prefill.valid;
            match crate::compiled::try_compiled(
                &mut *plan,
                Slot::Prefill,
                info.ort_api,
                kctx,
                stream,
                resources,
            ) {
                Ok(true) => {
                    let key = seq_len
                        .map(|length| format!("S{length}"))
                        .unwrap_or_default();
                    tr.record_compute_path(
                        crate::trace::ComputePath::Prefill,
                        cache_state(pre_valid),
                        &key,
                        &plan.nodes,
                    );
                    return ptr::null_mut();
                }
                Ok(false) => {}
                Err(message) => return compiled_failure(api, "prefill", message),
            }
        }
        if plan.general.enabled {
            let pre_valid = plan.general.valid;
            match crate::compiled::try_compiled(
                &mut *plan,
                Slot::General,
                info.ort_api,
                kctx,
                stream,
                resources,
            ) {
                Ok(true) => {
                    let key = if tr.active() {
                        let mut key =
                            compute_shape_key(info.ort_api, kctx, &plan.general.dyn_inputs);
                        if let Some(specialization) = &plan.general.host_specialization_key
                            && !specialization.is_empty()
                        {
                            key.push('|');
                            key.push_str(specialization);
                        }
                        key
                    } else {
                        String::new()
                    };
                    tr.record_compute_path(
                        crate::trace::ComputePath::General,
                        cache_state(pre_valid),
                        &key,
                        &plan.nodes,
                    );
                    return ptr::null_mut();
                }
                Ok(false) => {}
                Err(message) => return compiled_failure(api, "general", message),
            }
        }

        let mut context = TranslationContext::new(&mut plan, info.ort_api, kctx, stream, resources);
        match context.execute() {
            Ok(()) => {
                tr.record_compute_path(
                    crate::trace::ComputePath::Eager,
                    crate::trace::CacheState::Na,
                    "",
                    &plan.nodes,
                );
                ptr::null_mut()
            }
            Err(message) => {
                let message = CString::new(format!("MLX subgraph failed: {message}"))
                    .unwrap_or_else(|_| CString::new("MLX subgraph failed").unwrap());
                (api.CreateStatus.unwrap())(ort::OrtErrorCode_ORT_EP_FAIL, message.as_ptr())
            }
        }
    }
}

fn use_dedicated_decode_stream(enabled: bool, seq_len: Option<i32>) -> bool {
    enabled && seq_len == Some(1)
}

fn reset_stable_cross_caches(plan: &mut Plan, generation_key: Option<usize>) {
    for slot in [Slot::Decode, Slot::Prefill] {
        let compiled = slot.get_mut(plan);
        compiled.stable_cross_inputs.clear();
        compiled.stable_generation_key = generation_key;
    }
}

fn cache_state(pre_valid: bool) -> crate::trace::CacheState {
    if pre_valid {
        crate::trace::CacheState::Hit
    } else {
        crate::trace::CacheState::Miss
    }
}

unsafe fn compiled_failure(api: &ort::OrtApi, path: &str, message: String) -> *mut ort::OrtStatus {
    let message = CString::new(format!("MLX compiled {path} failed: {message}"))
        .unwrap_or_else(|_| CString::new("MLX compiled path failed").unwrap());
    unsafe { (api.CreateStatus.unwrap())(ort::OrtErrorCode_ORT_EP_FAIL, message.as_ptr()) }
}

unsafe fn ep_fail_status(api: &ort::OrtApi, message: String) -> *mut ort::OrtStatus {
    let message = CString::new(message).unwrap_or_else(|_| {
        CString::new("onnxruntime-mlx: cross-thread Run() is not supported").unwrap()
    });
    unsafe { (api.CreateStatus.unwrap())(ort::OrtErrorCode_ORT_EP_FAIL, message.as_ptr()) }
}

unsafe fn compute_shape_key(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    inputs: &[crate::engine::DynInput],
) -> String {
    let mut key = String::new();
    for input in inputs {
        if let Ok((shape, dtype)) =
            crate::engine::read_ctx_input_metadata(ort_api, kctx, input.ctx_index)
        {
            if !key.is_empty() {
                key.push(';');
            }
            key.push_str(&format!("{}:{dtype:?}:{shape:?}", input.ctx_index));
        }
    }
    key
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::{Plan, RunGate, reset_stable_cross_caches, use_dedicated_decode_stream};
    use crate::engine::{NodeDesc, OutRef};
    use crate::sys::ort;

    fn semantic_node(op: &str) -> NodeDesc {
        NodeDesc::new(
            op.into(),
            String::new(),
            18,
            crate::registry::CompileShapeSafety::Shapeless,
        )
    }

    #[test]
    fn semantic_query_inspects_actual_compiled_callback_owner() {
        use crate::registry::SemanticState;
        let pure = Plan::new(vec![semantic_node("Add")]);
        let info = super::SubgraphComputeInfo::new(
            std::ptr::null(),
            crate::resources::HostApis::unscoped_for_test(),
            pure,
        );
        let mut pointer = info.cast::<ort::OrtNodeComputeInfo>();
        assert_eq!(
            unsafe { super::semantic_state(pointer) }.unwrap().0,
            SemanticState::Stateless
        );
        {
            let mut actual = unsafe { &*info }.plan.lock().unwrap();
            actual.nodes.push(semantic_node("RandomNormalLike"));
        }
        let (kind, cause) = unsafe { super::semantic_state(pointer) }.unwrap();
        assert_eq!(kind, SemanticState::Unknown);
        assert!(cause.contains("RandomNormalLike"));
        unsafe { super::release_node_compute_infos(&mut pointer, 1) };
        let foreign: ort::OrtNodeComputeInfo = unsafe { std::mem::zeroed() };
        assert!(unsafe { super::semantic_state(&foreign) }.is_err());
    }

    #[test]
    fn semantic_declarations_reject_rng_nested_effects_and_unaudited_value_caches() {
        use crate::registry::SemanticState;
        for op in [
            "RandomNormal",
            "RandomNormalLike",
            "Bernoulli",
            "Multinomial",
            "Dropout",
            "UnknownCustom",
        ] {
            assert_eq!(
                Plan::new(vec![semantic_node(op)]).semantic_state().0,
                SemanticState::Unknown,
                "{op}"
            );
        }
        let mut outer = semantic_node("If");
        outer.subgraphs.push(crate::engine::SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "then_branch".into(),
            input_names: vec![],
            output_names: vec![],
            nodes: vec![semantic_node("Bernoulli")],
        });
        let (kind, cause) = Plan::new(vec![outer]).semantic_state();
        assert_eq!(kind, SemanticState::Unknown);
        assert!(cause.contains("Bernoulli"));
        let mut pure_outer = semantic_node("Scan");
        pure_outer.subgraphs.push(crate::engine::SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "body".into(),
            input_names: vec![],
            output_names: vec![],
            nodes: vec![semantic_node("Add")],
        });
        assert_eq!(
            Plan::new(vec![pure_outer]).semantic_state().0,
            SemanticState::Unknown,
            "pure children cannot audit the still-unaudited Scan parent"
        );
        let mut foreign_domain = semantic_node("Add");
        foreign_domain.domain = "unknown.custom".into();
        assert_eq!(
            Plan::new(vec![foreign_domain]).semantic_state().0,
            SemanticState::Unknown
        );
        let mut cached = Plan::new(vec![semantic_node("Add")]);
        // The default enabled flag alone does not mean a value cache is active.
        assert_eq!(cached.semantic_state().0, SemanticState::Stateless);
        cached.stable_cross_cache_enabled = true;
        cached.stable_cross_ctx_indices.push(0);
        assert_eq!(cached.semantic_state().0, SemanticState::Unknown);
        cached.stable_cross_ctx_indices.clear();
        cached.general.shared_kv = true;
        assert_eq!(cached.semantic_state().0, SemanticState::Unknown);
    }

    #[test]
    fn semantic_if_and_loop_audit_all_nested_bodies() {
        use crate::registry::SemanticState;
        let branch = |name: &str, op: &str| crate::engine::SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: name.into(),
            input_names: vec![],
            output_names: vec!["result".into()],
            nodes: vec![semantic_node(op)],
        };
        let mut conditional = semantic_node("If");
        conditional.subgraphs = vec![branch("then_branch", "Add"), branch("else_branch", "Neg")];
        assert_eq!(
            Plan::new(vec![conditional.clone()]).semantic_state().0,
            SemanticState::Stateless
        );
        // The declaration covers both branches, not only whichever one was taken.
        conditional.subgraphs[1].nodes = vec![semantic_node("RandomNormalLike")];
        let (kind, cause) = Plan::new(vec![conditional.clone()]).semantic_state();
        assert_eq!(kind, SemanticState::Unknown);
        assert!(cause.contains("RandomNormalLike"));
        let mut loop_node = semantic_node("Loop");
        loop_node.subgraphs = vec![crate::engine::SubgraphDesc {
            local_initializer_names: Vec::new(),
            attr_name: "body".into(),
            input_names: vec!["iteration".into(), "condition".into(), "state".into()],
            output_names: vec!["condition".into(), "next_state".into()],
            nodes: vec![semantic_node("Add")],
        }];
        assert_eq!(
            Plan::new(vec![loop_node.clone()]).semantic_state().0,
            SemanticState::Stateless
        );
        loop_node.subgraphs[0].nodes = vec![conditional];
        let (kind, cause) = Plan::new(vec![loop_node.clone()]).semantic_state();
        assert_eq!(kind, SemanticState::Unknown);
        assert!(cause.contains("RandomNormalLike"));
        let mut unknown = semantic_node("Add");
        unknown.domain = "unknown.custom".into();
        loop_node.subgraphs[0].nodes = vec![unknown];
        assert_eq!(
            Plan::new(vec![loop_node]).semantic_state().0,
            SemanticState::Unknown
        );
    }

    fn node_with_output(otype: ort::ONNXTensorElementDataType) -> NodeDesc {
        let mut node = NodeDesc::new(
            "Elu".to_string(),
            String::new(),
            6,
            crate::registry::CompileShapeSafety::Shapeless,
        );
        node.outputs.push(OutRef {
            name: "y".to_string(),
            external: true,
            ctx_index: 0,
            otype,
        });
        node
    }

    #[test]
    fn completion_failure_permanently_rejects_compiled_state_reentry() {
        let gate = RunGate::new();
        let run = gate.enter().unwrap();
        gate.invalidate_completion();
        drop(run);
        let error = gate.enter().unwrap_err();
        assert!(error.contains("quarantined"));
        assert!(error.contains("recreate the InferenceSession"));
        assert!(gate.enter().is_err());
    }

    #[test]
    fn dedicated_stream_is_decode_only() {
        assert!(use_dedicated_decode_stream(true, Some(1)));
        assert!(!use_dedicated_decode_stream(true, Some(2)));
        assert!(!use_dedicated_decode_stream(true, None));
        assert!(!use_dedicated_decode_stream(false, Some(1)));
    }

    #[test]
    fn generation_reset_covers_decode_and_prefill() {
        let mut plan = Plan::new(Vec::new());
        reset_stable_cross_caches(&mut plan, Some(42));
        assert_eq!(plan.compiled.stable_generation_key, Some(42));
        assert_eq!(plan.prefill.stable_generation_key, Some(42));
    }

    #[test]
    fn float64_statistics_require_cpu_without_float64_tensor_slots() {
        for (domain, op) in [
            ("", "RMSNormalization"),
            ("", "LayerNormalization"),
            ("", "GroupNormalization"),
            ("", "SimplifiedLayerNormalization"),
            ("com.microsoft", "SimplifiedLayerNormalization"),
        ] {
            let mut node = node_with_output(
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            );
            node.op_type = op.to_string();
            node.domain = domain.to_string();
            node.ints.insert("stash_type".to_string(), 11);
            let plan = Plan::new(vec![node]);
            assert!(plan.requires_cpu_stream);
            assert!(!plan.dedicated_decode_stream);
        }
    }

    #[test]
    fn stream_selection_preserves_float64_plan_lifetime_policy() {
        let cpu_plan = Plan::new(vec![node_with_output(
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,
        )]);
        assert!(cpu_plan.requires_cpu_stream);
        assert!(!cpu_plan.dedicated_decode_stream);

        let gpu_plan = Plan::new(vec![node_with_output(
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        )]);
        assert!(!gpu_plan.requires_cpu_stream);
    }

    #[test]
    fn run_gate_rejects_foreign_thread_after_first_run() {
        let gate = Arc::new(RunGate::new());
        let first = gate.enter().unwrap();
        drop(first);
        let foreign = Arc::clone(&gate);
        assert!(
            std::thread::spawn(move || foreign.enter().is_err())
                .join()
                .unwrap()
        );
    }

    #[test]
    fn run_gate_serializes_concurrent_runs() {
        let gate = Arc::new(RunGate::new());
        let active = Arc::new(AtomicUsize::new(0));
        let maximum = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for _ in 0..2 {
                let gate = Arc::clone(&gate);
                let active = Arc::clone(&active);
                let maximum = Arc::clone(&maximum);
                scope.spawn(move || {
                    let _run = gate.acquire_serial();
                    let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                    maximum.fetch_max(now, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(5));
                    active.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        assert_eq!(maximum.load(Ordering::SeqCst), 1);
    }
}
