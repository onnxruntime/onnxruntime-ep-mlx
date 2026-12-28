//! Per-fused-subgraph compute runtime and its ORT callback state.
//!
//! A [`SubgraphComputeInfo`] owns exactly one [`Plan`]. Its run gate serializes
//! mutable plan/cache access and prevents MLX's thread-affine evaluator from being
//! called by a foreign thread. The plan contains no raw ORT pointer; ABI pointers
//! for individual graph/context views are used only during their callback;
//! negotiated immutable host API tables belong to the compiled callback owner.

use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::ThreadId;

use crate::engine::{Plan, Slot, TranslationContext};
use crate::factory::ORT_API_VERSION;
use crate::mlx::Stream;
use crate::plan_builder;
use crate::shadow::ShadowPipeline;
use crate::sys::ort;

/// Session-wide device-completion quarantine flag shared across all fused subgraphs and `MlxEp`.
///
/// Unlike per-node thread affinity (`RunGate`), completion quarantine must propagate to every
/// fused subgraph in the session once any node or `OnRunEnd` fails to prove GPU completion.
pub(crate) struct SessionQuarantine {
    quarantined: AtomicBool,
}

impl SessionQuarantine {
    pub(crate) fn new() -> Self {
        Self {
            quarantined: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(crate) fn is_quarantined(&self) -> bool {
        self.quarantined.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn invalidate(&self) {
        self.quarantined.store(true, Ordering::Release);
    }
}

type ParallelTask = Box<dyn FnOnce() -> usize + Send>;

struct ParallelWorkerInner {
    tx: Option<std::sync::mpsc::Sender<(ParallelTask, std::sync::mpsc::SyncSender<usize>)>>,
    worker_tid: ThreadId,
    join: Option<std::thread::JoinHandle<()>>,
}

/// Dedicated MLX execution thread for `ExecutionMode::ORT_PARALLEL` sessions.
///
/// ORT's parallel executor may schedule the same fused subgraph onto different inter-op pool
/// workers across repeated `Session::Run` calls. Routing `Compute` through one stable thread
/// preserves MLX's thread-local default streams, compiled caches, and `RunGate` thread affinity
/// across arbitrary inter-op worker counts without spawning one thread per fused subgraph.
pub(crate) struct ParallelWorker {
    inner: Mutex<Option<ParallelWorkerInner>>,
}

impl ParallelWorker {
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(None),
        }
    }

    pub(crate) fn execute<F>(&self, task: F) -> Result<usize, String>
    where
        F: FnOnce() -> usize + Send + 'static,
    {
        let tx = {
            let mut slot = self.inner.lock().unwrap_or_else(|error| error.into_inner());
            if let Some(worker) = slot.as_ref()
                && worker.worker_tid == std::thread::current().id()
            {
                drop(slot);
                return Ok(task());
            }
            if slot.is_none() {
                let (tx, rx) =
                    std::sync::mpsc::channel::<(ParallelTask, std::sync::mpsc::SyncSender<usize>)>(
                    );
                let (tid_tx, tid_rx) = std::sync::mpsc::sync_channel::<ThreadId>(1);
                let join = std::thread::Builder::new()
                    .name("onnxruntime-mlx-parallel".into())
                    .spawn(move || {
                        let _ = tid_tx.send(std::thread::current().id());
                        while let Ok((job, reply)) = rx.recv() {
                            let result = job();
                            let _ = reply.send(result);
                        }
                    })
                    .map_err(|error| {
                        format!("onnxruntime-mlx: failed to spawn parallel worker thread: {error}")
                    })?;
                let worker_tid = tid_rx.recv().map_err(|_| {
                    "onnxruntime-mlx: parallel worker exited during startup".to_string()
                })?;
                *slot = Some(ParallelWorkerInner {
                    tx: Some(tx),
                    worker_tid,
                    join: Some(join),
                });
            }
            slot.as_ref()
                .and_then(|worker| worker.tx.as_ref())
                .cloned()
                .ok_or_else(|| "onnxruntime-mlx: parallel worker has shut down".to_string())?
        };
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        tx.send((Box::new(task), reply_tx))
            .map_err(|_| "onnxruntime-mlx: parallel worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "onnxruntime-mlx: parallel worker exited unexpectedly".to_string())
    }
}

impl Drop for ParallelWorker {
    fn drop(&mut self) {
        let worker = self
            .inner
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        if let Some(mut worker) = worker {
            drop(worker.tx.take());
            if let Some(join) = worker.join.take() {
                let _ = join.join();
            }
        }
    }
}

/// Session-owned execution settings copied into each fused plan.
pub(crate) struct CompileOptions {
    pub enable_compile: bool,
    pub int8_nax_fast: Option<bool>,
    pub nax_prescale: Option<bool>,
    pub quarantine: Arc<SessionQuarantine>,
    pub shadow: Arc<ShadowPipeline>,
    pub parallel_worker: Option<Arc<ParallelWorker>>,
}

impl CompileOptions {
    /// Apply session-wide configuration overrides before publishing a plan.
    pub(crate) fn apply(&self, plan: &mut Plan) {
        if !self.enable_compile {
            plan.compiled.enabled = false;
            plan.prefill.enabled = false;
            plan.general.enabled = false;
            plan.regional = None;
        }
        plan.int8_nax_fast_override = self.int8_nax_fast;
        plan.nax_prescale_override = self.nax_prescale;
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
        if host.has_immutable_source_api() || crate::device::enabled() {
            options.shadow.mark_ineligible();
        }
        let mut bundles = Vec::with_capacity(count);
        for index in 0..count {
            let graph = *graphs.add(index);
            let fused_node = *fused_nodes.add(index);
            match plan_builder::build_plan(api, graph, fused_node, host.has_immutable_source_api())
            {
                Ok(bundle) => bundles.push(bundle),
                Err(message) => {
                    options.shadow.mark_ineligible();
                    let message = CString::new(message)
                        .unwrap_or_else(|_| CString::new("MLX compile error").unwrap());
                    return (api.CreateStatus.unwrap())(
                        ort::OrtErrorCode_ORT_EP_FAIL,
                        message.as_ptr(),
                    );
                }
            }
        }
        let any_disqualifying = bundles
            .iter()
            .any(|b| b.plan.requires_cpu_stream || b.has_control_flow || b.plan.narrow_shared_kv);
        let compiled_boundaries: Vec<crate::shadow::CompiledClusterBoundary<'_>> = bundles
            .iter()
            .map(|b| crate::shadow::CompiledClusterBoundary {
                ctx_input_names: &b.ctx_input_names,
                ctx_output_names: &b.ctx_output_names,
                raw_node_count: b.raw_node_count,
            })
            .collect();
        let confirmed_boundaries = options
            .shadow
            .confirm_compiled(&compiled_boundaries, any_disqualifying);
        for (index, (mut bundle, boundary)) in
            bundles.into_iter().zip(confirmed_boundaries).enumerate()
        {
            bundle.plan.graph_output_ctx_indices = boundary.graph_output_ctx_indices;
            bundle.plan.output_consumer_counts = boundary.output_consumer_counts;
            bundle.plan.shadow_consumer_input_indices = boundary.shadow_consumer_input_indices;
            options.apply(&mut bundle.plan);
            *node_compute_infos.add(index) = SubgraphComputeInfo::new(
                ort_api,
                host,
                bundle.plan,
                Arc::clone(&options.quarantine),
                Arc::clone(&options.shadow),
                options.parallel_worker.clone(),
            ) as *mut ort::OrtNodeComputeInfo;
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
    shadow: Arc<ShadowPipeline>,
    parallel_worker: Option<Arc<ParallelWorker>>,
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
        quarantine: Arc<SessionQuarantine>,
        shadow: Arc<ShadowPipeline>,
        parallel_worker: Option<Arc<ParallelWorker>>,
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
            shadow,
            parallel_worker,
            run_stream: Mutex::new(None),
            decode_stream: Mutex::new(None),
            run_gate: RunGate::with_session_quarantine(quarantine),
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

/// Per-subgraph run ownership and serialization, paired with session-wide completion quarantine.
///
/// Sequential sessions enforce thread affinity directly against the calling thread, while
/// `ExecutionMode::ORT_PARALLEL` sessions route `Compute` through a session-scoped
/// [`ParallelWorker`] so ORT's inter-op pool can reschedule subgraphs across worker threads
/// without violating MLX thread affinity. Sharing [`SessionQuarantine`] propagates any completion
/// failure to every subgraph in the session.
pub(crate) struct RunGate {
    owner_thread: Mutex<RunOwner>,
    session_quarantine: Arc<SessionQuarantine>,
    serial: Mutex<()>,
}

enum RunOwner {
    Unbound,
    Bound(ThreadId),
    CompletionFailed,
}

impl RunGate {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::with_session_quarantine(Arc::new(SessionQuarantine::new()))
    }

    pub(crate) fn with_session_quarantine(session_quarantine: Arc<SessionQuarantine>) -> Self {
        Self {
            owner_thread: Mutex::new(RunOwner::Unbound),
            session_quarantine,
            serial: Mutex::new(()),
        }
    }

    const QUARANTINED_MSG: &str = "onnxruntime-mlx: this compiled state is quarantined because device completion failed; recreate the InferenceSession before submitting more work";

    fn enter(&self) -> Result<MutexGuard<'_, ()>, String> {
        if self.session_quarantine.is_quarantined() {
            return Err(Self::QUARANTINED_MSG.into());
        }
        let current = std::thread::current().id();
        {
            let mut owner = self
                .owner_thread
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            if self.session_quarantine.is_quarantined() {
                return Err(Self::QUARANTINED_MSG.into());
            }
            match *owner {
                RunOwner::CompletionFailed => return Err(Self::QUARANTINED_MSG.into()),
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
        }
        let guard = self.acquire_serial();
        // Recheck session and node quarantine AFTER acquiring `serial` so a caller that waited
        // while a prior compute or `OnRunEnd` quarantined the session cannot proceed.
        if self.is_quarantined() {
            return Err(Self::QUARANTINED_MSG.into());
        }
        Ok(guard)
    }

    pub(crate) fn is_quarantined(&self) -> bool {
        self.session_quarantine.is_quarantined()
            || matches!(
                *self
                    .owner_thread
                    .lock()
                    .unwrap_or_else(|error| error.into_inner()),
                RunOwner::CompletionFailed
            )
    }

    pub(crate) fn invalidate_completion(&self) {
        self.session_quarantine.invalidate();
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
    let info = unsafe { &*(state as *const SubgraphComputeInfo) };
    let api = info.ort_api;
    if let Some(worker) = info.parallel_worker.as_ref() {
        let state_addr = state as usize;
        let kctx_addr = kctx as usize;
        let api_addr = api as usize;
        return match worker.execute(move || {
            let api = api_addr as *const ort::OrtApi;
            let status = unsafe {
                crate::guard_ffi_status(api, "compute", || {
                    compute_impl(
                        state_addr as *mut c_void,
                        kctx_addr as *mut ort::OrtKernelContext,
                    )
                })
            };
            status as usize
        }) {
            Ok(status) => status as *mut ort::OrtStatus,
            Err(message) => unsafe { ep_fail_status(&*api, message) },
        };
    }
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
        // Do NOT touch `info.shadow` on `RunGate::enter` failure: a rejected concurrent or
        // wrong-thread caller does not own the active run and must never abort it.
        let _run = match info.run_gate.enter() {
            Ok(guard) => guard,
            Err(message) => return ep_fail_status(&*api, message),
        };
        // Serialize only while cross-subgraph shadow pipelining is active/eligible so an
        // `ORT_PARALLEL` worker demoting the pipeline never races an in-flight shadowed Compute.
        // Once disabled or demoted, this returns `None` immediately with zero lock contention.
        let _shadow_compute = info.shadow.enter_compute_guard();
        // Recheck session and shadow quarantine AFTER acquiring `compute_lock` so a subgraph that
        // waited behind a failing sibling subgraph or `OnRunEnd` is rejected immediately.
        if info.run_gate.is_quarantined() || info.shadow.is_quarantined() {
            info.run_gate.invalidate_completion();
            return ep_fail_status(&*api, RunGate::QUARANTINED_MSG.to_string());
        }
        let resources = match crate::resources::OperationResources::from_context(&info.host, kctx) {
            Ok(resources) => resources,
            Err(error) => {
                if let Err(sync_err) = info.shadow.abort_and_sync() {
                    info.run_gate.invalidate_completion();
                    return ep_fail_status(
                        &*api,
                        format!("{error}; shadow pipeline sync failed: {sync_err}"),
                    );
                }
                return ep_fail_status(&*api, error);
            }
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
        let shadow_sync = info.shadow.abort_and_sync();
        let compute_sync = complete_failed_compute(info);
        match (shadow_sync, compute_sync) {
            (Ok(()), Ok(())) => ep_fail_status(&*api, error),
            (s, c) => {
                info.run_gate.invalidate_completion();
                let mut reasons = Vec::new();
                if let Err(e) = s {
                    reasons.push(format!("shadow pipeline sync failed: {e}"));
                }
                if let Err(e) = c {
                    reasons.push(e);
                }
                let completion = reasons.join("; ");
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
        if let Err(message) = info.shadow.ensure_thread_or_demote() {
            return ep_fail_status(api, message);
        }
        let mut plan = info.plan.lock().unwrap_or_else(|error| error.into_inner());
        plan.input_wraps.prune();
        plan.output_wraps.prune();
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
                Some(&info.shadow),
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
                Some(&info.shadow),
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
                Some(&info.shadow),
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

        let mut context = TranslationContext::new(&mut plan, info.ort_api, kctx, stream, resources)
            .with_shadow(&info.shadow);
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
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::{
        ParallelWorker, Plan, RunGate, SessionQuarantine, reset_stable_cross_caches,
        use_dedicated_decode_stream,
    };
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
            std::sync::Arc::new(SessionQuarantine::new()),
            std::sync::Arc::new(crate::shadow::ShadowPipeline::new()),
            None,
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
    fn per_node_run_gate_allows_parallel_nodes_while_propagating_session_quarantine() {
        let quarantine = Arc::new(SessionQuarantine::new());
        let info_a = super::SubgraphComputeInfo::new(
            std::ptr::null(),
            crate::resources::HostApis::unscoped_for_test(),
            Plan::new(vec![semantic_node("Add")]),
            Arc::clone(&quarantine),
            Arc::new(crate::shadow::ShadowPipeline::new()),
            None,
        );
        let info_b = super::SubgraphComputeInfo::new(
            std::ptr::null(),
            crate::resources::HostApis::unscoped_for_test(),
            Plan::new(vec![semantic_node("Neg")]),
            Arc::clone(&quarantine),
            Arc::new(crate::shadow::ShadowPipeline::new()),
            None,
        );
        // Distinct fused nodes in the same session may execute concurrently on different ORT
        // worker threads (`ExecutionMode::ORT_PARALLEL`).
        let (entered_a, entered_b) = (
            Arc::new(std::sync::Barrier::new(2)),
            Arc::new(std::sync::Barrier::new(2)),
        );
        let info_b_addr = info_b as usize;
        let b_in = Arc::clone(&entered_a);
        let b_out = Arc::clone(&entered_b);
        let worker = std::thread::spawn(move || {
            let info_b_ref = unsafe { &*(info_b_addr as *const super::SubgraphComputeInfo) };
            let _guard_b = info_b_ref.run_gate.enter().unwrap();
            b_in.wait();
            b_out.wait();
        });
        {
            let _guard_a = unsafe { &*info_a }.run_gate.enter().unwrap();
            entered_a.wait();
            entered_b.wait();
        }
        worker.join().unwrap();

        // Calling the SAME fused node from a different thread is still rejected.
        let info_a_addr = info_a as usize;
        let same_node_foreign = std::thread::spawn(move || {
            let info_a_ref = unsafe { &*(info_a_addr as *const super::SubgraphComputeInfo) };
            info_a_ref.run_gate.enter().unwrap_err()
        })
        .join()
        .unwrap();
        assert!(same_node_foreign.contains("thread-affine"));

        // Invalidating completion on node A (or OnRunEnd) quarantines every node in the session.
        unsafe { &*info_a }.run_gate.invalidate_completion();
        assert!(unsafe { &*info_a }.run_gate.enter().is_err());
        assert!(unsafe { &*info_b }.run_gate.enter().is_err());
        let mut ptrs = [
            info_a.cast::<ort::OrtNodeComputeInfo>(),
            info_b.cast::<ort::OrtNodeComputeInfo>(),
        ];
        unsafe { super::release_node_compute_infos(ptrs.as_mut_ptr(), 2) };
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

    #[test]
    fn run_gate_waiter_is_rejected_if_quarantined_while_waiting_on_serial() {
        let quarantine = Arc::new(SessionQuarantine::new());
        let gate_a = Arc::new(RunGate::with_session_quarantine(Arc::clone(&quarantine)));
        let gate_b = Arc::new(RunGate::with_session_quarantine(Arc::clone(&quarantine)));

        // Hold `gate_b.serial` before a waiter enters `gate_b.enter()`.
        let held_serial = gate_b.acquire_serial();
        let waiter_gate = Arc::clone(&gate_b);
        let waiter = std::thread::spawn(move || waiter_gate.enter().map(|_| ()));
        // Deterministically wait until the waiter passes the pre-lock check and binds `owner_thread`,
        // right before blocking on `acquire_serial()`.
        while matches!(
            *gate_b.owner_thread.lock().unwrap(),
            super::RunOwner::Unbound
        ) {
            std::thread::yield_now();
        }
        // A sibling subgraph quarantines the session before releasing `gate_b.serial`.
        gate_a.invalidate_completion();
        drop(held_serial);

        let err = waiter.join().unwrap().unwrap_err();
        assert!(err.contains("quarantined"));
    }

    #[test]
    fn shadow_compute_guard_waiter_observes_session_quarantine_after_wakeup() {
        use crate::shadow::{CompiledClusterBoundary, RootGraphProposal, ShadowPipeline};
        use std::collections::{HashMap, HashSet};

        let quarantine = Arc::new(SessionQuarantine::new());
        let gate_a = Arc::new(RunGate::with_session_quarantine(Arc::clone(&quarantine)));
        let gate_b = Arc::new(RunGate::with_session_quarantine(Arc::clone(&quarantine)));
        let shadow = Arc::new(ShadowPipeline::new());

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

        let guard_a = shadow.enter_compute_guard().expect("guard acquired");
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let shadow_b = Arc::clone(&shadow);
        let gate_b_waiter = Arc::clone(&gate_b);
        let waiter = std::thread::spawn(move || {
            let _run = gate_b_waiter.enter().expect("pre-quarantine gate entered");
            entered_tx.send(()).expect("signal main thread");
            let _compute = shadow_b.enter_compute_guard();
            gate_b_waiter.is_quarantined() || shadow_b.is_quarantined()
        });
        entered_rx.recv().expect("waiter entered gate_b");
        while shadow.compute_lock_waiters() == 0 {
            std::thread::yield_now();
        }
        gate_a.invalidate_completion();
        drop(guard_a);

        assert!(
            waiter.join().unwrap(),
            "subgraph waking from enter_compute_guard must observe session quarantine"
        );
    }

    #[test]
    fn parallel_worker_pins_repeated_multi_thread_runs_to_one_thread() {
        let worker = Arc::new(ParallelWorker::new());
        let gate = Arc::new(RunGate::new());
        let observed = Arc::new(Mutex::new(Vec::new()));

        let handles: Vec<_> = (0..4)
            .map(|caller| {
                let worker = Arc::clone(&worker);
                let gate = Arc::clone(&gate);
                let observed = Arc::clone(&observed);
                std::thread::spawn(move || {
                    for iter in 0..8 {
                        let gate = Arc::clone(&gate);
                        let observed = Arc::clone(&observed);
                        let value = worker
                            .execute(move || {
                                let _run = gate.enter().expect("stable worker satisfies RunGate");
                                observed.lock().unwrap().push(std::thread::current().id());
                                caller * 100 + iter
                            })
                            .expect("parallel worker execution succeeded");
                        assert_eq!(value, caller * 100 + iter);
                    }
                })
            })
            .collect();

        for handle in handles {
            handle.join().unwrap();
        }
        let tids = observed.lock().unwrap();
        assert_eq!(tids.len(), 32);
        let first = tids[0];
        assert!(
            tids.iter().all(|tid| *tid == first),
            "all parallel worker tasks must execute on one stable thread"
        );
    }
}
