//! Session-scoped GPU shadow activation pipeline across fused ORT subgraphs.
//!
//! When an entire root graph is claimed by the MLX EP (`clusters.len() > 1`, zero CPU fallback
//! nodes, no control-flow subgraphs, and host-tensor mode) AND `OrtEp::Compile` confirms that ORT
//! accepted the proposed partitioning verbatim, intermediate float activations handed between
//! consecutive fused subgraphs through ORT's CPU arena skip host copy-out and execute
//! asynchronously via `mlx_async_eval`.
//!
//! Safety invariants:
//! - Every `InferenceSession` owns a distinct `MlxEp` and therefore an isolated `ShadowPipeline`.
//! - Sessions not confirmed to run in `ExecutionMode::ORT_SEQUENTIAL` (including `ORT_PARALLEL`)
//!   mark their `ShadowPipeline` ineligible at EP creation, before `GetCapability` or `Compute`.
//! - Activation shadowing is active ONLY between `OrtEp::OnRunStart` and `OrtEp::OnRunEnd`, on the
//!   single owning thread that called `OnRunStart`. Overlapping concurrent or re-entrant
//!   `Session::Run` calls while shadowing is active are rejected cleanly without mutating the
//!   active run's state. If `Compute` arrives on a foreign thread before any shadow state or GPU
//!   stream is created on the owner thread, pipelining cleanly demotes and permanently disables
//!   itself; if live shadow state already exists on the owner thread, the foreign-thread `Compute`
//!   fails cleanly without touching the owner's thread-local MLX streams so the owner's `OnRunEnd`
//!   drains them safely.
//! - Every input participating in `ShadowPipeline` is MLX-owned (copied from mutable caller
//!   buffers, or immutable initializers backed by `Arc<HostBytes>`). Mutable caller buffers
//!   (including `InputOwner` wraps) are never borrowed into async batches or failure quarantine,
//!   so async GPU DMA never reads caller-mutated or caller-freed host memory after `Session::Run`.
//! - Root graph outputs and non-shadowable intermediates are ALWAYS evaluated and copied to their
//!   ORT host buffers BEFORE their producing `Compute` returns. Zero raw ORT output pointers ever
//!   outlive `Compute` (safe across `ExecutionFrame` teardown, `CopyOutputsAcrossDevices`, and
//!   unrequested outputs).
//! - Only pure inter-subgraph float activations (`FP16`, `BF16`, `FP32`, `>= 256 B`, with at least
//!   one downstream MLX cluster consumer) skip CPU copy-out and execute asynchronously. Root graph
//!   outputs that also feed a downstream MLX cluster are copied to host before `Compute` returns
//!   AND retained in the shadow cache for zero-copy downstream GPU consumption.
//! - Every shadow entry tracks a monotonic `generation` and exact `remaining_consumers` cluster
//!   count (including metadata-only consumers such as `Shape`). Consumed input tokens are released
//!   BEFORE installing new output shadows, and `generation` matching prevents an in-place aliased
//!   output shadow from ever being evicted by releasing its own input.
//! - Overlapping host writes distinguish full overwrite (evict without materializing) from partial
//!   overwrite (materialize untouched host bytes before evicting), and flush any older pending
//!   batch whose `borrowed_ranges` overlap the write target. Intra-partition WAR hazards between
//!   immediate host outputs and borrowed inputs force synchronous evaluation of all outputs before
//!   writing any host buffer.
//! - Bounded pipeline depth (`ONNXRUNTIME_EP_MLX_SHADOW_DEPTH`, default 2, clamped to `1..=64`)
//!   caps in-flight async batches. Disabled via `ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE=0|false|off|no`.
//! - Distinct streams submitted during a run are retained as RAII [`mlx::Stream`] handles; switching
//!   streams drains and synchronizes the previous stream first. `PendingBatch` / `pinned_inputs`
//!   are never dropped until `mlx::eval` / `mlx::synchronize` succeed; any sync failure pins
//!   unproven batches in a process-global quarantine (outliving session teardown) and permanently
//!   disables pipelining for the session.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::thread::ThreadId;

use crate::engine::{
    DeltaWrite, OutRef, Plan, dim_i32, prepare_ort_output_buffer, read_ctx_input_raw,
};
use crate::mlx::{self, Array, Stream, VectorArray};
use crate::sys::{mlx as mlxsys, ort};

pub(crate) const QUARANTINED_ERR: &str = "onnxruntime-mlx: shadow pipeline quarantined after device completion failure; \
     recreate the InferenceSession";

/// Minimum tensor size (bytes) eligible for shadow elision; tiny scalars/vectors stay eager.
const MIN_SHADOW_BYTES: usize = 256;

/// Default maximum number of pending async subgraph batches kept in flight simultaneously.
const DEFAULT_PIPELINE_DEPTH: usize = 2;

fn parse_env_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    !value.is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no")
    })
}

fn parse_depth_str(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|d| d.clamp(1, 64))
        .unwrap_or(DEFAULT_PIPELINE_DEPTH)
}

/// Returns whether the shadow pipeline is enabled by environment configuration (default: ON).
pub(crate) fn env_enabled() -> bool {
    parse_env_enabled(std::env::var_os("ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE").as_deref())
}

/// Configured pipeline depth (`ONNXRUNTIME_EP_MLX_SHADOW_DEPTH`, default 2, clamped to `1..=64`).
fn configured_depth() -> usize {
    parse_depth_str(
        std::env::var("ONNXRUNTIME_EP_MLX_SHADOW_DEPTH")
            .ok()
            .as_deref(),
    )
}

/// Only float activation tensors are shadowed; integer shape/index/mask tensors always stay on
/// host memory so CPU metadata reads (`raw_host`, `detect_seq_len`, etc.) never stall or miss.
#[inline]
pub(crate) fn is_shadow_float_dtype(onnx_dtype: ort::ONNXTensorElementDataType) -> bool {
    matches!(
        onnx_dtype,
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
            | ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16
            | ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
    )
}

#[inline]
pub(crate) fn shadow_eligible_bytes(
    onnx_dtype: ort::ONNXTensorElementDataType,
    byte_len: usize,
) -> bool {
    is_shadow_float_dtype(onnx_dtype) && byte_len >= MIN_SHADOW_BYTES
}

/// Compute exact storage byte length for an ONNX tensor shape and element dtype.
/// Returns `0` for empty tensors (`dim == 0`), or `1` as a safe minimum probe width if an
/// unrecognized dtype has a non-empty shape.
pub(crate) fn tensor_byte_len(shape: &[i64], dtype: ort::ONNXTensorElementDataType) -> usize {
    let Some(count) = shape.iter().try_fold(1usize, |acc, &d| {
        usize::try_from(d).ok().and_then(|dim| acc.checked_mul(dim))
    }) else {
        return 1;
    };
    if count == 0 {
        return 0;
    }
    onnx_runtime_ir::DataType::from_onnx(dtype as i32)
        .and_then(|dt| dt.checked_storage_bytes(count))
        .unwrap_or(1)
}

/// Compute exact storage byte length from an `i32` shape slice and ONNX element dtype.
pub(crate) fn tensor_byte_len_i32(shape: &[i32], dtype: ort::ONNXTensorElementDataType) -> usize {
    let Some(count) = shape.iter().try_fold(1usize, |acc, &d| {
        usize::try_from(d).ok().and_then(|dim| acc.checked_mul(dim))
    }) else {
        return 1;
    };
    if count == 0 {
        return 0;
    }
    onnx_runtime_ir::DataType::from_onnx(dtype as i32)
        .and_then(|dt| dt.checked_storage_bytes(count))
        .unwrap_or(1)
}

/// Boundary description of one compiled fused subgraph passed to [`ShadowPipeline::confirm_compiled`].
pub(crate) struct CompiledClusterBoundary<'a> {
    pub ctx_input_names: &'a HashMap<String, usize>,
    pub ctx_output_names: &'a HashMap<String, usize>,
    pub raw_node_count: usize,
}

/// Confirmed per-plan boundary classification returned by [`ShadowPipeline::confirm_compiled`].
#[derive(Default)]
pub(crate) struct PlanShadowBoundaries {
    pub graph_output_ctx_indices: HashSet<usize>,
    pub output_consumer_counts: HashMap<usize, usize>,
    pub shadow_consumer_input_indices: Vec<usize>,
}

/// Token identifying a specific shadowed activation version consumed by a subgraph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowToken {
    pub ptr: usize,
    pub generation: u64,
}

#[derive(Default)]
struct SessionMeta {
    /// Tentative root-graph proposal recorded by the latest `GetCapability`.
    proposed_all_claimed: bool,
    proposed_cluster_count: usize,
    proposed_total_nodes: usize,
    proposed_has_subgraphs: bool,
    proposed_root_outputs: HashSet<String>,
    proposed_consumer_cluster_counts: HashMap<String, usize>,
    /// Confirmed by `Compile` matching the proposal 1:1.
    compiled_confirmed: bool,
    compile_calls: usize,
    ineligible_locked: bool,
    eligible: bool,
}

struct ShadowEntry {
    ptr: usize,
    byte_len: usize,
    generation: u64,
    array: Array,
    shape: Vec<i32>,
    dtype: mlxsys::mlx_dtype,
    remaining_consumers: usize,
    /// Host ranges borrowed by the producer partition (only populated for retained owned wraps on
    /// the async path). If a later host write targets any overlapping range, this entry is
    /// evaluated and detached into an owned MLX array if its backing still aliases that range.
    borrowed_sources: Vec<(usize, usize)>,
}

/// Immediate host copy-out executed BEFORE `Compute` returns while `dst` is guaranteed live.
struct ImmediateCopyOut {
    dst: *mut c_void,
    byte_len: usize,
    shape: Vec<i64>,
    array: Array,
    delta: Option<DeltaWrite>,
}

struct PendingShadow {
    ptr: usize,
    byte_len: usize,
    array: Array,
    shape: Vec<i32>,
    dtype: mlxsys::mlx_dtype,
    consumers: usize,
}

/// Tentative root-graph partition proposal reported by `OrtEp::GetCapability`.
pub(crate) struct RootGraphProposal {
    pub(crate) all_claimed: bool,
    pub(crate) cluster_count: usize,
    pub(crate) total_nodes: usize,
    pub(crate) has_subgraphs: bool,
    pub(crate) root_outputs: HashSet<String>,
    pub(crate) consumer_cluster_counts: HashMap<String, usize>,
}

struct PendingBatch {
    eval_handles: VectorArray,
    #[expect(
        dead_code,
        reason = "keeps borrowed/copied input MLX arrays alive until GPU batch finishes"
    )]
    pinned_inputs: Vec<Array>,
    borrowed_ranges: Vec<(usize, usize)>,
}

// MLX C array/vector handles are only mutated under `ShadowPipeline::run` or during serialized
// evaluation on the owning thread.
unsafe impl Send for PendingBatch {}

/// Process-global quarantine for GPU batches whose completion could not be proven before error
/// or teardown. Retaining these outside session-owned `RunState` guarantees that destroying and
/// recreating an `InferenceSession` never frees Metal/MLX buffers that in-flight GPU commands may
/// still reference.
fn global_quarantine() -> &'static Mutex<Vec<PendingBatch>> {
    static QUARANTINED: OnceLock<Mutex<Vec<PendingBatch>>> = OnceLock::new();
    QUARANTINED.get_or_init(|| Mutex::new(Vec::new()))
}

/// Synchronize `stream` after a failed `mlx::eval` / `mlx_async_eval` when no `ShadowPipeline`
/// instance owns the run. If synchronization fails, retain the unproven handles in the process
/// quarantine so in-flight GPU work never reads freed storage, and return `false`.
pub(crate) fn sync_or_quarantine_unowned_eval(
    stream: mlxsys::mlx_stream,
    eval_handles: VectorArray,
    pinned_inputs: Vec<Array>,
    borrowed_ranges: Vec<(usize, usize)>,
) -> bool {
    let batch = PendingBatch {
        eval_handles,
        pinned_inputs,
        borrowed_ranges,
    };
    if mlx::synchronize(stream).is_err() {
        global_quarantine()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(batch);
        false
    } else {
        drop(batch);
        true
    }
}

pub(crate) fn check_unowned_sync_streams(
    stream: mlxsys::mlx_stream,
    sync_ok: bool,
    unowned_count: usize,
    context: &str,
) -> Result<(), String> {
    if unowned_count == 0 {
        return Ok(());
    }
    let cpu_stream = Stream::new_default_cpu();
    let gpu_stream = Stream::new_default_gpu();
    let cpu_ok = mlx::stream_equal(stream, cpu_stream.as_raw())
        || mlx::synchronize(cpu_stream.as_raw()).is_ok();
    let gpu_ok = mlx::stream_equal(stream, gpu_stream.as_raw())
        || mlx::synchronize(gpu_stream.as_raw()).is_ok();
    if !sync_ok || !cpu_ok || !gpu_ok {
        return Err(format!(
            "onnxruntime-ep-mlx: fatal: failed to synchronize MLX streams after {context} error \
             while {unowned_count} caller-owned input buffer(s) were bound; aborting to prevent GPU \
             use-after-free on caller memory"
        ));
    }
    Ok(())
}

/// When a failed MLX evaluation borrowed caller-owned ORT buffers (`unowned`, created via
/// `Array::from_data_managed`), returning `Err` to ORT would allow ORT to free or reuse that
/// caller memory immediately. Because quarantine cannot extend the lifetime of caller-owned
/// buffers, prove that `stream` and the default CPU/GPU streams have synchronized before
/// dropping `unowned`; if synchronization cannot be proven, abort rather than risking a GPU
/// use-after-free on caller memory.
pub(crate) fn verify_unowned_sync_or_abort(
    stream: mlxsys::mlx_stream,
    sync_ok: bool,
    unowned: &[Array],
    context: &str,
) {
    if let Err(fatal) = check_unowned_sync_streams(stream, sync_ok, unowned.len(), context) {
        eprintln!("{fatal}");
        std::process::abort();
    }
}

fn finalize_failed_contiguous_eval(
    array: &Array,
    contig: Array,
    stream: mlxsys::mlx_stream,
    retain_source_on_quarantine: bool,
    v: VectorArray,
    sync_or_quarantine: impl FnOnce(mlxsys::mlx_stream, VectorArray, Vec<Array>) -> bool,
) -> Result<(), String> {
    let mut pinned = vec![contig];
    let retained_source = retain_source_on_quarantine
        && match array.retained() {
            Ok(src_retained) => {
                pinned.push(src_retained);
                true
            }
            Err(_) => false,
        };
    let sync_ok = sync_or_quarantine(stream, v, pinned);
    if !retained_source {
        check_unowned_sync_streams(stream, sync_ok, 1, "ensure_row_contiguous_array")?;
    }
    Ok(())
}

/// If `array` is already row-contiguous (or empty), returns `Ok(None)` at zero allocation cost.
/// Otherwise materializes a fresh evaluated C/row-contiguous copy on `preferred_stream` (or CPU
/// for `float64`) so raw byte copy-out / writeback paths never read strided, transposed, or
/// 0-stride broadcast views as flat memory.
///
/// `retain_source_on_quarantine` should only be `true` when `array` is guaranteed to own or
/// refcount-retain its backing storage (e.g. shadow entries or active-shadowed outputs); when
/// `false`, `array` remains alive on the caller's stack across `mlx::synchronize` without entering
/// `GLOBAL_QUARANTINE` if sync fails, and an unproven synchronization aborts rather than releasing
/// potentially caller-owned memory while GPU work may still read it.
pub(crate) fn ensure_row_contiguous_array(
    array: &Array,
    preferred_stream: Option<mlxsys::mlx_stream>,
    shadow: Option<&ShadowPipeline>,
    retain_source_on_quarantine: bool,
) -> Result<Option<Array>, String> {
    if array.size() == 0 || array.itemsize() == 0 || array.is_row_contiguous() {
        return Ok(None);
    }
    let owned_fallback;
    let stream = if array.dtype() == mlxsys::mlx_dtype__MLX_FLOAT64 {
        owned_fallback = Stream::new_default_cpu();
        owned_fallback.as_raw()
    } else if let Some(s) = preferred_stream {
        s
    } else {
        owned_fallback = Stream::new_default_gpu();
        owned_fallback.as_raw()
    };
    let contig = array.to_row_contiguous(stream)?;
    let mut v = VectorArray::new();
    v.append(contig.as_raw());
    if let Err(err) = mlx::eval(&v) {
        if let Err(fatal) = finalize_failed_contiguous_eval(
            array,
            contig,
            stream,
            retain_source_on_quarantine,
            v,
            |s, handles, pinned| {
                if let Some(shadow) = shadow {
                    shadow.sync_or_quarantine_failed_eval(s, handles, pinned, Vec::new())
                } else {
                    sync_or_quarantine_unowned_eval(s, handles, pinned, Vec::new())
                }
            },
        ) {
            eprintln!("{fatal}");
            std::process::abort();
        }
        return Err(err);
    }
    Ok(Some(contig))
}

struct RunState {
    /// Number of `Session::Run` invocations currently between `OnRunStart` and `OnRunEnd`.
    active_runs: usize,
    /// Thread that owns the currently active pipelined run (set only when `active_runs` goes 0->1).
    owner_thread: Option<ThreadId>,
    /// True while shadowing is active for `owner_thread`.
    active: bool,
    /// True after an unrecoverable GPU completion/synchronization failure; unproven batches remain
    /// pinned in `global_quarantine()` rather than being freed while GPU commands may read them.
    quarantined: bool,
    max_depth: usize,
    next_generation: u64,
    entries: HashMap<usize, ShadowEntry>,
    pending_batches: VecDeque<PendingBatch>,
    active_streams: Vec<Stream>,
    last_stream_idx: Option<usize>,
}

unsafe impl Send for RunState {}

impl Default for RunState {
    fn default() -> Self {
        Self {
            active_runs: 0,
            owner_thread: None,
            active: false,
            quarantined: false,
            max_depth: DEFAULT_PIPELINE_DEPTH,
            next_generation: 1,
            entries: HashMap::new(),
            pending_batches: VecDeque::new(),
            active_streams: Vec::new(),
            last_stream_idx: None,
        }
    }
}

pub(crate) struct ComputeGuard<'a> {
    pipeline: &'a ShadowPipeline,
    _guard: MutexGuard<'a, ()>,
}

impl Drop for ComputeGuard<'_> {
    fn drop(&mut self) {
        // Clear holder BEFORE `_guard` drops (`Drop::drop` runs before field drops).
        *self
            .pipeline
            .compute_holder
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }
}

pub(crate) struct ShadowPipeline {
    meta: Mutex<SessionMeta>,
    run: Mutex<RunState>,
    /// True only while cross-subgraph shadowing is confirmed eligible (and not yet demoted).
    /// Gates `compute_lock` so non-shadowed / `ORT_PARALLEL` sessions incur zero lock contention.
    compute_serialize: AtomicBool,
    compute_lock: Mutex<()>,
    /// Thread currently holding `compute_lock` (if any), preventing self-deadlock on re-entrant
    /// `OnRunStart`/`OnRunEnd`/`Compute` callbacks on the same thread.
    compute_holder: Mutex<Option<ThreadId>>,
    #[cfg(test)]
    compute_lock_waiters: std::sync::atomic::AtomicUsize,
}

impl Drop for ShadowPipeline {
    fn drop(&mut self) {
        let (batches, streams) = {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            run.active = false;
            run.owner_thread = None;
            run.entries.clear();
            run.last_stream_idx = None;
            (
                run.pending_batches.drain(..).collect::<Vec<_>>(),
                std::mem::take(&mut run.active_streams),
            )
        };
        if !batches.is_empty() || !streams.is_empty() {
            let _ = self.drain_and_sync_all_or_quarantine(batches, streams);
        }
    }
}

impl Default for ShadowPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadowPipeline {
    pub(crate) fn new() -> Self {
        Self {
            meta: Mutex::new(SessionMeta::default()),
            run: Mutex::new(RunState::default()),
            compute_serialize: AtomicBool::new(false),
            compute_lock: Mutex::new(()),
            compute_holder: Mutex::new(None),
            #[cfg(test)]
            compute_lock_waiters: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn compute_lock_waiters(&self) -> usize {
        self.compute_lock_waiters.load(Ordering::Acquire)
    }

    /// Returns true while this session is still eligible to execute (or is executing) a shadowed
    /// run. Monotonically non-increasing after `Compile`: once `false`, the session can never
    /// activate shadow pipelining again.
    #[inline]
    pub(crate) fn may_shadow(&self) -> bool {
        self.compute_serialize.load(Ordering::Acquire)
    }

    /// Acquire the session-wide shadow serialization guard ONLY while shadowing is eligible.
    /// Returns `None` immediately (single atomic load) when disabled, single-cluster, or demoted,
    /// or when the calling thread already owns `compute_lock` (re-entrant callback).
    pub(crate) fn enter_compute_guard(&self) -> Option<ComputeGuard<'_>> {
        if !self.compute_serialize.load(Ordering::Acquire) {
            return None;
        }
        let current = std::thread::current().id();
        {
            let holder = self
                .compute_holder
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *holder == Some(current) {
                return None;
            }
        }
        #[cfg(test)]
        self.compute_lock_waiters.fetch_add(1, Ordering::Release);
        let guard = self.compute_lock.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(test)]
        self.compute_lock_waiters.fetch_sub(1, Ordering::Release);
        if !self.compute_serialize.load(Ordering::Acquire) {
            return None;
        }
        *self
            .compute_holder
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(current);
        Some(ComputeGuard {
            pipeline: self,
            _guard: guard,
        })
    }

    /// Returns true once any unrecoverable GPU completion/synchronization failure quarantined
    /// this session's shadow pipeline.
    #[inline]
    pub(crate) fn is_quarantined(&self) -> bool {
        self.run
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .quarantined
    }

    /// Record a tentative root-graph partitioning proposal from `OrtEp::GetCapability`.
    /// Shadow pipelining remains inactive until [`Self::confirm_compiled`] verifies that ORT
    /// accepted and compiled the proposed partitions verbatim.
    pub(crate) fn record_root_graph(&self, proposal: RootGraphProposal) {
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        meta.proposed_all_claimed = proposal.all_claimed;
        meta.proposed_cluster_count = proposal.cluster_count;
        meta.proposed_total_nodes = proposal.total_nodes;
        meta.proposed_has_subgraphs = proposal.has_subgraphs;
        meta.proposed_root_outputs = proposal.root_outputs;
        meta.proposed_consumer_cluster_counts = proposal.consumer_cluster_counts;
        meta.compiled_confirmed = false;
        meta.eligible = false;
    }

    /// Confirm that `OrtEp::Compile` compiled the exact proposed root-graph partition set without
    /// dropped clusters, inserted fallback/copy nodes, CPU-stream plans, or control-flow subgraphs.
    /// Returns confirmed per-plan boundary metadata (empty sets when confirmation fails).
    pub(crate) fn confirm_compiled(
        &self,
        compiled_clusters: &[CompiledClusterBoundary<'_>],
        any_disqualifying_plan: bool,
    ) -> Vec<PlanShadowBoundaries> {
        self.confirm_compiled_with_device_tensors(
            compiled_clusters,
            any_disqualifying_plan,
            crate::device::enabled(),
        )
    }

    fn confirm_compiled_with_device_tensors(
        &self,
        compiled_clusters: &[CompiledClusterBoundary<'_>],
        any_disqualifying_plan: bool,
        device_tensors_enabled: bool,
    ) -> Vec<PlanShadowBoundaries> {
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        meta.compile_calls = meta.compile_calls.saturating_add(1);
        if meta.compile_calls > 1 || device_tensors_enabled {
            // Multiple Compile passes (e.g., nested subgraphs or partial re-compilation) or
            // device-tensor mode (where outputs must be published via `device::assign` rather
            // than host pointers) permanently disable host-buffer shadow pipelining.
            self.compute_serialize.store(false, Ordering::Release);
            meta.ineligible_locked = true;
            meta.compiled_confirmed = false;
            meta.eligible = false;
            return (0..compiled_clusters.len())
                .map(|_| PlanShadowBoundaries::default())
                .collect();
        }
        let total_compiled_nodes: usize = compiled_clusters.iter().map(|c| c.raw_node_count).sum();

        // Compute actual producer/consumer topology directly from the compiled fused subgraphs.
        let mut producer_cluster: HashMap<&str, usize> = HashMap::new();
        for (cid, cluster) in compiled_clusters.iter().enumerate() {
            for name in cluster.ctx_output_names.keys() {
                producer_cluster.insert(name.as_str(), cid);
            }
        }
        let mut actual_consumers: HashMap<String, HashSet<usize>> = HashMap::new();
        for (cid, cluster) in compiled_clusters.iter().enumerate() {
            for name in cluster.ctx_input_names.keys() {
                if let Some(&pc) = producer_cluster.get(name.as_str())
                    && pc != cid
                {
                    actual_consumers
                        .entry(name.clone())
                        .or_default()
                        .insert(cid);
                }
            }
        }
        let actual_consumer_counts: HashMap<String, usize> = actual_consumers
            .into_iter()
            .map(|(name, set)| (name, set.len()))
            .collect();

        let consumers_match = actual_consumer_counts == meta.proposed_consumer_cluster_counts;
        let confirmed = !meta.ineligible_locked
            && env_enabled()
            && !any_disqualifying_plan
            && meta.proposed_all_claimed
            && !meta.proposed_has_subgraphs
            && compiled_clusters.len() == meta.proposed_cluster_count
            && compiled_clusters.len() > 1
            && total_compiled_nodes == meta.proposed_total_nodes
            && consumers_match;

        meta.compiled_confirmed = confirmed;
        meta.eligible = confirmed;
        if !confirmed {
            meta.ineligible_locked = true;
        }
        self.compute_serialize.store(confirmed, Ordering::Release);
        if !confirmed {
            return (0..compiled_clusters.len())
                .map(|_| PlanShadowBoundaries::default())
                .collect();
        }

        compiled_clusters
            .iter()
            .enumerate()
            .map(|(cid, cluster)| {
                let graph_output_ctx_indices: HashSet<usize> = cluster
                    .ctx_output_names
                    .iter()
                    .filter_map(|(name, &idx)| {
                        meta.proposed_root_outputs.contains(name).then_some(idx)
                    })
                    .collect();
                let output_consumer_counts: HashMap<usize, usize> = cluster
                    .ctx_output_names
                    .iter()
                    .filter_map(|(name, &idx)| {
                        actual_consumer_counts
                            .get(name)
                            .copied()
                            .filter(|&count| count > 0)
                            .map(|count| (idx, count))
                    })
                    .collect();
                let mut shadow_consumer_input_indices: Vec<usize> = cluster
                    .ctx_input_names
                    .iter()
                    .filter_map(|(name, &idx)| {
                        producer_cluster
                            .get(name.as_str())
                            .is_some_and(|&pc| pc != cid)
                            .then_some(idx)
                    })
                    .collect();
                shadow_consumer_input_indices.sort_unstable();
                PlanShadowBoundaries {
                    graph_output_ctx_indices,
                    output_consumer_counts,
                    shadow_consumer_input_indices,
                }
            })
            .collect()
    }

    /// Permanently disable shadow pipelining for this session (e.g. control-flow body subgraphs,
    /// CPU-stream fp64 plans, host step-scoped resource APIs, or parallel/failed-sync fallback).
    pub(crate) fn mark_ineligible(&self) {
        self.compute_serialize.store(false, Ordering::Release);
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        meta.ineligible_locked = true;
        meta.compiled_confirmed = false;
        meta.eligible = false;
    }

    /// Permanently disable future shadow-pipelined runs without releasing `compute_serialize`
    /// while an owner thread still holds live shadow state awaiting its `OnRunEnd`.
    fn lock_future_runs_ineligible(&self) {
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        meta.ineligible_locked = true;
        meta.compiled_confirmed = false;
        meta.eligible = false;
    }

    /// Called by `OrtEp::OnRunStart`. Activates shadowing for the first active run on the calling
    /// thread when confirmed eligible. Concurrent or re-entrant `Session::Run` calls while a
    /// shadowed run is active are rejected without incrementing `active_runs` (ORT only invokes
    /// `OnRunEnd` for EPs whose `OnRunStart` returned OK) and without mutating the active run's
    /// entries, pending GPU batches, or thread-local MLX streams.
    pub(crate) fn on_run_start(&self) -> Result<(), String> {
        self.on_run_start_with_flags(env_enabled(), crate::device::enabled())
    }

    #[cfg(test)]
    pub(crate) fn start_shadow_run_for_test(&self) -> Result<(), String> {
        self.on_run_start_with_flags(true, false)
    }

    fn on_run_start_with_flags(
        &self,
        shadow_env_enabled: bool,
        device_tensors_enabled: bool,
    ) -> Result<(), String> {
        let current = std::thread::current().id();
        // Reject re-entrant `OnRunStart` while this thread holds `compute_lock`, plus quarantined
        // or active-shadowed concurrent/re-entrant runs before taking `compute_lock` so callbacks
        // never self-deadlock and concurrent callers fail fast instead of blocking.
        if *self
            .compute_holder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            == Some(current)
        {
            return Err(
                "MLX: concurrent or re-entrant Session::Run is not supported while a shadowed Compute is executing on this thread (disable with ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE=0)"
                    .into(),
            );
        }
        {
            let run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.quarantined {
                return Err(QUARANTINED_ERR.into());
            }
            if run.active_runs > 0 && run.active {
                return Err(
                    "MLX: concurrent or re-entrant Session::Run is not supported while shadow pipelining is active (disable with ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE=0)"
                        .into(),
                );
            }
        }
        let _gate = self.enter_compute_guard();
        let (eligible, compiled) = {
            let meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
            let eligible = !meta.ineligible_locked
                && meta.compiled_confirmed
                && meta.eligible
                && !device_tensors_enabled
                && shadow_env_enabled;
            (eligible, meta.compile_calls > 0)
        };
        let mut lock_ineligible = false;
        {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.quarantined {
                return Err(QUARANTINED_ERR.into());
            }
            if run.active_runs > 0 && run.active {
                return Err(
                    "MLX: concurrent or re-entrant Session::Run is not supported while shadow pipelining is active (disable with ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE=0)"
                        .into(),
                );
            }
            run.active_runs = run.active_runs.saturating_add(1);
            if run.active_runs == 1 {
                if eligible {
                    run.entries.clear();
                    run.pending_batches.clear();
                    run.active_streams.clear();
                    run.last_stream_idx = None;
                    run.max_depth = configured_depth();
                    run.owner_thread = Some(current);
                    run.active = true;
                } else {
                    run.active = false;
                    run.owner_thread = None;
                    lock_ineligible = compiled;
                }
            }
        }
        // Permanently lock out future shadowing once a compiled session runs unshadowed so cached
        // unowned initializer arrays from that run can never enter a later shadowed/quarantined
        // GPU batch if `ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE` is toggled back on.
        if lock_ineligible {
            self.mark_ineligible();
        }
        Ok(())
    }

    /// Verify that `Compute` is running on the same thread as `OnRunStart`. If ORT dispatched the
    /// first `Compute` of a run onto a worker thread before any shadow state or GPU stream was
    /// created on `owner_thread`, cleanly demote and permanently disable pipelining. If live
    /// shadow state or pending GPU work already exists on `owner_thread`, fail cleanly without
    /// touching `owner_thread`'s thread-local MLX streams so `owner_thread`'s `OnRunEnd` drains
    /// them safely.
    pub(crate) fn ensure_thread_or_demote(&self) -> Result<bool, String> {
        let current = std::thread::current().id();
        let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        if run.quarantined {
            return Err(QUARANTINED_ERR.into());
        }
        if !run.active {
            return Ok(false);
        }
        if run.owner_thread == Some(current) {
            return Ok(true);
        }
        if run.entries.is_empty() && run.pending_batches.is_empty() && run.active_streams.is_empty()
        {
            run.active = false;
            run.owner_thread = None;
            run.last_stream_idx = None;
            drop(run);
            self.mark_ineligible();
            return Ok(false);
        }
        drop(run);
        self.lock_future_runs_ineligible();
        Err(
            "MLX: Compute called on a different thread than OnRunStart while shadow pipeline state is live (disable with ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE=0)"
                .into(),
        )
    }

    /// Returns true while a pipelined `Session::Run` is currently active on the calling thread.
    #[inline]
    pub(crate) fn is_run_active(&self) -> bool {
        let current = std::thread::current().id();
        let run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        run.active && !run.quarantined && run.owner_thread == Some(current)
    }

    /// Look up a shadowed GPU activation by exact ORT host buffer pointer, byte length, shape,
    /// and MLX dtype. Returns `(retained_array, ShadowToken)` on hit.
    pub(crate) fn lookup(
        &self,
        ptr: usize,
        byte_len: usize,
        expected_shape: &[i32],
        expected_dtype: mlxsys::mlx_dtype,
    ) -> Result<Option<(Array, ShadowToken)>, String> {
        let current = std::thread::current().id();
        let run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        if run.quarantined {
            return Err(QUARANTINED_ERR.into());
        }
        if ptr == 0 || byte_len == 0 || !run.active || run.owner_thread != Some(current) {
            return Ok(None);
        }
        let Some(entry) = run.entries.get(&ptr) else {
            return Ok(None);
        };
        if entry.byte_len != byte_len
            || entry.dtype != expected_dtype
            || entry.shape.as_slice() != expected_shape
        {
            return Ok(None);
        }
        let token = ShadowToken {
            ptr,
            generation: entry.generation,
        };
        entry.array.retained().map(|arr| Some((arr, token)))
    }

    /// Peek the current [`ShadowToken`] at `ptr`, if any (used to release metadata-only consumers
    /// such as `Shape` that never called [`Self::lookup`]).
    pub(crate) fn token_at(&self, ptr: usize) -> Option<ShadowToken> {
        if ptr == 0 {
            return None;
        }
        let current = std::thread::current().id();
        let run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        if !run.active || run.quarantined || run.owner_thread != Some(current) {
            return None;
        }
        run.entries.get(&ptr).map(|e| ShadowToken {
            ptr,
            generation: e.generation,
        })
    }

    /// Register a GPU shadow array keyed by its ORT host buffer address and byte extent.
    /// Flushes any older pending batches with overlapping borrowed input ranges, drops fully-
    /// covered overlapping shadows, and materializes any partially-overlapping older shadow entry
    /// so untouched host bytes remain valid.
    #[cfg(test)]
    pub(crate) fn put_shadow(
        &self,
        ptr: usize,
        byte_len: usize,
        array: Array,
        shape: Vec<i32>,
        dtype: mlxsys::mlx_dtype,
        remaining_consumers: usize,
    ) -> Result<(), String> {
        self.put_shadow_with_sources(
            ptr,
            byte_len,
            array,
            shape,
            dtype,
            remaining_consumers,
            Vec::new(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "explicit address, metadata, array, and retained borrowed-source ranges"
    )]
    pub(crate) fn put_shadow_with_sources(
        &self,
        ptr: usize,
        byte_len: usize,
        array: Array,
        shape: Vec<i32>,
        dtype: mlxsys::mlx_dtype,
        remaining_consumers: usize,
        borrowed_sources: Vec<(usize, usize)>,
    ) -> Result<(), String> {
        let current = std::thread::current().id();
        let (partial_overlaps, to_drain) = {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.quarantined {
                return Err(QUARANTINED_ERR.into());
            }
            if ptr == 0
                || byte_len == 0
                || remaining_consumers == 0
                || !run.active
                || run.owner_thread != Some(current)
            {
                return Ok(());
            }
            let partials =
                extract_overlapping_entries_locked(&mut run.entries, ptr, byte_len, false);
            let drain = take_overlapping_batches_locked(&mut run.pending_batches, ptr, byte_len);
            (partials, drain)
        };
        // Flush overlapping older batches and materialize partially-overlapping entries BEFORE
        // installing the new shadow entry.
        self.drain_batches_or_quarantine(to_drain)?;
        for partial in &partial_overlaps {
            self.detach_borrowed_aliases(partial.ptr, partial.byte_len)?;
        }
        self.materialize_entries_or_quarantine(partial_overlaps)?;

        let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        if run.quarantined {
            return Err(QUARANTINED_ERR.into());
        }
        if !run.active || run.owner_thread != Some(current) {
            return Ok(());
        }
        let generation = run.next_generation;
        run.next_generation = run.next_generation.wrapping_add(1).max(1);
        run.entries.insert(
            ptr,
            ShadowEntry {
                ptr,
                byte_len,
                generation,
                array,
                shape,
                dtype,
                remaining_consumers,
                borrowed_sources,
            },
        );
        Ok(())
    }

    /// Before a synchronous host write to `[ptr, ptr + byte_len)`:
    /// - Flushes any older pending batch whose `borrowed_ranges` overlap `[ptr, ptr + byte_len)`.
    /// - Drops any existing shadow entry completely covered by `[ptr, ptr + byte_len)`.
    /// - Materializes any partially-overlapping shadow entry to its host buffer before evicting it
    ///   so untouched bytes outside `[ptr, ptr + byte_len)` survive the partial overwrite.
    /// - Detaches any surviving shadow entry whose evaluated backing aliases `[ptr, ptr + byte_len)`.
    pub(crate) fn invalidate_overlap(&self, ptr: usize, byte_len: usize) -> Result<(), String> {
        let current = std::thread::current().id();
        let (partial_overlaps, to_drain) = {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.quarantined {
                return Err(QUARANTINED_ERR.into());
            }
            if ptr == 0 || byte_len == 0 || !run.active || run.owner_thread != Some(current) {
                return Ok(());
            }
            let partials =
                extract_overlapping_entries_locked(&mut run.entries, ptr, byte_len, false);
            let drain = take_overlapping_batches_locked(&mut run.pending_batches, ptr, byte_len);
            (partials, drain)
        };
        self.drain_batches_or_quarantine(to_drain)?;
        self.detach_borrowed_aliases(ptr, byte_len)?;
        for partial in &partial_overlaps {
            self.detach_borrowed_aliases(partial.ptr, partial.byte_len)?;
        }
        self.materialize_entries_or_quarantine(partial_overlaps)?;
        Ok(())
    }

    /// Decrement `remaining_consumers` once per unique [`ShadowToken`] consumed by a subgraph;
    /// only matches entries with the exact same `generation`, preventing an in-place aliased
    /// replacement shadow at the same address from ever being evicted.
    pub(crate) fn release_consumed(&self, tokens: &[ShadowToken]) {
        if tokens.is_empty() {
            return;
        }
        let current = std::thread::current().id();
        let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        if !run.active || run.quarantined || run.owner_thread != Some(current) {
            return;
        }
        release_consumed_locked(&mut run.entries, tokens);
    }

    /// Materialize EVERY shadow entry overlapping `[ptr, ptr + byte_len)` to its ORT host buffer
    /// and flush any older pending batch whose borrowed ranges overlap `[ptr, ptr + byte_len)`
    /// (so host readers like `raw_host`, `boundary_shape_specialization_key`, or sub-slice views
    /// always observe valid host bytes).
    pub(crate) fn materialize_if_present(&self, ptr: usize, byte_len: usize) -> Result<(), String> {
        let current = std::thread::current().id();
        let (entries, to_drain) = {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.quarantined {
                return Err(QUARANTINED_ERR.into());
            }
            if ptr == 0 || byte_len == 0 || !run.active || run.owner_thread != Some(current) {
                return Ok(());
            }
            let entries = extract_overlapping_entries_locked(&mut run.entries, ptr, byte_len, true);
            let mut drain =
                take_overlapping_batches_locked(&mut run.pending_batches, ptr, byte_len);
            for e in &entries {
                drain.extend(take_overlapping_batches_locked(
                    &mut run.pending_batches,
                    e.ptr,
                    e.byte_len,
                ));
            }
            (entries, drain)
        };
        self.drain_batches_or_quarantine(to_drain)?;
        self.detach_borrowed_aliases(ptr, byte_len)?;
        for e in &entries {
            self.detach_borrowed_aliases(e.ptr, e.byte_len)?;
        }
        self.materialize_entries_or_quarantine(entries)?;
        Ok(())
    }

    /// Ensure no surviving shadow entry retains a view over `[ptr, ptr + byte_len)` before a host
    /// write mutates that range. Only runs work when an async shadow entry recorded a retained
    /// `borrowed_sources` range overlapping `[ptr, ptr + byte_len)`.
    fn detach_borrowed_aliases(&self, ptr: usize, byte_len: usize) -> Result<(), String> {
        let current = std::thread::current().id();
        let (candidates, to_drain) = {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.quarantined {
                return Err(QUARANTINED_ERR.into());
            }
            if ptr == 0 || byte_len == 0 || !run.active || run.owner_thread != Some(current) {
                return Ok(());
            }
            let keys: Vec<usize> = run
                .entries
                .iter()
                .filter_map(|(&k, e)| {
                    e.borrowed_sources
                        .iter()
                        .any(|&(b_ptr, b_len)| ranges_overlap(ptr, byte_len, b_ptr, b_len))
                        .then_some(k)
                })
                .collect();
            if keys.is_empty() {
                return Ok(());
            }
            let mut extracted = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(entry) = run.entries.remove(&k) {
                    extracted.push(entry);
                }
            }
            let drain = take_overlapping_batches_locked(&mut run.pending_batches, ptr, byte_len);
            (extracted, drain)
        };
        self.drain_batches_or_quarantine(to_drain)?;
        let mut reinserts = Vec::with_capacity(candidates.len());
        for mut entry in candidates {
            let mut v = VectorArray::new();
            v.append(entry.array.as_raw());
            if let Err(err) = mlx::eval(&v) {
                self.quarantine_batches(vec![PendingBatch {
                    eval_handles: v,
                    pinned_inputs: vec![entry.array],
                    borrowed_ranges: Vec::new(),
                }]);
                return Err(err);
            }
            if let Some(contig) = self.ensure_row_contiguous_or_quarantine(&entry.array, None)? {
                // `mlx_contiguous(allow_col_major=false)` allocates a fresh owned row-contiguous
                // buffer, detaching even 0-stride broadcasts, transposes, or negative-stride views.
                entry.array = contig;
                entry.borrowed_sources.clear();
            } else {
                let arr_ptr = entry.array.data_bytes() as usize;
                if arr_ptr != 0 && ranges_overlap(arr_ptr, entry.byte_len.max(1), ptr, byte_len) {
                    entry.array =
                        Array::from_data(arr_ptr as *const c_void, &entry.shape, entry.dtype);
                    entry.borrowed_sources.clear();
                } else {
                    entry
                        .borrowed_sources
                        .retain(|&(b_ptr, b_len)| !ranges_overlap(ptr, byte_len, b_ptr, b_len));
                }
            }
            reinserts.push(entry);
        }
        let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        if run.quarantined {
            return Err(QUARANTINED_ERR.into());
        }
        if !run.active || run.owner_thread != Some(current) {
            return Ok(());
        }
        for entry in reinserts {
            run.entries.entry(entry.ptr).or_insert(entry);
        }
        Ok(())
    }

    /// Ensure `stream` is retained in `run.active_streams` BEFORE calling `mlx::async_eval`,
    /// so `Stream::retained` cannot fail after GPU work is already submitted.
    fn ensure_stream_retained(&self, stream: mlxsys::mlx_stream) -> Result<(), String> {
        let current = std::thread::current().id();
        let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        if run.quarantined {
            return Err(QUARANTINED_ERR.into());
        }
        if !run.active || run.owner_thread != Some(current) {
            return Ok(());
        }
        if !run
            .active_streams
            .iter()
            .any(|existing| mlx::stream_equal(existing.as_raw(), stream))
        {
            let retained = Stream::retained(stream)?;
            run.active_streams.push(retained);
        }
        Ok(())
    }

    /// If `stream` differs from the previously active stream in this run, drain all pending
    /// batches and synchronize the prior stream so cross-stream reads observe strict ordering.
    pub(crate) fn drain_if_switching_stream(
        &self,
        stream: mlxsys::mlx_stream,
    ) -> Result<(), String> {
        let current = std::thread::current().id();
        let cross_stream_drain = {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.quarantined {
                return Err(QUARANTINED_ERR.into());
            }
            if !run.active || run.owner_thread != Some(current) {
                return Ok(());
            }
            if let Some(prev_idx) = run.last_stream_idx
                && !mlx::stream_equal(run.active_streams[prev_idx].as_raw(), stream)
            {
                let prev = Stream::retained(run.active_streams[prev_idx].as_raw())?;
                let batches: Vec<PendingBatch> = run.pending_batches.drain(..).collect();
                Some((prev, batches))
            } else {
                None
            }
        };
        if let Some((prev_stream, batches)) = cross_stream_drain {
            self.drain_and_sync_stream_or_quarantine(&prev_stream, batches)?;
        }
        Ok(())
    }

    /// Submit `eval_handles` asynchronously on `stream` and enqueue the resulting batch under the
    /// bounded pipeline depth.
    pub(crate) fn submit_async_batch(
        &self,
        stream: mlxsys::mlx_stream,
        eval_handles: VectorArray,
        pinned_inputs: Vec<Array>,
        borrowed_ranges: Vec<(usize, usize)>,
    ) -> Result<(), String> {
        self.drain_if_switching_stream(stream)?;
        self.ensure_stream_retained(stream)?;
        if let Err(err) = mlx::async_eval(&eval_handles) {
            self.sync_or_quarantine_batch(
                stream,
                PendingBatch {
                    eval_handles,
                    pinned_inputs,
                    borrowed_ranges,
                },
            );
            return Err(err);
        }
        self.record_submitted_batch(stream, eval_handles, pinned_inputs, borrowed_ranges)
    }

    /// Record an already-`async_eval`'d batch on `stream` and drain oldest batches when the
    /// configured pipeline depth is exceeded.
    fn record_submitted_batch(
        &self,
        stream: mlxsys::mlx_stream,
        eval_handles: VectorArray,
        pinned_inputs: Vec<Array>,
        borrowed_ranges: Vec<(usize, usize)>,
    ) -> Result<(), String> {
        let current = std::thread::current().id();
        let to_drain = {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.quarantined {
                drop(run);
                self.sync_or_quarantine_batch(
                    stream,
                    PendingBatch {
                        eval_handles,
                        pinned_inputs,
                        borrowed_ranges,
                    },
                );
                return Err(QUARANTINED_ERR.into());
            }
            if !run.active || run.owner_thread != Some(current) {
                drop(run);
                return self.drain_batches_or_quarantine(vec![PendingBatch {
                    eval_handles,
                    pinned_inputs,
                    borrowed_ranges,
                }]);
            }
            let stream_idx = match run
                .active_streams
                .iter()
                .position(|existing| mlx::stream_equal(existing.as_raw(), stream))
            {
                Some(idx) => idx,
                None => match Stream::retained(stream) {
                    Ok(retained) => {
                        run.active_streams.push(retained);
                        run.active_streams.len() - 1
                    }
                    Err(err) => {
                        drop(run);
                        self.sync_or_quarantine_batch(
                            stream,
                            PendingBatch {
                                eval_handles,
                                pinned_inputs,
                                borrowed_ranges,
                            },
                        );
                        return Err(err);
                    }
                },
            };
            run.last_stream_idx = Some(stream_idx);
            run.pending_batches.push_back(PendingBatch {
                eval_handles,
                pinned_inputs,
                borrowed_ranges,
            });
            let mut drain = Vec::new();
            while run.pending_batches.len() > run.max_depth {
                if let Some(oldest) = run.pending_batches.pop_front() {
                    drain.push(oldest);
                }
            }
            drain
        };
        self.drain_batches_or_quarantine(to_drain)
    }

    /// Called by `OrtEp::OnRunEnd`. Drains every pending batch, synchronizes every active stream,
    /// and resets transient run state. Retains batches in quarantine if any `eval` or `synchronize`
    /// fails so GPU DMA never reads freed host storage.
    pub(crate) fn on_run_end(&self) -> Result<(), String> {
        let current = std::thread::current().id();
        // A re-entrant `OnRunEnd` on the same thread while `Compute` still holds `compute_lock`
        // must fail cleanly without destroying live run state, entries, or pending GPU batches so
        // the executing `Compute` and its real outer `OnRunEnd` complete safely.
        if *self
            .compute_holder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            == Some(current)
        {
            return Err(
                "MLX: re-entrant OnRunEnd called while a shadowed Compute is still executing on this thread"
                    .into(),
            );
        }
        let _gate = self.enter_compute_guard();
        enum EndAction {
            Normal {
                taken: Option<(Vec<PendingBatch>, Vec<Stream>)>,
                release_serialize: bool,
            },
            ForeignActive {
                batches: Vec<PendingBatch>,
                streams: Vec<Stream>,
                no_active_runs: bool,
            },
        }
        let action = {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.quarantined {
                run.active_runs = run.active_runs.saturating_sub(1);
                return Err(QUARANTINED_ERR.into());
            }
            if run.active && run.owner_thread != Some(current) {
                run.active = false;
                run.owner_thread = None;
                run.entries.clear();
                run.last_stream_idx = None;
                run.active_runs = run.active_runs.saturating_sub(1);
                let batches: Vec<PendingBatch> = run.pending_batches.drain(..).collect();
                let streams = std::mem::take(&mut run.active_streams);
                let no_active_runs = run.active_runs == 0;
                EndAction::ForeignActive {
                    batches,
                    streams,
                    no_active_runs,
                }
            } else {
                run.active_runs = run.active_runs.saturating_sub(1);
                let release_serialize = run.active_runs == 0
                    && self
                        .meta
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .ineligible_locked;
                let taken = if run.owner_thread != Some(current) {
                    None
                } else {
                    run.active = false;
                    run.owner_thread = None;
                    run.entries.clear();
                    run.last_stream_idx = None;
                    let batches: Vec<PendingBatch> = run.pending_batches.drain(..).collect();
                    let streams = std::mem::take(&mut run.active_streams);
                    Some((batches, streams))
                };
                EndAction::Normal {
                    taken,
                    release_serialize,
                }
            }
        };
        match action {
            EndAction::ForeignActive {
                batches,
                streams,
                no_active_runs,
            } => {
                // Permanently lock out future shadowing and drain/synchronize (or quarantine)
                // every pending GPU batch BEFORE returning so ORT cannot free buffers while GPU
                // commands from the owner thread are still in flight.
                self.lock_future_runs_ineligible();
                let drain_result = self.drain_and_sync_all_or_quarantine(batches, streams);
                if no_active_runs && !self.is_quarantined() {
                    self.compute_serialize.store(false, Ordering::Release);
                }
                match drain_result {
                    Ok(()) => Err(
                        "MLX: OnRunEnd called on a different thread than OnRunStart while shadow pipelining is active"
                            .into(),
                    ),
                    Err(sync_err) => Err(format!(
                        "MLX: OnRunEnd called on a different thread than OnRunStart while shadow pipelining is active; draining pending GPU work failed: {sync_err}"
                    )),
                }
            }
            EndAction::Normal {
                taken,
                release_serialize,
            } => {
                let result = match taken {
                    Some((batches, streams)) => {
                        self.drain_and_sync_all_or_quarantine(batches, streams)
                    }
                    None => Ok(()),
                };
                if release_serialize && !self.is_quarantined() {
                    self.compute_serialize.store(false, Ordering::Release);
                }
                result
            }
        }
    }

    /// Emergency cleanup on failed/panicked `Compute` on the active owner thread: synchronize
    /// every active stream BEFORE dropping pending batches and pinned inputs. If synchronization
    /// fails on any stream, quarantine unproven batches and return `Err` so the caller invalidates
    /// session completion.
    pub(crate) fn abort_and_sync(&self) -> Result<(), String> {
        let current = std::thread::current().id();
        let taken = {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.quarantined {
                return Err(QUARANTINED_ERR.into());
            }
            if run.owner_thread != Some(current) {
                return Ok(());
            }
            run.active = false;
            run.owner_thread = None;
            run.entries.clear();
            run.last_stream_idx = None;
            let batches: Vec<PendingBatch> = run.pending_batches.drain(..).collect();
            let streams = std::mem::take(&mut run.active_streams);
            Some((batches, streams))
        };
        let Some((batches, streams)) = taken else {
            return Ok(());
        };
        let mut first_err: Option<String> = None;
        for stream in &streams {
            if let Err(err) = mlx::synchronize(stream.as_raw())
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        if let Some(err) = first_err {
            self.quarantine_batches(batches);
            return Err(err);
        }
        drop(batches);
        Ok(())
    }

    /// Unified output routing for both eager (`engine.rs`) and compiled (`compiled.rs`) subgraphs
    /// while shadow pipelining is active.
    ///
    /// Guarantees:
    /// - Metadata-only consumer inputs (e.g. `Shape`) are collected and released alongside data
    ///   consumers BEFORE any new output shadow is installed (after any in-place delta target is
    ///   materialized so untouched rows survive).
    /// - Every root graph output and non-shadowable intermediate is evaluated and copied to its
    ///   ORT host buffer BEFORE this function (and therefore `Compute`) returns.
    /// - When an intra-partition WAR hazard exists between immediate host outputs and retained
    ///   borrowed inputs, ALL outputs are evaluated synchronously before returning and any shadow
    ///   output whose backing aliases a borrowed range is decoupled into an owned MLX array.
    /// - Every input in `pinned_inputs` is either MLX-owned or retained by an explicit
    ///   `InputOwner`, so async batches and failure quarantine never risk GPU DMA reading freed
    ///   caller memory.
    /// - Pure inter-subgraph float activations with owned/retained inputs execute asynchronously
    ///   via `mlx_async_eval` and remain GPU-resident in the shadow cache.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit kernel context, stream, outputs, and ownership transfer for shadow emission"
    )]
    pub(crate) fn emit_outputs(
        &self,
        api: *const ort::OrtApi,
        kctx: *mut ort::OrtKernelContext,
        plan: &Plan,
        stream: mlxsys::mlx_stream,
        ext_outputs: &[OutRef],
        outs: &VectorArray,
        deltas: &[Option<DeltaWrite>],
        pinned_inputs: Vec<Array>,
        mut borrowed_ranges: Vec<(usize, usize)>,
        mut consumed_tokens: Vec<ShadowToken>,
        consumed_ctx_indices: &HashSet<usize>,
    ) -> Result<(), String> {
        // 1. Partition outputs into immediate host copies and GPU shadow entries.
        let mut immediate_copies: Vec<ImmediateCopyOut> = Vec::new();
        let mut pending_shadows: Vec<PendingShadow> = Vec::new();
        let mut async_handles = VectorArray::new();
        let mut async_count = 0usize;

        for (index, o) in ext_outputs.iter().enumerate() {
            let arr = outs.get(index);
            let (dst, shape, byte_len) = prepare_ort_output_buffer(api, kctx, o, &arr)?;
            let is_graph_out = plan.graph_output_ctx_indices.contains(&o.ctx_index);
            let consumers = plan
                .output_consumer_counts
                .get(&o.ctx_index)
                .copied()
                .unwrap_or(0);
            let eligible = shadow_eligible_bytes(o.otype, byte_len);
            let delta = deltas.get(index).copied().flatten();

            if !is_graph_out && consumers > 0 && eligible {
                // Pure inter-subgraph float intermediate: skip host copy-out.
                let shape_i32: Vec<i32> = shape
                    .iter()
                    .map(|&d| dim_i32(d))
                    .collect::<Result<_, _>>()?;
                let dtype = arr.dtype();
                async_handles.append(arr.as_raw());
                async_count += 1;
                pending_shadows.push(PendingShadow {
                    ptr: dst as usize,
                    byte_len,
                    array: arr,
                    shape: shape_i32,
                    dtype,
                    consumers,
                });
            } else {
                // Root graph output or non-shadowable intermediate: MUST land in its ORT host
                // buffer before `Compute` returns. If it is ALSO an eligible cross-cluster value,
                // retain a second handle for the shadow cache so downstream clusters stay zero-copy.
                if consumers > 0 && eligible {
                    let shape_i32: Vec<i32> = shape
                        .iter()
                        .map(|&d| dim_i32(d))
                        .collect::<Result<_, _>>()?;
                    let dtype = arr.dtype();
                    pending_shadows.push(PendingShadow {
                        ptr: dst as usize,
                        byte_len,
                        array: arr.retained()?,
                        shape: shape_i32,
                        dtype,
                        consumers,
                    });
                }
                immediate_copies.push(ImmediateCopyOut {
                    dst,
                    byte_len,
                    shape,
                    array: arr,
                    delta,
                });
            }
        }

        // 2. For in-place delta writes (`alias_ptr == dst`), materialize any existing shadow
        //    covering `dst` BEFORE releasing consumed input tokens so unmodified rows exist in
        //    host RAM even when this subgraph is the final consumer of that shadowed input buffer.
        for co in &immediate_copies {
            if is_delta_in_place(co) {
                self.materialize_if_present(co.dst as usize, co.byte_len)?;
            }
        }

        // 3. Collect metadata-only consumer tokens (e.g. `Shape`/`Size` on a cross-cluster input),
        //    inherit any retained borrowed sources from consumed shadows (so transitive view
        //    chains propagate alias tracking), and release all consumed input shadows BEFORE
        //    full-overwrite invalidation and installing new output shadows.
        self.collect_unconsumed_shadow_tokens(
            api,
            kctx,
            plan,
            consumed_ctx_indices,
            &mut consumed_tokens,
        );
        self.extend_inherited_borrowed_sources(&consumed_tokens, &mut borrowed_ranges);
        self.release_consumed(&consumed_tokens);

        // 4. Flush older overlapping batches, detach any surviving aliased shadows, and resolve
        //    partial overlaps for non-in-place immediate host writes BEFORE installing new shadows
        //    or copying anything.
        for co in &immediate_copies {
            if !is_delta_in_place(co) {
                self.invalidate_overlap(co.dst as usize, co.byte_len)?;
            }
        }

        let intra_war = immediate_copies.iter().any(|co| {
            borrowed_ranges
                .iter()
                .any(|&(b_ptr, b_len)| ranges_overlap(co.dst as usize, co.byte_len, b_ptr, b_len))
        });

        // 5. Synchronous boundary when an immediate host write overlaps a retained borrowed input
        //    (`intra_war`).
        if intra_war {
            self.drain_if_switching_stream(stream)?;
            let mut all_handles = VectorArray::new();
            for co in &immediate_copies {
                all_handles.append(co.array.as_raw());
            }
            for i in 0..async_handles.size() {
                all_handles.append(async_handles.get(i).as_raw());
            }
            if all_handles.size() > 0
                && let Err(err) = mlx::eval(&all_handles)
            {
                self.sync_or_quarantine_batch(
                    stream,
                    PendingBatch {
                        eval_handles: all_handles,
                        pinned_inputs,
                        borrowed_ranges,
                    },
                );
                return Err(err);
            }
            // Decouple any evaluated shadow output whose backing still aliases a borrowed host
            // range (e.g. `Identity`, a contiguous `Slice`/`Reshape`, or a non-row-contiguous
            // broadcast/transpose/strided view over a borrowed input) BEFORE installing it in the
            // shadow cache or executing any host copy-out.
            if !borrowed_ranges.is_empty() {
                for ps in &mut pending_shadows {
                    if let Some(contig) =
                        self.ensure_row_contiguous_or_quarantine(&ps.array, Some(stream))?
                    {
                        ps.array = contig;
                    } else {
                        let arr_ptr = ps.array.data_bytes() as usize;
                        if arr_ptr != 0
                            && borrowed_ranges.iter().any(|&(b_ptr, b_len)| {
                                ranges_overlap(arr_ptr, ps.byte_len.max(1), b_ptr, b_len)
                            })
                        {
                            ps.array =
                                Array::from_data(arr_ptr as *const c_void, &ps.shape, ps.dtype);
                        }
                    }
                }
            }
            for ps in pending_shadows {
                self.put_shadow_with_sources(
                    ps.ptr,
                    ps.byte_len,
                    ps.array,
                    ps.shape,
                    ps.dtype,
                    ps.consumers,
                    Vec::new(),
                )?;
            }
            for co in &immediate_copies {
                self.execute_immediate_copy_or_quarantine(co, stream)?;
            }
            drop(pinned_inputs);
            return Ok(());
        }

        // 6. All inputs are owned or explicitly retained and there is no intra-partition WAR:
        //    install shadow entries (recording retained `borrowed_ranges` so later host writes
        //    detach any aliased views) and run async pipelining.
        let installed_shadow_ptrs: Vec<usize> = pending_shadows.iter().map(|ps| ps.ptr).collect();
        for ps in pending_shadows {
            self.put_shadow_with_sources(
                ps.ptr,
                ps.byte_len,
                ps.array,
                ps.shape,
                ps.dtype,
                ps.consumers,
                borrowed_ranges.clone(),
            )?;
        }

        if immediate_copies.is_empty() {
            if async_count > 0 {
                if let Err(err) =
                    self.submit_async_batch(stream, async_handles, pinned_inputs, borrowed_ranges)
                {
                    self.evict_shadow_ptrs(&installed_shadow_ptrs);
                    return Err(err);
                }
            } else {
                drop(pinned_inputs);
            }
            return Ok(());
        }

        if let Err(err) = self.drain_if_switching_stream(stream) {
            self.evict_shadow_ptrs(&installed_shadow_ptrs);
            return Err(err);
        }

        if async_count == 0 {
            let mut all_handles = VectorArray::new();
            for co in &immediate_copies {
                all_handles.append(co.array.as_raw());
            }
            if let Err(err) = mlx::eval(&all_handles) {
                self.evict_shadow_ptrs(&installed_shadow_ptrs);
                self.sync_or_quarantine_batch(
                    stream,
                    PendingBatch {
                        eval_handles: all_handles,
                        pinned_inputs,
                        borrowed_ranges,
                    },
                );
                return Err(err);
            }
            for co in &immediate_copies {
                if let Err(err) = self.execute_immediate_copy_or_quarantine(co, stream) {
                    self.evict_shadow_ptrs(&installed_shadow_ptrs);
                    return Err(err);
                }
            }
            drop(pinned_inputs);
            return Ok(());
        }

        // Mixed partition with NO intra-partition WAR: retain `stream` BEFORE submitting
        // `mlx_async_eval`, schedule the fused DAG once so shared sub-expressions execute once,
        // then wait ONLY on the immediate outputs before copying them to host, leaving
        // `async_handles` in flight.
        if let Err(err) = self.ensure_stream_retained(stream) {
            self.evict_shadow_ptrs(&installed_shadow_ptrs);
            return Err(err);
        }
        let mut all_handles = VectorArray::new();
        let mut immediate_handles = VectorArray::new();
        for co in &immediate_copies {
            all_handles.append(co.array.as_raw());
            immediate_handles.append(co.array.as_raw());
        }
        for i in 0..async_handles.size() {
            all_handles.append(async_handles.get(i).as_raw());
        }
        if let Err(err) = mlx::async_eval(&all_handles) {
            self.evict_shadow_ptrs(&installed_shadow_ptrs);
            self.sync_or_quarantine_batch(
                stream,
                PendingBatch {
                    eval_handles: all_handles,
                    pinned_inputs,
                    borrowed_ranges,
                },
            );
            return Err(err);
        }
        if let Err(err) = mlx::eval(&immediate_handles) {
            self.evict_shadow_ptrs(&installed_shadow_ptrs);
            self.sync_or_quarantine_batch(
                stream,
                PendingBatch {
                    eval_handles: all_handles,
                    pinned_inputs,
                    borrowed_ranges,
                },
            );
            return Err(err);
        }
        for co in &immediate_copies {
            if let Err(err) = self.execute_immediate_copy_or_quarantine(co, stream) {
                self.evict_shadow_ptrs(&installed_shadow_ptrs);
                self.sync_or_quarantine_batch(
                    stream,
                    PendingBatch {
                        eval_handles: async_handles,
                        pinned_inputs,
                        borrowed_ranges,
                    },
                );
                return Err(err);
            }
        }
        self.record_submitted_batch(stream, async_handles, pinned_inputs, borrowed_ranges)
    }

    fn extend_inherited_borrowed_sources(
        &self,
        tokens: &[ShadowToken],
        borrowed_ranges: &mut Vec<(usize, usize)>,
    ) {
        if tokens.is_empty() {
            return;
        }
        let current = std::thread::current().id();
        let run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        if !run.active || run.quarantined || run.owner_thread != Some(current) {
            return;
        }
        for token in tokens {
            if let Some(entry) = run.entries.get(&token.ptr)
                && entry.generation == token.generation
            {
                for &range in &entry.borrowed_sources {
                    if !borrowed_ranges.contains(&range) {
                        borrowed_ranges.push(range);
                    }
                }
            }
        }
    }

    fn evict_shadow_ptrs(&self, ptrs: &[usize]) {
        if ptrs.is_empty() {
            return;
        }
        let current = std::thread::current().id();
        let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        if run.owner_thread != Some(current) {
            return;
        }
        for &ptr in ptrs {
            run.entries.remove(&ptr);
        }
    }

    /// Collect [`ShadowToken`]s for any cross-cluster boundary input that this subgraph did not
    /// read as a tensor array (e.g., metadata-only `Shape`/`Size` consumers), and release all
    /// consumed tokens. Used on synchronous fallback paths (`device_outputs` / eager sync).
    pub(crate) fn release_all_consumed_inputs(
        &self,
        api: *const ort::OrtApi,
        kctx: *mut ort::OrtKernelContext,
        plan: &Plan,
        consumed_ctx_indices: &HashSet<usize>,
        consumed_tokens: &mut Vec<ShadowToken>,
    ) {
        if !self.is_run_active() {
            return;
        }
        self.collect_unconsumed_shadow_tokens(
            api,
            kctx,
            plan,
            consumed_ctx_indices,
            consumed_tokens,
        );
        self.release_consumed(consumed_tokens);
    }

    fn collect_unconsumed_shadow_tokens(
        &self,
        api: *const ort::OrtApi,
        kctx: *mut ort::OrtKernelContext,
        plan: &Plan,
        consumed_ctx_indices: &HashSet<usize>,
        consumed_tokens: &mut Vec<ShadowToken>,
    ) {
        for &ctx_idx in &plan.shadow_consumer_input_indices {
            if consumed_ctx_indices.contains(&ctx_idx) {
                continue;
            }
            if let Ok((data, _, _)) = read_ctx_input_raw(api, kctx, ctx_idx)
                && let Some(token) = self.token_at(data as usize)
            {
                consumed_tokens.push(token);
            }
        }
    }

    fn quarantine_batches(&self, mut batches: Vec<PendingBatch>) {
        let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        run.quarantined = true;
        run.active = false;
        run.owner_thread = None;
        run.last_stream_idx = None;
        run.entries.clear();
        let mut earlier_owned: Vec<PendingBatch> = run.pending_batches.drain(..).collect();
        run.active_streams.clear();
        drop(run);
        if !earlier_owned.is_empty() || !batches.is_empty() {
            let mut global = global_quarantine()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            global.append(&mut earlier_owned);
            global.append(&mut batches);
        }
        self.mark_ineligible();
    }

    fn sync_or_quarantine_batch(&self, stream: mlxsys::mlx_stream, batch: PendingBatch) -> bool {
        if mlx::synchronize(stream).is_err() {
            self.quarantine_batches(vec![batch]);
            false
        } else {
            drop(batch);
            true
        }
    }

    /// Synchronize `stream` after a failed `mlx::eval` / `mlx_async_eval` outside `emit_outputs`
    /// before releasing its output handles and pinned input arrays. If synchronization fails,
    /// quarantine the unproven batch (and any earlier session batches) so in-flight GPU work
    /// cannot read freed buffers, and return `false`.
    pub(crate) fn sync_or_quarantine_failed_eval(
        &self,
        stream: mlxsys::mlx_stream,
        eval_handles: VectorArray,
        pinned_inputs: Vec<Array>,
        borrowed_ranges: Vec<(usize, usize)>,
    ) -> bool {
        self.sync_or_quarantine_batch(
            stream,
            PendingBatch {
                eval_handles,
                pinned_inputs,
                borrowed_ranges,
            },
        )
    }

    fn drain_batches_or_quarantine(&self, batches: Vec<PendingBatch>) -> Result<(), String> {
        let mut iter = batches.into_iter();
        while let Some(batch) = iter.next() {
            if batch.eval_handles.size() > 0
                && let Err(err) = mlx::eval(&batch.eval_handles)
            {
                let mut unproven = vec![batch];
                unproven.extend(iter);
                self.quarantine_batches(unproven);
                return Err(err);
            }
            drop(batch);
        }
        Ok(())
    }

    fn drain_and_sync_stream_or_quarantine(
        &self,
        stream: &Stream,
        batches: Vec<PendingBatch>,
    ) -> Result<(), String> {
        let mut first_err: Option<String> = None;
        for batch in &batches {
            if batch.eval_handles.size() > 0
                && let Err(err) = mlx::eval(&batch.eval_handles)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        if let Err(err) = mlx::synchronize(stream.as_raw())
            && first_err.is_none()
        {
            first_err = Some(err);
        }
        if let Some(err) = first_err {
            self.quarantine_batches(batches);
            return Err(err);
        }
        drop(batches);
        Ok(())
    }

    fn drain_and_sync_all_or_quarantine(
        &self,
        batches: Vec<PendingBatch>,
        streams: Vec<Stream>,
    ) -> Result<(), String> {
        let mut first_err: Option<String> = None;
        for batch in &batches {
            if batch.eval_handles.size() > 0
                && let Err(err) = mlx::eval(&batch.eval_handles)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        for stream in &streams {
            if let Err(err) = mlx::synchronize(stream.as_raw())
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        if let Some(err) = first_err {
            self.quarantine_batches(batches);
            return Err(err);
        }
        drop(batches);
        Ok(())
    }

    /// If `array` is already row-contiguous (or empty), returns `Ok(None)` at zero allocation cost.
    /// Otherwise materializes a fresh evaluated C/row-contiguous copy so raw byte copies and alias
    /// checks never read out-of-bounds or stale strided/broadcast/transposed views.
    fn ensure_row_contiguous_or_quarantine(
        &self,
        array: &Array,
        preferred_stream: Option<mlxsys::mlx_stream>,
    ) -> Result<Option<Array>, String> {
        ensure_row_contiguous_array(array, preferred_stream, Some(self), true)
    }

    fn execute_immediate_copy_or_quarantine(
        &self,
        co: &ImmediateCopyOut,
        stream: mlxsys::mlx_stream,
    ) -> Result<(), String> {
        let contig_owned = self.ensure_row_contiguous_or_quarantine(&co.array, Some(stream))?;
        let arr = contig_owned.as_ref().unwrap_or(&co.array);
        execute_immediate_copy_from(arr, co.dst, &co.shape, co.delta);
        Ok(())
    }

    fn materialize_entries_or_quarantine(&self, entries: Vec<ShadowEntry>) -> Result<(), String> {
        for entry in entries {
            let mut v = VectorArray::new();
            v.append(entry.array.as_raw());
            if let Err(err) = mlx::eval(&v) {
                self.quarantine_batches(vec![PendingBatch {
                    eval_handles: v,
                    pinned_inputs: vec![entry.array],
                    borrowed_ranges: Vec::new(),
                }]);
                return Err(err);
            }
            let contig_owned = self.ensure_row_contiguous_or_quarantine(&entry.array, None)?;
            let arr = contig_owned.as_ref().unwrap_or(&entry.array);
            let src = arr.data_bytes();
            if !src.is_null() && entry.byte_len > 0 {
                let copy_len = entry
                    .byte_len
                    .min(arr.size().saturating_mul(arr.itemsize()));
                unsafe {
                    std::ptr::copy(src, entry.ptr as *mut u8, copy_len);
                }
            }
        }
        Ok(())
    }
}

#[inline]
pub(crate) fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

#[inline]
fn range_fully_covers(
    cover_start: usize,
    cover_len: usize,
    inner_start: usize,
    inner_len: usize,
) -> bool {
    let cover_end = cover_start.saturating_add(cover_len);
    let inner_end = inner_start.saturating_add(inner_len);
    cover_start <= inner_start && cover_end >= inner_end
}

/// Remove every shadow entry overlapping `[ptr, ptr + byte_len)`.
/// When `materialize_all` is true (host read path), returns ALL overlapping entries so the caller
/// materializes them. When `materialize_all` is false (host write/overwrite path), drops entries
/// completely covered by `[ptr, ptr + byte_len)` and returns only PARTIALLY-overlapping entries so
/// the caller materializes their untouched bytes before the write proceeds.
fn extract_overlapping_entries_locked(
    entries: &mut HashMap<usize, ShadowEntry>,
    ptr: usize,
    byte_len: usize,
    materialize_all: bool,
) -> Vec<ShadowEntry> {
    let keys: Vec<usize> = entries
        .iter()
        .filter_map(|(&k, e)| ranges_overlap(e.ptr, e.byte_len, ptr, byte_len).then_some(k))
        .collect();
    let mut to_materialize = Vec::new();
    for k in keys {
        if let Some(entry) = entries.remove(&k)
            && (materialize_all || !range_fully_covers(ptr, byte_len, entry.ptr, entry.byte_len))
        {
            to_materialize.push(entry);
        }
    }
    to_materialize
}

fn take_overlapping_batches_locked(
    pending_batches: &mut VecDeque<PendingBatch>,
    ptr: usize,
    byte_len: usize,
) -> Vec<PendingBatch> {
    let last_overlap = pending_batches.iter().rposition(|batch| {
        batch
            .borrowed_ranges
            .iter()
            .any(|&(b_ptr, b_len)| ranges_overlap(b_ptr, b_len, ptr, byte_len))
    });
    match last_overlap {
        Some(idx) => pending_batches.drain(..=idx).collect(),
        None => Vec::new(),
    }
}

fn release_consumed_locked(entries: &mut HashMap<usize, ShadowEntry>, tokens: &[ShadowToken]) {
    let mut seen: Vec<ShadowToken> = Vec::with_capacity(tokens.len());
    for &token in tokens {
        if seen.contains(&token) {
            continue;
        }
        seen.push(token);
        let drop_entry = if let Some(entry) = entries.get_mut(&token.ptr)
            && entry.generation == token.generation
        {
            entry.remaining_consumers = entry.remaining_consumers.saturating_sub(1);
            entry.remaining_consumers == 0
        } else {
            false
        };
        if drop_entry {
            entries.remove(&token.ptr);
        }
    }
}

#[inline]
fn is_delta_in_place(co: &ImmediateCopyOut) -> bool {
    co.delta.is_some_and(|d| {
        d.count > 0 && d.axis < co.shape.len() && d.alias_ptr != 0 && d.alias_ptr == co.dst as usize
    })
}

fn execute_immediate_copy_from(
    arr: &Array,
    dst: *mut c_void,
    shape: &[i64],
    delta: Option<DeltaWrite>,
) {
    let src = arr.data_bytes();
    if src.is_null() || dst.is_null() {
        return;
    }
    let itemsize = arr.itemsize();
    let count = arr.size();
    if count == 0 || itemsize == 0 {
        return;
    }
    let tr = crate::trace::tracer();
    let t0 = tr.active().then(std::time::Instant::now);
    let mut was_delta = false;
    let mut moved_bytes = (count * itemsize) as u64;
    unsafe {
        match delta {
            _ if src == dst as *const u8 => {
                moved_bytes = 0;
            }
            Some(d)
                if d.count > 0
                    && d.axis < shape.len()
                    && d.alias_ptr != 0
                    && d.alias_ptr == dst as usize =>
            {
                let axis_len = shape[d.axis].max(0) as usize;
                let offset = d.offset.max(0) as usize;
                let n_rows = (d.count as usize).min(axis_len.saturating_sub(offset));
                if n_rows == 0 {
                    return;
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
                    std::ptr::copy(src.add(byte_off), (dst as *mut u8).add(byte_off), run);
                }
                was_delta = true;
                moved_bytes = (outer * run) as u64;
            }
            _ => {
                std::ptr::copy(src, dst as *mut u8, count * itemsize);
            }
        }
    }
    if let Some(t0) = t0 {
        tr.record_copyout(was_delta, moved_bytes, t0.elapsed());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    fn confirmed_two_cluster_pipeline() -> (ShadowPipeline, Vec<PlanShadowBoundaries>) {
        let p = ShadowPipeline::new();
        p.record_root_graph(RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 5,
            has_subgraphs: false,
            root_outputs: HashSet::from(["out0".to_string()]),
            consumer_cluster_counts: HashMap::from([("mid0".to_string(), 1)]),
        });
        let c0_in = HashMap::from([("in0".to_string(), 0)]);
        let c0_out = HashMap::from([("mid0".to_string(), 0)]);
        let c1_in = HashMap::from([("mid0".to_string(), 0)]);
        let c1_out = HashMap::from([("out0".to_string(), 0)]);
        let boundaries = p.confirm_compiled(
            &[
                CompiledClusterBoundary {
                    ctx_input_names: &c0_in,
                    ctx_output_names: &c0_out,
                    raw_node_count: 3,
                },
                CompiledClusterBoundary {
                    ctx_input_names: &c1_in,
                    ctx_output_names: &c1_out,
                    raw_node_count: 2,
                },
            ],
            false,
        );
        (p, boundaries)
    }

    fn mlx_add_gpu(a: &Array, b: &Array, stream: mlxsys::mlx_stream) -> Array {
        let mut out = unsafe { mlxsys::mlx_array_new() };
        let rc = unsafe { mlxsys::mlx_add(&mut out, a.as_raw(), b.as_raw(), stream) };
        assert_eq!(rc, 0, "mlx_add failed");
        Array::from_raw(out)
    }

    #[test]
    fn env_var_and_depth_parsing_cover_all_options() {
        assert!(parse_env_enabled(None));
        assert!(parse_env_enabled(Some(OsStr::new("1"))));
        assert!(parse_env_enabled(Some(OsStr::new("true"))));
        assert!(!parse_env_enabled(Some(OsStr::new("0"))));
        assert!(!parse_env_enabled(Some(OsStr::new("false"))));
        assert!(!parse_env_enabled(Some(OsStr::new("FALSE"))));
        assert!(!parse_env_enabled(Some(OsStr::new("off"))));
        assert!(!parse_env_enabled(Some(OsStr::new("no"))));

        assert_eq!(parse_depth_str(None), DEFAULT_PIPELINE_DEPTH);
        assert_eq!(parse_depth_str(Some("bad")), DEFAULT_PIPELINE_DEPTH);
        assert_eq!(parse_depth_str(Some("0")), 1);
        assert_eq!(parse_depth_str(Some("8")), 8);
        assert_eq!(parse_depth_str(Some("999")), 64);
    }

    #[test]
    fn compile_confirmation_required_and_rejects_mismatched_partitions() {
        // GetCapability alone must NOT activate shadowing before Compile confirms.
        let p = ShadowPipeline::new();
        p.record_root_graph(RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 5,
            has_subgraphs: false,
            root_outputs: HashSet::from(["out0".to_string()]),
            consumer_cluster_counts: HashMap::from([("mid0".to_string(), 1)]),
        });
        p.on_run_start().unwrap();
        assert!(!p.is_run_active());
        p.on_run_end().unwrap();

        // Mismatched compiled node count (e.g. ORT dropped a node to CPU EP) must be rejected.
        let c0_in = HashMap::from([("in0".to_string(), 0)]);
        let c0_out = HashMap::from([("mid0".to_string(), 0)]);
        let c1_in = HashMap::from([("mid0".to_string(), 0)]);
        let c1_out = HashMap::from([("out0".to_string(), 0)]);
        let p_bad_nodes = ShadowPipeline::new();
        p_bad_nodes.record_root_graph(RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 5,
            has_subgraphs: false,
            root_outputs: HashSet::from(["out0".to_string()]),
            consumer_cluster_counts: HashMap::from([("mid0".to_string(), 1)]),
        });
        let b = p_bad_nodes.confirm_compiled(
            &[
                CompiledClusterBoundary {
                    ctx_input_names: &c0_in,
                    ctx_output_names: &c0_out,
                    raw_node_count: 2, // 2 + 2 = 4 != 5
                },
                CompiledClusterBoundary {
                    ctx_input_names: &c1_in,
                    ctx_output_names: &c1_out,
                    raw_node_count: 2,
                },
            ],
            false,
        );
        assert!(b[0].output_consumer_counts.is_empty());
        p_bad_nodes.on_run_start().unwrap();
        assert!(!p_bad_nodes.is_run_active());
        p_bad_nodes.on_run_end().unwrap();

        // Mismatched consumer topology (e.g. ORT inserted a Memcpy node between clusters) rejected.
        let p_bad_edge = ShadowPipeline::new();
        p_bad_edge.record_root_graph(RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 5,
            has_subgraphs: false,
            root_outputs: HashSet::from(["out0".to_string()]),
            consumer_cluster_counts: HashMap::from([("mid0".to_string(), 1)]),
        });
        let c1_in_rewritten = HashMap::from([("mid0_copied".to_string(), 0)]);
        p_bad_edge.confirm_compiled(
            &[
                CompiledClusterBoundary {
                    ctx_input_names: &c0_in,
                    ctx_output_names: &c0_out,
                    raw_node_count: 3,
                },
                CompiledClusterBoundary {
                    ctx_input_names: &c1_in_rewritten,
                    ctx_output_names: &c1_out,
                    raw_node_count: 2,
                },
            ],
            false,
        );
        p_bad_edge.on_run_start().unwrap();
        assert!(!p_bad_edge.is_run_active());
        p_bad_edge.on_run_end().unwrap();

        // Exact Compile match confirms eligibility and computes shadow_consumer_input_indices.
        let (p_ok, boundaries) = confirmed_two_cluster_pipeline();
        assert_eq!(
            boundaries[0].output_consumer_counts,
            HashMap::from([(0, 1)])
        );
        assert!(boundaries[0].shadow_consumer_input_indices.is_empty());
        assert_eq!(boundaries[1].graph_output_ctx_indices, HashSet::from([0]));
        assert_eq!(boundaries[1].shadow_consumer_input_indices, vec![0]);
        p_ok.on_run_start().unwrap();
        assert!(p_ok.is_run_active());
        p_ok.on_run_end().unwrap();
        assert!(!p_ok.is_run_active());

        // A second Compile call on the same session permanently locks out pipelining.
        p_ok.confirm_compiled(
            &[
                CompiledClusterBoundary {
                    ctx_input_names: &c0_in,
                    ctx_output_names: &c0_out,
                    raw_node_count: 3,
                },
                CompiledClusterBoundary {
                    ctx_input_names: &c1_in,
                    ctx_output_names: &c1_out,
                    raw_node_count: 2,
                },
            ],
            false,
        );
        p_ok.on_run_start().unwrap();
        assert!(!p_ok.is_run_active());
        p_ok.on_run_end().unwrap();
    }

    #[test]
    fn dtype_and_size_eligibility_filters_small_and_integer_tensors() {
        assert!(shadow_eligible_bytes(
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            256
        ));
        assert!(shadow_eligible_bytes(
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16,
            512
        ));
        assert!(shadow_eligible_bytes(
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            1024
        ));
        assert!(!shadow_eligible_bytes(
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            254
        ));
        assert!(!shadow_eligible_bytes(
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
            4096
        ));
        assert!(!shadow_eligible_bytes(
            ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
            4096
        ));
        assert_eq!(
            tensor_byte_len(
                &[2, 64],
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
            ),
            512
        );
        assert_eq!(
            tensor_byte_len(
                &[0, 64],
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
            ),
            0
        );
    }

    #[test]
    fn partial_overwrite_materializes_untouched_bytes_while_full_overwrite_drops_on_gpu() {
        let (p, _) = confirmed_two_cluster_pipeline();
        p.on_run_start().unwrap();
        let stream = Stream::new_default_gpu();

        let lhs: Vec<f32> = (0..128).map(|i| i as f32).collect();
        let rhs: Vec<f32> = vec![10.0; 128];
        let expected: Vec<f32> = lhs.iter().map(|&v| v + 10.0).collect();

        // Real GPU op (mlx_add) producing a lazy array shadowed at `host_buf`.
        let mut host_buf = vec![-99.0f32; 128];
        let ptr = host_buf.as_mut_ptr() as usize;
        let byte_len = host_buf.len() * std::mem::size_of::<f32>();
        let a = Array::from_data(
            lhs.as_ptr() as *const c_void,
            &[128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let b = Array::from_data(
            rhs.as_ptr() as *const c_void,
            &[128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let sum = mlx_add_gpu(&a, &b, stream.as_raw());
        p.put_shadow(
            ptr,
            byte_len,
            sum,
            vec![128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();

        // Partial overwrite of bytes [16..48): untouched bytes outside [16..48) MUST be
        // materialized to `host_buf` before the shadow entry is evicted.
        p.invalidate_overlap(ptr + 16, 32).unwrap();
        assert_eq!(host_buf, expected);
        assert!(
            p.lookup(ptr, byte_len, &[128], mlxsys::mlx_dtype__MLX_FLOAT32)
                .unwrap()
                .is_none()
        );

        // Full overwrite of [ptr..ptr+byte_len): shadow entry is dropped WITHOUT overwriting
        // host_buf with stale pre-overwrite values.
        host_buf.fill(0.0);
        let sum2 = mlx_add_gpu(&a, &b, stream.as_raw());
        p.put_shadow(
            ptr,
            byte_len,
            sum2,
            vec![128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();
        p.invalidate_overlap(ptr, byte_len).unwrap();
        assert!(host_buf.iter().all(|&v| v == 0.0));

        // Sub-range materialize_if_present at offset +128 MUST find and materialize the shadow
        // entry anchored at `ptr`.
        let sum3 = mlx_add_gpu(&a, &b, stream.as_raw());
        p.put_shadow(
            ptr,
            byte_len,
            sum3,
            vec![128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();
        p.materialize_if_present(ptr + 128, 64).unwrap();
        assert_eq!(host_buf, expected);

        p.on_run_end().unwrap();
    }

    #[test]
    fn aliased_same_pointer_output_not_evicted_by_old_input_generation_on_gpu() {
        let (p, _) = confirmed_two_cluster_pipeline();
        p.on_run_start().unwrap();
        let stream = Stream::new_default_gpu();

        let mut buf = vec![0.0f32; 128];
        let ptr = buf.as_mut_ptr() as usize;
        let byte_len = buf.len() * 4;
        let v1 = vec![1.0f32; 128];
        let v2 = vec![2.0f32; 128];
        let a1 = Array::from_data(
            v1.as_ptr() as *const c_void,
            &[128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let a2 = Array::from_data(
            v2.as_ptr() as *const c_void,
            &[128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let gen1_arr = mlx_add_gpu(&a1, &a1, stream.as_raw()); // 2.0
        p.put_shadow(
            ptr,
            byte_len,
            gen1_arr,
            vec![128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();

        let (looked_up, tok1) = p
            .lookup(ptr, byte_len, &[128], mlxsys::mlx_dtype__MLX_FLOAT32)
            .unwrap()
            .expect("gen1 hit");

        // Install a replacement shadow at the SAME `ptr` (in-place alias) with a new generation.
        let gen2_arr = mlx_add_gpu(&looked_up, &a2, stream.as_raw()); // 4.0
        p.put_shadow(
            ptr,
            byte_len,
            gen2_arr,
            vec![128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();

        // Releasing the stale `tok1` (even after `put_shadow`) MUST NOT evict generation 2!
        p.release_consumed(&[tok1, tok1]);
        let (still_live, tok2) = p
            .lookup(ptr, byte_len, &[128], mlxsys::mlx_dtype__MLX_FLOAT32)
            .unwrap()
            .expect("gen2 must survive stale token release");
        assert_ne!(tok1.generation, tok2.generation);
        let mut h = VectorArray::new();
        h.append(still_live.as_raw());
        mlx::eval(&h).unwrap();
        let data =
            unsafe { std::slice::from_raw_parts(still_live.data_bytes() as *const f32, 128) };
        assert!(data.iter().all(|&v| (v - 4.0).abs() < 1e-6));

        // Releasing `tok2` evicts generation 2 cleanly.
        p.release_consumed(&[tok2]);
        assert!(
            p.lookup(ptr, byte_len, &[128], mlxsys::mlx_dtype__MLX_FLOAT32)
                .unwrap()
                .is_none()
        );
        p.on_run_end().unwrap();
    }

    #[test]
    fn concurrent_runs_and_cross_thread_compute_do_not_corrupt_owner_run_on_gpu() {
        let (p, _) = confirmed_two_cluster_pipeline();
        let p = std::sync::Arc::new(p);
        p.on_run_start().unwrap();
        assert!(p.is_run_active());

        let mut buf = vec![0.0f32; 128];
        let ptr = buf.as_mut_ptr() as usize;
        let byte_len = buf.len() * 4;
        let vals: Vec<f32> = (0..128).map(|i| (i + 1) as f32).collect();
        let arr = Array::from_data(
            vals.as_ptr() as *const c_void,
            &[128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        p.put_shadow(
            ptr,
            byte_len,
            arr,
            vec![128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();

        // A concurrent Session::Run on another thread must be rejected cleanly without mutating
        // the active owner run's entries, streams, or host output buffers, and without
        // incrementing `active_runs` (ORT skips `OnRunEnd` when `OnRunStart` returns an error).
        let p2 = std::sync::Arc::clone(&p);
        std::thread::spawn(move || {
            let err = p2.on_run_start().unwrap_err();
            assert!(err.contains("ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE=0"));
            assert!(!p2.is_run_active());
            assert!(
                p2.lookup(ptr, byte_len, &[128], mlxsys::mlx_dtype__MLX_FLOAT32)
                    .unwrap()
                    .is_none()
            );
        })
        .join()
        .unwrap();

        // Owner's run is completely intact: host `buf` was NOT prematurely written and the shadow
        // entry is still live on the owner thread.
        assert!(p.is_run_active());
        assert!(buf.iter().all(|&v| v == 0.0));
        let (hit, tok) = p
            .lookup(ptr, byte_len, &[128], mlxsys::mlx_dtype__MLX_FLOAT32)
            .unwrap()
            .expect("owner shadow must survive rejected overlapping run");
        let mut h = VectorArray::new();
        h.append(hit.as_raw());
        mlx::eval(&h).unwrap();
        let got = unsafe { std::slice::from_raw_parts(hit.data_bytes() as *const f32, 128) };
        assert_eq!(got, vals.as_slice());
        p.release_consumed(&[tok]);
        p.on_run_end().unwrap();

        // Next solo run with NO live shadow state yet: ORT_PARALLEL dispatching the first Compute
        // onto a worker thread cleanly demotes without cross-thread MLX synchronization and
        // permanently disables pipelining.
        p.on_run_start().unwrap();
        assert!(p.is_run_active());
        let p3 = std::sync::Arc::clone(&p);
        let active_on_worker = std::thread::spawn(move || p3.ensure_thread_or_demote().unwrap())
            .join()
            .unwrap();
        assert!(!active_on_worker);
        assert!(!p.is_run_active());
        assert!(p.enter_compute_guard().is_none());
        p.on_run_end().unwrap();

        // Permanently ineligible after cross-thread demotion.
        p.on_run_start().unwrap();
        assert!(!p.is_run_active());
        p.on_run_end().unwrap();
    }

    #[test]
    fn real_multi_stream_gpu_compute_war_flush_and_abort_on_gpu() {
        let (p, _) = confirmed_two_cluster_pipeline();
        p.on_run_start().unwrap();
        let stream1 = Stream::new_default_gpu();
        let stream2 = Stream::new_gpu();

        // Real GPU arithmetic on stream1 borrowing `war_host`, flushed via WAR invalidation,
        // then switched to stream2 and cleanly drained in on_run_end.
        let mut war_host: Vec<f32> = (0..128).map(|i| i as f32).collect();
        let rhs: Vec<f32> = vec![3.0; 128];
        let a_borrowed = Array::from_data_managed(
            war_host.as_ptr() as *const c_void,
            &[128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let b = Array::from_data(
            rhs.as_ptr() as *const c_void,
            &[128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let prod1 = mlx_add_gpu(&a_borrowed, &b, stream1.as_raw());
        let mut out1_buf = vec![0.0f32; 128];
        let mut h1 = VectorArray::new();
        h1.append(prod1.as_raw());
        p.put_shadow(
            out1_buf.as_mut_ptr() as usize,
            out1_buf.len() * 4,
            prod1,
            vec![128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();
        p.submit_async_batch(
            stream1.as_raw(),
            h1,
            vec![a_borrowed, b],
            vec![(war_host.as_ptr() as usize, war_host.len() * 4)],
        )
        .unwrap();

        // Before mutating `war_host`, invalidate_overlap MUST drain batch 0 so GPU reads finish!
        p.invalidate_overlap(war_host.as_ptr() as usize, war_host.len() * 4)
            .unwrap();
        war_host.fill(-1.0);

        // Consume shadowed `out1` on `stream2` (exercises cross-stream drain + sync).
        let (shadow_in, tok) = p
            .lookup(
                out1_buf.as_mut_ptr() as usize,
                out1_buf.len() * 4,
                &[128],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            )
            .unwrap()
            .expect("shadow hit");
        let ones = Array::from_data(
            vec![1.0f32; 128].as_ptr() as *const c_void,
            &[128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let prod2 = mlx_add_gpu(&shadow_in, &ones, stream2.as_raw());
        let mut h2 = VectorArray::new();
        h2.append(prod2.as_raw());
        let mut out2_buf = vec![0.0f32; 128];
        p.release_consumed(&[tok]);
        p.put_shadow(
            out2_buf.as_mut_ptr() as usize,
            out2_buf.len() * 4,
            prod2.retained().unwrap(),
            vec![128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();
        p.submit_async_batch(stream2.as_raw(), h2, vec![shadow_in, ones], Vec::new())
            .unwrap();

        // Materializing `out2_buf` must observe `(i + 3) + 1 = i + 4` (not corrupted by -1.0!).
        p.materialize_if_present(out2_buf.as_mut_ptr() as usize, out2_buf.len() * 4)
            .unwrap();
        for (i, &v) in out2_buf.iter().enumerate() {
            assert!((v - (i as f32 + 4.0)).abs() < 1e-5, "idx {i}: got {v}");
        }
        p.on_run_end().unwrap();

        // Exercise abort_and_sync on a fresh run with real async GPU work.
        p.on_run_start().unwrap();
        let x = Array::from_data(
            vec![5.0f32; 128].as_ptr() as *const c_void,
            &[128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let y = mlx_add_gpu(&x, &x, stream1.as_raw());
        let mut hy = VectorArray::new();
        hy.append(y.as_raw());
        p.submit_async_batch(stream1.as_raw(), hy, vec![x, y], Vec::new())
            .unwrap();
        p.abort_and_sync().unwrap();
        assert!(!p.is_run_active());
        p.on_run_end().unwrap();
    }

    #[test]
    fn delta_copy_preserves_unmodified_rows_and_reentrant_run_is_rejected_on_gpu() {
        // Verify execute_immediate_copy delta path writes only [offset..offset+count) along axis.
        let mut dst = vec![100.0f32; 2 * 4 * 2]; // shape [2, 4, 2]
        let src_vals: Vec<f32> = (0..16).map(|i| (i + 1) as f32).collect();
        let arr = Array::from_data(
            src_vals.as_ptr() as *const c_void,
            &[2, 4, 2],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let mut h = VectorArray::new();
        h.append(arr.as_raw());
        mlx::eval(&h).unwrap();
        let co = ImmediateCopyOut {
            dst: dst.as_mut_ptr() as *mut c_void,
            byte_len: dst.len() * 4,
            shape: vec![2, 4, 2],
            array: arr,
            delta: Some(DeltaWrite {
                axis: 1,
                offset: 2,
                count: 1,
                alias_ptr: dst.as_mut_ptr() as usize,
                full_len: 0,
            }),
        };
        assert!(is_delta_in_place(&co));
        let (p_delta, _) = confirmed_two_cluster_pipeline();
        let gpu_delta = Stream::new_default_gpu();
        p_delta
            .execute_immediate_copy_or_quarantine(&co, gpu_delta.as_raw())
            .unwrap();
        // Only row index 2 of each of the 2 outer slabs should be updated; other rows remain 100.
        assert_eq!(
            dst,
            vec![
                100.0, 100.0, 100.0, 100.0, 5.0, 6.0, 100.0, 100.0, // slab 0
                100.0, 100.0, 100.0, 100.0, 13.0, 14.0, 100.0, 100.0, // slab 1
            ]
        );

        // Verify re-entrant nested Session::Run on the same thread is rejected cleanly without
        // mutating the active run's shadow state or active_runs counter.
        let (p, _) = confirmed_two_cluster_pipeline();
        p.on_run_start().unwrap();
        assert!(p.is_run_active());
        let stream = Stream::new_default_gpu();
        let mut nested_buf = vec![0.0f32; 64];
        let x = Array::from_data(
            vec![7.0f32; 64].as_ptr() as *const c_void,
            &[64],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let y = mlx_add_gpu(&x, &x, stream.as_raw());
        p.put_shadow(
            nested_buf.as_mut_ptr() as usize,
            nested_buf.len() * 4,
            y,
            vec![64],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();
        // Nested on_run_start on the SAME thread must return Err without touching `nested_buf`
        // or incrementing `active_runs`.
        assert!(p.on_run_start().is_err());
        assert!(p.is_run_active());
        assert!(nested_buf.iter().all(|&v| v == 0.0));
        p.materialize_if_present(nested_buf.as_mut_ptr() as usize, nested_buf.len() * 4)
            .unwrap();
        assert!(nested_buf.iter().all(|&v| (v - 14.0).abs() < 1e-6));
        // Outer run closes cleanly with a single on_run_end.
        p.on_run_end().unwrap();
        assert!(!p.is_run_active());
    }

    #[test]
    fn aliased_view_shadow_detached_before_borrowed_host_write_on_gpu() {
        let (p, _) = confirmed_two_cluster_pipeline();
        p.on_run_start().unwrap();

        // Model an Identity/view shadow output whose backing directly aliases `src_host`.
        let mut src_host: Vec<f32> = (0..128).map(|i| (i + 1) as f32).collect();
        let src_ptr = src_host.as_ptr() as usize;
        let byte_len = src_host.len() * 4;
        let view_arr = Array::from_data_managed(
            src_host.as_ptr() as *const c_void,
            &[128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let mut shadow_dst = vec![0.0f32; 128];
        p.put_shadow_with_sources(
            shadow_dst.as_mut_ptr() as usize,
            byte_len,
            view_arr,
            vec![128],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            2,
            vec![(src_ptr, byte_len)],
        )
        .unwrap();

        // Transitive alias inheritance: consuming shadow_dst inherits `(src_ptr, byte_len)`.
        let (_, tok) = p
            .lookup(
                shadow_dst.as_mut_ptr() as usize,
                byte_len,
                &[128],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            )
            .unwrap()
            .expect("shadow hit");
        let mut inherited = Vec::new();
        p.extend_inherited_borrowed_sources(&[tok], &mut inherited);
        assert_eq!(inherited, vec![(src_ptr, byte_len)]);

        // Writing to `src_host` must detach `shadow_dst` into an owned MLX array first.
        p.invalidate_overlap(src_ptr, byte_len).unwrap();
        src_host.fill(-999.0);

        // Surviving shadow entry must still yield the original values, not `-999.0`.
        let (detached, _) = p
            .lookup(
                shadow_dst.as_mut_ptr() as usize,
                byte_len,
                &[128],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            )
            .unwrap()
            .expect("detached shadow still live");
        let mut h = VectorArray::new();
        h.append(detached.as_raw());
        mlx::eval(&h).unwrap();
        let got = unsafe { std::slice::from_raw_parts(detached.data_bytes() as *const f32, 128) };
        for (i, &v) in got.iter().enumerate() {
            assert!((v - (i + 1) as f32).abs() < 1e-6, "idx {i}: got {v}");
        }
        p.on_run_end().unwrap();
    }

    #[test]
    fn inplace_delta_materializes_single_consumer_shadow_before_release_on_gpu() {
        let (p, _) = confirmed_two_cluster_pipeline();
        p.on_run_start().unwrap();

        // Single-consumer shadow over `kv_buf` (`[2, 4, 2]`), while host `kv_buf` is still zeroed.
        let mut kv_buf = vec![0.0f32; 16];
        let kv_ptr = kv_buf.as_mut_ptr() as usize;
        let byte_len = kv_buf.len() * 4;
        let initial_vals: Vec<f32> = (10..26).map(|i| i as f32).collect();
        let init_arr = Array::from_data(
            initial_vals.as_ptr() as *const c_void,
            &[2, 4, 2],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        p.put_shadow(
            kv_ptr,
            byte_len,
            init_arr,
            vec![2, 4, 2],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();
        let (_, tok) = p
            .lookup(kv_ptr, byte_len, &[2, 4, 2], mlxsys::mlx_dtype__MLX_FLOAT32)
            .unwrap()
            .expect("single-consumer shadow hit");

        // Materialize BEFORE releasing `tok` so untouched rows land in host RAM first.
        p.materialize_if_present(kv_ptr, byte_len).unwrap();
        p.release_consumed(&[tok]);

        let updated_vals: Vec<f32> = (100..116).map(|i| i as f32).collect();
        let upd_arr = Array::from_data(
            updated_vals.as_ptr() as *const c_void,
            &[2, 4, 2],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let mut h = VectorArray::new();
        h.append(upd_arr.as_raw());
        mlx::eval(&h).unwrap();
        let co = ImmediateCopyOut {
            dst: kv_buf.as_mut_ptr() as *mut c_void,
            byte_len,
            shape: vec![2, 4, 2],
            array: upd_arr,
            delta: Some(DeltaWrite {
                axis: 1,
                offset: 2,
                count: 1,
                alias_ptr: kv_ptr,
                full_len: 0,
            }),
        };
        let gpu = Stream::new_default_gpu();
        p.execute_immediate_copy_or_quarantine(&co, gpu.as_raw())
            .unwrap();
        assert_eq!(
            kv_buf,
            vec![
                10.0, 11.0, 12.0, 13.0, 104.0, 105.0, 16.0, 17.0, // slab 0
                18.0, 19.0, 20.0, 21.0, 112.0, 113.0, 24.0, 25.0, // slab 1
            ]
        );
        p.on_run_end().unwrap();
    }

    static QUARANTINE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn quarantine_batches_locks_out_all_pipeline_operations() {
        let _lock = QUARANTINE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (p, _) = confirmed_two_cluster_pipeline();
        p.on_run_start().unwrap();
        let mut buf = vec![0.0f32; 16];
        let arr = Array::from_data(
            vec![1.0f32; 16].as_ptr() as *const c_void,
            &[16],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let mut h = VectorArray::new();
        h.append(arr.as_raw());
        p.put_shadow(
            buf.as_mut_ptr() as usize,
            buf.len() * 4,
            arr.retained().unwrap(),
            vec![16],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();
        let before_global = global_quarantine().lock().unwrap().len();
        p.quarantine_batches(vec![PendingBatch {
            eval_handles: h,
            pinned_inputs: vec![arr],
            borrowed_ranges: Vec::new(),
        }]);
        assert!(!p.is_run_active());
        {
            let run = p.run.lock().unwrap();
            assert!(run.quarantined);
            assert!(run.entries.is_empty());
        }
        assert_eq!(global_quarantine().lock().unwrap().len(), before_global + 1);
        assert!(p.on_run_end().is_err());
        assert!(p.on_run_start().is_err());
        assert!(p.is_quarantined());
        assert!(p.ensure_thread_or_demote().is_err());
        assert!(
            p.lookup(
                buf.as_mut_ptr() as usize,
                buf.len() * 4,
                &[16],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            )
            .is_err()
        );
        assert!(
            p.materialize_if_present(buf.as_mut_ptr() as usize, buf.len() * 4)
                .is_err()
        );
        assert!(
            p.invalidate_overlap(buf.as_mut_ptr() as usize, buf.len() * 4)
                .is_err()
        );
        let gpu = Stream::new_default_gpu();
        assert!(p.drain_if_switching_stream(gpu.as_raw()).is_err());
        assert!(p.abort_and_sync().is_err());
    }

    #[test]
    fn broadcast_and_transposed_shadows_materialize_copy_and_detach_row_contiguously_on_gpu() {
        let (p, _) = confirmed_two_cluster_pipeline();
        p.on_run_start().unwrap();
        let gpu = Stream::new_default_gpu();

        // 1. 0-stride broadcast over a borrowed host buffer: only 16 bytes of backing exist for
        //    a `[4, 4]` (64-byte) logical view! Must materialize exact logical row-major data
        //    without reading past the 16-byte backing, and detach cleanly before host mutation.
        let mut src_host = vec![10.0f32, 20.0, 30.0, 40.0];
        let src_ptr = src_host.as_mut_ptr() as usize;
        let src_bytes = src_host.len() * 4;
        let borrowed = Array::from_data_managed(
            src_host.as_ptr() as *const c_void,
            &[1, 4],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let mut bcast_raw = unsafe { mlxsys::mlx_array_new() };
        assert_eq!(
            unsafe {
                mlxsys::mlx_broadcast_to(
                    &mut bcast_raw,
                    borrowed.as_raw(),
                    [4, 4].as_ptr(),
                    2,
                    gpu.as_raw(),
                )
            },
            0
        );
        let bcast = Array::from_raw(bcast_raw);
        let mut h = VectorArray::new();
        h.append(bcast.as_raw());
        mlx::eval(&h).unwrap();
        assert!(!bcast.is_row_contiguous());

        let mut dst_mat = vec![0.0f32; 16];
        p.put_shadow_with_sources(
            dst_mat.as_mut_ptr() as usize,
            dst_mat.len() * 4,
            bcast.retained().unwrap(),
            vec![4, 4],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            2,
            vec![(src_ptr, src_bytes)],
        )
        .unwrap();
        // Detach before mutating `src_host`; the surviving shadow must keep `[10, 20, 30, 40]`!
        p.invalidate_overlap(src_ptr, src_bytes).unwrap();
        src_host.fill(999.0);
        p.materialize_if_present(dst_mat.as_mut_ptr() as usize, dst_mat.len() * 4)
            .unwrap();
        let expected_bcast = vec![
            10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0, 10.0, 20.0,
            30.0, 40.0,
        ];
        assert_eq!(dst_mat, expected_bcast);

        // 2. Column-major transposed view copied via immediate copy-out (full + delta).
        let base_vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let base_arr = Array::from_data(
            base_vals.as_ptr() as *const c_void,
            &[2, 3],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let mut tr_raw = unsafe { mlxsys::mlx_array_new() };
        assert_eq!(
            unsafe {
                mlxsys::mlx_transpose_axes(
                    &mut tr_raw,
                    base_arr.as_raw(),
                    [1, 0].as_ptr(),
                    2,
                    gpu.as_raw(),
                )
            },
            0
        );
        let tr = Array::from_raw(tr_raw);
        let mut h2 = VectorArray::new();
        h2.append(tr.as_raw());
        mlx::eval(&h2).unwrap();
        assert!(!tr.is_row_contiguous());

        let mut dst_copy = vec![0.0f32; 6];
        let co = ImmediateCopyOut {
            dst: dst_copy.as_mut_ptr() as *mut c_void,
            byte_len: dst_copy.len() * 4,
            shape: vec![3, 2],
            array: tr,
            delta: None,
        };
        p.execute_immediate_copy_or_quarantine(&co, gpu.as_raw())
            .unwrap();
        assert_eq!(dst_copy, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        p.on_run_end().unwrap();
    }

    #[test]
    fn foreign_thread_with_live_state_rejects_and_releases_serialize_on_owner_run_end() {
        let p = std::sync::Arc::new(confirmed_two_cluster_pipeline().0);
        assert!(p.enter_compute_guard().is_some());
        p.on_run_start().unwrap();
        let mut buf = vec![0.0f32; 8];
        let arr = Array::from_data(
            vec![7.0f32; 8].as_ptr() as *const c_void,
            &[8],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        p.put_shadow(
            buf.as_mut_ptr() as usize,
            buf.len() * 4,
            arr,
            vec![8],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();

        // A worker thread arriving when live shadow state exists on `owner_thread` must fail
        // cleanly WITHOUT touching `owner_thread`'s MLX streams or releasing `compute_serialize`.
        let p_worker = std::sync::Arc::clone(&p);
        let worker_err = std::thread::spawn(move || {
            let _gate = p_worker.enter_compute_guard();
            assert!(_gate.is_some());
            p_worker.ensure_thread_or_demote().unwrap_err()
        })
        .join()
        .unwrap();
        assert!(worker_err.contains("ONNXRUNTIME_EP_MLX_SHADOW_PIPELINE=0"));
        assert!(p.is_run_active());
        assert!(p.enter_compute_guard().is_some());
        assert!(buf.iter().all(|&v| v == 0.0));

        // Owner's `on_run_end` drains its own state cleanly and then releases `compute_serialize`.
        p.on_run_end().unwrap();
        assert!(!p.is_run_active());
        assert!(p.enter_compute_guard().is_none());

        // Subsequent runs remain permanently disabled.
        p.on_run_start().unwrap();
        assert!(!p.is_run_active());
        p.on_run_end().unwrap();
    }

    #[test]
    fn device_tensors_enabled_disables_shadow_pipelining() {
        let p = ShadowPipeline::new();
        p.record_root_graph(RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 5,
            has_subgraphs: false,
            root_outputs: HashSet::from(["out0".to_string()]),
            consumer_cluster_counts: HashMap::from([("mid0".to_string(), 1)]),
        });
        let c0_in = HashMap::from([("in0".to_string(), 0)]);
        let c0_out = HashMap::from([("mid0".to_string(), 0)]);
        let c1_in = HashMap::from([("mid0".to_string(), 0)]);
        let c1_out = HashMap::from([("out0".to_string(), 0)]);
        let boundaries = p.confirm_compiled_with_device_tensors(
            &[
                CompiledClusterBoundary {
                    ctx_input_names: &c0_in,
                    ctx_output_names: &c0_out,
                    raw_node_count: 3,
                },
                CompiledClusterBoundary {
                    ctx_input_names: &c1_in,
                    ctx_output_names: &c1_out,
                    raw_node_count: 2,
                },
            ],
            false,
            true,
        );
        assert!(
            boundaries
                .iter()
                .all(|b| b.output_consumer_counts.is_empty())
        );
        assert!(p.enter_compute_guard().is_none());
        p.on_run_start().unwrap();
        assert!(!p.is_run_active());
        p.on_run_end().unwrap();
    }

    #[test]
    fn ineligible_marked_at_ep_creation_blocks_shadow_activation() {
        // Simulates `MlxEp::new` calling `shadow.mark_ineligible()` when ORT session execution
        // mode is not `ORT_SEQUENTIAL` (e.g. `ORT_PARALLEL`).
        let p = ShadowPipeline::new();
        p.mark_ineligible();
        p.record_root_graph(RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 5,
            has_subgraphs: false,
            root_outputs: HashSet::from(["out0".to_string()]),
            consumer_cluster_counts: HashMap::from([("mid0".to_string(), 1)]),
        });
        let c0_in = HashMap::from([("in0".to_string(), 0)]);
        let c0_out = HashMap::from([("mid0".to_string(), 0)]);
        let c1_in = HashMap::from([("mid0".to_string(), 0)]);
        let c1_out = HashMap::from([("out0".to_string(), 0)]);
        let boundaries = p.confirm_compiled(
            &[
                CompiledClusterBoundary {
                    ctx_input_names: &c0_in,
                    ctx_output_names: &c0_out,
                    raw_node_count: 2,
                },
                CompiledClusterBoundary {
                    ctx_input_names: &c1_in,
                    ctx_output_names: &c1_out,
                    raw_node_count: 3,
                },
            ],
            false,
        );
        assert!(
            boundaries
                .iter()
                .all(|b| b.output_consumer_counts.is_empty())
        );
        assert!(p.enter_compute_guard().is_none());
        p.on_run_start().unwrap();
        assert!(!p.is_run_active());
        p.on_run_end().unwrap();
    }

    #[test]
    fn quarantined_batches_outlive_shadow_pipeline_drop() {
        let _lock = QUARANTINE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = global_quarantine().lock().unwrap().len();
        {
            let (p, _) = confirmed_two_cluster_pipeline();
            p.on_run_start().unwrap();
            let arr = Array::from_data(
                vec![3.0f32; 8].as_ptr() as *const c_void,
                &[8],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            );
            let mut h = VectorArray::new();
            h.append(arr.as_raw());
            p.quarantine_batches(vec![PendingBatch {
                eval_handles: h,
                pinned_inputs: vec![arr],
                borrowed_ranges: Vec::new(),
            }]);
            assert!(p.is_quarantined());
        }
        // Dropping the session's ShadowPipeline must NOT release the unproven batch.
        assert_eq!(global_quarantine().lock().unwrap().len(), before + 1);
    }

    #[test]
    fn reentrant_on_run_start_and_end_while_holding_compute_guard_do_not_deadlock() {
        let (p, _) = confirmed_two_cluster_pipeline();
        p.on_run_start().unwrap();
        assert!(p.is_run_active());

        // Populate live shadow state to confirm re-entrant lifecycle calls do not destroy it.
        let mut host = vec![0.0f32; 4];
        let src = Array::from_data(
            vec![1.0f32, 2.0, 3.0, 4.0].as_ptr() as *const c_void,
            &[4],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        p.put_shadow(
            host.as_mut_ptr() as usize,
            host.len() * 4,
            src,
            vec![4],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();

        // Simulate `Compute` holding the session-wide compute guard on the owner thread.
        let compute_guard = p.enter_compute_guard();
        assert!(compute_guard.is_some());
        // Re-entrant `enter_compute_guard` on the same thread must not self-deadlock.
        assert!(p.enter_compute_guard().is_none());

        // Nested `OnRunStart` from a callback during `Compute` must reject cleanly without
        // deadlocking or mutating active shadow state.
        let err = p.on_run_start().unwrap_err();
        assert!(err.contains("concurrent or re-entrant"));
        assert!(p.is_run_active());

        // Re-entrant `OnRunEnd` on the owner thread while `Compute` holds the guard must return
        // an error WITHOUT tearing down live shadow state or `active_runs`.
        let end_err = p.on_run_end().unwrap_err();
        assert!(end_err.contains("re-entrant OnRunEnd"));
        assert!(p.is_run_active());
        assert_eq!(p.run.lock().unwrap().entries.len(), 1);
        assert_eq!(p.run.lock().unwrap().active_runs, 1);

        drop(compute_guard);
        // After releasing the outer guard, the real `OnRunEnd` drains cleanly and `enter_compute_guard`
        // remains acquirable.
        p.on_run_end().unwrap();
        assert!(!p.is_run_active());
        assert!(p.enter_compute_guard().is_some());
    }

    #[test]
    fn foreign_thread_on_run_end_drains_work_disables_shadowing_and_errors() {
        // Match CreateEpFactories: fallible MLX calls must return errors instead of exiting.
        crate::mlx::install_error_handler();
        // Case A: foreign-thread OnRunEnd when no thread-local MLX stream has been recorded yet.
        // State is cleared, future shadowing is permanently disabled, and compute_serialize is
        // released without entering quarantine.
        {
            let (p, _) = confirmed_two_cluster_pipeline();
            let p = std::sync::Arc::new(p);
            p.on_run_start().unwrap();
            let mut host = [0.0f32; 4];
            let arr = Array::from_data(
                [1.0f32, 2.0, 3.0, 4.0].as_ptr() as *const c_void,
                &[4],
                mlxsys::mlx_dtype__MLX_FLOAT32,
            );
            p.put_shadow(
                host.as_mut_ptr() as usize,
                host.len() * 4,
                arr,
                vec![4],
                mlxsys::mlx_dtype__MLX_FLOAT32,
                1,
            )
            .unwrap();
            let p_foreign = std::sync::Arc::clone(&p);
            let err = std::thread::spawn(move || p_foreign.on_run_end().unwrap_err())
                .join()
                .unwrap();
            assert!(err.contains("different thread"));
            assert!(!p.is_run_active());
            assert!(!p.may_shadow());
            assert!(!p.is_quarantined());
            assert!(p.enter_compute_guard().is_none());
            let run = p.run.lock().unwrap();
            assert_eq!(run.active_runs, 0);
            assert!(run.entries.is_empty());
        }

        // Case B: foreign-thread OnRunEnd with a submitted GPU batch on the owner thread's MLX
        // stream. `mlx::eval` drains the batch before returning, and because MLX forbids
        // synchronizing another thread's stream, the unproven batch is retained in process
        // quarantine (`is_quarantined() == true`) rather than unsafely dropped.
        let _lock = QUARANTINE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = global_quarantine().lock().unwrap().len();
        let (p, _) = confirmed_two_cluster_pipeline();
        let p = std::sync::Arc::new(p);
        p.on_run_start().unwrap();
        assert!(p.is_run_active());

        let gpu = Stream::new_default_gpu();
        let input = Array::from_data(
            [1.0f32, 2.0, 3.0, 4.0].as_ptr() as *const c_void,
            &[4],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let mut out_raw = mlxsys::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        assert_eq!(
            unsafe { mlxsys::mlx_add(&mut out_raw, input.as_raw(), input.as_raw(), gpu.as_raw()) },
            0
        );
        let out = Array::from_raw(out_raw);
        let mut handles = VectorArray::new();
        handles.append(out.as_raw());
        assert_eq!(unsafe { mlxsys::mlx_async_eval(handles.as_raw()) }, 0);

        let mut host = [0.0f32; 4];
        p.put_shadow(
            host.as_mut_ptr() as usize,
            host.len() * 4,
            out.retained().unwrap(),
            vec![4],
            mlxsys::mlx_dtype__MLX_FLOAT32,
            1,
        )
        .unwrap();
        p.record_submitted_batch(gpu.as_raw(), handles, vec![input, out], Vec::new())
            .unwrap();
        assert_eq!(p.run.lock().unwrap().pending_batches.len(), 1);
        assert_eq!(p.run.lock().unwrap().active_streams.len(), 1);

        let p_foreign = std::sync::Arc::clone(&p);
        let err = std::thread::spawn(move || p_foreign.on_run_end().unwrap_err())
            .join()
            .unwrap();
        assert!(err.contains("different thread"));
        assert!(!p.is_run_active());
        assert!(!p.may_shadow());
        assert!(p.is_quarantined());
        assert!(global_quarantine().lock().unwrap().len() > before);
        {
            let run = p.run.lock().unwrap();
            assert_eq!(run.active_runs, 0);
            assert!(run.entries.is_empty());
            assert!(run.pending_batches.is_empty());
            assert!(run.active_streams.is_empty());
        }
    }

    #[test]
    fn ensure_row_contiguous_array_materializes_transposed_and_broadcast_views() {
        let gpu = Stream::new_default_gpu();
        let base = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let base_arr = Array::from_data(
            base.as_ptr() as *const c_void,
            &[2, 3],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let mut tr_raw = mlxsys::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        assert_eq!(
            unsafe {
                mlxsys::mlx_transpose_axes(
                    &mut tr_raw,
                    base_arr.as_raw(),
                    [1, 0].as_ptr(),
                    2,
                    gpu.as_raw(),
                )
            },
            0
        );
        let tr = Array::from_raw(tr_raw);
        let mut h = VectorArray::new();
        h.append(tr.as_raw());
        mlx::eval(&h).unwrap();
        assert!(!tr.is_row_contiguous());

        let contig = ensure_row_contiguous_array(&tr, Some(gpu.as_raw()), None, false)
            .unwrap()
            .expect("transposed array must materialize a row-contiguous copy");
        assert!(contig.is_row_contiguous());
        let got = unsafe { std::slice::from_raw_parts(contig.data_bytes() as *const f32, 6) };
        assert_eq!(got, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        // Already row-contiguous arrays take the zero-allocation fast path.
        assert!(
            ensure_row_contiguous_array(&contig, Some(gpu.as_raw()), None, false)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn env_disable_on_run_start_permanently_locks_out_future_shadowing() {
        let (p, _) = confirmed_two_cluster_pipeline();
        assert!(p.may_shadow());

        // Active shadowed run keeps `may_shadow() == true` throughout so mid-run env flips cannot
        // switch `initializer_array` to unowned `from_data_managed`.
        p.on_run_start_with_flags(true, false).unwrap();
        assert!(p.is_run_active());
        assert!(p.may_shadow());
        p.on_run_end().unwrap();
        assert!(p.may_shadow());

        // Running once with shadowing disabled permanently locks `may_shadow()` to `false`,
        // preventing unowned initializers cached during this run from entering a later shadowed run.
        p.on_run_start_with_flags(false, false).unwrap();
        assert!(!p.is_run_active());
        assert!(!p.may_shadow());
        p.on_run_end().unwrap();
        assert!(!p.may_shadow());

        // Toggling the env flag back on must NOT re-enable shadowing for this session.
        p.on_run_start_with_flags(true, false).unwrap();
        assert!(!p.is_run_active());
        assert!(!p.may_shadow());
        p.on_run_end().unwrap();
    }

    #[test]
    fn sync_or_quarantine_failed_eval_synchronizes_live_stream() {
        let (p, _) = confirmed_two_cluster_pipeline();
        let gpu = Stream::new_default_gpu();
        let arr = Array::from_data(
            vec![1.0f32; 4].as_ptr() as *const c_void,
            &[4],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let mut handles = VectorArray::new();
        handles.append(arr.as_raw());
        assert!(p.sync_or_quarantine_failed_eval(gpu.as_raw(), handles, vec![arr], Vec::new()));
        assert!(!p.is_quarantined());

        let arr2 = Array::from_data(
            vec![2.0f32; 4].as_ptr() as *const c_void,
            &[4],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let mut handles2 = VectorArray::new();
        handles2.append(arr2.as_raw());
        assert!(sync_or_quarantine_unowned_eval(
            gpu.as_raw(),
            handles2,
            vec![arr2],
            Vec::new()
        ));
    }

    #[test]
    fn verify_unowned_sync_or_abort_allows_empty_or_synced_buffers() {
        let gpu = Stream::new_default_gpu();
        // Empty `unowned` never aborts even when `sync_ok` is false (owned/refcounted inputs are
        // retained by quarantine instead).
        verify_unowned_sync_or_abort(gpu.as_raw(), false, &[], "empty unowned test");

        // Non-empty `unowned` succeeds cleanly when `sync_ok` is true and default streams sync.
        let backing = vec![4.0f32; 4096];
        let arr = Array::from_data_managed(
            backing.as_ptr().cast(),
            &[4096],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let unowned = vec![arr];
        verify_unowned_sync_or_abort(gpu.as_raw(), true, &unowned, "synced unowned test");
        drop(unowned);
        drop(backing);
    }

    #[test]
    fn ensure_row_contiguous_array_failed_sync_checks_unretained_source_and_retains_owned_source() {
        let gpu = Stream::new_default_gpu();
        let backing = [1.0f32, 2.0, 3.0, 4.0];
        let src = Array::from_data_managed(
            backing.as_ptr().cast(),
            &[2, 2],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let tr = {
            let mut raw = unsafe { mlxsys::mlx_array_new() };
            assert_eq!(
                unsafe { mlxsys::mlx_transpose(&mut raw, src.as_raw(), gpu.as_raw()) },
                0
            );
            let arr = Array::from_raw(raw);
            let mut ev = VectorArray::new();
            ev.append(arr.as_raw());
            crate::mlx::eval(&ev).expect("eval transposed view");
            arr
        };
        assert!(!tr.is_row_contiguous());

        // Case 1: unretained source + failed sync must report a fatal sync error (abort guard)
        // and must NOT pin the unowned source into quarantine.
        let contig1 = tr.to_row_contiguous(gpu.as_raw()).unwrap();
        let mut v1 = VectorArray::new();
        v1.append(contig1.as_raw());
        let mut pinned_len = 0usize;
        let err = finalize_failed_contiguous_eval(
            &tr,
            contig1,
            gpu.as_raw(),
            false,
            v1,
            |_, _, pinned| {
                pinned_len = pinned.len();
                false
            },
        )
        .expect_err("unretained source with failed sync must trigger abort guard");
        assert_eq!(pinned_len, 1);
        assert!(err.contains("ensure_row_contiguous_array"));

        // Case 2: retained owned source + failed sync pins both `contig` and source and succeeds
        // without aborting.
        let owned_src = Array::from_data(
            backing.as_ptr().cast(),
            &[2, 2],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        );
        let owned_tr = {
            let mut raw = unsafe { mlxsys::mlx_array_new() };
            assert_eq!(
                unsafe { mlxsys::mlx_transpose(&mut raw, owned_src.as_raw(), gpu.as_raw()) },
                0
            );
            Array::from_raw(raw)
        };
        let contig2 = owned_tr.to_row_contiguous(gpu.as_raw()).unwrap();
        let mut v2 = VectorArray::new();
        v2.append(contig2.as_raw());
        let mut owned_pinned_len = 0usize;
        finalize_failed_contiguous_eval(
            &owned_tr,
            contig2,
            gpu.as_raw(),
            true,
            v2,
            |_, _, pinned| {
                owned_pinned_len = pinned.len();
                false
            },
        )
        .expect("retained source is safe to quarantine without aborting");
        assert_eq!(owned_pinned_len, 2);

        // Case 3: unretained source + proven sync succeeds cleanly.
        let contig3 = tr.to_row_contiguous(gpu.as_raw()).unwrap();
        let mut v3 = VectorArray::new();
        v3.append(contig3.as_raw());
        finalize_failed_contiguous_eval(&tr, contig3, gpu.as_raw(), false, v3, |s, h, p| {
            sync_or_quarantine_unowned_eval(s, h, p, Vec::new())
        })
        .expect("proven stream sync allows safe cleanup of unretained source");
    }
}
