//! ORT Plugin EP ABI and lifecycle shell.
//!
//! This module is deliberately small: it owns the `OrtEp` vtable, performs the
//! minimal ABI casts and FFI panic guards, and delegates capability policy,
//! compilation state, and execution to their focused modules. Fused plans resolve
//! MLX streams on their run thread and never retain ORT pointers.

use std::ffi::{CStr, CString, c_char};
use std::ptr;
use std::sync::Arc;

use crate::config::SessionExecutionMode;
use crate::factory::ORT_API_VERSION;
use crate::runtime::{ParallelWorker, SessionQuarantine};
use crate::shadow::ShadowPipeline;
use crate::sys::ort;

pub struct SessionConfig {
    pub enable_compile: bool,
    pub int8_nax_fast: Option<bool>,
    pub nax_prescale: Option<bool>,
    pub execution_mode: SessionExecutionMode,
}

#[repr(C)]
pub struct MlxEp {
    base: ort::OrtEp,
    ort_api: *const ort::OrtApi,
    ep_api: *const ort::OrtEpApi,
    name: CString,
    enable_compile: bool,
    int8_nax_fast: Option<bool>,
    nax_prescale: Option<bool>,
    memory_info: *mut ort::OrtMemoryInfo,
    quarantine: Arc<SessionQuarantine>,
    shadow: Arc<ShadowPipeline>,
    parallel_worker: Option<Arc<ParallelWorker>>,
}

impl MlxEp {
    pub fn new(
        ort_api: *const ort::OrtApi,
        ep_api: *const ort::OrtEpApi,
        name: &CStr,
        _logger: *const ort::OrtLogger,
        config: SessionConfig,
        memory_info: *mut ort::OrtMemoryInfo,
    ) -> Box<Self> {
        let mut base: ort::OrtEp = unsafe { std::mem::zeroed() };
        base.ort_version_supported = ORT_API_VERSION;
        base.GetName = Some(get_name);
        base.GetCapability = Some(get_capability);
        base.Compile = Some(compile);
        base.ReleaseNodeComputeInfos = Some(release_node_compute_infos);
        base.GetDefaultMemoryDevice = Some(get_default_memory_device);
        base.OnRunStart = Some(on_run_start);
        base.OnRunEnd = Some(on_run_end);
        let shadow = Arc::new(ShadowPipeline::new());
        if config.execution_mode != SessionExecutionMode::Sequential {
            // Non-sequential execution modes (including `ORT_PARALLEL`) may dispatch subgraphs
            // across worker threads; disable cross-subgraph shadowing before execution.
            shadow.mark_ineligible();
        }
        let parallel_worker = (config.execution_mode == SessionExecutionMode::Parallel)
            .then(|| Arc::new(ParallelWorker::new()));
        Box::new(Self {
            base,
            ort_api,
            ep_api,
            name: name.to_owned(),
            enable_compile: config.enable_compile,
            int8_nax_fast: config.int8_nax_fast,
            nax_prescale: config.nax_prescale,
            memory_info,
            quarantine: Arc::new(SessionQuarantine::new()),
            shadow,
            parallel_worker,
        })
    }

    pub fn as_ptr(self: Box<Self>) -> *mut ort::OrtEp {
        Box::into_raw(self).cast()
    }
}

// MlxEp is dropped exactly once from factory::release_ep. Trace export is process-cumulative and is finalized on EP teardown.
impl Drop for MlxEp {
    fn drop(&mut self) {
        let tracer = crate::trace::tracer();
        tracer.log_slowest_ops();
        tracer.log_summary();
        tracer.export();
        if !self.memory_info.is_null() {
            unsafe { ((*self.ort_api).ReleaseMemoryInfo.unwrap())(self.memory_info) };
        }
    }
}

#[inline]
unsafe fn this(ep: *const ort::OrtEp) -> *const MlxEp {
    ep.cast()
}

unsafe extern "C" fn get_name(ep: *const ort::OrtEp) -> *const c_char {
    unsafe { (*this(ep)).name.as_ptr() }
}

unsafe extern "C" fn get_default_memory_device(
    ep: *const ort::OrtEp,
    device: *mut *const ort::OrtMemoryDevice,
) -> *mut ort::OrtStatus {
    unsafe {
        let ep = &*this(ep);
        *device = if ep.memory_info.is_null() {
            ptr::null()
        } else {
            ((*ep.ep_api).MemoryInfo_GetMemoryDevice.unwrap())(ep.memory_info)
        };
        ptr::null_mut()
    }
}

unsafe extern "C" fn get_capability(
    ep: *mut ort::OrtEp,
    graph: *const ort::OrtGraph,
    support: *mut ort::OrtEpGraphSupportInfo,
) -> *mut ort::OrtStatus {
    let ep = unsafe { &*this(ep) };
    unsafe {
        crate::guard_ffi_status(ep.ort_api, "get_capability", || {
            crate::capability::get_capability(
                ep.ort_api,
                ep.ep_api,
                graph,
                support,
                ep.enable_compile,
                &ep.shadow,
            )
        })
    }
}

unsafe extern "C" fn on_run_start(
    ep: *mut ort::OrtEp,
    _run_options: *const ort::OrtRunOptions,
) -> *mut ort::OrtStatus {
    let ep = unsafe { &*this(ep) };
    unsafe {
        crate::guard_ffi_status(ep.ort_api, "on_run_start", || {
            match ep.shadow.on_run_start() {
                Ok(()) => ptr::null_mut(),
                Err(message) => {
                    let api = &*ep.ort_api;
                    let msg =
                        CString::new(format!("MLX shadow pipeline OnRunStart failed: {message}"))
                            .unwrap_or_else(|_| {
                                CString::new("MLX shadow pipeline OnRunStart failed").unwrap()
                            });
                    (api.CreateStatus.unwrap())(ort::OrtErrorCode_ORT_EP_FAIL, msg.as_ptr())
                }
            }
        })
    }
}

unsafe extern "C" fn on_run_end(
    ep: *mut ort::OrtEp,
    _run_options: *const ort::OrtRunOptions,
    _sync_stream: bool,
) -> *mut ort::OrtStatus {
    let ep = unsafe { &*this(ep) };
    unsafe {
        crate::guard_ffi_status(ep.ort_api, "on_run_end", || match ep.shadow.on_run_end() {
            Ok(()) => ptr::null_mut(),
            Err(message) => {
                ep.quarantine.invalidate();
                let api = &*ep.ort_api;
                let msg = CString::new(format!("MLX shadow pipeline OnRunEnd failed: {message}"))
                    .unwrap_or_else(|_| {
                        CString::new("MLX shadow pipeline OnRunEnd failed").unwrap()
                    });
                (api.CreateStatus.unwrap())(ort::OrtErrorCode_ORT_EP_FAIL, msg.as_ptr())
            }
        })
    }
}

unsafe extern "C" fn compile(
    ep: *mut ort::OrtEp,
    graphs: *mut *const ort::OrtGraph,
    fused_nodes: *mut *const ort::OrtNode,
    count: usize,
    node_compute_infos: *mut *mut ort::OrtNodeComputeInfo,
    _ep_context_nodes: *mut *mut ort::OrtNode,
) -> *mut ort::OrtStatus {
    let ep = unsafe { &*this(ep) };
    unsafe {
        crate::guard_ffi_status(ep.ort_api, "compile", || {
            crate::runtime::compile(
                ep.ort_api,
                crate::runtime::CompileOptions {
                    enable_compile: ep.enable_compile,
                    int8_nax_fast: ep.int8_nax_fast,
                    nax_prescale: ep.nax_prescale,
                    quarantine: Arc::clone(&ep.quarantine),
                    shadow: Arc::clone(&ep.shadow),
                    parallel_worker: ep.parallel_worker.clone(),
                },
                graphs,
                fused_nodes,
                count,
                node_compute_infos,
            )
        })
    }
}

unsafe extern "C" fn release_node_compute_infos(
    _ep: *mut ort::OrtEp,
    infos: *mut *mut ort::OrtNodeComputeInfo,
    count: usize,
) {
    unsafe { crate::runtime::release_node_compute_infos(infos, count) }
}
