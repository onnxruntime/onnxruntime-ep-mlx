//! Explicit integration-test fixture; absent from ordinary plugin builds.
use crate::{
    mlx::Stream,
    resources::OperationResources,
    sys::{mlx, ort},
};
use std::{
    ffi::{c_char, c_void},
    sync::{Arc, Mutex},
};

unsafe extern "C" {
    fn nxrt_mlx_probe_storage_contract(error: *mut c_char, capacity: usize) -> i32;
    fn nxrt_mlx_probe_create(mode: i32) -> *mut c_void;
    fn nxrt_mlx_probe_destroy(raw: *mut c_void);
    fn nxrt_mlx_probe_open(raw: *mut c_void);
    fn nxrt_mlx_probe_encoded(raw: *mut c_void) -> i32;
    fn nxrt_mlx_probe_output_donatable(raw: *mut c_void) -> i32;
    fn nxrt_mlx_probe_donation_reused(raw: *mut c_void) -> i32;
    fn nxrt_mlx_probe_result(raw: *mut c_void, value: *mut f32) -> i32;
    fn nxrt_mlx_probe_submit(
        raw: *mut c_void,
        input: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
}
struct Probe {
    raw: usize,
    mode: u32,
}
impl Drop for Probe {
    fn drop(&mut self) {
        unsafe { nxrt_mlx_probe_destroy(self.raw as *mut c_void) };
    }
}
// The native control uses atomics and a Metal shared event; MLX evaluation is
// still restricted to the normal run-owner thread.
static ACTIVE: Mutex<Option<Arc<Probe>>> = Mutex::new(None);

/// # Safety
/// Supply a writable error buffer of `capacity` bytes, or null with zero size.
/// Run this explicit ownership fixture before creating the inference worker.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_storage_contract(
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe { nxrt_mlx_probe_storage_contract(error, capacity) }
}

/// # Safety
/// Use only a live probe handle from this fixture, on coordinated test threads;
/// keep writable outputs valid and release each handle exactly once after Run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_install(
    mode: u32,
    out: *mut *const c_void,
) -> i32 {
    if out.is_null() || !(1..=5).contains(&mode) {
        return 1;
    }
    unsafe {
        *out = std::ptr::null();
    }
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    if active.is_some() {
        return 2;
    }
    let raw = unsafe { nxrt_mlx_probe_create(mode as i32) };
    if raw.is_null() {
        return 3;
    }
    let probe = Arc::new(Probe {
        raw: raw as usize,
        mode,
    });
    *active = Some(probe.clone());
    unsafe {
        *out = Arc::into_raw(probe).cast();
    }
    0
}
/// # Safety
/// Use only a live probe handle from this fixture, on coordinated test threads;
/// keep writable outputs valid and release each handle exactly once after Run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_encoded(raw: *const c_void) -> i32 {
    unsafe { nxrt_mlx_probe_encoded((&*raw.cast::<Probe>()).raw as *mut c_void) }
}
/// # Safety
/// Keep the fixture's original live control handle valid during this query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_output_donatable(raw: *const c_void) -> i32 {
    unsafe { nxrt_mlx_probe_output_donatable((&*raw.cast::<Probe>()).raw as *mut c_void) }
}
/// # Safety
/// Keep the fixture's original live control handle valid during this query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_donation_reused(raw: *const c_void) -> i32 {
    unsafe { nxrt_mlx_probe_donation_reused((&*raw.cast::<Probe>()).raw as *mut c_void) }
}
/// # Safety
/// Use only a live probe handle from this fixture, on coordinated test threads;
/// keep writable outputs valid and release each handle exactly once after Run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_open(raw: *const c_void) {
    unsafe { nxrt_mlx_probe_open((&*raw.cast::<Probe>()).raw as *mut c_void) }
}
/// # Safety
/// Use only a live probe handle from this fixture, on coordinated test threads;
/// keep writable outputs valid and release each handle exactly once after Run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_result(
    raw: *const c_void,
    value: *mut f32,
) -> i32 {
    unsafe { nxrt_mlx_probe_result((&*raw.cast::<Probe>()).raw as *mut c_void, value) }
}
/// # Safety
/// Use only a live probe handle from this fixture, on coordinated test threads;
/// keep writable outputs valid and release each handle exactly once after Run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_release(raw: *const c_void) {
    let probe = unsafe { Arc::from_raw(raw.cast::<Probe>()) };
    unsafe { nxrt_mlx_probe_open(probe.raw as *mut c_void) };
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    if active.as_ref().is_some_and(|p| Arc::ptr_eq(p, &probe)) {
        active.take();
    }
}

pub(crate) fn fail_join() -> bool {
    ACTIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|p| p.mode == 3)
}
/// Run only on the normal Compute thread, inside its scope and run gate. The
/// temporary array is dropped after async encode; native Data must pin its real
/// original owner until the blocked command buffer completes.
pub(crate) unsafe fn inject(
    resources: &OperationResources,
    api: *const ort::OrtApi,
    context: *mut ort::OrtKernelContext,
    stream: &Stream,
) -> Result<(), String> {
    let probe = ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let Some(probe) = probe else {
        return Ok(());
    };
    let owner = resources
        .retain_input_backing(0)?
        .ok_or("completion probe needs an explicitly registered original input owner")?;
    let (shape, dtype) =
        crate::engine::read_ctx_input_metadata(api, context, 0).map_err(|e| e.to_string())?;
    let shape = shape
        .into_iter()
        .map(|n| {
            i32::try_from(n).map_err(|_| "completion probe input dimension exceeds i32".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let input = owner
        .import(&shape, crate::engine::mlx_dtype_from_onnx(dtype))?
        .ok_or("completion probe input does not support an actual Metal import")?;
    let mut error = [0; 1024];
    let status = unsafe {
        nxrt_mlx_probe_submit(
            probe.raw as *mut c_void,
            input.as_raw(),
            stream.as_raw(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status != 0 {
        return Err(format!(
            "completion probe: {}",
            unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy()
        ));
    }
    if probe.mode == 2 {
        panic!("injected completion panic after async encode");
    }
    Err("injected completion error after async encode".into())
}
