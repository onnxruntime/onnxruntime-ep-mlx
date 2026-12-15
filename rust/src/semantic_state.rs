//! Optional cold semantic declaration for a concrete MLX compiled partition.
//! This table adds no Run callback, cache, reservation, or ownership protocol.
use crate::{registry::SemanticState, sys::ort};
use std::ffi::c_char;

const VERSION: u32 = 1;

#[repr(C)]
pub(crate) struct SemanticStateApi {
    struct_size: u32,
    version: u32,
    query: Option<
        unsafe extern "C" fn(*const ort::OrtNodeComputeInfo, *mut u32, *mut c_char, usize) -> i32,
    >,
}

static API: SemanticStateApi = SemanticStateApi {
    struct_size: std::mem::size_of::<SemanticStateApi>() as u32,
    version: VERSION,
    query: Some(query),
};

unsafe fn message(output: *mut c_char, capacity: usize, text: &str) {
    if !output.is_null() && capacity != 0 {
        let bytes = text.as_bytes();
        let count = bytes.len().min(capacity - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), output.cast(), count);
            *output.add(count) = 0;
        }
    }
}

/// # Safety
/// The compute info is a live Compile result; output/error point to writable
/// storage of their declared extents. No pointer is retained after this query.
unsafe extern "C" fn query(
    info: *const ort::OrtNodeComputeInfo,
    kind: *mut u32,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    if !kind.is_null() {
        unsafe { *kind = SemanticState::Unknown as u32 };
    }
    unsafe { message(error, capacity, "") };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if kind.is_null() {
            return Err(
                "MLX semantic query: output kind is null; supply writable uint32_t storage".into(),
            );
        }
        unsafe { crate::runtime::semantic_state(info) }
    }));
    match result {
        Ok(Ok((value, cause))) => {
            unsafe {
                *kind = value as u32;
                message(error, capacity, &cause);
            }
            0
        }
        Ok(Err(cause)) => {
            unsafe { message(error, capacity, &cause) };
            -1
        }
        Err(_) => {
            unsafe {
                message(
                    error,
                    capacity,
                    "MLX semantic query panicked; declaration remains Unknown; discard the compiled partition and reload",
                )
            };
            -1
        }
    }
}

/// Negotiate the optional v1 table, without touching an ORT API or global state.
///
/// # Safety
/// `out` points to writable table-pointer storage; error is null or names the
/// writable `capacity`-byte buffer. The returned immutable table lives with this library.
#[cfg_attr(nxrt_resources, unsafe(no_mangle))]
pub(crate) unsafe extern "C" fn nxrt_get_semantic_state_api(
    version: u32,
    out: *mut *const SemanticStateApi,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    if !out.is_null() {
        unsafe { *out = std::ptr::null() };
    }
    unsafe { message(error, capacity, "") };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            return Err("MLX semantic getter: output table pointer is null; supply writable pointer storage".to_string());
        }
        if version != VERSION {
            return Err(format!(
                "MLX semantic getter: unsupported version {version}; request version {VERSION} or retain Unknown semantics"
            ));
        }
        unsafe { *out = &API };
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(cause)) => {
            unsafe { message(error, capacity, &cause) };
            -1
        }
        Err(_) => {
            if !out.is_null() {
                unsafe { *out = std::ptr::null() };
            }
            unsafe {
                message(
                    error,
                    capacity,
                    "MLX semantic getter panicked; table is unavailable; retain Unknown semantics",
                )
            };
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn getter_requires_exact_version_and_bounds_its_failure_message() {
        let mut api = std::ptr::null();
        let mut error = [0x7f_i8; 9];
        assert_eq!(
            unsafe { nxrt_get_semantic_state_api(2, &mut api, error.as_mut_ptr(), 8) },
            -1
        );
        assert!(api.is_null());
        assert_eq!(error[7], 0);
        assert_eq!(error[8], 0x7f);
        assert_eq!(
            unsafe { nxrt_get_semantic_state_api(1, &mut api, error.as_mut_ptr(), error.len()) },
            0
        );
        let table = unsafe { &*api };
        assert_eq!(table.version, 1);
        assert_eq!(
            table.struct_size as usize,
            std::mem::size_of::<SemanticStateApi>()
        );
        assert!(table.query.is_some());
        let mut kind = 99;
        assert_eq!(
            unsafe {
                table.query.unwrap()(std::ptr::null(), &mut kind, error.as_mut_ptr(), error.len())
            },
            -1
        );
        assert_eq!(kind, SemanticState::Unknown as u32);
        assert_eq!(
            unsafe {
                nxrt_get_semantic_state_api(1, std::ptr::null_mut(), std::ptr::null_mut(), 0)
            },
            -1
        );
    }
}
