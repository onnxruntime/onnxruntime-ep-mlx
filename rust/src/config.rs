//! Session-local options read while ORT owns the session configuration.

use std::ffi::{CStr, CString};
use std::ptr;

use crate::sys::ort;

unsafe fn invalid(api: &ort::OrtApi, key: &CStr, detail: &str) -> *mut ort::OrtStatus {
    let message = CString::new(format!(
        "MLX session option {}: {detail}",
        key.to_string_lossy()
    ))
    .unwrap();
    unsafe { (api.CreateStatus.unwrap())(ort::OrtErrorCode_ORT_INVALID_ARGUMENT, message.as_ptr()) }
}

/// Copy a session setting; no borrowed ORT storage escapes the call.
pub(crate) unsafe fn value(
    api: &ort::OrtApi,
    options: *const ort::OrtSessionOptions,
    key: &CStr,
) -> Result<Option<String>, *mut ort::OrtStatus> {
    if options.is_null() {
        return Ok(None);
    }
    let mut present = 0;
    let status =
        unsafe { (api.HasSessionConfigEntry.unwrap())(options, key.as_ptr(), &mut present) };
    if !status.is_null() {
        return Err(status);
    }
    if present == 0 {
        return Ok(None);
    }
    let get = api.GetSessionConfigEntry.unwrap();
    let mut size = 0;
    let status = unsafe { get(options, key.as_ptr(), ptr::null_mut(), &mut size) };
    if !status.is_null() {
        return Err(status);
    }
    let mut bytes = vec![0u8; size];
    let status = unsafe { get(options, key.as_ptr(), bytes.as_mut_ptr().cast(), &mut size) };
    if !status.is_null() {
        return Err(status);
    }
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    match std::str::from_utf8(&bytes[..end]) {
        Ok(value) => Ok(Some(value.to_owned())),
        Err(_) => Err(unsafe { invalid(api, key, "value must be UTF-8") }),
    }
}

fn parse_bool(value: &str) -> Result<bool, &'static str> {
    match value {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err("expected 0 or 1"),
    }
}

pub(crate) unsafe fn boolean(
    api: &ort::OrtApi,
    options: *const ort::OrtSessionOptions,
    key: &CStr,
) -> Result<Option<bool>, *mut ort::OrtStatus> {
    match unsafe { value(api, options, key)? } {
        None => Ok(None),
        Some(value) => parse_bool(&value)
            .map(Some)
            .map_err(|detail| unsafe { invalid(api, key, detail) }),
    }
}

fn parse_env_default_on(value: Option<&std::ffi::OsStr>) -> bool {
    !value.is_some_and(|v| {
        v.to_str().is_some_and(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
    })
}

/// Resolves a default-on boolean feature toggle: an explicit session option takes precedence;
/// otherwise the named environment variable disables the feature on `0`/`false`/`off`/`no`.
pub(crate) fn env_flag_default_on(name: &str) -> bool {
    parse_env_default_on(std::env::var_os(name).as_deref())
}

/// Resolves a default-on boolean setting where a session option overrides an environment variable.
pub(crate) fn session_or_env_default_on(session_override: Option<bool>, env_name: &str) -> bool {
    session_override.unwrap_or_else(|| env_flag_default_on(env_name))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SessionExecutionMode {
    Sequential,
    Parallel,
    Unknown,
}

fn is_sequential_mode_str(value: &str) -> bool {
    value.eq_ignore_ascii_case("sequential")
        || value.eq_ignore_ascii_case("ort_sequential")
        || value == "0"
}

fn is_parallel_mode_str(value: &str) -> bool {
    value.eq_ignore_ascii_case("parallel")
        || value.eq_ignore_ascii_case("ort_parallel")
        || value == "1"
}

/// Inspects the session execution mode from `OrtSessionOptions`.
/// - `Sequential`: confirmed `ORT_SEQUENTIAL` with no non-sequential `session.execution_mode` override.
/// - `Parallel`: confirmed `ORT_PARALLEL` or a parallel `session.execution_mode` config entry.
/// - `Unknown`: null options, unavailable C-API getter, or unrecognized config string (shadowing fails closed).
pub(crate) unsafe fn session_execution_mode(
    api: &ort::OrtApi,
    options: *const ort::OrtSessionOptions,
) -> Result<SessionExecutionMode, *mut ort::OrtStatus> {
    if options.is_null() {
        return Ok(SessionExecutionMode::Unknown);
    }
    let Some(get_mode) = api.GetSessionExecutionMode else {
        return Ok(SessionExecutionMode::Unknown);
    };
    let mut mode: ort::ExecutionMode = ort::ExecutionMode_ORT_PARALLEL;
    let status = unsafe { get_mode(options, &mut mode) };
    if !status.is_null() {
        return Err(status);
    }
    if mode != ort::ExecutionMode_ORT_SEQUENTIAL {
        return Ok(SessionExecutionMode::Parallel);
    }
    match unsafe { value(api, options, c"session.execution_mode")? } {
        None => Ok(SessionExecutionMode::Sequential),
        Some(mode_str) if is_sequential_mode_str(&mode_str) => Ok(SessionExecutionMode::Sequential),
        Some(mode_str) if is_parallel_mode_str(&mode_str) => Ok(SessionExecutionMode::Parallel),
        Some(_) => Ok(SessionExecutionMode::Unknown),
    }
}

#[cfg(test)]
mod tests {
    use super::{is_parallel_mode_str, is_sequential_mode_str, parse_bool, parse_env_default_on};

    #[test]
    fn boolean_settings_accept_only_zero_and_one() {
        assert_eq!(parse_bool("0"), Ok(false));
        assert_eq!(parse_bool("1"), Ok(true));
        for value in ["", "true", "false", "2", "-1", " 1", "01"] {
            assert!(parse_bool(value).is_err(), "{value:?}");
        }
    }

    #[test]
    fn env_default_on_parser_disables_only_explicit_falsy_values() {
        use std::ffi::OsStr;
        assert!(parse_env_default_on(None));
        for on in ["", "1", "true", "TRUE", "on", "yes", "  1  "] {
            assert!(parse_env_default_on(Some(OsStr::new(on))), "{on:?}");
        }
        for off in ["0", "false", "FALSE", "off", "OFF", "no", "NO", " 0 "] {
            assert!(!parse_env_default_on(Some(OsStr::new(off))), "{off:?}");
        }
    }

    #[test]
    fn execution_mode_parser_distinguishes_sequential_parallel_and_unknown() {
        for value in [
            "sequential",
            "SEQUENTIAL",
            "ORT_SEQUENTIAL",
            "ort_sequential",
            "0",
        ] {
            assert!(is_sequential_mode_str(value), "{value:?}");
            assert!(!is_parallel_mode_str(value), "{value:?}");
        }
        for value in ["parallel", "PARALLEL", "ORT_PARALLEL", "ort_parallel", "1"] {
            assert!(!is_sequential_mode_str(value), "{value:?}");
            assert!(is_parallel_mode_str(value), "{value:?}");
        }
        for value in ["", "auto", "2"] {
            assert!(!is_sequential_mode_str(value), "{value:?}");
            assert!(!is_parallel_mode_str(value), "{value:?}");
        }
    }
}
