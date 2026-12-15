//! Stock-build cold negotiation uses only standard OrtApi callbacks. No nxrt
//! SDK types or native resource table fields are available to these fixtures.
use super::HostApis;
use crate::sys::ort;
use std::{
    cell::{Cell, RefCell},
    ffi::{CStr, c_char, c_void},
    ptr,
};

#[derive(Clone, Copy)]
enum Host {
    Stock,
    ModernNull,
    ModernOpaque,
    LegacyNull,
    LegacyOpaque,
}
thread_local! {
    static HOST: Cell<Host> = const { Cell::new(Host::Stock) };
    static LOOKUPS: RefCell<Vec<(String, u32)>> = const { RefCell::new(Vec::new()) };
    static RELEASES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}
// Stable opaque status sentinels let the fake release callback record each
// release, including duplicates, without dereferencing/freeing an OrtStatus.
static DISCOVERY_REFUSAL: u32 = 0;
static LEGACY_REFUSAL: u32 = 1;
fn refusal(version: u32) -> *mut ort::OrtStatus {
    let sentinel = if version == 0 {
        &DISCOVERY_REFUSAL
    } else {
        &LEGACY_REFUSAL
    };
    (sentinel as *const u32).cast_mut().cast()
}
unsafe extern "C" fn release_status(status: *mut ort::OrtStatus) {
    let version = if status == refusal(0) {
        0
    } else if status == refusal(1) {
        1
    } else {
        u32::MAX
    };
    RELEASES.with(|releases| releases.borrow_mut().push(version));
}
unsafe extern "C" fn lookup(
    name: *const c_char,
    version: u32,
    out: *mut *const c_void,
) -> *mut ort::OrtStatus {
    // SAFETY: negotiate supplies its live C string and writable pointer output.
    let name = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    LOOKUPS.with(|lookups| lookups.borrow_mut().push((name, version)));
    let host = HOST.get();
    let present = matches!(
        (host, version),
        (Host::ModernNull | Host::ModernOpaque, 0) | (Host::LegacyNull | Host::LegacyOpaque, 1)
    );
    let opaque = matches!(host, Host::ModernOpaque | Host::LegacyOpaque);
    // This intentionally unreadable table proves stock detection does not
    // inspect even the size/version prefix of a discovered nxrt contract.
    let table = if present && opaque {
        ptr::NonNull::<c_void>::dangling().as_ptr().cast_const()
    } else {
        ptr::null()
    };
    // SAFETY: the caller provides this writable output for every lookup.
    unsafe { *out = table };
    if present {
        ptr::null_mut()
    } else {
        refusal(version)
    }
}
fn api(host: Host) -> ort::OrtApi {
    HOST.set(host);
    LOOKUPS.with(|lookups| lookups.borrow_mut().clear());
    RELEASES.with(|releases| releases.borrow_mut().clear());
    // SAFETY: OrtApi is a C ABI callback table; the fixture fills exactly the
    // standard callbacks used by cold namespace negotiation.
    let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
    api.GetExecutionProviderApi = Some(lookup);
    api.ReleaseStatus = Some(release_status);
    api
}
fn negotiate(api: &ort::OrtApi) -> Result<HostApis, String> {
    // SAFETY: this live fixture table and all its static callbacks outlive the
    // cold negotiation. Every returned error status belongs to its fake release.
    unsafe { HostApis::negotiate(api) }
}
fn rejected(api: &ort::OrtApi) -> String {
    match negotiate(api) {
        Ok(_) => panic!("stock EP must reject this unbridged host before Compute"),
        Err(error) => error,
    }
}
fn assert_observed(versions: &[u32], releases: &[u32]) {
    let expected = versions
        .iter()
        .map(|&v| ("nxrt".to_string(), v))
        .collect::<Vec<_>>();
    LOOKUPS.with(|lookups| assert_eq!(lookups.borrow().as_slice(), expected.as_slice()));
    RELEASES.with(|actual| assert_eq!(actual.borrow().as_slice(), releases));
}
fn assert_sdk_diagnostic(message: &str) {
    assert!(
        message.contains("built without the nxrt resource SDK"),
        "{message}"
    );
    assert!(
        message.contains("host exposes the nxrt namespace"),
        "{message}"
    );
    assert!(message.contains("NXRT_RESOURCE_INCLUDE_DIR"), "{message}");
    assert!(message.contains("matching nxrt SDK"), "{message}");
}

#[test]
fn genuine_stock_ort_keeps_support_and_releases_both_refusals_once() {
    let api = api(Host::Stock);
    if let Err(error) = negotiate(&api) {
        panic!("genuine stock ORT must remain supported: {error}");
    }
    assert_observed(&[0, 1], &[0, 1]);
}

#[test]
fn modern_nxrt_host_is_rejected_without_reading_its_table() {
    for host in [Host::ModernNull, Host::ModernOpaque] {
        let api = api(host);
        assert_sdk_diagnostic(&rejected(&api));
        // Discovery success is enough: no legacy lookup and no error status.
        assert_observed(&[0], &[]);
    }
}

#[test]
fn legacy_nxrt_host_is_detected_then_rejected_without_consuming_its_api() {
    for host in [Host::LegacyNull, Host::LegacyOpaque] {
        let api = api(host);
        assert_sdk_diagnostic(&rejected(&api));
        // Release discovery's refusal exactly once, never release success.
        assert_observed(&[0, 1], &[0]);
    }
}

#[test]
fn missing_namespace_callback_fails_clearly_before_lookup() {
    let mut api = api(Host::Stock);
    api.GetExecutionProviderApi = None;
    let error = rejected(&api);
    assert!(error.contains("GetExecutionProviderApi"), "{error}");
    assert!(
        error.contains("standard plugin namespace discovery callback"),
        "{error}"
    );
    assert_observed(&[], &[]);
}

#[test]
fn missing_status_release_fails_before_creating_unreleasable_refusals() {
    let mut api = api(Host::Stock);
    api.ReleaseStatus = None;
    let error = rejected(&api);
    assert!(error.contains("ReleaseStatus"), "{error}");
    assert!(
        error.contains("standard status release callback"),
        "{error}"
    );
    assert_observed(&[], &[]);
}
