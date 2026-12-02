//! ABI negotiation oracles and actual Metal Data lifetime tests. The native
//! import fixtures own mmap storage, not a quota ledger; original-charge
//! integration is verified by the host Session tests separately.
use super::*;
use crate::{
    mlx::{Array, Stream},
    sys::mlx,
};
use std::{
    ffi::{c_char, c_void},
    ptr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

thread_local! {
    static MODE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static RELEASES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
unsafe extern "C" fn release_status(_: *mut ort::OrtStatus) {
    RELEASES.set(RELEASES.get() + 1);
}
unsafe extern "C" fn get_message(_: *const ort::OrtStatus) -> *const c_char {
    c"injected namespace refusal".as_ptr()
}
unsafe extern "C" fn lookup(
    _: *const c_char,
    version: u32,
    out: *mut *const c_void,
) -> *mut ort::OrtStatus {
    LOOKUPS.set(LOOKUPS.get() + 1);
    unsafe {
        *out = ptr::null();
    }
    match MODE.get() {
        1 if version == 1 => ptr::null_mut(), // Known older host, not stock absence.
        2 => {
            static PREFIX: [u32; 2] = [size_of::<ort::NxrtResourceApi>() as u32, 999];
            unsafe {
                *out = PREFIX.as_ptr().cast();
            }
            ptr::null_mut()
        }
        3 => {
            static TABLE: ort::NxrtResourceApi = unsafe { std::mem::zeroed() };
            unsafe {
                *out = (&TABLE as *const ort::NxrtResourceApi).cast();
            }
            ptr::null_mut()
        }
        _ => ptr::NonNull::<ort::OrtStatus>::dangling().as_ptr(),
    }
}
fn api() -> ort::OrtApi {
    let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
    api.GetExecutionProviderApi = Some(lookup);
    api.ReleaseStatus = Some(release_status);
    api.GetErrorMessage = Some(get_message);
    api
}
#[test]
fn stock_ort_absence_and_known_host_incompatibility_are_distinct() {
    let api = api();
    for (mode, expected, lookups, releases) in [
        (0, None, 2, 2),
        (1, Some("lacks namespace discovery"), 2, 1),
        (2, Some("size/version is unsupported"), 1, 0),
        (3, Some("size/version is unsupported"), 1, 0),
    ] {
        MODE.set(mode);
        LOOKUPS.set(0);
        RELEASES.set(0);
        let result = unsafe { HostApis::negotiate(&api) };
        if let Some(expected) = expected {
            assert!(result.err().unwrap().contains(expected));
        } else {
            assert!(result.unwrap().native.is_none());
        }
        assert_eq!(LOOKUPS.get(), lookups);
        assert_eq!(RELEASES.get(), releases);
    }
}
struct Mapping {
    ptr: usize,
    bytes: usize,
    released: Arc<AtomicUsize>,
    retains: AtomicUsize,
    comparisons: AtomicUsize,
}
impl Drop for Mapping {
    fn drop(&mut self) {
        assert_eq!(
            unsafe { libc::munmap(self.ptr as *mut c_void, self.bytes) },
            0
        );
        self.released.fetch_add(1, Ordering::SeqCst);
    }
}
unsafe extern "C" fn release_mapping(
    owner: *mut ort::NxrtOwnedInputBacking,
) -> *mut ort::OrtStatus {
    unsafe {
        drop(Box::from_raw(owner.cast::<Arc<Mapping>>()));
    }
    ptr::null_mut()
}
fn fixture(
    api: &ort::OrtApi,
    table: &ort::NxrtInputBackingApi,
) -> (Arc<InputOwner>, Arc<AtomicUsize>, usize) {
    let bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let base = unsafe {
        libc::mmap(
            ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert_ne!(base, libc::MAP_FAILED);
    unsafe {
        std::slice::from_raw_parts_mut(base.cast::<f32>(), bytes / 4).fill(3.0);
    }
    let released = Arc::new(AtomicUsize::new(0));
    let mapping = Arc::new(Mapping {
        ptr: base as usize,
        bytes,
        released: released.clone(),
        retains: AtomicUsize::new(0),
        comparisons: AtomicUsize::new(0),
    });
    let owner = Arc::new(InputOwner {
        raw: Box::into_raw(Box::new(mapping)).cast(),
        info: ort::NxrtInputBackingInfo {
            struct_size: size_of::<ort::NxrtInputBackingInfo>() as u32,
            present: 1,
            base,
            backing_bytes: bytes as u64,
            origin_offset: 0,
            range_offset: 0,
            range_bytes: bytes as u64,
            device_kind: 0,
            device_index: 0,
            custom_device_id: 0,
        },
        api: table,
        ort: api,
    });
    (owner, released, bytes)
}
fn backing_table() -> ort::NxrtInputBackingApi {
    let mut table: ort::NxrtInputBackingApi = unsafe { std::mem::zeroed() };
    table.struct_size = size_of::<ort::NxrtInputBackingApi>() as u32;
    table.version = ort::NXRT_INPUT_BACKING_API_VERSION;
    table.release = Some(release_mapping);
    table
}
#[test]
fn native_data_alias_keeps_original_owner_after_cache_handle_drop() {
    let api = api();
    let table = backing_table();
    let (owner, released, bytes) = fixture(&api, &table);
    let shape = [i32::try_from(bytes / 4).unwrap()];
    let array = owner
        .import(&shape, mlx::mlx_dtype__MLX_FLOAT32)
        .unwrap()
        .expect("page-aligned actual Metal import");
    let base = array.data_bytes() as usize;
    assert_eq!(base, owner.info.base as usize);
    let mut raw = unsafe { mlx::mlx_array_new() };
    let stream = Stream::new_default_gpu();
    let start = 1;
    let stop = shape[0] - 1;
    let stride = 1;
    assert_eq!(
        unsafe {
            mlx::mlx_slice(
                &mut raw,
                array.as_raw(),
                &start,
                1,
                &stop,
                1,
                &stride,
                1,
                stream.as_raw(),
            )
        },
        0
    );
    let alias = Array::from_raw(raw);
    assert_eq!(unsafe { mlx::mlx_array_eval(alias.as_raw()) }, 0);
    assert_eq!(
        alias.data_bytes() as usize,
        base + 4,
        "actual shared Data, not a copy"
    );
    drop(array);
    drop(owner);
    assert_eq!(
        released.load(Ordering::SeqCst),
        0,
        "escaped Data still owns the original mapping"
    );
    assert_eq!(unsafe { *alias.data_bytes().cast::<f32>() }, 3.0);
    drop(alias);
    assert_eq!(unsafe { mlx::mlx_synchronize_default() }, 0);
    assert_eq!(released.load(Ordering::SeqCst), 1);
}
#[test]
fn dropping_native_array_first_keeps_the_callers_original_owner() {
    let api = api();
    let table = backing_table();
    let (owner, released, bytes) = fixture(&api, &table);
    let array = owner
        .import(
            &[i32::try_from(bytes / 4).unwrap()],
            mlx::mlx_dtype__MLX_FLOAT32,
        )
        .unwrap()
        .unwrap();
    drop(array);
    assert_eq!(released.load(Ordering::SeqCst), 0);
    drop(owner);
    assert_eq!(released.load(Ordering::SeqCst), 1);
}
#[test]
fn refused_native_descriptor_does_not_leak_or_consume_the_callers_owner() {
    let api = api();
    let table = backing_table();
    let (owner, released, _) = fixture(&api, &table);
    let error = owner
        .import(&[1], mlx::mlx_dtype__MLX_FLOAT32)
        .err()
        .unwrap();
    assert!(error.contains("shape/dtype byte size differs"));
    assert_eq!(
        Arc::strong_count(&owner),
        1,
        "native consumed only its transferred Arc on refusal"
    );
    assert_eq!(released.load(Ordering::SeqCst), 0);
    drop(owner);
    assert_eq!(released.load(Ordering::SeqCst), 1);
}

struct LiveInput {
    mapping: Arc<Mapping>,
    info: ort::NxrtInputBackingInfo,
}
unsafe extern "C" fn input_info(
    context: *const ort::OrtKernelContext,
    _: usize,
    out: *mut ort::NxrtInputBackingInfo,
) -> *mut ort::OrtStatus {
    unsafe {
        *out = (*context.cast::<LiveInput>()).info;
    }
    ptr::null_mut()
}
unsafe extern "C" fn retain_input(
    context: *const ort::OrtKernelContext,
    _: usize,
    out: *mut *mut ort::NxrtOwnedInputBacking,
) -> *mut ort::OrtStatus {
    let input = unsafe { &*context.cast::<LiveInput>() };
    input.mapping.retains.fetch_add(1, Ordering::SeqCst);
    unsafe {
        *out = Box::into_raw(Box::new(input.mapping.clone())).cast();
    }
    ptr::null_mut()
}
unsafe extern "C" fn same_input(
    context: *const ort::OrtKernelContext,
    _: usize,
    owned: *const ort::NxrtOwnedInputBacking,
    out: *mut u32,
) -> *mut ort::OrtStatus {
    let input = unsafe { &*context.cast::<LiveInput>() };
    input.mapping.comparisons.fetch_add(1, Ordering::SeqCst);
    unsafe {
        *out = u32::from(
            input.info.present != 0 && Arc::ptr_eq(&input.mapping, &*owned.cast::<Arc<Mapping>>()),
        );
    }
    ptr::null_mut()
}
#[test]
fn owned_input_cache_hits_do_not_retain_again_and_escaped_array_owns_the_mapping() {
    let api = api();
    let mut table = backing_table();
    table.context_input_info = Some(input_info);
    table.retain_context_input = Some(retain_input);
    table.same_context_input = Some(same_input);
    let (owner, released, bytes) = fixture(&api, &table);
    let mapping = unsafe { (&*owner.raw.cast::<Arc<Mapping>>()).clone() };
    let live = LiveInput {
        mapping,
        info: owner.info,
    };
    let resources = OperationResources {
        native: None,
        inputs: Some(InputContext {
            ort: &api,
            api: &table,
            context: (&live as *const LiveInput).cast_mut().cast(),
        }),
    };
    drop(owner);
    let shape = [i32::try_from(bytes / 4).unwrap()];
    let data = live.info.base;
    let mut wraps = crate::input_wrap::InputWraps::default();
    assert!(
        wraps
            .registered(0, data, &shape, mlx::mlx_dtype__MLX_FLOAT32, &resources)
            .unwrap()
            .is_none()
    );
    let mut escaped = crate::mlx::VectorArray::new();
    let (array, created) = wraps
        .registered(0, data, &shape, mlx::mlx_dtype__MLX_FLOAT32, &resources)
        .unwrap()
        .unwrap();
    assert!(created);
    escaped.append(array.as_raw());
    for _ in 0..64 {
        wraps.prune();
        assert!(
            !wraps
                .registered(0, data, &shape, mlx::mlx_dtype__MLX_FLOAT32, &resources)
                .unwrap()
                .unwrap()
                .1
        );
    }
    assert_eq!(live.mapping.retains.load(Ordering::SeqCst), 1);
    assert_eq!(live.mapping.comparisons.load(Ordering::SeqCst), 64);
    drop(wraps);
    drop(live);
    assert_eq!(released.load(Ordering::SeqCst), 0);
    assert_eq!(unsafe { *escaped.get(0).data_bytes().cast::<f32>() }, 3.0);
    drop(escaped);
    assert_eq!(unsafe { mlx::mlx_synchronize_default() }, 0);
    assert_eq!(released.load(Ordering::SeqCst), 1);
}

fn live_fixture(
    api: &ort::OrtApi,
    table: &ort::NxrtInputBackingApi,
) -> (LiveInput, Arc<AtomicUsize>, usize) {
    let (owner, released, bytes) = fixture(api, table);
    let mapping = unsafe { (&*owner.raw.cast::<Arc<Mapping>>()).clone() };
    let live = LiveInput {
        mapping,
        info: owner.info,
    };
    drop(owner);
    (live, released, bytes)
}
fn live_resources(
    api: &ort::OrtApi,
    table: &ort::NxrtInputBackingApi,
    live: &LiveInput,
) -> OperationResources {
    OperationResources {
        native: None,
        inputs: Some(InputContext {
            ort: api,
            api: table,
            context: (live as *const LiveInput).cast_mut().cast(),
        }),
    }
}
fn live_table() -> ort::NxrtInputBackingApi {
    let mut table = backing_table();
    table.context_input_info = Some(input_info);
    table.retain_context_input = Some(retain_input);
    table.same_context_input = Some(same_input);
    table
}
#[test]
fn registered_offset_view_rebuilds_exact_layout_without_requiring_page_aligned_origin() {
    let api = api();
    let table = live_table();
    let (mut live, released, bytes) = live_fixture(&api, &table);
    let mut wraps = crate::input_wrap::InputWraps::default();
    let dtype = mlx::mlx_dtype__MLX_FLOAT32;
    let shape = [i32::try_from(bytes / 4).unwrap()];
    let resources = live_resources(&api, &table, &live);
    assert!(
        wraps
            .registered(0, live.info.base, &shape, dtype, &resources)
            .unwrap()
            .is_none()
    );
    assert!(
        wraps
            .registered(0, live.info.base, &shape, dtype, &resources)
            .unwrap()
            .unwrap()
            .1
    );
    let shape = [shape[0] - 1];
    live.info.origin_offset = 4;
    live.info.range_offset = 4;
    live.info.range_bytes = (bytes - 4) as u64;
    let data = (live.info.base as *const u8).wrapping_add(4).cast();
    let resources = live_resources(&api, &table, &live);
    assert!(
        wraps
            .registered(0, data, &shape, dtype, &resources)
            .unwrap()
            .is_none()
    );
    let (view, created) = wraps
        .registered(0, data, &shape, dtype, &resources)
        .unwrap()
        .unwrap();
    assert!(created);
    assert_eq!(view.data_bytes() as *const c_void, data);
    assert_eq!(view.shape(), vec![i64::from(shape[0])]);
    assert_eq!(unsafe { *view.data_bytes().cast::<f32>() }, 3.0);
    assert!(
        !wraps
            .registered(0, data, &shape, dtype, &resources)
            .unwrap()
            .unwrap()
            .1
    );
    assert_eq!(live.mapping.retains.load(Ordering::SeqCst), 2);
    drop(wraps);
    drop(live);
    assert_eq!(released.load(Ordering::SeqCst), 1);
}
#[test]
fn removing_owner_at_the_same_address_evicts_the_native_cache_and_never_uses_vm_pinning() {
    let api = api();
    let table = live_table();
    let (mut live, released, bytes) = live_fixture(&api, &table);
    let mut wraps = crate::input_wrap::InputWraps::default();
    let dtype = mlx::mlx_dtype__MLX_FLOAT32;
    let shape = [i32::try_from(bytes / 4).unwrap()];
    let resources = live_resources(&api, &table, &live);
    assert!(
        wraps
            .registered(0, live.info.base, &shape, dtype, &resources)
            .unwrap()
            .is_none()
    );
    assert!(
        wraps
            .registered(0, live.info.base, &shape, dtype, &resources)
            .unwrap()
            .is_some()
    );
    live.info.present = 0;
    let resources = live_resources(&api, &table, &live);
    for _ in 0..4 {
        assert!(
            wraps
                .registered(0, live.info.base, &shape, dtype, &resources)
                .unwrap()
                .is_none()
        );
    }
    assert_eq!(live.mapping.retains.load(Ordering::SeqCst), 1);
    drop(live);
    assert_eq!(
        released.load(Ordering::SeqCst),
        1,
        "cache cannot retain an unregistered input or fall back to a Mach owner"
    );
    drop(wraps);
}
#[test]
fn unsupported_registered_extent_is_memoized_without_repeated_owner_retains() {
    let api = api();
    let table = live_table();
    let (mut live, released, _) = live_fixture(&api, &table);
    // Logical original allocation extent is smaller than a Metal page. The
    // fixture allocator owns the enclosing mmap, but export authorizes 4 bytes.
    live.info.backing_bytes = 4;
    live.info.range_bytes = 4;
    let resources = live_resources(&api, &table, &live);
    let mut wraps = crate::input_wrap::InputWraps::default();
    for _ in 0..64 {
        assert!(
            wraps
                .registered(
                    0,
                    live.info.base,
                    &[1],
                    mlx::mlx_dtype__MLX_FLOAT32,
                    &resources
                )
                .unwrap()
                .is_none()
        );
    }
    assert_eq!(
        live.mapping.retains.load(Ordering::SeqCst),
        1,
        "an unsupported stable descriptor must not retain and import every token"
    );
    drop(live);
    assert_eq!(
        released.load(Ordering::SeqCst),
        0,
        "the memoized eligibility entry owns the real allocation, never a quota-only token"
    );
    drop(wraps);
    assert_eq!(released.load(Ordering::SeqCst), 1);
}
