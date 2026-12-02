//! Explicit per-Compute resource views; admission stays in the host's cold factory.
use crate::sys::ort;

#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(crate) enum Class {
    Weights = 0,
    Session = 1,
    Kv = 2,
    Step = 3,
}

/// Borrowed only during the originating Compute, including synchronous retraces.
/// Escaped MLX data retains a separate owned scope through its allocator Loan.
pub(crate) struct OperationResources {
    #[cfg(nxrt_resources)]
    native: Option<Native>,
}
#[cfg(nxrt_resources)]
struct Native {
    ort: *const ort::OrtApi,
    api: *const ort::NxrtResourceApi,
    factory: *const ort::NxrtNativeArenaFactory,
    context: *mut ort::OrtKernelContext,
}
/// Cache namespace identifies actual financing, never model names or host byte pointers.
/// Scope ids are unique within the host API instance; provider/device completes the binding.
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub(crate) struct WeightsIdentity {
    host_api_instance: usize,
    scope: u64,
    binding: [u8; 16],
    device_kind: u32,
    device_index: u32,
    custom_device_id: u32,
}

impl OperationResources {
    #[cfg(test)]
    pub(crate) const UNMANAGED: Self = Self {
        #[cfg(nxrt_resources)]
        native: None,
    };

    pub(crate) fn weights_identity(&self) -> Result<Option<WeightsIdentity>, String> {
        #[cfg(not(nxrt_resources))]
        {
            Ok(None)
        }
        #[cfg(nxrt_resources)]
        unsafe {
            let Some(native) = &self.native else {
                return Ok(None);
            };
            let (_, info) = native.scope(Class::Weights)?;
            let factory = &*native.factory;
            Ok(Some(WeightsIdentity {
                host_api_instance: native.api as usize,
                scope: info.identity,
                binding: factory.binding,
                device_kind: factory.device_kind,
                device_index: factory.device_index,
                custom_device_id: factory.custom_device_id,
            }))
        }
    }
    /// # Safety
    /// api/context remain live through this value's use; never store it in Plan.
    pub(crate) unsafe fn from_context(
        api: *const ort::OrtApi,
        context: *mut ort::OrtKernelContext,
    ) -> Result<Self, String> {
        #[cfg(not(nxrt_resources))]
        {
            let _ = (api, context);
            Ok(Self {})
        }
        #[cfg(nxrt_resources)]
        unsafe {
            let mut table = std::ptr::null();
            // Stock ORT does not implement nxrt envelopes. Once our API is
            // negotiated, all errors and missing requested slots are failures.
            let status = ((*api).GetExecutionProviderApi.unwrap())(c"nxrt".as_ptr(), 1, &mut table);
            if !status.is_null() {
                ((*api).ReleaseStatus.unwrap())(status);
                return Ok(Self { native: None });
            }
            if table.is_null() {
                return Err("MLX: nxrt resource API returned a null table; rebuild the host resource bridge".into());
            }
            let resource_api = table.cast::<ort::NxrtResourceApi>();
            let size = resource_api.cast::<u32>().read();
            if size < size_of::<ort::NxrtResourceApi>() as u32 || (*resource_api).version != 1 {
                return Err("MLX: nxrt resource API table is too short or has an unsupported version; rebuild host and EP with the same resource header".into());
            }
            let mut present = 0;
            check(
                api,
                ((*resource_api).context_has_resources.unwrap())(context, &mut present),
                "query envelope presence",
            )?;
            if present == 0 {
                return Ok(Self { native: None });
            }
            let mut factory = std::ptr::null();
            let mut error = [0; 1024];
            let status = ort::nxrt_mlx_get_native_arena_factory(
                1,
                &mut factory,
                error.as_mut_ptr(),
                error.len(),
            );
            if status != 0 || factory.is_null() {
                return Err(native_error("get allocator factory", status, &error));
            }
            Ok(Self {
                native: Some(Native {
                    ort: api,
                    api: resource_api,
                    factory,
                    context,
                }),
            })
        }
    }
    /// Import only an input certified by the host's actual original source.
    /// Unsupported page ranges keep the existing scoped-copy path.
    pub(crate) fn try_import_input(
        &self,
        index: usize,
        shape: &[i32],
        dtype: crate::sys::mlx::mlx_dtype,
        cache: &mut std::collections::HashMap<ImmutableInputKey, Vec<ImmutableInput>>,
    ) -> Result<Option<crate::sys::mlx::mlx_array>, String> {
        #[cfg(not(nxrt_resources))]
        {
            let _ = (index, shape, dtype, cache);
            Ok(None)
        }
        #[cfg(nxrt_resources)]
        unsafe {
            let Some(native) = &self.native else {
                return Ok(None);
            };
            let mut info: ort::NxrtSourceInfo = std::mem::zeroed();
            info.struct_size = size_of::<ort::NxrtSourceInfo>() as u32;
            check(
                native.ort,
                ((*native.api).context_input_source_info.unwrap())(
                    native.context,
                    index,
                    &mut info,
                ),
                "inspect immutable input source",
            )?;
            if info.present == 0 {
                return Ok(None);
            }
            let key = ImmutableInputKey {
                identity: info.identity,
                offset: info.view_offset,
                bytes: info.view_bytes,
                dtype,
            };
            if let Some(input) = cache
                .get(&key)
                .and_then(|entries| entries.iter().find(|input| input.shape == shape))
            {
                return Ok(Some(input.array.as_raw()));
            }
            // This is a descriptor only: CPU accepts float64, which Metal rejects
            // even before evaluation. Import preserves the actual execution stream.
            let stream = crate::mlx::Stream::new_default_cpu();
            let mut prototype = crate::sys::mlx::mlx_array_new();
            if crate::sys::mlx::mlx_zeros(
                &mut prototype,
                shape.as_ptr(),
                shape.len(),
                dtype,
                stream.as_raw(),
            ) != 0
            {
                crate::sys::mlx::mlx_array_free(prototype);
                return Err(format!(
                    "MLX immutable input {index}: cannot construct shape/dtype descriptor"
                ));
            }
            let array = crate::mlx::Array::from_raw(prototype);
            let mut source = std::ptr::null_mut();
            check(
                native.ort,
                ((*native.api).retain_context_input_source.unwrap())(
                    native.context,
                    index,
                    &mut source,
                ),
                "retain original immutable source",
            )?;
            let owner = Box::into_raw(Box::new(SourceOwner {
                source,
                ort: native.ort,
                api: native.api,
            }))
            .cast();
            let mut error = [0; 1024];
            // Native consumes the owner on entry on every result. Neither Data
            // nor its origin references this Compute's Step allocator Loan.
            let status = ort::nxrt_mlx_import_immutable(
                array.as_raw().ctx,
                &info,
                owner,
                Some(release_source_owner),
                error.as_mut_ptr(),
                error.len(),
            );
            match status {
                0 => {
                    crate::trace::tracer().record_immutable_import(info.view_bytes);
                    let raw = array.as_raw();
                    cache.entry(key).or_default().push(ImmutableInput {
                        shape: shape.to_vec(),
                        array,
                    });
                    Ok(Some(raw))
                }
                1 => Ok(None), // NXRT_ARENA_UNSUPPORTED: scoped copy remains valid.
                _ => Err(native_error("import immutable input", status, &error)),
            }
        }
    }
    pub(crate) fn with_scope<T>(
        &self,
        class: Class,
        call: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        #[cfg(not(nxrt_resources))]
        {
            let _ = class;
            call()
        }
        #[cfg(nxrt_resources)]
        {
            match &self.native {
                None => call(),
                Some(native) => unsafe { native.run(class, call) },
            }
        }
    }
}
#[cfg(nxrt_resources)]
unsafe fn check(
    api: *const ort::OrtApi,
    status: *mut ort::OrtStatus,
    operation: &str,
) -> Result<(), String> {
    if status.is_null() {
        return Ok(());
    }
    unsafe {
        let Some(get_message) = (*api).GetErrorMessage else {
            if let Some(release) = (*api).ReleaseStatus {
                release(status);
            }
            return Err(format!(
                "MLX resource {operation}: host OrtApi omits GetErrorMessage; rebuild the host with standard status accessors"
            ));
        };
        let text = get_message(status);
        let reason = if text.is_null() {
            "host returned no error message".into()
        } else {
            std::ffi::CStr::from_ptr(text)
                .to_string_lossy()
                .into_owned()
        };
        ((*api).ReleaseStatus.unwrap())(status);
        Err(format!("MLX resource {operation}: {reason}"))
    }
}
#[cfg(nxrt_resources)]
fn native_error(operation: &str, status: i32, error: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = error
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b.to_ne_bytes()[0])
        .collect();
    format!(
        "MLX resource {operation} returned {status}: {}; check the supplied arena binding and capacity",
        String::from_utf8_lossy(&bytes)
    )
}
#[cfg(nxrt_resources)]
struct Owner {
    scope: *mut ort::NxrtOwnedScope,
    ort: *const ort::OrtApi,
    api: *const ort::NxrtResourceApi,
}
#[cfg(nxrt_resources)]
unsafe extern "C" fn release_owner(raw: *mut std::ffi::c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        let owner = Box::from_raw(raw.cast::<Owner>());
        if let Err(error) = check(
            owner.ort,
            ((*owner.api).release_scope.unwrap())(owner.scope),
            "release allocator loan",
        ) {
            eprintln!("{error}");
        }
    }));
}
#[cfg(nxrt_resources)]
struct Invocation<F, T> {
    call: Option<F>,
    result: Option<Result<T, String>>,
}
#[cfg(nxrt_resources)]
unsafe extern "C" fn invoke<F: FnOnce() -> Result<T, String>, T>(raw: *mut std::ffi::c_void) {
    let state = unsafe { &mut *raw.cast::<Invocation<F, T>>() };
    state.result = Some(
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            state
                .call
                .take()
                .expect("native arena invokes callback once")()
        })) {
            Ok(result) => result,
            Err(payload) => Err(format!(
                "MLX resource callback panicked: {}",
                crate::panic_payload_message(&payload)
            )),
        },
    );
}
#[cfg(nxrt_resources)]
impl Native {
    unsafe fn scope(
        &self,
        class: Class,
    ) -> Result<(*const ort::NxrtScope, ort::NxrtScopeInfo), String> {
        unsafe {
            let factory = &*self.factory;
            let slot = ort::NxrtResourceSlot {
                struct_size: size_of::<ort::NxrtResourceSlot>() as u32,
                binding: factory.binding,
                device_kind: factory.device_kind,
                device_index: factory.device_index,
                custom_device_id: factory.custom_device_id,
                resource_class: class as u32,
            };
            let mut borrowed = std::ptr::null();
            check(
                self.ort,
                ((*self.api).context_scope.unwrap())(self.context, &slot, &mut borrowed),
                "find required scope",
            )?;
            let mut info = ort::NxrtScopeInfo {
                struct_size: size_of::<ort::NxrtScopeInfo>() as u32,
                identity: 0,
                funded_bytes: 0,
                native_handle: std::ptr::null_mut(),
            };
            check(
                self.ort,
                ((*self.api).scope_info.unwrap())(borrowed, &mut info),
                "read required scope",
            )?;
            Ok((borrowed, info))
        }
    }
    unsafe fn run<T, F: FnOnce() -> Result<T, String>>(
        &self,
        class: Class,
        call: F,
    ) -> Result<T, String> {
        unsafe {
            let factory = &*self.factory;
            let (borrowed, info) = self.scope(class)?;
            let mut owned = std::ptr::null_mut();
            check(
                self.ort,
                ((*self.api).retain_scope.unwrap())(self.context, borrowed, &mut owned),
                "retain allocator loan",
            )?;
            let owner = Box::into_raw(Box::new(Owner {
                scope: owned,
                ort: self.ort,
                api: self.api,
            }))
            .cast();
            let mut state = Invocation {
                call: Some(call),
                result: None,
            };
            let mut error = [0; 1024];
            // activate consumes owner on entry, on success AND failure. No refund
            // or owner reconstruction is legal here. Data may retain its Loan.
            let status = factory.activate.unwrap()(
                info.native_handle,
                owner,
                Some(release_owner),
                Some(invoke::<F, T>),
                (&mut state as *mut Invocation<F, T>).cast(),
                error.as_mut_ptr(),
                error.len(),
            );
            if status != 0 {
                return Err(native_error("activate allocator", status, &error));
            }
            state.result.ok_or_else(|| "MLX resource activation succeeded without executing its callback; fix the native arena implementation".to_string())?
        }
    }
}

#[cfg(nxrt_resources)]
struct SourceOwner {
    source: *mut ort::NxrtOwnedSource,
    ort: *const ort::OrtApi,
    api: *const ort::NxrtResourceApi,
}
#[cfg(nxrt_resources)]
unsafe extern "C" fn release_source_owner(raw: *mut std::ffi::c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        let owner = Box::from_raw(raw.cast::<SourceOwner>());
        if let Err(error) = check(
            owner.ort,
            ((*owner.api).release_source.unwrap())(owner.source),
            "release immutable source",
        ) {
            eprintln!("{error}");
        }
    }));
}

/// Exact immutable source specialization. Owning cached arrays prevent source
/// identity reuse; mutable/unknown inputs never receive a key.
#[derive(Eq, PartialEq, Hash)]
pub(crate) struct ImmutableInputKey {
    identity: u64,
    offset: u64,
    bytes: u64,
    dtype: crate::sys::mlx::mlx_dtype,
}

pub(crate) struct ImmutableInput {
    #[cfg(nxrt_resources)]
    shape: Vec<i32>,
    #[cfg(nxrt_resources)]
    array: crate::mlx::Array,
}
