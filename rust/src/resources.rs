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
    #[cfg(nxrt_resources)]
    inputs: Option<InputContext>,
}
#[cfg(nxrt_resources)]
struct Native {
    ort: *const ort::OrtApi,
    api: *const ort::NxrtResourceApi,
    factory: *const ort::NxrtNativeArenaFactory,
    context: *mut ort::OrtKernelContext,
}
/// Tables negotiated once for the actual host API instance at Compile. No
/// global OnceLock or per-Compute lookup can select a different host's API.
#[derive(Clone, Copy)]
pub(crate) struct HostApis {
    #[cfg(nxrt_resources)]
    native: Option<NativeTables>,
}
#[cfg(nxrt_resources)]
#[derive(Clone, Copy)]
struct NativeTables {
    ort: *const ort::OrtApi,
    resources: *const ort::NxrtResourceApi,
    inputs: *const ort::NxrtInputBackingApi,
    factory: *const ort::NxrtNativeArenaFactory,
}
#[cfg(nxrt_resources)]
struct InputContext {
    ort: *const ort::OrtApi,
    api: *const ort::NxrtInputBackingApi,
    context: *mut ort::OrtKernelContext,
}
impl HostApis {
    #[cfg(test)]
    pub(crate) fn unscoped_for_test() -> Self {
        Self {
            #[cfg(nxrt_resources)]
            native: None,
        }
    }

    pub(crate) fn has_immutable_source_api(&self) -> bool {
        #[cfg(nxrt_resources)]
        {
            self.native.is_some()
        }
        #[cfg(not(nxrt_resources))]
        {
            false
        }
    }

    /// # Safety
    /// The selected OrtApi remains live for the entire compiled callback owner.
    pub(crate) unsafe fn negotiate(api: *const ort::OrtApi) -> Result<Self, String> {
        #[cfg(not(nxrt_resources))]
        unsafe {
            let api = api.as_ref().ok_or_else(|| {
                "MLX: host OrtApi is null during Compile; supply a live standard ORT plugin API"
                    .to_string()
            })?;
            let get_api = api.GetExecutionProviderApi.ok_or_else(|| {
                "MLX: host OrtApi omits GetExecutionProviderApi; use an ORT host with the standard plugin namespace discovery callback"
                    .to_string()
            })?;
            let release_status = api.ReleaseStatus.ok_or_else(|| {
                "MLX: host OrtApi omits ReleaseStatus; supply the standard status release callback before discovering provider namespaces"
                    .to_string()
            })?;
            // Cold detection only. A stock build cannot consume the nxrt
            // contract, even when this invocation has no resource envelope.
            // Version 1 detects older nxrt hosts; it is never consumed here.
            for version in [0, 1] {
                let mut table = std::ptr::null();
                let status = get_api(c"nxrt".as_ptr(), version, &mut table);
                if status.is_null() {
                    // Success identifies the namespace even if its opaque table
                    // is null or unknown. Do not inspect any nxrt table fields.
                    return Err(format!(
                        "MLX: this EP was built without the nxrt resource SDK but the host exposes the nxrt namespace (version request {version}); rebuild the EP with NXRT_RESOURCE_INCLUDE_DIR pointing to the matching nxrt SDK include directory and its required MLX SDK before compiling this graph"
                    ));
                }
                release_status(status);
            }
            Ok(Self {}) // Truly stock ORT exposes neither namespace request.
        }
        #[cfg(nxrt_resources)]
        unsafe {
            let mut table = std::ptr::null();
            let status = ((*api).GetExecutionProviderApi.unwrap())(c"nxrt".as_ptr(), 0, &mut table);
            if !status.is_null() {
                ((*api).ReleaseStatus.unwrap())(status);
                // Detection only: accepting this older contract would make an
                // unsupported nxrt host indistinguishable from stock ORT.
                let mut legacy = std::ptr::null();
                let status =
                    ((*api).GetExecutionProviderApi.unwrap())(c"nxrt".as_ptr(), 1, &mut legacy);
                if status.is_null() {
                    return Err("MLX: nxrt host lacks namespace discovery; rebuild host and EP together with the current nxrt SDK rather than running without its resource envelope".into());
                }
                ((*api).ReleaseStatus.unwrap())(status);
                return Ok(Self { native: None }); // Stock ORT has neither namespace.
            }
            let resources = table.cast::<ort::NxrtResourceApi>();
            if resources.is_null()
                || resources.cast::<u32>().read() < size_of::<ort::NxrtResourceApi>() as u32
                || resources.cast::<u32>().add(1).read() != ort::NXRT_RESOURCE_API_VERSION
            {
                return Err("MLX: nxrt resource API size/version is unsupported; rebuild host and EP with the same SDK; an incompatible host is not an absent envelope".into());
            }
            let resource = &*resources;
            if resource.context_has_resources.is_none()
                || resource.context_scope.is_none()
                || resource.retain_scope.is_none()
                || resource.scope_info.is_none()
                || resource.release_scope.is_none()
                || resource.context_input_source_info.is_none()
                || resource.retain_context_input_source.is_none()
                || resource.release_source.is_none()
            {
                return Err("MLX: nxrt resource API is missing required callbacks; rebuild the host bridge with the complete SDK table".into());
            }
            table = std::ptr::null();
            check(
                api,
                ((*api).GetExecutionProviderApi.unwrap())(
                    c"nxrt.input_backing".as_ptr(),
                    0,
                    &mut table,
                ),
                "discover original input backing API",
            )?;
            let inputs = table.cast::<ort::NxrtInputBackingApi>();
            if inputs.is_null()
                || inputs.cast::<u32>().read() < size_of::<ort::NxrtInputBackingApi>() as u32
                || inputs.cast::<u32>().add(1).read() != ort::NXRT_INPUT_BACKING_API_VERSION
            {
                return Err("MLX: original input backing API size/version is unsupported; rebuild host and EP with the same SDK before retaining mutable input storage".into());
            }
            let input_api = &*inputs;
            if input_api.context_input_info.is_none()
                || input_api.retain_context_input.is_none()
                || input_api.owned_info.is_none()
                || input_api.same_context_input.is_none()
                || input_api.invalidate_context_input.is_none()
                || input_api.release.is_none()
            {
                return Err("MLX: original input backing API is missing required callbacks; rebuild the host before retaining mutable input storage".into());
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
                native: Some(NativeTables {
                    ort: api,
                    resources,
                    inputs,
                    factory,
                }),
            })
        }
    }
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
        #[cfg(nxrt_resources)]
        inputs: None,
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
    /// The originating context stays live through this invocation. Tables were
    /// checked at Compile and belong to that exact host API instance.
    pub(crate) unsafe fn from_context(
        host: &HostApis,
        context: *mut ort::OrtKernelContext,
    ) -> Result<Self, String> {
        #[cfg(not(nxrt_resources))]
        {
            let _ = (host, context);
            Ok(Self {})
        }
        #[cfg(nxrt_resources)]
        unsafe {
            let Some(tables) = host.native else {
                return Ok(Self {
                    native: None,
                    inputs: None,
                });
            };
            let mut present = 0;
            check(
                tables.ort,
                ((*tables.resources).context_has_resources.unwrap())(context, &mut present),
                "query envelope presence",
            )?;
            Ok(Self {
                native: (present != 0).then_some(Native {
                    ort: tables.ort,
                    api: tables.resources,
                    factory: tables.factory,
                    context,
                }),
                inputs: Some(InputContext {
                    ort: tables.ort,
                    api: tables.inputs,
                    context,
                }),
            })
        }
    }
    pub(crate) fn has_native_scopes(&self) -> bool {
        #[cfg(nxrt_resources)]
        {
            self.native.is_some()
        }
        #[cfg(not(nxrt_resources))]
        {
            false
        }
    }
    pub(crate) fn has_input_backing_api(&self) -> bool {
        #[cfg(nxrt_resources)]
        {
            self.inputs.is_some()
        }
        #[cfg(not(nxrt_resources))]
        {
            false
        }
    }
    /// Failure-only revocation. Visit every positional input even if one
    /// callback fails; malformed view geometry must not hide another owner.
    pub(crate) fn invalidate_input_completion(&self) -> Result<(), String> {
        #[cfg(not(nxrt_resources))]
        {
            Ok(())
        }
        #[cfg(nxrt_resources)]
        unsafe {
            let Some(input) = &self.inputs else {
                return Ok(());
            };
            let mut count = 0;
            check(
                input.ort,
                ((*input.ort).KernelContext_GetInputCount.unwrap())(input.context, &mut count),
                "count original inputs for failed completion quarantine",
            )?;
            let mut failures = Vec::new();
            for index in 0..count {
                if let Err(error) = check(
                    input.ort,
                    ((*input.api).invalidate_context_input.unwrap())(input.context, index),
                    "quarantine original input after failed completion",
                ) {
                    failures.push(format!("input {index}: {error}"));
                }
            }
            if failures.is_empty() {
                Ok(())
            } else {
                Err(format!(
                    "MLX could not quarantine all original inputs: {}; stop using this provider and its input storage",
                    failures.join("; ")
                ))
            }
        }
    }
    #[cfg(nxrt_resources)]
    pub(crate) fn same_input_backing(
        &self,
        index: usize,
        owner: &InputOwner,
    ) -> Result<bool, String> {
        let Some(input) = &self.inputs else {
            return Ok(false);
        };
        if input.api != owner.api || input.ort != owner.ort {
            return Ok(false);
        }
        let mut same = 0;
        unsafe {
            check(
                input.ort,
                ((*input.api).same_context_input.unwrap())(
                    input.context,
                    index,
                    owner.raw,
                    &mut same,
                ),
                "compare original input owner",
            )?;
        }
        Ok(same != 0)
    }
    #[cfg(nxrt_resources)]
    pub(crate) fn retain_input_backing(
        &self,
        index: usize,
    ) -> Result<Option<std::sync::Arc<InputOwner>>, String> {
        let Some(input) = &self.inputs else {
            return Ok(None);
        };
        let mut info: ort::NxrtInputBackingInfo = unsafe { std::mem::zeroed() };
        info.struct_size = size_of::<ort::NxrtInputBackingInfo>() as u32;
        unsafe {
            check(
                input.ort,
                ((*input.api).context_input_info.unwrap())(input.context, index, &mut info),
                "inspect original input backing",
            )?;
        }
        if info.present == 0 {
            return Ok(None);
        }
        let mut raw = std::ptr::null_mut();
        unsafe {
            check(
                input.ort,
                ((*input.api).retain_context_input.unwrap())(input.context, index, &mut raw),
                "retain original input backing",
            )?;
        }
        if raw.is_null() {
            return Err(format!(
                "MLX input {index}: host returned a null retained backing; fix the host input lifetime implementation"
            ));
        }
        Ok(Some(std::sync::Arc::new(InputOwner {
            raw,
            info,
            api: input.api,
            ort: input.ort,
        })))
    }
    /// Import only an input certified by the host's actual original source.
    /// Unsupported page ranges keep the existing scoped-copy path.
    pub(crate) fn try_import_immutable_input(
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
                    crate::trace::tracer().record_immutable_import(
                        info.identity,
                        info.view_offset,
                        info.view_bytes,
                        dtype,
                        shape,
                    );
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

/// An original host owner shared by the cache entry, escaped Data and MTLBuffer.
/// It does not retain a Plan, Runtime, Step scope or replacement quota grant.
#[cfg(nxrt_resources)]
pub(crate) struct InputOwner {
    raw: *mut ort::NxrtOwnedInputBacking,
    info: ort::NxrtInputBackingInfo,
    api: *const ort::NxrtInputBackingApi,
    ort: *const ort::OrtApi,
}
// SAFETY: the negotiated host ABI guarantees immutable owner metadata and
// thread-safe final release. This grants no cross-thread MLX execution/access.
#[cfg(nxrt_resources)]
unsafe impl Send for InputOwner {}
#[cfg(nxrt_resources)]
unsafe impl Sync for InputOwner {}
#[cfg(nxrt_resources)]
impl Drop for InputOwner {
    fn drop(&mut self) {
        unsafe {
            if let Err(error) = check(
                self.ort,
                ((*self.api).release.unwrap())(self.raw),
                "release original input backing",
            ) {
                eprintln!("{error}");
            }
        }
    }
}
#[cfg(nxrt_resources)]
unsafe extern "C" fn release_input_owner(raw: *mut std::ffi::c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(raw.cast::<std::sync::Arc<InputOwner>>()));
    }));
}
#[cfg(nxrt_resources)]
impl InputOwner {
    pub(crate) fn import(
        self: &std::sync::Arc<Self>,
        shape: &[i32],
        dtype: crate::sys::mlx::mlx_dtype,
    ) -> Result<Option<crate::mlx::Array>, String> {
        let stream = crate::mlx::Stream::new_default_cpu();
        let mut raw = unsafe { crate::sys::mlx::mlx_array_new() };
        if unsafe {
            crate::sys::mlx::mlx_zeros(
                &mut raw,
                shape.as_ptr(),
                shape.len(),
                dtype,
                stream.as_raw(),
            )
        } != 0
        {
            unsafe {
                crate::sys::mlx::mlx_array_free(raw);
            }
            return Err("MLX input backing: cannot construct shape/dtype descriptor; check its concrete layout".into());
        }
        let array = crate::mlx::Array::from_raw(raw);
        let owner = Box::into_raw(Box::new(self.clone())).cast();
        let mut error = [0; 1024];
        // Native consumes owner on every result; its Data and Metal buffer each
        // keep the same Arc through all actual device use and escaped views.
        let status = unsafe {
            ort::nxrt_mlx_import_input(
                array.as_raw().ctx,
                &self.info,
                owner,
                Some(release_input_owner),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        match status {
            0 => Ok(Some(array)),
            1 => Ok(None),
            _ => Err(native_error(
                "import original input backing",
                status,
                &error,
            )),
        }
    }
}

#[cfg(all(test, nxrt_resources))]
#[path = "resource_protocol_tests.rs"]
mod protocol_tests;

#[cfg(all(test, not(nxrt_resources)))]
#[path = "stock_namespace_tests.rs"]
mod stock_namespace_tests;
