use std::ffi::{CStr, CString};
use std::sync::{Mutex, OnceLock};

use crate::engine::{MlxError, TranslationContext};
use crate::mlx::VectorArray;
use crate::sys::mlx;

struct CachedMetalKernel {
    name: Vec<u8>,
    input_names: Vec<String>,
    output_names: Vec<String>,
    source: String,
    header: String,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
    raw: mlx::mlx_fast_metal_kernel,
}

// SAFETY: `mlx_fast_metal_kernel` wraps an immutable MLX compiled-kernel factory
// safe to invoke across calls once constructed.
unsafe impl Send for CachedMetalKernel {}
unsafe impl Sync for CachedMetalKernel {}

impl CachedMetalKernel {
    #[allow(clippy::too_many_arguments)]
    fn matches(
        &self,
        name: &[u8],
        input_names: &[&str],
        output_names: &[&str],
        source: &str,
        header: &str,
        ensure_row_contiguous: bool,
        atomic_outputs: bool,
    ) -> bool {
        self.ensure_row_contiguous == ensure_row_contiguous
            && self.atomic_outputs == atomic_outputs
            && self.name.as_slice() == name
            && self.input_names.len() == input_names.len()
            && self.output_names.len() == output_names.len()
            && self.header == header
            && self
                .input_names
                .iter()
                .zip(input_names)
                .all(|(a, b)| a == b)
            && self
                .output_names
                .iter()
                .zip(output_names)
                .all(|(a, b)| a == b)
            && self.source == source
    }
}

pub(crate) fn cached_fast_metal_kernel(
    name: &CStr,
    input_names: &[&str],
    output_names: &[&str],
    source: &str,
    header: &str,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
) -> Result<mlx::mlx_fast_metal_kernel, MlxError> {
    static CACHE: OnceLock<Mutex<Vec<CachedMetalKernel>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let name_bytes = name.to_bytes();
    {
        let entries = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = entries.iter().find(|e| {
            e.matches(
                name_bytes,
                input_names,
                output_names,
                source,
                header,
                ensure_row_contiguous,
                atomic_outputs,
            )
        }) {
            return Ok(entry.raw);
        }
    }

    let names = VectorString::new(input_names)?;
    let outputs = VectorString::new(output_names)?;
    let source_c = CString::new(source)
        .map_err(|_| "MLX Metal: kernel source contains a NUL byte".to_string())?;
    let header_c = CString::new(header)
        .map_err(|_| "MLX Metal: kernel header contains a NUL byte".to_string())?;
    let raw = unsafe {
        mlx::mlx_fast_metal_kernel_new(
            name.as_ptr(),
            names.as_raw(),
            outputs.as_raw(),
            source_c.as_ptr(),
            header_c.as_ptr(),
            ensure_row_contiguous,
            atomic_outputs,
        )
    };
    if raw.ctx.is_null() {
        return Err("MLX Metal: cannot create kernel; check the MLX/Metal installation".into());
    }

    let mut entries = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = entries.iter().find(|e| {
        e.matches(
            name_bytes,
            input_names,
            output_names,
            source,
            header,
            ensure_row_contiguous,
            atomic_outputs,
        )
    }) {
        unsafe { mlx::mlx_fast_metal_kernel_free(raw) };
        return Ok(entry.raw);
    }
    entries.push(CachedMetalKernel {
        name: name_bytes.to_vec(),
        input_names: input_names.iter().map(|s| (*s).to_string()).collect(),
        output_names: output_names.iter().map(|s| (*s).to_string()).collect(),
        source: source.to_string(),
        header: header.to_string(),
        ensure_row_contiguous,
        atomic_outputs,
        raw,
    });
    Ok(raw)
}

pub(crate) fn is_gpu(ctx: &TranslationContext) -> Result<bool, MlxError> {
    let mut device = unsafe { mlx::mlx_device_new() };
    let mut kind = mlx::mlx_device_type__MLX_CPU;
    let mut rc = unsafe { mlx::mlx_stream_get_device(&mut device, ctx.stream()) };
    if rc == 0 {
        rc = unsafe { mlx::mlx_device_get_type(&mut kind, device) };
    }
    unsafe { mlx::mlx_device_free(device) };
    if rc != 0 {
        return Err(
            "MLX Metal: cannot inspect the execution stream; verify the MLX device and Metal setup"
                .into(),
        );
    }
    Ok(kind == mlx::mlx_device_type__MLX_GPU)
}

struct ConfigHandle(mlx::mlx_fast_metal_kernel_config);

impl Drop for ConfigHandle {
    fn drop(&mut self) {
        unsafe { mlx::mlx_fast_metal_kernel_config_free(self.0) };
    }
}

pub(crate) struct Kernel<'a> {
    pub name: &'static CStr,
    pub source: &'static str,
    pub header: &'a str,
    pub templates: &'a [(&'static str, i32)],
    pub shape: &'a [i32],
    pub dtype: mlx::mlx_dtype,
    pub grid: [i32; 3],
    pub group: [i32; 3],
}

impl Kernel<'_> {
    pub fn run(
        &self,
        ctx: &mut TranslationContext,
        inputs: &[(&str, mlx::mlx_array)],
    ) -> Result<mlx::mlx_array, MlxError> {
        let names = inputs.iter().map(|(name, _)| *name).collect::<Vec<_>>();
        let kernel = cached_fast_metal_kernel(
            self.name,
            &names,
            &["y"],
            self.source,
            self.header,
            true,
            false,
        )?;
        let config = ConfigHandle(unsafe { mlx::mlx_fast_metal_kernel_config_new() });
        if config.0.ctx.is_null() {
            return Err(
                "MLX Metal: cannot allocate dispatch configuration; check available memory".into(),
            );
        }
        let mut rc = unsafe {
            mlx::mlx_fast_metal_kernel_config_add_template_arg_dtype(
                config.0,
                c"WT".as_ptr(),
                self.dtype,
            )
        };
        for &(name, value) in self.templates {
            let name = CString::new(name).expect("static template name has no NUL");
            rc |= unsafe {
                mlx::mlx_fast_metal_kernel_config_add_template_arg_int(
                    config.0,
                    name.as_ptr(),
                    value,
                )
            };
        }
        rc |= unsafe {
            mlx::mlx_fast_metal_kernel_config_add_output_arg(
                config.0,
                self.shape.as_ptr(),
                self.shape.len(),
                self.dtype,
            )
        };
        let [x, y, z] = self.grid;
        rc |= unsafe { mlx::mlx_fast_metal_kernel_config_set_grid(config.0, x, y, z) };
        let [x, y, z] = self.group;
        rc |= unsafe { mlx::mlx_fast_metal_kernel_config_set_thread_group(config.0, x, y, z) };
        let mut arrays = VectorArray::new();
        for &(_, array) in inputs {
            let array = if ctx.ndim(array) == 0 {
                ctx.reshape(array, &[1])?
            } else {
                array
            };
            arrays.append(array);
        }
        let mut output = VectorArray::new();
        if rc == 0 {
            rc = unsafe {
                mlx::mlx_fast_metal_kernel_apply(
                    output.as_mut_ptr(),
                    kernel,
                    arrays.as_raw(),
                    config.0,
                    ctx.stream(),
                )
            };
        }
        if rc != 0 || output.size() != 1 {
            return Err(format!(
                "MLX Metal kernel {} dispatch failed (status {rc}); check the preceding compiler/device error",
                self.name.to_string_lossy()
            ));
        }
        Ok(ctx.keep(output.get(0)))
    }
}

pub(crate) struct VectorString(mlx::mlx_vector_string);

impl VectorString {
    pub(crate) fn new(items: &[&str]) -> Result<Self, MlxError> {
        let result = Self(unsafe { mlx::mlx_vector_string_new() });
        for item in items {
            let name = CString::new(*item).map_err(|_| {
                "MLX Metal: argument name contains a NUL byte; use a valid kernel identifier"
                    .to_string()
            })?;
            if unsafe { mlx::mlx_vector_string_append_value(result.0, name.as_ptr()) } != 0 {
                return Err(
                    "MLX Metal: cannot allocate argument names; check available memory".into(),
                );
            }
        }
        Ok(result)
    }

    pub(crate) fn as_raw(&self) -> mlx::mlx_vector_string {
        self.0
    }
}

impl Drop for VectorString {
    fn drop(&mut self) {
        unsafe { mlx::mlx_vector_string_free(self.0) };
    }
}
