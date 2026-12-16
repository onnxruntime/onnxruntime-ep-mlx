//! Always-registered ORT custom op domain `com.ort.mlx` exposing `PackedInt4MatMul`.
//!
//! `PackedInt4MatMul(activation, packed_weights, packed_scales) -> output` stores group-32
//! symmetric quantized weights in the Metal 4.0 NAX cooperative-tensor lane layout:
//!   - `activation`: `FLOAT16` `[..., K]` (`K = groups * 32`)
//!   - `packed_weights`: `UINT32` `[N / 32, K / 32, 32, 4]` (INT4) or `[N / 32, K / 32, 32, 3]` (INT3)
//!   - `packed_scales`: `FLOAT16` `[N / 32, K / 32, 8, 4]`
//!   - `output`: `FLOAT16` `[..., N]`

use std::ffi::{CString, c_char, c_void};
use std::ptr;

use crate::sys::ort::{self, *};

pub const DOMAIN: &str = "com.ort.mlx";
pub const OP: &str = "PackedInt4MatMul";
pub const FP16: u32 = ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
pub const UINT32: u32 = ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32;

#[repr(C)]
pub struct Schema {
    op: OrtCustomOp,
    api: *const OrtApi,
    provider: CString,
    pub domain: *mut OrtCustomOpDomain,
}

impl Schema {
    pub unsafe fn new(api: *const OrtApi, provider: CString) -> Result<Box<Self>, *mut OrtStatus> {
        unsafe {
            let mut op: OrtCustomOp = std::mem::zeroed();
            op.version = crate::factory::ORT_API_VERSION;
            op.GetName = Some(name);
            op.GetExecutionProviderType = Some(ep);
            op.GetInputTypeCount = Some(three);
            op.GetInputType = Some(input_type);
            op.GetOutputTypeCount = Some(one);
            op.GetOutputType = Some(output_type);
            op.GetInputCharacteristic = Some(required);
            op.GetOutputCharacteristic = Some(required);
            op.GetInputMemoryType = Some(memory);
            op.CreateKernelV2 = Some(refuse);
            op.KernelDestroy = Some(destroy);
            op.InferOutputShapeFn = Some(infer);
            let mut schema = Box::new(Self {
                op,
                api,
                provider,
                domain: ptr::null_mut(),
            });
            let api = &*api;
            let status =
                (api.CreateCustomOpDomain.unwrap())(c"com.ort.mlx".as_ptr(), &mut schema.domain);
            if !status.is_null() {
                return Err(status);
            }
            let status = (api.CustomOpDomain_Add.unwrap())(schema.domain, &schema.op);
            if !status.is_null() {
                return Err(status);
            }
            Ok(schema)
        }
    }
}

impl Drop for Schema {
    fn drop(&mut self) {
        if !self.domain.is_null() {
            unsafe { ((*self.api).ReleaseCustomOpDomain.unwrap())(self.domain) };
        }
    }
}

unsafe extern "C" fn name(_: *const OrtCustomOp) -> *const c_char {
    c"PackedInt4MatMul".as_ptr()
}

unsafe extern "C" fn ep(op: *const OrtCustomOp) -> *const c_char {
    unsafe { (*op.cast::<Schema>()).provider.as_ptr() }
}

unsafe extern "C" fn three(_: *const OrtCustomOp) -> usize {
    3
}

unsafe extern "C" fn one(_: *const OrtCustomOp) -> usize {
    1
}

unsafe extern "C" fn input_type(_: *const OrtCustomOp, index: usize) -> u32 {
    if index == 1 { UINT32 } else { FP16 }
}

unsafe extern "C" fn output_type(_: *const OrtCustomOp, _: usize) -> u32 {
    FP16
}

unsafe extern "C" fn required(
    _: *const OrtCustomOp,
    _: usize,
) -> OrtCustomOpInputOutputCharacteristic {
    ort::OrtCustomOpInputOutputCharacteristic_INPUT_OUTPUT_REQUIRED
}

unsafe extern "C" fn memory(_: *const OrtCustomOp, _: usize) -> OrtMemType {
    ort::OrtMemType_OrtMemTypeDefault
}

unsafe extern "C" fn destroy(_: *mut c_void) {}

unsafe extern "C" fn refuse(
    _: *const OrtCustomOp,
    api: *const OrtApi,
    _: *const OrtKernelInfo,
    _: *mut *mut c_void,
) -> *mut OrtStatus {
    unsafe {
        ((*api).CreateStatus.unwrap())(
            OrtErrorCode_ORT_NOT_IMPLEMENTED,
            c"PackedInt4MatMul requires execution in an MLXExecutionProvider partition".as_ptr(),
        )
    }
}

fn infer_output_cols(tile_dim: i64) -> Result<i64, &'static str> {
    if tile_dim < 0 {
        Ok(-1)
    } else if tile_dim == 0 {
        Err("Packed INT4 weight tile count must be positive")
    } else {
        tile_dim.checked_mul(32).ok_or("Packed INT4 N overflow")
    }
}

unsafe extern "C" fn infer(
    op: *const OrtCustomOp,
    ctx: *mut OrtShapeInferContext,
) -> *mut OrtStatus {
    let api = unsafe { &*(*op.cast::<Schema>()).api };
    unsafe {
        crate::guard_ffi_status(api, "packed INT4 shape inference", || {
            let mut input = ptr::null_mut();
            let mut weights = ptr::null_mut();
            let mut output = ptr::null_mut();
            let result = (|| {
                let check = |status| crate::device::check(api, status, OP);
                let get = api.ShapeInferContext_GetInputTypeShape.unwrap();
                check(get(ctx, 0, &mut input))?;
                check(get(ctx, 1, &mut weights))?;
                let mut rank = 0;
                let mut wrank = 0;
                let get_rank = api.GetDimensionsCount.unwrap();
                check(get_rank(input, &mut rank))?;
                check(get_rank(weights, &mut wrank))?;
                if rank == 0 || wrank != 4 {
                    return Err("Invalid packed INT4 weight or activation rank".into());
                }
                let mut dims = vec![0; rank];
                let mut symbols = vec![ptr::null(); rank];
                let mut w = [0; 4];
                let get_dims = api.GetDimensions.unwrap();
                check(get_dims(input, dims.as_mut_ptr(), rank))?;
                check(get_dims(weights, w.as_mut_ptr(), 4))?;
                check((api.GetSymbolicDimensions.unwrap())(
                    input,
                    symbols.as_mut_ptr(),
                    rank,
                ))?;
                dims[rank - 1] = infer_output_cols(w[0])?;
                symbols[rank - 1] = c"".as_ptr();
                for symbol in &mut symbols {
                    if symbol.is_null() {
                        *symbol = c"".as_ptr();
                    }
                }
                check((api.CreateTensorTypeAndShapeInfo.unwrap())(&mut output))?;
                check((api.SetTensorElementType.unwrap())(output, FP16))?;
                check((api.SetDimensions.unwrap())(output, dims.as_ptr(), rank))?;
                check((api.SetSymbolicDimensions.unwrap())(
                    output,
                    symbols.as_mut_ptr(),
                    rank,
                ))?;
                check((api.ShapeInferContext_SetOutputTypeShape.unwrap())(
                    ctx, 0, output,
                ))
            })();
            if !output.is_null() {
                (api.ReleaseTensorTypeAndShapeInfo.unwrap())(output);
            }
            // ORT owns and retains the input descriptors in the inference context.
            result
                .err()
                .map_or(ptr::null_mut(), |error| crate::device::status(api, error))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::infer_output_cols;

    #[test]
    fn infer_output_cols_handles_static_dynamic_zero_and_overflow() {
        assert_eq!(infer_output_cols(4), Ok(128));
        assert_eq!(infer_output_cols(-1), Ok(-1));
        assert!(infer_output_cols(0).is_err());
        assert!(infer_output_cols(i64::MAX).is_err());
    }
}
