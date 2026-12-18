//! Reduction op handlers: ReduceSum/Mean/Max/Min/Prod/SumSquare/L1/L2/LogSum/LogSumExp, ArgMax,
//! ArgMin, CumSum, CumProd, Hardmax and (multi-output) TopK. Faithful port of the C++ `ops/reduction.cc` +
//! `ops/reduction2.cc` + the ArgMin/ArgMax handlers from `ops/math.cc`.
//!
//! Both opset forms are handled: axes as the legacy INTS attribute (opset-13) AND as the opset-18
//! `axes` INPUT tensor (read at translate time via `RawHost`), plus `keepdims` and
//! `noop_with_empty_axes`. Zero-size inputs are handled ON MLX (Max/Min/LogSumExp fill a
//! correctly-shaped identity array instead of calling the aborting kernel).

use crate::engine::{MlxError, NodeDesc, Src, TranslationContext};
use crate::registry::{
    ClaimResult, CompileShapeSafety, K_ANY_OPSET, NodeView, OpRegistration, OpRegistry, is_float64,
    is_mlx_cpu_float, is_mlx_float, is_mlx_numeric,
};
use crate::sys::mlx;
use crate::sys::ort;
use crate::{deny, require};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Sum,
    Max,
    Mean,
    Min,
    Prod,
    LogSumExp,
}

#[derive(Clone, Copy, PartialEq)]
enum PreOp {
    None,
    Abs,
    Square,
}

#[derive(Clone, Copy, PartialEq)]
enum PostOp {
    None,
    Log,
    Sqrt,
}

fn is_mlx_integer_dtype(dtype: mlx::mlx_dtype) -> bool {
    dtype == mlx::mlx_dtype__MLX_INT8
        || dtype == mlx::mlx_dtype__MLX_INT16
        || dtype == mlx::mlx_dtype__MLX_INT32
        || dtype == mlx::mlx_dtype__MLX_INT64
        || dtype == mlx::mlx_dtype__MLX_UINT8
        || dtype == mlx::mlx_dtype__MLX_UINT16
        || dtype == mlx::mlx_dtype__MLX_UINT32
        || dtype == mlx::mlx_dtype__MLX_UINT64
}

fn has_axes_input(n: &NodeDesc) -> bool {
    n.inputs.len() >= 2 && n.inputs[1].source != Src::Absent
}

fn read_axes(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<Vec<i64>, MlxError> {
    if has_axes_input(n) {
        return ctx.read_ints_eval(&n.inputs[1]);
    }
    Ok(n.int_arrays.get("axes").cloned().unwrap_or_default())
}

pub(super) fn normalize_axes(axes: &[i64], rank: i32) -> Result<Vec<i32>, MlxError> {
    let mut out: Vec<i32> = Vec::with_capacity(axes.len());
    for &raw in axes {
        let axis = if raw < 0 { raw + rank as i64 } else { raw };
        if axis < 0 || axis >= rank as i64 {
            return Err("MLX reduction axis is out of range".to_string());
        }
        let v = axis as i32;
        if out.contains(&v) {
            return Err("MLX reduction axes contain a duplicate".to_string());
        }
        out.push(v);
    }
    Ok(out)
}

/// Fill a correctly-shaped identity array for a zero-size Max/Min/LogSumExp reduction (the MLX kernel
/// aborts at construction on an empty input, so synthesise the result directly).
fn empty_reduce(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    axes: &[i32],
    reduce_all: bool,
    keepdims: bool,
    kind: Kind,
) -> Result<mlx::mlx_array, MlxError> {
    let in_shape = ctx.shape_of(x);
    let rank = in_shape.len();
    let mut reduced = vec![false; rank];
    if reduce_all {
        reduced.iter_mut().for_each(|r| *r = true);
    } else {
        for &a in axes {
            if (a as usize) < rank {
                reduced[a as usize] = true;
            }
        }
    }
    let mut out_shape: Vec<i32> = Vec::new();
    for i in 0..rank {
        if reduced[i] {
            if keepdims {
                out_shape.push(1);
            }
        } else {
            out_shape.push(in_shape[i]);
        }
    }
    let dt = ctx.dtype_of(x);
    let minimum = kind == Kind::Min;
    let float_identity = if minimum {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };
    let scalar = match dt {
        mlx::mlx_dtype__MLX_FLOAT64 => ctx.scalar_f64(float_identity),
        mlx::mlx_dtype__MLX_FLOAT32
        | mlx::mlx_dtype__MLX_FLOAT16
        | mlx::mlx_dtype__MLX_BFLOAT16 => ctx.scalar_f32(float_identity as f32),
        mlx::mlx_dtype__MLX_BOOL => ctx.scalar_bool(minimum),
        mlx::mlx_dtype__MLX_INT8 => ctx.scalar_i64(if minimum {
            i8::MAX as i64
        } else {
            i8::MIN as i64
        }),
        mlx::mlx_dtype__MLX_INT16 => ctx.scalar_i64(if minimum {
            i16::MAX as i64
        } else {
            i16::MIN as i64
        }),
        mlx::mlx_dtype__MLX_INT32 => ctx.scalar_i64(if minimum {
            i32::MAX as i64
        } else {
            i32::MIN as i64
        }),
        mlx::mlx_dtype__MLX_INT64 => ctx.scalar_i64(if minimum { i64::MAX } else { i64::MIN }),
        mlx::mlx_dtype__MLX_UINT8
        | mlx::mlx_dtype__MLX_UINT16
        | mlx::mlx_dtype__MLX_UINT32
        | mlx::mlx_dtype__MLX_UINT64 => ctx.scalar_i64(if minimum { -1 } else { 0 }),
        _ => return Err("MLX empty reduction has an unsupported dtype".to_string()),
    };
    let scalar = ctx.astype(scalar, dt)?;
    ctx.emit(|res, s| unsafe {
        mlx::mlx_full(res, out_shape.as_ptr(), out_shape.len(), scalar, dt, s)
    })
}

fn apply_reduction(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    axes: &[i32],
    reduce_all: bool,
    keepdims: bool,
    kind: Kind,
) -> Result<mlx::mlx_array, MlxError> {
    if matches!(kind, Kind::Max | Kind::Min | Kind::LogSumExp) && ctx.size_of(x) == 0 {
        return empty_reduce(ctx, x, axes, reduce_all, keepdims, kind);
    }
    // Boolean max is logical OR (False < True), not a numeric max kernel.
    if kind == Kind::Max && ctx.dtype_of(x) == mlx::mlx_dtype__MLX_BOOL {
        return if reduce_all {
            ctx.emit(|res, s| unsafe { mlx::mlx_any(res, x, keepdims, s) })
        } else {
            ctx.emit(|res, s| unsafe {
                mlx::mlx_any_axes(res, x, axes.as_ptr(), axes.len(), keepdims, s)
            })
        };
    }
    if kind == Kind::Min && ctx.dtype_of(x) == mlx::mlx_dtype__MLX_BOOL {
        return if reduce_all {
            ctx.emit(|res, s| unsafe { mlx::mlx_all(res, x, keepdims, s) })
        } else {
            ctx.emit(|res, s| unsafe {
                mlx::mlx_all_axes(res, x, axes.as_ptr(), axes.len(), keepdims, s)
            })
        };
    }
    if reduce_all {
        match kind {
            Kind::Sum => ctx.emit(|res, s| unsafe { mlx::mlx_sum(res, x, keepdims, s) }),
            Kind::Max => ctx.emit(|res, s| unsafe { mlx::mlx_max(res, x, keepdims, s) }),
            Kind::Mean => ctx.emit(|res, s| unsafe { mlx::mlx_mean(res, x, keepdims, s) }),
            Kind::Min => ctx.emit(|res, s| unsafe { mlx::mlx_min(res, x, keepdims, s) }),
            Kind::Prod => ctx.emit(|res, s| unsafe { mlx::mlx_prod(res, x, keepdims, s) }),
            Kind::LogSumExp => {
                ctx.emit(|res, s| unsafe { mlx::mlx_logsumexp(res, x, keepdims, s) })
            }
        }
    } else {
        let n = axes.len();
        let p = axes.as_ptr();
        match kind {
            Kind::Sum => ctx.emit(|res, s| unsafe { mlx::mlx_sum_axes(res, x, p, n, keepdims, s) }),
            Kind::Max => ctx.emit(|res, s| unsafe { mlx::mlx_max_axes(res, x, p, n, keepdims, s) }),
            Kind::Mean => {
                ctx.emit(|res, s| unsafe { mlx::mlx_mean_axes(res, x, p, n, keepdims, s) })
            }
            Kind::Min => ctx.emit(|res, s| unsafe { mlx::mlx_min_axes(res, x, p, n, keepdims, s) }),
            Kind::Prod => {
                ctx.emit(|res, s| unsafe { mlx::mlx_prod_axes(res, x, p, n, keepdims, s) })
            }
            Kind::LogSumExp => {
                ctx.emit(|res, s| unsafe { mlx::mlx_logsumexp_axes(res, x, p, n, keepdims, s) })
            }
        }
    }
}

fn reduce(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    kind: Kind,
    pre: PreOp,
    post: PostOp,
) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let body = match pre {
        PreOp::None => x,
        PreOp::Abs => ctx.emit(|res, s| unsafe { mlx::mlx_abs(res, x, s) })?,
        PreOp::Square => ctx.emit(|res, s| unsafe { mlx::mlx_square(res, x, s) })?,
    };

    let raw_axes = read_axes(ctx, n)?;
    let noop = n.ints.get("noop_with_empty_axes").copied().unwrap_or(0) != 0;

    let apply_post =
        |ctx: &mut TranslationContext, v: mlx::mlx_array| -> Result<mlx::mlx_array, MlxError> {
            match post {
                PostOp::None => Ok(v),
                PostOp::Log => ctx.emit(|res, s| unsafe { mlx::mlx_log(res, v, s) }),
                PostOp::Sqrt => ctx.emit(|res, s| unsafe { mlx::mlx_sqrt(res, v, s) }),
            }
        };

    if raw_axes.is_empty() && noop {
        let out = apply_post(ctx, body)?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }

    let rank = ctx.ndim(x) as i32;
    let axes = if raw_axes.is_empty() {
        Vec::new()
    } else {
        normalize_axes(&raw_axes, rank)?
    };
    let keepdims = n.ints.get("keepdims").copied().unwrap_or(1) != 0;
    let reduced = apply_reduction(ctx, body, &axes, raw_axes.is_empty(), keepdims, kind)?;
    let out = apply_post(ctx, reduced)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

macro_rules! reduce_handler {
    ($name:ident, $kind:expr, $pre:expr, $post:expr) => {
        fn $name(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
            reduce(ctx, n, $kind, $pre, $post)
        }
    };
}

reduce_handler!(reduce_sum_op, Kind::Sum, PreOp::None, PostOp::None);
reduce_handler!(reduce_mean_op, Kind::Mean, PreOp::None, PostOp::None);
reduce_handler!(reduce_max_op, Kind::Max, PreOp::None, PostOp::None);
reduce_handler!(reduce_min_op, Kind::Min, PreOp::None, PostOp::None);
reduce_handler!(reduce_prod_op, Kind::Prod, PreOp::None, PostOp::None);
reduce_handler!(reduce_sumsquare_op, Kind::Sum, PreOp::Square, PostOp::None);
reduce_handler!(reduce_l1_op, Kind::Sum, PreOp::Abs, PostOp::None);
reduce_handler!(reduce_l2_op, Kind::Sum, PreOp::Square, PostOp::Sqrt);
reduce_handler!(reduce_logsum_op, Kind::Sum, PreOp::None, PostOp::Log);
reduce_handler!(
    reduce_logsumexp_op,
    Kind::LogSumExp,
    PreOp::None,
    PostOp::None
);

// ---- ArgMin / ArgMax ---------------------------------------------------------------------------

type ArgOp =
    unsafe extern "C" fn(*mut mlx::mlx_array, mlx::mlx_array, i32, bool, mlx::mlx_stream) -> i32;

fn argminmax(ctx: &mut TranslationContext, n: &NodeDesc, op: ArgOp) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let rank = ctx.ndim(x) as i32;
    let mut axis = n.ints.get("axis").copied().unwrap_or(0) as i32;
    if axis < 0 {
        axis += rank;
    }
    let keepdims = n.ints.get("keepdims").copied().unwrap_or(1) != 0;
    let select_last = n.ints.get("select_last_index").copied().unwrap_or(0) != 0;
    let dim = ctx.dim(x, axis);

    let arg_input = if select_last {
        let rev = ctx.emit(|res, s| unsafe {
            mlx::mlx_arange(
                res,
                (dim - 1) as f64,
                -1.0,
                -1.0,
                mlx::mlx_dtype__MLX_INT32,
                s,
            )
        })?;
        ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, x, rev, axis, s) })?
    } else {
        x
    };

    let result = ctx.emit(|res, s| unsafe { op(res, arg_input, axis, keepdims, s) })?;
    let mut result = ctx.astype(result, mlx::mlx_dtype__MLX_INT64)?;
    if select_last {
        let base = ctx.scalar_i64((dim - 1) as i64);
        result = ctx.binary(mlx::mlx_subtract, base, result)?;
    }
    ctx.bind(&n.outputs[0], result);
    Ok(())
}

fn argmax_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    argminmax(ctx, n, mlx::mlx_argmax_axis)
}

fn argmin_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    argminmax(ctx, n, mlx::mlx_argmin_axis)
}

// ---- CumSum ------------------------------------------------------------------------------------

fn read_scalar_int(
    ctx: &TranslationContext,
    r: &crate::engine::TensorRef,
) -> Result<i64, MlxError> {
    let h = ctx.raw_host(r)?;
    if h.count != 1 || h.data.is_null() {
        return Err("MLX expected a scalar integer input".to_string());
    }
    match h.dtype {
        t if t == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 => {
            Ok(unsafe { *(h.data as *const i32) } as i64)
        }
        t if t == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => {
            Ok(unsafe { *(h.data as *const i64) })
        }
        _ => Err("MLX expected an int32 or int64 scalar input".to_string()),
    }
}

fn cumsum_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let axis = scan_axis(read_scalar_int(ctx, &n.inputs[1])?, ctx.ndim(x), "CumSum")?;
    let reverse = n.ints.get("reverse").copied().unwrap_or(0) != 0;
    let inclusive = n.ints.get("exclusive").copied().unwrap_or(0) == 0;
    let out = ctx.cumsum(x, axis, reverse, inclusive)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

fn scan_axis(raw: i64, rank: usize, op: &str) -> Result<i32, MlxError> {
    let rank = rank as i64;
    if rank == 0 || raw < -rank || raw >= rank {
        return Err(format!(
            "{op}: axis {raw} is invalid for rank {rank}; use a rank >= 1 tensor and an axis in [-rank, rank-1]"
        ));
    }
    Ok(if raw < 0 { raw + rank } else { raw } as i32)
}

fn logcumsumexp_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "LogCumSumExp requires one input and one output"
    );
    let (Some(x), Some(y)) = (node.input_info(0), node.output_info(0)) else {
        deny!("LogCumSumExp requires input/output tensor type information");
    };
    require!(
        is_mlx_cpu_float(x.dtype) && y.dtype == x.dtype,
        "LogCumSumExp requires matching float16/bfloat16/float32/float64 input and output"
    );
    if node.input_rank_known(0) == Some(true) {
        scan_axis(node.int_attr("axis", 0), x.shape.len(), "LogCumSumExp")?;
    }
    Ok(())
}

fn logcumsumexp_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let axis = scan_axis(
        n.ints.get("axis").copied().unwrap_or(0),
        ctx.ndim(x),
        "LogCumSumExp",
    )?;
    let dtype = ctx.dtype_of(x);
    if ctx.size_of(x) == 0 {
        let y = ctx.zeros(&ctx.shape_of(x), dtype)?;
        ctx.bind(&n.outputs[0], y);
        return Ok(());
    }
    let work = if dtype == mlx::mlx_dtype__MLX_FLOAT64 {
        x
    } else {
        ctx.astype(x, mlx::mlx_dtype__MLX_FLOAT32)?
    };
    let y =
        ctx.emit(|res, s| unsafe { mlx::mlx_logcumsumexp_axis(res, work, axis, false, true, s) })?;
    let y = ctx.astype(y, dtype)?;
    ctx.bind(&n.outputs[0], y);
    Ok(())
}

/// ONNX cumulative reductions change values, never extents: axis/exclusive/reverse do not
/// participate in shape inference, and symbolic dimensions pass through unchanged.
fn infer_cumulative_output_shape(data_shape: &[i64]) -> Vec<i64> {
    data_shape.to_vec()
}

fn shape_metadata_compatible(expected: &[i64], actual: &[i64]) -> bool {
    expected.len() == actual.len()
        && expected
            .iter()
            .zip(actual)
            .all(|(&want, &got)| want < 0 || got < 0 || want == got)
}

// ---- CumProd -----------------------------------------------------------------------------------

fn cumprod_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let axis = scan_axis(read_scalar_int(ctx, &n.inputs[1])?, ctx.ndim(x), "CumProd")?;
    let reverse = n.ints.get("reverse").copied().unwrap_or(0) != 0;
    let inclusive = n.ints.get("exclusive").copied().unwrap_or(0) == 0;
    let out = ctx.cumprod(x, axis, reverse, inclusive)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- Hardmax -----------------------------------------------------------------------------------

fn hardmax_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let shape = ctx.shape_of(x);
    let rank = shape.len() as i32;
    let legacy = n.since_version < 13;
    let mut axis = n
        .ints
        .get("axis")
        .copied()
        .unwrap_or(if legacy { 1 } else { -1 }) as i32;
    if axis < 0 {
        axis += rank;
    }
    if axis < 0 || axis >= rank {
        return Err("MLX Hardmax axis is out of range".to_string());
    }

    let (input, hardmax_axis, hardmax_dim) = if legacy {
        let outer = shape[..axis as usize].iter().product();
        let inner = shape[axis as usize..].iter().product();
        (ctx.reshape(x, &[outer, inner])?, 1, inner)
    } else {
        (x, axis, shape[axis as usize])
    };
    if hardmax_dim <= 0 {
        return Err("MLX Hardmax requires a non-empty selected axis".to_string());
    }

    let maxima =
        ctx.emit(|res, s| unsafe { mlx::mlx_argmax_axis(res, input, hardmax_axis, true, s) })?;
    let indices = ctx.arange(0.0, hardmax_dim as f64, 1.0, mlx::mlx_dtype__MLX_UINT32)?;
    let mut index_shape = vec![1; ctx.ndim(input)];
    index_shape[hardmax_axis as usize] = hardmax_dim;
    let indices = ctx.reshape(indices, &index_shape)?;
    let selected = ctx.binary(mlx::mlx_equal, indices, maxima)?;
    let selected = ctx.astype(selected, ctx.dtype_of(x))?;
    let out = if legacy {
        let reshaped = ctx.reshape(selected, &shape)?;
        ctx.contiguous(reshaped)?
    } else {
        selected
    };
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- TopK (multi-output) -----------------------------------------------------------------------

const TOPK_METAL_HEADER: &str = r#"
inline uint float_to_ordered_key(float f) {
  uint u = as_type<uint>(f);
  uint mag = u & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) return 1u;
  if (mag == 0u) u = 0u;
  return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
inline uint float_to_ordered_key(half h) {
  ushort bits = as_type<ushort>(h);
  ushort mag = bits & (ushort)0x7FFFu;
  if (mag > (ushort)0x7C00u) return 1u;
  if (mag == (ushort)0u) bits = (ushort)0u;
  uint u = (uint)bits;
  return (u ^ ((u & 0x8000u) ? 0xFFFFu : 0x8000u)) + 2u;
}
"#;

const TOPK_STAGE1_METAL: &str = r#"
  const uint tid = thread_position_in_threadgroup.x;
  const uint part = threadgroup_position_in_grid.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;

  const uint N = (uint)x_shape[1];
  const uint P = (uint)NUM_PARTS;
  const uint chunk = (N + P - 1u) / P;
  const uint start = part * chunk;
  const uint end = min(start + chunk, N);
  const size_t row_base = (size_t)row * (size_t)N;

  uint keys[PER_THREAD];
  uint idxs[PER_THREAD];
  #pragma unroll
  for (int j = 0; j < PER_THREAD; ++j) {
    uint c = start + (uint)j * 256u + tid;
    if (c < end) {
      keys[j] = float_to_ordered_key(x[row_base + (size_t)c]);
      idxs[j] = c;
    } else {
      keys[j] = 0u;
      idxs[j] = 0xFFFFFFFFu;
    }
  }

  threadgroup uint tg_keys[8];
  threadgroup uint tg_idxs[8];
  threadgroup uint tg_win_idx;

  const size_t out_base = ((size_t)row * (size_t)P + (size_t)part) * (size_t)K;
  for (uint r = 0; r < (uint)K; ++r) {
    uint best_k = 0u;
    uint best_i = 0xFFFFFFFFu;
    int best_j = 0;
    #pragma unroll
    for (int j = 0; j < PER_THREAD; ++j) {
      uint kj = keys[j];
      uint ij = idxs[j];
      if (kj > best_k || (kj == best_k && ij < best_i)) {
        best_k = kj;
        best_i = ij;
        best_j = j;
      }
    }
    uint sg_k = simd_max(best_k);
    uint sg_i = simd_min(best_k == sg_k ? best_i : 0xFFFFFFFFu);
    if (lane == 0u) {
      tg_keys[sg] = sg_k;
      tg_idxs[sg] = sg_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      uint k8 = lane < 8u ? tg_keys[lane] : 0u;
      uint i8 = lane < 8u ? tg_idxs[lane] : 0xFFFFFFFFu;
      uint wk = simd_max(k8);
      uint wi = simd_min(k8 == wk ? i8 : 0xFFFFFFFFu);
      if (lane == 0u) {
        tg_win_idx = wi;
        part_keys[out_base + (size_t)r] = wk;
        part_idxs[out_base + (size_t)r] = wi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (best_i == tg_win_idx && best_k != 0u) {
      keys[best_j] = 0u;
      idxs[best_j] = 0xFFFFFFFFu;
    }
  }
"#;

const TOPK_STAGE2_METAL: &str = r#"
  const uint tid = thread_position_in_threadgroup.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;

  const uint N = (uint)x_shape[1];
  const uint total = (uint)NUM_PARTS * (uint)K;
  const size_t in_base = (size_t)row * (size_t)total;
  const size_t row_base = (size_t)row * (size_t)N;

  uint keys[S2_PER_THREAD];
  uint idxs[S2_PER_THREAD];
  #pragma unroll
  for (int j = 0; j < S2_PER_THREAD; ++j) {
    uint c = (uint)j * 256u + tid;
    if (c < total) {
      keys[j] = part_keys[in_base + (size_t)c];
      idxs[j] = part_idxs[in_base + (size_t)c];
    } else {
      keys[j] = 0u;
      idxs[j] = 0xFFFFFFFFu;
    }
  }

  threadgroup uint tg_keys[8];
  threadgroup uint tg_idxs[8];
  threadgroup uint tg_win_idx;

  const size_t out_base = (size_t)row * (size_t)K;
  for (uint r = 0; r < (uint)K; ++r) {
    uint best_k = 0u;
    uint best_i = 0xFFFFFFFFu;
    int best_j = 0;
    #pragma unroll
    for (int j = 0; j < S2_PER_THREAD; ++j) {
      uint kj = keys[j];
      uint ij = idxs[j];
      if (kj > best_k || (kj == best_k && ij < best_i)) {
        best_k = kj;
        best_i = ij;
        best_j = j;
      }
    }
    uint sg_k = simd_max(best_k);
    uint sg_i = simd_min(best_k == sg_k ? best_i : 0xFFFFFFFFu);
    if (lane == 0u) {
      tg_keys[sg] = sg_k;
      tg_idxs[sg] = sg_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      uint k8 = lane < 8u ? tg_keys[lane] : 0u;
      uint i8 = lane < 8u ? tg_idxs[lane] : 0xFFFFFFFFu;
      uint wk = simd_max(k8);
      uint wi = simd_min(k8 == wk ? i8 : 0xFFFFFFFFu);
      if (lane == 0u) {
        tg_win_idx = wi;
        out_vals[out_base + (size_t)r] = x[row_base + (size_t)wi];
        out_idxs[out_base + (size_t)r] = (int64_t)wi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (best_i == tg_win_idx && best_k != 0u) {
      keys[best_j] = 0u;
      idxs[best_j] = 0xFFFFFFFFu;
    }
  }
"#;

struct CachedTopkKernel(mlx::mlx_fast_metal_kernel);
unsafe impl Send for CachedTopkKernel {}
unsafe impl Sync for CachedTopkKernel {}

struct TopkConfigGuard(mlx::mlx_fast_metal_kernel_config);

impl Drop for TopkConfigGuard {
    fn drop(&mut self) {
        if !self.0.ctx.is_null() {
            unsafe { mlx::mlx_fast_metal_kernel_config_free(self.0) };
        }
    }
}

fn fast_topk_enabled() -> bool {
    !std::env::var_os("ONNXRUNTIME_EP_MLX_NO_FAST_TOPK").is_some_and(|v| v != "0")
}

fn make_topk_kernel(
    name: &'static std::ffi::CStr,
    inputs: &[&str],
    outputs: &[&str],
    source: &'static str,
    header: &'static str,
) -> Result<mlx::mlx_fast_metal_kernel, MlxError> {
    let in_vs = crate::mlx::metal::VectorString::new(inputs)?;
    let out_vs = crate::mlx::metal::VectorString::new(outputs)?;
    let src_c = std::ffi::CString::new(source).expect("static shader has no NUL");
    let hdr_c = std::ffi::CString::new(header).expect("static header has no NUL");
    let raw = unsafe {
        mlx::mlx_fast_metal_kernel_new(
            name.as_ptr(),
            in_vs.as_raw(),
            out_vs.as_raw(),
            src_c.as_ptr(),
            hdr_c.as_ptr(),
            true,
            false,
        )
    };
    if raw.ctx.is_null() {
        return Err("TopK: mlx_fast_metal_kernel_new failed".into());
    }
    Ok(raw)
}

/// Minimum last-axis length for the two-stage Metal TopK kernel.
///
/// Stage 1 dispatches 64 threadgroups of 256 threads per row (16,384 lanes) and runs `K` serial
/// reductions per stage, so smaller axes leave lanes idle or spend more time in barrier/stage-2
/// overhead than MLX's native argsort (e.g., `[16, 4096], K=32` regresses on M5 Pro). Requiring
/// `dim >= 32_768` ensures full lane occupancy and at least a 16x reduction into stage 2 even at
/// `K = 32`.
const FAST_TOPK_MIN_DIM: i32 = 32_768;

fn get_or_init_topk_kernel(
    slot: &std::sync::Mutex<Option<CachedTopkKernel>>,
    name: &'static std::ffi::CStr,
    inputs: &[&str],
    outputs: &[&str],
    source: &'static str,
    header: &'static str,
) -> Option<mlx::mlx_fast_metal_kernel> {
    {
        let guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = guard.as_ref() {
            return Some(cached.0);
        }
    }
    let created = make_topk_kernel(name, inputs, outputs, source, header).ok()?;
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(cached) = guard.as_ref() {
        unsafe { mlx::mlx_fast_metal_kernel_free(created) };
        return Some(cached.0);
    }
    *guard = Some(CachedTopkKernel(created));
    Some(created)
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ForcedTopkFailure {
    Stage1,
    Stage2,
}

#[cfg(test)]
std::thread_local! {
    static FORCED_TOPK_FAILURE: std::cell::Cell<Option<ForcedTopkFailure>> =
        const { std::cell::Cell::new(None) };
    static FAST_TOPK_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn try_fast_metal_topk(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    shape: &[i32],
    axis: i32,
    k: i32,
    largest: bool,
) -> Result<Option<(mlx::mlx_array, mlx::mlx_array)>, MlxError> {
    if ctx.fast_topk_disabled()
        || ctx.shapeless_compile()
        || !fast_topk_enabled()
        || !largest
        || axis as usize + 1 != shape.len()
    {
        return Ok(None);
    }
    let dtype = ctx.dtype_of(x);
    if dtype != mlx::mlx_dtype__MLX_FLOAT16 && dtype != mlx::mlx_dtype__MLX_FLOAT32 {
        return Ok(None);
    }
    let dim = shape[axis as usize];
    if !(1..=32).contains(&k) || !(FAST_TOPK_MIN_DIM..=524_288).contains(&dim) {
        return Ok(None);
    }
    let rows64: i64 = shape[..shape.len() - 1].iter().map(|&d| d as i64).product();
    if rows64 <= 0 || rows64 > 65_535 {
        return Ok(None);
    }
    if !crate::mlx::metal::is_gpu(ctx)? {
        return Ok(None);
    }
    let rows = rows64 as i32;
    let num_parts = 64i32;
    let chunk = (dim + num_parts - 1) / num_parts;
    let pt1 = (chunk + 255) / 256;
    let pt2 = (num_parts * k + 255) / 256;
    if pt1 > 32 || pt2 > 16 {
        return Ok(None);
    }

    static K1: std::sync::Mutex<Option<CachedTopkKernel>> = std::sync::Mutex::new(None);
    static K2: std::sync::Mutex<Option<CachedTopkKernel>> = std::sync::Mutex::new(None);
    #[cfg(test)]
    let forced_failure = {
        FAST_TOPK_ATTEMPTS.with(|c| c.set(c.get() + 1));
        FORCED_TOPK_FAILURE.with(std::cell::Cell::get)
    };
    #[cfg(test)]
    let Some(k1) = (if forced_failure == Some(ForcedTopkFailure::Stage1) {
        static BROKEN_K1: std::sync::Mutex<Option<CachedTopkKernel>> = std::sync::Mutex::new(None);
        get_or_init_topk_kernel(
            &BROKEN_K1,
            c"ort_mlx_topk_s1_forced_fail_test",
            &["x"],
            &["part_keys", "part_idxs"],
            "broken_topk_stage1_metal_syntax;",
            "",
        )
    } else {
        get_or_init_topk_kernel(
            &K1,
            c"ort_mlx_topk_s1",
            &["x"],
            &["part_keys", "part_idxs"],
            TOPK_STAGE1_METAL,
            TOPK_METAL_HEADER,
        )
    }) else {
        return Ok(None);
    };
    #[cfg(not(test))]
    let Some(k1) = get_or_init_topk_kernel(
        &K1,
        c"ort_mlx_topk_s1",
        &["x"],
        &["part_keys", "part_idxs"],
        TOPK_STAGE1_METAL,
        TOPK_METAL_HEADER,
    ) else {
        return Ok(None);
    };
    #[cfg(test)]
    let Some(k2) = (if forced_failure == Some(ForcedTopkFailure::Stage2) {
        static BROKEN_K2: std::sync::Mutex<Option<CachedTopkKernel>> = std::sync::Mutex::new(None);
        get_or_init_topk_kernel(
            &BROKEN_K2,
            c"ort_mlx_topk_s2_forced_fail_test",
            &["x", "part_keys", "part_idxs"],
            &["out_vals", "out_idxs"],
            "broken_topk_stage2_metal_syntax;",
            "",
        )
    } else {
        get_or_init_topk_kernel(
            &K2,
            c"ort_mlx_topk_s2",
            &["x", "part_keys", "part_idxs"],
            &["out_vals", "out_idxs"],
            TOPK_STAGE2_METAL,
            "",
        )
    }) else {
        return Ok(None);
    };
    #[cfg(not(test))]
    let Some(k2) = get_or_init_topk_kernel(
        &K2,
        c"ort_mlx_topk_s2",
        &["x", "part_keys", "part_idxs"],
        &["out_vals", "out_idxs"],
        TOPK_STAGE2_METAL,
        "",
    ) else {
        return Ok(None);
    };

    // Materialize a row-major contiguous view once before reshaping so non-contiguous inputs are
    // not copied separately by both stages.
    let x_contig = ctx.contiguous(x)?;
    let x2d = ctx.reshape(x_contig, &[rows, dim])?;

    // Stage 1: [rows, dim] -> part_keys[rows, P, K], part_idxs[rows, P, K]
    let s1_cfg = TopkConfigGuard(unsafe { mlx::mlx_fast_metal_kernel_config_new() });
    if s1_cfg.0.ctx.is_null() {
        return Ok(None);
    }
    let s1_shape = [rows, num_parts, k];
    let mut rc = unsafe {
        mlx::mlx_fast_metal_kernel_config_add_template_arg_int(
            s1_cfg.0,
            c"NUM_PARTS".as_ptr(),
            num_parts,
        ) | mlx::mlx_fast_metal_kernel_config_add_template_arg_int(s1_cfg.0, c"K".as_ptr(), k)
            | mlx::mlx_fast_metal_kernel_config_add_template_arg_int(
                s1_cfg.0,
                c"PER_THREAD".as_ptr(),
                pt1,
            )
            | mlx::mlx_fast_metal_kernel_config_add_output_arg(
                s1_cfg.0,
                s1_shape.as_ptr(),
                s1_shape.len(),
                mlx::mlx_dtype__MLX_UINT32,
            )
            | mlx::mlx_fast_metal_kernel_config_add_output_arg(
                s1_cfg.0,
                s1_shape.as_ptr(),
                s1_shape.len(),
                mlx::mlx_dtype__MLX_UINT32,
            )
            | mlx::mlx_fast_metal_kernel_config_set_grid(s1_cfg.0, num_parts * 256, rows, 1)
            | mlx::mlx_fast_metal_kernel_config_set_thread_group(s1_cfg.0, 256, 1, 1)
    };
    let mut s1_in = crate::mlx::VectorArray::new();
    s1_in.append(x2d);
    let mut s1_out = crate::mlx::VectorArray::new();
    if rc == 0 {
        rc = unsafe {
            mlx::mlx_fast_metal_kernel_apply(
                s1_out.as_mut_ptr(),
                k1,
                s1_in.as_raw(),
                s1_cfg.0,
                ctx.stream(),
            )
        };
    }
    if rc != 0 || s1_out.size() != 2 {
        return Ok(None);
    }
    let part_keys = ctx.keep(s1_out.get(0));
    let part_idxs = ctx.keep(s1_out.get(1));

    // Stage 2: (x2d, part_keys, part_idxs) -> out_vals[rows, K], out_idxs[rows, K]
    let s2_cfg = TopkConfigGuard(unsafe { mlx::mlx_fast_metal_kernel_config_new() });
    if s2_cfg.0.ctx.is_null() {
        return Ok(None);
    }
    let s2_shape = [rows, k];
    let mut rc2 = unsafe {
        mlx::mlx_fast_metal_kernel_config_add_template_arg_int(
            s2_cfg.0,
            c"NUM_PARTS".as_ptr(),
            num_parts,
        ) | mlx::mlx_fast_metal_kernel_config_add_template_arg_int(s2_cfg.0, c"K".as_ptr(), k)
            | mlx::mlx_fast_metal_kernel_config_add_template_arg_int(
                s2_cfg.0,
                c"S2_PER_THREAD".as_ptr(),
                pt2,
            )
            | mlx::mlx_fast_metal_kernel_config_add_output_arg(
                s2_cfg.0,
                s2_shape.as_ptr(),
                s2_shape.len(),
                dtype,
            )
            | mlx::mlx_fast_metal_kernel_config_add_output_arg(
                s2_cfg.0,
                s2_shape.as_ptr(),
                s2_shape.len(),
                mlx::mlx_dtype__MLX_INT64,
            )
            | mlx::mlx_fast_metal_kernel_config_set_grid(s2_cfg.0, 256, rows, 1)
            | mlx::mlx_fast_metal_kernel_config_set_thread_group(s2_cfg.0, 256, 1, 1)
    };
    let mut s2_in = crate::mlx::VectorArray::new();
    s2_in.append(x2d);
    s2_in.append(part_keys);
    s2_in.append(part_idxs);
    let mut s2_out = crate::mlx::VectorArray::new();
    if rc2 == 0 {
        rc2 = unsafe {
            mlx::mlx_fast_metal_kernel_apply(
                s2_out.as_mut_ptr(),
                k2,
                s2_in.as_raw(),
                s2_cfg.0,
                ctx.stream(),
            )
        };
    }
    if rc2 != 0 || s2_out.size() != 2 {
        return Ok(None);
    }
    let mut vals = ctx.keep(s2_out.get(0));
    let mut idxs = ctx.keep(s2_out.get(1));
    if shape.len() != 2 {
        let mut out_shape = shape.to_vec();
        out_shape[axis as usize] = k;
        vals = ctx.reshape(vals, &out_shape)?;
        idxs = ctx.reshape(idxs, &out_shape)?;
    }
    ctx.mark_used_fast_topk();
    Ok(Some((vals, idxs)))
}

fn topk_argsort(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    axis: i32,
    k: i32,
    largest: bool,
) -> Result<(mlx::mlx_array, mlx::mlx_array), MlxError> {
    let sort_input = if largest && is_mlx_integer_dtype(ctx.dtype_of(x)) {
        // Integer negation makes MIN sort as the largest value. Bitwise inversion
        // reverses the total signed and unsigned integer order without overflow.
        ctx.unary(mlx::mlx_bitwise_invert, x)?
    } else if largest {
        ctx.emit(|res, s| unsafe { mlx::mlx_negative(res, x, s) })?
    } else {
        x
    };
    let sorted_indices =
        ctx.emit(|res, s| unsafe { mlx::mlx_argsort_axis(res, sort_input, axis, s) })?;
    let selector = ctx.emit(|res, s| unsafe {
        mlx::mlx_arange(res, 0.0, k as f64, 1.0, mlx::mlx_dtype__MLX_INT32, s)
    })?;
    let top_indices =
        ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, sorted_indices, selector, axis, s) })?;
    let values =
        ctx.emit(|res, s| unsafe { mlx::mlx_take_along_axis(res, x, top_indices, axis, s) })?;
    let cvalues = ctx.contiguous(values)?;
    let cindices = ctx.contiguous(top_indices)?;
    let idx64 = ctx.astype(cindices, mlx::mlx_dtype__MLX_INT64)?;
    Ok((cvalues, idx64))
}

fn topk_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let shape = ctx.shape_of(x);
    let mut axis = n.ints.get("axis").copied().unwrap_or(-1);
    if axis < 0 {
        axis += shape.len() as i64;
    }
    if axis < 0 || axis as usize >= shape.len() {
        return Err("MLX TopK axis is out of range".to_string());
    }
    let axis = axis as i32;
    let k64 = if n.since_version < 10 {
        n.ints
            .get("k")
            .copied()
            .ok_or("TopK: missing k attribute")?
    } else {
        let values = ctx.read_ints_eval(&n.inputs[1])?;
        if values.len() != 1 {
            return Err("TopK: K must contain exactly one value".to_string());
        }
        values[0]
    };
    if k64 <= 0 || k64 > shape[axis as usize] as i64 {
        return Err("MLX TopK K is out of range".to_string());
    }
    let k = k64 as i32;
    let largest = n.ints.get("largest").copied().unwrap_or(1) != 0;
    if ctx.size_of(x) == 0 {
        let mut output_shape = shape;
        output_shape[axis as usize] = k;
        let values = ctx.zeros(&output_shape, ctx.dtype_of(x))?;
        let indices = ctx.zeros(&output_shape, mlx::mlx_dtype__MLX_INT64)?;
        ctx.bind(&n.outputs[0], values);
        ctx.bind(&n.outputs[1], indices);
        return Ok(());
    }

    if let Some((vals, idxs)) = try_fast_metal_topk(ctx, x, &shape, axis, k, largest)? {
        ctx.mark_fast("ort_mlx_topk_2stage");
        ctx.bind(&n.outputs[0], vals);
        ctx.bind(&n.outputs[1], idxs);
        return Ok(());
    }

    let (cvalues, idx64) = topk_argsort(ctx, x, axis, k, largest)?;
    ctx.bind(&n.outputs[0], cvalues);
    ctx.bind(&n.outputs[1], idx64);
    Ok(())
}

// ---- claim predicates --------------------------------------------------------------------------

fn axes_are_valid(axes: &[i64], rank: i64) -> bool {
    let mut seen: Vec<i64> = Vec::new();
    for &a in axes {
        let axis = if a < 0 { a + rank } else { a };
        if axis < 0 || axis >= rank || seen.contains(&axis) {
            return false;
        }
        seen.push(axis);
    }
    true
}

fn reduction_claim(node: &NodeView, float_only: bool) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (1..=2).contains(&nin) && node.num_outputs() == 1,
        "expects 1-2 inputs and 1 output, got {}in/{}out",
        nin,
        node.num_outputs()
    );
    let (x, out) = match (node.input_info(0), node.output_info(0)) {
        (Some(x), Some(o)) => (x, o),
        _ => deny!("missing tensor type/shape info on input or output"),
    };
    let bool_extrema = matches!(node.op_type().as_str(), "ReduceMax" | "ReduceMin")
        && node.since_version() >= 20
        && x.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    require!(
        x.dtype == out.dtype,
        "input/output dtypes must match, got {} -> {}",
        crate::registry::ort_dtype_name(x.dtype),
        crate::registry::ort_dtype_name(out.dtype)
    );
    // Most reductions carry float64 exactly on MLX's CPU stream. LogSumExp is built on exp and is
    // only float32-accurate there, so claiming it would silently put seven-digit results in an
    // fp64 tensor.
    let lossy_float64 = node.op_type() == "ReduceLogSumExp" && crate::registry::is_float64(x.dtype);
    require!(
        !lossy_float64,
        "ReduceLogSumExp is only float32-accurate on MLX for float64 input"
    );
    if float_only {
        require!(
            is_mlx_cpu_float(x.dtype),
            "dtype must be float32, float16, bfloat16, or float64, got {}",
            crate::registry::ort_dtype_name(x.dtype)
        );
    } else {
        require!(
            is_mlx_numeric(x.dtype) || is_float64(x.dtype) || bool_extrema,
            "dtype must be an MLX-supported numeric type (or bool for ReduceMax/ReduceMin opset >= 20), got {}",
            crate::registry::ort_dtype_name(x.dtype)
        );
    }
    if nin == 2 && node.input_present(1) {
        let axes = match node.input_info(1) {
            Some(axes) => axes,
            None => deny!("missing tensor type/shape info on axes input"),
        };
        require!(
            axes.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
            "axes input must be int64, got {}",
            crate::registry::ort_dtype_name(axes.dtype)
        );
        require!(
            axes.shape.len() <= 1,
            "axes input must be a scalar or 1-D tensor, got rank {}",
            axes.shape.len()
        );
    }
    let (present, axes) = node.ints_attr("axes");
    require!(
        !present || axes_are_valid(&axes, x.shape.len() as i64),
        "axes attribute {:?} contains an out-of-range or duplicate axis for rank {}",
        axes,
        x.shape.len()
    );
    let keepdims = node.int_attr("keepdims", 1);
    let noop = node.int_attr("noop_with_empty_axes", 0);
    require!(
        keepdims == 0 || keepdims == 1,
        "keepdims must be 0 or 1 (got {keepdims})"
    );
    require!(
        noop == 0 || noop == 1,
        "noop_with_empty_axes must be 0 or 1 (got {noop})"
    );
    Ok(())
}

fn reduce_numeric_claim(node: &NodeView) -> ClaimResult {
    reduction_claim(node, false)
}

fn reduce_float_claim(node: &NodeView) -> ClaimResult {
    reduction_claim(node, true)
}

fn reduction_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    if node.input_present(1) && !node.is_constant_initializer(1) {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: "runtime reduction axes require shape/value guards, not shapeless replay",
        }
    } else {
        CompileShapeSafety::Shapeless
    }
}

fn argminmax_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "expects 1 input and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (i, o) = match (node.input_info(0), node.output_info(0)) {
        (Some(i), Some(o)) => (i, o),
        _ => deny!("missing tensor type/shape info on input or output"),
    };
    require!(
        !i.shape.is_empty(),
        "input must have rank >= 1 (got a scalar)"
    );
    require!(
        is_mlx_numeric(i.dtype)
            && i.dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64,
        "input dtype {} is unsupported (must be MLX numeric, excluding uint64)",
        crate::registry::ort_dtype_name(i.dtype)
    );
    require!(
        o.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        "output dtype must be int64, got {}",
        crate::registry::ort_dtype_name(o.dtype)
    );
    let mut axis = node.int_attr("axis", 0);
    let raw_axis = axis;
    if axis < 0 {
        axis += i.shape.len() as i64;
    }
    let keepdims = node.int_attr("keepdims", 1);
    let select_last = node.int_attr("select_last_index", 0);
    require!(
        axis >= 0 && axis < i.shape.len() as i64,
        "axis {raw_axis} is out of range for rank {}",
        i.shape.len()
    );
    require!(
        keepdims == 0 || keepdims == 1,
        "keepdims must be 0 or 1 (got {keepdims})"
    );
    require!(
        select_last == 0 || select_last == 1,
        "select_last_index must be 0 or 1 (got {select_last})"
    );
    Ok(())
}

fn cumsum_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 2 && node.num_outputs() == 1,
        "expects 2 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (x, axis, out) = match (node.input_info(0), node.input_info(1), node.output_info(0)) {
        (Some(x), Some(a), Some(o)) => (x, a, o),
        _ => deny!("missing tensor type/shape info on input, axis, or output"),
    };
    require!(
        !x.shape.is_empty(),
        "input must have rank >= 1 (got a scalar)"
    );
    require!(
        x.dtype == out.dtype && is_mlx_numeric(x.dtype),
        "input/output must share an MLX numeric dtype, got {} -> {}",
        crate::registry::ort_dtype_name(x.dtype),
        crate::registry::ort_dtype_name(out.dtype)
    );
    let expected_shape = infer_cumulative_output_shape(&x.shape);
    require!(
        shape_metadata_compatible(&expected_shape, &out.shape),
        "output shape must equal the data input shape, got {:?} -> {:?}",
        x.shape,
        out.shape
    );
    require!(
        axis.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
            || axis.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        "axis input must be int32 or int64, got {}",
        crate::registry::ort_dtype_name(axis.dtype)
    );
    // ONNX specifies a scalar. ORT also accepts a one-element vector, so retain that compatibility
    // form while keeping it distinct in the regression suite.
    require!(
        axis.shape.is_empty() || (axis.shape.len() == 1 && axis.shape[0] == 1),
        "axis input must be scalar or shape [1], got {:?}",
        axis.shape
    );
    require!(
        node.input_is_host_readable(1),
        "axis must be a graph input or constant initializer readable at execution time"
    );
    if let Some(axis_values) = node.read_const_ints_any(1) {
        require!(
            axis_values.len() == 1,
            "axis initializer must contain exactly one value"
        );
        let raw_axis = axis_values[0];
        let normalized = if raw_axis < 0 {
            raw_axis + x.shape.len() as i64
        } else {
            raw_axis
        };
        require!(
            (0..x.shape.len() as i64).contains(&normalized),
            "axis initializer {raw_axis} is out of range for rank {}",
            x.shape.len()
        );
    }
    let exclusive = node.int_attr("exclusive", 0);
    let reverse = node.int_attr("reverse", 0);
    require!(
        exclusive == 0 || exclusive == 1,
        "exclusive must be 0 or 1 (got {exclusive})"
    );
    require!(
        reverse == 0 || reverse == 1,
        "reverse must be 0 or 1 (got {reverse})"
    );
    Ok(())
}

fn cumprod_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 2 && node.num_outputs() == 1,
        "expects 2 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (x, axis, out) = match (node.input_info(0), node.input_info(1), node.output_info(0)) {
        (Some(x), Some(a), Some(o)) => (x, a, o),
        _ => deny!("missing tensor type/shape info on input, axis, or output"),
    };
    require!(
        !x.shape.is_empty(),
        "input must have rank >= 1 (got a scalar)"
    );
    let dtype_supported = is_mlx_cpu_float(x.dtype)
        || x.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
        || x.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
        || x.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32
        || x.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64;
    require!(
        x.dtype == out.dtype && dtype_supported,
        "input/output must share a CumProd dtype supported by MLX, got {} -> {}",
        crate::registry::ort_dtype_name(x.dtype),
        crate::registry::ort_dtype_name(out.dtype)
    );
    let expected_shape = infer_cumulative_output_shape(&x.shape);
    require!(
        shape_metadata_compatible(&expected_shape, &out.shape),
        "output shape must equal the data input shape, got {:?} -> {:?}",
        x.shape,
        out.shape
    );
    require!(
        axis.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
            || axis.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        "axis input must be int32 or int64, got {}",
        crate::registry::ort_dtype_name(axis.dtype)
    );
    require!(
        axis.shape.is_empty(),
        "axis input must be a scalar, got shape {:?}",
        axis.shape
    );
    require!(
        node.input_is_host_readable(1),
        "axis must be a graph input or constant initializer readable at execution time"
    );
    if let Some(axis_values) = node.read_const_ints_any(1) {
        require!(
            axis_values.len() == 1,
            "axis initializer must contain exactly one value"
        );
        let raw_axis = axis_values[0];
        let normalized = if raw_axis < 0 {
            raw_axis + x.shape.len() as i64
        } else {
            raw_axis
        };
        require!(
            normalized >= 0 && normalized < x.shape.len() as i64,
            "axis {raw_axis} is out of range for rank {}",
            x.shape.len()
        );
        require!(
            x.shape[normalized as usize] > 0,
            "selected axis must have a known positive dimension, got {}",
            x.shape[normalized as usize]
        );
    } else {
        require!(
            x.shape.iter().all(|&dim| dim > 0),
            "runtime axis requires every possible selected dimension to be known and positive, got {:?}",
            x.shape
        );
    }
    let exclusive = node.int_attr("exclusive", 0);
    let reverse = node.int_attr("reverse", 0);
    require!(
        exclusive == 0 || exclusive == 1,
        "exclusive must be 0 or 1 (got {exclusive})"
    );
    require!(
        reverse == 0 || reverse == 1,
        "reverse must be 0 or 1 (got {reverse})"
    );
    Ok(())
}

fn hardmax_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "expects 1 input and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (input, output) = match (node.input_info(0), node.output_info(0)) {
        (Some(input), Some(output)) => (input, output),
        _ => deny!("missing tensor type/shape info on input or output"),
    };
    require!(
        !input.shape.is_empty(),
        "input must have rank >= 1 (got a scalar)"
    );
    require!(
        input.dtype == output.dtype && is_mlx_float(input.dtype),
        "input/output must share an MLX float dtype, got {} -> {}",
        crate::registry::ort_dtype_name(input.dtype),
        crate::registry::ort_dtype_name(output.dtype)
    );
    let legacy = node.since_version() < 13;
    let mut axis = node.int_attr("axis", if legacy { 1 } else { -1 });
    let raw_axis = axis;
    if axis < 0 {
        axis += input.shape.len() as i64;
    }
    require!(
        axis >= 0 && axis < input.shape.len() as i64,
        "axis {raw_axis} is out of range for rank {}",
        input.shape.len()
    );
    if legacy {
        require!(
            input.shape.iter().all(|&dim| dim > 0),
            "legacy Hardmax flattening requires all dimensions to be known and positive, got {:?}",
            input.shape
        );
    } else {
        require!(
            input.shape[axis as usize] > 0,
            "selected axis must have a known positive dimension, got {}",
            input.shape[axis as usize]
        );
    }
    Ok(())
}

fn topk_claim(node: &NodeView) -> ClaimResult {
    let legacy = node.since_version() < 10;
    require!(
        node.num_inputs() == if legacy { 1 } else { 2 } && node.num_outputs() == 2,
        "invalid TopK input/output count: {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (x, values, indices) = match (node.input_info(0), node.output_info(0), node.output_info(1))
    {
        (Some(x), Some(v), Some(i)) => (x, v, i),
        _ => deny!("missing tensor type/shape info on X, K, values, or indices"),
    };
    require!(
        !x.shape.is_empty(),
        "input must have rank >= 1 (got a scalar)"
    );
    require!(
        (is_mlx_numeric(x.dtype) || is_float64(x.dtype)) && values.dtype == x.dtype,
        "X/values must share a supported floating or integer dtype, got {} -> {}",
        crate::registry::ort_dtype_name(x.dtype),
        crate::registry::ort_dtype_name(values.dtype)
    );
    require!(
        indices.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        "indices output must be int64, got {}",
        crate::registry::ort_dtype_name(indices.dtype)
    );
    if !legacy {
        let k = match node.input_info(1) {
            Some(k) => k,
            None => deny!("missing K tensor"),
        };
        require!(
            k.dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                && k.shape.len() == 1
                && (k.shape[0] == 1 || k.shape[0] < 0),
            "K must be an int64 tensor of shape [1]"
        );
    }
    let mut axis = node.int_attr("axis", -1);
    let raw_axis = axis;
    if axis < 0 {
        axis += x.shape.len() as i64;
    }
    require!(
        axis >= 0 && axis < x.shape.len() as i64,
        "axis {raw_axis} is out of range for rank {}; K is limited to 1..=that axis dimension",
        x.shape.len()
    );
    let largest = node.int_attr("largest", 1);
    let sorted = node.int_attr("sorted", 1);
    require!(
        largest == 0 || largest == 1,
        "largest must be 0 or 1 (got {largest})"
    );
    require!(
        sorted == 0 || sorted == 1,
        "sorted must be 0 or 1 (got {sorted})"
    );
    let known_k = if legacy {
        Some(vec![node.int_attr("k", 0)])
    } else {
        node.read_const_int64(1)
    };
    if let Some(k) = known_k {
        let extent = x.shape[axis as usize];
        require!(
            k.len() == 1 && k[0] > 0 && (extent < 0 || k[0] <= extent),
            "K must be positive and not exceed axis extent {extent}, got {k:?}"
        );
    }
    Ok(())
}

fn topk_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    if (node.since_version() < 10 || node.is_const_int64(1))
        && node
            .input_info(0)
            .is_some_and(|x| x.shape.iter().all(|&d| d > 0))
    {
        CompileShapeSafety::Shapeless
    } else {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: "conservatively shape-keyed: live K and empty/dynamic extents affect TopK output shapes",
        }
    }
}

fn shapeless(
    registry: &mut OpRegistry,
    op_type: &'static str,
    min_opset: i32,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
) {
    registry.register_shapeless(OpRegistration {
        semantic_state: crate::registry::SemanticState::Stateless,
        domain: "",
        op_type,
        min_opset,
        max_opset: K_ANY_OPSET,
        handler,
        claim,
    });
}

fn shape_keyed(
    registry: &mut OpRegistry,
    op_type: &'static str,
    min_opset: i32,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
    reason: &'static str,
) {
    registry.register_shape_keyed(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: "",
            op_type,
            min_opset,
            max_opset: K_ANY_OPSET,
            handler,
            claim,
        },
        reason,
    );
}

fn register_reduction(
    registry: &mut OpRegistry,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
) {
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: "",
            op_type,
            min_opset: K_ANY_OPSET,
            max_opset: K_ANY_OPSET,
            handler,
            claim,
        },
        reduction_compile_shape_safety,
    );
}

pub fn register(registry: &mut OpRegistry) {
    register_reduction(registry, "ReduceSum", reduce_sum_op, reduce_numeric_claim);
    register_reduction(registry, "ReduceMax", reduce_max_op, reduce_numeric_claim);
    register_reduction(registry, "ReduceMean", reduce_mean_op, reduce_float_claim);
    register_reduction(registry, "ReduceMin", reduce_min_op, reduce_numeric_claim);
    register_reduction(registry, "ReduceProd", reduce_prod_op, reduce_numeric_claim);
    register_reduction(
        registry,
        "ReduceSumSquare",
        reduce_sumsquare_op,
        reduce_numeric_claim,
    );
    register_reduction(registry, "ReduceL1", reduce_l1_op, reduce_numeric_claim);
    register_reduction(registry, "ReduceL2", reduce_l2_op, reduce_float_claim);
    register_reduction(
        registry,
        "ReduceLogSum",
        reduce_logsum_op,
        reduce_float_claim,
    );
    register_reduction(
        registry,
        "ReduceLogSumExp",
        reduce_logsumexp_op,
        reduce_float_claim,
    );
    shapeless(registry, "ArgMax", K_ANY_OPSET, argmax_op, argminmax_claim);
    shapeless(registry, "ArgMin", K_ANY_OPSET, argmin_op, argminmax_claim);
    shape_keyed(
        registry,
        "CumSum",
        11,
        cumsum_op,
        cumsum_claim,
        crate::registry::MLX_SCAN_SHAPE_REASON,
    );
    shape_keyed(
        registry,
        "LogCumSumExp",
        29,
        logcumsumexp_op,
        logcumsumexp_claim,
        crate::registry::MLX_SCAN_SHAPE_REASON,
    );
    shape_keyed(
        registry,
        "CumProd",
        26,
        cumprod_op,
        cumprod_claim,
        crate::registry::MLX_SCAN_SHAPE_REASON,
    );
    shapeless(registry, "Hardmax", K_ANY_OPSET, hardmax_op, hardmax_claim);
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: "",
            op_type: "TopK",
            min_opset: 1,
            max_opset: K_ANY_OPSET,
            handler: topk_op,
            claim: topk_claim,
        },
        topk_compile_shape_safety,
    );
}

#[cfg(test)]
mod cumulative_shape_tests {
    use super::{infer_cumulative_output_shape, shape_metadata_compatible};

    #[test]
    fn output_shape_is_the_data_shape_for_static_and_dynamic_dims() {
        assert_eq!(infer_cumulative_output_shape(&[2, 3, 4]), vec![2, 3, 4]);
        assert_eq!(
            infer_cumulative_output_shape(&[-1, 1, -1]),
            vec![-1, 1, -1],
            "symbolic extents must be preserved without reading axis data"
        );
    }

    #[test]
    fn output_metadata_accepts_unknown_extents_but_not_rank_or_known_dim_changes() {
        assert!(shape_metadata_compatible(&[-1, 3], &[2, 3]));
        assert!(shape_metadata_compatible(&[2, 3], &[-1, 3]));
        assert!(!shape_metadata_compatible(&[2, 3], &[2, 4]));
        assert!(!shape_metadata_compatible(&[2, 3], &[6]));
    }
}

#[cfg(test)]
mod schema_contract_tests {
    use super::*;
    use crate::ops::test_helpers::*;

    #[test]
    fn logcumsumexp_stable_prefixes_and_nonfinite_order() {
        for cpu in [false, true] {
            let stream = if cpu {
                Stream::new_default_cpu()
            } else {
                Stream::new_default_gpu()
            };
            let mut plan = Plan::new(vec![]);
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let mut n = NodeDesc::new(
                "LogCumSumExp".into(),
                "".into(),
                29,
                CompileShapeSafety::ShapeKeyedOnly {
                    reason: MLX_SCAN_SHAPE_REASON,
                },
            );
            n.ints.insert("axis".into(), -1);
            n.inputs = vec![reference("x")];
            n.outputs = vec![output("y")];
            for values in [
                vec![-1000.0f32, -1001.0, 1000.0, 1001.0],
                vec![
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    2.0,
                    f32::INFINITY,
                    3.0,
                    f32::NAN,
                ],
                vec![f32::NAN, f32::INFINITY, 0.0],
            ] {
                let x = ctx.keep(Array::from_data(
                    values.as_ptr().cast(),
                    &[1, values.len() as i32],
                    mlx::mlx_dtype__MLX_FLOAT32,
                ));
                ctx.bind(&output("x"), x);
                logcumsumexp_op(&mut ctx, &n).unwrap();
                let y = ctx.resolve(&reference("y")).unwrap();
                let y = ctx.contiguous_eval(y).unwrap();
                let actual = unsafe {
                    std::slice::from_raw_parts(mlx::mlx_array_data_float32(y), values.len())
                };
                let mut sum = f64::NEG_INFINITY;
                for (&value, &a) in values.iter().zip(actual) {
                    let value = f64::from(value);
                    sum = if sum.is_nan() || value.is_nan() {
                        f64::NAN
                    } else if sum == f64::NEG_INFINITY {
                        value
                    } else if value == f64::NEG_INFINITY {
                        sum
                    } else if sum == f64::INFINITY || value == f64::INFINITY {
                        f64::INFINITY
                    } else {
                        sum.max(value) + (-(sum - value).abs()).exp().ln_1p()
                    };
                    if sum.is_nan() {
                        assert!(a.is_nan());
                    } else if sum.is_infinite() {
                        assert_eq!(f64::from(a), sum);
                    } else {
                        assert!((f64::from(a) - sum).abs() < 2e-4, "{a} != {sum}");
                    }
                }
            }
            for shape in [vec![0, 2], vec![2, 0]] {
                let x = ctx.zeros(&shape, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                ctx.bind(&output("x"), x);
                logcumsumexp_op(&mut ctx, &n).unwrap();
                let y = ctx.resolve(&reference("y")).unwrap();
                assert_eq!(ctx.shape_of(y), shape);
            }
        }
        assert!(scan_axis(0, 0, "LogCumSumExp").is_err());
        assert!(scan_axis(i64::MIN, 2, "LogCumSumExp").is_err());
        assert!(scan_axis(2, 2, "LogCumSumExp").is_err());
    }

    #[test]
    fn logcumsumexp_low_precision_accumulates_wide_and_double_keeps_low_bits() {
        for (cpu, dtype) in [
            (false, mlx::mlx_dtype__MLX_FLOAT16),
            (false, mlx::mlx_dtype__MLX_BFLOAT16),
            (true, mlx::mlx_dtype__MLX_FLOAT64),
        ] {
            let stream = if cpu {
                Stream::new_default_cpu()
            } else {
                Stream::new_default_gpu()
            };
            let mut plan = Plan::new(vec![]);
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let mut scan = node("LogCumSumExp", &["x"], 29);
            scan.ints.insert("axis".into(), 0);
            if dtype == mlx::mlx_dtype__MLX_FLOAT64 {
                let values = [2f64.powi(40), 2f64.powi(40)];
                let x = ctx.keep(Array::from_data(values.as_ptr().cast(), &[2], dtype));
                ctx.bind(&output("x"), x);
                logcumsumexp_op(&mut ctx, &scan).unwrap();
                let y = ctx.resolve(&reference("y")).unwrap();
                let y = ctx.contiguous_eval(y).unwrap();
                let actual =
                    unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float64(y), 2) };
                assert_eq!(actual, [values[0], values[0] + std::f64::consts::LN_2]);
            } else {
                let x = ctx.zeros(&[2048], dtype).unwrap();
                ctx.bind(&output("x"), x);
                logcumsumexp_op(&mut ctx, &scan).unwrap();
                let y = ctx.resolve(&reference("y")).unwrap();
                assert_eq!(ctx.dtype_of(y), dtype);
                let y = ctx.astype(y, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
                let y = ctx.contiguous_eval(y).unwrap();
                let actual =
                    unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(y), 2048) };
                let expected = 2048f32.ln();
                assert!((actual[2047] - expected).abs() < 0.02);
            }
        }
    }
}

#[cfg(test)]
mod fast_topk_tests {
    use super::*;
    use crate::ops::test_helpers::*;

    fn eval_f32(ctx: &mut TranslationContext, a: mlx::mlx_array) -> Vec<f32> {
        let f = if ctx.dtype_of(a) == mlx::mlx_dtype__MLX_FLOAT32 {
            a
        } else {
            ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT32).unwrap()
        };
        let c = ctx.contiguous_eval(f).unwrap();
        let n = ctx.size_of(c);
        unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(c), n).to_vec() }
    }

    fn eval_i64(ctx: &mut TranslationContext, a: mlx::mlx_array) -> Vec<i64> {
        let c = ctx.contiguous_eval(a).unwrap();
        let n = ctx.size_of(c);
        unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_int64(c), n).to_vec() }
    }

    fn assert_values_match(fast: &[f32], ref_vals: &[f32], label: &str) {
        assert_eq!(fast.len(), ref_vals.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in fast.iter().zip(ref_vals).enumerate() {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}[{i}]: fast={a} ({:#010x}) != ref={b} ({:#010x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    fn assert_fast_matches_argsort(
        data: &[f32],
        shape: &[i32],
        k: i32,
        dtype: mlx::mlx_dtype,
        transpose: Option<&[i32]>,
        label: &str,
    ) {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(vec![]);
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        let base = ctx.keep(Array::from_data(
            data.as_ptr().cast(),
            shape,
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let typed = if dtype == mlx::mlx_dtype__MLX_FLOAT32 {
            base
        } else {
            ctx.astype(base, dtype).unwrap()
        };
        let x = if let Some(axes) = transpose {
            ctx.transpose(typed, axes).unwrap()
        } else {
            typed
        };
        let x_shape = ctx.shape_of(x);
        let axis = (x_shape.len() - 1) as i32;

        let (fast_v, fast_i) = try_fast_metal_topk(&mut ctx, x, &x_shape, axis, k, true)
            .unwrap()
            .unwrap_or_else(|| panic!("{label}: expected fast Metal TopK to trigger"));
        let (ref_v, ref_i) = topk_argsort(&mut ctx, x, axis, k, true).unwrap();

        let expected_shape = {
            let mut s = x_shape.clone();
            s[axis as usize] = k;
            s
        };
        assert_eq!(ctx.shape_of(fast_v), expected_shape, "{label}: vals shape");
        assert_eq!(ctx.shape_of(fast_i), expected_shape, "{label}: idxs shape");
        assert_eq!(ctx.dtype_of(fast_v), dtype, "{label}: vals dtype");
        assert_eq!(
            ctx.dtype_of(fast_i),
            mlx::mlx_dtype__MLX_INT64,
            "{label}: idxs dtype"
        );

        let fv = eval_f32(&mut ctx, fast_v);
        let rv = eval_f32(&mut ctx, ref_v);
        let fi = eval_i64(&mut ctx, fast_i);
        let ri = eval_i64(&mut ctx, ref_i);
        assert_eq!(fi, ri, "{label}: indices mismatch");
        assert_values_match(&fv, &rv, label);
    }

    fn pseudo_data(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|i| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bucket = ((s >> 33) as i32) % 4096 - 2048;
                // Introduce controlled ties across partitions as well as distinct values.
                if i % 97 == 0 {
                    12.5
                } else {
                    bucket as f32 * 0.0625
                }
            })
            .collect()
    }

    /// Independent CPU reference for largest-K along the last axis of a `[rows, dim]` matrix,
    /// using standard IEEE-754 float comparison (`+inf > +normal > +subnormal > +0.0 == -0.0 >
    /// -subnormal > -normal > -inf > NaN`), breaking ties by smaller index and preserving exact
    /// value bits.
    fn cpu_topk_largest_f32(
        data: &[f32],
        rows: usize,
        dim: usize,
        k: usize,
    ) -> (Vec<f32>, Vec<i64>) {
        let mut out_v = Vec::with_capacity(rows * k);
        let mut out_i = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let row = &data[r * dim..(r + 1) * dim];
            let mut pairs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            pairs.sort_by(|&(ia, a), &(ib, b)| {
                let ord = match (a.is_nan(), b.is_nan()) {
                    (true, true) => std::cmp::Ordering::Equal,
                    (true, false) => std::cmp::Ordering::Greater,
                    (false, true) => std::cmp::Ordering::Less,
                    (false, false) => b.partial_cmp(&a).unwrap(),
                };
                ord.then_with(|| ia.cmp(&ib))
            });
            for &(idx, val) in pairs.iter().take(k) {
                out_v.push(val);
                out_i.push(idx as i64);
            }
        }
        (out_v, out_i)
    }

    #[test]
    fn fast_topk_matches_argsort_shapes_dtypes_and_transposed() {
        for dtype in [mlx::mlx_dtype__MLX_FLOAT32, mlx::mlx_dtype__MLX_FLOAT16] {
            // Non-power-of-two dim where the final partition has fewer than K elements.
            let data_32769 = pseudo_data(32_769, 1);
            assert_fast_matches_argsort(&data_32769, &[32_769], 16, dtype, None, "rank1_32769");

            let data_multi = pseudo_data(4 * 32_801, 2);
            assert_fast_matches_argsort(
                &data_multi,
                &[4, 32_801],
                32,
                dtype,
                None,
                "multi_4x32801",
            );

            let data_rank3 = pseudo_data(2 * 3 * 32_769, 3);
            assert_fast_matches_argsort(
                &data_rank3,
                &[2, 3, 32_769],
                8,
                dtype,
                None,
                "rank3_2x3x32769",
            );

            // Non-contiguous transposed [32769, 3]^T -> [3, 32769].
            let data_t = pseudo_data(32_769 * 3, 4);
            assert_fast_matches_argsort(
                &data_t,
                &[32_769, 3],
                16,
                dtype,
                Some(&[1, 0]),
                "transposed_3x32769",
            );
        }

        // Exact threshold dim = FAST_TOPK_MIN_DIM with k = 1 (single-winner path).
        let data_min = pseudo_data(FAST_TOPK_MIN_DIM as usize, 6);
        assert_fast_matches_argsort(
            &data_min,
            &[FAST_TOPK_MIN_DIM],
            1,
            mlx::mlx_dtype__MLX_FLOAT32,
            None,
            "threshold_min_k1",
        );

        // Vocab-scale FP16 case (Qwen3.8 vocab size).
        let vocab_data = pseudo_data(2 * 248_320, 5);
        assert_fast_matches_argsort(
            &vocab_data,
            &[2, 248_320],
            16,
            mlx::mlx_dtype__MLX_FLOAT16,
            None,
            "vocab_2x248320_fp16",
        );
    }

    #[test]
    fn fast_topk_matches_cpu_reference_on_subnormals_special_floats_and_ties() {
        let dim = 32_769usize;
        // Row 0: FP32 subnormals mixed with +/-0.0 and +/-MIN_POSITIVE across partitions.
        let mut row0 = vec![-1.0f32; dim];
        row0[10] = -0.0;
        row0[500] = 0.0;
        row0[1025] = -1e-40;
        row0[2048] = 1e-40;
        row0[4099] = f32::from_bits(1); // smallest +subnormal
        row0[8193] = f32::from_bits(0x8000_0001); // smallest-magnitude -subnormal
        row0[16_384] = f32::MIN_POSITIVE;
        row0[24_577] = -f32::MIN_POSITIVE;
        row0[30_000] = -0.0;
        row0[32_768] = 0.0;

        // Row 1: +inf, -inf, finite, and NaN mixed across partitions.
        let mut row1 = vec![f32::NEG_INFINITY; dim];
        row1[0] = f32::NAN;
        row1[7] = f32::NEG_INFINITY;
        row1[123] = -1.0;
        row1[1024] = f32::INFINITY;
        row1[20_490] = f32::INFINITY;
        row1[30_000] = f32::NAN;
        row1[32_767] = 42.0;

        // Row 2: mostly NaNs with a few -inf values (verifies -inf > NaN and all-NaN tail).
        let mut row2 = vec![f32::NAN; dim];
        row2[100] = f32::NEG_INFINITY;
        row2[32_768] = f32::NEG_INFINITY;

        let mut combined = Vec::with_capacity(3 * dim);
        combined.extend_from_slice(&row0);
        combined.extend_from_slice(&row1);
        combined.extend_from_slice(&row2);

        // Verify FP32 directly against independent CPU reference (preserves exact subnormal order
        // and signed-zero bit patterns).
        let (cpu_v, cpu_i) = cpu_topk_largest_f32(&combined, 3, dim, 12);
        {
            let stream = Stream::new_default_gpu();
            let mut plan = Plan::new(vec![]);
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let x = ctx.keep(Array::from_data(
                combined.as_ptr().cast(),
                &[3, dim as i32],
                mlx::mlx_dtype__MLX_FLOAT32,
            ));
            let (fast_v, fast_i) = try_fast_metal_topk(&mut ctx, x, &[3, dim as i32], 1, 12, true)
                .unwrap()
                .expect("FP32 subnormal case should trigger fast Metal TopK");
            let fv = eval_f32(&mut ctx, fast_v);
            let fi = eval_i64(&mut ctx, fast_i);
            assert_eq!(fi, cpu_i, "FP32 subnormal/special indices vs CPU reference");
            assert_values_match(
                &fv,
                &cpu_v,
                "FP32 subnormal/special values vs CPU reference",
            );
        }

        // Verify FP16 special values, ties, and FP16 subnormals (2^-24..2^-15) against argsort.
        let mut row_fp16 = vec![-5.0f32; dim];
        row_fp16[10] = -0.0;
        row_fp16[500] = 0.0;
        row_fp16[2048] = 5.960_464_5e-8; // 2^-24 (FP16 min positive subnormal)
        row_fp16[4096] = -5.960_464_5e-8; // -2^-24 (FP16 negative subnormal)
        row_fp16[12_345] = 6.103_515_6e-5; // 2^-14 (FP16 min positive normal)
        row_fp16[20_000] = -0.0;
        row_fp16[32_768] = 0.0;
        let mut combined_fp16 = Vec::with_capacity(3 * dim);
        combined_fp16.extend_from_slice(&row_fp16);
        combined_fp16.extend_from_slice(&row1);
        combined_fp16.extend_from_slice(&row2);
        assert_fast_matches_argsort(
            &combined_fp16,
            &[3, dim as i32],
            10,
            mlx::mlx_dtype__MLX_FLOAT16,
            None,
            "fp16_subnormals_special_floats_and_ties",
        );
    }

    #[test]
    fn fast_topk_declines_unsupported_forms_cleanly() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(vec![]);
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        // Smaller axes (including [16, 4096], K=32 which regresses against native argsort) decline.
        let x_small = ctx.zeros(&[16, 4096], mlx::mlx_dtype__MLX_FLOAT32).unwrap();
        assert!(
            try_fast_metal_topk(&mut ctx, x_small, &[16, 4096], 1, 32, true)
                .unwrap()
                .is_none()
        );
        let x_below_min = ctx
            .zeros(&[2, FAST_TOPK_MIN_DIM - 1], mlx::mlx_dtype__MLX_FLOAT32)
            .unwrap();
        assert!(
            try_fast_metal_topk(
                &mut ctx,
                x_below_min,
                &[2, FAST_TOPK_MIN_DIM - 1],
                1,
                16,
                true
            )
            .unwrap()
            .is_none()
        );

        let x_large = ctx
            .zeros(&[2, FAST_TOPK_MIN_DIM], mlx::mlx_dtype__MLX_FLOAT32)
            .unwrap();
        assert!(
            try_fast_metal_topk(&mut ctx, x_large, &[2, FAST_TOPK_MIN_DIM], 1, 16, false)
                .unwrap()
                .is_none()
        );
        assert!(
            try_fast_metal_topk(&mut ctx, x_large, &[2, FAST_TOPK_MIN_DIM], 1, 33, true)
                .unwrap()
                .is_none()
        );
        assert!(
            try_fast_metal_topk(&mut ctx, x_large, &[2, FAST_TOPK_MIN_DIM], 0, 1, true)
                .unwrap()
                .is_none()
        );

        let x_i32 = ctx
            .zeros(&[2, FAST_TOPK_MIN_DIM], mlx::mlx_dtype__MLX_INT32)
            .unwrap();
        assert!(
            try_fast_metal_topk(&mut ctx, x_i32, &[2, FAST_TOPK_MIN_DIM], 1, 16, true)
                .unwrap()
                .is_none()
        );

        // Shapeless compilation must decline the fast kernel because grid/output shapes are static,
        // while shape-keyed compilation may still use it.
        ctx.set_shape_keyed_compile(false);
        assert!(
            try_fast_metal_topk(&mut ctx, x_large, &[2, FAST_TOPK_MIN_DIM], 1, 16, true)
                .unwrap()
                .is_none()
        );
        ctx.set_shape_keyed_compile(true);
        assert!(
            try_fast_metal_topk(&mut ctx, x_large, &[2, FAST_TOPK_MIN_DIM], 1, 16, true)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn topk_op_end_to_end_negative_axis_matches_argsort() {
        let data = pseudo_data(2 * 32_769, 7);
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(vec![]);
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        let x = ctx.keep(Array::from_data(
            data.as_ptr().cast(),
            &[2, 32_769],
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let k_arr = ctx.keep(Array::from_data(
            [16i64].as_ptr().cast(),
            &[1],
            mlx::mlx_dtype__MLX_INT64,
        ));
        ctx.seed("x".into(), x);
        ctx.seed("k".into(), k_arr);

        let mut n = node("TopK", &["x", "k"], 11);
        n.ints.insert("axis".into(), -1);
        n.ints.insert("largest".into(), 1);
        n.outputs = vec![
            output("vals"),
            crate::engine::OutRef {
                name: "idxs".into(),
                external: false,
                ctx_index: 0,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
            },
        ];
        topk_op(&mut ctx, &n).unwrap();

        let vals = ctx.resolve(&reference("vals")).unwrap();
        let idxs = ctx.resolve(&reference("idxs")).unwrap();
        let (ref_v, ref_i) = topk_argsort(&mut ctx, x, 1, 16, true).unwrap();

        assert_eq!(eval_f32(&mut ctx, vals), eval_f32(&mut ctx, ref_v));
        assert_eq!(eval_i64(&mut ctx, idxs), eval_i64(&mut ctx, ref_i));
    }

    #[test]
    fn fast_topk_shape_keyed_compile_crosses_eligibility_boundary() {
        struct TopkCompilePayload {
            stream: mlx::mlx_stream,
            k: i64,
            fast_hits: std::sync::atomic::AtomicUsize,
            trace_calls: std::sync::atomic::AtomicUsize,
        }

        unsafe extern "C" fn trace_topk(
            res: *mut mlx::mlx_vector_array,
            inputs: mlx::mlx_vector_array,
            payload: *mut std::os::raw::c_void,
        ) -> std::os::raw::c_int {
            let p = unsafe { &*(payload as *const TopkCompilePayload) };
            p.trace_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut x_raw = unsafe { mlx::mlx_array_new() };
            if unsafe { mlx::mlx_vector_array_get(&mut x_raw, inputs, 0) } != 0 {
                return 1;
            }
            let x = Array::from_raw(x_raw);
            let mut plan = Plan::new(vec![]);
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                p.stream,
                &crate::resources::OperationResources::UNMANAGED,
            );
            ctx.set_shape_keyed_compile(true);
            let x_handle = ctx.keep(x);
            let shape = ctx.shape_of(x_handle);
            let axis = (shape.len() - 1) as i32;
            let (vals, idxs) =
                match try_fast_metal_topk(&mut ctx, x_handle, &shape, axis, p.k as i32, true) {
                    Ok(Some(pair)) => {
                        p.fast_hits
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        pair
                    }
                    Ok(None) => match topk_argsort(&mut ctx, x_handle, axis, p.k as i32, true) {
                        Ok(pair) => pair,
                        Err(_) => return 1,
                    },
                    Err(_) => return 1,
                };
            let mut out = crate::mlx::VectorArray::new();
            out.append(vals);
            out.append(idxs);
            unsafe { *res = out.into_raw() };
            0
        }

        let stream = Stream::new_default_gpu();
        // Exercise shape-keyed compilation across both sides of the eligibility boundary
        // (dim below FAST_TOPK_MIN_DIM, dim at/above FAST_TOPK_MIN_DIM, and K > 32 vs K <= 32).
        for &(k, cases) in &[
            (
                16i64,
                &[
                    (2usize, 4096usize, false),
                    (2, 32_768, true),
                    (3, 32_769, true),
                    (2, 32_768, true),
                ][..],
            ),
            (40i64, &[(2usize, 32_768usize, false), (2, 4096, false)][..]),
        ] {
            let payload = Box::new(TopkCompilePayload {
                stream: stream.as_raw(),
                k,
                fast_hits: std::sync::atomic::AtomicUsize::new(0),
                trace_calls: std::sync::atomic::AtomicUsize::new(0),
            });
            let base = crate::mlx::Closure::new_func_payload(
                trace_topk,
                (&*payload as *const TopkCompilePayload).cast_mut().cast(),
            );
            let compiled = crate::mlx::Closure::compile(&base, false)
                .expect("shape-keyed TopK closure should compile");

            for (idx, &(rows, dim, _expect_fast)) in cases.iter().enumerate() {
                let data = pseudo_data(rows * dim, 100 + idx as u64 + k as u64);
                let x = Array::from_data(
                    data.as_ptr().cast(),
                    &[rows as i32, dim as i32],
                    mlx::mlx_dtype__MLX_FLOAT32,
                );
                let mut ins = crate::mlx::VectorArray::new();
                ins.append(x.as_raw());
                let outs = compiled
                    .apply(&ins)
                    .expect("compiled TopK closure apply should succeed");
                assert_eq!(outs.size(), 2);

                let v_arr = outs.get(0);
                let i_arr = outs.get(1);
                let mut plan = Plan::new(vec![]);
                let mut ctx = TranslationContext::new(
                    &mut plan,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    stream.as_raw(),
                    &crate::resources::OperationResources::UNMANAGED,
                );
                let vh = ctx.keep(v_arr);
                let ih = ctx.keep(i_arr);
                let got_v = eval_f32(&mut ctx, vh);
                let got_i = eval_i64(&mut ctx, ih);
                let (ref_v, ref_i) = cpu_topk_largest_f32(&data, rows, dim, k as usize);
                assert_eq!(
                    got_i, ref_i,
                    "compiled TopK indices for k={k} ({rows}x{dim})"
                );
                assert_values_match(
                    &got_v,
                    &ref_v,
                    &format!("compiled TopK values for k={k} ({rows}x{dim})"),
                );
            }
            if k == 16 {
                // 3 unique shapes (2x4096, 2x32768, 3x32769); 4th call reuses cached 2x32768 trace.
                assert_eq!(
                    payload
                        .trace_calls
                        .load(std::sync::atomic::Ordering::Relaxed),
                    3
                );
                // Only the 2 distinct eligible shapes traced through the fast Metal path.
                assert_eq!(
                    payload.fast_hits.load(std::sync::atomic::Ordering::Relaxed),
                    2
                );
            } else {
                // K=40 exceeds K<=32, so neither eligible dim uses the fast Metal path.
                assert_eq!(
                    payload.fast_hits.load(std::sync::atomic::Ordering::Relaxed),
                    0
                );
            }
        }
    }

    struct ForcedTopkFailureGuard;
    impl ForcedTopkFailureGuard {
        fn new(stage: ForcedTopkFailure) -> Self {
            FORCED_TOPK_FAILURE.with(|f| f.set(Some(stage)));
            FAST_TOPK_ATTEMPTS.with(|c| c.set(0));
            Self
        }
    }
    impl Drop for ForcedTopkFailureGuard {
        fn drop(&mut self) {
            FORCED_TOPK_FAILURE.with(|f| f.set(None));
        }
    }

    struct MockTensor {
        shape: Vec<i64>,
        dtype: ort::ONNXTensorElementDataType,
        bytes: Vec<u8>,
    }

    struct MockKernelContext {
        inputs: Vec<MockTensor>,
        outputs: Vec<MockTensor>,
    }

    fn mock_ort_api() -> ort::OrtApi {
        unsafe extern "C" fn get_input(
            context: *const ort::OrtKernelContext,
            index: usize,
            out: *mut *const ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            let ctx = unsafe { &*(context as *const MockKernelContext) };
            unsafe { *out = (&ctx.inputs[index] as *const MockTensor).cast() };
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_output(
            context: *mut ort::OrtKernelContext,
            index: usize,
            dim_values: *const i64,
            dim_count: usize,
            out: *mut *mut ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            let ctx = unsafe { &mut *(context as *mut MockKernelContext) };
            let shape = unsafe { std::slice::from_raw_parts(dim_values, dim_count) };
            let elem_bytes = match ctx.outputs[index].dtype {
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => 4usize,
                ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => 8usize,
                _ => 4usize,
            };
            let count: usize = shape.iter().map(|&d| d as usize).product();
            ctx.outputs[index].shape = shape.to_vec();
            ctx.outputs[index].bytes.resize(count * elem_bytes, 0);
            unsafe { *out = (&mut ctx.outputs[index] as *mut MockTensor).cast() };
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_type_and_shape(
            value: *const ort::OrtValue,
            out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
        ) -> ort::OrtStatusPtr {
            unsafe { *out = value.cast_mut().cast() };
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_dims_count(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut usize,
        ) -> ort::OrtStatusPtr {
            let tensor = unsafe { &*(info as *const MockTensor) };
            unsafe { *out = tensor.shape.len() };
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_dims(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            dim_values: *mut i64,
            dim_count: usize,
        ) -> ort::OrtStatusPtr {
            let tensor = unsafe { &*(info as *const MockTensor) };
            unsafe {
                std::ptr::copy_nonoverlapping(tensor.shape.as_ptr(), dim_values, dim_count);
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_elem_type(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut ort::ONNXTensorElementDataType,
        ) -> ort::OrtStatusPtr {
            let tensor = unsafe { &*(info as *const MockTensor) };
            unsafe { *out = tensor.dtype };
            std::ptr::null_mut()
        }
        unsafe extern "C" fn release_type_and_shape(_: *mut ort::OrtTensorTypeAndShapeInfo) {}
        unsafe extern "C" fn get_value_type(
            _: *const ort::OrtValue,
            out: *mut ort::ONNXType,
        ) -> ort::OrtStatusPtr {
            unsafe { *out = ort::ONNXType_ONNX_TYPE_TENSOR };
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_tensor_data(
            value: *const ort::OrtValue,
            out: *mut *const std::ffi::c_void,
        ) -> ort::OrtStatusPtr {
            let tensor = unsafe { &*(value as *const MockTensor) };
            unsafe { *out = tensor.bytes.as_ptr().cast() };
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_tensor_mutable_data(
            value: *mut ort::OrtValue,
            out: *mut *mut std::ffi::c_void,
        ) -> ort::OrtStatusPtr {
            let tensor = unsafe { &mut *(value as *mut MockTensor) };
            unsafe { *out = tensor.bytes.as_mut_ptr().cast() };
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_tensor_size_in_bytes(
            value: *const ort::OrtValue,
            out: *mut usize,
        ) -> ort::OrtStatusPtr {
            let tensor = unsafe { &*(value as *const MockTensor) };
            unsafe { *out = tensor.bytes.len() };
            std::ptr::null_mut()
        }

        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.KernelContext_GetInput = Some(get_input);
        api.KernelContext_GetOutput = Some(get_output);
        api.GetTensorTypeAndShape = Some(get_type_and_shape);
        api.GetDimensionsCount = Some(get_dims_count);
        api.GetDimensions = Some(get_dims);
        api.GetTensorElementType = Some(get_elem_type);
        api.ReleaseTensorTypeAndShapeInfo = Some(release_type_and_shape);
        api.GetValueType = Some(get_value_type);
        api.GetTensorData = Some(get_tensor_data);
        api.GetTensorMutableData = Some(get_tensor_mutable_data);
        api.GetTensorSizeInBytes = Some(get_tensor_size_in_bytes);
        api
    }

    fn make_topk_boundary_plan(k: i64) -> Plan {
        let mut x_ref = reference("x");
        x_ref.source = crate::engine::Src::CtxInput;
        x_ref.ctx_index = 0;
        let k_owned =
            std::sync::Arc::new(crate::host_bytes::HostBytes::from(k.to_ne_bytes().to_vec()));
        let k_ref = crate::engine::TensorRef {
            name: "k".into(),
            source: crate::engine::Src::Initializer,
            ctx_index: 0,
            constant: true,
            shape_const: true,
            init: Some(crate::engine::InitData {
                data: k_owned.as_ptr().cast(),
                shape: vec![1],
                dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                count: 1,
                owned: Some(k_owned),
            }),
        };
        let mut n = node("TopK", &[], 11);
        n.compile_shape_safety = CompileShapeSafety::ShapeKeyedOnly {
            reason: "TopK shape-keyed compile test",
        };
        n.inputs = vec![x_ref, k_ref];
        n.ints.insert("axis".into(), -1);
        n.ints.insert("largest".into(), 1);
        n.outputs = vec![
            crate::engine::OutRef {
                name: "vals".into(),
                external: true,
                ctx_index: 0,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            },
            crate::engine::OutRef {
                name: "idxs".into(),
                external: true,
                ctx_index: 1,
                otype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
            },
        ];
        Plan::new(vec![n])
    }

    fn read_mock_f32(t: &MockTensor) -> Vec<f32> {
        t.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_ne_bytes(c))
            .collect()
    }

    fn read_mock_i64(t: &MockTensor) -> Vec<i64> {
        t.bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_ne_bytes(c))
            .collect()
    }

    #[test]
    fn fast_topk_recovers_from_deferred_stage1_and_stage2_eval_failures() {
        crate::mlx::install_error_handler();
        let rows = 2usize;
        let dim = 32_769usize;
        let k = 16usize;
        let data = pseudo_data(rows * dim, 42);
        let (ref_v, ref_i) = cpu_topk_largest_f32(&data, rows, dim, k);
        let input_bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let api = mock_ort_api();
        let stream = Stream::new_default_gpu();

        for stage in [ForcedTopkFailure::Stage1, ForcedTopkFailure::Stage2] {
            let _guard = ForcedTopkFailureGuard::new(stage);
            let mut plan = make_topk_boundary_plan(k as i64);
            let mut mock = MockKernelContext {
                inputs: vec![MockTensor {
                    shape: vec![rows as i64, dim as i64],
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    bytes: input_bytes.clone(),
                }],
                outputs: vec![
                    MockTensor {
                        shape: vec![],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                        bytes: vec![],
                    },
                    MockTensor {
                        shape: vec![],
                        dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                        bytes: vec![],
                    },
                ],
            };
            let kctx = (&mut mock as *mut MockKernelContext).cast();

            let mut ctx = TranslationContext::new(
                &mut plan,
                &api,
                kctx,
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            ctx.execute()
                .expect("deferred fast TopK Metal failure should recover via argsort fallback");
            assert!(
                plan.fast_topk_disabled,
                "plan should disable fast TopK after eval-time recovery"
            );
            assert_eq!(FAST_TOPK_ATTEMPTS.with(std::cell::Cell::get), 1);
            assert_values_match(&read_mock_f32(&mock.outputs[0]), &ref_v, "recovered values");
            assert_eq!(read_mock_i64(&mock.outputs[1]), ref_i, "recovered indices");

            // A subsequent call on the same plan must stay on argsort without retrying fast TopK.
            let mut ctx2 = TranslationContext::new(
                &mut plan,
                &api,
                kctx,
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            ctx2.execute()
                .expect("subsequent call after fast TopK disablement should succeed");
            assert_eq!(FAST_TOPK_ATTEMPTS.with(std::cell::Cell::get), 1);
            assert_values_match(&read_mock_f32(&mock.outputs[0]), &ref_v, "repeat values");
            assert_eq!(read_mock_i64(&mock.outputs[1]), ref_i, "repeat indices");
        }
    }

    #[test]
    fn fast_topk_compiled_closure_recovers_via_eager_fallback_on_deferred_eval_failure() {
        crate::mlx::install_error_handler();
        let rows = 2usize;
        let dim = 32_769usize;
        let k = 16usize;
        let data = pseudo_data(rows * dim, 99);
        let (ref_v, ref_i) = cpu_topk_largest_f32(&data, rows, dim, k);
        let input_bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let api = mock_ort_api();
        let stream = Stream::new_default_gpu();

        let _guard = ForcedTopkFailureGuard::new(ForcedTopkFailure::Stage1);
        let mut plan = make_topk_boundary_plan(k as i64);
        plan.general.enabled = true;
        let mut mock = MockKernelContext {
            inputs: vec![MockTensor {
                shape: vec![rows as i64, dim as i64],
                dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                bytes: input_bytes,
            }],
            outputs: vec![
                MockTensor {
                    shape: vec![],
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    bytes: vec![],
                },
                MockTensor {
                    shape: vec![],
                    dtype: ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                    bytes: vec![],
                },
            ],
        };
        let kctx = (&mut mock as *mut MockKernelContext).cast();

        let compiled_handled = crate::compiled::try_compiled(
            &mut plan,
            crate::engine::Slot::General,
            &api,
            kctx,
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
            None,
        )
        .expect("compiled eval failure on fast TopK should decline to eager fallback");
        assert!(!compiled_handled);
        assert!(plan.fast_topk_disabled);
        assert!(!plan.general.valid);
        assert_eq!(FAST_TOPK_ATTEMPTS.with(std::cell::Cell::get), 1);

        let mut ctx = TranslationContext::new(
            &mut plan,
            &api,
            kctx,
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        ctx.execute()
            .expect("eager fallback after compiled fast TopK failure should succeed");
        assert_eq!(FAST_TOPK_ATTEMPTS.with(std::cell::Cell::get), 1);
        assert_values_match(
            &read_mock_f32(&mock.outputs[0]),
            &ref_v,
            "compiled fallback values",
        );
        assert_eq!(
            read_mock_i64(&mock.outputs[1]),
            ref_i,
            "compiled fallback indices"
        );
    }
}
