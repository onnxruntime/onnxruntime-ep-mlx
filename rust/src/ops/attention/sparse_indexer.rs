// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

use super::{
    ClaimResult, K_ANY_OPSET, MlxError, NodeDesc, NodeView, OpRegistration, OpRegistry,
    TranslationContext, VectorArray, add, concat2, i32_host_array, is_int32, is_mlx_float, mlx,
    mul, present, read_int_input, require, slice, sub,
};

const I32: mlx::mlx_dtype = mlx::mlx_dtype__MLX_INT32;
const F32: mlx::mlx_dtype = mlx::mlx_dtype__MLX_FLOAT32;

fn claim(node: &NodeView) -> ClaimResult {
    require!(
        node.string_attr("policy_mode", "qsa") == "qsa"
            && (16..=18).contains(&node.num_inputs())
            && (6..=7).contains(&node.num_outputs())
            && [8, 9, 10, 11, 14].iter().all(|&i| !node.input_present(i))
            && !node.output_present(4)
            && node.int_attr("max_output_entries", 0) == 0,
        "only QSA without index reuse is supported"
    );
    let ratio = node.int_attr("compress_ratio", 0);
    let budget = node.int_attr("token_budget", 0);
    require!(
        (1..=i32::MAX as i64 / 2).contains(&ratio)
            && (1..=i32::MAX as i64 - ratio).contains(&budget)
            && budget % ratio == 0,
        "invalid QSA compression or token budget"
    );
    require!(
        [0, 1, 2, 3, 4, 5, 12, 13, 15]
            .iter()
            .all(|&i| node.input_present(i))
            && [6, 7].iter().all(|&i| node.input_present(i))
            && [0, 1, 2, 3, 5].iter().all(|&i| node.output_present(i)),
        "QSA requires split query/key and complete state bindings"
    );
    require!(
        [0, 1, 2, 3, 4, 5, 12, 13]
            .iter()
            .all(|&i| node.input_info(i).is_some_and(|v| is_mlx_float(v.dtype)))
            && [2, 3]
                .iter()
                .all(|&i| node.output_info(i).is_some_and(|v| is_mlx_float(v.dtype))),
        "QSA query, key, norm, rope, and state tensors must be MLX float dtypes"
    );
    require!(
        [6, 7, 15]
            .iter()
            .all(|&i| node.input_info(i).is_some_and(|v| is_int32(v.dtype)))
            && [0, 1, 5]
                .iter()
                .all(|&i| node.output_info(i).is_some_and(|v| is_int32(v.dtype))),
        "QSA metadata and selection outputs must be int32"
    );
    require!(
        node.output_present(6) == node.input_present(16)
            && node.output_present(6) == node.input_present(17)
            && (!node.output_present(6)
                || ((1..=i32::MAX as i64).contains(&node.int_attr("state_update_capacity", 0))
                    && [16, 17]
                        .iter()
                        .all(|&i| node.input_info(i).is_some_and(|v| is_int32(v.dtype)))
                    && node.output_info(6).is_some_and(|v| is_mlx_float(v.dtype)))),
        "QSA capture requires int32 count/active inputs, positive capacity, and float capture output"
    );
    Ok(())
}

fn take_rows(
    ctx: &mut TranslationContext,
    value: mlx::mlx_array,
    positions: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, stream| unsafe { mlx::mlx_take_axis(res, value, positions, 0, stream) })
}

fn normalize_rotate(
    ctx: &mut TranslationContext,
    value: mlx::mlx_array,
    norm: mlx::mlx_array,
    rope: [mlx::mlx_array; 2],
    positions: mlx::mlx_array,
    epsilon: f32,
) -> Result<mlx::mlx_array, MlxError> {
    let value = ctx.astype(value, F32)?;
    let norm = ctx.astype(norm, F32)?;
    let value =
        ctx.emit(|out, st| unsafe { mlx::mlx_fast_rms_norm(out, value, norm, epsilon, st) })?;
    let cos = take_rows(ctx, rope[0], positions)?;
    let sin = take_rows(ctx, rope[1], positions)?;
    let [rows, heads, dim]: [i32; 3] = ctx.shape_of(value).try_into().unwrap();
    let width = ctx.shape_of(cos)[1];
    let half = width / 2;
    let leading = slice(ctx, value, &[0, 0, 0], &[rows, heads, width])?;
    let left = slice(ctx, leading, &[0, 0, 0], &[rows, heads, half])?;
    let right = slice(ctx, leading, &[0, 0, half], &[rows, heads, width])?;
    let right = ctx.unary(mlx::mlx_negative, right)?;
    let paired = concat2(ctx, right, left, 2)?;
    let cos = ctx.reshape(cos, &[rows, 1, width])?;
    let sin = ctx.reshape(sin, &[rows, 1, width])?;
    let a = mul(ctx, leading, cos)?;
    let b = mul(ctx, paired, sin)?;
    let rotated = add(ctx, a, b)?;
    if width == dim {
        return Ok(rotated);
    }
    let rest = slice(ctx, value, &[0, 0, width], &[rows, heads, dim])?;
    concat2(ctx, rotated, rest, 2)
}

fn select(
    ctx: &mut TranslationContext,
    query: mlx::mlx_array,
    keys: mlx::mlx_array,
    past: i32,
    ratio: i32,
    budget: i32,
    scale: f32,
) -> Result<[mlx::mlx_array; 2], MlxError> {
    let rows = ctx.shape_of(query)[0];
    let blocks = ctx.shape_of(keys)[0];
    let width = budget + ratio - 1;
    let one = ctx.scalar_i32(1);
    let ratio_value = ctx.scalar_i32(ratio);
    let end = ctx.arange((past + 1) as f64, (past + rows + 1) as f64, 1.0, I32)?;
    let end = ctx.reshape(end, &[rows, 1])?;
    let visible = ctx.binary(mlx::mlx_floor_divide, end, ratio_value)?;
    let budget_blocks = ctx.scalar_i32(budget / ratio);
    let selected = ctx.binary(mlx::mlx_minimum, visible, budget_blocks)?;
    let selected_tokens = mul(ctx, selected, ratio_value)?;
    let tail_start = mul(ctx, visible, ratio_value)?;
    let tail_count = sub(ctx, end, tail_start)?;
    let counts = add(ctx, selected_tokens, tail_count)?;
    let rank = ctx.arange(0.0, width as f64, 1.0, I32)?;
    let tail = add(ctx, tail_start, rank)?;
    let tail = sub(ctx, tail, selected_tokens)?;
    let mut ids = tail;
    if blocks > 0 {
        let keys = ctx.astype(keys, F32)?;
        let keys = ctx.transpose(keys, &[1, 0])?;
        let scores = ctx.matmul(query, keys)?;
        let zero = ctx.scalar_f32(0.0);
        let scores = ctx.binary(mlx::mlx_maximum, scores, zero)?;
        let scores = ctx.emit(|res, st| unsafe { mlx::mlx_sum_axis(res, scores, 1, false, st) })?;
        let neg_scale = ctx.scalar_f32(-scale);
        let scores = mul(ctx, scores, neg_scale)?;
        let col = ctx.arange(0.0, blocks as f64, 1.0, I32)?;
        let visible_mask = ctx.binary(mlx::mlx_less, col, visible)?;
        let infinity = ctx.scalar_f32(f32::INFINITY);
        let scores = ctx.where_(visible_mask, scores, infinity)?;
        let order = ctx.emit(|res, st| unsafe { mlx::mlx_argsort_axis(res, scores, 1, st) })?;
        let block_rank = ctx.binary(mlx::mlx_floor_divide, rank, ratio_value)?;
        let last = ctx.scalar_i32(blocks - 1);
        let block_rank = ctx.binary(mlx::mlx_minimum, block_rank, last)?;
        let ordered =
            ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, order, block_rank, 1, st) })?;
        let ordered = ctx.astype(ordered, I32)?;
        let within_block = ctx.binary(mlx::mlx_remainder, rank, ratio_value)?;
        let ordered = mul(ctx, ordered, ratio_value)?;
        let ordered = add(ctx, ordered, within_block)?;
        let full = ctx.binary(mlx::mlx_less, rank, selected_tokens)?;
        ids = ctx.where_(full, ordered, tail)?;
    }
    let rank_plus_one = add(ctx, rank, one)?;
    let valid = ctx.less_equal(rank_plus_one, counts)?;
    let invalid = ctx.scalar_i32(-1);
    let ids = ctx.where_(valid, ids, invalid)?;
    Ok([ids, ctx.reshape(counts, &[rows])?])
}

fn indexer(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let ratio = n.ints["compress_ratio"] as i32;
    let budget = n.ints["token_budget"] as i32;
    let epsilon = n.floats.get("epsilon").copied().unwrap_or(1e-6);
    let capture = n.ints.get("state_update_capacity").copied().unwrap_or(0) as i32;
    let query = ctx.resolve(&n.inputs[0])?;
    let key = ctx.resolve(&n.inputs[1])?;
    let q_norm = ctx.resolve(&n.inputs[2])?;
    let k_norm = ctx.resolve(&n.inputs[3])?;
    let cos = ctx.resolve(&n.inputs[4])?;
    let sin = ctx.resolve(&n.inputs[5])?;
    let mut state = ctx.resolve(&n.inputs[12])?;
    let mut pending = ctx.resolve(&n.inputs[13])?;
    let lengths = read_int_input(ctx, &n.inputs[15])?;
    let cum = read_int_input(ctx, &n.inputs[6])?;
    let past = read_int_input(ctx, &n.inputs[7])?;
    let batch = past.len() as i32;
    let [tokens, head]: [i32; 2] = ctx
        .shape_of(key)
        .try_into()
        .map_err(|_| "QSA key must be rank two")?;
    let q_shape = ctx.shape_of(query);
    let state_shape = ctx.shape_of(state);
    let pending_capacity = 2 * ratio - 1;
    let rope_shape = ctx.shape_of(cos);
    let [positions, rotary] = rope_shape.as_slice()[rope_shape.len().saturating_sub(2)..] else {
        return Err("QSA requires rank-two or rank-three RoPE caches".into());
    };
    if head <= 0
        || q_shape.len() != 2
        || q_shape[0] != tokens
        || q_shape[1] < head
        || q_shape[1] % head != 0
        || state_shape.len() != 3
        || state_shape[0] != batch
        || state_shape[2] != head
        || ctx.shape_of(pending) != [batch, pending_capacity, head]
        || ctx.shape_of(q_norm) != [head]
        || ctx.shape_of(k_norm) != [head]
        || ctx.shape_of(sin) != rope_shape
        || !(rope_shape.len() == 2 || (rope_shape.len() == 3 && rope_shape[0] == batch))
        || positions <= 0
        || rotary <= 0
        || rotary > head
        || rotary % 2 != 0
        || cum.len() != past.len() + 1
        || lengths.len() != past.len() * 2
        || cum[0] != 0
        || cum[past.len()] != i64::from(tokens)
        || cum.windows(2).any(|p| p[0] > p[1])
    {
        return Err("PackedSparseAttentionIndexer: invalid QSA input geometry".into());
    }
    let state_capacity = state_shape[1];
    if let Some(&attr_capacity) = n.ints.get("state_capacity")
        && attr_capacity != i64::from(state_capacity)
    {
        return Err(format!(
            "PackedSparseAttentionIndexer: state_capacity attribute ({attr_capacity}) does not match state tensor capacity ({state_capacity})"
        ));
    }
    let heads = q_shape[1] / head;
    let scale = n
        .floats
        .get("scale")
        .copied()
        .unwrap_or((head as f32).sqrt().recip());
    let mut updates = None;
    let mut capture_counts = Vec::new();
    let has_capture = present(n, 16);
    if has_capture {
        let active = read_int_input(ctx, &n.inputs[17])?;
        capture_counts = read_int_input(ctx, &n.inputs[16])?;
        if active.len() != 1 || capture_counts.len() != past.len() {
            return Err("PackedSparseAttentionIndexer: invalid capture metadata".into());
        }
        if active[0] == 0 {
            capture_counts.fill(0);
        }
    }

    // Wave 2G-2b: Fused Metal 4.0 QSA indexer + in-place rank-3 state patching.
    let single_row_count = if batch == 1 { cum[1] - cum[0] } else { 0 };
    let fused_total_in_capacity = batch == 1
        && past[0] >= 0
        && single_row_count > 0
        && lengths.len() >= 2
        && lengths[0] == past[0] / i64::from(ratio)
        && lengths[1] == past[0] % i64::from(ratio)
        && past[0].checked_add(single_row_count).is_some_and(|t| {
            t < i64::from(i32::MAX)
                && t <= i64::from(positions)
                && t / i64::from(ratio) <= i64::from(state_capacity)
        });
    let use_fused_qsa = fused_total_in_capacity
        && tokens > 0
        && head == 128
        && heads == 4
        && ratio == 4
        && rotary == 64
        && scale > 0.0
        && budget >= ratio
        && budget % ratio == 0
        && (budget / ratio) <= 1024
        && ctx.dtype_of(query) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(key) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(q_norm) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(k_norm) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(cos) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(sin) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(state) == mlx::mlx_dtype__MLX_FLOAT16
        && ctx.dtype_of(pending) == mlx::mlx_dtype__MLX_FLOAT16
        && crate::ops::packed_matmul::supports_nax_matmul(ctx)
        && std::env::var("ORT_MLX_QWEN4_FUSED_QSA")
            .map(|v| v != "0")
            .unwrap_or(true);
    if use_fused_qsa {
        let old = past[0] as i32;
        let rows = single_row_count as i32;
        let total = old + rows;
        let old_blocks = old / ratio;
        let blocks = total / ratio;
        let closed = blocks - old_blocks;
        let tail = total % ratio;
        let cap_len = if has_capture { capture.max(0) } else { 0 };
        let cap_count = if has_capture {
            capture_counts[0].clamp(0, i64::from(rows.min(cap_len))) as i32
        } else {
            0
        };
        let sort_descending = qsa_sort_descending(n);
        ctx.mark_fast("mlx_qwen4_qsa_indexer");
        let [indices, counts, stored_keys, new_pending, fused_updates] =
            crate::ops::paged_attention::qwen4_qsa_indexer(
                ctx,
                query,
                key,
                q_norm,
                k_norm,
                cos,
                sin,
                state,
                pending,
                rows as u32,
                old as u32,
                positions as u32,
                (budget / ratio) as u32,
                (budget + ratio - 1) as u32,
                cap_len as u32,
                cap_count as u32,
                epsilon,
                scale,
                sort_descending,
            )?;
        let state_out = if ctx.can_skip_scattered_cache(&n.inputs[12], n.outputs.get(2))? {
            let patch_rows: Vec<usize> = (old_blocks as usize..blocks as usize).collect();
            ctx.write_back_input_patches(
                &n.inputs[12],
                state,
                stored_keys,
                &patch_rows,
                n.outputs.get(2),
            )?
        } else if closed > 0 {
            let stored_3d = ctx.reshape(stored_keys, &[1, closed, head])?;
            ctx.slice_update(state, stored_3d, &[0, old_blocks, 0], &[1, blocks, head])?
        } else {
            state
        };
        let out_lengths = i32_host_array(ctx, &[blocks, tail]);
        let out_lengths = ctx.reshape(out_lengths, &[1, 2])?;
        for (out, value) in [
            (0, indices),
            (1, counts),
            (2, state_out),
            (3, new_pending),
            (5, out_lengths),
        ] {
            ctx.bind(&n.outputs[out], value);
        }
        if has_capture {
            ctx.bind(&n.outputs[6], fused_updates);
        }
        return Ok(());
    }

    if has_capture {
        updates = Some(ctx.zeros(&[batch, capture, head], ctx.dtype_of(key))?);
    }
    let mut out_lengths = Vec::with_capacity(lengths.len());
    let mut all_indices = VectorArray::new();
    let mut all_counts = VectorArray::new();
    let skip_state_scatter = ctx.can_skip_scattered_cache(&n.inputs[12], n.outputs.get(2))?;
    let mut state_patch_rows: Vec<usize> = Vec::new();
    let mut state_patch_chunks = VectorArray::new();
    for (b, (&old, bounds)) in past.iter().zip(cum.windows(2)).enumerate() {
        let start = bounds[0] as i32;
        let end = bounds[1] as i32;
        let rows = end - start;
        let total = old
            .checked_add(i64::from(rows))
            .filter(|&v| v < i64::from(i32::MAX));
        if old < 0
            || total.is_none()
            || lengths[2 * b] != old / i64::from(ratio)
            || lengths[2 * b + 1] != old % i64::from(ratio)
        {
            return Err("PackedSparseAttentionIndexer: invalid request state".into());
        }
        let old = old as i32;
        let total = total.unwrap() as i32;
        let old_blocks = old / ratio;
        let old_tail = old % ratio;
        let blocks = total / ratio;
        if blocks > state_capacity {
            // Match reference per-request overflow behavior: keep this request's state intact
            // and emit empty selections while allowing healthy requests in the batch to proceed.
            out_lengths.extend_from_slice(&[old_blocks, old_tail]);
            if rows > 0 {
                let neg1 = ctx.scalar_i32(-1);
                let eshape = [rows, budget + ratio - 1];
                let empty_ids = ctx.emit(|res, st| unsafe {
                    mlx::mlx_full(res, eshape.as_ptr(), eshape.len(), neg1, I32, st)
                })?;
                let empty_cnt = ctx.zeros(&[rows], I32)?;
                all_indices.append(empty_ids);
                all_counts.append(empty_cnt);
            }
            continue;
        }
        let closed = blocks - old_blocks;
        let tail = total % ratio;
        out_lengths.extend_from_slice(&[blocks, tail]);
        if rows == 0 {
            continue;
        }
        if total > positions {
            return Err(format!(
                "PackedSparseAttentionIndexer: total sequence length {total} exceeds RoPE cache positions {positions}"
            ));
        }
        let b_i = b as i32;
        let rope = if rope_shape.len() == 3 {
            let cos = slice(ctx, cos, &[b_i, 0, 0], &[b_i + 1, positions, rotary])?;
            let sin = slice(ctx, sin, &[b_i, 0, 0], &[b_i + 1, positions, rotary])?;
            [
                ctx.reshape(cos, &[positions, rotary])?,
                ctx.reshape(sin, &[positions, rotary])?,
            ]
        } else {
            [cos, sin]
        };
        let new_key = slice(ctx, key, &[start, 0], &[end, head])?;
        let prev_tail = slice(ctx, pending, &[b_i, 0, 0], &[b_i + 1, old_tail, head])?;
        let prev_tail = ctx.reshape(prev_tail, &[old_tail, head])?;
        let raw = concat2(ctx, prev_tail, new_key, 0)?;
        if tail != 0 {
            let new_tail = slice(ctx, raw, &[closed * ratio, 0], &[old_tail + rows, head])?;
            let new_tail = ctx.reshape(new_tail, &[1, tail, head])?;
            pending = ctx.slice_update(pending, new_tail, &[b_i, 0, 0], &[b_i + 1, tail, head])?;
        }
        let count = capture_counts
            .get(b)
            .copied()
            .unwrap_or(0)
            .clamp(0, i64::from(rows.min(capture))) as i32;
        if count > 0 {
            let raw_update = slice(ctx, new_key, &[0, 0], &[count, head])?;
            let raw_update = ctx.reshape(raw_update, &[1, count, head])?;
            updates = Some(ctx.slice_update(
                updates.unwrap(),
                raw_update,
                &[b_i, 0, 0],
                &[b_i + 1, count, head],
            )?);
        }
        let mut closed_stored_rows: Option<mlx::mlx_array> = None;
        if closed > 0 {
            let completed = slice(ctx, raw, &[0, 0], &[closed * ratio, head])?;
            let completed = ctx.astype(completed, F32)?;
            let completed = ctx.reshape(completed, &[closed, ratio, head])?;
            let pooled =
                ctx.emit(|res, st| unsafe { mlx::mlx_mean_axis(res, completed, 1, true, st) })?;
            let indices = (old_blocks..blocks).map(|p| p * ratio).collect::<Vec<_>>();
            let indices = i32_host_array(ctx, &indices);
            let rotated = normalize_rotate(ctx, pooled, k_norm, rope, indices, epsilon)?;
            let stored = ctx.astype(rotated, ctx.dtype_of(state))?;
            if skip_state_scatter {
                let stored_rows = ctx.reshape(stored, &[closed, head])?;
                for blk in old_blocks..blocks {
                    state_patch_rows.push(b * state_capacity as usize + blk as usize);
                }
                state_patch_chunks.append(stored_rows);
                closed_stored_rows = Some(stored_rows);
            } else {
                let stored = ctx.reshape(stored, &[1, closed, head])?;
                state = ctx.slice_update(
                    state,
                    stored,
                    &[b_i, old_blocks, 0],
                    &[b_i + 1, blocks, head],
                )?;
            }
            for block in 0..closed {
                let completion = (block + 1) * ratio - old_tail - 1;
                if completion >= count {
                    break;
                }
                let update = slice(ctx, rotated, &[block, 0, 0], &[block + 1, 1, head])?;
                let update = ctx.astype(update, ctx.dtype_of(key))?;
                updates = Some(ctx.slice_update(
                    updates.unwrap(),
                    update,
                    &[b_i, completion, 0],
                    &[b_i + 1, completion + 1, head],
                )?);
            }
        }
        let query_rows = slice(ctx, query, &[start, 0], &[end, heads * head])?;
        let query_rows = ctx.reshape(query_rows, &[rows, heads, head])?;
        let indices = (old..total).collect::<Vec<_>>();
        let indices = i32_host_array(ctx, &indices);
        let query_rows = normalize_rotate(ctx, query_rows, q_norm, rope, indices, epsilon)?;
        let keys = if let Some(stored_rows) = closed_stored_rows {
            if old_blocks == 0 {
                stored_rows
            } else {
                let prev = slice(ctx, state, &[b_i, 0, 0], &[b_i + 1, old_blocks, head])?;
                let prev = ctx.reshape(prev, &[old_blocks, head])?;
                concat2(ctx, prev, stored_rows, 0)?
            }
        } else {
            let keys = slice(ctx, state, &[b_i, 0, 0], &[b_i + 1, blocks, head])?;
            ctx.reshape(keys, &[blocks, head])?
        };
        let [indices, counts] = select(ctx, query_rows, keys, old, ratio, budget, scale)?;
        all_indices.append(indices);
        all_counts.append(counts);
    }
    if skip_state_scatter {
        let patches = if state_patch_rows.is_empty() {
            ctx.zeros(&[0, head], ctx.dtype_of(state))?
        } else {
            ctx.emit(|res, st| unsafe {
                mlx::mlx_concatenate_axis(res, state_patch_chunks.as_raw(), 0, st)
            })?
        };
        state = ctx.write_back_input_patches(
            &n.inputs[12],
            state,
            patches,
            &state_patch_rows,
            n.outputs.get(2),
        )?;
    }
    let indices = if tokens > 0 {
        ctx.emit(|res, st| unsafe { mlx::mlx_concatenate_axis(res, all_indices.as_raw(), 0, st) })?
    } else {
        ctx.zeros(&[0, budget + ratio - 1], I32)?
    };
    let counts = if tokens > 0 {
        ctx.emit(|res, st| unsafe { mlx::mlx_concatenate_axis(res, all_counts.as_raw(), 0, st) })?
    } else {
        ctx.zeros(&[0], I32)?
    };
    let lengths = i32_host_array(ctx, &out_lengths);
    let lengths = ctx.reshape(lengths, &[batch, 2])?;
    for (out, value) in [
        (0, indices),
        (1, counts),
        (2, state),
        (3, pending),
        (5, lengths),
    ] {
        ctx.bind(&n.outputs[out], value);
    }
    if let Some(update) = updates {
        ctx.bind(&n.outputs[6], update);
    }
    Ok(())
}

/// Determines whether fused QSA `PackedSparseAttentionIndexer` should emit selected indices in
/// descending-score order (`true`) or ascending-position order (`false`).
///
/// Ascending order is emitted only when:
/// - `ONNXRUNTIME_EP_MLX_SPARSE_INDEXER_ASCENDING` is not `"0"` (default enabled),
/// - the graph annotator marked `_ort_mlx_qsa_asc_order == 1` (indices feed only Qwen4
///   `SparsePagedAttention`), and
/// - the legacy descending-only `sparse_qwen4` path (`ORT_MLX_QWEN4_SPARSE_DIRECT != "0"` &&
///   `ORT_MLX_QWEN4_SPARSE_GQA8 == "0"`) is not active.
fn qsa_sort_descending(n: &NodeDesc) -> bool {
    let asc_enabled = std::env::var("ONNXRUNTIME_EP_MLX_SPARSE_INDEXER_ASCENDING")
        .map(|v| v != "0")
        .unwrap_or(true);
    let direct_enabled = std::env::var("ORT_MLX_QWEN4_SPARSE_DIRECT")
        .map(|v| v != "0")
        .unwrap_or(true);
    let gqa8_disabled = std::env::var("ORT_MLX_QWEN4_SPARSE_GQA8").is_ok_and(|v| v == "0");
    !asc_enabled
        || n.ints.get("_ort_mlx_qsa_asc_order").copied().unwrap_or(0) == 0
        || (direct_enabled && gqa8_disabled)
}

pub(super) fn register(registry: &mut OpRegistry) {
    registry.register_eager(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Unknown,
            domain: "com.microsoft",
            op_type: "PackedSparseAttentionIndexer",
            min_opset: K_ANY_OPSET,
            max_opset: K_ANY_OPSET,
            handler: indexer,
            claim,
        },
        "QSA selection reads packed sequence and fixed-state lengths",
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::OsString;
    use std::sync::{Mutex, MutexGuard};

    struct EnvGuard {
        _lock: MutexGuard<'static, ()>,
        saved: Vec<(&'static str, Option<OsString>)>,
    }

    impl EnvGuard {
        fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
            static ENV_LOCK: Mutex<()> = Mutex::new(());
            let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mut saved = Vec::with_capacity(vars.len());
            for &(k, v) in vars {
                saved.push((k, std::env::var_os(k)));
                match v {
                    Some(val) => unsafe { std::env::set_var(k, val) },
                    None => unsafe { std::env::remove_var(k) },
                }
            }
            Self { _lock: lock, saved }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (k, old) in self.saved.drain(..).rev() {
                match old {
                    Some(val) => unsafe { std::env::set_var(k, val) },
                    None => unsafe { std::env::remove_var(k) },
                }
            }
        }
    }

    fn make_qsa_node(asc_attr: Option<i64>) -> NodeDesc {
        let mut ints = HashMap::new();
        if let Some(v) = asc_attr {
            ints.insert("_ort_mlx_qsa_asc_order".to_string(), v);
        }
        NodeDesc {
            node_id: 0,
            name: "qsa".to_string(),
            op_type: "PackedSparseAttentionIndexer".to_string(),
            domain: "com.microsoft".to_string(),
            since_version: 1,
            compile_shape_safety: crate::registry::CompileShapeSafety::Shapeless,
            ints,
            floats: HashMap::new(),
            int_arrays: HashMap::new(),
            float_arrays: HashMap::new(),
            strings: HashMap::new(),
            string_arrays: HashMap::new(),
            tensors: HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            subgraphs: Vec::new(),
            qdq: None,
            lut4: None,
            packed_weight: None,
            gdn_updates_cols: None,
        }
    }

    #[test]
    fn qsa_ascending_order_toggle_respects_env_and_fallback_flags() {
        let annotated = make_qsa_node(Some(1));
        let unannotated = make_qsa_node(None);

        // Default: annotated node emits ascending order; unannotated emits descending order.
        {
            let _g = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_SPARSE_INDEXER_ASCENDING", None),
                ("ORT_MLX_QWEN4_SPARSE_DIRECT", None),
                ("ORT_MLX_QWEN4_SPARSE_GQA8", None),
            ]);
            assert!(!qsa_sort_descending(&annotated));
            assert!(qsa_sort_descending(&unannotated));
        }

        // Independent toggle ONNXRUNTIME_EP_MLX_SPARSE_INDEXER_ASCENDING=0 forces descending.
        {
            let _g = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_SPARSE_INDEXER_ASCENDING", Some("0")),
                ("ORT_MLX_QWEN4_SPARSE_DIRECT", None),
                ("ORT_MLX_QWEN4_SPARSE_GQA8", None),
            ]);
            assert!(qsa_sort_descending(&annotated));
        }

        // Disabling direct sparse path hits order-invariant gathered/dense fallbacks, so
        // ascending order remains enabled unless explicitly disabled.
        {
            let _g = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_SPARSE_INDEXER_ASCENDING", None),
                ("ORT_MLX_QWEN4_SPARSE_DIRECT", Some("0")),
                ("ORT_MLX_QWEN4_SPARSE_GQA8", None),
            ]);
            assert!(!qsa_sort_descending(&annotated));
        }

        // Legacy sparse_qwen4 path (DIRECT != 0 && GQA8 == 0) still forces descending order.
        {
            let _g = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_SPARSE_INDEXER_ASCENDING", None),
                ("ORT_MLX_QWEN4_SPARSE_DIRECT", Some("1")),
                ("ORT_MLX_QWEN4_SPARSE_GQA8", Some("0")),
            ]);
            assert!(qsa_sort_descending(&annotated));
        }
    }
}
