# Integration and decoder tuning

For the Python install and basic session example, see the [README](../README.md).

## ONNX Runtime compatibility

Package versions follow `0.<ORT_API_VERSION>.<patch>`. The minor version identifies
the target C ABI, not the ONNX model opset.

| Package series | Minimum ONNX Runtime | Target `ORT_API_VERSION` |
|---|---|---|
| `0.31.x` | 1.31 | 31 |
| `0.29.x` (earlier releases) | 1.29 | 29 |

Version `0.31.0` targets the C ABI from
[ONNX Runtime 1.31.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.31.0).
CI and release builds use 1.31 headers and runtime. Registration rejects runtimes
that cannot provide API 31. Newer runtimes must retain that API and expose the
plugin registration interface.

## Python helpers

`onnxruntime_ep_mlx` exposes `library_path()`, `ep_name()`, `version()`, and
`append_to_session_options(so)`. The latter requires an ONNX Runtime build with
`SessionOptions.add_provider`; the explicit `providers=[...]` pattern in the
README is preferred.

## C / C++ and other native hosts

Load `libonnxruntime_mlx_ep.dylib` through ORT's plugin-EP API:

1. Register the dylib with `OrtApi::RegisterExecutionProviderLibrary`.
2. Find its `OrtEpDevice` through `OrtApi::GetEpDevices`.
3. Pass the device to `OrtApi::SessionOptionsAppendExecutionProvider_V2`.

The device's `EpDevice_EpName` is `MLXExecutionProvider`. The V2 API takes
devices, not provider-name strings. Python installations can locate the bundled
dylib with `onnxruntime_ep_mlx.library_path()`; for a standalone build, see
[building](BUILDING.md).

For Rust hosts using **onnx-genai**, set `ONNX_GENAI_EP=metal` and
`ONNX_GENAI_METAL_EP_LIB=/abs/path/libonnxruntime_mlx_ep.dylib`.

## Large-decoder partition metadata

The EP infers residual layer boundaries from graph topology for decoders of
about 24 layers or larger. Exporters can make the boundaries explicit with the
ONNX custom metadata key `onnxruntime_ep_mlx.layer_boundary_outputs`. Its value
is a JSON array of residual output tensor names, one per transformer layer:

```python
import json
import onnx

model = onnx.load("decoder/model.onnx", load_external_data=False)
entry = model.metadata_props.add()
entry.key = "onnxruntime_ep_mlx.layer_boundary_outputs"
entry.value = json.dumps(["layer.0.output", "layer.1.output", "layer.2.output"])
onnx.save(model, "decoder/model.onnx")
```

Metadata takes precedence over inference and does not rely on node names.
For non-streaming decoders with at least 23 layers, the EP chooses groups of 4-8
layers, targeting about seven partitions, and keeps trailing post-layer nodes
(such as the final `RMSNorm` and `lm_head`) inside the last partition rather
than splitting off a tiny tail partition when the boundary count is a multiple
of the group size. When mid-partition `QMoE` streaming is guaranteed for an
eager cluster after plan-time fusion (`ONNXRUNTIME_EP_MLX_STREAM_QMOE_EVERY`,
default `20`, strictly more than `N` `QMoE` nodes in the cluster), automatic
layer partitioning is skipped for that cluster so eager execution stays in one
partition without ORT host synchronization barriers. Override the group size
explicitly with `ONNXRUNTIME_EP_MLX_LAYER_PARTITIONS=<layers>`; use `0` or
`off` to disable partitioning.

For fully claimed decoders with at least eight singleton-padded
`GroupQueryAttention` nodes and no other eager boundaries, the EP also compares
normal and all-eager convex grouping. If the normal graph has at least 64
fragments and eager grouping reduces that count by at least fourfold, it
chooses eager grouping before the layer cuts. FP64, mixed vision/quantized,
packed-SSM and specialized Q8 Whisper graphs are excluded.

Shared-buffer `GroupQueryAttention` caches (`past_present_share_buffer`, as
GenAI uses with `max_length`) attend over only the valid prefix of each
fixed-capacity K/V buffer and write back only new rows, so decode cost follows
the live context rather than the buffer capacity. Because MLX reuses a cached
buffer only within two pages of a request, compiled decode clears the
process-wide MLX buffer cache each time the prefix grows by 32 KiB per K/V
buffer, releasing stranded smaller transients. A page-aligned buffer seen at
the same address on consecutive decode tokens is registered with Metal once and
sliced per token. Each run first drops registrations whose pages no longer back
their address, so a freed cache stays pinned only until the session's next run
or release. Set `ONNXRUNTIME_EP_MLX_NO_KV_PREFIX=1` to pass full-capacity buffers.
On GPU, compiled single-token decode (head size a multiple of 32 up to 256)
attends over the past view and the new row with an EP-local Metal kernel
(`rust/src/decode_attention.cpp`, FP32 accumulation) instead of concatenating
the prefix each token; set `ONNXRUNTIME_EP_MLX_NO_DECODE_ATTENTION=1` to use
concatenation and MLX SDPA.

On Apple Silicon GPUs with Metal 4.0 NAX support, INT8 paged attention uses the
single-pass FP16-probability NAX fast path by default (with per-row prescale
and post-PV underflow/cancellation guards that fall back to the exact
double-float overlay when needed). Disable it per session with
`ep.mlx.int8_nax_fast=0` (session config takes precedence over the environment)
or process-wide with `ONNXRUNTIME_EP_MLX_INT8_NAX_FAST=0` to use the
compensated NAX kernels instead.

## Compilation and precision

Supported ONNX regions become MLX graphs with reusable compiled closures;
unsupported regions remain on ORT CPU. Dynamic shapes use shape-keyed
compilation where required. Eligible autoregressive decode uses shapeless
capture so growing KV length does not retrace. See
[compiled capture](COMPILED_CAPTURE.md) for eligibility and invariants, and the
[operator guide](OP_ARCHITECTURE.md) for control-flow restrictions.

Eligible BF16 INT4/INT8 prefill matmuls (block size 32/64/128, at least 32 rows)
use stock MLX's FP16 compute path by default. Set
`ONNXRUNTIME_EP_MLX_BF16_QMM_FP16=0` to disable it.

Eligible constant `MatMulNBits` blocks of size 256 or larger use native MLX
dequantization followed by dense matmul; on GPU, up to eight activation rows
instead use an exact compressed GEMV that never materializes the weight. Set
`ONNXRUNTIME_EP_MLX_NO_EXACT_QGEMV=1` to force the dense matmul, or
`ONNXRUNTIME_EP_MLX_NO_LARGE_BLOCK_DEQUANT=1` to compare the original path;
eligibility and precision guards are described in the
[operator guide](OP_ARCHITECTURE.md#31-quantized-matmul).

Use [tracing](../examples/traces/README.md) to diagnose fallback, fragmentation,
and compilation. Outputs are not bit-identical to ORT CPU; validate accuracy
and latency for your model, including long generations.

## Qwen4 QMoE execution controls

For the Qwen4 `com.microsoft::QMoE` geometry (`E=256`, `H=2048`, `I=512`, `k=8`,
4-bit `block_size=32`, FP16 SwiGLU without biases), the EP supports the
following runtime environment variables:

| Variable | Default | Behavior |
|---|---|---|
| `ORT_MLX_QWEN4_NAX_QMOE` | Enabled (`!= "0"`) on Metal 4.0 NAX GPUs | Uses the fused Metal 4.0 NAX QMoE kernel. Disabled automatically when `ORT_MLX_QWEN4_SCOPED_QMOE=1`. Set to `0` to fall back to generic gather-QMM. |
| `ONNXRUNTIME_EP_MLX_NAX_PRESCALE` | Enabled (`!= "0"`) | Enables error-bounded NAX FP16 weight prescaling (`half((q - 8) * s)`) when both the weight and FP16 scale tensors are immutable constant initializers with `|s| <= 1.0`. Caches a per-row Higham weight-rounding and FP32 accumulation certificate `c_w` in `Class::Weights` and selectively recomputes any output lane via exact per-group FP32 post-scaling before lossy casts or nonlinearities whenever `c_w * ||a||_2` can cross the FP16 finite/`+/-Inf` boundary, exceed `0.0625 + 0.02 * |v|`, or involve non-finite inputs. Mutable/unowned weights or scales and `|s| > 1.0` stay on exact FP32 post-scaling. Disable per session with `ep.mlx.nax_prescale=0` (session config takes precedence over the environment) or process-wide with `ONNXRUNTIME_EP_MLX_NAX_PRESCALE=0`. |
| `ORT_MLX_QMOE_SMALLM` | Disabled (`"0"`); set to `"1"` to enable for `1 <= T <= 8` | When set to `"1"` while `ORT_MLX_QWEN4_NAX_QMOE` is active, uses the small-`M` cooperative NAX QMoE path instead of the default tiled (`bm=8/16/32`) NAX path. |
| `ORT_MLX_QWEN4_SCOPED_QMOE` | Disabled (`"0"`) | Resolves large external-data expert weight banks as per-run scoped mapped views instead of retaining them across runs. Disables `ORT_MLX_QWEN4_NAX_QMOE`. |
| `ORT_MLX_QWEN4_NARROW_QMOE` | Disabled (`"0"`) | On the non-NAX FP16 gather path (`block_size=32`, 4-bit), uses the dedicated narrow QMoE Metal kernel for small token counts (`1 <= T <= 64`). |
| `ORT_MLX_QWEN4_TOP8_ROUTER` | Disabled (`"0"`) | On the non-NAX gather path (`E=256`, `k=8`, `1 <= T <= 8`), replaces generic iterative top-k routing with the fused top-8 Metal router kernel. |
| `ORT_MLX_QWEN4_GROUPED_QMOE` | Disabled (`"0"`) | On the non-NAX gather path, sorts tokens by expert for grouped `mlx_gather_qmm` dispatch when `T` is between `128` and `512` (inclusive). |
| `ORT_MLX_QWEN4_WIDE_GROUPED` | Disabled (`"0"`) | Raises the upper token cap for `ORT_MLX_QWEN4_GROUPED_QMOE=1` from `512` to `1024`. |

## Qwen4 sparse and paged attention controls

For the Qwen4 `SparsePagedAttention` (`num_heads=16`, `kv_num_heads=2`,
`head_dim=256`, `block_size=256`, FP16), `PackedSparseAttentionIndexer` (QSA
with `heads=4`, `head_dim=128`, `compress_ratio=4`, `rotary_dim=64`, FP16), and
GQA-4 draft `PagedAttention` (`head_dim=128`) paths, the EP supports:

| Variable | Default | Behavior |
|---|---|---|
| `ORT_MLX_QWEN4_SPARSE_DIRECT` | Enabled (`!= "0"`) | Enables direct paged-KV Metal kernels for Qwen4 `SparsePagedAttention` (`1 <= nq <= 16`, or `nq > 16` when `total > 4096` or `ORT_MLX_QWEN4_SPARSE_PREFILL=1`). Set to `0` to fall back to the generic composite path. |
| `ORT_MLX_QWEN4_SPARSE_GQA8` | Enabled (`!= "0"`) on Metal 4.0 NAX GPUs | Selects the fused GQA-8 `head_dim=256` `SparsePagedAttention` Metal kernel when `ORT_MLX_QWEN4_SPARSE_DIRECT` is active. Set to `0` to use the `capacity=2051` (`1 <= nq <= 8`, `total <= 8192`) `sparse_qwen4` path or generic fallback. |
| `ORT_MLX_QWEN4_SPARSE_PREFILL` | Disabled (`"0"`) | Enables direct Qwen4 `SparsePagedAttention` on prefill (`nq > 16`) even when `total <= 4096`. |
| `ORT_MLX_QWEN4_SPARSE_FUSED` | Disabled (`"0"`) | When using the non-GQA-8 `sparse_qwen4` path (`capacity=2051`), selects the single-pass fused kernel instead of the two-pass partitioned kernel. |
| `ORT_MLX_QWEN4_FUSED_QSA` | Enabled (`!= "0"`) on Metal 4.0 NAX GPUs | Uses the fused Metal QSA `PackedSparseAttentionIndexer` kernel. Set to `0` to fall back to the composite MLX path. |
| `ONNXRUNTIME_EP_MLX_SPARSE_INDEXER_ASCENDING` | Enabled (`!= "0"`) | Emits selected token indices in ascending position order when `PackedSparseAttentionIndexer` feeds only Qwen4 `SparsePagedAttention`. Set to `0` to force descending-score order. |
| `ORT_MLX_PAGED_GQA4_D128` | Enabled (`!= "0"`) | Enables the fused Metal GQA-4/8 `head_dim=128` `PagedAttention` decode kernel for `5..=8` queries on all GPUs (`4..=8` on Metal 4.0 NAX GPUs). Set to `0` to fall back to the generic vector kernel. |

## Qwen4 graph fusion controls

On Metal 4.0 NAX GPUs, the EP runs pattern-matching graph fusions for Qwen4
mHC, SwiGLU/SigmoidMul, and MoE blocks. These can be controlled via:

| Variable | Default | Behavior |
|---|---|---|
| `ORT_MLX_FUSE_QWEN4_MHC` | Enabled (`!= "0"`) on Metal 4.0 NAX GPUs | Master toggle for Qwen4 mHC, Split-SwiGLU, SigmoidMul, DFlash2 DynConv, `Qwen4MhcPre`, and `Qwen4MoeBlock` graph fusions. Set to `0` to disable all Qwen4 fusions. |
| `ORT_MLX_FUSE_MHC_PRE` | Enabled (`!= "0"`) when `ORT_MLX_FUSE_QWEN4_MHC` is active | Enables super-fusing the mHC pre-mix subgraphs into `Qwen4MhcPre` (dispatches fused NAX kernel for `M <= 16`, MLX fallback for `M > 16`). |
| `ORT_MLX_FUSE_MOE_BLOCK` | Enabled (`!= "0"`) when `ORT_MLX_FUSE_QWEN4_MHC` and `ORT_MLX_QWEN4_NAX_QMOE` are active and `ORT_MLX_QWEN4_SCOPED_QMOE != "1"` | Enables super-fusing the shared expert, router, `QMoE`, and mHC inject(+norm) subgraph into `Qwen4MoeBlock` / `Qwen4MoeBlockAndNorm`. |
