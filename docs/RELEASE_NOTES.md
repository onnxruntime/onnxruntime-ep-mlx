# Release notes

## 0.31.2

Prepared from the changes since `v0.31.1`. The package remains on `0.31.x`
because its minor version identifies ONNX Runtime C ABI 31, not the feature
count or ONNX model opset. Requirements remain ONNX Runtime 1.31+, macOS 14+,
Apple Silicon and Python 3.11+.

### Inference and decoder changes

- Broader quantized inference coverage, FP8 dequantization/product fusion and
  guarded integer and packed-weight kernels. Opset-29 handlers target unreleased
  ONNX-main schemas; ORT 1.31 cannot load those new schemas. See the
  [operator guide](OP_ARCHITECTURE.md#opset-29-onnx-main-unreleased) for tested
  contracts and remaining gaps.
- Singleton-padded GQA lengths and shapeless decoder compilation, valid-prefix
  shared-buffer attention, persistent Metal KV wraps and fused single-token
  attention avoid processing or copying unused cache capacity.
- Read-only external initializer mappings reduce private weight copies while
  preserving backing-storage ownership. Replace data files by rename, never by
  truncating or rewriting a file used by a live session.
- Exact compressed GEMV handles eligible large quantization blocks without
  materializing dense weights during decode. Large-block prefill still uses
  dense dequantization, with a startup-time and memory tradeoff.
- Operator tests fail on MLX EP errors instead of silently retrying on CPU.
  The opt-in decoder matrix records matched tokens, latency and memory.
- Native decode/GEMV primitive indexes now hold weak references, releasing
  wrappers when their last owning graph is destroyed instead of retaining one
  entry per stream and kernel signature for the lifetime of the process.

### Removed experimental controls

These environment variables are no longer read; remove them from launch
scripts. Their former default behavior is now unconditional, subject to the
same geometry, numerical and lifetime guards:

| Removed variable | Current behavior |
|---|---|
| `ONNXRUNTIME_EP_MLX_GPU_SHAPE_OPS` | Eager shape-derived integer work stays on CPU; live payloads and compiled traces retain their execution stream. |
| `ONNXRUNTIME_EP_MLX_OWN_SMALL_INPUTS` | CPU inputs up to 4096 bytes use owned storage; larger borrowed inputs still synchronize. |
| `ONNXRUNTIME_EP_MLX_NO_PADDED_GQA` | Valid singleton-padded GQA lengths are supported and checked each run. |
| `ONNXRUNTIME_EP_MLX_NO_LARGE_MATMUL_INTEGER` | Eligible large integer products are claimed within the exact int32 accumulation bound. |
| `ONNXRUNTIME_EP_MLX_NO_MATMUL_INTEGER_METAL` | Small eligible products use Metal; larger or unsupported forms retain exact composed execution. |
| `ONNXRUNTIME_EP_MLX_PACK_FROZEN_VIEWS` | Proven immutable precision/layout views are cached; runtime inputs remain live. |
| `ONNXRUNTIME_EP_MLX_LUT4_GEMM` | Lookup-4 dispatch chooses decoded GEMM for large products and fused lookup for small products. |
| `ONNXRUNTIME_EP_MLX_NO_SHARED_QUANT_VIEWS` | Quantized views follow the existing `ONNXRUNTIME_EP_MLX_NO_SHARED_INITIALIZERS` control. |

Stale instructions and benchmark checks for the already-unimplemented
`ONNXRUNTIME_EP_MLX_TRACE_FINE` variable have also been removed. Use JSON
tracing and Xcode GPU capture instead.

Compilation controls, fusion diagnostics, precision choices, memory budgets and
opt-in public device tensors retain their documented behavior. Disabling
compilation does not disable normal unsupported-node CPU placement. Sessions
remain thread-affine; physical GPU qualification is limited and floating-point
outputs are not bit-identical across providers.

This prepares the version only; it does not publish packages or create a release.
