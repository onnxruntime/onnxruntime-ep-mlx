# ONNX Runtime MLX Execution Provider — Design

**Status:** Final Rust post-pivot architecture
**Date:** 2026-07-13
**Repo:** `onnxruntime-mlx`
**Runtime sibling:** `onnx-genai`

---

## 0. TL;DR

`onnxruntime-mlx` is an out-of-tree ONNX Runtime plugin Execution Provider for Apple Silicon. It is loaded by a stock ORT build through the plugin-EP C ABI and shipped as:

- Cargo crate: `rust/` (`cdylib`)
- Dylib: `rust/target/release/libonnxruntime_mlx_ep.dylib`
- Vendor string: `onnxruntime-mlx`
- Registered EP/device name: **`MLXExecutionProvider`**

The registered EP name is **`MLXExecutionProvider`**. The Rust library exports the ORT plugin factory entry point and does not require an ORT fork or an ORT library link.

The EP no longer runs hand-written Metal compute kernels. It claims only ONNX nodes it can translate to MLX, fuses claimed regions, compiles each fused region into an MLX plan, and runs the plan through `mlx-c`. MLX is the **sole compute path** for both prefill and decode. Unsupported or deliberately unclaimed ONNX nodes remain on ORT's CPU EP.

The pivot promotes the Phase-0 MLX path to the default architecture: MLX was Pareto-dominant versus the hand kernels, with decode never slower, prefill substantially faster, coherent output, and stable memory. See [`docs/MLX_EVALUATION.md`](./MLX_EVALUATION.md) for the Phase-0 data.

---

## 1. Motivation and goals

### 1.1 Why MLX is the architecture

The original project tried to close the Apple Silicon performance gap with custom `.metal` kernels for int4 matmul, attention, normalization, softmax, RoPE, elementwise, data movement, and quantized gather. Phase-0 then evaluated an MLX-native path and found it better on the axes that matter for the target decoder workload:

- Decode: **1.02–1.09×** versus the hand-kernel path, never slower.
- Prefill: **2.5–3×** faster than the hand-kernel path.
- Correctness/coherence: stable, coherent generations.
- Memory: allocator memory stayed flat across bounded cycles.

Post-pivot verification on Qwen2.5-0.5B (`qwen2.5-0.5b-cpu-recipe`, M1 Max, warm) showed:

- Rust release build green.
- Python op tests green through `MLXExecutionProvider`.
- E2E prompt emits: `The capital of France is Paris`.
- Token stream matches ORT CPU for the first 14 tokens, then exhibits the known fp32 decode drift accepted by the team.
- Prefill/TTFT: 26-token prompt about **15 ms** on `MLXExecutionProvider` versus **33 ms** on CPU (~2.2×).
- Prefill/TTFT: 512-token prompt about **165 ms** on `MLXExecutionProvider` versus **575 ms** on CPU (~3.3–3.5×).
- Warm decode: about **122–148 tok/s** at short context.
- Leak stress: Rust RAII teardown remains at 0 leaks in ad hoc macOS `leaks` runs.

### 1.2 Goals

1. **MLX-native execution for fused subgraphs.** Translate supported ONNX hot paths into MLX and evaluate at the subgraph boundary.
2. **Zero ORT fork.** Remain an out-of-tree plugin EP loaded by ORT's public plugin-EP C ABI.
3. **Compatibility with `onnx-genai`.** Keep the runtime-facing EP name `MLXExecutionProvider` while shipping the MLX plugin artifact.
4. **Deliberate CPU fallback.** Claim only ops whose exact dtype/attribute/layout contract is implemented by the MLX translator.
5. **Stable KV-cache handoff.** Preserve the ORT context output / KV-cache contract across prefill and decode.
6. **Coherent output before performance claims.** Keep the accepted fp32 drift bounded and documented.

### 1.3 Non-goals

- General ONNX opset completeness.
- A hand-written Metal kernel fallback.
- A build mode without MLX.
- Reintroducing the removed hand-kernel registry scaffold or dtype/MSL specialization layer.
- Training or non-Apple GPU support.

---

## 2. Plugin-EP integration architecture

### 2.1 Public ORT plugin-EP ABI

ORT exposes a public C ABI for registering an out-of-tree EP as a shared library. The Rust library exports the two plugin entry points ORT loads with `dlsym`:

```c
OrtStatus* CreateEpFactories(const char* registered_name,
                             const OrtApiBase* ort_api_base,
                             const OrtLogger* default_logger,
                             OrtEpFactory** factories,
                             size_t max_factories,
                             size_t* num_factories);

OrtStatus* ReleaseEpFactory(OrtEpFactory* factory);
```

`rust/src/lib.rs` implements `CreateEpFactories` and hands ORT a Rust-owned factory. `rust/src/factory.rs` fills the `OrtEpFactory` vtable, advertises an Apple GPU device when ORT presents one, and creates the per-session EP. Ownership crossing the C boundary uses `Box::into_raw` and `Box::from_raw`.

The EP continues to use this ABI; no ORT fork, ORT rebuild, or `libonnxruntime` link is required. ORT is reached through the function-pointer table passed to `CreateEpFactories`.

### 2.2 EP identity and compatibility

| Field | Current value | Notes |
|---|---|---|
| Repository | `onnxruntime-mlx` | Formerly `onnxruntime-mps`. |
| Vendor string | `onnxruntime-mlx` | Returned by the Rust factory. |
| Cargo crate | `rust/` | Builds the plugin as a Rust `cdylib`. |
| Dylib | `rust/target/release/libonnxruntime_mlx_ep.dylib` | Plugin artifact loaded by ORT at runtime. |
| Registered EP name | **`MLXExecutionProvider`** | Name passed to and returned by the factory/EP. |

Do not rename the registered EP/device name unless `onnx-genai` changes its binding contract.

### 2.3 Runtime objects and responsibilities

| Object / file | Responsibility |
|---|---|
| `rust/src/lib.rs` | Exports `CreateEpFactories` / `ReleaseEpFactory` for ORT's plugin loader. |
| `rust/src/factory.rs` | Implements the `OrtEpFactory` vtable, device selection, EP creation/release, allocator/data-transfer stubs, and C-boundary ownership. |
| `ep.rs` under `rust/src/` | Owns `GetCapability`, claim/fuse decisions, convex clustering, `Compile`, and `OrtNodeComputeInfo` lifetimes. During `Compile`, it builds the ONNX→MLX node-descriptor plan for each claimed subgraph. |
| `rust/src/engine.rs` | Owns `NodeDesc`, `Plan`, `TranslationContext`, MLX graph construction/execution, boundary eval, and copy-out. |
| `rust/src/registry.rs` | Process-wide `OnceLock` registry mapping `(domain, op_type, [min_opset, max_opset])` to `{handler, claim}` plus the `NodeView` claim-time wrapper and shared claim helpers. |
| `rust/src/mlx.rs` | Safe RAII layer over raw `mlx-c` bindings: `Stream`, `Array`, and `VectorArray` wrappers with `Drop`. |
| `rust/src/sys.rs` | Raw bindgen output for ORT plugin-EP C ABI and `mlx-c`. |
| `rust/src/ops/*.rs` | Per-family ONNX→MLX handlers, claim predicates, and registration. |
| ORT allocator / data transfer | I/O stays on ORT's CPU/unified-memory allocator. The Rust EP advertises no separate device allocator; copy-out is one unified-memory memcpy at the fused boundary. |

There is no separate Metal allocator bridge module in the Rust EP. MLX arrays are managed by `rust/src/mlx.rs`, and tensor I/O remains on unified memory.

### 2.4 Claim → fuse → compile → run

The EP is compile-based at the fused subgraph boundary:

1. **Claim.** `ep.rs` under `rust/src/` asks the registry whether each ONNX node is claimable. Claim predicates inspect the concrete node through `NodeView` and accept only the exact ops, domains, dtypes, attributes, and input forms listed in §3.
2. **Fuse.** `ep.rs` under `rust/src/` groups supported nodes into maximal convex connected clusters before asking ORT to fuse them. Unclaimed nodes remain assigned to CPU.
3. **Compile.** `ep.rs` under `rust/src/` converts the ONNX nodes in each fused partition into a compact MLX-oriented `Plan` made of `NodeDesc` records. Constants and live initializers are described and cached by the plan rather than repeatedly repacked.
4. **Run.** `rust/src/engine.rs` materializes/runs the MLX graph through `mlx-c`, dispatching every node through `rust/src/registry.rs`, evaluates once at the subgraph boundary, and writes outputs back to the ORT tensors expected by the session.

The boundary is intentionally coarse: instead of ORT driving many tiny custom kernels, the EP gives MLX the fused region and performs **one `mlx_eval` at the subgraph boundary**.

### 2.5 CPU fallback and partitioning contract

The claim set is a subset of the MLX translator's implemented set. If an op is not in the table below, or if its dtype/attributes/input form do not match the listed contract, the EP does **not** claim it. ORT then runs it on the CPU EP and inserts any required partition copies.

This is a correctness feature, not a gap: unsupported graph pieces degrade to CPU instead of failing or taking an unimplemented path.

### 2.6 KV cache and IoBinding

The runtime-owned KV cache and ORT context-output design remain central:

- The GQA translator writes present K/V back to the same ORT context outputs used by the runtime.
- The layout is `[B, kv_heads, total_seq, head]` in the native floating dtype.
- Prefill and decode share the same layout and position convention, so the prefill→decode handoff is continuous.
- Tensor I/O stays on unified memory. The Rust EP performs a single boundary memcpy from evaluated MLX arrays into ORT outputs and has no separate Metal allocator subsystem.

---

## 3. ONNX ops translated to MLX

The EP claims only the following ONNX op forms. All other ops remain on CPU.

| ONNX op | Domain | Claimed form | MLX target(s) | Notes |
|---|---|---|---|---|
| **MatMulNBits** | `com.microsoft` | 2/4/8-bit raw packed weights, power-of-two blocks ≥16, fp32/fp16/bf16 | quantized matmul or dequantize + matmul | See the [operator guide](OP_ARCHITECTURE.md#31-quantized-matmul) for dispatch and fallbacks. |
| **GroupQueryAttention** | `com.microsoft` | Separate/packed QKV; optional paired past caches, rotary caches, bias and Q/K norm; matching `fp32`/`fp16`/`bf16`; live `int32` sequence lengths; causal/bidirectional and local/sliding forms | `mlx_fast_scaled_dot_product_attention` + exact cache-based RoPE | Ragged entries use their own cache-write offsets and rotary positions. Single-batch causal decoder forms retain compiled replay; other supported geometry is eager. |
| **RMSNormalization** | `ai.onnx` | `axis=-1`, `fp32`/`fp16`/`bf16` | `mlx_fast_rms_norm` | Gamma is cached from live context data on first run. |
| **SkipSimplifiedLayerNormalization** | `com.microsoft` | supported floating input/skip/gamma | skip-add + `mlx_fast_rms_norm` | Preserves the residual+RMS behavior expected by decoder graphs. |
| **GatherBlockQuantized** | `com.microsoft` | Packed uint8 2/4/8-bit data of rank ≥2, `gather_axis=0`, last-axis quantization, default or packed `zero_points` | gather + block dequant | Default zero point is `2^(bits-1)`. Other axes, dynamic data shapes, and int4/uint4/FP8/FP4 data fall back to CPU. |
| **Softmax** | `ai.onnx` | last-axis, supported floating dtype | `mlx_softmax` | Standalone softmax; attention-internal softmax is handled by MLX fast attention. |
| **Add** | `ai.onnx` | supported floating dtype | MLX elementwise add | Claimed only for supported floating dtypes. |
| **Mul** | `ai.onnx` | supported floating dtype | MLX elementwise multiply | Claimed only for supported floating dtypes. |
| **Sub** | `ai.onnx` | supported floating dtype and `int64` | MLX elementwise subtract | `int64` is kept for position/bookkeeping forms the translator handles. |
| **Sigmoid** | `ai.onnx` | supported floating dtype | MLX elementwise sigmoid | No standalone SiLU/Swish claim. |
| **Cast** | `ai.onnx` | supported float↔float, `int64`→`int32` | MLX cast | Other casts remain on CPU. |

### 3.1 Formerly claimed ops now left on CPU

The hand-kernel era claimed or planned several ops that the current MLX translator does **not** translate. These are no longer claimed and run on ORT CPU unless/until an MLX translation is added:

- `Div`
- `SiLU`
- `Swish`
- `Gelu`
- `Reshape`
- `Transpose`
- `Concat`

Both in-op and standalone `RotaryEmbedding` consume the supplied cos/sin values exactly, including
scaled/nonlinear caches and one-row caches. Offset, explicit-position and per-position-cache forms
use the same rotation semantics; no cache-frequency reconstruction is assumed.

Contrib GQA score composition uses FP32 accumulation: scale QK, apply `softcap`, then
add bias and visibility masks. `qk_output=1` returns capped, biased scores with invisible
columns zeroed; mode 2 returns key probabilities after softmax, including any sink in the
denominator. Both have shape `[B,Hq,S,total_sequence_length]`; ragged tail columns are
zero-filled. Sliding-cache QK diagnostics remain unsupported because the absolute-position
output contract is distinct from resident-cache geometry. `smooth_softmax=1` supplies a
zero sink logit unless an explicit per-head `head_sink` overrides it, including when the
flag is zero. Sinks never contribute values.

GQA custom rotary IDs follow the pinned ORT 1.31 CPU contract: when query length equals
`total_sequence_length`, only the first ID supplies a contiguous offset; later calls use
the first `B*S` flattened IDs. Used positions are bounds-checked on every call before
narrowing. Empty new K/V are supported only with paired, non-sliding past caches: Q can
still rotate, but existing K/V are neither rotated nor appended, and the full cache
(including unused capacity) is preserved. Arbitrary unequal positive Q/KV lengths are
not a GQA cross-attention contract.

Sliding-cache bias retains its absolute `total_sequence_length` final axis. Resident or
staged attention gathers columns starting at the resident absolute origin, not column
zero. Multi-token staging, capacity slack and ragged members use their own origins.
Each sliding member's live total must cover the query step; ordinary first-prompt
right-padding is not a valid sliding-cache input.
As in ORT, a rollback crossing a compaction boundary requires caller-rematerialized cache
rows; the operator cannot recover evicted history. These forms are claimed eager without
changing the ordinary compiled decoder guards. Sliding QK diagnostics and additional
paged LATENT contracts remain separate limitations.

`PagedAttention` supports SEPARATE packed QKV as contiguous Q, K and V sections in input 0
with inputs 1/2 absent. LATENT retains its separate key contract. Its `softcap` precedes
masking and sinks, using FP32 accumulation and activation-dtype output/cache storage.
Positive `local_window_size=W` keeps keys at positions `key >= query-W+1`; causal mode
also imposes `key <= query`, while bidirectional mode has no right bound. The pinned
ORT v1.31.0 CUDA implementation passes `W-1` to FlashAttention; this is not a symmetric
window. These composed forms remain eager and do not change ordinary compiled GQA.

GQA and SEPARATE PagedAttention also accept INT8 caches and signed INT4 caches packed
into UINT8. Activation and Y types stay floating; present caches retain their input
dtype, packed width and untouched bytes. INT4 stores `q_even+8` in the low nibble and
`q_odd+8` in the high nibble (zero byte `0x88`), not two's complement or affine weights.
FP32 scales remain live: PER_TENSOR has one element; PER_CHANNEL has one scale per
logical KV head/channel, reshaped from the pinned source's flattened scale contract.
Paged scales must additionally end in `head_size`. Each K/V side may select its own
granularity. Quantization happens after Q/K normalization and rotary, before attention.
The attention math consumes decoded integer values, never unquantized appended rows.

These paths follow ORT v1.31.0 (`402979ac1bef89dcd55add41eaa7277c407599eb`):
MLAS `qkv_quant.cpp` uses FP32 `x * (1/scale)` for GQA, treating a zero scale's
reciprocal as 1; CUDA `paged_attention_impl.cu` uses FP32 `x/scale`, mapping zero scale
to zero. Both round ties to even and saturate to `[-128,127]` or `[-8,7]`.
Dequantization multiplies signed codes by the live scale in FP32. Paged quantized
attention reads all attended rows from the updated physical block table, including
current positions with skipped (`-1`) or remapped writes. Its input writeback and
optional cache aliases keep integer storage. GQA keeps its growing/fixed-capacity,
read-only, ragged and proven sliding geometry, with bytewise compaction.
Integer forms are eager-only; ordinary floating compiled decode is unchanged.

Packed GQA requires an even logical head width because the pinned `CheckPast` byte
geometry conflicts with odd-width MLAS packing. Sliding integer GQA additionally
requires the upstream 16-byte row alignment (INT8 head multiple of 16, INT4 multiple
of 32). Paged INT4 requires explicit `k_cache_dtype=v_cache_dtype="int4"`; its final
dimension is `ceil(head_size/2)`, including a zero-code high nibble for odd widths.
Quantized LATENT is not claimed by this batch. FLOAT8E4M3FN and packed FLOAT4E2M1
remain **open transport work**, not an arithmetic impossibility: the EP has no
float8 dtype mapping, and FLOAT4 requires an explicit byte encoding/decoding boundary
distinct from biased signed INT4. No floating cache-output substitution is used.

### 3.2 Constant and initializer caching

The compiled plan caches immutable or effectively constant data instead of rebuilding it every token:

- Eligible constant `MatMulNBits` packed weights are viewed or repacked once in MLX affine format.
- Cos/sin tables, gammas, embedding tables, and biases are cached once from live context data on first `Run`.
- The cache belongs to the compiled plan so prefill and decode reuse the same converted data.

---

## 4. Repository structure

Current high-level structure relevant to the EP:

```text
onnxruntime-mlx/
├── docs/
│   ├── DESIGN.md
│   ├── OP_ARCHITECTURE.md
│   └── MLX_EVALUATION.md
├── rust/
│   ├── build.rs                   # bindgen for ORT plugin ABI + mlx-c headers
│   ├── Cargo.toml                 # cdylib crate
│   └── src/
│       ├── lib.rs                 # plugin entry points
│       ├── factory.rs             # OrtEpFactory vtable
│       ├── ep.rs                  # claim/fuse/compile and NodeDesc extraction
│       ├── engine.rs              # Plan, TranslationContext, boundary eval/copy-out
│       ├── registry.rs            # op registry + NodeView claim helpers
│       ├── mlx.rs                 # safe RAII wrappers over mlx-c handles
│       ├── sys.rs                 # raw bindgen bindings
│       └── ops/
│           ├── elementwise.rs
│           ├── math.rs
│           ├── matmul.rs
│           ├── misc.rs
│           ├── norm.rs
│           ├── quant.rs
│           ├── random.rs
│           ├── recurrent.rs
│           ├── reduction.rs
│           ├── shape.rs
│           ├── signal.rs
│           ├── ssm.rs
│           ├── vision.rs
│           ├── conv.rs
│           ├── attention.rs
│           └── controlflow.rs
└── tests/
    ├── ops/                       # pytest op-correctness tests
    └── conformance/               # opt-in broader conformance tests
```

Removed historical paths are listed in §8.

---

## 5. Build system

`mlx-c` is a **hard build dependency**:

```sh
rust/scripts/setup_mlx.sh "$PWD/.deps/mlx-0.32.4"
export MLX_PREFIX="$PWD/.deps/mlx-0.32.4"
export MLXC_PREFIX="$MLX_PREFIX"
```

Build the EP with Cargo from the Rust crate:

```sh
cd rust
ORT_INCLUDE_DIR=<ORT include dir> cargo build --release
```

`rust/build.rs` also honors `$ORT_HOME/include` as a fallback for the ORT headers. It binds the ORT plugin-EP C ABI and `mlx-c` directly via bindgen. It does **not** link `libonnxruntime`; ORT function pointers are supplied by the host process at plugin registration time.

Build outputs and references must use the MLX names:

- Crate: `rust/`
- Dylib: `rust/target/release/libonnxruntime_mlx_ep.dylib`

The build must not reference removed Metal shader compilation machinery, precompiled `.metallib` resources, or MLX opt-in/feature flags from the old transition period.

---

## 6. Testing and validation

Docs-only edits do not require test execution, but the architecture is validated by Python tests:

```sh
DYLD_LIBRARY_PATH=<ort-prebuilt/lib> \
ONNXRUNTIME_MLX_EP_LIB=$PWD/rust/target/release/libonnxruntime_mlx_ep.dylib \
python -m pytest tests/ops -q
```

`tests/conformance` is opt-in broader coverage and uses the same plugin-library environment. There are no C++ E2E or leak-test targets in the Rust EP. Leak checks are run ad hoc with macOS `leaks` around the Rust stress scripts such as `rust/stress_add.py` and `rust/stress_norm_attn.py`.

| Test area | Location / name | Purpose |
|---|---|---|
| Op correctness | `tests/ops/` / `python -m pytest tests/ops -q` | Verifies each claimed ONNX→MLX translation against ORT CPU or numpy expectations. |
| Conformance | `tests/conformance/` | Opt-in broader ONNX coverage. |
| Leak stability | Rust stress scripts under macOS `leaks` | Ensures Rust RAII teardown does not leak MLX handles across repeated sessions. |

Current post-pivot validation on Qwen2.5-0.5B:

- Rust release build green.
- Python op tests green through `MLXExecutionProvider`.
- E2E text: `The capital of France is Paris`.
- CPU token stream match: first 14 tokens; known fp32 drift afterward is accepted.
- Prefill/TTFT: ~15 ms vs ~33 ms CPU for a 26-token prompt.
- Prefill/TTFT: ~165 ms vs ~575 ms CPU for a 512-token prompt.
- Warm decode: ~122–148 tok/s at short context.
- Leak stress: flat allocator memory and 0 leaked MLX handles across bounded cycles.

---

## 7. Risks and follow-ups

| Risk / follow-up | Impact | Mitigation |
|---|---|---|
| `mlx-c` availability/version | Build-time blocker | Treat `mlx-c` as a hard dependency and fail early with a clear build error. |
| Plugin-EP ABI compatibility | Runtime load failure if ORT ABI changes | Continue targeting the ORT plugin ABI used by `onnx-genai`; keep exported symbols stable. |
| Deliberate CPU fallback | More CPU partitions if a model emits unsupported forms | Keep the claim predicates exact; add MLX translations only with tests. |
| Accepted fp32 decode drift | Token stream diverges after the known prefix | Preserve the coherence gate and compare drift against the accepted baseline. |

---

## 8. Removed / historical hand-kernel era

The previous architecture used custom Metal compute kernels and host-side kernel dispatch scaffolding. That era has ended. The following were removed and must not be referenced as active architecture:

- Hand-written Metal shaders for matmulnbits, GQA, norm, softmax, RoPE, elementwise, data-movement, and gather-block-quantized kernels.
- Metal shader compile, registry, pipeline-state, allocator-bridge, and encode machinery.
- Generated Metal-kernel include fragments.
- The old hand-kernel op-registry scaffold.
- The dtype/MSL-specialization scaffold.
- The old MPS target and dylib artifact.
- Transitional MLX/Metal feature flags and hand-kernel fallback paths.

Historical docs and comments should point readers to this section and to [`docs/MLX_EVALUATION.md`](./MLX_EVALUATION.md) rather than describing the removed hand-kernel plan as current.

---

## 9. References

- [`docs/MLX_EVALUATION.md`](./MLX_EVALUATION.md) — Phase-0 MLX-vs-hand-kernel evaluation and pivot justification.
- `rust/src/lib.rs` — plugin entry points.
- `rust/src/factory.rs` — `OrtEpFactory` vtable, device selection, and C-boundary ownership.
- `ep.rs` under `rust/src/` — subgraph claim logic, convex clustering, and ONNX→MLX compile plan construction.
- `rust/src/engine.rs` — `Plan`, `TranslationContext`, MLX boundary eval, and unified-memory copy-out.
- `rust/src/registry.rs` — op registry, `NodeView`, and claim helpers.
- `rust/src/mlx.rs` — RAII wrappers for MLX handles.
- ORT plugin-EP C ABI: `onnxruntime_ep_c_api.h`, `RegisterExecutionProviderLibrary`, `SessionOptionsAppendExecutionProvider_V2`, `CreateEpFactories`, `ReleaseEpFactory`.
- MLX / `mlx-c`: <https://github.com/ml-explore/mlx>.


### Original input backing and resource negotiation

Resource-enabled builds negotiate the actual host API once per compiled callback
owner. Namespace discovery (version 0) reads only the stable size/version prefix
until the table version is supported. A known incompatible nxrt host fails cold;
it cannot silently become unmanaged. Stock ORT, which has no nxrt namespace,
retains its existing unmanaged execution path. Compute only checks the current
optional envelope and borrows its already negotiated tables.

The generic `InputWraps` cache serves registered mutable inputs in compiled and
eager execution. Persistent mutable input wrapping uses `nxrt.input_backing`, independently of
immutable weight-source certification and workspace funding. The cache matches
its exact pointer/range/shape/dtype and asks the host to compare the complete
original allocation identity. Queries and hits do not retain an owner or request
quota. A cold install retains the original allocation, then attaches that same
owner to both MLX Data and its Metal buffer. Escaped views and submitted device
work keep it alive independently of cache eviction. Inputs without a registered
stable owner stay invocation-bounded under nxrt; a Mach pin cannot replace their
original allocator or charge. Stock ORT keeps its existing VM identity/pin path.

Immutable source imports retain one current binding per compiled input position,
matching source identity, offset, byte extent, dtype, and shape. Current aliases
share an owner. Rotating a source view replaces that position instead of retaining
all historical views; an import error preserves the previous binding. Inputs
without an immutable source certificate release their cached binding and use the
existing wrapping/copy path. Stationary hits use a direct position lookup without
new owner retention or quota requests. Escaped MLX data retains its original
backing independently, so this bounds cache ownership, not total device memory.

Physical lifetime is not immutable content or permission for overlapping host
writes. The existing synchronous borrowed-input completion barrier remains
required. Native allocation-release contexts must not own the compiled plan
whose cache retains those allocations. Shared immutable initializer namespaces
remain tied to actual host API instance and financing scope.

Unsupported native wrapping is memoized against that same original owner and
exact descriptor. This metadata entry still retains and charges the original
allocation until invalidation or Plan drop; it never fabricates quota. Repeated
unsupported hits do not retain/import again. Registered subviews can start inside
a page: the native bridge rounds only within the owner's certified full extent.
The mutable-input completion flag remains set on every successful cached wrap.
