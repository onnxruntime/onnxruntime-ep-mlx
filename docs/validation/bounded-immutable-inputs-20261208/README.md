# Bounded immutable input bindings

MLX Plan now retains at most one current immutable source binding per compiled
input position, sharing equal current aliases. Previous source views and shapes
are released when the last cache alias is replaced. Escaped MLX data independently
retains the original backing. This is a cache-owner bound, not a physical memory
or GPU completion guarantee. Failed imports preserve the previous healthy binding.

Validation on M1 Max, 32 GiB, Rust 1.100.1:

- All 322 resource-enabled library tests pass on real Metal; strict Clippy passes.
- Stock ORT (without nxrt resource headers) strict library/test Clippy also passes.
- Three new owner tests cover 1,024 rotating views/shapes, shared aliases and escaped
  ownership, complete source-key matching, and transactional misses.
- Original Qwen4-35B-A3B Q4_K_M Hybrid run uses the frozen runtime and controller
  from [Core #3200](https://github.com/justinchuby/onnx-genai/pull/3200), with the
  same original three model shards and CPU reference vectors. Only the plugin
  library changes. `summary.json` records the library, runtime and output hashes.
- All four complete 248,320-value outputs satisfy the predeclared CPU tolerance
  `abs(candidate-cpu) <= 0.0002*(1+abs(cpu))` and are byte-identical to the previous
  MLX outputs already archived by Core #3200. Maximum error is 3.20e-5.
- Actual internal region capture remains 1,866 MISS / 294 RETRACE / 3,084 HIT.
  All sampled memory-pressure observations were normal.

The cost of removing historical view retention is additional cold imports:
3,162 successful imports versus 2,494 before, over the same 2,155 distinct exact
source keys. Cumulative imported bytes are not peak retained bytes. No throughput
win, absence of import overhead, CPU expert-route count, live CPU/GPU overlap or
total residency ceiling is established by this trace-enabled correctness run.
Stationary cache hits do not clone owners or request quota.

To reproduce, build with the current nxrt resource headers, run the Core #3200
`run_model.py --phase hybrid` controller with the candidate dylib and a fresh output
directory, then use its `summarize.py` with the archived CPU reference and candidate
phase directories. Keep the original benchmark arguments and pressure guards.
