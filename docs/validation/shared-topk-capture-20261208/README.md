# Shared TopK provenance and routed packed capture

On M1 Max / Rust 1.100.1, the current plugin passes all 316 Rust lib tests and
strict Clippy. Two separate whole-Session processes use nxrt's existing
`mlx_whole_packed_moe_reuses_fixed_encoded_banks` and
`mlx_whole_packed_moe_matches_unfused_reference` tests, respectively. They use
coarse Weights/SessionWorkspace/StepWorkspace scopes, CPU fallback disabled,
and three changing-X/router runs each; the mutable arm changes encoded banks too.
Both compare complete nonzero results against an unfused CPU graph.

Both traces claim all 30 nodes in one EP partition. Each records four internal
regions: four cold MISS and eight warm HIT events. Two regions each contain one
captured packed projection, yielding two cold packed-region MISS and four warm
HIT events per process. Outer Compute remains eager. These structural counts do
not establish whole-layer capture, physical residency, synchronization counts,
latency or speedup. Raw logs, traces and fingerprints are archived alongside.

The shared IR dependency is pinned to the public nxrt commit implementing
`index_provenance::TopKIndexProof`; there is no local path override or duplicate
matcher. This is a development Git pin: before a new Rust crate publication,
publish the required IR API to the registry and select that released version.
Wheel/source builds can use the pinned Git revision directly. Do not add a
registry version pointing at an older incompatible IR implementation.

The region compiler retains actual hidden dependencies, lexical initializer
shadowing, native owner lifetimes and eager fallback boundaries. Exclusive
GPU-lazy decode/view chains cannot escape as expanded bank outputs. Host-data
capture deferral retires only unsafe signatures; native execution failures are
not treated as permission to replay work. No per-expert resource protocol or
buffer publication/opaque-output path is introduced.
