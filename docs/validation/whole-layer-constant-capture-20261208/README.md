# Whole-layer capture across numeric constants

The admitted Constant scalar/list forms read immutable attributes only. Register
that semantic property explicitly so these nodes can join their consumers in a
regional capture. Tensor attributes and nested graphs retain their existing
boundaries. Before any template clone, reject an aggregate numeric-list payload
larger than 4096 elements; that node keeps its existing eager lowering. This is
a cold copy-admission guard, with no per-inference resource request or return.

On Apple M1 Max, both actual nxrt Session tests (fixed encoded banks and mutable
encoded-bank inputs) passed their unfused nonzero numerical oracle over three
runs, with no CPU fallback. The frozen #188 plugin produced four internal
regions, each MISS/HIT/HIT. This candidate produces one 30-node internal region,
including both packed GroupedMatMul bodies, with MISS/HIT/HIT. Both use the same
host test executable and SDK; exact binary fingerprints are in manifest.json.
Each process starts fresh. The mutable test changes bank bytes as well as inputs.

The outer dispatcher still reports eager execution; the internal regional trace
records the compiled capture. This is not a single GPU kernel, a latency or RSS
measurement, a residency guarantee, or an automatic strategy change. No timing
claim is made. IR remains pinned to the Git revision recorded in the manifest;
registry publication still needs a compatible published IR release.

Validation: 318 release library tests, strict release Clippy for library/tests,
formatting, and both full Session GPU tests passed. Two new unit tests cover
scalar/empty/bounded-list capture, oversized/aggregate-list boundaries, and a
healthy schedule after rejection. Run `python3 verify.py` here to check archived
hashes, test outcomes and internal capture events without GPU access.
