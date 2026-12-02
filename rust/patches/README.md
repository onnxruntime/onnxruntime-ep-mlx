# Scoped MLX allocator dependency

`mlx-scoped-allocator.patch` is a downstream MIT-licensed patch against MLX
`36969c094354086e15d2a327a9c50feb20b9cf11` (0.32.4). mlx-c is pinned to
`57731b00e8bed710e0750e7356da9f18f8eb3e20` whose upstream MLX pin
matches this release. The upstream MLX license is in `LICENSE.MLX`.

The patch gives MLX Data an owned allocator origin, propagates allocator scope
through worker/compile tasks, and defers donated-storage release until command
buffer completion. Uncertain completion retains the backing and its funding;
CUDA scoped async allocation is rejected until it has a stream-aware protocol.
External custom-deleter Data is not eligible for donation.

Run `scripts/setup_mlx.sh <empty-prefix>` from the Rust crate. It checks and
applies the patch to the pinned fresh source before CMake, and includes the patch
SHA-256 in both its build-directory identity and install stamp. An existing
prefix with different commits or patch identity is rejected. The same patch and
script are included in Rust packages and Python source distributions.
