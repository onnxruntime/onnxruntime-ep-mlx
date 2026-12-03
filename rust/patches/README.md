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


Data aliasing and physical storage lifetime are distinct. Completion handlers
retain a storage owner containing the original buffer, deleter, allocator scope
and release origin. They do not retain `Data` aliases: a unique ordinary output
must remain eligible for donation while GPU work is pending. Real array aliases
still prevent donation. A later command buffer's storage lease also prevents
release through an already-completed original allocation epoch.

Each fresh Data storage owner adds one shared ownership metadata allocation;
donation reuses that owner. This adds no quota request but is not a claim of zero
metadata or latency cost. Validate both storage lifetime and donation on the
actual execution path before making performance claims.

This patch changes the C++ Data layout. Rebuild MLX, mlx-c and every C++ consumer
against the same installed prefix; never combine the new libmlx with objects
compiled using an older allocator header. The C opaque array/stream ABI remains
the integration boundary.

The explicit `completion-test-probe` Cargo feature supplies integration fixtures
for shared-event GPU reads, error/panic and failed-join injection, and physical
storage/alias ownership checks. Ordinary production builds omit these controls.
The host's tests run each actual Metal gate case in a fresh process and release
the event before reporting failure, so a negative control cannot hang the host.
