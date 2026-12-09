# Session compile policy covers regional capture

The per-EP `ep.mlx.enable_compile=0` switch previously cleared decode, prefill
and general flags but left an already built regional schedule active. Apply the
cold session policy to all four families before publishing the plan. Enabling
compilation preserves each family's independent admission guard. No inference
policy check, resource accounting or default strategy was added.

Validation: 319 library tests, strict release Clippy and formatting pass. The new
regression starts with an actual regional schedule and checks its removal, all
whole-plan flags, independent-plan isolation and preservation of an intrinsic
rejection when compilation is enabled.

Actual M1 Max probes use the native cold-configuration host at the core source
commit recorded in manifest.json. The valid probe sets enable_compile=0 and
cache_limit_bytes=0 while deliberately providing an invalid cache environment
value. Capability-only discovery succeeds; three complete MoE outputs match the
unfused CPU reference; regional events are absent. The invalid probe checks
capability discovery and session construction in strict/CPU-fallback modes,
then executes a healthy Add session after rejection. The default probe still
records MISS/HIT/HIT for one 30-node region including both packed projections.

Raw logs, traces and binary/source fingerprints are archived. These are control
semantics and correctness checks, not a performance or memory-residency claim.
The native host configures options before CreateEp; the standard ORT config key
and existing process-wide cache behavior are unchanged.
