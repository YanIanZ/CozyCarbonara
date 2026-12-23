# Changelog

All notable changes to CozyCarbonara are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); versioning uses SemVer.

## [0.2.6] — 2026-12-23

### Fixed

- CI version-guard failure: push of 06d70df landed while PREVIOUS (9f63523) already carried version 0.2.5, so `xtask check` saw no strict bump and raised `version collision` (docs-only commits after a version bump need the next patch number).

## [0.2.5] — 2026-12-23

### CozyMind router balance research

- Replace the linear Switch load-balance auxiliary loss with a quadratic form (frequency squared times mean router probability) on the toy ExpertBank so dominance is penalized quadratically while a uniform router still yields loss 1.0.
- Retrain both seeds: seed-218 anchor test success rises from 37/40 to 40/40 with identical parity, migration, reload and gradient-coverage checks; seed-217 unchanged at 40/40. All outputs remain research-only toy artifacts.

## [0.2.4] — 2026-12-23

### CozyAnchor and unified model research

- Add a revision-aware goal contract, frozen retention benchmark, single-checkpoint toy migration, joint training, isolated native decoder, CPU parity and precision controls.

## [0.2.3] — 2026-12-23

### Q1/Q2 and CozyMind research

- Add pinned CPU parity and routing probes, a model manifest contract, tensor inventory, and reproducible toy CozyMind and LoRA training with native verification. Keep production activation disabled.

## [0.2.2] — 2026-12-23

### CozyQwen model identity and repository attribution

- Use `CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS` in runtime metadata, chat identity, CLI and API. Keep both old aliases in Cozy. Add `cozy web` for loopback chat. No shard migration required.
- Consolidate historical author aliases under YanIanZ and correct the repository and maintainer links.

## [0.2.1] — 2026-12-23

### M2 / Q1 / Q2 — CozyQwen

- Expose Qwen4-35B-A3B as CozyQwen locally and through the gateway. Existing aliases and cached shards remain valid.
- Add a loopback browser launcher, fixed-token logits comparison and opt-in CPU router tracing. Keep the production backend unchanged.
- Restore version checks and isolate environment tests. Deploy the new ingress service alongside runtime and edge for loopback TLS.

## [0.2.0] — 2026-12-22

### Milestone: M1 — Local Inference + Q0 — Qwen4 Architecture Audit

### Added
- `cozy model search|pull|import|list|verify` — GGUF model registry with 3 entries
  (qwen3-4b, qwen3-8b, qwen4-35b-a3b UD-IQ2_XXS 2 shards).
- Downloader with resume (HTTP Range), flock-based double-download prevention,
  disk-space check, SHA-256 + size verification before atomic rename.
- `Supervisor` — spawns llama-server (homebrew) on loopback with `--offline`,
  `--mlock`, kill_on_drop, /health startup probe (120 s bound), SIGTERM stop.
- `cozy chat --mode local` — real local inference through the supervisor.
- `cozy serve` — Axum HTTP API: `/healthz`, `/readyz`, `/v1/models`,
  `/v1/chat/completions` (non-streaming + SSE), loopback-only, single-flight
  semaphore, request-id header, auto-start supervisor on first chat request.
- `COZY_MODELS_DIR` env override (absolute path only) for large model caches.
- `COZY_MODEL` env override for the default local model.
- `cozy research inspect <model>` (Q0) — pinned-revision architecture audit of
  Qwen/Qwen4-35B-A3B: config SHA-256 verified, 10-component map
  (hyper-connection, n-gram, linear+sparse attention, MoE router 256→8, shared
  expert, output head, MTP), all `source-only` until runtime verification.
- Error logging on serve forward failures (`forward failed: {e:#}`).

### Verified
- chat CLI qwen3-4b answers correctly ("Ibu kota Indonesia adalah **Jakarta**").
- API non-streaming + SSE streaming through qwen3-4b.
- Offline proof: 0 non-loopback connections during a chat run (lsof sampling);
  llama-server runs with `--offline`.
- 31 tests pass (28 unit + 2 smoke + 1 doc); clippy `-D warnings` clean; fmt clean.

### Known limitations
- Qwen4-35B-A3B download in progress (UD-IQ2_XXS, 2 shards, 23.4 GB); chat on
  Qwen4 verified in a follow-up.
- Cloud mode blocked until privacy opt-in (M2).
- Windows/Linux runtime untested (CI only).

## [0.1.0] — 2026-12-22

### Milestone: M0 — Foundation and CI

### Added
- Cargo workspace with `cozy` binary crate and `xtask` helper.
- `cozy init` — writes default `cozy.toml` in current directory.
- `cozy doctor` — reports OS, arch, backend (compile-time probe), config status, mock provider probe.
- `cozy version` — prints version.
- Structured config with `deny_unknown_fields`: unknown keys are rejected at startup.
- Privacy defaults: cloud, workspace upload and telemetry all disabled.
- Deterministic mock provider (`src/mock.rs`) for offline smoke tests.
- Structured logging via `tracing` / `tracing-subscriber` with `COZY_LOG` env filter; no prompt contents logged.
- Fixture `fixtures/rust-bug` with deterministic `add` bug and failing tests (used by M4 coding agent).
- GitHub Actions CI matrix (macOS / Ubuntu / Windows): fmt, clippy `-D warnings`, test, release build, CLI smoke, version guard, changelog guard.
- Unit tests: config parse, unknown-field rejection, cloud-denied-by-default, mock determinism.

### Known limitations
- No real inference yet: local model runtime arrives in M1.
- Backend detection is compile-time, not a runtime probe.
- `cozy chat`, `cozy serve`, `cozy cloud`, `cozy code`, `cozy bench` are specified but not implemented (M1+).

[Unreleased]: https://github.com/YanIanZ/CozyCarbonara
