# Changelog

All notable changes to CozyCarbonara are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); versioning uses SemVer.

## [0.1.1] — 2026-12-22

### Q0

- Inspect pinned Qwen4 text architecture and validate release metadata. No model download or migration required.
- New configurations select qwen4-35b-a3b at 2048 tokens. Existing files are unchanged.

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

[Unreleased]: https://github.com/cozycarbonara/cozycarbonara
