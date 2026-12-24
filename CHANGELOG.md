# Changelog

All notable changes to CozyCarbonara are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); versioning uses SemVer.

## [Unreleased]

### CozyQwen1.2

- Promote the native PLE n-gram update and the opt-in 1,048,576-token profile under the CozyQwen1.2 model ID. Legacy aliases, including CozyQwen1.1, reuse the verified Qwen4 shards.
- Fix web follow-ups when thinking is disabled alongside an enabled effort level. Browser chat drops reasoning from completed turns by default to make more room for follow-ups.

## [0.2.10] — 2026-12-24

### CozyHarness cross-platform paths

- Use portable workspace-relative paths for file search results on every platform.

## [0.2.9] — 2026-12-24

### CozyHarness goal integrity

- Block a fourth identical tool dispatch, report the rejected action, and allow distinct actions to continue.
- Stop the POSIX shell process group on timeout. Run the symlink and POSIX execution fixtures on their supported platforms.

## [0.2.8] — 2026-12-24

### CozyHarness live activity and replay

- Stream authenticated agent activity over SSE, recover journal events by cursor, and cancel inference when the client disconnects.

## [0.2.7] — 2026-12-23

### CozyHarness model protocol and verification

- Assemble tool-call arguments from llama-server SSE, reject malformed batches before dispatch and retry within the run budget.
- Pass the remaining wall-clock budget to model turns and tool waits. Report budget exhaustion separately from successful completion.
- Require a dedicated bearer token for the loopback agent endpoint. Share the Axum inference supervisor between chat and the agent endpoint. Add opt-in CozyQwen tests for workspace reads and dependent calls.
- Interrupt active model requests when the harness CLI receives Ctrl-C and journal the cancellation. Keep stable event IDs and timestamps in replay and replace checkpoints atomically.
- Pin the DeepSeek Harness and Cordis references, retain their MIT notices, and document the local baseline and production gates.

## [0.2.4] — 2026-12-23

### CozyHarness H0-H4 • native agent runtime

- Add `cozy harness --workspace <path> <prompt>`: a bounded agent loop over the local CozyQwen server, adapted from the DeepSeek Harness (dsh) architecture and implemented natively in Rust. No dependency on DeepSeek hosted models; `cozy agent` (read-only) remains untouched.
- H1 core: harness event envelope (15 event kinds), ordered broadcast bus with 512-event replay, JSONL session logs with checkpoints, deny-by-default permission manager with workspace sandbox (canonicalized ancestor + lexical tail, blocks `..` traversal and absolute escapes).
- H2 model layer: `ModelAdapter` speaking the existing llama-server OpenAI protocol, `ModelClient` trait so the loop is backend-agnostic; OpenAI-style `tool_calls` are parsed structurally (malformed entries dropped, never regex-scraped from text). CozyQwen native tool-calling capability is NOT yet verified against real weights (honesty rule, brief §5): the loop correctly treats plain-text responses as chat-only.
- H3 agent loop: bounded iterations/tool-calls/duration/retries, cancel support, drift checks (repeated-call, unplanned-tool, budget-exhausted), partial-finish never claims success.
- H4 tools: `file_read`, `file_write`, `directory_list`, `file_search` — schema-validated, permission-gated (ReadOnly / WorkspaceWrite), executed with timeouts on a blocking thread pool.
- H4 shell: `shell_run` — bounded `sh -c` inside the workspace (Escalated), dsh contract semantics: independent `exit_code`/`signal`/`timed_out` fields, 64 KiB per-stream cap with UTF-8-safe truncation, pipes drained on threads while the process runs (prevents the 64 KiB pipe-buffer deadlock), kill on expiry, minimal environment (PATH/HOME), workspace-relative workdir only.
- H4 git: `git_status`, `git_diff`, `git_log` — read-only repository inspection (Escalated), fixed subcommand allowlist (no commit/push/destructive operations), no user git identity inherited.
- H5 security: secret redaction on every durable session record (`sk-` keys, Bearer headers, `--api-key`/`api_key` flags replaced with a marker; idempotent, marker re-matching excluded); SSRF-guarded `web_fetch` tool (scheme allowlist, literal-IP + resolved-IP screening for loopback/private/link-local/ULA/CGNAT, no redirects, no proxy, 256 KiB body cap — the guard holds even when the tool has been granted permission); `ToolAudited` event per executed tool call (tool, ok, duration, non-reversible args fingerprint) appended to the session log through the redacting writer.
- H6 Cozy Web agent mode: `POST /v1/harness/run` on the existing loopback server. The workspace comes from the new `local.agent_workspace` config key, never from the request body; the endpoint refuses to run without it. Web runs register filesystem + git + network tools only — `shell_run` is deliberately absent, so a browser-reachable endpoint can never become a host terminal. Run budgets are clamped server-side (max 24 tool calls / 48 iterations / 600 s), single-flight through the same slot as chat. The reply carries the grounded answer, status, and a redacted event transcript.
- Hardening from an adversarial review pass: tool timeouts now actually bound execution (timeout races the blocking task), tool calls skipped by drift/budget checks still receive `role:"tool"` protocol replies, file tools re-validate the sandbox at open time (TOCTOU defense), `file_search` no longer follows symlinked directories, harness workspace canonicalization fails loudly instead of falling back silently, `goal.completion_is_legitimate` no longer lets blockers excuse open plan steps.
- Tests: 120 workspace tests pass (128 harness incl. the web-budget clamp and no-shell-over-web assertions); clippy 0 warnings; rustfmt clean.

## [0.2.3] — 2026-12-23

### CozyQwen1.1 • local inference and tools

- Double the default context to 4096 tokens. Add optional n-gram speculative decoding and read-only workspace tools. Previous Cozy aliases still resolve to the same verified shards.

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
