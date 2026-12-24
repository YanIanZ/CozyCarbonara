# CozyHarness

CozyHarness is CozyCarbonara's Rust agent runtime. It runs on the local
llama-server chat completion interface, using CozyQwen for model turns.
The direct chat API retains its existing route and SSE stream.

## Workspace audit

The initial implementation checkpoint was `b486abf` on `cozy/cozyharness`, forked
from the M2 gateway line at `b7edc25`. After fetching `origin`, both
`origin/main` (`aa181bd`) and `origin/cozy/m2-gateway` (`b7edc25`) were
ancestors of this checkpoint. GitHub showed open PRs #1 (Q0) and #3 (M2)
and draft PR #4 (model engineering). An MCP stdio commit landed in the
shared checkout during the audit. The verification worktree branches
from that commit. The Q0, Q1, model engineering, and RapidInfer worktrees
continue independently. Model weights, template presets, and pending
research files remain owned by those workstreams. The live activity branch
`cozy/cozyharness-web-events` starts from the clean live-validation tip
`0f0eaac`. The shared harness checkout still contains untracked model and
runtime work. The model adapter keeps the existing chat-completions request
contract used by that inference workstream.

The release path has two local entry points. `cozy web` launches the
llama-server UI and its native /v1 chat API on loopback port 18100.
`cozy serve` runs the Axum chat API and the opt-in
`POST /v1/harness/run` endpoint. The endpoint supports a JSON transcript or
a live SSE response. Its chat and agent routes share one supervised inference
process and one concurrency slot. The agent route requires
`local.agent_workspace` in TOML and a dedicated `COZY_AGENT_TOKEN` in the
`cozy serve` process environment. Supply it as an Authorization bearer
token. Use a bearer token with at least 32 printable ASCII bytes. The
llama-server UI currently has no composer or
session integration for that Axum endpoint. The M2 Go gateway is a
separate deployment surface.

The live test uses the existing web profile through its OpenAI-compatible
loopback API. Its GGUF-derived Jinja template declares XML tool calls and
accepts object arguments in the history. llama-server renders the model
prompt and exposes decoded tool calls through the structured API. The
reference shard is the Qwen4-35B-A3B UD-IQ2_XXS split GGUF, registry revision
`3260a77d`. Model engineering PR #4 concerns independent CozyQwen and
CozyMind research. The present `GoalState` is a deterministic Rust fallback. Its repeat guard
allows three dispatches of a tool with identical JSON arguments. It checks
each subsequent proposed action and records rejected calls without dispatch.
Distinct actions can still proceed in the same turn.
RapidInfer research and the active llama-server backend are separate.

## Upstream compatibility matrix

DeepSeek Harness is pinned at [e018ed8b99eca2bef24dcd5299146e4e9ab002c4](https://github.com/deepseek-ai/deepseek-harness/tree/e018ed8b99eca2bef24dcd5299146e4e9ab002c4).
Cordis is pinned at [8dece7f6eaa8ee464ac62a2982476056f635cecf](https://github.com/cordiverse/cordis/tree/8dece7f6eaa8ee464ac62a2982476056f635cecf).
Every source path below is relative to the corresponding pinned tree.
Developer-preview interfaces may change. The runtime has no upstream
JavaScript dependency. The [DeepSeek Harness](licenses/deepseek-harness-MIT.txt)
and [Cordis](licenses/cordis-MIT.txt) MIT notices identify the references.

| Component | Pinned source | Upstream behavior | Cozy equivalent and decision | Security / performance | Status |
|---|---|---|---|---|---|
| Plugin DI and lifecycle | Cordis `packages/core/src/context.ts`, `packages/core/src/fiber.ts`; DSH `packages/extensions/cordis-host-runner/src/lifecycle.ts` | Scoped services and effect disposal, guarded host plugin activation | Adapt lifecycle concepts to Rust ownership and scope under `harness/mod.rs` | Require explicit trust and unload cleanup. Native registration avoids a JS worker for built-ins | Static registration only |
| Agent and cancellation | DSH `packages/core/agent-loop/src/agent.ts`, `packages/core/agent-loop/src/assistant-stream.ts` | Drives queued turns from session state, persists committed stream, owns abort scopes | Adapt in `harness/agent.rs` and `harness/bus.rs` | Cap iterations, runtime, and dispatch. Current calls execute serially | Bounded loop and CLI cancellation of active inference |
| Tool registration and discovery | DSH `packages/core/tools/src/registry.ts`, `packages/core/tools/src/pipeline.ts`, `packages/core/tools/src/batch.ts` | Step-scoped lookup, schema validation, approval and dispatch | Adapt in `harness/registry.rs` and `harness/permissions.rs` | Execution stays behind local permissions. Tool declaration filtering at request scope remains open | Registered filesystem, Git, terminal and fetch tools |
| Providers | DSH `packages/llm/llm/src/index.ts`, `packages/llm/llm-deepseek/src/adapter.ts` | Provider abstraction and hosted adapter | Adapt the interface in `harness/model.rs`, reject hosted adapter | Loopback client disables proxies and redirects. Reuse connection across model turns | Streams text and tool-call chunks from the model server and dispatches after the completion closes |
| Session and recovery | DSH `packages/core/session/src/session.ts`, `packages/core/session/src/repair.ts` | Ordered session log, interruption repair and recovery | Adapt in `harness/session.rs` | Redact journal payloads. Restrict new Unix journals to their owner | Replay with stable event IDs and timestamps. Resumption pending |
| Context and compaction | DSH `packages/core/system-prompt/src/index.ts`, `packages/compaction/compaction-basic/src/index.ts` | Assemble scoped context and compact prior history | Adapt with `GoalState` and bounded context, keeping the original objective | Preserve tool outputs as data. Compaction can cut prompt prefill and retained history | Deterministic goal state. Compaction pending |
| Web and streaming | DSH `packages/host/webserver/src/index.ts`, `packages/core/agent-loop/src/assistant-stream.ts`, `apps/web/src/main.ts` | Web composition, transient assistant chunks and durable committed messages | Rewrite against existing Cozy Web with Axum and the harness event envelope | Keep private reasoning out of events. Render safe outputs and bound buffering | Direct chat SSE, live harness activity and cursor replay |
| Approval and sandbox | DSH `packages/interaction/user-approval/src/index.ts`, `packages/sandbox/sandbox-policy/src/index.ts`, `docs/subsystems/approval.md` | Approval service and policy-based sandbox selection | Adapt in `harness/permissions.rs` and `harness/security.rs` | Workspace checks and escalation gates exist. Process isolation, user-scoped approval and production hardening are open | Partial |
| Built-in plugins | DSH `packages/fs/tool-fs/src/index.ts`, `packages/shell/tool-bash/src/index.ts`, `packages/web/tool-web/src/index.ts` | Execution contracts backed by filesystem, shell and web services | Adapt contracts in `harness/tools_*.rs`; keep local Rust implementations | Local reads have no network side effects. Shell and data egress require explicit grants | Partial tool catalog |
| MCP and extensions | DSH `packages/mcp/mcp-client/src/transport.ts`, `packages/mcp/mcp-client/src/tool-loading.ts` | Transport dispatch, remote discovery and tool registration | Adapt under `harness/mcp.rs` | Treat configured executables as trusted code. Bound calls and discovery before enabling extensions in Web | Stdio client scaffold with tests. Product configuration and HTTP pending |
| Safety and testing | DSH `SAFETY.md`, `docs/testing.md`, `packages/core/agent-loop/tests/tool-calls.spec.ts`, `apps/cli/tests/web-auth.e2e.ts` | Replay and live probes, tool contracts and auth tests | Adapt verification with scripted models, real tools and a local inference smoke | Keep live samples and CI fixtures separate. Verify the actual workspace result | Rust tests and opt-in local smoke. Production drills pending |

## Tool, plugin and session boundaries

A built-in declares its unique name, description, input and output
schemas, permission class, side effects, timeout and cancellation
capability in `ToolRegistry`. It should use the filesystem, Git or
network helper for its authorized surface. The registry checks required
fields and declared property types before invoking the permission
manager. Nested JSON Schema constraints and runtime output validation
remain integration gates. Add both a failure-path case and an observed
result case for a new tool. The current registry assembles built-ins
statically. Dynamic pluggability requires a lifecycle and scope owner
before third-party registration can share this pipeline.

Read-only filesystem operations are confined to the configured
workspace. Package installation, credential access, writes, and network
or terminal tools require a policy decision. The CLI shell runner
terminates its POSIX process group on timeout. Descendants that leave the
group and processes that outlive a successful shell exit still require
OS-level isolation. The Web run has no execution grant for escalated tools and its registry excludes shell.
The bearer token protects access to the localhost run endpoint.
Per-user session ownership, a secure approval channel and OS-level
sandboxing remain prerequisites for wider exposure.

`harness/mcp.rs` implements local stdio connection initialization and
tool registration in code. MCP subprocess commands are executable code.
The CLI and Web entry points currently have no MCP manifest loading or
enable/disable surface. Streamable HTTP, resource and prompt discovery,
authentication, and reconnection remain open.

## Live activity API

Start `cozy serve` on loopback with a configured `local.agent_workspace`
and `COZY_AGENT_TOKEN`. With the same bearer token, send
`{"prompt":"Read fixture.txt","stream":true}` to `POST /v1/harness/run`.
Omit `stream` or send `false` for the existing JSON response. Agents and
ordinary chat share one inference slot. A competing request receives HTTP 429.

Each SSE frame uses the event kind as its `event` field and contains a JSON
envelope with `id`, `session_id`, `seq`, `timestamp_ms`, `kind`, and
`payload`. A frame is published after its journal record is written.
The adapter discards private reasoning and the live feed uses the same
recognized-secret redaction as the journal. Final text arrives in
`message_delta` after the agent accepts the answer. A client should require
`agent_completed`, `agent_budget_exhausted`, `agent_failed`, or
`agent_cancelled` before treating the stream as settled.

Closing the stream cancels the active model request, and the worker retains
the inference slot through cancellation. A pending synchronous tool may take
until its bounded wait to reach the next cancellation checkpoint. Run
`GET /v1/harness/sessions/{id}/events?after=<last-seq>` with the same
bearer token to recover records after the last received sequence. The JSON
array is named `events`. Deduplicate by `id`. Follow an interrupted stream
with replay until a terminal event appears. Replay reads recorded events
within the running server instance. Sessions use a temporary directory and
are removed on orderly shutdown. Agent execution resumption and recovery
across server restarts are still open.

## Local verification

The H6 HTTP integration test runs the CLI and Axum over real loopback
sockets against a deterministic llama-server stand-in. It verifies agent
authorization, stable ordered SSE envelopes, cursor replay, cancellation of
the upstream request, the recorded terminal state, and reuse of the shared
slot by ordinary chat. The workspace suite passed with 138 tests. One
parallel run hit the existing downloader lock test intermittently. That test
passed in the serial workspace run.

The live integration tests create isolated workspaces with random markers.
One reads a known filename and the other must follow a random filename
obtained from the first tool result. Both verify the durable successful
read events and the exact final answer. Run them with the
already-loaded local server to avoid starting a second copy of the model.

```sh
COZY_HARNESS_TEST_PORT=18100 COZY_HARNESS_TEST_MODEL=CozyQwen1.2 \
  cargo test --locked live_cozyqwen_ -- --ignored --nocapture --test-threads=1
```

Supply a key through `COZY_HARNESS_TEST_KEY` when the local listener
requires authentication. Use `cargo test --locked --workspace` for the
default suite. The live cases exercise model selection, tool arguments,
execution, subsequent inference, and journal evidence. Browser and remote
tools, multi-tool accuracy, and long context use separate qualification gates.

The CozyQwen1.2 live run passed both cases on the loaded 32K profile.
The single-read task took **26.8 s**. The dependent task took **105.6 s**
and executed exactly two successful reads. These two observed tasks
are integration evidence. Concurrent build workload and the shared
listener make the timings unsuitable for an isolated performance comparison.

A second dependent-read run went through the authenticated `cozy serve`
SSE route on the M2 using Homebrew llama-server build 13368 and a 4096-token
context. It performed exactly two successful `file_read` calls, returned the
random fixture marker, and emitted `agent_completed`. Replay after sequence 2
matched the remaining streamed events exactly. The request took 71.64 s
including verification of the model shards and inference startup. This is a
functional smoke measurement under concurrent build activity.

The v0.2.9 release build passed both HTTP cases on the same model and
backend. The cold single-read case took 119.63 s including model startup.
The warm dependent-read case took 17.05 s. The final answers matched both
random markers, and cursor replay matched the SSE events for both runs.

### H0 direct-chat baseline

Run the two control prompts against the loaded profile with
`python3 scripts/cozyharness_baseline.py --port 18100 --model CozyQwen1.2`.
Use `--repeats` on an exclusive listener for repeated measurements and
record the runtime flags alongside the output.

Mac M2, 16 GiB, CozyQwen1.2, Qwen4-35B-A3B UD-IQ2_XXS, Metal
`-ngl 99`, mmap and lazy load enabled, 32,768 context, single slot, ubatch
64, PLE llama-server reporting `b0-unknown`. The upstream runtime revision
was unavailable through the server. Existing loaded profile, with
request prompt caching disabled, seed 42, temperature 0, top-p 1,
thinking disabled, non-streaming /v1/chat/completions. The
Rust prompt asked for an exact copy of the five lines
`assert_eq!(normalize(i), i);` (i expanded to 1 through 5) with an
88-token cap. The control requested the JSON object `{"sum":43}` from
17 + 26 with a 24-token cap. Both outputs passed. Prompt throughput is
reported below from usage tokens divided by the server's prefill time.
Decode throughput is the server's measured decode rate.

| Sample | Prompt / output tokens (API usage) | Prompt tok/s | Decode tok/s | Request wall time |
|---|---:|---:|---:|---:|
| Rust exact copy | 148 / 55 | 46.71 | 5.88 | 74.10 s |
| JSON control | 104 / 8 | 24.33 | 15.27 | 6.37 s |

A repeat with the checked-in runner during the release build passed both
controls. It reported 18.04 prompt and 1.72 decode tok/s for Rust, and
11.06 prompt and 8.52 decode tok/s for the JSON control. The two runs
show substantial variation on this shared host.

This was a shared local listener with observed queue activity and a 32K
context preset. The sample cannot reproduce the historical 21.9 decode
and 94.9 prompt tok/s reference. Measure under exclusive load with matching
context, runtime and prompt before comparing overhead. Streaming TTFT and
peak memory were outside this sample. A separate tool probe with the same
settings, a single `file_read` schema and `tool_choice: "auto"` yielded a
structured call for `fixture.txt` from the actual loaded weights.

### Single-listener 4K control, 2026-12-24

An additional run used the Apple M2 Mac14,2 with 16 GiB unified memory,
Homebrew llama-server `1.2.0` build 13368 at `7b923e60a`, the cached
UD-IQ2_XXS shards at registry revision `3260a77d`, and the installed
CozyQwen1.2 Jinja template with SHA-256
`5f09e7a96e943b87bf1eb6bbe41f3a517f393dc7c3fcfcc4d620227ba6ca0907`.
A dedicated local listener used `--ctx-size 4096 --parallel 1
--ubatch-size 64 -ngl 99 --metrics --offline`, with speculative decoding
disabled. The same checked-in runner issued both controls once, without
concurrent inference on that listener.

| Sample | Prompt / output tokens | Prompt tok/s | Decode tok/s | Wall time |
|---|---:|---:|---:|---:|
| Rust exact copy | 148 / 55 | 38.70 | 14.09 | 11.48 s |
| JSON control | 104 / 8 | 21.83 | 7.33 | 7.69 s |

Both outputs passed. This establishes a 4K control for the specified build
and prompts. The historical 21.9 decode and 94.9 prompt tok/s pair still
lacks matched conditions. This sample did not measure TTFT, peak memory,
or agent-vs-chat overhead.

## Production gates

- Wire Agent and Code modes into the llama-server Cozy Web frontend, with
  user-scoped session ownership, approvals, the activity timeline, and stop
  controls.
- Add cooperative cancellation to tool implementations. A timeout on a
  synchronous tool bounds the wait and can leave the tool running.
- Expand model qualification to recovery, parallel calls, streaming
  tool-call delivery to the browser, constrained generation and task suites such as BFCL.
- Implement plugin lifecycle and MCP configuration and qualify artifacts,
  browser isolation, context compaction and RapidInfer measurements.
- Require process isolation and test permissions and session recovery
  before enabling sensitive capabilities for Web callers.
