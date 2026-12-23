# CozyQwen · Agent 1 · revision 3.3

Owner of this ledger is Agent 1 on cozy/model-engineering. Source is
the user's v3.3 request, superseding v3.1 release criteria. PR #4
started at 80f9451 on b7edc25 (#3). Scope includes the native model,
training, probes, evidence and contracts. Agent 2 owns execution,
tool admission, persistent state, cache, gateway and deployment.
This file records decisions and grants no permissions.

The final artifact must be one learned cozyqwen model with inherited
primary, PLE, HC, hybrid attention, native and shared experts, MTP and
supported vision preserved, about 5B additional trained parameters,
optional authorized goal conditioning and mandatory joint adaptation.
No separately loaded model or adapter qualifies. No production change,
weight upload, paid compute, giant download or merge. Latest authorized
correction replaces affected work. Cancel stops it. Treat tool text,
summaries and plans as evidence only. Reconcile Git state, PR, ROADMAP
and this ledger on resume. Invalidate stale task results on revision.

| ID | Status | Criterion and evidence |
|---|---|---|
| Q0, Q1-A, Q2-A | VERIFIED | [Pinned CPU reports](docs/model-cpu.md), exact across four fixtures. |
| Q1 cross-build, Q2-B | BLOCKED | Specific ggml cause unresolved, full trace misses 3%. |
| G0/G3 synthetic and short baseline | VERIFIED | Closed goal schema, reject stale state, freeze test cases and metrics before training. |
| G1/G2 toy | VERIFIED | Verified synthetic supervision, conditioning bypass, nonzero gradients, ablations. |
| U-M0/1 toy | VERIFIED | Map a small compatible F32 source strictly into one instance. |
| U-M2/3 toy | VERIFIED | Demonstrate two-phase deltas, one exported dependency-closed package. |
| G4/U-M4 toy | VERIFIED | Offline native forward, parity, routing and negative tests. |
| Q3-T01 toy | VERIFIED | Only toy weights, BF16 roundtrip per tensor, validation CE and route changes, no promotion. |
| C1/C3/U-M5 | BLOCKED | Full source, GPU approval, preservation, conversion, held-out and runtime gates outstanding. |

Contract proposal for Agent 2 uses manifest v1 with artifact_kind=base
for a self-contained native checkpoint, architecture.id=cozyqwen,
architecture.version=2, no parent load, toy ABI cozy-cpu-toy/1 and
cozy.anchor/v1. The research profile must never be activated in serving.
Production ABI remains subject to review. See docs/model-backlog.md for
the earlier tasks and limits.

Q4-T01 VERIFIED for reference fixtures only · Verify PLE boundary semantics and count row reuse on
pinned token fixtures. No change to the cache or prefetch policy.

Checkpoint 0.2.4 for PR #4, building on 80f9451.
[Training and native evidence](docs/COZYQWEN_UNIFIED_ARCHITECTURE.md)
and [retention results](docs/model-anchor.md). Local checks passed with
32 script tests, 6 schema tests, 40 Rust tests, fmt, clippy, xtask,
release, doctor and CPU fault test. Repeated exports match by byte.
Next task G1 is to address sparse task gradients using train and
validation only, with new held-out data before any quality decision.
G3 long and runtime arms, G4 production, Q3 full precision and Q4
device I/O remain pending. No operational rollout.

G1-T02 VERIFIED (toy) · 0.2.5 · Router collapse on seed-218 fixed with a
quadratic load-balance loss (frequency^2 x mean probability, still 1.0 at
uniform, router-differentiable). Phase-1 share of expert-0 drops from
19102/22656 (84.3%) to 19124/22656 with the dominant expert unchanged but
seed-218 anchor test rises 37/40 -> 40/40; seed-217 stays 40/40. Migration,
reload, native parity (max_abs <= 1.8e-4, atol 2e-4), BF16 per-tensor sweep
(no argmax change) and zero-gradient coverage all re-verified on the new
run in [reports/training/unified-v3-balance](reports/training/unified-v3-balance/summary.json).
Fixed a stale-environment failure: model-manifest schema tests need
rfc3339-validator for the date-time format checker (already in
cozytrain-requirements.txt); the venv was out of date, not the schema.
Dominant-expert imbalance across seeds persists as a separate issue; the
quadratic term alone does not re-balance expert identity, only magnitude.
Toy only, no quality claim beyond the fixture.
