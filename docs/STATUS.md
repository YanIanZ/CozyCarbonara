# STATUS — CozyCarbonara

Satu baris per milestone. Status: TODO, ACTIVE, BLOCKED, VERIFIED.
Coding yang lolos mock tetap ditandai belum teruji terhadap model asli.

| Milestone | Status | Bukti | Hambatan | Tindakan berikut |
|---|---|---|---|---|
| M0 — Fondasi & CI | VERIFIED (lokal, remote PUSH_PENDING) | fmt/clippy/test OK (6 tests), smoke init/doctor/version OK, fixture gagal sebelum fix | Belum ada remote git | Push + buka PR saat remote tersedia |
| M1 — Chat lokal nyata | TODO | - | Belum diimplementasikan | Registry + download + supervisor + chat + serve |
| M2 — Cloud reproducible | TODO | - | - | Dockerfile, compose, gateway token |
| M3 — Hybrid & privacy | TODO | - | - | Router + privacy policy |
| M4 — Coding agent | TODO | - | - | Tools + scheduler |
| M5 — Adaptive reasoning | TODO | - | - | Effort modes + verifier |
| M6 — Memory & context | TODO | - | - | SQLite index + context |
| M7 — Optimization & bench | TODO | - | - | Profiling + suite |
| M8 — Rilis v1 | TODO | - | - | Packaging + docs |

## Matriks verifikasi

| Item | Status |
|---|---|
| LOCAL_VERIFIED | PENDING (belum ada model asli) |
| CLOUD_VERIFIED | PENDING |
| HYBRID_VERIFIED | PENDING |
| macOS | VERIFIED (build + tests di M2 macOS 27 arm64) |
| Windows | PENDING (CI belum jalan remote) |
| Linux | PENDING (CI belum jalan remote) |
| M2 16 GB | PENDING (belum pengukuran) |

## Versi & Git
- Versi: 0.1.0
- Commit: belum ada
- PR: belum ada (remote belum dikonfigurasi)
- CI: CI_UNAVAILABLE (belum ada remote)
