# CozyCarbonara Roadmap

Status teknis terpisah dari status pengiriman. Status teknis: TODO, ACTIVE, DONE, BLOCKED, VERIFIED.
Status pengiriman: LOCAL, PUSH_PENDING, PR_OPEN, REVIEW_PENDING, CI_PENDING, MERGE_BLOCKED, MERGED.

| Milestone / task | Dependensi | Pemilik | Status teknis | Bukti test dan review | Branch | Blocker / berikutnya |
|---|---|---|---|---|---|---|
| M0-T01 Workspace + xtask + config | Awal | Agen utama | DONE | `cargo build --workspace` OK; config tests 3 pass | main | cukup |
| M0-T02 Fixture rust-bug deterministik | M0-T01 | Agen utama | DONE | `cargo test` fixture: 2 gagal (sebelum fix, sesuai harapan) | main | diperbaiki di M4 |
| M0-T03 Logging terstruktur | M0-T01 | Agen utama | DONE | `tracing-subscriber` EOF; init compile OK | main | cukup |
| M0-T04 Mock provider deterministik | M0-T01 | Agen utama | DONE | 2 unit test pass (deterministik, echo) | main | diganti M1 adaptor nyata |
| M0-T05 CI macOS/Windows/Linux | M0-T01 | Agen utama | DONE | `.github/workflows/ci.yml` ditulis; belum jalan di remote | main | push perlu remote |
| M0-T06 CLI init/doctor/version + smoke | M0-T01 | Agen utama | DONE | smoke /tmp: init + doctor + --version OK | main | cukup |
| M0-T07 ROADMAP.md + docs/STATUS.md | M0-T01..T06 | Agen utama | DONE | file dibuat | main | cukup |
| M0-T08 CHANGELOG + version guard | M0-T07 | Agen utama | DONE | CHANGELOG 0.1.0; CI version-guard step | main | cukup |
| M1 | M0 | TBD | TODO | - | - | Local inference (llama-server, model registry, download/import, chat, serve) |
| M2 | M1 | TBD | TODO | - | - | Cloud Docker/compose |
| M3 | M1,M2 | TBD | TODO | - | - | Hybrid routing + privacy |
| M4 | M1,M3 | TBD | TODO | - | - | Coding agent tools + scheduler |
| M5 | M4 | TBD | TODO | - | - | Adaptive reasoning |
| M6 | M4 | TBD | TODO | - | - | Memory + context |
| M7 | M5,M6 | TBD | TODO | - | - | Inference optimization + benchmark |
| M8 | M0..M7 | TBD | TODO | - | - | Release v1 |
