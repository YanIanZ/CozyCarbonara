# CozyCarbonara • v2.0

M1-T01 A menangani registry dan unduhan. Q0-T01 B memeriksa checkpoint dan backend. Agen utama menangani runtime M1-T02, runner Q1-T01 dan integrasi. C meninjau M1-R01 dan Q0-R01 secara independen. Satu proses inferensi per perangkat.

## Produk

| Tugas | Dependensi | Pemilik | Teknis | Bukti dan review | Branch | Pengiriman | Keputusan / berikutnya |
|---|---|---|---|---|---|---|---|
| M0-T01 Fondasi | — | Utama | VERIFIED | 44a3613 • CI 51078737647 lulus | main | MAIN | Pertahankan baseline |
| M1-T01 Chat lokal | M0 | A + utama + C | ACTIVE | 22 tes lokal, termasuk reproduksi restart, SSE, cancel dan 429 (mock) | cozy/m1-local | LOCAL | Uji Qwen4 offline setelah verifikasi kedua shard |
| M2-T01 Gateway | M1 | A | ACTIVE | Compose config dan tes proxy | cozy/m1-local | LOCAL | Uji Docker dan staging |
| M3-T01 Privasi hybrid | M1 M2 | Utama | TODO | — | — | — | Tunggu M1 M2 |
| M4-T01 Tools | M1 M3 | Utama | TODO | — | — | — | Tunggu M1 M3 |
| M5-T01 Reasoning | M4 | Utama | TODO | — | — | — | Tunggu M4 |
| M6-T01 Memori | M4 | Utama | TODO | — | — | — | Tunggu M4 |
| M7-T01 Profiling | M5 M6 | Utama | TODO | — | — | — | Tunggu M5 M6 |
| M8-T01 Rilis | M0–M7 | Utama | TODO | — | — | — | Tunggu M0–M7 |

## Internal

| Tugas | Dependensi | Pemilik | Teknis | Bukti dan review | Branch | Pengiriman | Keputusan / berikutnya |
|---|---|---|---|---|---|---|---|
| Q0-T01 Audit Qwen4 | — | B + utama + C | VERIFIED | Live inspect c93e56b8, 3 tes fixture, review C atas 25dc0073 | cozy/q0-inspect | LOCAL | Konfirmasi pada GGUF di Q1 |
| Q1-T01 Referensi | Q0 | Utama | BLOCKED | Build CPU 25dc0073 dan probe native berhasil | cozy/q1-native | LOCAL | Tunggu dua shard UD-IQ2_XXS |
| Q2-T01 Hook forward | Q1 | Utama | TODO | — | — | — | Tunggu Q1 |
| Q3-T01 Presisi | Q1 Q2 | Utama | TODO | — | — | — | Tunggu Q1 Q2 |
| Q4-T01 Engram | Q2 | Utama | TODO | — | — | — | Tunggu Q2 |
| Q5-T01 Cache expert | Q2 | Utama | TODO | — | — | — | Tunggu Q2 |
| Q6-T01 Routing MoE | Q2 Q5 | Utama | TODO | — | — | — | Tunggu Q2 Q5 |
| Q7-T01 Attention KV | Q2 | Utama | TODO | — | — | — | Tunggu Q2 |
| Q8-T01 Kedalaman | Q2 Q7 | Utama | TODO | — | — | — | Tunggu Q2 Q7 |
| Q9-T01 Logits | Q1 Q2 | Utama | TODO | — | — | — | Tunggu Q1 Q2 |
| Q10-T01 Evaluasi | Q3–Q9 M5 | Utama | TODO | — | — | — | Tunggu Q3–Q9 M5 |

## Riwayat M0

| Milestone / task | Dependensi | Pemilik | Status teknis | Bukti test dan review | Branch | Blocker / berikutnya |
|---|---|---|---|---|---|---|
| M0-T01 Workspace + xtask + config | Awal | Agen utama | DONE | `cargo build --workspace` OK; config tests 3 pass | main | cukup |
| M0-T02 Fixture rust-bug deterministik | M0-T01 | Agen utama | DONE | `cargo test` fixture: 2 gagal (sebelum fix, sesuai harapan) | main | diperbaiki di M4 |
| M0-T03 Logging terstruktur | M0-T01 | Agen utama | DONE | `tracing-subscriber` EOF; init compile OK | main | cukup |
| M0-T04 Mock provider deterministik | M0-T01 | Agen utama | DONE | 2 unit test pass (deterministik, echo) | main | diganti M1 adaptor nyata |
| M0-T05 CI macOS/Windows/Linux | M0-T01 | Agen utama | DONE | `.github/workflows/ci.yml` ditulis; CI 51078737647 lulus | main | main |
| M0-T06 CLI init/doctor/version + smoke | M0-T01 | Agen utama | DONE | smoke /tmp: init + doctor + --version OK | main | cukup |
| M0-T07 ROADMAP.md + docs/STATUS.md | M0-T01..T06 | Agen utama | DONE | file dibuat | main | cukup |
| M0-T08 CHANGELOG + version guard | M0-T07 | Agen utama | DONE | CHANGELOG 0.1.0; CI version-guard step | main | cukup |

Q0 v0.1.1 • macOS arm64. `cargo fmt --all -- --check`, Clippy dengan
`-D warnings`, tes workspace, build, doctor dan perbandingan hasil dua
inspeksi langsung lulus. Review C memeriksa tiga hash file sumber. Validasi
pengiriman membandingkan basis dan head sebelumnya bila tersedia.
Lihat [peta statis](reports/qwen4/q0/inspect.json). Q2-T02 B menyiapkan
agregasi router di worktree native. Uji forward masih menunggu Q1.
