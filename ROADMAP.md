# CozyCarbonara • v2.0

M2-T02 A menangani gateway, Q1-T02 B menangani pembanding native, agen utama mengintegrasikan CozyQwen dan hook Q2. C meninjau M2-R02, Q1-R02 dan Q2-R01. Satu proses inferensi per perangkat.

## Produk

| Tugas | Dependensi | Pemilik | Teknis | Bukti dan review | Branch | Pengiriman | Keputusan / berikutnya |
|---|---|---|---|---|---|---|---|
| M0-T01 Fondasi | — | Utama | VERIFIED | 44a3613 • CI 51078737647 lulus | main | MAIN | Pertahankan baseline |
| M1-T02 Chat lokal | M0 | Utama + C | VERIFIED | CozyQwen, SHA-256 dan SSE lulus. v0.2.2 nama lengkap cocok di API dan 2 jawaban identitas, 40 tes Rust lulus | cozy/m2-gateway | LOCAL | Pertahankan kompatibilitas alias |
| M2-T02 Gateway | M1 | A + utama + C | ACTIVE | Compose CPU/GPU config, Go test/vet, Docker TLS listing, 401/403/429 dan restart lulus | cozy/m2-gateway | LOCAL | Staging HTTPS dari host kedua dan isolasi KV |
| M3-T01 Privasi hybrid | M1 M2 | Utama | TODO | — | — | — | Tunggu M1 M2 |
| H0–H3 CozyHarness | M1 | Utama | ACTIVE | [Audit, baseline dan probe lokal](docs/COZYHARNESS.md). Tool-call JSON teramati dari CozyQwen1.2. Runtime menolak batch rusak sebelum dispatch. | cozy/cozyharness-live-validation | LOCAL | Konteks, pemilihan paralel, dan recovery |
| H4–H10 CozyHarness | H1–H3 | Utama | ACTIVE | Tool registry, audit log, Axum loopback menyediakan SSE, replay per sesi dan pembatalan ketika koneksi ditutup. Klien MCP stdio tersedia sebagian. | cozy/cozyharness-web-events | LOCAL | Integrasi UI, isolasi, izin, artefak, MCP dan verifikasi produksi |
| H9 Goal Integrity | H3 | Utama | ACTIVE | Guard deterministik memeriksa tindakan berikutnya dan mencatat aksi berulang yang ditolak. | cozy/cozyharness-web-events | LOCAL | Integrasi CozyMind dan uji retensi konteks panjang |
| M4-T01 Tools | M1 M3 | Utama | TODO | — | — | — | Tunggu M1 M3 |
| M5-T01 Reasoning | M4 | Utama | TODO | — | — | — | Tunggu M4 |
| M6-T01 Memori | M4 | Utama | TODO | — | — | — | Tunggu M4 |
| M7-T01 Profiling | M5 M6 | Utama | TODO | — | — | — | Tunggu M5 M6 |
| M8-T01 Rilis | M0–M7 | Utama | TODO | — | — | — | Tunggu M0–M7 |

## Internal

| Tugas | Dependensi | Pemilik | Teknis | Bukti dan review | Branch | Pengiriman | Keputusan / berikutnya |
|---|---|---|---|---|---|---|---|
| Q0-T01 Audit Qwen4 | — | B + utama + C | VERIFIED | Live inspect c93e56b8, 3 tes fixture, review C atas 25dc0073 | cozy/q0-inspect | LOCAL | Konfirmasi pada GGUF di Q1 |
| Q1-T02 Referensi | Q0 | B + utama + C | ACTIVE | q1-native: 3 referensi identik, perbandingan lintas build ditolak (top-1 1/3) | cozy/m2-gateway | LOCAL | Samakan compiler dan kernel CPU |
| Q2-T02 Hook forward | Q1 | Utama + C | ACTIVE | q2-control: 40 layer, 1.272 pilihan expert, 120 interval, logits OFF/ON identik | cozy/m2-gateway | LOCAL | Ulangi overhead dan ukur dispatch terpisah |
| Q3-T01 Presisi | Q1 Q2 | Utama | TODO | — | — | — | Tunggu Q1 Q2 |
| Q4-T01 Engram | Q2 | Utama | TODO | — | — | — | Tunggu Q2 |
| Q5-T01 Cache expert | Q2 | Utama | TODO | — | — | — | Tunggu Q2 |
| Q6-T01 Routing MoE | Q2 Q5 | Utama | TODO | — | — | — | Tunggu Q2 Q5 |
| Q7-T01 Attention KV | Q2 | Utama | TODO | — | — | — | Tunggu Q2 |
| Q8-T01 Kedalaman | Q2 Q7 | Utama | TODO | — | — | — | Tunggu Q2 Q7 |
| Q9-T01 Logits | Q1 Q2 | Utama | TODO | — | — | — | Tunggu Q1 Q2 |
| Q10-T01 Evaluasi | Q3–Q9 M5 | Utama | TODO | — | — | — | Tunggu Q3–Q9 M5 |
| CQ1 Kontrol arsitektur CozyQwen v1 | Q0 Q1 | Agent 01 | VERIFIED | Build native, paket split GGUF, parity logits CPU pada fixture EOS dan QSA | cozy/m2-gateway | LOCAL | Evaluasi kualitas dan kinerja sebelum promosi varian |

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
