# Status CozyCarbonara

| Tahap | Teknis | Bukti | Pengiriman | Berikutnya |
|---|---|---|---|---|
| M0 Fondasi | VERIFIED | 44a3613 • CI 51078737647 lulus | MAIN | Pertahankan baseline |
| M1 Chat lokal | VERIFIED | CozyQwen, kedua SHA-256 cocok, alias lama dan SSE menjawab 2+2 dengan 4 | LOCAL | Pertahankan kompatibilitas alias |
| M2 Gateway | ACTIVE | Compose CPU/GPU config, Go test/vet, Docker TLS listing, 401/403/429 dan restart lulus | LOCAL | Staging HTTPS dari host kedua dan isolasi KV |
| H0-H4 CozyHarness | ACTIVE | `cozy harness` loop terbatas: bus, sesi JSONL ter-redaksi, izin deny-by-default, tools fs + shell_run + git read-only + web_fetch (SSRF-guard). 118 tes workspace lulus (126 harness), clippy 0, fmt bersih. Audit ToolAudited per tool call. Tinjauan adversarial: 8 temuan diperbaiki + uji regresi TOCTOU/symlink/timeout | LOCAL | H5 selesai; H6 Cozy Web agent mode, H7 MCP; CozyQwen tool-calling belum diverifikasi bobot asli | cozy/cozyharness |
| M3 Privasi hybrid | TODO | — | — | Tunggu M1 M2 |
| M4 Tools | TODO | — | — | Tunggu M1 M3 |
| M5 Reasoning | TODO | — | — | Tunggu M4 |
| M6 Memori | TODO | — | — | Tunggu M4 |
| M7 Profiling | TODO | — | — | Tunggu M5 M6 |
| M8 Rilis | TODO | — | — | Tunggu M0–M7 |
| Q0 Audit Qwen4 | VERIFIED | Live inspect c93e56b8, 3 tes fixture, review C atas 25dc0073 | LOCAL | Konfirmasi pada GGUF di Q1 |
| Q1 Referensi | ACTIVE | q1-native: 3 referensi identik, perbandingan lintas build ditolak (top-1 1/3) | LOCAL | Samakan compiler dan kernel CPU |
| Q2 Hook forward | ACTIVE | q2-control: 40 layer, 1.272 pilihan expert, 120 interval, logits OFF/ON identik | LOCAL | Ulangi overhead dan ukur dispatch terpisah |
| Q3 Presisi | TODO | — | — | Tunggu Q1 Q2 |
| Q4 Engram | TODO | — | — | Tunggu Q2 |
| Q5 Cache expert | TODO | — | — | Tunggu Q2 |
| Q6 Routing MoE | TODO | — | — | Tunggu Q2 Q5 |
| Q7 Attention KV | TODO | — | — | Tunggu Q2 |
| Q8 Kedalaman | TODO | — | — | Tunggu Q2 Q7 |
| Q9 Logits | TODO | — | — | Tunggu Q1 Q2 |
| Q10 Evaluasi | TODO | — | — | Tunggu Q3–Q9 M5 |
| CQ1 Kontrol arsitektur CozyQwen v1 | VERIFIED | CPU bitwise parity pada fixture EOS dan QSA. Skema tak dikenal ditolak. | LOCAL | Evaluasi kualitas dan kinerja varian. [Bukti](COZYQWEN_ARCHITECTURE_V1.md) |

Basis main aa181bd. v0.2.2 pada cozy/m2-gateway. Lihat [kontrol native](Q1_BASELINE.md) dan [rencana](NEXT_TASKS.md).

Audit Agent 02 mencatat batas backend dan perangkat, provenance DeepInfer, pemeriksaan replay, serta rencana Carbonara Engine dan RapidInfer. [Audit infrastruktur](AGENT02_INFRASTRUCTURE.md)

| Verifikasi | Status |
|---|---|
| LOCAL_VERIFIED | VERIFIED untuk API lokal CozyQwen, JSON dan SSE |
| CLOUD_VERIFIED | PENDING |
| HYBRID_VERIFIED | PENDING |
| macOS / Windows / Linux | macOS arm64 lulus lokal. CI v0.2.1 lulus di ketiga OS. CI v0.2.2 terpisah |
| M2 16 GB | VERIFIED untuk smoke lokal, performa berkelanjutan belum diuji |

## Verifikasi lokal v0.2.1 • 23 Desember 2026

Mac M2 16 GB. Exit 0 untuk fmt, clippy dengan -D warnings, cargo test
--workspace (38 tes), build release, xtask check origin/main, doctor,
model verify CozyQwen, lima fixture Python, go test dan go vet.
Review M2-R02, Q1-R02 dan Q2-R01 mencakup kompatibilitas, pemangkasan
FFN terakhir, label referensi, ingress dan launcher. Tes lingkungan
dipindah ke proses CLI terpisah setelah ditemukan race pada COZY_MODELS_DIR.

Docker Desktop arm64 menguji paket tanpa bobot memakai TLS 1.3 dan
sertifikat lokal sementara. Listing CozyQwen berhasil sebelum dan sesudah
restart. Port host hanya di ingress. Staging, GPU container dan inferensi
HTTPS dari host kedua belum diuji. Hasil Q1 lintas build ditolak,
[Q2 dengan satu pustaka](../reports/qwen4/q2-control/README.md) lulus
untuk fixture empat token. Tidak ada promosi backend riset.

## v0.2.2 • 23 Desember 2026

Identitas runtime dan chat `CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS` teruji
di port 18100 melalui /props, /v1/models dan dua pertanyaan identitas
dalam percakapan baru. Template diambil dari shard terverifikasi revisi
3260a77d. Periksa kembali offset dan marker jika memperbarui GGUF.
Format, clippy, 40 tes Rust, release build dan xtask lulus di macOS.
Daftar penulis dan co-author Git lokal dikelompokkan di bawah YanIanZ
melalui .mailmap. Commit dan trailer asli tetap tersimpan.
