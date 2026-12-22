# Status CozyCarbonara

| Tahap | Teknis | Bukti | Pengiriman | Berikutnya |
|---|---|---|---|---|
| M0 Fondasi | VERIFIED | 44a3613 • CI 51078737647 lulus | MAIN | Pertahankan baseline |
| M1 Chat lokal | ACTIVE | 22 tes lokal, termasuk reproduksi restart, SSE, cancel dan 429 (mock) | LOCAL | Uji Qwen4 offline setelah verifikasi kedua shard |
| M2 Gateway | ACTIVE | Compose config dan tes proxy | LOCAL | Uji Docker dan staging |
| M3 Privasi hybrid | TODO | — | — | Tunggu M1 M2 |
| M4 Tools | TODO | — | — | Tunggu M1 M3 |
| M5 Reasoning | TODO | — | — | Tunggu M4 |
| M6 Memori | TODO | — | — | Tunggu M4 |
| M7 Profiling | TODO | — | — | Tunggu M5 M6 |
| M8 Rilis | TODO | — | — | Tunggu M0–M7 |
| Q0 Audit Qwen4 | VERIFIED | Live inspect c93e56b8, 3 tes fixture, review C atas 25dc0073 | LOCAL | Konfirmasi pada GGUF di Q1 |
| Q1 Referensi | BLOCKED | Build CPU 25dc0073 dan probe native berhasil | LOCAL | Tunggu dua shard UD-IQ2_XXS |
| Q2 Hook forward | TODO | — | — | Tunggu Q1 |
| Q3 Presisi | TODO | — | — | Tunggu Q1 Q2 |
| Q4 Engram | TODO | — | — | Tunggu Q2 |
| Q5 Cache expert | TODO | — | — | Tunggu Q2 |
| Q6 Routing MoE | TODO | — | — | Tunggu Q2 Q5 |
| Q7 Attention KV | TODO | — | — | Tunggu Q2 |
| Q8 Kedalaman | TODO | — | — | Tunggu Q2 Q7 |
| Q9 Logits | TODO | — | — | Tunggu Q1 Q2 |
| Q10 Evaluasi | TODO | — | — | Tunggu Q3–Q9 M5 |

Basis main v0.1.0 [CI](https://github.com/YanIanZ/CozyCarbonara/actions/runs/51078737647). PR dan approval belum tersedia.

| Verifikasi | Status |
|---|---|
| LOCAL_VERIFIED | PENDING |
| CLOUD_VERIFIED | PENDING |
| HYBRID_VERIFIED | PENDING |
| macOS / Windows / Linux | VERIFIED M0 CI saja |
| M2 16 GB | PENDING |
