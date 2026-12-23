# Agent 1 · bootstrap dan backlog v3.1

Fetch repositori menempatkan `origin/main` pada `aa181bd` dan PR #3 pada
`b7edc2551abf2c80d3c4188e7917915cce977e18`. Delapan check PR #3 sukses
untuk SHA tersebut. Review decision kosong dan PR masih terbuka. PR #1
juga masih terbuka. Worktree `cozy/model-engineering` memakai head PR #3
sebagai basis yang juga digunakan worktree Agent 2. Pemilik memberi
Agent 1 versi 0.2.3 untuk draft PR ke cozy/m2-gateway. Checkout gateway
lokal juga memuat 0.2.3 yang belum di-commit. Rekonsiliasi saat integrasi
diperlukan. [PR #3](https://github.com/YanIanZ/CozyCarbonara/pull/3) ·
[PR #1](https://github.com/YanIanZ/CozyCarbonara/pull/1)

Checkout asal memiliki perubahan lintas sesi pada runtime, konfigurasi,
launcher, engine, docker, versi dan release docs. Agent 1 membawa patch
model, probe dan laporan model yang dimilikinya ke worktree. Handoff
memakai kontrak manifest. Agent 2 memiliki consumer, aktivasi, dan
runtime; perubahan ini tidak membundel perubahan produk mereka.
Perangkat referensi Apple M2 arm64 memiliki unified memory 16 GiB.
Q0 terverifikasi pada pin. Kontrol CozyQwen native v1 sudah lulus parity
lokal EOS dan QSA. Hasil historis Q1 lintas build ditolak. Hasil historis
Q2 memakai satu fixture dan satu pasangan overhead.

| Task | Owner | Status | Bukti atau batas |
|---|---|---|---|
| C0 ledger dan T0 audit sumber | Agent 1 | VERIFIED | [Ledger](model-ledger.md) |
| Kontrak manifest | Agent 1 | VERIFIED | [Schema dan fixture](model-manifest.md) |
| C1 model target dan MTP/visi | Agent 1 | BLOCKED | Pemuatan full checkpoint dan native bank target belum tersedia. [Matriks](COZYMIND_ARCHITECTURE.md) |
| C2 dan T2 mekanisme prototipe kecil | Agent 1 | VERIFIED | [Smoke training](model-training.md) |
| T5 training bank 5B dan ekspor Qwen4 | Agent 1 | BLOCKED | Menunggu kompatibilitas C1 dan resource training yang disetujui. |
| Q1-A matched dan Q2-A | Agent 1 | VERIFIED | [Tiga fixture CPU](model-cpu.md), tiga repeat, hash shard sebelum/sesudah dan trace lengkap. |
| Q1 penyebab historis | Agent 1 | BLOCKED | Selisih terulang, node awal teramati, belum ada isolasi sampai operasi penyebab. |
| Q2-B dan C | Agent 1 | ACTIVE | Trace penuh gagal batas overhead. Sampling memenuhi median, p95 masih tinggi. Probe kernel CPU terpisah. |
| C3 kualitas | Agent 1 | BLOCKED | Smoke 0/12, belum ada evaluasi Qwen4 dengan bank. |
| T1 | Agent 1 | VERIFIED | Validasi terbatas mod17, consent, label, duplikat komutatif dan digest split. |
| T3–T4 | Agent 1 | BLOCKED | Perlu SFT berkualitas, pasangan berizin dan verifier terisolasi. |
| T6–T8 | Agent 1 | ACTIVE | Export, manifest, merge dan evaluasi toy lokal. Aktivasi, preference loop dan suite target tertahan. |
| Q5–Q10 | Agent 1 | TODO | Belum lolos gate Q3/Q4. Cache production dan aktivasi milik Agent 2. |
| Q3/Q4 kualitas dan biaya | Agent 1 | TODO | Perlu evaluasi precision dan I/O terkontrol sesudah Q1/Q2. |

Gate rilis membutuhkan evaluasi Qwen4 before/after yang lulus, review
independen, dan branch integrasi yang disepakati. Smoke serta probe
tetap menghasilkan bukti lokal yang bisa digunakan tanpa deployment.

## Update v3.3 · v0.2.4

Pemilik menyetujui Agent 1 memegang 0.2.4 pada PR #4. [Ledger G5](../GOAL.md)
menggantikan kriteria rilis adapter lama. [U-M0 sampai U-M5](COZYQWEN_UNIFIED_ARCHITECTURE.md)
dan [G0 sampai G4](model-anchor.md) memisahkan bukti toy dari target penuh.

- Q1/Q2 [chat-boundary](../reports/qwen4/chat-boundary/metrics.json) memakai
  BOS/EOS teks 248044, awal pesan 248045 dan akhir pesan 248046. Tiga repeat
  per build dan tiga pasangan warm memberi parity exact dengan 2.520 pilihan
  expert per ON. Overhead median +8,05%, belum lulus target full trace.
- Q3 [sensitivitas validasi](../reports/training/unified-v2/precision.json)
  membulatkan satu tensor toy ke BF16 sebelum eksekusi F32. Seluruh 20 tensor
  per seed diuji. Tidak ada perubahan argmax pada 20 contoh validasi.
  Galat terbesar muncul pada residual_logit, 1,316 dan 0,722. Belum ada
  kernel BF16 atau pengukuran konversi Qwen4.
- Q4 [locality](../reports/qwen4/ple-locality.json) memakai metadata
  shard pertama dengan rumus llm_graph_input_qwen4exp_ple::set_input
  di src/models/qwen4exp.cpp. Rentang head mencakup 160.003.086 dari
  160.003.584 baris fisik. EOS memotong pendahulu untuk token berikutnya.
  Repeat16 memiliki 200 akses berulang dari 288. Tidak ditemukan collision
  antar konteks berbeda pada fixture kecil ini. Ini hitungan referensi.
  Verifikasi ID hook runtime dan I/O warm/cold tetap TODO.
