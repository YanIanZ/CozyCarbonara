# CozyTrain · jalur bobot nyata pada fixture kecil

Toolchain Python 3.12 terpisah dari Rust. Smoke menggunakan CPU satu
thread. Python memproses dataset aritmetika sintetik CC0-1.0 dengan
vocabulary ID 0–16. Loader menerima schema tertutup, memverifikasi label,
memerlukan consent eksplisit, dan menolak duplikat ID, pasangan identik
serta pasangan yang terbalik di semua split. Dataset memiliki 80 train,
12 validation, dan 12 test. Hanya split train menjadi input optimizer.

## Jalankan

```sh
uv venv --python 3.12 /path/to/cozytrain-env
uv pip install --python /path/to/cozytrain-env/bin/python -r scripts/cozytrain-requirements.txt
PY=/path/to/cozytrain-env/bin/python
"$PY" -B scripts/cozytrain.py
"$PY" -B scripts/cozytrain.py --steps 24 --output /path/to/cozymind-run
"$PY" -B scripts/cozymind_native_check.py /path/to/cozymind-run
"$PY" -B scripts/cozytrain.py --method lora --steps 24 --output /path/to/lora-run
"$PY" -B scripts/cozytrain.py --steps 12 --output /path/to/first-half
"$PY" -B scripts/cozytrain.py --steps 12 --resume /path/to/first-half --output /path/to/resumed
```

Default adalah dry-run tanpa bobot. Mode training membuat direktori baru.
Ia mengkalibrasi backbone toy pada target penyalinan token, membekukannya,
lalu mengoptimasi cross-entropy token jawaban dan, untuk CozyMind, auxiliary
loss routing. Checkpoint resume memakai state optimizer dari keluaran lokal
yang dipercaya dan mengunci konfigurasi, seed, hash data dan frozen base.
Inferensi memakai safetensors. Adapter, basis dan artefak LoRA hasil merge
punya manifest dan lineage terpisah. Bobot tetap berada di luar Git.

Gate smoke memerlukan model dasar yang beku, loss dan gradien finite,
delta bobot nonnol, reload bit-exact, dan bypass bit-exact. CozyMind juga
memerlukan perubahan router, semua expert pernah dipilih, dan kesetaraan
ID rute/referensi C++ pada fixture held-out. Pengukuran accuracy dan loss
tetap diterbitkan jika hasil kualitas buruk. Smoke ini tidak menjadi gerbang
promosi model Qwen4.

## Jalur skala target

- T0 audit header dan kode model selesai untuk pin ini. Eksekusi LoRA/PEFT
  pada Qwen4 full precision, MTP dan visi masih perlu pembuktian.
- T1/T2 smoke berjalan untuk dataset aritmetika sintetik. Data coding,
  reasoning dan Indonesia yang berlisensi, held-out lintas kategori,
  dedup korpus, feedback berizin, trainability dan evaluasi Qwen4 target
  tetap terpisah dari fixture kecil.
- T3/T4 memerlukan preference pairs atau verifier tugas yang diperiksa,
  corpus train dan eval terpisah, dan eksekusi test kode tanpa jaringan
  pada sandbox berbatas waktu serta resource.
- T5/T6 memerlukan full checkpoint yang dipin, retensi auxiliary,
  hardware dan biaya yang disetujui, ekspor immutable, serta pemeriksaan
  kualitas sesudah konversi dan kuantisasi. GGUF IQ2 sumber dipakai untuk
  kontrol inferensi.
- T7/T8 memakai evaluasi beku, lineage immutable, persetujuan manusia dan
  rollback yang dijalankan pemilik runtime. Artefak smoke berstatus riset.

[Ledger dan blokir full checkpoint](model-ledger.md) · [Kontrak artefak](model-manifest.md) ·
[Gate native CozyMind](COZYMIND_ARCHITECTURE.md)

## Hasil smoke v0.2.3

Jalankan dengan checkout A dari [runbook CPU](model-cpu.md), Python yang
sama dan direktori output baru di luar repo.

```sh
"$PY" -B scripts/cozytrain_smoke.py --output "$RUN/toy" --ggml "$RUN/pair/a"
"$PY" -B -m unittest discover -s scripts -p 'test_*.py'
"$PY" -B fixtures/model-manifest/test_schema.py
```

[Hasil 24 langkah](../reports/training/toy-smoke.json) memakai seed 217,
satu batch 80 pasangan dua token per langkah, AdamW 0,02, clipping 2,0 dan
bobot auxiliary 0,02. Target adalah token berikutnya, jumlah modulo 17.
Split terikat digest dan pasangan komutatif dihitung sekali. Semua varian
memakai tensor dasar identik. Inisialisasi copy menyalin proyeksi dan
router expert native toy secara siklik lalu menambah noise Gaussian
σ=0,005. Parameter tetap independen. Mode random memakai Xavier pada
proyeksi expert. Semua kombinasi memakai empat expert tambahan.

| Injeksi | Top-k | CE test random sebelum → sesudah | CE test copy sebelum → sesudah |
|---|---:|---:|---:|
| post_ffn | 1 | 67,597 → 25,465 | 104,673 → 26,226 |
| post_ffn | 2 | 67,584 → 28,425 | 114,081 → 24,404 |
| parallel_ffn | 1 | 65,652 → 49,514 | 67,426 → 56,363 |
| parallel_ffn | 2 | 65,649 → 46,766 | 67,913 → 54,154 |

**Kualitas ditolak.** Base memiliki CE test 65,633. Base, kedelapan
kandidat dan LoRA sama-sama benar 0/12 pada argmax test. Fixture kecil ini
hanya memeriksa mekanisme training. Skor test tidak boleh digunakan untuk
memilih arsitektur. Backbone dilatih menyalin token sehingga logit awal
sangat yakin pada jawaban yang salah. Copy memperburuk CE awal terutama
pada post_ffn. Uji kapasitas dan data baru perlu memakai validation untuk
pemilihan dan test baru yang dibekukan sebelum evaluasi.

Pada post_ffn top-1 random, 2.369/2.369 elemen menerima gradien nonnol
dan berubah. Empat hitungan rute kumulatif adalah 659, 975, 1.437 dan 769.
Reload, bypass dan resume 12+12 lulus. Kontrol LoRA rank 2 menargetkan
`query.weight` dengan 64 parameter. Merge F32 memiliki selisih maksimum
2,0981e-5 pada logits dan lulus toleransi gabungan yang ditetapkan di
trainer. [Graf ggml](../native/cozymind_ggml.cpp) menjalankan softmax,
argsort, gather, tiga proyeksi MUL_MAT_ID, SwiGLU dan agregasi berbobot.
Untuk delapan kandidat, ID sama dengan PyTorch dan galat logit maksimum
ggml 1,669e-5 dengan atol/rtol 2e-5. HC dan head tetap di PyTorch.
Adapter riset tetap lokal. Loader native menolak dimensi selain profil toy.

## Rencana resource yang belum disetujui

Anggaran fase A untuk 40 skalar tambahan dan bank penuh mencapai
80.583.066.240 byte pada asumsi 16 byte per parameter baru. Base beku
membutuhkan sekitar 113,65 GB. Contoh 4 GPU 80 GB dengan FSDP full shard
merata memakai sekitar 48,56 GB/GPU sebelum all-gather, aktivasi, cache
dan fragmentasi. Uji alokasi satu layer dulu, checkpoint aktivasi per
blok dan mulai dari microbatch 1 × 512 token. Pilot 1.000 update dengan
akumulasi 8 pada empat rank data-parallel setara 16.384.000 token tanpa
padding. Ini anggaran pilot, belum estimasi kebutuhan konvergensi.
Sediakan dua snapshot optimizer/bank dan satu base, minimal 275 GB
sebelum dataset, export, temporary atau redundansi. Simpan sampler,
RNG, shard map, optimizer dan langkah global. Verifikasi resume pada
pilot sebelum ekspansi. Harga pilot dalam USD dihitung sebagai
`4 × tarif GPU per jam × 16.384.000 / (3600 × throughput token/detik klaster)`
ditambah penyimpanan dan I/O. Tarif dan throughput belum tersedia.
Tidak ada alokasi GPU atau persetujuan biaya.

Jaga seluruh backbone termasuk PLE, MTP dan visi tetap beku pada fase A.
Ukur KL terhadap teacher berizin dan kualitas kategori secara terpisah.
Fase B hanya dibuka dengan ablation pendukung. Fase C harus menguji
preservasi tensor, ekspor presisi training sebelum konversi, dan regresi
kuantisasi dari bobot sumber. Kandidat gagal dikarantina di direktori
run. Tidak ada pembaca chat atau aktivasi otomatis.
