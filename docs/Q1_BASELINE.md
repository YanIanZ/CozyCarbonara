# Q1 — Runner referensi dan pembanding

Status: **ACTIVE**. Baseline HTTP tersedia. Gunakan kontrol native untuk membandingkan logits.

## Tujuan

Membangun runner referensi yang menghasilkan pasangan hasil Qwen4 nyata yang
bisa diulang: build upstream (llama.cpp 1.2.0 b13368, commit 7b923e60a) versus
varian riset dari commit sama, dengan input token identik.

## Parameter baseline HTTP

| Variabel | Nilai |
|---|---|
| Model | unsloth/Qwen4-35B-A3B-GGUF rev 3260a77d, UD-IQ2_XXS 2 shard |
| sha256 shard 1 | a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b |
| sha256 shard 2 | 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 |
| Backend | llama-server 1.2.0 b13368 (homebrew), Metal ngl=99 atau CPU ngl=0 |
| Konteks | 2048 (baseline), n_parallel=1 |
| Sampling | seed tetap, temperature/top_p terkunci di request |
| Tokenizer | template qwen4 bawaan llama-server |

## Baseline HTTP tersimpan (23 Desember 2026)

| Log Metal | Prompt (34 token) | Decode (54 token) | Total |
|---|---|---|---|
| [metal](../reports/qwen4/q1/run-metal.meta) | 34,79 tok/s | 5,14 tok/s | 11,28 s |
| [metal2](../reports/qwen4/q1/run-metal2.meta) | 25,48 tok/s | 2,73 tok/s | 20,74 s |

Angka lama untuk 23 + 10 token tidak punya pasangan log yang setara.
Jangan gunakan hasil HTTP ini sebagai pembanding kecepatan probe CPU.

## Kontrol native CozyQwen

Pada macOS arm64, pasang llama.cpp Homebrew dan build riset lokal dengan
Metal tersedia dari revisi 7b923e60a yang sama. Runner mengharapkan pustaka
dinamis dan llama-server riset di `build/bin`. Pastikan kedua build berasal
dari source yang diaudit. Pemeriksaan otomatis hanya memeriksa awalan commit
dalam keluaran versi server dan merekam hash libllama yang ditautkan.
Jalankan satu eksperimen per perangkat.

```sh
python3 -B scripts/test_q1_compare.py
python3 scripts/q1_compare.py reports/qwen4/q1-native
```

Perintah kedua membutuhkan kedua shard lokal. Opsi `--models` memilih
direktori bobot, `--research` memilih root source riset, dan `--brew` memilih
direktori opt Homebrew. Gunakan direktori hasil baru untuk setiap eksperimen.
Runner memeriksa SHA-256 kedua shard sebelum dan sesudah pengukuran.
Tidak ada unduhan atau perubahan bobot. Penggunaan mmap tetap dapat
menyebabkan page fault dan swap di mesin 16 GB.

Probe `scripts/q1_logits.cpp` memanggil `llama_process` lalu
`llama_get_logits_ith` langsung dengan input ID tetap
`[248045, 872, 198, 9707]`. Dua token pertama masuk sekaligus untuk prefill,
dua sisanya satu per langkah. Probe mengukur tiga baris logits penuh per
pengulangan tanpa template, sampling, atau generasi bebas. CPU empat thread,
konteks 2048, batch dan ubatch 16, mmap lazy dan repack mati. Setiap
pengulangan memakai konteks baru, satu pemuatan bobot per build.

- Tiga pengulangan upstream menentukan toleransi berupa nilai maksimum
  galat absolut terhadap pengulangan pertama. Jika top-1 berubah, hentikan
  sebelum menguji kandidat. Simpan toleransi di `reference.json`.
- Satu pengulangan riset harus mempertahankan top-1 pada seluruh langkah
  dengan galat absolut maksimum dalam toleransi. Tolak nilai non-finite
  atau ukuran tensor tidak cocok. Exit code nonnol juga menandai penolakan.
- `metrics.json` menyimpan biaya muat, inisialisasi konteks, waktu tiap
  langkah, hash baris float32, top-1, dan keputusan. Logits mentah berada
  di direktori temporer dan dihapus saat selesai. Periksa log stderr
  sebelum membagikannya karena backend dapat mencetak path lokal.

Uji ini mengukur kesesuaian dua build libllama pada fixture singkat.
Perbedaan kompiler dan pustaka ggml dapat memengaruhi numerik. Server dan
hook khusus server tidak dijalankan. Hasil tidak membuktikan percepatan,
kualitas tugas, atau kesetaraan presisi penuh.

## Smoke test HTTP terpisah

`bash scripts/q1_baseline.sh cpu 0` atau `bash scripts/q1_baseline.sh metal 99`
menyimpan waktu dan hash respons HTTP lengkap di `reports/qwen4/q1/`.
Hash tersebut juga mencakup metadata yang berubah setiap permintaan.
Gunakan label unik untuk menghindari penimpaan hasil sebelumnya.

## Q2 • Hook router CPU

```sh
python3 -B scripts/q1_compare.py --trace reports/qwen4/q2-repeat
```

Opsi ini memakai satu libllama lokal untuk mengisolasi efek hook. Jalankan
probe tanpa kode hook tiga kali, lalu probe terinstrumentasi dengan callback
mati dan hidup bergantian satu kali masing-masing. `RouterTrace::capture`
memakai `llama_context_params.cb_eval` pada tensor berakhiran nomor layer
di `src/llama-graph.cpp`. Ambil entropy probabilitas sebelum seleksi
(`ffn_moe_probs`), hitung ID terpilih (`ffn_moe_topk`) dan catat waktu
hingga agregasi (`ffn_moe_out`). Interval ini mencakup FFN dan sinkronisasi.
Waktu kernel dispatch tersendiri belum diukur. Hook tidak dipasang di server.

Kontrol mengharapkan 40 layer, 8 pilihan per token dan 3 interval per layer.
Layer 0–38 memproses 4 token, layer 39 memproses 3 karena `crop_before_nextn`
di `src/models/qwen4exp.cpp` membuang baris tanpa output sebelum FFN terakhir.
Simpan hitungan agregat di `layers.json`. Tidak ada tensor aktivasi mentah
di laporan. Ulangi tanpa `--trace` untuk pembandingan dua build Q1.
