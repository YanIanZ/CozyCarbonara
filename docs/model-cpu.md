# Kontrol numerik dan trace CPU v0.2.3

Pin llama.cpp `7b923e60af99239b876f33c192b736623ab573cf`. Jalankan secara
serial dengan slot eksklusif pada M2 arm64. Siapkan clone lokal dan dua
shard registry di luar Git. Gunakan direktori run baru pada disk dengan
ruang untuk build, log, dan logits sementara. Semua eksperimen CPU ini
memakai token numerik tetap tanpa template, sampling, atau sisipan BOS.
`248045` adalah awal pesan dan `248044` batas EOS pada fixture, bukan
bukti parity tokenizer lengkap. Konteks 2048, batch dan ubatch 16,
4 thread, KV F16, mmap lazy, extra buffers OFF, GPU 0, offload operasi
dan KQV OFF. Setiap repeat membuat konteks baru.

```sh
export RUN=/path/to/new-run
export SRC=/path/to/local-llama.cpp
export M=/path/to/verified-models
mkdir "$RUN"
scripts/q1_build_pair.sh "$SRC" "$RUN/pair"
A="$RUN/pair/a"
B="$RUN/pair/b"
c++ -std=c++17 -I"$A/ggml/include" scripts/q2_trace_test.cpp \
  -L"$A/build/bin" -Wl,-rpath,"$A/build/bin" -lggml-base -o "$RUN/fault"
"$RUN/fault"
python3 -B scripts/q1_matched.py --source "$A" --libs "$A/build/bin" \
  --other-lib "$B/build/bin" --build-cache "$A/build/CMakeCache.txt" \
  --require-matched-builds --models "$M" --output "$RUN/matched" --pairs 10 --long-pairs 2
scripts/q1_cpu_variant.sh "$A" no-fp16 "$RUN/no-fp16"
scripts/q1_cpu_variant.sh "$A" kernel "$RUN/kernel"
python3 -B scripts/q1_cpu_bisect.py --source "$A" --variants "$RUN" \
  --models "$M" --output "$RUN/bisect"
python3 -B scripts/q2_sampling.py --source "$A" --models "$M" --output "$RUN/sampled"
```

Perbandingan historis memerlukan build riset lama dan Homebrew asli.
Gunakan hanya bila hash cocok dengan [laporan lama](../reports/qwen4/q1-native/metrics.json).
Build lama memiliki perubahan server di luar src, ggml dan include.
Dua checkout bersih A dan B memakai Release, Apple Clang 21, Metal dan
OpenMP OFF. Runner membandingkan digest perintah kompilasi dan linker
dengan root source dinormalisasi lalu memeriksa library yang dimuat.
Hash sumber, binary dan library terdapat di [laporan A/A](../reports/qwen4/q1-matched/metrics.json).
Log lokal berisi path dan tidak dipublikasikan.

```sh
python3 -B scripts/q1_matched.py --source "$SRC" --libs "$SRC/build/bin" \
  --build-cache "$SRC/build/CMakeCache.txt" --other-lib /opt/homebrew/opt/llama.cpp/lib \
  --other-ggml /opt/homebrew/opt/ggml/lib --diagnose --models "$M" \
  --fixture short --pairs 0 --output "$RUN/diagnosis"
```

## Q1-A

Toleransi nol dikunci dari repeat noise 0. Setiap baris harus memuat
248.320 float finite identik sampai bit tanda nol. Posisi logit dimulai
dari prefill − 1 dan berakhir di token terakhir. Metrik tambahan meliputi
galat absolut, relatif dengan denominator minimal 1e−6, cosine, KL dan
irisan top-5. A/A memakai tiga repeat di setiap build. Kedua shard
diverifikasi sebelum dan sesudah setiap eksperimen.

[Diagnosis](../reports/qwen4/q1-matched/homebrew.json) mengulang semua
hash baris historis pada kedua sisi. Arah KL adalah riset terhadap
Homebrew. Max abs 2,119467, mean abs 0,158166, cosine minimum 0,975411,
KL maksimum 0,120598, top-1 1/3, irisan top-5 100%. Observer diagnostik
menghasilkan logits identik dengan OFF di masing-masing build.
Perbedaan pertama di antara 1.344 observasi muncul pada posisi 1 di
`attn_output-0` F32 [128,32,2,1]. FNV-1a hanya fingerprint debugging.
Tahap yang belum diamati sebelum node itu masih mungkin menjadi penyebab.
Homebrew memilih plugin apple_m2_m3, OPENMP aktif dan tanpa FP16_VA
pada system info. Riset lama melaporkan FP16_VA dan tanpa OPENMP.
Loader juga memeriksa plugin M1 dan M4 saat discovery.

## Q2-A/B

| Fixture | Prefill + decode | Baris logits | Pilihan per ON | Pasangan warm | Median overhead |
|---|---:|---:|---:|---:|---:|
| [short](../reports/qwen4/q1-matched/short-layers.json) | 2 + 2 | 3 | 1.272 | 10 | +11,91% |
| [repeat16](../reports/qwen4/q1-matched/repeat16-layers.json) | 16 + 2 | 3 | 5.640 | 2 | −10,67% |
| [eos-qsa](../reports/qwen4/q1-matched/eos-qsa-layers.json) | 10 + 3 | 4 | 4.088 | 2 | +11,23% |

Semua repeat dan ON/OFF bit-exact. Probe membaca ne/nb, F32 probabilities
dan I32 IDs hanya pada buffer host selama callback. Validasi menuntut
40 layer, 256 kandidat, 8 ID unik per row dan agregat lengkap. Layer
terakhir memakai satu row per output, layer lain semua token.
`ggml/src/ggml-backend.cpp` memanggil ask untuk menentukan batas,
melakukan sinkronisasi, lalu memanggil observer. False setelah komputasi
menghentikan split. Probe menolak run bila callback error. Untuk backend
di luar CPU pilih OFF sebelum membuat konteks. Jangan melanjutkan state
yang sudah mengalami error.

Pasangan pertama dilaporkan terpisah, tanpa flush page cache. Pasangan
warm bergantian ON/OFF dan OFF/ON. Rasio memakai jumlah waktu langkah,
tanpa load atau konstruksi konteks. Short mencatat p95 +59,95% dan MAD
3,11 poin persentase. Median prefill 108,04 → 115,25 ms, dua langkah
decode 130,33 → 150,31 ms. RSS puncak proses bersama 7.403.765.760 byte.
Median minor faults 7.735,5 → 11.571,5 dan major faults 0 → 0. Swap
sistem naik 4.708,81 → 6.014,25 MiB selama seluruh suite. Server lain
tetap resident. Kompilasi lokal berlangsung pada sebagian fixture panjang.
Dua pasangan panjang hanya bukti cakupan. Angka negatif tidak membuktikan
speedup. **Trace penuh gagal target median ≤3%**. Pertahankan OFF.

## Q2-C dan kontrak Agent 2

Namespace `native` memakai layer 0–39 dan ID 0–255. Simpan bank
`cozymind` terpisah dengan ID lokal dan config hash sendiri. Kunci
minimal mencakup digest artefak, ABI, bank, layer, expert, dtype/quant
dan device. `expert_counts` bersifat agregat, sehingga urutan waktu atau
reuse distance tidak dapat direkonstruksi. Jangan gunakan sebagai trace
urutan untuk replay. `probs_to_topk_s`, `topk_to_output_s` dan
`routed_to_shared_s` adalah interval callback tersinkronisasi, termasuk
overhead scheduler. Yang terakhir mengukur hingga gate shared expert.
Tidak ada klaim durasi kernel berdasarkan ketiga interval ini.

Patch terpisah [q2-cpu-mmid](../native/q2-cpu-mmid.patch) hanya aktif
dengan COZY_Q2_KERNEL. Dispatch mengukur reset dan pengelompokan row
oleh thread 0. Kernel mengukur loop expert sampai barrier tambahan
sebelum scale. Ada bias sinkronisasi dan resolusi mikrodetik. Laporkan
berdasarkan bentuk row karena prefill terakhir juga memiliki satu row.
Jangan gunakan build instrumentasi untuk mengukur overhead production.
Rollback cukup memilih library A dan probe tanpa callback. Metal,
CUDA, konteks panjang, cold cache terkontrol dan integrasi production
masih BLOCKED.

## Hasil isolasi dan sampling

[Substitusi library CPU](../reports/qwen4/q1-matched/cpu-bisect.json)
mempertahankan semua hash library lain. Tiga repeat dengan
`-U__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` menghilangkan FP16_VA dari
system info tetapi menghasilkan baris identik dengan riset. Hipotesis
bahwa flag itu sendiri cukup untuk mereproduksi Homebrew ditolak.
Patch kernel memberi hasil numerik yang sama pada tiga repeat. Ada 351
operasi dua row dan 729 operasi satu row, sesuai tiga proyeksi × 40
layer × tiga langkah × tiga repeat dan crop terakhir. Median grouping
0 µs dan p95 1 µs di kedua kelompok. Resolusi timer membatasi interpretasi.
Median loop expert termasuk barrier 358 dan 177 µs, p95 10.670 dan
1.915 µs. Ukuran ini tidak mencakup semua operasi FFN.

[Sampling](../reports/qwen4/q1-matched/sampling.json) membandingkan enam
konteks OFF dengan enam konteks yang salah satunya ON. Sepuluh pasangan
berganti urutan, posisi ON berputar. Dua proses menjalankan masing-masing
satu pasangan warm-up dan 60 konteks pengukuran. Semua 124 konteks
bit-exact, cakupan 40 layer diperiksa untuk konteks ON. Median tambahan
waktu langkah per blok +0,879%, p95 +15,378%, MAD 4,994 poin persentase.
Median sampling memenuhi target awal. Biaya satu permintaan ON dan
tail latency tetap menjadi kendala. Sampling tetap opt-in di probe.

## Pemisahan libllama dan ggml

[Kontrol silang](../reports/qwen4/q1-matched/llama-only.json) mempertahankan
seluruh hash ggml A dan mengganti hanya libllama dengan hash Homebrew
`eb90dba3…`. Ketiga repeat tetap bit-exact dengan A. Dengan **libllama
Homebrew yang sama**, mengganti stack ggml A dengan stack Homebrew pada
diagnosis awal menghasilkan kembali tiga hash Homebrew historis.
Perbedaan terisolasi pada stack ggml dan backend yang dipilih dalam
konfigurasi ini. Pemisahan libggml-base, plugin CPU, OpenMP dan kode
operasi spesifik masih BLOCKED. Jangan mengaktifkan substitusi campuran
di runtime.

```sh
mkdir "$RUN/llama-only"
ln -s /opt/homebrew/opt/llama.cpp/lib/libllama.*dylib "$RUN/llama-only/"
ln -s "$A"/build/bin/libggml*.dylib "$RUN/llama-only/"
python3 -B scripts/q1_matched.py --source "$A" --libs "$A/build/bin" \
  --build-cache "$A/build/CMakeCache.txt" --other-lib "$RUN/llama-only" \
  --models "$M" --output "$RUN/llama-compare" --fixture short --pairs 0
```

Sesi sebelum rebuild juga mencatat overhead full trace +10,32% median
pada 10 pasangan. Hash probe sesi itu berbeda dan angka tersebut tidak
digabungkan dengan hasil run baru.
