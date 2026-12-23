# Arsitektur native CozyQwen v1

CozyQwen v1 memakai identifier GGUF `cozyqwen` dan kelas loader native
`llama_model_cozyqwen`. Graf kontrol memakai layer Qwen4 yang sama untuk
embedding, PLE, empat aliran hyper-connection, Gated DeltaNet, QSA,
routed/shared experts dan LM head. Loader menerapkan kontrak versi sebelum
memilih eksperimen. Namespace `qwen4exp.*` dipindah ke `cozyqwen.*` saat
packaging. Nama, dimensi, tipe kuantisasi, offset relatif dan byte data
tensor dipertahankan. [Patch native](../native/cozyqwen-v1.patch)

## Audit awal

- `origin/main` tersedia pada `aa181bd`, dengan jalur Q1 produk. Checkout awal `cozy/m2-gateway` berbasis `b7edc25`. Worktree Q0 dan Q1 lokal
  masih di `4ff6df0`. PR #1 dan #3 terbuka. [Daftar PR](https://github.com/YanIanZ/CozyCarbonara/pulls)
- Eksperimen lokal CozyQwen1.2 di checkout gateway memakai shard Qwen4 yang dipin. Profil browser,
  template dan speculative decoding dari riwayat prompt berada di luar
  graf model. Patch PLE produk dan patch arsitektur v1 menyentuh
  fungsi lookup yang sama. Gunakan salah satu pada revisi backend ini.
  [Runtime produk](../Dockerfile) · [Status lama](STATUS.md)
- Checkpoint Qwen4 resmi dipin ke `c93e56b8`, kuantisasi Unsloth ke
  `3260a77d` dan backend ke `7b923e60af99239b876f33c192b736623ab573cf`.
  Q0 mendeskripsikan checkpoint dan pembanding statis. Inventaris GGUF
  aktual berisi 911 tensor pada shard pertama dan satu pada shard kedua.
  Tabel PLE pada shard kedua berdimensi ggml `[128,160003584]` dan memakai
  `IQ4_NL`. Nama paket UD-IQ2_XXS mencakup tensor dengan tipe berbeda.
  [Checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) · [Kuantisasi](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS)
- Metadata GGUF menyatakan 41 layer termasuk satu MTP, konteks native
  1.048.576 token, 256 expert dan delapan routed expert per token. Trunk
  memakai 30 layer rekuren dan 10 layer QSA. Tensor `blk.40.nextn.*`
  tersedia pada shard pertama. Mode MTP memakai graf dan konteks terpisah.
  Tes kualitas dan throughput MTP perlu dijalankan terpisah. [Simbol dan detail layer](QWEN4.md)
- Q1 lama menolak padanan lintas build. Q2 lama membuktikan callback router
  identik dengan kontrol pada satu build dan fixture kecil. Benchmark Q9
  menunjukkan penerimaan draft pada satu tugas salin kode. Pengujian
  tersebut belum mengukur peningkatan reasoning, matematika, akurasi
  coding lintas tugas, ataupun prefill penuh 1M. [Q1/Q2](Q1_BASELINE.md) · [Q9](QWEN11_BENCH.md) · [Uji konteks](Q1_BASELINE.md)

## Kontrak loader

| Metadata GGUF | Tipe | Default atau nilai v1 |
|---|---|---|
| `general.architecture` | string | `cozyqwen` |
| `cozyqwen.schema_version` | uint32 | `1` |
| `cozyqwen.base_architecture` | string | `qwen4exp` |
| `cozyqwen.engram_incremental` | bool | false |
| `cozyqwen.attention_budget` | uint32 | 0, gunakan budget QSA checkpoint |
| `cozyqwen.moe_budget` | uint32 opsional | 0, gunakan jumlah routed expert checkpoint |
| `cozyqwen.delta_joint_norm` | bool opsional | false |
| `cozyqwen.latent_blend_percent` | uint32 opsional | 0, rentang 0–25 |
| `cozyqwen.residual_ffn_percent` | uint32 opsional | 100, rentang 75–125 |

Negosiasi terjadi saat pemuatan model. Engine mendaftarkan arsitektur ini
dan menolak versi skema, basis serta konfigurasi yang tidak didukung.
Model asli `qwen4exp` tetap dapat dimuat via loader upstream pada build
yang sama. Paket v1 memerlukan engine yang memiliki patch ini. M-RoPE,
hybrid memory, pemetaan tensor dan pemilihan graf MTP memakai jalur keluarga
Qwen4. Produk dan paket riset memakai jalur rilis terpisah.

## Eksperimen model

| Eksperimen | Intervensi native v1 | Pertanyaan evaluasi |
|---|---|---|
| CozyMoE | Batasi top-k routed expert dengan budget per model. Shared expert dan normalisasi gate memakai graf asli. | Ukur margin ranking sebelum mencoba budget adaptif per token. Bandingkan kualitas dan penghematan terhadap top-8. |
| CozyEngram | Hitung hash bigram/trigram secara inkremental dan gunakan kembali buffer indeks. | Periksa indeks dan logits setelah EOS, batas ubatch dan token berulang. Ukur biaya lookup terpisah dari prefill. |
| CozyAttention | Ganti batas QSA dengan kelipatan ukuran pool dalam budget asli. Tail causal tetap memakai aturan bawaan. | Ukur retrieval posisi awal, tengah, dan akhir. Attention sink khusus dan policy adaptif memerlukan kontrol tersendiri. |
| CozyDelta | Gabungkan normalisasi Q dan K per kepala dalam satu tensor, lalu buat dua view sebelum update DeltaNet. | Bandingkan logits dan semantik state pada prefill dan decode. Ukur API latency, memory traffic dan backend sign-off sebelum promosi. |
| CozyLatent | Blend hasil mixer terakhir dengan readout residual sebelum blok terakhir. Intervensi berlaku pada LM head. | Bandingkan performa di beberapa tingkat blend pada soal terkunci dengan seed yang sama. |
| CozyResidual | Skala kontribusi FFN pada blok terakhir sebelum injeksi hyper-connection. | Periksa stabilitas numerik, kualitas, dan efek pada trunk yang dibaca oleh MTP. |

Pakai satu toggle per percobaan. Hasil satu fixture menguji bahwa branch
berjalan dan mengukur perubahan logits, penerimaan eksperimen memerlukan
uji kualitas dan biaya tersendiri. Adaptive expert budgets, pemilihan
attention sink berdasarkan sinyal, dan prediksi kualitas dari aktivasi
tetap merupakan pekerjaan riset setelah kontrol awal.

## Reproduksi

Gunakan checkout bersih pada commit backend yang ditetapkan. Simpan
checkpoint sumber di direktori terpisah. Paket kedua memerlukan sekitar
23,4 GB ruang tambahan. Packager memeriksa SHA-256 sumber saat menyalin
payload dan menerbitkan direktori keluaran setelah kedua shard selesai.

```sh
repo=$PWD
git clone https://github.com/ggml-org/llama.cpp.git /path/to/cozy-backend
git -C /path/to/cozy-backend checkout 7b923e60af99239b876f33c192b736623ab573cf
git -C /path/to/cozy-backend apply "$repo/native/cozyqwen-v1.patch"
cmake -S /path/to/cozy-backend -B /path/to/cozy-backend/build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build /path/to/cozy-backend/build --target llama-server --parallel 5
python3 -B scripts/cozyqwen_gguf.py audit /path/to/original-models
python3 -B scripts/cozyqwen_gguf.py package /path/to/original-models /path/to/cozyqwen-v1
python3 -B scripts/cozyqwen_parity.py /path/to/cozy-backend /path/to/original-models \
  /path/to/cozyqwen-v1 reports/qwen4/cozyqwen-v1
```

Probe memakai prefill dua token dan beberapa langkah decode tetap. Paket
kontrol menonaktifkan semua eksperimen. Qwen4 pada engine yang sama
memberi kontrol pertama. `--upstream-lib` dapat membandingkan pustaka
upstream terpisah dengan build yang serasi. Probe memeriksa ID dan skema,
penolakan skema tak dikenal, bentuk dan nilai logits, SHA-256 F32 serta
kesepakatan top-1. Tidak ada template chat atau sampler di jalur ini.
Gunakan satu proses inferensi per perangkat dan direktori laporan baru.
[Runner](../scripts/cozyqwen_parity.py)

Fixture `--fixture qsa` memproses sepuluh token dalam satu prefill, diikuti
decode bertahap. Posisi akhirnya melewati beberapa pool QSA. Bandingkan
setiap varian dengan kontrol yang memakai fixture dan pembagian batch yang sama.

`--metadata-only` menjalankan dry run loader dengan `no_alloc` dan memeriksa
deskriptor MTP. Tambahkan `--reserve-graphs` untuk memeriksa konstruksi
graf trunk dan MTP pada mode tersebut. Keduanya berjalan tanpa menghitung
logits atau mengukur kualitas jawaban.

## Bukti lokal

Build Apple Silicon berhasil memuat Qwen4 asli dan paket CozyQwen v1 dalam
mode tanpa alokasi. Kedua loader melaporkan vocabulary 248.320 token,
40 layer trunk dan satu layer MTP. Loader CozyQwen menolak skema 2.
Engine berhasil membangun graf trunk dan MTP untuk kontrol serta keenam
eksperimen secara terpisah. Packaging memverifikasi SHA-256 kedua shard
sumber. [Inventaris GGUF](../reports/qwen4/cozyqwen-v1/inventory.json) ·
[Hasil konstruksi graf](../reports/qwen4/cozyqwen-v1/graph-reserve.json)

Pada CPU Apple Silicon, kontrol CozyQwen v1 menghasilkan enam baris logits
F32 yang identik bit demi bit dengan Qwen4 asli. Setiap baris berisi
248.320 nilai. SHA-256 output Qwen4 juga sama dengan kontrol upstream yang
sudah direkam sebelum patch arsitektur. CozyEngram dan CozyDelta masing-masing
mempertahankan kesetaraan pada fixture EOS. Kontrol CozyQwen v1, CozyEngram,
dan CozyDelta juga menghasilkan empat baris logits yang identik dengan
kontrol Qwen4 pada fixture QSA. [Hasil logits EOS](../reports/qwen4/cozyqwen-v1/logits-eos.json) ·
[Hasil logits QSA](../reports/qwen4/cozyqwen-v1/logits-qsa.json)

Empat routed expert mempertahankan top-1 pada 1 dari 6 langkah. Blend latent
10% dan skala FFN 90% masing-masing mempertahankannya pada 5 dari 6 langkah.
Budget QSA empat token menghasilkan logits identik pada fixture pendek.
Pada fixture QSA dengan prefill 10 token, budget yang sama mengubah logits
dengan selisih absolut maksimum 2,9874. Top-1 cocok pada keempat langkah
output. Angka ini mengukur perubahan terhadap kontrol. Evaluasi akurasi
tugas, throughput, dan memori masih diperlukan sebelum promosi.
