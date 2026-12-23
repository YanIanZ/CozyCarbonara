# CozyQwen · satu checkpoint dan satu graf

## Keputusan v3.3

Kontrak rilis mengharuskan satu instans `cozyqwen`, seluruh bobot native
dan tambahan dalam paket yang sama, serta satu tokenizer, riwayat dan
aliran logit. ID publik CozyQwen-40B dicadangkan untuk artefak yang
diterima pemilik. **Status target UNTRAINED, BLOCKED**. Patch pengenalan
arsitektur v1 dan adapter pada 0.2.3 hanya kontrol riset. RapidInfer
menjalankan graf dan tidak menyediakan bobot kedua.

[Ledger](model-ledger.md) dan [matriks C1](COZYMIND_ARCHITECTURE.md)
mencatat asal tensor. [Checkpoint resmi](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
berlisensi Apache-2.0. Simpan notices dan semua komponen pada migrasi
penuh. Jalur GGUF teks pada pin Unsloth digunakan untuk kontrol.
Model kecil di bawah berasal dari data sintetik dan tidak mewarisi Qwen4.

| Komponen target | Parameter unik |
|---|---:|
| Primary bawaan | 35.037.607.040 |
| 1.600 expert + router | 5.036.441.600 |
| Gate skalar × 40 | 40 |
| Usulan Anchor 2048 × 2048 tanpa bias, satu proyeksi bersama | 4.194.304 |
| Tambahan dengan Anchor | **5.040.635.944** |
| Primary dengan Anchor | 40.078.242.984 |
| Tabel PLE dan MTP tersimpan tersendiri | 21.339.083.520 |
| Bahasa dengan Anchor | **61.417.326.504** |
| Visi terpisah | 446.571.248 |

Deviasi tambahan +0,81271888%. Satu proyeksi terpisah per layer akan
melampaui toleransi. Proyeksi bersama memakai embedding dari posisi
tujuan yang disahkan. Hitung sekali per revisi, gunakan ulang hanya
dalam sesi dan revisi yang sama. Biaya proyeksi 4.194.304 MAC per
refresh ditambah 81.920 penjumlahan per token di 40 layer. Bobot
tambahan terpilih per token dengan gate tanpa refresh adalah 129.105.960
atau 254.935.080 untuk top-1 atau top-2. Bobot tambahan BF16 memerlukan
10.081.271.888 byte, estimasi AdamW 16 byte per elemen mencapai
80.650.175.104 byte sebelum base, aktivasi, workspace dan joint training.
Ini perhitungan desain, bukan hasil pengukuran target.

## U-M0 sampai U-M3 · kartu model CozyQwen-Toy

Profil riset `cozyqwen` versi graf 2, ABI `cozy-cpu-toy` 1. Implementasi
[Python](../scripts/cozyqwen_unified.py) dan [C++](../native/cozyqwen_toy.cpp)
menjalankan attention kausal, empat stream dengan mix/inject, routed
MoE 3→2, shared FFN, bank CozyMind 4→1, Anchor opsional dan satu LM head.
Tidak ada PLE, QSA, DeltaNet, MTP atau visi pada fixture ini. Bypass
melewatkan komputasi bank dengan tensor tetap tersedia untuk pengujian.
Runtime stabil harus menolak profil toy.

1. Migrasi memeriksa SHA-256 file F32 dari eksperimen mod17, nama,
   bentuk, dtype dan nilai finite. Semua kunci bawaan dipetakan identik.
   Tambahan mencakup `cozymind.bank.{gate,up,down,router.weight}`,
   `cozymind.residual_logit` dan `anchor.weight`. Loader memeriksa semua
   20 tensor. Ledger toy 3.864 bawaan + 2.369 bank/gate + 256 proyeksi
   = 6.489 elemen. Tidak ada tied weight.
2. Setelah HC native, hidden logis berukuran 16 ditambah proyeksi
   embedding tujuan saat posisi kausal mengizinkan. Router dan expert
   menerima hidden terkondisi itu. Residual memakai sigmoid skalar dan
   injeksi kembali ke empat stream. Anchor OFF menghilangkan proyeksi.
   Bypass penuh diuji terhadap source sebelum training. Sesudah joint
   training head telah berubah sehingga bypass bukan rollback.
3. [Training](../scripts/train_unified.py) membekukan semua tensor awal
   selama 40 langkah. Fase kedua mengubah bank dan `final.weight`
   selama 20 langkah. AdamW tanpa weight decay, lr 0,02 lalu 0,008,
   clipping 2, auxiliary routing 0,02. Kontrol tanpa Anchor membekukan
   proyeksi dan tidak menggunakannya. Hanya arm Anchor yang diekspor.
4. Satu file F32 27.524 byte, config, tokenizer ID, manifest, inventaris,
   kartu dan laporan lokal. SHA source hanya lineage. Tidak ada hub,
   loader adapter, atau fetch fallback. [Manifest seed 217](../reports/training/unified-v2/manifest-217.json)
   adalah salinan bukti. Path relatif dalam manifest berlaku di paket
   lokal. Pin digest manifest dari receipt tepercaya sebelum load.
   Hash tidak memberi otorisasi distribusi.

## U-M4 · bukti offline

[Harness](../scripts/verify_unified.py) menjalankan executable macOS dari
folder baru yang hanya berisi executable, bobot, config, tokenizer dan
manifest. Sandbox menolak network, fork, penulisan serta akses direktori
sumber, model, home dan temporary lain pada host uji. Symlink ke bobot
asli di luar folder ditolak. Library sistem tetap tersedia. Uji ini
tidak mengklaim isolasi lintas OS. C++ membaca safetensors dan memelihara
K/V secara inkremental dari token pertama sampai akhir. Python menghitung
prefill penuh. Reset antarkasus, cancel sebelum request dan urutan ulang
diuji. Interupsi di tengah kernel masih milik runtime.

[Dua seed](../reports/training/unified-v3-balance/native.json) (v0.2.5;
run [v2](../reports/training/unified-v2/native.json) untuk pembanding)
masing-masing memeriksa 120 request, 5.520 pilihan native dan 1.840
pilihan CozyMind. Semua ID identik. Maksimum galat logit 0,00018311
memenuhi syarat per elemen `abs(error) <= 0.0002 + 0.00002 * abs(native)`.
Angka ini memakai gate F32 toy tersendiri. Q1 exact tetap nol.
[Ringkasan training](../reports/training/unified-v3-balance/summary.json)
memisahkan dua seed dan fase. Ada 2.049/2.625 elemen baru dengan gradien
nonnol per fase serta 272/272 elemen head berubah. Pemilihan expert
pada token prefix saja tidak menjamin gradien dari loss token terakhir.
Jangan mempromosikan model dengan cakupan ini.

## Reproduksi

Siapkan Python 3.12 dari [petunjuk training](model-training.md) dan
checkout A bersih dari [runbook CPU](model-cpu.md). Gunakan direktori
output baru. Perintah Qwen4 dijalankan satu per satu dengan slot host.

```sh
A="$RUN/pair/a"
"$PY" -B scripts/train_unified.py
"$PY" -B scripts/cozytrain.py --steps 24 --output "$RUN/init"
"$PY" -B scripts/train_unified.py --source "$RUN/init/base.safetensors" --output "$RUN/unified"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$A/vendor" native/cozyqwen_toy.cpp -o "$RUN/toy-engine"
"$PY" -B scripts/verify_unified.py "$RUN/unified" "$RUN/toy-engine"
"$PY" -B scripts/unified_precision.py "$RUN/unified"
"$PY" -B scripts/anchor_choices.py --source "$A" --models "$M" --output "$RUN/choices"
"$PY" -B scripts/ple_locality.py --models "$M"
"$PY" -B scripts/q1_matched.py --source "$A" --libs "$A/build/bin" --build-cache "$A/build/CMakeCache.txt" \
  --other-lib "$RUN/pair/b/build/bin" --require-matched-builds --models "$M" \
  --fixture chat-boundary --pairs 3 --long-pairs 3 --output "$RUN/chat-boundary"
```

## U-M5 · keputusan

Karantina seluruh output toy. Rollback memakai versi runtime yang sudah
diterima tanpa aktivasi paket riset. Tahap target membutuhkan checkpoint
presisi training lengkap, loader yang mempertahankan auxiliary, uji C1
dan gradien, persetujuan biaya, training bank dan joint alignment,
konversi native tervalidasi dari presisi training, evaluasi bahasa dan
safety, uji mandiri di perangkat target, review Agent 2 dan persetujuan
pemilik. Tiny F32 tidak membuktikan GGUF custom atau rilis 40B.
