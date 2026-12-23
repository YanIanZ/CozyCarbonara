# CozyMind C0 dan pemeriksaan kompatibilitas T0

Ledger membaca semua 33 header safetensors dari revisi
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. Ini memerlukan 198.656 byte
dari shard lewat HTTP Range. Kode menolak respons di luar rentang dan
memeriksa nama terhadap indeks, ukuran berdasarkan bentuk dan dtype, serta
cakupan offset yang berurutan. Total payload hasil inventaris cocok dengan
113.646.523.896 byte di indeks. Lisensi checkpoint adalah Apache-2.0.
[Checkpoint Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) ·
[Ledger JSON](../reports/training/cozymind-ledger.json)

## Tensor yang tersimpan

| Kelompok | Tensor | Elemen | Definisi |
|---|---:|---:|---|
| Trunk, embedding input, LM head | 965 | 35.016.578.176 | Seluruh bobot bahasa utama sebelum komputasi PLE |
| Komputasi PLE | 6 | 21.028.864 | Proyeksi, norm dan convolution PLE. Masuk hitungan primary |
| Tabel n-gram PLE | 128 | 20.480.458.752 | 128 bagian, masing-masing berukuran 1.250.028 × 128 |
| MTP | 31 | 858.624.768 | Layer prediksi dan proyeksi khusus MTP |
| Visi | 333 | 446.571.248 | Encoder dan merger visual |
| Buffer integer PLE | 3 | 35 | Multiplier, offset dan ukuran kosakata. Dikecualikan dari hitungan parameter |

Ada 1.463 tensor BF16 dan tiga buffer I64. Total primary **35.037.607.040**.
Total bahasa dengan tabel PLE dan MTP **56.376.690.560**. Total termasuk
visi **56.823.261.808**. Input embedding dan LM head mempunyai penyimpanan
terpisah dengan bentuk `[248320, 2048]` dan `tie_word_embeddings=false`.
Konfigurasi MTP memakai `mtp_use_dedicated_embeddings=false`. Ledger
menghitung elemen unik yang tersimpan dan menghitung bobot bersama sekali.
Hitungan ini menjelaskan mengapa MTP pada revisi ini memakai sekitar 0,859B
elemen tersimpan sendiri meski kartu model menyebut kapasitas MTP sekitar
2B. Keanggotaan tensor di optimizer saat training harus diperiksa pada
runtime. [Konfigurasi yang dipin](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) ·
[Indeks tensor](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json)

Dua shard GGUF UD-IQ2_XXS lokal memiliki 23.396.782.368 byte dan 912
tensor. Jumlah elemen logis tensor adalah **56.376.690.560**, sama dengan
total bahasa dari ledger safetensors. Tabel PLE `[128,160003584]` dalam
urutan dimensi ggml memakai IQ4_NL pada shard kedua. Shard pertama
mencatat satu layer MTP dengan 30 tensor bernama `blk.40.*`. Format GGUF
mencakup F32, BF16, F16, Q8_0 dan beberapa tipe IQ/K. Audit ini mencatat
digest rujukan shard dari registry. Pengujian acceptance MTP dan input
multimodal masih **BLOCKED**. Dua shard ini adalah jalur teks dan tidak
menyertakan artefak projector visi. [Kuantisasi Unsloth yang dipin](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS) ·
[Audit native](QWEN4.md)

## Anggaran CozyQwen-40B research

| Ukuran desain | Nilai |
|---|---:|
| Lebar hidden × lebar expert | 2.048 × 512 |
| Expert per layer × layer | 40 × 40 |
| Bobot gate, up dan down per expert | 3.145.728 |
| Seluruh bank expert | 5.033.164.800 |
| Router per layer, total | 3.276.800 |
| **Tambahan primary** | **5.036.441.600** |
| Deviasi dari target 5B | +0,728832% |
| Primary gabungan | 40.074.048.640 |
| Bahasa gabungan dengan PLE dan MTP | 61.413.132.160 |
| Gabungan termasuk visi | 61.859.703.408 |
| Tambahan terpilih top-1 / top-2 per token | 129.105.920 / 254.935.040 |
| Primary terpilih top-1 / top-2 per token, estimasi | 3.452.533.888 / 3.578.363.008 |
| BF16, tambahan bobot | 10.072.883.200 byte |

Estimasi aktif base memakai semua proyeksi primary, satu baris embedding
input dan delapan irisan expert per layer. Head output penuh dihitung
karena probe menghasilkan seluruh kosakata. Tabel PLE dan MTP dicatat
terpisah. Jumlah parameter terpilih tidak mengukur operand per langkah,
bandwidth, FLOP atau latensi. Rumus memasukkan satu router dan bank logis
per layer, dengan skala residual tetap. Jika desain memakai gate, norm,
bias atau head terlatih, hitung tensor tersebut sebelum membekukan
anggaran. Tidak ada bobot target 5B yang diinstansiasi atau dilatih pada
audit ini.

Satu contoh training AdamW dengan bobot dan gradien BF16 serta bobot master
dan dua moment FP32 memerlukan **80,58 GB** untuk bank baru saja. Checkpoint
base menyimpan **113,65 GB** payload. Run yang menempatkan keduanya di satu
perangkat memerlukan sekitar **194,23 GB** sebelum aktivasi, staging dan
ruang sementara. Sharding, offload dan pilihan optimizer mengubah
penempatan. M2 16 GiB hanya digunakan untuk development kecil. Full
training tetap **BLOCKED** sampai desain, pipeline preservasi dan resource
plan disetujui. GGUF terkuantisasi IQ2 digunakan untuk inferensi kontrol.

## Kontrak training dan kompatibilitas sumber

- Transformers v5.27.0 pada commit `dbe0f7546e32e2dc3fdc19123b303289908d2e90`
  menyediakan kelas `Qwen4MoeForConditionalGeneration` dan
  `Qwen4MoeForCausalLM`. Pada sumber tag itu,
  `Qwen4MoePreTrainedModel._keys_to_ignore_on_load_unexpected` mengabaikan
  `mtp.*`. Kelas CausalLM juga mengabaikan `model.visual.*`.
  Round-trip checkpoint penuh memerlukan preservasi dan verifikasi tensor
  MTP serta visi secara eksplisit. SHA-256 sumber modeling yang diperiksa
  adalah `6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce`.
  [Sumber Transformers](https://github.com/huggingface/transformers/blob/dbe0f7546e32e2dc3fdc19123b303289908d2e90/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
- Tokenizer pada root checkpoint mendaftarkan `tokenization_qwen4.Qwen4Tokenizer`
  melalui `auto_map`. Jalur itu memerlukan kode tokenizer repository dan
  belum dijalankan. Opsi `--tokenizer-assets` memverifikasi hash data
  tiktoken, tokenizer BPE kompatibilitas, template Jinja dan dua berkas
  sumber Python dengan pembacaan terbatas. Panduan resmi mencatat bahwa
  tokenisasi string dari template kompatibilitas bisa berbeda pada
  control token dan pengurutan hasil tool. Gunakan encoding fixture yang
  sama untuk pembanding training dan inferensi. Parity kedua tokenizer
  tetap **BLOCKED** sampai ada uji ID aktual.
  [Panduan tokenizer yang dipin](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md)
- Expert Qwen4 disimpan sebagai `nn.Parameter` 3-D.
  Bentuk `gate_up_proj` adalah `[256,1024,2048]` dan `down_proj`
  `[256,2048,512]`. Proyeksi `self_attn.q_proj` QSA adalah kandidat
  `target_modules` yang terpisah dari `linear_attn.in_proj_qkv`.
  Hook PEFT `target_parameters` adalah kandidat untuk expert. Hasil
  backward dan ekspor adapter untuk Qwen4 masih **BLOCKED** pada checkpoint
  presisi training yang belum tersedia lokal.
  [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora) ·
  [TRL](https://huggingface.co/docs/trl/main/quickstart)
- `Qwen4MoeTextDecoderLayer.forward` memakai hidden logis 2.048 setelah
  `mlp_hyper_connection`, mengikuti MLP dengan hasil yang tetap 2.048,
  lalu menginjeksi hasilnya ke empat stream lewat gain bawaan. Titik uji
  CozyMind berada setelah native MLP dan sebelum injeksi. Di llama.cpp,
  titik yang sesuai ada setelah `graph::build_layer_ffn` dan sebelum
  `build_hc_combine`. PLE, attention dan state rekuren tetap dijalankan
  pada jalurnya. Integrasi native toy, kesetaraan disabled dan training
  checkpoint penuh memiliki gerbang terpisah.
  [Sumber C++ pada revisi yang dipin](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/models/qwen4exp.cpp)

## Reproduksi

```sh
python3 -B scripts/test_cozymind_ledger.py
python3 -B scripts/cozymind_ledger.py --gguf-dir "$COZY_MODELS_DIR" \
  --tokenizer-assets > /tmp/cozymind-ledger.json
```

Hilangkan kedua opsi untuk audit header resmi dan metadata kecil saja. Script tidak
menjalankan kode remote, mengalokasikan tensor model atau menulis
checkpoint.
