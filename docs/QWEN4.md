# Q0 — Audit statis Qwen4-35B-A3B

`cargo run -- research inspect` mengambil hanya konfigurasi teks dan visi resmi,
memeriksa SHA-256, lalu mengeluarkan JSON untuk jalur teks. Tidak menjalankan
kode dari hub. `cargo test research` memakai konfigurasi sintetis empat blok
tanpa jaringan. Status `source-only` berarti ada implementasi di revisi di
bawah. Ketersediaan di GGUF, penempatan CPU/Metal, tipe komputasi, cache dan
hasil eksekusi masih perlu diuji di Q1/Q2. Tidak ada eksperimen aktif secara default.

## Sumber tetap

- [Checkpoint Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
  Menurut kartu model, 35B parameter utama dengan 3B aktif, tambahan sekitar
  20B untuk n-gram dan 2B MTP. Indeks mencatat 113646523896 byte di 33
  berkas safetensors. KV dan state rekuren dialokasikan terpisah saat inferensi.
- [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/25dc0073802b2549099074cd56ed7d91e32e1f95).
  `conversion/qwen4exp.py` mendaftarkan `Qwen4MoeForConditionalGeneration`
  sebagai `Qwen4ExpTextModel`. `src/llama-arch.cpp` memakai `LLM_ARCH_QWEN4EXP`.
- [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS).
  Dua shard, total 23396782368 byte. Ukuran penyimpanan melebihi RAM 16 GB.
  Kemungkinan memakai mmap perlu diuji dengan pemantauan swap dan page fault.
  Belum mengunduh atau memverifikasi isi bobot. SHA berikut dari metadata LFS.

| Berkas di UD-IQ2_XXS | Byte | SHA-256 |
|---|---:|---|
| Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf | 11876524128 | a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b |
| Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf | 11520258240 | 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 |

## Jalur teks dan titik observasi

`tokenizer_config.json` mendeklarasikan Qwen4Tokenizer tanpa penambahan BOS
otomatis. EOS chat `<|im_end|>` = 248046 berbeda dari BOS/EOS teks 248044
(`<|endoftext|>`, juga padding tokenizer). Pertahankan kedua ID dan periksa
aturan berhenti GGUF. Konverter PLE memakai EOS teks untuk reset hash.

Lihat `src/models/qwen4exp.cpp` untuk urutan berikut. Dimensi ggml
dimulai dari sumbu tercepat. T adalah jumlah token yang diproses dan N
jumlah baris keluaran yang diminta. BF16 adalah default konfigurasi sumber.
Periksa setiap tensor GGUF secara tersendiri saat dimuat.

1. `graph::graph` (504) mengambil embedding 2048 dari 248320 token lalu
   membentuk empat jalur residual. `build_hc_mix` dan `build_hc_combine`
   mencampur serta menyatukan jalur di sekitar attention dan FFN.
2. PLE (lookup n-gram) ada pada blok indeks 1. Konverter mengurangi satu
   dari `ple_layer_ids=[2]`, konsisten dengan `layers.1.ple` dan 128 bagian
   tabel di indeks. `llm_graph_input_qwen4exp_ple::set_input` (1642)
   menghasilkan 16 ID I32 per token untuk bigram dan trigram.
   `build_inp_ple` (1768) menjalankan `ggml_get_rows` dan menandai `ple_embd`.
   Tinggi tabel ditentukan offset, ukuran kosakata per head dan padding.
   Panjang baris berasal dari shard, bukan angka dasar 10 juta.
3. Sepuluh kelompok berulang. Setiap kelompok berisi tiga
   `build_layer_attn_linear` (1415, Gated DeltaNet, QK 16×128 dan V 32×128)
   lalu satu `build_layer_attn` (1324). Label konfigurasi `full_attention`
   mencakup QSA melalui `build_attn_qsa` (1239, Q 16×256, KV 2×256, anggaran
   indeks 2048). Jalur dense tetap tersedia tanpa pool atau rasio kompresi.
   Bedakan state rekuren, KV, dan indeks pooled key di Q7.
4. Di tiap blok `build_layer_ffn` (1558) memanggil
   `src/llama-graph.cpp` → `llm_graph_context::build_moe_ffn` (2436).
   `ffn_moe_logits` [256,T] sebelum softmax, `ggml_argsort_top_k` dan
   `ffn_moe_topk` [8,T] I32 sesudah seleksi. Bobot terpilih dinormalisasi.
   `build_lora_mm_id` memakai `ggml_mul_mat_id_ext` untuk dispatch.
   `ffn_moe_out` mendahului penjumlahan expert bersama dengan gerbang sigmoid
   tersendiri. Lebar FFN 512 untuk kedua jenis expert. Pada blok akhir,
   T untuk FFN dapat berkurang sesuai pemilihan keluaran.
5. Mixer akhir → `build_lora_mm(model.output, cur)` → `result_output`
   [248320,N]. `graph_mtp::graph_mtp` (641) memiliki jalur terpisah untuk
   prediksi berikut. Ada satu blok MTP pada checkpoint, keberadaannya dalam
   setiap quant harus diperiksa sebelum pengukuran.

## Reproduksi metadata tanpa bobot

~~~sh
rev=c93e56b88723044caa5fb44d752795e41f7a0cc8
for f in README.md config.json tokenizer_config.json model.safetensors.index.json
do
  curl -fsSL "https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/$rev/$f" | shasum -a 256
done
curl -fsSL 'https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad?recursive=true' | jq '.[] | select(.path | startswith("UD-IQ2_XXS/"))'
~~~

| Sumber | SHA-256 |
|---|---|
| README.md | eed00fb5a379276532f6441312e56ef0d80d1c51d429e72a1438cec40048db42 |
| config.json | 14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba |
| tokenizer_config.json | 905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15 |
| model.safetensors.index.json | 0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947 |
| src/models/qwen4exp.cpp | a63b3de4dbc43da079cdb8ef3688cf8dd451588cbe22a9be28bc79933ab09259 |
| src/llama-graph.cpp | e6f979c2307b06976ace93837a4b3ff29d1f7263f1c379855a9f5b48af019671 |
| conversion/qwen4exp.py | 940346ebf622c5135e6f3f2d6811a1051f2f5e072f701bc6851b65cafd7cd19b |
