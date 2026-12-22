# Q1 — Runner referensi dan pembanding

Status: **ACTIVE** (menunggu model siap di Metal untuk baseline pertama)

## Tujuan

Membangun runner referensi yang menghasilkan pasangan hasil Qwen4 nyata yang
bisa diulang: build upstream (llama.cpp 1.2.0 b13368, commit 7b923e60a) versus
varian riset dari commit sama, dengan input token identik.

## Variabel terkunci

| Variabel | Nilai |
|---|---|
| Model | unsloth/Qwen4-35B-A3B-GGUF rev 3260a77d, UD-IQ2_XXS 2 shard |
| sha256 shard 1 | a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b |
| sha256 shard 2 | 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 |
| Backend | llama-server 1.2.0 b13368 (homebrew), Metal ngl=99 atau CPU ngl=0 |
| Konteks | 2048 (baseline), n_parallel=1 |
| Sampling | seed tetap, temperature/top_p terkunci di request |
| Tokenizer | template qwen4 bawaan llama-server |

## Baseline terukur (2026-12-23, USB SSD, mmap + lazy)

| Konfigurasi | Prompt eval | Decode | Total 23-token prompt + 10 token |
|---|---|---|---|
| CPU ngl=0 | 0.83 tok/s (1.20 s/tok) | 0.30 tok/s (3.30 s/tok) | 58 s |
| Metal ngl=99 | 6.13 tok/s (163 ms/tok) | 3.80 tok/s (263 ms/tok) | 7 s |

Catatan: MoE expert tetap di CPU; attention/router ke GPU. Decode CPU 0.3
tok/s membuat percobaan Q2+ tidak praktis tanpa Metal.

## Prosedur Q1

1. `scripts/q1_baseline.sh` — jalankan prompt tetap (fixture token ID tetap),
   simpan logits hash + output hash + timing ke `reports/qwen4/q1/`.
2. Jalankan 3x per konfigurasi, catat deviasi (noise pengulangan referensi).
3. Bandingkan upstream vs varian riset saat ada perubahan graph.

## Lulus bila

- Runner menghasilkan pasangan hasil Qwen4 nyata yang bisa diulang.
- Hash artefak dan biaya per tahap tersimpan di `reports/qwen4/q1/`.
- Jika hanya quant rendah yang muat, nama quant dicantumkan sebagai referensi
  (UD-IQ2_XXS), bukan dianggap presisi penuh.
