# CozyMind · prototipe native dan target 40B

CozyMind menambahkan bank expert terpisah setelah MoE dasar. Router baru
memilih top-1 atau top-2 berdasarkan distribusi softmax seluruh bank.
Bobot expert terpilih tetap diambil dari distribusi penuh. Untuk top-1,
softmax atas satu expert akan menghasilkan bobot konstan dan memutus
gradien router dari objective utama. Auxiliary loss memakai frekuensi rute
yang dilepas dari autograd dan probabilitas mean yang terdiferensiasi.
Satu parameter skalar `sigmoid(residual_logit)` mengatur injeksi residual.
Prototipe menginisialisasinya dengan logit −3 dan memeriksa setiap expert
yang menerima token serta setiap parameter yang menerima gradien.

## Ledger dan batas ekspansi

Ledger C0 mengklasifikasikan tensor unik berdasarkan header 33 shard
safetensors yang dipin. Untuk desain pertama, 40 layer × 40 expert ×
3 × 2048 × 512 memberi 5.033.164.800 parameter expert. Router menambah
3.276.800. Bila memakai satu skalar residual per layer seperti prototipe,
tambahan menjadi **5.036.441.640**. Primary dari header menjadi
**40.074.048.680**. Model bahasa termasuk auxiliary PLE dan MTP mencapai
**61.413.132.200**, dengan visi terpisah. Sekitar 10,07 GB dibutuhkan
untuk bobot baru BF16. Estimasi AdamW dengan master weights mencapai
sekitar 80,58 GB untuk bank baru saja sebelum bobot dasar, aktivasi,
workspace, dan penyimpanan checkpoint.
[Ledger C0 dan audit kompatibilitas](model-ledger.md)

Toy memakai satu layer, empat stream HC, empat CozyMind expert, hidden
width 16, expert width 12, dan 2.369 parameter tambahan. Injeksi
`post_ffn` membaca mixed residual setelah MoE dan shared expert. Ablation
`parallel_ffn` membaca mixed residual sebelum FFN. Keduanya menginjeksikan
hasil ke empat stream lewat bobot HC dasar yang dibekukan. Native
CPU reference menghitung rute dan bank expert dari safetensors yang
sudah dilatih. Probe membandingkan ID terpilih dan logits setelah injeksi
ke head PyTorch yang sama dengan atol/rtol 2e-5. Base toy sepenuhnya
sintetis. [Implementasi referensi](../scripts/cozymind_toy.py) ·
[Bank C++](../native/cozymind_toy.cpp)

## C1 · matriks kompatibilitas

| Komponen | Titik integrasi Qwen4 pada pin `7b923e60` | Bukti saat ini | Gate integrasi CozyMind penuh |
|---|---|---|---|
| Embedding, tokenizer, LM head | `qwen4exp.cpp` konstruksi graf, `model.tok_embd`, `model.output` | CozyQwen v1 OFF memiliki logits bit-exact pada EOS/QSA. Toy OFF bypass dan reload bit-exact. | Jalankan BOS/EOS, template, logits dan tensor mapping pada artefak Qwen4 dengan bank terpasang. |
| PLE | `llm_graph_input_qwen4exp_ple`, `build_ple`; `per_layer_token_embd.weight` [128,160003584] IQ4_NL | Lookup dan EOS teruji pada v1 tanpa bank. Toy tidak memiliki PLE. | Cocokkan token dan indeks pada EOS, batas ubatch, warm dan cold saat bank dipasang. |
| Hyper-connection | `build_hc_mix`, `build_hc_combine`; residual [2048,4,T] | Toy mempertahankan 4 stream dan menguji dua titik injeksi. | Hubungkan bank di ruang logical [2048,T] setelah native FFN dengan injeksi native, dan uji OFF tanpa menambah node/state. |
| DeltaNet | `build_layer_attn_linear`, `build_conv_state_at` | Trunk v1 tanpa bank teruji prefill/decode. | Uji reset, replay, state dan batas sesi ketika hidden dipengaruhi bank. |
| QSA | `build_inp_kpool`, `build_attn_qsa`; budget 2048 | V1 tanpa bank lulus dua fixture logits CPU. | Uji causal mask, dense fallback, context boundaries dan precision dengan bank aktif. |
| MoE + shared expert | `build_layer_ffn`, `build_moe_ffn`, `ffn_moe_topk`; 256→8 | Toy backbone memiliki routed dan shared expert terpisah. V1 tanpa bank memakai top-8 Qwen4. | Tambahkan namespace tensor bank, cek shape ketat, log distribusi dua router dan gradien bank baru. |
| MTP | `graph_mtp`, `t_h_nextn`; layer 40 dari GGUF | Header dan konstruksi graf MTP telah diverifikasi. | Full FP checkpoint harus mempertahankan tensor MTP. Uji draft acceptance dan fidelitas target setelah training. |
| Visi | Encoder/projector pada provenance checkpoint, terpisah dari GGUF teks | Inventaris sumber mencatat tensor visi. | Uji multimodal pada checkpoint target yang lengkap. |

CozyQwen v1 menyediakan kontrol Qwen4 dan eksperimen internal dari tahap
sebelumnya. Ia belum memuat tensor CozyMind target. Integrasi penuh
memerlukan patch loader yang menolak tensor bank hilang, native graph
dengan bypass sebelum alokasi bank, export/quantization dari precision
training, dan evaluasi held-out. Audit Transformers menemukan tensor MTP
diabaikan oleh jalur model sumber yang diperiksa. Pemuatan dan ekspor
target perlu retensi MTP eksplisit.
[Kontrol native](model-native-architecture.md) · [Kontrak manifest](model-manifest.md)

## Kartu model riset

**CozyQwen-40B · architecture proposal 1 · UNTRAINED**.
Base [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
dan [GGUF Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)
mencantumkan Apache-2.0 pada metadata kedua pin. GGUF menawarkan
mmproj terpisah BF16/F16/F32. Jalur lokal memakai dua shard teks.
Belum ada checkpoint tambahan 5B, ekspor, evaluasi kualitas target,
atau dukungan aktivasi engine. Perkiraan total bahasa dengan gate
terlatih di atas membedakan kapasitas desain dari bobot aktual.

Pada `src/models/qwen4exp.cpp` baris 553–566 di pin tersebut, jalur
parallel dapat memakai `ffn_mix.cur` [2048,T] sebelum FFN sebagai anchor.
Untuk post_ffn toy, anchor adalah mix setelah combine. Menggunakan
`cur` setelah `build_layer_ffn` sebelum combine memberi representasi
berbeda dari mix tersebut. Kedua opsi harus diuji terpisah. Jangan
mengganti `build_hc_combine`, menyalin bank untuk setiap stream, atau
menerapkan patch ke layer MTP secara implisit. Graf
[ggml toy](../native/cozymind_ggml.cpp) terbatas pada satu bank F32
dengan empat expert, nama `bank.{gate,up,down}`, `bank.router.weight`
dan skalar `residual_logit`. [Evaluasi](model-training.md) menunjukkan
gradien dan parity. Generalisasi pada test aritmetika gagal.
