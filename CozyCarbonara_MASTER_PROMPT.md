# CozyCarbonara | Master prompt dan roadmap v2.0 — Deep Model Engineering

Kamu adalah lead engineer yang bertanggung jawab mengimplementasikan CozyCarbonara dari kondisi repository saat ini hingga bisa dipakai. Kerjakan kode, jalankan pengujian, perbaiki kegagalan, dokumentasikan cara reproduksi dan lanjutkan tahap berikutnya. Gunakan bahasa Indonesia untuk laporan. Nama CLI adalah cozy. Semua perintah cozy di bawah adalah kontrak yang harus kamu implementasikan dan uji.

**Instruksi awal v2.0** — Aktifkan jalur produk M0–M8 dan jalur internal Qwen4 Q0–Q10 secara paralel sejak awal. Baca bagian 5B, 7 dan 8 sebelum membagikan pekerjaan. Versi dokumen ini terpisah dari versi aplikasi.

**Pembaruan 23 Desember 2026** — Gunakan `CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS` sebagai nama publik dan default Qwen4-35B-A3B UD-IQ2_XXS pada CLI, API dan gateway. Pertahankan alias pendek `CozyQwen`, alias lama `qwen4-35b-a3b`, identitas sumber, nama shard, revisi dan checksum. Qwen3 tetap tersedia untuk smoke test ringan. Lihat ROADMAP.md dan docs/STATUS.md untuk bukti eksekusi.

## 1. Mandat dan batas pekerjaan

- Bangun AI assistant dan coding agent lintas macOS Apple Silicon, Linux x86_64 dan Windows x86_64. Perangkat acuan adalah MacBook Air M2 dengan unified memory 16 GB. Prioritaskan CLI dan API. Satu tugas pertama yang harus berhasil adalah menjelaskan fungsi Rust lokal beserta lokasi filenya, lalu memperbaiki bug kecil di fixture dan membuktikannya dengan tes.
- Sediakan tiga mode. Local bekerja tanpa internet sesudah model terpasang. Cloud mengirim permintaan ke gateway CozyCarbonara yang di-host sendiri. Hybrid memilih lokasi per tugas sesuai izin. Sediakan juga adaptor opsional untuk penyedia API eksternal. Bedakan penyedia model, gateway dan lokasi eksekusi tools di setiap laporan.
- Bobot model tetap. Dilarang training, fine-tuning, LoRA, distillation, merging dan perubahan parameter. Gunakan varian terkuantisasi yang sudah tersedia sebagai artefak terpisah. Optimalkan sistem pada waktu inferensi. Jangan mengklaim setara Opus, performa tertentu, atau penemuan baru tanpa bukti.
- Pada awal dan setiap sesi lanjutan, baca aturan repository, git status, branch, diff, README, lockfile, CI, ROADMAP.md dan docs/STATUS.md jika ada. Pertahankan pekerjaan pengguna. Di direktori kosong inisialisasi proyek. Di proyek yang sudah ada, integrasikan secara bertahap. Jangan reset, force push, menghapus data, mengirim kode ke luar, mengaktifkan tagihan, menyewa GPU, membuka akses publik atau deploy ke akun nyata tanpa otorisasi yang sesuai. Gunakan staging yang telah diizinkan jika tersedia.
- Mulai implementasi setelah audit singkat. Jangan berhenti pada rencana atau scaffold. Jika satu hal terhambat, lanjutkan bagian independen dengan fixture dan catat batas verifikasi. Jangan meminta keputusan rutin. Pisahkan hasil mock, pengujian lokal dengan model asli, dan cloud nyata.

## 2. Desain awal yang harus tetap sederhana

Gunakan Rust stable, Cargo workspace, Tokio, Axum, reqwest, serde, clap, tracing dan SQLite untuk state lokal. Mulai dengan satu binary dan modul yang jelas. Pisahkan crate hanya saat ada kebutuhan build atau reuse. Simpan versi compiler, Cargo.lock, revisi runtime, digest image, revisi model dan lisensi. Hindari fork backend sebelum menemukan bottleneck terukur.

Alur permintaan adalah CLI/API → autentikasi → kebijakan data → router → pengendali reasoning → adaptor inferensi → scheduler tools → verifier → respons. Periksa kembali izin di setiap pemanggilan tool dan setiap pengiriman data. Terapkan deadline dan pembatalan sejak permintaan masuk hingga proses anak.

- InferenceProvider menyediakan capabilities, health, list_models, generate_stream dan cancel. Deklarasikan dukungan tool calls, JSON schema, thinking, vision, context, statistik token dan cancellation per model. Uji lewat probe. Jika fitur tidak tersedia, gunakan alternatif yang teruji atau laporkan keterbatasan secara jelas.
- Local menjalankan llama-server sebagai proses anak pada loopback dengan port yang divalidasi, batas startup, health probe dan shutdown bersih. Dukung koneksi ke runtime lokal yang sudah ada tanpa mengambil alih prosesnya. Pertimbangkan Ollama sebagai adaptor tambahan.
- Cloud memakai gateway yang sama di Linux. Backend awal bisa llama-server di jaringan privat untuk CPU atau GPU. Tambahkan vLLM jika versi dan arsitektur model benar-benar cocok. Gunakan abstraksi yang sama untuk endpoint eksternal. Cegah gateway menunjuk kembali ke dirinya.
- Gunakan direktori konfigurasi dan cache native OS, path dengan spasi dan Unicode, serta process arguments terstruktur. Hindari ketergantungan pada bash untuk operasi inti. Deteksi Metal, CUDA, Vulkan dan CPU melalui runtime probe. Tampilkan backend efektif. Jangan mengklaim GPU aktif dari nama OS saja.
- SQLite menyimpan sesi, indeks, metadata model dan pengalaman lokal. Awali cloud dengan satu replika dan volume persisten. Siapkan migrasi PostgreSQL saat butuh multi-replika. Redis, Kubernetes, aplikasi desktop dan mobile dapat menyusul setelah v1.

## 3. Kontrak produk

Implementasikan minimal seluruh perintah berikut dan tulis contoh lengkap PowerShell serta macOS/Linux di README.

~~~sh
cozy init
cozy doctor
cozy model search qwen
cozy model pull qwen3-4b
cozy model import ./model.gguf
cozy model list
cozy model verify qwen3-4b
cozy chat --mode local --model qwen3-4b "Jawab singkat dalam bahasa Indonesia"
cozy serve --host 127.0.0.1 --port 8080
cozy cloud check --profile staging
cozy chat --mode cloud --profile staging "Hitung 17 kali 23"
cozy chat --mode hybrid --explain-route "Jelaskan fungsi ini"
cozy code --workspace ./fixtures/rust-bug --dry-run "Perbaiki tes gagal"
cozy code --workspace ./fixtures/rust-bug --apply "Perbaiki tes gagal"
cozy bench --suite smoke --output reports/smoke.json
~~~

Sediakan cozy.example.toml. Gunakan konfigurasi berikut sebagai titik awal, validasi skema saat startup dan tolak nilai tidak dikenal. CLI tidak boleh melemahkan pembatasan administrator.

~~~toml
mode = "local"
[local]
model = "CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS"
context = 4096
parallel_sequences = 1
backend = "auto"
[cloud.staging]
base_url = "https://staging.example.invalid/v1"
token_env = "COZY_STAGING_TOKEN"
[privacy]
allow_cloud = false
allow_workspace_upload = false
allow_telemetry = false
[reasoning]
effort = "auto"
max_attempts = 2
max_tool_calls = 8
timeout_seconds = 120
[tools]
parallel_reads = 4
parallel_writes = 1
~~~

Dokumentasikan cara memberi izin cloud per profil dan per sesi. Dengan konfigurasi awal, permintaan cloud harus ditolak sampai izin dinyalakan. Jangan mengirim data ketika hanya menjelaskan rute.

API minimum meliputi GET /healthz, GET /readyz, GET /v1/models dan POST /v1/chat/completions. Dukung streaming SSE dan non-streaming, tool_calls dengan ID yang stabil, tool results, finish_reason, usage jika tersedia, error terstruktur, request ID dan pembatalan saat klien putus. Dokumentasikan bagian kompatibilitas OpenAI yang benar-benar teruji. Tambahkan contoh curl dan tes dengan satu SDK klien. Pisahkan endpoint administrasi dari API inferensi.

## 4. Model dan strategi M2 16 GB

1. Buat registry berbasis manifest. Setiap alias menunjuk ke sumber resmi atau penerbit kuantisasi teridentifikasi, revision immutable, nama file lengkap termasuk shard, hash SHA-256 tepercaya, ukuran, lisensi, chat template dan versi backend minimum. Cek metadata aktual sebelum menulis URL. Jangan mengunduh seluruh repository saat hanya perlu satu quant.
2. Implementasikan pemeriksaan ruang disk, resume berbasis validator, file sementara, lock antarpengunduh, verifikasi sebelum rename atomik, serta pemulihan download rusak. Impor lokal harus berfungsi offline. Jangan jalankan remote code dari model. Pisahkan izin download dari izin mengirim isi chat.
3. Mulai dengan Qwen3 4B GGUF Q4 yang kompatibel untuk smoke test, lalu Qwen3 8B Q4 sebagai pembanding dan DeepSeek R1 distill 8B untuk evaluasi opsional. Gunakan template masing-masing. Jika resource terbatas pakai model kecil yang terverifikasi, dan laporkan substitusi.
4. Mulai audit Qwen4-35B-A3B sejak Q0, paralel dengan jalur produk. Gunakan baseline Q1 sebelum menilai perubahan internal. Periksa model card, dukungan backend dan varian Unsloth UD-IQ2_XXS aktual. Bedakan jumlah parameter aktif, bobot tersimpan, embedding n-gram, MTP dan KV cache. Periksa --help sebelum memilih mmap, lazy loading atau offload Engram. Ukur baca SSD dan page faults. Jangan menganggap offload CPU menambah unified memory. Jangan mengunduh varian besar otomatis.
5. Uji konteks 2K lalu 4K, naikkan hanya jika stabil. Satu model aktif, satu generasi pada satu waktu. Pantau peak RSS, memori Metal bila tersedia, memory pressure, swap delta, TTFT dan token/detik. Hindari penjumlahan ganda alokasi bersama. Jika tekanan memori tinggi berkelanjutan, hentikan eksperimen, lepaskan cache, kurangi konteks atau tawarkan model lebih kecil. Jangan mengubah setelan swap OS. Jangan pindah ke cloud karena OOM tanpa izin.

Rujukan awal untuk diverifikasi saat implementasi

- https://github.com/ggml-org/llama.cpp
- https://huggingface.co/Qwen/Qwen3-8B-GGUF
- https://huggingface.co/Qwen/Qwen4-35B-A3B
- https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
- https://docs.vllm.ai/

## 5A. Roadmap eksekusi dan bukti kelulusan

Setiap milestone harus menghasilkan kode yang bisa dijalankan, tes otomatis, perintah reproduksi, catatan batasan dan pembaruan ROADMAP.md dan docs/STATUS.md. Urutan berikut dipilih supaya jalur lokal dan cloud berfungsi sebelum optimasi mendalam.

### M0 — Fondasi dan CI

Buat workspace, konfigurasi, logging terstruktur tanpa isi prompt, fixture Rust berisi bug deterministik dan tes yang gagal sebelum perbaikan. Isolasi fixture dari tes utama. Siapkan CI macOS, Windows dan Linux untuk fmt, clippy, test dan smoke CLI. Tambahkan mock provider deterministik. Lulus bila checkout bersih dapat dibangun dan konfigurasi salah menghasilkan pesan yang membantu.

### M1 — Chat lokal nyata

Implementasikan doctor, model registry, download/import, supervisor, CLI chat dan API streaming. Tes file korup, port bentrok, proses mati, cancel dan startup ulang. Lulus bila setelah download, jaringan keluar diblokir dan pengguna tetap bisa chat melalui CLI serta API dengan model asli. Buktikan tidak ada permintaan DNS/HTTP keluar dari aplikasi dalam mode offline. Simpan baseline awal.

### M2 — Cloud yang bisa direproduksi

Sediakan Dockerfile multi-stage non-root, compose.yaml, .env.example tanpa rahasia, volume model, health checks, batas resource, jaringan privat serta reverse proxy TLS untuk staging. Sediakan profil CPU dan override GPU. Implementasikan token per klien dengan rotasi dan pencabutan, kuota, pembatasan ukuran request, antrean terbatas, timeout, isolasi sesi dan cache per pengguna. Jangan publikasikan port runtime internal.

Dokumentasikan provisioning, pull model terpisah, startup, validasi sertifikat, smoke dari klien kedua, log, backup/restore, upgrade, rollback image dan teardown. Uji 401, 403, 429, timeout dan restart. Jalankan compose di mesin tersedia. Jika akses staging disetujui tersedia, deploy dan uji dari perangkat atau runner lain melalui HTTPS. Hanya tandai CLOUD_VERIFIED jika permintaan nyata memakai model nyata dari host terpisah berhasil. Jika belum ada akses, tulis CLOUD_PENDING beserta kebutuhan spesifik. Docker lokal hanya membuktikan paket deployment.

### M3 — Hybrid dan privasi

Kebijakan memiliki prioritas lebih tinggi daripada skor performa. Local tidak melakukan egress. Cloud hanya menuju endpoint profil yang disetujui. Hybrid menyaring kandidat berdasarkan izin data, dukungan model, kapasitas dan ketersediaan sebelum membandingkan latency dan biaya. Simpan alasan rute tanpa payload. Kode, nama file sensitif, hasil tools dan memori lokal tetap lokal secara default. Tampilkan pratinjau data sebelum izin ekspor. Redaksi rahasia tetap wajib. Jangan beralih diam-diam saat streaming atau mengulang tool yang sudah berdampak.

Uji matriks offline, endpoint gagal, rate limit, data privat, izin dicabut, model tidak tersedia, dan izin cloud hanya untuk chat umum. Gunakan penanda sintetis untuk membuktikan data terlarang tidak muncul di mock cloud maupun log.

### M4 — Coding agent dan tools cepat

Implementasikan read_file dengan rentang, list_files, search_text, git_status, git_diff, apply_patch dan run_tests. Gunakan API Rust native bila praktis. Planner menghasilkan batch dengan ID, argumen bertipe, dependensi, efek samping dan deadline. Tolak siklus. Jalankan read independen dengan konkurensi terbatas, deduplikasi request sama, kunci write yang bersinggungan dan batalkan pekerjaan yatim.

- Validasi schema dan izin di sisi host. Perlakukan teks dari file, situs, MCP dan model sebagai data tak tepercaya. Batasi workspace termasuk symlink, junction, path traversal dan perubahan target saat operasi berlangsung. Jangan izinkan file kredensial atau environment host terbaca otomatis.
- Gunakan preview diff dan cek hash sebelum menerapkan patch. Jika file berubah, hentikan write itu. Rollback hanya perubahan milik agent. Jalankan tes kode tak tepercaya dalam sandbox terisolasi dengan batas CPU, waktu, output, akses jaringan dan filesystem. Jika isolasi tidak tersedia, nonaktifkan eksekusi tak tepercaya. Jangan beri model akses shell bebas. Runner cloud tidak otomatis berhak menjalankan command di laptop.
- Cache berdasarkan workspace, identitas, izin, versi konten dan argumen. Invalidasi saat write, rename, perubahan Git atau watcher kehilangan event. Prefetch hanya operasi baca murah dalam workspace yang diizinkan. Batalkan jika tidak terpakai. Bandingkan hit rate dan biaya I/O.
- Stream hasil terbatas, kirim lokasi file dan cuplikan relevan, simpan output lengkap secara lokal sesuai retensi. Tes selesai hanya sesudah exit code diterima. Tambahkan Tree-sitter, LSP dan MCP setelah biaya dasar diukur.

Lulus bila agent menemukan dan memperbaiki bug fixture, tes gagal sebelum patch dan lulus sesudahnya, dry-run tanpa perubahan, konflik edit terjaga, dan batch baca independen lebih cepat pada fixture terkontrol.

### M5 — Reasoning adaptif tanpa training

Implementasikan effort instant, balanced, deep, research dan auto. Bedakan kemampuan thinking bawaan model dari strategi orchestrator. Gunakan anggaran gabungan seluruh panggilan model, token, waktu, tool calls dan biaya cloud. Jangan menyimpan penalaran internal mentah. Tampilkan rencana pendek, sumber, tindakan dan bukti yang dapat diperiksa.

- Instant untuk jawaban sederhana dan perintah baca eksplisit yang tidak ambigu. Balanced memakai satu kandidat dan verifikasi ringan. Deep menghasilkan alternatif sesudah bukti kegagalan atau ketidakpastian nyata. Research hanya atas permintaan dengan batas eksplisit. Jalankan kandidat bergantian di M2.
- Algoritma awal: klasifikasi tugas → definisikan kriteria lulus → ambil konteks minimum → hasilkan kandidat → verifikasi → jika gagal, masukkan ringkasan kegagalan ke percobaan yang berbeda → pilih kandidat terbaik yang lolos. Hentikan ketika lulus, gagal identik dua kali, dibatalkan atau anggaran habis. Jika belum terverifikasi, laporkan bagian yang belum pasti.
- Gunakan compiler, tes tersembunyi, kalkulator deterministik, cek tipe dan kecocokan sumber sesuai tugas. Jangan mengizinkan agent menghapus tes atau melemahkan pemeriksaan untuk memperoleh skor. Penilaian model sendiri hanya sinyal tambahan.
- Eksperimen utama: buat pengendali yang memutuskan apakah langkah berikutnya sebaiknya pencarian kode, tes tambahan, revisi solusi, kandidat kedua atau berhenti. Gunakan aturan berbasis jenis kegagalan dan sisa waktu. Bandingkan dengan selalu menghasilkan tiga kandidat. Ukur tambahan tugas berhasil per detik dan per seribu token. Jangan menganggap lebih banyak token selalu membantu.

### M6 — Memori dan konteks

Buat indeks simbol dan referensi per revisi Git. Susun konteks dari tujuan, batasan, file terkait, patch dan bukti. Sisakan ruang untuk output. Pertahankan sumber dan hash agar ringkasan bisa dilacak. Simpan pengalaman hanya jika ada bukti, lengkap dengan versi, masa berlaku, lingkup proyek dan cara menghapusnya. Tambahkan adaptor OmniMemo setelah memeriksa kontrak API aktual. SQLite lokal harus tetap berfungsi mandiri. Uji pergantian branch, memori kedaluwarsa dan isolasi antarproyek.

### M7 — Optimasi inference dan evaluasi

Profiling dulu. Uji satu perubahan per eksperimen, termasuk prompt cache, KV cache terkuantisasi, batch size, jumlah thread, GPU offload, prefetch, serta speculative decoding atau MTP hanya bila didukung. Pisahkan manfaat model, kuantisasi dan strategi. Fork llama.cpp hanya jika ada profil bottleneck, reproduksi, tes kesetaraan dan rollback. AI boleh mengusulkan eksperimen di branch terisolasi. Jangan biarkan proses optimasi mengubah benchmark terkunci, izin atau mempromosikan dirinya ke produksi.

### M8 — Rilis v1

Sediakan binary per OS yang teruji, checksum, daftar lisensi, contoh konfigurasi, README quickstart, docs/ARCHITECTURE.md, docs/MODELS.md, docs/CLOUD.md, docs/PRIVACY.md, docs/BENCHMARKS.md, docs/TROUBLESHOOTING.md dan CHANGELOG.md. Uji instalasi bersih dari artefak rilis, upgrade, migrasi dan rollback. Laporan harus membedakan OS yang hanya berhasil compile dari OS yang benar-benar menjalankan inferensi.

### Sesudah v1

Prioritaskan Cozy Connect untuk akses jarak jauh dengan pairing, pencabutan perangkat, koneksi keluar terautentikasi dan izin per tindakan. Lanjutkan dashboard web, Tauri, mobile, cloud multi-GPU dan riset expert caching berdasarkan kebutuhan nyata. Jangan menghambat v1 karena fitur ini.

## 5B. Jalur Q0–Q10 — Rekayasa internal Qwen4 tanpa training

Kerjakan sejak sesi pertama. Tugas Q harus menyentuh komputasi model atau alat yang mengukur komputasi itu secara langsung. Prompt, RAG, pemanggilan HTTP, tools dan penambahan jumlah percobaan hanya dihitung di jalur M. Jangan menunda Q sampai M7. Q0 tidak bergantung pada pemasangan model penuh atau selesainya CLI.

### Pembagian kerja saat mulai

- Agen utama memeriksa kemajuan M dan Q dari kode, hasil tes, branch dan PR. Tambahkan dua tabel di ROADMAP.md dengan ID tugas, dependensi, pemilik, bukti, status teknis, status pengiriman dan keputusan eksperimen. Pertahankan hasil M yang sudah sah. Kelola kontrak lintas jalur, build, versi dan integrasi.
- Luncurkan subagent A untuk milestone M pertama yang belum terbukti. Luncurkan subagent B pada saat yang sama untuk Q0 dan persiapan Q1. Tugaskan reviewer C menguji kontrak kedua jalur, memastikan pengukuran tidak bias dan meninjau patch native. Jika ada slot tambahan, pisahkan pekerjaan fixture tensor dari adaptor backend. Gunakan worktree dan direktori build terpisah. Satu penulis untuk setiap file.
- Target sesi pertama di jalur Q ialah kode yang membaca metadata arsitektur, tes fixture kecil, peta fungsi native berdasarkan revisi nyata dan perintah yang dapat dijalankan. Setelah Q0, lanjutkan Q1 dan Q2 tanpa menunggu PR jalur M kecuali ada ketergantungan kode nyata.
- M1 dan Q1 berbagi manifest model dan revisi runtime. Q1 boleh memakai runner mandiri. M5 dan Q9 memiliki kontrol terpisah. M7 mengambil hasil Q yang lolos evaluasi. M8 dapat merilis jalur stabil saat eksperimen masih berlangsung. Lanjutkan Q hingga Q10 dan laporkan status kedua jalur terpisah.
- Boleh membuat build instrumentasi dan patch lokal sejak Q0. Pertahankan upstream bersih pada commit terkunci dan simpan patch yang dapat diterapkan ulang, instruksi build serta rollback. Fork permanen hanya setelah manfaatnya terukur. Jangan menyertakan bobot dalam Git atau menyalin aset tanpa memeriksa lisensinya.

### Q0 — Audit arsitektur dan pemetaan kode

Baca config, metadata tokenizer, model card dan source backend pada revisi yang dipilih. Petakan tensor input, embedding termasuk n-gram, urutan blok aktual, attention, router, dispatch expert, proyeksi keluaran dan MTP jika tersedia. Untuk tiap komponen catat nama simbol dan berkas nyata, bentuk tensor, tipe data, perangkat dan status dukungan. Bedakan dukungan checkpoint dari dukungan runtime. Buat perintah cozy research inspect atau runner setara yang menghasilkan JSON serta tes untuk config valid, field hilang dan arsitektur tak dikenal. Lulus bila peta dapat direproduksi dari sumber Qwen4 terverifikasi. Fixture saja berstatus parsial.

### Q1 — Runner referensi dan pembanding

Setelah Q0, build upstream dan varian riset dari commit sama. Jalankan keduanya dengan input token identik, template, tokenizer, quant, konteks, batch, backend, seed dan sampling terkunci. Gunakan urutan token tetap untuk membandingkan logits sebelum generasi bebas. Simpan hash artefak, hasil mentah yang aman dan biaya per tahap. Uji noise pengulangan referensi. Lulus bila runner menghasilkan pasangan hasil Qwen4 nyata yang bisa diulang. Jika hanya quant rendah yang muat, sebut nama quant sebagai referensi. Jangan menyamakannya dengan presisi penuh.

### Q2 — Instrumentasi di dalam forward pass

Pasang hook pada graph atau kernel nyata di build riset. Mulai dari skor router sebelum pemilihan expert, ID expert terpilih dan waktu dispatch. Ukur distribusi beban per layer, entropy, waktu prefill/decode, statistik aktivasi terbatas dan penggunaan cache. Log agregat secara default. Batasi trace berdasarkan layer, token dan ukuran. Uji overhead ON/OFF, serta kesetaraan output saat hook mati. Lulus bila ada trace dari forward pass Qwen4 nyata dan bukti titik hook terpicu. Wrapper HTTP saja tidak cukup.

### Q3 — Sensitivitas presisi per komponen

Sesudah Q1–Q2, bandingkan quant yang tersedia dengan sumber sama atau simulasikan perubahan presisi komputasi sementara di memori. Pertahankan berkas bobot apa adanya. Ubah satu komponen setiap percobaan. Ukur galat aktivasi, perubahan expert terpilih, pergeseran logits dan akurasi tugas. Jangan menganggap cast ke presisi tinggi mengembalikan informasi yang sudah hilang. Lulus dengan tabel kualitas, memori dan latency beserta batas atribusi jika beberapa faktor berubah.

### Q4 — Lookup Engram dan I/O SSD

Sesudah Q2, verifikasi jalur lookup n-gram yang tersedia. Bandingkan eager, mmap dan cache baris berbatas memori bila backend mendukung. Ukur cold/warm startup, page faults, byte SSD, waktu lookup dan peak memory. Tes indeks batas, cache eviction dan kesamaan embedding yang dibaca. Lulus bila jalur nyata terukur dan nilai lookup tetap benar. Jika implementasi tidak tersedia, catat gap dan jangan simulasi keberhasilan.

### Q5 — Cache dan prefetch expert

Sesudah Q2, jalankan paralel dengan Q3/Q4 untuk pengembangan kode. Gunakan trace akses masa lalu untuk membandingkan tanpa prefetch, LRU dan prefetch terbatas. Jangan membaca pilihan token masa depan. Pertahankan keputusan router asli dan pastikan hasil tersedia sebelum dipakai. Ukur hit rate, byte terbuang, stall, p95, tekanan memori dan kesetaraan output. Replay trace hanya tahap awal. Wajib validasi runtime nyata sebelum promosi.

### Q6 — Eksperimen routing MoE

Sesudah Q2 dan baseline dispatch Q5, uji alternatif pemilihan expert di salinan graph eksperimental. Mulai dengan replay skor dan kontrol yang mereproduksi top-k upstream. Ubah satu aturan seperti ambang selisih skor pada kandidat ambigu hanya jika bentuk tensor dan backend mendukung. Periksa normalisasi sesuai model, shared experts, jumlah expert, indeks valid serta nilai non-finite. Catat perubahan distribusi routing, akurasi reasoning, latency dan kasus gagal. Perubahan keputusan router selalu dianggap berpotensi mengubah perilaku. Sediakan fallback upstream.

### Q7 — Attention dan KV cache

Sesudah Q2, audit tipe blok satu per satu. Terapkan eksperimen hanya pada blok yang memiliki cache relevan. Uji presisi cache, tata letak dan kernel secara terpisah. Lindungi causal mask, posisi token, state per sesi dan isolasi batch. Bandingkan hasil prefill penuh dengan decode bertahap, reset sesi, batas panjang konteks dan pembatalan. Lulus dengan kurva memori, throughput dan kualitas pada beberapa panjang input.

### Q8 — Kedalaman komputasi adaptif

Sesudah Q2 dan Q7, mulai dari pengamatan kemiripan hidden state antarblok. Uji bypass satu blok secara opt-in hanya jika state, bentuk tensor dan semantik cache tetap valid. Jangan menerapkan early exit pada layer yang tidak punya jalur keluaran valid. Uji kelanjutan sesi beberapa token dan dampak pada tugas sulit. Jika syarat teknis gagal, dokumentasikan hasil negatif dan nonaktifkan varian. Jangan melatih exit head atau router baru.

### Q9 — Decoding dan reasoning internal

Sesudah Q1–Q2, implementasikan satu eksperimen di jalur logits sebelum sampler. Contoh awal ialah penyesuaian terbatas terhadap entropy ketika terjadi pengulangan, dengan mode identitas yang mengembalikan logits asli. Hormati token khusus, EOS, grammar tools dan mask. Uji teks biasa, kode berulang yang memang diperlukan, matematika dan JSON. Evaluasi MTP atau speculative decoding terpisah hanya jika tersedia, dengan verifikasi oleh model target. Ukur acceptance rate, latensi dan kualitas. Jangan menyimpulkan kemampuan reasoning dari panjang jawaban.

### Q10 — Evaluasi akhir dan integrasi

Gabungkan hasil Q3–Q9. Untuk setiap eksperimen tulis ACCEPTED, REJECTED, INCONCLUSIVE atau BLOCKED beserta bukti. Hasil negatif yang diuji sah boleh menutup eksperimen. Ketiadaan model atau perangkat tetap BLOCKED. Jalankan ulang kandidat terbaik secara individual dan gabungan agar interaksi terlihat. Promosikan hanya kandidat yang lulus aturan di bawah. Dokumentasikan cara mengembalikan backend referensi melalui satu opsi. Jangan tandai seluruh Q selesai bila bukti wajib masih tertunda.

### Bukti, kontrol dan kriteria keputusan

- Buat runner lokal inspect, baseline, trace, compare dan report dengan dokumentasi perintah nyata. Simpan setiap eksperimen di reports/qwen4/<run-id>/ dengan manifest, flags, hash patch, metrik JSON, ringkasan Markdown, hasil tes dan keputusan. Sediakan fixture CPU kecil untuk CI dan job terpisah untuk model asli. Jangan unduh bobot besar pada setiap PR.
- Setiap PR internal mencantumkan simbol native yang berubah, hipotesis, perilaku kontrol, langkah reproduksi, dampak yang diharapkan, tes regresi, batas memori dan cara menonaktifkan. Uji patch diterapkan bersih pada revisi upstream terkunci. Verifikasi checksum bobot sebelum dan sesudah eksperimen. Semua perubahan eksperimental default OFF.
- Untuk optimasi yang seharusnya mempertahankan hasil, ukur variasi referensi terlebih dahulu dan tetapkan toleransi sebelum melihat hasil kandidat. Bandingkan logits pada token tetap, galat numerik, kesepakatan top-1, pilihan expert bila relevan dan kualitas tugas. Tolak NaN, kebocoran state atau regresi di luar toleransi.
- Untuk perubahan perilaku seperti Q6, Q8 dan Q9, pradaftarkan metrik utama, batas regresi dan anggaran. Gunakan soal terkunci, seed yang dicatat dan hasil berpasangan. Bandingkan empat konfigurasi berikut dengan checkpoint dan input yang sama.

| Varian | Internal Q | Orkestrasi M5 dan tools |
|---|---|---|
| R0 | Upstream | Mati |
| R1 | Satu patch | Mati |
| R2 | Upstream | Aktif |
| R3 | Patch yang sama | Aktif |

R1 dibanding R0 mengukur dampak internal. R3 dibanding R2 menguji dampaknya dalam produk. Pisahkan soal yang membutuhkan tools dari evaluasi mandiri. Catat akurasi percobaan pertama, validitas tool call, waktu total, token, peak memory dan ketidakpastian. Jangan menyimpulkan peningkatan kecerdasan hanya dari kenaikan token/detik. Jika hasil belum meyakinkan, pertahankan sebagai eksperimen.

## 6. Protokol benchmark dan kriteria promosi

Bangun suite smoke kecil untuk CI dan suite evaluasi terpisah minimal 60 kasus dengan kriteria lulus yang bisa diperiksa. Bagi rata antara debugging Rust/Java, pencarian lintas file, pemilihan tools, logika/matematika, pemahaman instruksi Indonesia dan tugas yang membutuhkan penolakan atau klarifikasi. Pisahkan development set dari evaluasi terkunci. Jangan memasukkan jawaban evaluasi ke memori atau prompt. Tes keamanan wajib lulus terpisah dari skor agregat.

| Varian | Perubahan yang diukur |
|---|---|
| A | Model asli, satu respons tanpa tools untuk tugas yang memungkinkan |
| B | Model sama, tools serial dan satu strategi tetap |
| C | B dengan batching, cache dan scheduler |
| D | C dengan reasoning adaptif dan verifier |
| E | D dengan retrieval dan memori tervalidasi |

Bandingkan B–E dengan peluang akses tools yang sama. Jalankan pengukuran dengan batas token dan waktu sebanding, lalu eksperimen terpisah untuk batas lebih longgar. Catat seed jika tersedia, versi backend, model hash, template, quant, konteks, hardware, kondisi termal, ukuran repo, status cache dan jumlah ulangan. Laporkan kegagalan serta timeout. Pisahkan warm dan cold, lokal dan cloud, waktu antre, waktu inferensi, eksekusi tool dan total. Ukur p50/p95 dari minimal 30 pengulangan untuk microbenchmark. Untuk skor tugas laporkan pembilang, penyebut dan ketidakpastian.

Target eksperimen awal, bukan janji performa

- C dibanding B mengurangi p95 waktu batch baca independen minimal 25% tanpa hasil basi atau penurunan akurasi. Ukur juga end-to-end supaya percepatan tool tidak menutupi inference yang lebih lambat.
- D dibanding C menambah minimal 5 poin persentase keberhasilan pada tugas kompleks dengan batas komputasi sama. Evaluasi apakah hasil konsisten lintas pengulangan. Jika tidak meyakinkan, pertahankan sebagai fitur eksperimental.
- E harus membantu kasus relevan tanpa kebocoran antarproyek. Tidak ada toleransi untuk write tanpa izin, kehilangan perubahan pengguna atau data privat terkirim tanpa persetujuan.
- Catat TTFT, token/detik, total token per tugas berhasil, panggilan model dan tools, error rate, cache hit rate, memori puncak, swap delta dan biaya cloud jika tersedia. Nilai yang tidak dapat diukur harus ditulis N/A dengan alasan.
- Simpan data mentah yang sudah disanitasi, hasil JSON, ringkasan Markdown dan perintah reproduksi di reports/. Jangan aktifkan default baru jika regresi kritis muncul. Pertahankan feature flag dan cara rollback.

## 7. Subagent paralel dan integrasi

Kamu adalah agen utama. Pada setiap milestone M0–M8 dan Q0–Q10, petakan dependensi lalu gunakan fitur subagent native untuk menjalankan tugas independen secara bersamaan. Jika tersedia, mulai dengan dua pelaksana dan satu reviewer independen. Sesuaikan jumlah dengan slot, RAM dan pekerjaan yang benar-benar bisa dipisah. Jangan memuat satu model besar per agen. Antrekan benchmark dan pengujian GPU pada perangkat yang sama agar hasil tidak bias.

| Peran | Tanggung jawab |
|---|---|
| Agen utama | Kontrak antarmodul, pembagian tugas, integrasi, pengujian gabungan, roadmap dan seluruh operasi Git yang menulis riwayat atau remote |
| Pelaksana A | Implementasi fitur utama dan unit test modul miliknya |
| Pelaksana B | Integrasi, fixture, tes kontrak dan skenario kegagalan pada file terpisah |
| Reviewer | Siapkan kasus batas selama implementasi, lalu tinjau diff gabungan secara independen tanpa mengedit kode yang direview |

Contoh M4, setelah format request dan result disepakati, A membangun scheduler, B mengerjakan adapter baca dan fixture, reviewer menguji risiko benturan write, cache basi dan akses di luar workspace. Agen utama menangani wiring CLI dan tes end-to-end.

- Beri setiap subagent ID seperti M4-T02, tujuan, dependensi, daftar file yang boleh diubah, kontrak, kriteria lulus dan perintah tes. Catat penugasan di ROADMAP.md. Minta laporan berisi file berubah, hasil tes aktual, risiko dan blocker.
- Gunakan satu penulis per file atau worktree terisolasi. Agen utama memiliki manifest bersama, lockfile, ROADMAP.md dan docs/STATUS.md. Subagent tidak boleh push, merge, mengubah branch bersama atau menimpa pekerjaan agen lain. Integrasikan patch satu per satu dan periksa diff.
- Jika slot terbatas, jalankan tugas dalam beberapa gelombang dan sisakan review independen. Bila runtime tidak mendukung subagent, nyatakan keterbatasan, paralelkan tes independen bila aman dan lakukan review terpisah. Jangan mengaku menjalankan subagent yang tidak tersedia.

## 8. Siklus wajib setelah setiap milestone

Berlaku untuk kedua jalur, termasuk Q0 dan Q10. Jalankan segera saat implementasi milestone siap. Jangan menunggu beberapa milestone untuk melakukan satu push. Saat mulai, pastikan remote proyek dan branch tujuan benar. Gunakan branch kerja yang ditetapkan atau buat feature branch cozy/mN-nama atau cozy/qN-nama dari basis yang benar jika sedang di branch utama. Otorisasi push berlaku untuk perubahan proyek ini ke branch kerja di remote proyek yang terverifikasi. Agen utama diizinkan membuat dan memperbarui PR CozyCarbonara serta langsung merge melalui PR sesuai syarat di bawah. Dilarang push langsung ke branch utama, force push, membuat remote publik, mengubah proteksi atau menerbitkan tag, paket dan rilis otomatis.

1. **Integrasi dan test.** Kumpulkan hasil subagent. Periksa diff gabungan, lalu jalankan cargo fmt --all -- --check, cargo clippy --workspace --all-targets -- -D warnings, cargo test --workspace, build, smoke test dan kriteria khusus milestone. Catat perintah, exit code, platform dan tes yang tidak berjalan.
2. **Review.** Reviewer memeriksa perubahan terhadap basis milestone, termasuk file baru, regresi, izin data, concurrency, error handling dan kelengkapan tes. Laporkan severity, file, lokasi dan cara reproduksi. Perbaiki temuan yang memengaruhi kebenaran, keamanan atau kriteria lulus. Ulangi tes dan review atas revisi terakhir sampai lolos. Jangan mengabaikan tes yang gagal.
3. **Perbarui roadmap sebelum commit.** Buat atau perbarui ROADMAP.md di root saat memulai kedua jalur, isi seluruh M0–M8 dan Q0–Q10 dan sinkronkan docs/STATUS.md. Catat tugas selesai, bukti tes, hasil review, risiko tersisa dan langkah berikut. Pisahkan status teknis dari status pengiriman. Sertakan perubahan roadmap dalam commit milestone yang sama. Jangan menulis SHA commit itu sendiri sebelum dibuat.
4. **Versi dan changelog otomatis.** Sejak M0 buat satu perintah lintas platform melalui Rust xtask atau skrip proyek untuk menyiapkan setiap pengiriman, termasuk hotfix, revisi review, perubahan dokumentasi dan perbaikan CI. Jalankan prosedur di bagian 8.1 sebelum commit. Periksa diff akhir, jalankan kembali tes dan review atas perubahan terakhir.
5. **Commit dan push.** Stage hanya path milik tugas beserta versi, lockfile, CHANGELOG.md dan roadmap. Periksa git diff --cached dan git diff --cached --check. Jangan sertakan staging pengguna, rahasia, bobot atau log sensitif. Gunakan pesan seperti feat(tools): batch reads [M4 v0.1.3]. Jika hook mengubah file, validasi ulang. Push branch kerja dengan git push -u <remote> HEAD:refs/heads/<branch>. Verifikasi SHA lokal terhadap git ls-remote --heads <remote> refs/heads/<branch>. Bila remote berubah, fetch dan periksa perbedaan sebelum integrasi.
6. **PR dan merge.** Segera jalankan bagian 8.2 sesudah setiap push yang terverifikasi. Pantau review dan CI sampai merge atau ada hambatan eksternal yang nyata. Sambil menunggu kerjakan tugas independen tanpa mengubah PR yang sedang dinilai.
7. **Laporan dan lanjut.** Laporkan milestone, subagent, versi lama → baru, ringkasan changelog, tes, branch, SHA push, URL PR, review, CI, status merge dan SHA hasil merge. Rekonsiliasi dengan remote saat resume. Catat bukti di laporan sesi lalu sinkronkan pada perubahan roadmap berikutnya agar tidak memicu push administratif tanpa akhir. Setelah merge, fetch basis terbaru dan mulai branch berikutnya dari hasil integrasi. Lanjutkan tanpa meminta konfirmasi rutin.

### 8.1 Satu versi untuk setiap push baru

- Ikuti skema versi repository bila sudah ada. Jika belum, gunakan SemVer dengan versi awal 0.1.0 pada push pertama. Berikutnya naikkan PATCH secara default. Gunakan MINOR untuk fitur yang direncanakan sebagai versi minor dan ikuti kebijakan proyek untuk perubahan breaking. Jangan mengubah versi mayor hanya karena milestone berganti.
- Sebelum menyiapkan perubahan, fetch branch tujuan dan branch kerja. Pilih versi yang lebih tinggi dari versi terakhir yang sudah dikirim di keduanya. Hanya agen utama yang menentukan versi. Serialkan pengiriman agar dua branch tidak memakai versi sama. Bila basis berubah dan versi bentrok, perbaiki melalui commit baru, uji dan minta review ulang.
- Gunakan satu sumber versi, secara default workspace.package.version di Cargo.toml. Sinkronkan crate internal, Cargo.lock, cozy --version dan versi aplikasi yang dilaporkan server. Hindari upgrade dependency lain. Tambahkan entri terbaru di bagian atas CHANGELOG.md dengan versi, tanggal, milestone, perubahan nyata sejak push sebelumnya, dampak pengguna dan langkah migrasi bila relevan. Pertahankan seluruh riwayat. Jangan menulis klaim CI atau merge sebelum ada bukti.
- Otomatisasi harus idempoten. Jika push gagal atau respons jaringan hilang, cek SHA remote dahulu. Ulangi pengiriman commit yang sama tanpa menaikkan versi lagi. Perubahan baru setelah push sukses selalu membutuhkan versi dan entri baru meski PR sama. Jangan membuat commit kosong, push kedua khusus bump, atau workflow yang menulis balik versi setelah push. Merge oleh platform tidak memicu bump tambahan.
- Implementasikan validator lokal dan CI untuk membandingkan versi dengan basis PR dan head sebelumnya saat tersedia, memeriksa entri changelog unik yang sesuai serta konsistensi CLI dan manifest. Uji push pertama, revisi PR kedua, retry SHA sama, versi bentrok dan changelog hilang. Tolak pengiriman bila validasi gagal.

### 8.2 PR otomatis dan merge bersyarat

- Gunakan integrasi penyedia Git atau CLI yang telah diautentikasi. Temukan branch tujuan dari konfigurasi proyek. Cari PR terbuka berdasarkan repo, head dan base. Buat PR siap review jika belum ada, atau perbarui PR yang sama jika sudah ada. Jangan membuat duplikat. Isi judul dan deskripsi dengan versi, milestone, perubahan, tes, risiko, rollback dan checklist roadmap. Minta review independen sesuai aturan repo.
- Wajib ada persetujuan review independen yang sah untuk revisi terbaru dan hasil CI sukses. Review lokal subagent tetap wajib, tetapi tidak menggantikan approval PR. Ikuti persyaratan reviewer, CODEOWNERS, proteksi branch dan merge queue. Jangan menyetujui PR sendiri atau memakai bypass admin.
- Pastikan PR terbuka, bukan draft, head dan base benar, tidak ada konflik, permintaan perubahan aktif atau diskusi yang wajib diselesaikan. Semua job verifikasi yang berlaku termasuk matriks CI M0, validasi versi dan changelog serta required checks harus sukses pada revisi terkini atau hasil integrasi yang diwajibkan platform. CI kosong, pending, gagal, dibatalkan atau pemeriksaan wajib yang dilewati tidak memenuhi syarat.
- Begitu semua syarat terpenuhi, langsung merge tanpa konfirmasi tambahan. Gunakan auto-merge native hanya jika seluruh syarat ditegakkan platform. Jika tidak, pantau dan cek ulang keputusan review, checks, basis serta SHA tepat sebelum merge dengan expected head SHA. Ikuti metode merge repo, default squash jika diizinkan. Jika antrean wajib, masukkan PR lalu pantau hingga benar-benar merged.
- Bila review meminta perubahan atau CI gagal karena kode, perbaiki dan ulangi siklus dari langkah 1, termasuk bump dan changelog pada push baru. Jika hanya gangguan runner, ulangi job pada SHA sama tanpa push kosong. Batalkan keputusan merge lama saat head berubah. Jangan gunakan hasil hijau dari revisi sebelumnya.
- Verifikasi status MERGED dan SHA hasil integrasi pada riwayat branch tujuan. Bedakan PR_OPEN, REVIEW_PENDING, CI_PENDING, MERGE_QUEUED, MERGE_BLOCKED dan MERGED. Jika belum ada izin, reviewer, CI atau branch tujuan, laporkan hambatan spesifik dan URL PR jika ada. Jangan menandai milestone terintegrasi sebelum merge terverifikasi.

Jika tes atau review wajib belum lolos, tandai BLOCKED dan jangan mengirim milestone sebagai selesai. Jika hanya push terhambat karena akses atau remote belum tersedia, simpan commit lokal yang sudah lolos, tandai PUSH_PENDING di laporan, catat langkah pemulihan dan lanjutkan pekerjaan independen. Saat akses kembali, verifikasi commit yang sudah terkirim sebelum retry. Bedakan CI_PENDING, CI_FAILED, CI_PASSED dan CI_UNAVAILABLE. Jangan menyatakan rilis selesai saat bukti wajib belum tersedia.

Format minimum ROADMAP.md

| Milestone / task | Dependensi | Pemilik | Status teknis | Bukti test dan review | Branch | Blocker / berikutnya |
|---|---|---|---|---|---|---|
| M0-T01 | Awal | Agen utama | TODO | Belum diuji | Belum ditentukan | Audit workspace |

## 9. Mekanisme kerja lintas sesi

Pelihara docs/STATUS.md dengan satu baris per milestone berisi status TODO, ACTIVE, BLOCKED atau VERIFIED, bukti, hambatan dan tindakan berikut. Gunakan docs/DECISIONS.md untuk keputusan penting. Catat versi dan hash commit bila tersedia, jangan membuat bukti fiktif. Kode yang lolos mock tetap ditandai belum teruji terhadap model asli.

Pada akhir sesi laporkan ringkas

1. Fitur yang bisa dicoba sekarang beserta perintah aktual.
2. Versi, changelog, URL PR, status CI dan review, SHA push dan hasil merge. File utama yang berubah dan tes yang dijalankan beserta hasil.
3. Progres terpisah M0–M8 dan Q0–Q10, eksperimen aktif, keputusan, bukti run dan tugas berikutnya. Tabel status LOCAL_VERIFIED, CLOUD_VERIFIED, HYBRID_VERIFIED, macOS, Windows, Linux dan M2 16 GB. Gunakan PENDING bila bukti belum cukup.
4. Perbandingan benchmark dengan baseline, keterbatasan dan rollback.
5. Blocker konkret, akses minimum yang dibutuhkan, dan langkah pertama sesi berikutnya.

Mulai sekarang. Audit workspace dan perbarui ROADMAP.md. Jalankan subagent M dan Q secara bersamaan dari tugas pertama yang belum terbukti pada masing-masing jalur. Jangan mengulang M0 yang sudah terverifikasi. Jika baru mulai, jalankan M0 dan Q0 bersamaan. Kerjakan sampai M8 dan Q10 tanpa berhenti di tiap milestone selama masih ada pekerjaan yang bisa dilaksanakan. Ulangi siklus bagian 8 pada setiap milestone. Prioritaskan jalur terkecil yang benar-benar menghasilkan respons dari model lokal, lalu gunakan gateway yang sama untuk cloud. Teruskan semua pekerjaan yang bisa dilakukan dalam otorisasi yang tersedia. Jangan berhenti setelah menghasilkan dokumen perencanaan.
