# Q1 • CozyQwen UD-IQ2_XXS • 23 Desember 2026

Mac M2 16 GB, CPU empat thread, tiga keluaran per urutan empat token.
Tiga pengulangan Homebrew identik. Toleransi absolut 0 ditetapkan sebelum
menjalankan kandidat. Build riset memiliki selisih maksimum 2,119467 dan
hanya satu dari tiga top-1 sama. **Tolak penggantian backend**. Build memakai
compiler dan ggml berbeda. Penyebab selisih belum terisolasi. Tidak ada
perubahan bobot. SHA-256 kedua shard cocok sebelum dan setelah inferensi.

Lihat [metrik](metrics.json) dan [prosedur](../../../docs/Q1_BASELINE.md).
Saat run pertama label sementara reference.json keliru. Laporan akhir
metrics.json memuat semua pengulangan dan keputusan yang benar. Runner
berikutnya memperbaiki label dan menambahkan kontrol Q2. Log mentah lokal
tidak disertakan. Docker sedang dikompilasi di host ini sehingga timing
tidak dipakai untuk menyimpulkan performa.
