# Berikutnya • CozyQwen

1. M2 — Uji staging HTTPS dari perangkat kedua setelah host, sertifikat,
   token dan izin tersedia. Periksa isolasi KV antaridentitas sebelum
   mengaktifkan akses multi-tenant.
2. Q1 — Isolasi perbedaan build Homebrew dan lokal. Samakan compiler,
   varian kernel ggml CPU dan flags lalu ulangi kontrol token tetap.
   Pertahankan runtime produk sampai ada bukti kesetaraan.
3. Q2 — Ulangi waktu ON/OFF dengan cache dan beban host terkontrol.
   Pisahkan waktu dispatch dari keseluruhan FFN dan ukur cache, aktivasi
   terbatas, page faults serta peak memory. Lihat [prosedur](Q1_BASELINE.md).
4. M3 dan Q3 — Ikuti prasyarat [roadmap](../ROADMAP.md).
