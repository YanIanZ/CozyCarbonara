# Q2 • CozyQwen UD-IQ2_XXS • 23 Desember 2026

Kontrol CPU di Mac M2 16 GB dengan libllama 7b923e6 yang sama. Tiga referensi,
satu probe terinstrumentasi OFF dan satu ON pada empat token tetap. Galat
maksimum 0 dan top-1 sama pada ketiga langkah. Kedua shard lolos pemeriksaan
sebelum dan sesudah. Hook router terpicu pada 40 layer, 1.272 pilihan expert
dan 120 interval top-k hingga output. Waktu langkah OFF 3,628 s dan ON
3,674 s (+1,27%). Kompilasi Docker berjalan di host yang sama. Satu pasangan
belum cukup untuk menilai overhead. Tidak ada klaim peningkatan performa.

Keputusan eksperimen terbatas. Pertahankan hook di probe saja. Belum ada
pengukuran kernel dispatch terisolasi, pemakaian cache atau generalisasi
kualitas. Lihat [metrik](metrics.json), [agregat](layers.json) dan
[prosedur](../../../docs/Q1_BASELINE.md).
