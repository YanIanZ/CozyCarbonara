# Kontrak artefak model v1

Agent 1 menerbitkan manifest, inventaris tensor, dan bukti evaluasi. Agent 2
memiliki pembaca dan keputusan aktivasi berdasarkan kemampuan engine. Skema
JSON Draft 2020-12 menjadi kontrak format. `schema_version`,
`architecture.version`, `runtime.abi`, dan `model_version` memiliki siklus
versi masing-masing. [JSON Schema](../schemas/model-manifest.v1.schema.json) ·
[Spesifikasi Draft 2020-12](https://json-schema.org/draft/2020-12)

## Identitas, lineage, dan integritas

- `model_id` dan `model_version` mengidentifikasi satu kandidat immutable.
  `upstream` menyatakan repositori, revisi 40 digit Git atau digest konten
  64 digit untuk input sintetis, serta lisensi. `parent_artifact` merekam
  model yang menjadi dasar adapter atau merge. `rollback_ref` menyatakan
  artefak pemulihan. Kedua referensi menggunakan ID, versi, dan SHA-256 byte
  file manifest yang dirujuk.
- `artifact_kind` adalah `base`, `adapter`, `merged`, atau `quantized`.
  `dtype` menyatakan format tulis, sedangkan `quant` menyatakan metode
  kuantisasi ekspor. `shards` berisi nama file relatif satu komponen, ukuran
  byte, dan SHA-256 setiap file. Urutan array adalah urutan paket.
  `weights_sha256` merupakan SHA-256 byte lengkap semua shard yang
  dikonkatenasi dalam urutan itu. Paket satu shard memakai digest file yang
  sama pada kedua field.
- `tensor_index_sha256` merupakan SHA-256 inventaris JSON yang dapat
  direproduksi. Rekam array objek `{name,dtype,shape,sha256}`, urutkan menurut
  nama tensor, urutkan key per objek secara leksikografis, dan serialisasi
  sebagai UTF-8 tanpa spasi struktural atau newline akhir. Untuk implementasi
  Python gunakan `json.dumps(rows, ensure_ascii=False, sort_keys=True,
  separators=(",", ":"))`. `shape` mengikuti urutan dimensi pembaca format.
  Digest per tensor menghitung byte yang benar-benar disimpan, termasuk blok
  kuantisasi jika ada, tanpa padding antartensor. Inventaris mengikuti
  payload yang diterbitkan. Tie dan alias dijelaskan di ledger arsitektur.
- `architecture.config_sha256` menghitung byte file konfigurasi yang
  dikonsumsi loader. `architecture.graph_sha256` opsional untuk digest
  deskripsi graf atau patch tunggal yang dibakukan bersama versi.
  `patch_ids` merujuk daftar ID patch pada build yang dipin.
  `tokenizer_sha256` dan `chat_template_sha256` menghitung byte artefak
  tokenizer dan template terkait. Nilai `null` menyatakan artefak tidak
  tersedia atau tidak dipakai, misalnya prototipe dengan ID token sintetis.

## CozyMind dan training

`parameter_ledger` memisahkan parameter unik primary bawaan, auxiliary
bawaan, primary baru, dan visi. Bila diketahui, `active_base_primary` dan
`active_added_primary` melaporkan estimasi jumlah parameter aktif per token.
Dokumen ledger menjelaskan deduplikasi, pemilihan expert, dan anggaran penuh.

Untuk CozyMind, `cozymind` mendeskripsikan ukuran bank, posisi injeksi FFN,
`top_k`, kondisi enable/bypass, dan cakupan MTP serta visi. `expert_shapes`
memakai bentuk logis per layer sesuai urutan dimensi tensor ekspor.
Contoh PyTorch linear memakai `[experts, out, in]` untuk gate, up dan down,
serta `[experts, in]` untuk router. `activation_policy` menamai aturan
routing yang dikontrak, misalnya `topk-full-softmax`. `skip-bank` berarti
mode bypass melewati graf dan state bank. `not_applicable` berlaku untuk
komponen yang tidak dimiliki prototipe. `blocked` berlaku untuk komponen
target yang tesnya masih terhambat.

`training.status = "smoke"` mencatat training lokal untuk membuktikan jalur
gradien, checkpoint dan reload. Artefak menyatakan metode, ID dan versi
dataset, hash dataset, seed, serta langkah yang benar-benar dijalankan.
`eval_reports` hanya memuat referensi JSON relatif pada direktori
`reports/`. Provenance yang lebih rinci, termasuk konfigurasi training,
bukti pembaruan tensor, dan hasil evaluasi, mengikuti laporan yang
direferensikan. Manifest tidak memuat raw dataset, isi chat, atau path host.

`release_stage` yang tidak disetel dipahami sebagai `research`. Skema
meminta status trained, referensi rollback, laporan eval, bentuk dan
kebijakan eksplisit jika artefak CozyMind diklaim stable. Persetujuan
maintainer dan hasil tes kualitas, biaya, kompatibilitas, jadwal staging
serta rollback tetap merupakan keputusan aktivasi terpisah.

## Konsumsi oleh runtime

1. Tolak versi skema dan capability wajib yang tidak dipahami. Cocokkan
   identitas arsitektur, versi graf, backend, dan ABI dengan engine yang
   tersedia. ABI angka pada Carbonara mengikuti `carbonara_abi_version()`.
2. Jalankan validasi skema termasuk assertion format tanggal. Periksa
   nama shard unik, file reguler pada direktori paket, ukuran dan digest,
   dengan implementasi pembuka file aman milik Agent 2. Skema tidak
   melakukan I/O. Pemuat menolak file hilang, tensor yang salah bentuk,
   mismatch lineage, dan artefak yang belum lolos gate aktivasi.
3. Kelola penandatanganan eksternal dan pemeriksaan otorisasi penerbit
   sebagai kebijakan distribusi. Digest memberi integritas byte.
   [Rancangan Carbonara Engine](https://github.com/YanIanZ/CozyCarbonara/pull/3)

## Fixture kontrak

Fixture adapter memakai data dan digest ilustratif. Tes memeriksa skema,
versi, lineage, batas path, format hash, timestamp, dan larangan menjadikan
smoke CozyMind sebagai artefak stable. Tidak ada paket bobot pada fixture.

```sh
uv run --python 3.12 --with jsonschema==4.23.0 --with rfc3339-validator==0.1.4 \
  python -B -m unittest discover -s fixtures/model-manifest -p 'test_*.py'
```

[Fixture valid](../fixtures/model-manifest/valid-adapter.json) ·
[Fixture yang ditolak](../fixtures/model-manifest/invalid-adapter.json)

## Handoff v0.2.3

Basis integrasi `b7edc2551abf2c80d3c4188e7917915cce977e18`. Gunakan
file pada commit draft PR untuk kontrak. SHA-256 byte berikut memudahkan
pembandingan dengan reader preview Agent 2.

| File | SHA-256 |
|---|---|
| schemas/model-manifest.v1.schema.json | `5d4cd6d24744800c4683965ddd51e1546d5ebad8432dbd41e08674b7fc43c7cb` |
| fixtures/model-manifest/valid-adapter.json | `4ba0e26050858f7739edf61b290ad3b2ad6f53aa050891654897a450bc021609` |
| fixtures/model-manifest/invalid-adapter.json | `798679d3474a487636bc6e443ca21ffae75e9f2af00bde905c00e95f6ad529c0` |

Reader preview di worktree runtime belum dinyatakan kompatibel. Terima
fixture valid hanya pada tahap parsing. Tolak aktivasi keduanya.
[Field trace dan batasan](model-cpu.md) berlaku di probe riset saja.
