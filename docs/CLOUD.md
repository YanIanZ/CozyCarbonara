# Staging privat M2

**CLOUD_PENDING.** Paket ini menargetkan satu host Linux x86_64 staging berizin.
Uji paket lokal tanpa bobot tidak mencakup GPU, sertifikat staging atau inferensi
dari host kedua. Gunakan host dengan RAM memadai untuk inferensi container.

Klien → terowongan SSH → NGINX TCP pada loopback host port 8443 → TLS 1.3 di proxy
`deployment/gateway` → `cozy serve` di 127.0.0.1:8080 → satu anak
`llama-server` dengan kunci sementara. Proxy dan runtime berbagi namespace
jaringan Docker internal. Ingress UID 10003 meneruskan TCP ke runtime:8443 tanpa
membaca kunci TLS. Hanya ingress terhubung ke jaringan frontend.
Gateway memakai alamat upstream tetap, tanpa proxy dari environment.
Proxy berjalan sebagai UID 10002 dan runtime sebagai UID 10001. Root filesystem
read-only. Akses volume model saat melayani hanya baca.

## Persiapan tanpa daemon

```sh
docker compose --profile provision config --quiet
docker compose -f compose.yaml -f compose.gpu.yaml --profile provision config --quiet
(cd deployment/gateway && CGO_ENABLED=0 go test ./... && go vet ./...)
```

Berkas Dockerfile mengunci digest image dasar dan commit llama.cpp
`7b923e60af99239b876f33c192b736623ab573cf`. Paket apt masih bergantung
pada snapshot repositori saat build. Catat ID image akhir dan simpan salinan
image untuk rollback. Tidak ada bobot atau rahasia di konteks build.

## Provisioning pada host berizin

Siapkan Docker Engine modern dan Compose v2.32+ atau v5, ruang SSD untuk dua
shard (23.40 GB desimal), build, file sementara dan cadangan. Alokasi CPU
default empat core dan batas RAM 32 GiB adalah konfigurasi awal, belum hasil
benchmark. Gunakan versi Engine yang mengisolasi binding loopback dan firewall
yang menolak akses masuk selain SSH dari jaringan admin.

Salin `.env.example` ke `.env` jika belum ada. Isi `COZY_BUILD_ID` dengan
identitas build unik seperti SHA Git. Direktori `COZY_TLS_DIR` di luar checkout
berisi hanya `fullchain.pem` (SAN nama DNS staging), `key.pem` dan `clients`.
Sediakan melalui pengelola rahasia host. Gunakan direktori 0750, file 0640,
pemilik admin dan grup efektif 10002 atau pemetaan UID yang sesuai. Private key
tidak dikirim ke klien. Mount direktori memungkinkan penggantian atomik file.

Satu baris per kunci di `clients` berisi ID klien, scope `read` atau `chat`,
dan 64 digit heksadesimal SHA-256 huruf kecil dari token tanpa newline,
dipisahkan spasi. Scope chat mencakup read. Buat token acak minimal 32 byte
untuk setiap klien di secret manager. Contoh dari shell privat tanpa xtrace,
dengan token 64 digit heksadesimal dari secret manager di `COZY_STAGING_TOKEN`.

```sh
digest=$(printf '%s' "${COZY_STAGING_TOKEN:?}" | openssl dgst -sha256 -r | cut -d' ' -f1)
printf 'client-a chat %s\n' "$digest"
unset digest
```

Pasang hanya hasil baris digest. Proxy membaca ulang setiap permintaan.
Tambahkan digest baru dengan ID sama, uji, lalu cabut yang lama dengan
menghapus barisnya. Gunakan penggantian atomik di direktori yang sama.
Duplikat digest atau format salah memicu 503. Pencabutan memblokir permintaan
baru. Untuk memutus stream aktif atau mengganti sertifikat, restart edge.

```sh
docker compose pull ingress
docker compose build runtime edge
docker compose --profile provision run --rm --no-deps provision
docker compose --profile provision run --rm --no-deps provision model verify CozyQwen
docker compose up -d --no-build --pull never runtime edge ingress
docker compose ps
docker compose images
docker compose logs --tail=50 runtime edge ingress
```

Langkah provision adalah unduhan manual terpisah melalui jaringan download.
Jalankan hanya sesudah persetujuan unduh. Satu-satunya target inferensi
adalah `CozyQwen` (Unsloth Qwen4-35B-A3B UD-IQ2_XXS, konteks 2048).
Klien staging memilih `CozyQwen` dari `/v1/models`. Untuk kompatibilitas
dengan server lama, klien memakai `qwen4-35b-a3b` jika hanya ID lama yang
tersedia untuk model ini. Jika keduanya tidak terdaftar, pesan tidak dikirim.

Jangan menjalankan provision bersamaan dengan inferensi. Untuk NVIDIA gunakan driver dan
container toolkit yang cocok CUDA 12.8, tambahkan
`-f compose.yaml -f compose.gpu.yaml` setelah setiap `docker compose`.
Periksa dukungan perangkat dan konsumsi memori secara terpisah di host.
Override ini membangun CUDA dan meminta satu perangkat. Supervisor saat ini
meminta `-ngl 99` untuk CozyQwen pada mode auto. Periksa log runtime untuk
memastikan jumlah layer yang benar-benar dipindahkan ke GPU.

## Smoke dari host kedua

Buka terowongan di terminal terpisah memakai host key SSH yang terverifikasi.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:9443:127.0.0.1:8443 staging
```

Ganti domain contoh dengan SAN staging. Gunakan CA yang dipercaya, tanpa
melewati verifikasi TLS. Token hanya lewat stdin ke curl. Gunakan prompt
sintetis. `/readyz` mengembalikan 503 sampai inference pertama memuat model.

```sh
staging_request() {
  printf 'Authorization: Bearer %s\n' "${COZY_STAGING_TOKEN:?}" |
    curl --silent --show-error --fail-with-body --noproxy '*' --max-time 150 \
      --resolve staging.example.invalid:9443:127.0.0.1 --cacert ./staging-ca.pem \
      -H @- "$@"
}
base=https://staging.example.invalid:9443
staging_request "$base/healthz"
staging_request "$base/v1/models"
staging_request "$base/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"CozyQwen","messages":[{"role":"user","content":"Hitung 17 kali 23"}],"max_tokens":128}'
staging_request "$base/readyz"
```

Ulangi dengan `"stream":true` dan curl `-N`. Catat HTTP, versi, status TLS,
hash model, ID image, hasil dan durasi tanpa token. Uji tanpa Authorization
(401), read untuk POST (403), token dicabut (401), beban >1 MiB (413),
kuota habis atau slot sibuk (429), timeout (504 sebelum header), lalu
`docker compose restart runtime edge ingress` dan ulangi smoke. Docker healthcheck
hanya membuktikan HTTP lokal. Hasil dari klien kedua diperlukan sebelum
menulis CLOUD_VERIFIED.

## Batas dan pemulihan

Proxy menerima paling banyak delapan request aktif dan 30 request per ID per
menit kalender, termasuk pemeriksaan kesehatan oleh klien. Kuota di memori
reset saat restart. Tidak ada antrean inferensi, satu slot aktif. Deadline
header upstream 125 detik, batas tulis 140 detik. Proxy membuang header
klien, membatasi path, tidak menyimpan isi chat, dan tidak memiliki cache
respons. Isolasi KV cache antaridentitas di backend belum terbukti.
**Gunakan satu deployment per batas kepercayaan** dengan nama project Compose,
direktori kunci dan port berbeda. Jangan gunakan sebagai layanan multi-tenant.

Sebelum upgrade, hentikan stack dengan `docker compose down` tanpa opsi
penghapus volume. Cadangkan volume models memakai snapshot konsisten host,
konfigurasi beserta revisi, dan rahasia di penyimpanan terenkripsi terpisah.
Simpan image sebelumnya dengan `docker image save`. Untuk pemulihan, pulihkan
volume sesuai nama project dan kepemilikan UID, atau lakukan provision manual.
Jalankan verify kembali sebelum startup. Upgrade menggunakan COZY_BUILD_ID
baru. Jika smoke gagal, hentikan stack, pulihkan revisi Compose dan konfigurasi,
pulihkan deployment/ingress.conf dan image ingress yang cocok,
muat image lama dengan `docker image load`, gunakan ID sebelumnya,
jalankan up dengan `--no-build --pull never` dan ulangi smoke. Teardown
dengan down dan tutup terowongan. Cabut kunci staging setelah pengujian.
