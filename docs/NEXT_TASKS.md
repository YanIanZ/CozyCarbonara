# NEXT_TASKS — CozyCarbonara

## Selesai (M0)
- Workspace, xtask, config, logging, mock provider, fixture bug, CLI init/doctor/version, CI, docs.

## Berikutnya (M1 — Chat lokal nyata)
1. Model registry berbasis manifest (`src/models/registry.rs`) + `cozy model search/list/verify`.
2. Downloader: cek ruang disk, resume, file sementara, lock, verifikasi SHA-256, rename atomik.
3. `cozy model import <path>` offline.
4. Supervisor llama-server (`src/server/supervisor.rs`): loopback, validasi port, health probe, shutdown bersih.
5. `cozy chat --mode local --model ...` via HTTP lokal.
6. `cozy serve --host --port`: /healthz, /readyz, /v1/models, /v1/chat/completions (SSE + non-stream).
7. Uji: file korup, port bentrok, proses mati, cancel, startup ulang; bukti tanpa egress mode local.
8. Baseline awal di reports/.

## Blocker
- Remote Git belum dikonfigurasi: push/PR PUSH_PENDING.
