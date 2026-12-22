# DECISIONS — CozyCarbonara

## D-0001 Workspace layout (2026-12-22, M0)
Single binary crate `cozy` plus `xtask` workspace member for cross-platform release chores.
Separate crates only when build/reuse demands it.

## D-0002 Config validation (2026-12-22, M0)
`serde(deny_unknown_fields)` on every config struct so unknown keys fail fast with a helpful message.
Privacy fields default to `false` (deny-by-default).

## D-0003 Logging (2026-12-22, M0)
`tracing` + `tracing-subscriber` compact format, `COZY_LOG` env filter. Never log prompt contents.
`tracing-attributes` was unavailable in the crates.io snapshot for `tracing 0.1.45`;
pinned `tracing` to 0.1.41 and removed the lockfile to resolve.

## D-0004 Fixture isolation (2026-12-22, M0)
`fixtures/rust-bug` is excluded from the workspace so its failing tests never break `cargo test --workspace`.

## D-0005 Versioning (2026-12-22, M0)
Single source: `[workspace.package].version` in Cargo.toml. CI version-guard checks xtask version and
a matching `## [x.y.z]` entry in CHANGELOG.md.

## 2026-12-22 • Target Qwen4

Default konfigurasi baru dan eksperimen native memakai Qwen4-35B-A3B
Unsloth UD-IQ2_XXS dengan konteks awal 2048. Konfigurasi lama tidak ditimpa.
Perubahan ini mengikuti arahan pengguna setelah prompt v2.0. Jangan memakai
model lain untuk menyatakan milestone ini lulus. Jalur Q0 membaca metadata
dari checkpoint resmi. Bobot dan evaluasi inferensi terpisah di Q1.
