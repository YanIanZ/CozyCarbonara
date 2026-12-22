# CozyCarbonara

Local-first AI assistant & coding agent for macOS Apple Silicon, Linux x86_64, Windows x86_64.
Reference device: MacBook Air M2, 16 GB unified memory. CLI name: `cozy`.

Current state: **M0 — Foundation and CI** (skeleton CLI + config + mock provider). Real inference arrives in M1.

## Quickstart

```sh
cargo build --release
./target/release/cozy --version
./target/release/cozy init
./target/release/cozy doctor
```

## Commands implemented (M0)

| Command | Description |
|---|---|
| `cozy init` | Write default `cozy.toml` if absent |
| `cozy doctor` | OS/arch/backend/config/mock probe report |
| `cozy --version` | Print version |

## Contract commands (planned, M1+)

```sh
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
```

## Configuration

Copy `cozy.example.toml` to `cozy.toml` or run `cozy init`. Unknown keys are rejected at startup.
Privacy defaults: `allow_cloud = false`, `allow_workspace_upload = false`, `allow_telemetry = false`.

## Development

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Fixture with deterministic bug: `fixtures/rust-bug` (`cargo test` there fails until M4 fixes it).

## Docs

- [Roadmap](ROADMAP.md)
- [Status](docs/STATUS.md)
- [Decisions](docs/DECISIONS.md)
- [Next tasks](docs/NEXT_TASKS.md)
- [Changelog](CHANGELOG.md)
