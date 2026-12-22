# CozyCarbonara

Maintained by [@YanIanZ](https://github.com/YanIanZ).

Local-first AI assistant & coding agent for macOS Apple Silicon, Linux x86_64, Windows x86_64.
Reference device: MacBook Air M2, 16 GB unified memory. CLI name: `cozy`.

Default model **CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS** uses the two pinned Unsloth Qwen4-35B-A3B
UD-IQ2_XXS GGUF shards. The CLI, local API and gateway share this name.
Existing `CozyQwen` and `qwen4-35b-a3b` configurations and requests still work. The original
filenames, upstream model ID and checksums stay unchanged. If the files are
already present, set `COZY_MODELS_DIR` to their absolute directory and skip
`model pull`. See [native controls](docs/Q1_BASELINE.md).

## Quickstart

```sh
cargo build --release
./target/release/cozy --version
./target/release/cozy init
./target/release/cozy doctor
```

## Basic commands

| Command | Description |
|---|---|
| `cozy init` | Write default `cozy.toml` if absent |
| `cozy doctor` | OS/arch/backend/config/mock probe report |
| `cozy --version` | Print version |

## Model and runtime

```sh
cozy model search qwen
cozy model pull CozyQwen
cozy model import ./model.gguf
cozy model list
cozy model verify "CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS"
cozy chat --mode local --model CozyQwen "Jawab singkat dalam bahasa Indonesia"
cozy serve --host 127.0.0.1 --port 8080
cozy cloud check --profile staging
cozy chat --mode cloud --profile staging "Hitung 17 kali 23"
cozy chat --mode hybrid --explain-route "Jelaskan fungsi ini"
```

Planned commands

```sh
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

## Q0 • Qwen4-35B-A3B

Run `cargo run -- research inspect` from macOS, Linux or PowerShell to verify
the pinned upstream configuration and print the text graph as JSON.
This requires HTTPS to Hugging Face. It downloads no weights. See
[the architecture audit](docs/QWEN4.md) for the native symbols, tokenizer,
Unsloth UD-IQ2_XXS shards and the distinction between source and runtime support.
Run `cargo test research` offline with cached dependencies.

### Delivery checks

After fetching, use `cargo run -p xtask -- prepare YYYY-MM-DD Q0 "summary" origin/main`.
Append the previous remote head when revising a PR. Use
`cargo run -p xtask -- check origin/main` before pushing. A network retry
reuses the same commit. Check the remote SHA before preparing a new version.

## Local browser chat on Apple Silicon

After building the release CLI and installing both shards, run from the
project root with llama-server 1.2.0 on PATH.

```sh
COZY_MODELS_DIR=/Volumes/Ext/DevCache/cozycarbonara/models ./scripts/cozyqwen-web.sh
```

Adjust the cache directory for your machine. Open [Llama Chat](http://127.0.0.1:18100/)
when the model is ready. This starts llama-server directly, with the alias
`CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS`. You can also run `cozy web`.
The launcher reads the original chat template from the verified first shard
and adds the full name to its system message. Use a new conversation after
restarting. User-provided instructions and prior messages can affect replies.
The UI and API listen only on loopback, without an API key.
Use on a trusted machine. Stop with Ctrl+C before starting another inference
process. The separate `cozy serve` API handles legacy model names.
