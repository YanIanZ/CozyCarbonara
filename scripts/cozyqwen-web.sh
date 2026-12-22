#!/bin/sh
# Local Llama Chat for an existing CozyQwen cache. No model downloads.
set -eu
: "${COZY_MODELS_DIR:?Set COZY_MODELS_DIR to the absolute directory containing both shards}"
case "$COZY_MODELS_DIR" in /*) ;; *) echo 'Expected an absolute cache path' >&2; exit 2;; esac
model="$COZY_MODELS_DIR/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
"${COZY_BIN:-./target/release/cozy}" model verify CozyQwen
server=$(command -v "${COZY_LLAMA_SERVER:-llama-server}")
exec env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" "$server" \
    --offline --host 127.0.0.1 --port 18100 --alias CozyQwen --ui --no-ui-mcp-proxy \
    --model "$model" --ctx-size 2048 --parallel 1 --load-mode mmap --lazy-mode on --no-repack -ngl 99
