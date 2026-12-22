#!/bin/sh
# Local Llama Chat for an existing CozyQwen cache. No model downloads.
set -eu
: "${COZY_MODELS_DIR:?Set COZY_MODELS_DIR to the absolute directory containing both shards}"
case "$COZY_MODELS_DIR" in /*) ;; *) echo 'Expected an absolute cache path' >&2; exit 2;; esac
exec "${COZY_BIN:-./target/release/cozy}" web
