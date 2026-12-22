#!/bin/bash
# Q1 — baseline runner referensi. Input tetap, seed tetap, simpan hash + timing.
# Usage: scripts/q1_baseline.sh [label] [ngl] [prompt]
set -euo pipefail

LABEL="${1:-cpu}"
NGL="${2:-0}"
PROMPT="${3:-Sebutkan 3 warna primer. Jawab sangat singkat.}"
PORT="${Q1_PORT:-18201}"
MODEL="${Q1_MODEL:-/Volumes/Ext/DevCache/cozycarbonara/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="reports/qwen4/q1"
mkdir -p "$OUT"

LLAMA="${COZY_LLAMA_SERVER:-/opt/homebrew/opt/llama.cpp/bin/llama-server}"

"$LLAMA" --offline --alias "q1-$LABEL" --api-key q1key \
  --host 127.0.0.1 --port "$PORT" --model "$MODEL" \
  --ctx-size 2048 --parallel 1 --metrics \
  --load-mode mmap --lazy-mode on --no-repack -ngl "$NGL" \
  > "$OUT/server-$LABEL.log" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer q1key" "http://127.0.0.1:$PORT/health" || true)
  [ "$code" = "200" ] && break
  sleep 3
done
[ "$code" = "200" ] || { echo "server tidak siap"; exit 1; }

START=$(date +%s)
RESP=$(curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H "Authorization: Bearer q1key" -H 'Content-Type: application/json' \
  -d "$(python3 - "$PROMPT" <<'EOF'
import json,sys
print(json.dumps({
  "messages":[{"role":"user","content":sys.argv[1]}],
  "max_tokens":64,"temperature":0.0,"top_p":1.0,"seed":42,
  "cache_prompt":False
}))
EOF
)")
ELAPSED=$(($(date +%s) - START))

echo "$RESP" > "$OUT/run-$LABEL.json"
{
  echo "label=$LABEL ngl=$NGL elapsed=${ELAPSED}s"
  echo "sha256_output=$(printf '%s' "$RESP" | shasum -a 256 | cut -d' ' -f1)"
  grep -E "prompt eval time|eval time|total time" "$OUT/server-$LABEL.log" | tail -3
} > "$OUT/run-$LABEL.meta"

cat "$OUT/run-$LABEL.meta"
