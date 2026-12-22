#!/usr/bin/env bash
# 调用 /v1/chat/completions
set -euo pipefail

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
MODEL_NAME="${MODEL_NAME:-qwen3-8b}"
PROMPT="${PROMPT:-用三句话解释 prefill 和 decode}"
MAX_TOKENS="${MAX_TOKENS:-128}"
STREAM="${STREAM:-1}"           # 1 = 流式（SSE），0 = 非流式
API_KEY="${API_KEY:-}"

if ! command -v curl >/dev/null 2>&1; then
  echo "[chat] 需要 curl" >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "[chat] 需要 python3 来安全构造 JSON" >&2
  exit 1
fi

payload=$(python3 - "$PROMPT" "$MODEL_NAME" "$MAX_TOKENS" "$STREAM" <<'PY'
import json
import sys

prompt, model, max_tokens, stream = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1"
print(json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": max_tokens,
    "stream": stream,
}, ensure_ascii=False))
PY
)

HEADERS=(-H "Content-Type: application/json")
[ -n "$API_KEY" ] && HEADERS+=(-H "Authorization: Bearer $API_KEY")

URL="http://${HOST}:${PORT}/v1/chat/completions"
echo "[chat] POST $URL (stream=$STREAM)"
if [ "$STREAM" = "1" ]; then
  curl -sN "$URL" "${HEADERS[@]}" -d "$payload"
else
  curl -s "$URL" "${HEADERS[@]}" -d "$payload"
  echo
fi
