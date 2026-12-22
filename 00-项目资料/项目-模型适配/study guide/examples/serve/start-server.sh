#!/usr/bin/env bash
# 启动 llama-server（OpenAI 兼容 HTTP 服务）
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
BIN_DIR="${BIN_DIR:-$LLAMA_CPP_DIR/build/bin}"
MODEL="${MODEL:-}"
HOST="${HOST:-127.0.0.1}"       # 对外暴露前请加网关 / 鉴权 / TLS
PORT="${PORT:-8080}"            # 新版默认端口是 9931；示例统一用 8080
CTX="${CTX:-4096}"
NP="${NP:-4}"
NGL="${NGL:-all}"
FA="${FA:-auto}"
ALIAS="${ALIAS:-qwen3-8b}"
METRICS="${METRICS:-1}"
API_KEY="${API_KEY:-}"

if [ -z "$MODEL" ]; then
  echo "用法: MODEL=/path/to/model.gguf [HOST=127.0.0.1] [PORT=8080] [CTX=4096] [NP=4] [NGL=all] [FA=auto] [ALIAS=qwen3-8b] [METRICS=1] [API_KEY=] bash $0" >&2
  exit 1
fi

if [ ! -x "$BIN_DIR/llama-server" ]; then
  echo "[serve] 找不到 $BIN_DIR/llama-server，请先编译或设置 BIN_DIR" >&2
  exit 1
fi

ARGS=(-m "$MODEL" --host "$HOST" --port "$PORT" -c "$CTX" -np "$NP" -ngl "$NGL" -fa "$FA" --alias "$ALIAS")
[ "$METRICS" = "1" ] && ARGS+=(--metrics)
[ -n "$API_KEY" ] && ARGS+=(--api-key "$API_KEY")

echo "[serve] $BIN_DIR/llama-server ${ARGS[*]}"
echo "[serve] 健康检查：curl http://$HOST:$PORT/health"
exec "$BIN_DIR/llama-server" "${ARGS[@]}"
