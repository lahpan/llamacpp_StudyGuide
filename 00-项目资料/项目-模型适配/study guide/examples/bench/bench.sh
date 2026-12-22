#!/usr/bin/env bash
# 用 llama-bench 分别测 prefill（pp）与 decode（tg）
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
BIN_DIR="${BIN_DIR:-$LLAMA_CPP_DIR/build/bin}"
MODEL="${MODEL:-}"
PROMPTS="${PROMPTS:-128,512,2048}"
GEN="${GEN:-128}"
DEPTH="${DEPTH:-0,4096}"
NGL="${NGL:-99}"
FA="${FA:-auto}"
CTK="${CTK:-}"
CTV="${CTV:-}"

if [ -z "$MODEL" ]; then
  echo "用法: MODEL=/path/to/model.gguf [PROMPTS=128,512,2048] [GEN=128] [DEPTH=0,4096] [NGL=99] [FA=auto] [CTK=] [CTV=] bash $0" >&2
  exit 1
fi

if [ ! -x "$BIN_DIR/llama-bench" ]; then
  echo "[bench] 找不到 $BIN_DIR/llama-bench，请先编译或设置 BIN_DIR" >&2
  exit 1
fi

COMMON=(-m "$MODEL" -d "$DEPTH" -ngl "$NGL" -fa "$FA")
[ -n "$CTK" ] && COMMON+=(-ctk "$CTK")
[ -n "$CTV" ] && COMMON+=(-ctv "$CTV")

echo "[bench] === prefill (pp) ==="
"$BIN_DIR/llama-bench" "${COMMON[@]}" -p "$PROMPTS" -n 0

echo
echo "[bench] === decode (tg) ==="
"$BIN_DIR/llama-bench" "${COMMON[@]}" -p 0 -n "$GEN"
