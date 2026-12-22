#!/usr/bin/env bash
# 用 llama-cli 跑一次生成
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
BIN_DIR="${BIN_DIR:-$LLAMA_CPP_DIR/build/bin}"
MODEL="${MODEL:-}"
PROMPT="${PROMPT:-用三句话解释 prefill 和 decode}"
N="${N:-128}"
CTX="${CTX:-4096}"
NGL="${NGL:-all}"
FA="${FA:-auto}"
THREADS="${THREADS:-}"
DEVICE="${DEVICE:-}"
SYS="${SYS:-}"

if [ -z "$MODEL" ]; then
  echo "用法: MODEL=/path/to/model.gguf [PROMPT=...] [N=128] [CTX=4096] [NGL=all] [FA=auto] [THREADS=] [DEVICE=] [SYS=] bash $0" >&2
  exit 1
fi

if [ ! -x "$BIN_DIR/llama-cli" ]; then
  echo "[run] 找不到 $BIN_DIR/llama-cli，请先编译或设置 BIN_DIR" >&2
  exit 1
fi

ARGS=(-m "$MODEL" -p "$PROMPT" -n "$N" -c "$CTX" -ngl "$NGL" -fa "$FA")
[ -n "$THREADS" ] && ARGS+=(-t "$THREADS")
[ -n "$DEVICE" ] && ARGS+=(-dev "$DEVICE")
[ -n "$SYS" ] && ARGS+=(-sys "$SYS")

echo "[run] $BIN_DIR/llama-cli ${ARGS[*]}"
"$BIN_DIR/llama-cli" "${ARGS[@]}"
