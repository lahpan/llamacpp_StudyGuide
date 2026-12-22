#!/usr/bin/env bash
# 用量化工具把高精度 GGUF 量化为指定类型
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
BIN_DIR="${BIN_DIR:-$LLAMA_CPP_DIR/build/bin}"
INPUT="${INPUT:-}"              # 高精度 GGUF（bf16 / f16 / f32）
OUTPUT="${OUTPUT:-}"
QUANT="${QUANT:-Q4_K_M}"
THREADS="${THREADS:-8}"
IMATRIX="${IMATRIX:-}"          # 可选：imatrix.gguf
PURE="${PURE:-0}"               # 1 = --pure
DRY_RUN="${DRY_RUN:-0}"         # 1 = --dry-run

if [ -z "$INPUT" ]; then
  echo "用法: INPUT=model-bf16.gguf [OUTPUT=model-Q4_K_M.gguf] [QUANT=Q4_K_M] [THREADS=8] [IMATRIX=] [PURE=0] [DRY_RUN=0] bash $0" >&2
  exit 1
fi

if [ ! -x "$BIN_DIR/llama-quantize" ]; then
  echo "[quantize] 找不到 $BIN_DIR/llama-quantize，请先编译或设置 BIN_DIR" >&2
  exit 1
fi
if [ ! -f "$INPUT" ]; then
  echo "[quantize] 输入不存在：$INPUT" >&2
  exit 1
fi

if [ -z "$OUTPUT" ]; then
  OUTPUT="${INPUT%.gguf}-${QUANT}.gguf"
fi

ARGS=()
[ "$PURE" = "1" ] && ARGS+=(--pure)
if [ -n "$IMATRIX" ]; then
  if [ ! -f "$IMATRIX" ]; then
    echo "[quantize] imatrix 不存在：$IMATRIX" >&2
    exit 1
  fi
  ARGS+=(--imatrix "$IMATRIX")
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "[quantize] dry-run: $BIN_DIR/llama-quantize ${ARGS[*]} $INPUT $QUANT"
  "$BIN_DIR/llama-quantize" "${ARGS[@]}" "$INPUT" "$QUANT"
else
  echo "[quantize] $BIN_DIR/llama-quantize ${ARGS[*]} $INPUT $OUTPUT $QUANT $THREADS"
  "$BIN_DIR/llama-quantize" "${ARGS[@]}" "$INPUT" "$OUTPUT" "$QUANT" "$THREADS"
  echo "[quantize] 完成：$OUTPUT"
fi
