#!/usr/bin/env bash
# 把 Hugging Face 权重转换为 GGUF
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
HF_MODEL="${HF_MODEL:-}"        # 本地目录，或 REMOTE=1 时的 user/model
OUTFILE="${OUTFILE:-}"
OUTTYPE="${OUTTYPE:-bf16}"      # auto / f16 / bf16 / f32 / q8_0 ...
REMOTE="${REMOTE:-0}"           # 1 = 从 Hugging Face 拉取
MMPROJ="${MMPROJ:-0}"           # 1 = 只转换多模态投影器

if [ -z "$HF_MODEL" ]; then
  echo "用法: HF_MODEL=/path/to/hf-model [OUTFILE=model-bf16.gguf] [OUTTYPE=bf16] [REMOTE=0] [MMPROJ=0] bash $0" >&2
  exit 1
fi

cd "$LLAMA_CPP_DIR"

if ! python3 -c "import gguf" >/dev/null 2>&1; then
  echo "[convert] 缺少 Python 依赖，请先运行：python3 -m pip install -r requirements.txt" >&2
  exit 1
fi

ARGS=(convert_hf_to_gguf.py)
if [ "$REMOTE" = "1" ]; then
  ARGS+=(--remote "$HF_MODEL")
else
  if [ ! -d "$HF_MODEL" ]; then
    echo "[convert] 本地模型目录不存在：$HF_MODEL" >&2
    exit 1
  fi
  ARGS+=("$HF_MODEL")
fi

if [ -n "$OUTFILE" ]; then
  ARGS+=(--outfile "$OUTFILE")
fi
ARGS+=(--outtype "$OUTTYPE")
if [ "$MMPROJ" = "1" ]; then
  ARGS+=(--mmproj)
fi

echo "[convert] python3 ${ARGS[*]}"
python3 "${ARGS[@]}"
echo "[convert] 完成"
