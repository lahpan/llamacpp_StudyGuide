#!/usr/bin/env bash
# 编译 llama.cpp CPU 版
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
BUILD_DIR="${BUILD_DIR:-$LLAMA_CPP_DIR/build}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

if [ ! -d "$LLAMA_CPP_DIR/.git" ]; then
  echo "[build-cpu] 克隆 llama.cpp 到 $LLAMA_CPP_DIR"
  git clone https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
fi

cd "$LLAMA_CPP_DIR"

echo "[build-cpu] 配置（$BUILD_DIR）"
cmake -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release

echo "[build-cpu] 构建（并行 $JOBS）"
cmake --build "$BUILD_DIR" --config Release -j "$JOBS"

echo "[build-cpu] 验证"
"$BUILD_DIR/bin/llama-cli" --version
"$BUILD_DIR/bin/llama-cli" --list-devices
echo "[build-cpu] 完成：$BUILD_DIR/bin"
