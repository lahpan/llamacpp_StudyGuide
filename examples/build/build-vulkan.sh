#!/usr/bin/env bash
# 编译 llama.cpp Vulkan 版
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
BUILD_DIR="${BUILD_DIR:-$LLAMA_CPP_DIR/build-vulkan}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

if [ ! -d "$LLAMA_CPP_DIR/.git" ]; then
  echo "[build-vulkan] 克隆 llama.cpp 到 $LLAMA_CPP_DIR"
  git clone https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
fi

cd "$LLAMA_CPP_DIR"

echo "[build-vulkan] 配置（$BUILD_DIR）"
cmake -B "$BUILD_DIR" -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release

echo "[build-vulkan] 构建（并行 $JOBS）"
cmake --build "$BUILD_DIR" --config Release -j "$JOBS"

echo "[build-vulkan] 验证"
"$BUILD_DIR/bin/llama-cli" --version
"$BUILD_DIR/bin/llama-cli" --list-devices
echo "[build-vulkan] 完成：$BUILD_DIR/bin"
