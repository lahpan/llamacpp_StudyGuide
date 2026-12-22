#!/usr/bin/env bash
# 编译 llama.cpp CUDA 版
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
BUILD_DIR="${BUILD_DIR:-$LLAMA_CPP_DIR/build-cuda}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
CUDA_ARCH="${CUDA_ARCH:-}"   # 例如 "86;89"；留空则自动探测

if ! command -v nvcc >/dev/null 2>&1; then
  echo "[build-cuda] 找不到 nvcc，请先安装 CUDA Toolkit 并配置 PATH" >&2
  exit 1
fi

if [ ! -d "$LLAMA_CPP_DIR/.git" ]; then
  echo "[build-cuda] 克隆 llama.cpp 到 $LLAMA_CPP_DIR"
  git clone https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
fi

cd "$LLAMA_CPP_DIR"

CMAKE_ARGS=(-B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON)
if [ -n "$CUDA_ARCH" ]; then
  CMAKE_ARGS+=("-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}")
fi

echo "[build-cuda] 配置（$BUILD_DIR）"
cmake "${CMAKE_ARGS[@]}"

echo "[build-cuda] 构建（并行 $JOBS）"
cmake --build "$BUILD_DIR" --config Release -j "$JOBS"

echo "[build-cuda] 验证"
"$BUILD_DIR/bin/llama-cli" --version
"$BUILD_DIR/bin/llama-cli" --list-devices
echo "[build-cuda] 完成：$BUILD_DIR/bin"
