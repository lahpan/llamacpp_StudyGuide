# examples：可复制运行的脚本

> 这些脚本是**薄封装**：把文档里的命令变成可执行、可改参数的版本；不是生产级部署工具。
> 适用于 Linux / macOS / WSL / Git Bash；Windows 原生 PowerShell 请参考文档中的命令手动执行。

## 约定

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `LLAMA_CPP_DIR` | `$HOME/llama.cpp` | llama.cpp 源码目录 |
| `BUILD_DIR` | `$LLAMA_CPP_DIR/build` | 构建目录（`build-cuda.sh` 默认 `build-cuda`） |
| `BIN_DIR` | `$LLAMA_CPP_DIR/build/bin` | 二进制目录（用 `build-cuda.sh` 构建后请设 `BIN_DIR=$LLAMA_CPP_DIR/build-cuda/bin`；Windows 多配置生成器在 `bin/Release`） |
| `MODEL` | 无（必填） | GGUF 路径 |
| `HF_MODEL` | 无（转换脚本必填） | 本地 HF 目录或 `user/model` |
| `JOBS` | `nproc`（或 4） | 并行构建数 |

## 脚本清单

| 脚本 | 作用 | 主要变量 |
|---|---|---|
| `build/build-cpu.sh` | 克隆（如需要）并编译 CPU 版 | `LLAMA_CPP_DIR`、`BUILD_DIR`、`JOBS` |
| `build/build-cuda.sh` | 编译 CUDA 版 | `BUILD_DIR`、`CUDA_ARCH` |
| `build/build-vulkan.sh` | 编译 Vulkan 版 | `BUILD_DIR` |
| `convert/convert-hf-to-gguf.sh` | HF → GGUF | `HF_MODEL`、`OUTFILE`、`OUTTYPE`、`REMOTE`、`MMPROJ` |
| `run/run-cli.sh` | 用 llama-cli 跑一次生成 | `MODEL`、`PROMPT`、`N`、`CTX`、`NGL`、`FA`、`THREADS`、`DEVICE` |
| `quantize/quantize.sh` | 量化（默认 Q4_K_M） | `INPUT`、`OUTPUT`、`QUANT`、`THREADS`、`IMATRIX`、`PURE`、`DRY_RUN` |
| `serve/start-server.sh` | 启动 llama-server | `MODEL`、`HOST`、`PORT`、`CTX`、`NP`、`NGL`、`FA`、`ALIAS`、`METRICS`、`API_KEY` |
| `serve/chat.sh` | 调 `/v1/chat/completions` | `HOST`、`PORT`、`MODEL_NAME`、`PROMPT`、`MAX_TOKENS`、`STREAM` |
| `bench/bench.sh` | 测 pp / tg | `MODEL`、`PROMPTS`、`GEN`、`DEPTH`、`NGL`、`FA`、`CTK`、`CTV` |

## 典型用法

```bash
# 1) 编译
bash examples/build/build-cpu.sh

# 2) 跑一次
MODEL=/models/qwen3-8b-Q4_K_M.gguf \
  PROMPT="用三句话解释 prefill 和 decode" N=128 \
  bash examples/run/run-cli.sh

# 3) 量化
INPUT=/models/qwen3-8b-bf16.gguf \
  OUTPUT=/models/qwen3-8b-Q4_K_M.gguf QUANT=Q4_K_M \
  bash examples/quantize/quantize.sh

# 4) 起服务 + 调用
MODEL=/models/qwen3-8b-Q4_K_M.gguf PORT=8080 bash examples/serve/start-server.sh
PORT=8080 bash examples/serve/chat.sh

# 5) 测性能
MODEL=/models/qwen3-8b-Q4_K_M.gguf bash examples/bench/bench.sh
```

## 注意

- 脚本不会自动安装系统依赖 / SDK；请先按 [docs/03-编译/01-环境准备.md](../docs/03-编译/01-环境准备.md) 准备。
- 脚本默认 `set -euo pipefail`；任何一步失败会退出。
- 生产部署请使用 systemd / 容器 / 编排，并配置监控、鉴权与回滚（见 [docs/06-服务化](../docs/06-服务化/)）。
- 模型文件体积大，已在 `.gitignore` 中忽略；不要把权重提交进仓库。
