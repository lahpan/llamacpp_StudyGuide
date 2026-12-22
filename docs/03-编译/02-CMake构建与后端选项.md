# CMake 构建与后端选项

> **一句话**：`cmake -B build` 配置，`cmake --build build --config Release` 构建；要哪个后端，就在配置阶段加对应的 `-DGGML_*` 开关。
>
> 学习目标：能编出 CPU 版与至少一种加速版；知道常用开关、产物清单与多后端用法。

---

## 1. 获取源码与最简构建

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp

# 配置（默认 Release；CPU 后端）
cmake -B build -DCMAKE_BUILD_TYPE=Release

# 构建（并行）
cmake --build build --config Release -j 8

# 验证
./build/bin/llama-cli --version
./build/bin/llama-cli --list-devices
```

- 输出目录：单配置生成器在 `build/bin/`；Windows 多配置生成器在 `build/bin/Release/`。
- 加速重复编译：装 `ccache`；或使用 Ninja：`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`。

---

## 2. 常用后端构建命令

```bash
# NVIDIA CUDA（需 CUDA Toolkit；默认也会编 CPU 后端）
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --config Release -j 8

# 指定 GPU 架构（不自动探测时）
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;89"

# 非本机构建（二进制覆盖所有 CUDA GPU，可能触发 JIT）
cmake -B build-cuda -DGGML_CUDA=ON -DGGML_NATIVE=OFF

# Vulkan（跨厂商 GPU）
cmake -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --config Release -j 8

# Metal（macOS 默认开启；关闭用 -DGGML_METAL=OFF）
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 8

# AMD HIP / ROCm
cmake -B build-hip -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release

# 昇腾 CANN
cmake -B build-cann -DGGML_CANN=ON -DCMAKE_BUILD_TYPE=Release

# Intel SYCL
cmake -B build-sycl -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release

# 多个后端同时编（运行时用 --device 选择）
cmake -B build-multi -DGGML_CUDA=ON -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
```

> 后端选项与版本相关：例如旧版本用 `LLAMA_CUDA`，现在用 `GGML_CUDA`。以仓库 `docs/build.md` 与 CMake 提示为准。

---

## 3. 常用 CMake 选项速查

| 选项 | 作用 | 备注 |
|---|---|---|
| `CMAKE_BUILD_TYPE=Release` | 优化构建 | 默认即 Release（非 MSVC / Xcode） |
| `CMAKE_BUILD_TYPE=Debug` | 调试构建 | 配 `-DLLAMA_SANITIZE_ADDRESS=ON` 等 |
| `GGML_CUDA=ON` | CUDA 后端 | 需 CUDA Toolkit |
| `GGML_VULKAN=ON` | Vulkan 后端 | 需 Vulkan SDK |
| `GGML_METAL=ON/OFF` | Metal 后端 | macOS 默认 ON |
| `GGML_CANN=ON` | 昇腾 CANN 后端 | 需 CANN Toolkit |
| `GGML_HIP=ON` | AMD ROCm | — |
| `GGML_SYCL=ON` | Intel SYCL | 需 oneAPI |
| `GGML_BLAS=ON` + `GGML_BLAS_VENDOR=OpenBLAS` | CPU BLAS 加速 | 主要提升大 batch prompt |
| `GGML_NATIVE=ON/OFF` | 按本机 CPU 指令集优化 | 交叉编译 / 分发时设 OFF |
| `GGML_OPENMP=ON/OFF` | OpenMP 线程 | 默认视平台 |
| `BUILD_SHARED_LIBS=OFF` | 静态链接 | 发布单文件时常用 |
| `GGML_BACKEND_DL=ON` | 后端动态加载（`.so` / `.dll`） | 同一二进制适配不同机器 |
| `LLAMA_BUILD_SERVER=ON/OFF` | 是否构建 `llama-server` 等 | 默认 ON |
| `LLAMA_BUILD_APP=ON/OFF` | 是否构建统一入口 `llama` | 默认 ON |
| `LLAMA_BUILD_TESTS=ON/OFF` | 构建测试（含 `test-backend-ops`） | 后端开发必开 |
| `LLAMA_BUILD_EXAMPLES=ON/OFF` | 构建示例 | 默认 ON |
| `LLAMA_OPENSSL=ON/OFF` | HTTPS 支持 | 没装 OpenSSL 时可关 |
| `LLAMA_CURL=ON/OFF` | 用 libcurl 下载模型 | 旧选项；新版 `-hf` 下载由内置逻辑处理 |

---

## 4. 构建产物：build/bin 里有什么

| 可执行文件 | 作用 | 对应文档 |
|---|---|---|
| `llama` | **统一入口**：`llama cli` / `llama serve` / `llama download` / `llama bench` / `llama quantize` 等 | [运行](../04-运行/02-llama-cli快速运行.md) |
| `llama-cli` | 命令行对话 / 补全 | [运行](../04-运行/02-llama-cli快速运行.md) |
| `llama-server` | OpenAI 兼容 HTTP 服务 | [服务化](../06-服务化/01-llama-server入门.md) |
| `llama-quantize` | 量化工具 | [量化](../05-量化/03-llama-quantize实操.md) |
| `llama-imatrix` | 计算重要性矩阵 | [量化](../05-量化/03-llama-quantize实操.md) |
| `llama-bench` | 性能测试（pp / tg） | [prefill/decode 实例](../02-架构与数据流/03-prefill与decode.md) |
| `llama-perplexity` | PPL / KLD 评估 | [量化评估](../05-量化/04-量化评估与选型.md) |
| `llama-tokenize` | 分词调试 | [运行](../04-运行/01-模型文件与获取.md) |
| `test-backend-ops` | 后端算子一致性测试 | [自定义后端](03-自定义后端接入构建.md) |

> 新版统一入口 `llama` 的隐藏子命令包括 `quantize`、`bench`、`perplexity`、`completion` 等（`llama help all` 可看）。旧脚本继续用 `llama-cli` / `llama-server` 也完全没问题。

---

## 5. 多后端与设备选择

```bash
# 列出可用设备（名称、类型、显存）
./build/bin/llama-cli --list-devices

# 只用 CUDA0
./build/bin/llama-cli -m model.gguf -dev CUDA0

# 禁用 GPU，强制 CPU
./build/bin/llama-cli -m model.gguf -dev none

# 同时编了 CUDA + Vulkan，按需选择
./build/bin/llama-cli -m model.gguf -dev CUDA0
./build/bin/llama-cli -m model.gguf -dev Vulkan0
```

- 多后端可以同时编进同一个二进制；运行时 `--device` 选择。
- `--list-devices` 能看到后端是否真的注册成功；看不到 = 没编进来或驱动 / SDK 有问题。

---

## 6. 静态链接、动态后端与安装

```bash
# 静态构建（便于分发）
cmake -B build-static -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-static --config Release -j 8

# 动态后端：同一二进制在不同机器加载不同后端库
cmake -B build-dl -DGGML_BACKEND_DL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-dl --config Release -j 8

# 安装到前缀（可选）
cmake --install build --prefix /opt/llama.cpp
```

---

## 7. 构建流程图

```mermaid
flowchart TB
    A["git clone"] --> B["cmake -B build<br/>选择生成器 / 后端开关 / Release"]
    B --> C{"配置成功？"}
    C -- "否" --> X["看错误：缺 SDK / 编译器 / 选项拼写"]
    C -- "是" --> D["cmake --build build --config Release -j"]
    D --> E["生成 build/bin：<br/>llama / llama-cli / llama-server /<br/>llama-quantize / llama-bench ..."]
    E --> F["验证：--version / --list-devices"]
    F --> G["跑一个模型：llama-cli -hf ..."]
```

---

## 8. 要点回顾

- 配置用 `-DGGML_<BACKEND>=ON`，构建用 `cmake --build ... --config Release -j`。
- 产物在 `build/bin/`；统一入口 `llama` 与旧工具并存。
- 多后端可共存；`--list-devices` 验证；`-dev` 选择。
- 静态 / 动态后端 / 安装是发布时的可选项。

## 9. 自检

1. 编 CUDA 版的完整两条命令是什么？怎么指定 GPU 架构？
2. `--list-devices` 看不到 GPU，可能是什么原因？
3. 静态构建、动态后端分别解决什么问题？

**下一步**：[03-自定义后端接入构建.md](03-自定义后端接入构建.md) →
