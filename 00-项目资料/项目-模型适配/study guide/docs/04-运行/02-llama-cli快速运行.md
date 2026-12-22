# llama-cli 快速运行：第一次跑通

> **一句话**：`llama-cli -m model.gguf -p "..." -n 128` 就能跑；新版也可以用统一入口 `llama cli`。先跑通，再看日志里的 prefill / decode 时间。
>
> 学习目标：能独立跑通一次生成；看懂关键参数与输出；会用 `--list-devices` / `--verbose-prompt` 诊断。

---

## 1. 最小命令

```bash
# 方式一：本地 GGUF
./build/bin/llama-cli -m /path/to/model-Q4_K_M.gguf \
  -p "用三句话解释 prefill 和 decode" -n 128

# 方式二：从 Hugging Face 自动下载
./build/bin/llama-cli -hf Qwen/Qwen3-8B-GGUF:Q4_K_M \
  -p "用三句话解释 prefill 和 decode" -n 128

# 方式三：新版统一入口（等价于 llama-cli）
./build/bin/llama cli -m /path/to/model-Q4_K_M.gguf \
  -p "用三句话解释 prefill 和 decode" -n 128
```

**参数含义**：

| 参数 | 作用 | 建议 |
|---|---|---|
| `-m, --model` | 本地 GGUF 路径 | 分片模型传主分片 |
| `-hf` | Hugging Face 仓库（可带 `:quant`） | 首次会下载 |
| `-p, --prompt` | 提示词 | 短测试够用；长文本用 `-f file` |
| `-n, --predict` | 最多生成多少 token | `-1` 表示不限；`-n 0` 只做 prefill |
| `-c, --ctx-size` | 上下文长度 | 默认取模型训练长度；按显存调小 |
| `-ngl` | 卸载到 GPU 的层数 | `all` / `99` 尽量全放 GPU |
| `-t` | CPU 线程数 | 物理核数；不要盲目开满 |
| `-fa` | Flash Attention | `auto` 默认；长上下文建议 `on` |
| `-sys` | 系统提示 | 对话场景使用 |
| `--list-devices` | 列出设备 | 先确认后端被编进来 |

---

## 2. 交互式对话与单轮

```bash
# 不带 -p 直接运行，进入交互式对话（按提示输入；不同版本交互细节略有差异）
./build/bin/llama-cli -m model.gguf -c 4096 -ngl all

# 单轮：给 system + prompt，生成完退出
./build/bin/llama-cli -m model.gguf \
  -sys "你是一个简洁的中文助手" \
  -p "什么是 KV cache？" -n 128 -st
```

- `-st, --single-turn`：只跑一轮就退出（预置 prompt 时不进入交互）。
- `--jinja`：启用 Jinja 模板引擎（新版默认开启）；模板来自 GGUF 元数据，也可用 `--chat-template` 覆盖。
- `--verbose-prompt`：打印实际 prompt，**排查模板问题必备**。

---

## 3. 看输出：三个时间与一个速度

典型输出（示意）：

```
llama_perf_context_print:        load time =   123.45 ms
llama_perf_context_print: prompt eval time =    18.00 ms /   128 tokens (  140.00 tokens per second)
llama_perf_context_print:        eval time =  1250.00 ms /   127 runs   (  102.40 tokens per second)
llama_perf_context_print:       total time =  1300.00 ms /   255 tokens
```

| 字段 | 对应阶段 | 说明 |
|---|---|---|
| `prompt eval time` | prefill | 处理提示词的时间；除以 token 数得 prompt tokens/s |
| `eval time` | decode | 生成阶段的时间；除以 runs 得 tg tokens/s |
| `total time` | 端到端 | 含加载 / 模板 / 采样等 |

- 这两个速度分别对应 [prefill 与 decode](../02-架构与数据流/03-prefill与decode.md) 的两个指标。
- 想只看 prefill：`-n 0` 或 `-n 1`；想测 decode：用 `llama-bench -p 0 -n 128`。

---

## 4. 输出质量检查

| 现象 | 先查什么 |
|---|---|
| 回答答非所问 / 格式乱 | chat template 是否正确（`--verbose-prompt`）、是否用了 `-sys` |
| 乱码 / 重复 | tokenizer、量化是否过度、采样参数 |
| 截断 / 不完整 | `-n` 太小、`-c` 太小 |
| 很慢 | 是否用了 GPU（`-ngl`、`--list-devices`）、是否回退、`-t` 是否过载 |
| 长文本才出问题 | 上下文长度、RoPE scaling、KV 类型 |
| 输出全是空 / 特殊 token | 模板 / 特殊 token 配置、`--special` |

```bash
# 看实际 prompt
./build/bin/llama-cli -m model.gguf -p "你好" -n 8 --verbose-prompt

# 看设备
./build/bin/llama-cli --list-devices

# 看详细日志（排查回退 / 加载）
./build/bin/llama-cli -m model.gguf -p "你好" -n 8 --log-verbosity 4
```

---

## 5. 常用运行配方

```bash
# CPU 全量
./build/bin/llama-cli -m model.gguf -t $(nproc) -c 4096 -p "..." -n 128

# GPU 全量 + Flash Attention
./build/bin/llama-cli -m model.gguf -ngl all -fa on -c 8192 -p "..." -n 256

# 指定设备
./build/bin/llama-cli -m model.gguf -dev CUDA0 -ngl all -p "..." -n 128

# 只做 prefill（看 prompt 处理速度）
./build/bin/llama-cli -m model.gguf -p "..." -n 0

# 指定采样（确定性输出）
./build/bin/llama-cli -m model.gguf -p "..." -n 64 --temp 0 --seed 42

# 读提示词文件
./build/bin/llama-cli -m model.gguf -f prompt.txt -n 256
```

> 采样参数（`--temp`、`--top-k`、`--top-p`、`--min-p`、`--repeat-penalty`、`--seed`）的默认值见 [03-关键参数与调优.md](03-关键参数与调优.md)。

---

## 6. 运行流程图

```mermaid
flowchart LR
    A["llama-cli / llama cli"] --> B["加载 GGUF<br/>读元数据 / 权重"]
    B --> C["模板 + 分词"]
    C --> D["prefill<br/>N 个 token"]
    D --> E["采样第 1 个 token"]
    E --> F["decode<br/>逐 token"]
    F --> G{"EOS / max_tokens？"}
    G -- "否" --> F
    G -- "是" --> H["打印 timings 并退出"]
```

---

## 7. 要点回顾

- 最小命令：`llama-cli -m model.gguf -p "..." -n 128`；新版也可 `llama cli`。
- `-ngl` 决定 GPU 卸载；`--list-devices` 确认后端；`--verbose-prompt` 看模板。
- 输出里的 `prompt eval time` = prefill，`eval time` = decode。
- 质量问题和速度问题分别查：模板 / 分词 / 量化 vs 设备 / 回退 / 线程。

## 8. 自检

1. 不看文档写出运行一次生成的最小命令，并解释每个参数。
2. 怎么判断模型是不是跑在 GPU 上？怎么判断有没有回退？
3. 输出答非所问，第一步查什么？为什么？

**下一步**：[03-关键参数与调优.md](03-关键参数与调优.md) →
