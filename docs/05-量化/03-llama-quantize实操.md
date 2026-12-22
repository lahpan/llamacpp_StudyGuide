# llama-quantize 实操：从 BF16 到 Q4_K_M

> **一句话**：先转出高精度 GGUF（BF16/F16），再用 `llama-quantize` 量化；要更低比特质量，就先算 `llama-imatrix`。
>
> 学习目标：能独立完成“转换 → 量化 → 验证”；知道常用选项与内存要求；避开“二次量化”“缺 imatrix”等坑。

---

## 1. 两步走

```mermaid
flowchart LR
    A["HF 权重"] -->|"convert_hf_to_gguf.py --outtype bf16"| B["GGUF（BF16 / F16）"]
    B -->|"llama-imatrix（可选）"| C["imatrix.gguf"]
    B -->|"llama-quantize"| D["GGUF（Q4_K_M 等）"]
    C -->|"--imatrix"| D
    D --> E["llama-cli 验证 / llama-perplexity 评估"]
```

### 1.1 准备

```bash
# 依赖（转换脚本需要）
python3 -m pip install -r requirements.txt

# 转换（示例：本地目录；也可用 --remote <repo>）
python3 convert_hf_to_gguf.py /path/to/hf-model \
  --outfile model-bf16.gguf --outtype bf16
```

> 转换的详细说明见 [04-运行/01-模型文件与获取.md](../04-运行/01-模型文件与获取.md)。

### 1.2 量化

```bash
# 基本用法：输入 → 输出 → 类型 [线程数]
./build/bin/llama-quantize model-bf16.gguf model-Q4_K_M.gguf Q4_K_M 8

# 省略输出文件名：默认生成 <输入目录>/ggml-model-Q4_K_M.gguf
./build/bin/llama-quantize model-bf16.gguf Q4_K_M 8

# 先看大小，不实际生成
./build/bin/llama-quantize --dry-run model-bf16.gguf Q4_K_M

# 其他常用类型
./build/bin/llama-quantize model-bf16.gguf model-Q8_0.gguf Q8_0 8
./build/bin/llama-quantize model-bf16.gguf model-Q4_0.gguf Q4_0 8
```

---

## 2. imatrix：低比特的“保护伞”

```bash
# 1) 计算重要性矩阵（需要校准文本，如 wiki.train.raw）
./build/bin/llama-imatrix -m model-bf16.gguf -f calibration.txt \
  -o imatrix.gguf -ngl 99

# 2) 用 imatrix 量化
./build/bin/llama-quantize --imatrix imatrix.gguf \
  model-bf16.gguf model-Q4_K_M.gguf Q4_K_M 8
```

- 校准文本：与目标场景接近的文本（通用可用 wiki 类语料；业务可混合中文 / 代码 / 领域文本）。
- 校准数据越多不一定越好；官方文档指出更多 wikitext token 并不总带来提升。**质量以实测为准**。
- imatrix 文件也是 GGUF（默认 `imatrix.gguf`）；可用 `--in-file` 合并多个；`--dkl-probe` 可生成用于自动选型的 probe 行。
- **注意**：imatrix 是“锦上添花”，不是“必须”；但低比特（Q3 及以下 / IQ 系列）强烈建议使用。

---

## 3. 常用选项

| 选项 | 作用 | 何时用 |
|---|---|---|
| `--imatrix FILE` | 用重要性矩阵 | 低比特 / 追求质量 |
| `--pure` | 所有可量化张量用同一类型 | 需要纯类型（如后端只支持一种） |
| `--allow-requantize` | 允许对已量化张量再量化 | **慎用**：质量损失大；仅特殊场景 |
| `--leave-output-tensor` | 输出层不量化 | 想保质量 / 再量化时 |
| `--output-tensor-type TYPE` | 指定 `output.weight` 类型 | 精细控制 |
| `--token-embedding-type TYPE` | 指定 token embedding 类型 | 精细控制 |
| `--tensor-type NAME=TYPE` | 按张量名 / 正则指定类型 | 混合精度（如 attn_v=q5_k） |
| `--prune-layers L0,L1` | 剪掉指定层 | 实验性；慎用 |
| `--keep-split` | 保持输入的分片结构 | 大模型分片 |
| `--override-kv KEY=TYPE:VALUE` | 覆盖元数据 | 高级 |
| `--max-buffer-size MiB` | 单张量处理的内存上限（默认 8192） | 内存小 |
| `--dry-run` | 只计算大小 | 先估算 |
| `--target-bpw N` | 自动选择量化类型以达到目标 bpw | 按预算选型 |
| `--target-size SIZE` | 自动选择类型以达到目标文件大小 | 按体积选型 |
| `--target-exclude LIST` | 自动选型时排除某些类型 | 后端不支持某些格式 |
| `--state-file` | 保存 / 续跑目标选型状态 | 大模型中断续跑 |

示例：

```bash
# 混合精度：attn_v 与 ffn_down 用 Q5_K_M，其余 Q4_K_M
./build/bin/llama-quantize --imatrix imatrix.gguf \
  --tensor-type attn_v=q5_k --tensor-type ffn_down=q5_k \
  model-bf16.gguf model-mix.gguf Q4_K_M 8

# 纯 Q4_0（新后端只支持 Q4_0）
./build/bin/llama-quantize --pure model-bf16.gguf model-Q4_0.gguf Q4_0 8

# 目标 4.5 bpw（自动选型）
./build/bin/llama-quantize --target-bpw 4.5 --imatrix imatrix.gguf \
  model-bf16.gguf model-target.gguf

# 目标文件大小 5G
./build/bin/llama-quantize --target-size 5g model-bf16.gguf model-5g.gguf
```

> 选项会随版本变化；以 `llama-quantize --help` 为准。`--include-weights` / `--exclude-weights` 控制 imatrix 作用于哪些张量，二者不能同时用。

---

## 4. 内存与磁盘

- 量化时模型会**整体加载进内存**（官方文档：内存与磁盘需求大致相同）。8B 模型 BF16 约 15–16 GiB，需要相应 RAM。
- 量化输出约 4–5 GiB（Q4_K_M）；同时保留输入 GGUF。
- 内存不足时：
  - 用 `--max-buffer-size` 降低单张量缓冲；
  - 关闭其他占用内存的进程；
  - 用更大内存的机器；
  - 对分片模型用 `--keep-split`。
- 磁盘：预留输入 + 输出 + imatrix + 日志的空间。

---

## 5. 验证量化结果

```bash
# 1) 能加载、能生成
./build/bin/llama-cli -m model-Q4_K_M.gguf -p "你好，介绍一下你自己" -n 64

# 2) 文件大小 / 类型
ls -lh model-Q4_K_M.gguf

# 3) 质量（PPL / KLD）
./build/bin/llama-perplexity -m model-Q4_K_M.gguf -f wiki.test.raw -c 512

# 4) 与 BF16 / CPU 对拍（固定 seed / temp）
./build/bin/llama-cli -m model-bf16.gguf -p "..." -n 32 --temp 0 --seed 42
./build/bin/llama-cli -m model-Q4_K_M.gguf -p "..." -n 32 --temp 0 --seed 42
```

- 量化后**必须**做质量评估；方法与选型见 [04-量化评估与选型.md](04-量化评估与选型.md)。
- 量化前后**不要**在同一目录混用文件名；记录输入 / 输出 / 类型 / 选项 / imatrix 来源。

---

## 6. 常见坑

| 坑 | 后果 | 避免 |
|---|---|---|
| 对已量化模型再量化 | 质量严重下降 | 从 BF16/F16 开始；`--allow-requantize` 只作特殊手段 |
| 低比特不用 imatrix | 质量差 | Q3 及以下 / IQ 用 imatrix |
| 选后端不支持的格式 | 回退 CPU / 反量化 | 先拿后端支持清单 |
| 量化 mmproj / 视觉编码器过狠 | 多模态质量下降 | 保持 bf16 / Q8_0 |
| 内存不够硬跑 | OOM / 被 kill | 加内存 / `--max-buffer-size` |
| 不记录参数 | 无法复现 | 记录命令、版本、imatrix、输出哈希 |
| 用默认输出名覆盖旧文件 | 误删 | 显式指定输出路径 |

---

## 7. 要点回顾

- 两步：转出 BF16/F16 GGUF → `llama-quantize`；低比特加 `llama-imatrix`。
- 常用：`--imatrix`、`--pure`、`--tensor-type`、`--dry-run`、`--target-bpw/size`、`--keep-split`。
- 量化需足够 RAM（约等于模型大小）；用 `--max-buffer-size` 缓解。
- 量化后必须验证 + 评估；从高精度开始，不要二次量化。

## 8. 自检

1. 完整的“转换 → 量化”命令是什么？imatrix 在什么时候用？
2. `--pure` 与 `--tensor-type` 分别解决什么问题？
3. 为什么不能对 Q4_K_M 再量化成 Q3_K_M？会怎样？
4. 量化时内存不够，有哪些办法？

**下一步**：[04-量化评估与选型.md](04-量化评估与选型.md) →
