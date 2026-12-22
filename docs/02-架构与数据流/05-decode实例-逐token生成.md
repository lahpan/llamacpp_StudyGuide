# decode 实例：逐 token 生成的完整走查

> **一句话**：decode 每次只算 1 个 token，却要把全部权重读一遍；上下文越长，还要多读 KV——所以 decode 是**显存带宽游戏**。
>
> 学习目标：能按步骤复述一次 decode；能用“权重 + KV”估算每 token 访存与 tok/s 上限；知道批处理、量化、投机解码各自改变了什么。
> 前置：[03-prefill与decode.md](03-prefill与decode.md)、[04-prefill实例-128token提示词.md](04-prefill实例-128token提示词.md)

---

## 0. 示例假设

与 prefill 实例相同（**示例假设，非实测**）：

| 项 | 值 |
|---|---|
| 模型 | Qwen3-8B 量级 dense（36 层、hidden 4096、32 Q 头 / 8 KV 头、head_dim 128） |
| 量化 | Q4_K_M，约 4.9 bpw → 权重文件约 **4.8 GiB（≈5.15 GB）** |
| KV cache | 每 token **144 KiB**（FP16，K+V，36 层 × 8 头 × 128 维 × 2 字节 × 2） |
| 提示词 | 128 token（已 prefill） |
| 生成 | 128 个 token |
| 硬件 | 假设有效带宽 800 GB/s、有效算力 100 TFLOPs |

---

## 1. 一个 decode 步骤做了什么

```
输入：第 t 个 token（1 个）
  │
  ├─ embedding 查表 → [1, 4096]
  ├─ 逐层 ×36：
  │    RMSNorm
  │    Q/K/V 投影（[1,4096] × [4096, 4096/1024]）
  │    QK-Norm + RoPE
  │    读历史 KV（长度 t-1）+ 写入当前 K/V（追加 1 个）→ KV 长度变为 t
  │    GQA 注意力（1 个 query 读 t 个 KV）
  │    O 投影 + 残差
  │    RMSNorm → gate/up → SiLU → down + 残差
  ├─ 末层 RMSNorm → LM head（[1,4096] × [4096,151936]）→ logits
  ├─ 采样（温度 / top-k / top-p / 重复惩罚）→ 下一个 token
  └─ detokenize → 追加输出；回到输入
```

```mermaid
flowchart TB
    A["第 t 个 token"] --> B["embedding [1,4096]"]
    B --> C["36 层：读权重 + 读 KV + 追加 1 个 KV"]
    C --> D["LM head → [1,151936] logits"]
    D --> E["采样 → 第 t+1 个 token"]
    E --> F{"EOS / max_tokens？"}
    F -- "否" --> A
    F -- "是" --> G["结束"]
    C -.->|"每步 KV +144 KiB"| H["KV cache 增长<br/>128 token 时 18 MiB<br/>4k 时 576 MiB<br/>32k 时 4.5 GiB"]
```

**每步的两笔账**：

| 项 | 量级 | 说明 |
|---|---|---|
| 计算量 | ≈ 15 GFLOPs | 层内约 2 × 7B 参数 + LM head；比 prefill 的 1.8 TFLOPs 小两个数量级 |
| 权重访存 | **≈ 5.15 GB** | 每 token 都要读一遍全部层权重（dense 模型） |
| KV 读取 | 144 KiB × t | t 为已缓存 token 数；4k 时约 0.60 GB，32k 时约 4.83 GB |
| KV 写入 | 144 KiB | 追加 1 个 token |
| 激活 | 几十 MB 级 | 临时缓冲 |

---

## 2. 带宽上限：能跑多快

**公式**：

```
每 token 访存 ≈ 权重字节 + KV 每 token 字节 × 上下文长度 + 激活
tok/s 上限 ≈ 有效带宽 ÷ 每 token 访存
```

**示例计算**（权重 5.15 GB，带宽 800 GB/s）：

| 上下文长度 | 权重 | KV 读取 | 合计访存 | 带宽上限 | 若效率 60% |
|---:|---:|---:|---:|---:|---:|
| 128 | 5.15 GB | 0.02 GB | **5.17 GB** | ≈ 155 tok/s | ≈ 93 tok/s |
| 1k | 5.15 GB | 0.15 GB | 5.30 GB | ≈ 151 tok/s | ≈ 90 tok/s |
| 4k | 5.15 GB | 0.60 GB | 5.75 GB | ≈ 139 tok/s | ≈ 83 tok/s |
| 32k | 5.15 GB | 4.83 GB | 9.98 GB | ≈ 80 tok/s | ≈ 48 tok/s |

- **上下文越长，decode 越慢**：32k 时 KV 读取几乎与权重同量级，带宽上限几乎腰斩。
- 效率 60% 只是示意：实际受 kernel 效率、KV 布局、注意力实现、回退、CPU 频率等影响。
- 计算侧：15 GFLOPs ÷ 100 TFLOPs = 0.15 ms，远小于访存的 6–12 ms → **带宽受限**。

**生成 128 个 token 的端到端示例**：

- prefill（128 token）：约 18 ms（见 [prefill 实例](04-prefill实例-128token提示词.md)）。
- decode：128 × (5.17 GB ÷ 800 GB/s) ≈ 128 × 6.5 ms ≈ **0.83 s**（上限）；效率 60% 时约 1.4 s。
- 加上采样 / detokenize / 网络 → 总耗时约 1–1.5 s，TTFT 约 20 ms 量级。
- 这就是“首字很快、后面逐字蹦”的由来。

---

## 3. 批处理：吞吐与延迟的权衡

decode 的 batch 不是“把同一个请求拆开”，而是**多个请求各出 1 个 token 合批**：

| 场景 | 权重读几次 | 总计算 | KV 读取 | 结果 |
|---|---|---|---|---|
| 单请求 B=1 | 每 token 1 次 | 15 GFLOPs | 1 份 | 延迟最优；tok/s 受带宽上限 |
| B=8 合批 | 每步 1 次（摊给 8 个 token） | 120 GFLOPs | 8 份 | **总吞吐提高**；单请求 TPOT 可能略增 |
| B=16 合批 | 每步 1 次 | 240 GFLOPs | 16 份 | 吞吐更高；需看算力与带宽谁先到顶 |

- 合批让“读一次权重”服务 B 个 token，**算术强度约提高 B 倍**。
- 当 B 增大到计算时间追平访存时间，瓶颈从带宽转向算力；再增大 batch 收益递减。
- 服务端用 **连续批处理** 动态合批（请求到达 / 结束不阻塞整批），这是 `llama-server` 的默认行为；`-np` 控制 slot 数。
- 报告时必须区分：**系统吞吐（tokens/s，所有请求合计）** 与 **单请求 TPOT / tok/s**。

---

## 4. 投机解码（speculative decoding）改变了什么

```mermaid
sequenceDiagram
    participant D as 草稿模型 / n-gram 草稿
    participant T as 目标模型
    D->>D: 连续猜 k 个 token
    D->>T: 把 [当前 token + k 个草稿] 一次送入
    T->>T: 一次前向验证（形状类似小 prefill）
    T-->>T: 接受匹配的前缀 + 1 个修正 token
    Note over T: 一次 decode 步骤产出多个 token<br/>收益取决于接受率
```

- 用一个小模型或 n-gram 先猜 k 个 token，目标模型一次验证；接受率越高，等效 tok/s 越高。
- 目标模型那一步是 batch=k+1 的 forward，**从带宽受限变成更接近算力受限**，因此能“用算力换带宽”。
- 代价：草稿模型本身的开销、显存、接受率不稳定；llama.cpp 支持多种 `--spec-type` 与 draft model 配置（见 `tools/cli/README.md`）。
- 这是 decode 优化里少有的“改变游戏规则”的手段，但**不是免费的**；先用 `llama-bench` 对比再上线。

---

## 5. decode 优化清单

| 方向 | 做法 | 注意事项 |
|---|---|---|
| **权重量化** | Q4_K_M / Q8_0 等 | 必须后端原生支持；质量先验收 |
| **KV cache 量化** | `-ctk q8_0 -ctv q8_0` | 长上下文收益大；精度需抽测；部分后端 / 模式（如 tensor split）限制 |
| **权重常驻** | 全量 `-ngl all`，避免层留在 CPU | 显存不足时优先降上下文 / 量化 |
| **减少回退** | 看后端日志与 `n_splits` | 回退是 decode 断崖的头号原因 |
| **图捕获** | CUDA Graph / ACL graph 等 | 降低小算子 launch 开销；注意动态形状 |
| **Flash Attention** | `-fa auto/on` | 长上下文 / KV 量化时通常需要 |
| **连续批处理** | `-np`、`--cont-batching`（默认开） | 提高总吞吐；关注 TPOT 尾延迟 |
| **投机解码** | `--spec-type` + draft | 看接受率；增加显存与复杂度 |
| **MoE 专家缓存** | `--cpu-moe` / `--n-cpu-moe` / `--moe-cache-*` | MoE 专用；别把 dense 经验直接套用 |
| **减少每步 CPU 工作** | 采样 / tokenizer 开销 | 通常很小，但批量大时也要看 |

---

## 6. 怎么测 decode

```bash
# 单独测 text generation（p=0 表示不测 prompt）
./build/bin/llama-bench -m /path/to/model-Q4_K_M.gguf -p 0 -n 128 -d 0

# 测不同上下文深度（decode 随深度变慢）
./build/bin/llama-bench -m /path/to/model-Q4_K_M.gguf -p 0 -n 128 -d 0,4096

# 对比 KV 量化 / flash attention / ngl
./build/bin/llama-bench -m /path/to/model-Q4_K_M.gguf -p 0 -n 128 \
  -ctk f16,q8_0 -ctv f16,q8_0 -fa auto,on -ngl 99,0

# 服务端看 timings.predicted_per_second 与 /metrics
curl -s http://127.0.0.1:8080/completion \
  -H "Content-Type: application/json" \
  -d '{"prompt":"你好","n_predict":128}' | jq '.timings'
```

**看什么**：

- `llama-bench` 的 `tg128` 行（tokens/s）；`-d` 越大越接近真实长上下文。
- `llama-cli` 的 `eval time = ... ms / N runs (... tokens per second)`。
- 服务端 `timings.predicted_per_second`、`predicted_n`、`predicted_ms`。
- `/metrics` 的 `llamacpp:predicted_tokens_seconds`、`llamacpp:requests_processing` 等。
- 同时记录：batch / `-np`、上下文深度、量化、`-fa`、`-ctk/-ctv`、`-ngl`、是否回退。

**诊断口诀**：

- tok/s 远低于“带宽 ÷ 权重字节” → 先查**回退**、**是否真在加速卡上**、**KV 是否过大**。
- 长上下文明显变慢 → 正常（KV 读取增加）；看 KV 量化 / 注意力 kernel。
- 并发上去后单请求变慢 → 正常（算力 / 带宽被分摊）；看总吞吐是否值得。
- 短上下文正常、长上下文乱 → 查 RoPE / 上下文配置 / KV 量化精度。

---

## 7. 要点回顾

- decode 每 token 读一遍全部权重（dense）；访存 = 权重 + KV × 上下文 + 激活。
- 带宽上限 ≈ 有效带宽 ÷ 每 token 访存；4k 上下文下 8B Q4_K_M 约 139 tok/s（800 GB/s 假设）。
- 上下文越长 decode 越慢；KV 量化 / GQA / Flash Attention 更值钱。
- 批处理提高总吞吐，但单请求 TPOT 会变；报告要分开写。
- 投机解码用算力换带宽，收益看接受率。

## 8. 自检

1. 为什么 decode 是带宽受限？每 token 的访存由哪几部分组成？
2. 同样 8B Q4_K_M，4k 上下文和 32k 上下文的 decode 带宽上限差多少？为什么？
3. 合批 8 个请求后，总吞吐和单请求速度分别怎么变？
4. 如果实测 decode 只有理论上限的 20%，你会按什么顺序排查？

**下一步**：[06-prefill与decode在部署框架中的调度.md](06-prefill与decode在部署框架中的调度.md) →
