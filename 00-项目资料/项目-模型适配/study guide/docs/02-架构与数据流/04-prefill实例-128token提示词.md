# prefill 实例：128 token 提示词的一次完整走查

> **一句话**：把 128 个 token 一次送进模型，逐层算完、写入 KV cache、只取最后一个位置的 logits——这就是 prefill。
>
> 学习目标：能按形状复述一次 prefill；能估算 FLOPs、KV 写入与耗时；知道怎么测、怎么优化。
> 前置：[03-prefill与decode.md](03-prefill与decode.md) ｜ 下一篇：[05-decode实例-逐token生成.md](05-decode实例-逐token生成.md)

---

## 0. 示例假设（先声明，避免把估算当实测）

| 项 | 假设值 |
|---|---|
| 模型 | Qwen3-8B 量级 dense 模型（**示例**） |
| 层数 L | 36 |
| hidden / Q 头 / KV 头 / head_dim | 4096 / 32 / 8 / 128（GQA，4 个 Q 头共享 1 组 KV） |
| FFN intermediate | 12288 |
| 词表 | 151936 |
| 量化 | Q4_K_M，约 4.9 bpw → 权重文件约 **4.8 GiB（≈5.15 GB）** |
| 提示词 | 128 个 token（经 chat template + tokenizer 之后） |
| 硬件 | 假设有效算力 100 TFLOPs、有效带宽 800 GB/s（仅用于算量级） |

> 以上是**教学用假设**。真实 Qwen3-8B 的配置、文件大小、硬件有效算力请以你手上的 `config.json`、GGUF 元数据与实测为准。

---

## 1. 输入：从请求到 128 个 token

```mermaid
flowchart LR
    A["messages"] --> B["chat template<br/>加特殊标记"] --> C["tokenizer<br/>→ 128 个 token id"] --> D["embedding 查表<br/>[128, 4096]"]
```

- chat template 与 tokenizer 在 **CPU** 上完成（通常几毫秒，取决于实现与文本长度）。
- 假设模板后恰好是 128 个 token；其中可能包含 system 提示、用户问题、生成提示符。
- **embedding**：按 id 从词表矩阵 `[151936, 4096]` 取出 128 行，得到 `[128, 4096]` 的输入激活。这一步是查表（`GET_ROWS`），计算量可忽略，但要读 128 行权重。

---

## 2. 逐层计算：形状与 FLOPs（单层，N = 128）

```
输入 X: [128, 4096]
  │
  ├─ RMSNorm ───────────────────────────────────────────── [128, 4096]
  ├─ Q 投影: X × Wq [4096, 4096] ───────────────────────── [128, 4096]
  ├─ K 投影: X × Wk [4096, 1024] ───────────────────────── [128, 1024]
  ├─ V 投影: X × Wv [4096, 1024] ───────────────────────── [128, 1024]
  ├─ QK-Norm（Qwen3）+ RoPE（对 Q、K）
  ├─ 写 KV cache：K/V 各 [128, 8, 128]（每层 512 KiB）
  ├─ GQA 注意力：32 个 Q 头读 8 组 KV；因果掩码
  │     scores: [32, 128, 128] → softmax → × V → [32, 128, 128] → 拼回 [128, 4096]
  ├─ O 投影: [128, 4096] × [4096, 4096] ────────────────── [128, 4096]
  ├─ 残差 +
  ├─ RMSNorm
  ├─ gate 投影: [128, 4096] × [4096, 12288] ───────────── [128, 12288]
  ├─ up 投影:   [128, 4096] × [4096, 12288] ───────────── [128, 12288]
  ├─ SiLU(gate) × up（GLU）
  ├─ down 投影: [128, 12288] × [12288, 4096] ──────────── [128, 4096]
  └─ 残差 +
输出: [128, 4096]
```

### 2.1 单层 FLOPs 账本（乘加按 2 FLOPs 计）

| 操作 | 计算式 | FLOPs（N=128） |
|---|---|---|
| QKV 投影 | 2 × 128 × (4096×4096 + 2×4096×1024) | **6.44 G** |
| 注意力（QKᵀ + AV） | 2 × 2 × 128² × 128 × 32 | **0.27 G** |
| O 投影 | 2 × 128 × 4096 × 4096 | **4.29 G** |
| MLP（gate + up + down） | 2 × 128 × (2×4096×12288 + 12288×4096) | **38.65 G** |
| **单层合计** | — | **≈ 49.6 G** |

- 36 层 ≈ **1.79 TFLOPs**。
- LM head（只对最后一个位置）：2 × 4096 × 151936 ≈ **1.24 GFLOPs**，得到 151936 个 logits。
- 合计约 **1.8 TFLOPs**。
- 注意：RMSNorm、RoPE、SiLU 等逐元素操作 FLOPs 很小，但**访存与启动开销**不可忽略，后端应尽量融合。

### 2.2 权重与 KV 的访存

| 项 | 量级 | 说明 |
|---|---|---|
| 权重读取 | 约 5.15 GB | 每层权重读一遍；prefill 只读一次（batch 内共享） |
| KV 写入 | 每层 512 KiB × 36 = **18 MiB** | K、V 各 128×8×128，FP16 |
| 激活 | 每层 [128, 12288] 级别，几十 MB 级 | 临时缓冲，可复用 |

> 结论：N=128 时权重读一遍、算 1.8 TFLOPs → 算术强度约 **350 FLOPs/byte**，是**算力受限**。KV 写入 18 MiB 相对很小。

---

## 3. 耗时估算（示例）

| 有效算力 | prefill 时间（1.8 TFLOPs） | 对应 TTFT 的量级（不含排队 / 采样） |
|---|---|---|
| 50 TFLOPs | ≈ 36 ms | 约 36 ms |
| 100 TFLOPs | ≈ 18 ms | 约 18 ms |
| 200 TFLOPs | ≈ 9 ms | 约 9 ms |

- 访存侧：5.15 GB ÷ 800 GB/s ≈ **6.4 ms**，小于计算时间 → 进一步印证算力受限。
- 之后还要：LM head（约 1.24 GFLOPs，可忽略）+ **采样**（CPU，通常 < 1 ms）+ 网络 / 序列化。
- 所以 **TTFT ≈ 排队 + 模板 / 分词 + prefill + 首次采样**。如果 TTFT 异常高，先看排队和回退，再看 prefill 本身。

---

## 4. 长上下文会怎样（同一模型，N = 8192）

| 项 | N = 128 | N = 8192 | 说明 |
|---|---|---|---|
| 线性层 FLOPs | 1.79 T | 114.5 T | 随 N 线性增长（×64） |
| 注意力 FLOPs | 0.0097 T | 39.6 T | 随 N² 增长（×4096） |
| KV cache | 18 MiB | **1.125 GiB** | 144 KiB × 8192 |
| 注意力占比 | 0.5% | **约 26%** | 长上下文时注意力不再是“小头” |

- 这也是为什么长上下文 prefill 要关注 **Flash Attention / 注意力 kernel 效率 / chunked prefill**。
- KV 1.125 GiB 只是 8k 上下文；32k 时是 4.5 GiB（见 [decode 实例](05-decode实例-逐token生成.md)），要算进显存预算。

---

## 5. llama.cpp 里 prefill 是怎么被处理的

- **`llama_decode`** 接受一个 batch：一次送入 N 个 token 就是 prefill，送入 1 个 token 就是 decode；两者走同一套计算图，只是输入形状不同。
- **`-b`（logical batch）与 `-ub`（physical ubatch）**：逻辑 batch 默认 2048，物理 ubatch 默认 512。提示词超过 ubatch 时会被**分块**送入（chunked prefill 的雏形）；每块都会更新 KV cache。
- **GQA**：Q 头 32、KV 头 8；注意力 kernel 必须正确映射“4 个 Q 头共享 1 组 KV”。
- **KV 写入**：每层在注意力前把当前 K/V 写入 cache；后续 decode 直接读，不再重算。
- **prompt cache**：服务端会缓存提示词前缀；相同前缀再次请求可跳过对应 prefill（`--cache-ram`，默认 8192 MiB）。

---

## 6. 怎么测 prefill

```bash
# 单独测 prompt processing（n=0 表示不生成）
./build/bin/llama-bench -m /path/to/model-Q4_K_M.gguf -p 128,512,2048 -n 0 -d 0

# 用 llama-cli 看 prompt eval time
./build/bin/llama-cli -m /path/to/model-Q4_K_M.gguf \
  -p "用三句话解释 prefill 和 decode" -n 1 -fa auto

# 服务端：/completion 响应的 timings 里有 prompt_per_second
curl -s http://127.0.0.1:8080/completion \
  -H "Content-Type: application/json" \
  -d '{"prompt":"用三句话解释 prefill 和 decode","n_predict":1}' | jq '.timings'
```

**看什么**：

- `llama-bench` 输出中的 `pp128 / pp512 / pp2048` 行，单位 tokens/s。
- `llama-cli` 的 `prompt eval time = ... ms / N tokens (... tokens per second)`。
- 服务端 `timings.prompt_per_second` 与 `timings.prompt_n`。
- 同时记录：模型量化、`-fa`、`-ngl`、`-b/-ub`、上下文深度、是否回退。

**优化方向（prefill）**：

1. 高效 GEMM（大 M 的矩阵乘是主体；确认走的是加速路径）。
2. 增大 `-b` / 合适的 `-ub`；长提示词用 chunked prefill 避免阻塞其他请求。
3. Flash Attention / 长上下文注意力 kernel。
4. 消除 CPU 回退（尤其是 QKV / O / MLP 投影）。
5. 利用 prompt cache 复用前缀（系统提示、few-shot 示例）。
6. 并行化：多请求的 prefill 可以合批（continuous batching），提高算力利用率。

---

## 7. 要点回顾

- 128 token 的 prefill：嵌入 [128, 4096] → 36 层 → 末位置 logits → 采样。
- 单层约 49.6 GFLOPs，36 层约 1.8 TFLOPs；KV 写入约 18 MiB。
- 算力受限（算术强度约 350 FLOPs/byte）；有效 100 TFLOPs 时约 18 ms。
- 长上下文时注意力 FLOPs 按 N² 增长，KV 线性增长。
- 测 prefill 用 `llama-bench -p ... -n 0`、`llama-cli` timings 或服务端 `timings`。

## 8. 自检

1. 128 token 的 prefill 在单层里，哪几个矩阵乘占 FLOPs 的大头？
2. 为什么 prefill 是算力受限？请用“FLOPs ÷ 权重字节”说明。
3. 如果 N 从 128 增到 8192，注意力和 KV 各增长多少倍？对显存与时间意味着什么？
4. 如果 prefill 时间比估算慢 10 倍，你会先查什么？

**下一步**：[05-decode实例-逐token生成.md](05-decode实例-逐token生成.md) →
