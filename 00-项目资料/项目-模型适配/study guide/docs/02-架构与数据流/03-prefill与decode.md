# prefill 与 decode：两个阶段，两种瓶颈

> **一句话**：**prefill 是“读题”，decode 是“写字”**；prefill 拼算力（TTFT），decode 拼显存带宽与调度（tok/s）。
>
> 学习目标：说清两个阶段的区别、瓶颈为什么不同、TTFT / TPOT / tok/s 怎么定义；能分别列出优化方向；知道怎么测。
> 配套实例：[prefill 实例](04-prefill实例-128token提示词.md) ｜ [decode 实例](05-decode实例-逐token生成.md) ｜ [部署框架中的调度](06-prefill与decode在部署框架中的调度.md)

---

## 1. 一次请求的时间线

```mermaid
sequenceDiagram
    autonumber
    participant C as 客户端
    participant S as 服务（llama-server）
    participant P as prefill
    participant D as decode
    C->>S: 请求（messages）
    S->>S: 排队 + 模板 + tokenize
    S->>P: 把 N 个提示词 token 一次送入
    P->>P: 逐层 Transformer，写入 KV cache
    P-->>S: 最后一个位置的 logits
    S->>S: 采样出第 1 个输出 token
    S-->>C: 首 token（TTFT 结束）
    loop 直到 EOS 或 max_tokens
        S->>D: 当前 token（1 个）
        D->>D: 读全部权重 + 读历史 KV，追加 1 个 KV
        D-->>S: logits → 采样下一个 token
        S-->>C: 流式返回
    end
```

| 指标 | 定义 | 对应阶段 |
|---|---|---|
| **TTFT**（Time To First Token） | 从请求到收到第一个输出 token 的时间 | 排队 + 模板 / 分词 + prefill + 首次采样 |
| **TPOT**（Time Per Output Token） | 之后每输出一个 token 的平均时间 | decode（多请求时含排队 / 批处理影响） |
| **tok/s**（单请求） | 输出 token 数 ÷ decode 时间 | decode |
| **吞吐**（系统级） | 所有请求的 token 数 ÷ 时间 | prefill + decode 的整体调度 |

---

## 2. 两个阶段做了什么

### prefill（预填充）

- 输入：提示词的 **N 个 token**（并行处理）。
- 过程：一次前向，逐层计算所有位置；**写入 KV cache**；通常只取最后一个位置的 logits。
- 特点：大矩阵乘（M = N），**算力密集**；长上下文时注意力 O(N²) 也变重。
- 输出：第一个输出 token 的 logits（采样后得到首 token）。

### decode（逐字生成）

- 输入：**1 个新 token**（上一步采样结果）。
- 过程：逐层计算 1 个位置；**读全部权重**、读历史 KV、追加 1 个 KV；取 logits 采样。
- 特点：每 token 都要读一遍权重，**显存带宽密集**；小算子启动开销显著；回退 CPU 代价最大。
- 循环：直到 EOS / max_tokens。

---

## 3. 为什么瓶颈不同：算一笔账

### 3.1 计算量与访存量

以一个 Qwen3-8B 量级的 dense 模型为例（下文所有数字均为**示例假设**，用于理解量级；实测以你的硬件为准）：

| 假设 | 值 |
|---|---|
| 层数 L / hidden / Q 头 / KV 头 / head_dim | 36 / 4096 / 32 / 8 / 128 |
| FFN intermediate | 12288 |
| 词表 | 151936 |
| 量化 | Q4_K_M，约 4.9 bpw → 权重文件约 **4.8 GiB** |
| KV cache 每 token | 2 × 36 × 8 × 128 × 2 B = **144 KiB**（FP16） |

**prefill（N = 128）**：

- 线性层 FLOPs ≈ `2 × P_layer × N` ≈ **1.8 TFLOPs**（P_layer 为层内参数，不含词表）。
- 权重访存 ≈ 读一遍 4.8 GiB（5.15 GB）。
- 算术强度 ≈ 1.8 TFLOPs ÷ 5.15 GB ≈ **350 FLOPs/byte** → 对现代加速卡（ridge point 常为 100–300 FLOPs/byte）**算力密集**。
- 时间 ≈ 1.8 TFLOPs ÷ 有效算力。有效 100 TFLOPs → **约 18 ms**。

**decode（1 个 token）**：

- 计算量 ≈ 2 × 层内参数 ≈ **15 GFLOPs**。
- 访存 ≈ 权重 5.15 GB + KV 读取（144 KiB × 上下文长度）+ 激活。
  - 4k 上下文：5.15 + 0.60 ≈ **5.75 GB**
  - 32k 上下文：5.15 + 4.83 ≈ **9.98 GB**
- 算术强度 ≈ 15 GFLOPs ÷ 5.75 GB ≈ **2.6 FLOPs/byte** → **显存带宽受限**。
- 时间 ≈ 访存 ÷ 有效带宽。800 GB/s、4k 上下文 → **约 7.2 ms/token**（上限约 139 tok/s）。

```mermaid
flowchart LR
    subgraph P["prefill（N 个 token）"]
        P1["计算量 ≈ 2·P·N<br/>权重读一遍"] --> P2["算术强度高<br/>→ 算力受限"]
        P2 --> P3["优化：GEMM / batch / 注意力"]
        P3 --> P4["体验：TTFT"]
    end
    subgraph D["decode（1 个 token）"]
        D1["计算量 ≈ 2·P<br/>权重读一遍"] --> D2["算术强度低<br/>→ 带宽受限"]
        D2 --> D3["优化：量化 / 常驻 / 图捕获 / KV"]
        D3 --> D4["体验：tok/s"]
    end
```

### 3.2 两个常用估算公式

**decode 吞吐上限（单请求）**：

```
tok/s ≤ 有效显存带宽 ÷ 每 token 的访存字节
每 token 访存 ≈ 权重字节数 + KV 每 token 字节 × 上下文长度 + 激活
```

**prefill 时间**：

```
prefill 时间 ≈ (2 × 层内参数 × N) ÷ 有效算力
（长上下文时还要加上注意力 O(N²) 的开销）
```

> 这两个公式只用来**判断瓶颈方向和量级**，不能替代实测。有效算力 / 有效带宽受 kernel 效率、回退、KV 读取、批处理等影响，通常只有峰值的 30%–70%。

---

## 4. 批处理如何改变结论

| 场景 | 算术强度 | 结果 |
|---|---|---|
| prefill，N 大 | 高（≈ 2N ÷ 每参数字节） | 算力受限；增大 batch / 高效 GEMM 直接降 TTFT |
| decode，B = 1 | 低（≈ 2 ÷ 每参数字节） | 带宽受限；tok/s 上限 ≈ 带宽 ÷ 权重字节 |
| decode，B = 8 / 16 | 权重读一次摊给 B 个 token，强度提高约 B 倍 | **总吞吐提高**；单请求延迟可能略增 |
| decode，上下文很长 | KV 读取占比上升 | 带宽压力更大；KV 量化 / GQA / 注意力优化更值钱 |

**连续批处理（continuous batching）** 把不同请求的 prefill 和 decode 混合调度，是服务端吞吐的关键；**chunked prefill** 把长提示词拆成小块，避免一个长 prefill 卡住其他请求的 decode。细节见 [06-prefill与decode在部署框架中的调度.md](06-prefill与decode在部署框架中的调度.md)。

---

## 5. 分开优化：一张对照表

| 优化方向 | prefill 收益 | decode 收益 | 说明 |
|---|---|---|---|
| 提高 GEMM 效率 / 算子融合 | ★★★ | ★★ | prefill 是 compute-bound |
| 增大有效 batch（连续批处理） | ★★ | ★★★ | decode 摊薄权重读取 |
| 权重量化（Q4_K_M 等） | ★ | ★★★ | 减少 decode 每 token 访存 |
| KV cache 量化（`-ctk/-ctv`） | ★ | ★★ | 长上下文收益更大；注意精度 |
| Flash Attention | ★★ | ★ | 长上下文 / 省显存 |
| 权重常驻 / 减少回退 CPU | ★★★ | ★★★ | 回退会让两个阶段都断崖 |
| 图捕获（CUDA Graph 等） | ★ | ★★★ | 降低 decode 小算子启动开销 |
| 投机解码（speculative） | — | ★★ | 一次验证多个 token；看接受率 |
| 投机 / 前缀缓存（prompt cache） | ★★ | — | 复用相同前缀的 prefill |
| KV 布局 / PagedAttention（框架层） | ★ | ★★ | 提高显存利用率与并发 |

---

## 6. 怎么测：不要只看一个数

| 工具 / 位置 | 看什么 | 注意 |
|---|---|---|
| `llama-bench -p 512 -n 0` | **pp（prompt processing）** tokens/s | 测 prefill |
| `llama-bench -p 0 -n 128` | **tg（text generation）** tokens/s | 测 decode |
| `llama-bench -d 0,4096` | 不同上下文深度 | decode 随上下文变慢 |
| `llama-cli` 结束时的 timings | `prompt eval time` / `eval time` | 含 tokenize / 采样差异 |
| `llama-server` 响应里的 `timings` | `prompt_per_second`、`predicted_per_second` | 端到端真实路径 |
| `/metrics` | `llamacpp:prompt_tokens_seconds`、`llamacpp:predicted_tokens_seconds` | 持续观测 |
| 压测工具 | P50 / P99 的 TTFT、TPOT | 平均值会掩盖尾延迟 |

**测量纪律**：

1. 固定版本四元组（llama.cpp commit × SDK × 驱动 × 模型 GGUF 哈希）。
2. prefill 和 decode **分开测**；至少测 512 / 2048 / 8192 三档提示词。
3. decode 至少测 `-d 0` 与 `-d 4096`（甚至 32k），不要只测空上下文。
4. 报告里写清 batch、并发、上下文长度、是否回退。
5. 单请求延迟（TTFT / TPOT）与系统吞吐（tokens/s）分开报，别混。

---

## 7. 常见坑

| 坑 | 后果 | 正确做法 |
|---|---|---|
| 只测 prefill 就宣布“性能达标” | 上线后 decode 很慢 | 两个阶段分开测 |
| 只测空上下文 decode | 长上下文时 tok/s 掉一半 | 用 `-d` 测不同深度 |
| 只看平均值 | P99 抖动被掩盖 | 看 P50 / P95 / P99 |
| 把批处理吞吐当单请求速度 | 用户体感差 | 分别报吞吐与 TPOT |
| 忽略回退清单 | “能跑”但大量算子在 CPU | 看 `n_splits` / 后端日志 |
| 用不同量化对比速度 | 结论不可比 | 固定权重、上下文、batch |

---

## 8. 要点回顾

- prefill：N 个 token 并行，算力受限，对应 TTFT；decode：1 个 token，带宽受限，对应 tok/s / TPOT。
- 算术强度决定瓶颈：prefill 高（≈ 2N ÷ 每参数字节），decode 低（≈ 2 ÷ 每参数字节）。
- decode 每 token 访存 = 权重 + KV（随上下文增长）+ 激活。
- 批处理提高 decode 总吞吐；连续批处理 / chunked prefill 是服务端的关键调度。
- 分开测、分深度测、看尾延迟、看回退。

## 9. 自检

1. prefill 和 decode 的瓶颈为什么不同？各自该优化什么？
2. TTFT、TPOT、tok/s 分别对应哪个阶段？批处理吞吐为什么不能当单请求速度？
3. 一个 8B、Q4_K_M 的模型，在 800 GB/s 带宽、4k 上下文下，decode 的 tok/s 上限大概是多少？怎么算？
4. 如果只优化一个阶段，你优化哪个？为什么？

**下一步**：[04-prefill实例-128token提示词.md](04-prefill实例-128token提示词.md) →
