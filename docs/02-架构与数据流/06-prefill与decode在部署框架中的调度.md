# prefill 与 decode 在部署框架中的调度

> **一句话**：单个请求只有 prefill 和 decode 两段；一个**部署框架**要做的，是把很多请求的这两段**排好队、合好批、分好显存**——这才是吞吐和尾延迟的分水岭。
>
> 学习目标：说清 llama.cpp 的 batch / ubatch / slot / 连续批处理；理解 chunked prefill、PagedAttention、PD 分离；能对比 llama.cpp 与 vLLM 的取舍。

---

## 1. 从“一次推理”到“一个服务”

单请求视角（前面几篇）：

```
prefill（N 个 token） → decode（1 个 token）× M 次
```

服务视角：同时有几十个请求，每个请求都处在不同阶段——有的在 prefill，有的在 decode，有的刚排队，有的刚结束。调度器要决定：**这一步（一个 decode step）把哪些请求、哪些 token 放进同一个 batch？**

```mermaid
flowchart TB
    R1["请求 A：prefill 中（chunk 2/4）"] --> Q["调度器 / 批处理"]
    R2["请求 B：decode 中"] --> Q
    R3["请求 C：排队"] --> Q
    R4["请求 D：刚完成 prefill"] --> Q
    Q --> B["一个 batch：<br/>prefill chunk + 若干 decode token"]
    B --> K["KV cache 管理<br/>（slot / 分页 / 统一缓冲）"]
    K --> E["执行（llama_decode / 模型 forward）"]
    E --> O["输出 token / 更新状态"]
    O --> Q
```

---

## 2. llama.cpp 的调度机制

| 机制 | 是什么 | 相关参数 / 接口 |
|---|---|---|
| **llama_batch** | 一次 `llama_decode` 的输入：token、位置、序列 id 等 | 内部 API；prefill 是 batch 里多 token，decode 是单 token |
| **logical batch / physical ubatch** | 逻辑 batch 上限 vs 单次物理提交上限；大 batch 会被拆成多个 ubatch | `-b`（默认 2048）、`-ub`（默认 512） |
| **slot** | 服务端一个并发“槽位”，承载一个请求的上下文 / KV | `-np`（默认自动）；`/slots` 查看 |
| **连续批处理** | 请求到达 / 结束时动态加入 / 移出 batch，不必等整批结束 | `-cb`（默认开） |
| **统一 KV / 分槽 KV** | 多个序列共享一个 KV 缓冲，或每 slot 独立上下文 | `--kv-unified`（默认在自动 slot 时开）、`--kv-unified-per-slot` |
| **chunked prefill** | 长提示词按 ubatch 分块送入，与 decode 交错，避免阻塞其他请求 | 由 `-ub` / 调度自动完成；`--kv-unified-preempt` 处理 KV 不足 |
| **prompt cache** | 缓存提示词前缀的 KV，重复前缀跳过 prefill | `--cache-ram`（默认 8192 MiB）、`--cache-disk`（实验性）、context checkpoints |
| **投机解码** | 草稿 + 目标模型验证，一次产出多个 token | `--spec-type`、`--spec-draft-*` |
| **多序列** | 同一次 decode 可带多个序列（不同 slot）的 token | `n_seq_id` / `seq_id` 机制 |

**调度效果**：

- 一个长 prefill 不再独占模型——它被拆成 chunk，和已有请求的 decode 交替执行（chunked prefill），**降低其他请求的尾延迟**。
- 多个 decode 请求合批，权重只读一次 → **总吞吐提高**。
- KV 显存不足时，可以用统一 KV 缓冲、preemption（暂停新请求稍后重算）、降 `-np` / `-c` 来处理。

---

## 3. 一个调度时序例子

```mermaid
sequenceDiagram
    participant A as 请求 A（长提示词）
    participant B as 请求 B（短提示词）
    participant S as 调度器（llama-server）
    participant M as 模型执行
    A->>S: 到达（2048 token）
    B->>S: 到达（64 token）
    S->>M: step 1：A 的 prefill chunk 1（512）+ B 的 prefill（64）
    M-->>S: B 首 token；A 已处理 512
    S->>M: step 2：A 的 prefill chunk 2（512）+ B decode
    M-->>S: A 已处理 1024；B 生成第 2 个 token
    S->>M: step 3：A 的 prefill chunk 3（512）+ B decode
    S->>M: step 4：A 的 prefill chunk 4（512）+ B decode
    M-->>S: A 首 token
    S->>M: 之后：A decode + B decode 合批
```

> 具体每步合批策略随版本与参数变化；重点理解：**prefill 可分块、decode 可合批、两者可交错**。

---

## 4. 对比：vLLM 等框架怎么做

| 维度 | llama.cpp（llama-server） | vLLM（典型实现） |
|---|---|---|
| 定位 | 轻量、单二进制、覆盖 CPU / 多后端 / 端侧 | 面向数据中心 GPU 的高吞吐推理引擎 |
| KV 管理 | 统一 / 分槽 KV 缓冲；可选 prompt cache | **PagedAttention**（分页 KV，按块分配，减少碎片） |
| 连续批处理 | 有（默认开） | 有（核心能力） |
| chunked prefill | 通过 ubatch 分块 + 调度交错 | 支持（可配置） |
| 前缀缓存 | prompt cache / context checkpoints | prefix caching |
| 投机解码 | 支持（draft / ngram 等） | 支持（speculative decoding） |
| 多卡 | 层切分（pipeline）为主；tensor 并行实验性 | tensor parallel / pipeline parallel 成熟 |
| **PD 分离** | 不支持开箱即用的独立 prefill / decode 集群 | 生态上支持（prefill 与 decode 分池部署，KV 传输） |
| 强项 | 部署轻、硬件面广、量化丰富、端侧 / 验证 | 高并发、高吞吐、长上下文、多卡、成熟调度 |

**PD 分离（prefill-decode disaggregation）**：把 prefill 和 decode 放到不同实例 / 资源池——prefill 池吃算力、decode 池吃带宽，各自扩缩容，KV 通过高速网络传输。它解决的是“两种阶段瓶颈不同、互相抢资源”的问题；代价是架构复杂、KV 传输开销。llama.cpp 当前主要面向单进程 / 多 slot，不把它作为默认能力。

**怎么选**：

- 低并发、离线、验证、端侧、单机多后端 → llama.cpp。
- 高吞吐、长上下文、多卡 TP、严格 SLA、需要成熟调度 → vLLM 类专用引擎（或厂商 runtime）。
- 不要把 llama.cpp 的“轻量”当成“能扛任意并发”；也不要用 vLLM 的吞吐去要求端侧设备。

---

## 5. 容量估算（服务化前必做）

给定模型与硬件，估算能扛多少并发：

```
单请求 KV 显存 ≈ KV 每 token 字节 × 上下文长度
可用 KV 显存 ≈ 总显存 − 权重 − 激活 − 运行时开销
并发槽数 ≈ 可用 KV 显存 ÷ 单请求 KV 显存
```

以本文示例（KV 每 token 144 KiB、权重 4.8 GiB）为例，假设 24 GiB 显存、预留 2 GiB 给激活 / 开销：

| 上下文 | 单请求 KV | 可用 KV 显存（约 17 GiB） | 估算槽数 |
|---:|---:|---:|---:|
| 4k | 576 MiB | 17 GiB | ≈ 30 |
| 8k | 1.125 GiB | 17 GiB | ≈ 15 |
| 32k | 4.5 GiB | 17 GiB | ≈ 3 |

- 这只是**显存上限**；实际并发还受算力 / 带宽限制（见 [decode 实例](05-decode实例-逐token生成.md) 的合批分析）。
- `llama-server` 的 `-c` 是总上下文（在统一 KV 下多个 slot 共享）；分槽时注意 `-np` 与 `-c` 的乘积关系（不同版本行为有差异，以 `--help` 为准）。
- 上线前用压测验证：**P50 / P99 的 TTFT 与 TPOT**、吞吐、错误率、显存水位。

---

## 6. 要点回顾

- 部署框架的核心工作：把很多请求的 prefill / decode 排好队、合好批、分好 KV。
- llama.cpp：`llama_batch` + `-b/-ub` 分块 + slot + 连续批处理 + prompt cache；prefill 可分块，decode 可合批。
- vLLM：PagedAttention、成熟连续批处理、多卡、PD 分离；适合高吞吐数据中心。
- 容量估算 = 可用 KV 显存 ÷ 单请求 KV；最终以压测为准。

## 7. 自检

1. 为什么说 chunked prefill 能降低其他请求的尾延迟？
2. 连续批处理为什么能提高 decode 总吞吐？对单请求 TPOT 有什么影响？
3. PagedAttention / PD 分离各自解决什么问题？llama.cpp 目前的支持情况如何？
4. 24 GiB 显存、8B Q4_K_M、8k 上下文，大概能放几个并发槽？还缺什么信息？

**下一步**：[07-部署架构与三种部署形态.md](07-部署架构与三种部署形态.md) →
