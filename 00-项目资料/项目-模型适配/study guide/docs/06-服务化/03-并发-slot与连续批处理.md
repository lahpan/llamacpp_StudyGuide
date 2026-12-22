# 并发、slot 与连续批处理：服务端怎么扛住多请求

> **一句话**：`-np` 决定同时处理几个请求（slot），`-c` 决定 KV 总容量；连续批处理把多个请求的 decode 合批、把长 prefill 分块，从而在延迟与吞吐之间取平衡。
>
> 学习目标：说清 slot / 队列 / 连续批处理 / KV 容量的关系；会估算并发上限；会压测并看懂关键指标。

---

## 1. 核心概念

| 概念 | 含义 | 相关参数 / 端点 |
|---|---|---|
| **slot** | 一个并发槽位，承载一个请求的上下文与 KV | `-np`；`/slots` |
| **队列** | 槽位满后请求等待 | `--timeout`；`/metrics` 的 `requests_deferred` |
| **连续批处理** | 请求动态进出 batch，不必等整批结束 | `-cb`（默认开） |
| **统一 KV** | 多序列共享一个 KV 缓冲（按 token 分配） | `--kv-unified`（自动 slot 时默认开） |
| **分槽 KV** | 每个 slot 独立上下文 | 与 `--kv-unified` 相反；不同版本行为不同 |
| **prefill 分块** | 长提示词按 ubatch 分块，与 decode 交错 | `-ub`、调度器 |
| **prompt cache** | 复用相同前缀的 KV | `--cache-ram`、`--cache-disk` |
| **抢占 / 重算** | KV 满时暂停新请求，稍后重算 | `--kv-unified-preempt`（默认开） |

```mermaid
flowchart LR
    R["请求到达"] --> Q{"有空闲 slot？"}
    Q -- "是" --> S["占用 slot"]
    Q -- "否" --> W["排队 / 超时"]
    W --> Q
    S --> P["prefill（可分块）"]
    P --> D["decode"]
    D --> D
    D -->|"结束 / 取消"| F["释放 slot<br/>KV 可复用"]
```

---

## 2. 容量怎么估

```
单请求 KV ≈ KV 每 token 字节 × 请求上下文长度
可用 KV 显存 ≈ 总显存 − 权重 − 计算缓冲 − 开销
并发上限（显存） ≈ 可用 KV 显存 ÷ 单请求 KV
```

**示例**（8B Q4_K_M，权重 4.8 GiB，KV 144 KiB/token，FP16，24 GiB 显存，预留 2 GiB 开销）：

| 上下文 | 单请求 KV | 估算并发槽（显存） |
|---:|---:|---:|
| 4k | 576 MiB | ≈ 30 |
| 8k | 1.125 GiB | ≈ 15 |
| 32k | 4.5 GiB | ≈ 3 |

- 这是**显存上限**，不是性能上限：算力 / 带宽 / 调度都会先到顶。
- 实际要压测：并发上去后单请求 TPOT 会变长，总吞吐上升但可能趋于饱和。
- `-c` 与 `-np` 的关系随版本 / 模式不同：统一 KV 下 `-c` 是总池子；分槽时注意每槽上下文；用 `/props` 与 `--help` 确认。

---

## 3. 连续批处理改变了什么

```mermaid
sequenceDiagram
    participant R1 as 请求 1（长 prompt）
    participant R2 as 请求 2（短 prompt）
    participant S as 调度器
    participant M as 模型
    R1->>S: prefill 2048 token
    R2->>S: prefill 64 token
    S->>M: step：R1 chunk 512 + R2 64
    M-->>S: R2 首 token
    S->>M: step：R1 chunk 512 + R2 decode
    M-->>S: R2 继续生成
    S->>M: step：R1 chunk 512 + R2 decode
    S->>M: step：R1 chunk 512 + R2 decode
    M-->>S: R1 首 token
    S->>M: 之后：R1 + R2 decode 合批
```

- **吞吐**：decode 合批，权重读一次服务多个 token；prefill 合批提高算力利用率。
- **延迟**：chunked prefill 让长 prompt 不再独占模型；但 decode 合批会让单请求 TPOT 略增。
- **公平性**：调度策略（先到先服务 / 分块大小）影响尾延迟；`requests_deferred` 高说明排队严重。

---

## 4. 压测：看什么、怎么测

**必须记录**：

| 指标 | 来源 | 说明 |
|---|---|---|
| 并发数 / QPS | 压测工具 | 区分“并发请求数”与“slot 数” |
| TTFT P50 / P95 / P99 | 客户端计时 / 网关 | 长 prompt 单独分组 |
| TPOT P50 / P95 / P99 | 客户端 / `timings` | 流式可逐 token 计时 |
| 总吞吐 tokens/s | 服务端 / 客户端 | 所有请求合计 |
| 错误率 / 超时 | 网关 / 客户端 | 503、超时、断连 |
| `requests_processing` / `requests_deferred` | `/metrics` | 是否排队 |
| `n_busy_slots_per_decode` | `/metrics` | 合批效率 |
| 显存 / 进程 RSS | 系统监控 | 是否接近上限 |

**简单并发脚本**（示例，生产用 k6 / locust 等）：

```bash
# 8 个并发请求，观察 P99 与排队
for i in $(seq 1 8); do
  curl -s -o /dev/null -w "req $i: %{time_total}s\n" \
    http://127.0.0.1:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"写一段 100 字介绍"}],"max_tokens":128}' &
done
wait
```

- 分别测：短 prompt（64 token）、长 prompt（2k）、不同 `-np`（1 / 2 / 4 / 8）。
- 固定模型、上下文、采样；记录版本四元组。
- 结论要写：**在什么并发下，TTFT / TPOT 的 P99 是多少，吞吐多少，是否排队**。

---

## 5. 调参建议

| 目标 | 做法 | 风险 |
|---|---|---|
| 提高吞吐 | 增大 `-np`、开启连续批处理（默认）、合批 decode | 单请求 TPOT 变长；KV 压力 |
| 降低尾延迟 | 控制长 prompt；chunked prefill；限制最大上下文 / 输出 | 长请求变慢 |
| 提高并发 | KV 量化、降上下文、prompt cache | 精度下降；缓存命中依赖请求模式 |
| 防 OOM | 降 `-np` / `-c`；`--kv-unified-preempt`；限制 max_tokens | 请求被暂停重算 |
| 隔离重请求 | 多实例 / 分组路由；限制单请求 token | 架构复杂 |

**经验**：

- `-np` 不是越大越好：先压测找到“吞吐饱和点”，再留 20–30% 余量。
- 长上下文请求单独分池 / 限流，避免拖累短请求。
- 监控 `requests_deferred`；持续 > 0 说明槽位或 KV 不足。
- 不要用单请求 tok/s 去推断并发能力；也不要只看总吞吐不看 P99。

---

## 6. 要点回顾

- slot = 并发槽位；队列 = 等 slot；连续批处理 = 动态合批 + prefill 分块。
- 并发上限先看 KV 容量，再看算力 / 带宽；以压测为准。
- 吞吐与尾延迟要分开报；`requests_deferred` / `n_busy_slots_per_decode` 是调度健康度指标。
- `-np`、`-c`、`-ub`、KV 量化是主要旋钮。

## 7. 自检

1. slot、队列、连续批处理分别是什么？`-np` 与 `-c` 各控制什么？
2. 24 GiB、8B Q4_K_M、8k 上下文，大概能放多少并发？为什么这只是上限？
3. 并发上去后总吞吐上升、单请求 TPOT 变长，这是正常还是异常？怎么判断是否该扩容？

**下一步**：[04-监控与运维.md](04-监控与运维.md) →
