# 算子、kernel、算子库、图捕获：四个“算”的词

> **一句话**：一个模型的一层 = 一串算子；每个算子最终要么**调芯片算子库**，要么**跑自写 kernel**，要么**回退 CPU**。这就是适配工作的全部战场。
>
> 学习目标：分清 op / kernel / 算子库 / 图捕获；理解 `supports_op`、`graph_compute`、调度切图与回退；理解动态构图与图捕获的关系。

---

## 1. 四个词对照

| 名词 | 是什么 | 例子 |
|---|---|---|
| **算子（op）** | ggml 里的一步数学运算，是“计算图”的节点 | 矩阵乘 `MUL_MAT`、归一化 `RMS_NORM`、旋转位置编码 `ROPE`、注意力 `FLASH_ATTN_EXT`、`GLU` |
| **kernel** | 算子在芯片上真正执行的代码 | 手写的向量 / 矩阵指令程序 |
| **算子库** | 芯片厂商提供的、已经写好的算子集合 | 昇腾 aclnn、类 CUDA 的 cuBLAS、高通 HTP 库 |
| **图捕获** | 把一串小算子“录”成一张图，之后一次提交、重复执行 | ACL graph、CUDA Graph、图缓存 |

**一句话**：**算子是被调度的“活”，kernel 是“干活的代码”，算子库是“现成的工具箱”，图捕获是“把一串活打包成一次提交”。**

---

## 2. 一个 Transformer 层里有哪些算子

以 Qwen / Llama 类 dense 模型为例，一层大致是：

```
RMS_NORM
  → MUL_MAT（Q 投影）
  → MUL_MAT（K 投影）
  → MUL_MAT（V 投影）
  → ROPE（Q、K 位置编码）
  → FLASH_ATTN_EXT / 注意力（读历史 KV，写当前 KV）
  → MUL_MAT（O 投影）
  → ADD（残差）
  → RMS_NORM
  → MUL_MAT（gate 投影）
  → MUL_MAT（up 投影）
  → GLU / SiLU 门控
  → MUL_MAT（down 投影）
  → ADD（残差）
```

- **prefill** 与 **decode** 用的是同一套算子，只是输入形状不同（N 个 token vs 1 个 token）。
- MoE 模型多出路由与按专家取权重（`MUL_MAT_ID`）；VL 模型多视觉编码器；线性注意力 / SSM 模型多状态类算子——**新结构 = 新算子路径**。

---

## 3. 后端要回答的三件事

llama.cpp 的调度器只问后端三件事：

| 问题 | 接口 / 机制 | 说明 |
|---|---|---|
| **“这个 op 你能算吗？”** | `supports_op(op, ...)` | 按 op × dtype × shape 判断；返回 false 就交给别的后端（通常是 CPU） |
| **“这段图你跑一下”** | `graph_compute(graph)` | 把一段子图落到芯片上执行；可能一次提交多个 op（图捕获） |
| **“这块内存你管”** | buffer / buft（buffer type） | 权重缓冲、KV、激活的分配、布局（tile / NZ）、同步 |

```mermaid
flowchart TB
    A["llama.cpp 构建 ggml 计算图<br/>（按当前 batch / KV 长度动态构建）"] --> B["ggml 调度器<br/>按 backend 优先级切图"]
    B --> C{"后端 supports_op？<br/>op × dtype × shape"}
    C -- "是" --> D["graph_compute<br/>算子库 / 自写 kernel / 图捕获"]
    C -- "否" --> E["切给下一个后端（通常是 CPU）<br/>回退：拷贝 + 同步 + 性能下降"]
    D --> F["结果写回"]
    E --> F
    F --> G["下一段子图 / 下一层"]
```

**回退的两面性**：

- 好处：**正确性兜底**——没实现的算子也能跑，模型能出字。
- 代价：**性能断崖**（跨设备拷贝、同步、CPU 算得慢）、**问题被掩盖**（看起来能跑，其实大量算子在 CPU 上）、有时还暴露精度 / 一致性问题。
- 所以部署验收必须看**回退清单**与 **`n_splits`**（调度切分次数），不能只看“能不能出字”。

---

## 4. 动态构图 vs 图捕获

| | 动态构图（llama.cpp 默认） | 图捕获（图缓存） |
|---|---|---|
| 时机 | 每一批 / 每一步按输入重新建图 | 第一次把一段 op 序列“录”下来，之后复用 |
| 输入形状 | batch、KV 长度可变 | 捕获时固定（或用多张图覆盖常见形状） |
| 灵活性 | 高 | 低（形状变了要重捕或退回动态） |
| 收益 | — | 降低小算子启动 / 提交开销，对 decode 尤其有用 |

**为什么闭源整图 runtime 难接**：

- 整图 runtime 要求输入形状 / 图预先固定并编译，权重和图绑定；
- llama.cpp 是**每批动态构图**，batch、KV 长度、是否 speculative 都在变；
- 结构不匹配：逐 op 接口常缺权重常驻 / 动态形状能力；整图接口又接不上动态图。

---

## 5. 要点回顾

- 模型的一层 = 一串 op；op 的执行路径有三条：算子库、自写 kernel、回退 CPU。
- 后端三件事：`supports_op`、`graph_compute`、内存与布局（buffer / buft）。
- 回退是正确性兜底，但代价是性能与问题暴露；验收必须看回退清单。
- llama.cpp 动态构图；图捕获是降低 decode 启动开销的优化手段，不是必须。

## 6. 自检

1. `supports_op` 返回 false 后会发生什么？代价有哪些（性能之外呢）？
2. 为什么说 llama.cpp 是“动态构图”？这跟闭源整图 runtime 有什么区别？
3. 图捕获解决什么问题？为什么它对 decode 比 prefill 更有价值？

**下一步**：[04-backend-SDK-驱动-运行时.md](04-backend-SDK-驱动-运行时.md) →
