# backend / SDK / 驱动 / 运行时：谁在哪一层

> **一句话**：**backend 是“翻译官 + 管家”**——它不发明算力，而是把 ggml 的活派给芯片、把数据摆成芯片要的格式、把结果交回来。
>
> 学习目标：说清 backend、SDK / 运行时、驱动 / 固件、硬件各自的职责；能判断一块芯片该走 A/B/C/D 哪条路线。

---

## 1. 四层对照

| 名词 | 是什么 | 谁提供 |
|---|---|---|
| **backend**（`ggml-<chip>`） | llama.cpp 里的“执行设备”：把 ggml 算子翻译成芯片能懂的操作，并管理内存、布局、同步 | **芯片团队 / 适配团队**（适配的核心） |
| **SDK / 运行时** | 芯片的编程接口：分配显存、启动计算、算子库、编译器 | 芯片团队 |
| **驱动 / 固件** | 操作系统与芯片之间的桥 | 芯片团队 |
| **硬件** | 矩阵单元、向量单元、片上 SRAM、显存 / HBM | 芯片团队 |

```mermaid
flowchart TB
    L2["L2 llama.cpp 引擎<br/>llama_model / llama_context / sampler"] --> L3["L3 ggml<br/>tensor / op / cgraph / scheduler"]
    L3 --> L4["L4 backend（ggml-芯片）<br/>supports_op / graph_compute / buffer"]
    L4 --> L5["L5 SDK / 运行时<br/>runtime + 编译器 + 算子库"]
    L5 --> L6["L5.5 驱动 / 固件"]
    L6 --> L7["L6 硬件<br/>矩阵单元 / 向量单元 / SRAM / HBM"]
```

**backend 具体做什么**：

1. **翻译**：ggml op → 芯片算子库调用或自写 kernel（`graph_compute`）。
2. **判断**：`supports_op` 告诉调度器“这个 op × dtype × shape 我能不能算”。
3. **管家**：权重上传、重排（行主序 → tile / NZ）、常驻；KV cache 与激活的内存分配、复用；异步执行 / 同步；可选图捕获。
4. **暴露设备**：注册 device、buffer type、名字（`--list-devices` 能看到）。

**backend 不做什么**：不实现模型结构（llama.cpp 负责）、不实现 tokenizer / 采样（引擎负责）、不负责服务治理（server / 网关负责）。

---

## 2. 适配路线：A / B / C / D

同样是“接 llama.cpp”，路线不同，工作量差几个数量级：

| 路线 | 芯片形态 | 做法 | 工作量级 | 案例 |
|---|---|---|---|---|
| **A** | GPU / SIMT，能复用 CUDA 类编程模型 | 薄适配层，复用现有 kernel / 算子库思路 | 几百行 ~ 千行 | PPU 等 |
| **B** | 有成熟算子库，但不能直接写 kernel | 写 glue：把 ggml op 映射到算子库 | 万行级 | 昇腾 CANN |
| **C** | 可编程 NPU，能写 kernel | 自建算子库 + 布局 / 调度 | 数万行级、持续增长、以年计 | Hexagon |
| **D** | 只有闭源整图 runtime | **几乎不该写 backend**；改走整图 / 路由或换 runtime | 极高风险 | RKNPU 类 |

**判定路线的五个信号（30 分钟能问清）**：

1. **编译器 / 编程模型**：能编什么？能不能写 kernel？
2. **算子库**：覆盖 Qwen 主算子吗？不支持时报错还是回退？
3. **权重能否常驻、按 op 调用**；per-op GEMM 支持的 M 范围（prefill 大 M / decode M=1）。
4. **执行机制**：有无动态 shape、stream / event、图捕获？
5. **量化与版本**：原生支持哪些位宽 / group？SDK / 驱动的版本策略与维护承诺？

> 路线判定错，后面全错。详细流程见 [docs/07-适配流程-C0-C6.md](../07-适配流程-C0-C6.md)。

---

## 3. 后端适配的最小闭环

```
C1：只做 MUL_MAT
  ├─ 注册 backend / device / buffer type
  ├─ 权重上传 + 重排 + 读回
  ├─ supports_op 对 MUL_MAT 返回 true
  └─ graph_compute 调一次 GEMM / kernel，结果与 CPU 一致
```

**为什么从 `MUL_MAT` 开始**：它是计算量与权重量的绝对大头（矩阵乘占绝大多数 FLOPs 和全部权重），也是量化、布局、带宽、读回这些“最容易错”的地方。`MUL_MAT` 通了，后面是“加法”；`MUL_MAT` 不通，后面全是空中楼阁。

---

## 4. 要点回顾

- backend = 翻译官（op → 芯片）+ 管家（内存 / 布局 / 执行）。
- backend 三件事：`supports_op`、`graph_compute`、buffer / buft。
- 路线 A 复用、B 调库、C 自写 kernel、D 别做；先用五个信号判定路线。
- 适配从 `MUL_MAT` 开始，一次验证接口、内存、布局、量化、读回。

## 5. 自检

1. “backend 是翻译官 + 管家”——翻译什么、管什么？
2. A / B / C / D 四类芯片的本质区别是什么？分别对应什么“抄法”？
3. 为什么适配从 `MUL_MAT` 开始？它同时验证了哪几件事？

**下一步**：[05-推理-部署-适配-服务化.md](05-推理-部署-适配-服务化.md) →
