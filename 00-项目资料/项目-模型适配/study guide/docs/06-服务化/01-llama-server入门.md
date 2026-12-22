# llama-server 入门：把模型变成 HTTP 服务

> **一句话**：`llama-server -m model.gguf --host 0.0.0.0 --port 8080` 就能得到一个 OpenAI 兼容服务；并发、连续批处理、指标、健康检查都自带一部分。
>
> 学习目标：能启动并验证服务；知道关键启动参数；能看懂启动日志与基本端点。

---

## 1. 最小启动

```bash
# 示例显式指定 8080 端口（新版默认端口是 9931、默认只监听 127.0.0.1）
./build/bin/llama-server \
  -m /path/to/model-Q4_K_M.gguf \
  --host 0.0.0.0 --port 8080 \
  -c 4096 -np 4 \
  -ngl all -fa auto \
  --alias qwen3-8b \
  --metrics

# 新版统一入口（等价）
./build/bin/llama serve -m /path/to/model-Q4_K_M.gguf --port 8080
```

**关键启动参数**：

| 参数 | 作用 | 建议 |
|---|---|---|
| `-m` / `-hf` | 模型 | 与 CLI 相同 |
| `--host` | 监听地址 | 默认 `127.0.0.1`；对外要显式设置并配网关 / 鉴权 |
| `--port` | 端口 | **默认 9931**（新版）；示例统一用 8080 |
| `-c, --ctx-size` | 总上下文 | 统一 KV 下多 slot 共享；按显存算 |
| `-np, --parallel` | 并发 slot 数 | 默认自动；按 KV 容量设 |
| `-cb, --cont-batching` | 连续批处理 | 默认开；一般不用关 |
| `-ngl` / `-dev` | 设备 / 卸载 | `all` / 指定设备 |
| `-fa` | Flash Attention | `auto` |
| `-ctk` / `-ctv` | KV 类型 | 长上下文省显存时用 q8_0 |
| `-b` / `-ub` | 批处理 | 默认 2048 / 512 |
| `--alias` | API 中的模型名 | 业务侧用固定别名，避免暴露路径 |
| `--api-key` | 简单鉴权（可多个，逗号分隔） | 生产建议配合网关 |
| `--metrics` | 开启 `/metrics` | 上线必开 |
| `--log-file` / `--log-jsonl` | 日志落盘 / JSONL | 接入集中日志 |
| `--timeout` | 读写超时（秒，默认 3600） | 按业务调小 |
| `--warmup` | 启动预热 | 默认开；避免首个请求慢 |
| `--cache-ram` | prompt cache 上限（MiB） | 默认 8192 |
| `--props` | 允许 POST /props 改全局属性 | 一般不开 |

> 参数默认值随版本变化；以 `llama-server --help` 为准。

---

## 2. 启动后先验证

```bash
# 健康检查（公开端点，不需要 API key）
curl -s http://127.0.0.1:8080/health
# {"status":"ok"}

# 模型列表（别名生效）
curl -s http://127.0.0.1:8080/v1/models | jq

# 全局属性（slot 数、上下文、模板等）
curl -s http://127.0.0.1:8080/props | jq '{total_slots, model_path, build_info}'

# slot 状态
curl -s http://127.0.0.1:8080/slots | jq '.[0] | {id, is_processing, n_ctx}'

# 一次对话
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-8b",
    "messages": [{"role": "user", "content": "用三句话解释 prefill 和 decode"}],
    "temperature": 0.7,
    "max_tokens": 128
  }' | jq '.choices[0].message.content'
```

---

## 3. 请求在服务里怎么走

```mermaid
flowchart TB
    C["客户端"] -->|"HTTP /v1/chat/completions"| S["llama-server<br/>鉴权 / 超时 / 解析"]
    S --> T["chat template + tokenizer"]
    T --> Q["slot 队列<br/>等待可用槽位"]
    Q --> B["连续批处理<br/>prefill chunk + decode 合批"]
    B --> E["llama.cpp 引擎 / ggml / backend"]
    E --> O["采样 / detokenize"]
    O --> R["SSE 流式返回 / JSON 响应"]
```

- **slot**：每个并发请求占一个槽位；`-np` 决定槽数。
- **排队**：槽位满时请求等待（或按 `--timeout` 超时）；`/slots` 能看到处理中状态。
- **连续批处理**：请求到达 / 结束动态进出 batch；长 prefill 可分块与 decode 交错。
- **prompt cache**：相同前缀可跳过 prefill（系统提示、few-shot 示例复用）。

---

## 4. 启动日志看什么

| 日志 | 含义 |
|---|---|
| `system_info` / 后端信息 | 后端是否注册、设备信息 |
| `load_tensors` / `model buffer size` | 权重加载到哪、占多少显存 |
| `compute buffer size` | 计算缓冲大小 |
| `n_ctx` / `n_parallel` / `kv_unified` | 上下文与并发配置 |
| `warmup` | 预热是否完成 |
| 监听地址与端口 | 确认 `http://host:port` |
| 回退 / `n_splits` | 是否有 op 回退到 CPU |

```bash
# 启动日志落盘，便于排查
./build/bin/llama-server -m model.gguf --port 8080 \
  --log-file /var/log/llama-server.log --metrics
```

---

## 5. 常见部署方式

| 方式 | 说明 |
|---|---|
| **直接运行** | 开发 / 内网验证；用 systemd / supervisor 守护 |
| **容器** | 挂载模型与驱动；GPU 需 `--gpus all`（NVIDIA）；官方见 `docs/docker.md` |
| **systemd** | 生产常驻；配 `Restart=always`、日志、资源限制 |
| **多实例** | 每个进程一个模型；前面用网关 / 负载均衡；用于扩容与灰度 |

**systemd 示例**（仅示意，路径按实际改）：

```ini
[Unit]
Description=llama-server
After=network.target

[Service]
ExecStart=/opt/llama.cpp/build/bin/llama-server \
  -m /models/qwen3-8b-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 4096 -np 4 -ngl all -fa auto --metrics \
  --log-file /var/log/llama-server.log
Restart=always
RestartSec=3
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
```

---

## 6. 安全与边界

- 默认只监听 `127.0.0.1`；对外暴露时**必须**加鉴权（网关 / `--api-key`）与 TLS（`--ssl-key-file` / `--ssl-cert-file` 或网关终止）。
- `--api-key` 只是简单密钥校验，不是完整的鉴权 / 限流体系；生产用网关。
- 不要暴露 `/metrics`、`/slots`、`/props` 到公网；在内网或加鉴权。
- 单进程加载一个模型；多模型用多实例 / 路由（新版支持 router mode，视版本而定）。
- 超时、最大 token、并发上限要设；避免单个慢请求拖垮服务。

---

## 7. 要点回顾

- 启动：`llama-server -m model.gguf --host --port -c -np -ngl -fa --metrics`。
- 验证：`/health`、`/v1/models`、`/props`、`/slots`、一次 chat。
- 默认端口 9931、默认监听 127.0.0.1；示例显式写 8080。
- 生产：网关 + 鉴权 + TLS + 日志 + systemd / 容器 + 多实例。

## 8. 自检

1. 写出启动服务并验证的最小命令序列。
2. `-c` 与 `-np` 是什么关系？为什么不能随便设大？
3. 为什么生产环境不能只靠 `--api-key`？

**下一步**：[02-OpenAI兼容API.md](02-OpenAI兼容API.md) →
