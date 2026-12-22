# OpenAI 兼容 API：接口、示例与对接

> **一句话**：`llama-server` 提供 OpenAI 风格的 `/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/models`，以及原生的 `/completion`、`/health`、`/props`、`/slots`、`/metrics`。
>
> 学习目标：能用 curl / Python SDK 调通；知道流式、工具调用、结构化输出、reasoning 字段怎么用；知道常见错误怎么查。

---

## 1. 端点总览

| 端点 | 方法 | 作用 | 备注 |
|---|---|---|---|
| `/v1/chat/completions` | POST | OpenAI 风格对话 | 最常用；支持流式、tools、JSON schema |
| `/v1/completions` | POST | OpenAI 风格补全 | 文本补全 |
| `/v1/embeddings` | POST | OpenAI 风格 embeddings | 需 embedding 模型 |
| `/v1/models` | GET | 模型列表 | `--alias` 决定 `id` |
| `/completion` | POST | llama.cpp 原生补全 | 返回 `timings` 等 |
| `/health` | GET | 健康检查 | 公开，不需要 key |
| `/props` | GET | 全局属性 | 模板、slot 数、build info |
| `/slots` | GET | slot 状态 | 默认开；`--no-slots` 关闭 |
| `/metrics` | GET | Prometheus 指标 | 需 `--metrics` |
| `/tokenize` | POST | 分词 | 调试模板 / 分词 |
| `/detokenize` | POST | 反分词 | — |
| `/rerank`、`/infill`、`/tts` 等 | POST | 专用能力 | 见官方 `tools/server/README.md` |

> 以你锁定版本的 `tools/server/README.md` 为准；版本间端点与参数会变化。

---

## 2. Chat Completions（非流式）

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local" \
  -d '{
    "model": "qwen3-8b",
    "messages": [
      {"role": "system", "content": "你是一个简洁的中文助手"},
      {"role": "user", "content": "用三句话解释 prefill 和 decode"}
    ],
    "temperature": 0.7,
    "max_tokens": 256
  }' | jq '{content: .choices[0].message.content, usage: .usage}'
```

- `model`：一般填 `--alias` 设置的名字（不填或填本地路径通常也能工作，视版本而定）。
- `messages`：`system` / `user` / `assistant`；多模态用 `content` 数组（image_url 等，见 `docs/multimodal.md`）。
- 返回：`choices[0].message.content`、`usage`、`id` 等。

---

## 3. 流式（SSE）

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-8b",
    "messages": [{"role": "user", "content": "写一段 200 字的产品介绍"}],
    "stream": true
  }'
```

- 返回 `text/event-stream`：每行 `data: {...}`，最后 `data: [DONE]`。
- 客户端应边收边渲染；注意处理超时与断连。

---

## 4. 用 OpenAI Python SDK 对接

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="local",   # 未启用 --api-key 时随便填；启用后填对应 key
)

resp = client.chat.completions.create(
    model="qwen3-8b",
    messages=[{"role": "user", "content": "用三句话解释 prefill 和 decode"}],
    temperature=0.7,
    max_tokens=256,
)
print(resp.choices[0].message.content)

# 流式
stream = client.chat.completions.create(
    model="qwen3-8b",
    messages=[{"role": "user", "content": "写一段 200 字的产品介绍"}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

> 兼容性是“够用”而非“完全等价 OpenAI”：个别字段 / 行为可能不同，以官方 server README 为准。

---

## 5. 原生 `/completion`：看 timings

```bash
curl -s http://127.0.0.1:8080/completion \
  -H "Content-Type: application/json" \
  -d '{"prompt": "用三句话解释 prefill 和 decode", "n_predict": 128}' \
  | jq '.timings'
```

- `timings` 里有 `prompt_n` / `prompt_per_second`（prefill）、`predicted_n` / `predicted_per_second`（decode）等。
- 适合做性能基线；OpenAI 端点更面向业务集成。

---

## 6. 常用能力

| 能力 | 怎么用 | 备注 |
|---|---|---|
| **工具调用 / function calling** | `tools` / `tool_choice` 字段；模型需支持 | 见官方 `docs/function-calling.md` |
| **结构化输出** | `response_format` / `json_schema` / `grammar` | 约束 JSON / GBNF |
| **推理模型** | 输出可能带 `reasoning_content` 字段 | `--reasoning-format` 控制；默认 auto |
| **多模态** | `messages.content` 中的图片 / 音频；服务端 `-mmproj` | 见 `docs/multimodal.md` |
| **embeddings** | `/v1/embeddings` + `--pooling` | 需 embedding 模型 |
| **LoRA** | 启动 `--lora`；请求里指定 lora 缩放 | `/lora-adapters` 查看 |
| **模板覆盖** | 启动 `--chat-template` / `--chat-template-kwargs` | 模型模板有问题时 |
| **API key** | 启动 `--api-key k1,k2` | 请求头 `Authorization: Bearer k1` |
| **超时** | 启动 `--timeout N` | 默认 3600 秒 |

---

## 7. 错误与排查

| 现象 | 可能原因 | 排查 |
|---|---|---|
| `401 Unauthorized` | 启用了 `--api-key`，请求没带 / 带错 | 检查 `Authorization: Bearer <key>` |
| `400 Bad Request` | JSON 字段错 / 模板参数错 / 上下文超限 | 看返回 message；检查 `max_tokens` 与 `-c` |
| `404` | 路径 / 模型名不对 | `/v1/models` 看 id；检查 URL 前缀 |
| `503` / 排队很久 | slot 满 / KV 满 | `/slots`、`/metrics`；降并发或扩容 |
| 流式无输出 / 中断 | 超时 / 网络 / 模板问题 | 先非流式复现；看服务端日志 |
| 输出不符合 JSON schema | 模型能力 / schema 太复杂 | 简化 schema；换更强模型；检查 grammar |
| 响应很慢 | prefill 长 / 并发高 / 回退 | 看 `timings`、`/metrics`、回退日志 |

---

## 8. 要点回顾

- 最常用：`/v1/chat/completions`（流式 / 非流式）；原生 `/completion` 看 timings。
- 运维端点：`/health`、`/props`、`/slots`、`/metrics`。
- 鉴权：`--api-key`；生产加网关 / TLS。
- 工具调用、JSON schema、reasoning、多模态按需启用，注意模型能力与模板。

## 9. 自检

1. 写出调用 `/v1/chat/completions` 的最小 curl 与 Python SDK 示例。
2. 流式响应是什么格式？怎么判断结束？
3. 401 / 400 / 503 分别先查什么？
4. `/completion` 的 `timings` 里哪两个字段对应 prefill 与 decode？

**下一步**：[03-并发-slot与连续批处理.md](03-并发-slot与连续批处理.md) →
