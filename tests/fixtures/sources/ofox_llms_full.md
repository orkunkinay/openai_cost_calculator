# OfoxAI

> Unified AI Gateway — one API for 100+ models across the GPT, Claude, Gemini, DeepSeek, Kimi, Qwen and GLM families, plus Seedance, Wan and HappyHorse video generation and GPT-Image, Nano Banana and Seedream image generation. OpenAI/Anthropic/Gemini protocol compatible. 99.9% platform SLA. Globally accelerated network. Works with CherryStudio, Claude Code, Chatbox, Cline, Codex, Zed, OpenClaw, Kilo, OpenCode.

This is the complete documentation for OfoxAI, written for machine consumption. The model catalog, the pricing tables and the blog index are generated from the live model catalog API and the published sitemap at request time, so the model IDs and prices quoted here are the ones the API accepts right now. For a short overview with links instead, see https://ofox.ai/llms.txt.

@doc-version: 3.0.0
@last-updated: 2026-12-11
@language: en
@canonical: https://ofox.ai/llms-full.txt
@see-also: https://ofox.ai/llms.txt
@documentation: https://ofox.ai/docs

---

# Model Catalog
Source: https://ofox.ai/models

Every model OfoxAI serves is listed below, grouped by the vendor that built it. Each entry carries the exact model ID to send in the `model` field, its context window, its capabilities, its price as of 2026-12-11, and a runnable request. Each price states its own unit — per 1M tokens, per image, per second or per request — because different models are billed differently. Where a model is currently discounted, the rate charged is shown with its list price in brackets. Deprecated models are excluded, so every ID on this page is callable today.

There are 142 models across 16 vendors.

---

# DeepSeek Models
Source: https://ofox.ai/models/deepseek

6 DeepSeek models available through OfoxAI. All of them are called with the same API key and billed to the same balance as every other model on the platform.

---

## deepseek/deepseek-v4.1-flash

DeepSeek V4.1 Flash — DeepSeek V4.1 Flash is DeepSeek's efficiency-focused Mixture-of-Experts model with native vision understanding. It supports reasoning enabled by default, tool calls, JSON output, and prompt caching. Context window: 1M tokens, output: up to 384K. Its upstream model ID is deepseek-flash. Available through Ofox via OpenAI and Anthropic protocols.

- Model ID: `deepseek/deepseek-v4.1-flash`
- Provider: DeepSeek
- Type: Chat / text generation
- Released: 2026-09-10
- Context window: 1,000,000 tokens / Max output: 384,000 tokens
- Capabilities: vision, function calling, reasoning, prompt caching
- Pricing (as of 2026-12-11): Input $0.30 per 1M tokens; Output $1.20 per 1M tokens; Cache read $0.006 per 1M tokens
- Endpoints: openai: /v1/chat/completions, /v1/responses
- Protocols: openai, anthropic
- Model page: https://ofox.ai/models/deepseek/deepseek-v4.1-flash

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.ofox.ai/v1", api_key="<OFOXAI_API_KEY>")

response = client.chat.completions.create(
    model="deepseek/deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

```bash
curl https://api.ofox.ai/v1/chat/completions \
  -H "Authorization: Bearer <OFOXAI_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek/deepseek-v4.1-flash", "messages": [{"role": "user", "content": "Hello!"}]}'
```

---

# Ofox Models
Source: https://ofox.ai/models/ofox

5 Ofox models available through OfoxAI. All of them are called with the same API key and billed to the same balance as every other model on the platform.

---

## ofox/deepseek-v4-pro

DeepSeek V4 Pro — DeepSeek V4 Pro (0813) is the official release of DeepSeek's flagship Mixture-of-Experts model with 1.6T total parameters and 49B activated parameters, supporting a 1M-token context window. This version greatly enhances agent capabilities — tool use, code execution, and long-horizon multi-step workflows — alongside strong reasoning, coding, and software engineering performance.

- Model ID: `ofox/deepseek-v4-pro`
- Provider: Ofox
- Type: Chat / text generation
- Released: 2026-08-13
- Context window: 1,000,000 tokens / Max output: 384,000 tokens
- Capabilities: function calling, prompt caching
- Pricing (as of 2026-12-11): Input $0.528 per 1M tokens (list price $1.32); Output $1.584 per 1M tokens (list price $3.96); Cache read $0.0176 per 1M tokens (list price $0.044)
- Endpoints: openai: /v1/chat/completions, /v1/responses
- Protocols: openai, anthropic
- Model page: https://ofox.ai/models/ofox/deepseek-v4-pro

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.ofox.ai/v1", api_key="<OFOXAI_API_KEY>")

response = client.chat.completions.create(
    model="ofox/deepseek-v4-pro",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

```bash
curl https://api.ofox.ai/v1/chat/completions \
  -H "Authorization: Bearer <OFOXAI_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model": "ofox/deepseek-v4-pro", "messages": [{"role": "user", "content": "Hello!"}]}'
```

---

## ofox/deepseek-v4.1-flash

DeepSeek V4.1 Flash — DeepSeek V4.1 Flash is DeepSeek's latest efficiency-optimized Mixture-of-Experts model with a 1M-token context window and up to 384K output tokens. It adds native multimodal vision understanding, supports thinking mode (on by default), tool calls, JSON output and prompt caching, and per DeepSeek surpasses V4 Pro on quality, cost and speed. Served upstream under the official model id deepseek-flash.

- Model ID: `ofox/deepseek-v4.1-flash`
- Provider: Ofox
- Type: Chat / text generation
- Released: 2026-09-10
- Context window: 1,000,000 tokens / Max output: 384,000 tokens
- Capabilities: vision, function calling, reasoning, prompt caching
- Pricing (as of 2026-12-11): Input $0.12 per 1M tokens (list price $0.30); Output $0.48 per 1M tokens (list price $1.20); Cache read $0.0024 per 1M tokens (list price $0.006)
- Endpoints: openai: /v1/chat/completions, /v1/responses
- Protocols: openai, anthropic
- Model page: https://ofox.ai/models/ofox/deepseek-v4.1-flash

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.ofox.ai/v1", api_key="<OFOXAI_API_KEY>")

response = client.chat.completions.create(
    model="ofox/deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

```bash
curl https://api.ofox.ai/v1/chat/completions \
  -H "Authorization: Bearer <OFOXAI_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model": "ofox/deepseek-v4.1-flash", "messages": [{"role": "user", "content": "Hello!"}]}'
```

---

## ofox/glm-5.3

GLM-5.3.

- Model ID: `ofox/glm-5.3`
- Provider: Ofox
- Type: Chat / text generation
- Released: 2026-08-19
- Context window: 1,048,576 tokens / Max output: 128,000 tokens
- Capabilities: function calling, reasoning, prompt caching, web search
- Pricing (as of 2026-12-11): Input $0.56 per 1M tokens (list price $1.40); Output $1.76 per 1M tokens (list price $4.40); Cache read $0.104 per 1M tokens (list price $0.26); Web search $0.01 per request
- Endpoints: openai: /v1/chat/completions, /v1/responses
- Protocols: openai, anthropic
- Model page: https://ofox.ai/models/ofox/glm-5.3

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.ofox.ai/v1", api_key="<OFOXAI_API_KEY>")

response = client.chat.completions.create(
    model="ofox/glm-5.3",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

```bash
curl https://api.ofox.ai/v1/chat/completions \
  -H "Authorization: Bearer <OFOXAI_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model": "ofox/glm-5.3", "messages": [{"role": "user", "content": "Hello!"}]}'
```

---

## ofox/kimi-k3

Kimi K3.

- Model ID: `ofox/kimi-k3`
- Provider: Ofox
- Type: Chat / text generation
- Released: 2026-07-16
- Context window: 1,048,576 tokens / Max output: 1,048,576 tokens
- Capabilities: vision, function calling, reasoning, prompt caching, web search
- Pricing (as of 2026-12-11): Input $1.50 per 1M tokens (list price $3.00); Output $7.50 per 1M tokens (list price $15.00); Cache read $0.15 per 1M tokens (list price $0.30); Web search $0.005 per request
- Endpoints: openai: /v1/chat/completions, /v1/responses
- Protocols: openai, anthropic
- Model page: https://ofox.ai/models/ofox/kimi-k3

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.ofox.ai/v1", api_key="<OFOXAI_API_KEY>")

response = client.chat.completions.create(
    model="ofox/kimi-k3",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

```bash
curl https://api.ofox.ai/v1/chat/completions \
  -H "Authorization: Bearer <OFOXAI_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model": "ofox/kimi-k3", "messages": [{"role": "user", "content": "Hello!"}]}'
```

---

## ofox/kimi-k3.1-pro

Kimi K3.1 Pro — Kimi K3.1 Pro is Moonshot AI’s flagship model for long-context coding, agent workflows and complex reasoning. Served through Volcengine Beijing with the pinned kimi-k3-1-pro-261024 version. Supports text and image input, tool calling, reasoning and prompt caching. Context: 1,048,576 tokens; output: up to 131,072 tokens. OpenAI and Anthropic compatible APIs. Images must be sent as base64 data URLs.

- Model ID: `ofox/kimi-k3.1-pro`
- Provider: Ofox
- Type: Chat / text generation
- Released: 2026-10-24
- Context window: 1,048,576 tokens / Max output: 131,072 tokens
- Capabilities: vision, function calling, reasoning, prompt caching, web search
- Pricing (as of 2026-12-11): Input $1.40 per 1M tokens (list price $2.00); Output $7.00 per 1M tokens (list price $10.00); Cache read $0.14 per 1M tokens (list price $0.20); Web search $0.005 per request
- Endpoints: openai: /v1/chat/completions, /v1/responses
- Protocols: openai, anthropic
- Model page: https://ofox.ai/models/ofox/kimi-k3.1-pro

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.ofox.ai/v1", api_key="<OFOXAI_API_KEY>")

response = client.chat.completions.create(
    model="ofox/kimi-k3.1-pro",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

```bash
curl https://api.ofox.ai/v1/chat/completions \
  -H "Authorization: Bearer <OFOXAI_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model": "ofox/kimi-k3.1-pro", "messages": [{"role": "user", "content": "Hello!"}]}'
```

---

# Pricing Tables
Source: https://ofox.ai/pricing

OfoxAI bills pay-as-you-go with no monthly platform fee and no per-seat licence: an idle month costs nothing. Models are billed in one of three units depending on what they produce: per token for text models, per image for some image models, per second for video models. The tables below restate the catalog prices in one place so they can be compared side by side. All figures were generated on 2026-12-11 — the live rate for any model is always the one published on its model page.

Prices shown are the rate actually charged. Where a model is currently discounted below its list price, the list price is given in brackets next to it.

## Anthropic token pricing

Token prices for Anthropic models on OfoxAI, in US dollars per 1 million tokens, as of 2026-12-11.

| Model | Input $/1M | Output $/1M | Context window |
|---|---|---|---|
| `anthropic/claude-fable-5.2` | $8.00 | $40.00 | 1,000,000 |
| `anthropic/claude-haiku-5.5` | $0.10 | $0.50 | 1,000,000 |
| `anthropic/claude-opus-4.7` | $5.00 | $25.00 | 1,000,000 |
| `anthropic/claude-opus-4.8` | $5.00 | $25.00 | 1,000,000 |
| `anthropic/claude-opus-5` | $5.00 | $25.00 | 1,000,000 |
| `anthropic/claude-opus-5.5` | $4.00 | $20.00 | 1,000,000 |
| `anthropic/claude-sonnet-4.6` | $3.00 | $15.00 | 1,000,000 |
| `anthropic/claude-sonnet-5` | $2.00 | $10.00 | 1,000,000 |
| `anthropic/claude-sonnet-5.5` | $2.00 | $10.00 | 1,000,000 |

## DeepSeek token pricing

Token prices for DeepSeek models on OfoxAI, in US dollars per 1 million tokens, as of 2026-12-11.

| Model | Input $/1M | Output $/1M | Context window |
|---|---|---|---|
| `deepseek/deepseek-v4-flash-0423` | $0.19 | $0.51 | 1,000,000 |
| `deepseek/deepseek-v4-flash-0731` | $0.44 | $1.32 | 1,000,000 |
| `deepseek/deepseek-v4-pro-0423` | $1.74 | $3.48 | 1,000,000 |

## Ofox token pricing

Token prices for Ofox models on OfoxAI, in US dollars per 1 million tokens, as of 2026-12-11.

| Model | Input $/1M | Output $/1M | Context window |
|---|---|---|---|
| `ofox/deepseek-v4-pro` | $0.528 (list $1.32) | $1.584 (list $3.96) | 1,000,000 |
| `ofox/deepseek-v4.1-flash` | $0.12 (list $0.30) | $0.48 (list $1.20) | 1,000,000 |
| `ofox/glm-5.3` | $0.56 (list $1.40) | $1.76 (list $4.40) | 1,048,576 |
| `ofox/kimi-k3` | $1.50 (list $3.00) | $7.50 (list $15.00) | 1,048,576 |
| `ofox/kimi-k3.1-pro` | $1.40 (list $2.00) | $7.00 (list $10.00) | 1,048,576 |
