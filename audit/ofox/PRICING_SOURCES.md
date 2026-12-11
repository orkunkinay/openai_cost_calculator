# Ofox Hosted pricing sources

All sources were retrieved on 2026-12-11. The structured form, with SHA-256 hashes, is in
[evidence.json](evidence.json).

## Rates (USD per 1M tokens unless stated)

| Model | Uncached input | Output | Cache read (published, **not applied**) | Web search (published, **not applied**) | List price (input / output / cache read) |
| --- | ---: | ---: | ---: | ---: | --- |
| `ofox/deepseek-v4.1-flash` | **0.12** | **0.48** | 0.0024 | n/a | 0.30 / 1.20 / 0.006 |
| `ofox/deepseek-v4-pro` | **0.528** | **1.584** | 0.0176 | n/a | 1.32 / 3.96 / 0.044 |
| `ofox/glm-5.3` | **0.56** | **1.76** | 0.104 | $0.01 per request | 1.40 / 4.40 / 0.26 |
| `ofox/kimi-k3` | **1.50** | **7.50** | 0.15 | $0.005 per request | 3.00 / 15.00 / 0.30 |
| `ofox/kimi-k3.1-pro` | **1.40** | **7.00** | 0.14 | $0.005 per request | 2.00 / 10.00 / 0.20 |

Bold rates are applied in the catalog. Cache writes are not published for any `ofox/` model
and are unpriced. For `ofox/deepseek-v4.1-flash`, Ofox confirmed uncached input and output
directly. On 2026-12-11 Ofox also confirmed, *historically*, that the production route showed a
cache-read rate of $0.0024/M on that date for its published replay. Ofox stated that the
applicable rate is the one shown in the account at call time. It has not verified the other
models' cache rates, cache writes, web-search fees, minimum charges or the rounding rule. The
cache-read rate therefore stays unpriced in the catalog, and callers can supply their account's
rate with `rate_overrides`.

## Sources

| Source | What it says | Used for |
| --- | --- | --- |
| [ofox.ai/hosted](https://ofox.ai/hosted) | Uncached input and output for five models. "No cache, tool calls or taxes included." "Requests are billed at the rates shown in your Ofox account when you make the call." | Hand check of the applied rates; reason cache and tool rates are withheld |
| [ofox.ai/llms-full.txt](https://ofox.ai/llms-full.txt) | Per model: "Pricing (as of 2026-12-11): Input $0.12 per 1M tokens (list price $0.30); …; Cache read $0.0024 …". Pricing tables say "Prices shown are the rate actually charged." | **Sync source** (`sync/sources/ofox.py`) |
| [Model page](https://ofox.ai/models/ofox/deepseek-v4.1-flash) | Input $0.12, output $0.48, cache read $0.0024 | Corroboration |
| [api.ofox.ai/v1/models](https://api.ofox.ai/v1/models) | `pricing` for `ofox/` models is the **list** price (0.30 / 1.20 / 0.006 for Flash) | Not used for pricing; see the discrepancy below |
| [Prompt caching guide](https://ofox.ai/docs/develop/advanced/prompt-caching) | Cache is best-effort, TTL 5-10 minutes. Says both "cached tokens are not charged again" and "billed at the lower cache read price". "Some models also charge a separate cache write price." | Why cache semantics need confirmation |
| [Hosted ledger blog post](https://ofox.ai/blog/deepseek-v4-1-flash-hosted-ledger/) and [bundle](https://assets.ofox.ai/blog/hosted-deepseek-flash-ledger.9a07bc5e.zip) | Two real requests with usage and Activity debits, reconciled by Ofox at 0.12 / 0.0024 / 0.48 | Wire-format fixture and the `provider_published_billing` reconciliation |
| [Balance API](https://ofox.ai/docs/api/openapi/balance) | `GET /v1/user/balance` → cumulative `used`. The example shows 4 decimals | Harness balance deltas |
| [OpenAI-compatible chat docs](https://ofox.ai/docs/api/openai/chat-completions) | Responses echo the namespaced model id; OpenAI-style `usage` | Usage extraction |

## Wire format (observed in Ofox's published bundle)

```json
{"model": "ofox/deepseek-v4.1-flash",
 "usage": {"prompt_tokens": 403, "completion_tokens": 2088,
           "prompt_tokens_details": {"cached_tokens": 384},
           "completion_tokens_details": {"reasoning_tokens": 1997}}}
```

* `prompt_tokens` **includes** cached tokens (19 uncached + 384 cached = 403).
* `completion_tokens` includes reasoning tokens, which are billed as output.
* No cache-write field appears.

This is the OpenAI chat-completions convention, so the library's existing extractor handles
it unchanged.

## Discrepancies

1. **Models API vs Hosted rates.** The API's `pricing` for `ofox/deepseek-v4.1-flash` is
   0.30 / 1.20 / 0.006. Those are the list prices, equal to DeepSeek's direct peak rates. Any
   tool that reads the models API would overstate Hosted costs by 2.5x.
2. **Cache-read rate.** Three Ofox surfaces publish $0.0024/M: the model page,
   `llms-full.txt` and the blog ledger. The Hosted page excludes cache, the caching guide
   says cached tokens are not charged again. Ofox's published debit for 384 cached tokens
   implies a rate in [0.002383, 0.002409] per 1M
   ([results/published-ledger-2026-12-11.md](results/published-ledger-2026-12-11.md)). That
   interval is consistent with $0.0024 and rules out zero, the uncached rate and the list
   price. Ofox then confirmed $0.0024 for that route and date (correspondence, 2026-12-11),
   and the replay reproduces exactly: $0.0010054416, displayed as $0.00100544. That is a
   confirmed *historical* rate. Ofox bills at the account's rate at call time, and no
   independent live debit has been observed, so the rate is still not applied by default.
3. **Effective dates.** The Hosted page footer says it was last updated 2026-08-24, while
   `llms-full.txt` states prices "as of 2026-12-11" and calls them "launch offers". Rates may
   change without notice; the weekly sync will report any change for review.
