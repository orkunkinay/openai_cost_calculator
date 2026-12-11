# Ofox Hosted (experimental)

[Ofox Hosted](https://ofox.ai/hosted) sells DeepSeek, Kimi and GLM models under `ofox/…` model
ids, at rates below each developer's direct price. Ofox's API is OpenAI-compatible
(`https://api.ofox.ai/v1`).

**Status: experimental, disabled by default.** The uncached-input and output rates are
published by Ofox, and Ofox confirmed them for `ofox/deepseek-v4.1-flash`. Ofox has **not**
confirmed how cached tokens are billed, and this project has not yet reconciled an estimate
with an Ofox debit of its own. So:

* the provider prices nothing until you opt in;
* any request with cached tokens raises `UnpricedUsageError` instead of returning a total.

The evidence behind each rate is tracked in [audit/ofox/](../../audit/ofox/README.md).

## Supported models

| Model id | Uncached input | Output | Cache read | Cache write | Web search |
| --- | ---: | ---: | --- | --- | --- |
| `ofox/deepseek-v4.1-flash` | $0.12 | $0.48 | unverified | unverified | n/a |
| `ofox/deepseek-v4-pro` | $0.528 | $1.584 | unverified | unverified | n/a |
| `ofox/glm-5.3` | $0.56 | $1.76 | unverified | unverified | unverified |
| `ofox/kimi-k3` | $1.50 | $7.50 | unverified | unverified | unverified |
| `ofox/kimi-k3.1-pro` | $1.40 | $7.00 | unverified | unverified | unverified |

The rates are USD per 1M tokens, as of 2026-12-11, from
[ofox.ai/llms-full.txt](https://ofox.ai/llms-full.txt) and cross-checked with
[ofox.ai/hosted](https://ofox.ai/hosted). The weekly pricing sync keeps them current.
`openai-cost-calculator pricing models ofox` lists them.

Only the Hosted route is covered. Ofox *Standard* ids (`deepseek/deepseek-v4.1-flash`,
`moonshotai/kimi-k3`, …) bill at different rates and are not resolved. Neither are bare
upstream names such as `deepseek-v4.1-flash`, which could mean either route. The provider id
is `ofox` (aliases `ofoxai`, `ofox-ai`, `ofox-hosted`).

## Usage

Opt in once per process:

```python
import openai_cost_calculator as occ

occ.enable_experimental_provider("ofox")
```

You can also set the environment variable `OPENAI_COST_CALCULATOR_EXPERIMENTAL_PROVIDERS=ofox`
(comma-separated for several providers); it works for the CLI too. Without opting in, every
pricing call for `ofox` raises `ProviderNotEnabledError` with these instructions, and `ofox`
is left out of `list_providers()`, `list_models()` and `compare_costs()`.

Price token counts:

```python
cost = occ.calculate_cost("ofox", "ofox/deepseek-v4.1-flash", input_tokens=10_000, output_tokens=1_000)
cost.total          # Decimal('0.00168'): 10,000 x $0.12/M + 1,000 x $0.48/M
cost.by_dimension() # {'input': Decimal('0.00120'), 'output': Decimal('0.00048')}
cost.assumptions    # ("Ofox Hosted (OfoxAI) is an experimental provider: ...",)
```

Price a response from the OpenAI SDK pointed at Ofox:

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.ofox.ai/v1", api_key=os.environ["OFOX_API_KEY"])
response = client.chat.completions.create(model="ofox/deepseek-v4.1-flash", messages=[...])

try:
    cost = occ.estimate_response_cost(response, provider="ofox")
    print(cost.total)
except occ.UnpricedUsageError as incomplete:
    # The request hit the prompt cache, and Ofox's cache-read rate is unverified.
    print(f"at least ${incomplete.known_subtotal}, plus {incomplete.unpriced} at an unverified rate")
```

From the command line:

```sh
OPENAI_COST_CALCULATOR_EXPERIMENTAL_PROVIDERS=ofox \
  openai-cost-calculator pricing cost ofox ofox/deepseek-v4.1-flash --input 10000 --output 1000
```

## Cached-token accounting

Ofox returns OpenAI-style usage. `prompt_tokens` **includes**
`prompt_tokens_details.cached_tokens`, and `completion_tokens` includes
`completion_tokens_details.reasoning_tokens`. The library splits these into disjoint buckets,
so no token is charged twice:

| Bucket | From the response | Rate |
| --- | --- | --- |
| uncached input | `prompt_tokens - cached_tokens` | $0.12/M |
| cache read | `cached_tokens` | **unverified, so no total is returned** |
| output | `completion_tokens - reasoning_tokens` | $0.48/M |
| reasoning | `reasoning_tokens` | output rate (as Ofox bills it) |

For 10,000 input tokens with 8,000 cached and 1,000 output tokens, the library prices
2,000 uncached tokens ($0.00024) and 1,000 output tokens ($0.00048). It then raises
`UnpricedUsageError` with `known_subtotal == Decimal("0.00072")` and
`unpriced == {"cached_input": 8000}`. The true cost is `$0.00072 + 0.008 × r`, where `r` is
the cache-read rate in USD per 1M tokens.

The library never fills in `r`:

* It does not treat cached tokens as free.
* It does not charge them at the uncached rate. That is the library's usual fallback for
  providers without cache pricing, and it is turned off here.
* It does not borrow DeepSeek's direct cache price.
* It does not use the $0.0024/M figure that some Ofox pages publish: Ofox has not confirmed
  that it applies, and other official Ofox pages contradict it (see
  [audit/ofox/PRICING_SOURCES.md](../../audit/ofox/PRICING_SOURCES.md)).

Cache writes and web-search calls are also unverified. Usage that includes them raises the
same error.

## Known limitations

* Requests with cached tokens cannot be priced until Ofox confirms cache billing.
* Ofox says requests are billed "at the rates shown in your Ofox account when you make the
  call". Account-specific rates, promotions and taxes are not modelled.
* Ofox's caching is best-effort. An identical prefix does not guarantee a cache hit, so the
  same request can cost different amounts on different runs.
* `https://api.ofox.ai/v1/models` publishes *list* prices for `ofox/` models, not the Hosted
  rates. Do not price Hosted traffic from it.
* Responses from the Anthropic-compatible (`/anthropic`) and Gemini-compatible endpoints use
  those protocols' usage formats. The library detects them, but they have not been observed
  for `ofox/` models.

## Activation

Ofox becomes a default (stable) provider once two things hold. Ofox must confirm cache-read
and cache-write billing. And a live run of `scripts/validate_ofox_billing.py` must reconcile
with Ofox's Activity debits. The steps are in
[audit/ofox/METHODOLOGY.md](../../audit/ofox/METHODOLOGY.md#activation), and a test fails if
the provider is enabled by default without the required evidence.
