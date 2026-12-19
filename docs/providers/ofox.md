# Ofox Hosted (experimental)

[Ofox Hosted](https://ofox.ai/hosted) sells DeepSeek, Kimi and GLM models under `ofox/…` model
ids, at rates below each developer's direct price. Ofox's API is OpenAI-compatible
(`https://api.ofox.ai/v1`).

**Status: experimental, disabled by default.** Ofox bills each request at the rate shown in
the account at call time. The catalog holds Ofox's *published* rates as a reference:

* Uncached input and output are published by Ofox, and Ofox confirmed them for
  `ofox/deepseek-v4.1-flash`.
* For cache reads, Ofox confirmed one *historical* rate only: the production
  `ofox/deepseek-v4.1-flash` route showed $0.0024/M on 2026-12-11, for a published replay.
* The other cache-read rates, cache writes, web-search fees, minimum charges and the billing
  rounding rule are not verified.
* This project has not yet reconciled an estimate with a debit it observed itself.

So:

* the provider prices nothing until you opt in;
* any request with cached tokens raises `UnpricedUsageError` instead of returning a total,
  unless you supply the rate your account shows (see [Your account's rates](#your-accounts-rates)).

The evidence behind each rate is tracked in [audit/ofox/](../../audit/ofox/README.md).

## Supported models

| Model id | Uncached input | Output | Cache read | Cache write | Web search |
| --- | ---: | ---: | --- | --- | --- |
| `ofox/deepseek-v4.1-flash` | $0.12 | $0.48 | unverified | unverified | n/a |
| `ofox/deepseek-v4-pro` | $0.528 | $1.584 | unverified | unverified | n/a |
| `ofox/glm-5.3` | $0.56 | $1.76 | unverified | unverified | unverified |
| `ofox/kimi-k3` | $1.50 | $7.50 | unverified | unverified | unverified |
| `ofox/kimi-k3.1-pro` | $1.40 | $7.00 | unverified | unverified | unverified |

The rates are USD per 1M tokens. **Source:** [ofox.ai/llms-full.txt](https://ofox.ai/llms-full.txt),
**retrieved 2026-12-11**. The file itself dates its prices "as of 2026-12-11". The parser also
cross-checks the rates against [ofox.ai/hosted](https://ofox.ai/hosted), but that page is not
the source. Every `Cost` carries the source as `source_url` and the retrieval date as
`verified_at`. Ofox has no canonical Hosted price feed, so the weekly pricing sync re-reads
this file and updates both fields. `openai-cost-calculator pricing models ofox` lists the
models.

Report a discrepancy between a debit and these rates to Ofox with the model ID, date, token
counts by unit and the displayed amount. Never include customer details or keys.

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
cost.by_dimension() # {'input': Decimal('0.0012'), 'output': Decimal('0.00048')}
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

## Your account's rates

Ofox bills at the rates shown in your account when you make the call. If your account shows a
rate, for a dimension the catalog marks unverified or one that differs from the published
reference, pass it with `rate_overrides`. Rates are in USD per 1M tokens (per call for web
search):

```python
cost = occ.calculate_cost(
    "ofox", "ofox/deepseek-v4.1-flash",
    input_tokens=19, cached_input_tokens=384, output_tokens=2_088,
    rate_overrides={"cached_input": "0.0024"},
    rate_source="Ofox account, 2026-12-11",
)
cost.total        # Decimal('0.0010054416')
cost.rounded(8)   # Decimal('0.00100544'), as Ofox's Activity page displays it
[(i.dimension, i.rate_origin) for i in cost.items]
# [('input', 'catalog'), ('cached_input', 'override'), ('output', 'catalog')]
cost.assumptions[0]
# 'cached_input priced at 0.0024 per 1M tokens from Ofox account, 2026-12-11 (catalog rate unverified)'
```

On the command line, use `--rate cached_input=0.0024 --rate-source "Ofox account, 2026-12-11"`.
The override applies to that call only. Every overridden line is marked, and the `Cost`
records the rate and its source, so a total built on your rates is never mistaken for a
catalog price. The mechanism is not specific to Ofox: any provider's rate can be overridden
the same way.

## Cached-token accounting

Ofox returns OpenAI-style usage. `prompt_tokens` **includes**
`prompt_tokens_details.cached_tokens`, and `completion_tokens` includes
`completion_tokens_details.reasoning_tokens`. The library splits these into disjoint buckets,
so no token is charged twice:

| Bucket | From the response | Rate |
| --- | --- | --- |
| uncached input | `prompt_tokens - cached_tokens` | $0.12/M |
| cache read | `cached_tokens` | **unverified: no total unless you supply your account's rate** |
| output | `completion_tokens - reasoning_tokens` | $0.48/M |
| reasoning | `reasoning_tokens` | output rate (as Ofox bills it) |

For 10,000 input tokens with 8,000 cached and 1,000 output tokens, the library prices
2,000 uncached tokens ($0.00024) and 1,000 output tokens ($0.00048). It then raises
`UnpricedUsageError` with `known_subtotal == Decimal("0.00072")` and
`unpriced == {"cached_input": 8000}`. The true cost is `$0.00072 + 0.008 × r`, where `r` is
the cache-read rate in USD per 1M tokens.

The library never fills in `r` by itself:

* It does not treat cached tokens as free.
* It does not charge them at the uncached rate. That is the library's usual fallback for
  providers without cache pricing, and it is turned off here.
* It does not borrow DeepSeek's direct cache price.
* It does not apply the $0.0024/M figure by default. Ofox confirmed that rate only for
  `ofox/deepseek-v4.1-flash` on 2026-12-11, and Ofox bills at the rate the account shows at
  call time. If your account shows it, pass it with `rate_overrides`.

`tests/test_ofox_confirmed_replay.py` reproduces Ofox's confirmed 2026-12-11 replay this way:
19 uncached, 384 cached and 2,088 output tokens at 0.12 / 0.0024 / 0.48 give exactly
$0.0010054416. That rounds to the $0.00100544 shown on Ofox's Activity page.

Cache writes and web-search calls are also unverified. Usage that includes them raises the
same error, and `rate_overrides` can supply them in the same way.

## Known limitations

* Requests with cached tokens, cache writes or web search have no total unless you supply the
  rate with `rate_overrides`.
* The catalog holds published reference rates. Ofox bills "at the rates shown in your Ofox
  account when you make the call", so pass your account's rates when they differ. Promotions
  and taxes are not modelled.
* No minimum charge and no rounding is applied: Ofox has not published a minimum or its
  rounding rule. `Cost.total` is exact, and `Cost.rounded(8)` only matches the Activity
  page's display.
* Ofox's caching is best-effort. An identical prefix does not guarantee a cache hit, so the
  same request can cost different amounts on different runs.
* `https://api.ofox.ai/v1/models` publishes *list* prices for `ofox/` models, not the Hosted
  rates. Do not price Hosted traffic from it.
* Responses from the Anthropic-compatible (`/anthropic`) and Gemini-compatible endpoints use
  those protocols' usage formats. The library detects them, but they have not been observed
  for `ofox/` models.

## Activation

Ofox becomes a default (stable) provider once two things hold. Ofox must confirm the
cache-read and cache-write billing that currently applies; a historical confirmation for one
replay does not count. And a live run of `scripts/validate_ofox_billing.py` must reconcile
with Ofox's Activity debits. The steps are in
[audit/ofox/METHODOLOGY.md](../../audit/ofox/METHODOLOGY.md#activation), and a test fails if
the provider is enabled by default without the required evidence.
