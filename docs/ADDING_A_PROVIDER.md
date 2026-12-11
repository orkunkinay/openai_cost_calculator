# Adding a provider

Adding a provider touches four places and usually no core code: a provider spec, a source
parser, its tests, and the generated data. The worked example below adds a hypothetical
provider `acme` whose pricing is published as JSON at `https://api.acme.example/v1/models`.
Steps 5-7 cover what to do when part of the provider's billing cannot be verified yet;
[Ofox Hosted](../audit/ofox/README.md) is the real worked example.

| You need | Where it lives |
| --- | --- |
| Provider identifier, aliases, identifier quirks, status | `ProviderSpec` in `providers/registry.py` |
| Model pricing definitions | generated `data/pricing/<id>.json`, from a parser in `sync/sources/<id>.py` |
| Usage-field mappings | nothing, if responses use an existing wire format (`usage.py`) |
| Pricing semantics | dimensions, conditions and `unpriced` in the price sets the parser emits |
| Source and verification metadata | the data file's `sources`/`verified_at`, plus an evidence register for unverified billing |
| Regression fixtures | `tests/fixtures/sources/`, `tests/test_sources_*.py`, `tests/test_pricing_regression.py` |

## 0. Research first

Before writing code, read the provider's **current official** pricing documentation and
answer:

* Is there a structured source (public API, JSON, Markdown rendition via `.md`/`llms.txt`)?
  Prefer it over HTML.
* Which dimensions does it bill? Map each to an existing dimension in
  `catalog/dimensions.py` (input, cached_input, cache_write, cache_write_1h, output,
  reasoning, audio/image variants, web_search, request).
* Which conditions? Service tiers (`service_tier`), regional/global endpoints (`region`),
  time-of-day periods (`period`), long-context thresholds (`min_input_tokens`), scheduled
  changes (`effective_from`/`effective_until`).
* What do model identifiers look like in API requests and responses, and how do they differ
  from the pricing page?
* Which usage wire format do responses use (OpenAI-compatible, Anthropic, Gemini, Bedrock
  Converse, something new)? Do the input counters *include* cached tokens? Get a real response
  body (the provider's docs or a published example) rather than assuming.
* Which surface states the rate actually **charged**? Read every official surface: pricing
  page, machine-readable docs (`llms.txt`), model pages, models API. They can disagree. Ofox's
  models API lists *list* prices, not the discounted Hosted rates it charges.
* Is any billed dimension's rate unpublished, contradicted or unconfirmed (cache reads, cache
  writes, tool calls)? Don't assume it equals the upstream developer's price. Mark it
  unpriced (step 5).

If the provider bills something no existing dimension or condition can represent, extend
the core deliberately (see step 5) — do not approximate.

## 1. Provider spec (`openai_cost_calculator/providers/registry.py`)

```python
ProviderSpec(
    id="acme",
    display_name="Acme AI",
    pricing_url="https://acme.example/pricing",
    aliases=("acme-ai",),
    # Only if needed:
    # strip_prefixes=("models/",),              # path prefixes in model strings
    # parse_model=parse_acme_model,             # identifier formats that imply conditions
    # default_regions=("global", "us"),         # region preference when the caller gives none
    # service_tier_aliases={"turbo": "priority"},
),
```

Most providers need nothing beyond `id`, `display_name` and `pricing_url`: dated snapshot
suffixes, `vendor/` namespaces and punctuation differences are handled generically.

## 2. Source parser (`openai_cost_calculator/sync/sources/acme.py`)

```python
from ...catalog.model import ModelPricing, Source
from ..base import Fetcher, SourceResult, get_json
from .common import per_token_to_per_million, present, price_set

URL = "https://api.acme.example/v1/models"
SOURCE = Source(id="acme-models-api", kind="official_api", url=URL, description="Acme public models API")


def parse(payload) -> SourceResult:
    result = SourceResult()
    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        result.issue("response has no 'data' list; the API format may have changed")
        return result
    for item in models:
        try:
            standard = {
                "input": per_token_to_per_million(item["price"]["input"]),
                "output": per_token_to_per_million(item["price"]["output"]),
            }
        except (KeyError, TypeError, ArithmeticError) as exc:
            result.issue(f"unparseable price: {exc}", item.get("id"))
            continue
        sets = present([price_set(standard)])
        if sets:
            result.add(ModelPricing(id=item["id"], prices=sets, source=SOURCE.id, vendor="acme", canonical_id=f"acme/{item['id']}"))
    return result


class AcmeSource:
    provider = "acme"
    source = SOURCE

    def fetch(self, fetcher: Fetcher) -> SourceResult:
        return parse(get_json(fetcher, URL))
```

Rules for parsers:

* **Never guess.** If a value, row or rule isn't understood, call `result.issue(...)`
  (with the model id when known) and skip it. Use `result.note(...)` only for input you
  handle conservatively on purpose.
* Store prices in USD per 1M tokens (per unit for `web_search`/`request`) as `Decimal`;
  convert from the source's unit explicitly.
* Emit one entry per row if convenient — duplicates are merged; emit `service_tier="standard"`
  implicitly (the default) and only non-standard tiers as conditions.
* Parse rule-bearing sentences (batch discounts, regional multipliers) and flag an issue if
  the sentence disappears, instead of hard-coding the multiplier.
* Keep any hand-maintained knowledge (aliases the page doesn't show) as a small documented
  table in the parser module.

Register it in `sync/sources/__init__.py` (`all_sources`).

## 3. Tests

1. Save the real page or API response to `tests/fixtures/sources/acme_models.json` (trim to
   a handful of models, preserving structure).
2. Add contract tests (see `tests/test_sources_api.py`): expected rates for a few models,
   every entry passes `validate_model`, and malformed inputs (missing keys, unexpected shape,
   unparseable values) produce issues rather than entries.
3. Add at least one end-to-end case to `tests/test_pricing_regression.py` with an amount
   computed by hand from the published price.
4. If the provider has identifier quirks, test `ProviderSpec.hints` in `tests/test_api.py`.

## 4. Generate the data

```bash
openai-cost-calculator pricing sync --provider acme --report-md report.md
openai-cost-calculator pricing cost acme some-model --input 1000 --output 100
pytest && ruff check . && mypy
```

The first run adds every model (official sources only). Commit the parser, tests and the
generated `openai_cost_calculator/data/pricing/acme.json` together. Add the provider to the
README table; the weekly workflow picks it up automatically.

## 5. Rates you cannot verify yet

If the provider bills a dimension whose rate you cannot establish, emit it as **unpriced**
instead of leaving it out:

```python
sets = present([price_set(rates, unpriced={"cached_input", "cache_write"})])
```

An unpriced dimension behaves differently from an absent one. An absent `cached_input` falls
back to the input rate. An unpriced one is never replaced, and usage that includes it raises
`UnpricedUsageError`. That error carries the exact subtotal of the priced dimensions and the
unpriced quantities, but never a total. It is also different from `0`, which means "free". Callers who know the rate their account is
billed at can still get a total with `rate_overrides`, which marks the result as built on their
rate. Do not put a rate in the catalog because one customer's account, or one historical
replay, showed it.

Keep the withheld set in one documented constant in the parser (see `PENDING_VERIFICATION` in
`sync/sources/ofox.py`). If the source publishes a figure you are withholding, report it with
`result.note(...)` so it appears in every sync report. Activating it later is a reviewed code
change, and the sync diff shows it as `unpriced [...] -> [...]`.

## 6. Shipping before billing is verified

A provider whose billing is not verified ships as **experimental**:

```python
ProviderSpec(
    id="acme",
    display_name="Acme AI",
    pricing_url="https://acme.example/pricing",
    status="experimental",
    status_note="Acme has not confirmed cache-read billing; see docs/providers/acme.md.",
)
```

Its data is validated, synced and tested like any other. Pricing calls raise
`ProviderNotEnabledError` until the caller opts in, with `enable_experimental_provider("acme")`
or `OPENAI_COST_CALCULATOR_EXPERIMENTAL_PROVIDERS=acme`. The provider is also left out of the
`list_providers()`, `list_models()` and `compare_costs()` defaults. Tests opt in explicitly.
Document the provider in `docs/providers/<id>.md`: status, models, usage, cached-token
accounting, limitations, and what would make it stable.

## 7. Validate against real billing

A published rate is not proof of what is billed. Before a provider becomes stable (or when it
publishes rates you could not check), follow [audit/ofox/METHODOLOGY.md](../audit/ofox/METHODOLOGY.md):

1. **Evidence register.** Create `audit/<id>/evidence.json`. Track each claim (model,
   dimension, value) through the levels `published`, `provider_confirmed`, `math_verified`
   and `billing_verified`, with dated sources. Add a test, like the one in
   `tests/test_ofox_billing_harness.py`, that checks the register against the catalog and
   enforces the activation rule.
2. **Reconcile real debits.** Use the provider-agnostic `scripts/billing_reconciliation.py`.
   It compares an estimate with a debit at the debit's display precision; for an incomplete
   estimate, it bounds the unknown rate and tests candidate rates. Write a small driver like
   `scripts/validate_ofox_billing.py`. Paid runs must be opt-in, send each request once,
   refuse to exceed an approved spend cap, measure cache hits instead of assuming them, and
   never write credentials or account balances.
3. **Promote.** When the evidence meets the activation rule, apply the withheld rates (step 5),
   set `status="stable"`, and update the register and documentation in the same change.

## 8. When the core needs to change

Extend the core only for a variation that cannot be represented otherwise, and add it in one
place:

* **New dimension** → `catalog/dimensions.py` (with a fallback only if that is genuinely how
  providers bill it) and the matching `Usage` field in `catalog/costing.py`; a test asserts
  the two stay in sync.
* **New condition key** → `CONDITION_KEYS` in `catalog/model.py`; decide whether its absence
  means "any value" or a specific default (`IMPLICIT_CONDITIONS`).
* **New usage wire format** → an extractor in `usage.py` and detection in `extract_usage`.
* **New provider behaviour** (e.g. a time-based rule) → a `ProviderSpec` hook, not a branch
  in the core.

Ofox Hosted needed no new hook, dimension or wire format. It speaks OpenAI's usage format,
and its `ofox/` ids never collide with its Standard route or with upstream names. It needed
only the two general mechanisms above: `unpriced` and `experimental`.
