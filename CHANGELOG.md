# Changelog

## 1.4.0 (unreleased)

### Added

- **Automatic setup and self-repair** (`occ ensure`): the first `occ` command installs the cost status
  line into every detected agent (an existing Claude status line is chained, never replaced; a
  conflicting Codex setting is left alone). A Claude Code `SessionStart` hook, installed with it, then
  re-applies the status line after an agent update rewrites its config, repairs stale paths, refreshes
  the skill, and installs Codex support once Codex is new enough. `occ uninstall` is respected until an
  explicit `occ install`; `OCC_NO_AUTO_SETUP=1` turns it all off. pip cannot run code on install, so
  setup happens on first use.
- **`occ` Agent Skill** (`skills/occ`, packaged in the wheel): a thin skill over deterministic CLI
  operations: `occ setup`, `verify`, `doctor --fix`, `task`, `range`, `explain`, `skill install` and
  `export --out`. Installs via `npx skills add`, a Claude Code plugin marketplace, or `occ skill install`.
  `occ clear` now requires the caller's exact session (or `--session`/`--all`) instead of guessing.
  See `docs/SKILL.md`.
- **`occ`**: passive cost observability for Claude Code and Codex. A status line (Claude Code
  `statusLine`; Codex MCP status-line provider) with compact/standard/detailed modes, non-destructive
  clear windows, budgets, history, export, custom rates, `occ doctor` and an optional dashboard. Usage
  is read from the agents' logs, deduplicated, priced with `calculate_cost` and stored with the rates
  applied. See `docs/OBSERVABILITY.md`.
- **Ofox Hosted** (`provider="ofox"`) as an **experimental, opt-in** provider. It covers the
  five `ofox/…` Hosted models, priced from OfoxAI's machine-readable documentation and
  synced weekly. Uncached input and output are priced. Cache reads, cache writes and web
  search are unverified, so requests that include them raise `UnpricedUsageError`. See
  `docs/providers/ofox.md`.
- `PriceSet.unpriced`: a rate known to be billed but not verified. It is distinct from an
  explicit `0` and from an absent rate, and it never falls back to another rate. Usage that
  includes one raises `UnpricedUsageError` (a `MissingRateError`), which carries the exact
  subtotal of the priced dimensions and the unpriced quantities, never a total.
- Experimental providers: `ProviderSpec(status="experimental", status_note=...)`,
  `enable_experimental_provider()` / `disable_experimental_provider()`, the
  `OPENAI_COST_CALCULATOR_EXPERIMENTAL_PROVIDERS` environment variable and
  `ProviderNotEnabledError`. `list_providers(include_experimental=True)` lists them all.
  Every `Cost` from an experimental provider carries its status note in `assumptions`.
- `rate_overrides` and `rate_source` on `calculate_cost` and `estimate_response_cost`, and
  `--rate DIMENSION=USD` / `--rate-source` on `pricing cost`: price a call with your account's
  own rates (negotiated, account-specific, or a rate the catalog lists as unverified).
  Overridden line items are marked `rate_origin="override"`, and `Cost.rate_overrides`,
  `Cost.rate_source` and `assumptions` record what was replaced.
- Ofox's confirmed 2026-12-11 replay of `ofox/deepseek-v4.1-flash` is a dated regression
  fixture. It reproduces Ofox's published debits exactly; the cache-read rate stays unpriced
  in the catalog because Ofox bills at the account's rate at call time.
- Billing validation tooling: `scripts/billing_reconciliation.py` (provider-agnostic) and
  `scripts/validate_ofox_billing.py`, plus an evidence register and methodology under
  `audit/ofox/`.

### Changed

- `list_models()` and `compare_costs()` without an explicit provider list skip experimental
  providers that are not enabled. Stable providers are unaffected.
- `MissingRateError` messages name the location as `<model> on <provider>`.
- `pricing cost` shows the exact total next to the 8-decimal display when they differ.
- Pricing sync reports list unpriced dimensions for new models, and diffs show changes to
  them.

### Fixed

- `data/gpt_pricing_data.csv` now carries the Gemini 4 Argon prices scheduled from
  2026-12-01. Legacy clients were pricing it at the previous rates.

## 1.3.1

### Fixed

- Streaming: usage is no longer lost when a stream ends with chunks that carry no usage
  (#40, thanks @GreedyC).
- Pricing sync parsers, updated for upstream page changes:
  - OpenAI: Flex prices nested under the Batch section, the "Fast" (formerly Priority) and
    new Ultrafast tiers, and the renamed "30m write" cache-write columns.
  - Anthropic: prompt-length price tiers and prices written with a "USD" suffix.
  - Amazon Bedrock: long-context meters are priced as a separate tier instead of overwriting
    the base price.
  - DeepSeek: fetch the pricing page that the CDN serves correctly.
  - Vertex AI: dated prices written as "(Starting <date>)".
  - Gemini API: per-10s audio equivalents and caching remarks no longer block a model.
  - Mistral: license badges are no longer read as model names.
  - Compact Markdown table separators are accepted.

### Changed

- Pricing data refreshed from official sources. New models include gpt-6.1-sol,
  gpt-6.1-terra, gemini-4-argon, gemini-er-2.0 and the Gemini 3.8 TTS models; the Ultrafast
  tier is priced as `service_tier="ultrafast"`.
- Deprecated Gemini ids that route to a successor (`gemini-3.5-flash`, `gemini-3.7-flash`)
  are aliases of that successor and priced as it.
- The pricing sync folds a removed model into another when it reappears as that model's
  alias.

## 1.3.0

### Added

- Provider-agnostic API: `calculate_cost`, `estimate_response_cost`, `compare_costs`,
  `get_model_pricing`, `list_models`, `list_providers`, `extract_usage`, with an itemized
  `Cost` that records the conditions applied, any assumptions, and the price's source URL and
  verification date.
- Bundled pricing catalog for 13 billing providers: OpenAI, Anthropic, Gemini API, Vertex AI,
  Azure OpenAI, Amazon Bedrock, OpenRouter, DeepSeek, Together AI, Groq, Fireworks AI,
  DeepInfra and Mistral.
- Pricing dimensions for cache writes (5-minute and 1-hour), cached input, audio, image,
  reasoning, web search and per-request fees; conditions for service tier, region and
  time-of-day period; long-context tiers; effective-date windows.
- Usage extraction for OpenAI Chat/Responses, DeepSeek, Anthropic Messages, Gemini and Bedrock
  Converse payloads.
- `openai-cost-calculator pricing` commands: `cost`, `models`, `providers`, `sync`, `stale`,
  `export-legacy`.
- Automated, fail-closed pricing sync from official sources with Markdown/JSON reports, a
  weekly GitHub Actions workflow, and lint/type-check CI gates.

### Changed

- `data/gpt_pricing_data.csv` is generated from the catalog (format unchanged).
- The legacy loader falls back to the last good copy, then the bundled catalog, when the CSV
  cannot be downloaded.
- Anthropic proxy pricing and `seed_anthropic_pricing` read the catalog; prices now match
  Anthropic's published pricing.
- `pyproject.toml` is the single packaging definition; the package ships `py.typed`.

### Removed

- `scripts/check_pricing.py`, superseded by `openai-cost-calculator pricing sync`.
