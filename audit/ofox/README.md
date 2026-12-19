# Ofox Hosted billing audit

Status on 2026-12-11: **experimental**. Uncached input and output rates are published by Ofox
and confirmed by Ofox for `ofox/deepseek-v4.1-flash`. For cache reads, Ofox confirmed one
historical rate: $0.0024/M on the production Flash route on 2026-12-11. Ofox bills at the
rate shown in the account at call time. Cache-read rates are therefore not applied by default,
and cache writes are unverified. The library refuses to total a request with cached tokens
unless the caller supplies a rate with `rate_overrides`. No estimate has yet been compared with
a debit observed by this project, and no funded key is available to do so.

| File | What it is |
| --- | --- |
| [METHODOLOGY.md](METHODOLOGY.md) | Evidence levels, how a provider is validated, and the rule for enabling Ofox by default |
| [PRICING_SOURCES.md](PRICING_SOURCES.md) | Every source consulted, what it says, and where sources disagree |
| [evidence.json](evidence.json) | Machine-readable register of each pricing claim and its evidence; CI checks it against the catalog |
| [fixtures/](fixtures/) | Trimmed snapshot of the public models API (list prices) |
| [results/](results/) | Reconciliation reports; raw `live-*` output is git-ignored until reviewed |

The harness is `scripts/validate_ofox_billing.py`. It uses the provider-agnostic
`scripts/billing_reconciliation.py`, and `tests/test_ofox_billing_harness.py` tests it offline.

## Run offline (no account, no spend)

```sh
python -m pip install -r requirements-dev.txt -e '.[proxy]'
python -m pytest -q tests/test_ofox.py tests/test_sources_ofox.py tests/test_ofox_billing_harness.py

# Reproduce the reconciliation of Ofox's own published ledger (results/published-ledger-2026-12-11.md)
python scripts/validate_ofox_billing.py reconcile --published-ledger tests/fixtures/ofox/published_ledger_2026-12-11.json

# Show exactly what a live run would send and its worst-case cost
python scripts/validate_ofox_billing.py plan
```

## Run live (paid, opt-in)

Requirements:

1. **An Ofox account with credit and a dedicated API key.** Balance deltas are only meaningful
   if no other traffic uses the account during the run. A separate account is best. A key with a
   spending limit set in the console is the minimum.
2. **An approved spend cap.** The default run is 4 requests (one warm-up and three that reuse a
   ~6,000-token prefix) with a worst case of about **$0.009**. The script refuses to start if
   the worst case exceeds `--approve-spend-usd`.
3. **Access to the console Activity page.** Ofox shows per-request charges there to 8 decimal
   places. `GET /v1/user/balance` documents only 4 decimals. That is enough for aggregate checks
   of larger runs, but not for single requests.

```sh
export OFOX_API_KEY=...      # never commit it; the script never writes it
python scripts/validate_ofox_billing.py run --approve-spend-usd 0.01 --out audit/ofox/results/live-$(date +%Y%m%d).json
```

The run sends each request **once** and never retries a paid request automatically. It
records, per request:

* the requested and returned model id;
* the HTTP status, finish reason and request id;
* the raw `usage` block;
* whether `prompt_tokens_details.cached_tokens > 0`, which is the test for an actual cache hit;
* the change in the account's cumulative `used`.

Absolute balances are never written. An identical prefix does not guarantee a hit: the report
counts hits, and a run without one says that cached billing was not exercised. In that case,
run again within the 5-10 minute cache TTL, or with a larger `--prefix-tokens`.

Then copy the matching rows from the console Activity page into a CSV and reconcile:

```csv
model,uncached_input,cache_read,output,actual_usd
ofox/deepseek-v4.1-flash,6012,0,64,0.00075216
```

```sh
python scripts/validate_ofox_billing.py reconcile --results audit/ofox/results/live-YYYYMMDD.json \
    --activity-csv activity.csv --json audit/ofox/results/live-YYYYMMDD-report.json
```

Verdicts:

* `match`: the exact estimate lies within the debit's display precision.
* `discrepancy`: it does not. The exit status is 1, and the report lists likely causes.
* `implied_rate`: the request had cached tokens, so there is no exact estimate. The debit bounds
  the cache-read rate, and each candidate rate is marked consistent or ruled out. The
  candidates are the published-but-unconfirmed rate, zero, the uncached rate and the
  models-API list price.
* `inconclusive`: the debit is too coarse, or several unverified dimensions share one debit.

Review the report before committing anything. Commit only token counts, model ids, request
ids and debit amounts for the test requests; never credentials or account balances. Then
update `evidence.json` as described in [METHODOLOGY.md](METHODOLOGY.md#activation).
