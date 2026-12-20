# Methodology: validating a provider's pricing

This is the procedure used for Ofox Hosted. It applies to any provider whose billing has not been
validated yet.

## Evidence levels

Each pricing claim (one rate, for one model and one dimension) is tracked separately in
[evidence.json](evidence.json). It records which of these levels the claim has reached:

| Level | Meaning | Ofox example |
| --- | --- | --- |
| `published` | Stated in an official page, document or API | $0.12/M input on ofox.ai/hosted |
| `provider_confirmed` | Confirmed directly by the provider as the rate that currently applies | Ofox's correspondence about `ofox/deepseek-v4.1-flash` input and output |
| `provider_confirmed_historical` | Confirmed by the provider as the rate a stated route showed on a stated date; says nothing about other accounts, dates or models, and does not count toward activation | $0.0024/M cache read on the Flash production route, 2026-12-11 |
| `math_verified` | A deterministic test reproduces a hand calculation from the rate | `tests/test_ofox.py::test_a_uncached_request` |
| `provider_published_billing` | A debit the provider itself published | Ofox's blog ledger, 2026-12-11 |
| `billing_verified` | An estimate from this library matched a debit **this project observed**, within the debit's display precision | none yet |

The levels answer different questions and do not substitute for one another:

* A published rate can be the wrong rate. Ofox's models API publishes list prices that Ofox
  Hosted does not charge.
* A confirmed rate can still be billed differently, for example with a minimum, rounding,
  or an account-specific rate. A rate confirmed for one date and route is history, not a
  price list. Ofox's Hosted page says requests are billed "at the rates
  shown in your Ofox account".
* A provider's own published debit is strong corroboration, but it was not observed
  independently.

## In the library

* **Unknown is not zero, and it is not "missing".** A dimension the provider bills at an
  unverified rate is listed under `unpriced` in its price set. Usage that includes it raises
  `UnpricedUsageError`, which carries the exact subtotal of the priced dimensions and the
  unpriced quantities. No total is ever returned. A missing rate, by contrast, may fall back
  (for example, cache writes to the input rate) only where that is how providers bill.
* **Experimental providers price nothing by default.** `ProviderSpec(status="experimental",
  status_note=...)` keeps the provider's data in the catalog, where it is validated, synced and
  tested. Pricing calls raise `ProviderNotEnabledError` until the caller opts in.
* **Withheld rates stay visible.** The source parser emits withheld dimensions as unpriced. It
  reports the published figure as a note in every sync report, so a published change still
  shows up for review.

## Procedure

1. **Research.** Read every official surface: pricing page, machine-readable docs, model
   pages, models API, caching and billing docs. Record each in `PRICING_SOURCES.md` with its
   retrieval date and hash, and record where the surfaces disagree.
2. **Choose the source of truth** for automated sync. Use the surface that states the *charged*
   rate and has a stable, machine-readable layout. Cross-check it against a second surface
   inside the parser, and fail closed when they disagree.
3. **Apply only what is safe.** A rate enters `rates` only if the surfaces agree on it and
   nothing official contradicts it. Everything else goes to `unpriced`.
4. **Regression tests.** Pin hand-computed cases, including every incomplete case, and the
   edge cases: zero tokens, cached tokens above the total, invalid counts, identifiers that
   must *not* resolve. Pin them against the bundled catalog and against fixtures.
5. **Reconcile with real debits.** Use `scripts/validate_ofox_billing.py`, or a provider-specific
   driver over `scripts/billing_reconciliation.py`:
   * use a dedicated key, a spend cap and single-attempt requests;
   * measure cache hits instead of assuming them;
   * compare at the debit's display precision; for incomplete estimates, solve for the
     interval of the unknown rate and test candidate rates against it.
6. **Ask the provider** about every discrepancy and every unpriced dimension. Record the
   answers as `provider_confirmed`, or as `provider_confirmed_historical` when they cover only
   one date or route. For Ofox, send each discrepancy with the model ID, date, token counts by
   unit and the displayed amount. Never send customer details or keys. The `reconcile`
   report's rows contain exactly these fields.

## Activation

`evidence.json` → `activation` states the rule. `tests/test_ofox_billing_harness.py` fails if
Ofox becomes a default provider without meeting it. For Ofox: input, output and cache-read for
`ofox/deepseek-v4.1-flash` must each be applied in the catalog **and** have both
`provider_confirmed` and `billing_verified` evidence.

Once Ofox confirms the cache-read billing and a live run reconciles:

1. In `openai_cost_calculator/sync/sources/ofox.py`, remove `cached_input` from
   `PENDING_VERIFICATION`. Also remove `cache_write` if Ofox confirms that cache writes are not
   billed separately, or add its rate if they are.
2. Regenerate the data. The diff must show only `cached_input (none) -> <rate>` and the
   `unpriced` change:
   `openai-cost-calculator pricing sync --provider ofox --report-md report.md`.
3. In `evidence.json`, set `applied: true` on the claims and add the `provider_confirmed` and
   `billing_verified` entries, with dates and the `results/` file that shows the match.
4. In `openai_cost_calculator/providers/registry.py`, change the Ofox spec from
   `status="experimental"` to `status="stable"` and delete `status_note`.
5. Update `tests/test_ofox.py`: Test B becomes an exact total. Also update
   `test_cached_billing_is_still_pending`, `test_stable_providers_and_defaults_are_unchanged`,
   the README provider table and `docs/providers/ofox.md`. Then run the full suite.
