# What the numbers mean

| Marker / field | Meaning |
|---|---|
| `$1.23`, `basis: api_estimate` | estimated API charge (API-key billing) |
| `~$1.23`, `basis: api_equivalent` | subscription usage priced at API rates; not an amount billed |
| `$1.23+`, `complete: false`, `unpriced_requests > 0` | lower bound: some requests have no price |
| `N interrupted`, `unanswered_requests` | requests sent that never reported usage; lower bound |
| `n/a` | nothing could be priced; unavailable, not zero |
| `custom_provider` | gateway/non-first-party provider; priced from catalog or `occ rate` |

| Operation | Effect | Deletes data |
|---|---|---|
| `occ clear` | new display window for this session (`--all`, `--undo`) | no |
| new session | started by the agent itself | no |
| `occ checkpoint` / `occ task` | a reading between two moments | no |
| `occ purge --yes` | permanently deletes recorded usage | **yes** |

Prices are stored with every request (rate, source URL, verification date); catalog updates never rewrite history.
Accuracy is estimated, not an invoice: credits, discounts and rounding are invisible to passive collection.
