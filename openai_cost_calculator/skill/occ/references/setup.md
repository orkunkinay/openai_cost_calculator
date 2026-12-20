# Setup playbook

`occ setup --json` is read-only: it detects OS, agents, versions, billing basis, providers, telemetry and existing
configuration, and returns a `plan`. `occ setup --apply` executes it, reads recent history (idempotent: every request has a
stable identity, so reruns never double-count) and runs `occ verify` (no paid calls). Run it twice safely.

## Plan actions
| `do` | Meaning | What you do |
|---|---|---|
| `install` | nothing conflicting | apply |
| `nothing` | already installed | nothing |
| `needs-decision` | the user already has another status line/provider | ask: keep both (`--chain`, Claude Code only), replace (`--replace`, restorable), or skip |
| `blocked` | an existing config file is invalid | tell the user the path; do not edit it |
| `skip` | unsupported (e.g. Codex < 0.171 has no custom status line) | say so; usage is still recorded, `occ status` works |

## Mechanism choice
`passive` (read the agents' own logs) is always preferred. The proxy (`openai-cost-calculator proxy`) is only for traffic that
leaves no usable log; never start it or change `ANTHROPIC_BASE_URL`/provider settings during setup.

## Billing basis
Detected, not changed. Subscription login → API-equivalent figures (not charges). API key → estimated charges. A gateway or
non-OpenAI Codex provider → custom provider; models missing from the catalog show as unpriced until `occ rate` supplies rates.

## Failure → action
| Symptom | Action |
|---|---|
| `verify` fails on status line / MCP command | `occ doctor --fix` (repairs only what occ installed), then `occ verify` |
| status line missing after install | restart the agent so it re-reads its settings |
| pricing stale (`pricing:freshness` warn) | `pip install -U openai-cost-calculator` (or the tool manager used), then `occ verify` |
| unpriced models | `occ pricing` shows which; `occ rate <provider> <model> input=… output=… --source …` only with rates the user provides |
| Codex archived sessions skipped | install `zstd` |
| existing config invalid | never auto-edit; report path |

## Rollback
`occ uninstall` restores the previous Claude Code status line and Codex config exactly; usage history is kept. `occ skill uninstall`
removes this skill. `occ purge --yes` deletes history and is separate and destructive.

## Hooks (opt-in)
`occ install claude --warn-hook` adds one-time budget threshold messages; `--enforce` plus `occ config set hard_limit <usd>` adds a
hard limit for Claude Code only (fails open; `occ clear` lifts it). Offer these only if the user asks for budget enforcement.
