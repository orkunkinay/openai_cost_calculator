# Cost observability for coding agents (`occ`)

A cost status line, history, budgets and a dashboard for **Claude Code** and **Codex**,
built on the pricing engine in this repository. No proxy is needed: usage is read,
read-only, from the logs the agents already write.

![status line modes](assets/modes.svg)

## Install

```bash
pip install .            # from a checkout (validated); after release: pipx install openai-cost-calculator
occ install              # Claude Code + Codex; --dry-run to preview
```

`occ install` is idempotent and reversible (`occ uninstall` restores your previous settings byte for
byte), and it refuses to overwrite anything you configured:

| Situation | Default | Options |
|---|---|---|
| You already have a Claude Code status line | left untouched, tells you | `--chain` shows yours first and ours after; `--replace` swaps it (restorable) |
| Codex already has `tui.status_line_provider` | left untouched | `--replace` |
| Config file is not valid JSON/TOML | stops, changes nothing | fix the file |
| Authentication, hooks, other MCP servers, permissions | never touched | |

What it writes: Claude Code `statusLine` plus three slash commands (`/occ-cost`, `/occ-clear`,
`/occ-history`) in `~/.claude`; for Codex, an `occ-cost` MCP server, the
`tui_extensions_statusline` feature flag and `tui.status_line_provider` in `~/.codex/config.toml`
(custom status lines need Codex ≥ 0.171 per third-party documentation; tested on 0.175.0; restart Codex and pick the provider). A manifest of exactly what changed lives next to the ledger.

## What you see

```
~$0.52 · turn $0.13 · day $0.66 · gpt-6.3-astra · Main · Fix pricing     standard (default)
~$0.52                                              compact
~$0.52 · turn $0.13 · day $0.66 · gpt-6.3-astra · Side chat · Review · prev $0.18 · proj $0.66 · agents $0.0006 · opus-5-5 $0.52 …   detailed
```

| Marker | Meaning |
|---|---|
| `$1.23` | estimated API charge (API-key billing) |
| `~$1.23` | **API-equivalent**: subscription login; what these tokens would cost on the API, not a charge |
| `$1.23+` | lower bound: some usage has no price (`N unpriced`) or a request was interrupted and reported no usage (`N interrupted`) |
| `n/a` | nothing in this window could be priced. Missing data is never shown as `$0` |
| `sess $2.10` | after `occ clear` the leading figure is the new window; `sess` keeps the whole-session total visible |
| yellow / red, `budget 85%` / `OVER 104%` | budget warnings (non-blocking) |

Standard and detailed modes show the active model, chat type and session name after the cost
figures. The chat type is `Main`, `Side chat` or `Subagent` when available. Unnamed sessions use
a short ID. Codex reads the thread name from local metadata, without displaying the first prompt.
Claude Code can supply a session name or a custom transcript title. Compact mode keeps just the cost.

Codex refreshes usage on a background worker. If a read takes longer than 35 ms, the status
line keeps the last result for that thread while the refresh finishes. A new thread may briefly
show `occ: updating…`. Resuming an older thread also checks its original rollout file.

When a session or daily total contains unpriced usage, the status line checks for updated
rates in the background. It retries the installed catalog first, then downloads the provider's
public pricing JSON from this repository's main branch at most once per hour. Only the provider
name appears in the URL. Model names, usage and session data stay local. A later poll shows
the recovered totals. Existing priced requests keep their recorded costs. If a download fails,
the last valid catalog remains available. Set `OCC_OFFLINE=1` to disable background checks.

Detailed mode adds previous turn, project, subagent cost, per-model cost, tokens, net cache savings and
the agent's own reported total when it publishes one. Segments are dropped from the right to fit the
terminal width (`COLUMNS` / `OCC_WIDTH`). `NO_COLOR` and `TERM=dumb` disable colour; the line is plain
text with ASCII-safe markers and no cursor control, so it cannot interfere with the agent's rendering.

## Commands

```bash
occ status [--mode compact|standard|detailed] [--json]   # cost now
occ clear [--all] [--label x] [--undo]                   # new measurement window
occ history --by day|model|project|session|tool --days 7 [--json]
occ pricing [model]                                       # rates applied, source URL, verification date
occ budget set session 5 | day 20 | project 10 | window 2 | warn_at 0.8
occ config set display.mode detailed                      # precision, colour, currency, mode
occ rate anthropic claude-opus-5-5 input=3.2 output=16 --source "enterprise contract"
occ export --format csv|json --days 30                    # every request, with its price provenance
occ sessions | occ checkpoint [name] | occ dashboard | occ doctor
occ reprice --yes | occ purge --yes                       # explicit and destructive; see below
```

Inside the agents: Claude Code `/occ-cost`, `/occ-clear`, `/occ-history`; Codex asks for the
`cost_status` / `cost_clear` tools of the `occ-cost` server (Codex asks you to approve `cost_clear`).
A Claude Code slash command costs one small model round-trip, because Claude Code has no
local-only commands.

### Clear, session, checkpoint, purge: four different things

| Operation | Effect | Deletes data? |
|---|---|---|
| **Clear** (`occ clear`) | Starts a new *display window* for this session (or `--all`). Totals, history, exports unchanged; `--undo` reverts. | No |
| **New session** | Started by the agent (`/clear`, new `claude`/`codex`). Its cost starts at zero; the old session stays in history. | No |
| **Checkpoint** (`occ checkpoint`) | Returns cost since the *previous checkpoint of that name* and advances that cursor. A reading, not a reset. | No |
| **Purge** (`occ purge --yes`) | Permanently deletes all recorded usage and price history. | **Yes** |

`occ clear` called from inside Claude Code targets the calling session exactly (it uses
`CLAUDE_CODE_SESSION_ID`); the Codex tool targets the thread of that Codex window and refuses when it
cannot tell which that is. It never guesses.

## Budgets

`occ budget set day 20` warns at 80% (yellow) and 100% (red `OVER`). Warnings never block. A hard limit
is opt-in and only for Claude Code, where a `UserPromptSubmit` hook can refuse a prompt:
`occ config set hard_limit 5` then `occ install claude --enforce`. It blocks when the current window's
spend reaches the limit, **fails open** on any error, and `occ clear` lifts it. That makes it a guard
rail against runaway sessions, not a security control. Codex has no equivalent hook, so no hard limit is offered.

## How it works

```
Claude Code transcripts (~/.claude/projects/**, incl. subagents/)  ─┐
Codex rollouts (~/.codex/sessions, archived *.zst)                  ─┤→ parse → dedupe → calculate_cost()
                                                                     │     (the existing pricing engine)
              status line / MCP provider / CLI / dashboard  ←── SQLite ledger (WAL): usage + price snapshot per request
```

* **One pricing engine.** `observe/pricing.py` calls `calculate_cost`; there is no price table in the new code.
  Cache reads, 5-minute and 1-hour cache writes, tiers, service tiers and `rate_overrides` all go through it.
  Savings are computed by pricing the same tokens as uncached input.
* **Price snapshots.** Each request is stored with the unit prices, source URL, verification date and
  assumptions that were applied. Later catalog updates never rewrite history; `occ reprice --yes` is the only way to.
* **No double counting.** A request has a stable identity: Claude `message.id + requestId` (the streamed
  content blocks of one response are separate log lines; the most complete observation wins), Codex
  timestamp + cumulative totals (resumed/forked rollouts replay history with identical keys). Subagent
  transcripts are separate files and counted once, attributed to the subagent and the session.
* **Never zero for unknown.** Unknown model/provider → stored *unpriced* (cost NULL), shown as `+` / `n/a`.
  Requests that were sent but never reported usage (interrupted before the first content block) are
  detected through Claude's `api-request` records and flagged as a lower bound.
* **Concurrency.** SQLite WAL with a busy timeout; each agent process reads only its own session's files
  incrementally (byte offsets), so many terminals can run at once. Verified live with two Claude sessions
  in one directory and a Codex thread alongside other busy threads.
* **Basis detection.** Claude: `ANTHROPIC_API_KEY`/gateway env, else an OAuth account in `~/.claude.json` →
  API-equivalent. Codex: `auth_mode` in `auth.json`. Non-OpenAI Codex providers and Anthropic-format
  gateways are labelled *custom provider*.

### Do you still need the proxy?

No, for Claude Code and Codex cost visibility. The proxy (`openai-cost-calculator proxy`) remains
for things passive collection cannot see: traffic from tools that write no usable log, interrupted
streams whose usage only the wire reveals, and enforcing hard limits on Codex. Choose it when you need
wire-level completeness; the two never double-count because they write to different ledgers and `occ`
never reads proxy traffic.

## Accuracy and coverage (measured, not assumed)

`scripts/accuracy_vs_agent.py` compares our figure to the total Claude Code recorded itself
(`cost-state`) on this machine's sessions:

* 15 sessions with ≥ $0.50 reported: **median 97.1%** of the agent's own total, 12/15 within 5%,
  never above 100.0%. Overall 87.4% by dollars because of one session at 55%.
* The 55% session ran many background subagents; **83 requests had no usage record and were flagged**
  `+ · 83 interrupted` rather than silently under-reported. The typical 1–4% shortfall in other sessions is consistent with requests that never reach a
  transcript, but its cause was not confirmed.
* Codex: usage comes from `token_count` events; the deltas of cumulative totals are priced per request.
  There is no agent-published total to compare against, so Codex accuracy is validated only for
  internal consistency (deltas sum to the final cumulative total) and by the live checks below.

Treat figures as estimates: provider credits, negotiated discounts and invoice rounding are not visible
to any passive tool.

## Performance (macOS, Apple silicon, Python 3.13, ledger of 72,726 requests)

`scripts/bench_observe.py`:

| Metric | Result |
|---|---|
| Python startup baseline | 19 ms |
| `occ statusline` (Claude Code, per refresh) | **57 ms median**, 65 ms p95, 23 MB peak RSS |
| Codex provider poll (1 Hz, limit is 1 s) | 17 ms median, 19 ms p95 |
| Codex provider CPU at 1 Hz | 2.5% of one core, 32 MB RSS |
| Added latency on model requests | **0** (nothing on the request path; no proxy) |
| First full scan of every local log | 77 s for this machine's logs, once; later reads are incremental |

Before optimisation the same measurements were 121 ms / 1.5 GB / 12.8% CPU; the causes were
reading whole logs into memory, summing rows in Python, rescanning the sessions tree on every poll and
importing `requests` eagerly. Those are fixed and covered by tests.

## Validation record

Live runs against installed agents (subscription logins; models were Claude Haiku 5.5 and Codex's
configured GPT-6.1 Terra at low effort):

| Scenario | Agent | Result |
|---|---|---|
| Cost updates during a long turn (`sleep 12` tool call) | Claude Code 2.1.345 | status line rose `$0.0055 → $0.0062` mid-turn |
| Same, with a 15 s command | Codex 0.175.0 | `~$0.01 → ~$0.03` while the turn ran |
| `/occ-clear` | Claude Code | window reset, `sess` total kept, history intact |
| `cost_clear` MCP tool (after Codex approval) | Codex | cleared *that* thread only (a first version cleared the wrong thread; fixed, regression-tested) |
| Two sessions, one directory, one ledger | Claude Code | each cleared only itself |
| Subagent | Claude Code | `agents $0.0044` attributed from its own transcript |
| Interrupted turn | Claude Code | flagged `+ · 1 interrupted` |
| Resume after quitting | Claude Code | same session id, window and totals preserved |
| `occ install codex` config parsed by Codex | Codex | `codex mcp list` shows `occ-cost`; feature enabled |

Subscription (API-equivalent) labelling was exercised on both agents. **Not yet validated live:**
API-key authentication for either agent (the basis detection is unit-tested only), Windows and Linux,
`--chain` and `--enforce` in a running agent (unit/idempotency tests only), custom-gateway pricing, and
Codex archived-session ingestion on a machine without `zstd`.

## Comparison

| | `occ` | ccusage (as documented in its README and statusline docs) |
|---|---|---|
| Source of usage | Agent logs, read-only | Claude Code JSONL logs |
| Agents | Claude Code, Codex | Claude Code (per its README) |
| Pricing | The shared, source-verified catalog (`calculate_cost`) with provenance stored per request | Its own price data (and Claude Code's reported cost in the statusline) |
| Historical prices | Snapshotted; catalog updates don't rewrite history | Not documented here |
| Missing price | Flagged `+`/`n/a`, never `$0` | Not documented here |
| Interrupted requests | Detected and flagged | Not documented here |
| In-agent controls | Status line, slash commands, Codex MCP provider | Status line |
| Clear without deleting | Yes (windows, undo) | n/a |
| Budgets | Warn; opt-in hard limit (Claude Code) | Not documented here |

This comparison is from public documentation, not hands-on testing of ccusage; check its docs for current features.

## Known limitations

* Passive collection cannot see requests an agent never logs (aborted streams, some internal calls).
  They are flagged when detectable (Claude) and otherwise missing; accuracy above is measured only for Claude Code.
* Codex custom status lines are an *experimental* Codex feature and need ≥ 0.171.0.
  Older versions can still use `occ status`.
* Claude Code reportedly prunes old transcripts after a retention period (a third-party report, not
  checked here); `occ` keeps what it has already read but cannot recover pruned history.
* Codex archived sessions are zstd-compressed and need the `zstd` command.
* Server-tool charges (web search) are not priced; Claude usage with such fields is counted for tokens only.
* Dashboard is standard-library ANSI. Rich and Textual were evaluated and not added: four tables and bars
  don't justify a dependency tree. Non-TTY output prints one frame.
