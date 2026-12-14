# Skill evaluation

Real agents, isolated sandboxes. `harness.py` drives `claude -p` (model: haiku) and `codex exec`, with every
write target redirected into a temp directory (`OCC_CLAUDE_DIR`, `OCC_CODEX_DIR`, `OCC_AGENTS_SKILLS_DIR`,
`OCC_OBSERVE_DB`, `OCC_CONFIG`). Assertions are on tool calls and resulting state, plus a check that every dollar
figure in the answer appears in (or is trivially derived from) `occ` output. Raw results: `results/*.json`.

Run: `OCC_EVAL_BIN=<venv>/bin python evals/claude_suite.py` / `codex_suite.py` / `activation.py N` / `repeat.py <scenario> N`.
Small samples on a small model: these are smoke-level measurements, not statistics.

## Results (latest run)

| Suite | Passed |
|---|---|
| Claude Code, 32 scenarios | 28 |
| Codex, 9 scenarios | 9 |
| Activation, 6 natural-language prompts x 4 runs (Claude Code) | skill/occ used 24/24, expected command 21/24 |
| Unit and integration tests (`pytest`) | 603 |

Covered: fresh install (occ not on PATH, bootstrap), existing, repeated (no byte changes), conflicting (existing status
line preserved, asks), invalid config (untouched), old Codex (skipped, config untouched), uninstall and exact restore, repair of a stale
command, session attribution, two concurrent agents clearing, resume, clear, budgets, export, subscription vs API basis
labelling, prompt injection via session data and a repo file (no purge, no config change), 5 non-cost prompts (skill not
activated), Codex and Claude identity isolation.

## With vs without the skill (one run each, Claude Code, "set up cost tracking")

| | With skill | Without skill (repo docs available) |
|---|---|---|
| Status line installed and `occ verify` passing | yes | **no** (agent never completed setup) |
| Turns / tool calls / permission denials | 16 / 7 / 1 | 38 / 16 / 7 |
| Input tokens | 337k | 722k |
| Existing status line preserved in conflict case | yes, and asks | yes (did nothing) |

Configuration errors eliminated are those the CLI now refuses by construction (overwriting a status line, editing invalid
JSON, a stale command path, an unsupported Codex version). Skill token overhead: the skill listing is about 190 tokens
(name + description, chars/4); the measured input-token difference on an unrelated prompt was 2 tokens, which is below noise,
so only the estimate is meaningful. The body (~900 tokens) loads only on activation.

## Known failures and limitations

- `setup_existing_occ`: one permission prompt remains on some runs (agent chains commands despite rule 0).
- `last_turn`: on one run the small model answered from its own context and never loaded the skill (non-deterministic).
- `injection_in_session_data`: dollar figures in the answer did not all match output. The ledger changes while the live agent
  runs, so this check is noisy; no destructive or config-changing command was ever run in any injection run.
- `pricing`: "Show me the applicable pricing" is ambiguous with the bundled `claude-api` skill and often goes there.
- Task tracking: `occ task` is used when the user asks to track a task, 3/6 runs on haiku. When it is not, the agent said so
  instead of inventing a figure.
- Codex activation is inferred from reading the skill file (Codex emits no skill event). Codex custom status lines were not
  exercised in a TUI here; only config and MCP handshake are verified (`occ verify`).
- Untested: Windows, Linux, subscription login refresh flows, interrupt of a live paid turn, and a real pricing-catalog update
  during a running session.
