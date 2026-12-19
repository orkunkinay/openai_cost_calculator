# The `occ` agent skill

One canonical skill (`openai_cost_calculator/skill/occ`, mirrored to `skills/occ` for installers) that
lets Codex, Claude Code and other [Agent Skills](https://agentskills.io) clients set up and operate
`occ`. The skill holds no logic: everything it does is a tested CLI command, so the skill and the
CLI cannot disagree. `scripts/sync_skill.py` regenerates the command reference from the argument
parser, and the test suite fails if the mirror or the reference is stale or if the skill mentions a
command or flag that does not exist.

## Install

| Where | Command |
|---|---|
| Codex, Claude Code, others | `npx skills add orkunkinay/openai_cost_calculator --skill occ -g -y` |
| Claude Code plugin | `/plugin install occ --marketplace orkunkinay/openai_cost_calculator` |
| Existing `occ` users | `occ skill install` (`--agent claude\|codex`, `--project`; `occ skill status`, `occ skill uninstall`) |

`occ skill install` refuses to touch a skill named `occ` it did not create.

## What it does

- **Setup** (`occ setup`, read-only by default; `--apply` executes): detect, plan, install, backfill, verify.
  Conflicts are reported as decisions (`--chain`, `--replace`), invalid config files are never edited.
- **Operate**: spend, last turn, today, task/feature cost, compare agents/models, explain, clear, budgets,
  pricing, compact indicator, export, fix, uninstall.
- **Agent awareness**: `occ task start|end|list` measures the agent's own work; `occ install claude
  --warn-hook` adds one-time budget threshold messages.

## Safety properties (tested)

Numbers come only from `occ` output; subscription usage is labelled API-equivalent; clear never deletes;
text derived from logs is sanitised and treated as data; `occ clear` never guesses whose session it is.

## Evaluation

`evals/` runs the real agents (`claude -p`, `codex exec`) in sandboxes redirected with `OCC_CLAUDE_DIR`,
`OCC_CODEX_DIR`, `OCC_AGENTS_SKILLS_DIR`, `OCC_OBSERVE_DB` and `OCC_CONFIG`, asserting on tool calls and
resulting state. Raw results are in `evals/results/`. See `evals/README.md` for the latest numbers and
known limitations.
