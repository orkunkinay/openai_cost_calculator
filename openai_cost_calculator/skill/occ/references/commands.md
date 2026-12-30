<!-- Generated from the occ argument parser by scripts/sync_skill.py. Do not edit by hand. -->
# occ command reference

Add `--json` where offered for machine-readable output. Run `occ <command> --help` for details.


## `occ budget`
warning budgets (non-blocking)

```
occ budget [-h] {show,set,unset} [scope] [amount]
```

## `occ checkpoint`
consume a checkpoint: cost since the last one

```
occ checkpoint [-h] [name]
```

## `occ clear`
start a new measurement window (non-destructive)

```
occ clear [-h] [--session SESSION] [--all] [--label LABEL] [--undo]
```

## `occ config`
display and behaviour settings

```
occ config [-h] {show,set} [key] [value]
```

## `occ dashboard`
interactive terminal dashboard

```
occ dashboard [-h] [--days DAYS] [--once]
```

## `occ doctor`
diagnose integrations and accounting

```
occ doctor [-h] [--json] [--fix]
```

## `occ ensure`
set up on first use and repair after agent updates (idempotent, silent when healthy)

```
occ ensure [-h] [--hook] [--force]
```

## `occ explain`
why a session cost what it did

```
occ explain [-h] [--session SESSION] [--json]
```

## `occ export`
export per-request usage with price provenance

```
occ export [-h] [--format {csv,json}] [--days DAYS] [--out OUT]
```

## `occ history`
historical usage

```
occ history [-h] [--days DAYS] [--by {day,model,project,session,tool}] [--json]
```

## `occ hook`
Claude Code hook entry point

```
occ hook [-h]
```

## `occ install`
install the status line / MCP provider (idempotent, reversible)

```
occ install [-h] [--chain] [--replace] [--dry-run] [--enforce] [--warn-hook] [{claude,codex,all}]
```

## `occ mcp`
run the Codex status line MCP provider (stdio)

```
occ mcp [-h]
```

## `occ pricing`
prices applied to recorded usage, with provenance

```
occ pricing [-h] [model]
```

## `occ purge`
PERMANENTLY delete recorded usage

```
occ purge [-h] [--yes]
```

## `occ range`
cost over a time range (2h, today, ISO date) with optional filters

```
occ range [-h] [--since SINCE] [--until UNTIL] [--project PROJECT] [--session SESSION] [--tool {claude-code,codex}] [--json]
```

## `occ rate`
set account-specific rates for a model (custom pricing)

```
occ rate [-h] [--source SOURCE] provider model rates [rates ...]
```

## `occ reindex`
scan every log from the start

```
occ reindex [-h]
```

## `occ reprice`
re-price history with today's catalog (explicit)

```
occ reprice [-h] [--yes]
```

## `occ sessions`
list recent sessions

```
occ sessions [-h] [--limit LIMIT]
```

## `occ setup`
detect, plan and (with --apply) install, backfill history and verify

```
occ setup [-h] [--apply] [--json] [--chain] [--replace] [--enforce] [--history-days HISTORY_DAYS] [{claude,codex,all}]
```

## `occ skill`
install/uninstall/check the occ agent skill

```
occ skill [-h] [--agent {claude,codex,all}] [--project] [--json] {install,uninstall,status,path}
```

## `occ status`
show current cost (latest session in this directory)

```
occ status [-h] [--session SESSION] [--mode {compact,standard,detailed}] [--width WIDTH] [--json]
```

## `occ statusline`
Claude Code status line command (reads JSON on stdin)

```
occ statusline [-h] [--mode {compact,standard,detailed}] [--then THEN]
```

## `occ task`
measure the cost of a task: start/end/list

```
occ task [-h] [--json] {start,end,list} [name]
```

## `occ uninstall`
remove what install added and restore previous settings

```
occ uninstall [-h] [{claude,codex,all}]
```

## `occ verify`
end-to-end verification of the installed integration (no paid calls)

```
occ verify [-h] [--json]
```
