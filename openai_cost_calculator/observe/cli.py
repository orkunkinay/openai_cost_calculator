"""``occ``: the command-line face of passive cost observability."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

from .config import Overrides, load_config, make_basis_for, save_config, set_key
from .identity import chat_labels
from .refresh import schedule
from .render import money, render
from .snapshot import build
from .store import Store
from .util import clean, own_session, parse_when


def _store(readonly_fast: bool = False) -> Store:
    return Store()


def _refresh(store: Store, cfg: dict[str, Any], days: float = 2.0, full: bool = False) -> None:
    store.refresh(make_basis_for(), Overrides(cfg.get("rates", {})), since=time.time() - days * 86400, full=full)


def _own_session() -> Optional[str]:
    """The calling agent's own session id when it exports one (exact; no guessing)."""
    return own_session()


def _latest_session(store: Store, project: Optional[str]) -> Optional[str]:
    if _own_session():
        return _own_session()
    if project:
        row = store.db.execute("SELECT session FROM events WHERE project=? ORDER BY ts DESC LIMIT 1", (project,)).fetchone()
        if row:
            return row[0]
    row = store.db.execute("SELECT session FROM events ORDER BY ts DESC LIMIT 1").fetchone()
    return row[0] if row else None


def _dec(v: Any) -> Any:
    return str(v) if isinstance(v, Decimal) else v


def snapshot_json(snap) -> dict[str, Any]:
    def t(x):
        return None if x is None else {
            "cost": _dec(x.cost), "events": x.events, "unpriced_events": x.unpriced, "custom_rate_events": x.custom,
            "complete": x.complete, "input": x.input, "cache_read": x.cache_read, "cache_write": x.cache_write,
            "output": x.output, "cache_savings": _dec(x.savings), "by_model": {clean(k): _dec(v) for k, v in x.models.items()},
        }
    return {
        "session": snap.session, "project": clean(snap.project) if snap.project else None, "cleared": snap.cleared, "window_start": snap.window_start or None,
        "window": t(snap.window), "session_total": t(snap.session_all), "turn": t(snap.turn), "previous_turn": t(snap.prev_turn),
        "day": t(snap.day), "project_day": t(snap.project_day), "subagents": t(snap.subagents),
        "basis_event_counts": snap.bases,
        "budgets": {k: {**v, "limit": _dec(v["limit"]), "spent": _dec(v["spent"])} for k, v in snap.budget.items()},
    }


# --- commands ---------------------------------------------------------------


def cmd_status(a) -> int:
    cfg, store = load_config(), Store()
    _refresh(store, cfg)
    project = os.getcwd()
    session = a.session or _latest_session(store, project)
    snap = build(store, session, project, cfg)
    if a.json:
        print(json.dumps(snapshot_json(snap), indent=2))
    else:
        print(render(snap, cfg, a.mode, width=a.width, labels=chat_labels(store, session)))
    return 0


def _read_stdin_json() -> dict[str, Any]:
    try:
        data = json.loads(sys.stdin.read() or "{}")
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def _chain(command: str, raw: str) -> str:
    try:
        r = subprocess.run(command, shell=True, input=raw, capture_output=True, text=True, timeout=2)
        return r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def cmd_statusline(a) -> int:
    """Claude Code status line: JSON on stdin, one line on stdout.  Never raises."""
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw or "{}")
        payload = payload if isinstance(payload, dict) else {}
    except ValueError:
        payload = {}
    out = ""
    try:
        cfg = load_config()
        store = Store()
        store.db.execute("PRAGMA busy_timeout=800")
        session = payload.get("session_id")
        project = (payload.get("workspace") or {}).get("current_dir") or payload.get("cwd")
        tp = payload.get("transcript_path")
        basis = make_basis_for()
        ov = Overrides(cfg.get("rates", {}))
        if isinstance(tp, str) and tp:
            store.ingest_file(Path(tp), basis, ov)
        if session:
            store.refresh(basis, ov, session=session)
        snap = build(store, session, project, cfg)
        schedule(store, snap)
        rc = (payload.get("cost") or {}).get("total_cost_usd")
        snap.reported_cost = Decimal(str(rc)) if rc is not None else None
        out = render(snap, cfg, a.mode, labels=chat_labels(store, session, claude=payload))
    except Exception as exc:  # a status line must never break the agent UI
        out = f"occ: {type(exc).__name__}"
    if a.then:
        prev = _chain(a.then, raw)
        out = f"{prev} │ {out}" if prev else out
    print(out)
    return 0


_NO_SESSION = ("can't tell which session is calling (no exact session id in the environment, or two agents' ids). "
               "Pass --session ID (see `occ sessions`) or --all. Not guessing: that could clear another agent's window.")


def cmd_clear(a) -> int:
    store = Store()
    if a.undo:
        scope = "*" if a.all else (a.session or _own_session())
        if not scope:
            print(_NO_SESSION, file=sys.stderr)
            return 1
        print("restored previous window" if store.undo_clear(scope) else "nothing to undo")
        return 0
    scope = "*" if a.all else (a.session or _own_session())
    if not scope:
        print(_NO_SESSION, file=sys.stderr)
        return 1
    store.clear(scope, a.label)
    print(f"New measurement window started for {'all sessions' if scope == '*' else scope}. "
          "History is untouched; `occ history` still shows everything.")
    return 0


def _rows(store: Store, since: float):
    return store.db.execute("SELECT * FROM events WHERE ts>=? ORDER BY ts", (since,)).fetchall()


def cmd_history(a) -> int:
    cfg, store = load_config(), Store()
    _refresh(store, cfg, days=a.days + 1)
    since = time.time() - a.days * 86400
    keyf = {
        "day": lambda r: datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d"),
        "model": lambda r: clean(r["model"]), "project": lambda r: clean(r["project"] or "?"),
        "session": lambda r: r["session"][:8], "tool": lambda r: r["tool"],
    }[a.by]
    groups: dict[str, dict[str, Any]] = {}
    for r in _rows(store, since):
        g = groups.setdefault(keyf(r), {"cost": Decimal(0), "n": 0, "unpriced": 0, "tok": 0})
        g["n"] += 1
        g["tok"] += r["input"] + r["cache_read"] + r["cache_write_5m"] + r["cache_write_1h"] + r["output"]
        if r["cost"] is None:
            g["unpriced"] += 1
        else:
            g["cost"] += Decimal(r["cost"])
    if a.json:
        print(json.dumps({k: {**v, "cost": str(v["cost"])} for k, v in sorted(groups.items())}, indent=2))
        return 0
    width = max([len(k) for k in groups] + [8])
    print(f"{a.by:<{width}}  {'cost':>10}  {'requests':>8}  {'tokens':>8}")
    for k, g in sorted(groups.items()):
        flag = f"  +{g['unpriced']} unpriced" if g["unpriced"] else ""
        from .render import tokens
        print(f"{k:<{width}}  {money(g['cost'], cfg):>10}  {g['n']:>8}  {tokens(g['tok']):>8}{flag}")
    total = sum((g["cost"] for g in groups.values()), Decimal(0))
    print(f"{'total':<{width}}  {money(total, cfg):>10}")
    return 0


def cmd_pricing(a) -> int:
    from openai_cost_calculator import get_model_pricing

    store = Store()
    rows = store.db.execute(
        "SELECT provider, model, rate, COUNT(*) n, MIN(ts) a, MAX(ts) b FROM events GROUP BY provider, model, rate ORDER BY b DESC"
    ).fetchall()
    seen: set[tuple[str, str]] = set()
    for r in rows:
        if (r["provider"], r["model"]) in seen or (a.model and a.model not in r["model"]):
            continue
        seen.add((r["provider"], r["model"]))
        rate = json.loads(r["rate"])
        print(f"{clean(r['provider'])}/{clean(r['model'])}  ({r['n']} requests)")
        if "error" in rate:
            print(f"  UNPRICED: {clean(rate['error'], 160)}")
            continue
        print(f"  applied (stored with each request): {rate.get('unit_prices')}  per 1M tokens")
        print(f"  source: {rate.get('source_url')}  verified {rate.get('verified_at')}")
        if rate.get("overrides"):
            print(f"  custom rates: {rate['overrides']} from {rate.get('rate_source')}")
        for note in rate.get("assumptions") or []:
            print(f"  note: {note}")
        try:
            now = get_model_pricing(r["provider"], r["model"])
            print(f"  catalog today: {now}")
        except Exception:
            pass
    if not seen:
        print("no usage recorded yet")
    return 0


def cmd_budget(a) -> int:
    cfg = load_config()
    if a.action == "show":
        print(json.dumps(cfg["budgets"], indent=2))
        return 0
    if a.action == "set":
        if a.scope not in ("session", "window", "day", "project", "warn_at"):
            print("scope must be session|window|day|project|warn_at", file=sys.stderr)
            return 2
        set_key(cfg, f"budgets.{a.scope}", float(a.amount))
    else:
        set_key(cfg, f"budgets.{a.scope}", None)
    save_config(cfg)
    print("budgets are warnings only (non-blocking). Hard limits need `occ config set hard_limit <usd>` and `occ install claude --enforce`.")
    return 0


def cmd_config(a) -> int:
    cfg = load_config()
    if a.action == "show":
        print(json.dumps(cfg, indent=2))
        return 0
    val: Any = a.value
    if val in ("true", "false"):
        val = val == "true"
    elif val == "null":
        val = None
    else:
        try:
            val = int(val) if "." not in val else float(val)
        except ValueError:
            pass
    set_key(cfg, a.key, val)
    save_config(cfg)
    return 0


def cmd_rate(a) -> int:
    cfg = load_config()
    key = f"rates.{a.provider}/{a.model}"
    cfg.setdefault("rates", {}).setdefault(f"{a.provider}/{a.model}", {})
    spec = cfg["rates"][f"{a.provider}/{a.model}"]
    for kv in a.rates:
        k, _, v = kv.partition("=")
        spec[k] = v
    if a.source:
        spec["source"] = a.source
    save_config(cfg)
    print(f"saved. New requests are priced with these rates and say so; history keeps its original prices ({key}).")
    return 0


def cmd_export(a) -> int:
    store = Store()
    _refresh(store, load_config(), days=a.days + 1)
    rows = _rows(store, time.time() - a.days * 86400)
    cols = ["ts", "tool", "session", "agent", "project", "model", "provider", "input", "cache_read", "cache_write_5m",
            "cache_write_1h", "output", "reasoning", "tier", "cost", "status", "savings", "basis", "rate"]
    out = open(a.out, "w", newline="", encoding="utf-8") if a.out else sys.stdout
    try:
        if a.format == "json":
            print(json.dumps([{c: r[c] for c in cols} for r in rows], indent=1), file=out)
        else:
            w = csv.writer(out)
            w.writerow(cols)
            for r in rows:
                w.writerow([datetime.fromtimestamp(r["ts"]).isoformat() if c == "ts" else r[c] for c in cols])
    finally:
        if a.out:
            out.close()
    if a.out:
        print(f"wrote {len(rows)} rows to {a.out}")
    return 0


def cmd_sessions(a) -> int:
    store = Store()
    _refresh(store, load_config())
    for r in store.db.execute(
        "SELECT session, tool, project, MAX(ts) last, COUNT(*) n FROM events GROUP BY session ORDER BY last DESC LIMIT ?", (a.limit,)
    ):
        t = store.totals("session=?", (r["session"],))
        print(f"{r['session'][:8]}  {r['tool']:<11} {datetime.fromtimestamp(r['last']):%Y-%m-%d %H:%M}  {money(t.cost, load_config()):>9}  {clean(r['project'] or '')}")
    return 0


def cmd_checkpoint(a) -> int:
    """Consume a checkpoint: cost since the previous checkpoint of this name (advances the cursor)."""
    store = Store()
    _refresh(store, load_config())
    row = store.db.execute("SELECT ts FROM checkpoints WHERE name=?", (a.name,)).fetchone()
    since = row[0] if row else 0.0
    now = time.time()
    t = store.totals("ts>? AND ts<=?", (since, now))
    store.db.execute("INSERT OR REPLACE INTO checkpoints VALUES(?,?)", (a.name, now))
    print(f"{money(t.cost, load_config())} since last checkpoint '{a.name}' ({t.events} requests{', ' + str(t.unpriced) + ' unpriced' if t.unpriced else ''})")
    return 0


def cmd_purge(a) -> int:
    if not a.yes:
        print("purge permanently deletes ALL recorded usage and price history. Re-run with --yes. (Use `occ clear` to just start a new window.)", file=sys.stderr)
        return 2
    print(f"deleted {Store().purge()} recorded requests")
    return 0


def cmd_reprice(a) -> int:
    if not a.yes:
        print("reprice rewrites stored historical costs with today's catalog. Re-run with --yes.", file=sys.stderr)
        return 2
    cfg = load_config()
    print(f"repriced {Store().reprice(make_basis_for(), Overrides(cfg.get('rates', {})))} requests")
    return 0


def cmd_reindex(a) -> int:
    cfg, store = load_config(), Store()
    store.rescan()
    n = store.refresh(make_basis_for(), Overrides(cfg.get("rates", {})), full=True)
    print(f"scanned all logs; {n} new/updated requests")
    return 0


def cmd_doctor(a) -> int:
    from .doctor import run

    if a.fix:
        from . import ops

        r = ops.fix()
        print("\n".join(r["repaired"]))
        print(f"verify: {r['verify']['passed']} passed, {r['verify']['failed']} failed")
    return run(json_out=a.json)


def cmd_dashboard(a) -> int:
    from .dashboard import run

    return run(days=a.days, once=a.once)


def cmd_install(a) -> int:
    from .install import install

    return install(a.target, chain=a.chain, replace=a.replace, dry_run=a.dry_run, enforce=a.enforce, warn_hook=a.warn_hook)


def cmd_uninstall(a) -> int:
    from .install import uninstall

    return uninstall(a.target)


def cmd_mcp(a) -> int:
    from .mcp import serve

    return serve()


def cmd_ensure(a) -> int:
    from . import ensure

    return ensure.hook_main() if a.hook else ensure.cli_main(force=a.force)


def cmd_hook(a) -> int:
    from .hook import main

    return main()


def _out(obj: Any, as_json: bool, text: Any = None) -> int:
    if as_json or text is None:
        print(json.dumps(obj, indent=2, default=str))
    else:
        print(text(obj) if callable(text) else text)
    return 0


def cmd_setup(a) -> int:
    from . import ops

    rep = ops.setup(apply=a.apply, targets=[a.target], chain=a.chain, replace=a.replace, history_days=a.history_days, enforce=a.enforce)
    if a.json:
        return _out(rep, True) or (0 if rep.get("applied_ok") in (None, True) else 1)
    d = rep["detected"]
    print(f"OS {d['os']['system']} · Python {d['python']} · occ {d['occ']['version']}")
    for name, ag in d["agents"].items():
        if ag.get("found"):
            print(f"  {name} {ag.get('version')}: basis={ag.get('billing_basis')}, status line={ag.get('status_line', ag.get('status_line_provider'))}, "
                  f"mechanism={d['mechanism'][name]['mechanism']} ({d['mechanism'][name]['why']})")
        else:
            print(f"  {name}: not installed")
    print("plan:")
    for act in rep["plan"]:
        print(f"  [{act['do']}] {act['target']}: {act['note']}")
    for item in rep["applied"]:
        print(f"applied {item['target']}: " + "; ".join(item.get("result", [item.get("error", "")])))
    if "history" in rep:
        h = rep["history"]
        print(f"history: read {h['requests_added']} new requests from the last {h['days']:g} days ({h['requests_total']} total, {h['unpriced']} unpriced)")
    if "verify" in rep:
        print(f"verify: {rep['verify']['passed']} passed, {rep['verify']['failed']} failed")
        for c in rep["verify"]["checks"]:
            print(f"  [{c['status']}] {c['check']}: {c['detail']}")
    if not a.apply:
        print(rep["next"])
    return 0 if rep.get("applied_ok") in (None, True) else 1


def cmd_verify(a) -> int:
    from . import ops

    v = ops.verify()
    _out(v, a.json, lambda v: "\n".join(f"[{c['status']}] {c['check']}: {c['detail']}" for c in v["checks"]) + f"\n{v['passed']} passed, {v['failed']} failed")
    return 0 if v["ok"] else 1


def cmd_task(a) -> int:
    from . import ops

    project = os.getcwd()
    if a.action == "start":
        r = ops.task_start(a.name, project)
    elif a.action == "end":
        r = ops.task_end(a.name, project)
    else:
        r = ops.task_list()
    if isinstance(r, dict) and "error" in r:
        print(r["error"], file=sys.stderr)
        return 1
    def human(x):
        rows = x if isinstance(x, list) else [x]
        if "started" in rows[0] and "cost" not in rows[0]:
            return f"task {rows[0]['task']} started ({rows[0]['scope']}-scoped)" + (f"; {rows[0]['note']}" if rows[0]["note"] else "")
        return "\n".join(f"{t['name']}: ${Decimal(t['cost']):.4f}{'+' if not t['complete'] else ''} · {t['requests']} requests{' · running' if t['running'] else ''}" for t in rows)
    return _out(r, a.json, human)


def cmd_range(a) -> int:
    from . import ops

    since = parse_when(a.since)
    until = parse_when(a.until) if a.until else None
    project = os.path.realpath(a.project) if a.project else None
    r = ops.range_report(since, until, project, a.session, a.tool)
    return _out(r, a.json, lambda r: f"${Decimal(r['cost']):.4f}{'+' if not r['complete'] else ''} · {r['requests']} requests · basis {r['basis']}")


def cmd_explain(a) -> int:
    from . import ops

    r = ops.explain(a.session or _own_session(), os.getcwd())
    if "error" in r:
        print(r["error"], file=sys.stderr)
        return 1
    def human(r):
        lines = [f"session {r['session'][:8]}: ${Decimal(r['cost']):.4f} over {r['requests']} requests" + ("" if r["complete"] else " (lower bound)")]
        lines += [f"  {k}: ${Decimal(v['cost']):.4f} ({v['share']})" for k, v in r["breakdown_by_dimension"].items()]
        lines += [f"- {f}" for f in r["findings"]] or ["- nothing unusual stands out"]
        return "\n".join(lines)
    return _out(r, a.json, human)


def cmd_skill(a) -> int:
    from .skill import skill_main

    return skill_main(a.action, a.agent, a.project, a.json)


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("openai-cost-calculator")
    except Exception:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="occ", description="Cost observability for Claude Code and Codex (passive, read-only).")
    p.add_argument("--version", action="version", version=f"occ {_version()}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)
        return sp

    s = add("status", cmd_status, "show current cost (latest session in this directory)")
    s.add_argument("--session"); s.add_argument("--mode", choices=["compact", "standard", "detailed"]); s.add_argument("--width", type=int); s.add_argument("--json", action="store_true")
    s = add("statusline", cmd_statusline, "Claude Code status line command (reads JSON on stdin)")
    s.add_argument("--mode", choices=["compact", "standard", "detailed"]); s.add_argument("--then", help="existing status line command to keep, shown first")
    s = add("clear", cmd_clear, "start a new measurement window (non-destructive)")
    s.add_argument("--session"); s.add_argument("--all", action="store_true"); s.add_argument("--label"); s.add_argument("--undo", action="store_true")
    s = add("history", cmd_history, "historical usage")
    s.add_argument("--days", type=float, default=7); s.add_argument("--by", choices=["day", "model", "project", "session", "tool"], default="day"); s.add_argument("--json", action="store_true")
    s = add("pricing", cmd_pricing, "prices applied to recorded usage, with provenance"); s.add_argument("model", nargs="?")
    s = add("budget", cmd_budget, "warning budgets (non-blocking)")
    s.add_argument("action", choices=["show", "set", "unset"]); s.add_argument("scope", nargs="?"); s.add_argument("amount", nargs="?")
    s = add("config", cmd_config, "display and behaviour settings")
    s.add_argument("action", choices=["show", "set"]); s.add_argument("key", nargs="?"); s.add_argument("value", nargs="?")
    s = add("rate", cmd_rate, "set account-specific rates for a model (custom pricing)")
    s.add_argument("provider"); s.add_argument("model"); s.add_argument("rates", nargs="+", help="dimension=USD-per-1M, e.g. input=3.2"); s.add_argument("--source")
    s = add("export", cmd_export, "export per-request usage with price provenance")
    s.add_argument("--format", choices=["csv", "json"], default="csv"); s.add_argument("--days", type=float, default=30)
    s.add_argument("--out", help="write to this file instead of stdout")
    s = add("sessions", cmd_sessions, "list recent sessions"); s.add_argument("--limit", type=int, default=15)
    s = add("checkpoint", cmd_checkpoint, "consume a checkpoint: cost since the last one"); s.add_argument("name", nargs="?", default="default")
    s = add("purge", cmd_purge, "PERMANENTLY delete recorded usage"); s.add_argument("--yes", action="store_true")
    s = add("reprice", cmd_reprice, "re-price history with today's catalog (explicit)"); s.add_argument("--yes", action="store_true")
    add("reindex", cmd_reindex, "scan every log from the start")
    s = add("doctor", cmd_doctor, "diagnose integrations and accounting"); s.add_argument("--json", action="store_true"); s.add_argument("--fix", action="store_true", help="repair what occ itself installed")
    s = add("setup", cmd_setup, "detect, plan and (with --apply) install, backfill history and verify")
    s.add_argument("target", nargs="?", choices=["claude", "codex", "all"], default="all"); s.add_argument("--apply", action="store_true"); s.add_argument("--json", action="store_true")
    s.add_argument("--chain", action="store_true"); s.add_argument("--replace", action="store_true"); s.add_argument("--enforce", action="store_true"); s.add_argument("--history-days", type=float, default=30.0)
    s = add("verify", cmd_verify, "end-to-end verification of the installed integration (no paid calls)"); s.add_argument("--json", action="store_true")
    s = add("task", cmd_task, "measure the cost of a task: start/end/list")
    s.add_argument("action", choices=["start", "end", "list"]); s.add_argument("name", nargs="?"); s.add_argument("--json", action="store_true")
    s = add("range", cmd_range, "cost over a time range (2h, today, ISO date) with optional filters")
    s.add_argument("--since", default="today"); s.add_argument("--until"); s.add_argument("--project"); s.add_argument("--session"); s.add_argument("--tool", choices=["claude-code", "codex"]); s.add_argument("--json", action="store_true")
    s = add("explain", cmd_explain, "why a session cost what it did"); s.add_argument("--session"); s.add_argument("--json", action="store_true")
    s = add("skill", cmd_skill, "install/uninstall/check the occ agent skill")
    s.add_argument("action", choices=["install", "uninstall", "status", "path"]); s.add_argument("--agent", choices=["claude", "codex", "all"], default="all"); s.add_argument("--project", action="store_true", help="install into the current project instead of your user directory"); s.add_argument("--json", action="store_true")
    s = add("dashboard", cmd_dashboard, "interactive terminal dashboard"); s.add_argument("--days", type=float, default=7); s.add_argument("--once", action="store_true")
    s = add("install", cmd_install, "install the status line / MCP provider (idempotent, reversible)")
    s.add_argument("target", nargs="?", choices=["claude", "codex", "all"], default="all")
    s.add_argument("--chain", action="store_true", help="keep an existing Claude status line and append ours")
    s.add_argument("--replace", action="store_true", help="replace an existing status line (previous one is restorable)")
    s.add_argument("--dry-run", action="store_true"); s.add_argument("--enforce", action="store_true", help="opt in to the hard spending limit hook"); s.add_argument("--warn-hook", action="store_true", help="opt in to one-time budget threshold messages after each response")
    s = add("uninstall", cmd_uninstall, "remove what install added and restore previous settings"); s.add_argument("target", nargs="?", choices=["claude", "codex", "all"], default="all")
    add("mcp", cmd_mcp, "run the Codex status line MCP provider (stdio)")
    s = add("ensure", cmd_ensure, "set up on first use and repair after agent updates (idempotent, silent when healthy)")
    s.add_argument("--hook", action="store_true", help="Claude Code SessionStart hook mode"); s.add_argument("--force", action="store_true", help="re-check now instead of at most once a day")
    add("hook", cmd_hook, "Claude Code hook entry point")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        from . import ensure

        ensure.auto(args.cmd)
        return args.fn(args) or 0
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
