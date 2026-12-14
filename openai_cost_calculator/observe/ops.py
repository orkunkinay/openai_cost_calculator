"""Deterministic operations the OCC agent skill orchestrates.

Everything an agent needs to detect, set up, verify, repair and interrogate cost tracking
lives here as tested functions behind ``occ`` commands.  The skill itself carries no logic.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

from .config import Overrides, claude_basis, codex_basis, load_config, make_basis_for
from .install import (
    _load_manifest,
    claude_dir,
    codex_dir,
    is_ours,
)
from .sources import claude_root, codex_root
from .store import PICO, Store, default_db_path
from .util import clean, own_session

MIN_CODEX_PROVIDER = (0, 171, 0)


def _version(cmd: str) -> tuple[Optional[str], Optional[tuple]]:
    exe = shutil.which(cmd)
    if not exe:
        return None, None
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return exe, None
    import re

    m = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
    return exe, tuple(int(x) for x in m.groups()) if m else None


def _pricing_freshness() -> dict[str, Any]:
    from datetime import date

    from openai_cost_calculator.api import _catalog, _provider_data
    from openai_cost_calculator.providers.registry import PROVIDERS

    out: dict[str, Any] = {}
    for pid in ("anthropic", "openai"):
        try:
            v = _provider_data(PROVIDERS[pid], _catalog()).verified_at
            out[pid] = {"verified_at": str(v), "age_days": (date.today() - v).days if v else None, "stale": bool(v and (date.today() - v).days > 45)}
        except Exception as exc:
            out[pid] = {"error": clean(exc)}
    return out


def detect() -> dict[str, Any]:
    """Everything setup needs to decide, as plain data.  Read-only, no network, no model calls."""
    try:
        from importlib.metadata import version

        occ_version = version("openai-cost-calculator")
    except Exception:
        occ_version = "unknown"

    cfg = load_config()
    manifest = _load_manifest()
    result: dict[str, Any] = {
        "os": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "python": platform.python_version(),
        "occ": {"version": occ_version, "ledger": str(default_db_path()), "config": cfg_path(), "installed_targets": sorted(manifest)},
        "pricing": _pricing_freshness(),
        "agents": {},
    }
    # --- Claude Code
    exe, ver = _version("claude")
    claude: dict[str, Any] = {"found": bool(exe), "version": ".".join(map(str, ver)) if ver else None}
    if exe:
        sp = claude_dir() / "settings.json"
        state, detail = "none", None
        try:
            s = json.loads(sp.read_text("utf-8")) if sp.exists() else {}
            sl = s.get("statusLine")
            cmd = sl.get("command", "") if isinstance(sl, dict) else ""
            if sl:
                state = "occ" if is_ours(cmd) else ("legacy-occ" if "occ-c" in cmd and "statusline" in cmd else "other")
                detail = clean(cmd, 100)
            gateway = (s.get("env") or {}).get("ANTHROPIC_BASE_URL") or os.environ.get("ANTHROPIC_BASE_URL")
        except ValueError:
            state, detail, gateway = "invalid-settings-json", None, None
        n_tx = sum(1 for _ in claude_root().glob("*/*.jsonl")) if claude_root().is_dir() else 0
        claude.update(
            status_line=state, status_line_command=detail, settings_path=str(sp),
            billing_basis=claude_basis(), gateway=clean(gateway) if gateway else None,
            telemetry={"transcripts": n_tx, "dir": str(claude_root())},
            slash_commands=all((claude_dir() / "commands" / f"{n}.md").exists() for n in ("occ-cost", "occ-clear", "occ-history")),
            session_env=bool(os.environ.get("CLAUDE_CODE_SESSION_ID")),
        )
    result["agents"]["claude-code"] = claude
    # --- Codex
    exe, ver = _version("codex")
    codex: dict[str, Any] = {"found": bool(exe), "version": ".".join(map(str, ver)) if ver else None}
    if exe:
        cp = codex_dir() / "config.toml"
        provider_state, model_provider = "none", "openai"
        try:
            from .install import _tomllib

            c = _tomllib().loads(cp.read_text("utf-8")) if cp.exists() else {}
            prov = (c.get("tui") or {}).get("status_line_provider")
            if prov:
                provider_state = "occ" if isinstance(prov, dict) and prov.get("server") == "occ-cost" else "other"
            model_provider = c.get("model_provider", "openai")
            parse_error = None
        except Exception as exc:
            provider_state, parse_error = "invalid-config-toml", clean(exc)
        n_roll = sum(1 for _ in (codex_root() / "sessions").rglob("rollout-*.jsonl")) if (codex_root() / "sessions").is_dir() else 0
        zst = list((codex_root() / "archived_sessions").glob("*.zst")) if (codex_root() / "archived_sessions").is_dir() else []
        codex.update(
            status_line_provider=provider_state, config_path=str(cp), billing_basis=codex_basis() if model_provider == "openai" else "custom_provider",
            model_provider=clean(model_provider), supports_status_line=bool(ver and ver >= MIN_CODEX_PROVIDER),
            telemetry={"rollouts": n_roll, "archived_compressed": len(zst), "zstd_available": bool(shutil.which("zstd"))},
        )
    result["agents"]["codex"] = codex
    result["mechanism"] = recommend(result)
    return result


def cfg_path() -> str:
    from .config import config_path

    return str(config_path())


def recommend(d: dict[str, Any]) -> dict[str, Any]:
    """Least invasive reliable mechanism per agent: passive log reading unless it cannot work."""
    out: dict[str, Any] = {}
    for name, a in d["agents"].items():
        if not a.get("found"):
            out[name] = {"mechanism": "none", "why": "agent not installed"}
            continue
        tel = a.get("telemetry", {})
        has_logs = (tel.get("transcripts") or tel.get("rollouts") or 0) > 0
        if name == "codex" and not a.get("supports_status_line"):
            out[name] = {"mechanism": "cli-only", "why": "Codex < 0.171 has no custom status line; use `occ status`"}
        elif a.get("billing_basis") == "custom_provider":
            out[name] = {"mechanism": "passive", "why": "custom provider: usage is read passively but priced only when the model is in the catalog or `occ rate` is set", "caution": True}
        else:
            out[name] = {"mechanism": "passive", "why": "logs available" if has_logs else "no logs yet; they appear after the first session"}
    return out


# --- setup -------------------------------------------------------------------------


def plan(d: dict[str, Any], targets: Optional[list[str]] = None) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for name, tgt in (("claude-code", "claude"), ("codex", "codex")):
        a = d["agents"].get(name, {})
        if not a.get("found") or (targets and tgt not in targets and "all" not in targets):
            continue
        key = "status_line" if name == "claude-code" else "status_line_provider"
        state = a.get(key)
        if state == "occ" and (name != "claude-code" or a.get("slash_commands")):
            actions.append({"id": f"{tgt}:installed", "target": tgt, "do": "nothing", "note": "already installed"})
        elif state in ("other", "legacy-occ"):
            actions.append({"id": f"{tgt}:conflict", "target": tgt, "do": "needs-decision", "note": f"another status line is configured ({a.get('status_line_command', 'codex provider')}); "
                            "choose --chain (show both) or --replace (restorable), or skip"})
        elif state and state.startswith("invalid"):
            actions.append({"id": f"{tgt}:invalid", "target": tgt, "do": "blocked", "note": "existing configuration file is invalid; it is not touched, fix it first"})
        elif name == "codex" and not a.get("supports_status_line"):
            actions.append({"id": f"{tgt}:old", "target": tgt, "do": "skip", "note": "Codex < 0.171: no custom status line; usage is still recorded"})
        else:
            actions.append({"id": f"{tgt}:install", "target": tgt, "do": "install", "note": "status line + slash commands" if tgt == "claude" else "MCP provider + feature flag"})
    return actions


def setup(apply: bool = False, targets: Optional[list[str]] = None, chain: bool = False, replace: bool = False,
          history_days: float = 30.0, enforce: bool = False) -> dict[str, Any]:
    """Detect, plan and (with ``apply``) install, backfill history and verify.  Idempotent."""
    from .install import install_claude, install_codex

    d = detect()
    actions = plan(d, targets)
    report: dict[str, Any] = {"detected": d, "plan": actions, "applied": [], "applied_ok": None}
    if not apply:
        report["next"] = "re-run with --apply to perform the 'install' actions; decisions are listed under plan"
        return report
    for act in actions:
        tgt = act["target"]
        if act["do"] == "needs-decision" and not (chain or replace):
            continue
        if act["do"] in ("install", "nothing", "needs-decision"):
            try:
                if tgt == "claude":
                    lines = install_claude(chain, replace, False, enforce)
                else:
                    lines = install_codex(replace, False)
                report["applied"].append({"target": tgt, "result": [clean(x, 300) for x in lines]})
            except Exception as exc:
                report["applied"].append({"target": tgt, "error": clean(exc, 300)})
    cfg = load_config()
    store = Store()
    n = store.refresh(make_basis_for(), Overrides(cfg.get("rates", {})), since=time.time() - history_days * 86400)
    t = store.totals()
    report["history"] = {"days": history_days, "requests_added": n, "requests_total": t.events, "unpriced": t.unpriced,
                         "note": "re-reading is idempotent: each request has a stable identity, so nothing is double-counted"}
    report["verify"] = verify()
    report["applied_ok"] = all("error" not in a for a in report["applied"]) and report["verify"]["failed"] == 0
    return report


# --- verify ------------------------------------------------------------------------


def _check(results: list[dict[str, str]], status: str, name: str, detail: str) -> None:
    results.append({"status": status, "check": name, "detail": clean(detail, 240)})


def verify() -> dict[str, Any]:
    """End-to-end check with no paid calls: the installed commands are executed for real."""
    res: list[dict[str, str]] = []
    # 1. engine + ledger round trip with a synthetic log, in a throwaway ledger (dedupe included)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "s.jsonl"
            line = json.dumps({"type": "assistant", "sessionId": "verify", "requestId": "r", "timestamp": "2026-12-01T10:00:00Z",
                               "message": {"id": "m", "model": "claude-sonnet-5-5", "usage": {"input_tokens": 1000, "output_tokens": 100}}})
            log.write_text(line + "\n" + line + "\n")
            s = Store(Path(tmp) / "v.sqlite3")
            s.ingest_file(log, make_basis_for())
            t = s.totals()
            s.close()
        if t.events == 1 and t.cost > 0:
            _check(res, "pass", "engine+ledger", f"priced a synthetic request (${t.cost}) and counted a duplicate once")
        else:
            _check(res, "fail", "engine+ledger", f"events={t.events} cost={t.cost}")
    except Exception as exc:
        _check(res, "fail", "engine+ledger", f"{type(exc).__name__}: {exc}")
    # 2. the real ledger is writable and readable
    try:
        st = Store()
        st.set_meta("verify", str(time.time()))
        st.close()
        _check(res, "pass", "ledger", str(default_db_path()))
    except Exception as exc:
        _check(res, "fail", "ledger", f"cannot use {default_db_path()}: {exc}")
    # 3. Claude Code: run the *installed* status line command
    sp = claude_dir() / "settings.json"
    if shutil.which("claude"):
        try:
            sl = (json.loads(sp.read_text("utf-8")) if sp.exists() else {}).get("statusLine")
            cmd = sl.get("command", "") if isinstance(sl, dict) else ""
            if not cmd or not is_ours(cmd):
                _check(res, "skip", "claude:status-line", "occ status line not installed" if not cmd else "another status line is active (not ours)")
            else:
                t0 = time.time()
                r = subprocess.run(cmd, shell=True, input=json.dumps({"session_id": "verify", "workspace": {"current_dir": os.getcwd()}}),
                                   capture_output=True, text=True, timeout=10)
                ms = int((time.time() - t0) * 1000)
                if r.returncode == 0 and r.stdout.strip():
                    _check(res, "pass", "claude:status-line", f"installed command ran in {ms} ms and printed a line")
                else:
                    _check(res, "fail", "claude:status-line", f"exit {r.returncode}: {r.stderr.strip()[:160]}")
            missing = [n for n in ("occ-cost", "occ-clear", "occ-history") if not (claude_dir() / "commands" / f"{n}.md").exists()]
            if cmd and is_ours(cmd):
                _check(res, "pass" if not missing else "fail", "claude:slash-commands", "present" if not missing else f"missing {missing}")
        except Exception as exc:
            _check(res, "fail", "claude:status-line", f"{type(exc).__name__}: {exc}")
    # 4. Codex: start the *configured* MCP server and speak MCP to it
    cp = codex_dir() / "config.toml"
    if shutil.which("codex"):
        try:
            from .install import _tomllib

            c = _tomllib().loads(cp.read_text("utf-8")) if cp.exists() else {}
            srv = (c.get("mcp_servers") or {}).get("occ-cost")
            if not srv:
                _check(res, "skip", "codex:mcp-provider", "occ-cost server not configured")
            else:
                env = {**os.environ, **{k: str(v) for k, v in (srv.get("env") or {}).items()}}
                msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                        {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "ui://occ/statusline"}}]
                r = subprocess.run([srv["command"], *srv.get("args", [])], input="\n".join(map(json.dumps, msgs)) + "\n",
                                   capture_output=True, text=True, timeout=20, env=env)
                out = {json.loads(x)["id"]: json.loads(x) for x in r.stdout.splitlines() if x.strip()}
                tools = [t["name"] for t in out.get(2, {}).get("result", {}).get("tools", [])]
                text = out.get(3, {}).get("result", {}).get("contents", [{}])[0].get("text")
                ok = "statusline" in tools and isinstance(text, str)
                _check(res, "pass" if ok else "fail", "codex:mcp-provider", f"tools={tools}; line={clean(text, 60)}" if ok else f"bad MCP reply: {clean(r.stdout[:120])} {clean(r.stderr[:120])}")
                flag = (c.get("features") or {}).get("tui_extensions_statusline")
                prov = (c.get("tui") or {}).get("status_line_provider")
                _check(res, "pass" if flag and prov else "fail", "codex:config", "feature flag on and provider selected" if flag and prov else "feature flag or provider missing")
        except Exception as exc:
            _check(res, "fail", "codex:mcp-provider", f"{type(exc).__name__}: {exc}")
    # 5. pricing resolves for models actually seen (or the default) and is not stale
    fresh = _pricing_freshness()
    stale = [k for k, v in fresh.items() if v.get("stale")]
    _check(res, "warn" if stale else "pass", "pricing:freshness", f"catalog stale for {stale}; upgrade the package" if stale else
           ", ".join(f"{k} verified {v.get('verified_at')}" for k, v in fresh.items()))
    try:
        st = Store()
        unp = st.db.execute("SELECT provider, model, COUNT(*) FROM events WHERE cost IS NULL GROUP BY 1,2 LIMIT 5").fetchall()
        st.close()
        _check(res, "warn" if unp else "pass", "pricing:coverage", "; ".join(f"{p}/{clean(m, 40)} x{n}" for p, m, n in unp) + " have no price (shown as `+`, never $0)" if unp else "every recorded request has a price")
    except Exception as exc:
        _check(res, "warn", "pricing:coverage", str(exc))
    failed = sum(1 for r in res if r["status"] == "fail")
    return {"checks": res, "failed": failed, "passed": sum(1 for r in res if r["status"] == "pass"), "ok": failed == 0}


# --- repair ------------------------------------------------------------------------


def fix() -> dict[str, Any]:
    """Repair what OCC itself installed (recorded in the manifest); never touches anything else."""
    from .install import install_claude, install_codex

    m = _load_manifest()
    actions: list[str] = []
    if "claude" in m:
        actions += install_claude(False, False, False, bool(m["claude"].get("hook")))
    if "codex" in m:
        actions += install_codex(False, False)
    if not m:
        actions.append("occ was not installed through `occ install`; nothing to repair. Run `occ setup --apply`.")
    return {"repaired": [clean(a, 300) for a in actions], "verify": verify()}


# --- tasks (agent introspection) ---------------------------------------------------


def _ensure_tasks(s: Store) -> None:
    s.db.execute("CREATE TABLE IF NOT EXISTS tasks(name TEXT NOT NULL, session TEXT, project TEXT, start_ts REAL NOT NULL, end_ts REAL, "
                 "PRIMARY KEY(name, start_ts))")


def _task_cost(s: Store, row) -> dict[str, Any]:
    end = row["end_ts"] or time.time()
    where, args = "ts>=? AND ts<=?", [row["start_ts"], end]
    if row["session"]:
        where, args = where + " AND session=?", args + [row["session"]]
    elif row["project"]:
        where, args = where + " AND project=?", args + [row["project"]]
    t = s.totals(where, tuple(args))
    return {"name": clean(row["name"]), "session": row["session"], "running": row["end_ts"] is None, "start": row["start_ts"], "end": row["end_ts"],
            "cost": str(t.cost), "requests": t.events, "unpriced_requests": t.unpriced, "complete": t.complete,
            "tokens": {"input": t.input, "cache_read": t.cache_read, "cache_write": t.cache_write, "output": t.output},
            "by_model": {clean(k): str(v) for k, v in t.models.items()},
            "basis": "api_equivalent" if t.events and t.api_equivalent == t.events else "api_estimate" if t.api_equivalent == 0 else "mixed"}


def task_start(name: str, project: Optional[str], session: Optional[str] = None) -> dict[str, Any]:
    s = Store()
    _ensure_tasks(s)
    s.refresh(make_basis_for(), Overrides(load_config().get("rates", {})), since=time.time() - 86400)
    session = session or own_session()
    now = time.time()
    s.db.execute("INSERT OR REPLACE INTO tasks VALUES(?,?,?,?,NULL)", (name, session, project, now))
    return {"task": clean(name), "started": now, "scope": "session" if session else "project",
            "note": None if session else "this agent does not export its session id, so cost is measured for the whole project directory"}


def task_end(name: Optional[str], project: Optional[str], session: Optional[str] = None) -> dict[str, Any]:
    s = Store()
    _ensure_tasks(s)
    session = session or own_session()
    q, a = "SELECT rowid AS rid, * FROM tasks WHERE end_ts IS NULL", []
    if name:
        q, a = q + " AND name=?", a + [name]
    if session:
        q, a = q + " AND session=?", a + [session]
    row = s.db.execute(q + " ORDER BY start_ts DESC LIMIT 1", a).fetchone()
    if not row:
        return {"error": "no running task" + (f" named {clean(name)}" if name else "")}
    s.refresh(make_basis_for(), Overrides(load_config().get("rates", {})), since=row["start_ts"] - 3600)
    s.db.execute("UPDATE tasks SET end_ts=? WHERE rowid=?", (time.time(), row["rid"]))
    row = s.db.execute("SELECT * FROM tasks WHERE rowid=?", (row["rid"],)).fetchone()
    return _task_cost(s, row)


def task_list(limit: int = 20) -> list[dict[str, Any]]:
    s = Store()
    _ensure_tasks(s)
    s.refresh(make_basis_for(), Overrides(load_config().get("rates", {})), since=time.time() - 86400)
    return [_task_cost(s, r) for r in s.db.execute("SELECT * FROM tasks ORDER BY start_ts DESC LIMIT ?", (limit,))]


# --- range + explain ---------------------------------------------------------------


def range_report(since: float, until: Optional[float], project: Optional[str], session: Optional[str], tool: Optional[str]) -> dict[str, Any]:
    s = Store()
    s.refresh(make_basis_for(), Overrides(load_config().get("rates", {})), since=since - 3600)
    where, args = ["ts>=?"], [since]
    for cond, val in (("ts<=?", until), ("project=?", project), ("session=?", session), ("tool=?", tool)):
        if val is not None:
            where.append(cond)
            args.append(val)
    w = " AND ".join(where)
    t = s.totals(w, tuple(args))
    by_tool = {r[0]: str(Decimal(r[1] or 0) / PICO) for r in s.db.execute(f"SELECT tool, SUM(cost_pico) FROM events WHERE {w} GROUP BY tool", args)}
    return {"since": since, "until": until, "cost": str(t.cost), "requests": t.events, "unpriced_requests": t.unpriced, "complete": t.complete,
            "basis": "api_equivalent" if t.events and t.api_equivalent == t.events else "api_estimate" if t.api_equivalent == 0 else "mixed",
            "unanswered_requests": s.unanswered(session, since) if session else None,
            "tokens": {"input": t.input, "cache_read": t.cache_read, "cache_write": t.cache_write, "output": t.output},
            "by_model": {clean(k): str(v) for k, v in t.models.items()}, "by_tool": by_tool, "cache_savings": str(t.savings)}


def explain(session: Optional[str], project: Optional[str]) -> dict[str, Any]:
    """Deterministic reasons a session cost what it did, from stored price line items."""
    s = Store()
    s.refresh(make_basis_for(), Overrides(load_config().get("rates", {})), since=time.time() - 7 * 86400)
    if not session:
        row = s.db.execute("SELECT session FROM events WHERE project=? ORDER BY ts DESC LIMIT 1", (project,)).fetchone() if project else None
        row = row or s.db.execute("SELECT session FROM events ORDER BY ts DESC LIMIT 1").fetchone()
        session = row[0] if row else None
    if not session:
        return {"error": "no recorded usage"}
    t = s.totals("session=?", (session,))
    rows = s.db.execute("SELECT * FROM events WHERE session=? ORDER BY ts", (session,)).fetchall()
    dims: dict[str, Decimal] = {}
    missing_items = 0
    for r in rows:
        try:
            items = json.loads(r["rate"]).get("items")
        except ValueError:
            items = None
        if not items:
            missing_items += 1
            continue
        for k, v in items.items():
            dims[k] = dims.get(k, Decimal(0)) + Decimal(v)
    total = sum(dims.values(), Decimal(0)) or Decimal(1)
    top = sorted((r for r in rows if r["cost"] is not None), key=lambda r: -Decimal(r["cost"]))[:5]
    subs = s.totals("session=? AND agent IS NOT NULL", (session,))
    tcosts: dict[float, Decimal] = {}
    bounds = s.turn_bounds(session)
    for r in rows:
        if r["cost"] is None:
            continue
        b = max([x for x in bounds if x <= r["ts"]] or [0.0])
        tcosts[b] = tcosts.get(b, Decimal(0)) + Decimal(r["cost"])
    findings: list[str] = []
    share = {k: dims[k] / total for k in dims}
    cw = sum((v for k, v in share.items() if k.startswith("cache_write")), Decimal(0))
    if cw > Decimal("0.35"):
        findings.append(f"cache writes are {cw:.0%} of cost: context was rebuilt often (new files, compaction, or the prompt cache expired)")
    if share.get("output", 0) > Decimal("0.5"):
        findings.append(f"output tokens are {share['output']:.0%} of cost: long generations dominate")
    if share.get("cached_input", 0) > Decimal("0.4"):
        findings.append(f"re-reading cached context is {share['cached_input']:.0%} of cost: the conversation is long; starting a fresh session would reset it")
    if t.cost and subs.cost / t.cost > Decimal("0.3"):
        findings.append(f"subagents account for {subs.cost / t.cost:.0%} of cost")
    if len(t.models) > 1:
        topm = max(t.models, key=lambda k: t.models[k])
        if t.cost and t.models[topm] / t.cost > Decimal("0.8"):
            findings.append(f"{clean(topm)} accounts for {t.models[topm] / t.cost:.0%} of cost; a cheaper model for routine steps would cut it")
    if tcosts and t.cost:
        b, c = max(tcosts.items(), key=lambda kv: kv[1])
        if c / t.cost > Decimal("0.4") and len(tcosts) > 2:
            findings.append(f"one turn accounts for {c / t.cost:.0%} of cost")
    if t.unpriced:
        findings.append(f"{t.unpriced} requests have no price, so the total is a lower bound")
    unanswered = s.unanswered(session)
    if unanswered:
        findings.append(f"{unanswered} requests were sent but reported no usage (interrupted/failed); cost is a lower bound")
    return {
        "session": session, "cost": str(t.cost), "requests": t.events, "complete": t.complete and not unanswered,
        "breakdown_by_dimension": {k: {"cost": str(v), "share": f"{v / total:.1%}"} for k, v in sorted(dims.items(), key=lambda kv: -kv[1])},
        "rows_without_breakdown": missing_items,
        "by_model": {clean(k): str(v) for k, v in t.models.items()},
        "subagent_cost": str(subs.cost),
        "top_requests": [{"time": r["ts"], "model": clean(r["model"]), "cost": r["cost"], "input": r["input"], "cache_read": r["cache_read"],
                          "cache_write": r["cache_write_5m"] + r["cache_write_1h"], "output": r["output"]} for r in top],
        "findings": findings,
    }
