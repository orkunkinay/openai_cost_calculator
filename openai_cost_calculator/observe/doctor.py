"""``occ doctor``: find configuration conflicts, unsupported versions, stale
pricing, incomplete accounting and missing telemetry."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from .config import Overrides, claude_basis, codex_basis, config_path, load_config, make_basis_for
from .install import _load_manifest, claude_dir, codex_dir, is_ours
from .sources import claude_reported_cost, claude_root, codex_root
from .store import Store, default_db_path


def _tomllib():
    try:
        import tomllib

        return tomllib
    except ImportError:  # Python < 3.11 (declared dependency)
        import tomli

        return tomli

OK, WARN, FAIL = "ok", "warn", "fail"
MIN_CODEX_PROVIDER = (0, 171, 0)


def _ver(cmd: str) -> tuple[Any, str]:
    exe = shutil.which(cmd)
    if not exe:
        return None, ""
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
        return (tuple(int(x) for x in m.groups()) if m else ()), out.strip()
    except (OSError, subprocess.SubprocessError):
        return (), ""


def checks() -> list[dict[str, str]]:
    res: list[dict[str, str]] = []

    def add(status: str, name: str, detail: str, fix: str = "") -> None:
        res.append({"status": status, "check": name, "detail": detail, "fix": fix})

    cfg = load_config()
    # ledger
    try:
        store = Store()
        n = store.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        add(OK, "ledger", f"{default_db_path()} ({n} requests)")
    except Exception as exc:
        add(FAIL, "ledger", f"cannot open {default_db_path()}: {exc}")
        return res
    manifest = _load_manifest()

    # Claude Code
    v, raw = _ver("claude")
    if v is None:
        add(WARN, "claude: binary", "claude not found on PATH (fine if you only use Codex)")
    else:
        add(OK, "claude: binary", raw)
        sp = claude_dir() / "settings.json"
        try:
            s = json.loads(sp.read_text("utf-8")) if sp.exists() else {}
            sl = s.get("statusLine")
            cmd = sl.get("command", "") if isinstance(sl, dict) else ""
            if not sl:
                add(WARN, "claude: status line", "not installed", "occ install claude")
            elif is_ours(cmd):
                add(OK, "claude: status line", cmd[:100])
            elif any(x in cmd for x in ("occ-cc-statusline", "occ-claude-statusline")):
                add(WARN, "claude: status line", "legacy occ status line active (proxy-based)", "occ install claude --replace")
            else:
                add(WARN, "claude: status line", f"another status line is active: {cmd[:80]!r}", "occ install claude --chain")
            base = (s.get("env") or {}).get("ANTHROPIC_BASE_URL")
            if base and "anthropic.com" not in base:
                add(WARN, "claude: gateway", f"ANTHROPIC_BASE_URL={base}: costs are priced as custom-provider estimates")
            missing = [n for n in ("occ-clear", "occ-cost") if not (claude_dir() / "commands" / f"{n}.md").exists()]
            if missing and is_ours(cmd):
                add(WARN, "claude: slash commands", f"missing {missing}", "occ install claude")
        except ValueError as exc:
            add(FAIL, "claude: settings.json", f"invalid JSON: {exc}")
        add(OK if claude_root().is_dir() else WARN, "claude: transcripts", str(claude_root()))
        add(OK, "claude: billing basis", {"api_equivalent": "subscription login: figures are API-equivalent, not charges",
                                          "api_estimate": "API key: figures are estimated API charges",
                                          "custom_provider": "custom gateway/provider"}[claude_basis()])

    # Codex
    v, raw = _ver("codex")
    if v is None:
        add(WARN, "codex: binary", "codex not found on PATH (fine if you only use Claude Code)")
    else:
        add(OK, "codex: binary", raw)
        if v and v < MIN_CODEX_PROVIDER:
            add(WARN, "codex: version", f"{raw}: custom status line needs >= 0.171.0; use `occ status` instead", "codex update")
        cp = codex_dir() / "config.toml"
        try:
            tomllib = _tomllib()

            c = tomllib.loads(cp.read_text("utf-8")) if cp.exists() else {}
            prov = (c.get("tui") or {}).get("status_line_provider")
            flag = (c.get("features") or {}).get("tui_extensions_statusline")
            if isinstance(prov, dict) and prov.get("server") == "occ-cost":
                add(OK if flag else WARN, "codex: status line provider", "occ-cost selected" + ("" if flag else "; feature flag off"),
                    "" if flag else "occ install codex")
            else:
                add(WARN, "codex: status line provider", f"not installed ({prov!r})" if prov else "not installed", "occ install codex")
            if "occ-cost" in (c.get("mcp_servers") or {}):
                add(OK, "codex: MCP server", "occ-cost registered")
        except Exception as exc:
            add(FAIL, "codex: config.toml", f"cannot parse: {exc}")
        if any((codex_root() / "archived_sessions").glob("*.zst")) and not shutil.which("zstd"):
            add(WARN, "codex: archived sessions", "compressed history needs the `zstd` command to be counted", "brew install zstd")
        add(OK, "codex: billing basis", "ChatGPT login: API-equivalent" if codex_basis() == "api_equivalent" else "API key: estimated charges")

    # accounting completeness against the agent's own figure
    try:
        rows = store.db.execute(
            "SELECT session, source FROM events WHERE tool='claude-code' GROUP BY session ORDER BY MAX(ts) DESC LIMIT 6"
        ).fetchall()
        gaps = []
        for r in rows:
            main = next(iter(claude_root().glob(f"*/{r['session']}.jsonl")), None)
            reported = claude_reported_cost(main) if main else None
            if reported and reported > 0.05:
                ours = store.totals("session=?", (r["session"],)).cost
                gaps.append((r["session"][:8], float(ours) / reported))
        if gaps:
            worst = min(g[1] for g in gaps)
            msg = "; ".join(f"{s} {int(p * 100)}%" for s, p in gaps)
            add(OK if worst >= 0.9 else WARN, "accounting: vs Claude's own total", f"observed/agent-reported: {msg}",
                "" if worst >= 0.9 else "requests that never reach the transcript (e.g. aborted/internal calls) are not observable passively; see docs/OBSERVABILITY.md")
    except Exception as exc:
        add(WARN, "accounting: completeness", f"could not compare: {exc}")

    # pricing
    unpriced = store.db.execute("SELECT provider, model, COUNT(*) FROM events WHERE cost IS NULL GROUP BY provider, model").fetchall()
    if unpriced:
        add(WARN, "pricing: unpriced models", "; ".join(f"{p}/{m} ({n})" for p, m, n in unpriced),
            "occ rate <provider> <model> input=.. output=.. --source <where>  (or update the pricing catalog)")
    else:
        add(OK, "pricing: coverage", "every recorded request has a price")
    newest = None
    for (r,) in store.db.execute("SELECT rate FROM events WHERE cost IS NOT NULL ORDER BY ts DESC LIMIT 200"):
        va = json.loads(r).get("verified_at")
        if va:
            newest = max(newest or va, va)
    if newest:
        age = (date.today() - date.fromisoformat(newest)).days
        add(OK if age <= 45 else WARN, "pricing: catalog freshness", f"newest price verification {newest} ({age} days ago)",
            "" if age <= 45 else "pip install -U openai-cost-calculator")
    custom = (cfg.get("rates") or {})
    if custom:
        add(OK, "pricing: custom rates", ", ".join(custom))
    if manifest:
        add(OK, "install manifest", ", ".join(manifest))
    return res


def run(json_out: bool = False) -> int:
    results = checks()
    if json_out:
        print(json.dumps(results, indent=2))
    else:
        icon = {OK: "✓", WARN: "!", FAIL: "✗"}
        for r in results:
            print(f"{icon[r['status']]} {r['check']}: {r['detail']}")
            if r["fix"]:
                print(f"    fix: {r['fix']}")
    return 1 if any(r["status"] == FAIL for r in results) else 0
