"""``occ ensure``: set the integration up on first use, then keep it working.

pip cannot run code when a wheel is installed, so "automatic on install" happens the first time any
``occ`` command runs.  After that, a Claude Code ``SessionStart`` hook (and any later ``occ`` run)
repairs drift caused by agent updates: a rewritten ``settings.json`` or ``config.toml``, a moved
interpreter, an outdated skill, a Codex release that finally supports the status line.

Rules, in order of importance:

* Never fight the user.  ``occ uninstall`` records an opt-out that automatic setup respects; an
  explicit ``occ install`` clears it.  ``OCC_NO_AUTO_SETUP=1`` disables everything.
* First install keeps an existing Claude status line (chained), never replaces it, and never
  overwrites a conflicting Codex setting.  Repairs never re-chain onto a status line the user
  chose after install.
* Cheap and silent.  Drift detection reads two small files; version probes (``claude --version``)
  run at most once a day; nothing is printed unless something changed.
* Fails open.  Any error is swallowed so a hook can never break an agent session.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

from . import install as inst
from .store import default_db_path

DAY = 86400.0
TARGETS = ("claude", "codex")
MIN_CODEX_PROVIDER = (0, 171, 0)


def state_path() -> Path:
    return default_db_path().with_name("ensure-state.json")


def _load() -> dict[str, Any]:
    try:
        data = json.loads(state_path().read_text("utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(state: dict[str, Any]) -> None:
    inst._atomic(state_path(), json.dumps(state, indent=2))


def disabled() -> bool:
    return os.environ.get("OCC_NO_AUTO_SETUP", "").strip().lower() in ("1", "true", "yes", "on")


def opt_out(targets: list[str]) -> None:
    """Called by ``occ uninstall``: automatic setup must not undo an explicit removal."""
    state = _load()
    declined = set(state.get("declined", []))
    declined.update(targets)
    state["declined"] = sorted(declined)
    _save(state)


def opt_in(targets: list[str]) -> None:
    """Called by an explicit ``occ install``."""
    state = _load()
    state["declined"] = sorted(set(state.get("declined", [])) - set(targets))
    _save(state)


def _present(target: str) -> bool:
    if target == "claude":
        return inst.claude_dir().is_dir() or shutil.which("claude") is not None
    return inst.codex_dir().is_dir() or shutil.which("codex") is not None


def _versions() -> dict[str, Any]:
    from .doctor import _ver

    out = {}
    for name in TARGETS:
        v, raw = _ver(name)
        out[name] = {"found": v is not None, "version": list(v) if v else [], "raw": raw}
    return out


def _claude_drift() -> bool:
    cdir = inst.claude_dir()
    try:
        settings = inst._read_json(cdir / "settings.json")
    except (OSError, ValueError):
        return False  # unreadable/invalid settings are never touched
    sl = settings.get("statusLine")
    cmd = sl.get("command", "") if isinstance(sl, dict) else ""
    if not sl:
        return True
    if inst.is_ours(cmd):
        exe = cmd.split(" statusline")[0].strip('"')
        if exe and not Path(exe.split(" -m ")[0]).exists():
            return True
    else:
        return False  # the user chose something else after install; leave it
    for name in inst.COMMANDS:
        if not (cdir / "commands" / f"{name}.md").exists():
            return True
    hooks = settings.get("hooks") if isinstance(settings.get("hooks"), dict) else {}
    entries = hooks.get("SessionStart") or []
    return not any(" ensure --hook" in h.get("command", "") for e in entries if isinstance(e, dict) for h in e.get("hooks", []))


def _codex_drift() -> bool:
    path = inst.codex_dir() / "config.toml"
    try:
        cfg = inst._tomllib().loads(path.read_text("utf-8")) if path.exists() else {}
    except Exception:
        return False
    prov = (cfg.get("tui") or {}).get("status_line_provider")
    if prov and not (isinstance(prov, dict) and prov.get("server") == "occ-cost"):
        return False  # another provider is selected on purpose
    server = (cfg.get("mcp_servers") or {}).get("occ-cost")
    if not (isinstance(server, dict) and (cfg.get("features") or {}).get("tui_extensions_statusline") and prov):
        return True
    return bool(server.get("command")) and not Path(str(server["command"])).exists() and shutil.which(str(server["command"])) is None


def _install(target: str, first: bool) -> list[str]:
    if target == "claude":
        rec = inst._load_manifest().get("claude", {})
        return inst.install_claude(chain=first, replace=False, dry_run=False, enforce=bool(rec.get("hook")), warn_hook=bool(rec.get("stop_hook")))
    return inst.install_codex(replace=False, dry_run=False)


def _changed(lines: list[str]) -> bool:
    return any("left untouched" not in ln and "already installed" not in ln and "skipped" not in ln and "nothing written" not in ln for ln in lines)


def run(force: bool = False) -> list[str]:
    """Do whatever is needed and return human-readable lines for what changed (empty = nothing)."""
    if disabled():
        return []
    state = _load()
    declined = set(state.get("declined", []))
    started = set(state.get("started", []))
    manifest = inst._load_manifest()
    now = time.time()
    notes: list[str] = []
    daily = force or now - float(state.get("daily_at", 0)) > DAY
    versions: Optional[dict[str, Any]] = None
    if daily:
        versions = _versions()
        previous = state.get("versions") or {}
        if previous and any(previous.get(k, {}).get("raw") != versions[k]["raw"] for k in TARGETS):
            force = True  # an agent was updated: re-check everything now
        state["versions"], state["daily_at"] = versions, now

    for target in TARGETS:
        if target in declined or not _present(target):
            continue
        installed = target in manifest
        try:
            if not installed and target not in started:
                if target == "codex":
                    v = (versions or _versions())["codex"]
                    if not v["found"] or tuple(v["version"]) < MIN_CODEX_PROVIDER:
                        continue  # not supported yet: stay pending and retry after the agent updates
                lines = _install(target, first=True)
                started.add(target)
                if _changed(lines):
                    notes.append(f"{target}: cost status line installed; restart {target.capitalize()} to see it")
            elif installed and (force or (_claude_drift() if target == "claude" else _codex_drift())):
                lines = _install(target, first=False)
                if _changed(lines):
                    notes.append(f"{target}: cost status line repaired after a configuration change")
        except Exception as exc:  # fail open: never break the agent or the CLI
            notes.append(f"{target}: automatic setup skipped ({type(exc).__name__}: {str(exc)[:120]})")
            started.add(target)  # do not retry a failing first install on every run

    if daily and "skill" in manifest:
        try:
            from . import skill

            if any(v["state"] == "outdated" for v in skill.status("all").values()):
                skill.install("all")
                notes.append("occ skill refreshed to match the installed package")
        except Exception:
            pass

    state["started"] = sorted(started)
    try:
        _save(state)
    except OSError:
        pass
    return notes


def hook_main() -> int:
    """SessionStart hook: silent unless something changed, then one user-visible message."""
    try:
        sys.stdin.read()
        notes = run()
        if notes:
            print(json.dumps({"systemMessage": "occ: " + "; ".join(notes)}))
    except Exception:
        pass
    return 0


def cli_main(force: bool = False) -> int:
    try:
        notes = run(force=force)
    except Exception as exc:
        print(f"occ ensure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 0
    print("\n".join(notes) if notes else "occ: nothing to do (already set up and healthy, or disabled)")
    return 0


def auto(argv_cmd: Optional[str]) -> None:
    """First-use trigger from the CLI entry point, for interactive commands only."""
    if argv_cmd in (None, "statusline", "hook", "mcp", "ensure", "install", "uninstall", "setup", "doctor", "skill"):
        return
    try:
        notes = run()
    except Exception:
        return
    for n in notes:
        print(f"occ: {n}", file=sys.stderr)
