"""Idempotent, reversible installation into Claude Code and Codex.

Rules: never overwrite what the user already configured without an explicit
flag; record exactly what changed so ``uninstall`` can restore it; validate
every file we write; touch nothing outside the agent's own config directory.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from .store import default_db_path


def _tomllib():
    try:
        import tomllib

        return tomllib
    except ImportError:  # Python < 3.11 (declared dependency)
        import tomli

        return tomli

MARK = "managed by openai-cost-calculator (occ)"
LEGACY_STATUSLINES = ("occ-cc-statusline", "occ-claude-statusline")

COMMANDS = {
    "occ-cost": ("Show cost for this session, day and project", "Bash({occ} status:*)", "!`{occ} status --mode detailed`"),
    "occ-clear": (
        "Start a new cost measurement window (history is kept)",
        "Bash({occ} clear:*)",
        "!`{occ} clear`\n\nReport the output above in one line. Do not delete or edit any files.",
    ),
    "occ-history": ("Show cost history by day", "Bash({occ} history:*)", "!`{occ} history --days 7`"),
}


def occ_command() -> str:
    """Absolute command that works regardless of the agent's PATH."""
    argv0 = Path(sys.argv[0])
    exe = str(argv0.resolve()) if argv0.stem == "occ" and argv0.exists() else shutil.which("occ")
    if exe:
        return _q(exe)
    return f"{_q(sys.executable)} -m openai_cost_calculator.observe.cli"


def _q(path: str) -> str:
    return f'"{path}"' if " " in path else path


def is_ours(command: str) -> bool:
    return " statusline" in command and ("occ" in command.split(" statusline")[0].lower() or "observe.cli" in command)


def manifest_path() -> Path:
    return default_db_path().with_name("install-manifest.json")


def _load_manifest() -> dict[str, Any]:
    try:
        return json.loads(manifest_path().read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def _save_manifest(m: dict[str, Any]) -> None:
    _atomic(manifest_path(), json.dumps(m, indent=2))


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path = path.resolve()
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# --- Claude Code --------------------------------------------------------------


def claude_dir() -> Path:
    return Path(os.environ.get("OCC_CLAUDE_DIR") or os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text("utf-8"))  # invalid JSON must stop the install, not be overwritten
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return data


def install_claude(chain: bool, replace: bool, dry_run: bool, enforce: bool, warn_hook: bool = False) -> list[str]:
    out: list[str] = []
    cdir = claude_dir()
    settings_path = cdir / "settings.json"
    settings = _read_json(settings_path)
    occ = occ_command()
    m = _load_manifest()
    rec = m.setdefault("claude", {})
    existing = settings.get("statusLine")
    ours = f"{occ} statusline"
    new_cmd = ours

    if isinstance(existing, dict) and is_ours(existing.get("command", "")):
        new_cmd = existing["command"]  # already ours (possibly chained)
        exe = new_cmd.split(" statusline")[0].strip('"')
        if exe and not Path(exe.split(" -m ")[0]).exists():  # moved/removed interpreter: repair, keep any chained command
            new_cmd = ours + new_cmd.split(" statusline", 1)[1]
            out.append("repaired a stale status line command")
    elif existing and not (isinstance(existing, dict) and any(s in existing.get("command", "") for s in LEGACY_STATUSLINES) and replace):
        prev = existing.get("command") if isinstance(existing, dict) else None
        if existing == {"type": "command", "command": new_cmd} or (isinstance(existing, dict) and str(existing.get("command", "")).startswith(ours)):
            pass
        elif chain and prev:
            new_cmd = f"{ours} --then {json.dumps(prev)}"
            rec["previous_statusLine"] = existing
        elif replace:
            rec["previous_statusLine"] = existing
        else:
            out.append(
                f"{settings_path}: a status line already exists ({prev!r}); left untouched. "
                "Re-run with --chain to show both, or --replace to swap (restorable with `occ uninstall`)."
            )
            new_cmd = ""
    elif existing and replace:
        rec["previous_statusLine"] = existing

    if new_cmd:
        entry = {"type": "command", "command": new_cmd, "padding": 0}
        if settings.get("statusLine") != entry:
            settings["statusLine"] = entry
            rec.setdefault("statusLine_set", True)
            out.append(f"{settings_path}: status line -> {new_cmd}")
        else:
            out.append(f"{settings_path}: status line already installed")

    for name, (desc, tools, body) in COMMANDS.items():
        p = cdir / "commands" / f"{name}.md"
        text = (
            f"---\ndescription: {desc}\nallowed-tools: {tools.format(occ=occ)}\ndisable-model-invocation: true\n---\n"
            f"<!-- {MARK} -->\n{body.format(occ=occ)}\n"
        )
        if p.exists() and MARK not in p.read_text("utf-8"):
            out.append(f"{p}: exists and is not ours; skipped")
            continue
        if not p.exists() or p.read_text("utf-8") != text:
            if not dry_run:
                _atomic(p, text)
            rec.setdefault("commands", [])
            if name not in rec["commands"]:
                rec["commands"].append(name)
            out.append(f"{p}: installed /{name}")

    ensure_cmd = f"{occ} ensure --hook"
    hooks = settings.setdefault("hooks", {})
    entries = hooks.setdefault("SessionStart", [])
    if not any(" ensure --hook" in h.get("command", "") for e in entries for h in e.get("hooks", [])):
        entries.append({"hooks": [{"type": "command", "command": ensure_cmd, "timeout": 15}]})
        rec["ensure_hook"] = ensure_cmd
        out.append("SessionStart hook installed (keeps the status line working after agent updates)")
    if enforce:
        hooks = settings.setdefault("hooks", {})
        entries = hooks.setdefault("UserPromptSubmit", [])
        cmd = f"{occ} hook"
        if not any(cmd == h.get("command") for e in entries for h in e.get("hooks", [])):
            entries.append({"hooks": [{"type": "command", "command": cmd, "timeout": 5}]})
            rec["hook"] = cmd
            out.append("UserPromptSubmit hook installed (hard limit; only blocks if `hard_limit` is configured)")
    if warn_hook:
        hooks = settings.setdefault("hooks", {})
        entries = hooks.setdefault("Stop", [])
        cmd = f"{occ} hook"
        if not any(cmd == h.get("command") for e in entries for h in e.get("hooks", [])):
            entries.append({"hooks": [{"type": "command", "command": cmd, "timeout": 5}]})
            rec["stop_hook"] = cmd
            out.append("Stop hook installed (one-time budget threshold messages)")
    if not dry_run:
        _atomic(settings_path, json.dumps(settings, indent=2) + "\n")
        rec[MARK] = True
        _save_manifest(m)
    else:
        out.insert(0, "(dry run: nothing written)")
    return out


def uninstall_claude() -> list[str]:
    out: list[str] = []
    m = _load_manifest()
    rec = m.get("claude", {})
    cdir = claude_dir()
    sp = cdir / "settings.json"
    if sp.exists():
        s = _read_json(sp)
        cur = s.get("statusLine")
        if isinstance(cur, dict) and is_ours(cur.get("command", "")):
            if rec.get("previous_statusLine"):
                s["statusLine"] = rec["previous_statusLine"]
                out.append("restored your previous status line")
            else:
                s.pop("statusLine", None)
                out.append("removed status line")
        for event, key in (("UserPromptSubmit", "hook"), ("Stop", "stop_hook"), ("SessionStart", "ensure_hook")):
            if rec.get(key):
                hooks = s.get("hooks", {})
                hooks[event] = [e for e in hooks.get(event, []) if not any(h.get("command") == rec[key] for h in e.get("hooks", []))]
                if not hooks[event]:
                    hooks.pop(event)
                if not hooks:
                    s.pop("hooks", None)
                out.append(f"removed {event} hook")
        _atomic(sp, json.dumps(s, indent=2) + "\n")
    for name in list(COMMANDS):
        p = cdir / "commands" / f"{name}.md"
        if p.exists() and MARK in p.read_text("utf-8"):
            p.unlink()
            out.append(f"removed /{name}")
    m.pop("claude", None)
    _save_manifest(m)
    return out or ["nothing to remove"]


# --- Codex ---------------------------------------------------------------------


def codex_dir() -> Path:
    return Path(os.environ.get("OCC_CODEX_DIR") or os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def _table_bounds(lines: list[str], table: str) -> Optional[tuple[int, int]]:
    start = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("["):
            if start is not None:
                return start, i
            if s == f"[{table}]":
                start = i
    return (start, len(lines)) if start is not None else None


def _key_line(lines: list[str], bounds: tuple[int, int], key: str) -> Optional[int]:
    for i in range(bounds[0] + 1, bounds[1]):
        if lines[i].strip().startswith(key) and lines[i].split("=")[0].strip() == key:
            return i
    return None


def toml_set(text: str, table: str, key: str, value: str, replace: bool) -> tuple[str, str, Optional[str]]:
    """Set ``key = value`` in ``[table]``.  Returns (text, status, previous_line)."""
    lines = text.split("\n")
    b = _table_bounds(lines, table)
    new = f"{key} = {value}"
    if b is None:
        body = text.rstrip("\n") + ("\n\n" if text.strip() else "") + f"[{table}]\n{new}\n"
        return body, "added", None
    i = _key_line(lines, b, key)
    if i is None:
        lines.insert(b[0] + 1, new)
        return "\n".join(lines), "added", None
    if lines[i].strip() == new:
        return text, "same", None
    if not replace:
        return text, "conflict", lines[i]
    prev = lines[i]
    lines[i] = new
    return "\n".join(lines), "replaced", prev


def toml_unset(text: str, table: str, key: str, restore: Optional[str]) -> str:
    lines = text.split("\n")
    b = _table_bounds(lines, table)
    if b is None:
        return text
    i = _key_line(lines, b, key)
    if i is None:
        return text
    if restore is not None:
        lines[i] = restore
    else:
        del lines[i]
        b2 = _table_bounds(lines, table)
        if b2 and all(not ln.strip() for ln in lines[b2[0] + 1 : b2[1]]):
            del lines[b2[0] : b2[1]]
    return "\n".join(lines).rstrip("\n") + "\n"


def _env_change() -> list[tuple[str, str, str]]:
    """Codex starts MCP servers with a clean environment, so custom ledger/config paths must be passed explicitly."""
    keep = {k: os.environ[k] for k in ("OCC_OBSERVE_DB", "OCC_CONFIG", "CLAUDE_CONFIG_DIR", "CODEX_HOME") if os.environ.get(k)}
    if not keep:
        return []
    body = ", ".join(f"{k} = {json.dumps(v)}" for k, v in keep.items())
    return [("mcp_servers.occ-cost", "env", "{ " + body + " }")]


def install_codex(replace: bool, dry_run: bool) -> list[str]:
    tomllib = _tomllib()

    path = codex_dir() / "config.toml"
    text = path.read_text("utf-8") if path.exists() else ""
    if text.strip():
        tomllib.loads(text)  # refuse to touch a file that is already invalid
    occ = occ_command()
    parts = occ.strip('"').split(" -m ") if " -m " in occ else [occ.strip('"')]
    cmd = parts[0] if len(parts) == 1 else sys.executable
    args = ["mcp"] if len(parts) == 1 else ["-m", "openai_cost_calculator.observe.cli", "mcp"]
    out: list[str] = []
    m = _load_manifest()
    rec = m.setdefault("codex", {"restore": {}})
    changes = [
        ("features", "tui_extensions_statusline", "true"),
        ("mcp_servers.occ-cost", "command", json.dumps(cmd)),
        ("mcp_servers.occ-cost", "args", json.dumps(args)),
        *_env_change(),
        ("tui", "status_line_provider", '{ server = "occ-cost", tool = "statusline" }'),
    ]
    conflicts = False
    for table, key, value in changes:
        text, status, prev = toml_set(text, table, key, value, replace)
        tag = f"{table}.{key}"
        if status == "conflict":
            conflicts = True
            out.append(f"{path}: {tag} is already set ({prev.strip()}); left untouched. Re-run with --replace to swap (restorable).")
        else:
            if status in ("added", "replaced") and tag not in rec["restore"]:
                rec["restore"][tag] = prev
            out.append(f"{path}: {tag} {status}")
    tomllib.loads(text)
    if dry_run:
        return ["(dry run: nothing written)"] + out
    if not conflicts:
        _atomic(path, text if text.endswith("\n") else text + "\n")
        _save_manifest(m)
        out.append("restart Codex, then pick the provider in /statusline")
    else:
        out.append("nothing written because of the conflicts above")
    return out


def uninstall_codex() -> list[str]:
    path = codex_dir() / "config.toml"
    m = _load_manifest()
    rec = m.get("codex")
    if not path.exists() or not rec:
        return ["codex: nothing to remove"]
    text = path.read_text("utf-8")
    for tag, prev in rec["restore"].items():
        table, _, key = tag.rpartition(".")
        text = toml_unset(text, table, key, prev)
    tomllib = _tomllib()

    tomllib.loads(text)
    _atomic(path, text)
    m.pop("codex", None)
    _save_manifest(m)
    return [f"{path}: removed occ-cost provider settings"]


def install(target: str, chain: bool = False, replace: bool = False, dry_run: bool = False, enforce: bool = False, warn_hook: bool = False) -> int:
    lines: list[str] = []
    try:
        if target in ("claude", "all"):
            lines += install_claude(chain, replace, dry_run, enforce, warn_hook)
        if target in ("codex", "all"):
            lines += install_codex(replace, dry_run)
    except (ValueError, OSError) as exc:
        print(f"occ install stopped without changing anything further: {exc}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    if not dry_run:
        from . import ensure

        ensure.opt_in([t for t in ("claude", "codex") if target in (t, "all")])
    return 0


def uninstall(target: str) -> int:
    from . import ensure

    ensure.opt_out([t for t in ("claude", "codex") if target in (t, "all")])  # automatic setup must not undo this
    lines: list[str] = []
    if target in ("claude", "all"):
        lines += uninstall_claude()
    if target in ("codex", "all"):
        lines += uninstall_codex()
    print("\n".join(lines))
    print(f"Usage history kept at {default_db_path()} (delete it yourself, or `occ purge --yes`).")
    return 0
