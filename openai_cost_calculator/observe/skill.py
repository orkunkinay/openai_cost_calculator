"""Install the packaged ``occ`` agent skill into the places agents discover skills.

The canonical skill ships inside this package (``openai_cost_calculator/skill/occ``) so the
installed CLI and the skill can never drift: the skill describes exactly this version.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from .install import _load_manifest, _save_manifest, claude_dir

MARKER = ".occ-managed"


def packaged() -> Path:
    return Path(__file__).resolve().parent.parent / "skill" / "occ"


def digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != MARKER and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def targets(agent: str, project: bool) -> dict[str, Path]:
    """Where each agent family discovers skills.  Codex and most other Agent Skills clients read
    ``.agents/skills``; Claude Code reads ``.claude/skills``."""
    out: dict[str, Path] = {}
    if agent in ("claude", "all"):
        out["claude"] = (Path.cwd() / ".claude" / "skills" if project else claude_dir() / "skills") / "occ"
    if agent in ("codex", "all"):
        base = Path(os.environ.get("OCC_AGENTS_SKILLS_DIR") or (Path.cwd() / ".agents" / "skills" if project else Path.home() / ".agents" / "skills"))
        out["codex"] = base / "occ"
    return out


def status(agent: str = "all", project: bool = False) -> dict[str, dict]:
    src = packaged()
    want = digest(src) if src.is_dir() else None
    res = {}
    for name, dest in targets(agent, project).items():
        if not dest.exists():
            res[name] = {"path": str(dest), "state": "missing"}
        elif not (dest / MARKER).exists():
            res[name] = {"path": str(dest), "state": "foreign", "note": "a different `occ` skill exists; not touched"}
        else:
            res[name] = {"path": str(dest), "state": "current" if digest(dest) == want else "outdated"}
    return res


def install(agent: str = "all", project: bool = False) -> list[str]:
    src = packaged()
    if not (src / "SKILL.md").exists():
        raise FileNotFoundError(f"packaged skill missing at {src}")
    want, out = digest(src), []
    m = _load_manifest()
    rec = m.setdefault("skill", {})
    for name, dest in targets(agent, project).items():
        if dest.exists() and not (dest / MARKER).exists():
            out.append(f"{dest}: a skill named occ that this tool did not create is already there; left untouched")
            continue
        if dest.exists() and digest(dest) == want:
            out.append(f"{dest}: already up to date")
            continue
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (dest / MARKER).write_text(want + "\n")
        rec[name + ("-project" if project else "")] = str(dest)
        out.append(f"{dest}: installed")
    _save_manifest(m)
    return out


def uninstall(agent: str = "all", project: bool = False) -> list[str]:
    out = []
    m = _load_manifest()
    for name, dest in targets(agent, project).items():
        if dest.exists() and (dest / MARKER).exists():
            shutil.rmtree(dest)
            out.append(f"{dest}: removed")
            m.get("skill", {}).pop(name + ("-project" if project else ""), None)
        elif dest.exists():
            out.append(f"{dest}: not ours; left untouched")
    if not m.get("skill"):
        m.pop("skill", None)
    _save_manifest(m)
    return out or ["no occ skill installed by this tool"]


def skill_main(action: str, agent: str, project: bool, as_json: bool) -> int:
    if action == "path":
        print(packaged())
        return 0
    if action == "status":
        res = status(agent, project)
        print(json.dumps(res, indent=2) if as_json else "\n".join(f"{k}: {v['state']} ({v['path']})" for k, v in res.items()))
        return 0
    lines = (install if action == "install" else uninstall)(agent, project)
    print(json.dumps(lines, indent=2) if as_json else "\n".join(lines))
    if action == "install":
        print("Restart the agent (or run /reload-skills in Claude Code) so it discovers the skill.", file=sys.stderr)
    return 0
