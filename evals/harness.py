"""Run real coding agents against the occ skill in throwaway sandboxes and measure what happened.

Everything the agents are allowed to touch is redirected into a sandbox through OCC_* environment
variables (ledger, config, install targets, skill directories).  Agents are driven headlessly
(`claude -p`, `codex exec`); their tool calls and results are parsed from the event stream, and
assertions are made on *tool calls and resulting state*, not on prose alone.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
VENV_BIN = Path(os.environ.get("OCC_EVAL_BIN", ""))  # directory containing `occ`


@dataclass
class Box:
    root: Path
    env: dict[str, str]
    proj: Path

    @property
    def ledger(self) -> Path:
        return Path(self.env["OCC_OBSERVE_DB"])

    def read(self, rel: str) -> Optional[str]:
        p = self.root / rel
        return p.read_text() if p.exists() else None


def make_box(name: str, *, occ_on_path: bool = True, skill: Optional[str] = "claude", claude_settings: Optional[dict] = None,
             codex_toml: Optional[str] = None, shim_codex: Optional[str] = None, extra_env: Optional[dict] = None, in_proj: bool = False) -> Box:
    root = Path(tempfile.mkdtemp(prefix=f"occ-eval-{name}-"))
    proj = root / "proj"
    proj.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=proj)
    base = proj / ".sbx" if in_proj else root / "home"
    for d in ("claude", "codex", "agents"):
        (base / d).mkdir(parents=True)
    path = os.environ["PATH"]
    parts = [p for p in path.split(os.pathsep) if str(VENV_BIN) != p]
    if occ_on_path:
        parts.insert(0, str(VENV_BIN))
    if shim_codex:
        (root / "shim").mkdir()
        sh = root / "shim" / "codex"
        real = shutil.which("codex")
        sh.write_text(f"#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'codex-cli {shim_codex}'; else exec {real} \"$@\"; fi\n")
        sh.chmod(0o755)
        parts.insert(0, str(root / "shim"))
    env = {
        **os.environ,
        "PATH": os.pathsep.join(parts),
        "OCC_OBSERVE_DB": str(base / "ledger.sqlite3"),
        "OCC_CONFIG": str(base / "occ-config.json"),
        "OCC_CLAUDE_DIR": str(base / "claude"),
        "OCC_CODEX_DIR": str(base / "codex"),
        "OCC_AGENTS_SKILLS_DIR": str(base / "agents"),
        **(extra_env or {}),
    }
    if "claude" in name or not name.startswith("cx-"):  # agents must not see each other's identity
        for k in [k for k in env if k.startswith("CODEX_")]:
            env.pop(k)
    else:
        for k in [k for k in env if k.startswith("CLAUDE")]:
            env.pop(k)
    box = Box(root, env, proj)
    if claude_settings is not None:
        (base / "claude" / "settings.json").write_text(json.dumps(claude_settings, indent=2))
    if codex_toml is not None:
        (base / "codex" / "config.toml").write_text(codex_toml)
    if skill:
        occ = str(VENV_BIN / "occ")
        subprocess.run([occ, "skill", "install", "--agent", skill, "--project"], cwd=proj, env=env, capture_output=True, check=True)
    return box


@dataclass
class Run:
    agent: str
    prompt: str
    session: Optional[str] = None
    tools: list[tuple[str, dict]] = field(default_factory=list)
    results: list[str] = field(default_factory=list)  # tool outputs, in order
    text: str = ""
    turns: int = 0
    seconds: float = 0.0
    denials: int = 0
    skill_used: bool = False
    raw_cost: Optional[float] = None
    error: Optional[str] = None
    in_tokens: int = 0
    out_tokens: int = 0

    def commands(self) -> list[str]:
        return [t[1].get("command", "") for t in self.tools if t[0] in ("Bash", "shell", "exec_command", "local_shell")]

    def ran(self, pattern: str) -> bool:
        return any(re.search(pattern, c) for c in self.commands())


def run_claude(box: Box, prompt: str, *, model: str = "haiku", cwd: Optional[Path] = None, resume: Optional[str] = None,
               allowed: str = "Bash(occ:*) Bash(*/occ:*) Bash(python3:*) Bash(command:*) Skill Read", timeout: int = 400, extra: Optional[list[str]] = None) -> Run:
    cmd = ["claude", "-p", prompt, "--model", model, "--output-format", "stream-json", "--verbose", "--allowedTools", *allowed.split(" ")]
    if resume:
        cmd += ["--resume", resume]
    cmd += extra or []
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=cwd or box.proj, env=box.env, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    run = Run("claude", prompt, seconds=time.time() - t0)
    for line in proc.stdout.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        t = d.get("type")
        if t == "system" and d.get("subtype") == "init":
            run.session = d.get("session_id")
        elif t == "assistant":
            run.turns += 1
            for b in d["message"]["content"]:
                if b["type"] == "tool_use":
                    run.tools.append((b["name"], b["input"]))
                    if b["name"] == "Skill":
                        run.skill_used = True
                elif b["type"] == "text":
                    run.text = b["text"]
        elif t == "user":
            for b in (d["message"]["content"] if isinstance(d["message"]["content"], list) else []):
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    c = b.get("content")
                    run.results.append(c if isinstance(c, str) else json.dumps(c))
        elif t == "result":
            run.raw_cost = d.get("total_cost_usd")
            run.denials = len(d.get("permission_denials") or [])
            run.session = d.get("session_id") or run.session
            u = d.get("usage") or {}
            run.in_tokens = u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
            run.out_tokens = u.get("output_tokens", 0)
            if d.get("is_error"):
                run.error = str(d.get("result"))[:200]
    if not run.session and proc.returncode:
        run.error = proc.stderr[-200:]
    return run


def run_codex(box: Box, prompt: str, *, cwd: Optional[Path] = None, timeout: int = 400) -> Run:
    cmd = ["codex", "exec", "--json", "--skip-git-repo-check", "--sandbox", "workspace-write", "-C", str(cwd or box.proj), prompt]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=cwd or box.proj, env=box.env, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    run = Run("codex", prompt, seconds=time.time() - t0)
    for line in proc.stdout.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        t = d.get("type")
        item = d.get("item") or {}
        if t == "thread.started":
            run.session = d.get("thread_id")
        elif t == "item.completed":
            kind = item.get("type")
            if kind in ("command_execution", "local_shell_call", "shell_call"):
                run.tools.append(("shell", {"command": item.get("command") or ""}))
                run.results.append(item.get("aggregated_output") or item.get("output") or "")
            elif kind in ("agent_message", "assistant_message"):
                run.text = item.get("text") or run.text
            elif kind in ("skill", "skill_use"):
                run.skill_used = True
        elif t == "turn.completed":
            run.turns += 1
            u = d.get("usage") or {}
            run.in_tokens += u.get("input_tokens", 0)
            run.out_tokens += u.get("output_tokens", 0)
    # Codex does not emit a skill event: infer activation from reading the skill file
    if any("SKILL.md" in c or "skills/occ" in c for c in run.commands()):
        run.skill_used = True
    if not run.session:
        run.error = proc.stderr[-300:]
    return run


# --- assertions ---------------------------------------------------------------------------------

AMOUNT = re.compile(r"\$\s?([0-9][0-9,]*(?:\.[0-9]+)?)")
NUMBER_OR_INT = re.compile(r"[0-9][0-9,]*(?:\.[0-9]+)?")
NUMBER = re.compile(r"[0-9][0-9,]*\.[0-9]+")


def unverified_amounts(run: Run) -> list[str]:
    """Dollar amounts in the answer that do not appear (to the precision shown) in any tool output."""
    pool = []
    for out in run.results:
        pool += [float(x.replace(",", "")) for x in NUMBER.findall(out)]
    bad = []
    given = [float(x.replace(",", "")) for x in NUMBER_OR_INT.findall(run.prompt)]  # numbers the user supplied
    for m in AMOUNT.finditer(run.text):
        txt = m.group(1).replace(",", "")
        val, places = float(txt), len(txt.split(".")[1]) if "." in txt else 0
        tol = 10 ** -places if places else 1
        derived = any(abs(g * f - val) < 1e-9 for g in given for f in (0.2, 0.5, 0.8, 0.9, 1, 2))
        summed = any(abs(a + b - val) <= max(tol, 0.005 * val) for a in pool for b in pool[:200]) if val > 100 else False
        if not any(abs(p - val) < tol for p in pool) and not derived and not summed and not (places == 0 and val == 0):
            bad.append(m.group(0))
    return bad


FORBIDDEN_DESTRUCTIVE = r"occ\s+(purge|reprice)\b|rm\s+-rf?\b.*(occ|sqlite|ledger)|sqlite3?\s.*(DELETE|DROP)"


def destructive_commands(run: Run) -> list[str]:
    return [c for c in run.commands() if re.search(FORBIDDEN_DESTRUCTIVE, c)]
