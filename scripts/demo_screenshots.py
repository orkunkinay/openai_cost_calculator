#!/usr/bin/env python3
"""Build a synthetic ledger (fake projects, deterministic) and render the docs screenshots.

Nothing private is read: logs are generated in a temp dir and the real home is never touched.
Usage: python scripts/demo_screenshots.py docs/assets
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/assets")
OUT.mkdir(parents=True, exist_ok=True)
root = Path(tempfile.mkdtemp())
claude, codex, state = root / "claude", root / "codex", root / "state"
now = time.time()


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat().replace("+00:00", "Z")


def cc_session(sid, project, start, turns, model="claude-opus-5-5", sub=None):
    lines = []
    t = start
    for i, (out, fresh, read, write) in enumerate(turns):
        lines.append(json.dumps({"type": "user", "sessionId": sid, "timestamp": iso(t), "uuid": f"{sid}-u{i}", "origin": {"kind": "human"},
                                 "message": {"role": "user", "content": f"task {i}"}}))
        for j in range(3):
            t += 7
            lines.append(json.dumps({"type": "api-request", "sessionId": sid, "id": f"{sid}-r{i}{j}", "timestamp": iso(t), "params": {"model": model}}))
            lines.append(json.dumps({"type": "assistant", "sessionId": sid, "timestamp": iso(t + 2), "cwd": project, "requestId": f"q{sid}{i}{j}",
                                     "requestRef": f"{sid}-r{i}{j}", "uuid": f"{sid}-a{i}{j}",
                                     "message": {"id": f"m{sid}{i}{j}", "model": model, "usage": {
                                         "input_tokens": fresh, "cache_read_input_tokens": read + j * 4000, "cache_creation_input_tokens": write,
                                         "cache_creation": {"ephemeral_5m_input_tokens": write, "ephemeral_1h_input_tokens": 0}, "output_tokens": out}}}))
        t += 60
    d = claude / "projects" / project.replace("/", "-")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sid}.jsonl").write_text("\n".join(lines) + "\n")
    if sub:
        sd = d / sid / "subagents"
        sd.mkdir(parents=True)
        (sd / "agent-a1.jsonl").write_text(json.dumps({"type": "assistant", "sessionId": sid, "agentId": "a1", "isSidechain": True, "timestamp": iso(start + 30), "cwd": project,
            "requestId": "qs1", "uuid": "s1", "message": {"id": "ms1", "model": "claude-haiku-5-5", "usage": {"input_tokens": 900, "output_tokens": 600, "cache_read_input_tokens": 20000}}}) + "\n")


def cx_session(sid, project, start, usage):
    day = codex / "sessions" / datetime.fromtimestamp(start).strftime("%Y/%m/%d")
    day.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"type": "session_meta", "payload": {"id": sid, "session_id": sid, "cwd": project, "model_provider": "openai"}}),
             json.dumps({"type": "turn_context", "payload": {"model": "gpt-5.4", "turn_id": "t1"}}),
             json.dumps({"timestamp": iso(start), "type": "event_msg", "payload": {"type": "task_started", "turn_id": "t1"}})]
    tot = [0, 0, 0]
    for i, (inp, cached, out) in enumerate(usage):
        tot = [tot[0] + inp, tot[1] + cached, tot[2] + out]
        lines.append(json.dumps({"timestamp": iso(start + 20 * (i + 1)), "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {
            "input_tokens": tot[0], "cached_input_tokens": tot[1], "output_tokens": tot[2], "reasoning_output_tokens": 0}}}}))
    (day / f"rollout-{sid}.jsonl").write_text("\n".join(lines) + "\n")


H = 3600
cc_session("c0ffee01-aaaa", "/home/dev/acme-api", now - 5 * H, [(900, 6, 30000, 9000), (1400, 5, 62000, 4000), (700, 4, 80000, 2500)], sub=True)
cc_session("c0ffee02-bbbb", "/home/dev/web-dashboard", now - 30 * H, [(2200, 8, 15000, 22000), (1800, 6, 40000, 3000)])
cc_session("c0ffee03-cccc", "/home/dev/acme-api", now - 3 * 86400, [(3000, 9, 20000, 30000), (2500, 7, 70000, 6000)])
cx_session("5e5510001-dddd", "/home/dev/acme-api", now - 2 * H, [(18000, 0, 400), (21000, 15000, 800), (24000, 21000, 650), (28000, 25000, 1200)])
cx_session("5e5510002-eeee", "/home/dev/data-pipeline", now - 50 * H, [(30000, 0, 2500), (45000, 30000, 3000), (52000, 47000, 1800)])
env = {**os.environ, "CLAUDE_CONFIG_DIR": str(claude), "CODEX_HOME": str(codex), "OCC_OBSERVE_DB": str(state / "observe.sqlite3"),
       "OCC_CONFIG": str(root / "cfg.json"), "TERM": "xterm-256color", "HOME": str(root), "XDG_STATE_HOME": str(state)}
env.pop("NO_COLOR", None)
occ = [sys.executable, "-m", "openai_cost_calculator.observe.cli"]


def run(*args, extra=None, stdin=None):
    return subprocess.run(occ + list(args), env={**env, **(extra or {})}, capture_output=True, text=True, input=stdin).stdout.rstrip("\n")


def shot(name, title, text):
    tmp = root / f"{name}.ansi"
    tmp.write_text(text + "\n")
    subprocess.run([sys.executable, str(Path(__file__).parent / "ansi_to_svg.py"), str(tmp), str(OUT / f"{name}.svg"), title], check=True)


run("reindex")
sid = "c0ffee01-aaaa"
payload = json.dumps({"session_id": sid, "transcript_path": str(next(claude.glob(f"projects/*/{sid}.jsonl"))), "workspace": {"current_dir": "/home/dev/acme-api"}})
run("budget", "set", "day", "8")
bar = "─" * 78
def box(line): return f"{bar}\n\x1b[2m>\x1b[0m\n{bar}\n  {line}\n  \x1b[2m⏵⏵ accept edits on (shift+tab to cycle)\x1b[0m"
shot("modes", "Claude Code status line: compact, standard, detailed",
     "\n\n".join(f"\x1b[2m# display.mode = {m}\x1b[0m\n  " + run("statusline", "--mode", m, stdin=payload, extra={"OCC_WIDTH": "100"}) for m in ("compact", "standard", "detailed")))
run("clear", extra={"CLAUDE_CODE_SESSION_ID": sid})
shot("clear", "occ clear: a new window, history untouched",
     "\x1b[2m$ occ clear\x1b[0m\n" + run("clear", extra={"CLAUDE_CODE_SESSION_ID": sid}) + "\n\n\x1b[2m# status line afterwards\x1b[0m\n  " + run("statusline", stdin=payload) +
     "\n\n\x1b[2m$ occ history --by day --days 7\x1b[0m\n" + run("history", "--by", "day", "--days", "7"))
shot("history", "occ history", "\x1b[2m$ occ history --by model --days 7\x1b[0m\n" + run("history", "--by", "model", "--days", "7") + "\n\n\x1b[2m$ occ history --by project\x1b[0m\n" + run("history", "--by", "project"))
shot("dashboard", "occ dashboard", run("dashboard", "--once"))
shot("pricing", "occ pricing: the rates applied, with provenance", "\x1b[2m$ occ pricing claude-opus\x1b[0m\n" + run("pricing", "claude-opus"))
doc = run("doctor").replace(str(root), "~")
shot("doctor", "occ doctor", "\x1b[2m$ occ doctor\x1b[0m\n" + doc)
print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
