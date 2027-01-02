"""Incremental parsers for Claude Code transcripts and Codex rollouts.

Both parsers are read-only, resumable from a byte offset, tolerant of partial
last lines and unknown record types, and never raise on malformed input.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from .events import RequestSeen, TurnStart, UsageEvent

PARSER_VERSION = "3"  # bump when parsing rules change: stores re-read logs (dedupe keys prevent double counting)


def parse_ts(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value) / (1000.0 if value > 1e11 else 1.0)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    return 0.0


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


CHUNK_LINES = 4000


def iter_chunks(path: Path, offset: int):
    """Yield ``(lines, end_offset)`` chunks of complete lines after ``offset`` without
    loading the file into memory.  A partial last line is left for the next read."""
    if path.suffix == ".zst":
        if offset:
            return
        try:
            proc = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError:
            return
        buf: list[str] = []
        for raw in proc.stdout:  # type: ignore[union-attr]
            buf.append(raw.decode("utf-8", "replace"))
            if len(buf) >= CHUNK_LINES:
                yield buf, 0
                buf = []
        proc.wait()
        if proc.returncode == 0:
            yield buf, path.stat().st_size
        return
    try:
        handle = path.open("rb")
    except OSError:
        return
    with handle:
        handle.seek(offset)
        pos, buf = offset, []
        for raw in handle:
            if not raw.endswith(b"\n"):
                break  # partial tail
            pos += len(raw)
            buf.append(raw.decode("utf-8", "replace"))
            if len(buf) >= CHUNK_LINES:
                yield buf, pos
                buf = []
        yield buf, pos


# --- Claude Code ------------------------------------------------------------


def claude_is_prompt(record: dict[str, Any]) -> bool:
    """A genuine user prompt (not a tool result, meta or local-command record)."""
    if record.get("type") != "user" or record.get("isSidechain") or record.get("isMeta"):
        return False
    origin = record.get("origin")
    if isinstance(origin, dict) and origin.get("kind") not in (None, "human"):
        return False  # task notifications, subagent hand-backs, peer messages
    content = (record.get("message") or {}).get("content")
    if isinstance(content, str):
        return bool(content.strip()) and not content.lstrip().startswith(("<local-command", "<command-name>"))
    if isinstance(content, list):
        kinds = {b.get("type") for b in content if isinstance(b, dict)}
        return "tool_result" not in kinds and bool(kinds & {"text", "image"})
    return False


def parse_claude(lines: list[str], source: str, state: dict[str, Any]) -> tuple[list[UsageEvent], list[TurnStart], list[RequestSeen]]:
    events: list[UsageEvent] = []
    turns: list[TurnStart] = []
    seen: list[RequestSeen] = []
    is_sub = "/subagents/" in source.replace("\\", "/")
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        session = rec.get("sessionId") or rec.get("session_id")
        if not isinstance(session, str):
            continue
        kind = rec.get("type")
        if kind == "custom-title" and isinstance(rec.get("customTitle"), str):
            state["session_name"] = rec["customTitle"]
        if kind == "api-request" and isinstance(rec.get("id"), str):
            params = rec.get("params") if isinstance(rec.get("params"), dict) else {}
            seen.append(RequestSeen(rec["id"], session, parse_ts(rec.get("timestamp")), str(params.get("model") or "")))
        elif kind == "user" and claude_is_prompt(rec) and not is_sub:
            turns.append(TurnStart(session, parse_ts(rec.get("timestamp")), str(rec.get("uuid") or rec.get("promptId"))))
        elif kind == "assistant":
            msg = rec.get("message") or {}
            usage = msg.get("usage")
            model = msg.get("model")
            if not isinstance(usage, dict) or not isinstance(model, str) or model.startswith("<"):
                continue
            create = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else None
            total_create = _int(usage.get("cache_creation_input_tokens"))
            if create:
                w1h, w5m = _int(create.get("ephemeral_1h_input_tokens")), _int(create.get("ephemeral_5m_input_tokens"))
                if w1h + w5m < total_create:  # unattributed remainder is billed as 5m
                    w5m += total_create - w1h - w5m
            else:
                w1h, w5m = 0, total_create
            ident = f"{msg.get('id') or rec.get('uuid')}:{rec.get('requestId') or ''}"
            details = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
            tier = usage.get("service_tier")
            speed = usage.get("speed")
            events.append(
                UsageEvent(
                    key=f"cc:{ident}",
                    tool="claude-code",
                    session=session,
                    ts=parse_ts(rec.get("timestamp")),
                    model=model,
                    provider="anthropic",
                    input=_int(usage.get("input_tokens")),
                    cache_read=_int(usage.get("cache_read_input_tokens")),
                    cache_write_5m=w5m,
                    cache_write_1h=w1h,
                    output=_int(usage.get("output_tokens")),
                    reasoning=_int(details.get("thinking_tokens")),
                    agent=(rec.get("agentId") or "subagent") if (is_sub or rec.get("isSidechain")) else None,
                    project=rec.get("cwd"),
                    tier=speed if speed not in (None, "standard") else (tier if tier not in (None, "standard") else None),
                    source=source,
                    ref=rec.get("requestRef") if isinstance(rec.get("requestRef"), str) else None,
                )
            )
    return events, turns, seen


def claude_reported_cost(path: Path) -> Optional[float]:
    """Claude Code's own last ``cost-state`` total for a transcript (cross-check only)."""
    last = None
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if '"cost-state"' in line:
                    try:
                        last = json.loads(line).get("totalCostUSD")
                    except ValueError:
                        pass
    except OSError:
        return None
    return float(last) if isinstance(last, (int, float)) else None


# --- Codex ------------------------------------------------------------------


def parse_codex(lines: list[str], source: str, state: dict[str, Any]) -> tuple[list[UsageEvent], list[TurnStart], list[RequestSeen]]:
    events: list[UsageEvent] = []
    turns: list[TurnStart] = []
    prev = state.setdefault("total", {})
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        payload = rec.get("payload")
        if not isinstance(payload, dict):
            continue
        kind = rec.get("type")
        if kind == "session_meta":
            state["session"] = payload.get("session_id") or payload.get("id")
            state["thread"] = payload.get("id")
            state["thread_source"] = payload.get("thread_source")
            state["session_name"] = payload.get("thread_name") or payload.get("session_name")
            state["cwd"] = payload.get("cwd")
            state["provider"] = payload.get("model_provider") or "openai"
            if payload.get("thread_source") == "subagent" or payload.get("parent_thread_id"):
                state["agent"] = payload.get("agent_nickname") or payload.get("agent_path") or "subagent"
        elif kind == "turn_context":
            if isinstance(payload.get("model"), str):
                state["model"] = payload["model"]
            state["tier"] = payload.get("service_tier") or state.get("tier")
            state["root_turn"] = payload.get("root_turn_id") or payload.get("turn_id")
        elif kind == "event_msg" and payload.get("type") == "task_started" and not state.get("agent") and state.get("session"):
            turns.append(TurnStart(state["session"], parse_ts(rec.get("timestamp")), str(payload.get("turn_id") or rec.get("ordinal"))))
        elif kind == "event_msg" and payload.get("type") == "token_count":
            info = payload.get("info")
            if not isinstance(info, dict) or not state.get("session"):
                continue
            total = info.get("total_token_usage") or {}
            if not isinstance(total, dict):
                continue
            cur = {k: _int(total.get(k)) for k in ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens", "reasoning_output_tokens")}
            if cur == prev or sum(cur.values()) == 0:
                continue  # rate-limit-only or repeated snapshot
            delta = {k: max(0, v - _int(prev.get(k))) for k, v in cur.items()}
            if any(cur[k] < _int(prev.get(k)) for k in cur):  # counter reset: trust last_token_usage
                last = info.get("last_token_usage") or {}
                delta = {k: _int(last.get(k)) for k in cur}
            state["total"] = prev = cur
            cached, write = delta["cached_input_tokens"], delta["cache_write_input_tokens"]
            provider = str(state.get("provider") or "openai")
            events.append(
                UsageEvent(
                    key=f"cx:{rec.get('timestamp')}:{cur['input_tokens']}:{cur['output_tokens']}:{cur['cached_input_tokens']}",
                    tool="codex",
                    session=str(state["session"]),
                    ts=parse_ts(rec.get("timestamp")),
                    model=str(state.get("model") or "unknown"),
                    provider=provider,
                    input=max(0, delta["input_tokens"] - cached - write),
                    cache_read=cached,
                    cache_write_5m=write,
                    output=delta["output_tokens"],
                    reasoning=delta["reasoning_output_tokens"],
                    agent=state.get("agent"),
                    project=state.get("cwd"),
                    tier=state.get("tier") if state.get("tier") not in (None, "default") else None,
                    source=source,
                )
            )
    return events, turns, []


def parser_for(path: Path):
    name = path.name
    if name.startswith("rollout-") and (name.endswith(".jsonl") or name.endswith(".jsonl.zst")):
        return "codex", parse_codex
    if name.endswith(".jsonl"):
        return "claude-code", parse_claude
    return None, None


def claude_root() -> Path:
    import os

    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"


def codex_root() -> Path:
    import os

    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def iter_claude_files(session: Optional[str] = None, since: float = 0.0) -> Iterator[Path]:
    root = claude_root()
    if not root.is_dir():
        return
    for project in root.iterdir():
        if not project.is_dir():
            continue
        if session:
            main = project / f"{session}.jsonl"
            if main.exists():
                yield main
            sub = project / session / "subagents"
            if sub.is_dir():
                yield from sub.glob("*.jsonl")
            continue
        for p in list(project.glob("*.jsonl")) + list(project.glob("*/subagents/*.jsonl")):
            try:
                if p.stat().st_mtime >= since:
                    yield p
            except OSError:
                pass


def iter_codex_files(since: float = 0.0, include_archived: bool = True) -> Iterator[Path]:
    home = codex_root()
    dirs = [home / "sessions"] + ([home / "archived_sessions"] if include_archived else [])
    for d in dirs:
        if d.is_dir():
            for p in d.rglob("rollout-*.jsonl*"):
                try:
                    if p.stat().st_mtime >= since:
                        yield p
                except OSError:
                    pass


def iter_codex_recent(days: int = 2) -> Iterator[Path]:
    """Rollouts under today's and the previous days' date folders only (cheap enough to poll)."""
    from datetime import date, timedelta

    base = codex_root() / "sessions"
    today = date.today()
    for i in range(days):
        d = today - timedelta(days=i)
        folder = base / f"{d.year:04d}" / f"{d.month:02d}" / f"{d.day:02d}"
        if folder.is_dir():
            yield from folder.glob("rollout-*.jsonl")
