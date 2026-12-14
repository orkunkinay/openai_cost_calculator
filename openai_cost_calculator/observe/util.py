"""Small helpers shared by the CLI surface."""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timedelta
from typing import Any, Optional

_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]|\x1b\[[0-9;?]*[ -/]*[@-~]")


def clean(value: Any, limit: int = 80) -> str:
    """Make log-derived text (project paths, model names, labels, error text) safe to print and to
    hand to an AI agent: no control or escape sequences, no line breaks, bounded length.  It is
    still *data*; nothing in it is an instruction."""
    text = _CTRL.sub("", str(value)).replace("\n", " ").replace("\r", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


OWN_SESSION_VARS = ("CLAUDE_CODE_SESSION_ID", "CODEX_THREAD_ID", "CODEX_SESSION_ID")


def own_session() -> Optional[str]:
    """The calling agent's own session id when it exports one (exact; never guessed)."""
    found = {os.environ[v] for v in OWN_SESSION_VARS if os.environ.get(v)}
    # Two different agents' ids (e.g. Codex launched from Claude Code): ambiguous, so say nothing rather than guess.
    return found.pop() if len(found) == 1 else None


def parse_when(text: str, now: Optional[float] = None) -> float:
    """``2h``, ``30m``, ``3d``, ``today``, ``yesterday``, ``2026-12-14`` or ISO time -> epoch seconds."""
    now = now or time.time()
    t = text.strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhdw])", t)
    if m:
        return now - float(m.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}[m.group(2)]
    midnight = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    if t == "today":
        return midnight.timestamp()
    if t == "yesterday":
        return (midnight - timedelta(days=1)).timestamp()
    try:
        return datetime.fromisoformat(text.strip().replace("Z", "+00:00")).timestamp()
    except ValueError as exc:
        raise ValueError(f"cannot understand time {text!r}: use 2h, 30m, 3d, today, yesterday or an ISO date") from exc
