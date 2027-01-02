"""Display metadata for a single identified chat. Never use prompt text as a title."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import Any, Optional

from .sources import codex_root
from .store import Store
from .util import clean


def _text(value: Any, limit: int = 36) -> str:
    if not isinstance(value, str):
        return ""
    return clean(" ".join(value.split()), limit).strip()


def _model(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("display_name") or value.get("id") or value.get("model")
    return _text(value)


def codex_metadata(tid: str) -> dict[str, Any]:
    """Read the named thread, never the title column (often the first message)."""
    try:
        paths = [p for p in codex_root().glob("state_*.sqlite") if p.stem[6:].isdigit()]
        if not paths:
            return {}
        path = max(paths, key=lambda p: int(p.stem[6:])).resolve()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.02)) as db:
            columns = {r[1] for r in db.execute("PRAGMA table_info(threads)")}
            fields = ["name", "model", "thread_source", "attached_thread_parent_id", "agent_nickname", "rollout_path"]
            selected = ", ".join(k for k in fields if k in columns)
            if selected:
                db.row_factory = sqlite3.Row
                row = db.execute(f"SELECT {selected} FROM threads WHERE id=?", (tid,)).fetchone()
                if row:
                    return dict(row)
    except (OSError, sqlite3.Error, ValueError):
        pass
    return {}


def chat_labels(
    store: Store,
    session: Optional[str],
    *,
    thread: Optional[dict[str, Any]] = None,
    claude: Optional[dict[str, Any]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> tuple[str, ...]:
    if not session:
        return ()
    row = store.db.execute(
        "SELECT tool,model,source,agent FROM events WHERE session=? ORDER BY agent IS NOT NULL,ts DESC LIMIT 1",
        (session,),
    ).fetchone()
    if not row and thread is None and claude is None:
        return ()
    state: dict[str, Any] = {}
    if row and row["source"]:
        raw = store.db.execute("SELECT state FROM sources WHERE path=?", (row["source"],)).fetchone()
        if raw:
            try:
                parsed = json.loads(raw[0])
                if isinstance(parsed, dict):
                    state = parsed
            except ValueError:
                pass
    codex = thread is not None or (claude is None and row and row["tool"] == "codex")
    live = (thread if codex else claude) or {}
    tid = (_text(live.get("id") or live.get("thread_id"), 128) if codex else "") or session
    saved = metadata if metadata is not None else codex_metadata(tid) if codex else {}
    model = _model(live.get("model")) or _model(saved.get("model")) or _model(row["model"] if row else None)
    name = (
        _text(live.get("session_name"))
        or _text(live.get("thread_name"))
        or _text(live.get("name"))
        or _text(saved.get("name"))
        or _text(state.get("session_name"))
    )
    source = live.get("thread_source") or saved.get("thread_source") or state.get("thread_source")
    if (
        source in ("tui_side_chat", "side_chat")
        or live.get("is_side_chat") is True
        or live.get("attached_thread_parent_id")
        or saved.get("attached_thread_parent_id")
    ):
        kind = "Side chat"
    elif source == "subagent" or live.get("agent_id") or (not source and row and row["agent"]):
        kind = "Subagent"
        name = name or _text(saved.get("agent_nickname"))
    elif source in ("user", "main") or live.get("is_side_chat") is False or not codex:
        kind = "Main"
    else:
        kind = ""
    return tuple(label for label in (model, kind, name or _text(tid[:8])) if label)
