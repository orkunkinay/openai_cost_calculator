"""Codex status line provider: a stdio MCP server using only the standard library.

Codex (>= 0.171, feature ``tui_extensions_statusline``) polls the tool's
``ui://`` resource about once a second.  Reads must be fast and cheap, so each
one does an incremental parse of only the recently-modified rollout files.
The same server exposes ``cost_status`` and ``cost_clear`` tools so the model
can be asked for them inside the agent.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from .config import Overrides, load_config, make_basis_for
from .identity import chat_labels, codex_metadata
from .refresh import schedule
from .render import render
from .snapshot import build
from .sources import codex_root
from .store import Store

STATE_KEY = "com.openai/codex-statusline-state"
URI = "ui://occ/statusline"
PROTOCOL = "2025-06-18"

TOOLS = [
    {
        "name": "statusline",
        "title": "OCC cost",
        "description": "Live cost for this Codex thread, from the local usage ledger.",
        "inputSchema": {"type": "object", "properties": {}},
        "_meta": {"openai/ui": {"entrypoints": [{"type": "statusline", "resourceUri": URI}]}},
    },
    {
        "name": "cost_status",
        "title": "Show cost",
        "description": "Report current thread, day and project cost (read-only).",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "cost_clear",
        "title": "Clear cost window",
        "description": "Start a new cost measurement window. History is kept; nothing is deleted.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
]


def _debug(obj: Any) -> None:
    path = os.environ.get("OCC_MCP_DEBUG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, default=str) + "\n")


def thread_from_state(state: Any) -> tuple[Optional[str], Optional[str]]:
    """(thread id, cwd) from Codex's statusline snapshot, tolerant of shape changes."""
    if not isinstance(state, dict):
        return None, None
    thread = state.get("thread")
    if not isinstance(thread, dict):
        return None, None
    tid = thread.get("id") or thread.get("thread_id") or thread.get("session_id")
    ws = thread.get("workspace")
    cwd = thread.get("cwd") or (
        ws.get("cwd") or ws.get("current_dir") if isinstance(ws, dict) else ws if isinstance(ws, str) else None
    )
    return (str(tid) if tid else None), (str(cwd) if cwd else None)


class Provider:
    def __init__(self) -> None:
        self.cfg = load_config()
        self.cfg_at = time.time()
        self.store = Store(timeout=0.1)
        self.basis = make_basis_for()
        self.last_state: Any = None  # Codex sends the thread snapshot only on resource reads

    def _refresh(self, tid: Optional[str]) -> Optional[dict[str, Any]]:
        if time.time() - self.cfg_at > 5:
            self.cfg, self.cfg_at = load_config(), time.time()
        overrides = Overrides(self.cfg.get("rates", {}))
        # Resumed threads stay in the directory for their creation date.
        metadata = codex_metadata(tid) if tid else None
        if metadata:
            path = metadata.get("rollout_path")
            if isinstance(path, str):
                rollout = Path(path).resolve()
                if rollout.is_relative_to((codex_root() / "sessions").resolve()) and rollout.match("rollout-*.jsonl"):
                    self.store.ingest_file(rollout, self.basis, overrides)
        self.store.codex_refresh_recent(self.basis, overrides, max_age=2 * 86400)
        return metadata

    def session_for(self, tid: Optional[str], cwd: Optional[str]) -> Optional[str]:
        if tid:  # an identified thread is never guessed: no usage yet means "waiting", not "someone else's cost"
            row = self.store.db.execute("SELECT session FROM events WHERE session=? LIMIT 1", (tid,)).fetchone()
            if not row:
                row = self.store.db.execute(
                    "SELECT session FROM events WHERE tool='codex' AND instr(source, ?) > 0 LIMIT 1", (tid,)
                ).fetchone()
            return row[0] if row else None
        q = (
            "SELECT session FROM events WHERE tool='codex' "
            + ("AND project=? " if cwd else "")
            + "ORDER BY ts DESC LIMIT 1"
        )
        row = self.store.db.execute(q, (cwd,) if cwd else ()).fetchone()
        return row[0] if row else None

    def line(self, state: Any) -> Optional[str]:
        if state is not None:
            self.last_state = state
        state = self.last_state
        tid, cwd = thread_from_state(state)
        metadata = self._refresh(tid)
        thread = state.get("thread") if isinstance(state, dict) else None
        thread = thread if isinstance(thread, dict) else {}
        session = self.session_for(tid, cwd)
        if session is None:
            return "occ: waiting for first request"
        snap = build(self.store, session, cwd, self.cfg)
        schedule(self.store, snap)
        labels = chat_labels(self.store, session, thread=thread, metadata=metadata)
        return render(snap, self.cfg, color=False, width=int(os.environ.get("OCC_WIDTH") or 0) or None, labels=labels)

    def tool(self, name: str, state: Any = None) -> str:
        if name == "cost_clear":
            tid, cwd = thread_from_state(state if state is not None else self.last_state)
            if not tid:
                return (
                    "Cannot tell which thread this is yet (no status line read happened); "
                    "nothing was cleared. Use `occ clear` in a shell."
                )
            self._refresh(tid)
            session = self.session_for(tid, cwd)
            if not session:
                return "This thread has no recorded usage yet; nothing to clear."
            self.store.clear(session, "mcp")
            return f"New measurement window started for {session[:8]}. History is untouched."
        return self.line(state) or ""


class StatusReader:
    """Keep stdio responsive while one worker owns the ledger and parses logs."""

    def __init__(self, worker: ThreadPoolExecutor) -> None:
        self.worker = worker
        self.provider: Optional[Provider] = None
        self.last_state: Any = None
        self.pending: Optional[Future[Optional[str]]] = None
        self.key: Optional[tuple[Optional[str], Optional[str]]] = None
        self.cached: Optional[str] = None

    def _run(self, name: str, state: Any) -> Optional[str]:
        # SQLite connections must be created and used on the same thread.
        if self.provider is None:
            self.provider = Provider()
        return self.provider.tool(name, state)

    def line(self, state: Any) -> str:
        if state is not None:
            self.last_state = state
        key = thread_from_state(self.last_state)
        # Keep at most one refresh in flight. A slow scan must not build a
        # queue of expired polls, or show one thread's costs in another.
        if self.pending is not None and self.pending.done():
            if self.pending.exception() is None:
                self.cached = self.pending.result()
            self.pending = None
        if self.pending is None:
            if key != self.key:
                self.cached = None
            self.key = key
            self.pending = self.worker.submit(self._run, "statusline", self.last_state)
            try:
                self.cached = self.pending.result(timeout=0.035)
                self.pending = None
                return self.cached or "occ: updating…"
            except TimeoutError:
                pass
            except Exception as exc:
                _debug({"refresh_error": type(exc).__name__})
                self.pending = None  # retry on the next poll
        if key[0] and self.key == key and self.cached:
            return self.cached
        return "occ: updating…"

    def submit_tool(self, name: str, state: Any) -> Future[Optional[str]]:
        # Explicit queries and clears require a fresh, confirmed result. Queue
        # them on the same ledger worker without stopping the stdio reader.
        current = self.last_state if state is None else state
        if name == "cost_clear":
            self.pending = None
            self.cached = None
        return self.worker.submit(self._run, name, current)


_output_lock = Lock()


def _reply(id_: Any, result: Any = None, error: Any = None) -> None:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": id_}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    with _output_lock:
        sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def handle(provider: StatusReader, req: dict[str, Any]) -> None:
    method, id_ = req.get("method"), req.get("id")
    params = req.get("params") or {}
    meta = params.get("_meta") if isinstance(params, dict) else None
    state = meta.get(STATE_KEY) if isinstance(meta, dict) else None
    if method == "initialize":
        _reply(
            id_,
            {
                "protocolVersion": params.get("protocolVersion", PROTOCOL),
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "occ-cost", "version": "1"},
            },
        )
    elif method == "tools/list":
        _reply(id_, {"tools": TOOLS})
    elif method == "tools/call":
        name = params.get("name", "")
        if name == "statusline":
            _reply(id_, {"content": [{"type": "text", "text": provider.line(state)}]})
        else:

            def completed(task: Future[Optional[str]]) -> None:
                try:
                    text = task.result()
                except Exception as exc:
                    text = f"occ error: {type(exc).__name__}: {exc}"
                _reply(id_, {"content": [{"type": "text", "text": text}]})

            provider.submit_tool(name, state).add_done_callback(completed)
    elif method == "resources/list":
        _reply(id_, {"resources": [{"uri": URI, "name": "statusline", "mimeType": "application/json"}]})
    elif method == "resources/read":
        _debug({"t": time.time(), "state": state})
        try:
            line = provider.line(state)
        except Exception as exc:
            line = f"occ: {type(exc).__name__}"
        _reply(
            id_,
            {"contents": [{"uri": params.get("uri", URI), "mimeType": "application/json", "text": json.dumps(line)}]},
        )
    elif method == "ping":
        _reply(id_, {})
    elif id_ is not None:
        _reply(id_, error={"code": -32601, "message": f"method not found: {method}"})


def serve() -> int:
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="occ-status") as worker:
        reader = StatusReader(worker)
        return _serve(reader)


def _serve(provider: StatusReader) -> int:
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            handle(provider, json.loads(raw))
        except Exception as exc:  # never die on one bad message
            _debug({"error": repr(exc)})
    return 0
