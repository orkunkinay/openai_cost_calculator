"""Exercise the actual stdio polling boundary with slow work and concurrent writers."""

import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, timedelta

import pytest

from openai_cost_calculator.observe import mcp
from openai_cost_calculator.observe.store import Store


@pytest.fixture
def reader(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setenv("OCC_OBSERVE_DB", str(tmp_path / "usage.sqlite"))
    monkeypatch.setenv("OCC_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("OCC_OFFLINE", "1")
    with ThreadPoolExecutor(max_workers=1) as pool:
        yield mcp.StatusReader(pool)


def poll(reader, tid, capsys):
    params = {"_meta": {mcp.STATE_KEY: {"thread": {"id": tid}}}}
    start = time.monotonic()
    mcp.handle(reader, {"method": "resources/read", "id": 7, "params": params})
    assert time.monotonic() - start < 0.5
    result = json.loads(capsys.readouterr().out)
    return json.loads(result["result"]["contents"][0]["text"])


def test_blocked_scan_reuses_only_same_thread_and_does_not_queue(reader, monkeypatch, capsys):
    blocked = threading.Event()
    release = threading.Event()
    calls = []

    def scan(self, state):
        tid, _ = mcp.thread_from_state(state)
        calls.append(tid)
        if len(calls) == 2:
            blocked.set()
            assert release.wait(3)
        return f"{tid} cost"

    monkeypatch.setattr(mcp.Provider, "line", scan)
    try:
        assert poll(reader, "a", capsys) == "a cost"
        assert poll(reader, "a", capsys) == "a cost"
        assert blocked.wait(1)
        for _ in range(20):
            assert poll(reader, "a", capsys) == "a cost"
            assert poll(reader, "b", capsys) == "occ: updating…"
        assert calls == ["a", "a"]
    finally:
        release.set()
    reader.worker.submit(lambda: None).result(timeout=2)
    assert poll(reader, "b", capsys) == "b cost"


def test_locked_ledger_and_resumed_old_thread(reader, tmp_path, capsys):
    folder = tmp_path / "sessions" / (date.today() - timedelta(days=10)).strftime("%Y/%m/%d")
    folder.mkdir(parents=True)
    path = folder / "rollout-old.jsonl"
    with closing(sqlite3.connect(tmp_path / "state_5.sqlite")) as db:
        db.execute("CREATE TABLE threads(id TEXT, rollout_path TEXT, name TEXT)")
        db.execute("INSERT INTO threads VALUES('old', ?, 'Resumed')", (str(path),))
        db.commit()
    data = [
        {"type": "session_meta", "payload": {"id": "old"}},
        {"type": "turn_context", "payload": {"model": "gpt-6.3-astra"}},
        {
            "type": "event_msg",
            "timestamp": "2026-12-30T10:00:00Z",
            "payload": {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 125000}}},
        },
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in data))
    with closing(Store()) as writer:
        writer.db.execute("BEGIN IMMEDIATE")
        try:
            assert poll(reader, "old", capsys) == "occ: updating…"
            assert poll(reader, "old", capsys) == "occ: updating…"
        finally:
            writer.db.execute("ROLLBACK")
        reader.worker.submit(lambda: None).result(timeout=2)
        line = poll(reader, "old", capsys)
        assert "$1.00" in line and "Resumed" in line
        assert writer.totals().events == 1


def test_explicit_query_does_not_block_status_reads(reader, monkeypatch, capsys):
    release = threading.Event()

    def query(self, name, state):
        if name == "cost_status":
            assert release.wait(3)
            return "confirmed"
        return "fresh"

    monkeypatch.setattr(mcp.Provider, "tool", query)
    try:
        mcp.handle(reader, {"method": "tools/call", "id": 1, "params": {"name": "cost_status"}})
        assert poll(reader, "a", capsys) == "occ: updating…"
    finally:
        release.set()
    reader.worker.submit(lambda: None).result(timeout=2)
    response = json.loads(capsys.readouterr().out)
    assert response["id"] == 1 and response["result"]["content"][0]["text"] == "confirmed"
    assert poll(reader, "a", capsys) == "fresh"
