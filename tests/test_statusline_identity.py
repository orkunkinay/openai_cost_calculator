import json
import sqlite3
from contextlib import closing

import pytest

from openai_cost_calculator.observe.identity import chat_labels
from openai_cost_calculator.observe.mcp import Provider
from openai_cost_calculator.observe.render import render
from openai_cost_calculator.observe.snapshot import build
from openai_cost_calculator.observe.store import Store


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setenv("OCC_OBSERVE_DB", str(tmp_path / "ledger.db"))
    monkeypatch.setenv("OCC_CONFIG", str(tmp_path / "none.json"))
    monkeypatch.setenv("OCC_OFFLINE", "1")
    monkeypatch.setenv("OCC_WIDTH", "150")
    with closing(Store()) as db:
        yield db


def record(store, path, *records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    store.ingest_file(path, lambda e: "api_estimate")


def test_codex_side_chat_and_rename(store, tmp_path):
    record(
        store,
        tmp_path / "rollout-test.jsonl",
        {"type": "session_meta", "payload": {"id": "side", "thread_source": "tui_side_chat"}},
        {"type": "turn_context", "payload": {"model": "gpt-5.4"}},
        {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 1}}}},
    )
    assert chat_labels(store, "side") == ("gpt-5.4", "Side chat", "side")
    with closing(sqlite3.connect(tmp_path / "state_5.sqlite", isolation_level=None)) as db:
        db.execute("CREATE TABLE threads(id TEXT, name TEXT, title TEXT, model TEXT, thread_source TEXT)")
        db.execute("INSERT INTO threads VALUES('side','Review','private prompt','gpt-6.3-astra','tui_side_chat')")
        db.execute("INSERT INTO threads VALUES('main',NULL,'private prompt','gpt-5.4','user')")
        provider = Provider()
        try:
            assert "gpt-6.3-astra · Side chat · Review" in provider.line({"thread": {"id": "side"}})
            db.execute("UPDATE threads SET name='Plan' WHERE id='side'")
            assert "Side chat · Plan" in provider.line(None)
            assert chat_labels(store, "main", thread={"id": "main"}) == ("gpt-5.4", "Main", "main")
        finally:
            provider.store.close()


def test_claude_live_and_transcript_metadata(store, tmp_path):
    record(
        store,
        tmp_path / "session.jsonl",
        {"type": "custom-title", "sessionId": "abc", "customTitle": "Release prep"},
        {
            "type": "assistant",
            "sessionId": "abc",
            "requestId": "req",
            "timestamp": "2026-12-01T10:00:00Z",
            "message": {"id": "a", "model": "claude-opus-5-5", "usage": {"input_tokens": 2}},
        },
    )
    assert chat_labels(store, "abc") == ("claude-opus-5-5", "Main", "Release prep")
    live = {"model": {"display_name": "Sonnet"}, "session_name": "Fix\n\x1b[31mprices", "agent_id": "agent"}
    labels = chat_labels(store, "abc", claude=live)
    assert labels[:2] == ("Sonnet", "Subagent")
    assert "\n" not in labels[-1] and "\x1b" not in labels[-1]
    snap = build(store, "abc", None, {})
    compact = render(snap, {}, "compact", color=False, labels=labels)
    assert compact == render(snap, {}, "compact", color=False)
    for mode in ("standard", "detailed"):
        wide = render(snap, {}, mode, width=160, color=False, labels=labels)
        assert " · ".join(labels) in wide
        width = wide.index(labels[-1]) + 5
        narrow = render(snap, {}, mode, width=width, color=False, labels=labels)
        assert narrow.startswith(compact) and narrow.endswith("…") and len(narrow) <= width


def test_missing_metadata_never_guesses_side_chat_or_uses_prompt(store, tmp_path):
    (tmp_path / "state_5.sqlite").write_bytes(b"bad database")
    thread = {"id": "123456789", "model": "gpt-5.4", "title": "private prompt", "forked_from_id": "parent"}
    assert chat_labels(store, thread["id"], thread=thread) == ("gpt-5.4", "12345678")
