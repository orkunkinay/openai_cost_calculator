"""Status line cache recovery without network access."""

import json
import time
from unittest.mock import Mock

import pytest

from openai_cost_calculator.catalog import BUNDLED_DATA_DIR
from openai_cost_calculator.observe import refresh
from openai_cost_calculator.observe.events import UsageEvent
from openai_cost_calculator.observe.render import render
from openai_cost_calculator.observe.snapshot import build
from openai_cost_calculator.observe.store import Store


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("OCC_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.delenv("OCC_OFFLINE", raising=False)
    db = Store(tmp_path / "events.db")
    yield db
    db.close()


def record(store, key, model, provider="openai"):
    event = UsageEvent(key, "codex", "session", time.time(), model, provider, input=125_000)
    store._write([event], [], lambda e: "api_estimate", None)


def snapshot(store):
    return build(store, "session", None, {})


def test_missing_and_partial_totals_schedule_once_per_provider(store, monkeypatch):
    start = Mock()
    monkeypatch.setattr(refresh.subprocess, "Popen", start)
    record(store, "one", "gpt-6.3-astra")
    refresh.schedule(store, snapshot(store))
    start.assert_not_called()
    record(store, "two", "unpublished")
    record(store, "three", "unknown", "private-gateway")
    assert "+" in render(snapshot(store), {}, color=False)
    monkeypatch.setenv("OCC_OFFLINE", "1")
    refresh.schedule(store, snapshot(store))
    start.assert_not_called()
    monkeypatch.delenv("OCC_OFFLINE")
    refresh.schedule(store, snapshot(store))
    refresh.schedule(store, snapshot(store))
    start.assert_called_once()
    assert start.call_args.args[0][-2:] == [str(store.path.resolve()), "openai"]


def test_recover_missing_and_reuse_cache_without_changing_paid_rows(store, monkeypatch):
    record(store, "missing", "new-model")
    assert render(snapshot(store), {}, color=False).startswith("n/a")
    record(store, "known", "gpt-6.3-astra")
    known = tuple(store.db.execute("SELECT * FROM events WHERE key='known'").fetchone())
    data = json.loads((BUNDLED_DATA_DIR / "openai.json").read_text())
    data["models"] = [dict(next(m for m in data["models"] if m["id"] == "gpt-6.3-astra"), id="new-model")]
    get = Mock(return_value=Mock(content=json.dumps(data).encode()))
    monkeypatch.setattr("requests.get", get)
    refresh.refresh(store, "openai")
    get.assert_called_once_with(f"{refresh.BASE}/openai.json", timeout=8)
    assert tuple(store.db.execute("SELECT * FROM events WHERE key='known'").fetchone()) == known
    assert snapshot(store).window.complete and snapshot(store).window.cost == 2
    record(store, "later", "new-model")
    assert snapshot(store).window.cost == 3
    record(store, "other", "still-unpriced")
    get.return_value.content = b"{}"
    with pytest.raises(ValueError):
        refresh.refresh(store, "openai")
    assert refresh.cached_catalog(store, "openai") is not None
    assert snapshot(store).window.unpriced == 1


def test_package_update_recovers_without_download(store, monkeypatch):
    record(store, "one", "gpt-6.3-astra")
    store.db.execute("UPDATE events SET cost=NULL,cost_pico=NULL,status='unpriced'")
    get = Mock()
    monkeypatch.setattr("requests.get", get)
    refresh.refresh(store, "openai")
    get.assert_not_called()
    assert snapshot(store).window.cost == 1
