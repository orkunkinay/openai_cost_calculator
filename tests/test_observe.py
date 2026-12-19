from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from openai_cost_calculator import calculate_cost
from openai_cost_calculator.observe import install as inst
from openai_cost_calculator.observe.config import Overrides, make_basis_for
from openai_cost_calculator.observe.render import money, render
from openai_cost_calculator.observe.snapshot import build
from openai_cost_calculator.observe.sources import parse_claude, parse_codex
from openai_cost_calculator.observe.store import Store

CFG = {"display": {"mode": "standard", "precision": 2, "color": "never", "currency": "$"}, "budgets": {"warn_at": 0.8}}
SESSION = "sess-1"


def cc_assistant(msg_id, out, ts="2026-12-01T10:00:00Z", model="claude-opus-5-5", **extra):
    usage = {"input_tokens": 3, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 500,
             "cache_creation": {"ephemeral_1h_input_tokens": 500, "ephemeral_5m_input_tokens": 0}, "output_tokens": out}
    return json.dumps({"type": "assistant", "sessionId": SESSION, "requestId": "req_" + msg_id, "timestamp": ts, "cwd": "/p",
                       "uuid": "u" + msg_id + str(out), "message": {"id": msg_id, "model": model, "usage": usage}, **extra})


def cc_user(text, ts):
    return json.dumps({"type": "user", "sessionId": SESSION, "timestamp": ts, "uuid": "p" + ts, "message": {"role": "user", "content": text}})


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "o.sqlite3")
    yield s
    s.close()


def ingest(store, path: Path, lines):
    path.write_text("\n".join(lines) + "\n")
    return store.ingest_file(path, make_basis_for(), Overrides({}))


def test_streamed_lines_of_one_request_count_once_with_final_usage(store, tmp_path):
    ingest(store, tmp_path / "a.jsonl", [cc_assistant("m1", 10), cc_assistant("m1", 10), cc_assistant("m1", 250)])
    t = store.totals()
    assert t.events == 1 and t.output == 250
    expected = calculate_cost("anthropic", "claude-opus-5-5", input_tokens=3, cached_input_tokens=1000, cache_write_1h_tokens=500, output_tokens=250,
                              at=None).total
    assert t.cost == expected  # engine is the only source of prices


def test_same_request_in_a_second_file_is_not_double_counted(store, tmp_path):
    ingest(store, tmp_path / "a.jsonl", [cc_assistant("m1", 50)])
    ingest(store, tmp_path / "b.jsonl", [cc_assistant("m1", 50)])  # resume/fork copy
    assert store.totals().events == 1


def test_incremental_ingest_only_reads_new_complete_lines(store, tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(cc_assistant("m1", 5) + "\n" + cc_assistant("m2", 5)[:40])  # partial tail
    store.ingest_file(p, make_basis_for())
    assert store.totals().events == 1
    p.write_text(cc_assistant("m1", 5) + "\n" + cc_assistant("m2", 5) + "\n")
    store.ingest_file(p, make_basis_for())
    assert store.totals().events == 2


def test_unknown_model_is_unpriced_never_zero(store, tmp_path):
    ingest(store, tmp_path / "a.jsonl", [cc_assistant("m1", 5, model="claude-mystery-9")])
    t = store.totals()
    assert t.unpriced == 1 and t.cost == 0
    snap = build(store, SESSION, "/p", CFG)
    line = render(snap, CFG, "standard", color=False)
    assert line.startswith("n/a") and "unpriced" in line and "$0" not in line.split(" · ")[0]


def test_partial_pricing_is_flagged_with_plus(store, tmp_path):
    ingest(store, tmp_path / "a.jsonl", [cc_assistant("m1", 5), cc_assistant("m2", 5, model="claude-mystery-9")])
    line = render(build(store, SESSION, "/p", CFG), CFG, "compact", color=False)
    assert line.endswith("+")


def test_subagent_file_is_attributed_and_counted(store, tmp_path):
    d = tmp_path / "proj" / SESSION / "subagents"
    d.mkdir(parents=True)
    ingest(store, d / "agent-x.jsonl", [cc_assistant("s1", 5, agentId="ax", isSidechain=True)])
    snap = build(store, SESSION, "/p", CFG)
    assert snap.subagents.events == 1 and snap.session_all.events == 1


def test_clear_starts_a_window_without_deleting_history(store, tmp_path):
    ingest(store, tmp_path / "a.jsonl", [cc_assistant("m1", 5, ts="2026-12-01T10:00:00Z")])
    before = store.totals().cost
    store.clear(SESSION)
    snap = build(store, SESSION, "/p", CFG)
    assert snap.window.cost == 0 and snap.session_all.cost == before and snap.cleared
    assert store.totals().cost == before  # history intact
    assert store.undo_clear(SESSION)
    assert build(store, SESSION, "/p", CFG).window.cost == before


def test_turns_split_current_and_previous(store, tmp_path):
    ingest(store, tmp_path / "a.jsonl", [
        cc_user("one", "2026-12-01T10:00:00Z"), cc_assistant("m1", 5, ts="2026-12-01T10:00:05Z"),
        cc_user("two", "2026-12-01T10:05:00Z"), cc_assistant("m2", 9, ts="2026-12-01T10:05:05Z"),
    ])
    snap = build(store, SESSION, "/p", CFG)
    assert snap.turn.events == 1 and snap.prev_turn.events == 1
    assert snap.turn.cost != snap.prev_turn.cost


def test_tool_result_user_records_do_not_start_turns():
    rec = json.dumps({"type": "user", "sessionId": SESSION, "timestamp": "2026-12-01T10:00:00Z",
                      "message": {"role": "user", "content": [{"type": "tool_result", "content": "x"}]}})
    _, turns, _ = parse_claude([rec], "/x/a.jsonl", {})
    assert turns == []


def codex_lines(totals):
    out = [json.dumps({"type": "session_meta", "payload": {"id": "t1", "session_id": "t1", "cwd": "/p", "model_provider": "openai"}}),
           json.dumps({"type": "turn_context", "payload": {"model": "gpt-5.4", "turn_id": "x"}})]
    for i, (inp, cached, outp) in enumerate(totals):
        out.append(json.dumps({"timestamp": f"2026-12-01T10:00:0{i}.000Z", "type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"input_tokens": inp, "cached_input_tokens": cached, "output_tokens": outp, "reasoning_output_tokens": 0}}}}))
    return out


def test_codex_uses_deltas_and_skips_repeated_snapshots():
    lines = codex_lines([(100, 0, 5), (100, 0, 5), (300, 150, 15)])
    ev, _, _ = parse_codex(lines, "rollout-x.jsonl", {})
    assert len(ev) == 2
    assert (ev[1].input, ev[1].cache_read, ev[1].output) == (50, 150, 10)  # input excludes cache reads


def test_codex_resumed_history_is_not_recounted(store, tmp_path):
    base = codex_lines([(100, 0, 5), (300, 150, 15)])
    ingest(store, tmp_path / "rollout-a.jsonl", base)
    ingest(store, tmp_path / "rollout-b.jsonl", base + codex_lines([(300, 150, 15)])[2:])  # forked file replays history
    assert store.totals().events == 2


def test_prices_are_snapshotted_with_provenance(store, tmp_path):
    ingest(store, tmp_path / "a.jsonl", [cc_assistant("m1", 5)])
    row = store.db.execute("SELECT rate FROM events").fetchone()
    rate = json.loads(row[0])
    assert rate["source_url"] and rate["verified_at"] and rate["unit_prices"]["output"]


def test_custom_rates_are_labelled_and_change_cost(store, tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(cc_assistant("m1", 1000000) + "\n")
    store.ingest_file(p, make_basis_for(), Overrides({"anthropic/claude-opus-5-5": {"output": "1", "source": "contract"}}))
    row = store.db.execute("SELECT status, rate FROM events").fetchone()
    assert row["status"] == "custom" and json.loads(row["rate"])["rate_source"] == "contract"


def test_budget_warning_and_width_and_no_color(store, tmp_path, monkeypatch):
    ingest(store, tmp_path / "a.jsonl", [cc_assistant("m1", 100000)])
    cfg = {**CFG, "budgets": {"warn_at": 0.5, "session": 0.01}}
    snap = build(store, SESSION, "/p", cfg)
    assert "OVER" in render(snap, cfg, "standard", color=False)
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\x1b" not in render(snap, {**cfg, "display": {**CFG["display"], "color": "auto"}}, "detailed")
    narrow = render(snap, cfg, "detailed", width=24, color=False)
    assert len(narrow) <= 24 and narrow.split(" · ")[0].lstrip("~").startswith("$")  # lowest-priority segments dropped first


def test_money_keeps_subcent_amounts_visible():
    assert money(Decimal("0.0042"), CFG) == "$0.0042"
    assert money(Decimal("1.234"), CFG) == "$1.23"


def test_purge_is_the_only_thing_that_deletes(store, tmp_path):
    ingest(store, tmp_path / "a.jsonl", [cc_assistant("m1", 5)])
    store.clear("*")
    assert store.totals().events == 1
    assert store.purge() == 1 and store.totals().events == 0


# --- installation ---------------------------------------------------------------


@pytest.fixture
def homes(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("OCC_OBSERVE_DB", str(tmp_path / "state" / "o.sqlite3"))
    (tmp_path / "claude").mkdir()
    (tmp_path / "codex").mkdir()
    return tmp_path


def test_install_refuses_to_replace_existing_status_line(homes):
    sp = homes / "claude" / "settings.json"
    sp.write_text(json.dumps({"statusLine": {"type": "command", "command": "mine"}}))
    inst.install_claude(False, False, False, False)
    assert json.loads(sp.read_text())["statusLine"]["command"] == "mine"


def test_install_is_idempotent_and_uninstall_restores_everything(homes):
    sp, cp = homes / "claude" / "settings.json", homes / "codex" / "config.toml"
    sp.write_text(json.dumps({"statusLine": {"type": "command", "command": "mine"}, "theme": "dark"}))
    cp.write_text('[features]\nfoo = true\n\n[tui]\nstatus_line = ["model"]\n')
    s0, c0 = json.loads(sp.read_text()), cp.read_text()
    inst.install("all", chain=True)
    s1, c1 = sp.read_text(), cp.read_text()
    assert "--then" in s1 and "occ-cost" in c1
    inst.install("all", chain=True)
    assert (sp.read_text(), cp.read_text()) == (s1, c1)
    inst.uninstall("all")
    assert json.loads(sp.read_text()) == s0 and cp.read_text() == c0
    assert not list((homes / "claude" / "commands").glob("occ-*.md"))


def test_codex_conflicting_provider_is_not_overwritten(homes):
    cp = homes / "codex" / "config.toml"
    cp.write_text('[tui]\nstatus_line_provider = { server = "other", tool = "x" }\n')
    out = inst.install_codex(False, False)
    assert "left untouched" in "\n".join(out) and cp.read_text() == '[tui]\nstatus_line_provider = { server = "other", tool = "x" }\n'


def test_invalid_existing_config_stops_install(homes):
    (homes / "claude" / "settings.json").write_text("{not json")
    assert inst.install("claude") == 1
    assert (homes / "claude" / "settings.json").read_text() == "{not json"


# --- Codex provider ---------------------------------------------------------------


def test_mcp_clear_never_targets_a_thread_it_has_not_identified(homes, monkeypatch):
    from openai_cost_calculator.observe.mcp import Provider

    monkeypatch.setenv("CODEX_HOME", str(homes / "codex"))
    p = Provider()
    ingest(p.store, homes / "rollout-a.jsonl", codex_lines([(100, 0, 5)]))  # someone else's thread "t1"
    assert "nothing was cleared" in p.tool("cost_clear", None)
    assert p.store.db.execute("SELECT COUNT(*) FROM windows").fetchone()[0] == 0
    state = {"thread": {"id": "other-thread", "workspace": {"cwd": "/p"}}}
    assert "waiting" in p.line(state)  # identified but no usage yet: not t1's cost
    assert "no recorded usage" in p.tool("cost_clear", None)
    assert p.store.db.execute("SELECT COUNT(*) FROM windows").fetchone()[0] == 0
    assert "$" in p.line({"thread": {"id": "t1"}})
    assert "New measurement window" in p.tool("cost_clear", None)  # remembered from the last status line read
    assert p.store.db.execute("SELECT scope FROM windows").fetchone()[0] == "t1"


def test_only_human_origin_records_start_turns():
    base = {"type": "user", "sessionId": SESSION, "timestamp": "2026-12-01T10:00:00Z", "message": {"role": "user", "content": "go"}}
    for kind, expected in (("human", 1), ("task-notification", 0), ("peer", 0)):
        _, turns, _ = parse_claude([json.dumps({**base, "origin": {"kind": kind}})], "/x/a.jsonl", {})
        assert len(turns) == expected, kind


def test_parser_upgrade_rereads_logs_without_double_counting(store, tmp_path, monkeypatch):
    ingest(store, tmp_path / "a.jsonl", [cc_assistant("m1", 5)])
    store.set_meta("parser", "old")
    s2 = Store(store.path)
    s2.ingest_file(tmp_path / "a.jsonl", make_basis_for())
    assert s2.totals().events == 1 and s2.meta("parser")


def test_request_without_usage_marks_cost_as_lower_bound(store, tmp_path):
    old = "2026-12-01T10:00:00Z"
    sent = lambda i: json.dumps({"type": "api-request", "sessionId": SESSION, "id": i, "timestamp": old, "params": {"model": "claude-opus-5-5"}})
    answered = json.loads(cc_assistant("m1", 5, ts=old))
    answered["requestRef"] = "r1"
    ingest(store, tmp_path / "a.jsonl", [sent("r1"), json.dumps(answered), sent("r2")])  # r2 was interrupted
    snap = build(store, SESSION, "/p", CFG)
    assert snap.unanswered == 1
    line = render(snap, CFG, "standard", color=False)
    assert line.split(" · ")[0].endswith("+") and "1 interrupted" in line


def test_large_logs_are_streamed_in_chunks_and_partial_tail_is_kept(store, tmp_path, monkeypatch):
    from openai_cost_calculator.observe import sources

    monkeypatch.setattr(sources, "CHUNK_LINES", 3)
    p = tmp_path / "a.jsonl"
    lines = [cc_assistant(f"m{i}", 5, ts=f"2026-12-01T10:00:{i:02d}Z") for i in range(10)]
    p.write_text("\n".join(lines) + "\n" + cc_assistant("m99", 5)[:30])
    store.ingest_file(p, make_basis_for())
    assert store.totals().events == 10
    assert store.totals().cost == sum((Decimal(r[0]) for r in store.db.execute("SELECT cost FROM events")), Decimal(0))


def test_codex_server_receives_custom_paths_explicitly(homes):
    inst.install_codex(False, False)
    text = (homes / "codex" / "config.toml").read_text()
    assert "OCC_OBSERVE_DB" in text and 'env = {' in text  # Codex does not pass the shell environment to MCP servers


# --- opt-in hard limit hook ---------------------------------------------------------


def run_hook(monkeypatch, capsys, payload):
    import io

    from openai_cost_calculator.observe import hook

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    hook.main()
    return capsys.readouterr().out


def test_hook_is_silent_without_a_hard_limit(homes, monkeypatch, capsys):
    monkeypatch.setenv("OCC_CONFIG", str(homes / "cfg.json"))
    assert run_hook(monkeypatch, capsys, {"session_id": SESSION}) == ""


def test_hook_blocks_only_at_the_configured_limit_and_fails_open(homes, monkeypatch, capsys):
    from openai_cost_calculator.observe.config import load_config, save_config

    monkeypatch.setenv("OCC_CONFIG", str(homes / "cfg.json"))
    s = Store()
    ingest(s, homes / "a.jsonl", [cc_assistant("m1", 100000)])
    monkeypatch.setattr("openai_cost_calculator.observe.hook.Store", lambda: s)
    cfg = load_config()
    cfg["hard_limit"] = 1000
    save_config(cfg)
    assert run_hook(monkeypatch, capsys, {"session_id": SESSION}) == ""  # under the limit
    cfg["hard_limit"] = 0.01
    save_config(cfg)
    blocked = json.loads(run_hook(monkeypatch, capsys, {"session_id": SESSION}))
    assert blocked["decision"] == "block" and "occ clear" in blocked["reason"]
    s.clear(SESSION)  # a new window lifts the block: clear is not a loophole to hide spend, history stays
    assert run_hook(monkeypatch, capsys, {"session_id": SESSION}) == ""
    monkeypatch.setattr("openai_cost_calculator.observe.hook.Store", lambda: (_ for _ in ()).throw(RuntimeError("db down")))
    assert run_hook(monkeypatch, capsys, {"session_id": SESSION}) == ""  # fails open


def test_codex_event_deltas_sum_to_the_final_cumulative_total():
    lines = codex_lines([(100, 0, 5), (300, 150, 15), (300, 150, 15), (900, 700, 60)])
    ev, _, _ = parse_codex(lines, "rollout-x.jsonl", {})
    assert sum(e.input + e.cache_read for e in ev) == 900
    assert sum(e.cache_read for e in ev) == 700 and sum(e.output for e in ev) == 60


def test_old_ledger_without_new_columns_migrates_and_keeps_totals(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite3"
    db = sqlite3.connect(path)
    db.executescript("""CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
      CREATE TABLE events(key TEXT PRIMARY KEY, tool TEXT NOT NULL, session TEXT NOT NULL, agent TEXT, project TEXT, ts REAL NOT NULL,
        model TEXT NOT NULL, provider TEXT NOT NULL, input INTEGER NOT NULL, cache_read INTEGER NOT NULL, cache_write_5m INTEGER NOT NULL,
        cache_write_1h INTEGER NOT NULL, output INTEGER NOT NULL, reasoning INTEGER NOT NULL, tier TEXT, cost TEXT, status TEXT NOT NULL,
        savings TEXT, rate TEXT NOT NULL, basis TEXT NOT NULL, source TEXT, priced_at REAL NOT NULL);
      INSERT INTO events VALUES('k','claude-code','s',NULL,'/p',1.0,'m','anthropic',1,0,0,0,1,0,NULL,'1.250000000','priced','0.5','{}','api_estimate',NULL,1.0);""")
    db.commit()
    db.close()
    s = Store(path)
    assert s.totals().cost == Decimal("1.25") and s.totals().savings == Decimal("0.5")
    Store(path).close()  # second open is a no-op
