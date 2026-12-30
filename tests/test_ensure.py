import json

import pytest

from openai_cost_calculator.observe import ensure, install as inst


@pytest.fixture
def homes(tmp_path, monkeypatch):
    monkeypatch.delenv("OCC_NO_AUTO_SETUP", raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("OCC_OBSERVE_DB", str(tmp_path / "state" / "o.sqlite3"))
    monkeypatch.setenv("PATH", "")  # no real claude/codex binaries
    (tmp_path / "claude").mkdir()
    monkeypatch.setattr(ensure, "_versions", lambda: {
        "claude": {"found": True, "version": [2, 1, 0], "raw": "2.1.0"},
        "codex": {"found": True, "version": [0, 171, 0], "raw": "0.171.0"}})
    return tmp_path


def settings(homes):
    return json.loads((homes / "claude" / "settings.json").read_text())


def test_first_run_installs_status_line_and_session_hook_then_is_silent(homes):
    notes = ensure.run()
    s = settings(homes)
    assert any("claude" in n for n in notes)
    assert " statusline" in s["statusLine"]["command"]
    assert any(" ensure --hook" in h["command"] for e in s["hooks"]["SessionStart"] for h in e["hooks"])
    assert ensure.run(force=True) == []  # healthy: nothing to do, nothing printed


def test_missing_agent_is_not_configured(homes):
    ensure.run()
    assert not (homes / "codex").exists()


def test_existing_status_line_is_kept_by_first_install(homes):
    (homes / "claude" / "settings.json").write_text(json.dumps({"statusLine": {"type": "command", "command": "mine"}}))
    ensure.run()
    assert "--then" in settings(homes)["statusLine"]["command"] and "mine" in settings(homes)["statusLine"]["command"]


def test_agent_update_that_wipes_the_status_line_is_repaired(homes):
    ensure.run()
    s = settings(homes)
    s.pop("statusLine")
    (homes / "claude" / "settings.json").write_text(json.dumps(s))
    notes = ensure.run(force=True)
    assert any("repaired" in n for n in notes) and "statusLine" in settings(homes)


def test_a_status_line_the_user_chose_later_is_not_overwritten(homes):
    ensure.run()
    s = settings(homes)
    s["statusLine"] = {"type": "command", "command": "something-else"}
    (homes / "claude" / "settings.json").write_text(json.dumps(s))
    assert ensure.run(force=True) == []
    assert settings(homes)["statusLine"]["command"] == "something-else"


def test_uninstall_is_respected_until_an_explicit_install(homes):
    ensure.run()
    inst.uninstall("claude")
    assert "statusLine" not in settings(homes) and "SessionStart" not in settings(homes).get("hooks", {})
    assert ensure.run(force=True) == []
    assert "statusLine" not in settings(homes)
    inst.install("claude")
    assert "statusLine" in settings(homes)


def test_env_switch_disables_everything(homes, monkeypatch):
    monkeypatch.setenv("OCC_NO_AUTO_SETUP", "1")
    assert ensure.run() == [] and not (homes / "claude" / "settings.json").exists()


def test_codex_waits_for_a_supported_version_then_installs(homes, monkeypatch):
    (homes / "codex").mkdir()
    old = {"claude": {"found": False, "version": [], "raw": ""}, "codex": {"found": True, "version": [0, 150, 0], "raw": "0.150.0"}}
    monkeypatch.setattr(ensure, "_versions", lambda: old)
    ensure.run()
    assert not (homes / "codex" / "config.toml").exists()
    new = {"claude": old["claude"], "codex": {"found": True, "version": [0, 171, 0], "raw": "0.171.0"}}
    monkeypatch.setattr(ensure, "_versions", lambda: new)
    ensure.run()  # the update is detected through the changed version string
    assert "occ-cost" in (homes / "codex" / "config.toml").read_text()


def test_invalid_settings_json_is_never_overwritten(homes):
    p = homes / "claude" / "settings.json"
    p.write_text("{not json")
    ensure.run()
    assert p.read_text() == "{not json"


def test_hook_mode_prints_json_only_when_something_changed(homes, monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
    assert ensure.hook_main() == 0
    assert "systemMessage" in json.loads(capsys.readouterr().out)
    monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
    ensure.hook_main()
    assert capsys.readouterr().out == ""
