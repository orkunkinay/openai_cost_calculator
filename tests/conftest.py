import pytest


@pytest.fixture(autouse=True)
def _no_automatic_agent_setup(monkeypatch):
    """`occ` installs itself into Claude Code/Codex on first use; tests must never touch real agent config."""
    monkeypatch.setenv("OCC_NO_AUTO_SETUP", "1")
