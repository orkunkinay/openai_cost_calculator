"""User configuration (display, budgets, custom rates) and auth-basis detection."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from .events import UsageEvent

DEFAULTS: dict[str, Any] = {
    "display": {"mode": "standard", "precision": 2, "color": "auto", "currency": "$", "segments": None},
    "budgets": {"session": None, "window": None, "day": None, "project": None, "warn_at": 0.8},
    "hard_limit": None,
    "rates": {},
}


def config_path() -> Path:
    env = os.environ.get("OCC_CONFIG")
    if env:
        return Path(env).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "openai-cost-calculator" / "config.json"


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Optional[Path] = None) -> dict[str, Any]:
    p = path or config_path()
    try:
        data = json.loads(p.read_text("utf-8"))
        return _merge(DEFAULTS, data) if isinstance(data, dict) else json.loads(json.dumps(DEFAULTS))
    except (OSError, ValueError):
        return json.loads(json.dumps(DEFAULTS))


def save_config(cfg: dict[str, Any], path: Optional[Path] = None) -> Path:
    p = path or config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", "utf-8")
    os.replace(tmp, p)
    return p


def set_key(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


class Overrides:
    """Account-specific rates from the config: ``rates["provider/model"] = {dimension: rate, "source": ...}``."""

    def __init__(self, rates: dict[str, Any]) -> None:
        self.rates = rates or {}

    def get(self, provider: str, model: str):
        for key in (f"{provider}/{model}", f"{provider}/*"):
            spec = self.rates.get(key)
            if isinstance(spec, dict):
                rates = {k: v for k, v in spec.items() if k != "source"}
                if rates:
                    return rates, str(spec.get("source") or "user config")
        return None, None


# --- who is paying -----------------------------------------------------------

API_ESTIMATE = "api_estimate"  # API-key billing: estimated charge
API_EQUIVALENT = "api_equivalent"  # subscription login: what the same tokens would cost on the API
CUSTOM = "custom_provider"  # a gateway / non-first-party provider


def claude_basis() -> str:
    if os.environ.get("ANTHROPIC_BASE_URL") and "anthropic.com" not in os.environ["ANTHROPIC_BASE_URL"]:
        return CUSTOM
    if os.environ.get("CLAUDE_CODE_USE_BEDROCK") or os.environ.get("CLAUDE_CODE_USE_VERTEX"):
        return CUSTOM
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return API_ESTIMATE
    try:
        home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home())
        data = json.loads((home / ".claude.json").read_text("utf-8"))
        if data.get("oauthAccount"):
            return API_EQUIVALENT
    except (OSError, ValueError):
        pass
    return API_ESTIMATE


def codex_basis() -> str:
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        mode = json.loads((home / "auth.json").read_text("utf-8")).get("auth_mode")
    except (OSError, ValueError):
        mode = None
    if mode in ("chatgpt", "chatgpt_auth_tokens"):
        return API_EQUIVALENT
    return API_ESTIMATE


def make_basis_for():
    cache: dict[str, str] = {}

    def basis_for(e: UsageEvent) -> str:
        if e.tool == "codex":
            if e.provider != "openai":
                return CUSTOM
            return cache.setdefault("codex", codex_basis())
        return cache.setdefault("claude", claude_basis())

    return basis_for
