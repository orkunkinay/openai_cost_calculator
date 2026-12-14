"""Claude Code UserPromptSubmit hook: optional, opt-in hard spending limit.

Budgets in the status line only warn.  This hook blocks a new prompt only when
the user configured ``hard_limit`` *and* installed with ``--enforce``.  It
fails open: any error lets the prompt through, because a cost tool must never
lock someone out of their agent by accident.
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

from .config import Overrides, load_config, make_basis_for
from .store import Store


def main() -> int:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        cfg = load_config()
        limit = cfg.get("hard_limit")
        if not limit:
            return 0
        store = Store()
        session = payload.get("session_id")
        if session:
            store.refresh(make_basis_for(), Overrides(cfg.get("rates", {})), session=session)
        scope = store.window_start(session)
        spent = store.totals("session=? AND ts>=?", (session, scope)).cost if session else Decimal(0)
        if spent >= Decimal(str(limit)):
            print(json.dumps({"decision": "block", "reason": f"occ hard limit ${limit} reached (spent ${spent:.2f} in this window). "
                              "Run `occ clear` to start a new window or raise `occ config set hard_limit`."}))
    except Exception:
        pass
    return 0
