"""Claude Code UserPromptSubmit hook: optional, opt-in hard spending limit.

Budgets in the status line only warn.  This hook blocks a new prompt only when
the user configured ``hard_limit`` *and* installed with ``--enforce``.  It
fails open: any error lets the prompt through, because a cost tool must never
lock someone out of their agent by accident.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from decimal import Decimal

from .config import Overrides, load_config, make_basis_for
from .store import Store


def _warn(payload: dict) -> None:
    """Stop hook: tell the user once when a budget crosses a threshold (deterministic, no model involved)."""
    from .snapshot import build

    cfg = load_config()
    store = Store()
    session = payload.get("session_id")
    if session:
        store.refresh(make_basis_for(), Overrides(cfg.get("rates", {})), session=session)
    snap = build(store, session, payload.get("cwd"), cfg)
    rank = {"ok": 0, "warn": 1, "over": 2}
    msgs = []
    for scope, info in snap.budget.items():
        key = f"warned:{scope}:{session if scope in ('session', 'window') else 'all'}:{int(snap.window_start)}:{date.today() if scope == 'day' else ''}"
        last = int(store.meta(key) or 0)
        if rank[info["state"]] > last:
            store.set_meta(key, str(rank[info["state"]]))
            msgs.append(f"{scope} budget {int(info['fraction'] * 100)}% (${info['spent']:.2f} of ${info['limit']:.2f})")
    if msgs:
        print(json.dumps({"systemMessage": "occ: " + "; ".join(msgs)}))


def main() -> int:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        if payload.get("hook_event_name") == "Stop":
            _warn(payload)
            return 0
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
