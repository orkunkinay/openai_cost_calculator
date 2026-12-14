"""Compute everything a display needs, from the store, in a few queries."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, Optional

from .store import Store, Totals


@dataclass
class Snapshot:
    session: Optional[str]
    project: Optional[str]
    window: Totals
    session_all: Totals
    turn: Optional[Totals]
    prev_turn: Optional[Totals]
    day: Totals
    project_day: Optional[Totals]
    subagents: Totals
    cleared: bool
    window_start: float
    bases: dict[str, int] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)
    unanswered: int = 0  # requests with no reported usage (interrupted/failed)
    reported_cost: Optional[Decimal] = None  # the agent's own figure, when it publishes one


def midnight(now: Optional[float] = None) -> float:
    d = datetime.fromtimestamp(now or time.time())
    return d.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def build(store: Store, session: Optional[str], project: Optional[str], cfg: dict[str, Any], now: Optional[float] = None) -> Snapshot:
    now = now or time.time()
    start = store.window_start(session)
    ws = max(start, 0.0)
    if session:
        s_all = store.totals("session=?", (session,))
        win = store.totals("session=? AND ts>=?", (session, ws)) if start else s_all
        bounds = store.turn_bounds(session)
        # turns that began before the last clear still show their post-clear cost only
        turn = prev = None
        if bounds:
            turn = store.totals("session=? AND ts>=? AND ts>=?", (session, bounds[-1], ws))
            if len(bounds) > 1:
                prev = store.totals("session=? AND ts>=? AND ts<? AND ts>=?", (session, bounds[-2], bounds[-1], ws))
        subs = store.totals("session=? AND agent IS NOT NULL AND ts>=?", (session, ws))
    else:
        s_all = win = store.totals("ts>=?", (ws,))
        turn = prev = None
        subs = store.totals("agent IS NOT NULL AND ts>=?", (ws,))
    m = midnight(now)
    day = store.totals("ts>=?", (m,))
    pday = store.totals("project=? AND ts>=?", (project, m)) if project else None
    bases = {r[0]: r[1] for r in store.db.execute(
        "SELECT basis, COUNT(*) FROM events WHERE session=? GROUP BY basis" if session else "SELECT basis, COUNT(*) FROM events WHERE ts>=? GROUP BY basis",
        (session,) if session else (m,))}
    snap = Snapshot(session, project, win, s_all, turn, prev, day, pday, subs, bool(start), start, bases)
    snap.unanswered = store.unanswered(session, ws) if session else 0
    snap.budget = evaluate_budgets(snap, cfg)
    return snap


def evaluate_budgets(snap: Snapshot, cfg: dict[str, Any]) -> dict[str, Any]:
    b = cfg.get("budgets", {})
    warn = float(b.get("warn_at") or 0.8)
    spent = {"session": snap.session_all.cost, "window": snap.window.cost, "day": snap.day.cost,
             "project": snap.project_day.cost if snap.project_day else None}
    out: dict[str, Any] = {}
    for name, limit in b.items():
        if name == "warn_at" or limit in (None, "", 0) or spent.get(name) is None:
            continue
        frac = float(spent[name] / Decimal(str(limit)))
        out[name] = {"limit": Decimal(str(limit)), "spent": spent[name], "fraction": frac,
                     "state": "over" if frac >= 1 else "warn" if frac >= warn else "ok"}
    return out
