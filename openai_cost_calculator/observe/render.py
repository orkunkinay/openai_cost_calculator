"""Status line rendering: compact, standard and detailed, width- and colour-aware."""

from __future__ import annotations

import os
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Optional

from .config import API_EQUIVALENT, CUSTOM
from .snapshot import Snapshot
from .store import Totals

RESET = "\x1b[0m"
COLORS = {"ok": "\x1b[32m", "warn": "\x1b[33m", "over": "\x1b[1;31m", "dim": "\x1b[2m", "bold": "\x1b[1m"}


def use_color(cfg: dict[str, Any], stream=None) -> bool:
    pref = cfg.get("display", {}).get("color", "auto")
    if pref in (False, "never", "off"):
        return False
    if os.environ.get("NO_COLOR") not in (None, ""):
        return False
    if pref in (True, "always", "on"):
        return True
    return os.environ.get("TERM") != "dumb"


def money(v: Decimal, cfg: dict[str, Any]) -> str:
    d = cfg.get("display", {})
    places = int(d.get("precision", 2))
    q = Decimal(1).scaleb(-places)
    # sub-cent amounts keep at least two significant digits instead of rounding to $0.00
    if 0 < v < q:
        q = Decimal(1).scaleb(-max(places, 4))
    return f"{d.get('currency', '$')}{v.quantize(q, rounding=ROUND_HALF_UP)}"


def amount(t: Optional[Totals], cfg: dict[str, Any], basis: Optional[str] = None) -> str:
    """A cost figure that never shows missing pricing as zero."""
    if t is None:
        return "--"
    if t.events and t.cost == 0 and t.unpriced == t.events:
        return "n/a"  # nothing could be priced
    s = money(t.cost, cfg)
    if basis == API_EQUIVALENT:
        s = "~" + s
    if t.unpriced:
        s += "+"  # at least this much; some usage has no price
    return s


def tokens(n: int) -> str:
    for div, suf in ((10**9, "B"), (10**6, "M"), (10**3, "k")):
        if n >= div:
            return f"{n / div:.1f}{suf}"
    return str(n)


def short_model(m: str) -> str:
    m = m.replace("claude-", "")
    return m.rsplit("-", 0)[0] if m.count("-") < 3 else "-".join(m.split("-")[:3])


def _basis(s: Snapshot) -> Optional[str]:
    if not s.bases:
        return None
    top = max(s.bases, key=lambda k: s.bases[k])
    return top


def segments(s: Snapshot, cfg: dict[str, Any], mode: str, labels: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """(text, style) pairs in priority order; the renderer drops from the right to fit."""
    basis = _basis(s)
    segs: list[tuple[str, str]] = []
    state = "ok"
    for info in s.budget.values():
        if info["state"] == "over":
            state = "over"
        elif info["state"] == "warn" and state != "over":
            state = "warn"
    if not s.session_all.events and not s.window.events:
        segs.append(("--", "dim"))
        return segs
    head = amount(s.window, cfg, basis)  # "~" marks API-equivalent; shown once
    if s.unanswered and not head.endswith("+"):
        head += "+"  # interrupted/failed requests reported no usage: a lower bound, not a total
    segs.append((head, state))
    if mode == "compact":
        return segs
    if s.turn is not None and (s.turn.cost != s.window.cost or s.turn.unpriced != s.window.unpriced):
        segs.append((f"turn {amount(s.turn, cfg)}", ""))
    segs.append((f"day {amount(s.day, cfg)}", ""))
    if s.cleared:
        segs.append((f"sess {amount(s.session_all, cfg)}", "dim"))
    if state != "ok":
        worst = max(s.budget.values(), key=lambda i: i["fraction"])
        segs.append((f"{'OVER' if state == 'over' else 'budget'} {int(worst['fraction'] * 100)}%", state))
    if s.window.unpriced:
        segs.append((f"{s.window.unpriced} unpriced", "warn"))
    if s.unanswered:
        segs.append((f"{s.unanswered} interrupted", "warn"))
    segs.extend((label, "dim") for label in labels[:-1])
    if labels:
        segs.append((labels[-1], "session_name"))
    if mode == "detailed":
        if s.prev_turn is not None:
            segs.append((f"prev {amount(s.prev_turn, cfg)}", "dim"))
        if s.project_day is not None and s.project_day.events:
            segs.append((f"proj {amount(s.project_day, cfg)}", ""))
        if s.subagents.events:
            segs.append((f"agents {amount(s.subagents, cfg)}", ""))
        top = sorted(s.window.models.items(), key=lambda kv: -kv[1])[:2]
        if top:
            segs.append((" ".join(f"{short_model(m)} {money(c, cfg)}" for m, c in top), "dim"))
        w = s.window
        segs.append((f"{tokens(w.input + w.cache_read + w.cache_write)} in/{tokens(w.output)} out", "dim"))
        if w.savings > 0:
            segs.append((f"cache saves {money(w.savings, cfg)}", "dim"))
        if s.reported_cost is not None:
            segs.append((f"agent reports {money(s.reported_cost, cfg)}", "dim"))
        if basis == API_EQUIVALENT:
            segs.append(("API-equivalent (subscription)", "dim"))
        elif basis == CUSTOM:
            segs.append(("custom provider", "dim"))
    return segs


def render(s: Snapshot, cfg: dict[str, Any], mode: Optional[str] = None, width: Optional[int] = None, color: Optional[bool] = None, *, labels: tuple[str, ...] = ()) -> str:
    mode = mode or cfg.get("display", {}).get("mode", "standard")
    color = use_color(cfg) if color is None else color
    sep = " · "
    segs = segments(s, cfg, mode, labels)
    if width is None:
        try:
            width = int(os.environ.get("OCC_WIDTH") or os.environ.get("COLUMNS") or 0) or None
        except ValueError:
            width = None
    while width and len(segs) > 1 and len(sep.join(t for t, _ in segs)) > width:
        if segs[-1][1] == "session_name":
            room = width - len(sep.join(t for t, _ in segs[:-1])) - len(sep)
            if room >= 5:
                segs[-1] = (labels[-1][: room - 1] + "…", "dim")
                break
        segs.pop()
    parts = []
    for text, style in segs:
        if style == "session_name":
            style = "dim"
        parts.append(f"{COLORS[style]}{text}{RESET}" if color and style in COLORS else text)
    return sep.join(parts)
