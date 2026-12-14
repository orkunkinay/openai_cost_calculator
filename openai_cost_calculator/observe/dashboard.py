"""Optional interactive dashboard.  Standard library only (ANSI + termios/msvcrt).

Rich and Textual were evaluated and not added: the dashboard is four tables and
a sparkline, which do not justify a dependency tree.  Without a TTY it prints
one frame and exits, so it also works in pipes and CI.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from .config import Overrides, load_config, make_basis_for
from .render import money, tokens, use_color
from .store import Store

VIEWS = ["overview", "models", "sessions", "days"]


def _bar(frac: float, width: int, utf: bool) -> str:
    n = max(0, min(width, int(round(frac * width))))
    return ("█" * n + "░" * (width - n)) if utf else ("#" * n + "-" * (width - n))


def frame(store: Store, cfg: dict[str, Any], view: str, days: float, width: int, color: bool) -> str:
    utf = "UTF" in (os.environ.get("LC_ALL") or os.environ.get("LANG") or "UTF").upper()
    since = time.time() - days * 86400
    rows = store.db.execute("SELECT * FROM events WHERE ts>=?", (since,)).fetchall()
    B, D, R = ("\x1b[1m", "\x1b[2m", "\x1b[0m") if color else ("", "", "")
    total = sum((Decimal(r["cost"]) for r in rows if r["cost"] is not None), Decimal(0))
    unpriced = sum(1 for r in rows if r["cost"] is None)
    sub = sum(1 for r in rows if r["basis"] == "api_equivalent")
    out = [f"{B}OCC cost dashboard{R}  {D}last {days:g}d · {len(rows)} requests · "
           f"{'API-equivalent for ' + str(sub) if sub else 'API estimates'}{R}", ""]
    out.append(" ".join(f"[{B if v == view else ''}{i + 1} {v}{R if v == view else ''}]" for i, v in enumerate(VIEWS)))
    out.append("")

    def group(keyf):
        g: dict[str, list] = {}
        for r in rows:
            k = keyf(r)
            e = g.setdefault(k, [Decimal(0), 0, 0, 0])
            e[1] += 1
            e[2] += r["input"] + r["cache_read"] + r["cache_write_5m"] + r["cache_write_1h"] + r["output"]
            if r["cost"] is None:
                e[3] += 1
            else:
                e[0] += Decimal(r["cost"])
        return sorted(g.items(), key=lambda kv: -kv[1][0])

    def table(items, label_w=34):
        top = max((v[0] for _, v in items), default=Decimal(1)) or Decimal(1)
        bw = max(8, width - label_w - 34)
        for k, (cost, n, tok, un) in items[:18]:
            note = f" +{un} unpriced" if un else ""
            out.append(f"{k[:label_w]:<{label_w}} {money(cost, cfg):>10} {n:>6} req {tokens(tok):>7}  {_bar(float(cost / top), bw, utf)}{note}")

    if view == "overview":
        out.append(f"{B}Total{R} {money(total, cfg)}" + (f"  {unpriced} requests have no price (shown as '+', never as $0)" if unpriced else ""))
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        t = sum((Decimal(r["cost"]) for r in rows if r["cost"] is not None and r["ts"] >= today), Decimal(0))
        out.append(f"Today {money(t, cfg)}")
        sav = sum((Decimal(r["savings"]) for r in rows if r["savings"] is not None), Decimal(0))
        out.append(f"Net cache effect {money(sav, cfg)} (what caching saved vs. paying full input price)")
        out.append(f"{D}by tool{R}")
        table(group(lambda r: r["tool"]))
        out.append(f"{D}by project{R}")
        table(group(lambda r: (r["project"] or "?").replace(os.path.expanduser("~"), "~")))
    elif view == "models":
        table(group(lambda r: f"{r['provider']}/{r['model']}"))
    elif view == "sessions":
        table(group(lambda r: f"{r['session'][:8]} {r['tool']} {(r['project'] or '').rsplit('/', 1)[-1]}"))
    else:
        table(sorted(group(lambda r: datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d")), key=lambda kv: kv[0], reverse=True))
    out.append("")
    out.append(f"{D}1-4 view · +/- range · c clear window · r refresh · q quit{R}")
    return "\n".join(line[: width + 40] if color else line[:width] for line in out)


def _getkey(timeout: float) -> str:
    if os.name == "nt":
        import msvcrt

        end = time.time() + timeout
        while time.time() < end:
            if msvcrt.kbhit():
                return msvcrt.getwch()
            time.sleep(0.05)
        return ""
    import select

    r, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if r else ""


def run(days: float = 7, once: bool = False) -> int:
    cfg = load_config()
    store = Store()
    basis, ov = make_basis_for(), Overrides(cfg.get("rates", {}))
    color = use_color(cfg)
    width = shutil.get_terminal_size((100, 30)).columns
    store.refresh(basis, ov, since=time.time() - (days + 1) * 86400)
    if once or not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(frame(store, cfg, "overview", days, width, color and sys.stdout.isatty()))
        return 0
    view = "overview"
    old = None
    if os.name != "nt":
        import termios
        import tty

        old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
    sys.stdout.write("\x1b[?1049h\x1b[?25l")
    try:
        while True:
            width = shutil.get_terminal_size((100, 30)).columns
            sys.stdout.write("\x1b[H\x1b[2J" + frame(store, cfg, view, days, width, color) + "\n")
            sys.stdout.flush()
            k = _getkey(2.0)
            if k in ("q", "\x03"):
                break
            if k in "1234" and k:
                view = VIEWS[int(k) - 1]
            elif k == "+":
                days *= 2
            elif k == "-":
                days = max(1, days / 2)
            elif k == "c":
                store.clear("*", "dashboard")
            store.refresh(basis, ov, since=time.time() - 3 * 86400)
    finally:
        sys.stdout.write("\x1b[?25h\x1b[?1049l")
        if old is not None:
            import termios

            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
    return 0
