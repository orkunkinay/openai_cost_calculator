#!/usr/bin/env python3
"""Compare passively observed cost with the total Claude Code itself recorded (cost-state).

Claude Code writes its own running total into each transcript.  For sessions that have
one, this prints observed/reported so the completeness of passive collection is measured,
not assumed.  Read-only.  Usage: python scripts/accuracy_vs_agent.py [--min-usd 0.5]
"""
import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

from openai_cost_calculator.observe.config import make_basis_for
from openai_cost_calculator.observe.sources import claude_reported_cost, claude_root
from openai_cost_calculator.observe.store import Store

ap = argparse.ArgumentParser()
ap.add_argument("--min-usd", type=float, default=0.5)
ap.add_argument("--limit", type=int, default=60)
a = ap.parse_args()
store = Store(Path(tempfile.mkdtemp()) / "acc.sqlite3")
rows = []
files = sorted(claude_root().glob("*/*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
for f in files:
    rep = claude_reported_cost(f)
    if not rep or rep < a.min_usd:
        continue
    store.refresh(make_basis_for(), session=f.stem)
    ours = float(store.totals("session=?", (f.stem,)).cost)
    rows.append((f.stem[:8], rep, ours, ours / rep, store.unanswered(f.stem)))
    if len(rows) >= a.limit:
        break
ratios = [r[3] for r in rows]
print(f"sessions compared: {len(rows)}   (reported >= ${a.min_usd})")
print(f"total reported ${sum(r[1] for r in rows):.2f}  observed ${sum(r[2] for r in rows):.2f}  -> {sum(r[2] for r in rows) / sum(r[1] for r in rows):.1%}")
print(f"per-session observed/reported: median {statistics.median(ratios):.1%}  min {min(ratios):.1%}  max {max(ratios):.1%}")
print(f"within 5% of agent total: {sum(1 for r in ratios if abs(r - 1) <= 0.05)}/{len(rows)}; never above 100.5%: {all(r <= 1.005 for r in ratios)}")
for r in sorted(rows, key=lambda r: r[3])[:5]:
    print(f"  lowest {r[0]}: reported ${r[1]:.2f} observed ${r[2]:.2f} ({r[3]:.1%}), {r[4]} unanswered requests flagged")
