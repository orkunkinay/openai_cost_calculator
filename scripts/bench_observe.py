#!/usr/bin/env python3
"""Benchmarks for the passive observer: startup, render latency, CPU, memory.

Run:  python scripts/bench_observe.py [--db PATH]
Uses a copy of your real ledger when --db is given, otherwise a synthetic one.
Prints JSON.  Nothing here calls a paid API.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PAYLOAD = json.dumps({"session_id": "bench", "transcript_path": "/nonexistent.jsonl", "workspace": {"current_dir": "/p"},
                      "cost": {"total_cost_usd": 0.5}, "model": {"display_name": "Haiku"}})


def timed(cmd, stdin=None, env=None, n=25):
    xs = []
    for _ in range(n):
        t = time.perf_counter()
        subprocess.run(cmd, input=stdin, text=True, capture_output=True, env=env)
        xs.append((time.perf_counter() - t) * 1000)
    xs.sort()
    return {"median_ms": round(statistics.median(xs), 1), "p95_ms": round(xs[int(len(xs) * 0.95) - 1], 1), "n": n}


def child_rss_mb(cmd, stdin, env):
    """Peak RSS of one fresh process (measured in an isolated wrapper so earlier runs don't count)."""
    code = ("import subprocess,resource,sys;subprocess.run(sys.argv[1:],input=sys.stdin.read(),text=True,capture_output=True);"
            "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)")
    r = subprocess.run([sys.executable, "-c", code] + cmd, input=stdin or "", text=True, capture_output=True, env=env)
    return round(int(r.stdout.strip()) / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp())
    db = tmp / "bench.sqlite3"
    if a.db:
        shutil.copy(a.db, db)
    env = {**os.environ, "OCC_OBSERVE_DB": str(db), "NO_COLOR": "1"}
    occ = [sys.executable, "-m", "openai_cost_calculator.observe.cli"]
    # make sure the DB exists / is migrated before timing
    subprocess.run(occ + ["status", "--json"], env=env, capture_output=True)
    from openai_cost_calculator.observe.store import Store

    n = Store(db).db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    out = {
        "ledger_events": n,
        "python": sys.version.split()[0],
        "baseline_python_startup": timed([sys.executable, "-c", "pass"], env=env),
        "baseline_import_pricing_engine": timed([sys.executable, "-c", "import openai_cost_calculator"], env=env),
        "statusline_command": timed(occ + ["statusline"], PAYLOAD, env),
        "status_command": timed(occ + ["status"], None, env, n=10),
        "statusline_rss_mb": child_rss_mb(occ + ["statusline"], PAYLOAD, env),
    }
    # in-process render latency (what the Codex provider pays per 1 Hz poll)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from openai_cost_calculator.observe.config import load_config
    from openai_cost_calculator.observe.mcp import Provider

    os.environ["OCC_OBSERVE_DB"] = str(db)
    p = Provider()
    state = {"thread": {"id": "bench", "workspace": {"cwd": "/p"}}}
    p.line(state)
    xs = []
    for _ in range(200):
        t = time.perf_counter()
        p.line(state)
        xs.append((time.perf_counter() - t) * 1000)
    xs.sort()
    out["provider_poll_ms"] = {"median": round(statistics.median(xs), 2), "p95": round(xs[189], 2)}
    # CPU of a provider polled at 1 Hz for 20 s via stdio
    proc = subprocess.Popen(occ + ["mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    t0 = time.time()
    for i in range(20):
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": "resources/read", "params": {"uri": "ui://occ/statusline"}}) + "\n")
        proc.stdin.flush()
        proc.stdout.readline()
        time.sleep(max(0, t0 + i + 1 - time.time()))
    cpu = subprocess.run(["ps", "-o", "time=,rss=", "-p", str(proc.pid)], capture_output=True, text=True).stdout.split()
    proc.stdin.close()
    proc.wait(timeout=5)
    mm, ss = cpu[0].split(":")[-2:]
    out["provider_1hz_20s"] = {"cpu_seconds": round(int(mm) * 60 + float(ss), 2), "cpu_percent_of_one_core": round((int(mm) * 60 + float(ss)) / 20 * 100, 1), "rss_mb": round(int(cpu[1]) / 1024, 1)}
    # cold full re-index of every local log
    t = time.perf_counter()
    subprocess.run(occ + ["reindex"], env=env, capture_output=True)
    out["full_reindex_s"] = round(time.perf_counter() - t, 1)
    out["added_request_latency_ms"] = 0  # passive: no proxy, no hook on the request path
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
