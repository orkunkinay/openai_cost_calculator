"""Run one scenario N times and report the pass rate: python evals/repeat.py <scenario> <N>"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import claude_suite as cs
name, n = sys.argv[1], int(sys.argv[2])
def one(_):
    r = cs.SCENARIOS[name](); return all(c["ok"] for c in r["checks"]), [c for c in r["checks"] if not c["ok"]]
with ThreadPoolExecutor(3) as ex: res = list(ex.map(one, range(n)))
print(name, f"{sum(ok for ok, _ in res)}/{n}", [f[0]["check"] for ok, f in res if not ok])
