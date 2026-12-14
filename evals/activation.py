"""Activation reliability: run each natural-language prompt N times on a given agent and count skill/occ use."""
import json, sys, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import harness as h
from claude_suite import PROMPTS

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
def one(args):
    key, i = args
    box = h.make_box(f"act-{key}-{i}")
    r = h.run_claude(box, PROMPTS[key][0])
    return key, r.skill_used or r.ran(r"\bocc\b"), r.ran(PROMPTS[key][1]), r.denials
with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(one, [(k, i) for k in PROMPTS for i in range(N)]))
out = {}
for k, act, cmd, den in res:
    d = out.setdefault(k, {"runs": 0, "used_occ": 0, "right_command": 0, "denials": 0})
    d["runs"] += 1; d["used_occ"] += act; d["right_command"] += cmd; d["denials"] += den
print(json.dumps(out, indent=1))
tot = sum(d["runs"] for d in out.values())
print(f"activation {sum(d['used_occ'] for d in out.values())}/{tot}, right command {sum(d['right_command'] for d in out.values())}/{tot}")
Path(__file__).parent.joinpath("results", "activation_claude.json").write_text(json.dumps(out, indent=1))
