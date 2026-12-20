#!/usr/bin/env python3
"""Regenerate the skill's command reference and mirror the canonical skill to skills/occ.

Canonical source: openai_cost_calculator/skill/occ (ships inside the package).
Mirror: skills/occ (what `npx skills add` and the Claude plugin discover).
Run after changing the CLI or the skill; CI/tests fail if either is stale.
"""
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from openai_cost_calculator.observe.docgen import commands_markdown  # noqa: E402

canon = root / "openai_cost_calculator" / "skill" / "occ"
mirror = root / "skills" / "occ"
(canon / "references" / "commands.md").write_text(commands_markdown(), encoding="utf-8")
if mirror.exists():
    shutil.rmtree(mirror)
shutil.copytree(canon, mirror, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
print(f"synced {canon} -> {mirror}")
