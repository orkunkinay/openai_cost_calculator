"""Generate the skill's command reference from the real argument parser, so it cannot go stale."""

from __future__ import annotations

import argparse

HEADER = (
    "<!-- Generated from the occ argument parser by scripts/sync_skill.py. Do not edit by hand. -->\n"
    "# occ command reference\n\n"
    "Add `--json` where offered for machine-readable output. Run `occ <command> --help` for details.\n\n"
)


def commands_markdown() -> str:
    from .cli import build_parser

    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    helps = {c.dest: c.help for c in sub._choices_actions}
    lines = [HEADER]
    for name, sp in sorted(sub.choices.items()):
        usage = sp.format_usage().replace("usage: ", "").strip().replace("\n", " ")
        usage = " ".join(usage.split())
        lines.append(f"## `occ {name}`\n{helps.get(name) or ''}\n\n```\n{usage}\n```\n")
    return "\n".join(lines)
