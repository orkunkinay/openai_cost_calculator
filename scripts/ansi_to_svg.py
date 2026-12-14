#!/usr/bin/env python3
"""Render captured terminal output (with ANSI colours) as a standalone SVG screenshot."""
from __future__ import annotations

import html
import re
import sys

PALETTE = {30: "#45475a", 31: "#f38ba8", 32: "#a6e3a1", 33: "#f9e2af", 34: "#89b4fa", 35: "#cba6f7", 36: "#94e2d5", 37: "#bac2de"}
TOKEN = re.compile(r"\x1b\[([0-9;]*)m")


def spans(line: str):
    fg, bold, dim, pos = None, False, False, 0
    for m in TOKEN.finditer(line):
        if m.start() > pos:
            yield line[pos:m.start()], fg, bold, dim
        for code in (int(c or 0) for c in m.group(1).split(";")):
            if code == 0:
                fg, bold, dim = None, False, False
            elif code == 1:
                bold = True
            elif code == 2:
                dim = True
            elif 30 <= code <= 37:
                fg = PALETTE[code]
            elif 90 <= code <= 97:
                fg = PALETTE[code - 60]
            elif code == 39:
                fg = None
        pos = m.end()
    if pos < len(line):
        yield line[pos:], fg, bold, dim


def render(text: str, title: str, cols: int = 0) -> str:
    lines = text.rstrip("\n").split("\n")
    plain = [TOKEN.sub("", l) for l in lines]
    width = max([cols] + [len(p) for p in plain])
    cw, lh, pad = 8.4, 19, 18
    w, h = int(width * cw + pad * 2), int(len(lines) * lh + pad * 2 + 30)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">',
           f'<rect width="{w}" height="{h}" rx="10" fill="#1e1e2e"/>',
           '<circle cx="20" cy="18" r="5.5" fill="#f38ba8"/><circle cx="40" cy="18" r="5.5" fill="#f9e2af"/><circle cx="60" cy="18" r="5.5" fill="#a6e3a1"/>',
           f'<text x="{w / 2}" y="22" fill="#6c7086" font-family="Menlo,Consolas,monospace" font-size="12" text-anchor="middle">{html.escape(title)}</text>']
    for i, line in enumerate(lines):
        y = pad + 30 + i * lh
        parts = "".join(
            f'<tspan fill="{fg or "#cdd6f4"}"{" font-weight=\"bold\"" if b else ""}{" opacity=\"0.6\"" if d else ""}>{html.escape(t)}</tspan>'
            for t, fg, b, d in spans(line)
        )
        out.append(f'<text x="{pad}" y="{y}" xml:space="preserve" font-family="Menlo,Consolas,DejaVu Sans Mono,monospace" font-size="14">{parts}</text>')
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    src, dst, title = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "terminal"
    open(dst, "w", encoding="utf-8").write(render(open(src, encoding="utf-8").read(), title))
