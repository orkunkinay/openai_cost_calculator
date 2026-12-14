#!/usr/bin/env python3
"""Make sure the `occ` CLI is installed and capable.  Stdlib only; prints one JSON object.

Order: already installed and capable -> done.  Otherwise install with uv, pipx or pip --user.
OCC_INSTALL_SPEC overrides the package spec (a path, a git URL or a version pin).
Exit 0 on success, 1 if occ still cannot be used.
"""
import json
import os
import shutil
import subprocess
import sys

DEFAULT_SPECS = ["openai-cost-calculator>=1.4", "git+https://github.com/orkunkinay/openai_cost_calculator"]


def find_occ():
    exe = shutil.which("occ")
    if exe:
        return exe
    for d in (os.path.expanduser("~/.local/bin"), os.path.expanduser("~/.cargo/bin")):
        cand = os.path.join(d, "occ.exe" if os.name == "nt" else "occ")
        if os.path.exists(cand):
            return cand
    return None


def capable(exe):
    try:
        return subprocess.run([exe, "setup", "--help"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def attempts(spec):
    if shutil.which("uv"):
        yield "uv", ["uv", "tool", "install", "--force", spec]
    if shutil.which("pipx"):
        yield "pipx", ["pipx", "install", "--force", spec]
    yield "pip", [sys.executable, "-m", "pip", "install", "--user", "--upgrade", spec]


def main():
    exe = find_occ()
    if exe and capable(exe):
        print(json.dumps({"occ": exe, "installed": False, "capable": True}))
        return 0
    specs = [os.environ["OCC_INSTALL_SPEC"]] if os.environ.get("OCC_INSTALL_SPEC") else DEFAULT_SPECS
    log = []
    for spec in specs:
        for method, cmd in attempts(spec):
            r = subprocess.run(cmd, capture_output=True, text=True)
            log.append({"method": method, "spec": spec, "exit": r.returncode, "tail": (r.stderr or r.stdout).strip()[-200:]})
            exe = find_occ()
            if r.returncode == 0 and exe and capable(exe):
                print(json.dumps({"occ": exe, "installed": True, "capable": True, "method": method, "spec": spec}))
                return 0
    print(json.dumps({"occ": exe, "installed": False, "capable": False, "attempts": log,
                      "help": "Install manually: pip install --user git+https://github.com/orkunkinay/openai_cost_calculator, then ensure ~/.local/bin is on PATH"}))
    return 1


if __name__ == "__main__":
    sys.exit(main())
