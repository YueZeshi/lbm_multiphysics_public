"""Find directories that a 0o700 mkdir left unusable, and remove them.

Background
----------
``tempfile.mkdtemp()`` / ``TemporaryDirectory()`` and pytest's
``TempPathFactory`` all create their directory with ``os.mkdir(path, 0o700)``.
On this machine that yields a directory which cannot be written to, listed, or
removed -- every one of those raises ``PermissionError [WinError 5]``, and so
does ``rmdir``.  ``takeown`` and ``icacls`` are refused as well (the harness
sandbox blocks privilege acquisition, verified against a HEALTHY directory too),
so these cannot be removed from an ordinary session.

This script therefore does two things:

1. reports every unusable directory it can find, with the exact commands that
   remove it -- for you to paste into an ELEVATED PowerShell/cmd;
2. attempts the deletion itself, so it works unchanged on a machine where the
   block is not present.

Nothing is deleted silently: the count found, the count removed, and the count
left behind are all printed.

Usage
-----
    python scripts/clean_unusable_temp_dirs.py            # report + try
    python scripts/clean_unusable_temp_dirs.py --root _tmp
    python scripts/clean_unusable_temp_dirs.py --print-only

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def unusable(d: Path) -> bool:
    """True when the directory exists but cannot be listed or removed."""
    if not d.is_dir():
        return False
    try:
        os.listdir(d)
    except PermissionError:
        return True
    except OSError:
        return True
    return False


def find(root: Path) -> list[Path]:
    """Depth-1 scan: a poisoned directory cannot be descended into anyway."""
    out: list[Path] = []
    if not root.is_dir():
        return out
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and unusable(entry):
            out.append(entry)
    return out


def removal_commands(d: Path) -> list[str]:
    return [
        f'takeown /F "{d}" /R /D Y',
        f'icacls "{d}" /reset /T /C',
        f'icacls "{d}" /grant "%USERNAME%":(OI)(CI)F /T /C',
        f'rmdir /S /Q "{d}"',
    ]


def try_remove(d: Path) -> bool:
    shutil.rmtree(d, ignore_errors=True)
    return not d.exists()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="_tmp",
                    help="directory to scan (default _tmp)")
    ap.add_argument("--print-only", action="store_true",
                    help="report, do not attempt deletion")
    args = ap.parse_args()

    root = (ROOT / args.root).resolve()
    bad = find(root)

    print(f"scanned : {root}")
    print(f"unusable directories: {len(bad)}")
    if not bad:
        print("OK: nothing unusable under this root")
        return 0

    removed, stuck = [], []
    for d in bad:
        if not args.print_only and try_remove(d):
            removed.append(d)
        else:
            stuck.append(d)

    for d in removed:
        print(f"  REMOVED {d}")
    if stuck:
        print(f"\n{len(stuck)} directory(ies) could NOT be removed from this")
        print("session -- takeown/icacls are refused (verified against a healthy")
        print("directory too, so it is a privilege block, not these ACLs).")
        print("Run the following in an ELEVATED shell:\n")
        for d in stuck:
            for cmd in removal_commands(d):
                print("   " + cmd)
            print()
        print("They are gitignored and hold nothing the repo needs; leaving them")
        print("only costs disk.  Nothing in the toolchain creates them any more --")
        print("scripts/workspace_tmp.py replaced the four mkdtemp call sites.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())