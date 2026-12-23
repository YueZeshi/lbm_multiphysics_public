#!/usr/bin/env python3
"""Syntax check: compile every .py under src/ and tests/ (deselected)."""

import os
import py_compile
import sys


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    errors = []
    for dirname in ("src", "tests"):
        base = os.path.join(root, dirname)
        for cur, _dirs, files in os.walk(base):
            for fn in files:
                if fn.endswith(".py"):
                    path = os.path.join(cur, fn)
                    try:
                        py_compile.compile(path, doraise=True)
                    except py_compile.PyCompileError as exc:
                        errors.append(str(exc))
    if errors:
        for e in errors:
            print(e, file=sys.stderr)
        sys.exit(1)
    print(f"Syntax OK — {len(errors)} error(s)")


if __name__ == "__main__":
    main()
