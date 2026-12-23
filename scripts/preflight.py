#!/usr/bin/env python3
"""Standalone preflight gate for memory/crash-risk (``闪退``) protection.

Usage
-----
    python scripts/preflight.py --config case.yaml     # parse a yaml case
    python scripts/preflight.py --nx 100 --ny 40 --nz 40 --dim 3 --thermal
    python scripts/preflight.py --config case.yaml --json

Exit code (and gate semantics for CI / wrapper scripts):
    0 = PASS  — safe to run
    1 = WARN  — proceed with caution (use sparingly; inspect the reasons)
    2 = BLOCK — do NOT run; free memory or shrink the grid first

This mirrors `python -m LBM.run.preflight`. Thin wrapper so the scripts/ dir
has a stable entrypoint (also avoids needing `-m` from any cwd).
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from LBM.run.preflight import _cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(_cli())
