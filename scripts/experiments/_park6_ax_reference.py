"""Print the archived ax park6 reference values (X, TS_center) at chosen times.

Role: evidence helper — fills the reference half of the 3D-vs-ax table.
Callers: manual.

Reads the archived ax sampling trees through the same helpers as
``compare_3d_vs_ax_park6.py`` so the numbers cannot drift from the comparator.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import compare_3d_vs_ax_park6 as cmp  # same directory

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOTS = (
    "runs/park6_ofaligned_2026-10-29",
    "runs/park6_rerun_2026-10-31",
    "runs/park6_lead_2026-10-30",
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--times", default="50 100 200")
    ap.add_argument("--ax-root", action="append", dest="ax_roots")
    args = ap.parse_args()
    times = [float(t) for t in args.times.split()]
    roots = [REPO / r for r in (args.ax_roots or DEFAULT_ROOTS)]

    for temp in cmp.TEMPS:
        directory, leg = cmp.pick_ax_leg(roots, temp)
        if "t" not in leg:
            print(f"T{temp}: missing")
            continue
        conv = cmp.conversion(leg)
        cells = []
        for t in times:
            x = float(np.interp(t, leg["t"], conv))
            tc = (
                float(np.interp(t, leg["t"], leg["TS_center"]))
                if "TS_center" in leg
                else float("nan")
            )
            cells.append(f"t={t:.0f}: X={100 * x:6.2f}% TS_c={tc:7.2f}K")
        print(f"T{temp}  [{directory.relative_to(REPO)}]  " + " | ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
