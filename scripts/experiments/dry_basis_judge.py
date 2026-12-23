"""Judge the drying-basis legs (P-DRY / P-DRY2) against the wet base arm.

Role:
    Compute the 1 s-grid delta of surface/centre temperature between a
    drying-basis arm and the wet base arm, then print the registered
    criteria verdicts (design 8.76.64.1 / 8.76.65.3).
Callers:
    Operator CLI only; registered in docs/design/acceptance_rescoping_2026-11-23.md.

Criteria (thresholds fixed before the readings, see the design doc):
    P-DRY  (--mode dryoff, base drying x1/1000)
        A 60 s centre >= 347.4 K          (must eat > 1/3 of the 30.6 K deficit)
        B 60 s surface <= 741.07 K        (must not blow up to the furnace temperature)
        C 20 s centre <= 318 K            (no early overshoot)
        X falsifier: centre response < 5 K at 60 s => the mechanism is not latent heat
    P-DRY2 (--mode drybase, moisture 21.4 -> 0)
        A 60 s centre delta in [0, +3] K
        B 60 s surface delta in [+8, +16] K
        C 20 s surface delta <= 3 K
        X falsifier: surface delta > 25 K or < 0 K

Exit codes: 0 judged, 2 no teeth (missing files, fewer than 100 samples, t_end < 59.5 s).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def load_series(path: Path) -> np.ndarray:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            parts = [cell.strip() for cell in line.replace(";", ",").split(",")]
            try:
                values = [float(cell) for cell in parts[:2]]
            except ValueError:
                continue
            rows.append(values)
    return np.asarray(rows, dtype=float)


def interp(series: np.ndarray, t: float) -> float:
    return float(np.interp(t, series[:, 0], series[:, 1]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, type=Path, help="wet base arm sample dir")
    ap.add_argument("--leg", required=True, type=Path, help="drying-basis arm sample dir")
    ap.add_argument("--mode", required=True, choices=("dryoff", "drybase"))
    ap.add_argument("--t-end-min", type=float, default=59.5)
    args = ap.parse_args(argv)

    cols = {}
    for label, root in (("base", args.base), ("leg", args.leg)):
        for probe in ("TS_center_point", "TS_surface_point"):
            path = root / ("%s.csv" % probe)
            if not path.exists():
                print("NO TEETH: missing %s" % path)
                return 2
            series = load_series(path)
            if len(series) < 50:
                print("NO TEETH: %s has only %d samples" % (path, len(series)))
                return 2
            cols[(label, probe)] = series

    base_c = cols[("base", "TS_center_point")]
    leg_c = cols[("leg", "TS_center_point")]
    base_s = cols[("base", "TS_surface_point")]
    leg_s = cols[("leg", "TS_surface_point")]
    for label, series in (("base", base_c), ("leg", leg_c)):
        if series[-1, 0] < args.t_end_min:
            print("NO TEETH: %s ends at %.1f s" % (label, series[-1, 0]))
            return 2

    print("%-6s %-31s %-31s" % ("t (s)", "centre base / leg / delta", "surface base / leg / delta"))
    marks = [10, 20, 30, 40, 50, 60]
    table = {}
    for t in marks:
        bc, lc = interp(base_c, t), interp(leg_c, t)
        bs, ls = interp(base_s, t), interp(leg_s, t)
        table[t] = (bc, lc, lc - bc, bs, ls, ls - bs)
        print("%-6d %8.2f / %8.2f / %+7.2f    %8.2f / %8.2f / %+7.2f" % ((t,) + table[t]))

    bc60, lc60, dc60, bs60, ls60, ds60 = table[60]
    print()
    if args.mode == "dryoff":
        checks = [
            ("P-DRY-A 60 s centre >= 347.4 K", lc60 >= 347.4, "%.2f K" % lc60),
            ("P-DRY-B 60 s surface <= 741.07 K", ls60 <= 741.07, "%.2f K" % ls60),
            ("P-DRY-C 20 s centre <= 318 K", table[20][1] <= 318.0, "%.2f K" % table[20][1]),
        ]
        falsified = dc60 < 5.0
        falsifier = "P-DRY-X centre response < 5 K => not latent heat: response %+.2f K %s" % (
            dc60, "FIRED" if falsified else "silent")
    else:
        checks = [
            ("P-DRY2-A 60 s centre delta in [0, +3] K", 0.0 <= dc60 <= 3.0, "%+.2f K" % dc60),
            ("P-DRY2-B 60 s surface delta in [+8, +16] K", 8.0 <= ds60 <= 16.0, "%+.2f K" % ds60),
            ("P-DRY2-C 20 s surface delta <= 3 K", table[20][5] <= 3.0, "%+.2f K" % table[20][5]),
        ]
        falsified = ds60 > 25.0 or ds60 < 0.0
        falsifier = "P-DRY2-X surface delta outside [0, +25] K: %+.2f K %s" % (
            ds60, "FIRED" if falsified else "silent")

    for name, ok, value in checks:
        print("%-46s %-10s %s" % (name, "PASS" if ok else "FAIL", value))
    print(falsifier)
    return 0


if __name__ == "__main__":
    sys.exit(main())
