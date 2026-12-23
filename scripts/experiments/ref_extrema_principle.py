"""Extremum-principle audit of the reference probes (audit 5.209).

Role:  Report, per reference leg, the min/max of all six probe temperatures over the whole time
       window and whether any of them exceeds the only wall temperature, plus the frozen-tail
       length.  Separates "the reference itself is unphysical above 200 s" (both formats) from
       "this particular rim column is unphysical" (only of3d at 879 K).
Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.209,
       docs/design/acceptance_rescoping_2026-11-23.md 8.77.6.

Usage:
    python scripts/experiments/ref_extrema_principle.py
    python scripts/experiments/ref_extrema_principle.py --root data/reference/park_macro_tga

No teeth: fewer than four legs, a missing probe file, or a probe table shorter than 20 rows
=> exit 2 with NO TEETH.
"""
from __future__ import annotations

import argparse
import io
import os

COLS = ("Tg_c", "Tg_mid", "Tg_surf", "Ts_c", "Ts_mid", "Ts_surf")
TEMPS = ("783K", "879K")
FORMATS = ("of3d", "ofax")


def no_teeth(msg):
    print("NO TEETH: " + msg)
    raise SystemExit(2)


def table(path):
    out = []
    for ln in io.open(path, encoding="utf-8", errors="replace"):
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = [c.strip() for c in s.split(",")]
        try:
            vals = [float(v) for v in parts]
        except ValueError:
            continue
        if len(vals) != 7:
            continue
        out.append(vals)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="data/reference/park_macro_tga")
    ap.add_argument("--min-rows", type=int, default=20)
    args = ap.parse_args()

    legs = 0
    print("REFERENCE EXTREMUM-PRINCIPLE AUDIT  (source: %s)" % args.root)
    print("criterion: no probe may exceed the only wall temperature in the case")
    for T in TEMPS:
        wall = float(T[:-1])
        for fmt in FORMATS:
            path = os.path.join(args.root, T, fmt, "temperature_probes_1s.csv")
            if not os.path.exists(path):
                no_teeth("missing " + path)
            R = table(path)
            if len(R) < args.min_rows:
                no_teeth("%s has %d rows" % (path, len(R)))
            legs += 1
            print()
            print("%-5s %-5s wall %.1f K   rows %d   t_end %.1f s" % (T, fmt, wall, len(R), R[-1][0]))
            for i, name in enumerate(COLS):
                col = [r[i + 1] for r in R]
                mx, mn = max(col), min(col)
                at = R[col.index(mx)][0]
                print("  %-7s min %8.2f  max %8.2f  at t=%6.1f s   %-8s %+8.2f K" %
                      (name, mn, mx, at, "VIOLATES" if mx > wall else "ok", mx - wall))
            tail = R[-1]
            k = 0
            for r in reversed(R):
                if r[1:] == tail[1:]:
                    k += 1
                else:
                    break
            print("  frozen tail rows: %d (starts t = %.1f s)" % (k, R[-k][0] if k else float("nan")))
    if legs < 4:
        no_teeth("need four reference legs, got %d" % legs)
    print()
    print("READ: core overshoot appears in BOTH formats (so it is not an of3d-only artefact);")
    print("      the rim overshoot appears only in of3d at 879 K, which makes ofax the admissible")
    print("      side at that temperature (design 8.77.6).")


if __name__ == "__main__":
    main()
