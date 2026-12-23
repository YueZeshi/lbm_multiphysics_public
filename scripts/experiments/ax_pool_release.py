"""When does the reaction-heat pool actually release, and how warm is the centre then?

Role:
    Companion to `park5_overheat_shape.py`.  That instrument reports the SHAPE of
    the centre-temperature curve (does it rise, peak and decay?); this one reports
    the TIMING that decides whether it can: for each scheme and furnace level it
    reads the reaction-heat pool named by `ax_exotherm_criteria.SCHEMES` (the
    intermediate solid pool for the six-reaction families, the tar pool for park5,
    the char pool for model-3), finds the pool's maximum, and prints the centre
    temperature at that instant.

    The diagnostic question is whether the pool releases its heat while the centre
    is still hundreds of kelvin below the bath.  If it does, the released heat
    closes part of a large deficit instead of overshooting the bath, and no
    excursion is possible no matter how exothermic the reaction is.  A pool that
    peaks late, when the centre is already near the bath, is the configuration that
    can overshoot.

    The delivered heat is `pool_peak * dH * factor` -- the same three fields the
    exotherm criteria use, so the column reconciles with the pre-registered
    isothermal budget rather than being an independent estimate.

Callers:
    Ad-hoc, from the six-reaction T-scan work; cited by
    .

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_pool_release.py
    .venv/Scripts/python.exe scripts/experiments/ax_pool_release.py --scheme park6 --levels 879
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ax_exotherm_criteria import SCHEMES  # noqa: E402
from tscan_data import scan_state  # noqa: E402

# The families are read from the same scheme table the criteria use, so a scheme
# added there is picked up here without another edit.
FAMILIES = ("park5", "m3", "park6", "park6comsol")


def read_series(path: pathlib.Path, idx: int = 1) -> list[tuple[float, float]]:
    """Two-column sampling CSV -> [(t, value)], skipping the comment header."""
    rows: list[tuple[float, float]] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for rec in csv.reader(fh):
            if len(rec) <= idx:
                continue
            try:
                rows.append((float(rec[0]), float(rec[idx])))
            except ValueError:
                continue  # comment / header lines
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scheme", default=",".join(FAMILIES),
                    help="comma list, print order (default: %(default)s)")
    ap.add_argument("--levels", default="",
                    help="comma list of furnace temperatures (default: all)")
    args = ap.parse_args()

    order = [s.strip() for s in args.scheme.split(",") if s.strip()]
    for name in order:
        if name not in SCHEMES:
            print("unknown scheme %r (known: %s)" % (name, ", ".join(sorted(SCHEMES))))
            return 2
    if args.levels:
        want = [int(x) for x in args.levels.split(",")]
    else:
        want = sorted({int(r["T"]) for name in order for r in scan_state(name)})

    print("Pool = the reaction-heat carrier named in ax_exotherm_criteria.SCHEMES.")
    print("A pool peak while the centre is still far below the bath means the heat")
    print("closes a deficit instead of overshooting it, so no excursion is possible.")
    print("legs below 98 % of their endTime are marked PARTIAL and must not be quoted.")
    print()
    hdr = ("%-12s %5s %-34s %13s %9s %11s %10s %12s"
           % ("scheme", "T[K]", "pool stem", "pool peak[kg]", "t_peak[s]",
              "TS_c@peak", "dT@peak", "delivered[J]"))
    print(hdr)
    print("-" * len(hdr))

    missing = 0
    for name in order:
        rx, pool_species, stem, pool_dh, _ea, factor = SCHEMES[name][:6]
        state = {int(r["T"]): r for r in scan_state(name)}
        for T in [t for t in want if t in state]:
            rec = state[T]
            p_pool = rec["d"] / ("%s.csv" % stem)
            p_cen = rec["d"] / "TS_center_point.csv"
            if not p_pool.exists() or not p_cen.exists():
                print("%-12s %5d %-34s   (leg not found)" % (name, T, stem))
                missing += 1
                continue
            pool = read_series(p_pool)
            centre = dict(read_series(p_cen))
            if not pool or not centre:
                print("%-12s %5d %-34s   (empty series)" % (name, T, stem))
                missing += 1
                continue
            t_pk, v_pk = max(pool, key=lambda kv: kv[1])
            # Same completeness rule the other instruments use (tscan_data.leg_status):
            # a leg below 98 % of its canonical endTime is PARTIAL, never quotable.
            tag = "" if rec["ok"] else "  PARTIAL"
            t_c = min(centre, key=lambda t: abs(t - t_pk))
            delivered = v_pk * pool_dh * factor
            print("%-12s %5d %-34s %13.6e %9.1f %11.3f %10.3f %12.1f%s"
                  % (name, T, stem, v_pk, t_pk, centre[t_c], centre[t_c] - T,
                     delivered, tag))
    print()
    if missing:
        print("%d leg(s) not available" % missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
