"""Judge the double-knob arm (design section 8.25: G08-P1 / P2 / P3 / P4).

Role:
    Turns the four registered branches of section 8.25 into one mechanical verdict from the
    sampler CSVs only (surface at 20 s and 150 s, centre at 50 s and 150 s, solid mass at 0 s
    and 150 s).  No band is read from anything but section 8.25, and P4 is the pair of
    observables that the arm was NOT fitted against.
Callers:
    Operator, after runs/_g08cf02 reaches 150 s.  Design: docs/design/acceptance_rescoping_2026-11-23.md
    section 8.25; audit: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.153.21.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cb_judge import at_time, center_csv, mass_series, read_sampling  # noqa: E402

REF = {"surface20": 455.8, "surface150": 756.6, "centre50": 322.5, "centre150": 532.1, "xmass": 42.53}
BANDS = {"surface20": 30.0, "surface150": 20.0, "centre50": 8.0, "centre150": 10.0, "xmass": 3.0}


def no_teeth(message):
    print("NO TEETH: %s" % message)
    sys.exit(2)


def series(base, name):
    direct = base / name
    if not direct.exists():
        nested = sorted(base.glob("*/" + name))
        if not nested:
            return []
        direct = nested[0]
    return read_sampling(direct)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", required=True, help="LABEL=DIR; DIR is the leg root or its sampler subdirectory")
    ap.add_argument("--tol", type=float, default=0.8)
    args = ap.parse_args(argv)

    label, raw = args.leg.split("=", 1)
    base = Path(raw)
    if not base.exists():
        no_teeth("leg directory missing: " + raw)
    surf = series(base, "TS_surface_point.csv")
    if not surf:
        no_teeth("no TS_surface_point.csv under " + raw)
    s20 = at_time(surf, 20.0, args.tol)
    s150 = at_time(surf, 150.0, args.tol)
    cent_rows = read_sampling(center_csv(base))
    c50 = at_time(cent_rows, 50.0, args.tol)
    c150 = at_time(cent_rows, 150.0, args.tol)
    ms = mass_series(base)
    if not ms:
        no_teeth("no solid-species integrals under " + raw)
    m0 = ms[0][1]
    m150 = at_time(ms, 150.0, args.tol)
    if None in (s20, s150, c50, c150, m150) or m0 == 0.0:
        no_teeth("missing sample: surface20=%s surface150=%s centre50=%s centre150=%s m150=%s"
                 % (s20, s150, c50, c150, m150))

    x_mass = 100.0 * (1.0 - m150 / m0)
    print("leg %s at t = 150 s" % label)
    print("  surface 20 s %.2f K (d %+.2f)   150 s %.2f K (d %+.2f)"
          % (s20, s20 - REF["surface20"], s150, s150 - REF["surface150"]))
    print("  centre  50 s %.2f K (d %+.2f)   150 s %.2f K (d %+.2f)"
          % (c50, c50 - REF["centre50"], c150, c150 - REF["centre150"]))
    print("  X_mass  %.2f %% (d %+.2f pp)" % (x_mass, x_mass - REF["xmass"]))

    p1 = abs(s20 - REF["surface20"]) <= BANDS["surface20"]
    p2 = abs(s150 - REF["surface150"]) <= BANDS["surface150"]
    p3 = abs(c150 - REF["centre150"]) <= BANDS["centre150"] and abs(x_mass - REF["xmass"]) <= BANDS["xmass"]
    p4 = abs(c50 - REF["centre50"]) <= BANDS["centre50"] and abs(x_mass - REF["xmass"]) <= BANDS["xmass"]
    print("")
    print("G08-P1  |surface20 - 455.8| = %.2f <= 30.0 : %s" % (abs(s20 - REF["surface20"]), "PASS" if p1 else "FAIL"))
    print("G08-P2  |surface150 - 756.6| = %.2f <= 20.0 : %s" % (abs(s150 - REF["surface150"]), "PASS" if p2 else "FAIL"))
    print("G08-P3  |centre150 - 532.1| = %.2f <= 10.0 and |X_mass - 42.53| = %.2f <= 3.0 : %s"
          % (abs(c150 - REF["centre150"]), abs(x_mass - REF["xmass"]), "PASS" if p3 else "FAIL"))
    print("G08-P4  |centre50 - 322.5| = %.2f <= 8.0 and X_mass band : %s"
          % (abs(c50 - REF["centre50"]), "PASS" if p4 else "FAIL"))
    print("VERDICT: %s" % ("G08-P1..P4 all PASS" if (p1 and p2 and p3 and p4) else "band(s) missed"))
    return 0 if (p1 and p2 and p3 and p4) else 1


if __name__ == "__main__":
    sys.exit(main())
