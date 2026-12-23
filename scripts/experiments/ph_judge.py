"""Judge the deposition-thickness arms (design section 8.22.4: P-H1 / P-H2 / P-H3 / P-H4).

Role:
    Turns the four registered branches of section 8.22.4 into one mechanical verdict from the
    sampler CSVs (surface at 20 s and 150 s, centre at 150 s, solid mass at 0 s and 150 s) and
    the prediction table of section 8.22.3.  The gradient is surface@150 - centre@150, the same
    quantity the baseline row of that table prints (172.0 K).
Callers:
    Operator, after runs/_shallowband and runs/_deepband reach 150 s.  Design:
    docs/design/acceptance_rescoping_2026-11-23.md section 8.22; audit section 5.153.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cb_judge import at_time, center_csv, mass_series, read_sampling  # noqa: E402

BASE = {"surface20": 422.4, "surface150": 653.2, "gradient": 172.0, "xmass": 13.878}
BANDS = {
    "shallow": {"surface20": (440.0, 480.0), "surface150": (665.0, 710.0),
                "gradient": (195.0, 250.0), "xmass": (13.0, 20.0)},
    "deep": {"surface20": (395.0, 415.0), "surface150": (620.0, 650.0),
             "gradient": (140.0, 170.0), "xmass": (10.0, 15.0)},
}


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


def measure(label, raw, tol):
    base = Path(raw)
    if not base.exists():
        no_teeth("%s directory missing: %s" % (label, raw))
    surf = series(base, "TS_surface_point.csv")
    if not surf:
        no_teeth("%s: no TS_surface_point.csv under %s" % (label, raw))
    s20 = at_time(surf, 20.0, tol)
    s150 = at_time(surf, 150.0, tol)
    c150 = at_time(read_sampling(center_csv(base)), 150.0, tol)
    ms = mass_series(base)
    if not ms:
        no_teeth("%s: no solid-species integrals under %s" % (label, raw))
    m0 = ms[0][1]
    m150 = at_time(ms, 150.0, tol)
    if None in (s20, s150, c150, m150) or m0 == 0.0:
        no_teeth("%s: missing sample surface20=%s surface150=%s centre150=%s m150=%s"
                 % (label, s20, s150, c150, m150))
    row = {"surface20": s20, "surface150": s150, "gradient": s150 - c150,
           "xmass": 100.0 * (1.0 - m150 / m0), "centre150": c150}
    print("%s" % label)
    print("  surface 20 s %.2f K   150 s %.2f K   centre 150 s %.2f K    gradient %.2f K   X_mass %.2f %% "
          % (s20, s150, c150, row["gradient"], row["xmass"]))
    return row


def inside(row, arm):
    band = BANDS[arm]
    return (band["surface20"][0] <= row["surface20"] <= band["surface20"][1]
            and band["gradient"][0] <= row["gradient"] <= band["gradient"][1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shallow", required=True, help="DIR of the H-shallow leg (root or sampler subdirectory)")
    ap.add_argument("--deep", required=True, help="DIR of the H-deep leg")
    ap.add_argument("--tol", type=float, default=0.8)
    args = ap.parse_args(argv)

    sh = measure("H-shallow", args.shallow, args.tol)
    dp = measure("H-deep", args.deep, args.tol)
    print("")
    print("  baseline (runs/_an783)  surface 20 s %.1f K  gradient %.1f K  X_mass %.3f %% "
          % (BASE["surface20"], BASE["gradient"], BASE["xmass"]))

    p2 = sh["surface20"] >= 490.0
    p1 = inside(sh, "shallow")
    p3 = (BANDS["shallow"]["surface20"][0] <= sh["surface20"] <= BANDS["shallow"]["surface20"][1]
          and sh["gradient"] < 180.0)
    p4 = dp["surface20"] >= BASE["surface20"]
    flags = [("P-H2", p2), ("P-H1", p1), ("P-H3", p3), ("P-H4", p4)]
    print("")
    print("P-H2  shallow surface20 %.2f >= 490 : %s" % (sh["surface20"], "FLAGGED" if p2 else "no"))
    print("P-H1  shallow surface20 in [440,480] and gradient in [195,250] : %s" % ("FLAGGED" if p1 else "no"))
    print("P-H3  shallow surface20 in band but gradient %.2f < 180 : %s" % (sh["gradient"], "FLAGGED" if p3 else "no"))
    print("P-H4  deep surface20 %.2f >= baseline %.2f : %s"
          % (dp["surface20"], BASE["surface20"], "FLAGGED" if p4 else "no"))

    hits = [name for name, hit in flags if hit]
    verdict = hits[0] if hits else "INCONCLUSIVE"
    print("")
    print("VERDICT: %s" % verdict)
    if len(hits) > 1:
        print("NOTE: also flagged %s - resolve by hand against design 8.22.4" % ", ".join(hits[1:]))
    code = {"P-H1": 0, "P-H2": 1, "P-H3": 3, "P-H4": 4}.get(verdict, 5)
    return code


if __name__ == "__main__":
    sys.exit(main())
