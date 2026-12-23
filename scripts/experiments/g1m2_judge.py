"""Judge the G1M2 arm (design section 8.18.3) against the 783 K reference.

Role:
    Turns the three registered G1M2 branches (P1/P2/P3) into a mechanical verdict so the
    reading cannot be bent afterwards. Reads the sampling CSVs for the two temperatures and
    the checkpoint frames for the solid mass, because X_mass is a mass ratio, not a column.
Callers:
    Operator, after the G1M2 leg finishes. Design: docs/design/acceptance_rescoping_2026-11-23.md
    section 8.18.3; audit: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.148.
"""
import argparse
import csv
import glob
import os
import sys

REF = {"surface": 756.56, "centre": 532.1, "x_mass": 42.53}
P1 = {"surface": 15.0, "centre": 8.0, "x_mass": 1.5}
P2_SURFACE = 781.6
P3 = {"x_mass": 40.0, "surface": 741.0}
DX = 1.0e-3


def no_teeth(msg):
    print("NO TEETH: " + msg)
    sys.exit(2)


def series(path, time, tol):
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#") or row[0].startswith("t"):
                continue
            try:
                rows.append((float(row[0]), float(row[1])))
            except (ValueError, IndexError):
                continue
    if not rows:
        return None
    best = min(rows, key=lambda r: abs(r[0] - time))
    if abs(best[0] - time) > tol:
        return None
    return best


def solid_mass(frame_dir, time, tol, dx=DX):
    frames = sorted(glob.glob(os.path.join(frame_dir, "step_*.npz")))
    if not frames:
        return None
    import numpy as np
    picked = []
    for path in frames:
        with np.load(path) as d:
            picked.append((float(d["t"]), float(np.sum(np.asarray(d["rhos"], float))) * dx ** 3))
    picked.sort()
    first = picked[0]
    best = min(picked, key=lambda r: abs(r[0] - time))
    if abs(best[0] - time) > tol:
        return None
    return first, best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", required=True, help="sampling directory (holds *_point.csv)")
    ap.add_argument("--ckpt", required=True, help="checkpoint directory (step_*.npz)")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--dx", type=float, default=DX)
    args = ap.parse_args(argv)

    surf = series(os.path.join(args.leg, "TS_surface_point.csv"), args.time, args.tol)
    cent = series(os.path.join(args.leg, "TS_center_point.csv"), args.time, args.tol)
    if surf is None or cent is None:
        no_teeth("no TS_surface / TS_center sample within %.1f s of %.1f s in %s"
                 % (args.tol, args.time, args.leg))
    masses = solid_mass(args.ckpt, args.time, max(args.tol, 5.0), args.dx)
    if masses is None:
        no_teeth("no checkpoint frame near %.1f s in %s" % (args.time, args.ckpt))
    (t0, m0), (t1, m1) = masses
    if t0 > 1.0:
        no_teeth("first frame is t=%.3f s, not the start: X_mass needs the initial mass" % t0)
    x_mass = 100.0 * (1.0 - m1 / m0)

    print("G1M2 reading at t = %.3f s" % surf[0])
    print("  TS_surface %.3f K   (reference %.2f)" % (surf[1], REF["surface"]))
    print("  TS_center  %.3f K   (reference %.2f)" % (cent[1], REF["centre"]))
    print("  m_s  %.6e -> %.6e kg at t=%.3f" % (m0, m1, t1))
    print("  X_mass     %.3f %%    (reference %.2f)" % (x_mass, REF["x_mass"]))
    print("  deltas: surface %+.3f K, centre %+.3f K, x_mass %+.3f pp"
          % (surf[1] - REF["surface"], cent[1] - REF["centre"], x_mass - REF["x_mass"]))

    p1 = (abs(surf[1] - REF["surface"]) <= P1["surface"]
          and abs(cent[1] - REF["centre"]) <= P1["centre"]
          and abs(x_mass - REF["x_mass"]) <= P1["x_mass"])
    print("G1M2-P1  |d_surface| <= %.1f K  and |d_centre| <= %.1f K  and |d_x_mass| <= %.1f pp : %s"
          % (P1["surface"], P1["centre"], P1["x_mass"], "PASS" if p1 else "FAIL"))
    if p1:
        print("VERDICT: G1M2-P1 (H-gain1 plus the gas throughput reproduces the reference; OI-46 retires)")
        return 0
    if surf[1] >= P2_SURFACE:
        print("G1M2-P2  TS_surface >= %.1f K : PASS -> gain 1.0 overshoots, next stop bandPasses 26 (0.77)"
              % P2_SURFACE)
        print("VERDICT: G1M2-P2")
        return 1
    if x_mass < P3["x_mass"] and surf[1] >= P3["surface"]:
        print("G1M2-P3  X_mass < %.1f %% and TS_surface >= %.1f K : PASS -> chemistry/temperature coupling (OI-41)"
              % (P3["x_mass"], P3["surface"]))
        print("VERDICT: G1M2-P3")
        return 3
    print("VERDICT: INCONCLUSIVE - none of P1/P2/P3 holds; record the reading, change no band")
    return 4


if __name__ == "__main__":
    sys.exit(main())
