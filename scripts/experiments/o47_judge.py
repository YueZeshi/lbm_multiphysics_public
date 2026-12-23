"""Judge the OI-47 pricing leg (design section 8.19, branches P1/P2/P3/P4).

Role:
    Turns the four registered branches into one mechanical verdict: the mid-shell gas-solid
    gap comes from gas_gap_profile, the surface temperature from the sampling CSV, and X_mass
    from the checkpoint frames. No band is read from anything but design section 8.19.
Callers:
    Operator, after runs/_o47 reaches 150 s. Design: docs/design/acceptance_rescoping_2026-11-23.md
    section 8.19; audit: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.150.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gas_gap_profile as ggp  # noqa: E402

P1 = (8.0, 16.0, 700.0, 780.0)
P4 = (16.0, 25.0, 700.0, 780.0)
P2_GAP = 5.0
P3_SURFACE = 783.0
P5 = (345.3, 422.4)  # gain-0.584 baseline at 5 s / 20 s (TS_surface_point.csv, audit 5.153.20)
MID = (0.004, 0.008)


def no_teeth(msg):
    print("NO TEETH: " + msg)
    sys.exit(2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", required=True, help="sampling directory (holds TS_surface_point.csv)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--dt", type=float, default=2.5e-3)
    ap.add_argument("--centre", default="0.0265,0.0265,0.150")
    args = ap.parse_args(argv)

    from_series = None
    path = os.path.join(args.leg, "TS_surface_point.csv")
    if not os.path.exists(path):
        no_teeth("no TS_surface_point.csv in " + args.leg)
    rows = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip() or ln.lstrip().startswith("#") or ln.lstrip()[0].isalpha():
                continue
            parts = ln.split(",")
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                continue
    if not rows:
        no_teeth("no numeric rows in " + path)
    best = min(rows, key=lambda r: abs(r[0] - args.time))
    if abs(best[0] - args.time) > args.tol:
        no_teeth("closest surface sample is t=%.3f, beyond tol" % best[0])
    from_series = best

    got = ggp.pick(args.ckpt, args.time, max(args.tol, 5.0))
    if got is None:
        no_teeth("no checkpoint frame near %.1f s in %s" % (args.time, args.ckpt))
    t_frame, frame = got
    centre = tuple(float(v) for v in args.centre.split(","))
    shells = ggp.shell_table(frame, "3d", args.dx, args.dt, centre, [0.0, 0.004, 0.008, 0.0127], 0.0127)
    mid = [s for s in shells if abs(s[0] - MID[0]) < 1e-9 and abs(s[1] - MID[1]) < 1e-9]
    if not mid:
        no_teeth("mid shell missing from the table")
    gap = mid[0][6]

    import numpy as np
    frames = ggp.frames(args.ckpt)
    masses = []
    for f in frames:
        with np.load(f) as d:
            masses.append((float(d["t"]), float(np.sum(np.asarray(d["rhos"], float))) * args.dx ** 3))
    masses.sort()
    if masses[0][0] > 1.0:
        no_teeth("first frame is t=%.3f, X_mass needs the start" % masses[0][0])
    x_mass = 100.0 * (1.0 - masses[-1][1] / masses[0][1])

    print("O47 reading at t = %.3f s (frame %.3f)" % (from_series[0], t_frame))
    print("  TS_surface   %.3f K" % from_series[1])
    print("  mid gap      %+.3f K   (r 4-8 mm, solid-weighted)" % gap)
    print("  X_mass       %.3f %%" % x_mass)

    early = [(tt, min(rows, key=lambda r: abs(r[0] - tt))) for tt in (5.0, 20.0)]
    e5 = early[0][1]; e20 = early[1][1]
    p5 = e5[1] < P5[0] and e20[1] < P5[1]
    print("  surface@5s   %.3f K   (baseline %.1f, P5 wants < that)" % (e5[1], P5[0]))
    print("  surface@20s  %.3f K   (baseline %.1f, P5 wants < that)" % (e20[1], P5[1]))
    print("O47-P5  %s -> %s" % ("PASS", "weak coupling also cools the early surface; design 8.25 early term must come from deposition depth")
          if p5 else "NOT TRIGGERED")

    if abs(gap) < P2_GAP:
        print("O47-P2  |gap| < %.1f K : PASS -> the coupling did not decouple; exchange is not led by exchangeCoef" % P2_GAP)
        return 1
    if P1[0] <= abs(gap) <= P1[1] and from_series[1] >= P3_SURFACE:
        print("O47-P3  gap in band but TS_surface >= %.1f K : PASS -> overshoot; lower the gain before the conductance" % P3_SURFACE)
        return 3
    if P1[0] <= abs(gap) <= P1[1] and P1[2] <= from_series[1] <= P1[3]:
        print("O47-P1  gap in [%.0f, %.0f] K and TS_surface in [%.0f, %.0f] K : PASS" % P1)
        print("VERDICT: O47-P1 (the interface conductance is the missing closure)")
        return 0
    if P4[0] <= abs(gap) <= P4[1] and P4[2] <= from_series[1] <= P4[3]:
        print("O47-P4  gap in [%.0f, %.0f] K and TS_surface in [%.0f, %.0f] K : PASS" % P4)
        print("VERDICT: O47-P4 (scaling held, the band was drawn from a 1.5 K baseline that is really 2.14 K)")
        return 4
    print("VERDICT: INCONCLUSIVE - none of P1/P2/P3/P4 holds; record the reading, change no band")
    return 5


if __name__ == "__main__":
    sys.exit(main())
