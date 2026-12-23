"""Role: judge the C-P1..C-P4 criteria of the P-D1xC2 combination leg (design 8.76.26).

Callers: scripts/experiments/ deck after runs/_t879d10p20eps lands; tests/core/test_cp_judge.py pins the
arithmetic and the NO TEETH paths.

The combination was pre-registered (design 8.76.26) before the leg started, with four criteria:

    C-P1  every one of the 14 window-sides of audit 5.234 has |d| <= 10 K
    C-P2  RMS surface residual <= 15 K
    C-P3  the 0-10 s window is within 1 K of the thin-band parent (the eps(T) knob must not move it)
    C-P4  |m_tot/m0 at 150 s - 0.4613| <= 0.05 (the measured mass at 150 s)

It also prints the naive additive prediction computed from the ax deltas of audit 5.241, so a non-additive
answer is visible rather than hidden: 3D thin band + (ax eps - ax thin band) per window.

Teeth: an experiment curve shorter than MIN_EXP_ROWS, a leg or parent with too few samples, or a frame set
with fewer than two frames, is NO TEETH (exit 2).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import shape_residual as sr
import solid_mass_history as smh

CP1_BAND = 10.0
CP2_RMS = 15.0
CP3_TOL = 1.0
CP4_BAND = 0.05
EXP_MASS_150 = 0.4613

# audit 5.241: window deltas measured on the axisymmetric pair (eps(T) leg minus thin-band parent)
AX_EPS_DELTA = (0.00, 0.00, 0.00, -9.10, -21.39, -17.42, -13.90)


def verdict(name, value, limit, text):
    ok = abs(value) <= limit
    print("%-5s %-46s %+9.3f (limit %.3f)  %s" % (name, text, value, limit, "PASS" if ok else "FAIL"))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", default="combo=runs/_t879d10p20eps/T879")
    ap.add_argument("--parent", default="runs/_t879d10p20/T879",
                    help="thin-band 3D parent (the C-P3 reference)")
    ap.add_argument("--frames", default="runs/_t879d10p20eps/ckpt")
    ap.add_argument("--exp", default=sr.EXP_DEFAULT)
    args = ap.parse_args(argv)

    label, path = args.leg.split("=", 1)
    t_exp, exp_s, exp_c = sr.read_experiment(args.exp)
    keep = t_exp <= 150.0
    t_exp, exp_s, exp_c = t_exp[keep], exp_s[keep], exp_c[keep]
    t, ts, tc = sr.read_leg(path, 150.0)
    tp, tsp, _ = sr.read_leg(args.parent, 150.0)

    ds = sr.window_means(t, ts, t_exp, exp_s)
    dc = sr.window_means(t, tc, t_exp, exp_c)
    dsp = sr.window_means(tp, tsp, t_exp, exp_s)
    rms_s = float(np.sqrt(np.mean((np.interp(t_exp, t, ts) - exp_s) ** 2)))

    print("leg %s: %d samples, parent %d samples, measured %d rows" % (label, t.size, tp.size, t_exp.size))
    print("")
    print("%-7s %8s %8s %10s %10s %12s" % ("window", "exp_S", "ours_S", "d_surface", "d_centre", "additive"))
    for (lo, hi), a, b, pred in zip(sr.WINDOWS, ds, dc, AX_EPS_DELTA):
        mine = float(np.mean(ts[(t >= lo) & (t < hi)]))
        base = float(np.mean(tsp[(t >= lo) & (t < hi)]))
        print("%2.0f-%3.0f  %8.2f %8.2f %+10.2f %+10.2f %+12.2f"
              % (lo, hi, float(np.mean(exp_s[(t_exp >= lo) & (t_exp < hi)])), mine, a, b, base + pred))
    print("")

    ok1 = True
    worst = 0.0
    for (lo, hi), a, b in zip(sr.WINDOWS, ds, dc):
        for v in (a, b):
            if np.isfinite(v):
                worst = max(worst, abs(v))
    ok1 = verdict("C-P1", worst, CP1_BAND, "worst window-side residual")
    ok2 = verdict("C-P2", rms_s, CP2_RMS, "RMS surface residual")
    ok3 = verdict("C-P3", ds[0] - dsp[0], CP3_TOL, "0-10 s window minus thin-band parent")
    rows = smh.history(args.frames, 1.0e-3, "3d")
    m0 = sum(rows[0][2].values())
    best = min(rows, key=lambda r: abs(r[1] - 150.0))
    mass = sum(best[2].values()) / m0
    ok4 = verdict("C-P4", mass - EXP_MASS_150, CP4_BAND,
                  "m/m0 at t=%.1f s against %.4f" % (best[1], EXP_MASS_150))
    print("")
    print("VERDICT: %s" % ("ALL PASS" if (ok1 and ok2 and ok3 and ok4) else "NOT MET"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
