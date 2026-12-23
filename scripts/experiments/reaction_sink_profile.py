"""Per-shell endothermic sink of drying and pyrolysis from the stored species source fields.

Role:    Reads \u0060specie_*_dS\u0060 (per-macro-step increments, kg/m^3) of one 3D frame, converts them to W with
         \u0060--dt\u0060 and the configured reaction enthalpies, and prints the sink per depth band inside the particle.
Callers: audit \u00a75.288 (where the 60 s interior heat goes). Not wired into the solver.

Why:     The 60 s centre is 30.6 K cold while the 150 s endpoint matches, so the question is whether the interior is
         starved of supply or spending its heat on endothermic chemistry. This tool answers the split: at 60 s drying
         and pyrolysis together take ~6.8 W of a ~22 W net input, and the drying part sits at 1.5-4 mm depth.

Usage:   python scripts/experiments/reaction_sink_profile.py --frame runs/<leg>/ckpt/step_0024000.npz --dt 2.5e-3
         [--dH-dry 2.26e6] [--dH-pyro 80000]
"""
from __future__ import annotations

import argparse
import io

import numpy as np

CEN = np.array([0.0265, 0.0265, 0.150])
R = 0.0127
SHAPE = (53, 53, 300)


def depth_mm(dx):
    xs = (np.arange(SHAPE[0]) + 0.5) * dx
    ys = (np.arange(SHAPE[1]) + 0.5) * dx
    zs = (np.arange(SHAPE[2]) + 0.5) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    rr = np.sqrt((X - CEN[0]) ** 2 + (Y - CEN[1]) ** 2 + (Z - CEN[2]) ** 2)
    return (rr - R) * 1.0e3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", action="append", required=True)
    ap.add_argument("--dt", type=float, required=True, help="physical seconds per macro step (e.g. 2.5e-3)")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--solid-min", type=float, default=0.05)
    ap.add_argument("--dH-dry", type=float, default=2.26e6, help="drying enthalpy, J/kg of moisture (default 2.26e6)")
    ap.add_argument("--dH-pyro", type=float, default=80000.0, help="wood->volatiles enthalpy, J/kg (default 80000)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    dep = depth_mm(args.dx)
    V = args.dx ** 3
    edges = np.array([-12.7, -9.0, -6.0, -4.0, -2.5, -1.5, -0.75, -0.25, 0.0, 0.25])
    lines = []
    for path in args.frame:
        d = np.load(path)
        inside = np.asarray(d["solid"], dtype=np.float64) > args.solid_min
        dm = np.asarray(d["specie_moisture_dS"], dtype=np.float64)
        dw = np.asarray(d["specie_wood_dS"], dtype=np.float64)
        Ts = 250.0 + 2050.0 * np.asarray(d["TS_S"], dtype=np.float64)
        lines.append("== %s  t=%.4g s  dt=%.4g s" % (path, float(d["t"]), args.dt))
        lines.append("   depth band      cells   dry W     pyro W    total W   Tmean")
        tot_d = tot_p = 0.0
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            m = inside & (dep >= lo) & (dep < hi)
            n = int(m.sum())
            if n == 0:
                lines.append("   %+6.2f..%+6.2f       0        -         -         -" % (lo, hi))
                continue
            pd = -args.dH_dry * float(dm[m].sum()) * V / args.dt
            pp = -args.dH_pyro * float(dw[m].sum()) * V / args.dt
            tot_d += pd
            tot_p += pp
            lines.append("   %+6.2f..%+6.2f  %6d  %8.3f  %8.3f  %8.3f   %.1f K"
                         % (lo, hi, n, pd, pp, pd + pp, float(Ts[m].mean())))
        lines.append("   inside total: dry %.3f W + pyro %.3f W = %.3f W" % (tot_d, tot_p, tot_d + tot_p))
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        io.open(args.out, "w", encoding="utf-8").write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
