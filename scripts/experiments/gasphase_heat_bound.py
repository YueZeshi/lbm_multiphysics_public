"""Bound the gas-phase reaction heat that the routing rule denies to the gas.

Role:    Reads the solid-phase species fields (`specie_*_S`) of one or more 3D frames and prints the standing
         mass of every species inside the particle, then bounds the heat released by the gas-phase reactions
         (`tar => char`, `tar => syngas`, both `deltaH = -42000 J/kg` on tar) by that standing tar mass.
Callers: audit §5.288 / design §8.76.63.3 (OI-71). Not wired into the solver.

Why:     `src/LBM/common/_reaction_base.py:429-471` (`_route_reaction_heat`) sends EVERY reaction heat to TS
         whenever the cell holds solid, so gas-phase reaction heat never reaches the gas inside the bed. This tool
         answers the only question that decides whether that is a lever: how many joules ride on it.

Usage:   python scripts/experiments/gasphase_heat_bound.py --frame runs/<leg>/ckpt/step_0024000.npz [--deltaH -42000]
         [--factor 10]
"""
from __future__ import annotations

import argparse
import io

import numpy as np

SOLID_SPECIES = ("wood", "intermediate", "char", "moisture")
GAS_SPECIES = ("tar", "syngas", "H2O")


def _masses(d, inside, V):
    out = {}
    for name in SOLID_SPECIES + GAS_SPECIES:
        key = "specie_%s_S" % name
        if key not in d.files:
            continue
        a = np.asarray(d[key], dtype=np.float64)
        out[name] = (float(a[inside].sum() * V), float(a.sum() * V))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", action="append", required=True,
                    help="checkpoint .npz (repeatable); the solid threshold is --solid-min")
    ap.add_argument("--dx", type=float, default=1.0e-3, help="cell size in m (default 1.0e-3)")
    ap.add_argument("--solid-min", type=float, default=0.05, help="count a cell as inside above this solid fraction")
    ap.add_argument("--deltaH", type=float, default=-42000.0,
                    help="reaction enthalpy of the gas-phase reactions, J/kg of tar (default -42000)")
    ap.add_argument("--factor", type=float, default=10.0,
                    help="rehearsal factor on the standing tar (default 10x)")
    ap.add_argument("--out", default=None, help="also write the table here (utf-8)")
    args = ap.parse_args(argv)

    V = args.dx ** 3
    lines = []
    tar_standing = []
    for path in args.frame:
        d = np.load(path)
        s = np.asarray(d["solid"], dtype=np.float64)
        inside = s > args.solid_min
        m = _masses(d, inside, V)
        lines.append("== %s  t=%.4g s  inside cells %d" % (path, float(d["t"]), int(inside.sum())))
        for name in SOLID_SPECIES + GAS_SPECIES:
            if name in m:
                lines.append("   %-13s inside %.6e kg   domain %.6e kg" % (name, m[name][0], m[name][1]))
        if "tar" in m:
            tar_standing.append((float(d["t"]), m["tar"][0], m["tar"][1]))
        lines.append("")

    if not tar_standing:
        lines.append("NO TEETH: no frame carried specie_tar_S")
        print("\n".join(lines))
        return 2

    q_coef = -args.deltaH  # J per kg of tar consumed, exothermic positive
    lines.append("gas-phase reaction heat bound (|deltaH| = %.6g J/kg of tar)" % q_coef)
    for t, tin, tdom in tar_standing:
        lines.append("   t=%.4g s: tar %.3e kg inside (%.3e kg domain) -> <= %.4f J if consumed once"
                     % (t, tin, tdom, q_coef * tin))
        lines.append("             x %.1f rehearsal -> <= %.4f J" % (args.factor, q_coef * tin * args.factor))
    text = "\n".join(lines)
    print(text)
    if args.out:
        io.open(args.out, "w", encoding="utf-8").write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
