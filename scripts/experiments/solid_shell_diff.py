"""Role: Bin the solid-temperature difference of two legs by distance from a point.

Callers: manual campaign tooling (acceptance audit 5.76.7), no imports from src.

Reads two checkpoint frames with the same name (default: the last common step) and
prints, per radial shell: cell count, solid-cell count, mean/max dTS over solid cells,
mean/max dTS over gas cells (a liveness check: gas cells must show 0 if TS only lives
in solid), the enthalpy the difference represents (`rho*cp*solid*dTS*dx^3`) and its
share of the total. Used to tell a volumetric fabrication from a surface-injected one.

Exit codes: 0 = at least one common frame with solid cells, 2 = NO TEETH.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
V_REF = 250.0
V_SCALE = 2050.0


def _load(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(path) as z:
        return z["solid"], V_REF + V_SCALE * z["TS_S"], float(z["t"])


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg-a", required=True)
    ap.add_argument("--leg-b", required=True)
    ap.add_argument("--frame", help="frame name (default: last common step_*.npz)")
    ap.add_argument("--center", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--rho-cp", type=float, default=630.0 * 1800.0)
    ap.add_argument("--bins", type=int, default=14, help="one shell per mm up to this radius")
    args = ap.parse_args(argv)

    a_dir, b_dir = pathlib.Path(args.leg_a), pathlib.Path(args.leg_b)
    if args.frame:
        name = args.frame
    else:
        common = [p.name for p in sorted(a_dir.glob("step_*.npz")) if (b_dir / p.name).is_file()]
        if not common:
            print("NO TEETH: no common frame name")
            return 2
        name = common[-1]
    sa, tsa, t_a = _load(a_dir / name)
    sb, tsb, t_b = _load(b_dir / name)
    if sa.shape != sb.shape:
        print("NO TEETH: shape mismatch %s vs %s" % (sa.shape, sb.shape))
        return 2
    nx, ny, nz = sa.shape
    dx = args.dx
    cx, cy, cz = args.center
    xs = (np.arange(nx) + 0.5) * dx - cx
    ys = (np.arange(ny) + 0.5) * dx - cy
    zs = (np.arange(nz) + 0.5) * dx - cz
    gx, gy, gz = np.meshgrid(xs, ys, zs)
    r = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
    d_ts = tsb - tsa
    solid = sa
    if not (solid > 0).any():
        print("NO TEETH: no solid cells in frame %s" % name)
        return 2
    total = float((args.rho_cp * solid * d_ts * dx ** 3).sum())
    print("# frame %s  t=%.4f s  A=%s  B=%s" % (name, t_a, a_dir, b_dir))
    print("# solid cells %d  gas cells %d  total enthalpy difference %+.3f J"
          % (int((solid > 0).sum()), int((solid == 0).sum()), total))
    print("# gas-cell dTS: mean %+.3e  max %.3e"
          % (float(d_ts[solid == 0].mean()), float(np.abs(d_ts[solid == 0]).max())))
    print("%10s %8s %8s %11s %11s %11s %9s"
          % ("r band", "cells", "solid>0", "mean dTS_s", "max dTS_s", "E [J]", "share"))
    for lo in range(args.bins):
        m = (r >= lo * dx) & (r < (lo + 1) * dx) & (solid > 0)
        if not m.any():
            continue
        e = float((args.rho_cp * solid[m] * d_ts[m] * dx ** 3).sum())
        print("%6d-%3dmm %8d %8d %11.3f %11.3f %+11.3f %8.1f%%"
              % (lo, lo + 1, int(m.sum()), int(m.sum()),
                 float(d_ts[m].mean()), float(d_ts[m].max()), e,
                 100.0 * e / total if total else float("nan")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
