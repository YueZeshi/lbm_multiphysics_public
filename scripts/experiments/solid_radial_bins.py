"""Radial bins of the solid phase, straight from a 3D checkpoint frame.

Role:
    Read one 3D checkpoint frame and report, per normalised radius r/R, the
    volume-weighted solid temperature, the gas temperature, the wood mass
    fraction and the cell count, plus the two pooled sums that make two legs
    comparable (porous volume and stored temperature excess).  Used to compare
    the D3Q7 temperature path against the conservative face-flux operator on
    the same geometry, where a single surface/centre point is not enough.
Callers:
    scripts/experiments/run_config_to_end.py legs, invoked by hand for the
    operator-comparison cases (R71: evidence lands in docs/audit).
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0


def load(path: pathlib.Path) -> dict:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def radius_grid(nx: int, ny: int, nz: int, dx: float, center, radius: float):
    xs = (np.arange(nx) + 0.5) * dx - center[0]
    ys = (np.arange(ny) + 0.5) * dx - center[1]
    zs = (np.arange(nz) + 0.5) * dx - center[2]
    r = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2)
    return r / radius


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame", required=True, help="checkpoint npz")
    ap.add_argument("--dx", type=float, required=True, help="cell size [m]")
    ap.add_argument("--radius", type=float, required=True, help="particle radius [m]")
    ap.add_argument("--center", type=float, nargs=3, required=True, help="sphere centre [m]")
    ap.add_argument("--bins", type=int, default=7, help="number of equal-radius bins")
    args = ap.parse_args(argv)

    frame = load(pathlib.Path(args.frame))
    solid = frame["solid"]
    ts = V_REF + V_SCALE * frame["TS_S"]
    tf = V_REF + V_SCALE * frame["TF_S"]
    rn = radius_grid(*solid.shape, args.dx, args.center, args.radius)
    wood = np.asarray(frame["specie_wood_S"]) if "specie_wood_S" in frame else np.zeros_like(ts)

    inside = solid > 1.0e-12
    vol = args.dx ** 3
    print(f"# {args.frame} t={float(frame['t']):.4f} s  dx={args.dx} R={args.radius}")
    print(f"# solid cells={int(inside.sum())}  porous volume={float((solid * vol).sum()):.6e} m3")
    print(f"# stored excess sum(solid*(T-305))={float((solid * (ts - 305.0) * vol).sum()):.6e} K m3")
    print("bin        ncells   V/Vsolid   TS[K]     TF[K]    wood_mf")
    edges = np.linspace(0.0, 1.0, args.bins + 1)
    tot = inside.astype(np.float64).sum()
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = inside & (rn >= lo) & (rn < hi)
        n = int(m.sum())
        if n == 0:
            print(f"{lo:.2f}-{hi:.2f}  {n:7d}   " + "0.0000      -          -          -")
            continue
        ts_mean = float(ts[m].mean())
        tf_mean = float(tf[m].mean())
        wf = float(wood[m].mean() / max(np.abs(wood[m]).max(), 1.0e-30))
        print(
            f"{lo:.2f}-{hi:.2f}  {n:7d}   {n / tot:7.4f}   "
            f"{ts_mean:8.3f}  {tf_mean:8.3f}  {wf:8.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
