"""Locate arm B's NaN: the BC guard is already there, so something else is wrong.

WHAT IS ALREADY ESTABLISHED
`apply_flow_BC` DOES skip solid face cells:
    for i in range(nr):
        for face in ti.static([2, 3]):
            j = 0 if face == 2 else nz - 1
            if self.LBM.solid[i, j] <= 0:
                self._z_flow_bc_point(face, i)
with a comment recording that the guard was dropped by a refactor (249903ab) and
restored.  So "put a solid layer at the inlet and let only a few cells take inflow" is
SUPPORTED TODAY, and it gives a spatial inlet profile geometrically, with no new BC
type needed.

But the blocked-annulus arm still NaN'd at step 10000, so the guard is not the problem.
This finds where the field first goes non-finite and what is there.

WHAT IT PRINTS, every 200 steps until failure
  * |v|max and rho min/max, so a blow-up is told from a collapse;
  * the location of the first non-finite value, in (r, z) and in mm;
  * the solid field and the porous fields at and around that location;
  * the peak velocity in the hole and the value on the face, so "the BC drove the
    right cells" is checked rather than assumed.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

from jet_inlet_blocking_probe import R_NOZ, R_TUBE, build  # noqa: E402

NU = 1.5e-5
D_NOZ = 2.0 * R_NOZ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=12.5)
    ap.add_argument("--cells", type=float, default=80.0)
    ap.add_argument("--u-lu", type=float, default=0.02)
    ap.add_argument("--seconds", type=float, default=0.35)
    ap.add_argument("--lz", type=float, default=0.012)
    ap.add_argument("--every", type=int, default=200)
    args = ap.parse_args()

    dx = D_NOZ / args.cells
    u_jet = args.re * NU / D_NOZ
    dt = args.u_lu * dx / u_jet
    cfg = build(dx, dt, u_jet, True, args.lz)     # face at u_jet, annulus blocked below
    cfg["timeControl"]["endTime"] = args.seconds
    cfg["geometry"]["throat"] = {
        "type": "box",
        "center": [0.5 * (R_NOZ + R_TUBE), 0.0005],
        "size": [R_TUBE - R_NOZ, 0.001, R_TUBE - R_NOZ],
    }
    cfg["initialCondition"]["solid"]["throat_solid"] = {
        "zone": "throat", "type": "poro", "rho": 2200.0, "porosity": 0.0,
        "porousModel": "darcy-high", "darcy": 1.0e14,
    }
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("loc")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(args.seconds / dt)
    r_c = (np.arange(lb.nr) + 0.5) * dx
    print(f"  grid {lb.nr}x{lb.nz}  DX={dx*1e3:.4f} mm  {n_steps} steps  "
          f"u_jet={u_jet:.5f} m/s = {args.u_lu} lu")
    s = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    print(f"  solid on the inlet face (j=0): open cells = "
          f"{int(np.count_nonzero(s[:, 0] < 0.5))}/{lb.nr}  "
          f"(the bore is {2*R_NOZ/dx:.0f} cells across)")
    print(f"  face open radius = "
          f"{r_c[s[:, 0] < 0.5].max()*1e3 if np.any(s[:, 0] < 0.5) else 0:.4f} mm")
    for nm in ("porous_fraction", "coefDarcy", "rhos"):
        f = getattr(lb, nm, None)
        if f is None or not hasattr(f, "to_numpy"):
            continue
        a = np.asarray(f.to_numpy(), dtype=np.float64)
        print(f"  {nm}: nonzero={int(np.count_nonzero(a))} max={a.max():.4g}")
    print()
    print(f"  {'step':>7} {'|v|max':>10} {'rho min':>10} {'rho max':>10} "
          f"{'uz@face':>10} {'uz@hole':>10}")
    for n in range(1, n_steps + 1):
        lb.step()
        if n % args.every and n != n_steps:
            continue
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
        fin = np.isfinite(v).all(axis=2) & np.isfinite(rho)
        uz = v[:, :, 1]
        uface = uz[:, 0].max()
        j3 = min(int(3.0 / (dx * 1e3)), lb.nz - 1)
        uhole = uz[:, j3].max()
        if not fin.all():
            bad = np.argwhere(~fin)
            i0, j0 = int(bad[0][0]), int(bad[0][1])
            print(f"  {n:7d} {'NON-FINITE':>10}")
            print(f"    first non-finite at (i={i0}, j={j0}) = "
                  f"(r={r_c[i0]*1e3:.4f} mm, z={j0*dx*1e3:.4f} mm)")
            print(f"    solid there = {s[i0, j0]:.3f}")
            print(f"    rho there = {rho[i0, j0]!r}   v there = {v[i0, j0]!r}")
            print(f"    non-finite count = {len(bad)}")
            print(f"    finite |v|max = {np.abs(v[np.isfinite(v)]).max():.4e}")
            print(f"    finite rho min/max = {rho[np.isfinite(rho)].min():.4e} / "
                  f"{rho[np.isfinite(rho)].max():.4e}")
            # the neighbourhood
            lo_i, hi_i = max(0, i0 - 3), min(lb.nr, i0 + 4)
            lo_j, hi_j = max(0, j0 - 2), min(lb.nz, j0 + 3)
            print(f"    solid neighbourhood (r {lo_i}..{hi_i-1}, z {lo_j}..{hi_j-1}):")
            for jj in range(lo_j, hi_j):
                print("      z=" + f"{jj*dx*1e3:6.3f} " +
                      " ".join(f"{int(s[ii, jj])}" for ii in range(lo_i, hi_i)))
            return 1
        print(f"  {n:7d} {np.abs(v).max():10.5f} {rho.min():10.5f} "
              f"{rho.max():10.5f} {uface:10.6f} {uhole:10.6f}")
        sys.stdout.flush()
    print()
    print("  no non-finite value in the run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
