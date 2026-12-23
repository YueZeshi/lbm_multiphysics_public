"""3D round-jet cross-check: same nozzle resolution, same Re, different solver.

USER: "the jet feels wrong -- is the flux conserved?  check with a 2D or 3D jet."

WHY 3D AND NOT 2D
The 2D solver is Cartesian, so its "jet" is a PLANAR slot jet, and a planar jet
spreads at d(delta)/dx ~ 0.10-0.11 against a round jet's ~0.084-0.094.  Comparing a
round ax jet against a planar 2D one would measure the geometry, not the solver.
3D is the correct reference for a round jet.

WHAT IS COMPARED, and the one thing that must match
The angle is grid-dependent -- measured in ax as 9.80 / 8.39 / 7.20 deg at 20 / 40 /
80 cells across the nozzle.  So the comparison is only about the SOLVER if the two
sides run at the SAME nozzle resolution.  This 3D case is DX = 0.2 mm = 10 cells
across the 2 mm nozzle; the ax run at 10 cells is produced alongside it.

If ax and 3D agree at matched resolution, the angle's grid dependence is a SHARED
discretisation property and not an ax defect.  If they disagree, ax has a problem.

READOUTS
  * the cone half-angle from r_1/2(z), the same estimator used on the ax side;
  * Q(z)/Q(0) and M(z)/M(0), because the ax side showed the velocity flux offset by
    1.4 % while the MASS flux was flat -- so the 3D side must be read the same way or
    the comparison would be between two different quantities.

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

CFG3D = ROOT / "configs" / "studies" / "jet_3d_round_orifice.yaml"
NU = 1.5e-5
D_NOZ = 2.0e-3
R_NOZ = 1.0e-3


def analyse(uz, rho, dx, lz, label):
    """Half-angle from r_1/2(z) on the axis, plus both fluxes."""
    nz = uz.shape[2]
    # radial coordinate of each cell centre in the (x,y) plane, about the axis
    nx, ny = uz.shape[0], uz.shape[1]
    cx = (nx - 1) / 2.0
    cy = (ny - 1) / 2.0
    xs = (np.arange(nx) - cx) * dx
    ys = (np.arange(ny) - cy) * dx
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    R = np.sqrt(X**2 + Y**2)
    # ring area weight for the mass/velocity flux about the axis
    cell_a = dx * dx
    uz_mid = uz[:, :, nz // 2]
    half = np.full(nz, np.nan)
    for k in range(nz):
        ua = uz[int(round(cx)), int(round(cy)), k]
        if ua <= 1e-12:
            continue
        plane = uz[:, :, k]
        sel = plane >= 0.5 * ua
        if sel.any():
            half[k] = float(R[sel].max())
    z_mm = np.arange(nz) * dx * 1e3
    ok = np.isfinite(half) & (z_mm > 4.0) & (z_mm < lz * 1e3 * 0.9)
    slope = np.polyfit(z_mm[ok], half[ok], 1)[0] if ok.sum() > 3 else np.nan
    ang = float(np.degrees(np.arctan(slope / 1e-3)))
    Q = (uz.sum(axis=(0, 1)) * cell_a)
    M = ((rho * uz).sum(axis=(0, 1)) * cell_a)
    print(f"  {label}")
    print(f"      theta = {ang:6.2f} deg")
    print("      Q(z)/Q(0): " + " ".join(f"{Q[k]/Q[0]:.4f}"
          for k in range(0, nz, max(1, nz // 8))) + f"   last={Q[-1]/Q[0]:.4f}")
    print("      M(z)/M(0): " + " ".join(f"{M[k]/M[0]:.4f}"
          for k in range(0, nz, max(1, nz // 8))) + f"   last={M[-1]/M[0]:.4f}")
    print(f"      peak uz = {uz.max():.5f} lu")
    return ang


def run_3d(seconds: float, lz: float):
    import yaml
    cfg = yaml.safe_load(CFG3D.read_text(encoding="utf-8"))
    cfg["spaceControl"]["geometry"] = [0.030, 0.030, lz]
    cfg["geometry"]["domain_box"]["size"] = [0.030, 0.030, lz]
    cfg["geometry"]["domain_box"]["center"] = [0.015, 0.015, lz / 2]
    cfg["geometry"]["bore"]["height"] = lz
    cfg["geometry"]["bore"]["center"] = [0.015, 0.015, lz / 2]
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("j3d")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    dt = float(cfg["timeControl"]["DT"])
    n_steps = int(seconds / dt)
    print(f"3D: grid {lb.nx}x{lb.ny}x{lb.nz} = {lb.nx*lb.ny*lb.nz} cells  "
          f"DX={lb.dx*1e3:.3f} mm ({D_NOZ/lb.dx:.0f} cells/nozzle)  "
          f"DT={dt:.3e}  {n_steps} steps")
    for n in range(1, n_steps + 1):
        lb.step()
        if n % 2000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"  NaN at step {n}")
                return None
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    return analyse(v[:, :, :, 2], rho, lb.dx, lz, "3D round jet, fill-then-cut tube")


def run_ax(seconds: float, lz: float, cells_noz: float):
    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    from jet_inlet_blocking_probe import build
    dx = D_NOZ / cells_noz
    u_jet = 12.5 * NU / D_NOZ
    dt = 0.02 * dx / u_jet
    u_in = u_jet * (R_NOZ / (lz / 2)) ** 2   # tube radius = 15 mm
    cfg = build(dx, dt, u_jet * (R_NOZ / 0.015) ** 2, True, lz)
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("axc")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(seconds / dt)
    print(f"ax: grid {lb.nr}x{lb.nz} = {lb.nr*lb.nz} cells  "
          f"DX={dx*1e3:.3f} mm ({cells_noz:.0f} cells/nozzle)  DT={dt:.3e}  "
          f"{n_steps} steps")
    for n in range(1, n_steps + 1):
        lb.step()
        if n % 2000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"  NaN at step {n}")
                return None
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    # ax: (nr, nz), ring area 2*pi*r*dx
    r_c = (np.arange(lb.nr) + 0.5) * dx
    area = 2.0 * np.pi * r_c * dx
    uz = v[:, :, 1]
    z_mm = np.arange(lb.nz) * dx * 1e3
    half = np.full(lb.nz, np.nan)
    for j in range(lb.nz):
        ua = uz[0, j]
        if ua <= 1e-12:
            continue
        above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
        half[j] = r_c[above.max()] if above.size else np.nan
    ok = np.isfinite(half) & (z_mm > 4.0) & (z_mm < lz * 1e3 * 0.9)
    slope = np.polyfit(z_mm[ok], half[ok], 1)[0] if ok.sum() > 3 else np.nan
    ang = float(np.degrees(np.arctan(slope / 1e-3)))
    Q = (uz * area[:, None]).sum(axis=0)
    M = (rho * uz * area[:, None]).sum(axis=0)
    print(f"  ax round jet, {cells_noz:.0f} cells/nozzle")
    print(f"      theta = {ang:6.2f} deg")
    print(f"      Q(z)/Q(0) last = {Q[-1]/Q[0]:.4f}   "
          f"M(z)/M(0) last = {M[-1]/M[0]:.4f}")
    return ang


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.4)
    ap.add_argument("--lz", type=float, default=0.020)
    ap.add_argument("--ax-cells", type=float, default=10.0,
                    help="ax nozzle resolution to match the 3D DX")
    ap.add_argument("--skip-ax", action="store_true")
    args = ap.parse_args()
    print(f"matched-resolution comparison, Re=12.5, {args.seconds:.2f} s, "
          f"Lz={args.lz*1e3:.0f} mm")
    print()
    a3 = run_3d(args.seconds, args.lz)
    print()
    ax = None if args.skip_ax else run_ax(args.seconds, args.lz, args.ax_cells)
    print()
    if a3 is not None and ax is not None:
        print(f"  ax {ax:.2f} deg  vs  3D {a3:.2f} deg   "
              f"ratio ax/3D = {ax/a3:.3f}")
        print(f"  {'AGREE within 20 % -- a shared discretisation property, not an ax defect' if abs(ax/a3-1) < 0.20 else 'DISAGREE -- ax has a problem the 3D solver does not'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
