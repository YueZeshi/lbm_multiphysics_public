"""Grid convergence of the cone angle -- is the Re=12.5 ladder point dirty?

THE CONTRADICTION THIS RESOLVES
Two ladders now disagree at nearly the same Reynolds number:
    wide-cone run   DX 0.05 mm (40 cells/nozzle)   Re 10.0 -> theta  8.89 deg
    earlier ladder  DX 0.16 mm (12.5 cells/nozzle) Re 12.5 -> theta 14.10 deg
A 14.1 deg reading next to an 8.9 deg reading at Re 10 and 12.5 is not a trend, it
is a discontinuity -- and the difference between those two arms is the GRID, not
the physics.  The earlier ladder set DX = nu/u, which at Re 12.5 is 0.16 mm, i.e.
only 12.5 cells across the 2 mm nozzle.  If the angle is grid-dependent there, then
the fitted exponent theta ~ Re^(-0.92) is contaminated and the whole relation needs
re-deriving.

WHAT IS RUN
The SAME Reynolds number at two nozzle resolutions, everything else held:
    Re 12.5, u_lu 0.02, 1.0 s
    A  DX 0.160 mm  (12.5 cells/nozzle)   -- the earlier ladder's grid
    B  DX 0.050 mm  (40 cells/nozzle)     -- the wide-cone run's grid
If A and B agree, the ladder was fine and the wide-cone saturation is real physics.
If they differ, the ladder's low-Re points are grid artefacts and must be redone.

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


def one(re_t: float, dx: float, u_lu: float, seconds: float, lz: float):
    u_jet = re_t * NU / D_NOZ
    dt = u_lu * dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(dx, dt, u_in, True, lz)
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("gc")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(seconds / dt)
    nu_lu = NU * dt / dx**2
    print(f"  DX={dx*1e3:7.4f} mm ({D_NOZ/dx:5.1f} cells/nozzle)  "
          f"nu_LU={nu_lu:6.3f} (tau {3*nu_lu+0.5:5.2f})  "
          f"cells={lb.nr*lb.nz:7d}  steps={n_steps:7d}  "
          f"cell-steps={n_steps*lb.nr*lb.nz:.2e}")
    sys.stdout.flush()

    for n in range(1, n_steps + 1):
        lb.step()
        if n % 5000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"      NaN at step {n}")
                return None
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    r_c = (np.arange(lb.nr) + 0.5) * dx
    z_mm = np.arange(lb.nz) * dx * 1e3
    half = np.full(lb.nz, np.nan)
    for j in range(lb.nz):
        ua = uz[0, j]
        if ua <= 1e-12:
            continue
        above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
        half[j] = r_c[above.max()] if above.size else np.nan
    sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < lz * 1e3 * 0.9)
    slope = np.polyfit(z_mm[sel], half[sel], 1)[0] if sel.sum() > 3 else np.nan
    ang = float(np.degrees(np.arctan(slope / 1e-3)))
    j5 = min(int(5.0 / (dx * 1e3)), lb.nz - 1)
    j15 = min(int(15.0 / (dx * 1e3)), lb.nz - 1)
    print(f"      theta = {ang:6.2f} deg   r_1/2(5mm)={half[j5]*1e3:.3f} mm  "
          f"r_1/2(15mm)={half[j15]*1e3:.3f} mm")
    sys.stdout.flush()
    return dict(ang=ang, dx=dx, nu_lu=nu_lu)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=12.5)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--lz", type=float, default=0.020)
    ap.add_argument("--u-lu", type=float, default=0.02)
    args = ap.parse_args()

    print(f"Re={args.re:g}  u_lu={args.u_lu}  {args.seconds:.2f} s  "
          f"Lz={args.lz*1e3:.0f} mm  u_jet="
          f"{args.re*NU/D_NOZ:.4f} m/s")
    print(f"  the earlier ladder used DX=nu/u = {NU/(args.re*NU/D_NOZ)*1e3:.4f} mm")
    print()
    out = []
    for dx in (NU / (args.re * NU / D_NOZ), 5.0e-5):
        r = one(args.re, dx, args.u_lu, args.seconds, args.lz)
        if r:
            out.append(r)
        print()
    if len(out) == 2:
        a, b = out
        print(f"  A (coarse, {D_NOZ/a['dx']:.1f} cells) theta = {a['ang']:.2f} deg")
        print(f"  B (fine,   {D_NOZ/b['dx']:.1f} cells) theta = {b['ang']:.2f} deg")
        print(f"  ratio A/B = {a['ang']/b['ang']:.3f}")
        print()
        if abs(a["ang"] / b["ang"] - 1.0) < 0.15:
            print("  => GRID-CONVERGED within 15 %: the ladder was fine and the")
            print("     low-Re saturation near 9-10 deg is real physics.")
        else:
            print("  => NOT CONVERGED: the earlier ladder's low-Re points are grid")
            print("     artefacts and the fitted exponent is contaminated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
