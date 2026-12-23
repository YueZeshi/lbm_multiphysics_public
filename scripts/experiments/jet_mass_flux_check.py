"""Which flux is conserved: the velocity flux or the MASS flux?

jet_flux_conservation.py measured Q(z)/Q(0) = Sum(u_z * A) and found a steady 1.4 %
offset downstream that does not decay over 2 s:
    Q/Q0 @ z=2.2 mm  = 1.0139  (flat from t=0.2 s to t=2.0 s)
    Q/Q0 @ z=10 mm   = 1.0139
    Q/Q0 @ z=19.9 mm = 1.0053 with a 1.005/1.011 oscillation

THE HYPOTHESIS
In a weakly compressible LBM the conserved quantity is the MASS flux
    M(z) = Sum(rho * u_z * A)
not the velocity flux.  This jet accelerates from the full inlet face
(u_lu = 8.9e-5) into the 1 mm orifice (u_lu = 0.02) -- a factor 225 -- so the pressure
drops across the contraction, the density drops with it, and Sum(u_z*A) grows while
Sum(rho*u_z*A) stays constant.  If that is right, M(z)/M(0) must be flat at 1 while
Q(z)/Q(0) is not.

WHY THIS MATTERS FOR THE USER'S QUESTION
"is the flux conserved?" has two answers depending on which flux, and only one of
them is a defect if it fails.  A flat M with a 1.4 % Q offset is correct physics for a
weakly compressible scheme.  A non-flat M is a real imbalance and a solver defect.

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
    ap.add_argument("--dx", type=float, default=1.0e-4)
    ap.add_argument("--u-lu", type=float, default=0.02)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--lz", type=float, default=0.020)
    args = ap.parse_args()

    u_jet = args.re * NU / D_NOZ
    dt = args.u_lu * args.dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(args.dx, dt, u_in, True, args.lz)
    cfg["timeControl"]["endTime"] = args.seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("mflux")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(args.seconds / dt)
    print(f"Re={args.re:g}  DX={args.dx*1e3:.3f} mm  u_lu={args.u_lu}  "
          f"{args.seconds:.2f} s  grid {lb.nr}x{lb.nz}")
    print(f"  inlet u_lu = {u_in*dt/args.dx:.3e}   jet u_lu = "
          f"{args.u_lu}   acceleration factor = "
          f"{args.u_lu/(u_in*dt/args.dx):.0f}x")
    print()

    r_c = (np.arange(lb.nr) + 0.5) * args.dx
    area = 2.0 * np.pi * r_c * args.dx
    stations = [0, min(int(2.2/(args.dx*1e3)), lb.nz-1),
                min(int(5.0/(args.dx*1e3)), lb.nz-1),
                min(int(10.0/(args.dx*1e3)), lb.nz-1),
                min(int(15.0/(args.dx*1e3)), lb.nz-1), lb.nz-1]
    stations = sorted(set(stations))
    every = max(1, n_steps // 8)
    print(f"  {'t[s]':>6} | " + " | ".join(f"{'z='+str(round(j*args.dx*1e3,1)):>13}"
                                           for j in stations))
    print(f"  {'':>6} | " + " | ".join(f"{'Q/Q0':>6} {'M/M0':>6}" for _ in stations))
    print("-" * (10 + 17*len(stations)))
    for n in range(1, n_steps + 1):
        lb.step()
        if n % every and n != n_steps:
            continue
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
        if not (np.all(np.isfinite(v)) and np.all(np.isfinite(rho))):
            print(f"  NaN at step {n}")
            return 1
        uz = v[:, :, 1]
        Q = (uz * area[:, None]).sum(axis=0)
        M = (rho * uz * area[:, None]).sum(axis=0)
        cells = " | ".join(f"{Q[j]/Q[0]:6.4f} {M[j]/M[0]:6.4f}" for j in stations)
        print(f"  {n*dt:6.3f} | {cells}")
        sys.stdout.flush()
    print()
    print("  Reading it: M(z)/M(0) flat at 1 with Q(z)/Q(0) offset by ~1.4 % means")
    print("  the velocity flux is not the conserved quantity -- correct physics for a")
    print("  weakly compressible scheme across a 225x contraction, not a defect.")
    print("  A non-flat M is a real imbalance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
