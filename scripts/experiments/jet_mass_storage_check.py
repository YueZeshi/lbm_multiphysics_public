"""Is the M(z) growth mass STORAGE (unsteady recirculation) or mass CREATION?

WHAT THE PROFILE SHOWED (80 cells, 0.9 s)
    t[s]   z=2.2     z=5.0     z=8.0     z=10.0    z=12.0
    0.300  1.00417   1.01093   1.01748   1.02489   1.02977
    0.375  1.00438   1.00959   1.02653   1.03216   1.03753   <- peak
    0.525  1.00443   1.00836   1.01480   1.02065   1.02588   <- trough
    0.900  1.00438   1.01188   1.02273   1.03179   1.03768   <- peak
Two facts: z=2.2 is SETTLED at 1.0044 (flat to 0.01 %), while z >= 5 OSCILLATES with a
period of ~0.3 s and ~1 % amplitude; and at every instant M(z) is monotone increasing
along z.

WHY THAT IS NOT YET A DEFECT
For an unsteady flow the balance is `d(rho)/dt + div(rho u) = 0`, so a difference in
M between two stations equals the rate of change of the mass STORED between them.
M(z) growing along z is therefore expected whenever the stored mass is changing -- and
an oscillating recirculation does exactly that.  It is a defect only if the stored
mass is NOT changing while M(z) differs, because then mass is being created.

THE DECISIVE MEASUREMENT
    total = sum(rho * cell volume) over the whole domain, versus time
  * if `total` oscillates with the SAME period as M(z), the M differences are storage
    and the flow is simply unsteady -- physics;
  * if `total` is flat while M(z) grows, mass is being created -- a solver defect.

ALSO MEASURED, because it bears on the angle conclusion
The cone angle is fitted from the velocity profile, so if the field oscillates the
fitted slope may be biased by WHEN it is sampled.  This records theta at each sample
as well, so the angle's own oscillation is visible rather than assumed away.

Run at 40 cells because it is ~30 min instead of ~4 h and the earlier 40-cell arm
showed M flat to 0.3 %, i.e. it is the steadier of the two and therefore the cheaper
place to establish what "storage" looks like.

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
    ap.add_argument("--cells", type=float, default=40.0)
    ap.add_argument("--u-lu", type=float, default=0.02)
    ap.add_argument("--seconds", type=float, default=0.9)
    ap.add_argument("--lz", type=float, default=0.012)
    ap.add_argument("--sample", type=int, default=18)
    args = ap.parse_args()

    dx = D_NOZ / args.cells
    u_jet = args.re * NU / D_NOZ
    dt = args.u_lu * dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(dx, dt, u_in, True, args.lz)
    cfg["timeControl"]["endTime"] = args.seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("store")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(args.seconds / dt)
    r_c = (np.arange(lb.nr) + 0.5) * dx
    area = 2.0 * np.pi * r_c * dx
    vol = area * dx
    z_mm = np.arange(lb.nz) * dx * 1e3
    print(f"  {args.cells:.0f} cells/nozzle  DX={dx*1e3:.4f} mm  DT={dt:.3e}  "
          f"nu_LU={NU*dt/dx**2:.4f}  grid {lb.nr}x{lb.nz}  {n_steps} steps")
    print(f"  one through-flow Lz/u_jet = {args.lz/u_jet:.4f} s")
    print()
    print(f"  {'t[s]':>6} | {'total/total0':>12} | {'M@5mm':>8} {'M@12mm':>8} | "
          f"{'theta':>7}")
    every = max(1, n_steps // args.sample)
    rows = []
    for n in range(1, n_steps + 1):
        lb.step()
        if n % every and n != n_steps:
            continue
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
        if not (np.all(np.isfinite(v)) and np.all(np.isfinite(rho))):
            print(f"  NaN at step {n}")
            return 1
        total = float((rho * vol[:, None]).sum())
        uz = v[:, :, 1]
        M = (rho * uz * area[:, None]).sum(axis=0)
        half = np.full(lb.nz, np.nan)
        for j in range(lb.nz):
            ua = uz[0, j]
            if ua <= 1e-12:
                continue
            above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
            half[j] = r_c[above.max()] if above.size else np.nan
        sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < args.lz * 1e3 * 0.9)
        ang = (np.degrees(np.arctan(np.polyfit(z_mm[sel], half[sel], 1)[0] / 1e-3))
               if sel.sum() > 3 else float("nan"))
        j5 = min(int(5.0 / (dx * 1e3)), lb.nz - 1)
        j12 = min(int(12.0 / (dx * 1e3)), lb.nz - 1)
        if not rows:
            t0, m0 = total, M[0]
        rows.append((n * dt, total, M, ang))
        print(f"  {n*dt:6.3f} | {total/t0:12.6f} | {M[j5]/m0:8.5f} "
              f"{M[j12]/m0:8.5f} | {ang:7.2f}")
        sys.stdout.flush()

    tot = np.array([r[1] / rows[0][1] for r in rows])
    ang = np.array([r[3] for r in rows])
    print()
    print(f"  domain mass: min {tot.min():.6f}  max {tot.max():.6f}  "
          f"spread {(tot.max()-tot.min())*100:.4f} %")
    print(f"  theta:       min {ang.min():.2f}  max {ang.max():.2f}  "
          f"spread {ang.max()-ang.min():.2f} deg")
    print()
    print("  Reading it: if the domain mass oscillates with the same period as M(z),")
    print("  the M differences are STORAGE in the oscillating recirculation -- physics")
    print("  for an unsteady confined jet.  If the domain mass is flat while M(z)")
    print("  grows, mass is being created and that is a solver defect.")
    print("  And theta's own spread says whether the fitted angle is biased by WHEN")
    print("  it is sampled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
