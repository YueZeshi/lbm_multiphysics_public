"""What velocity does the inlet face ACTUALLY carry?  (user: "the inlet boundary
velocity display looks problematic")

The suspicion, from the figure: the jet looks bright from z = 0, but the plate sits
at z = 1..3.5 mm, so upstream of it the flow should be at the inlet BC value
u_in = u_jet * (R_noz/R_tube)^2 = u_jet/225 -- which normalised by u_jet is 0.0044,
i.e. black.  A bright band at z < 1 mm would mean the inlet is not carrying the
value the config declares.

This prints, for the orifice case:
  * lb.bc_v[2] and lb.bc[2] -- what the solver holds for the inlet face
  * the inlet row and the next few rows of v, in lattice units and in m/s
  * the axial flux per column Q(z)/Q(0), which is what the BC is supposed to set
  * the implied u_in from the flux and the face area, compared with the declared one

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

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
    re_t = 50.0
    dx = 4.0e-5
    u_lu = 0.10
    u_jet = re_t * NU / D_NOZ
    dt = u_lu * dx / u_jet
    area_ratio = (R_NOZ / R_TUBE) ** 2
    u_in = u_jet * area_ratio
    lz = 0.015
    seconds = 0.12

    cfg = build(dx, dt, u_in, True, lz)
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("inl")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    print(f"DECLARED: u_jet={u_jet:.4f} m/s  area ratio={area_ratio:.5f}  "
          f"u_in={u_in:.6f} m/s")
    print(f"          DX={dx*1e3:.3f} mm  DT={dt:.3e} s  "
          f"u_in in lattice = {u_in*dt/dx:.6f}  u_jet in lattice = "
          f"{u_jet*dt/dx:.4f}")
    print(f"  lb.bc (0=r-axis,1=r-wall,2=z-in,3=z-out) = "
          f"{[int(lb.bc[i]) for i in range(4)]}")
    print(f"  lb.bc_v[2] = {list(lb.bc_v[2])}   <- what the solver holds for the "
          f"inlet")
    print()

    for n in range(1, int(seconds / dt) + 1):
        lb.step()
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    r_c = (np.arange(lb.nr) + 0.5) * dx
    area = 2.0 * np.pi * r_c * dx
    Q = (uz * area[:, None]).sum(axis=0)
    # UNIT FIX, the FOURTH of this line of work and the most embarrassing: this
    # probe exists to check a units question and it had the conversion INVERTED.
    #     u_lu = u_phys * DT / DX   =>   u_phys = u_lu * DX / DT
    # so the factor is DX/DT, not DT/DX.  The first version used DT/DX, which made
    # every m/s column wrong by (DX/DT)^2 = 14.05 -- the inlet printed 0.000119 m/s
    # against a declared 0.001667, a factor 14, in a probe written to check exactly
    # that kind of thing.
    lu_to_phys = dx / dt

    print(f"INLET FACE ROW z=0, uz in lattice units (declared "
          f"{u_in*dt/dx:.6f}):")
    print(f"  {' '.join(f'{uz[i,0]:.6f}' for i in range(0, lb.nr, lb.nr//10))}")
    print(f"  mean = {uz[:,0].mean():.6f}   min = {uz[:,0].min():.6f}   "
          f"max = {uz[:,0].max():.6f}")
    print()
    print("  row-by-row mean uz and the jet's share of the flux:")
    print(f"  {'z[mm]':>7} {'mean uz[lu]':>12} {'mean uz[m/s]':>13} "
          f"{'max uz[m/s]':>12} {'Q_in/Q':>9}")
    inner = r_c <= R_NOZ
    Qi = (uz[inner] * area[inner, None]).sum(axis=0)
    for j in (0, 2, 5, 10, 20, 40, 80, 150, 250):
        if j >= lb.nz:
            continue
        print(f"  {j*dx*1e3:7.2f} {uz[:,j].mean():12.6f} "
              f"{uz[:,j].mean()*lu_to_phys:13.6f} "
              f"{uz[:,j].max()*lu_to_phys:12.6f} "
              f"{Qi[j]/Q[j] if abs(Q[j]) > 0 else float('nan'):9.4f}")
    print()
    # the implied inlet velocity from the flux
    a_face = area.sum()
    u_implied = Q[0] / a_face
    print(f"  flux at z=0 = {Q[0]:.6e}; face area = {a_face:.6e}")
    print(f"  implied mean uz at z=0 = {u_implied:.6f} lu = "
          f"{u_implied*lu_to_phys:.6f} m/s")
    print(f"  declared               = {u_in*dt/dx:.6f} lu = {u_in:.6f} m/s")
    print(f"  ratio implied/declared = {u_implied/(u_in*dt/dx):.6f}")
    print()
    print("  Reading it: the inlet row must be FLAT at the declared value and the")
    print("  ratio must be 1.  A bright jet at z < 1 mm would mean it is not, and")
    print("  the flux ratio would show it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
