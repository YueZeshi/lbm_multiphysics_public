"""Why is v_z small at the inlet?  Measure it, and quantify what it costs.

THE MECHANISM
`forward.flow.velocity` is set to `u_jet * (R_noz/R_tube)^2` = u_jet/225.  The reason
is a hard limit of the ax inlet BC: `_flow.py:1515` is
    u_bc = ti.Vector([lbm.bc_v[face][0], lbm.bc_v[face][1], 0.0])
which depends on `face` only, never on the cell index -- so a spatially varying inlet
profile is not expressible, and the area-ratio scaling is the only way to make the
FLUX through the orifice come out right.

WHAT THAT COSTS, which is the part worth measuring
In the real rig the nozzle is a tube through a flange: the annulus is BLOCKED and the
gas enters already at jet speed through the 1 mm bore.  In this model the inlet face is
open over the full 15 mm radius at u_jet/225, and the plate 1 mm downstream blocks the
annulus -- so the flow enters over the whole face, travels 1 mm and then squeezes into
the hole.  That upstream stretch is a PLENUM THAT DOES NOT EXIST IN THE RIG.

This measures how much of the domain that plenum occupies and where the flow reaches
jet speed, so the artefact is sized rather than asserted.  The angle is fitted from
z = 4 mm onward, downstream of the plate, so the question is whether the plenum has
decayed by then.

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
    args = ap.parse_args()

    dx = D_NOZ / args.cells
    u_jet = args.re * NU / D_NOZ
    dt = args.u_lu * dx / u_jet
    area_ratio = (R_NOZ / R_TUBE) ** 2
    u_in = u_jet * area_ratio
    cfg = build(dx, dt, u_in, True, args.lz)
    cfg["timeControl"]["endTime"] = args.seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("inl2")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(args.seconds / dt)

    print(f"Re={args.re:g}  DX={dx*1e3:.4f} mm ({args.cells:.0f} cells/nozzle)  "
          f"{args.seconds:.2f} s")
    print(f"  u_jet (area-mean over the orifice) = {u_jet:.5f} m/s")
    print(f"  area ratio (R_noz/R_tube)^2        = {area_ratio:.6f}  = 1/{1/area_ratio:.0f}")
    print(f"  inlet face velocity u_jet*ratio    = {u_in:.6f} m/s")
    print(f"  => the inlet is {1/area_ratio:.0f}x SLOWER than the jet by construction,")
    print("     so that the FLUX through the 1 mm hole comes out at u_jet")
    print()
    for n in range(1, n_steps + 1):
        lb.step()
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    r_c = (np.arange(lb.nr) + 0.5) * dx
    area = 2.0 * np.pi * r_c * dx
    z_mm = np.arange(lb.nz) * dx * 1e3
    Q = (uz * area[:, None]).sum(axis=0)
    u_face = Q[0] / area.sum()
    print(f"  MEASURED mean uz at z=0            = {u_face:.6f} lu = "
          f"{u_face*dx/dt:.6f} m/s")
    print(f"  configured in lattice units        = {u_in*dt/dx:.6f} lu")
    print()
    print(f"  {'z[mm]':>7} {'peak uz[lu]':>12} {'peak/u_jet':>11} {'mean[lu]':>10}")
    for j in range(0, lb.nz, max(1, lb.nz // 20)):
        pk = uz[:, j].max()
        print(f"  {z_mm[j]:7.2f} {pk:12.5f} {pk/args.u_lu:11.4f} "
              f"{uz[:, j].mean():10.6f}")
    print()
    # where does the flow first reach 90 % of the jet speed?
    reach = np.full(lb.nz, np.nan)
    for j in range(lb.nz):
        reach[j] = uz[:, j].max()
    hit = np.nonzero(reach >= 0.9 * args.u_lu)[0]
    if hit.size:
        print(f"  the flow first reaches 90 % of u_jet at z = "
              f"{z_mm[hit[0]]:.3f} mm")
    print("  the plate spans z = 1.0 .. 3.5 mm; the angle is fitted from z = 4 mm")
    print()
    print("  Reading it: the plenum is the stretch between the inlet face and the")
    print("  plate, so its length is 1 mm by construction.  The question that matters")
    print("  is whether the flow is at jet speed BEFORE the plate ends, i.e. whether")
    print("  the orifice exit state -- which is what sets the jet -- is the same as it")
    print("  would be with a blocked annulus.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
