"""Is the mass flux conserved, and what units does lb.v hold?

TWO THINGS THIS SETTLES, one of them my own error.

1. MY UNIT BUG.  jet_bed_case1_flowfield.py labelled the velocity plots "m/s" and
   normalised by the PHYSICAL inlet velocity u_in = 0.001 m/s.  The colour range
   came out 0.001..0.009 with the inlet at ~0.005 -- and 0.005 IS u_lu = u*DT/DX.
   So `lb.v` holds the LATTICE velocity, the "m/s" label was wrong, and the
   u_z/u_inlet profile plot (which reached 9) and the printed centre/mean were
   both mixing units and are VOID.  Normalising by u_lu instead.

2. THE FLUX QUESTION, which the corrected plot raises rather than answers: with
   the bed filling the cross-section at z = 12.5..17.5 mm, the LBM's v field is
   the DARCY (superficial) velocity, so the axial flux through every cross-section
   should equal the inlet flux.  The field looked like it accelerated downstream.
   This measures the flux directly:
       Q(z) = sum_i  v_z(i, z) * A_ring(i)   with A_ring = 2*pi*r_i*dx^2
   and reports Q(z)/Q(z=0) for every z, so a violation shows up as a profile
   rather than as a colour impression.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
CFG = ROOT / "configs" / "studies" / "jet_bed_case1_ramp.yaml"


def main() -> int:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    cfg["module"]["temperature"] = False
    cfg["module"]["radiation"] = False
    cfg.pop("radiationProperties", None)
    cfg.pop("thermalPropertiesFluid", None)
    cfg.pop("thermalPropertiesSolid", None)
    cfg["outputControl"] = {
        "vtk": {"interval": 1e8, "path": str(ROOT / "_tmp" / "fx" / "vtk"),
                "LOD": 1, "clear": False},
        "log": {"interval": 1e8, "LOD": 1},
        "snapshot": {"interval": 1e8, "path": str(ROOT / "_tmp" / "fx" / "s.yaml")},
    }
    cfg.pop("sampling", None)

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("fx")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    dx = float(cfg["spaceControl"]["DX"])
    dt = float(cfg["timeControl"]["DT"])
    u_in = float(cfg["boundaryCondition"]["down"]["flow"]["velocity"][1])
    u_lu = u_in * dt / dx
    n_steps = int(50.0 / dt)
    for _ in range(n_steps):
        lb.step()

    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    ur = v[:, :, 0]

    print(f"UNITS: u_in = {u_in} m/s -> u_lu = {u_lu:.6f}")
    print(f"  measured uz at the inlet row (z=0)   : "
          f"{' '.join(f'{uz[i,0]:.5f}' for i in range(lb.nr))}")
    print(f"  measured uz at z=1                   : "
          f"{' '.join(f'{uz[i,1]:.5f}' for i in range(lb.nr))}")
    print(f"  => lb.v is LATTICE units if these are near u_lu = {u_lu:.5f}")
    print()

    # ring area for the ax cell (i, j): 2*pi*r_centre*dx*dx
    r_c = (np.arange(lb.nr) + 0.5) * dx
    area = 2.0 * np.pi * r_c * dx
    Q = (uz * area[:, None]).sum(axis=0)
    print("AXIAL FLUX CONSERVATION  Q(z) = sum_i uz(i,z)*2*pi*r_i*dx^2")
    print(f"  Q(z=0) = {Q[0]:.6e}   Q(z=last) = {Q[-1]:.6e}   "
          f"ratio = {Q[-1]/Q[0]:.5f}")
    print()
    print("  z[mm]   Q/Q(z=0)")
    for j in range(0, lb.nz, max(1, lb.nz // 15)):
        bar = "#" * max(0, int(round((Q[j] / Q[0]) * 20)))
        print(f"  {j*dx*1e3:6.1f}   {Q[j]/Q[0]:8.5f}  {bar}")
    print()
    print(f"  min ratio over all z = {(Q/Q[0]).min():.5f}")
    print(f"  max ratio over all z = {(Q/Q[0]).max():.5f}")
    print(f"  spread = {(Q/Q[0]).max()/(Q/Q[0]).min():.4f}")
    print()
    print("  Reading it: a Darcy (superficial) velocity field must give a FLAT")
    print("  Q(z)/Q(0) = 1 at every cross-section, including through the bed.  A")
    print("  systematic profile means either the bed is not what I think it is, or")
    print("  the inlet is not imposing what the config says, or the flux is not")
    print("  conserved -- and those need separating before any flow number from")
    print("  this case is quoted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
