"""Is the 3D inlet BC imposing the configured velocity?  It reads 90x too high.

The 3D jet's mask is now correct (solid max 1.0, wall_mask all zero, plate solid
fraction 0.9966, axis open at every z), but the flow hits the 0.3 velocity clamp and
the INLET FACE itself reads 0.008 in lattice units against a configured
    velocity: [0.0, 0.0, 4.1700e-4] m/s  ->  u_lu = 4.17e-4 * DT/DX = 8.88e-5
so the face carries ~90x the declared value before anything downstream happens.

THREE CANDIDATES, each separable:
  1. the third component is not the z-velocity, so the BC is driving x or y;
  2. the value is being read in the wrong units (lattice instead of m/s, or the
     reverse);
  3. the face index is wrong -- `forward` may not be z-min, so the BC could be on a
     side wall and the "inlet" reading is actually leakage.

WHAT THIS PRINTS
  * the face order and every face's BC index and bc_v;
  * which component of `bc_v[4]` is non-zero;
  * the velocity field on each of the six boundary planes after a few steps, so the
    face the BC actually drove is identified by its motion rather than by its name;
  * the configured value, in both m/s and lattice units, for comparison.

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
CFG3D = ROOT / "configs" / "studies" / "jet_3d_round_orifice.yaml"


def main() -> int:
    cfg = yaml.safe_load(CFG3D.read_text(encoding="utf-8"))
    cfg["timeControl"]["endTime"] = 0.01
    v_cfg = cfg["boundaryCondition"]["forward"]["flow"]["velocity"]
    dt = float(cfg["timeControl"]["DT"])
    dx = float(cfg["spaceControl"]["DX"])
    print(f"configured forward.flow.velocity = {v_cfg} m/s")
    print(f"  DT={dt:.4e} s  DX={dx:.4e} m  ->  u_lu for component 2 = "
          f"{v_cfg[2]*dt/dx:.4e}")

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("in3d")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    names = ["left", "right", "down", "up", "forward", "back"]
    print()
    print("faces, as the solver holds them:")
    for i, nm in enumerate(names):
        try:
            bcv = list(lb.bc_v[i])
        except Exception:                                    # noqa: BLE001
            bcv = "?"
        print(f"  {i} {nm:8s} bc={int(lb.bc[i])}  bc_v={bcv}")
    print()

    for _ in range(50):
        lb.step()
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    print("velocity magnitude on each boundary plane after 50 steps:")
    print(f"  x-min plane |v|max = {np.abs(v[0, :, :, :]).max():.4e}")
    print(f"  x-max plane |v|max = {np.abs(v[-1, :, :, :]).max():.4e}")
    print(f"  y-min plane |v|max = {np.abs(v[:, 0, :, :]).max():.4e}")
    print(f"  y-max plane |v|max = {np.abs(v[:, -1, :, :]).max():.4e}")
    print(f"  z-min plane |v|max = {np.abs(v[:, :, 0, :]).max():.4e}")
    print(f"  z-max plane |v|max = {np.abs(v[:, :, -1, :]).max():.4e}")
    print()
    print("component-wise peak on the z-min plane (should be the z-component):")
    for c, nm in enumerate("xyz"):
        print(f"  {nm}: {np.abs(v[:, :, 0, c]).max():.4e}")
    print()
    print(f"overall |v|max = {np.abs(v).max():.4e}   (clamp 0.3)")
    print(f"expected inlet u_lu = {v_cfg[2]*dt/dx:.4e}")
    print()
    print("  Reading it: whichever boundary plane shows the motion IS the face the BC")
    print("  drove, regardless of its name; and the non-zero component of bc_v says")
    print("  which direction was imposed.  If z-min moves with a z-component equal to")
    print("  the expected u_lu, the BC is right and the 90x is downstream amplification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
