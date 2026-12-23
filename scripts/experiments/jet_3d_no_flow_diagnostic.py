"""Why does no flow enter the 3D jet?  Measure the fields, not the intent.

jet_3d_crosscheck.py ran 9387 steps cleanly in 3D and found Q(z)/Q(0) = 0 at every
station past the inlet, with peak uz equal to the INLET value -- so the flow never
entered the domain, while the mask check said the axis was open at 100/100 z-planes.

SUSPECT: `_load_concrete_solid` calls `_install_geometry_roles(lb, zeros, wall_mask)`
with ITS OWN occupancy every time it runs.  The config applies `concrete` twice (the
box fill and the plate), so the second call may overwrite the wall ROLE that the
first one installed.  The `solid` FIELD is additive (`add_solid`) and was verified
correct; a ROLE field being replaced is a different failure and would not show up in
the mask check I ran.

WHAT THIS PRINTS
  * `lb.solid` along the axis and at a point that should be wall, before and after
    stepping;
  * every role-like field the 3D solver has (`wall_mask`, `porous_fraction`, ...),
    so an overwritten role is visible;
  * the face BC indices and `bc_v`, so the inlet can be checked against the face
    order ["left","right","down","up","forward","back"];
  * the velocity after 100 steps, by plane, so "no flow" is located.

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


def show(name, arr, dx, note=""):
    a = np.asarray(arr, dtype=np.float64)
    nz = int(np.count_nonzero(a))
    print(f"  {name}: nonzero={nz}/{a.size} min={a.min():.4g} max={a.max():.4g} "
          f"{note}")
    return a


def main() -> int:
    cfg = yaml.safe_load(CFG3D.read_text(encoding="utf-8"))
    cfg["timeControl"]["endTime"] = 0.01          # 235 steps, enough to see flow
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("d3")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    dx = lb.dx
    print(f"grid {lb.nx}x{lb.ny}x{lb.nz}  DX={dx*1e3:.3f} mm")
    print("face order ['left','right','down','up','forward','back']")
    print(f"  lb.bc = {[int(lb.bc[i]) for i in range(6)]}")
    for i in range(6):
        try:
            print(f"    face {i}: bc={int(lb.bc[i])} bc_v={list(lb.bc_v[i])}")
        except Exception as exc:                              # noqa: BLE001
            print(f"    face {i}: {type(exc).__name__}")
    print()

    print("ROLE / MASK FIELDS present on the solver:")
    for nm in ("solid", "wall_mask", "porous_fraction", "poro", "rhos",
               "coefDarcy", "is_wall", "solid_mask"):
        f = getattr(lb, nm, None)
        if f is None:
            continue
        if not hasattr(f, "to_numpy"):
            print(f"  {nm}: not a field ({type(f).__name__} = {f})")
            continue
        show(nm, f.to_numpy(), dx)
    print()

    s = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    m = s.shape[0] // 2
    n = s.shape[1] // 2
    print("lb.solid ALONG THE AXIS (x=y=centre), every 5th z:")
    print("   " + " ".join(f"{int(s[m,n,k])}" for k in range(0, s.shape[2], 5)))
    print("lb.solid AT A POINT THAT SHOULD BE WALL (corner, every 5th z):")
    print("   " + " ".join(f"{int(s[1,1,k])}" for k in range(0, s.shape[2], 5)))
    print()

    for _ in range(100):
        lb.step()
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, :, 2]
    print("after 100 steps, |v|max by z-plane (every 5th):")
    print("   " + " ".join(f"{np.abs(uz[:,:,k]).max():.2e}"
                           for k in range(0, uz.shape[2], 5)))
    print(f"  overall |v|max = {np.abs(v).max():.4e}")
    print(f"  inlet bc_v = {list(lb.bc_v[4])}")
    print()
    print("  Reading it: if lb.solid is 0 along the axis but wall_mask only covers")
    print("  the PLATE (not the box), then the second `concrete` overwrote the wall")
    print("  ROLE, and whatever consumes wall_mask no longer sees the box as wall.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
