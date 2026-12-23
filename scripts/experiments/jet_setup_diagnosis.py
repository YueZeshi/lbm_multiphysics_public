"""Where is the problem with the jet setup?  Three candidates, separated.

THE FAILURE TO EXPLAIN
Arm B (annulus blocked from z=0, inlet face at u_jet) NaN'd at step 10000 at 80 cells.
Located: rho max grows exponentially (1 -> 3.5e2 -> 1.5e4 -> 1.6e5 -> 1.9e36) while rho
min holds at 1.0, and the first non-finite cell is at (r=11.64 mm, z=3.500 mm) -- the
plate's DOWNSTREAM edge, in the sudden-expansion corner.  The inlet BC is not at fault:
uz@face is pinned at exactly 0.020000 throughout and uz@hole sits at 0.038.

THE THREE CANDIDATES
  1. A 1-CELL ANNULAR LEAK at the tube wall.  `build()` puts the plate at
     r in [R_NOZ, R_TUBE] = [1, 15] mm, but the BUILT radial extent is nr*dx, which is
     15.025 mm at DX 0.025 mm.  If the outermost row is not covered by the plate, the
     whole annulus flow squeezes through one cell from z=1 to z=3.5 mm.  This is the
     same class of defect as the 1-cell gap found in the 3D plate.
  2. THE SUDDEN EXPANSION ITSELF.  The orifice dumps into a 15 mm OPEN tube -- an
     expansion ratio of 225 -- which is NOT what the rig has: there the nozzle feeds a
     PACKED BED.  A strong recirculation in an open expansion can be unstable at this
     resolution, and the bed would damp it.
  3. UNDER-RESOLUTION of the shear layer at 80 cells.

WHAT THIS MEASURES
  * the plate's radial coverage against the domain extent, and the solid state of the
    outermost rows -- candidate 1 is a geometry fact and is read directly;
  * arm B at 40 cells with and without a porous bed downstream of the plate, so
    candidate 2 is tested by REMOVING the open expansion rather than by argument.
    At 40 cells each arm is ~12 min, which is why this is run coarse first: the
    question is whether the bed changes the stability, not the angle.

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


def build_cfg(cells, u_lu, seconds, lz, bed):
    dx = D_NOZ / cells
    u_jet = 12.5 * NU / D_NOZ
    dt = u_lu * dx / u_jet
    cfg = build(dx, dt, u_jet, True, lz)          # face at u_jet
    cfg["timeControl"]["endTime"] = seconds
    cfg["geometry"]["throat"] = {
        "type": "box",
        "center": [0.5 * (R_NOZ + R_TUBE), 0.0005],
        "size": [R_TUBE - R_NOZ, 0.001, R_TUBE - R_NOZ],
    }
    solid = cfg["initialCondition"]["solid"]
    solid["throat_solid"] = {"zone": "throat", "type": "poro", "rho": 2200.0,
                             "porosity": 0.0, "porousModel": "darcy-high",
                             "darcy": 1.0e14}
    if bed:
        cfg["geometry"]["bed"] = {
            "type": "cylinder", "center": [0.0, 0.00775], "radius": 0.016,
            "height": 0.0085,
        }
        solid["bed_zone"] = {"zone": "bed", "type": "poro", "rho": 600.0,
                             "porosity": 0.40, "porousModel": "darcy",
                             "darcy": 5.5e5}
    return cfg, dx, dt, u_jet


def run(label, cells, u_lu, seconds, lz, bed, every=1000):
    cfg, dx, dt, u_jet = build_cfg(cells, u_lu, seconds, lz, bed)
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger(label)
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    s = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    n_steps = int(seconds / dt)
    print(f"  {label}")
    print(f"    grid {lb.nr}x{lb.nz}  DX={dx*1e3:.4f} mm  {n_steps} steps  "
          f"domain r = 0..{lb.nr*dx*1e3:.4f} mm, plate r = "
          f"{R_NOZ*1e3:.1f}..{R_TUBE*1e3:.1f} mm")
    outer = s[lb.nr - 1, :]
    print(f"    outermost row (r={((lb.nr-1)+0.5)*dx*1e3:.4f} mm): solid at "
          f"{int(np.count_nonzero(outer))}/{lb.nz} z-planes"
          + ("   <-- THE PLATE DOES NOT REACH THE WALL"
             if np.count_nonzero(outer) < lb.nz // 2 else ""))
    for i in (lb.nr - 1, lb.nr - 2, lb.nr - 3):
        j1 = min(int(1.5 / (dx * 1e3)), lb.nz - 1)
        print(f"    row {i} (r={((i)+0.5)*dx*1e3:.4f} mm): solid at z=1.5mm "
              f"= {int(s[i, j1])}")
    sys.stdout.flush()
    for n in range(1, n_steps + 1):
        lb.step()
        if n % every and n != n_steps:
            continue
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
        if not (np.isfinite(v).all() and np.isfinite(rho).all()):
            bad = np.argwhere(~(np.isfinite(v).all(axis=2) & np.isfinite(rho)))
            i0, j0 = int(bad[0][0]), int(bad[0][1])
            print(f"    {n:6d}  NON-FINITE at (r={((i0)+0.5)*dx*1e3:.4f} mm, "
                  f"z={j0*dx*1e3:.4f} mm)  count={len(bad)}")
            return dict(label=label, ok=False, step=n, r=float((i0+0.5)*dx*1e3),
                        z=float(j0*dx*1e3))
        print(f"    {n:6d}  |v|max {np.abs(v).max():.5f}  rho "
              f"{rho.min():.4f}..{rho.max():.4e}")
        sys.stdout.flush()
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    print(f"    SURVIVED {n_steps} steps   |v|max = {np.abs(v).max():.5f}")
    return dict(label=label, ok=True, step=n_steps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=float, default=40.0)
    ap.add_argument("--u-lu", type=float, default=0.02)
    ap.add_argument("--seconds", type=float, default=0.35)
    ap.add_argument("--lz", type=float, default=0.012)
    args = ap.parse_args()
    print(f"Re=12.5  {args.cells:.0f} cells/nozzle  u_lu={args.u_lu}  "
          f"Lz={args.lz*1e3:.0f} mm  {args.seconds:.2f} s")
    print()
    res = []
    res.append(run("T2  arm B, OPEN tube downstream (no bed)", args.cells,
                   args.u_lu, args.seconds, args.lz, False))
    print()
    res.append(run("T1  arm B, POROUS BED downstream (rig-like)", args.cells,
                   args.u_lu, args.seconds, args.lz, True))
    print()
    for r in res:
        print(f"  {r['label']}: "
              + ("SURVIVED" if r["ok"] else
                 f"NON-FINITE at step {r['step']} (r={r['r']:.3f}, z={r['z']:.3f} mm)"))
    print()
    print("  Reading it: if the bed arm survives while the open-tube arm does not, the")
    print("  instability is the SUDDEN EXPANSION, i.e. the jet study's open downstream")
    print("  tube is the modelling problem -- the rig feeds a packed bed there.  If both")
    print("  fail the same way, look at the wall coverage printed above instead.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
