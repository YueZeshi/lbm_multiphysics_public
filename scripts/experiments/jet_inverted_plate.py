"""Fix the 1-cell wall channel by building the plate with `invert` instead of a zone.

THE ROOT CAUSE, measured
The geometry voxeliser covers only `nr-1` rows of the ax field.  Measured with the
plate requested out to Lr+5 mm, at four different `Lr`:

    Lr=15.00 mm  nr=301  built=15.050 mm  plate to row 299 (r=14.9750)  uncovered=1
    Lr=15.20 mm  nr=305  built=15.250 mm  plate to row 303 (r=15.1750)  uncovered=1
    Lr=15.50 mm  nr=311  built=15.550 mm  plate to row 309 (r=15.4750)  uncovered=1
    Lr=16.00 mm  nr=321  built=16.050 mm  plate to row 319 (r=15.9750)  uncovered=1

The uncovered count is 1 no matter how far the plate is pushed out, and the plate's
inner edge lands on row 20 (r = 1.000 mm = R_NOZ) rather than on a cell centre -- so the
rasterisation is NODE-based (`r = i*dx`) while the field is CELL-CENTRED
(`r_field = (i+0.5)*dx`), the same half-cell convention split documented for IBM.  The
consequence here is that field row `nr-1` can NEVER be covered by any zone.

WHY THAT MATTERS FOR THIS JET
In this setup that row is a 1-cell annular channel running the whole length of the plate
along the tube wall.  With the annulus blocked at the inlet face, the inlet BC drives
that single cell at `u_jet` and the result is a wall-hugging sheet jet:
    T2  outermost row (r=15.0250 mm): solid at 0/240 z-planes
        6000  NON-FINITE at (r=0.0250 mm, z=0.0000 mm)
The bed variant failed faster, so it was never the sudden expansion.

THE WORKAROUND, and why it works
`invert_solid` flips the WHOLE FIELD rather than rasterising geometry, so it reaches row
`nr-1`.  Build the plate as the COMPLEMENT of three concrete zones:

    zone_A  cylinder r < R_NOZ, all z          -> concrete   (the bore)
    zone_B  cylinder r < 16 mm, z > z_plate_hi -> concrete   (everything downstream)
    zone_C  cylinder r < 16 mm, z < z_plate_lo -> concrete   (everything upstream)
    invert  -> the complement is (r >= R_NOZ) AND (z_plate_lo <= z <= z_plate_hi),
               i.e. exactly the plate, INCLUDING the row the rasteriser cannot reach.

This measures whether the channel is closed and whether the arm that used to blow up now
survives.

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
R_FAR = 0.016      # overshoot beyond the tube for the "everything" zones
Z_LO, Z_HI = 0.001, 0.0035


def build_inverted_plate(dx, dt, u_in, lz, block_annulus, r_tube=R_TUBE):
    """Plate by inversion: covers every row, including the rasteriser's blind one.

    ``r_tube`` exists so the CONFINEMENT can be varied at a fixed nozzle: a jet in a closed
    tube entrains from the return flow, not from a quiescent infinite reservoir, so the
    reservoir radius is part of the physics being measured (measured: the local spreading
    angle peaks at 9.7 deg in a 15 mm tube at 40 cells and stops falling with refinement).
    """
    cfg = build(dx, dt, u_in, True, lz, block_annulus=False)
    cfg["spaceControl"]["geometry"] = [r_tube, lz]
    r_far = r_tube + 2.0 * dx
    # TWO zones, not three, and that is the whole point: the complement of
    # (bore, all z) UNION (annulus, z > Z_HI) is (r >= R_NOZ) AND (z <= Z_HI), which is
    # the annulus from z = 0 up to the plate's downstream face.  So the plate AND the
    # blocked annulus upstream of it come out of ONE invert, and the inlet face is open
    # only over the bore.
    # The first version added a third zone covering z < Z_LO, which made the annulus
    # upstream FLUID again -- measured as `inlet face open cells = 300/301`, i.e. the
    # whole face open while the face velocity was u_jet, so 225x the correct flux and
    # NON-FINITE at step 1000.
    # The downstream zone must be ANNULAR (a revolved box spanning r in [R_NOZ, r_far]),
    # NOT a cylinder: a cylinder of radius r_far would also cover the bore and
    # `add_solid` sums the occupancies, giving "solid fraction must remain in [0, 1]".
    ann = r_far - R_NOZ
    cfg["geometry"] = {
        "bore": {"type": "cylinder", "center": [0.0, lz / 2], "radius": R_NOZ,
                 "height": lz},
        "downstream": {"type": "box",
                       "center": [0.5 * (R_NOZ + r_far), (Z_HI + lz) / 2],
                       "size": [ann, lz - Z_HI, ann]},
    }
    cfg["initialCondition"]["solid"] = {
        "bore_solid": {"zone": "bore", "type": "concrete", "rho": 2200.0},
        "down_solid": {"zone": "downstream", "type": "concrete", "rho": 2200.0},
        "flip": {"type": "invert"},
    }
    if block_annulus:
        # the annulus upstream of the plate is now SOLID after the invert, so the inlet
        # face is open only over the bore -- exactly the blocked-annulus configuration,
        # and this time including the outermost row.
        pass
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=float, default=40.0)
    ap.add_argument("--u-lu", type=float, default=0.02)
    ap.add_argument("--seconds", type=float, default=0.35)
    ap.add_argument("--lz", type=float, default=0.012)
    ap.add_argument("--every", type=int, default=1000)
    args = ap.parse_args()

    dx = D_NOZ / args.cells
    u_jet = 12.5 * NU / D_NOZ
    dt = args.u_lu * dx / u_jet
    cfg = build_inverted_plate(dx, dt, u_jet, args.lz, True)
    cfg["timeControl"]["endTime"] = args.seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("inv")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    s = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    rc = (np.arange(lb.nr) + 0.5) * dx
    z_mm = np.arange(lb.nz) * dx * 1e3
    n_steps = int(args.seconds / dt)
    print(f"  grid {lb.nr}x{lb.nz}  DX={dx*1e3:.4f} mm  {n_steps} steps  "
          f"domain r = 0..{lb.nr*dx*1e3:.4f} mm")
    print(f"  outermost row (r={rc[-1]*1e3:.4f} mm): solid at "
          f"{int(np.count_nonzero(s[-1, :]))}/{lb.nz} z-planes"
          + ("   <-- CHANNEL STILL OPEN" if np.count_nonzero(s[-1, :]) < lb.nz // 2
             else "   <-- CHANNEL CLOSED"))
    for nm, j in (("z=0.5mm", int(0.5/(dx*1e3))), ("z=2.2mm", int(2.2/(dx*1e3))),
                  ("z=5mm", int(5.0/(dx*1e3)))):
        if j >= lb.nz:
            continue
        rows = np.nonzero(s[:, j] > 0.5)[0]
        print(f"  solid at {nm}: rows {rows.min() if rows.size else '-'}.."
              f"{rows.max() if rows.size else '-'}"
              + (f"  (r {rc[rows.min()]*1e3:.3f}..{rc[rows.max()]*1e3:.3f} mm)"
                 if rows.size else ""))
    face_open = s[:, 0] < 0.5
    print(f"  inlet face open cells = {int(np.count_nonzero(face_open))}/{lb.nr}"
          f"  (r <= {rc[face_open].max()*1e3 if np.any(face_open) else 0:.4f} mm)")
    print()
    for n in range(1, n_steps + 1):
        lb.step()
        if n % args.every and n != n_steps:
            continue
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
        if not (np.isfinite(v).all() and np.isfinite(rho).all()):
            bad = np.argwhere(~(np.isfinite(v).all(axis=2) & np.isfinite(rho)))
            i0, j0 = int(bad[0][0]), int(bad[0][1])
            print(f"  {n:6d}  NON-FINITE at (r={rc[i0]*1e3:.4f} mm, "
                  f"z={j0*dx*1e3:.4f} mm)  count={len(bad)}")
            return 1
        print(f"  {n:6d}  |v|max {np.abs(v).max():.5f}  rho "
              f"{rho.min():.4f}..{rho.max():.4e}")
        sys.stdout.flush()
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    half = np.full(lb.nz, np.nan)
    for j in range(lb.nz):
        ua = uz[0, j]
        if ua <= 1e-12:
            continue
        above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
        half[j] = rc[above.max()] if above.size else np.nan
    sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < args.lz * 1e3 * 0.9)
    ang = (np.degrees(np.arctan(np.polyfit(z_mm[sel], half[sel], 1)[0] / 1e-3))
           if sel.sum() > 3 else float("nan"))
    print(f"  SURVIVED {n_steps} steps   |v|max = {np.abs(v).max():.5f}")
    print(f"  MEASURED half-angle = {ang:.2f} deg   "
          f"(the LEAKY plate read 7.45 deg at 80 cells; free jet 5.7)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
