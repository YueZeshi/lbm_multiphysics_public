"""Remove the inlet plenum: block the annulus from z=0 and drive the face at u_jet.

THE ARTEFACT, measured by jet_inlet_plenum_probe.py at 80 cells
    z=0.00 mm   peak 0.0044*u_jet   <- the face carries u_jet/225 by construction
    z=0.75 mm   reaches 90 % of u_jet
    z=3.00 mm   peak 1.855*u_jet    <- inside the orifice
The face velocity is small because the ax inlet BC is ONE velocity per face
(`_flow.py:1515` depends on `face` only), so an area-ratio scaling was the only way to
make the FLUX come out right.  But that leaves a 1 mm PLENUM between the inlet face and
the plate, in which the flow spreads over the full 15 mm radius and then converges
radially into the orifice.  In the rig the annulus is blocked by the flange and the gas
arrives axially down a 1 mm bore.

THE FIX, available in ax but NOT in 3D
ax does not allocate `porous_fraction`, so `_install_geometry_roles` is a no-op there
and `concrete` writes only the `solid` field -- it cannot poison a wall ROLE the way it
does in 3D.  So the annulus can simply be blocked from z = 0:
    plate  z 1.0..3.5 mm  (existing)
    + a block z 0.0..1.0 mm over the annulus, same `substract` hole
and the inlet face velocity becomes `u_jet` instead of `u_jet/225`.  The BC still stamps
`u_jet` on the blocked annulus cells, but those are solid, so the flux passes only
through the hole and equals `u_jet * A_hole` -- which is the correct flux.

WHAT THIS MEASURES
Both configurations at the same Re, DX and u_lu: the peak velocity inside the orifice,
the axial station where the flow reaches jet speed, and the fitted cone angle.  If the
angle moves, the plenum was affecting the jet; if it does not, the artefact is upstream
only and the earlier angle numbers stand.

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


def run(label, re_t, cells, u_lu, seconds, lz, blocked_annulus):
    dx = D_NOZ / cells
    u_jet = re_t * NU / D_NOZ
    dt = u_lu * dx / u_jet
    area_ratio = (R_NOZ / R_TUBE) ** 2
    u_in = u_jet if blocked_annulus else u_jet * area_ratio
    cfg = build(dx, dt, u_in, True, lz)
    cfg["timeControl"]["endTime"] = seconds
    if blocked_annulus:
        # An ANNULAR box from z = 0 to 1 mm.  In ax a `box` is REVOLVED:
        # center [cx, cz] and size [sx, sy, sz] give r in [cx-sx/2, cx+sx/2] and
        # z in [cz-sy/2, cz+sy/2], so r in [1, 15] mm here -- the annulus only.
        # NO hole cut is needed or wanted: the zone already excludes the bore, and a
        # `substract` over a region that is not solid drives the fraction to -1 and
        # `add_solid` raises (measured: that was the first version of this arm).
        cfg["geometry"]["throat"] = {
            "type": "box",
            "center": [0.5 * (R_NOZ + R_TUBE), 0.0005],
            "size": [R_TUBE - R_NOZ, 0.001, R_TUBE - R_NOZ],
        }
        solid = cfg["initialCondition"]["solid"]
        solid["throat_solid"] = {"zone": "throat", "type": "poro", "rho": 2200.0,
                                 "porosity": 0.0, "porousModel": "darcy-high",
                                 "darcy": 1.0e14}
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger(label)
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(seconds / dt)
    s = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    print(f"  {label}")
    print(f"    inlet face velocity = {u_in:.6f} m/s = {u_in/u_jet:.5f} * u_jet"
          f"   ({'BLOCKED annulus, face at u_jet' if blocked_annulus else 'plenum, face at u_jet/225'})")
    print(f"    solid: max {s.max():.3f}  axis open at z=0? "
          f"{'yes' if s[0, 0] < 0.5 else 'NO'}")
    sys.stdout.flush()
    for n in range(1, n_steps + 1):
        lb.step()
        if n % 10000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"    NaN at step {n}")
                return None
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    r_c = (np.arange(lb.nr) + 0.5) * dx
    z_mm = np.arange(lb.nz) * dx * 1e3
    reach = np.array([uz[:, j].max() for j in range(lb.nz)])
    hit = np.nonzero(reach >= 0.9 * u_lu)[0]
    half = np.full(lb.nz, np.nan)
    for j in range(lb.nz):
        ua = uz[0, j]
        if ua <= 1e-12:
            continue
        above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
        half[j] = r_c[above.max()] if above.size else np.nan
    sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < lz * 1e3 * 0.9)
    ang = (np.degrees(np.arctan(np.polyfit(z_mm[sel], half[sel], 1)[0] / 1e-3))
           if sel.sum() > 3 else float("nan"))
    j3 = min(int(3.0 / (dx * 1e3)), lb.nz - 1)
    print(f"    peak uz inside the orifice (z=3mm) = {uz[:, j3].max():.5f} lu "
          f"= {uz[:, j3].max()/u_lu:.3f} * u_jet")
    print(f"    reaches 90 % of u_jet at z = "
          f"{z_mm[hit[0]]:.3f} mm" if hit.size else "    never reaches 90 %")
    print(f"    theta = {ang:.2f} deg")
    sys.stdout.flush()
    return dict(ang=ang, peak=float(uz[:, j3].max()) / u_lu, label=label)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=12.5)
    ap.add_argument("--cells", type=float, default=80.0)
    ap.add_argument("--u-lu", type=float, default=0.02)
    ap.add_argument("--seconds", type=float, default=0.35)
    ap.add_argument("--lz", type=float, default=0.012)
    ap.add_argument("--skip-a", action="store_true",
                    help="skip arm A (use when its reading is already known; each "
                         "80-cell arm is ~1.3 h)")
    args = ap.parse_args()
    print(f"Re={args.re:g}  {args.cells:.0f} cells/nozzle  u_lu={args.u_lu}  "
          f"Lz={args.lz*1e3:.0f} mm  {args.seconds:.2f} s")
    print()
    if args.skip_a:
        a = None
        print("  arm A SKIPPED (--skip-a); its known reading at these settings is")
        print("  theta = 7.45 deg, peak 1.855*u_jet, 90 % of u_jet at z = 0.750 mm")
        print()
    else:
        a = run("A  plenum (annulus open at z=0, face at u_jet/225)", args.re,
                args.cells, args.u_lu, args.seconds, args.lz, False)
        print()
    # MEASURED NEGATIVE RESULT, kept in the instrument so it is reproducible rather
    # than remembered: arm B NaN'd at step 10000 at 80 cells.  Blocking the annulus at
    # the inlet face does not work in ax, because the inlet BC stamps u_bc into EVERY
    # cell of the face including the solid annulus -- the same mechanism that, with the
    # plate ON the inlet face, broke flux conservation to Q(last)/Q(0) = 1.5874.  So
    # the 1 mm plenum is the price of a face-uniform inlet and arm A is the correct
    # configuration of the two.
    b = run("B  annulus blocked from z=0, face at u_jet", args.re,
            args.cells, args.u_lu, args.seconds, args.lz, True)
    print()
    if b:
        if a:
            print(f"  theta:  A {a['ang']:.2f} deg   B {b['ang']:.2f} deg   "
                  f"difference {b['ang']-a['ang']:+.2f} deg "
                  f"({(b['ang']/a['ang']-1)*100:+.1f} %)")
            print(f"  peak in the orifice / u_jet:  A {a['peak']:.3f}   "
                  f"B {b['peak']:.3f}")
        else:
            print(f"  theta:  B {b['ang']:.2f} deg   "
                  f"(A's known reading: 7.45 deg, difference "
                  f"{b['ang']-7.45:+.2f} deg)")
            print(f"  peak in the orifice / u_jet:  B {b['peak']:.3f}   "
                  f"(A's known reading: 1.855)")
        print()
        print("  Reading it: if the angle moves materially, the plenum was shaping the")
        print("  jet and the earlier angle numbers carry that artefact; if it does not,")
        print("  the plenum is upstream-only and they stand.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
