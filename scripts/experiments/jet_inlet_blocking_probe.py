"""Can a JET be made by BLOCKING the annulus with an ax `box`?

WHY THIS IS WORTH TESTING RATHER THAN ARGUING
The inlet BC is structurally uniform: `_flow.py:1515` sets
    u_bc = ti.Vector([lbm.bc_v[face][0], lbm.bc_v[face][1], 0.0])
which depends on `face` only, never on the cell index `i`.  And it then writes
`lbm.v[i, j] = u_bc` UNCONDITIONALLY (line 1526), including cells a solid may
occupy.  So a blocked annulus might still be stamped with the inlet velocity and
produce no jet at all -- or the solid's bounce-back might govern the populations
and the jet might form anyway.  Reasoning cannot settle that; a flux measurement
can.

THE GEOMETRY, and it needs no STL or booleans
An ax `box` is REVOLVED (app.py:744-774): with `center: [cx, cz]` and
`size: [sx, sy, sz]` it covers r in [cx-sx/2, cx+sx/2] and z in [cz-sy/2, cz+sy/2],
and the code computes the measure as `pi*(r_out^2 - r_in^2)*sy`.  So the nozzle
flange -- blocked from r=1 mm to r=15 mm over z=0..2.5 mm -- is one box.

WHAT IS MEASURED
    Q(z) = sum_i uz(i,z) * 2*pi*r_i*dx^2          total axial flux
    Q_in(z) = the part with r < 1 mm              the jet's share
A jet exists iff Q_in/Q is near 1 downstream of the flange.  If the annulus is
being stamped with the inlet velocity, Q_in/Q stays near the AREA ratio
(r_nozzle/R)^2 = 1/225 = 0.44 % and there is no jet.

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

R_NOZ = 1.0e-3          # nozzle radius
R_TUBE = 15.0e-3


def build(dx: float, dt: float, u_in: float, flange: bool, lz: float,
          block_annulus: bool = False):
    cfg = {
        "basic": {"units": "si", "name": "jet_probe", "author": "probe",
                  "date": "2026-10", "dimension": 2, "axisym": True,
                  "arch": "gpu", "type": "configuration", "collision": "bgk",
                  "streaming": "ab"},
        # porous_media MUST be True for the flange to exist at all.  With it False
        # the loader skips the `poro` zone entirely: measured, `geo_dict` still
        # listed the zone and `lb.poro` stayed False with solid/rhos/coefDarcy all
        # zero, so the flange was declared, loaded, and wrote NOTHING -- which is
        # why arm B came out bit-identical to arm A.
        "module": {"flow": True, "porous_media": True, "temperature": False,
                   "chemistry": False, "radiation": False},
        "spaceControl": {"geometry": [R_TUBE, lz], "DX": dx},
        "timeControl": {"startTime": 0, "endTime": 10.0, "DT": dt},
        "flowProperties": {"eos": "incompressible",
                           "viscosity": {"type": "constant", "value": 1.5e-5}},
        "initialCondition": {"flow": {"rho": 1.0, "velocity": [0, 0, 0]}},
        "boundaryCondition": {
            "left": {"flow": {"type": "symmetric"}},
            "right": {"flow": {"type": "wall"}},
            "down": {"flow": {"type": "inlet", "velocity": [0.0, u_in]}},
            "up": {"flow": {"type": "outlet_pressure", "rho": 1.0}},
        },
        "outputControl": {
            "vtk": {"interval": 1e8, "path": str(ROOT / "_tmp" / "jp" / "vtk"),
                    "LOD": 1, "clear": False},
            "log": {"interval": 1e8, "LOD": 1},
            "snapshot": {"interval": 1e8, "path": str(ROOT / "_tmp" / "jp" / "s.yaml")},
        },
    }
    if flange:
        # THE PLATE SITS DOWNSTREAM OF THE INLET FACE, NOT ON IT.
        # Reason, measured: with the plate at z = 0..2.5 mm the inlet BC stamps its
        # velocity into the blocked cells (`_flow.py:1526` writes `lbm.v[i,j]=u_bc`
        # unconditionally), so Q(z=0) is the BC's imposed flux rather than the real
        # inflow and the solid then refuses to pass it -- Q(last)/Q(0) came out
        # 1.5874 with `concrete` and 1.0643 with a porous plug.  Offsetting the
        # plate by one plate-thickness leaves the inlet face free and uniform and
        # makes the plate an ordinary orifice: the flow enters uniformly and must
        # squeeze through the 1 mm hole.  Physically the same jet, with no BC/solid
        # conflict.
        z0 = 0.001
        # THE PLATE MUST OVERSHOOT THE BUILT RADIAL EXTENT, and this was the jet
        # setup's root defect: `R_TUBE` is used as the domain's radial size AND as the
        # plate's outer radius, but the grid actually spans `nr*dx` with
        # `nr = int(R_TUBE/dx)+1` -- 15.05 mm at DX 0.05 mm and 15.025 mm at DX 0.025 mm
        # -- so an exactly-15-mm plate leaves the OUTERMOST ROW uncovered.  That row is
        # then a 1-cell annular leak path along the tube wall running the whole length
        # of the plate, and with the annulus blocked at the inlet face the inlet BC
        # drives that single cell at `u_jet`, producing a wall-hugging sheet jet.
        # Measured: `outermost row (r=15.0250 mm): solid at 0/240 z-planes`, then
        # NON-FINITE at step 6000 at 40 cells and step 9800 at 80 cells.
        # `configs/studies/jet_bed_ax_leg1.yaml` already documents exactly this and
        # overshoots with `radius: 0.016`; this probe had reintroduced the bug by using
        # R_TUBE directly.  Overshoot by two cells so the coverage is unambiguous.
        # `spaceControl.geometry[0]` stays R_TUBE: changing it would change nr and move
        # the whole grid.
        nr_built = int(R_TUBE / dx) + 1
        r_plate_out = nr_built * dx + 2.0 * dx
        cfg["geometry"] = {
            "nozzle_plate": {
                "type": "box",
                "center": [0.5 * (R_NOZ + r_plate_out), z0 + 0.00125],
                # sz is NOT used by the ax branch (the measure is
                # pi*(r_out^2-r_in^2)*sy) but the STL generator behind `box`
                # requires all three scale components strictly positive --
                # `sz: 0.0` raises "STL scale must contain finite positive values"
                # before the ax path is ever reached.  Any positive value works.
                "size": [r_plate_out - R_NOZ, 0.0025, r_plate_out - R_NOZ],
            }
        }
        cfg["initialCondition"]["solid"] = {
            # `concrete`, NOT `poro`.  `_load_concrete_solid` (app.py:1961)
            # "register[s] its impermeable wall mask", i.e. a true bounce-back
            # solid.  A `poro` zone with porosity 0.01 also formed a jet but tripped
            # the solver's own calibrated warning ("AX porous advection window
            # exceeded: Re_adv = 222.52 > 3.0 ... calibrated only for eps <= 0.1").
            # A wall has no eps jump, so that class of instability is gone.
            "plate": {"zone": "nozzle_plate", "type": "concrete", "rho": 2200.0}
        }
        if block_annulus:
            # Block the annulus from z = 0 to the plate, so the inlet face is open only
            # over the bore and the face velocity can be `u_jet` itself.  The box is
            # ANNULAR (revolved box, r in [R_NOZ, r_plate_out]) so it never covers the
            # bore and needs NO hole cut -- a `substract` there would drive the fraction
            # to -1 and `add_solid` would raise.
            # SAME OVERSHOOT as the plate, for the same reason: an outer radius of
            # exactly R_TUBE would leave the outermost row open and the inlet BC would
            # drive that single wall-hugging cell at u_jet.
            cfg["geometry"]["throat"] = {
                "type": "box",
                "center": [0.5 * (R_NOZ + r_plate_out), z0 * 0.5],
                "size": [r_plate_out - R_NOZ, z0, r_plate_out - R_NOZ],
            }
            cfg["initialCondition"]["solid"]["throat_solid"] = {
                "zone": "throat", "type": "poro", "rho": 2200.0, "porosity": 0.0,
                "porousModel": "darcy-high", "darcy": 1.0e14,
            }
    return cfg


def run(label: str, dx: float, dt: float, u_in: float, flange: bool,
        lz: float, seconds: float) -> None:
    cfg = build(dx, dt, u_in, flange, lz)
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("jp")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    for n in range(1, int(seconds / dt) + 1):
        lb.step()
        if n % 2000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"  {label:34s} NaN at step {n}")
                return

    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    r_c = (np.arange(lb.nr) + 0.5) * dx
    # THE AX RING AREA IS 2*pi*r*dr = 2*pi*r*dx.  Every instrument in this line of
    # work used 2*pi*r*dx*dx -- an extra factor dx, i.e. 2e4 at DX 5e-5 -- which
    # cancelled in every RATIO (Q(z)/Q(0), Q_in/Q, so the conservation and jet-share
    # readings are unaffected) and corrupted every ABSOLUTE flux.  Found by
    # back-solving r_eff = 0.0038 mm against a nominal 1 mm: the discrepancy was
    # exactly 1/dx.  Verified: sum over the 20 hole rows of 2*pi*r*dx gives
    # 3.14e-6 m^2 = pi*(1 mm)^2 exactly.
    area = 2.0 * np.pi * r_c * dx
    inner = r_c <= R_NOZ
    Q = (uz * area[:, None]).sum(axis=0)
    Qi = (uz[inner] * area[inner, None]).sum(axis=0)
    u_lu = u_in * dt / dx

    print(f"  {label}")
    print(f"      nr={lb.nr} nz={lb.nz} DX={dx*1e3:.3f} mm  u_lu={u_lu:.4f}  "
          f"nozzle cells={int(inner.sum())}")
    print(f"      Q(z=0)={Q[0]:.4e}  Q(z=last)/Q(0)={Q[-1]/Q[0]:.4f}  "
          f"(flux must be ~1)")
    print("      z[mm]   Q_in/Q   uz_axis/uz_face")
    for j in range(0, lb.nz, max(1, lb.nz // 9)):
        share = Qi[j] / Q[j] if abs(Q[j]) > 0 else float("nan")
        ratio = uz[0, j] / (Q[0] / area.sum()) if abs(Q[0]) > 0 else float("nan")
        print(f"      {j*dx*1e3:6.2f}   {share:7.4f}   {ratio:8.3f}")
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=2.5e-4)
    ap.add_argument("--u", type=float, default=0.01)
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    dx, u = args.dx, args.u
    dt = 0.01 * dx / u                      # u_lu = 0.01
    lz = 0.010
    area_ratio = (R_NOZ / R_TUBE) ** 2
    u_scaled = u * area_ratio               # the orifice needs this

    print(f"JET PROBE  DX={dx*1e3:.3f} mm  DT={dt:.3e} s  u_in={u} m/s  "
          f"u_lu={0.01}  Lz={lz*1e3:.0f} mm  {args.seconds:.0f} s")
    print(f"  nozzle radius {R_NOZ*1e3:.1f} mm -> {R_NOZ/dx:.1f} cells; "
          f"area share (R_noz/R_tube)^2 = {area_ratio:.5f}")
    print()
    run("A  NO flange (uniform inlet)", dx, dt, u, False, lz, args.seconds)
    run("B  plate at z=1..3.5 mm, inlet u_lu 0.01 (unscaled)",
        dx, dt, u, True, lz, args.seconds)
    # THE ORIFICE NEEDS ITS INLET SCALED BY THE AREA RATIO.  Pushing the face flux
    # through a 1/225-area hole multiplies the hole velocity by 225, so an inlet at
    # u_lu = 0.01 puts u_lu = 2.25 in the hole (Ma ~ 4) and the run NaNs -- which
    # is exactly what the unscaled arm did at step 2000.  To get a jet at a chosen
    # velocity the FACE velocity must be that velocity times the area ratio.
    print(f"  [area-ratio scaling: face velocity {u_scaled:.3e} m/s gives a "
          f"jet at {u_scaled/area_ratio:.4f} m/s]")
    run("C  plate at z=1..3.5 mm, inlet scaled by the area ratio",
        dx, dt, u_scaled, True, lz, args.seconds)
    print()
    print("  A jet exists iff Q_in/Q climbs well above the 0.0044 area share")
    print("  downstream of the flange.  If it stays near 0.0044 the inlet BC is")
    print("  stamping the blocked annulus and the blocking route does NOT work.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
