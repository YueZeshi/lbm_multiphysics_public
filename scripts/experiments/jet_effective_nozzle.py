"""Diagnose the cone angle: solver artefact, or an EFFECTIVE-nozzle measurement error?

THE OBSERVATION TO EXPLAIN
The angle moves with BOTH knobs and does not converge:
    DX 0.100 -> 0.050 -> 0.025 mm at u_lu 0.02:   9.80 -> 8.39 -> 7.20 deg
    DX 0.025 mm, u_lu 0.02 -> 0.01:               7.20 -> 6.56 deg
`u_lu` is a pure numerical parameter, so a physical angle cannot depend on it --
there IS a numerical error.  The question is whether it converges to physics or
keeps falling, and whether it is a SOLVER defect or MY measurement.

THE HYPOTHESIS
The plate is VOXELISED, so the 1 mm-radius orifice is only approximately 1 mm in the
grid.  If the effective hole area varies with DX then the effective jet velocity --
and hence the effective Reynolds number -- varies with DX, and since the angle does
depend on Re, the DX trend could be an EFFECTIVE-Re trend rather than a
discretisation error in the angle itself.

THE MEASUREMENT, made cheap
The effective area only needs the PLATE REGION (z < 4 mm), so this runs a SHORT
domain (Lz = 6 mm) instead of the 20 mm the angle needs -- about 3x cheaper -- and
reads:
    Q(z inside the plate)              the actual flux through the hole
    u_peak                             the peak axial velocity in the hole
    A_eff = Q / u_peak                 the area the flux would need if flat at peak
    r_eff = sqrt(A_eff/pi)             the effective hole radius
    u_jet_eff = Q / A_nominal          the effective jet velocity
    Re_eff = u_jet_eff * d / nu        the effective Reynolds number
and compares the effective radius against the nominal 1 mm across DX.

The angle values are taken from the convergence matrix already measured and are
quoted as constants here, so this script measures the CAUSE and not the effect.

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
LZ = 0.006          # only the plate region is needed

# angles measured by jet_angle_convergence_matrix.py at Re = 12.5, 0.4 s
MEASURED = {
    (1.0e-4, 0.02): 9.80,
    (5.0e-5, 0.02): 8.39,
    (2.5e-5, 0.02): 7.20,
    (2.5e-5, 0.01): 6.56,
    (5.0e-5, 0.05): 9.40,
    (5.0e-5, 0.10): 11.28,
}


def one(re_t: float, dx: float, u_lu: float, seconds: float):
    u_jet = re_t * NU / D_NOZ
    dt = u_lu * dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(dx, dt, u_in, True, LZ)
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("eff")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(seconds / dt)
    for n in range(1, n_steps + 1):
        lb.step()
        if n % 2000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                return dict(ok=False, why=f"NaN@{n}")

    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    r_c = (np.arange(lb.nr) + 0.5) * dx
    area = 2.0 * np.pi * r_c * dx
    Q = (uz * area[:, None]).sum(axis=0)
    j_in = min(int(2.2 / (dx * 1e3)), lb.nz - 1)
    u_peak = float(uz[:, j_in].max())
    a_nom = np.pi * R_NOZ**2
    a_eff = float(Q[j_in]) / u_peak if u_peak > 0 else np.nan
    r_eff = float(np.sqrt(a_eff / np.pi)) if a_eff > 0 else np.nan
    u_jet_eff = float(Q[j_in]) / a_nom
    # UNIT FIX, the SIXTH of this line of work.  Q is a sum of uz (LATTICE units)
    # times area (m^2), so u_jet_eff = Q/A_nom is a LATTICE velocity, and feeding it
    # straight into Re = u*d/nu produced Re_eff = 1.36..5.69 against a nominal 12.5 --
    # a 4.6x error that looked like a geometry defect and was not.  Convert once:
    # u_phys = u_lu * DX/DT.
    u_jet_eff_phys = u_jet_eff * dx / dt
    return dict(ok=True, r_eff=r_eff, a_ratio=a_eff / a_nom,
                u_jet_eff=u_jet_eff_phys, u_jet_eff_lu=u_jet_eff,
                re_eff=u_jet_eff_phys * D_NOZ / NU,
                cells=D_NOZ / dx, u_lu=u_lu, steps=n_steps,
                n_cells=lb.nr * lb.nz)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=12.5)
    ap.add_argument("--seconds", type=float, default=0.3)
    args = ap.parse_args()
    print(f"nominal Re={args.re:g}  d={D_NOZ*1e3:.1f} mm  Lz={LZ*1e3:.0f} mm "
          f"(plate region only)  {args.seconds:.2f} s")
    print("the angles are the ones already measured; this measures the CAUSE")
    print()
    hdr = (f"{'DX[mm]':>8} {'cells/noz':>10} {'u_lu':>6} {'theta':>7} "
           f"{'r_eff[mm]':>10} {'A_eff/A_nom':>12} {'u_jet_eff':>10} "
           f"{'Re_eff':>7} {'cells':>8} {'steps':>7}")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for (dx, u_lu), ang in sorted(MEASURED.items()):
        r = one(args.re, dx, u_lu, args.seconds)
        if not r["ok"]:
            print(f"{dx*1e3:8.4f} {D_NOZ/dx:10.1f} {u_lu:6.3f} {ang:7.2f} "
                  f"{'-':>10} {'-':>12} {'-':>10} {'-':>7} {'-':>8} {'-':>7}  "
                  f"{r['why']}")
            continue
        print(f"{dx*1e3:8.4f} {r['cells']:10.1f} {u_lu:6.3f} {ang:7.2f} "
              f"{r['r_eff']*1e3:10.4f} {r['a_ratio']:12.5f} {r['u_jet_eff']:10.5f} "
              f"{r['re_eff']:7.2f} {r['n_cells']:8d} {r['steps']:7d}")
        rows.append(dict(r, ang=ang))
        sys.stdout.flush()
    print()
    if len(rows) >= 2:
        ang = np.array([r["ang"] for r in rows])
        re_ = np.array([r["re_eff"] for r in rows])
        re_n = np.array([args.re for _ in rows])
        print(f"  theta            : {ang.min():.2f} .. {ang.max():.2f} deg "
              f"(range {ang.max()-ang.min():.2f})")
        print(f"  Re_nominal       : {args.re:.2f} for every arm, by construction")
        print(f"  Re_EFFECTIVE     : {re_.min():.2f} .. {re_.max():.2f} "
              f"(range {re_.max()-re_.min():.2f}, "
              f"{(re_.max()-re_.min())/args.re*100:.1f} % of nominal)")
        print(f"  r_eff            : {min(r['r_eff'] for r in rows)*1e3:.4f} .. "
              f"{max(r['r_eff'] for r in rows)*1e3:.4f} mm "
              f"(nominal {R_NOZ*1e3:.3f})")
        if re_.std() > 1e-9 and ang.std() > 1e-9:
            print(f"  corr(theta, Re_eff) = {np.corrcoef(re_, ang)[0,1]:+.3f}")
            print(f"  corr(theta, u_lu)   = "
                  f"{np.corrcoef(np.array([r['u_lu'] for r in rows]), ang)[0,1]:+.3f}")
        print()
        print("  VERDICT LOGIC, stated before the numbers are read:")
        print("   * if r_eff is stable across DX and Re_eff ~ nominal, then the arms")
        print("     really are all at Re 12.5 and the angle's DX trend is a SOLVER")
        print("     discretisation error;")
        print("   * if r_eff drifts with DX so that Re_eff differs by more than a few")
        print("     percent, then the arms were never at the same Re and part of the")
        print("     trend is MY measurement error.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
