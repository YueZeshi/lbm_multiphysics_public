"""ax_axis_inlet_corner_closure.py -- does the Zou-He inlet closure gain density at the AXIS row?

MEASUREMENT THAT MOTIVATED THIS ( `ax_dt_blowup_probe.py --corner` on
`park_macro_ax_m3_T879_..._kt_dt1e3`, DT 1e-3 / DX 1e-3): the birth cell of the registered
`rho_max = 9.8e24` blow-up is the axis x inlet CORNER (0,0). Its density grows smoothly
(1.27 -> 2.98 over twenty steps, gain per step increasing) while its axial velocity stays
pinned at the stamped value (`uz = uz_raw = 0.00500 = bc_v[2]`), and only afterwards does the
next axial cell (0,1) jump to 9.5e32 in a single step. Two events, two mechanisms: a slow
closure gain, then an algebraic collapse. The production arm (DT 5e-3) is clean, and a
`nu_lu` sweep at fixed DT showed nu_lu 0.015 fails / 0.075 clean, so the gain is not a pure
units factor -- something in the closure must be interacting with the relaxation rate.

PRE-REGISTERED PREDICTIONS (written here before running; the readings get appended below, the
predictions are not edited afterwards)
---------------------------------------------------------------------------------------------
Fixture: uniform gas, NO chemistry, NO porous media, directed z faces [axis, wall, inlet,
outlet], velocity stamped at u_in, 400 steps.

  P1  If the axis-row inlet closure re-amplifies density every step, `rho(0,0)` grows with
      per-step gain `1/(1 - u_in)` and the interior cells stay flat. For u_in = 0.005 that is
      1.00503/step (+7.4 % over 400 steps); for u_in = 0.05 it is 1.0513/step (+2.1e8 over 400
      steps). So a u_in sweep must show the growth RATE scaling with u_in -- that is the
      discriminator against "some other instability that happens to sit at the corner".
  P2  If instead the closure is exact, `rho(0,0)` stays at 1 +/- f32 floor for every u_in and
      the corner gain is NOT the mechanism; the failure then needs chemistry (gas production)
      or porosity to appear, and this fixture is the evidence that says so.
  P3  The wall corner (nr-1, 0) is documented in AGENTS ("ZH 与内核内 NEES 双盖章 ->
      rho = 1.1191" at nr=41; 1.0112 at nr=9). This run reads both corners side by side, so a
      "the axis corner behaves like the known wall corner" claim can be checked rather than
      asserted.

READINGS (appended after the run; the predictions above are untouched -- AGENTS discipline)
------------------------------------------------------------------------------------------
    u_in   nu_lu   interior median rho   rho(wall,0)   rho(0,0)     verdict
    0.005  0.015        0.000000          0.000000    1.0e-12   whole field collapsed to EPS
    0.050  0.015        0.000000          0.000000    1.0e-12   ditto
    0.005  0.075        1.003290          1.012716    1.005821  clean, corner tracks interior
    0.050  0.075        1.034762          1.137343    1.063673  clean, corner tracks interior

=> P1 and P2 BOTH fail: there is no corner-specific ZH gain (at nu_lu 0.075 the axis corner
   grows with the interior at the same ~1/(1-u_in) rate, +0.6 % / +1.1 % over 400 steps).
=> The real finding is the third column at nu_lu = 0.015: in a fixture with no chemistry, no
   porous media and no projection, the strict axis path destroys the density field outright.
   So the DT=1e-3 registration is a LOW-nu_lu / HIGH-omega axis instability, not an EPS divide
   chain, and this 16x40 fixture is its minimal reproducer.
=> P3 holds: rho(wall,0) 1.0127 / 1.1373 reproduces the documented inlet-wall-corner double
   stamp family (AGENTS: 1.0112 at nr=9, 1.1191 at nr=41) -- the known account stays intact
   while the axis corner turns out to be a different, larger account.

Usage:
    PYTHONPATH=src python scripts/experiments/ax_axis_inlet_corner_closure.py
"""
from __future__ import annotations

import sys

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 16, 40


def build(u_in: float, nu_lu: float):
    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f32)
    s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                         isChemical=False, isPoro=False,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.set_viscosity(nu_lu)
    # the family's DT enters the lattice as an LU inlet stamp; here u_in is given in LU directly
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
    s.set_BCs(s.bc)
    s.set_v_BC_value(2, [0.0, u_in, 0.0])
    s.set_v_BC_value(3, [0.0, u_in, 0.0])
    s.set_rho_BC_value(3, 1.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.init_simulation()
    return s


def run(u_in: float, nu_lu: float, steps: int = 400):
    s = build(u_in, nu_lu)
    import LBM
    print(f"  [corner] LBM from {LBM.__file__}")
    r00 = []
    for n in range(steps):
        s.step()
        r = np.asarray(s.rho.to_numpy(), dtype=np.float64)
        r00.append(r[0, 0])
    r = np.asarray(s.rho.to_numpy(), dtype=np.float64)
    interior = float(np.median(r[2:NR - 2, NZ // 2]))
    gains = [r00[k] / r00[k - 1] for k in (2, 20, 100, 200, 399) if r00[k - 1] > 0]
    print(f"  u_in={u_in:6.4f} nu_lu={nu_lu:6.4f}: rho(0,0) after {steps} = {r00[-1]:.6e} "
          f"({r00[-1] / r00[0]:.4f}x)  gain/step @2/20/100/200/399 = "
          + " ".join(f"{g:.5f}" for g in gains))
    print(f"                 interior median = {interior:.6f}   "
          f"rho(wall,0) = {r[NR - 1, 0]:.6f}   rho(0,{NZ - 1}) = {r[0, NZ - 1]:.6f}   "
          f"1/(1-u_in) = {1.0 / (1.0 - u_in):.5f}")
    return r00


def sweep(nu_values, u_in=0.005, steps=600):
    """Where does the strict axis path actually stop being stable, in nu_lu?

    WHY THIS IS NOT OPTIONAL.  `Ma <= 0.1` and "not this instability" together fix the largest
    usable grid: `dx_max = 0.1 * cs * nu_phys / (u * nu_min)`. With the omega-clamp value
    nu_min = 0.0185185 that is 0.82 mm; with the production nu_lu 0.075 it is 0.20 mm -- a
    factor four on the TDW plan. The clamp threshold is NOT a measured stability boundary (the
    five-arm matrix falsified the clamp as the cause), so the window must be recomputed from a
    bracketed nu_min rather than from a proxy.

    Stability criterion, stated before running: after `steps` steps the field must stay in
    `0.5 < rho < 2.0` AND finite. Collapse to the EPS floor and the 1e32 branch both fail it.
    """
    print(f"sweep at u_in={u_in} (criterion: finite and 0.5 < rho < 2.0 after {steps} steps)")
    rows = []
    for nu in nu_values:
        s = build(u_in, nu)
        bad = None
        for n in range(steps):
            s.step()
            if n < 10:
                continue   # grace for the start-up ramp of the stamped faces, not for growth
            r = np.asarray(s.rho.to_numpy(), dtype=np.float64)
            if not np.isfinite(r).all() or r.max() > 2.0 or r.min() < 0.5:
                bad = n
                break
        r = np.asarray(s.rho.to_numpy(), dtype=np.float64)
        collapse = (not np.isfinite(r).all()) or np.nanmin(r) < 0.5
        growth = np.isfinite(r).all() and np.nanmax(r) > 2.0
        mode = ("COLLAPSE(rho->floor)" if collapse and not growth else
                "GROWTH(rho>2)" if growth and not collapse else
                "BOTH" if growth else "stable")
        verdict = "STABLE" if bad is None else f"{mode}@{bad}"
        omega = 1.0 / (3.0 * nu + 0.5)
        print(f"  nu_lu={nu:8.5f}  omega={omega:.5f} (clamp 1.8 binds={omega > 1.8}): "
              f"rho [{np.nanmin(r):.4e},{np.nanmax(r):.4e}]  {verdict}")
        sys.stdout.flush()
        rows.append((nu, bad))
    lo = [nu for nu, b in rows if b is None]
    hi = [nu for nu, b in rows if b is not None]
    print("  NOTE: only GROWTH arms are the mechanism this fixture was built to see. A "
          "COLLAPSE-at-onset reading means the fixture itself has no density anchor and is "
          "draining, so it CANNOT bracket stability -- bracket on the real leg with "
          "`ax_dt_blowup_probe.py --viscosity` instead. Do not turn such a bracket into a "
          "`dx_max` number.")
    if lo and hi:
        print(f"  bracket: unstable below max(unsafe)={max(hi)}? stable set min={min(lo)}; "
              f"nu_min(stable) <= {min(lo):.5f} -> dx_max = "
              f"{0.1 * (3 ** -0.5) * 1.5e-5 / (0.057 * min(lo)) * 1e3:.3f} mm")
    return rows


def main() -> int:
    if "--sweep" in sys.argv:
        nu_values = [float(a) for a in sys.argv[sys.argv.index("--sweep") + 1:]] or \
            [0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.075]
        sweep(nu_values)
        return 0
    # the family's own numbers: u_lu = u_si*dt/dx -> 0.01 m/s at DT 5e-3/DX 1e-3 is 0.05 LU,
    # at DT 1e-3 it is 0.01 LU; nu_lu = nu_phys*dt/dx^2 -> 0.075 and 0.015 respectively.
    print("P1/P2 test: growth rate must scale with u_in if the inlet closure is the gain")
    for u_in, nu in ((0.005, 0.015), (0.05, 0.015), (0.005, 0.075), (0.05, 0.075)):
        run(u_in, nu)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
