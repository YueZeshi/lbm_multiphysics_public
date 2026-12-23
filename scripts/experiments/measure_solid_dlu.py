"""FAILED INSTRUMENT -- do NOT read its numbers as a verdict .

Purpose of the attempt: measure the EFFECTIVE solid thermal diffusivity the
kernel delivers on the macro-TGA production parameters, because the loader
warning claims a D2Q5 representability floor.

WHY IT FAILED: the estimate is not stable under fixture changes that should not
matter to a diffusivity.  Same production case (alpha = 1.6534e-07, dt = 5e-3,
d_lu configured 8.2672e-04) measured 2.76x with sigma = 3 cells / 1200 steps and
5.48x with sigma = 1.5 cells / 400 steps; the four-leg sweep returned
5.48 / 8.69 / 4.25 / 3.42.  A diffusivity cannot depend on the blob width, so the
second-moment estimator is contaminated -- by the cylindrical r-weighting of the
radial operator, by the axis row, and/or by the substep bookkeeping.  Zeroing
TS_exchangeCoef was not enough.

WHAT IT DID ESTABLISH (the useful part, and it is a RETRACTION):

  The floor does NOT bind the production legs.  `_io._scalar_tau_omega` warns
  that a requested d_lu below (1/1.95 - 0.5)/3 = 4.2735e-3 is "raised to the
  floor" -- 5.17x for the 688 K leg, 17.23x for the 879 K one -- but
  `_step_sources.bgk_collide_D2Q5_axial` is called with
  `uncapped = not is_specie`, so TF/TS collide UNCAPPED and the cap only seeds
  MRT rates and species BGK.  The warning's own text says so.  An earlier claim
  that the solid conducts 5.17x/17.23x too fast was therefore WRONG and is
  retracted in .

USE INSTEAD: tests/axisym/test_ax_conduction_analytic.py -- a slab transient
against the Fourier sine series, i.e. an analytic oracle that is already
validated.  Extend that; do not add a second-moment estimator.

Kept in the tree as a record of the failed instrument (the repo keeps those),
NOT as a gate.  Exit code is always 0 for that reason.

Usage:
    python measure_solid_dlu.py
"""
import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 41, 41
DX = 1.0e-3
OMEGA_SCALAR_MAX = 1.95
FLOOR = (1.0 / OMEGA_SCALAR_MAX - 0.5) / 3.0
T_REF, T_SCALE = 300.0, 1000.0

ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f64)


def run(dt, alpha, steps):
    s = LBM2DAxialSolver(Lx=NR * DX, Ly=NZ * DX, nz=NZ, dx=DX, dt=dt,
                         isThermal=True, isChemical=False, isPoro=False,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 1e-5
    s.rho.fill(1.0)
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_thermal_diff(alpha)
    s.set_fluid_thermal_diff(alpha)
    for face in range(4):
        s.set_TS_BC(face, BC.zeroGradient)
        s.set_TF_BC(face, BC.zeroGradient)
    s.solid.fill(1.0)              # TS transport is gated by solid > 0
    # The solid<->pore-gas exchange is a heat SINK on the blob, which would be
    # read as extra spreading.  Zero it: this measures conduction only.
    s.TS_exchangeCoef.fill(0.0)
    s.TS_exchangeSurface.fill(0.0)

    base = 0.0
    s.init_field(s.TS_S, 0.0)
    s.init_field(s.TF_S, 0.0)
    nr, nz = s.nr, s.nz          # the ax solver's own grid (it adds a row)
    r = np.arange(nr)[:, None] + 0.5
    amp = np.broadcast_to(0.06 * np.exp(-((r - 0.5 * nr) ** 2) / (2.0 * 1.5 ** 2)),
                          (nr, nz))
    s.TS_S.from_numpy(np.ascontiguousarray(base + amp, dtype=np.float32))
    s.TF_S.from_numpy(np.ascontiguousarray(np.full((nr, nz), base), dtype=np.float32))
    s.init_simulation()

    def m2():
        p = s.TS_S.to_numpy().astype(np.float64).mean(axis=1)
        p = p - p.mean()
        w = p ** 2
        rk = np.arange(s.nr) + 0.5
        return float((w * rk ** 2).sum() / w.sum())

    m2_before = m2()
    for _ in range(steps):
        s.step()
    return m2_before, m2()


print(f"D2Q5 floor from OMEGA_SCALAR_MAX={OMEGA_SCALAR_MAX}: {FLOOR:.4e}")
print()
print(f"{'alpha (m2/s)':>14} {'dt':>8} {'d_lu cfg':>11} {'d_lu meas':>11} "
      f"{'ratio':>8}  verdict")
print("-" * 82)

CASES = [
    (1.6534391534391534e-07, 5.0e-3, "688 K leg solid"),
    (1.6534391534391534e-07, 1.5e-3, "879 K leg solid"),
    # CONTROL: the same fixture, spread and step count, one decade apart in
    # d_lu and straddling the floor.  If these track the configuration, the
    # production reading is real; if they read the same inflated ratio, the
    # bias is in the measurement.
    (6.0e-07, 5.0e-3, "just BELOW the floor"),
    (2.0e-06, 5.0e-3, "ABOVE the floor"),
]
for alpha, dt, tag in CASES:
    steps = 400
    m2b, m2a = run(dt, alpha, steps)
    meas = (m2a - m2b) / (2.0 * steps)
    cfg = alpha * dt / DX ** 2
    verdict = "FLOOR BOUND" if meas > FLOOR * 0.9 else "configured d_lu honoured"
    print(f"{alpha:14.4e} {dt:8.1e} {cfg:11.4e} {meas:11.4e} "
          f"{meas / cfg if cfg else float('nan'):8.2f}  {verdict}   [{tag}]")
