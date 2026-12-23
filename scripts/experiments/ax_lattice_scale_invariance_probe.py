# -*- coding: utf-8 -*-
"""Lattice-scale invariance of the ax strict flow: does dx/dt leak into the run?

Role:
    judgement bench for the proposition "the ax flow at identical LATTICE inputs
    must be identical, whatever dx and dt are".  It runs the same 14x16 porous
    Darcy fixture (uniform eps 0.5, coefDarcy 2.0 LU, axial body force 1e-5 LU,
    nu_lu 0.05, periodic z faces, frozen pore-gas temperature) on two grids whose
    ``dt/dx^2`` differ by 250x, once under the constant-viscosity model and once
    under Sutherland, and prints the cross-grid ratios of both.

Callers:
    manual; the reading is quoted in
    ```` and registered as AGENTS
    A42, and the differential form of the assertion is gated by
    ``tests/axisym/test_ax_mu_of_temperature.py::
    test_mu_conversion_is_model_invariant_across_grids``.

Measured here on (this file reproduces it in one run):

    model=constant    flux A/B = 0.869873   umax A/B = 0.987564
                      rho_mean: A 0.981934   B 0.999780      visco equal (0.05)
    model=sutherland  flux A/B = 0.869750   umax A/B = 0.987763
                      rho_mean: A 0.981934   B 0.999780

Same nu_lu, same lattice geometry (r_lu = i+0.5), same LU force and LU Darcy
coefficient -- so a scale-invariant formulation would give 1.000000.  The gap is
**model-independent to four digits**, which is what separates it from the mu(T)
wiring: the new Sutherland accessor cannot be blamed for a difference the constant
model reproduces bit for bit.  It was found BY the new leg, not caused by it.

The density row is the sharpest clue: grid A loses 1.8 % of its mean density while
grid B loses 0.02 %, i.e. the leak scales with dt/dx^2 rather than with the lattice
state.  That is the same family as the recorded "geometric terms must use r/dx"
class, but the mechanism is NOT localized here -- this bench only establishes that
it exists, how big it is, and that the flow (not the scalar or the viscosity model)
carries it.
"""

from __future__ import annotations

import logging
import os
import sys

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

logging.disable(logging.CRITICAL)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

import LBM  # noqa: E402
from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import (  # noqa: E402
    BC_FLOW,
    COLLISION_MODEL,
    STREAMING_MODEL,
)

NR, NZ, STEPS = 14, 16, 200
NU = 0.05
TS = 170.0
T0 = 305.0
GRIDS = ((1.0, 1.0), (2e-3, 1e-3))


def run(dx, dt, sutherland):
    ti.init(arch=ti.cpu, offline_cache=True)
    s = LBM2DAxialSolver(Lx=float(NR), Ly=float(NZ), nz=NZ, dx=dx, dt=dt,
                         isPoro=True, isThermal=True,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    if sutherland:
        # As anchored so nu_lu lands on NU at T0 on THIS grid
        s.set_viscosity_sutherland(NU * (T0 + TS) / T0 ** 1.5 * dx ** 2 / dt, TS)
    else:
        s.set_viscosity(NU * dx ** 2 / dt)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.solid.fill(0.5)
    s.coefDarcy.fill(2.0)
    s.coefForchheimer.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 1e-5, 0.0])
    s.set_fluid_Trange([250.0, 2300.0])
    s.set_solid_Trange([250.0, 2300.0])
    s.set_fluid_thermal_diff(0.05)
    S = np.float32((T0 - 250.0) / 2050.0)
    s.TF_S.from_numpy(np.full((s.nr, s.nz), S, dtype=np.float32))
    s.TS_S.from_numpy(np.full((s.nr, s.nz), S, dtype=np.float32))
    s.init_simulation()
    # prescribed, frozen temperature: the two grids must see the same T
    s.TF_delay[None] = 1e12
    s.TS_delay[None] = 1e12
    # The anchor lives in a DIFFERENT place per arm, and asserting the wrong one
    # aborts the bench before it measures anything .
    #
    #   constant   -- `set_viscosity` stores the scalar, so `s.visco` IS the
    #                 cell value; the original assertion was correct here.
    #   sutherland -- `set_viscosity_sutherland` records the LAW (As, Ts) and
    #                 writes `viscosity_model`; `s.visco` deliberately keeps the
    #                 constructor default 1/6 (`_core.py:843`, and see the
    #                 `_sutherland_nu_range` docstring: the host gates must stop
    #                 treating `visco` as the cell value under mu(T)).  The cell
    #                 value is `_mu_lu` in `_flow.py:272-314`.  Read THAT.
    if sutherland:
        As, Ts = (float(x) for x in s.sutherland_coef)
        T_loc = float(s.TF_v_ref) + float(s.TF_S[NR // 2, NZ // 2]) * float(s.TF_v_scale)
        nu_lu = As * T_loc ** 1.5 / (T_loc + Ts) * float(s.dt) / float(s.dx) ** 2
        assert abs(T_loc - T0) < 1e-3, (
            f"the frozen pore-gas temperature is not T0: {T_loc} vs {T0}")
        assert abs(nu_lu - float(NU)) <= 1e-9, (
            f"the Sutherland anchor did not land: nu_lu(T={T_loc})={nu_lu} != {NU} "
            f"at dx={dx}, dt={dt} (scalar visco={float(s.visco)}, which under "
            f"SUTHERLAND is the constructor default, not the cell value)")
        rng = s._sutherland_nu_range()
        assert rng is not None and rng[0] <= float(NU) <= rng[1], (
            f"the declared fluid Trange does not bracket the anchor: "
            f"nu range {rng} vs NU={NU}")
    else:
        assert float(s.visco) == float(NU), (
            f"the anchor did not land: visco={float(s.visco)} != {NU} "
            f"at dx={dx}, dt={dt}")
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()[:, :, 1]
    w = 2.0 * np.pi * s.r_field.to_numpy()[:, None]
    out = {"umax": float(np.abs(v).max()),
           "u_flux": float((v * w).sum() / w.sum()),
           "rho_mean": float(s.rho.to_numpy().mean()),
           "visco": float(s.visco)}
    del s
    return out


def main() -> int:
    print(f"LBM.__file__ = {LBM.__file__}")
    print(f"== lattice-scale invariance, same nu_lu={NU}, same LU force/drag, "
          f"{STEPS} steps ==")
    ratios = {}
    for sutherland in (False, True):
        a, b = run(*GRIDS[0], sutherland), run(*GRIDS[1], sutherland)
        key = "sutherland" if sutherland else "constant"
        ratios[key] = (a["u_flux"] / b["u_flux"], a["umax"] / b["umax"])
        print(f"  model={key}")
        for tag, d in (("A dx=dt=1", a), ("B dx=2e-3 dt=1e-3", b)):
            print(f"     {tag:16s} " + "  ".join(f"{k}={v:.6e}" for k, v in d.items()))
        print(f"     A/B flux = {ratios[key][0]:.6f}   A/B umax = {ratios[key][1]:.6f}")
    spread = abs(ratios["constant"][0] - ratios["sutherland"][0])
    print("-- verdict --")
    print(f"  flux gap across grids: constant {ratios['constant'][0]:.6f}, "
          f"sutherland {ratios['sutherland'][0]:.6f} "
          f"(model-to-model spread {spread:.2e})")
    if abs(ratios["constant"][0] - 1.0) < 1e-3:
        print("  scale invariance HOLDS (nothing to register)")
        return 0
    print("  the flow is NOT lattice-scale invariant, and the mu(T) accessor is not "
          "the cause (the constant model reproduces the gap to "
          f"{spread:.1e}) -- registered as A42, mechanism not localized.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
