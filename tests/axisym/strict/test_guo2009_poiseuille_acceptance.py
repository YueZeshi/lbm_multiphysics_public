"""Strict Guo2009 acceptance: the repo Poiseuille case and the AA leg.

This file used to be `test_zhou2008_ab_bgk.py` and carried the dual-format
acceptance (plain-f Zhou 2008 vs Guo2009 on the repo case).  The plain format was
removed, so the suite is now strict-only; what survives is exactly
the part that still described a format we run:

  * the repo Poiseuille acceptance (nr=40, nz=20, nu=0.2, F=2e-5, 50k steps,
    R²>=0.9999, |umax err|<=1 %, |nu_eff/nu-1|<=0.5 %) — de-parametrised from
    `[zhou2008, guo2009]` to strict alone;
  * the AA streaming leg at the same acceptance point.

The plain legs that retired with the format: its default-off/contract matrix,
its one-step oracle against `native_zhou2008_axisym`, its static-invariance
leg, and the zhou2008 half of the dual-format comparison.  The plain kernel set
(`plain_feq` / `plain_force` / `plain_source` / `plain_macro_precompute` /
`init_flow_plain` / `ab_step_fluid_plain` / `ab_macro_from_G_plain`) is gone
from `_flow.py`; `set_plain_flow` remains only as a raising stub, which
`test_ax_format_hygiene.py::test_plain_flow_is_gone_and_says_so` pins.

The zhou2008 mass-drift reading (~4e-6) quoted in the gate below came from
carrying Zhou's continuity source Phi=-u_r/r; with one format the number that
still reproduces is guo2009's ~3e-5.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL


def _poiseuille_metrics(uz, rc, nr, force, nu):
    """Repo Poiseuille estimator: parabola apex umax, R_eff, nu_eff, R²."""
    design = np.column_stack([np.ones(nr), -(rc * rc)])
    (u_fit, curvature), *_ = np.linalg.lstsq(design, uz, rcond=None)
    u_pred = design @ np.array([u_fit, curvature])
    ss_res = ((uz - u_pred) ** 2).sum()
    ss_tot = ((uz - uz.mean()) ** 2).sum()
    r_eff = np.sqrt(u_fit / curvature)
    return {
        "umax": float(u_fit),
        "umax_ana": force * nr * nr / (4.0 * nu),
        "r_eff": float(r_eff),
        "nu_eff": float(force / (4.0 * curvature)),
        "r2": float(1.0 - ss_res / ss_tot),
    }


@pytest.mark.slow
def test_strict_poiseuille_acceptance():
    """Repo case (nr=40, nz=20, nu=0.2, F=2e-5): strict passes acceptance.

    Measured: umax -9.3e-5, R² 0.9999999978, nu_eff +4.6e-4, f32 mass drift
    ~3e-5 (volumetric /r bookkeeping; the f64 oracle is 1.5e-12).
    """
    nr, nz = 40, 20
    nu, force = 0.2, 2e-5
    steps = 50000

    s = LBM2DAxialSolver(
        Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = nu
    s.ext_f[None] = ti.Vector([0.0, force, 0.0])
    s.rho.fill(1.0)
    s.v_raw.fill(0.0)
    s.v.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    for _ in range(steps):
        s.step()

    uz = s.v.to_numpy()[:, 1:-1, 1].mean(axis=1)
    rc = np.arange(nr, dtype=float) + 0.5
    m = _poiseuille_metrics(uz, rc, nr, force, nu)
    assert m["r2"] >= 0.9999, f"strict: profile R² {m['r2']:.8f}"
    umax_rel_err = (m["umax"] - m["umax_ana"]) / m["umax_ana"]
    assert abs(umax_rel_err) <= 0.01, f"strict: umax err {umax_rel_err:+.3e}"
    nu_rel_err = m["nu_eff"] / nu - 1.0
    assert abs(nu_rel_err) <= 0.005, f"strict: nu_eff err {nu_rel_err:+.3e}"
    mass_drift = abs(s.rho.to_numpy().sum() - nr * nz) / (nr * nz)
    assert mass_drift < 1e-4, f"strict: mass drift {mass_drift:.2e}"


@pytest.mark.slow
@pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")
def test_aa_streaming_poiseuille_acceptance():
    """AA single-buffer strict Guo2009 BGK at the repo acceptance point.

    Same fixture/gates as the AB leg, for the AA streaming leg (stamp round). Measured: umax err +4.1e-4, R² 0.9999999974, mass drift
    4.9e-5 — the documented single-buffer amplitude offset (CONTRIBUTING.md AA
    section) is only ~4e-4 at this working point (tau_paper=0.6), well
    inside the 1% umax gate.
    """
    nr, nz = 40, 20
    nu, force = 0.2, 2e-5
    steps = 50000

    s = LBM2DAxialSolver(
        Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
        streaming_model=STREAMING_MODEL.AA, collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = nu
    s.ext_f[None] = ti.Vector([0.0, force, 0.0])
    s.rho.fill(1.0)
    s.v_raw.fill(0.0)
    s.v.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    for _ in range(steps):
        s.step()

    uz = s.v.to_numpy()[:, 1:-1, 1].mean(axis=1)
    rc = np.arange(nr, dtype=float) + 0.5
    m = _poiseuille_metrics(uz, rc, nr, force, nu)
    assert m["r2"] >= 0.9999, f"AA strict: profile R² {m['r2']:.8f}"
    umax_rel_err = (m["umax"] - m["umax_ana"]) / m["umax_ana"]
    assert abs(umax_rel_err) <= 0.01, f"AA strict: umax err {umax_rel_err:+.3e}"
    nu_rel_err = m["nu_eff"] / nu - 1.0
    assert abs(nu_rel_err) <= 0.005, f"AA strict: nu_eff err {nu_rel_err:+.3e}"
    mass_drift = abs(s.rho.to_numpy().sum() - nr * nz) / (nr * nz)
    assert mass_drift < 1e-4, f"AA strict: mass drift {mass_drift:.2e}"
