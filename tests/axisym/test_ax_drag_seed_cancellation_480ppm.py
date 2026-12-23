"""ax density arm: ``_drag_seed_compensation`` cancels the axis geometric term to 480 ppm.

Role:   Pins the measurement of
        ```` 8.9 / 8.19:

        * the density arm's axis-row geometric driver is
          ``at_static = (1/3)/r_lu`` (``= 2 s``, ``s = dx/(6 r)``);
        * ``_drag_seed_compensation`` feeds the drag with the DERIVED physical
          velocity ``v_phys = ((v[0] + s)*f_rec, ...)``, so at the static state
          (``v = 0``) it produces ``a_r = -beta*s*f_rec/(1 + beta*f_rec/2)``,
          which cancels the geometric constant down to

              ``at_r / at_static = 1/(1 + beta*f_rec/2)``   (measured 4.78e-4)

        That 480 ppm residual is why ``at_static`` was NEVER the source of the
        pressure arm's ``+1/3 Theta`` defect: the density arm is protected by
        the seed lane, the split arm was not (report 8.19 (a)-(c)).

        This gate was promised by report 8.14 ("③ kernel guard") under the name
        ``test_density_arm_seed_cancellation_residual_stays_under_1e3`` but had
        never been landed on disk (Lead (c)).  The name is fixed here
        to the quantity it actually measures so it can be grepped.

Callers: ``pytest -m "not slow"`` (fast lane; three ax solver builds, no stepping).

Both drag integrators are pinned explicitly (R64 -- never rely on a default
that moved): the 480 ppm figure belongs to the ALGEBRAIC closure, and the
high-Darcy lane arms the EXACT-exchange closure instead, whose seed shift gives
``a_r = -(1-exp(-beta*f))*s``, i.e. exactly ``-s`` for this beta (measured
ratio 0.5 = ``at_static/2``, no residual cancellation).  Reporting only one of
them would silently describe the other lane after any default flip.

Why it has teeth (R62):
    * the criteria are computed, not hard-coded: ``beta = eps*nu_lu*Dc_lu`` and
      ``f_rec = r_lu/(r_lu + tau_paper/3)`` are read back from the solver, and
      the algebraic leg's ratio must match ``1/(1 + beta*f_rec/2)`` to 1e-2
      relative -- a kernel that drops the ``s`` shift, drops ``f_rec``, or uses
      ``tau+1/2`` instead of ``tau_paper`` moves the residual by orders of
      magnitude;
    * the seed-back leg (``_drag_seed_compensation = False``) must give
      ``at_r/at_static = 1`` (nothing cancels), so the gate is red on the
      pre-A22 behaviour and on any rewrite that drops the lane.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

# --- G4/H1 fixture (same work point as scripts/experiments/ax_pressure_g4_static.py)
NR, NZ = 6, 41
DX, DT = 1.0e-3, 2.5e-3
RHO_PHYS = 0.3882
MU_DYN = 4.15e-5                  # Pa*s (dynamic)
NU_PHYS = MU_DYN / RHO_PHYS       # m^2/s (kinematic)
POROSITY = 0.4                    # eps = 1 - solid
DARCY_HIGH = 6.0e10               # m^-2, Zuk Table D_c
P0, R_GAS, T_REF = 101325.0, 296.9443, 879.0

NU_LU = NU_PHYS * DT / DX ** 2    # 0.267258 (nu in dx^2/dt)
DARCY_LU = DARCY_HIGH * DX ** 2   # 6e4 (D_lu, see arm_darcy_high_lane)
CARRIER = 4811.0                  # pressure carrier; the density arm divides by rho


def _solver(seed_compensation, exact_integrator):
    """One fresh porous ax solver; ``ti.static`` lanes are baked per solver."""
    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1) * DX, Ly=float(NZ) * DX, nz=NZ, dx=DX, dt=DT,
        isPoro=True, isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    s.set_viscosity(NU_PHYS)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.drho.fill(0.0)
    s.solid.fill(1.0 - POROSITY)
    s.coefForchheimer.fill(0.0)
    s.set_fluid_Trange([T_REF, T_REF + 1700.0])
    s.set_solid_Trange([T_REF, T_REF + 1700.0])
    s.init_field(s.TF_S, 0.0)
    s.init_field(s.TS_S, 0.0)
    # ``set_poro_Darcy_high`` arms the high-Darcy lane, i.e. BOTH the seed
    # compensation and the exact-exchange integrator; each leg below then pins
    # the integrator it is about (R64).
    s.set_poro_Darcy_high(np.full(s.solid.shape, 1.0, dtype=np.float32), DARCY_HIGH)
    s.set_gas_state(P0, R_GAS, T_REF)
    s.set_drag_seed_compensation(bool(seed_compensation))
    s.set_drag_exact_integrator(bool(exact_integrator))
    return s


def _work_point(s):
    """Fixture quantities read back from the solver (nothing hard-coded but the grid)."""
    j = NZ // 2
    eps = 1.0 - float(s.solid[0, j])
    nu_lu = float(s.visco)                       # set_viscosity stores nu_lu = nu*dt/dx^2
    dc_lu = float(s.coefDarcy[0, j])             # set_poro_Darcy_high stores D_lu = Dc*dx^2
    r_lu = float(s.r_field[0]) / DX              # cell-centred axis row: r_0 = dx/2
    tau_paper = 3.0 * nu_lu                      # what _macro_local passes to _acceleration
    f_rec = r_lu / (r_lu + tau_paper / 3.0)      # _radial_recon
    s_shift = DX / (6.0 * float(s.r_field[0]))   # _radial_recon: s = dx/(6 r)
    return {
        "j": j, "eps": eps, "nu_lu": nu_lu, "dc_lu": dc_lu,
        "beta": eps * nu_lu * dc_lu, "r_lu": r_lu, "tau_paper": tau_paper,
        "f_rec": f_rec, "s": s_shift, "at_static": (1.0 / 3.0) / r_lu,
        "r_phys": float(s.r_field[0]),
    }


def _axis_driver(s, tau_paper):
    """``at_r`` of the density arm's axis row at the static state, plus ``a_r``.

    ``at_r = acceleration[0] + (1/3)/r_lu`` is the quantity ``_source`` consumes;
    it is recovered from the source's first moment ``sum(e_r*S) = r*rho*at_r``
    (density arm), so the probe reads the same arithmetic the kernel runs.
    """
    out = ti.field(dtype=ti.f32, shape=10)
    r_phys = float(s.r_field[0])
    j_mid = NZ // 2

    @ti.kernel
    def evaluate():
        u0 = ti.Vector([0.0, 0.0, 0.0])
        a, _ = s.flow._acceleration(0, j_mid, u0, CARRIER, tau_paper)
        for q in ti.static(range(9)):
            out[q] = s.flow._source(q, CARRIER, u0, r_phys, tau_paper, a)
        out[9] = a[0]

    evaluate()
    values = out.to_numpy().astype(np.float64)
    e_r = s.e9.to_numpy()[:, 0].astype(np.float64)
    at_r = float(np.dot(e_r, values[:9])) / (r_phys * CARRIER)
    return at_r, float(values[9])


def test_ax_drag_seed_cancellation_480ppm_algebraic_leg():
    """Algebraic closure + seed lane: ``at_r/at_static = 1/(1 + beta*f_rec/2)`` = 4.78e-4."""
    s = _solver(seed_compensation=True, exact_integrator=False)
    lanes = (s.flow.LBM._drag_seed_compensation, s.flow.LBM._drag_exact_expint)
    assert lanes == (True, False), "lanes not pinned: %r" % (lanes,)
    wp = _work_point(s)
    at_r, a_r = _axis_driver(s, wp["tau_paper"])
    expected = 1.0 / (1.0 + wp["beta"] * wp["f_rec"] / 2.0)
    got = at_r / wp["at_static"]
    print("480ppm algebraic: r_lu=%.3f tau_paper=%.6f f_rec=%.6f beta=%.3f "
          "s=%.4e a_r=%.6e at_r=%.6e at_r/at_static=%.6e (expected %.6e, rel %.1e)"
          % (wp["r_lu"], wp["tau_paper"], wp["f_rec"], wp["beta"], wp["s"],
             a_r, at_r, got, expected, abs(got - expected) / expected))
    # The probe must have read a REAL cancellation, not zeros (R62).
    assert wp["beta"] > 1.0e3 and wp["at_static"] > 1.0e-3
    assert abs(a_r) > 1.0e-2, a_r                  # the drag really acts
    assert got < 1.0e-3, got                       # the 480 ppm claim
    assert abs(got - expected) / expected < 1.0e-2, (got, expected)


def test_ax_drag_seed_cancellation_exact_leg_leaves_half_of_at_static():
    """Exact-exchange closure: the seed shift alone survives -- ``a_r = -s``, ratio 0.5."""
    s = _solver(seed_compensation=True, exact_integrator=True)
    lanes = (s.flow.LBM._drag_seed_compensation, s.flow.LBM._drag_exact_expint)
    assert lanes == (True, True), "lanes not pinned: %r" % (lanes,)
    wp = _work_point(s)
    at_r, a_r = _axis_driver(s, wp["tau_paper"])
    expected_a_r = -(1.0 - np.exp(-wp["beta"] * wp["f_rec"])) * wp["s"]
    got = at_r / wp["at_static"]
    print("480ppm exact: a_r=%.6e (expected %.6e) at_r/at_static=%.6f"
          % (a_r, expected_a_r, got))
    assert a_r == pytest.approx(expected_a_r, rel=1.0e-6), (a_r, expected_a_r)
    assert got == pytest.approx(0.5, abs=1.0e-6), got


def test_ax_drag_seed_cancellation_is_the_lane_not_a_coincidence():
    """Seed-back: with both lanes off nothing cancels -- ``at_r/at_static`` = 1."""
    s = _solver(seed_compensation=False, exact_integrator=False)
    lanes = (s.flow.LBM._drag_seed_compensation, s.flow.LBM._drag_exact_expint)
    assert lanes == (False, False), "lanes not pinned: %r" % (lanes,)
    wp = _work_point(s)
    at_r, a_r = _axis_driver(s, wp["tau_paper"])
    got = at_r / wp["at_static"]
    print("480ppm seed-back: a_r=%.6e at_r/at_static=%.6f (both lanes off)"
          % (a_r, got))
    assert abs(a_r) < 1.0e-6, a_r                   # no drag acceleration at all
    assert got > 0.99, got                          # the geometric constant stands alone
