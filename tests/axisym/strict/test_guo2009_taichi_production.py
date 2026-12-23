"""Production Guo-2009 AB-BGK route against the NumPy oracle."""

import numpy as np
import pytest
import taichi as ti
from native_guo2009_axisym import initialize, macro_ghat, step

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL


def _solver(nr, nz, tau, acceleration):
    s = LBM2DAxialSolver(
        Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = tau / 3.0
    s.ext_f[None] = ti.Vector([acceleration[0], acceleration[1], 0.0])
    s.rho.fill(1.0)
    s.v_raw.fill(0.0)
    s.v.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)  # prevent the public step from reseeding
    return s


@pytest.mark.parametrize("tau", [0.75, 1.25])
def test_guo2009_taichi_matches_native_one_step(tau):
    nr, nz = 8, 8
    acceleration = (0.0, 2.0e-6)
    r, native0 = initialize(nr, nz, tau=tau, acceleration=acceleration)
    native1 = step(native0, r, tau=tau, acceleration=acceleration, wall_nees=True)

    s = _solver(nr, nz, tau, acceleration)
    np.testing.assert_allclose(s.G_comp.to_numpy(), native0, rtol=0.0, atol=2e-7)
    s.step()
    np.testing.assert_allclose(s.G_comp.to_numpy(), native1, rtol=0.0, atol=8e-7)
    rho_n, u_n = macro_ghat(native1, r, tau, acceleration)
    np.testing.assert_allclose(s.rho.to_numpy(), rho_n, rtol=0.0, atol=8e-7)
    np.testing.assert_allclose(s.v_raw.to_numpy()[..., :2], u_n, rtol=0.0, atol=8e-7)


def test_guo2009_source_uses_current_g_and_paper_tau():
    """Rong2010 Eq.(9) source: built from the CURRENT physical g (the
    g_hat-inverted Eq.39 variant was deleted on — this test referenced
    it and was red on develop ever since), and the relaxation enters ONLY as the
    PAPER ``sf = tau_paper + 0.5`` inside the geometric 1/r term.  Not the
    viscosity-compensated ``6*nu/rho``; ``geq`` itself is tau-free, so the
    two-tau ratio pins that exclusivity."""
    s = _solver(8, 8, 0.75, (0.0, 2.0e-6))
    u = ti.Vector([0.2, 0.03, 0.0])
    r, rho, k = 2.0, 1.0, 1
    out = ti.field(dtype=ti.f32, shape=2)

    @ti.kernel
    def evaluate():
        out[0] = s.flow._source(k, rho, u, r, 0.75, ti.Vector([0.0, 0.0, 0.0]))
        out[1] = s.flow._source(k, rho, u, r, 1.25, ti.Vector([0.0, 0.0, 0.0]))

    evaluate()

    def mirror(tau):
        sf = tau + 0.5
        at_r = (1.0 / 3.0) / r * (1.0 - 2.0 * sf * u[0] / r)   # dx=1 -> r_lu = r
        K = 3.0 * (1.0 - u[0]) * at_r                          # E9[1] = (1, 0)
        eu, uu = u[0], u[0] ** 2 + u[1] ** 2
        geq = r * (1.0 / 9.0) * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu)
        return K * geq

    got = out.to_numpy()
    np.testing.assert_allclose(got[0], mirror(0.75), rtol=0.0, atol=2e-6)
    np.testing.assert_allclose(got[1], mirror(1.25), rtol=0.0, atol=2e-6)
    predicted = ((1.0 - 2.0 * 1.75 * u[0] / r) / (1.0 - 2.0 * 1.25 * u[0] / r))
    assert abs(got[1] / got[0] - predicted) < 1e-6


def test_guo2009_static_state_remains_invariant():
    s = _solver(8, 8, 0.75, (0.0, 0.0))
    for _ in range(20):
        s.step()
    assert np.max(np.abs(s.rho.to_numpy() - 1.0)) < 2e-6
    assert np.max(np.abs(s.v_raw.to_numpy())) < 2e-6
