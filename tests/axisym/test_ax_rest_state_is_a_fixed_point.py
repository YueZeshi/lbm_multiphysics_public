"""ax strict: a uniform rest state must stay at rest -- and the seed pair must stay matched.

Role:
    Canary for the two structural facts that the high-nu investigation
    established, so neither can rot silently:

    1. a uniform rest state (rho = 1, u = 0, no force) is a fixed point of the ax
       strict scheme -- to the rounding level, not merely approximately;
    2. the initialiser's transformed radial velocity is the source's half-step
       stamp, ``u0r = -1/(6 r_lu)``, which the forward map's ``+1/(6 r_lu)`` seed
       then cancels.  Those two are a MATCHED PAIR by construction.

Callers:
    pytest (default lane; three small solvers, 200 steps at most).

WHY THESE ARE WORTH A GATE
    The pair (2) is what makes (1) true, and (1) is what keeps the ax strict
    axis mode from being seeded.  Breaking either -- a change to the seed, to the
    source's geometric term, or to the initialiser's stamp -- reintroduces an
    O(1) rest-state perturbation, which the scheme does not damp.  The gates below
    are cheap and catch that immediately.

TOLERANCE PROVENANCE (not a tuned number)
    ``_REST_TOL`` is a gross-leak tripwire, not a claim that the measured level is
    acceptable.  Measured: max|u_r| = 1.51e-10 (f64) and 5.59e-9 (f32)
    after one step at nu = 0.2, and ~1e-10..1e-8 after 200 steps.  ``_REST_TOL``
    = 1e-6 therefore sits ~180x above the worst measured value while still being
    four orders below the O(1) scale a broken cancellation would produce.  The
    residual itself is ROUNDING-driven (it changes by ~35x and flips sign between
    f32 and f64), so a tight, precision-agnostic bound is not available -- and
    pinning one would be exactly the kind of underived margin this branch removes.
    See  sections 11-16.
"""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.constant import EPS
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

# D2Q9 order used by the ax kernels (see _flow.py's own banner).
_E9 = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1),
                (1, 1), (-1, 1), (-1, -1), (1, -1)], dtype=float)

_REST_TOL = 1e-6
_N = 16


def _rest_solver(nu):
    """Axis+wall+periodic z, no force, uniform rest state, strict AB."""
    s = LBM2DAxialSolver(Lx=float(_N - 1), Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = nu
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def _read_G(s):
    g = np.asarray(s.G_comp.to_numpy())
    return g[:, :, 0, :] if g.ndim == 4 else g


def _transformed_ur(s, i, j=0):
    """u0r = sum_k e9[k][0]*G[k] / (r*rho) -- the forward map's radial input."""
    g = _read_G(s)[i, j]
    r = float(s.r_field[i]) / s.dx
    rho = float(np.sum(g)) / r
    return float(np.dot(_E9[:, 0], g)) / (r * rho)


def test_uniform_rest_state_stays_at_rest():
    """A rest state must not seed the axis mode.

    200 steps at nu = 0.2, where the axis mode's net rate is ~1e-5/step, so any
    failure here is a rest-state defect rather than the known marginal growth.
    """
    s = _rest_solver(0.2)
    for _ in range(200):
        s.step()
    ur = s.v_raw.to_numpy()[:, :, 0]
    uz = s.v_raw.to_numpy()[:, :, 1]
    rho = s.rho.to_numpy()
    assert np.all(np.isfinite(ur)) and np.all(np.isfinite(rho))
    assert float(np.max(np.abs(ur))) < _REST_TOL, (
        f"rest state seeded a radial velocity: max|u_r| = "
        f"{float(np.max(np.abs(ur))):.3e} >= {_REST_TOL:.0e}")
    assert float(np.max(np.abs(uz))) < _REST_TOL, (
        f"rest state seeded an axial velocity: max|u_z| = "
        f"{float(np.max(np.abs(uz))):.3e}")
    assert float(np.max(np.abs(rho - 1.0))) < _REST_TOL, (
        f"rest state drifted in density: max|rho-1| = "
        f"{float(np.max(np.abs(rho - 1.0))):.3e}")


def test_the_initialiser_writes_the_source_half_step_stamp():
    """The seed pair's other half: u0r = -1/(6 r_lu) at EVERY row.

    This is the source's geometric term stamped at half weight (a full-weight
    stamp would give +1/(3 r_lu)); the forward map's +1/(6 r_lu) seed cancels it.
    Measured by zeroing the source, which makes this exactly 0 -- so
    the value is the stamp and not an explicit seed inverse.  Zero kernels.
    """
    s = _rest_solver(0.2)
    for i in range(_N):
        r_lu = float(s.r_field[i]) / s.dx
        expected = -1.0 / (6.0 * r_lu)
        got = _transformed_ur(s, i)
        # RELATIVE tolerance: the suite's conftest initialises Taichi in f32, so
        # a stamp of -1/3 carries ~3.6e-8 of representation error (measured).
        # 1e-6 relative is ~10x that while still pinning the structure tightly.
        assert abs(got - expected) < 1e-6 * abs(expected), (
            f"row {i}: u0r = {got:.12e}, expected the half-step stamp "
            f"{expected:.12e} (relative error "
            f"{abs(got - expected) / abs(expected):.3e})")


def test_the_canary_is_not_vacuous():
    """The residual must be REAL (above EPS), or the gate guards nothing.

    The rest-state residual is rounding-driven and ~1e-10..1e-9; if it ever
    measured below EPS = 1e-12 the cancellation would have become exact and this
    module's premise would need re-deriving -- which is a fact worth failing on
    rather than silently passing.
    """
    s = _rest_solver(0.2)
    before = _transformed_ur(s, 0)
    s.step()
    drift = abs(_transformed_ur(s, 0) - before)
    assert drift > EPS, (
        f"one-step transformed-velocity drift {drift:.3e} is at or below EPS "
        f"({EPS:.0e}); either the cancellation became exact (re-derive this "
        "module) or the instrument stopped reading the field")
