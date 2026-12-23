"""ax SLBM+BGK accuracy: a live marker for a lane that is NOT yet correct.

Role:
    Executable status marker for the ax SLBM+BGK channel.  The channel runs and
    is finite, but on the shared Poiseuille fixture it is an order of magnitude
    less accurate than AB, and the reason is a missing cylindrical radial weight
    that has to be derived.  This module turns that from prose into a reading
    that fires the day it is fixed.

Callers:
    pytest.  Slow lane only (it builds two ax solvers).

THE MEASURED STATE ( evidence in
````):

* the shared Poiseuille fixture gives SLBM/AB shape-error ratios of
  8.4x / 13.6x / 18.8x at n = 8/12/16 (nu = 0.20167);
* the ratio is interior-distributed (trimming boundary rows does not collapse
  it) and moves < 2 % between f32 and f64, so it is a scheme error;
* ``LBM_ax/_slbm.py`` documented a cylindrical r-ratio that no executable line
  implements (AST-verified); knocking the documented formula in AS WRITTEN
  diverges (NaN at n=8, fit amplitude 655 at n=12), so the correct form must be
  derived rather than copied from the old docstring.

WHY xfail(strict=True) RATHER THAN skip:
    A skip has no retirement trigger, so the park outlives its reason.  A strict
    xfail RUNS the leg every time and turns the suite RED (XPASS) the moment the
    derived weight lands and the ratio drops under the ceiling -- which is
    exactly when a human must re-adjudicate and un-park this lane.  Same
    mechanism the AA lane uses for its parked tau=1.25 legs.

WHAT THIS GATE DOES *NOT* CLAIM: it cannot see a *worsening* (a strict xfail
absorbs any failure, not only "still bad").  That is the accepted cost of the
parking mechanism; the ratio's current value is recorded in the docstring above
so a large change is at least visible in review.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.constant import SLBM_NU_EFF_FLOOR
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

_NU = SLBM_NU_EFF_FLOOR * 1.1
_N = 16
_STEPS = 4000
# "not an order of magnitude worse" -- a deliberately weak ceiling: the point is
# to detect the lane becoming CORRECT, not to tune the current failure.
_RATIO_CEILING = 3.0


def _shape_error(streaming, n=_N, nu=_NU, steps=_STEPS):
    """Amplitude-removed L2 shape error of the ax Poiseuille profile.

    Same fixture as the evidence report: axis at i=0, halfway wall at R = n*dx,
    z-periodic, body force a = 2e-4/n**2 (analytic amplitude 5e-5/nu).
    """
    accel = 2e-4 / n**2
    s = LBM2DAxialSolver(Lx=float(n - 1), Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = nu
    s.ext_f[None] = ti.Vector([0.0, accel, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    if streaming != STREAMING_MODEL.SLBM:
        s.flow.init_flow_strict()
        s.set_time_lattice(1.0)
    for _ in range(steps):
        s.step()
    r = np.arange(n, dtype=float) + 0.5
    profile = s.v_raw.to_numpy()[:, 1:-1, 1].mean(1)
    exact = (1.0 - (r / n) ** 2) * (accel * n**2 / (4.0 * nu))
    amp = float(np.sum(r * profile * exact) / np.sum(r * exact**2))
    return float(np.sqrt(np.sum(r * (profile - amp * exact) ** 2)
                         / np.sum(r * exact**2)))


def _ratio_within_ceiling(slbm_err, ab_err, ceiling=_RATIO_CEILING):
    """The criterion, isolated from the solver so it can be probed both ways."""
    if not (np.isfinite(slbm_err) and np.isfinite(ab_err)) or ab_err <= 0:
        return False
    return slbm_err / ab_err <= ceiling


@pytest.mark.xfail(strict=True, reason=(
    "PARKED 2026-10-07, measured: ax SLBM+BGK is 8.4x-18.8x LESS accurate than "
    "AB on the shared Poiseuille fixture (n=8/12/16, nu=0.20167).  Cause is "
    "localised: LBM_ax/_slbm.py documents a cylindrical radial weight "
    "(r_nb/r_local) that NO executable line implements -- its update is the "
    "Cartesian eff_rho = (1-omega)*rho_nb + omega*rho_local -- and knocking the "
    "documented formula in as written DIVERGES (NaN at n=8, fit amplitude 655 at "
    "n=12).  So the cylindrical form has to be DERIVED; it is registered "
    "research, not a missing edit.  This leg exists so the suite goes RED the "
    "moment that derivation lands and the ratio drops under the ceiling, "
    "instead of the lane staying quietly parked.  See "
    "tests/docs/experiments/slbm_lattice_control_2026-10-07.md (Results 3, 7, 8). "
    "Do NOT relax the ceiling to make this leg green."))
def test_slbm_shape_error_is_not_an_order_of_magnitude_worse_than_ab():
    ab_err = _shape_error(STREAMING_MODEL.AB)
    slbm_err = _shape_error(STREAMING_MODEL.SLBM)
    ratio = slbm_err / ab_err if ab_err > 0 else float("inf")
    assert _ratio_within_ceiling(slbm_err, ab_err), (
        f"ax SLBM/AB shape-error ratio = {ratio:.2f} (SLBM {slbm_err:.4e}, "
        f"AB {ab_err:.4e}) exceeds the {_RATIO_CEILING}x ceiling. Measured "
        "8.4x/13.6x/18.8x at n=8/12/16 -- if CYLINDRICAL_RADIAL_WEIGHT has "
        "landed, this XPASSes and the lane should be un-parked.")


def test_the_criterion_has_two_way_teeth():
    """Zero-JIT probe: the criterion must accept a good ratio AND reject a bad one.

    Without this, an inverted or always-true comparison would keep the xfail
    leg permanently 'as expected' and the marker would mean nothing.
    """
    assert _ratio_within_ceiling(1.0e-3, 1.0e-3) is True          # 1.0x: accept
    assert _ratio_within_ceiling(3.0e-3, 1.0e-3) is True          # 3.0x: at the ceiling
    assert _ratio_within_ceiling(3.1e-3, 1.0e-3) is False         # 3.1x: reject
    assert _ratio_within_ceiling(5.7e-2, 3.2e-3) is False         # the real reading
    # NaN/invalid input must reject, not silently pass: the SLBM lane's
    # tau=1.25 relative returns NaN, and a NaN comparison is always False,
    # which would otherwise make an xfail leg "fail as expected" forever.
    assert _ratio_within_ceiling(float("nan"), 1.0e-3) is False
    assert _ratio_within_ceiling(1.0e-3, 0.0) is False
