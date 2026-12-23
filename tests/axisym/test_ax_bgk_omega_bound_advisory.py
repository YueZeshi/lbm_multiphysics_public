"""ax BGK: the derived omega bound must not be silent on the direct-API path.

Role:
    Gate for ``_io._advise_bgk_omega_bound`` and for the single-sourced
    condition (``_io._bgk_omega_bound``) that the refusal and the advisory share.
    Pins the deliberate asymmetry between the two entry points, so a future
    editor cannot quietly turn the advisory into a refusal (which would reject
    7 scalar/conduction fixtures) or drop it (which would restore the silence).

Callers:
    pytest.  Default lane; two of the legs step a small solver.

THE MEASUREMENT BEHIND IT :

    s.visco = 1.0e-5        -> stepped WITHOUT refusal (guard bypassed)
    s.set_viscosity(1.0e-5) -> refused by the guard

``_check_bgk_omega_floor`` runs from ``set_viscosity`` -- the config path.  A
DIRECT assignment bypasses it, and the kernel's ``ti.min(omega, OMEGA_BGK_MAX)``
backstop then silently runs a larger viscosity (3.33x at nu_lu = 1e-5, since the
derived floor is ``OMEGA_BGK_NU_FLOOR`` = 3.3333e-05).  All 7 sub-floor direct
assignments in the tree (2 tests, 4 experiment scripts, and
``common/_specie_base.py``) are scalar/conduction runs where a tiny flow
viscosity is a deliberate "the flow is irrelevant" idiom -- so the direct path
WARNS rather than refusing, and that choice is asserted here.
"""

import warnings

import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.constant import OMEGA_BGK_NU_FLOOR
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

_NR, _NZ = 8, 8


def _solver(streaming=STREAMING_MODEL.AB):
    s = LBM2DAxialSolver(Lx=float(_NR - 1), Ly=float(_NZ), nz=_NZ, dx=1.0,
                         dt=1.0, streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    return s


def test_direct_sub_floor_visco_warns_and_still_runs():
    """The bypass must be LOUD, but must not become a refusal.

    Refusing would reject the scalar/conduction fixtures that set a tiny flow
    viscosity on purpose (see the module docstring), so this leg asserts both
    halves: the warning fires, and the step completes.
    """
    s = _solver()
    s.visco = 1.0e-5  # direct assignment: bypasses set_viscosity's refusal
    with pytest.warns(RuntimeWarning, match="bypasses"):
        s.step()
    assert int(s.tLattice) == 1, "the advisory must not have blocked the run"


def test_a_healthy_direct_visco_is_silent():
    """No false alarm: an above-floor direct assignment says nothing."""
    s = _solver()
    s.visco = 0.01  # comfortably above OMEGA_BGK_NU_FLOOR
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s.step()
    noisy = [w for w in caught
             if issubclass(w.category, RuntimeWarning) and "ax BGK" in str(w.message)]
    assert not noisy, f"unexpected advisory on a healthy run: {[str(w.message) for w in noisy]}"


def test_the_setter_path_still_refuses():
    """The asymmetry is deliberate: same condition, different severity.

    The setter is the config path, where the declaration is explicit and a
    below-floor request is an error; the direct path is the low-level API used
    by scalar experiments, where it is a warning.
    """
    s = _solver()
    with pytest.raises(ValueError, match="OMEGA_BGK_NU_FLOOR"):
        s.set_viscosity(1.0e-5)


def test_the_shared_condition_is_single_sourced():
    """Both entry points must read ONE condition, with the right readings.

    Zero kernels.  Without this, the refusal and the advisory could drift apart
    and disagree about when the kernel's omega cap is doing the work.
    """
    s = _solver()
    s.visco = 1.0e-5
    binds, factor = s._bgk_omega_bound()
    assert binds is True
    assert factor == pytest.approx(OMEGA_BGK_NU_FLOOR / 1.0e-5, rel=1e-9)
    assert factor > 3.0, "at nu_lu = 1e-5 the cap inflates nu by ~3.33x"

    s.visco = OMEGA_BGK_NU_FLOOR          # exactly at the bound: no binding
    assert s._bgk_omega_bound() == (False, None)

    s.visco = 0.01
    assert s._bgk_omega_bound() == (False, None)

    # SLBM is excluded here because it has its own, much tighter floor.
    s_slbm = _solver(streaming=STREAMING_MODEL.SLBM)
    s_slbm.visco = 1.0e-5
    assert s_slbm._bgk_omega_bound() == (False, None)
