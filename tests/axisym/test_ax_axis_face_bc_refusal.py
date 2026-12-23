"""ax face-0 flow BC: a claim the distribution-carrying formats cannot honour.

Role:
    Gate for ``_io._check_axis_face_bc`` -- the load-time refusal added because
    the ax AB/AA paths ALWAYS solve face 0 as the geometric symmetry axis and
    silently ignore whatever ``bc[0]`` says.  Also pins the two deliberate
    carve-outs (the ``periodic`` constructor default, and SLBM) so a future
    editor cannot widen or narrow the guard by accident.

Callers:
    pytest (default lane; the stepping legs are cheap, 2 steps on an 8x8 grid).

THE MEASUREMENT BEHIND IT ( evidence in
```` Result 6):

    bc[0] = axis / wall / symmetric  ->  BIT-IDENTICAL strict-AB profile
    set_axis_bc("bb")                ->  the profile DOES change
                                         (max |diff| 2.461e-07)

so the live knob is ``set_axis_bc``, and a declared wall at the symmetry axis
is a silent lie.  Refusing it is the same pattern as the sibling guards
``_check_slbm_tau_floor`` and ``_check_bgk_omega_floor``.
"""

import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.constant import SLBM_NU_EFF_FLOOR
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

_NR, _NZ = 8, 8


def _solver(streaming=STREAMING_MODEL.AB, bc0=None, nu=0.02):
    s = LBM2DAxialSolver(Lx=float(_NR - 1), Ly=float(_NZ), nz=_NZ, dx=1.0,
                         dt=1.0, streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    if bc0 is not None:
        s.bc[0] = int(bc0)
    s.visco = nu
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    return s


def test_a_declared_wall_at_the_axis_is_refused():
    """The measured case: bc[0] = wall on AB is ignored, so it must refuse."""
    s = _solver(streaming=STREAMING_MODEL.AB, bc0=BC_FLOW.wall)
    with pytest.raises(ValueError, match="set_axis_bc"):
        s.step()
    # The refusal must fire BEFORE any kernel of that step runs, so the solver
    # is left with no half-applied state (same claim the sibling guards make).
    assert int(s.tLattice) == 0, "refusal happened after the step had begun"


def test_the_refusal_names_the_offending_value():
    """A loud error names what was set, not just that something was wrong."""
    s = _solver(streaming=STREAMING_MODEL.AB, bc0=BC_FLOW.inlet)
    with pytest.raises(ValueError, match="inlet"):
        s.step()


def test_the_axis_face_is_accepted():
    """Healthy leg: the correct value must keep working."""
    s = _solver(streaming=STREAMING_MODEL.AB, bc0=BC_FLOW.axis)
    s.step()
    s.step()
    assert int(s.tLattice) == 2


def test_the_periodic_default_is_not_refused():
    """Documented carve-out: `periodic` is the constructor default placeholder.

    Refusing it would demand boilerplate from every smoke test that builds an ax
    solver and steps it, while catching nothing real (no AB/AA test or config in
    the tree sets a non-axis, non-default face 0).
    """
    s = _solver(streaming=STREAMING_MODEL.AB, bc0=None)
    assert int(s.bc[0]) == int(BC_FLOW.periodic)  # the ctor default
    s.step()
    assert int(s.tLattice) == 1


def test_slbm_is_exempt_because_it_reads_the_field():
    """Documented carve-out: SLBM honours bc[0], so refusing would reject a
    configuration it genuinely acts on.  nu is set above the SLBM floor so this
    leg isolates the face-0 guard from the viscosity guard."""
    s = _solver(streaming=STREAMING_MODEL.SLBM, bc0=BC_FLOW.wall,
                nu=SLBM_NU_EFF_FLOOR * 1.1)
    s.step()
    assert int(s.tLattice) == 1


def test_the_advice_in_the_message_is_true():
    """Machine-check the fix the error message recommends.

    The message tells the user to call ``set_BC(0, BC_FLOW.symmetric)``; if that
    ever stopped mapping to ``axis`` the advice would send them into the same
    refusal, so the mapping is asserted here rather than trusted.  Zero kernels.
    """
    s = _solver(streaming=STREAMING_MODEL.AB, bc0=BC_FLOW.wall)
    s.set_BC(0, BC_FLOW.symmetric)
    assert int(s.bc[0]) == int(BC_FLOW.axis)
    s.step()
    assert int(s.tLattice) == 1
