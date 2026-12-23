"""Gate for the ``app._log_drag_lane`` host-scalar crash on 2D/3D.

Why this gate exists
---------------------
On the porous drag advisory crashed every 2D/3D config that declared
``initialCondition.solid.porousModel: darcy|darcy-high``::

    TypeError: float() argument must be a string or a real number, not 'ScalarField'

because the planar formats keep ``self.visco`` as a Taichi 0-d field
(``src/LBM/LBM2D/_core.py``, ``src/LBM/LBM3D/_core.py``) while the advisory
called ``float(nu)``; the ax format keeps a plain float
(``src/LBM/LBM_ax/_io.py``), so only 2D/3D broke -- and the break was at LOAD
time, i.e. every such config was unrunnable.  ``app._host_scalar`` now unwraps
the field (plain float first, then ``value[None]``).

What it pins
------------
* the advisory runs for a 0-d-field ``visco`` (the 2D/3D shape) and does not raise;
* the raw ``float(field)`` really does raise in this fixture -- **teeth**: without
  that leg the gate would go green on a fixture that never reproduced the crash;
* the effective-lane line is still emitted, and the high-darcy warning fires with
  the format-aware remedy: the decoupled format (``basic.pressureEvolution``)
  must NOT point at ``basic.pyroVolumeProjection``, which is mutually exclusive
  with it (``LBM_ax/_pressure.py::set_pressure_evolution`` raises).

Fast lane: no solver is constructed -- the advisory only reads host-side
attributes, so the fixture is a stand-in with the same shape as the 2D/3D one.
"""

import logging

import pytest
import taichi as ti

from LBM import app


class _PlanarLikeSolver:
    """Host-side stand-in for a 2D/3D solver: ``visco`` is a Taichi 0-d field."""

    def __init__(self, nu_lu: float, dx: float, dt: float) -> None:
        self.visco = ti.field(float, shape=())
        self.visco[None] = nu_lu
        self.dx = dx
        self.dt = dt
        self.poro_model = 1
        self._drag_seed_compensation = False
        self._drag_exact_expint = False
        self._pres_on = False


@pytest.fixture(scope="module")
def _ti_runtime():
    """Probe the SESSION Taichi runtime; never create one and never reset one.

    WHY: this fixture used to ``ti.init()`` and then ``ti.reset()``
    at teardown.  ``ti.reset()`` kills the SESSION runtime that
    ``tests/conftest.py::init_taichi`` created (``_ensure_ti()`` ->
    ``tests/harness.py::init_taichi`` = ``ti.init(arch=ti.cpu,
    cpu_max_num_threads=1)``), while ``conftest._ti_initialized`` stays True -- so
    every LATER module in the same pytest process dies at ``ti.field()`` with
    ``TaichiRuntimeError: Cannont create field, maybe you forgot to call
    ti.init() first?`` (taichi 1.7.4 ``lang/impl.py:663``; ``ti.reset()``
    finalises the program and leaves ``get_runtime().prog is None``).

    Measured on this tree ( commit e844cda6, taichi 1.7.4)::

        pytest tests/core/test_darcy_drag_lane_host_scalar.py tests/core/test_eq.py -q
            => 5 failed, 4 passed   (all five failures are legs of tests/core/test_eq.py)
        pytest tests/core/test_eq.py -q
            => 5 passed

    ``make test-fast`` runs the whole ``tests/`` tree in ONE process, so it hits
    the collision; the serialized runner (one process per module) hides it.
    Hence: assert the session runtime is alive, and leave it exactly as found.
    """
    runtime = ti.lang.impl.get_runtime()
    assert runtime is not None and runtime.prog is not None, (
        "the session Taichi runtime is gone: tests/conftest.py::init_taichi "
        "must have run before this module (do NOT ti.init()/ti.reset() here)"
    )
    yield runtime


def test_the_fixture_really_is_the_2d_3d_shape(_ti_runtime):
    """Teeth: the plain ``float(field)`` the advisory used to call must raise."""
    solver = _PlanarLikeSolver(nu_lu=0.075, dx=1.0e-3, dt=5.0e-3)
    with pytest.raises(TypeError):
        float(solver.visco)


def test_advisory_survives_a_zero_d_field_visco(_ti_runtime, caplog):
    """The 2D/3D shape must not raise: this is the load-time crash."""
    solver = _PlanarLikeSolver(nu_lu=0.075, dx=1.0e-3, dt=5.0e-3)
    with caplog.at_level(logging.INFO, logger="lbm.test"):
        app._log_drag_lane(solver, logging.getLogger("lbm.test"), "darcy", 6.0e10)
    text = caplog.text
    assert "drag lane (effective after arming)" in text
    assert "porousModel=darcy" in text
    # beta_upper = nu_lu * darcy * dx^2 = 0.075 * 6e10 * 1e-6 = 4500 > 2 -> warns
    assert "drag rate beta" in text
    # the eps clause: the kernel's rate is eps * beta_upper, not beta_upper
    assert "open-porosity factor eps" in text


def test_decoupled_format_remedy_never_points_at_the_projection(_ti_runtime, caplog):
    """Under ``pressureEvolution`` the remedy must not name pyroVolumeProjection."""
    solver = _PlanarLikeSolver(nu_lu=0.075, dx=1.0e-3, dt=5.0e-3)
    solver._pres_on = True
    with caplog.at_level(logging.INFO, logger="lbm.test"):
        app._log_drag_lane(solver, logging.getLogger("lbm.test"), "darcy-high", 6.0e10)
    text = caplog.text
    assert "pressure-density decoupled format" in text
    assert "basic.pyroVolumeProjection is NOT an option here" in text
    # the measured envelope of the decoupled format, not the one
    assert "600 s" in text
    assert "rho_lattice" in text


def test_plain_format_keeps_the_legacy_remedy(_ti_runtime, caplog):
    """Without the decoupled format the remedy stays."""
    solver = _PlanarLikeSolver(nu_lu=0.075, dx=1.0e-3, dt=5.0e-3)
    with caplog.at_level(logging.INFO, logger="lbm.test"):
        app._log_drag_lane(solver, logging.getLogger("lbm.test"), "darcy", 6.0e10)
    text = caplog.text
    assert "basic.pyroVolumeProjection is enabled" in text
    assert "ax_T736_darcy_high_sweep_2026-10-19.md" in text


def test_implicit_2d_3d_lane_does_not_warn_about_the_beta_ceiling(_ti_runtime, caplog):
    """The 2.0 ceiling bounds the EXPLICIT lane only.

    ``poro_model == DARCY_HIGH`` on 2D/3D is the Guo midpoint-force lane, whose
    amplification ``(1-rate/2)/(1+rate/2) <= 1`` makes it unconditionally stable
    at any ``coefDarcy``. Warning about ``beta > 2`` there would send the reader
    after a constraint their lane does not have, so the advisory must downgrade
    to INFO and say so. Teeth: ``poro_model`` is the only switch -- the
    ``porousModel`` string alone (as in the leg above) must NOT silence it.
    """
    solver = _PlanarLikeSolver(nu_lu=0.075, dx=1.0e-3, dt=5.0e-3)
    solver.poro_model = 3  # PORO_MODEL.DARCY_HIGH
    solver._drag_exact_expint = False  # 2D/3D: no ax exact-exponential integrator
    with caplog.at_level(logging.INFO, logger="lbm.test"):
        app._log_drag_lane(
            solver, logging.getLogger("lbm.test"), "darcy-high", 6.0e10
        )
    text = caplog.text
    # beta_upper = 4500 > 2, but the lane is implicit -> no WARNING record
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert "no drag ceiling applies" in text
    assert "The 2.0 bound only governs" in text
    # the steady closure is what the reader should check instead
    assert "u = F_ext/(eps*rate)" in text


def test_ax_implicit_lane_keeps_its_measured_envelope(_ti_runtime, caplog):
    """ax ``darcy-high`` is a different lane: it must still warn.

    ``_drag_exact_expint`` is ax-only, so it is what separates the two implicit
    lanes. Suppressing the warning there would hide a measured cost envelope.
    """
    solver = _PlanarLikeSolver(nu_lu=0.075, dx=1.0e-3, dt=5.0e-3)
    solver.poro_model = 3  # PORO_MODEL.DARCY_HIGH
    solver._drag_exact_expint = True  # ax armed the exact exponential integrator
    with caplog.at_level(logging.INFO, logger="lbm.test"):
        app._log_drag_lane(
            solver, logging.getLogger("lbm.test"), "darcy-high", 6.0e10
        )
    text = caplog.text
    assert [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert "open-porosity factor eps" in text
    assert "no drag ceiling applies" not in text
