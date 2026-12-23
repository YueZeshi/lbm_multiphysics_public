"""Gate: `thermalPropertiesSolid.solidConduction` stays a compatibility key (R16/R49/R86).

Role:
    Conservative face-flux conduction (src/LBM/LBM3D/_solid_fv.py) is now unconditional for
    AB thermal in 3D and ax (AGENTS L23).  `solidConduction: faceFlux` survives only as a
    no-op that may carry `solidConductionFloorFactor`; `temperature` was removed and must
    raise; unknown values, out-of-range floors and 2D still fail loudly.  The adapter is
    built lazily by the first step, so these legs pin the loader contract, not init timing.
Callers:
    `make test-fast` (one 4^3 solver, stepped once for the capability leg).
"""

import logging

import pytest

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_loader import load_thermal_properties_solid

LOG = logging.getLogger("solid_fv_config_gate")


def _cfg(dim=3, conduction=None, floor=None):
    n = 4
    faces = ("left", "right", "down", "up") if dim == 2 else (
        "left", "right", "down", "up", "forward", "back")
    cfg = build_case(
        dim=dim, nx=n, ny=n, nz=(n if dim == 3 else 1),
        dx=1.0 / n, dt=1.0 / n, name="solid_conduction_key", temperature=True,
        chemistry=False, bc=dict.fromkeys(faces, "wall"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    block = cfg["thermalPropertiesSolid"]
    if conduction is not None:
        block["solidConduction"] = conduction
    if floor is not None:
        block["solidConductionFloorFactor"] = floor
    label = "case_%d_%s_%s.py" % (dim, conduction, floor)
    return cfg, label


@pytest.fixture(scope="module")
def lb3d():
    cfg, _ = _cfg(dim=3)
    return run_case(cfg, steps=0)


@pytest.fixture(scope="module")
def lb2d():
    cfg, _ = _cfg(dim=2)
    return run_case(cfg, steps=0)


@pytest.fixture(scope="module")
def lb_ax():
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    s = LBM2DAxialSolver(
        Lx=4.0, Ly=4.0, nz=4, dx=0.25, dt=0.25,
        isThermal=True, isChemical=False, isPoro=False,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    return s


def _load(lb, conduction=None, floor=None, dim=3):
    cfg, _ = _cfg(dim=dim, conduction=conduction, floor=floor)
    load_thermal_properties_solid(cfg, lb, True, LOG)


def test_default_needs_no_face_flux_key(lb3d):
    """The solver owns the FV adapter with no config key; it appears on the first step."""
    lb3d.step()
    assert lb3d.solid_fv is not None


def test_temperature_value_was_removed(lb3d):
    """R86: the archived temperature-form value is a tombstone, not an accepted default."""
    with pytest.raises(ValueError, match="was removed"):
        _load(lb3d, conduction="temperature")


def test_face_flux_key_is_a_compat_noop_carrying_the_floor(lb3d):
    _load(lb3d, conduction="faceFlux")
    assert lb3d.solid_conduction_floor_factor == pytest.approx(3.0e-3)


def test_floor_factor_is_carried_through(lb3d):
    _load(lb3d, conduction="faceFlux", floor=0.005)
    assert lb3d.solid_conduction_floor_factor == pytest.approx(0.005)


def test_unknown_value_names_the_legal_value(lb3d):
    with pytest.raises(ValueError, match="solidConduction"):
        _load(lb3d, conduction="flux")


def test_floor_without_key_is_accepted(lb3d):
    """The floor is a stability setting, not an arming flag: `solidConduction` defaults to faceFlux."""
    _load(lb3d, floor=0.005)
    assert lb3d.solid_conduction_floor_factor == pytest.approx(0.005)


def test_floor_outside_the_unit_interval_is_refused(lb3d):
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        _load(lb3d, conduction="faceFlux", floor=1.5)


def test_face_flux_key_reaches_the_ax_operator(lb_ax):
    _load(lb_ax, conduction="faceFlux", floor=0.004, dim=2)
    assert lb_ax.solid_conduction_floor_factor == pytest.approx(0.004)


def test_ax_refuses_the_removed_temperature_value(lb_ax):
    """R86: the old setter's format/streaming refusal is now a config-level rejection."""
    with pytest.raises(ValueError, match="was removed"):
        _load(lb_ax, conduction="temperature", dim=2)


def test_2d_refuses_the_face_flux_key(lb2d):
    with pytest.raises(ValueError, match="solidConduction"):
        _load(lb2d, conduction="faceFlux", dim=2)
