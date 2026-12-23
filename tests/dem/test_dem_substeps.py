"""``demModel.timeStep.substeps`` must be consumed, not accepted and ignored.

Role:
    Assert that the configured sub-step count reaches ``DEMSystem`` (parser ->
    loader -> kernel cadence) and that a count below the contact stability floor
    raises instead of being silently promoted (R16). Cheap: no kernel is run.
Callers:
    pytest (tests/dem), tests/dem/run_benchmarks.py (harness gate reads config)
"""

import pytest


def _block(substeps="auto"):
    import copy

    from tests.dem.test_dem_config import BASE

    block = copy.deepcopy(BASE)
    # A stiff, light pair so the stability floor is a two-digit count: with the
    # BASE material (k=1e5, r=5e-4) the floor is exactly 1 and the "honoured"
    # and "below the floor" cases would coincide.
    block["material"]["normalStiffness"] = 1.0e8
    block["material"]["tangentialStiffness"] = 4.0e7
    block["timeStep"] = {"dt": 1.0e-5, "substeps": substeps}
    for cloud in block["injection"]:
        cloud["radius"] = {"min": 5.0e-5, "max": 6.0e-5}
    return block


class _FakeLb:
    """The loader only reads ``dx`` and the grid extents from the solver."""

    dx = 1.0e-3
    nx = 16
    ny = 16


def _build(substeps="auto"):
    from tests.dem._gates import ensure_taichi

    ensure_taichi()
    from LBM.config._dem_loader import load_dem_model

    config = {"basic": {"dimension": 2, "units": "si"}, "demModel": _block(substeps)}
    return load_dem_model(config, _FakeLb(), logger=None)


def test_auto_substeps_use_the_stability_floor():
    system = _build("auto")
    floor = system._substeps()
    assert floor >= 1
    # 1e-5 s frame, k=1e8 N/m, m=rho*pi*r^2 ~ 2e-5 kg -> period ~ 2.8e-6 s, so
    # the floor is a two-digit count: the auto path is not a constant 1.
    assert floor > 10


def test_explicit_substeps_are_honoured():
    floor = _build("auto")._substeps()
    system = _build(floor * 2)
    assert system.substeps == floor * 2
    assert system._substeps() == floor * 2


def test_substeps_below_the_floor_raise():
    floor = _build("auto")._substeps()
    system = _build(max(1, floor - 1))
    with pytest.raises(ValueError, match="stability floor"):
        system._substeps()
