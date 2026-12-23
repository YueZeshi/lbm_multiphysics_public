"""Delay-start gate for the ``demModel.delay`` feature.

Role:
    Prove that ``demModel.delay`` (SI seconds, default 0) freezes particle
    physics until ``system.time >= delay`` while the clock and coupler hook
    keep ticking; that the default 0 path is bit-for-bit the legacy behaviour;
    that config/API validation names the offending key and rejects bad values;
    and that a two-way coupler books zero reaction during the delay (then a
    non-zero one after). Every observation has an active control leg so none of
    the "unchanged / identical / zero" assertions can pass vacuously (R62/R70).
Callers:
    pytest (tests/dem)
"""

import copy
import os

import numpy as np
import pytest

from DEM._config import DemConfig, parse_dem_model

# Physics tests are opt-in, same switch as the rest of tests/dem: a DEM kernel
# bug aborts the interpreter (see tests/dem/_pytest_support.py). Config tests
# below stay pure Python and run unconditionally.
RUN_PHYSICS = pytest.mark.skipif(
    os.environ.get("DEM_GATES") != "1",
    reason="DEM physics tests are opt-in: set DEM_GATES=1",
)

BASE = {
    "maxParticles": 16,
    "seed": 3,
    "material": {
        "density": 2500.0,
        "restitution": 0.5,
        "friction": 0.3,
        "normalStiffness": 1.0e5,
    },
    "gravity": [0.0, -9.81],
    "timeStep": {"dt": 1.0e-5},
    "domain": {"min": [0.0, 0.0], "max": [0.01, 0.01]},
    "walls": {"bc": "project", "boundary": "auto"},
    "injection": [
        {
            "count": 4,
            "radius": {"min": 5.0e-4, "max": 6.0e-4},
            "region": {"min": [0.0, 0.0], "max": [0.01, 0.01]},
            "velocity": [0.0, 0.0],
            "packing": "lattice",
        }
    ],
    "coupling": {"mode": "off"},
}

P0 = np.array([[0.005, 0.005]], dtype=np.float64)


def _block(**overrides):
    block = copy.deepcopy(BASE)
    for key, value in overrides.items():
        block[key] = value
    return block


# --------------------------------------------------------------------------- #
# Pure-Python config contract
# --------------------------------------------------------------------------- #
def test_delay_defaults_to_zero():
    cfg = parse_dem_model(_block(), dimension=2)
    assert isinstance(cfg, DemConfig)
    assert cfg.delay == 0.0


def test_delay_explicit_zero_is_accepted():
    cfg = parse_dem_model(_block(delay=0.0), dimension=2)
    assert cfg.delay == 0.0


def test_delay_positive_round_trips():
    cfg = parse_dem_model(_block(delay=4.5e-4), dimension=2)
    assert cfg.delay == pytest.approx(4.5e-4)


def test_negative_delay_is_named_and_raises():
    with pytest.raises(ValueError, match="demModel.delay"):
        parse_dem_model(_block(delay=-1.0e-6), dimension=2)


def test_bool_delay_is_named_and_raises():
    with pytest.raises(ValueError, match="demModel.delay"):
        parse_dem_model(_block(delay=True), dimension=2)


def test_string_delay_is_named_and_raises():
    with pytest.raises(ValueError, match="demModel.delay"):
        parse_dem_model(_block(delay="0.1"), dimension=2)


def test_delay_typo_is_rejected_as_unknown_key():
    with pytest.raises(ValueError, match="unknown key"):
        parse_dem_model(_block(delayy=0.1), dimension=2)


# --------------------------------------------------------------------------- #
# Physics contract (opt-in)
# --------------------------------------------------------------------------- #
def _freefall_system(*, dt, delay=None):
    from tests.dem import _api
    from tests.dem._gates import ensure_taichi

    ensure_taichi()
    system = _api.new_system(ndim=2, max_particles=1, dt=dt, seed=7)
    _api.set_material(system, {"restitution": 0.9, "friction": 0.3, "normalStiffness": 1.0e4})
    _api.set_gravity(system, np.array([0.0, -9.81], dtype=np.float64))
    _api.set_domain(system, np.zeros(2), np.array([0.05, 0.05]))
    _api.set_wall_bc(system, "project")
    _api.add_particles(system, P0, np.zeros((1, 2)), np.array([2.5e-4]), 2500.0)
    if delay is not None:
        system.set_delay(delay)
    return system


@RUN_PHYSICS
def test_no_motion_during_delay_but_clock_advances():
    from tests.dem import _api

    dt = 1.0e-4
    system = _freefall_system(dt=dt, delay=4.5 * dt)  # threshold between frames 4 and 5
    assert np.array_equal(_api.snapshot(system)["pos"], P0)
    _api.step(system, 3)
    snap = _api.snapshot(system)
    assert snap["n"] == 1
    assert np.array_equal(snap["pos"], P0), "particles moved before the delay elapsed"
    assert np.array_equal(snap["vel"], np.zeros((1, 2)))
    assert snap["time"] == pytest.approx(3 * dt), "clock must keep ticking during delay"

    # Activity leg: the very same particle moves when no delay is set.
    ref = _freefall_system(dt=dt)
    _api.step(ref, 3)
    assert float(np.max(np.abs(_api.snapshot(ref)["pos"] - P0))) > 1.0e-7


@RUN_PHYSICS
def test_motion_resumes_after_delay_and_matches_undelayed_dynamics():
    from tests.dem import _api

    dt = 1.0e-4
    delayed = _freefall_system(dt=dt, delay=4.5 * dt)
    _api.step(delayed, 3)
    before = _api.snapshot(delayed)
    assert np.array_equal(before["pos"], P0)
    _api.step(delayed, 4)  # frames 5 and 6 are the first two live frames
    after = _api.snapshot(delayed)
    assert after["time"] == pytest.approx(7 * dt)
    # Two live frames of free fall: 0.5*g*(2*dt)^2 ~= 1.96e-7 m, far above zero
    # yet far below a full frame, so this proves motion resumed without overreach.
    assert float(np.max(np.abs(after["pos"] - before["pos"]))) > 5.0e-8, (
        "particles did not move once the delay elapsed"
    )

    # No time dependence inside _advance_kernel: two live frames from the same
    # frozen state must be bit-identical to an undelayed system's first two frames.
    ref = _freefall_system(dt=dt)
    _api.step(ref, 2)
    ref_after = _api.snapshot(ref)
    assert np.array_equal(after["pos"], ref_after["pos"])
    assert np.array_equal(after["vel"], ref_after["vel"])


@RUN_PHYSICS
def test_delay_zero_is_bitwise_compatible_and_active():
    from tests.dem import _api

    dt = 1.0e-4
    absent = _freefall_system(dt=dt)                 # never calls set_delay
    explicit = _freefall_system(dt=dt, delay=0.0)    # calls set_delay(0.0)
    _api.step(absent, 40)
    _api.step(explicit, 40)
    a, b = _api.snapshot(absent), _api.snapshot(explicit)
    assert np.array_equal(a["pos"], b["pos"])
    assert np.array_equal(a["vel"], b["vel"])
    assert a["time"] == b["time"]
    # Activity leg: both trajectories actually left the initial position.
    assert float(np.max(np.abs(a["pos"] - P0))) > 1.0e-5


@RUN_PHYSICS
def test_set_delay_rejects_invalid_values():
    system = _freefall_system(dt=1.0e-4)
    with pytest.raises(ValueError, match="delay"):
        system.set_delay(-1.0)
    with pytest.raises(ValueError, match="delay"):
        system.set_delay(True)


@RUN_PHYSICS
def test_two_way_coupler_books_zero_reaction_during_delay():
    from tests.dem import _api

    nx = ny = 16
    dx = 2.5e-4
    dt = 1.0e-4
    delay = 4.5 * dt
    lb = _api.lbm2d(nx=nx, ny=ny, dx=dx, dt=dt)
    _api.prime_uniform_flow(lb, np.array([0.0, 0.0, 0.0]))

    system = _api.new_system(ndim=2, max_particles=1, dt=dt, dx=dx, seed=23)
    _api.set_material(system, {"restitution": 0.9, "friction": 0.3, "normalStiffness": 1.0e4})
    _api.set_gravity(system, np.zeros(2))
    _api.set_domain(system, np.zeros(2), np.array([nx * dx, ny * dx]))
    _api.set_wall_bc(system, "none")
    _api.add_particles(
        system,
        np.array([[4 * dx, 4 * dx]]),
        np.array([[0.1, 0.0]]),
        np.array([5.0e-4]),
        2500.0,
    )
    coupler = _api.lbm_coupler(
        lb, mode="two-way", fluid_density=1.2, fluid_viscosity=1.8e-5
    )
    _api.set_coupler(system, coupler)
    system.set_delay(delay)

    for _ in range(3):  # still inside the delay window
        _api.fluid_step(lb)
        _api.step(system, 1)
    assert _api.snapshot(system)["time"] == pytest.approx(3 * dt)
    assert coupler.exchange_impulse_si() == 0.0, "reaction was booked during the delay"

    for _ in range(4):  # frames 5 and 6 become live
        _api.fluid_step(lb)
        _api.step(system, 1)
    _api.fluid_step(lb)  # book the last in-flight frame
    assert abs(coupler.exchange_impulse_si()) > 0.0, "activity leg: no reaction after delay"
