"""Analytic 2-D S-shaped pipe wall: strict configuration and a transport gate.

Role:
    Prove that the optional ``demModel.walls.geometry`` selects the analytic
    pipe projection, that every particle stays inside both walls on EVERY
    frame (a per-frame signed-distance ledger, not just a final snapshot),
    that nothing goes NaN, mass is conserved and particles actually traverse
    the bend.  Also prove the box default is untouched and the strict parser
    rejects unknown keys / 3-D / coupling combinations loudly.
Callers:
    pytest (fast lane for the parser legs, ``DEM_GATES=1`` for the transport gate)
"""
import math

import numpy as np
import pytest

from tests.dem import _api
from tests.dem._metrics import Check, format_checks
from tests.dem._pytest_support import REQUIRES_DEM

# Gentle S-bend: R_min = L^2/(4*pi^2*A) ~ 3.0e-3 m, comfortably larger than
# halfWidth, so the pipe wall offset never self-intersects (unique projection).
PIPE_SPEC = {
    "length": 6.0e-3,
    "amplitude": 3.0e-4,
    "halfWidth": 6.0e-4,
    "xRange": [0.0, 6.0e-3],
    "closedEnds": False,
    "friction": False,
}
DOMAIN_MIN = (0.0, -1.2e-3)
DOMAIN_MAX = (6.0e-3, 1.2e-3)
N_PARTICLES = 48
STEPS = 900


def _geometry(walls=None, **kwargs):
    from DEM._wall import parse_wall_geometry

    walls = walls if walls is not None else {
        "bc": "project",
        "boundary": "auto",
        "geometry": {"type": "pipe", "pipe": dict(PIPE_SPEC)},
    }
    opts = dict(dimension=2, domain_min=DOMAIN_MIN, domain_max=DOMAIN_MAX,
                wall_bc="project", coupling_mode="off")
    opts.update(kwargs)
    return parse_wall_geometry(walls, **opts)


def _cloud(spec):
    """Build the inlet lattice directly; no config object needed."""
    rng = np.random.default_rng(20261202)
    r_max = 7.0e-5
    x_lo, x_hi = 5.0e-5, 8.0e-4
    y_lo, y_hi = -2.0e-4, 2.0e-4
    xs = np.linspace(x_lo, x_hi, 8)
    ys = np.linspace(y_lo, y_hi, 6)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pos = np.column_stack([gx.ravel(), gy.ravel()])[:N_PARTICLES]
    radius = rng.uniform(5.0e-5, r_max, N_PARTICLES)
    vel = np.tile(np.array([8.0, 0.0]), (N_PARTICLES, 1))
    return pos, vel, radius, np.full(N_PARTICLES, 2500.0)


def run_s_pipe_gate(steps=STEPS):
    """Run the pipe gate; returns a report with per-frame signed-distance checks."""
    from DEM._wall import signed_distance, validate_geometry_seeds

    spec = _geometry()
    if not _api.dem_available():
        return {"gate": "s_pipe_walls", "status": "SKIP", "reason": "DEM unavailable"}

    pos, vel, radius, density = _cloud(spec)
    validate_geometry_seeds(spec, pos, radius)

    system = _api.new_system(ndim=2, max_particles=N_PARTICLES, dt=1.0e-6,
                             dx=2.0e-4, seed=20261202)
    _api.set_material(system, {
        "restitution": 0.3, "friction": 0.3, "rollingFriction": 0.0,
        "normalStiffness": 5.0e4, "tangentialStiffness": 2.0e4,
    })
    _api.set_gravity(system, np.array([0.0, -9.81]))
    _api.set_domain(system, DOMAIN_MIN, DOMAIN_MAX)
    _api.set_wall_bc(system, "project")
    getter = getattr(system, "set_wall_geometry", None)
    if getter is None:
        return {"gate": "s_pipe_walls", "status": "FAIL",
                "reason": "DEMSystem.set_wall_geometry is missing"}
    getter(spec)
    _api.add_particles(system, pos=pos, vel=vel, radius=radius, density=density)

    n0 = int(system.n_active[None])
    mass0 = float(np.sum(system.mass.to_numpy()[:n0]))
    worst_pen = -np.inf
    worst_nan = 0
    worst_mass_err = 0.0
    passed = 0
    final_x = None
    for _ in range(int(steps)):
        _api.step(system, 1)
        snap = _api.snapshot(system, n0)
        p = np.asarray(snap["pos"], dtype=np.float64)
        v = np.asarray(snap["vel"], dtype=np.float64)
        r = np.asarray(snap["radius"], dtype=np.float64)
        m = np.asarray(snap["mass"], dtype=np.float64)
        finite = np.isfinite(p).all() and np.isfinite(v).all()
        if not finite:
            worst_nan += 1
        s = signed_distance(p[:, 0], p[:, 1], spec)
        worst_pen = max(worst_pen, float(np.max(np.abs(s) + r - spec["half_width"])))
        worst_mass_err = max(worst_mass_err,
                             abs(float(np.sum(m)) - mass0) / max(mass0, 1.0e-30))
        final_x = p[:, 0].copy()
        passed = int(np.count_nonzero(final_x >= spec["x1"] - 2.0 * r))

    x0_seed = float(np.mean(pos[:, 0]))
    checks = [
        Check("n_particles", n0, N_PARTICLES, 0, "1", "abs",
              note="N>=tens of particles, gate has teeth"),
        Check("per_frame_wall_penetration", worst_pen, 0.05 * 7.0e-5, 0.05 * 7.0e-5,
              "m", "bound", note="max over every frame of |s|+r-W"),
        Check("nan_frames", worst_nan, 0, 0, "frames", "bound"),
        Check("mass_drift", worst_mass_err, 1.0e-12, 1.0e-12, "rel", "bound"),
        Check("throughput", passed / N_PARTICLES, 0.8, 0.0, "1", "min",
              note="fraction reaching x1-2r; seed mean x=%.3g m" % x0_seed),
    ]
    metrics = {
        "n": n0,
        "frames": int(steps),
        "worst_penetration_m": worst_pen,
        "nan_frames": worst_nan,
        "mass_drift_rel": worst_mass_err,
        "passed_exit": passed,
        "final_x_mean_m": float(np.mean(final_x)) if final_x is not None else 0.0,
    }
    status = "PASS" if all(c.ok for c in checks) else "FAIL"
    return {
        "gate": "s_pipe_walls",
        "ndim": 2,
        "status": status,
        "checks": [c.as_dict() for c in checks],
        "metrics": metrics,
        "n_particles": n0,
        "table": format_checks(checks),
    }


# --------------------------------------------------------------------------- #
# strict configuration legs (pure Python except for the Taichi-backed parser)
# --------------------------------------------------------------------------- #
def test_default_box_is_unchanged():
    from DEM._config import parse_dem_model

    block = {
        "maxParticles": 4, "seed": 1,
        "material": {"density": 2500.0, "restitution": 0.5, "friction": 0.3,
                     "normalStiffness": 1.0e5},
        "gravity": [0.0, -9.81], "timeStep": {"dt": 1.0e-6},
        "domain": {"min": [0.0, 0.0], "max": [0.01, 0.01]},
        "walls": {"bc": "project", "boundary": "auto"},
        "injection": [{"count": 1, "radius": {"min": 1e-4, "max": 1e-4},
                       "region": {"min": [1e-3, 1e-3], "max": [2e-3, 2e-3]},
                       "velocity": [0.0, 0.0], "packing": "lattice"}],
    }
    cfg = parse_dem_model(block, dimension=2)
    assert cfg.wall_geometry is None
    assert cfg.wall_bc == "project"


def test_pipe_config_round_trips():
    spec = _geometry()
    assert spec["code"] == 1
    assert math.isclose(spec["wavenumber"], 2.0 * math.pi / PIPE_SPEC["length"])
    assert spec["half_width"] == PIPE_SPEC["halfWidth"]


def test_unknown_geometry_key_is_loud():
    walls = {"bc": "project", "boundary": "auto",
             "geometry": {"type": "pipe", "pipe": dict(PIPE_SPEC, nope=1)}}
    with pytest.raises(ValueError, match="unknown key"):
        _geometry(walls)


def test_three_dimensional_pipe_is_loud():
    with pytest.raises(ValueError, match="2D-only"):
        _geometry(dimension=3)


def test_coupled_pipe_is_loud():
    with pytest.raises(ValueError, match="coupling.mode"):
        _geometry(coupling_mode="one-way")


def test_non_project_bc_pipe_is_loud():
    walls = {"bc": "none", "boundary": "auto",
             "geometry": {"type": "pipe", "pipe": dict(PIPE_SPEC)}}
    with pytest.raises(ValueError, match="bc"):
        _geometry(walls, wall_bc="none")


@REQUIRES_DEM
def test_s_pipe_transport_gate():
    report = run_s_pipe_gate()
    if report["status"] == "SKIP":
        pytest.skip(report["reason"])
    assert report["status"] == "PASS", report["table"]
    assert report["n_particles"] >= 48
