"""Config-driven integration test — the PREFERRED testing pattern.

Convention (CONTRIBUTING.md): define a case declaratively with
``build_case()``, run it through ``LBM.app.run_case()`` (which drives the same
SimulationRunner the CLI uses), and assert on the returned solver. Reach for
imperative solver-construction scripts only when a config cannot express the
setup.

These tests do construct solvers (via the runner) so they JIT — keep grids tiny
and runs short. Marked `slow` so the default suite stays light; run explicitly
with ``pytest -m slow tests/misc/test_config_driven_run.py``.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from LBM.app import run_case
from LBM.config._case_factory import build_case

pytestmark = pytest.mark.slow

# Serialized / single-threaded to keep memory bounded (CONTRIBUTING.md).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")


def test_config_driven_2d_flow_runs_finite():
    """A scaffolded 2D flow config runs and stays finite."""
    cfg = build_case(dim=2, nx=30, ny=15, name="cfg_flow", viscosity=1e-4, dt=1e-4)
    lb = run_case(cfg, steps=10)
    assert lb is not None

    assert lb.tLattice == 10
    v = lb.v.to_numpy()
    assert np.all(np.isfinite(v)), "velocity contains non-finite values"
    rho = lb.rho.to_numpy()
    assert np.all(np.isfinite(rho))
    # density stays near unity for a mild driven flow
    assert abs(float(np.mean(rho)) - 1.0) < 0.2


def test_config_driven_steps_override():
    """run_case steps= overrides the config's run length."""
    cfg = build_case(dim=2, nx=20, ny=10, name="cfg_steps", dt=1e-4, steps=1000)
    lb = run_case(cfg, steps=3)
    assert lb is not None
    assert lb.tLattice == 3


def test_config_driven_thermal_runs():
    """Thermal module enabled via config keeps temperature field finite."""
    cfg = build_case(dim=2, nx=30, ny=15, name="cfg_thermal",
                     temperature=True, dt=1e-4)
    lb = run_case(cfg, steps=5)
    assert lb is not None
    assert hasattr(lb, "TF")
    assert hasattr(lb, "TS")
    tf = lb.TF.S.to_numpy()
    assert np.all(np.isfinite(tf))


def test_config_driven_chemistry_runs():
    """Chemistry module enabled via config keeps species finite."""
    cfg = build_case(dim=2, nx=20, ny=10, name="cfg_chem",
                     temperature=True, chemistry=True, dt=1e-4)
    lb = run_case(cfg, steps=5)
    assert lb is not None
    assert lb.chemistry or len(lb.species) > 0
    for sp in lb.species:
        assert np.all(np.isfinite(sp.S.to_numpy()))
