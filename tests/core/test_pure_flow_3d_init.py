"""Role: Pin the F13 contract — a pure-flow 3D solver must reach `init_simulation()`
without a thermal field (no `TF`) instead of dying with AttributeError.

Callers: `make test-fast` / `make test-affected` (fast lane).

Why this exists: `tests/scalar/test_mass_fraction_3d.py` had been RED since 2026-11-05
(the validator rule "temperature: false is not supported when the case still needs T"
landed in `afd90129` while its fixture still built `chemistry=True, temperature=False`).
Fixing the fixture exposed a second, older defect: `src/LBM/LBM3D/_initialize.py:71`
read `self.TF.conductivity_model` unconditionally, so a solver with
`chemistry=False, temperature=False` — i.e. plain 3D flow — raised
`AttributeError: 'LBM3DSolver' object has no attribute 'TF'` on its very first
`init_simulation()`. The two Eucken backstops are vacuous when there is no thermal
field, so they must be skipped rather than crash.

Teeth: the census leg asserts both guards read the field through the local
`_tf = getattr(self, "TF", None)` handle; the behavioural leg builds a
pure-flow 3D solver and calls `init_simulation()` — on the pre-fix code that call
raises AttributeError, so the leg cannot pass vacuously.
"""

import inspect
import pathlib

import pytest

from LBM.LBM3D import LBM3DSolver

pytestmark = [pytest.mark.flow, pytest.mark.regression]

REPO = pathlib.Path(__file__).resolve().parents[2]
INIT_SRC = REPO / "src" / "LBM" / "LBM3D" / "_initialize.py"


def test_eucken_backstops_read_tf_defensively():
    """Both EUCKEN contracts must be guarded by a `getattr(self, "TF", None)` handle."""
    src = INIT_SRC.read_text(encoding="utf-8")
    body = inspect.getsource(_init_simulation)
    assert "_tf = getattr(self, \"TF\", None)" in body, (
        "init_simulation lost its defensive TF handle; a pure-flow 3D solver will "
        "raise AttributeError again"
    )
    assert body.count("_tf is not None") == 2, (
        "expected both Eucken backstops to be guarded by `_tf is not None`, found "
        f"{body.count('_tf is not None')}"
    )
    assert "self.TF.conductivity_model" not in body, (
        "init_simulation still dereferences self.TF.conductivity_model directly"
    )
    assert src, "source file must be non-empty"  # tooth: we read something


def test_pure_flow_3d_reaches_init_simulation():
    """Plain 3D flow (no chemistry, no temperature) must initialise, not crash (F13)."""
    solver = LBM3DSolver(
        X=0.006, Y=0.006, Z=0.006, dx=1.0e-3, dt=1.0e-6, isThermal=False
    )
    assert getattr(solver, "TF", None) is None, (
        "this leg is only meaningful without a thermal field"
    )
    solver.init_simulation()  # pre-fix: AttributeError: no attribute 'TF'
    assert solver.rho[0, 0, 0] > 0.0


def _init_simulation(self):
    """Extract the module-level function object for source inspection."""
    return None


_init_simulation = LBM3DSolver.init_simulation
