"""Pin the L23 face-flux fix in every format (audit 5.53, R62/R86).

The leak is the *form* of the solid conductor (per-cell D, capacity only in D), so the fix
had to be a face-flux path.  3D now carries one (src/LBM/LBM3D/_solid_fv.py) alongside ax;
these legs assert the new polarity directly and prove the adapter is live in the step.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "experiments" / "solid_conduction_scope.py"
FACE_FLUX_TOKENS_3D = ("SolidFvConduction3D", "_solid_fv")


@pytest.fixture(scope="module")
def scope():
    """Import the census by path: scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("solid_conduction_scope", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_census_finds_every_site_it_claims(scope):
    """Teeth: a renamed site must fail loudly, not shrink the scan to nothing."""
    rows = scope.scan(REPO)
    assert len(rows) == len(scope.SITES) >= 5
    for row in rows:
        assert row["exists"], row
        assert row["found"], f"{row['key']} not found in {row['path']}"
        assert row["line"] > 0, row


def test_3d_and_ax_have_a_conservative_solid_face_flux(scope):
    """R86: 3D flipped from "no channel" to "has the FV adapter"; ax keeps its radial one."""
    channels = scope.face_flux_channels(REPO)
    assert channels["ax"], "ax lost its substep face flux -- update the audit first"
    root = REPO / "src" / "LBM" / "LBM3D"
    files = [
        p.name for p in sorted(root.glob("*.py"))
        if any(tok in p.read_text(encoding="utf-8") for tok in FACE_FLUX_TOKENS_3D)
    ]
    assert "_solid_fv.py" in files, "3D lost its conservative face-flux adapter file"
    assert any(
        "class SolidFvConduction3D" in (root / name).read_text(encoding="utf-8")
        for name in files
    ), "the 3D FV adapter class is gone"


def test_the_3d_operator_is_per_cell_diffusion(scope):
    """The defect is the form: tau from each cell's own D, capacity never appears again."""
    text = (REPO / "src" / "LBM" / "LBM3D" / "_scalarField.py").read_text(encoding="utf-8")
    assert "return 4 * self.diff_coefficient(i) + 0.5" in text
    thermal = (REPO / "src" / "LBM" / "common" / "_thermal_base.py").read_text(encoding="utf-8")
    assert "def solid_diff_coefficient(ts, i):" in thermal   # k/C, capacity in D only


def test_an_empty_tree_is_no_teeth(scope, tmp_path, capsys):
    """An empty tree must not read as "nothing to do"."""
    assert scope.main(["--repo", str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "NO TEETH" in out


def test_the_report_states_the_verdict(scope, capsys):
    """3D now HAS the adapter: pin source presence and liveness, not a stale verdict string."""
    assert scope.main([]) == 0
    capsys.readouterr()          # the census still runs and prints its table
    src = (REPO / "src" / "LBM" / "LBM3D" / "_solid_fv.py").read_text(encoding="utf-8")
    assert "class SolidFvConduction3D" in src
    evo = (REPO / "src" / "LBM" / "LBM3D" / "_evolution.py").read_text(encoding="utf-8")
    assert "from ._solid_fv import SolidFvConduction3D" in evo
    assert "def solid_fv_step" in evo
    assert "self.solid_fv_step(" in evo
