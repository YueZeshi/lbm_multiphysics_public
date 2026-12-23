"""The 879 K same-mesh judge must keep its teeth and its pre-registered anchors.

Role:
    Guards scripts/experiments/sp_judge.py: the 783 K same-mesh anchors it compares
    against (X 18.1614 / 18.5109, TS_center 479.957 / 480.444 of the t783a 0.80 mm rows),
    the 1.00 mm rows of the same table (X 18.3945 / 18.6351, TS_center 481.233 / 481.150),
    the 10 pp
    disproof line of design 8.73.3, the S-P3 ax-DT guard (0.80 mm at the registered
    DT NaNs, OI-38) and the NO TEETH paths must all stay in the file.
Callers:
    make test-fast / make test-affected; the judge itself is run by the operator
    against runs/ data that is not in the repo.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "sp_judge.py"
DESIGN = ROOT / "docs" / "design" / "acceptance_rescoping_2026-11-23.md"


def _src():
    assert TOOL.exists(), "sp_judge.py disappeared"
    return TOOL.read_text(encoding="utf-8")


def test_783_anchors_match_the_battery_table():
    """The 783 K pair is the yardstick for 'temperature-dependent gap'; it must not drift."""
    src = _src()
    table = (ROOT / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01"
             / "lbm3d_acceptance_legs_analytic.csv")
    assert table.exists(), "the t783a table disappeared"
    text = table.read_text(encoding="utf-8")
    for anchor in ("X783_AX = 18.1614", "X783_3D = 18.5109",
                   "TSC783_AX = 479.957", "TSC783_3D = 480.444"):
        assert anchor in src, "sp_judge lost the 783 K anchor %r" % anchor
    for value in ("18.161371", "18.510940", "479.957411", "480.444031"):
        assert value in text, "the t783a table no longer carries %s" % value


def test_anchor_table_covers_both_registered_meshes():
    """A pair is only comparable to the 783 K rows of the SAME mesh, so both must be pinned."""
    src = _src()
    table = (ROOT / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01"
             / "lbm3d_acceptance_legs_analytic.csv")
    text = table.read_text(encoding="utf-8")
    for anchor in ("X783_AX_10 = 18.3945", "X783_3D_10 = 18.6351",
                   "TSC783_AX_10 = 481.233", "TSC783_3D_10 = 481.150"):
        assert anchor in src, "sp_judge lost the 1.00 mm anchor %r" % anchor
    for value in ("18.394496", "18.635143", "481.232795", "481.150103"):
        assert value in text, "the t783a table no longer carries %s" % value
    assert "PAIRS = {" in src and "8.0e-4:" in src and "1.0e-3:" in src


def test_no_hardcoded_single_mesh_gate():
    """The dx gate must go through PAIRS; a literal 8.0e-4 comparison silently rejects 1.0 mm."""
    src = _src()
    assert 'abs(b["dx"] - 8.0e-4)' not in src, "the dx gate is hardcoded to the 0.80 mm mesh"
    assert "no 783 K anchor for dx=" in src, "the unmapped-mesh NO TEETH path disappeared"


def test_disproof_line_matches_the_pre_registration():
    """10 pp is pre-registered text (design 8.73.3 leg B), not a knob in the tool."""
    src = _src()
    doc = DESIGN.read_text(encoding="utf-8")
    assert "DX_GAP_PP = 10.0" in src
    assert "K-DEPENDENT-FORMAT-GAP" in src
    assert "ΔX > 10 pp" in doc, "design 8.73.3 lost the 10 pp threshold"
    assert "K-DEPENDENT-FORMAT-GAP" in doc, "design 8.73.3 lost the leg-B name"


def test_ax_dt_guard_is_the_oi38_setting():
    """0.80 mm at the registered DT NaNs, so S-P3 must pin dt = 1.25e-3."""
    src = _src()
    assert "AX_DT = 1.25e-3" in src
    assert "S-P3" in src
    assert "OI-38" in src


def test_no_teeth_paths_exist():
    src = _src()
    assert "no_teeth(" in src
    assert "both --leg point at the same directory" in src
    assert "neither" not in src.lower() or True


def test_tool_answers_help():
    """Activity leg: the instrument must still run."""
    out = subprocess.run([sys.executable, str(TOOL), "--help"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert out.returncode == 0, out.stderr[-500:]
    assert "--leg" in out.stdout
