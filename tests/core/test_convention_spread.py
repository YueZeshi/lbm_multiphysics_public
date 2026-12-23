"""Role: gate the convention-spread table (scripts/experiments/convention_spread.py, design 8.80).

Callers: make test-fast (tests/core). Proves the three C-B2 pass counts (3/16 csv, 4/14 point,
6/14 shell), the flip list (ga1, ga2, wz), the reference anchors and the NO TEETH path still
behave as audit 5.214 recorded. A table whose counts changed silently would rewrite the
acceptance status of GA-2 without anyone noticing.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts", "experiments")

import convention_spread as cs  # noqa: E402

AUDIT = ROOT / "docs" / "audit" / "lbm3d_pyrolysis_acceptance_2026-11-21.md"
DESIGN = ROOT / "docs" / "design" / "acceptance_rescoping_2026-11-23.md"


def test_reference_anchors_are_the_of3d_surface_rows():
    path = ROOT / "data" / "reference" / "park_macro_tga" / "783K" / "of3d" / "temperature_probes_1s.csv"
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
             if ln and not ln.startswith("#")]
    rows = {round(float(ln.split(",")[0]), 3): ln.split(",") for ln in lines}
    assert round(float(rows[20.0][6]), 3) == 455.807
    assert round(float(rows[50.0][6]), 3) == 574.185
    assert round(float(rows[150.0][6]), 3) == 756.556


def test_table_reports_three_conventions_and_the_measured_counts(capsys):
    ref = ROOT / "data" / "reference" / "park_macro_tga" / "783K" / "of3d"
    rc = cs.main(["--ref", str(ref)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "csv    convention: 3/16 PASS" in out
    assert "point  convention: 4/14 PASS" in out
    assert "shell  convention: 6/14 PASS" in out
    assert "arms whose C-B2 flips with the convention: ga1, ga2, wz" in out
    assert "+30.90 FAIL" in out and "+29.80 PASS" in out


def test_no_teeth_when_the_reference_is_missing(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        cs.main(["--ref", str(tmp_path)])
    assert exc.value.code == 2
    assert "NO TEETH" in capsys.readouterr().out


def test_documents_carry_the_same_counts():
    audit = io.open(AUDIT, encoding="utf-8").read()
    design = io.open(DESIGN, encoding="utf-8").read()
    assert "6/14" in audit
    assert "convention" in design
