"""Role: gate for `scripts/experiments/compare_park6_judge150.py` (the 150 s judge table).

Callers: none (pytest collects it).

Why it exists: the judge table is the instrument the 3D-vs-ax pyrolysis verdict is read
from, so it must (a) print the row it claims to print and (b) refuse to print a table
when the two legs are the same tree or a sample is missing — a silent duplicate would
read as "perfect agreement" (R62, R70).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import compare_park6_judge150 as judge  # noqa: E402

pytestmark = [pytest.mark.regression]


def _write_tree(root: Path, ts_surface: float, wood: float = 5.4e-03) -> Path:
    """Minimal sampling tree: the three CORE series the tool requires."""
    root.mkdir(parents=True, exist_ok=True)
    rows = {
        "wood_S_global_integral": wood,
        "TS_center_point": 305.0,
        "TS_surface_point": ts_surface,
    }
    for stem, value in rows.items():
        for t in (30.0, 45.0):
            (root / f"{stem}.csv").write_text(f"{t}, {value}\n", encoding="utf-8")
    return root


def test_prints_both_legs_and_the_difference(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ax = _write_tree(tmp_path / "ax", 530.0)
    three_d = _write_tree(tmp_path / "3d", 548.0)
    rc = judge.main(["--times", "45", "--side", f"ax={ax}", "--side", f"3d={three_d}"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "| TS_surface [K] | 530 | 548 | +18 |" in out, out


def test_identical_trees_are_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ax = _write_tree(tmp_path / "ax", 530.0)
    same = _write_tree(tmp_path / "same", 530.0)
    rc = judge.main(["--times", "45", "--side", f"ax={ax}", "--side", f"3d={same}"])
    assert rc == 2
    assert "identical" in capsys.readouterr().err


def test_missing_time_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ax = _write_tree(tmp_path / "ax", 530.0)
    three_d = _write_tree(tmp_path / "3d", 548.0)
    rc = judge.main(["--times", "150", "--side", f"ax={ax}", "--side", f"3d={three_d}"])
    assert rc == 2
    assert "NO TEETH" in capsys.readouterr().err


def test_missing_tree_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ax = _write_tree(tmp_path / "ax", 530.0)
    rc = judge.main(["--times", "45", "--side", f"ax={ax}", "--side", f"3d={tmp_path / 'nope'}"])
    assert rc == 2
    assert "not a directory" in capsys.readouterr().err
