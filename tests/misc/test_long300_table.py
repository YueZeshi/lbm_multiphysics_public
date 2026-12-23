"""Gate for `scripts/experiments/long300_table.py`.

The tool must never quote a partial leg as a horizon value — the ``six150_column.py``
trap, where a leg at 15 s printed its 15 s reading in the 150 s column.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts/experiments/long300_table.py"


def _tree(root: Path, tag: str, side: str, t_end: float, x_end: float) -> Path:
    leg = root / f"{tag}_{side}300" / tag
    leg.mkdir(parents=True, exist_ok=True)
    rows = [0.0, t_end]
    for stem, base, top in (
        ("TS_surface_point.csv", 305.0, 500.0),
        ("TS_center_point.csv", 305.0, 400.0),
        ("wood_S_global_integral.csv", 5.4056e-03, x_end),
    ):
        (leg / stem).write_text(
            "t (s),value\n" + "\n".join(f"{t:.6e},{v:.10e}" for t, v in zip(rows, (base, top))) + "\n",
            encoding="utf-8", errors="replace",
        )
    return root


def _run(root: Path, want: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), "--root", str(root), "--time", str(want)],
        capture_output=True,
        text=True,
        encoding="utf-8", errors="replace",
    )


def test_full_legs_print_values(tmp_path: Path) -> None:
    _tree(tmp_path, "T879", "ax", 300.0, 6.37e-05)
    _tree(tmp_path, "T879", "3d", 300.0, 2.0e-05)
    _tree(tmp_path, "T783", "ax", 300.0, 1.9e-03)
    _tree(tmp_path, "T783", "3d", 300.0, 1.5e-03)
    res = _run(tmp_path, 300.0)
    assert res.returncode == 0, res.stderr
    assert "861" not in res.stdout  # the synthetic surface is 500 K
    assert "500.00" in res.stdout and "400.00" in res.stdout
    assert "X [%]" in res.stdout


def test_partial_leg_prints_nothing_for_the_horizon(tmp_path: Path) -> None:
    _tree(tmp_path, "T879", "ax", 300.0, 6.37e-05)
    _tree(tmp_path, "T879", "3d", 15.0, 5.2e-03)  # only 15 s of the 300 s horizon
    _tree(tmp_path, "T783", "ax", 300.0, 1.9e-03)
    _tree(tmp_path, "T783", "3d", 300.0, 1.5e-03)
    res = _run(tmp_path, 300.0)
    assert res.returncode == 0, res.stderr
    t879 = res.stdout.split("### T879")[1].split("### T783")[0]
    assert "| -- |" in t879, t879
    assert "15.0 s" in t879


def test_missing_3d_tree_is_named_and_skipped(tmp_path: Path) -> None:
    _tree(tmp_path, "T879", "ax", 300.0, 6.37e-05)
    _tree(tmp_path, "T783", "ax", 300.0, 1.9e-03)
    res = _run(tmp_path, 300.0)
    assert res.returncode == 0, res.stderr
    assert "not started" in res.stdout


def test_missing_ax_root_is_no_teeth(tmp_path: Path) -> None:
    res = _run(tmp_path, 300.0)
    assert res.returncode == 2
    assert "NO TEETH" in res.stderr


def test_zero_initial_wood_is_no_teeth(tmp_path: Path) -> None:
    root = _tree(tmp_path, "T879", "ax", 300.0, 0.0)
    leg = root / "T879_ax300" / "T879"
    (leg / "wood_S_global_integral.csv").write_text(
        "t (s),value\n0.0,0.0\n300.0,0.0\n", encoding="utf-8"
    )
    _tree(tmp_path, "T879", "3d", 300.0, 1.0e-05)
    _tree(tmp_path, "T783", "ax", 300.0, 1.9e-03)
    _tree(tmp_path, "T783", "3d", 300.0, 1.5e-03)
    res = _run(tmp_path, 300.0)
    assert res.returncode == 2
    assert "wood(0)" in res.stderr
