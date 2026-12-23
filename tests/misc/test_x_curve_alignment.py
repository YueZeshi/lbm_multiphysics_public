"""Gate for `scripts/experiments/x_curve_alignment.py`.

Synthetic legs pin the two readings: level lags all equal the shift for a pure shift, and
the global scan recovers the same shift.  The NO TEETH paths must refuse.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "x_curve_alignment.py"


def _leg(directory: Path, times: np.ndarray, mass: np.ndarray) -> Path:
    leg = directory / "T000"
    leg.mkdir(parents=True, exist_ok=True)
    csv = leg / "wood_S_global_integral.csv"
    lines = ["t (s),wood_S_global_integral"]
    lines += [f"{t:.4e},{m:.10e}" for t, m in zip(times, mass)]
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return leg


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )


@pytest.fixture()
def shifted_pair(tmp_path: Path) -> tuple[Path, Path]:
    """ax: X rises 0 -> 100 % over 40..140 s; 3D: the same curve, 10 s earlier."""
    t = np.arange(0.0, 200.0, 1.0)
    ax_mass = 1.0 - np.clip((t - 40.0) / 100.0, 0.0, 1.0)
    d3_mass = 1.0 - np.clip((t - 30.0) / 100.0, 0.0, 1.0)
    return _leg(tmp_path / "ax", t, ax_mass), _leg(tmp_path / "3d", t, d3_mass)


def test_level_lags_equal_the_shift(shifted_pair: tuple[Path, Path]) -> None:
    ax, d3 = shifted_pair
    out = _run("--ax", str(ax), "--three-d", str(d3), "--levels", "25,50,75")
    assert out.returncode == 0, out.stderr
    level_section = out.stdout.split("## global lag scan")[0]
    lags = [float(line.split("|")[-2]) for line in level_section.splitlines()
            if line.startswith(("| 25", "| 50", "| 75"))]
    assert len(lags) == 3
    for lag in lags:
        assert lag == pytest.approx(-10.0, abs=0.6)


def test_global_scan_recovers_the_shift(shifted_pair: tuple[Path, Path]) -> None:
    ax, d3 = shifted_pair
    out = _run("--ax", str(ax), "--three-d", str(d3), "--window", "20,190")
    assert out.returncode == 0, out.stderr
    best = [line for line in out.stdout.splitlines() if line.startswith("BEST:")]
    assert best, out.stdout
    lag = float(best[0].split("lag")[1].split("s")[0])
    assert lag == pytest.approx(10.0, abs=1.0)


def test_identical_curves_scan_to_zero(tmp_path: Path) -> None:
    t = np.arange(0.0, 120.0, 1.0)
    mass = 1.0 - np.clip((t - 20.0) / 60.0, 0.0, 1.0)
    ax = _leg(tmp_path / "ax", t, mass)
    d3 = _leg(tmp_path / "3d", t, mass)
    out = _run("--ax", str(ax), "--three-d", str(d3), "--window", "20,110")
    assert out.returncode == 0, out.stderr
    assert "max |dX| 0.000" in out.stdout


def test_missing_csv_refuses(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    t = np.arange(0.0, 50.0, 1.0)
    leg = _leg(tmp_path / "ok", t, 1.0 - t / 100.0)
    out = _run("--ax", str(leg), "--three-d", str(empty))
    assert out.returncode == 2
    assert "NO TEETH" in out.stdout + out.stderr


def test_non_increasing_time_refuses(tmp_path: Path) -> None:
    t = np.array([0.0, 5.0, 5.0, 10.0])
    bad = _leg(tmp_path / "bad", t, np.array([1.0, 0.9, 0.8, 0.7]))
    t2 = np.arange(0.0, 20.0, 1.0)
    good = _leg(tmp_path / "good", t2, 1.0 - t2 / 40.0)
    out = _run("--ax", str(bad), "--three-d", str(good))
    assert out.returncode == 2
    assert "non-increasing" in out.stdout + out.stderr
