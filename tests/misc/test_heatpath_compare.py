"""Gate for scripts/experiments/heatpath_compare.py (§8.50 verdict logic).

Role:
    Pin the four outcome branches (conduction-equivalent / material difference / inconclusive /
    NO TEETH) on synthetic legs, so the tool cannot quietly print a verdict it did not measure.

Callers:
    pytest (default lane; synthetic CSVs only, no solver).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "heatpath_compare.py"


def _leg(root: Path, name: str, center_name: str, surface_name: str,
         t_center: float, t_surface: float, last: float = 40.0) -> Path:
    tree = root / name
    tree.mkdir(parents=True, exist_ok=True)
    for fname, value in ((center_name, t_center), (surface_name, t_surface)):
        (tree / fname).write_text(
            "t,T\n" f"0.0,{value}\n" f"{last}, {value}\n".replace(", ", ","),
            encoding="utf-8",
        )
    return tree


def _run(ax: Path, td: Path, time: float = 30.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), "--ax", str(ax), "--three-d", str(td), "--time", str(time)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def test_equal_conductivity_is_a_pass(tmp_path: Path) -> None:
    ax = _leg(tmp_path, "ax", "TS_center.csv", "TS_surface.csv", 500.0, 700.0)
    td = _leg(tmp_path, "3d", "TS_center_point.csv", "TS_surface_point.csv", 502.0, 704.0)
    out = _run(ax, td)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "CONDUCTION-EQUIVALENT" in out.stdout
    assert "TS_center_point.csv" in out.stdout  # the glob found the differently-named file


def test_material_core_difference_fails(tmp_path: Path) -> None:
    ax = _leg(tmp_path, "ax", "TS_center.csv", "TS_surface.csv", 500.0, 700.0)
    td = _leg(tmp_path, "3d", "TS_center.csv", "TS_surface.csv", 515.0, 705.0)
    out = _run(ax, td)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "MATERIAL DIFFERENCE" in out.stdout


def test_grey_band_is_inconclusive_not_a_pass(tmp_path: Path) -> None:
    ax = _leg(tmp_path, "ax", "TS_center.csv", "TS_surface.csv", 500.0, 700.0)
    td = _leg(tmp_path, "3d", "TS_center.csv", "TS_surface.csv", 507.0, 703.0)
    out = _run(ax, td)
    assert out.returncode == 0
    assert "INCONCLUSIVE" in out.stdout


def test_short_leg_refuses(tmp_path: Path) -> None:
    ax = _leg(tmp_path, "ax", "TS_center.csv", "TS_surface.csv", 500.0, 700.0, last=10.0)
    td = _leg(tmp_path, "3d", "TS_center.csv", "TS_surface.csv", 501.0, 701.0)
    out = _run(ax, td)
    assert out.returncode == 2
    assert "only reached" in out.stderr


def test_ambiguous_probe_names_refuse(tmp_path: Path) -> None:
    ax = _leg(tmp_path, "ax", "TS_center.csv", "TS_surface.csv", 500.0, 700.0)
    (ax / "TS_center_point.csv").write_text("t,T\n0.0,500\n40.0,500\n", encoding="utf-8")
    td = _leg(tmp_path, "3d", "TS_center.csv", "TS_surface.csv", 501.0, 701.0)
    out = _run(ax, td)
    assert out.returncode == 2
    assert "ambiguous" in out.stderr


def test_missing_tree_refuses(tmp_path: Path) -> None:
    ax = _leg(tmp_path, "ax", "TS_center.csv", "TS_surface.csv", 500.0, 700.0)
    out = _run(ax, tmp_path / "nope")
    assert out.returncode == 2
    assert "not a directory" in out.stderr
