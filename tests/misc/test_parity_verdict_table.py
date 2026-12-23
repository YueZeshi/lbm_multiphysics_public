"""Role: Gate for `scripts/experiments/parity_verdict_table.py`.

Callers: pytest fast lane. The table is quoted by the acceptance-criteria proposal, so it
must (a) really read the trees, (b) PASS a pure clock shift, (c) FAIL a real difference and
name the criterion, (d) refuse when there is nothing to read.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts/experiments/parity_verdict_table.py"


def _leg(root: Path, tag: str, side: str, *, d_ts: float, d_core: float, t0: float, tau: float) -> None:
    leg = root / f"{tag}_{side}150" / tag
    leg.mkdir(parents=True, exist_ok=True)
    ts, tc = [], []
    wood = []
    for t in range(0, 151, 10):
        ts.append(f"{float(t):.6e},{(500.0 + d_ts if side == '3d' else 500.0):.10e}")
        tc.append(f"{float(t):.6e},{(400.0 + d_core if side == '3d' else 400.0):.10e}")
        w = 5.4056e-03 if t <= t0 else 5.4056e-03 * pow(2.718281828459045, -(t - t0) / tau)
        wood.append(f"{float(t):.6e},{w:.10e}")
    (leg / "TS_surface_point.csv").write_text("\n".join(ts) + "\n", encoding="utf-8")
    (leg / "TS_center_point.csv").write_text("\n".join(tc) + "\n", encoding="utf-8")
    (leg / "wood_S_global_integral.csv").write_text("\n".join(wood) + "\n", encoding="utf-8")


def _run(root: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), "--root", str(root), *extra],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )


def test_pure_clock_shift_passes(tmp_path: Path) -> None:
    # Same physics, 3D ignites 10 s earlier: same-time dX is large, clock-free dX is ~0.
    _leg(tmp_path, "T783", "ax", d_ts=0.0, d_core=0.0, t0=60.0, tau=20.0)
    _leg(tmp_path, "T783", "3d", d_ts=0.0, d_core=0.0, t0=50.0, tau=20.0)
    # t = 70 s sits on the steep part; by 150 s both curves have saturated, where a 10 s
    # shift is only ~0.4 pp and the assertion below would be a vacuous pass.
    res = _run(tmp_path, "--time", "70")
    assert res.returncode == 0, res.stdout + res.stderr
    row = [ln for ln in res.stdout.split("\n") if ln.startswith("| 783 |")][0]
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[-1] == "PASS", row
    assert float(cells[3]) > 2.0, row      # same-time difference is real
    assert abs(float(cells[5])) < 2.0, row  # but the clock-free difference is not


def test_out_of_band_surface_fails_and_names_the_criterion(tmp_path: Path) -> None:
    _leg(tmp_path, "T831", "ax", d_ts=0.0, d_core=0.0, t0=60.0, tau=20.0)
    _leg(tmp_path, "T831", "3d", d_ts=40.0, d_core=0.0, t0=60.0, tau=20.0)
    res = _run(tmp_path)
    assert res.returncode == 1, res.stdout
    assert "FAIL" in res.stdout and "surf" in res.stdout


def test_missing_root_is_no_teeth(tmp_path: Path) -> None:
    res = _run(tmp_path / "nope")
    assert res.returncode == 2
    assert "NO TEETH" in res.stderr


def test_empty_root_is_no_teeth(tmp_path: Path) -> None:
    res = _run(tmp_path)
    assert res.returncode == 2
    assert "NO TEETH" in res.stderr


def test_a_leg_with_no_sample_at_the_requested_time_is_not_a_pass(tmp_path: Path) -> None:
    """A still-running leg buffered its CSV: that is "not measured", never "PASS".

    Found by dry-running `--layout long` before the 300 s legs landed: every column printed
    `--` and the verdict printed PASS. A green over an empty table is the same failure mode
    as the earlier `BITWISE IDENTICAL` over two initial states.
    """
    _leg(tmp_path, "T783", "ax", d_ts=0.0, d_core=0.0, t0=60.0, tau=40.0)
    _leg(tmp_path, "T783", "3d", d_ts=0.0, d_core=0.0, t0=60.0, tau=40.0)
    # The 3D leg exists but has written nothing yet.
    (tmp_path / "T783_3d150" / "T783" / "TS_surface_point.csv").write_text("", encoding="utf-8")
    result = _run(tmp_path)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "n/a (missing surface)" in result.stdout
    assert "PASS" not in result.stdout
    assert "NO TEETH" in result.stderr


def test_long_layout_resolves_the_300s_trees(tmp_path: Path) -> None:
    """`--layout long` must read `<root>/<TAG>_{ax,3d}300`, not the 150 s trees."""
    for side in ("ax", "3d"):
        leg = tmp_path / f"T879_{side}300"
        leg.mkdir(parents=True, exist_ok=True)
        ts = "\n".join(
            f"{float(t):.6e},{(700.0 + (5.0 if side == '3d' else 0.0)):.10e}" for t in range(0, 301, 30)
        )
        tc = "\n".join(
            f"{float(t):.6e},{(500.0 + (1.0 if side == '3d' else 0.0)):.10e}" for t in range(0, 301, 30)
        )
        wood = "\n".join(f"{float(t):.6e},5.4056e-03" for t in range(0, 301, 30))
        (leg / "TS_surface_point.csv").write_text(ts + "\n", encoding="utf-8")
        (leg / "TS_center_point.csv").write_text(tc + "\n", encoding="utf-8")
        (leg / "wood_S_global_integral.csv").write_text(wood + "\n", encoding="utf-8")
    result = _run(tmp_path, "--layout", "long", "--time", "300")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "t = 300 s" in result.stdout
    assert "| 879 | +5.00 | +1.00 |" in result.stdout
