"""Role: Gate for `scripts/experiments/ignition_onset.py` (the ignition-clock instrument).

Callers: pytest fast lane; the tool feeds README §8.37 and the audit doc §3.4.

The instrument exists because "the two sides ignite at different times" was an assertion.
So the gate has to prove three things: the crossing time is really interpolated (not just
"first sample above the level"), the lag is signed 3D − ax, and the tool refuses to print
a table when the CSV cannot support one (missing file, too few samples, non-monotone time,
non-positive initial mass).  Every leg builds its CSV by hand.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "ignition_onset.py"


def _tool():
    spec = importlib.util.spec_from_file_location("ignition_onset", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("ignition_onset", module)
    spec.loader.exec_module(module)
    return module


def _csv(path: Path, rows: list[tuple[float, float]]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    body = "t (s),wood (kg)\n" + "".join(f"{t:.6e},{m:.10e}\n" for t, m in rows)
    (path / "wood_S_global_integral.csv").write_text(body, encoding="utf-8")
    return path


def test_crossing_time_is_interpolated_not_snapped(tmp_path: Path) -> None:
    m = _tool()
    # X goes 0 -> 0.5 between t=10 and t=20, so X=0.25 sits exactly at t=15.0.
    curve = m.conversion_curve([(0.0, 1.0), (10.0, 1.0), (20.0, 0.5), (30.0, 0.4)])
    assert m.crossing_time(curve, 0.25) == pytest.approx(15.0)
    # 1 % lands just after the flat stretch: 0 -> 0.5 over 10..20 s => t = 10 + 0.02*10.
    assert m.crossing_time(curve, 0.01) == pytest.approx(10.2)
    # The curve ends at X = 0.6, so anything above that is "never reached".
    assert m.crossing_time(curve, 0.65) is None
    # A level at or below the first sample returns the first timestamp, not None.
    assert m.crossing_time(curve, 0.0) == pytest.approx(0.0)


def test_lag_is_signed_3d_minus_ax(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = _tool()
    ax = _csv(
        tmp_path / "ax",
        [(0.0, 1.0), (50.0, 1.0), (100.0, 0.5), (150.0, 0.2)],
    )
    three_d = _csv(
        tmp_path / "3d",
        [(0.0, 1.0), (40.0, 1.0), (90.0, 0.5), (150.0, 0.1)],
    )
    assert m.main(["--ax", str(ax), "--3d", str(three_d)]) == 0
    out = capsys.readouterr().out
    assert "| t@1% |" in out
    # 3D reaches every threshold earlier, so the lag column must be negative.
    # Row shape: "| t@1% | ax | 3d | lag |" => cells[4] is the lag.
    lag_cells = [line for line in out.splitlines() if line.startswith("| t@")]
    assert lag_cells, out
    signed = [cell.split("|")[4].strip() for cell in lag_cells if cell.split("|")[4].strip() != "--"]
    assert signed, out
    for value in signed:
        assert float(value) < 0.0, out


def test_missing_tree_has_no_teeth(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = _tool()
    ax = _csv(tmp_path / "ax", [(0.0, 1.0), (10.0, 0.9), (20.0, 0.8)])
    code = m.main(["--ax", str(ax), "--3d", str(tmp_path / "nope")])
    assert code == 2
    assert "NO TEETH" in capsys.readouterr().err


def test_non_monotone_time_has_no_teeth(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = _tool()
    ax = _csv(tmp_path / "ax", [(0.0, 1.0), (10.0, 0.9), (10.0, 0.8)])
    three_d = _csv(tmp_path / "3d", [(0.0, 1.0), (10.0, 0.9), (20.0, 0.8)])
    code = m.main(["--ax", str(ax), "--3d", str(three_d)])
    assert code == 2
    assert "not strictly increasing" in capsys.readouterr().err


def test_zero_initial_mass_has_no_teeth(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = _tool()
    ax = _csv(tmp_path / "ax", [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    three_d = _csv(tmp_path / "3d", [(0.0, 1.0), (10.0, 0.9), (20.0, 0.8)])
    code = m.main(["--ax", str(ax), "--3d", str(three_d)])
    assert code == 2
    assert "not positive" in capsys.readouterr().err


def test_too_few_samples_has_no_teeth(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = _tool()
    ax = _csv(tmp_path / "ax", [(0.0, 1.0), (10.0, 0.9)])
    three_d = _csv(tmp_path / "3d", [(0.0, 1.0), (10.0, 0.9), (20.0, 0.8)])
    code = m.main(["--ax", str(ax), "--3d", str(three_d)])
    assert code == 2
    assert "fewer than 3 samples" in capsys.readouterr().err


def _surface(path: Path, rows: list[tuple[float, float]]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    body = "t (s),T (K)\n" + "".join(f"{t:.6e},{v:.6e}\n" for t, v in rows)
    (path / "TS_surface_point.csv").write_text(body, encoding="utf-8")
    return path


def test_surface_temperature_at_crossing_is_interpolated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The discriminator must be readable: T_surf at the moment X crosses a level.

    ax crosses X=1 % at t=51 (T=402 K) and 3D at t=41 (T=382 K), so the row must show
    those two numbers and a signed 3D−ax difference.  If this leg ever prints the
    end-of-run temperature instead, the "same kinetics" argument loses its support.
    """
    m = _tool()
    ax = _csv(tmp_path / "ax", [(0.0, 1.0), (50.0, 1.0), (100.0, 0.5), (150.0, 0.2)])
    three_d = _csv(tmp_path / "3d", [(0.0, 1.0), (40.0, 1.0), (90.0, 0.5), (150.0, 0.1)])
    _surface(ax, [(0.0, 300.0), (50.0, 400.0), (100.0, 500.0), (150.0, 600.0)])
    _surface(three_d, [(0.0, 300.0), (40.0, 380.0), (90.0, 480.0), (150.0, 580.0)])
    assert m.main(["--ax", str(ax), "--3d", str(three_d)]) == 0
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.startswith("| T_surf @ 1%")]
    assert rows, out
    cells = [cell.strip() for cell in rows[0].split("|")]
    ax_t, td_t = float(cells[2]), float(cells[3])
    assert ax_t == pytest.approx(402.0, abs=0.5)
    assert td_t == pytest.approx(382.0, abs=0.5)
    assert float(cells[4]) == pytest.approx(td_t - ax_t, abs=1e-6)


def test_missing_surface_csv_costs_only_the_enrichment_column(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing surface probe must NOT sink the timing table — but it must say so."""
    m = _tool()
    ax = _csv(tmp_path / "ax", [(0.0, 1.0), (50.0, 1.0), (100.0, 0.5)])
    three_d = _csv(tmp_path / "3d", [(0.0, 1.0), (40.0, 1.0), (90.0, 0.5)])
    _surface(ax, [(0.0, 300.0), (50.0, 400.0), (100.0, 500.0)])
    assert m.main(["--ax", str(ax), "--3d", str(three_d)]) == 0
    captured = capsys.readouterr()
    assert "T_surf column unavailable for '3d'" in captured.out
    assert "| t@1% |" in captured.out  # the timing table still printed
    assert "| T_surf @ 1%" not in captured.out


def test_surface_column_can_be_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    m = _tool()
    ax = _csv(tmp_path / "ax", [(0.0, 1.0), (50.0, 1.0), (100.0, 0.5)])
    three_d = _csv(tmp_path / "3d", [(0.0, 1.0), (40.0, 1.0), (90.0, 0.5)])
    assert m.main(["--ax", str(ax), "--3d", str(three_d), "--surface-csv", ""]) == 0
    assert "T_surf" not in capsys.readouterr().out
