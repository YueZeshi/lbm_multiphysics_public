"""Role: Gate for `scripts/experiments/curve_align.py` (time-free twin comparison).

Callers: pytest fast lane; the tool feeds the experiment README / audit doc.

The instrument's whole value is the second table: the temperature at MATCHED conversion.
So the gate has to prove (a) the interpolation of "first time X reaches a level" is real,
(b) a level nobody reaches prints `--` instead of borrowing a neighbour, (c) a missing CSV
is NO TEETH rather than a silent half-table.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "curve_align.py"


def _tool():
    spec = importlib.util.spec_from_file_location("curve_align", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("curve_align", module)
    spec.loader.exec_module(module)
    return module


def _leg(root: Path, wood: list[tuple[float, float]], centre: list[tuple[float, float]],
         surface: list[tuple[float, float]] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)

    def dump(name: str, rows: list[tuple[float, float]]) -> None:
        body = "t (s),value\n" + "".join(f"{t:.6e},{v:.10e}\n" for t, v in rows)
        (root / name).write_text(body, encoding="utf-8")

    dump("wood_S_global_integral.csv", wood)
    dump("TS_center_point.csv", centre)
    dump("TS_surface_point.csv", surface if surface is not None else centre)
    return root


def test_matched_conversion_uses_the_first_crossing(tmp_path: Path, capsys) -> None:
    m = _tool()
    # ax burns slower: X reaches 0.10 at t=100; 3D reaches it at t=50.
    ax = _leg(
        tmp_path / "ax",
        [(0.0, 1.0), (50.0, 0.95), (100.0, 0.90), (150.0, 0.80)],
        [(0.0, 300.0), (50.0, 400.0), (100.0, 500.0), (150.0, 600.0)],
    )
    three_d = _leg(
        tmp_path / "3d",
        [(0.0, 1.0), (50.0, 0.90), (100.0, 0.80), (150.0, 0.70)],
        [(0.0, 300.0), (50.0, 420.0), (100.0, 520.0), (150.0, 620.0)],
    )
    assert m.main(["--ax", str(ax), "--3d", str(three_d)]) == 0
    out = capsys.readouterr().out
    rows = [ln for ln in out.splitlines() if ln.startswith("| 10% |")]
    assert rows, out
    cells = [c.strip() for c in rows[0].split("|")]
    assert float(cells[2]) == pytest.approx(100.0, abs=0.5)   # ax crosses at 100 s
    assert float(cells[3]) == pytest.approx(50.0, abs=0.5)    # 3D crosses at 50 s
    assert float(cells[4]) == pytest.approx(500.0, abs=0.5)   # T_c at that instant
    assert float(cells[5]) == pytest.approx(420.0, abs=0.5)


def test_unreached_level_prints_dashes(tmp_path: Path, capsys) -> None:
    m = _tool()
    ax = _leg(tmp_path / "ax", [(0.0, 1.0), (50.0, 0.99), (100.0, 0.98)],
              [(0.0, 300.0), (50.0, 350.0), (100.0, 400.0)])
    three_d = _leg(tmp_path / "3d", [(0.0, 1.0), (50.0, 0.98), (100.0, 0.97)],
                   [(0.0, 300.0), (50.0, 350.0), (100.0, 400.0)])
    assert m.main(["--ax", str(ax), "--3d", str(three_d)]) == 0
    out = capsys.readouterr().out
    row = [ln for ln in out.splitlines() if ln.startswith("| 40% |")][0]
    cells = [c.strip() for c in row.split("|")]
    assert cells[2] == "--" and cells[3] == "--" and cells[6] == "--"


def test_missing_csv_has_no_teeth(tmp_path: Path, capsys) -> None:
    m = _tool()
    ax = _leg(tmp_path / "ax", [(0.0, 1.0), (50.0, 0.95), (100.0, 0.90)],
              [(0.0, 300.0), (100.0, 400.0)])
    three_d = _leg(tmp_path / "3d", [(0.0, 1.0), (50.0, 0.95), (100.0, 0.90)],
                   [(0.0, 300.0), (100.0, 400.0)])
    (three_d / "TS_center_point.csv").unlink()
    assert m.main(["--ax", str(ax), "--3d", str(three_d)]) == 2
    assert "NO TEETH" in capsys.readouterr().err


def test_monotone_time_is_enforced(tmp_path: Path, capsys) -> None:
    m = _tool()
    ax = _leg(tmp_path / "ax", [(0.0, 1.0), (50.0, 0.95), (40.0, 0.90)],
              [(0.0, 300.0), (100.0, 400.0), (150.0, 400.0)])
    three_d = _leg(tmp_path / "3d", [(0.0, 1.0), (50.0, 0.95), (100.0, 0.90)],
                   [(0.0, 300.0), (100.0, 400.0), (150.0, 400.0)])
    assert m.main(["--ax", str(ax), "--3d", str(three_d)]) == 2
    assert "not strictly increasing" in capsys.readouterr().err


def test_identical_legs_give_rate_ratio_one(tmp_path: Path, capsys) -> None:
    """The rate-at-matched-surface-temperature table must read 1.000 for identical legs.

    A ratio that is not 1.0 here would mean the tool is comparing two different instants,
    which would quietly turn a "same rate law" claim into an artefact.
    """
    m = _tool()
    wood = [(0.0, 1.0), (25.0, 0.99), (50.0, 0.95), (75.0, 0.85), (100.0, 0.70)]
    surface = [(0.0, 300.0), (25.0, 400.0), (50.0, 500.0), (75.0, 600.0), (100.0, 700.0)]
    ax = _leg(tmp_path / "ax", wood, [(t, 300.0 + 2.0 * t) for t, _ in wood], surface)
    three_d = _leg(tmp_path / "3d", wood, [(t, 300.0 + 2.0 * t) for t, _ in wood], surface)
    assert m.main(["--ax", str(ax), "--3d", str(three_d), "--surface-levels", "500"]) == 0
    row = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("| 500 |")][0]
    cells = [c.strip() for c in row.split("|")]
    assert cells[4] == "1.000"
    assert float(cells[2]) == pytest.approx(float(cells[3]), rel=1e-9)


def test_unreached_surface_level_prints_dashes(tmp_path: Path, capsys) -> None:
    m = _tool()
    wood = [(0.0, 1.0), (25.0, 0.99), (50.0, 0.95), (75.0, 0.90)]
    surface = [(0.0, 300.0), (25.0, 400.0), (50.0, 450.0), (75.0, 500.0)]
    ax = _leg(tmp_path / "ax", wood, [(t, 300.0 + t) for t, _ in wood], surface)
    three_d = _leg(tmp_path / "3d", wood, [(t, 300.0 + t) for t, _ in wood], surface)
    assert m.main(["--ax", str(ax), "--3d", str(three_d), "--surface-levels", "640"]) == 0
    row = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("| 640 |")][0]
    cells = [c.strip() for c in row.split("|")]
    assert cells[2] == "--" and cells[3] == "--" and cells[4] == "--"
