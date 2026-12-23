"""Gate: the six-temperature table must read every quantity AT the requested time.

`--time 30` once printed the 150 s conversions (X up to 53 % at 30 s) because the wood
inventory was read from the file's last row regardless of `--time`.  These legs pin the
time selection on synthetic CSVs so the bug cannot come back unnoticed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "six150_table", ROOT / "scripts" / "experiments" / "six150_table.py"
)
assert SPEC is not None and SPEC.loader is not None
TABLE = importlib.util.module_from_spec(SPEC)
sys.modules["six150_table"] = TABLE
SPEC.loader.exec_module(TABLE)

HEADER = '#,"LBM simulation: park6_T879_3d150_judge, dx=0.001, dt=0.0025, nx=53, ny=53, nz=300"\n'


def _csv(tmp_path: Path, rows: list[tuple[float, float]]) -> Path:
    path = tmp_path / "probe.csv"
    body = "".join(f"{t:.4e},{v:.6e}\n" for t, v in rows)
    path.write_text(HEADER + body, encoding="utf-8")
    return path


def test_wood_is_read_at_the_requested_time(tmp_path: Path) -> None:
    rows = [(0.0, 1.0), (30.0, 0.9), (60.0, 0.7), (150.0, 0.5)]
    path = _csv(tmp_path, rows)
    assert TABLE._read_wood(path, 30.0) == 0.9
    assert TABLE._read_wood(path, 150.0) == 0.5
    # Between samples the last value at or before the time wins (no interpolation).
    assert TABLE._read_wood(path, 90.0) == 0.7


def test_wood_before_the_first_sample_is_none(tmp_path: Path) -> None:
    path = _csv(tmp_path, [(10.0, 0.99), (150.0, 0.5)])
    assert TABLE._read_wood(path, 5.0) is None


def test_missing_file_is_none(tmp_path: Path) -> None:
    assert TABLE._read_wood(tmp_path / "absent.csv", 30.0) is None


def test_point_selects_the_same_way(tmp_path: Path) -> None:
    rows = [(0.0, 305.0), (30.0, 400.0), (150.0, 676.0)]
    path = _csv(tmp_path, rows)
    value, last_t = TABLE._read_point(path, 30.0)
    assert value == 400.0
    assert last_t == 150.0  # last_t reports how far the leg actually got

def _column_module():
    import importlib.util as _iu

    root = Path(__file__).resolve().parents[2]
    spec = _iu.spec_from_file_location(
        "six150_column", root / "scripts" / "experiments" / "six150_column.py"
    )
    assert spec is not None and spec.loader is not None
    mod = _iu.module_from_spec(spec)
    sys.modules["six150_column"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_column_tool_prints_nothing_until_the_leg_reaches_150_s(tmp_path: Path) -> None:
    """A partial leg must not look like a 150 s reading (736 K at t=15 s read 372.68 K)."""
    col = _column_module()
    partial = _csv(tmp_path, [(0.0, 305.0), (5.0, 330.0), (15.0, 372.68)])
    assert col._value(partial) is None
    full = _csv(tmp_path, [(0.0, 305.0), (150.0, 567.37)])
    assert col._value(full) == 567.37


def test_column_tool_tolerates_a_leg_that_runs_past_150_s(tmp_path: Path) -> None:
    """Runs past the horizon still hold a 150 s sample; the old code called that 'no data'."""
    col = _column_module()
    past = _csv(tmp_path, [(0.0, 305.0), (150.0, 567.37), (160.0, 570.1)])
    assert col._value(past) == 567.37
