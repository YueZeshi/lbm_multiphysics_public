"""Role: Teeth for `scripts/experiments/curve_shift_gate.py`.

Callers: `make test-fast` (default lane) and anyone editing the gate's thresholds.

The point of the tool is to settle a PRE-REGISTERED question, so the gate must prove
three things: a pure time shift is accepted, a genuine rate difference is rejected, and
an unusable input refuses to answer at all (rather than printing a verdict from nothing).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "curve_shift_gate.py"


def _load():
    spec = importlib.util.spec_from_file_location("curve_shift_gate", TOOL)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["curve_shift_gate"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write(tmp: Path, name: str, rows: list[tuple[float, float]]) -> Path:
    tree = tmp / name
    tree.mkdir(parents=True, exist_ok=True)
    out = tree / "wood_S_global_integral.csv"
    text = "\n".join(f"{t:.3f},{m:.6e}" for t, m in rows) + "\n"
    out.write_text(text, encoding="utf-8")
    return tree


M0 = 5.4056e-03


def _ramp(start: float, slope_per_s: float, t_max: float = 150.0, step: float = 1.0):
    rows = []
    t = 0.0
    while t <= t_max + 1e-9:
        x = max(0.0, slope_per_s * (t - start))
        rows.append((t, M0 * (1.0 - min(x, 0.99))))
        t += step
    return rows


def test_pure_time_shift_is_accepted(tmp_path: Path) -> None:
    gate = _load()
    ax = _write(tmp_path, "ax", _ramp(50.0, 0.2 / 100.0))
    d3 = _write(tmp_path, "d3", _ramp(40.0, 0.2 / 100.0))
    assert gate.main(["--ax", str(ax), "--three-d", str(d3)]) == 0


def test_rate_difference_is_rejected(tmp_path: Path) -> None:
    gate = _load()
    ax = _write(tmp_path, "ax", _ramp(50.0, 0.2 / 100.0))
    d3 = _write(tmp_path, "d3", _ramp(40.0, 0.4 / 100.0))
    assert gate.main(["--ax", str(ax), "--three-d", str(d3)]) == 1


def test_missing_tree_refuses_to_answer(tmp_path: Path) -> None:
    gate = _load()
    ax = _write(tmp_path, "ax", _ramp(50.0, 0.2 / 100.0))
    with pytest.raises(SystemExit) as exc:
        gate.main(["--ax", str(ax), "--three-d", str(tmp_path / "nope")])
    assert "NO TEETH" in str(exc.value)


def test_non_monotone_time_refuses_to_answer(tmp_path: Path) -> None:
    gate = _load()
    ax = _write(tmp_path, "ax", _ramp(50.0, 0.2 / 100.0))
    bad = _write(tmp_path, "d3", [(0.0, M0), (10.0, M0 * 0.9), (5.0, M0 * 0.8)])
    with pytest.raises(SystemExit) as exc:
        gate.main(["--ax", str(ax), "--three-d", str(bad)])
    assert "not strictly increasing" in str(exc.value)


def test_zero_initial_mass_refuses_to_answer(tmp_path: Path) -> None:
    gate = _load()
    ax = _write(tmp_path, "ax", _ramp(50.0, 0.2 / 100.0))
    bad = _write(tmp_path, "d3", [(0.0, 0.0), (10.0, 1.0), (20.0, 0.5)])
    with pytest.raises(SystemExit) as exc:
        gate.main(["--ax", str(ax), "--three-d", str(bad)])
    assert "m(0)" in str(exc.value)


def test_explicit_lag_overrides_the_onset_measurement(tmp_path: Path) -> None:
    gate = _load()
    ax = _write(tmp_path, "ax", _ramp(50.0, 0.2 / 100.0))
    d3 = _write(tmp_path, "d3", _ramp(40.0, 0.2 / 100.0))
    # a deliberate wrong lag must break the agreement (the tool must not silently
    # re-measure the lag when one is given)
    assert gate.main(["--ax", str(ax), "--three-d", str(d3), "--lag", "25"]) == 1
    assert gate.main(["--ax", str(ax), "--three-d", str(d3), "--lag", "10"]) == 0
