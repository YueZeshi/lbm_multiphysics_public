"""Role: gate for scripts/experiments/early_surface_budget.py (audit 5.266).

Callers: pytest (fast lane).

The tool turns the measured 879 K surface curve into the capacitive depth each segment
demands. This gate pins the three segment slopes, the non-monotone implied depth that the
argument rests on, and the NO TEETH exits.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "early_surface_budget.py"


def _load():
    spec = importlib.util.spec_from_file_location("early_surface_budget", TOOL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_tool_exists():
    assert TOOL.is_file(), "tool missing: %s" % TOOL


def test_measured_segment_slopes():
    mod = _load()
    rows = mod.read_measured(str(ROOT / "data/reference/park_macro_tga/879K/experiment/temperature_park.csv"))
    slopes = mod.segment_slopes(rows)
    assert slopes[0] == pytest.approx(18.0, abs=0.1)
    assert slopes[1] == pytest.approx(24.0, abs=0.1)
    assert slopes[2] == pytest.approx(9.7, abs=0.1)
    assert slopes[1] > slopes[0], "the acceleration is the whole argument"


def test_implied_depth_is_non_monotone():
    mod = _load()
    rows = mod.read_measured(str(ROOT / "data/reference/park_macro_tga/879K/experiment/temperature_park.csv"))
    meas = mod.segment_slopes(rows)
    depth = [
        mod.net_flux(rows, ta, tb, 879.0, 1.0) / s / mod.DENSE
        for (ta, tb), s in zip(mod.SEGMENTS, meas)
    ]
    assert 0.80 < depth[0] < 0.95
    assert 0.55 < depth[1] < 0.70
    assert depth[1] < depth[0], "the skin must thin as it dries"
    assert depth[2] > depth[0], "then thicken as the front moves inward"


def test_blackbody_scenarios_all_decelerate():
    mod = _load()
    rows = mod.read_measured(str(ROOT / "data/reference/park_macro_tga/879K/experiment/temperature_park.csv"))
    for _, cap in mod.CAPS:
        vals = [mod.net_flux(rows, ta, tb, 879.0, 1.0) / cap for ta, tb in mod.SEGMENTS]
        assert vals[1] < vals[0], "no fixed capacity may accelerate"


def test_no_teeth_on_short_csv(tmp_path):
    p = tmp_path / "short.csv"
    p.write_text("# t, T\n0,300\n5,390\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _load().read_measured(str(p))
    assert exc.value.code == 2


def test_main_runs(capsys):
    mod = _load()
    rc = mod.main([])
    out = capsys.readouterr().out
    assert rc == 0
    assert "implied capacitive depth" in out
    assert "cannot be produced by any (eps, cap) pair" in out
