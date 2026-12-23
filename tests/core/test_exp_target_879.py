"""Role: pin the 879 K reference-selection facts that the acceptance narrative depends on.

Callers: pytest (fast lane); docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md sec. 5.229.

These are not solver tests -- they read the archived reference tree and the remark rows of
scripts/experiments/exp_target_879.py. The point is that a *future* edit (a re-exported reference, a
renamed column) cannot silently turn "of3d is hotter than the experiment" or "of3d is frozen after
200 s" into an unchecked claim. Teeth: every leg asserts the file parses with a minimum row count
first, so an empty file fails loudly instead of vacuously passing.
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data" / "reference" / "park_macro_tga" / "879K"
FURNACE_K = 879.0
MIN_ROWS = 50


def _load_tool():
    path = ROOT / "scripts" / "experiments" / "exp_target_879.py"
    spec = importlib.util.spec_from_file_location("exp_target_879", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("exp_target_879", mod)
    spec.loader.exec_module(mod)
    return mod


def _probe_rows(tag):
    path = REF / tag / "temperature_probes_1s.csv"
    rows = []
    for row in csv.reader(path.open(encoding="utf-8")):
        if not row or row[0].startswith("#"):
            continue
        try:
            rows.append((float(row[0]), float(row[6])))
        except (ValueError, IndexError):
            continue
    return rows


def _yields_rows(tag):
    path = REF / tag / "mass_yields.csv"
    rows = []
    for row in csv.reader(path.open(encoding="utf-8")):
        if not row or row[0].startswith("#"):
            continue
        try:
            rows.append((float(row[0]), float(row[5])))
        except (ValueError, IndexError):
            continue
    return rows


def test_reference_tree_parses():
    for tag in ("of3d", "ofax"):
        assert len(_probe_rows(tag)) >= MIN_ROWS, tag
        assert len(_yields_rows(tag)) >= MIN_ROWS, tag
    exp = (REF / "experiment" / "temperature_park.csv")
    assert exp.exists()
    n = sum(1 for r in csv.reader(exp.open(encoding="utf-8")) if r and not r[0].startswith("#"))
    assert n >= MIN_ROWS


def test_experiment_surface_stays_below_the_furnace():
    rows = []
    for row in csv.reader((REF / "experiment" / "temperature_park.csv").open(encoding="utf-8")):
        if not row or row[0].startswith("#"):
            continue
        try:
            rows.append((float(row[0]), float(row[1])))
        except (ValueError, IndexError):
            continue
    assert len(rows) >= MIN_ROWS
    t_peak, v_peak = max(((t, v) for t, v in rows if t <= 360.0), key=lambda p: p[1])
    assert v_peak < FURNACE_K, (t_peak, v_peak)
    assert 840.0 < v_peak < 879.0, (t_peak, v_peak)


def test_of3d_surface_exceeds_both_the_experiment_and_the_furnace():
    rows = _probe_rows("of3d")
    assert len(rows) >= MIN_ROWS
    t_peak, v_peak = max(((t, v) for t, v in rows if t <= 360.0), key=lambda p: p[1])
    assert v_peak > FURNACE_K + 5.0, (t_peak, v_peak)


def test_reference_yields_are_frozen_after_the_stall():
    for tag, last_ok in (("of3d", 200.0), ("ofax", 260.0)):
        rows = _yields_rows(tag)
        assert len(rows) >= MIN_ROWS, tag
        final = rows[-1][1]
        last_change = rows[0][0]
        for t, v in rows:
            if abs(v - final) > 1e-9:
                last_change = t
        assert last_change <= last_ok + 1e-9, (tag, last_change)


def test_tool_teeth_fire_on_missing_reference(tmp_path, monkeypatch, capsys):
    mod = _load_tool()
    monkeypatch.setattr(mod, "REF", tmp_path)
    with pytest.raises(SystemExit) as exc:
        mod.main(["--times", "150"])
    assert exc.value.code == 2
    assert "NO TEETH" in capsys.readouterr().out
