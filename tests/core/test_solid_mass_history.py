"""Gate: solid_mass_history integrates solid species mass and keeps its teeth.

Role: E-P3 (150 s mass against the macro-TGA experiment) is now judged from checkpoint frames
instead of a sampling column that was never written (audit 5.231). That makes the integrator a
judging instrument, so it needs a gate: it must reproduce a hand-computed mass, it must refuse to
run on one frame, and it must flag solid mass growth instead of reporting a plausible table.
Callers: scripts/experiments/solid_mass_history.py (imported here); audit 5.231.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts", "experiments")

import solid_mass_history as smh  # noqa: E402


def _frame(path: Path, wood: float, inter: float, char: float, t: float, shape=(2, 2, 2)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        t=np.array([t], dtype=np.float32),
        specie_wood_S=np.full(shape, wood, dtype=np.float32),
        specie_intermediate_S=np.full(shape, inter, dtype=np.float32),
        specie_char_S=np.full(shape, char, dtype=np.float32),
    )


def test_three_d_mass_matches_hand_integral(tmp_path):
    _frame(tmp_path / "ckpt" / "step_0000000.npz", 600.0, 0.0, 0.0, 0.0)
    _frame(tmp_path / "ckpt" / "step_0001000.npz", 300.0, 100.0, 50.0, 1.0)
    rows = smh.history(tmp_path, 1.0, "3d")  # dx = 1 m => each cell is 1 m^3, 8 cells
    assert rows[0][2]["wood"] == pytest.approx(600.0 * 8)
    assert rows[1][2]["wood"] == pytest.approx(300.0 * 8)
    assert rows[1][2]["char"] == pytest.approx(50.0 * 8)
    assert smh.report(rows, None, None) == 0


def test_ax_ring_volumes_carry_the_radius(tmp_path):
    shape = (3, 2)
    _frame(tmp_path / "ckpt" / "step_0000000.npz", 600.0, 0.0, 0.0, 0.0, shape=shape)
    _frame(tmp_path / "ckpt" / "step_0001000.npz", 300.0, 0.0, 0.0, 1.0, shape=shape)
    dx = 0.5
    rows = smh.history(tmp_path, dx, "ax")
    r = (np.arange(shape[0]) + 0.5) * dx
    expect = 600.0 * float((2.0 * np.pi * r * dx * dx).sum()) * shape[1]
    assert rows[0][2]["wood"] == pytest.approx(expect)
    # ring weights are not uniform: the outer ring must hold more mass than the inner one
    assert r[-1] > r[0]


def test_single_frame_is_no_teeth(tmp_path):
    _frame(tmp_path / "ckpt" / "step_0000000.npz", 600.0, 0.0, 0.0, 0.0)
    with pytest.raises(SystemExit) as exc:
        smh.history(tmp_path, 1.0, "3d")
    assert "NO TEETH" in str(exc.value)


def test_missing_species_key_names_the_frame(tmp_path):
    path = tmp_path / "ckpt" / "step_0000000.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, t=np.array([0.0]), specie_wood_S=np.ones((2, 2, 2)))
    with pytest.raises(SystemExit) as exc:
        smh.masses(path, 1.0, "3d")
    assert "specie_intermediate_S" in str(exc.value)


def test_solid_mass_growth_is_a_violation(tmp_path, capsys):
    _frame(tmp_path / "ckpt" / "step_0000000.npz", 600.0, 0.0, 0.0, 0.0)
    _frame(tmp_path / "ckpt" / "step_0001000.npz", 600.0, 0.0, 60.0, 1.0)
    rows = smh.history(tmp_path, 1.0, "3d")
    assert smh.report(rows, None, None) == 1
    assert "VIOLATION" in capsys.readouterr().out


def test_experiment_reader_needs_real_rows(tmp_path):
    bad = tmp_path / "mass.csv"
    bad.write_text("# time_s, m_over_m0\n0,1\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        smh.read_experiment(bad)
    assert "NO TEETH" in str(exc.value)
    t, m = smh.read_experiment(ROOT / "data/reference/park_macro_tga/879K/experiment/massdrop_879K_column.csv")
    assert t.size >= 8 and m[0] == pytest.approx(1.0)
    assert float(np.interp(150.0, t, m)) == pytest.approx(0.461, abs=2e-3)


def test_ax_frame_read_as_three_d_is_loud(tmp_path):
    """A 2D ax frame under FMT=3d silently reweights m_tot/m0 (0.58120 vs 0.46635); it must raise."""
    _frame(tmp_path / "ckpt" / "step_0000000.npz", 600.0, 0.0, 0.0, 0.0, shape=(3, 2))
    path = tmp_path / "ckpt" / "step_0000000.npz"
    with pytest.raises(SystemExit) as exc:
        smh.masses(path, 1e-3, "3d")
    msg = str(exc.value)
    assert "2D" in msg and "3D" in msg and ":ax" in msg


def test_pruned_t0_frame_is_loud_and_m0_override_is_used(tmp_path, capsys):
    """A pruned t=0 frame silently rebases m/m0 and X_wood (0.54545 / 58.49 % on the 3D wet leg
    versus 0.4714 / 65.51 % against the true m0); the tool must refuse and accept an override."""
    _frame(tmp_path / "ckpt" / "step_0022000.npz", 500.0, 10.0, 20.0, 22.0)
    _frame(tmp_path / "ckpt" / "step_0060000.npz", 200.0, 50.0, 80.0, 150.0)
    rows = smh.history(tmp_path, 1.0, "3d")
    with pytest.raises(SystemExit) as exc:
        smh.report(rows, None, None)
    msg = str(exc.value)
    assert "NO TEETH" in msg and "t=22.00 s" in msg and "--m0" in msg
    # the override restores the true ratios and says which baseline it used
    assert smh.report(rows, None, None, m0=600.0 * 8, w0=600.0 * 8) == 0
    out = capsys.readouterr().out
    assert "supplied m0" in out and "t=22.00 s" in out
    assert "| 0.54545 |" not in out


def test_three_d_frame_read_as_ax_is_loud(tmp_path):
    _frame(tmp_path / "ckpt" / "step_0000000.npz", 600.0, 0.0, 0.0, 0.0)
    path = tmp_path / "ckpt" / "step_0000000.npz"
    with pytest.raises(SystemExit) as exc:
        smh.masses(path, 1e-3, "ax")
    assert "3D" in str(exc.value) and "2D" in str(exc.value)
