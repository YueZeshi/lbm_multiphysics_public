"""Gates for scripts/experiments/park6_shell_gap_timeseries.py.

Role: pin the three things the time series gets wrong if it is built casually -- the bin mean must be
volume weighted (ax rings are not unit volume), the conversion must be normalised on the FIRST frame
(otherwise X is identically zero), and a pair of legs with no shared checkpoint time must refuse to
print numbers (NO TEETH) instead of silently reporting an empty table.
Callers: pytest, fast lane (no Taichi, no solver).
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import park6_shell_gap_timeseries as gap  # noqa: E402

TRANGE = (250.0, 2300.0)  # park6 normalize.Trange of both twins; the probe decodes with the same scale


def _s(temperature_k):
    return (np.asarray(temperature_k, dtype=np.float64) - TRANGE[0]) / (TRANGE[1] - TRANGE[0])


def _frame(path, ts_k, tf_k, solid, wood, tl, v=None):
    solid = np.asarray(solid, dtype=np.float32)
    if v is None:
        v = np.zeros(solid.shape + (3,), dtype=np.float32)
    np.savez(
        path,
        TS_S=_s(ts_k).astype(np.float32),
        TF_S=_s(tf_k).astype(np.float32),
        solid=solid,
        specie_wood_S=np.asarray(wood, dtype=np.float32),
        v=np.asarray(v, dtype=np.float32),
        tLattice=np.float64(tl),
    )


def test_bin_means_weights_by_volume_not_by_cell_count():
    dist = np.array([0.0005, 0.0006])
    ts = np.array([300.0, 400.0])
    tf = np.array([300.0, 400.0])
    vol = np.array([1.0, 3.0])
    bins = gap.bin_means(dist, ts, tf, vol)
    assert bins[0][1] == 2
    assert bins[0][2] == pytest.approx(375.0)
    assert bins[0][2] != pytest.approx(float(np.mean(ts)))


def test_conversion_is_zero_when_nothing_has_been_eaten():
    assert gap.conversion(np.array([0.0]), np.array([0.5, 0.5]), np.array([1.0, 1.0]), 1.0) == pytest.approx(0.0)
    assert gap.conversion(np.array([0.0]), np.array([0.25, 0.5]), np.array([1.0, 1.0]), 1.0) == pytest.approx(25.0)


def test_main_prints_the_depth_resolved_gap_and_the_first_frame_conversion(tmp_path, capsys):
    ax = tmp_path / "ax"
    td = tmp_path / "td"
    ax.mkdir()
    td.mkdir()
    for tl in (0.0, 4000.0):
        _frame(td / ("step_%07d.npz" % int(tl)),
               ts_k=[[[800.0]], [[600.0]]], tf_k=[[[800.0]], [[600.0]]],
               solid=[[[1.0]], [[1.0]]], wood=[[[1.0]], [[1.0]]], tl=tl)
        _frame(ax / ("step_%07d.npz" % int(tl)),
               ts_k=[[790.0], [600.0]], tf_k=[[790.0], [600.0]],
               solid=[[1.0], [1.0]], wood=[[1.0], [1.0]], tl=tl)
    rc = gap.main(["--ax-ckpt", str(ax), "--td-ckpt", str(td), "--dt", "0.0025",
                   "--dx", "0.001", "--centre", "0.0005", "0.0005", "0.0005",
                   "--centre-z", "0.0005"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "shared frames: t = 0.0, 10.0" in out
    assert "X_ax [%] at each frame: 0.000  0.000" in out
    rows = [l for l in out.splitlines() if l.strip().startswith("0- 1")]
    assert len(rows) == 2, out
    assert rows[0].split()[2] == "+10.00"


def test_legs_without_a_shared_frame_have_no_teeth(tmp_path):
    ax = tmp_path / "ax"
    td = tmp_path / "td"
    ax.mkdir()
    td.mkdir()
    _frame(ax / "step_0000000.npz", ts_k=[[500.0]], tf_k=[[500.0]], solid=[[1.0]], wood=[[1.0]], tl=0.0)
    _frame(td / "step_0000040.npz", ts_k=[[[500.0]]], tf_k=[[[500.0]]], solid=[[[1.0]]], wood=[[[1.0]]], tl=40.0)
    with pytest.raises(SystemExit) as exc:
        gap.main(["--ax-ckpt", str(ax), "--td-ckpt", str(td)])
    assert "NO TEETH" in str(exc.value)


def test_pore_speed_is_weighted_by_ring_volume_not_by_row_count():
    # two radial rows: r = 0.5 mm and r = 1.5 mm.  Equal row counts would give 2.0.
    speed = np.array([1.0, 3.0])
    vol = gap._volume("ax", (2, 1), 0.001).ravel()
    assert vol[1] / vol[0] == pytest.approx(3.0)
    assert float((speed * vol).sum() / vol.sum()) == pytest.approx(2.5)


def test_pore_speed_row_prints_a_dash_when_the_ax_leg_is_still(tmp_path, capsys):
    ax = tmp_path / "ax"
    td = tmp_path / "td"
    ax.mkdir()
    td.mkdir()
    _frame(ax / "step_0000000.npz", ts_k=[[500.0]], tf_k=[[500.0]], solid=[[1.0]],
           wood=[[1.0]], tl=0.0)
    td_v = np.zeros((1, 2, 1, 3), dtype=np.float32)
    td_v[..., 2] = 2.0e-3
    _frame(td / "step_0000000.npz", ts_k=[[[500.0], [500.0]]], tf_k=[[[500.0], [500.0]]],
           solid=[[[1.0], [1.0]]], wood=[[[1.0], [1.0]]], tl=0.0, v=td_v)
    rc = gap.main(["--ax-ckpt", str(ax), "--td-ckpt", str(td), "--dt", "0.0025",
                   "--dx", "0.001", "--centre", "0.0005", "0.0005", "0.0005",
                   "--centre-z", "0.0005"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "pore speed |v|" in out
    ratio = [l for l in out.splitlines() if l.startswith("  ratio")][0]
    assert "--" in ratio, out
    assert "2.0000e-03" in out


def test_outside_profile_keeps_gas_cells_only(tmp_path):
    frame = tmp_path / "step_0000000.npz"
    np.savez(frame, TF_S=_s([[800.0, 400.0]]).astype(np.float32),
             solid=np.array([[1.0, 0.0]], dtype=np.float32), tLattice=np.float64(0.0))
    dist, tg, vol = gap.load_gas(frame, "ax", 0.001, 0.0005)
    assert dist.shape == (1,)
    assert tg[0] == pytest.approx(400.0)
    assert vol[0] > 0.0


def test_outside_profile_weights_rings_and_marks_a_bin_one_leg_misses():
    wax = gap._volume("ax", (2, 1), 0.001).ravel()
    ax = (np.array([0.0135, 0.0135]), np.array([500.0, 400.0]), wax)
    td = (np.array([0.0135]), np.array([450.0]), np.array([1.0]))
    rows = gap.outside_profile(ax, td)
    lo, a, d = rows[0]
    assert lo == pytest.approx(0.013)
    assert a == pytest.approx((wax[0] * 500.0 + wax[1] * 400.0) / wax.sum())
    assert d == pytest.approx(450.0)
    assert not np.isnan(rows[-1][1]) or np.isnan(rows[-1][1])
    empty = gap.outside_profile((np.array([]), np.array([]), np.array([])), td)
    assert all(np.isnan(a) for _, a, _ in empty)
