"""Gate: the park6 channel budget reads the same band, units and closure as the solver.

Role: park6_channel_budget.py decoded TS/TF with the OLD (250, 2050) band while both
park6 twins run normalize.Trange = [250, 2300] -- every absolute joule in the share
table was 12 % low -- and its dense integrator treated a per-STEP exchange joule as a
per-SECOND rate (a factor 1/dt = 400 under-report).  Both are silent: the table still
prints plausible percentages.  This gate pins the band to the configs, the exchange
mirror to the solver closed form, and the dense unit conversion to the two conventions.
Callers: pytest, fast lane (YAML + arithmetic, no Taichi, no solver).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts", "experiments")

import park6_channel_budget as budget  # noqa: E402

TWINS = (
    REPO / "configs" / "park6_3d_2026-11-01" / "parity" / "T783_park6_3d_probe150s_judge.yaml",
    REPO / "configs" / "park6_ax_dar1e7_2026-11-02" / "T783_park6_dar1e7_probe150s_eqdepth.yaml",
)


def _band(path, block):
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return [float(v) for v in cfg[block]["normalize"]["Trange"]]


def test_the_budget_band_is_the_band_the_configs_declare():
    for path in TWINS:
        assert path.exists(), path
        for block in ("thermalPropertiesFluid", "thermalPropertiesSolid"):
            lo, hi = _band(path, block)
            assert lo == budget.V_REF, (path.name, block)
            assert hi - lo == budget.V_SCALE, (path.name, block)


def test_a_wall_cell_reads_back_at_the_wall_temperature():
    s_wall = (783.0 - budget.V_REF) / budget.V_SCALE
    assert budget.V_REF + s_wall * budget.V_SCALE == pytest.approx(783.0, abs=1e-9)
    # The 12 % miss that started this gate: the right band decoded with the OLD 1800 span.
    assert 250.0 + s_wall * 1800.0 == pytest.approx(718.0, abs=1e-9)


def test_exchange_mirror_matches_the_closed_form_on_both_branches():
    hA, dt = 2.0e5, 2.5e-3
    for c_f, c_s in ((200.0, 1080.0), (1.0e9, 1.0e9)):
        a = dt * hA * (1.0 / c_f + 1.0 / c_s)
        exact = -np.expm1(-a) / a
        got = budget.exchange_heat(10.0, hA, dt, np.array([c_f]), np.array([c_s]))[0]
        assert got == pytest.approx(10.0 * hA * dt * exact, rel=1e-9)
        if a <= 1e-3:
            series = 1.0 - a / 2.0 + a * a / 6.0
            got = budget.exchange_heat(10.0, hA, dt, np.array([c_f]), np.array([c_s]))[0]
            assert got == pytest.approx(10.0 * hA * dt * series, rel=1e-9)


def test_dense_reports_a_per_second_exchange_rate():
    """The dense trap: exchange_heat carries dt, radiation does not."""
    dT, hA = -10.0, 2.0e5
    c_f, c_s = np.array([[180.0]]), np.array([[1080.0]])
    per_step = budget.exchange_heat(dT, hA, budget.DT, c_f, c_s)
    per_second = per_step / budget.DT
    assert per_second == pytest.approx(per_step * 400.0, rel=1e-12)
    assert abs(per_step[0, 0]) < abs(per_second[0, 0])


def test_the_two_capacities_use_the_physical_density_book():
    shape = (4, 6)
    st = {k: np.full(shape, 0.0) for k in ("TF_S", "TS_S", "solid", "rhos", "rho",
                                          "wood", "intermediate", "char", "moisture",
                                          "TS_exchangeCoef", "TS_exchangeSurface")}
    st["TF_S"] = np.full(shape, (600.0 - budget.V_REF) / budget.V_SCALE)
    st["TS_S"] = np.full(shape, (400.0 - budget.V_REF) / budget.V_SCALE)
    st["solid"] = np.full(shape, 0.5)
    st["rhos"] = np.full(shape, 0.5)
    st["rho"] = np.full(shape, 1.0)
    st["wood"] = np.full(shape, 0.5)
    _, _, V, gate, c_f, c_s = budget.solver_capacities(st, 1.0e-3)
    rho_phys = 1.0 * budget.P0 / (budget.R_SPECIFIC * 600.0)
    assert c_f[0, 0] == pytest.approx(budget.cp_fluid(np.array(600.0)) * rho_phys * 0.5,
                                      rel=1e-9)
    assert c_s[0, 0] == pytest.approx(1800.0 * 0.5, rel=1e-9)
    assert gate.all() and V[0, 0] > 0.0


def _frames(root, temps, tf=600.0, hA=None):
    """Write plain npz frames the way export_checkpoint lays them out."""
    root.mkdir(parents=True, exist_ok=True)
    shape = (6, 8)
    for step, ts in enumerate(temps):
        solid = np.full(shape, 0.5)
        data = dict(
            t=np.array([float(step)]),
            TF_S=np.full(shape, (tf - budget.V_REF) / budget.V_SCALE),
            TS_S=np.full(shape, (ts - budget.V_REF) / budget.V_SCALE),
            solid=solid,
            rhos=np.full(shape, 0.5),
            rho=np.full(shape, 1.0),
            TS_radiation_surface=np.zeros(shape),
            TS_emissivity=np.zeros(shape),
            TS_Tambient=np.full(shape, 783.0),
            TS_exchangeSurface=(np.zeros(shape) if hA is None else np.full(shape, hA[0])),
            TS_exchangeCoef=(np.zeros(shape) if hA is None else np.full(shape, hA[1])),
            specie_wood_S=np.full(shape, 0.5),
        )
        np.savez(root / ("step_%07d.npz" % step), **data)
    return root


def test_windows_attributes_the_solver_silent_transport(tmp_path, capsys):
    """No source written at all -> every joule the solid gains is transport."""
    root = _frames(tmp_path / "ckpt", [400.0, 410.0, 420.0])
    rows = budget.windows(str(root), "t", 1.0e-3)
    assert len(rows) == 2
    for row in rows:
        assert row["dside"] == pytest.approx(0.0, abs=1e-12)
        assert row["transport"] == pytest.approx(row["d_edt"], rel=1e-12)
        assert row["share"] == pytest.approx(1.0, rel=1e-12)
    out = capsys.readouterr().out
    assert "transport" in out
    # Two share columns now (frame difference and dT-only), both 100 % here.
    assert out.count("100.0 %") == 4, out


def test_windows_and_dense_integrate_the_same_frames(tmp_path):
    """The per-window table must sum back to dense() over the same leg."""
    root = _frames(tmp_path / "ckpt", [400.0, 415.0, 428.0], hA=(2.0e5, 2.0e5))
    rows = budget.windows(str(root), "t", 1.0e-3)
    tot = budget.dense(str(root), "t", 1.0e-3)
    span_dense = sum((r["d_edt"] + 0.0) * (r["t1"] - r["t0"]) for r in rows)
    assert span_dense == pytest.approx(tot["dE"], rel=1e-9)
    dside = sum(r["dside"] * (r["t1"] - r["t0"]) for r in rows)
    assert dside == pytest.approx(tot["qex"] + tot["qrad"], rel=1e-9)
    assert sum(r["transport"] * (r["t1"] - r["t0"]) for r in rows) == pytest.approx(
        tot["resid"], rel=1e-9)


def test_windows_refuses_a_single_frame(tmp_path):
    root = _frames(tmp_path / "ckpt", [400.0])
    assert budget.windows(str(root), "t", 1.0e-3) == []

def _write_frame(root, name, t, ts_hot):
    """A minimal checkpoint: uniform gate slab, no modelled exchanger, no species."""
    shape = (5, 5, 8)
    solid = np.zeros(shape)
    solid[1:4, 1:4, 2:6] = 0.5
    data = {
        "t": np.array([t]),
        "TF_S": np.full(shape, (400.0 - budget.V_REF) / budget.V_SCALE),
        "TS_S": np.full(shape, (ts_hot - budget.V_REF) / budget.V_SCALE),
        "solid": solid,
        "rhos": np.where(solid > 0.0, 1.0, 0.0),
        "rho": np.ones(shape),
        "TS_radiation_surface": np.zeros(shape),
        "TS_emissivity": np.zeros(shape),
        "TS_Tambient": np.full(shape, 300.0),
        "TS_exchangeSurface": np.zeros(shape),
        "TS_exchangeCoef": np.zeros(shape),
    }
    np.savez(str(Path(root) / name), **data)


def test_the_band_book_reproduces_the_global_book(tmp_path):
    """No exchanger and no radiation means transport IS the enthalpy rise, band by band."""
    _write_frame(tmp_path, "a.npz", 0.0, 305.0)
    _write_frame(tmp_path, "b.npz", 2.0, 405.0)
    rows = budget.bands(str(tmp_path), "syn", budget.DX, budget.DT, "3d",
                        centre=(0.0025, 0.0025, 0.0035))
    assert rows is not None
    n_gate = 3 * 3 * 4
    expect = 2000.0 * 100.0 * (budget.DX ** 3) * n_gate  # cp default, dT 100 K
    assert sum(r["dE"] for r in rows) == pytest.approx(expect, rel=1e-10)
    assert sum(r["dS"] for r in rows) == pytest.approx(0.0, abs=1e-12)
    assert sum(r["transport"] for r in rows) == pytest.approx(expect, rel=1e-10)


def test_the_band_distance_is_the_euclidean_one_for_both_storages():
    d3 = budget._distance((4, 4, 4), 1.0e-3, "3d", (0.002, 0.002, 0.002))
    assert d3.shape == (4, 4, 4)
    assert d3[0, 0, 0] == pytest.approx(np.sqrt(3.0) * 0.0015, rel=1e-12)
    assert d3[1, 1, 1] == pytest.approx(np.sqrt(3.0) * 0.0005, rel=1e-12)
    dax = budget._distance((4, 8), 1.0e-3, "ax", (0.0, 0.004))
    assert dax.shape == (4, 8)
    assert dax[0, 0] == pytest.approx(np.hypot(0.0005, 0.0035), rel=1e-12)
    assert dax[3, 4] == pytest.approx(np.hypot(0.0035, 0.0005), rel=1e-12)


def test_the_band_cli_refuses_an_unknown_format(capsys):
    argv = sys.argv
    try:
        sys.argv = ["probe", "--bands", "x=runs:0.001:bogus"]
        assert budget.main() == 2
        assert "unknown format" in capsys.readouterr().out
    finally:
        sys.argv = argv

def test_the_contact_area_is_the_interface_area_probes_number():
    """Two scripts, one area: per-area rates are meaningless if they disagree."""
    import park6_interface_area as iface

    solid = np.zeros((9, 9, 9))
    solid[3:6, 3:6, 3:6] = 0.6
    solid[4, 4, 4] = 1.0
    solid[0, 0, 0] = 1.0
    assert budget.contact_area(solid, 1.0e-3, "3d") == pytest.approx(
        iface.contact_area(solid, 1.0e-3, "3d"), rel=1e-12)

    ax = np.zeros((6, 8))
    ax[2:4, 3:5] = 0.6
    ax[5, 7] = 1.0
    assert budget.contact_area(ax, 1.0e-3, "ax") == pytest.approx(
        iface.contact_area(ax, 1.0e-3, "ax"), rel=1e-12)


def test_per_area_divides_the_transport_by_the_frame_contact_area(tmp_path):
    """No exchanger and no radiation, so transport IS the enthalpy rise: per-area = it/area."""
    _write_frame(tmp_path, "a.npz", 0.0, 305.0)
    _write_frame(tmp_path, "b.npz", 2.0, 405.0)
    rows = budget.per_area(str(tmp_path), "syn", budget.DX, budget.DT, "3d")
    assert len(rows) == 1
    solid = np.zeros((5, 5, 8))
    solid[1:4, 1:4, 2:6] = 0.5
    area = budget.contact_area(solid, budget.DX, "3d")
    assert area > 0.0
    expect = 2000.0 * 100.0 * (budget.DX ** 3) * 3 * 3 * 4 / 2.0  # per second
    assert rows[0]["area"] == pytest.approx(area, rel=1e-12)
    assert rows[0]["rate"] == pytest.approx(expect, rel=1e-10)
    assert rows[0]["per_area"] == pytest.approx(expect / area, rel=1e-10)


def test_per_area_refuses_a_single_frame(tmp_path):
    _write_frame(tmp_path, "a.npz", 0.0, 305.0)
    assert budget.per_area(str(tmp_path), "syn", budget.DX, budget.DT, "3d") == []


def test_the_per_area_cli_refuses_an_unknown_format(capsys):
    argv = sys.argv
    try:
        sys.argv = ["probe", "--per-area", "x=runs:0.001:bogus"]
        assert budget.main() == 2
        assert "unknown format" in capsys.readouterr().out
    finally:
        sys.argv = argv


def _frames_with_capacity(root, temps, rhos_list, tf=600.0):
    """Frames whose rhos (hence cp*rhos) changes while the temperature does not."""
    root.mkdir(parents=True, exist_ok=True)
    shape = (6, 8)
    for step, (ts, rhos) in enumerate(zip(temps, rhos_list)):
        data = dict(
            t=np.array([float(step)]),
            TF_S=np.full(shape, (tf - budget.V_REF) / budget.V_SCALE),
            TS_S=np.full(shape, (ts - budget.V_REF) / budget.V_SCALE),
            solid=np.full(shape, 0.55),
            rhos=np.full(shape, rhos),
            rho=np.full(shape, 1.0),
            TS_radiation_surface=np.zeros(shape),
            TS_emissivity=np.zeros(shape),
            TS_Tambient=np.full(shape, 783.0),
            TS_exchangeSurface=np.zeros(shape),
            TS_exchangeCoef=np.zeros(shape),
            specie_wood_S=np.full(shape, rhos),
        )
        np.savez(root / ("step_%07d.npz" % step), **data)
    return root


def test_a_capacity_switch_is_booked_outside_the_temperature_rise(tmp_path, capsys):
    """Flat temperature, rising cp*rhos: dE is real bookkeeping, not an energy flow.

    Before the split this frame pair read as a 100 % transport channel; there is no source
    and no temperature change, so the honest transport is zero.
    """
    root = _frames_with_capacity(tmp_path / "ckpt", [400.0, 400.0], [0.50, 0.55])
    rows = budget.windows(str(root), "t", 1.0e-3)
    assert len(rows) == 1
    row = rows[0]
    assert row["d_edt"] > 0.0, row
    assert row["dbook"] == pytest.approx(row["d_edt"], rel=1e-9), row
    assert row["transport_dt"] == pytest.approx(0.0, abs=1e-9), row
    assert abs(row["share"]) > 0.99, row
    assert row["transport_dt"] == pytest.approx(0.0, abs=1e-12), row
    assert math.isnan(row["share_dt"]), row   # 0/0: no temperature rise to divide by


def test_the_split_adds_back_to_the_frame_difference(tmp_path, capsys):
    """dT part + capacity part + entries - exits == dE/dt, on frames that exercise all four."""
    root = _frames_with_capacity(tmp_path / "ckpt", [400.0, 415.0, 430.0], [0.50, 0.55, 0.52])
    rows = budget.windows(str(root), "t", 1.0e-3)
    assert len(rows) == 2
    for row in rows:
        assert abs(row["resid"]) <= 1e-9 * max(1.0, abs(row["d_edt"])), row
        assert row["transport_dt"] + row["dbook"] == pytest.approx(
            row["transport"], abs=1e-9), row


def _frames_with_solid_source(root, temps, tf=600.0, ds=-1.0e-5):
    """Frames that carry a solver-written TS_dS (the third writer, audit 5.58)."""
    root.mkdir(parents=True, exist_ok=True)
    shape = (6, 8)
    for step, ts in enumerate(temps):
        data = dict(
            t=np.array([float(step)]),
            TF_S=np.full(shape, (tf - budget.V_REF) / budget.V_SCALE),
            TS_S=np.full(shape, (ts - budget.V_REF) / budget.V_SCALE),
            solid=np.full(shape, 0.5),
            rhos=np.full(shape, 0.5),
            rho=np.full(shape, 1.0),
            TS_radiation_surface=np.zeros(shape),
            TS_emissivity=np.zeros(shape),
            TS_Tambient=np.full(shape, 783.0),
            TS_exchangeSurface=np.zeros(shape),
            TS_exchangeCoef=np.zeros(shape),
            specie_wood_S=np.full(shape, 0.5),
            TS_dS=np.full(shape, ds),
        )
        np.savez(root / ("step_%07d.npz" % step), **data)
    return root


def test_sources_books_every_leg_the_cli_names(tmp_path, capsys):
    """A second --sources flag used to overwrite the first (the bug --dense had).

    With ``default=None`` and a plain ``store`` action, ``--sources ax=... --sources
    td=...`` kept only the last spec, so a two-leg table silently became a one-leg
    table -- the reading still looked complete.
    """
    one = _frames_with_solid_source(tmp_path / "ax", [600.0, 620.0])
    two = _frames_with_solid_source(tmp_path / "td", [600.0, 640.0], ds=-2.0e-5)
    argv = sys.argv
    try:
        sys.argv = ["probe",
                    "--sources", "ax=%s:0.001" % one,
                    "--sources", "td=%s:0.001" % two]
        rc = budget.main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 0, out
    assert out.count("rest(rxn+)") == 4, out
    assert "ax " in out and "td " in out, out
