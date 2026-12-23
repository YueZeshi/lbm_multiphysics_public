"""bandSdfMode wiring gate: the 3-D analytic band deposit must actually be used.

Why this gate exists.  audit 5.134 showed that on the park6 783 K frame the
mask/EDT band book puts 40.2 % of the absorbed band power in the first 0.5 mm
against 29.8 % from the analytic volume integral, and that the 3-D deposit
differs from the ax one by 1.73x/1.23x/0.26x in the three bands.  The analytic
integral itself is gated in tests/core/test_band_sdf_3d.py; what is NOT gated
by that file is the wiring -- a branch that computes the integral and then
normalises the old mask weights would pass every closed-form leg.  So this
file pins the one observable a wiring defect cannot fake: the dose-weighted
mean depth against Beer-Lambert, plus bitwise equality for the default mode.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from LBM.app import _band_sv_continuous

DX = 1.0e-3
RADIUS = 0.0127
CENTRE = (0.0265, 0.0265, 0.150)
ABS = 180.0
LAYER = 1.5e-3
SOLID = 0.6
PASSES = 3.25
SHAPE = (53, 53, 300)


def _sphere():
    x = (np.arange(SHAPE[0]) + 0.5) * DX - CENTRE[0]
    y = (np.arange(SHAPE[1]) + 0.5) * DX - CENTRE[1]
    z = (np.arange(SHAPE[2]) + 0.5) * DX - CENTRE[2]
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return RADIUS - np.sqrt(X * X + Y * Y + Z * Z)


def _closed_form_mean_depth():
    """Beer-Lambert dose-weighted depth over the band, m."""
    s = np.linspace(0.0, LAYER, 400001)
    w = ABS * np.exp(-ABS * s) * 4.0 * np.pi * (RADIUS - s) ** 2
    return float(np.trapezoid(w * s, s) / np.trapezoid(w, s))


def _book(sdf_mode=None, depth=None, area=4.0 * np.pi * RADIUS ** 2):
    solid = (depth >= 0.0).astype(np.float64) * SOLID
    mask = depth >= 0.0
    lb = SimpleNamespace(dx=DX)
    extra = {} if sdf_mode is None else {"sdf_mode": sdf_mode}
    sv, shell, diag = _band_sv_continuous(
        lb, solid, DX, ABS, LAYER, area=area, passes=PASSES, support="shell",
        **extra)
    vol = np.full(SHAPE, DX ** 3)
    total = float((sv * vol).sum())
    weight = max(float(sv.sum()), 1e-300)
    return sv, shell, diag, total, float((sv * depth).sum() / weight), mask


def test_mask_mode_is_bitwise_identical_to_the_default():
    """The *function* default must not run one new statement (G2).

    Since 2026-11-25 the config-level default is dimension-dependent (``_apply_default_band_sdf_mode``:
    3-D analytic, 2-D/ax mask, design doc 8.14.4); this leg pins the low-level default that the
    mask branch still has to reproduce bit for bit.
    """
    depth = _sphere()
    a, sa, da, ta, ma, mka = _book("mask", depth)
    b, sb, db, tb, mb, mkb = _book(None, depth)
    assert np.array_equal(a, b)
    assert np.array_equal(sa, sb)
    assert ta == tb
    assert da["weight"] == db["weight"]
    assert da["cells"] == db["cells"]


def test_analytic_mode_moves_the_dose_inward_and_keeps_the_total():
    depth = _sphere()
    _m, _sm, _dm, t_mask, md_mask, _ = _book("mask", depth)
    _a, _sa, diag, t_an, md_an, _ = _book("analytic", depth)
    closed = _closed_form_mean_depth()
    assert t_an == pytest.approx(t_mask, rel=1e-12)
    assert md_an == pytest.approx(closed, rel=0.02)
    assert md_mask > closed * 1.08
    assert diag["weight"] == "volume-integral"
    assert diag["sdf_mode"] == "analytic"


def test_analytic_mode_is_3d_only():
    plane = np.zeros((40, 60), dtype=np.float64)
    plane[10:30, 20:40] = SOLID
    lb = SimpleNamespace(dx=DX)
    with pytest.raises(ValueError, match="bandSdfMode"):
        _band_sv_continuous(lb, plane, DX, ABS, LAYER,
                            area=4.0 * np.pi * RADIUS ** 2, passes=PASSES,
                            support="shell", sdf_mode="analytic")


def test_unknown_sdf_mode_is_named():
    depth = _sphere()
    with pytest.raises(ValueError, match="bandSdfMode"):
        _book("edt", depth)


class _Recorder:
    """Logger stub: records every warning so the config path can be asserted."""

    def __init__(self):
        self.messages = []
        self.infos = []

    def warning(self, msg, *args):
        self.messages.append(msg % args if args else msg)

    def info(self, msg, *args):
        self.infos.append(msg % args if args else msg)


def _band_cfg(**extra):
    cfg = {
        "deposition": "band",
        "bandThickness": LAYER,
        "bandAbsorption": ABS,
        "bandVolumeWeighting": "solid",
        "bandEnergyBook": "continuous",
        "bandPasses": PASSES,
    }
    cfg.update(extra)
    return cfg


def test_resolver_accepts_analytic_and_defaults_the_subdivision():
    from LBM.app import _resolve_radiation_deposition

    cfg = _band_cfg(bandSdfMode="analytic")
    rec = _Recorder()
    _resolve_radiation_deposition(cfg, rec, dx=DX)
    assert cfg["bandSdfMode"] == "analytic"
    assert cfg["bandSdfSub"] == 4, cfg["bandSdfSub"]


def test_resolver_names_a_typo_in_bandSdfMode():
    from LBM.app import _resolve_radiation_deposition

    cfg = _band_cfg(bandSdfMode="analitic")
    with pytest.raises(ValueError, match="bandSdfMode"):
        _resolve_radiation_deposition(cfg, _Recorder(), dx=DX)


def test_resolver_rejects_an_out_of_range_subdivision():
    from LBM.app import _resolve_radiation_deposition

    for bad in (0, 17, "four"):
        cfg = _band_cfg(bandSdfMode="analytic", bandSdfSub=bad)
        with pytest.raises(ValueError, match="bandSdfSub"):
            _resolve_radiation_deposition(cfg, _Recorder(), dx=DX)


def test_resolver_warns_when_the_subdivision_is_ignored():
    from LBM.app import _resolve_radiation_deposition

    cfg = _band_cfg(bandSdfSub=6)
    rec = _Recorder()
    _resolve_radiation_deposition(cfg, rec, dx=DX)
    assert cfg["bandSdfMode"] == "mask"
    assert any("bandSdfSub" in m and "ignored" in m for m in rec.messages), rec.messages



def test_default_band_sdf_mode_follows_the_field_rank():
    """A2-ii at unit level: the default is analytic only for a 3-D field."""
    from LBM.app import _default_band_sdf_mode

    assert _default_band_sdf_mode(np.zeros((4, 4, 4))) == "analytic"
    assert _default_band_sdf_mode(np.zeros((4, 4))) == "mask"
    assert _default_band_sdf_mode(np.zeros((6, 5))) == "mask"   # ax is a 2-D array too


def test_default_is_only_written_for_band_deposition_and_never_overwrites():
    from LBM.app import _apply_default_band_sdf_mode

    band = {"deposition": "band"}
    assert _apply_default_band_sdf_mode(band, np.zeros((3, 3, 3))) == "analytic"
    assert band["bandSdfMode"] == "analytic"

    kept = {"deposition": "band", "bandSdfMode": "mask"}
    assert _apply_default_band_sdf_mode(kept, np.zeros((3, 3, 3))) == "mask"
    assert kept["bandSdfMode"] == "mask"

    surface = {"deposition": "surface"}
    assert _apply_default_band_sdf_mode(surface, np.zeros((3, 3, 3))) is None
    assert "bandSdfMode" not in surface, (
        "a stray band key on deposition: surface is a loud error; the default must not add one")
