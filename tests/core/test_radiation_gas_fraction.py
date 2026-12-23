"""Band radiation phase split: ``radiationProperties.gasAbsorbedFraction``.

Role:
    Pins the arithmetic and the config arbitration of the band phase split. The
    band (border-layer) dose historically landed 100 % in the solid; OpenFOAM
    heterogeneousP1 absorbs it inside the GAS boundary layer (``as: 0``,
    ``borderAs: 180``, ``borderL: 1.5e-3`` in
    ``docs/of/of_reference_case_parameters.yaml``), so the parity share is 1.0.
    Also pins the loss book: a gas share that lands where the gas kernel is
    gated off (no void in 3D, no gas anywhere) is a loud failure, never a
    silently swallowed fraction of the furnace power.
Callers:
    pytest (fast lane). ``src/LBM/app.py::_split_band_gas_share``,
    ``_write_fluid_radiation_band``, ``_resolve_radiation_deposition``.
"""

import logging
import types

import numpy as np
import pytest

from LBM.app import (
    _resolve_radiation_deposition,
    _split_band_gas_share,
    _write_fluid_radiation_band,
)

LOG = logging.getLogger("test_radiation_gas_fraction")
DX = 1.0e-3


class _Fld:
    """Minimal stand-in for a Taichi scalar field (from_numpy / to_numpy only)."""

    def __init__(self, arr=None):
        self.arr = None if arr is None else np.array(arr, copy=True)

    def from_numpy(self, arr):
        self.arr = np.array(arr, copy=True)

    def to_numpy(self):
        return np.array(self.arr, copy=True)


def _lb(shape=(4, 4, 4), gas_field=True, solid=None, rho=None, model="SURFACE_UNIFORM"):
    ts = types.SimpleNamespace(radiation_model=model)
    if gas_field:
        ts.fluid_radiation_surface = _Fld()
    lb = types.SimpleNamespace(
        dx=DX,
        TS=ts,
        solid=_Fld(np.zeros(shape) if solid is None else solid),
        rho=_Fld(np.ones(shape) if rho is None else rho),
    )
    return lb


def _lb_ax(shape=(3, 4), solid=None, rho=None):
    lb = _lb(shape=shape, solid=solid, rho=rho)
    lb.r_field = np.zeros(shape)  # LBM_ax marker read by _cell_volumes
    lb.nr = shape[0]
    return lb


def _band_cfg(**extra):
    cfg = {
        "deposition": "band",
        "bandThickness": 1.5e-3,
        "bandAbsorption": 180.0,
        "bandEnergyBook": "continuous",
        "bandVolumeWeighting": "solid",
    }
    cfg.update(extra)
    return cfg


def test_zero_fraction_is_the_identity():
    sv = np.zeros((4, 4, 4))
    sv[1, 1, 1] = 3.5e4
    sv[2, 2, 2] = 1.25e3
    solid, gas = _split_band_gas_share(sv, 0.0)
    assert np.array_equal(solid, sv), "f=0 must return the input field untouched"
    assert np.count_nonzero(gas) == 0


def test_full_fraction_moves_the_whole_dose_to_the_gas():
    sv = np.zeros((4, 4, 4))
    sv[1, 1, 1] = 3.5e4
    solid, gas = _split_band_gas_share(sv, 1.0)
    assert np.count_nonzero(solid) == 0, "f=1 must leave no solid dose behind"
    assert np.array_equal(gas, sv)


@pytest.mark.parametrize("f", [0.25, 0.4, 0.76])
def test_split_conserves_the_total(f):
    rng = np.random.default_rng(7)
    sv = rng.random((5, 5, 5)) * 1.0e5
    solid, gas = _split_band_gas_share(sv, f)
    # Re-summing is exact to 1 ulp (the solid share is the subtraction of the gas
    # share); bitwise identity is only claimed for the two endpoints f=0 / f=1.
    np.testing.assert_allclose(solid + gas, sv, rtol=1.0e-15, atol=0.0)
    assert np.array_equal(gas, sv * f), "the gas share is the product, exactly"
    assert np.all(solid >= 0.0)


def test_fraction_is_resolved_and_write_back():
    cfg = _band_cfg(gasAbsorbedFraction=1.0)
    _resolve_radiation_deposition(cfg, LOG, dx=DX)
    assert cfg["gasAbsorbedFraction"] == 1.0
    default = _band_cfg()
    _resolve_radiation_deposition(default, LOG, dx=DX)
    assert default["gasAbsorbedFraction"] == 0.0, "the historical all-solid book is the default"


@pytest.mark.parametrize("value", [1.5, -0.1, 2])
def test_fraction_outside_unit_interval_raises_by_name(value):
    with pytest.raises(ValueError, match="gasAbsorbedFraction"):
        _resolve_radiation_deposition(_band_cfg(gasAbsorbedFraction=value), LOG, dx=DX)


def test_non_numeric_fraction_raises_by_name():
    with pytest.raises(ValueError, match="gasAbsorbedFraction"):
        _resolve_radiation_deposition(_band_cfg(gasAbsorbedFraction="all"), LOG, dx=DX)


def test_band_only_key_raises_without_band_deposition():
    with pytest.raises(ValueError, match="gasAbsorbedFraction"):
        _resolve_radiation_deposition({"gasAbsorbedFraction": 1.0}, LOG, dx=DX)


def test_volumetric_form_refuses_the_phase_split():
    cfg = _band_cfg(gasAbsorbedFraction=1.0, bandForm="volumetric")
    with pytest.raises(ValueError, match="gasAbsorbedFraction"):
        _resolve_radiation_deposition(cfg, LOG, dx=DX)


def test_missing_gas_field_is_a_loud_failure():
    lb = _lb(gas_field=False)
    gas_sv = np.ones((4, 4, 4))
    with pytest.raises(ValueError, match="gasAbsorbedFraction"):
        _write_fluid_radiation_band(lb, gas_sv, np.zeros_like(gas_sv), LOG, 1.0)


def test_gas_field_gets_sv_times_dx_and_arms_the_switch():
    lb = _lb(solid=np.full((4, 4, 4), 0.5))
    lb._fluid_radiation_active = False
    gas_sv = np.zeros((4, 4, 4))
    gas_sv[1, 1, 1] = 2.0e4
    solid_sv = np.zeros((4, 4, 4))
    solid_sv[1, 1, 1] = 5.0e3
    _write_fluid_radiation_band(lb, gas_sv, solid_sv, LOG, 0.8)
    arr = lb.TS.fluid_radiation_surface.arr
    assert arr.dtype == np.float32
    assert arr[1, 1, 1] == pytest.approx(2.0e4 * DX, rel=1e-6)
    assert np.count_nonzero(arr) == 1, "only the band cells may carry gas S/V"
    assert lb._fluid_radiation_active is True


def test_dose_on_cells_without_void_raises():
    solid = np.zeros((4, 4, 4))
    solid[0, :, :] = 1.0  # half of the cells have no void at all (3D gate: solid < 1)
    lb = _lb(solid=solid)
    gas_sv = np.ones((4, 4, 4))
    with pytest.raises(ValueError, match="no void"):
        _write_fluid_radiation_band(lb, gas_sv, np.zeros_like(gas_sv), LOG, 1.0)


def test_ax_absorbs_everywhere_because_its_kernel_has_no_void_gate():
    """The ax gas block is gated on the field alone, so a solid=1 cell still eats it."""
    lb = _lb_ax(solid=np.ones((3, 4)))
    gas_sv = np.ones((3, 4))
    _write_fluid_radiation_band(lb, gas_sv, np.zeros_like(gas_sv), LOG, 1.0)
    assert np.all(lb.TS.fluid_radiation_surface.arr == pytest.approx(DX))


def test_dose_on_cells_without_gas_raises():
    rho = np.ones((4, 4, 4))
    rho[:2, :, :] = 0.0
    lb = _lb(rho=rho, solid=np.full((4, 4, 4), 0.5))
    gas_sv = np.ones((4, 4, 4))
    with pytest.raises(ValueError, match="no gas"):
        _write_fluid_radiation_band(lb, gas_sv, np.zeros_like(gas_sv), LOG, 1.0)


def test_thin_dead_share_warns_and_still_writes(caplog):
    solid = np.full((4, 4, 4), 0.5)
    solid[0, 0, 0] = 1.0  # one cell of 64 = 1.6 % of the dose
    lb = _lb(solid=solid)
    gas_sv = np.ones((4, 4, 4))
    with caplog.at_level(logging.WARNING):
        _write_fluid_radiation_band(lb, gas_sv, np.zeros_like(gas_sv), LOG, 1.0)
    assert "silently dropped" in caplog.text
    assert lb.TS.fluid_radiation_surface.arr[0, 0, 0] == pytest.approx(DX)


def test_non_uniform_model_raises_by_name():
    lb = _lb(model="ISOTHERMAL")
    gas_sv = np.ones((4, 4, 4))
    with pytest.raises(ValueError, match="SURFACE_UNIFORM"):
        _write_fluid_radiation_band(lb, gas_sv, np.zeros_like(gas_sv), LOG, 1.0)


def test_shipped_parity_leg_declares_the_gas_share():
    """The f=1 leg must exist and must name the reference it is paritied to."""
    from pathlib import Path

    path = (Path(__file__).resolve().parents[2] / "configs" / "park6_3d_2026-11-01"
            / "parity" / "T879_r9_ax20_gas1.yaml")
    text = path.read_text(encoding="utf-8")
    assert "gasAbsorbedFraction: 1.0" in text
    assert "deposition: band" in text

def _film_lb(shape=(6, 1)):
    return types.SimpleNamespace(dx=DX)


def _film_solid(shape=(6, 1), n_solid=3):
    s = np.zeros(shape, dtype=np.float64)
    s[:n_solid] = 1.0
    return s


def test_gas_film_conserves_the_band_total():
    """The film redistributes the band share EXACTLY: nothing is created or lost."""
    from LBM.app import _band_gas_film_sv, _cell_volumes

    lb = _film_lb()
    s = _film_solid()
    total = 3.0e-4
    sv, diag = _band_gas_film_sv(lb, s, DX, 180.0, 1.5e-3, total)
    vol = _cell_volumes(lb, np.shape(sv))
    assert np.sum(sv * vol) == pytest.approx(total, rel=1e-12)
    assert diag["cells"] > 0
    assert 0.0 <= diag["depth_min"] <= diag["depth_max"] <= 1.5e-3 + 1e-12
    # nothing lands inside the solid block
    assert np.all(sv[:3] == 0.0)


def test_gas_film_decays_with_depth_and_stays_within_the_layer():
    """Beer-Lambert profile: the first gas cell gets more than the second."""
    from LBM.app import _band_gas_film_sv

    lb = _film_lb(shape=(8, 1))
    s = _film_solid(shape=(8, 1), n_solid=4)
    sv, diag = _band_gas_film_sv(lb, s, DX, 180.0, 1.5e-3, 1.0e-4)
    assert sv[4] > sv[5] > 0.0
    assert diag["cells"] == 2  # 1.5 mm / 1 mm grid -> two gas cells
    # depth 0.5 mm and 1.5 mm: exp(-0.09) vs exp(-0.27)
    assert sv[4] / sv[5] == pytest.approx(np.exp(180.0 * 1.0e-3), rel=1e-9)


def test_gas_film_needs_gas_cells():
    from LBM.app import _band_gas_film_sv

    lb = _film_lb()
    s = np.ones((6, 1), dtype=np.float64)
    with pytest.raises(ValueError, match="gasAbsorbedFraction"):
        _band_gas_film_sv(lb, s, DX, 180.0, 1.5e-3, 1.0e-4)


def test_gas_film_needs_a_cell_within_the_layer():
    from LBM.app import _band_gas_film_sv

    lb = _film_lb()
    s = _film_solid()
    with pytest.raises(ValueError, match="no gas cell within"):
        _band_gas_film_sv(lb, s, DX, 180.0, 0.4 * DX, 1.0e-4)

