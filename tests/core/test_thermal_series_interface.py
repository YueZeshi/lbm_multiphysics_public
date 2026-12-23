"""OI-15 interface conductance switch: host algebra, loader and validator teeth.

Role:
    Gate for ``thermalPropertiesSolid.interfaceConductance`` (``gas`` | ``series``)
    and the host helper ``series_interface_conductance``. The kernel-level bookings
    are gated per format by ``tests/scalar/test_series_interface_2d.py`` /
    ``test_series_interface_3d.py`` / ``tests/axisym/test_series_interface_ax.py``;
    this file keeps the fast, solver-free half honest.
Callers:
    ``make test-fast`` (this file); ``make test-slow`` for the per-format numeric legs.

The physics queued in ``docs/design/interface_heat_series_resistance.md``: the historical
face flux keeps only the gas-side half-cell resistance, ``h = 2*k_gas/dx``. That is the
``k_solid -> infinity`` limit of the series resistance
``1/h = dx/(2*k_gas) + dx/(2*k_solid)``, i.e. it over-predicts the conductance by
``1 + k_gas/k_solid``. ``series`` adds the solid half-cell; the default ``gas`` must stay
the historical (bit-identical) value.
"""

from __future__ import annotations

import logging
import math

import pytest

from LBM.common._thermal_base import series_interface_conductance
from LBM.config._config_loader import load_thermal_properties_solid
from LBM.config._config_validator import _validate_thermal_section

_K_GAS = 0.06
_K_SOLID = 0.2046
_DX = 1e-3


class _StubLb:
    """Minimal loader target: only the methods the interfaceConductance arm touches."""

    def __init__(self, owns_interface: bool = True):
        if owns_interface:
            self._solid_interface_series = False

    def set_TS_delay(self, _delay):
        pass


def _loader_section(**extra):
    """Only the key under test; the other arms stay absent (isThermal=False)."""
    section = {"delay": 0.0}
    section.update(extra)
    return {"thermalPropertiesSolid": section}


def _solid_section(**extra):
    section = {
        "conductivity": {"type": "constant", "value": _K_SOLID},
        "capacity": {"type": "constant", "value": 1800.0},
    }
    section.update(extra)
    return {"thermalPropertiesSolid": section}


class TestSeriesConductanceHost:
    def test_matches_the_harmonic_resistance_identity(self):
        h = series_interface_conductance(_K_GAS, _K_SOLID, _DX)
        assert h == pytest.approx(1.0 / (_DX / (2.0 * _K_GAS) + _DX / (2.0 * _K_SOLID)), rel=1e-15)
        assert h == pytest.approx(2.0 * _K_GAS * _K_SOLID / (_DX * (_K_GAS + _K_SOLID)), rel=1e-15)

    def test_gas_only_value_is_the_insulating_solid_limit(self):
        h_gas = 2.0 * _K_GAS / _DX
        # k_s -> inf must reproduce the historical `gas` conductance (h = 2*k_g/dx).
        assert series_interface_conductance(_K_GAS, 1e30, _DX) == pytest.approx(h_gas, rel=1e-12)
        # finite k_s is strictly smaller: the ratio is k_s/(k_g + k_s).
        h = series_interface_conductance(_K_GAS, _K_SOLID, _DX)
        assert h == pytest.approx(h_gas * _K_SOLID / (_K_GAS + _K_SOLID), rel=1e-15)
        assert h < h_gas

    def test_zero_conductivity_is_insulating_not_a_division_by_zero(self):
        assert series_interface_conductance(0.0, _K_SOLID, _DX) >= 0.0
        assert series_interface_conductance(0.0, _K_SOLID, _DX) < 1e-20
        assert series_interface_conductance(_K_GAS, 0.0, _DX) < 1e-20
        assert math.isfinite(series_interface_conductance(_K_GAS, 0.0, _DX))


class TestSeriesLoader:
    def test_absent_key_is_gas_and_does_not_touch_the_switch(self, caplog):
        lb = _StubLb()
        load_thermal_properties_solid(_loader_section(), lb, False, logging.getLogger("t"))
        assert lb._solid_interface_series is False

    def test_explicit_gas_keeps_the_default(self):
        lb = _StubLb()
        load_thermal_properties_solid(
            _loader_section(interfaceConductance="gas"), lb, False, logging.getLogger("t")
        )
        assert lb._solid_interface_series is False

    def test_series_arms_the_switch_and_logs_it(self, caplog):
        lb = _StubLb()
        with caplog.at_level(logging.INFO):
            load_thermal_properties_solid(
                _loader_section(interfaceConductance="series"), lb, False, logging.getLogger("t")
            )
        assert lb._solid_interface_series is True
        assert any("series" in r.getMessage() and "k_solid" in r.getMessage() for r in caplog.records)

    def test_unknown_value_names_the_key_and_the_two_choices(self):
        lb = _StubLb()
        with pytest.raises(ValueError, match="interfaceConductance"):
            load_thermal_properties_solid(
                _loader_section(interfaceConductance="harmonic"), lb, False, logging.getLogger("t")
            )
        with pytest.raises(ValueError, match="'gas'"):
            load_thermal_properties_solid(
                _loader_section(interfaceConductance="harmonic"), lb, False, logging.getLogger("t")
            )

    def test_series_on_a_solver_without_the_face_channel_raises(self):
        lb = _StubLb(owns_interface=False)
        with pytest.raises(ValueError, match="resolved solid/gas face flux"):
            load_thermal_properties_solid(
                _loader_section(interfaceConductance="series"), lb, False, logging.getLogger("t")
            )


class TestSeriesValidator:
    def test_unknown_value_is_an_error(self):
        errors, warnings = [], []
        _validate_thermal_section(
            _solid_section(interfaceConductance="harmonic"), "thermalPropertiesSolid", errors, warnings
        )
        assert any("interfaceConductance" in e for e in errors), errors

    def test_gas_and_series_are_accepted(self):
        for value in ("gas", "series"):
            errors, warnings = [], []
            _validate_thermal_section(
                _solid_section(interfaceConductance=value),
                "thermalPropertiesSolid",
                errors,
                warnings,
            )
            assert errors == [], (value, errors)

    def test_absent_key_is_accepted(self):
        errors, warnings = [], []
        _validate_thermal_section(_solid_section(), "thermalPropertiesSolid", errors, warnings)
        assert errors == []
