"""test_config_loader.py — unit tests for _config_loader.py (pure Python, no Taichi).

Tests config parsing functions that take only dict + logger (no solver instance).
Functions requiring a solver instance (load_flow_properties, load_mrt_config, etc.)
require integration testing and are not covered here.
"""
import logging

import pytest

from LBM.config._config_loader import (
    _as_sequence,
    _is_string,
    load_module_config,
    load_space_config,
    load_time_config,
    normalise_numeric_strings,
)


@pytest.fixture
def logger():
    return logging.getLogger("test_config_loader")


class TestHelpers:
    """_as_sequence and _is_string."""

    def test_as_sequence_list(self):
        assert _as_sequence([1, 2]) == [1, 2]

    def test_as_sequence_tuple(self):
        assert _as_sequence((1, 2)) == (1, 2)

    def test_as_sequence_scalar(self):
        assert _as_sequence(42) == [42]

    def test_as_sequence_string(self):
        assert _as_sequence("hello") == ["hello"]

    def test_is_string_str(self):
        assert _is_string("hello") is True

    def test_is_string_not_str(self):
        assert _is_string(42) is False
        assert _is_string([1, 2]) is False
        assert _is_string(None) is False


class TestLoadSpaceConfig:
    """load_space_config — parses spaceControl section."""

    def test_valid_2d(self, logger):
        config = {"spaceControl": {"geometry": [10, 20], "DX": 0.001}}
        x, y, z, dx = load_space_config(config, logger)
        assert x == 10
        assert y == 20
        assert z == 1  # default for 2D
        assert dx == 0.001

    def test_valid_3d(self, logger):
        config = {"spaceControl": {"geometry": [10, 20, 30], "DX": 0.01}}
        x, y, z, dx = load_space_config(config, logger)
        assert x == 10
        assert y == 20
        assert z == 30
        assert dx == 0.01

    def test_missing_space_control(self, logger):
        with pytest.raises(ValueError, match="spaceControl missing"):
            load_space_config({}, logger)

    def test_missing_geometry(self, logger):
        with pytest.raises(ValueError, match="spaceControl.geometry missing"):
            load_space_config({"spaceControl": {}}, logger)

    def test_missing_dx(self, logger):
        with pytest.raises(ValueError, match="spaceControl.DX missing"):
            load_space_config({"spaceControl": {"geometry": [10, 20]}}, logger)


class TestLoadTimeConfig:
    """load_time_config — parses timeControl section."""

    def test_valid(self, logger):
        config = {"timeControl": {"DT": 1e-5}}
        dt = load_time_config(config, logger)
        assert dt == 1e-5

    def test_missing_time_control(self, logger):
        with pytest.raises(ValueError, match="timeControl missing"):
            load_time_config({}, logger)

    def test_missing_dt(self, logger):
        with pytest.raises((ValueError, KeyError)):
            load_time_config({"timeControl": {}}, logger)


class TestLoadModuleConfig:
    """load_module_config — parses module flags."""

    def test_all_true(self, logger):
        config = {"module": {"temperature": True, "porous_media": True, "chemistry": True, "radiation": True}}
        is_thermal, is_poro, is_chem, is_rad = load_module_config(config, logger)
        assert all([is_thermal, is_poro, is_chem, is_rad])

    def test_all_false(self, logger):
        config = {"module": {"temperature": False, "porous_media": False, "chemistry": False, "radiation": False}}
        is_thermal, is_poro, is_chem, is_rad = load_module_config(config, logger)
        assert not any([is_thermal, is_poro, is_chem, is_rad])

    def test_missing_module(self, logger):
        with pytest.raises(ValueError, match="module missing"):
            load_module_config({}, logger)


class _RecordingAaWallLb:
    """Stub solver recording set_aa_wall_closure calls (no Taichi, no JIT)."""

    def __init__(self):
        self.modes = []

    def set_aa_wall_closure(self, mode):
        self.modes.append(mode)


class TestApplyAaWallClosure:
    """basic.aaWallClosure routing (semantic checks live in the 3D setter)."""

    def test_absent_key_is_noop(self, logger):
        from LBM.config._config_loader import apply_aa_wall_closure

        lb = _RecordingAaWallLb()
        apply_aa_wall_closure(lb, {}, logger)
        assert lb.modes == []

    def test_value_is_normalised_and_routed(self, logger):
        from LBM.config._config_loader import apply_aa_wall_closure

        lb = _RecordingAaWallLb()
        apply_aa_wall_closure(lb, {"aaWallClosure": " NEBB "}, logger)
        assert lb.modes == ["nebb"]

    def test_solver_without_selector_is_rejected_by_name(self, logger):
        from LBM.config._config_loader import apply_aa_wall_closure

        with pytest.raises(ValueError, match="aaWallClosure"):
            apply_aa_wall_closure(object(), {"aaWallClosure": "nebb"}, logger)


class _RecordingLb:
    """Stub solver recording set_radiation calls (no Taichi, no JIT)."""

    def __init__(self):
        self.calls = []

    def set_radiation(self, model, param):
        self.calls.append((model, float(param)))


class TestLoadRadiationProperties:
    """load_radiation_properties — radiation type dispatch."""

    def test_mean_temp_dispatch(self, logger):
        from LBM.config._config_loader import load_radiation_properties
        from LBM.util.flag import RADIATION_MODEL

        lb = _RecordingLb()
        config = {"radiationProperties": {"type": "mean_temp", "Tambient": 879.0}}
        load_radiation_properties(config, lb, True, logger)
        assert lb.calls == [(RADIATION_MODEL.SURFACE_UNIFORM, 879.0)]

    def test_rosseland_dispatch(self, logger):
        from LBM.config._config_loader import load_radiation_properties
        from LBM.util.flag import RADIATION_MODEL

        lb = _RecordingLb()
        config = {"radiationProperties": {"type": "rosseland", "dp": 0.002}}
        load_radiation_properties(config, lb, True, logger)
        assert lb.calls == [(RADIATION_MODEL.ROSSELAND, 0.002)]

    def test_rosseland_default_dp(self, logger):
        from LBM.config._config_loader import load_radiation_properties
        from LBM.util.flag import RADIATION_MODEL

        lb = _RecordingLb()
        config = {"radiationProperties": {"type": "rosseland"}}
        load_radiation_properties(config, lb, True, logger)
        assert lb.calls == [(RADIATION_MODEL.ROSSELAND, 0.001)]

    def test_rosseland_rejects_nonpositive_dp(self, logger):
        from LBM.config._config_loader import load_radiation_properties

        lb = _RecordingLb()
        config = {"radiationProperties": {"type": "rosseland", "dp": 0.0}}
        with pytest.raises(ValueError, match="dp > 0"):
            load_radiation_properties(config, lb, True, logger)
        assert lb.calls == []

    def test_disabled_module_noop(self, logger):
        from LBM.config._config_loader import load_radiation_properties

        lb = _RecordingLb()
        load_radiation_properties({"radiationProperties": {"type": "mean_temp"}}, lb, False, logger)
        assert lb.calls == []

    def test_unknown_type_raises(self, logger):
        from LBM.config._config_loader import load_radiation_properties

        lb = _RecordingLb()
        config = {"radiationProperties": {"type": "mean_temps"}}  # 拼写错误
        with pytest.raises(ValueError, match="Unknown radiationProperties.type"):
            load_radiation_properties(config, lb, True, logger)
        assert lb.calls == []

    def test_none_type_explicit_noop(self, logger):
        from LBM.config._config_loader import load_radiation_properties

        lb = _RecordingLb()
        config = {"radiationProperties": {"type": "none", "Tambient": 900}}
        load_radiation_properties(config, lb, True, logger)
        assert lb.calls == []

    def test_missing_type_treated_as_none(self, logger):
        from LBM.config._config_loader import load_radiation_properties

        lb = _RecordingLb()
        load_radiation_properties({"radiationProperties": {"Tambient": 900}}, lb, True, logger)
        assert lb.calls == []

    def test_ramp_without_sink_warns(self, logger, caplog):
        from LBM.config._config_loader import load_radiation_properties
        from LBM.util.flag import RADIATION_MODEL

        lb = _RecordingLb()
        config = {"radiationProperties": {"type": "ramp", "start": 300, "rate": 1.0}}
        with caplog.at_level(logging.WARNING):
            load_radiation_properties(config, lb, True, logger, ramps=None)
        assert lb.calls == [(RADIATION_MODEL.SURFACE_UNIFORM, 300.0)]
        assert any("no ramp sink" in r.message for r in caplog.records)

    def test_ramp_with_sink_no_warning(self, logger, caplog):
        from LBM.config._config_loader import load_radiation_properties

        lb = _RecordingLb()
        config = {"radiationProperties": {"type": "ramp", "start": 300, "rate": 1.0}}
        with caplog.at_level(logging.WARNING):
            load_radiation_properties(config, lb, True, logger, ramps=[])
        assert not any("no ramp sink" in r.message for r in caplog.records)

    @pytest.mark.parametrize("key", ["coolEnhance", "cylCorrection"])
    def test_retired_calibrated_knobs_rejected_on_any_solver(self, key, logger):
        """Retirement must not be solver-conditional.  The old behaviour warned
        "has no effect" on 2D/3D while ax silently applied the multiplier --
        i.e. the same config meant two different things across formats.  Now the
        key raises wherever it appears, and a solver that never had the field
        (`_RecordingLb`) is the proof the rejection is not hasattr-gated."""
        from LBM.config._config_loader import load_radiation_properties

        lb = _RecordingLb()
        with pytest.raises(ValueError, match=key):
            load_radiation_properties(
                {"radiationProperties": {"type": "mean_temp", key: 5.0}},
                lb, True, logger)

    def test_missing_section_warns(self, logger, caplog):
        """module.radiation=true 但无 radiationProperties 段 → 警告（原静默）。"""
        from LBM.config._config_loader import load_radiation_properties

        lb = _RecordingLb()
        with caplog.at_level(logging.WARNING):
            load_radiation_properties({}, lb, True, logger)
        assert lb.calls == []
        assert any("no radiationProperties section" in r.message for r in caplog.records)


class TestNormaliseNumericStrings:
    """YAML 1.1 unsigned-exponent rescue: '1.0e10' lands as str, must float."""

    def test_unsigned_exponent_scientific(self):
        cfg = {"outputControl": {"vtk": {"interval": "1.0e10"},
                                 "log": {"interval": "5e3"}}}
        _, n = normalise_numeric_strings(cfg)
        assert cfg["outputControl"]["vtk"]["interval"] == 1.0e10
        assert cfg["outputControl"]["log"]["interval"] == 5e3
        assert n == 2

    def test_idempotent_on_typed_numbers(self):
        cfg = {"a": 1.0e10, "b": 0.05, "c": 3}
        _, n = normalise_numeric_strings(cfg)
        assert n == 0 and cfg == {"a": 1.0e10, "b": 0.05, "c": 3}

    def test_integer_shaped_strings_stay_strings(self):
        """'123' may name things (species keys, paths) — never converted."""
        cfg = {"name": "123", "path": "run_42"}
        _, n = normalise_numeric_strings(cfg)
        assert n == 0
        assert cfg["name"] == "123" and cfg["path"] == "run_42"

    def test_negative_and_plus_exponents_and_dot_forms(self):
        cfg = {"a": "-1.5e-3", "b": "+2.5E+2", "c": ".5", "d": "1."}
        _, n = normalise_numeric_strings(cfg)
        assert cfg["a"] == -1.5e-3 and cfg["b"] == 2.5e2
        assert cfg["c"] == 0.5 and cfg["d"] == 1.0
        assert n == 4

    def test_non_numeric_strings_untouched(self):
        cfg = {"formula": "0.6+0.32*T", "path": "a/b_1e3", "name": "ax688"}
        _, n = normalise_numeric_strings(cfg)
        assert n == 0
        assert cfg["formula"] == "0.6+0.32*T"

    def test_recurses_into_lists(self):
        cfg = {"data": [1, "2.5e1", "keep", ["3e0"]]}
        _, n = normalise_numeric_strings(cfg)
        assert cfg["data"] == [1, 25.0, "keep", [3.0]]
        assert n == 2
