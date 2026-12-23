"""Tests for --check-config validation (current LBM.config._config_validator API).

The old test_check_config_validation.py (7k lines) targeted a per-section
validator API that was consolidated into LBM.config._config_validator. That API
no longer exists (cli.py re-exports only validate_config/clean_outputs/
launch_visualizer). This rewrite tests the actual, current validator:

- LBM.config._config_validator helper validators that exist today
- validate_config() integration on representative configs
- cli.run(..., check_config=True) CLI wiring (raises SystemExit with exit code)

Unit tests for the pure helpers live in tests/core/test_config_validator.py;
this file focuses on validate_config() integration + the CLI check-config path.
"""

import logging

import pytest

from tests.harness import add_path

pytestmark = pytest.mark.config_validation

add_path("src")

from LBM.config._config_validator import (  # noqa: E402
    _validate_boundary_conditions,
    _validate_chemical_section,
    _validate_initial_condition,
    _validate_steady_state_section,
    _validate_thermal_section,
    validate_config,
)


def _logger():
    """Silent logger for testing."""
    log = logging.getLogger("test_check_config")
    log.addHandler(logging.NullHandler())
    return log


def _valid_config():
    """A minimal, valid 2D config (mirrors examples/2D/poiseuille)."""
    return {
        "basic": {"dimension": 2, "name": "test", "streaming": "AB"},
        "spaceControl": {"geometry": [80, 20], "DX": 0.001},
        "timeControl": {"DT": 1e-5, "endTime": 1.0},
        "outputControl": {
            "log": {"interval": 0.1},
            "vtk": {"interval": 1.0, "path": "output"},
            "snapshot": {"interval": 10},
        },
        "module": {
            "temperature": False,
            "porous_media": False,
            "chemistry": False,
            "radiation": False,
        },
        "flowProperties": {"eos": "compressible", "viscosity": 0.01},
        "boundaryCondition": {
            "left": {"flow": {"type": "inlet", "velocity": [0.01, 0]}},
            "right": {"flow": {"type": "outlet", "rho": 1.0}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        },
        "initialCondition": {"flow": {"rho": 1.0, "velocity": [0, 0, 0]}},
    }


# ═══════════════════════════════════════════════════════════════════
# _validate_initial_condition (current signature: config, errors, warnings, n_comp)
# ═══════════════════════════════════════════════════════════════════


class TestValidateInitialCondition:
    def test_missing_section_errors(self):
        err, warn = [], []
        _validate_initial_condition({}, err, warn)
        assert any("initialCondition" in e for e in err)

    def test_flow_velocity_short_warns(self):
        err, warn = [], []
        cfg = {"initialCondition": {"flow": {"velocity": [1.0]}}}
        _validate_initial_condition(cfg, err, warn, n_comp=3)
        assert any("velocity" in w for w in warn)

    def test_flow_velocity_full_no_warning(self):
        err, warn = [], []
        cfg = {"initialCondition": {"flow": {"velocity": [1.0, 0, 0]}}}
        _validate_initial_condition(cfg, err, warn, n_comp=3)
        assert not any("velocity" in w for w in warn)

    def test_no_flow_no_error(self):
        err, warn = [], []
        cfg = {"initialCondition": {"chemical": {"wood": {"zone": "ALL", "value": 1}}}}
        _validate_initial_condition(cfg, err, warn)
        assert len(err) == 0


# ═══════════════════════════════════════════════════════════════════
# _validate_thermal_section
# ═══════════════════════════════════════════════════════════════════


class TestValidateThermalSection:
    def test_missing_section_errors(self):
        err, warn = [], []
        _validate_thermal_section({}, "thermalPropertiesFluid", err, warn)
        assert any("thermalPropertiesFluid" in e for e in err)

    def test_conductivity_constant_no_value_errors(self):
        cfg = {"thermalPropertiesFluid": {"conductivity": {"type": "constant"}}}
        err, warn = [], []
        _validate_thermal_section(cfg, "thermalPropertiesFluid", err, warn)
        assert any("value" in e for e in err)

    def test_valid_constant_clean(self):
        cfg = {
            "thermalPropertiesFluid": {
                "conductivity": {"type": "constant", "value": 0.025},
                "capacity": {"type": "constant", "value": 1000},
            }
        }
        err, warn = [], []
        _validate_thermal_section(cfg, "thermalPropertiesFluid", err, warn)
        assert len(err) == 0
        assert len(warn) == 0

    def test_unrecognized_conductivity_type_flagged(self):
        """未识别 conductivity.type 必须被标记——验证器现为**错误**级
        （比旧 warning 契约更严格，符合显式拒绝约定；f560319c 时的
        warning 断言过时）。"""
        cfg = {
            "thermalPropertiesFluid": {
                "conductivity": {"type": "quantum", "value": 1},
                "capacity": {"type": "constant", "value": 1000},
            }
        }
        err, warn = [], []
        _validate_thermal_section(cfg, "thermalPropertiesFluid", err, warn)
        assert any("conductivity.type" in e for e in err)
        assert not any("conductivity.type" in w for w in warn)


# ═══════════════════════════════════════════════════════════════════
# _validate_boundary_conditions
# ═══════════════════════════════════════════════════════════════════


class TestValidateBoundaryConditions:
    def test_missing_faces_2d(self):
        err, warn = [], []
        _validate_boundary_conditions({}, 2, err, warn)
        assert len(err) == 4  # left, right, down, up

    def test_valid_2d_inlet_outlet(self):
        bc = {
            "left": {"flow": {"type": "inlet", "velocity": [0.01, 0]}},
            "right": {"flow": {"type": "outlet", "rho": 1.0}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }
        err, warn = [], []
        _validate_boundary_conditions(bc, 2, err, warn)
        assert len(err) == 0

    def test_inlet_missing_velocity_errors(self):
        bc = {
            "left": {"flow": {"type": "inlet"}},
            "right": {"flow": {"type": "outlet", "rho": 1.0}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }
        err, warn = [], []
        _validate_boundary_conditions(bc, 2, err, warn)
        assert any("velocity" in e for e in err)

    def test_outlet_missing_rho_is_allowed(self):
        # rho is Optional for outlet/outlet_pressure — loader defaults to 1.0
        # (app._load_flow_bc) and README documents it, so no error is raised.
        bc = {
            "left": {"flow": {"type": "inlet", "velocity": [0.01, 0]}},
            "right": {"flow": {"type": "outlet"}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }
        err, warn = [], []
        _validate_boundary_conditions(bc, 2, err, warn)
        assert len(err) == 0

    def test_extra_face_warns(self):
        bc = {
            "left": {"flow": {"type": "wall"}},
            "right": {"flow": {"type": "wall"}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
            "forward": {"flow": {"type": "wall"}},
        }
        err, warn = [], []
        _validate_boundary_conditions(bc, 2, err, warn)
        assert any("forward" in w for w in warn)

    def test_unrecognized_flow_type_errors(self):
        """An unknown face type is an error, not a warning.

        It used to be a warning while the loader silently ignored the value and
        left the face at the constructor default — so `type: inelt` produced a
        wall, ran to completion and `--check-config` still exited 0
        (fuzz finding).
        """
        bc = {
            "left": {"flow": {"type": "quantum"}},
            "right": {"flow": {"type": "outlet", "rho": 1.0}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }
        err, warn = [], []
        _validate_boundary_conditions(bc, 2, err, warn)
        assert any("flow.type" in e for e in err)
        assert not any("flow.type" in w for w in warn)

    def test_axis_flow_type_is_recognized(self):
        """`axis` is used by configs/vv_creeping_sphere_ax.yaml and must not warn."""
        bc = {
            "left": {"flow": {"type": "axis"}},
            "right": {"flow": {"type": "wall"}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }
        err, warn = [], []
        _validate_boundary_conditions(bc, 2, err, warn)
        assert not any("flow.type" in e for e in err)
        assert not any("flow.type" in w for w in warn)


# ═══════════════════════════════════════════════════════════════════
# _validate_chemical_section
# ═══════════════════════════════════════════════════════════════════


class TestValidateChemicalSection:
    def test_no_section_no_error(self):
        err, warn = [], []
        _validate_chemical_section({}, err, warn)
        assert len(err) == 0

    def test_missing_type_errors(self):
        err, warn = [], []
        _validate_chemical_section({"chemicalProperties": {}}, err, warn)
        assert any("type" in e for e in err)

    def test_input_missing_species_errors(self):
        err, warn = [], []
        _validate_chemical_section(
            {"chemicalProperties": {"type": "input"}}, err, warn
        )
        assert any("species" in e for e in err)

    def test_unrecognized_type_warns(self):
        err, warn = [], []
        _validate_chemical_section(
            {"chemicalProperties": {"type": "quantum"}}, err, warn
        )
        assert any("type" in w for w in warn)

    def test_species_thermodynamic_constant_no_capacity_errors(self):
        err, warn = [], []
        cfg = {
            "chemicalProperties": {
                "type": "input",
                "species": {
                    "N2": {"thermodynamic": {"type": "constant"}}
                },
            }
        }
        _validate_chemical_section(cfg, err, warn)
        assert any("capacity" in e for e in err)


# ═══════════════════════════════════════════════════════════════════
# _validate_steady_state_section
# ═══════════════════════════════════════════════════════════════════


class TestValidateSteadyState:
    def test_no_section_clean(self):
        err, warn = [], []
        _validate_steady_state_section({}, err, warn)
        assert len(err) == 0
        assert len(warn) == 0

    def test_enabled_not_bool_errors(self):
        err, warn = [], []
        _validate_steady_state_section(
            {"steadyState": {"enabled": "yes"}}, err, warn
        )
        assert any("bool" in e for e in err)

    def test_bad_interval_errors(self):
        err, warn = [], []
        _validate_steady_state_section(
            {"steadyState": {"enabled": True, "checkInterval": -1}}, err, warn
        )
        assert any("checkInterval" in e for e in err)

    def test_valid_clean(self):
        err, warn = [], []
        _validate_steady_state_section(
            {
                "steadyState": {
                    "enabled": True,
                    "checkInterval": 0.5,
                    "velocityTolerance": 1e-5,
                    "temperatureTolerance": 0.01,
                }
            },
            err,
            warn,
        )
        assert len(err) == 0


# ═══════════════════════════════════════════════════════════════════
# validate_config integration
# ═══════════════════════════════════════════════════════════════════


class TestValidateConfigIntegration:
    def test_empty_config_errors(self):
        assert validate_config({}) == 1

    def test_valid_config_passes(self):
        assert validate_config(_valid_config()) == 0

    def test_missing_sections_errors(self):
        cfg = dict(_valid_config())
        cfg.pop("spaceControl")
        cfg.pop("timeControl")
        cfg.pop("outputControl")
        cfg.pop("flowProperties")
        assert validate_config(cfg) == 1

    def test_scalar_viscosity_does_not_crash(self):
        """Scalar shorthand viscosity: 0.01 must not raise."""
        cfg = _valid_config()
        assert validate_config(cfg) == 0

    def test_thermal_enabled_requires_thermal_sections(self):
        cfg = _valid_config()
        cfg["module"]["temperature"] = True
        assert validate_config(cfg) == 1  # missing thermalPropertiesFluid/Solid

    def test_bad_streaming_warns_but_passes(self):
        cfg = _valid_config()
        cfg["basic"]["streaming"] = "quantum"
        # streaming is only a warning, not an error -> exit 0
        assert validate_config(cfg) == 0

    def test_chemistry_enabled_valid_input_passes(self):
        cfg = _valid_config()
        cfg["module"]["chemistry"] = True
        # Configured chemistry defaults to diffusionForm=mass_fraction, which
        # requires naming the inert (dependent) carrier species.
        cfg["chemicalProperties"] = {
            "type": "input",
            "inertSpecie": "N2",
            "species": {
                "N2": {"thermodynamic": {"type": "constant", "capacity": 1000}}
            },
        }
        assert validate_config(cfg) == 0


# ═══════════════════════════════════════════════════════════════════
# CLI --check-config wiring (cli.run raises SystemExit with exit code)
# ═══════════════════════════════════════════════════════════════════


class TestCliCheckConfigWiring:
    def _invoke(self, config: dict, tmp_path):
        """Run `lbm --check-config <yaml>` via click CliRunner, return result."""
        from click.testing import CliRunner

        from cli import run

        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(_yaml_dump(config), encoding="utf-8")
        runner = CliRunner()
        return runner.invoke(run, ["--check-config", "--config", str(yaml_path)])

    def test_cli_check_config_valid_raises_zero(self, tmp_path):
        result = self._invoke(_valid_config(), tmp_path)
        assert result.exit_code == 0

    def test_cli_check_config_invalid_raises_one(self, tmp_path):
        bad = _valid_config()
        bad.pop("spaceControl")
        result = self._invoke(bad, tmp_path)
        assert result.exit_code == 1


def _yaml_dump(config: dict) -> str:
    """Render a config dict as YAML text (used for CLI wiring tests)."""
    from ruamel.yaml import YAML

    yaml = YAML()
    import io

    buf = io.StringIO()
    yaml.dump(config, buf)
    return buf.getvalue()
