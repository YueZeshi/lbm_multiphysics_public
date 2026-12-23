"""test_config_validator.py — unit tests for _config_validator.py (pure Python, no Taichi).

Tests validate_config() and helper validators for each YAML config section.
"""

from LBM.config._config_validator import (
    _categorize_by_section,
    _format_section_table,
    _validate_boundary_conditions,
    _validate_module_sections,
    _validate_steady_state_section,
    _validate_thermal_section,
    validate_config,
)


class TestCategorize:
    """_categorize_by_section and _format_section_table."""

    def test_categorize_by_section(self):
        items = ["  basic.name missing", "  spaceControl.DX missing"]
        cat = _categorize_by_section(items)
        assert "basic" in cat
        assert "spaceControl" in cat
        assert len(cat["basic"]) == 1

    def test_format_section_table(self):
        err_cat = {"basic": ["  basic.name missing"]}
        warn_cat = {"spaceControl": ["  spaceControl.DX missing"]}
        table = _format_section_table(err_cat, warn_cat)
        assert "basic" in table
        assert "spaceControl" in table
        assert "Errors" in table
        assert "Warnings" in table


class TestValidateThermalSection:
    """_validate_thermal_section."""

    def test_missing_section(self):
        err, warn = [], []
        _validate_thermal_section({}, "thermalPropertiesFluid", err, warn)
        assert len(err) == 1
        assert "thermalPropertiesFluid" in err[0]

    def test_missing_conductivity(self):
        config = {"thermalPropertiesFluid": {}}
        err, warn = [], []
        _validate_thermal_section(config, "thermalPropertiesFluid", err, warn)
        assert any("conductivity" in e for e in err)

    def test_conductivity_constant_no_value(self):
        config = {"thermalPropertiesFluid": {"conductivity": {"type": "constant"}}}
        err, warn = [], []
        _validate_thermal_section(config, "thermalPropertiesFluid", err, warn)
        assert any("value" in e for e in err)

    def test_valid_conductivity(self):
        config = {"thermalPropertiesFluid": {
            "conductivity": {"type": "constant", "value": 0.025},
            "capacity": {"type": "constant", "value": 1000},
        }}
        err, warn = [], []
        _validate_thermal_section(config, "thermalPropertiesFluid", err, warn)
        assert len(err) == 0

    def test_capacity_constant_no_value(self):
        config = {"thermalPropertiesFluid": {"capacity": {"type": "constant"}}}
        err, warn = [], []
        _validate_thermal_section(config, "thermalPropertiesFluid", err, warn)
        assert any("value" in e for e in err)


class TestValidateBoundaryConditions:
    """_validate_boundary_conditions."""

    def test_missing_faces_2d(self):
        err, warn = [], []
        _validate_boundary_conditions({}, 2, err, warn)
        assert len(err) == 4  # left, right, down, up all missing

    def test_valid_2d_inlet_outlet(self):
        bc = {
            "left": {"flow": {"type": "inlet", "velocity": [1, 0]}},
            "right": {"flow": {"type": "outlet", "rho": 1.0}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }
        err, warn = [], []
        _validate_boundary_conditions(bc, 2, err, warn)
        assert len(err) == 0

    def test_extra_faces_warn(self):
        bc = {"left": {"flow": {"type": "wall"}}, "right": {"flow": {"type": "wall"}},
              "down": {"flow": {"type": "wall"}}, "up": {"flow": {"type": "wall"}},
              "forward": {"flow": {"type": "wall"}}, "back": {"flow": {"type": "wall"}}}
        err, warn = [], []
        _validate_boundary_conditions(bc, 2, err, warn)
        # 2D expects 4 faces, extra forward/back should trigger warnings
        assert any("forward" in w or "back" in w for w in warn)


class TestValidateSteadyState:
    """_validate_steady_state_section."""

    def test_no_section(self):
        err, warn = [], []
        _validate_steady_state_section({}, err, warn)
        assert len(err) == 0
        assert len(warn) == 0

    def test_enabled_not_bool(self):
        err, warn = [], []
        _validate_steady_state_section({"steadyState": {"enabled": "yes"}}, err, warn)
        assert any("bool" in e for e in err)

    def test_valid(self):
        err, warn = [], []
        _validate_steady_state_section({
            "steadyState": {"enabled": True, "checkInterval": 0.5, "velocityTolerance": 1e-5}
        }, err, warn)
        assert len(err) == 0


class TestValidateConfig:
    """validate_config integration."""

    def test_empty_config(self):
        exit_code = validate_config({})
        assert exit_code == 1  # errors found

    @staticmethod
    def _minimal_config():
        return {
            "basic": {"dimension": 2, "name": "test"},
            "spaceControl": {"geometry": [10, 20], "DX": 0.001},
            "timeControl": {"DT": 1e-5, "endTime": 1.0},
            "outputControl": {"log": {"interval": 0.1}, "vtk": {"interval": 1.0, "path": "output"}, "snapshot": {"interval": 10}},
            "module": {"temperature": False, "porous_media": False, "chemistry": False, "radiation": False},
            "flowProperties": {"viscosity": {"type": "constant", "value": 1e-5}},
            "boundaryCondition": {"left": {"flow": {"type": "inlet", "velocity": [1, 0]}},
                                  "right": {"flow": {"type": "outlet", "rho": 1.0}},
                                  "down": {"flow": {"type": "wall"}},
                                  "up": {"flow": {"type": "wall"}}},
            "initialCondition": {"flow": {"rho": 1.0, "velocity": [0, 0, 0]}},
        }

    def test_minimal_config(self):
        exit_code = validate_config(self._minimal_config())
        assert exit_code == 0  # no errors

    def test_aa_wall_closure_enum(self):
        """A bad selector must fail at --check-config, before any solver exists."""
        good = self._minimal_config()
        good["basic"]["aaWallClosure"] = "NEBB"
        assert validate_config(good) == 0
        bad = self._minimal_config()
        bad["basic"]["aaWallClosure"] = "bogus"
        assert validate_config(bad) == 1

    def test_particle_model_deprecated(self):
        """particleModel 段已废弃:必须显式报错而非 ModuleNotFoundError."""
        config = {
            "basic": {"dimension": 2, "name": "test"},
            "spaceControl": {"geometry": [10, 20], "DX": 0.001},
            "timeControl": {"DT": 1e-5, "endTime": 1.0},
            "outputControl": {"log": {"interval": 0.1}, "vtk": {"interval": 1.0, "path": "output"}, "snapshot": {"interval": 10}},
            "module": {"temperature": False, "porous_media": False, "chemistry": False, "radiation": False},
            "flowProperties": {"viscosity": {"type": "constant", "value": 1e-5}},
            "boundaryCondition": {"left": {"flow": {"type": "inlet", "velocity": [1, 0]}},
                                  "right": {"flow": {"type": "outlet", "rho": 1.0}},
                                  "down": {"flow": {"type": "wall"}},
                                  "up": {"flow": {"type": "wall"}}},
            "initialCondition": {"flow": {"rho": 1.0, "velocity": [0, 0, 0]}},
            "particleModel": {"dp": 0.002, "n_nodes": 20},
        }
        exit_code = validate_config(config)
        assert exit_code == 1  # deprecated section must fail validation
        # 错误消息必须指向废弃原因,不能是导入粒子模块时的 ModuleNotFoundError


class TestTemperatureOffOn3d:
    """3D has no temperature-off path when the case still needs T (R16: fail at config time).

    Without this leg the loader dies much later with
    `AttributeError: 'LBM3DSolver' object has no attribute 'TF'`, so the rule is the only guard.
    """

    @staticmethod
    def _config(geometry, faces, chemistry=False, radiation=False):
        bc = {name: {"flow": {"type": "wall"}, **spec} for name, spec in faces.items()}
        return {
            "spaceControl": {"geometry": geometry},
            "boundaryCondition": bc,
            "module": {
                "temperature": False,
                "chemistry": chemistry,
                "radiation": radiation,
                "porous_media": False,
            },
        }

    def _errors(self, config):
        errors, warnings = [], []
        _validate_module_sections(config, config["module"], errors, warnings)
        return errors

    def test_3d_with_thermal_bc_is_rejected_and_names_the_key(self):
        config = self._config(
            [0.05, 0.05, 0.3],
            {"left": {}, "right": {}, "forward": {}, "back": {},
             "down": {"thermalFluid": {"type": "fixedValue", "value": 879.0}},
             "up": {"thermalFluid": {"type": "zeroGradient"}}},
        )
        errors = self._errors(config)
        assert any("module.temperature: false" in e for e in errors), errors
        assert any("not supported when the case still needs T" in e for e in errors), errors
        # the message must say what to do instead, not just that it is wrong
        assert any("Keep 'module.temperature: true'" in e for e in errors), errors

    def test_3d_with_chemistry_is_rejected(self):
        config = self._config([0.05, 0.05, 0.3], {"left": {}, "right": {}}, chemistry=True)
        errors = self._errors(config)
        assert any("module.temperature: false" in e for e in errors), errors

    def test_flow_only_3d_with_temperature_off_stays_legal(self):
        """poi3d_* / _vv_sphere_viz run today with temperature off — the rule must not kill them."""
        config = self._config([0.05, 0.05, 0.3], {"left": {}, "right": {}, "down": {}, "up": {}})
        assert self._errors(config) == []

    def test_2d_with_thermal_bc_is_not_rejected(self):
        """The 2D solver owns the temperature field lazily; the rule is 3D-only."""
        config = self._config(
            [0.05, 0.05],
            {"left": {}, "right": {}, "down": {"thermalFluid": {"type": "zeroGradient"}},
             "up": {}},
        )
        assert self._errors(config) == []
