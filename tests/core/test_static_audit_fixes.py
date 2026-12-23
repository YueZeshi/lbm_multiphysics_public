"""test_static_audit_fixes.py — 第二批静态审计修复回归（S4/S10/S11/S12/S13/S14）。

 的 config 健壮性批量：拼错键/
未知 type/能力缺失从"静默降级"改为显式 raise 或 warning。全部纯 Python
（stub lb，无 Taichi 字段、无 JIT）。
"""

import logging

import numpy as np
import pytest

from LBM.app import _load_solid_ic
from LBM.config._config_loader import (
    _load_specie_thermodynamic,
    _specie_unit,
    load_basic_config,
    load_thermal_properties_solid,
)
from LBM.config._config_validator import _validate_thermal_section, validate_config


@pytest.fixture
def logger():
    return logging.getLogger("test_static_audit_fixes")


class _Null:
    """万物 stub：任意属性访问得 None/自身，可调用返回 None。"""

    def __getattr__(self, name):
        return _Null()

    def __call__(self, *a, **k):
        return None


def _noop(*a, **k):
    pass


class _StubLb:
    """带能力标记的 loader stub：hasattr 即能力；thermal 前置调用全部 no-op。"""

    # load_thermal_properties_solid 在 solidCp 之前触达的 setter
    set_TS_delay = _noop
    set_solid_Trange = _noop
    set_solid_shape_factor = _noop
    set_solid_thermal_diff = _noop
    set_solid_thermal_diff_derived = _noop
    set_solid_conductivity = _noop
    set_solid_conductivity_poly = _noop
    set_solid_conductivity_mixture = _noop
    set_solid_capacity = _noop
    set_solid_capacity_poly = _noop
    set_solid_capacity_NASA7 = _noop
    set_solid_capacity_mixture = _noop

    def __init__(self, *, drag_seed=False, solid_cp=False):
        self.poro = False
        if drag_seed:
            self.set_drag_seed_compensation = lambda flag: None
            self.set_wall_mass_projection = lambda flag: None
        if solid_cp:
            self.set_solid_cp_species = lambda cp: None


# ── S4：initialCondition.solid ────────────────────────────────────────────

class TestS4SolidIcDispatch:
    def test_unknown_type_raises(self, logger):
        with pytest.raises(ValueError, match="Unknown initialCondition.solid.type"):
            _load_solid_ic(
                {"solid": {"s1": {"type": "porous"}}},
                _Null(), False, False, False, {}, {}, logger,
            )

    def test_poro_without_module_warns(self, logger, caplog):
        lb = _StubLb()
        with caplog.at_level(logging.WARNING):
            # isPoro=False（module.porous_media 关）→ poro 条目只警告不装载
            _load_solid_ic(
                {"solid": {"s1": {"type": "poro", "zone": "z"}}},
                lb, False, False, False, {}, {}, logger,
            )
        assert any("module.porous_media is false" in r.message for r in caplog.records)

    def test_unknown_porous_model_raises(self, logger):
        class Lb(_StubLb):
            poro = True
            nx = ny = nz = 2
            set_porous_solid = staticmethod(_noop)

        solid = {
            "type": "poro", "zone": "z", "porosity": 0.4, "rho": 630,
            "porousModel": "darcy_forchheimer",  # 下划线拼写：porousMedia 节口径
        }
        geo = {"z": (np.ones((2, 2, 2)), np.zeros((2, 2, 2)),
                     np.zeros((2, 2, 2)), {})}
        with pytest.raises(ValueError, match="Unknown initialCondition.solid.porousModel"):
            # 位置参数 = (isThermal, isPoro, isRadiation)
            _load_solid_ic(
                {"solid": {"s1": solid}}, Lb(), False, True, False, geo, {}, logger,
            )


# ── S10：ax-only 键能力缺失 → 改为「键已移除，按名 raise」（R86 翻极性） ────
#
# 原来这里钉的是 ``load_scalar_stream_mode`` 的「非 ax 只 warning」契约。该键与
# 该 loader 符号一起退役：标量闭合只剩一种模式，带这个键的配置必须在
# ``load_basic_config`` 里按名 raise，而不是被静默接受或降级成 warning。

class TestS10RemovedScalarModeKey:
    def test_scalar_stream_mode_key_raises_by_name(self, logger):
        with pytest.raises(ValueError) as excinfo:
            load_basic_config(
                {"basic": {"name": "t", "dimension": 2, "arch": "cpu",
                           "scalarStreamMode": 20}},
                logger,
            )
        msg = str(excinfo.value)
        assert "basic.scalarStreamMode was removed" in msg, msg
        assert "Delete the basic.scalarStreamMode key from the config." in msg, msg

    def test_scalar_stream_mode_absent_silent(self, logger, caplog):
        with caplog.at_level(logging.WARNING):
            load_basic_config(
                {"basic": {"name": "t", "dimension": 2, "arch": "cpu"}}, logger)
        assert not [r for r in caplog.records
                    if "scalarStreamMode" in r.getMessage()]

    def test_the_ax_only_loader_symbol_is_gone(self):
        """R86: the stale loader function is the assertion's subject now."""
        import LBM.config._config_loader as loader
        assert not hasattr(loader, "load_scalar_stream_mode")

    def test_solid_cp_config_key_is_rejected(self, logger):
        config = {"thermalPropertiesSolid": {
            "normalize": {"Trange": [300, 1300]},
            "solidCp": {"wood": 2400},
        }}
        with pytest.raises(ValueError, match="thermalPropertiesSolid.solidCp has been removed"):
            load_thermal_properties_solid(config, _StubLb(), True, logger)

    def test_solid_cond_config_key_is_rejected(self, logger):
        config = {"thermalPropertiesSolid": {
            "normalize": {"Trange": [300, 1300]},
            "solidCond": {"wood": 0.25},
        }}
        with pytest.raises(ValueError, match="thermalPropertiesSolid.solidCond has been removed"):
            load_thermal_properties_solid(config, _StubLb(), True, logger)


# ── S11/S12：species type/unit 拼写 raise ─────────────────────────────────

class TestS11SpeciesTypeRaises:
    def test_unknown_thermodynamic_type_raises(self, logger):
        with pytest.raises(ValueError, match="Unknown thermodynamic type"):
            _load_specie_thermodynamic("wood", {"type": "constat"}, _StubLb(), logger)

    def test_unknown_unit_raises(self, logger):
        with pytest.raises(ValueError, match="Unknown reaction unit"):
            _specie_unit("mol-based")  # 前缀拼写错（"mole-base" 仍按 mole 前缀解析）

    def test_unit_prefixes_still_parse(self):
        from LBM.util.flag import SPECIE_UNIT

        assert _specie_unit("mole-based") == SPECIE_UNIT.MOLE
        assert _specie_unit("mass-based") == SPECIE_UNIT.MASS
        assert _specie_unit("mass") == SPECIE_UNIT.MASS

    def test_mass_based_thermodynamic_still_loads(self, logger):
        """存量口径（configs 全部 mass-based）不受收紧影响。"""

        class Specie:
            name = "wood"

        from LBM.util.flag import SPECIE_UNIT

        class Lb:
            def set_specie_capacity(self, sp, capa, unit):
                assert capa == 1500
                assert unit == SPECIE_UNIT.MASS

            def set_specie_enthalpy(self, sp, h, unit):
                assert unit == SPECIE_UNIT.MASS

        _load_specie_thermodynamic(
            Specie(),
            {"type": "constant", "capacity": 1500, "enthalpy": 100, "unit": "mass-based"},
            Lb(), logger,
        )


# ── S13/S14：validator 一致性与词表 ───────────────────────────────────────

class TestS13ValidatorRadiationPorous:
    def _base(self, **module):
        from LBM.config._case_factory import build_case

        m = {"temperature": bool(module.pop("temperature", False)),
             "chemistry": False}
        m.update({k: v for k, v in module.items() if k != "radiation"})
        cfg = build_case(dim=2, nx=20, ny=20, temperature=m["temperature"])
        cfg["module"].update(m)
        if module.get("radiation"):
            cfg["module"]["radiation"] = True
        return cfg

    def test_radiation_without_temperature_rejected(self):
        cfg = self._base(radiation=True)
        rc = validate_config(cfg, dim=2)
        assert rc != 0

    def test_radiation_without_section_rejected(self):
        cfg = self._base(radiation=True, temperature=True)
        cfg.pop("radiationProperties", None)
        rc = validate_config(cfg, dim=2)
        assert rc != 0

    def test_bad_radiation_type_rejected(self):
        cfg = self._base(radiation=True, temperature=True)
        cfg["radiationProperties"] = {"type": "mean_temps"}
        rc = validate_config(cfg, dim=2)
        assert rc != 0

    def test_valid_radiation_passes(self):
        cfg = self._base(radiation=True, temperature=True)
        cfg["radiationProperties"] = {"type": "mean_temp", "Tambient": 879}
        cfg["thermalPropertiesFluid"] = {
            "normalize": {"Trange": [300, 1300]},
            "thermalDiff": {"type": "constant", "value": 1e-4},
            "conductivity": {"type": "constant", "value": 0.0258},
            "capacity": {"type": "constant", "value": 1000},
        }
        cfg["thermalPropertiesSolid"] = {
            "normalize": {"Trange": [300, 1300]},
            "thermalDiff": {"type": "constant", "value": 2.17e-7},
            "conductivity": {"type": "constant", "value": 0.2},
            "capacity": {"type": "constant", "value": 1500},
        }
        rc = validate_config(cfg, dim=2)
        assert rc == 0


class TestS14ValidatorThermalDiffVocab:
    def test_solid_prandtl_rejected(self):
        config = {"thermalPropertiesSolid": {
            "conductivity": {"type": "constant", "value": 0.2},
            "capacity": {"type": "constant", "value": 1500},
            "thermalDiff": {"type": "Prandtl", "Pr": 0.7},
        }}
        err, warn = [], []
        _validate_thermal_section(config, "thermalPropertiesSolid", err, warn)
        assert any("thermalDiff.type" in e for e in err)

    def test_fluid_prandtl_accepted(self):
        config = {"thermalPropertiesFluid": {
            "conductivity": {"type": "constant", "value": 0.0258},
            "capacity": {"type": "constant", "value": 1000},
            "thermalDiff": {"type": "Prandtl", "Pr": 0.7},
        }}
        err, warn = [], []
        _validate_thermal_section(config, "thermalPropertiesFluid", err, warn)
        assert not any("thermalDiff" in e for e in err)
