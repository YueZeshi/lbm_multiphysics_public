"""固相 mixture 的 cp/k 不许停在物种构造缺省上（OI-24，2026-11-24）。

thermalPropertiesSolid.capacity / conductivity 的 type=mixture 两个加权平均在 2D/3D 直接读
每个 FIX 固相物种的 capacity_m / conductivity，而这两个 getter 在物种没写 thermal 时返回
构造缺省（cp 100 J/(kgK)、k 1.0 W/(mK)，见 SpecieMixin 的 _init_specie_defaults）。默认
k=1.0 比木料 0.2046 大 5 倍、比 char 0.0936 大 10 倍，而且**不报错**：固相表观扩散率随该
物种的质量份额静默偏大（3D park6 配置里的 moisture 就一直停在这个状态，只是它质量恒 0）。

ax 早就有正确的语义（LBM_ax/_io.py 的 _rebuild_fix_props：表里没有 -> 场级 TS_conductivity /
TS_capacity）。修法是把同一道回落到 2D/3D 的加载器里补齐（R13 三格式同一道算术），并用点名
WARNING 写进日志（R16 不许静默猜默认值）。

三条腿：

① 完全没写 thermal + 带质量 ⇒ 加载后物种拿到场级 k/cp（不是 1.0/100），并有 WARNING；
② 只写了 capacity（半张表）⇒ capacity 用表里的值、conductivity 回落场级值；
③ 2D 与 3D 同夹具 ⇒ 物种表逐位相同（R13 parity）。

道次：只走加载器（_load_all），不 init kernel，属快道。
"""
from __future__ import annotations

import logging

import pytest

from LBM.config import load_config
from LBM.config._case_factory import build_case, write_case
from LBM.run.runner import SimulationRunner
from LBM.util.flag import SPECIE_UNIT

LOGGER = logging.getLogger("test_solid_mixture_fallback")


def _cfg(dim=2, drop=None, char_mass=None):
    """柱/球固相 + 化学 + 固相 mixture 物性；drop 用来故意漏表。"""
    if dim == 3:
        geometry = {
            "sphere_zone": {
                "type": "sphere",
                "center": [0.008, 0.008, 0.012],
                "radius": 0.004,
                "volumeFraction": True,
            }
        }
        grid = {"nx": 16, "ny": 16, "nz": 24}
    else:
        geometry = {
            "sphere_zone": {
                "type": "cylinder",
                "center": [0.008, 0.008, 0.0],
                "radius": 0.004,
                "height": 0.002,
                "axis": [0, 0, 1],
            }
        }
        grid = {"nx": 16, "ny": 16}
    # initialCondition.chemical 的条目必须是映射（标量会被读成 value=0，见
    # src/LBM/app.py::_load_chemical_ic）。
    chemical = {"wood": {"value": 630.0}, "N2": {"value": 1.0}}
    if char_mass is not None:
        chemical["char"] = {"value": float(char_mass)}
    cfg = build_case(
        dim=dim,
        dx=1e-3,
        dt=1e-3,
        name="solid_mixture_fallback_%dd" % dim,
        temperature=True,
        chemistry=True,
        porous_media=True,
        geometry=geometry,
        initial_conditions={
            "flow": {"rho": 1.0, "velocity": [0.0, 0.0, 0.0]},
            "thermal": {"T": 305.0, "TF": 305.0, "TS": 305.0},
            "solid": {
                "particle": {
                    "zone": "sphere_zone",
                    "type": "poro",
                    "rho": 630.0,
                    "porosity": 0.4,
                    "exchangeSurface": 1.0e5,
                    "exchangeCoef": 2.0,
                }
            },
            "chemical": chemical,
        },
        **grid,
    )
    cfg["chemicalProperties"]["diffusionForm"] = "concentration"
    cfg["chemicalProperties"]["species"]["wood"]["thermal"] = {
        "capacity": 1800.0,
        "conductivity": 0.2046,
    }
    if drop != "thermal":
        table = {"capacity": 1054.0, "conductivity": 0.0936}
        if drop:
            table.pop(drop)
        cfg["chemicalProperties"]["species"]["char"]["thermal"] = table
    cfg["thermalPropertiesSolid"]["capacity"] = {"type": "mixture"}
    cfg["thermalPropertiesSolid"]["conductivity"] = {"type": "mixture"}
    return cfg


def _runner(tmp_path, cfg, tag="case"):
    path = write_case(cfg, tmp_path / (tag + ".yaml"))
    runner = SimulationRunner(load_config(path, plain=True), LOGGER)
    runner.mode = "verify"
    runner._load_all()
    return runner


def test_species_without_thermal_takes_the_field_level_value(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        runner = _runner(tmp_path, _cfg(dim=2, drop="thermal", char_mass=1.0))
    lb = runner.lb
    by_name = {sp.name: sp for sp in lb.species}
    char = by_name["char"]
    assert float(char.cond) == pytest.approx(float(lb.TS.cond), rel=1e-12), (
        "没写 thermal 的固相物种必须回落到场级 k（ax 的 _rebuild_fix_props 语义），"
        "不是物种构造缺省 1.0 W/(mK)"
    )
    assert float(char.cond) != pytest.approx(1.0, rel=1e-9)
    assert float(char.capa) == pytest.approx(float(lb.TS.cm), rel=1e-12)
    assert int(char.unit) == int(SPECIE_UNIT.MASS)
    assert getattr(lb, "_solid_mixture_fallback", ()), "回落必须在日志/属性里有痕迹"
    assert any("no thermal table" in rec.getMessage() for rec in caplog.records), (
        "回落必须留下点名 WARNING（R16：不许静默猜默认值）"
    )


def test_half_table_keeps_the_written_half(tmp_path):
    runner = _runner(tmp_path, _cfg(dim=2, drop="conductivity"))
    by_name = {sp.name: sp for sp in runner.lb.species}
    char = by_name["char"]
    assert float(char.capa) == pytest.approx(1054.0, rel=1e-12), (
        "表里写了的 capacity 必须保留"
    )
    assert float(char.cond) == pytest.approx(float(runner.lb.TS.cond), rel=1e-12), (
        "表里没写的 conductivity 回落场级值"
    )


def test_2d_and_3d_read_the_same_table(tmp_path):
    two = _runner(tmp_path, _cfg(dim=2, drop="thermal", char_mass=1.0), tag="c2")
    three = _runner(tmp_path, _cfg(dim=3, drop="thermal", char_mass=1.0), tag="c3")
    for arm in (two, three):
        by_name = {sp.name: sp for sp in arm.lb.species}
        char = by_name["char"]
        assert float(char.cond) == pytest.approx(float(arm.lb.TS.cond), rel=1e-12)
        assert float(char.capa) == pytest.approx(float(arm.lb.TS.cm), rel=1e-12)
    two_char = {sp.name: sp for sp in two.lb.species}["char"]
    three_char = {sp.name: sp for sp in three.lb.species}["char"]
    assert float(two_char.cond) == pytest.approx(float(three_char.cond), rel=1e-12)
    assert float(two_char.capa) == pytest.approx(float(three_char.capa), rel=1e-12)
