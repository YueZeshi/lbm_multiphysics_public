"""2D/3D 的 solid mixture cp/k 必须真的吃到物种表；sutherland 的 dynamic 必须响亮拒绝。

两条都是 2026-11-01 做 lbm3D park6 六温度热解时被**静默**踩到的（详见
``tests/docs/experiments/park6_3d_2026-11-01/README.md`` 与 devlog 2026-11-01）：

① ``chemicalProperties.species.<name>.thermal.{capacity,conductivity}`` 只有在
   ``thermalPropertiesSolid.{capacity,conductivity}.type = mixture`` 下才生效。加载器原来用
   ``hasattr(lb, "set_solid_cp_species")`` 做闸门 —— 该 setter 只有 ax 有，于是 2D/3D 整段
   被跳过且**无警告**，固相 cp/k 停在构造缺省（cp=100 J/kgK、k=1 W/mK），而配置里写的
   wood 1800/0.2046 从未生效。3D 算例因此「粒子几乎等温」，把要对比的壳-芯梯度抹平。

② 加载器恒调用 ``lb.set_viscosity_sutherland(As, Ts, dynamic=(basis == "dynamic"))``，
   而 2D/3D 的 setter 没有 ``dynamic`` 参数 ⇒ 任何 2D/3D 配置写
   ``flowProperties.viscosity.type: sutherland`` 都在加载期裸 ``TypeError``。
   修法不是把 dynamic 当没看见：2D/3D 没有 gasState/ρ_g 换算通道，``dynamic=True`` 必须
   响亮失败并指路 kinematic（R16），``dynamic=False``（运动粘度口径）按历史 kernel 口径接。

道次：只走加载器（``_load_all``），不 init kernel、不编译，属快道。
"""
from __future__ import annotations

import logging

import pytest

from LBM.config import load_config
from LBM.config._case_factory import build_case, write_case
from LBM.run.runner import SimulationRunner
from LBM.util.flag import SPECIE_UNIT

LOGGER = logging.getLogger("test_solid_species_mixture_2d3d")


def _cfg(*, dim: int = 3, basis: str = "kinematic", mixture: bool = True) -> dict:
    """小尺寸算例：球/柱固相 + 化学 + mixture 固相物性（2D 用柱，3D 用球）。"""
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
        centre = [0.008, 0.008, 0.012]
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
        centre = None

    cfg = build_case(
        dim=dim,
        dx=1e-3,
        dt=1e-3,
        name=f"solid_species_mix_{dim}d",
        viscosity={
            "type": "sutherland",
            "As": 1.67212e-06,
            "Ts": 170.672,
            "basis": basis,
        },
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
            "chemical": {"wood": 630.0, "N2": 1.0},
        },
        **grid,
    )
    chem = cfg["chemicalProperties"]
    chem["diffusionForm"] = "concentration"  # 3D 只支持 concentration（R31）
    chem["species"]["wood"]["thermal"] = {
        "capacity": 1800.0,
        "conductivity": 0.2046,
    }
    chem["species"]["char"]["thermal"] = {
        "capacity": 1054.0,
        "conductivity": 0.0936,
    }
    if mixture:
        cfg["thermalPropertiesSolid"]["capacity"] = {"type": "mixture"}
        cfg["thermalPropertiesSolid"]["conductivity"] = {"type": "mixture"}
    if centre is not None:
        cfg["sampling"] = {"output_dir": "runs/_tmp_test", "interval": 1e9, "items": []}
    return cfg


def _load(tmp_path, cfg: dict):
    path = write_case(cfg, tmp_path / "case.yaml")
    runner = SimulationRunner(load_config(path, plain=True), LOGGER)
    runner.mode = "verify"
    runner._load_all()
    return runner


@pytest.mark.parametrize("dim", [2, 3])
def test_solid_species_thermal_reaches_mixture_book(tmp_path, dim: int) -> None:
    cfg = _cfg(dim=dim)
    runner = _load(tmp_path, cfg)
    lb = runner.lb
    by_name = {sp.name: sp for sp in lb.species}

    wood = by_name["wood"]
    assert float(wood.capa) == pytest.approx(1800.0, rel=1e-12), (
        "wood 的 capacity 必须是配置里的 1800 J/kgK（不再是构造缺省 100）"
    )
    assert float(wood.cond) == pytest.approx(0.2046, rel=1e-12)
    assert int(wood.unit) == int(SPECIE_UNIT.MASS), (
        "物种 cp 必须以 mass-basis 写入（MIXTURE 分支按 J/kgK 求和）"
    )
    assert float(by_name["char"].capa) == pytest.approx(1054.0, rel=1e-12)
    assert float(by_name["char"].cond) == pytest.approx(0.0936, rel=1e-12)


def test_solid_species_thermal_without_mixture_is_loud(tmp_path) -> None:
    """写了物种 thermal 却没把固相模型切成 mixture ⇒ 加载期响亮失败（R16）。"""
    cfg = _cfg(mixture=False)
    path = write_case(cfg, tmp_path / "case_no_mixture.yaml")
    runner = SimulationRunner(load_config(path, plain=True), LOGGER)
    runner.mode = "verify"
    with pytest.raises(ValueError, match="mixture"):
        runner._load_all()


def test_sutherland_dynamic_is_loudly_rejected_on_2d3d(tmp_path) -> None:
    cfg = _cfg(basis="dynamic")
    path = write_case(cfg, tmp_path / "case_dynamic.yaml")
    runner = SimulationRunner(load_config(path, plain=True), LOGGER)
    runner.mode = "verify"
    with pytest.raises(ValueError, match="dynamic"):
        runner._load_all()


def test_sutherland_kinematic_constant_basis_keeps_loading(tmp_path) -> None:
    cfg = _cfg(basis="kinematic")
    runner = _load(tmp_path, cfg)
    assert runner.lb is not None
