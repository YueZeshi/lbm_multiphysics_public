"""2D/3D 的 ``basic.pyroMassSourceEnthalpy``：缺陷⑨（新生气体显热）记账。

背景：ax 的反应汇总把注入气相的**质量**和**它从固相带走的显热**一起记账
（``LBM_ax/_chemical.py:665-686``，OpenFOAM ``heatUpGas``：``TF.dS +=
(T_s - T_f) * drho / (rho * v_scale)``）。2026-11-03 之前 2D/3D 只注入质量、不注入焓，
加载器还把该键当「axisymmetric-only」静默忽略 —— 于是气相拿到质量却没拿到能量，
气固换热的冷侧偏差随热解速率放大（park6 六温度对比里被计入「3D 偏热/偏冷」的残差）。

本门钉三件事：
1. 该键在 2D **和** 3D 都能被接受，并且真的到达求解器标志（默认 OFF 保历史数字）；
2. ``pyroMassSource`` 在 2D/3D 仍是无开关键 —— 显式警告，不静默；
3. 慢道：同一 2D 小算例，开/关该开关的 ``TF.S`` 轨迹必须**可见不同**（活性腿：
   若内核里那一行被错误地编译期消掉，两条轨迹会逐位相同）。

道次：快道 = 只走加载器（不编译）；慢道 = ``-m slow``（需要 Taichi 编译 2D 内核）。
"""
from __future__ import annotations

import logging

import pytest

from LBM.config import load_config
from LBM.config._case_factory import build_case, write_case
from LBM.run.runner import SimulationRunner

LOGGER = logging.getLogger("test_pyro_mass_enthalpy_2d3d")


def _cfg(*, dim: int = 3, enthalpy: bool | None = None,
         mass_source: bool | None = None) -> dict:
    """小尺寸热解算例（球/柱固相 + 化学 + 温度），初始固相 900 K 使其立即热解。"""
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

    cfg = build_case(
        dim=dim,
        dx=1e-3,
        dt=1e-3,
        name=f"pyro_ent_{dim}d",
        viscosity={"type": "constant", "value": 1.5e-5},
        temperature=True,
        chemistry=True,
        porous_media=True,
        geometry=geometry,
        initial_conditions={
            "flow": {"rho": 1.0, "velocity": [0.0, 0.0, 0.0]},
            "thermal": {"T": 900.0, "TF": 900.0, "TS": 900.0},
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
            "chemical": {
                "wood": {"zone": "sphere_zone", "value": 630.0},
                "N2": {"zone": "ALL", "value": 1.0},
            },
        },
        **grid,
    )
    cfg["chemicalProperties"]["diffusionForm"] = "concentration"  # 3D 只支持它（R31）
    # 一条产气反应：build_case 的 chemistry=True 只建空表，热解源必须显式给。
    cfg["chemicalProperties"]["species"].setdefault("tar", {})
    cfg["chemicalProperties"]["species"]["tar"].update(
        {"state": "fluid", "molemass": 100.0,
         "diffusitivity": {"type": "constant", "value": 1.0e-5}}
    )
    cfg["chemicalProperties"]["reactions"] = [
        {
            "name": "R1_wood_to_tar",
            "equation": "wood => tar",
            "rate-constant": {"A": 1.08e6, "b": 0.0, "Ea": 148000.0},
            "deltaH": 80000,
            "unit": "mass-based",
            "kinetics": "mass-based",
        }
    ]
    if enthalpy is not None:
        cfg["basic"]["pyroMassSourceEnthalpy"] = bool(enthalpy)
    if mass_source is not None:
        cfg["basic"]["pyroMassSource"] = bool(mass_source)
    return cfg


def _load(tmp_path, cfg: dict):
    path = write_case(cfg, tmp_path / "case.yaml")
    runner = SimulationRunner(load_config(path, plain=True), LOGGER)
    runner.mode = "verify"
    runner._load_all()
    return runner


@pytest.mark.parametrize("dim", [2, 3])
def test_key_defaults_off(tmp_path, dim: int) -> None:
    """不写该键 ⇒ OFF（2D/3D 历史数字不被改变）。"""
    runner = _load(tmp_path, _cfg(dim=dim))
    assert getattr(runner.lb, "_pyro_mass_enthalpy", None) is False


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("value", [True, False])
def test_key_reaches_the_solver(tmp_path, dim: int, value: bool) -> None:
    """显式写 true/false ⇒ 标志逐值落到求解器（不是静默忽略）。"""
    runner = _load(tmp_path, _cfg(dim=dim, enthalpy=value))
    assert getattr(runner.lb, "_pyro_mass_enthalpy", None) is value


@pytest.mark.parametrize("dim", [2, 3])
def test_pyro_mass_source_switch_is_reported_not_silent(
        tmp_path, dim: int, caplog: pytest.LogCaptureFixture) -> None:
    """``pyroMassSource`` 在 2D/3D 没有开关：接受但必须被点名（R16）。"""
    with caplog.at_level(logging.WARNING):
        runner = _load(tmp_path, _cfg(dim=dim, mass_source=False))
    assert runner.lb is not None
    assert any("pyroMassSource has no switch" in rec.message
               for rec in caplog.records), (
        "2D/3D 的 pyroMassSource 必须显式说明「无开关」而不是静默接受"
    )


@pytest.mark.slow
def test_birth_enthalpy_moves_the_gas_temperature(tmp_path) -> None:
    """慢道活性腿：开/关该开关，2D 小算例的 ``TF.S`` 轨迹必须不同。

    2D 走 AB（无 AA 双缓冲时序问题）且网格 16x16，编译与 60 步都很便宜。
    """
    import numpy as np

    def run(enthalpy: bool) -> np.ndarray:
        runner = _load(tmp_path, _cfg(dim=2, enthalpy=enthalpy))
        runner._load_initial()
        lb = runner.lb
        lb.init_simulation()
        for _ in range(60):
            lb.step()
        return np.asarray(lb.TF.S.to_numpy(), dtype=np.float64)

    on = run(True)
    off = run(False)
    assert np.isfinite(on).all() and np.isfinite(off).all()
    delta = float(np.max(np.abs(on - off)))
    assert delta > 0.0, (
        "开/关 birth-enthalpy 的 TF.S 逐位相同 ⇒ 内核里那一行没有生效"
    )
