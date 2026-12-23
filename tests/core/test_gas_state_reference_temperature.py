"""`flowProperties.gasState.referenceTemperature` 的加载期门（ 新增， 改角色）。

为什么要有这道门
================
`basic.pressureEvolution` 把「格子密度是压强的仿射映射」落成代码::

    p_abs = P0 + k(T) (rho - 1),   k(T) = rho_ref(T) u_ref^2 / 3,
    rho_ref(T) = P0 / (R_mix T),   u_ref = dx / dt

斜率取**该格自己的温度**（与质量源换算除的局地 `p/(R T)` 同源； 之前
冻结在 `T_ref` 上，与注入口径差 `T/T_ref`）。因此
`flowProperties.gasState.referenceTemperature` 现在只是**可选声明**：它不再进入
映射，只被存下来并由 `pressure_summary` 回显。三个失败模式仍然值得钉成门而不是注释：

* 拼错子键（如 `referenceTemp`）⇒ 旧 loader 用 `.get()` 读，拼错的键被静默忽略，
  于是「声明了 T_ref」变成了「没声明」。R16：点名键 + 合法值。
* 语料里出现第四个键 ⇒ 说明文件是按别的口径写的，本门读全部在役配置并报出来
  （口径 = `tests/config_corpus.shipped_configs`，R51；读不到东西算 NO TEETH）。
* 声明了就必须原样送达求解器（不许静默丢弃一个用户写下的物理量）。

本门不替 `T_ref` 选默认值：它是参考态声明，写多少应由用户按自己的腿写。
"""
from __future__ import annotations

import logging

import pytest
from config_corpus import load, shipped_configs

from LBM.config._config_loader import _load_gas_state

LOG = logging.getLogger("test_gas_state_reference_temperature")


class _StubLbm:
    """只实现 `_load_gas_state` 会调用的那一个 setter。"""

    _gas_p0 = 0.0
    _gas_R = 0.0
    _gas_T_ref = 0.0

    def set_gas_state(self, p0, r_specific, t_ref=None):
        self._gas_p0 = float(p0)
        self._gas_R = float(r_specific)
        self._gas_T_ref = float(t_ref) if t_ref is not None else 0.0


def _cfg(gas: dict) -> dict:
    return {"flowProperties": {"gasState": gas}}


def test_reference_temperature_reaches_the_solver():
    """YAML 里的 K 数值必须原样落到 `_gas_T_ref`（可选声明，不再进斜率）。"""
    lb = _StubLbm()
    _load_gas_state(_cfg({"referencePressure": 101325.0,
                          "specificGasConstant": 297.0,
                          "referenceTemperature": 305.0}), lb, LOG)
    assert lb._gas_p0 == pytest.approx(101325.0)
    assert lb._gas_R == pytest.approx(297.0)
    assert lb._gas_T_ref == pytest.approx(305.0)


def test_missing_reference_temperature_stays_optional_here():
    """只声明 P0/R 的配置完全合法：T_ref 是可选的参考态声明。"""
    lb = _StubLbm()
    _load_gas_state(_cfg({"referencePressure": 101325.0,
                          "specificGasConstant": 297.0}), lb, LOG)
    assert lb._gas_T_ref == 0.0


def test_a_typo_in_the_sub_key_is_refused_by_name():
    """`referenceTemp` 不得被静默忽略（R16）；报错必须点名并给合法集合。"""
    lb = _StubLbm()
    with pytest.raises(ValueError) as excinfo:
        _load_gas_state(_cfg({"referencePressure": 101325.0,
                              "specificGasConstant": 297.0,
                              "referenceTemp": 305.0}), lb, LOG)
    msg = str(excinfo.value)
    assert "referenceTemp" in msg
    assert "referenceTemperature" in msg
    assert lb._gas_T_ref == 0.0, "读失败不得留下半装好的状态"


def test_the_shipped_corpus_declares_only_legal_gas_state_keys():
    """语料普查：读全部在役配置，键集合必须落在合法集合内（R51 口径）。"""
    legal = {"referencePressure", "specificGasConstant", "referenceTemperature"}
    seen = 0
    offenders = []
    for path in shipped_configs():
        cfg = load(path)
        if not isinstance(cfg, dict):
            continue
        gas = ((cfg.get("flowProperties") or {}).get("gasState"))
        if not isinstance(gas, dict):
            continue
        seen += 1
        bad = sorted(set(gas) - legal)
        if bad:
            offenders.append(f"{path.as_posix()}: {bad}")
    assert seen > 0, "NO TEETH: no shipped config declares gasState -- corpus read nothing"
    assert not offenders, (
        f"{len(offenders)} shipped config(s) use undeclared gasState keys: "
        + "; ".join(offenders[:10])
    )
