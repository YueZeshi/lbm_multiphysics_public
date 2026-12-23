"""F5 门：3D 标量场的扩散率地板必须**响亮**（与 2D 同两条告警）。

审计（docs/audit/heat_and_diffusion_audit_2026-11-15.md F5）发现三种格式对 `D_lu` 地板
的态度不一致：2D 告警、ax 直接 raise、3D 静默 —— 一个 D 比地板小 300 倍的组分在 3D 会被
过扩散到地板值，而日志里一个字都没有。

本门直接调 `LBM3D._scalarField.ScalarField._init_mrt_rates`（纯 numpy，无需步进）：
1) 温度场 D 未设 ⇒ RuntimeWarning 点名 `_D_phys`；
2) D_lu 低于 `(TAU_MIN-0.5)/4` ⇒ RuntimeWarning 同时点名 `D_lu` 与 `TAU_MIN`；
3) 地板之上的正常 D ⇒ 不告警（负腿：证明这不是"永远告警"的假绿）。
"""

from __future__ import annotations

import warnings

import pytest

pytestmark = [pytest.mark.flow, pytest.mark.regression]

DX = 1.0e-3


def _make_field(**kwargs):
    from LBM.LBM3D import LBM3DSolver
    from LBM.LBM3D._scalarField import ScalarField

    s = LBM3DSolver(X=0.008, Y=0.008, Z=0.008, dx=DX, dt=1.0e-6, isThermal=True)
    field = ScalarField("probe", s, FIX=False)
    for key, value in kwargs.items():
        setattr(field, key, value)
    return field


def _warnings_from(field):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        field._init_mrt_rates()
    return [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


def test_temperature_field_without_diffusivity_warns() -> None:
    field = _make_field(is_temperature=True, _D_phys=0.0)
    messages = _warnings_from(field)
    assert any("_D_phys" in m and "not set" in m for m in messages), messages


def test_below_floor_diffusivity_warns_and_names_the_floor() -> None:
    # d_floor = (TAU_MIN - 0.5)/4 = 2.5e-5 LU; 1e-8 is 2500x under it.
    s_field = _make_field(is_temperature=False, _D_phys=1.0e-8 * DX**2 / 1.0e-6)
    messages = _warnings_from(s_field)
    assert any("D_lu" in m and "TAU_MIN" in m for m in messages), messages


def test_healthy_diffusivity_stays_quiet() -> None:
    # D_phys chosen so D_lu = 1e-3, well above the 2.5e-5 floor.
    healthy = 1.0e-3 * DX**2 / 1.0e-6
    field = _make_field(is_temperature=False, _D_phys=healthy)
    messages = _warnings_from(field)
    assert not messages, f"unexpected warnings for healthy D: {messages}"
