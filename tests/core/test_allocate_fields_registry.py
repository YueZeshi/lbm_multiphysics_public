"""test_allocate_fields_registry.py — _FIELD_REGISTRY 行为锁定 (审计 R11)。

`_allocate_fields` 由大 if/else 链重构为注册表驱动后, 本测试锁定:
1. 全关构造: 仅无条件组 (M5/invM5/s_mrt_q5) 存在;
2. 各开关 on→off→on 往返: 字段按 discard 表释放并可重新分配;
3. legacy 不对称语义: chemistry 关闭后 subcycle 状态保留
   (chem_subcycle_interval/_chem_step_counter/_chem_active 不在 discard 表)。
"""

from __future__ import annotations

import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.flow, pytest.mark.regression]


def _bare(name="alloc"):
    s = LBM2DSolver(
        X=0.004, Y=0.004, dx=0.001, dt=1e-4, name=name,
        isThermal=False, isChemical=False, isPoro=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s.init_simulation()
    return s


_TEMP_ATTRS = (
    "TF", "TS", "min_T", "max_T", "TF_delay", "TS_delay",
    "TF_bc_start", "TS_bc_seg_count",
)


def test_all_flags_off_baseline():
    s = _bare("off")
    # 无条件组始终存在
    for attr in ("s_mrt_q5", "M5", "invM5"):
        assert hasattr(s, attr), attr
    # 条件组均不存在
    for attr in ("rhos", "rho1", "s_mrt", "TF", "TS", "reactions",
                 "coefDarcy", "poro_model"):
        assert not hasattr(s, attr), attr


def test_temperature_toggle_roundtrip():
    s = _bare("temp")
    s.set_temperature(True)
    for attr in _TEMP_ATTRS:
        assert hasattr(s, attr), attr
    assert s.TF is not None and s.TS is not None
    tf_before = s.TF

    s.set_temperature(False)
    for attr in _TEMP_ATTRS:
        assert not hasattr(s, attr), attr
    assert not hasattr(s, "TF_profile")

    s.set_temperature(True)
    assert s.TF is not tf_before  # 重新分配而非复用
    for attr in _TEMP_ATTRS:
        assert hasattr(s, attr), attr


def test_chemistry_toggle_keeps_subcycle_state():
    s = _bare("chem")
    s.set_chemistry(True)
    assert hasattr(s, "reactions")
    assert hasattr(s, "chemistry_field_delay")
    assert s.chem_subcycle_interval[None] == 1
    assert s._chem_active[None] == 1

    s.set_chemistry(False)
    assert not hasattr(s, "reactions")
    assert not hasattr(s, "chemistry_field_delay")
    # legacy 不对称: subcycle 状态跨开关保留
    assert hasattr(s, "chem_subcycle_interval")
    assert hasattr(s, "_chem_step_counter")
    assert hasattr(s, "_chem_active")


def test_poro_toggle_roundtrip():
    s = _bare("poro")
    s.set_porous(True)
    assert hasattr(s, "coefDarcy") and hasattr(s, "coefForchheimer")
    assert hasattr(s, "poro_model")
    s.set_porous(False)
    for attr in ("coefDarcy", "coefForchheimer", "poro_model"):
        assert not hasattr(s, attr), attr
    s.set_porous(True)
    assert hasattr(s, "coefDarcy")


def test_collision_model_toggle():
    s = _bare("mrt")
    assert not hasattr(s, "s_mrt")
    s.set_collision_model(COLLISION_MODEL.MRT)
    assert hasattr(s, "s_mrt")
    s.set_collision_model(COLLISION_MODEL.BGK)
    assert not hasattr(s, "s_mrt")


def test_rhos_gate_disjunction():
    """rhos/rho1 由 poro ∨ chemistry ∨ temperature 任一触发。"""
    s = _bare("rhos")
    assert not hasattr(s, "rhos")
    s.set_porous(True)  # 单一分支即可触发
    assert hasattr(s, "rhos") and hasattr(s, "rho1")
    s.set_porous(False)
    assert not hasattr(s, "rhos")
