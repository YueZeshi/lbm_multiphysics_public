"""门：前向干燥（P-M8）—— 缺水键逐位恒等、加权只作用于 moisture 反应。

P-M8（审计 §5.257）把干燥速率乘上 ``1/(1 + depth/L)``，让潜热沿着「从交换面向里
推进的汽化前沿」释放，而不是在整个床里体积式地一齐吸热。den 的三条性质必须钉住：

1. **缺水键恒等**：没有 ``chemicalProperties.moistureFrontLength`` 时
   ``moisture_front_on`` 为 False，内核里的加权语句被 ``ti.static`` 整条消除，
   湿腿（runs/_r9axwet21 家族）逐位不变；
2. **权重就是 1/(1+depth/L)**：``_seed_moisture_front`` 写的场必须与 ``sdf_from_mask``
   的深度逐格相符，且沿深度单调下降；L <= 0 / 无固相格响亮失败；
3. **只压干燥反应**：同一格、同一时刻，``moisture => H2O`` 的消耗分数按
   ``1-exp(w*k*dt)`` 缩小，而 ``wood => tar`` 逐位不变（判据只用基线自身反解 k*dt，
   不依赖任何 Arrhenius 常数）。

道次：``pytest tests/axisym/test_ax_moisture_front.py -q``（快道，6x8、单步）。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.GEO.sdf import sdf_from_mask
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import STREAMING_MODEL

NR, NZ = 6, 8
DX = 1.0e-3
T_RXN = 700.0
DT = 1.0e-3
L_FRONT = 2.0e-3
MOIST0 = 40.0   # kg/m3（湿腿 21.4 的量级）
WOOD0 = 120.0

REACTIONS = (
    ("moisture => H2O", dict(A=1.0e4, Ea=4.0e4, b=0.0, Tmin=300.0, deltaH=2.26e6)),
    ("wood => tar", dict(A=5.0e5, Ea=1.5e5, b=1.0, Tmin=300.0, deltaH=-2.1e5)),
)


@ti.kernel
def _probe_ax(lbm: ti.template()):
    for i, j in ti.ndrange(lbm.nr, lbm.nz):
        lbm.reactions.update_dS(i, j)


def _build(front_length=None, solid_fill=0.6):
    s = LBM2DAxialSolver(
        Lx=float(NR - 1) * DX, Ly=float(NZ) * DX, nz=NZ, dx=DX, dt=DT,
        isThermal=True, isChemical=True, streaming_model=STREAMING_MODEL.AB,
    )
    s.set_specie("moisture", FIX=True, molemass=0.018)
    s.set_specie("wood", FIX=True, molemass=1.0)
    s.set_specie("H2O", FIX=False, molemass=0.018)
    s.set_specie("tar", FIX=False, molemass=1.0)
    s.set_solid_capacity(1800.0)
    for formula, kw in REACTIONS:
        s.reactions.add_reaction(formula, **kw)
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.solid.fill(solid_fill)
    s.react_zone.fill(1.0)
    s.react_zone_any[None] = 1
    s.rho.fill(1.0)
    s.TS_S.fill((T_RXN - s.TS_v_ref) / s.TS_v_scale)
    s.TF_S.fill((T_RXN - s.TF_v_ref) / s.TF_v_scale)
    s.sp_FIX_S[0].fill(MOIST0)   # moisture
    s.sp_FIX_S[1].fill(WOOD0)    # wood
    s.sp_S[0].fill(0.0)
    s.sp_S[1].fill(0.0)
    if front_length is not None:
        s.set_moisture_front_length(front_length)
        s._seed_moisture_front()
    return s


def _consumed_fraction(s, fix_index):
    """Run ONE update_dS pass and return per-cell consumed / initial for a FIX species.

    update_dS() only writes the dS staging fields; the state is advanced by a later kernel,
    so the consumed fraction is read from sp_FIX_dS (negative) over the initial inventory.
    """
    before = np.array(s.sp_FIX_S[fix_index].to_numpy(), dtype=np.float64)
    _probe_ax(s)
    ds = np.array(s.sp_FIX_dS[fix_index].to_numpy(), dtype=np.float64)
    return (-ds) / before


def test_absent_key_is_inert():
    """缺水键：开关为 False，seeding 是 no-op（内核语句被 ti.static 消除）。"""
    s = _build()
    assert s.moisture_front_on is False
    assert s.moisture_front_length == 0.0
    s._seed_moisture_front()  # 不抛、不写场
    assert float(np.abs(s.moisture_front_w.to_numpy()).max()) == 0.0


def test_length_must_be_positive():
    s = _build()
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="moistureFrontLength"):
            s.set_moisture_front_length(bad)
    assert s.moisture_front_on is False


def test_weight_profile_matches_sdf():
    """权重场 == 1/(1+depth/L)，且沿深度单调下降。"""
    s = _build(front_length=L_FRONT)
    solid = s.solid.to_numpy() > 0.0
    depth = np.clip(sdf_from_mask(solid, DX), 0.0, None)
    expected = 1.0 / (1.0 + depth / L_FRONT)
    got = s.moisture_front_w.to_numpy()
    assert np.allclose(got, expected, rtol=1e-6, atol=0.0)
    # 沿轴向 j 从入口面向里：全固相域里 depth 单调增 -> w 单调降
    col = got[2, :]
    assert np.all(np.diff(col) <= 0.0), col
    assert col[0] > col[-1]
    assert 0.0 < got.min() and got.max() <= 1.0


def test_no_solid_cell_raises():
    s = _build(front_length=L_FRONT)
    s.solid.fill(0.0)
    with pytest.raises(ValueError, match="no solid cell"):
        s._seed_moisture_front()


def test_only_the_moisture_reaction_is_slowed():
    """同一格：moisture 消耗分数按 1-exp(w*k*dt) 缩，wood 逐位不变。"""
    base = _build()
    f_moist0 = _consumed_fraction(base, 0)
    f_wood0 = _consumed_fraction(base, 1)

    armed = _build(front_length=L_FRONT)
    w = armed.moisture_front_w.to_numpy()
    f_moist1 = _consumed_fraction(armed, 0)
    f_wood1 = _consumed_fraction(armed, 1)

    # wood 反应完全不受影响（逐位）
    assert np.array_equal(f_wood0, f_wood1)
    # moisture：用基线自身反解 k*dt，再预测加权后的分数（不需要 Arrhenius 常数）
    interior = (slice(1, NR - 1), slice(1, NZ - 1))
    f0 = f_moist0[interior]
    f1 = f_moist1[interior]
    ww = w[interior]
    assert np.all(f0 > 1e-6) and np.all(f0 < 0.999)  # 判据活在有效窗口里
    kdt = -np.log1p(-f0)
    predicted = 1.0 - np.exp(-ww * kdt)
    assert np.allclose(f1, predicted, rtol=1e-5, atol=1e-9)
    # 所有带内格子都比基线慢（w < 1）
    assert np.all(f1 < f0)


def test_loader_rejects_non_ax_solver():
    """2D/3D 没有 setter：配置键必须响亮失败，而不是静默忽略。"""
    from LBM.config._config_loader import load_chemical_properties

    class _Stub:
        reactions = None

        def set_chemistry_delay(self, value):
            pass

        def set_chemistry_subcycle(self, value):
            pass

    cfg = {"chemicalProperties": {
        "type": "input",
        "diffusionForm": "concentration",
        "moistureFrontLength": 2.0e-3,
    }}

    class _Log:
        def info(self, *a, **k):
            pass

        def warning(self, *a, **k):
            pass

    with pytest.raises(ValueError, match="LBM_ax only"):
        load_chemical_properties(cfg, _Stub(), True, True, _Log())
