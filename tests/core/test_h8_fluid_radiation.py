"""H8 流体相表面辐射（3D）——REFIX §13.5 验收（ 实现）。

设计： §13。
消费点：AB=_ab_macro_scalar_dense / AA=_aa_macro_point / SLBM=_slbm_macro_temperature；
开关：``_fluid_radiation_active``（默认 False → ti.static 编译期消除，
存量配置逐位不变，§13.6）。

流体腿解析斜率（3D 交换族口径）：
    dS_norm = εσ·S_V·(Tamb⁴−TF⁴)·dt / (cp·rho_lattice·v_scale)
    dT_phys = v_scale·dS_norm = q·dt/(cp·rho_lattice)
（3D 交换/辐射族以格子 rho 归一——与 _ab_macro_scalar_dense 交换支路同口径；
2D 版用物理 rho·rho0，跨格式统一属 F21 族，见块内注释。）

SLBM 腿未含（独立 streaming JIT 组合，成本高；消费点与 AA 同构，由
AB/AA 双腿 + 静态分支覆盖）。
"""

import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util import constant
from LBM.util.flag import COLLISION_MODEL, RADIATION_MODEL, STREAMING_MODEL

DX, DT = 0.001, 1e-5
S_V, EPS_EM = 100.0, 1.0
CP_F, RHO_LATTICE = 1000.0, 1.0
T_AMB, T_INIT = 300.0, 800.0
T_REF, T_SCALE = 300.0, 1000.0
N_STEPS = 100
NX = NY = NZ = 8


def _make(streaming, fluid_sv_on):
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[streaming]
    s = LBM3DSolver(
        0.003, 0.003, 0.003, DX, DT, "h8_fluid_rad",
        isThermal=True, isChemical=False, isPoro=False,
        isRadiation=True, streaming_model=sm,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.set_solid_Trange((T_REF, T_REF + T_SCALE))
    s.set_fluid_Trange((T_REF, T_REF + T_SCALE))
    s.set_fluid_capacity(CP_F)
    s.TF.S.fill(0.5)
    s.TS.S.fill(0.5)
    s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, T_AMB)
    s.TS.emissivity.fill(EPS_EM)
    # 纯流体域 + 全域 S/V·dx：等效 fluidExchangeSurface 对流体补集的写入
    # （H8 块读气相专属场 fluid_radiation_surface，与固体辐射面分离）
    s.TS.fluid_radiation_surface.fill(S_V * DX)
    s.solid.fill(0.0)
    s.rhos.fill(500.0)
    if fluid_sv_on:
        s._fluid_radiation_active = True
    s.init_simulation()
    s.init_kernel()
    return s


def _fluid_dT(s):
    t0 = T_REF + T_SCALE * float(s.TF.S.to_numpy()[1, 1, 1])
    for _ in range(N_STEPS):
        s.step()
    t1 = T_REF + T_SCALE * float(s.TF.S.to_numpy()[1, 1, 1])
    return (t1 - t0) / N_STEPS


def _theory(rho):
    q = EPS_EM * constant.SIGMA * S_V * (T_AMB**4 - T_INIT**4)
    return q * DT / (CP_F * rho)


@pytest.mark.slow
class TestH8FluidRadiation:
    def test_default_flag_off(self):
        """默认构造 _fluid_radiation_active=False（§13.6 零扰动前提）。"""
        ti.init(arch=ti.cpu, default_fp=ti.f32)
        s = _make("ab", fluid_sv_on=False)
        assert s._fluid_radiation_active is False

    def test_ab_fluid_leg_cools_at_analytic_rate(self):
        ti.init(arch=ti.cpu, default_fp=ti.f32)
        s = _make("ab", fluid_sv_on=True)
        dT = _fluid_dT(s)
        th = _theory(RHO_LATTICE)
        assert 0.95 <= dT / th <= 1.05, f"dT/step={dT:.4e} theory={th:.4e}"

    def test_aa_fluid_leg_cools_at_analytic_rate(self):
        ti.init(arch=ti.cpu, default_fp=ti.f32)
        s = _make("aa", fluid_sv_on=True)
        dT = _fluid_dT(s)
        th = _theory(RHO_LATTICE)
        assert 0.95 <= dT / th <= 1.05, f"dT/step={dT:.4e} theory={th:.4e}"

    def test_heating_direction_when_ambient_hotter(self):
        """Tamb > TF 时气相升温（符号）。"""
        ti.init(arch=ti.cpu, default_fp=ti.f32)
        s = _make("ab", fluid_sv_on=True)
        s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, 1200.0)
        s.TF.S.fill(0.1)  # 400 K < Tamb=1200 K
        s.init_simulation()
        s.init_kernel()
        dT = _fluid_dT(s)
        assert dT > 0, f"Tamb=1200 > TF=400 应升温，实测 dT/step={dT:.3e}"

    def test_gate_effective(self):
        """开关 True/False 轨迹分叉（门真的在 gated，不是恒开）。"""
        ti.init(arch=ti.cpu, default_fp=ti.f32)
        s_off = _make("ab", fluid_sv_on=False)
        off = _fluid_dT(s_off)
        s_on = _make("ab", fluid_sv_on=True)
        on = _fluid_dT(s_on)
        assert abs(on - off) > 1e-3, (
            f"开关应改变轨迹：on={on:.3e} off={off:.3e}（off 应≈0 降温缺失）"
        )
        # off 时 TF 无物理源（物理信号 ~2.3e-2 K/步的千分之一以下才可能是
        # 噪声；f32 标量流送/BC 残留 ~4e-6 K/步）
        assert abs(off) < 1e-4
