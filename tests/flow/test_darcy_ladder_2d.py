"""2D Darcy ladder — 多孔阻力单通道语义回归（镜像 test_lbm3d_vv_ladder §2）。

背景（ 裁决，CONTRIBUTING.md 同日条目）：AB 曾有两条拖曳通道——碰撞内
Guo 力 `darcy_force`（shift+trapezoid 对每步精确注入 F_d = −β·v）与
`ab_macro_flow` 的宏观速度整除（隐式补全）。 力权重改全力/教科书
shift 形式后，力通道单独已精确，宏观整除成为**第二重拖曳**：NEE 下被
`sync_macro_from_f` 原始重算掩盖（−0.04% ✓），NEBB/ES/REGULARIZED/BOUZIDI
下存活 → 实测 −45%。修复 = 删除宏观整除；SLBM（无 force 通道，整除是唯一
拖曳）的 DARCY 整除从 /4 改为完整隐式 (1+β)（+300% → 0）；AA/ET 的
`_fp_porous` 弱化双重拖曳（−1.9%）一并移除。

判据：全域孔隙盒（全周期，无壁面）稳态 u = F/(ε·ν·K)（Guo 阻力 β=ε·ν·K
的稳态闭合），与 3D 阶梯同式。修复前读数：AB/NEE −0.04%、AB/NEBB −44.95%、
AA −1.87%、ET −1.86%、SLBM +299.97%。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL

NX, NY = 24, 16
EPS, K = 0.5, 2.0
FX = 1e-4
NU_LU = 0.0375
STEPS = 6000


def _run_porous(streaming, bc_model=None, steps=STEPS):
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(NX, NY, 1.0, 1.0, 1.0, "darcy_ladder_2d",
                    isThermal=False, isChemical=False, isPoro=True,
                    isRadiation=False,
                    streaming_model=streaming,
                    collision_model=COLLISION_MODEL.BGK)
    s._allocate_fields()
    for face in range(4):
        s.set_BC(face, BC_FLOW.periodic)
    if bc_model is not None:
        s.boundary_condition_model = bc_model
    s.set_viscosity(NU_LU)
    # 第一参数 = 激活 mask（孔隙率运行时取自 solid 场，与生产一致）
    mask = np.ones((NX, NY), dtype=np.float32)[..., None]
    s.set_poro_Darcy(mask, K)
    s.ext_f[None] = [FX, 0.0, 0.0]
    s.init_simulation()
    s.solid.fill(EPS)
    if streaming == STREAMING_MODEL.SLBM:
        s.slbm.init_slbm()
    s.init_simulation()
    for _ in range(steps):
        s.step()
    v = s.v.to_numpy()
    assert np.all(np.isfinite(v)), "NaN in porous flow"
    return float(v[..., 0].mean())


@pytest.mark.slow
@pytest.mark.parametrize(
    "streaming,bc_model",
    [
        (STREAMING_MODEL.AB, None),  # default NEE
        (STREAMING_MODEL.AB, BC_MODEL.NEBB),
        (STREAMING_MODEL.AA, None),
        (STREAMING_MODEL.ET, None),
        (STREAMING_MODEL.SLBM, None),
    ],
)
def test_darcy_amplitude(streaming, bc_model):
    """全域孔隙盒稳态 u = F/(ε·ν·K)，全部流送路径 ±2%。"""
    u = _run_porous(streaming, bc_model)
    u_ana = FX / (EPS * NU_LU * K)
    rel = (u - u_ana) / u_ana
    assert abs(rel) < 0.02, (
        f"{streaming.name}/{bc_model}: u={u:.4e} vs Darcy {u_ana:.4e} ({rel:+.2%})"
    )


# ── Forchheimer 腿（AGENTS 待办：2D 阶梯只钉住 DARCY 腿） ──
# 力通道稳态：F_ext = ε·ν·Dc·u + ε·Fc·u²（darcy_force DARCYFORCHHEIMER
# 分支 F = −(ε·ν·Dc + ε·Fc·|u|)·u 的稳态闭合）→ 二次根解析解。
FC = 2.0


def _u_forchheimer_ana():
    b = EPS * NU_LU * K
    return (-b + np.sqrt(b * b + 4.0 * EPS * FC * FX)) / (2.0 * EPS * FC)


def _run_forchheimer(streaming):
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(NX, NY, 1.0, 1.0, 1.0, "forchheimer_ladder_2d",
                    isThermal=False, isChemical=False, isPoro=True,
                    isRadiation=False,
                    streaming_model=streaming,
                    collision_model=COLLISION_MODEL.BGK)
    s._allocate_fields()
    for face in range(4):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_viscosity(NU_LU)
    mask = np.ones((NX, NY), dtype=np.float32)[..., None]
    s.set_poro_Darcy_Forchheimer(mask, K, FC)
    s.ext_f[None] = [FX, 0.0, 0.0]
    s.init_simulation()
    s.solid.fill(EPS)
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()
    assert np.all(np.isfinite(v)), "NaN in Forchheimer flow"
    return float(v[..., 0].mean())


@pytest.mark.slow
@pytest.mark.parametrize(
    "streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA, STREAMING_MODEL.ET]
)
def test_forchheimer_amplitude(streaming):
    """力通道（AB/AA/ET）Forchheimer 稳态二次根解 ±5%。"""
    u = _run_forchheimer(streaming)
    u_ana = _u_forchheimer_ana()
    rel = (u - u_ana) / u_ana
    assert abs(rel) < 0.05, (
        f"{streaming.name}: u={u:.4e} vs Forchheimer {u_ana:.4e} ({rel:+.2%})"
    )


@pytest.mark.slow
def test_slbm_forchheimer_rejected():
    """2D SLBM 无力通道且二次根整除已移除 → 显式拒绝（不静默零阻力）。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(NX, NY, 1.0, 1.0, 1.0, "slbm_forch_reject",
                    isThermal=False, isChemical=False, isPoro=True,
                    isRadiation=False,
                    streaming_model=STREAMING_MODEL.SLBM,
                    collision_model=COLLISION_MODEL.BGK)
    s._allocate_fields()
    mask = np.ones((NX, NY), dtype=np.float32)[..., None]
    with pytest.raises(NotImplementedError, match="Forchheimer"):
        s.set_poro_Darcy_Forchheimer(mask, K, FC)
