"""velocityProfile 集成门 — 真实求解器（2D 平行板 + LBM_ax 圆管）。

单测（tests/misc/test_velocity_profile.py）证明"配置 → 场"的翻译正确；
本文件证明"场 → 物理"：loader 安装的非均匀入口在 init 与**每一步**的 BC
更新之后依然存活，并且驱动出对应的解析剖面：

* 2D：``parabolic`` 入口 → 平行板 Poiseuille，节点口径 umax/<u> ≈ 1.58
  （连续极限 1.5；零点锚在两端墙节点上，均值仍 = 声明速度）；
* ax：``parabolic`` 入口 → 圆管 Poiseuille（``kind=pipe``，**环权重**平均
  归一——声明速度 = 体积速度），umax/<u>_ring ≈ 2.0。

两个比例都是几何判别量——如果 profile 被静默抹平回均匀入口，2D 的比例会
掉到 ~1.2（正在发展中的平头入口），ax 的环权重比值会掉到 ~1.3 以下，
测试即红。

ax 的统计口径（2026-10-20，commit 2a54d9c7）：轴向 inlet/outlet 只盖
i = 0 … nr-2；壁面行 i = nr-1 归径向 wall closure 所有（把 bc_v 盖到
无滑移行 = 在入口×壁面角点注入无处可去的质量）。因此 ax 的环权重一律
只取 BC 拥有的格子，并显式断言壁面行没有被入口驱动。
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.config._config_loader import _load_flow_bc
from LBM.LBM2D import LBM2DSolver
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.flow

U_LU = 0.02          # 入口速度（格子单位）
NU_LU = 0.05         # 粘度（格子单位）→ omega = 1/(3*0.05+0.5) ≈ 1.54


# ═══════════════════════════════════════════════════ 2D 平行板 ══════════
def _make_2d():
    s = LBM2DSolver(X=0.1, Y=0.05, Z=0.001, dx=0.0025, dt=1e-4, name="vp2d")
    s.set_viscosity(NU_LU * s.dx**2 / s.dt)      # 物理粘度 → nu_lu = NU_LU
    _load_flow_bc(0, {"type": "inlet", "velocity": [U_LU, 0.0, 0.0],
                      "velocityProfile": "parabolic"}, s, "left")
    _load_flow_bc(1, {"type": "outlet", "rho": 1.0}, s, "right")
    _load_flow_bc(2, {"type": "wall"}, s, "down")
    _load_flow_bc(3, {"type": "wall"}, s, "up")
    return s


def test_2d_parabolic_inlet_survives_init_and_drives_poiseuille():
    s = _make_2d()
    ny, nz = s.ny, s.nz

    # ── init 之后：profile 已在场里且未被均匀铺平 ──
    s.init_simulation()
    prof = s.v_bc_profile[0].to_numpy()          # (1, ny, nz, 3)
    assert prof.shape == (1, ny, nz, 3)
    x = prof[0, :, 0, 0]
    assert x.mean() == pytest.approx(U_LU, rel=1e-5)
    # 节点口径（零点在墙节点 j=0/ny-1）的离散峰/均 = 1.5794（ny=20；
    # 连续极限 1.5——节点网格没有恰好落在 t=0.5 的格点）
    assert x.max() / x.mean() == pytest.approx(1.5794, abs=0.01)
    assert x[0] == 0.0 and x[-1] == 0.0           # 墙节点即抛物线零点
    assert int(s.v_bc_profile_active[0]) == 1

    # ── 跑足够步数：2D 每步的 update_bc_kernel 是唯一的 stomp 点 ──
    # 平流时间 nx/u = 40/0.02 = 2000 步，横向扩散 (ny)²/nu = 400/0.05 =
    # 8000 步——取 8000 确保中游真正到达 Poiseuille 稳态。
    for _ in range(8000):
        s.step()

    prof2 = s.v_bc_profile[0].to_numpy()[0, :, 0, 0]
    assert prof2.mean() == pytest.approx(U_LU, rel=1e-3), (
        "face-0 inlet profile was flattened back to uniform — the "
        "update_bc_kernel guard is gone"
    )
    assert prof2.max() / prof2.mean() == pytest.approx(1.5794, abs=0.01)

    # ── 中游剖面：平行板 Poiseuille ──
    # 口径说明：本求解器的 wall BC 把 v=0 盖在边界格上（墙在格心，
    # full-way）。parabolic 的 channel 形式因此按**节点**坐标构建
    # （t=j/(ny-1)，零点恰在墙格上）——这既是该墙约定的实测稳态离散
    # 抛物线，也保证墙 stamp 不侵蚀入口质量（均值守恒）。
    v = s.v.to_numpy()                            # (nx, ny, nz, 3)
    mid = v[v.shape[0] // 2, :, 0, 0]
    jc = (ny - 1) / 2.0
    analytic = 1.0 - (2.0 * (np.arange(ny) - jc) / (ny - 1)) ** 2
    shape_err = float(np.abs(mid / mid.max() - analytic).max())
    assert shape_err < 0.015, (
        f"mid-channel profile deviates from the discrete Poiseuille "
        f"parabola by {shape_err:.3f} (max relative) — the inlet profile "
        "did not carry downstream"
    )
    # 非平头佐证：含墙格口径的比值也必须显著高于平头入口的 ~1.2
    assert mid.max() / mid.mean() > 1.45
    # 入口列宏量来自 profile（NEE 固定速度边界的逐格盖章）；墙格在 profile
    # 里本就是 0，stamp 是 no-op，所以入口列均值精确等于声明速度
    inlet = v[0, :, 0, 0]
    assert inlet.mean() == pytest.approx(U_LU, rel=5e-3)
    assert inlet.max() / inlet.mean() == pytest.approx(1.5794, abs=0.05)


# ═══════════════════════════════════════════════════ LBM_ax 圆管 ══════════
def _make_ax(nr=15, nz=40):
    s = LBM2DAxialSolver(
        Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
        isThermal=False, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.set_viscosity(NU_LU)                        # dx=dt=1 → nu_lu = NU_LU
    _load_flow_bc(0, {"type": "axis"}, s, "left")
    _load_flow_bc(1, {"type": "wall"}, s, "right")
    _load_flow_bc(2, {"type": "inlet", "velocity": [0.0, U_LU, 0.0],
                      "velocityProfile": "parabolic"}, s, "down")
    _load_flow_bc(3, {"type": "outlet", "rho": 1.0}, s, "up")
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    return s


def test_ax_parabolic_inlet_drives_circular_poiseuille():
    s = _make_ax()
    nr = s.nr
    r = s.r_field.to_numpy().astype(np.float64)   # (i+0.5)dx — ax 环权重
    t = r / (nr * s.dx)                           # = (i+0.5)/nr，管半径 R=nr*dx

    # ── init 之后：沿半径的 pipe 抛物线已在场里 ──
    # 口径：pipe 形式按**环权重**平均归一（声明速度 = 体积速度），plain
    # 均值会是 ~1.33×U；plain max/mean 恰为 1.5，max/ring 恰为 2.0。
    s.init_simulation()
    prof = s.v_bc_profile[2].to_numpy()           # (nr, 3)
    assert prof.shape == (nr, 3)
    z = prof[:, 1]
    ring = np.average(z, weights=r)
    assert ring == pytest.approx(U_LU, rel=1e-5), (
        f"ring-weighted inlet mean {ring:.6f} != declared {U_LU} — the "
        "pipe-kind normalisation is wrong"
    )
    assert int(np.argmax(z)) == 0, (
        "pipe parabola must peak on the axis, not at mid-radius "
        "(channel-kind 6t(1-t) mapped onto a radius is the classic bug)"
    )
    assert z.max() / z.mean() == pytest.approx(1.5, rel=0.05)
    assert z.max() / ring == pytest.approx(2.0, rel=0.01)
    assert int(s.v_bc_profile_active[2]) == 1
    assert np.all(prof[:, 0] == 0.0) and np.all(prof[:, 2] == 0.0)

    # ── 平流时间 nz/u = 40/0.02 = 2000 步，径向扩散 R²/nu = 225/0.05 =
    # 4500 步——取 8000 确保中游真正到达圆管 Poiseuille 稳态。 ──
    for _ in range(8000):
        s.step()

    v = s.v.to_numpy()                            # (nr, nz, 3)
    # BC 口径：轴向 inlet/outlet 只盖 i = 0 … nr-2（壁面行归 wall closure），
    # 环权重统计因此只取 BC 拥有的格子——全列环权会把不流动的壁面行折进
    # 体积速度（实测差 12.9 %）。
    active = slice(0, nr - 1)
    r_act = r[active]
    inlet = v[active, 0, 1]
    # ① 逐格盖章：入口列必须逐点等于 loader 装进去的 profile 前 nr-1 行。
    #    这比「均值 ≈ 声明速度」硬——抹平回均匀或不盖章都会红。
    stamp_err = float(np.max(np.abs(inlet - z[active])) / U_LU)
    assert stamp_err < 1e-5, (
        f"inlet column deviates from the installed profile by {stamp_err:.2e} "
        "relative — _z_flow_bc_point stopped stamping v_bc_profile[2]"
    )
    # ② 壁面行不得被入口驱动（契约的牙齿）：旧行为把 bc_v 盖到 i=nr-1，等于
    #    在入口×壁面角点持续注入质量（2a54d9c7 的回归门在
    #    tests/axisym/test_ax_axial_bc_skips_wall_row.py）。实测 0.054·U。
    assert abs(v[nr - 1, 0, 1]) < 0.25 * U_LU, (
        f"wall row (i=nr-1) axial velocity {v[nr - 1, 0, 1]:.4f} is driven by "
        "the inlet — the 2026-10-20 wall-row exclusion is gone"
    )
    # ③ 盖章指纹：旧行为把 profile 的末行精确盖到壁面行（差 ~1e-7）；修复后
    #    壁面行由 wall closure 决定，与 z[-1] 差 1.5e-3（= 0.076·U）。
    wall_z = float(v[nr - 1, 0, 1])
    assert abs(wall_z - z[nr - 1]) > 1e-4, (
        f"wall row axial velocity {wall_z:.6f} equals the stamped profile value "
        f"z[-1]={z[nr - 1]:.6f} — the inlet is stamping the wall row again"
    )
    # 中游剖面：圆管 Poiseuille，环权重 umax/<u> = 2.0（active 口径实测 1.786）
    mid = v[active, v.shape[1] // 2, 1]
    mid_ring = np.average(mid, weights=r_act)
    ratio = mid.max() / mid_ring
    assert ratio == pytest.approx(1.786, abs=0.05), (
        f"ax mid-channel ring-weighted umax/<u> = {ratio:.3f}, expected the "
        "circular-pipe Poiseuille 2.0 (1.786 on the BC-owned rows)"
    )
    # 逐点形状：u/u_max = 1 - (r/R)^2。壁面行不在 BC 口径内，解析式同口径
    # 归一后实测吻合到 0.6 %。
    analytic = 1.0 - t[active] ** 2
    shape_err = float(np.abs(mid / mid.max() - analytic / analytic.max()).max())
    assert shape_err < 0.02, (
        f"ax mid-channel profile deviates from the discrete pipe "
        f"parabola by {shape_err:.3f} (max relative) — the inlet profile "
        "did not carry downstream"
    )
    # 质量守恒 sanity：中游环权重均值不得偏离入口列（封闭管无源无汇）
    inlet_ring = np.average(inlet, weights=r_act)
    assert mid_ring == pytest.approx(inlet_ring, rel=0.05)


def test_ax_uniform_inlet_without_profile_is_unchanged():
    """回归：不带 velocityProfile 的 ax 入口行为（旗标为 0，环内均匀）。"""
    s = _make_ax()
    s.set_v_BC_value(2, [0.0, U_LU, 0.0])         # 直接盖回均匀值
    s.v_bc_profile_active[2] = 0
    s.init_simulation()
    assert int(s.v_bc_profile_active[2]) == 0
    for _ in range(300):
        s.step()
    v = s.v.to_numpy()
    # 只断言 BC 拥有的行（i = 0 … nr-2）：壁面行不归入口（2026-10-20）。
    inlet = v[: s.nr - 1, 0, 1]
    assert inlet.mean() == pytest.approx(U_LU, rel=1e-3), (
        "the profile-less inlet no longer stamps the declared speed"
    )
    assert inlet.max() / inlet.mean() == pytest.approx(1.0, abs=1e-3), (
        "a face without velocityProfile must stay uniform on the rows it owns"
    )
    # 牙齿：壁面行被入口盖住会变成 u_z = bc_v（实测未被盖：0.108·U）。
    assert abs(v[s.nr - 1, 0, 1]) < 0.25 * U_LU, (
        f"wall row (i=nr-1) axial velocity {v[s.nr - 1, 0, 1]:.4f} is driven "
        "by the uniform inlet — the axial BC must stop at i = nr-2 "
        "(commit 2a54d9c7)"
    )
