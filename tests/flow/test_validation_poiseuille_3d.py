"""LBM3D Poiseuille flow quantitative accuracy validation.

3D channel flow driven by a body force, compared against the analytical
plane-Poiseuille solution. Covers BGK and MRT collision models.

审计更正（报告 §28，）——本模块此前的三处缺陷：

1. **幅值全盲**：剖面先除以 ``max(profile)`` 再比 R² ⇒ 任何均匀幅值偏差
   （力注入权重、粘度换算）都探不到；模块自己算出的
   ``U_MAX_ANALYTICAL`` 是一个**从未被比较的死预言**。``test_wall_no_slip``
   用绝对门限 ``wall_u < 1e-4``（≈ u_max 的 0.1 %），不是相对滑移判据。
2. **工作点的稳定性归因曾被格式误标（本条为更正后的读数）**：旧配置
   ν_lu=0.0375（τ=0.6125，ω=1.633 强过松弛）+ F_lu=1e-4 ⇒ u_max≈0.074 LU
   （Ma 0.074）。此前记载「该工作点第 675 步 NaN ⇒ 掉在稳定域之外」，
   **按格式重测后不成立**（`_tmp/probe_poiseuille3d_stability_by_format.py`，
   f64，3000 步，每 25 步查 NaN）：
   AB/BGK 稳定（u_max=0.073914，err −1.448 %，ν_eff/ν=1.0053）、
   AB/MRT 稳定（0.072975，−2.700 %，1.0182）、AA/MRT 稳定（0.072972，
   −2.704 %，1.0183），**只有 AA/BGK 在第 675 步 NaN**。即那不是工作点
   性质，而是**单缓冲 AA 的壁面计时 + 强过松弛 BGK** 的组合失效——与本模块
   「从未钉格式 ⇒ 静默落到 AA」的缺陷（第 4 条）同源，旧读数正是跑在 AA 上。
   现工作点 ν_lu=0.1 + F_lu=1e-4 ⇒ u_max=0.028 LU（Ma 0.028），四组合全稳定。
   ⚠ 幅值门按 **STEPS=1500** 标定：同一腿跑到 3000 步时 AB/BGK 误差从
   −1.117 % 收敛到 −0.465 %（AB/MRT −1.374 %→−1.236 %），即读数含尚未
   衰减完的瞬态；改 STEPS 必须重标 AMP_TOL/NU_EFF_TOL。
3. **单位链全盲**：3D 绝大多数流夹具是 dx=dt=1，``set_viscosity`` 的
   phys→LU 换算（ν·dt/dx²）与几何项在该条件下数值恒等 ⇒ 换算泄漏看不见。
   本模块保留物理单位腿（DX=2e-4/DT=5e-5），并新增**格尺度不变性**门：
   同一**无量纲**问题（ν_lu、F_lu、格数全同）在 dx=1 与 dx≠1 两条腿上的
   剖面必须逐点一致（实测 rel 差 = 0.0e+00，f64，BGK 与 MRT 双格式）。
4. **格式从未声明 ⇒ 静默落到构造默认 AA**：``LBM3DSolver(streaming_model=None)``
   实际取 **AA**（``_core.py:150-151``；类 docstring 却写着「AB default」）。
   本模块（改写前后同样）都没钉格式 ⇒ 一条**壁面驱动**的幅值验收其实一直跑在
   AGENTS 明确记载「壁面计时极限」的单缓冲模式上。现显式钉
   ``streaming_model=STREAMING_MODEL.AB``；本夹具上 AB vs AA 的剖面差 =
   BGK **0.389 %** / MRT **0.041 %**（幅值读数是 −1.117/−1.374 vs
   −1.498/−1.355 %）。**规矩**：任何壁面相关的幅值/精度门必须显式钉 streaming
   格式，不吃构造默认。

注意 ``ext_f`` 的口径：它按**格子单位**裸读（不做 dx/dt 换算），所以
``F_lu`` 就是每步每格的动量源密度；本模块钉住的是粘度换算与几何/壁距，
不是力的单位链。连续体理论幅值与离散实测之间的 −1.117 %(BGK)/−1.374 %(MRT)
残差是壁距/有效通道长度的离散偏置（ν_eff/ν = 1.00428/1.00691 同向），
门限按此标定（2 %），既能容忍离散偏置、又能抓住注入权重级（−77 %）缺陷。
（读数出处：`_tmp/probe_poiseuille3d_format_table.py`，AB 钉格式后重测。
本文件此前记的 −1.112 %/−1.400 % **出处不可复现**——未钉 streaming 格式的
探针读数，两条格式都不精确对应，已按判据 7 替换并在 §28.6 留档。AB vs AA
在本夹具上的剖面差只有 BGK 0.389 % / MRT 0.041 % ⇒ 这条门**没被格式误标
骗到**，但「不吃构造默认」的规矩仍成立。）

运行（f64 精度扫描，两条格式 × 两种单位腿）：
  pytest tests/flow/test_validation_poiseuille_3d.py -q -m "slow or not slow"
"""
import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

# f64 3D accuracy sweep. Moved to `slow` so the default `make test` suite stays
# light; covered in `make test-all`. See
# .
pytestmark = pytest.mark.slow

# ── 无量纲工作点（两条单位腿共用）───────────────────────────────
NU_LU = 0.1               # 格子粘度（τ = 3ν+0.5 = 0.8，ω = 1.25）
FX_LU = 1e-4              # 格子力（ext_f 裸读，见模块文档）
NY = 16                   # 壁到壁格数
NX, NZ = 20, 12
H_CELLS = NY - 1          # on-grid 壁：无滑移点在首末节点（AGENTS 约定）
U_MAX_LU = FX_LU * H_CELLS**2 / (8.0 * NU_LU)   # 连续体理论 = 0.028125
AMP_TOL = 0.02            # AB 实测离散偏置 BGK −1.117 % / MRT −1.374 %（1500 步）
NU_EFF_TOL = 0.02         # AB 实测 ν_eff/ν = 1.00428(BGK) / 1.00691(MRT)
INVARIANT_TOL = 1e-9      # 格尺度不变性：同一无量纲问题的两条单位腿
STEPS = 1500

# 物理单位腿：ν_phys = ν_lu·dx²/dt ⇒ set_viscosity 换算回同一 ν_lu
DX, DT = 2e-4, 5e-5


def _run_poiseuille_3d(col=COLLISION_MODEL.BGK, dx=1.0, dt=1.0, steps=STEPS):
    """跑一条 Poiseuille 腿，返回 (剖面 (ny,), 失败信息或 None)。"""
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM3DSolver(NX * dx, NY * dx, NZ * dx, dx, dt,
                    f"poiseuille3d_{col.name}_{dx:g}",
                    isThermal=False, isChemical=False, collision_model=col,
                    streaming_model=STREAMING_MODEL.AB)
    for face, bc in ((0, BC_FLOW.periodic), (1, BC_FLOW.periodic),
                     (2, BC_FLOW.wall), (3, BC_FLOW.wall),
                     (4, BC_FLOW.periodic), (5, BC_FLOW.periodic)):
        s.set_BC(face, bc)
    s.set_viscosity(NU_LU * dx * dx / dt)
    s.ext_f[None] = ti.Vector([FX_LU, 0.0, 0.0])
    s.init_simulation()

    # 步内不做任何 host 读：NaN 一旦出现即在末场检查中显形（675 步级）。
    for _ in range(steps):
        s.step()
    v = s.v.to_numpy()
    if np.any(np.isnan(v)):
        return None, f"NaN in velocity at step {steps}"
    return v[..., 0].mean(axis=(0, 2)), None


# 一次步进、多条断言：旧模块把同一个 1500-3000 步算例在 3 个测试里各跑一遍
# （且 bgk/mrt 参数化再翻一倍），既慢又让「失败」与「算例不同」无法区分。
_LEGS: dict = {}


def _leg(col, dx=1.0, dt=1.0, steps=STEPS):
    key = (col, dx, dt, steps)
    if key not in _LEGS:
        _LEGS[key] = _run_poiseuille_3d(col, dx, dt, steps)
    return _LEGS[key]


def _profile(col, dx=1.0, dt=1.0, steps=STEPS):
    profile, msg = _leg(col, dx, dt, steps)
    if msg:
        pytest.fail(f"{col.name} dx={dx:g} dt={dt:g}: {msg}")
    return profile


class TestPoiseuilleAccuracy3D:
    """幅值 + 形状 + 壁面 + 格尺度不变性（BGK / MRT）。"""

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_amplitude_matches_theory(self, col):
        """u_max vs F·H²/(8ν)（H=NY−1，on-grid 壁）——幅值级，非归一化形状。"""
        profile = _profile(col, DX, DT)
        u_max = float(np.max(np.abs(profile)))
        err = abs(u_max - U_MAX_LU) / U_MAX_LU
        assert err < AMP_TOL, (
            f"{col.name}: u_max={u_max:.6f} LU vs theory {U_MAX_LU:.6f} "
            f"({err:.2%}) — 力注入权重/粘度换算的幅值级哨兵"
        )

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_effective_viscosity_from_curvature(self, col):
        """抛物线曲率 a = −F/(2ν_eff) ⇒ 反解 ν_eff/ν（独立于壁距的粘度读数）。"""
        profile = _profile(col, DX, DT)
        coef = np.polyfit(np.arange(len(profile), dtype=np.float64), profile, 2)
        nu_eff = -FX_LU / (2.0 * coef[0])
        rel = abs(nu_eff / NU_LU - 1.0)
        assert rel < NU_EFF_TOL, (
            f"{col.name}: ν_eff={nu_eff:.6f} vs ν_lu={NU_LU} "
            f"(ν_eff/ν={nu_eff / NU_LU:.5f}, {rel:.2%})"
        )

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_profile_r2(self, col):
        """剖面形状：归一化后与抛物线 R² > 0.999。"""
        profile = _profile(col, DX, DT)
        p_norm = profile / np.max(np.abs(profile))
        y_norm = np.linspace(-1, 1, len(profile))
        analytical_norm = 1 - y_norm**2
        ss_res = np.sum((p_norm - analytical_norm) ** 2)
        ss_tot = np.sum((analytical_norm - np.mean(analytical_norm)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        assert r2 > 0.999, f"3D {col.name}: R²={r2:.4f}"

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_lattice_scale_invariance(self, col):
        """同一无量纲问题在 dx=1 与 dx=2e-4 两条单位腿上的剖面必须一致。

        钉住 ``set_viscosity`` 的 phys→LU 换算与几何/壁距项：单位链上漏/多
        一个 dx 因子会随 dx 连续变化（此处两腿 dx 差 4×、dt 差 5×）。
        """
        phys = _profile(col, DX, DT)
        lu = _profile(col, 1.0, 1.0)
        diff = float(np.abs(phys - lu).max() / np.max(np.abs(lu)))
        assert diff < INVARIANT_TOL, (
            f"{col.name}: dx=2e-4 与 dx=1 剖面最大逐点差 "
            f"{diff:.3e}·u_max — 单位链随 dx 泄漏"
        )

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_wall_no_slip(self, col):
        """壁面格速度（相对 u_max）——真正无滑移，而非绝对小量。"""
        profile = _profile(col, DX, DT)
        u_max = float(np.max(np.abs(profile)))
        assert abs(profile[0]) < 5e-3 * u_max, f"y=0 wall: {profile[0]:.3e}"
        assert abs(profile[-1]) < 5e-3 * u_max, f"y=H wall: {profile[-1]:.3e}"

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_no_nan(self, col):
        profile, msg = _leg(col, DX, DT)
        assert msg is None, msg
