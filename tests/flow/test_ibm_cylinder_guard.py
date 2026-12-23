"""2D IBM guard — the force-convention regression detector.

The three legacy IBM tests (test_ibm_smoke / test_ibm_stokes /
test_ibm_cylinder) are ``__main__`` scripts: no pytest lane collects them, so
when 8b2f0fb4 flipped the 2D body-force weight convention (trapezoid →
guo_shift full weight) the IBM marker-force pre-compensation silently broke
and EVERY IBM run went NaN by step 20 — for two months, undetected.

These guards run in the pytest lanes so that cannot recur:

  - fast lane: no-slip smoke (5 markers, 100 steps) must stay finite with
    bounded slip. The convention break produces NaN@20 — caught here.
  - slow lane: Re=20 cylinder drag must land in the physical band
    (2.5–4.0 at 12.5% blockage + φ4 diffuse interface, 12.5% blockage;
    unconfined literature ≈ 2.05). A recovery-factor bug shows up as CD
    off by the convention ratio (0.46 vs 3.5) long before NaN.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.common._ibm import IBManager
from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, IBM_MODEL, STREAMING_MODEL


def _line_markers(x, y0, y1, n):
    return np.column_stack([
        np.full(n, x, dtype=np.float32),
        np.linspace(y0, y1, n, dtype=np.float32),
    ])


def _make_smoke():
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    nx, ny = 40, 20
    s = LBM2DSolver(X=float(nx), Y=float(ny), Z=1.0, dx=1.0, dt=1.0,
                    name="ibm_guard_smoke", streaming_model=STREAMING_MODEL.AB)
    s.set_viscosity(0.02)
    s.set_BC(0, BC_FLOW.inlet)
    s.set_BC(1, BC_FLOW.outlet)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_v_BC_value(0, [0.05, 0.0, 0.0])
    s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    s.ibm.set_markers(_line_markers(15.0, 8.0, 12.0, 5), np.zeros((5, 2), dtype=np.float32))
    s.init_simulation()
    return s


class TestIbmSmoke:
    def test_no_slip_stays_finite(self):
        s = _make_smoke()
        for _ in range(100):
            s.step()
        v = s.v.to_numpy()
        assert np.all(np.isfinite(v)), "IBM smoke diverged (force-convention mismatch?)"
        slip = max(abs(v[int(mx), int(my), 0, 0]) for mx, my in
                   _line_markers(15.0, 8.0, 12.0, 5))
        assert slip < 0.05, f"marker slip {slip:.4f} too high (over/under-compensation)"

    def test_force_weight_matches_kernel_convention(self):
        s = _make_smoke()
        s.step()  # per-step refresh populates _force_weight
        w = float(s.ibm._force_weight[None])
        assert s.guo_shift is True
        assert w == pytest.approx(1.0), (
            f"full weight is mandatory; got W={w}")

    def test_legacy_trapezoid_rejected(self):
        """旧 False 逃生舱腿翻转为 assert-raise（R86）；True 是 no-op。"""
        s = _make_smoke()
        with pytest.raises(ValueError, match=r"set_guo_velocity_shift\(False\) was removed"):
            s.set_guo_velocity_shift(False)
        assert s.guo_shift is True
        s.set_guo_velocity_shift(True)
        assert s.guo_shift is True


@pytest.mark.slow
class TestIbmCylinderDrag:
    def test_re20_drag_in_physical_band(self):
        ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
        D, Re, U0 = 10, 20, 0.05
        nu = U0 * D / Re
        nx, ny = 240, 80
        cx, cy, n_mk = 60, ny // 2, 60
        ang = np.linspace(0, 2 * np.pi, n_mk, endpoint=False)
        pos = np.column_stack([cx + D / 2 * np.cos(ang),
                               cy + D / 2 * np.sin(ang)]).astype(np.float32)

        s = LBM2DSolver(X=float(nx), Y=float(ny), Z=1.0, dx=1.0, dt=1.0,
                        name="ibm_guard_cyl", streaming_model=STREAMING_MODEL.AB)
        s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
        s.set_viscosity(nu)
        s.ibm.update_guo_factor()
        guo_factor = float(s.ibm.guo_factor[None])
        s.init_python()
        s.set_BC(0, BC_FLOW.inlet)
        s.v_BC[0] = ti.Vector([U0, 0.0, 0.0])
        s.set_BC(1, BC_FLOW.outlet_pressure)
        s.rho_BC[1] = 1.0
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        v_init = np.zeros((nx, ny, 1, 3), dtype=np.float32)
        v_init[:, :, :, 0] = U0
        s.v.from_numpy(v_init)
        s.rho.from_numpy(np.ones((nx, ny, 1), dtype=np.float32))
        s.ibm.set_markers(pos, np.zeros_like(pos))
        s.init_kernel()

        for _ in range(6000):
            s.step()
        cds = []
        for _ in range(1500):
            s.step()
            fx = float(np.sum(s.ibm.f_ibm.to_numpy()[..., 0]))
            cds.append(-fx * guo_factor / (0.5 * U0 * U0 * D))
        cd = float(np.mean(cds))
        assert 2.5 < cd < 4.0, (
            f"Re=20 blockage-inflated CD={cd:.3f} outside [2.5, 4.0] "
            f"(recovery factor W={guo_factor:.4f} — stale convention?)")


# ══════════════════ W 表 vs 核内实际权重（A24，）══════════════════
#
# 公式审计抓到的错位：`_kernel_force_weight()` 把 SLBM 分支放在 `guo_shift`
# 判定**之前**，用的是 ax 核的 `1−0.5/max(3ν+0.5,1.05)`；而 IBM 只在 2D 活着，
# 2D 的 SLBM 核缺省（guo_shift=True）权重是 **1.0**（`LBM2D/_flow.py:1398-1400`
# BGK / `:1481-1483` MRT）⇒ 标记力被预除 0.524 ⇒ 过补偿 1/W ≈ **1.91×**。
# 与 8b2f0fb4 打断 IBM 通道是同一机理，只是这次不 NaN 而是静默偏。
#
# 本类 = 零 JIT 的表一致性（快道、确定）。**核内到底注入多少**由
# `tests/flow/test_force_momentum_gold.py::test_slbm_*` 用牛顿第二定律实测，
# 两半合起来才不是「拿公式对公式」的自证。

NU_W = 0.02


def _solver_for(streaming, collision):
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    s = LBM2DSolver(X=20.0, Y=10.0, Z=1.0, dx=1.0, dt=1.0,
                    name=f"ibm_w_{streaming.name}_{collision.name}",
                    streaming_model=streaming, collision_model=collision)
    s._allocate_fields()
    s.set_viscosity(NU_W)          # 必须走 setter：MRT 率集在 setup 时按当时粘度烤死
    if collision == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
    s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    return s


class TestSlbmForceWeightTable:
    @pytest.mark.parametrize("collision",
                             [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT])
    def test_default_is_full_weight(self, collision):
        """缺省 guo_shift=True ⇒ 2D SLBM 核权重 = 1.0 ⇒ W 必须报 1.0。

        修复前实测 W = 0.5238（τ-floor 式），预补偿过量 1.91×。
        """
        s = _solver_for(STREAMING_MODEL.SLBM, collision)
        assert s.guo_shift is True, "fixture drifted: 2D default is guo_shift=True"
        w = s.ibm._kernel_force_weight()
        assert w == pytest.approx(1.0), (
            f"SLBM/{collision.name}: W={w:.6f} — 分支序又把 ax 约定当通用了")

    @pytest.mark.parametrize("collision",
                             [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT])
    def test_legacy_trapezoid_rejected(self, collision):
        """旧逃生舱腿翻转为 assert-raise：False 不再取核自己的 ω 源。"""
        s = _solver_for(STREAMING_MODEL.SLBM, collision)
        with pytest.raises(ValueError, match=r"set_guo_velocity_shift\(False\) was removed"):
            s.set_guo_velocity_shift(False)
        assert s.guo_shift is True
        assert s.ibm._kernel_force_weight() == pytest.approx(1.0)

    def test_ab_paths_stay_put(self):
        """对照组：AB 不许被 SLBM 的修法带跑；False 档只许点名 raise。"""
        s = _solver_for(STREAMING_MODEL.AB, COLLISION_MODEL.BGK)
        assert s.ibm._kernel_force_weight() == pytest.approx(1.0)
        with pytest.raises(ValueError, match=r"set_guo_velocity_shift\(False\) was removed"):
            s.set_guo_velocity_shift(False)

    def test_ax_style_branch_has_no_guo_shift_field(self):
        """ax SLBM 用 `r_field`（ax 专属场）判格式 ⇒ 走 `_force_full_weight` opt-in。

        `guo_shift` 逃生舱删除后（R21/R86），2D/3D 恒 1.0，不能再拿它当
        ax-vs-笛卡尔的哨兵；现在以 `r_field` 为 ax 标记。本支今天不可达
        （ax `_has_ibm` 恒 False，IBM 未接线），但**这条分支存在**，
        所以必须钉住它的两档，否则下一次有人把它当 2D 的约定改 = 静默换语义。
        用 `IBManager.__new__` 跳过字段分配 + stub 当 lbm：本腿要判的是纯 Python
        的分支选择，零 JIT；但**必须走真方法**（否则 stub 假装得出一个假绿）。
        """
        class _Stub:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        lbm = _Stub(streaming_model=STREAMING_MODEL.SLBM, visco=NU_W,
                    collision_model=COLLISION_MODEL.BGK, _force_full_weight=False,
                    r_field=object())  # ax marker: the removed guo_shift sentinel
        mgr = IBManager.__new__(IBManager)
        mgr.lbm = lbm
        tau_floor = 1.0 - 0.5 / max(3.0 * NU_W + 0.5, 1.05)
        assert mgr._kernel_force_weight() == pytest.approx(tau_floor, abs=1e-9)
        lbm._force_full_weight = True
        assert mgr._kernel_force_weight() == pytest.approx(1.0)

    def test_default_slbm_is_not_on_the_ax_trapezoid(self):
        """判别腿：2D 缺省档不许等于「ax 核那条 τ-floor 梯形」。

        修复前 SLBM 分支排在 `guo_shift` 判定之前，2D 也吃那条式子 ⇒
        W=0.524 而核内是 1.0 ⇒ 预补偿 1/W 过量。本腿只钉「两值必须分得开」，
        不钉具体倍率（把一次测量锁进测试 = 本仓明令禁止的写法）。
        行为级实证（实测核内注入 = 表值）在
        `tests/flow/test_force_momentum_gold.py::test_slbm_measured_weight_equals_ibm_table`。
        """
        s = _solver_for(STREAMING_MODEL.SLBM, COLLISION_MODEL.BGK)
        w = s.ibm._kernel_force_weight()
        ax_trapezoid = 1.0 - 0.5 / max(3.0 * float(s.visco[None]) + 0.5, 1.05)
        assert abs(w - ax_trapezoid) > 0.2, (
            f"W={w:.5f} 与 ax 梯形式 {ax_trapezoid:.5f} 分不开 ⇒ 分支序回退了")
