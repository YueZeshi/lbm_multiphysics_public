"""周期均匀体积力动量守恒（牛顿第二定律黄金判据）。

**为什么用这个判据而不是 Poiseuille 幅值**：在**完全周期**域中施加**均匀**体积力 F，
无壁面、无剪切、无稳态过程，牛顿第二定律要求总动量线性增长

    d⟨ρu_x⟩/dt = F_x / ρ        （LU: dx = dt = 1 ⇒ ⟨u_x⟩(t) = g·t）

判据里没有任何可辩解的余地：不涉及壁面 BC、不涉及稳态判据、不涉及连续极限中
(1−ω/2) 与偏移 feq 的相消细节。因此它比 Poiseuille 幅值对标（受 Ma²、网格离散、
收敛不足三重污染）硬得多。

实测（，f32，g=1e-4 已脱离 f32 量化底）：
   - 旧未偏移梯形源权重 (1−ω/2)：斜率/g = 0.23075（解析 0.23077）→ 注入缺失 77%
     （该逃生舱已删除，现由 assert-raise 腿钉住）
   - 偏移速度 u*=v+F/2 + 源权重 (1−ω/2)（默认全权重）：斜率/g = 1.00000 → 精确
     `set_guo_velocity_shift(True)` 是 no-op，`s.guo_shift` 恒 True。

背景文档：``、
``。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

NX, NY = 16, 16
NU = 0.05
TAU = 3.0 * NU + 0.5
GX = 1.0e-4                        # 增量须远大于 f32 量化底（见模块文档）
STEPS = 300
SAMPLE_EVERY = 20
FIT_FROM = 20


def _momentum_slope_over_g(full_weight, collision="bgk", streaming="ab"):
    """既有四腿的薄封装：只要斜率/g。"""
    return _run(full_weight, collision, streaming)[0]


def _momentum_slope_and_solver(full_weight, collision="bgk", streaming="ab"):
    """A24 的腿要用**同一个对象**读 IBM 的 W 表 ⇒ 返回 (斜率/g, 求解器)。"""
    return _run(full_weight, collision, streaming, with_ibm=True)


def _run(full_weight, collision="bgk", streaming="ab", with_ibm=False):
    """四壁全周期 + 均匀体积力，返回 (线性拟合斜率 / g, 求解器)。

    `streaming="slbm"` 让判据打到 SLBM 核（A24：IBM 的 W 表必须等于**实测**权重，
    不是等于另一份公式）；`with_ibm=True` 只多挂一个零标记的 IBM 管理器，
    用于同一次构造里读 `_kernel_force_weight()`。
    """
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    from LBM.util.flag import COLLISION_MODEL, IBM_MODEL, STREAMING_MODEL

    cm = COLLISION_MODEL.MRT if collision == "mrt" else COLLISION_MODEL.BGK
    sm = {"ab": STREAMING_MODEL.AB,
          "aa": STREAMING_MODEL.AA,
          "slbm": STREAMING_MODEL.SLBM}[streaming]
    s = LBM2DSolver(X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0,
                    name=f"gold_mom_{collision}_{streaming}",
                    collision_model=cm, streaming_model=sm)
    s._allocate_fields()
    s.visco[None] = NU
    s.ext_f[None] = ti.Vector([GX, 0.0, 0.0])
    s.set_guo_velocity_shift(full_weight)
    if cm == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
    if with_ibm:
        s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    s.init_python()
    for b in (0, 1, 2, 3):
        s.set_BC(b, BC_FLOW.periodic)
    if streaming == "slbm":
        # SLBM 必须显式 init_slbm()：它把 visco 同步进 `_slbm_nu`（核读的那个场）。
        # 漏掉 ⇒ _slbm_nu=0 ⇒ w_pull=0 ⇒ 权重计算拿到错误的 ν —— 本轮就踩过一次
        # （夹具无效，不是代码 inert）。
        s.slbm.init_slbm()
    s.init_kernel()

    samples = []
    for t in range(1, STEPS + 1):
        s.step()
        if t % SAMPLE_EVERY == 0:
            samples.append((t, float(s.v.to_numpy()[:, :, 0, 0].mean())))
    samples = [(t, u) for t, u in samples if t >= FIT_FROM]
    t_arr = np.array([t for t, _ in samples], dtype=np.float64)
    u_arr = np.array([u for _, u in samples], dtype=np.float64)
    return float(np.polyfit(t_arr, u_arr, 1)[0]) / GX, s


@pytest.mark.slow
def test_full_weight_obeys_newton_second_law():
    """权重 1.0：周期均匀体积力下 d⟨u⟩/dt = g（±0.5%）。"""
    ratio = _momentum_slope_over_g(True)
    assert ratio == pytest.approx(1.0, abs=5e-3), f"slope/g = {ratio:.5f}"


def test_legacy_trapezoid_rejected():
    """旧 (1−ω/2) 逃生舱腿翻转为 assert-raise：注入缺失 77% 的档位不再可达。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name="gold_mom_legacy")
    with pytest.raises(ValueError, match=r"set_guo_velocity_shift\(False\) was removed"):
        s.set_guo_velocity_shift(False)
    assert s.guo_shift is True


@pytest.mark.slow
def test_mrt_full_weight_obeys_newton_second_law():
    """MRT 权重 1.0：动量矩守恒的 MRT 无法从 BGK feq 偏移通道获得 ωF/2，
    教科书 MRT-Guo 源项必须携带全力——周期均匀体力下 d⟨u⟩/dt = g（±0.5%）。
    （修复前实测 slope/g = 0.1837 = 恰为 (1−ω/2)，feq 偏移部分完全丢失。）"""
    ratio = _momentum_slope_over_g(True, collision="mrt")
    assert ratio == pytest.approx(1.0, abs=5e-3), f"slope/g = {ratio:.5f}"


def test_mrt_legacy_trapezoid_rejected():
    """MRT 逃生舱腿翻转为 assert-raise：False 不再保留旧梯形权重。"""
    from LBM.util.flag import COLLISION_MODEL

    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name="gold_mom_mrt_legacy",
                    collision_model=COLLISION_MODEL.MRT)
    with pytest.raises(ValueError, match=r"set_guo_velocity_shift\(False\) was removed"):
        s.set_guo_velocity_shift(False)
    assert s.guo_shift is True


# ═════════ SLBM：把 IBM 的 W 表钉在**实测**注入权重上（A24，）═════════
#
# 均匀场是 SLBM 拉普弛豫的不动点（`u_nb = u` ⇒ 混合项不改变动量），所以
#     u(t) = W_kernel · g · t
# 的斜率就是核每步真正打进动量的那份权重。既有记载只把 W 表当「另一份公式」
# 来对，本腿改成对**同一个求解器**同时取「实测斜率」与「表值」。
OLD_TABLE_005 = 1.0 - 0.5 / max(3.0 * NU + 0.5, 1.05)   # 修复前那行写的 τ-floor


@pytest.mark.slow
def test_slbm_measured_weight_equals_ibm_table():
    """实测斜率/g == `ibm._kernel_force_weight()` == 该核的算式（±0.5 %）。

    修复前该表在缺省档（guo_shift=True）报 0.5240 而实测是 1.0 ⇒ 标记力
    预补偿过量 1/W ≈ 1.91×。本腿两半都必须成立：只测核不看表，或只看表
    不测核，都失去判别力。
    """
    ratio, s = _momentum_slope_and_solver(True, collision="bgk", streaming="slbm")
    assert ratio == pytest.approx(1.0, abs=5e-3), f"slope/g = {ratio:.5f}"
    w_table = s.ibm._kernel_force_weight()
    assert w_table == pytest.approx(ratio, abs=5e-3), (
        f"IBM W 表={w_table:.5f} 与实测核内注入={ratio:.5f} 不一致")
    # 活性自检：缺省档必须与「修复前那行公式」明显不同，否则本腿在与旧行为同值
    assert abs(ratio - OLD_TABLE_005) > 0.3, (
        f"ratio={ratio:.4f} 与旧表 {OLD_TABLE_005:.4f} 分不开 ⇒ 判据空转")


def test_slbm_legacy_trapezoid_rejected():
    """SLBM 逃生舱（False 档）翻转为 assert-raise：2D SLBM 恒为全权重 1.0。"""
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0,
                    name="slbm_gold_legacy", streaming_model=STREAMING_MODEL.SLBM,
                    collision_model=COLLISION_MODEL.BGK)
    with pytest.raises(ValueError, match=r"set_guo_velocity_shift\(False\) was removed"):
        s.set_guo_velocity_shift(False)
    assert s.guo_shift is True
