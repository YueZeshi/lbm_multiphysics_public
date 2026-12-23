"""van der Waals EOS — effective-pressure Guo forcing (TODO development).

Pins the three verified properties (full derivation + measured values in
scripts/experiments/eos_vdw_oracle.py):
  1. a=b=0 under eos==VANDERWAALS is BITWISE identical to COMPRESSIBLE
     (exact-zero early exit in eos_force).
  2. A uniform vdW field is preserved exactly (isotropic gradient of a
     constant vanishes; Σ w_α e_α = 0).
  3. Hydrostatic balance — ** 更新（全权重强制后）**：

     原 leg-3 断言 ρ 剖面斜率与离散平衡模型
         (1−ω/2)·dp_dρ / [(1−ω/2)·dp_dρ + ω/6]
     吻合，并把 (1−ω/2) 记作「Guo 权重 spurious 项」。该模型**只在旧逃生舱下成立**。

     `guo_shift` 逃生舱已删除（False 点名 raise「was removed」）；全权重下实测（本节 A/B，见
     scripts/experiments/eos_vdw_force_weight_probe.py）：

       权重 1−ω/2（旧逃生舱）：ratio = 0.362  ⇒ 剖面比连续 ODE 平 2.8 倍
       全权重（默认）        ：ratio = 1.155（20k 步）→ 1.10（120k 步）
                              ⇒ 与**连续 ODE** 只差 ~10%

     即翻转**移除**了那个 spurious 项、让静水剖面向教科书靠拢。故本文件保留
     一条断言默认行为贴连续 ODE；旧 (1−ω/2) 模型腿已翻转为 assert-raise（R86）。

     ⚠️ **开放项（ 重推导更新）**：把 (1−ω/2) 直接取 1 并不能复现
     默认下的实测值（模型给 0.600，实测 1.155）。全权重语义下对该表述的
     重推导（见 `` 节）：`eos_force` 的格点静止平衡与连续 ODE **逐项一致**
     （−∇p+c_s²∇ρ 精确到 O(Δx²)），实测 ~+10% 斜率盈余与该算例经壁面的慢
     质量漂移共存、剖面未定常——需要专门的定常性研究，列为独立低优先级
     开放项；本测试的 0.25 容差不受影响。

     ⚠️ 隔离性（已修）：本模块假设 Taichi 跑在 f32，但其它测试文件会在**运行期**
     调用 `ti.init(default_fp=ti.f64)`（如 test_validation_poiseuille_2d），而
     ti.init 是全局的、会覆盖本模块 import 期的那次初始化。此前与其它文件同批
     运行时 leg-2 会假性失败。现由 `_pin_f32_runtime` autouse fixture 每个测试前
     重新钉回 f32。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import FLUID_STATE_EQUATION

G = 1.0e-3
A_LU, B_LU = 0.02, 0.05
NX, NY = 5, 64
NU = 8.0e-2

ti.init(arch=ti.cpu, default_fp=ti.f32)  # once per process — re-init invalidates fields


@pytest.fixture(autouse=True)
def _pin_f32_runtime():
    """把 Taichi 钉回 f32。

    其它测试文件会在**运行期**调用 `ti.init(default_fp=ti.f64)`
    （如 test_validation_poiseuille_2d），而 ti.init 是全局的——本模块 import 期的
    那次 f32 初始化会被覆盖。leg-2 的逐位断言（max|ρ−1| == 0.0）在 f64 下仍成立，
    但 leg-3 的 `ratio` 等量会随之变化，且本模块的假设（f32 存储）失效。
    每个测试前重新初始化即可与运行顺序解耦。
    """
    ti.init(arch=ti.cpu, default_fp=ti.f32)


def _make(eos, name, a=A_LU, b=B_LU, gravity=G):
    s = LBM2DSolver(X=NX, Y=NY, dx=1.0, dt=1.0, name=name)
    s.set_viscosity(NU)
    s.eos = eos
    if eos == FLUID_STATE_EQUATION.VANDERWAALS:
        s.set_vdw_parameters(a, b)
    s.ext_f[None] = [0.0, -gravity, 0.0]
    from LBM.util.flag import BC_FLOW

    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    return s


def test_vdw_zero_params_bitwise_ideal():
    s_id = _make(FLUID_STATE_EQUATION.COMPRESSIBLE, "test_vdw_leg1_ideal")
    s_v0 = _make(FLUID_STATE_EQUATION.VANDERWAALS, "test_vdw_leg1_v0", a=0.0, b=0.0)
    for s in (s_id, s_v0):
        s.init_simulation()
        for _ in range(60):
            s.step()
    assert np.array_equal(s_id.rho.to_numpy(), s_v0.rho.to_numpy())


def test_vdw_uniform_field_exact():
    s = _make(FLUID_STATE_EQUATION.VANDERWAALS, "test_vdw_leg2", gravity=0.0)
    s.init_simulation()
    s.init_field(s.rho, 1.0)
    s.init_simulation()
    for _ in range(30):
        s.step()
    assert np.abs(s.rho.to_numpy() - 1.0).max() == 0.0


def _ref_profile(r):
    """RK4 dρ/dy = -ρ·g/(dp/dρ) anchored at mid-plane（连续 ODE，无 spurious 项）。"""

    def f(_y, rr):
        return -rr * G / (1.0 / (3.0 * (1.0 - B_LU * rr) ** 2) - 2.0 * A_LU * rr)

    out, dy = [r], 1.0
    y, cur = 0.0, r
    for _ in range(NY - 1):
        k1 = f(y, cur)
        k2 = f(y + dy / 2, cur + dy / 2 * k1)
        k3 = f(y + dy / 2, cur + dy / 2 * k2)
        k4 = f(y + dy, cur + dy * k3)
        cur += dy / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        y += dy
        out.append(cur)
    return np.array(out)


def _hydrostatic(steps=20000):
    """返回 (u_max, ratio)。ratio = 实测 ρ 斜率 / 连续 ODE 斜率。"""
    s = _make(FLUID_STATE_EQUATION.VANDERWAALS, "test_vdw_leg4")
    s.init_simulation()
    for _ in range(steps):
        s.step()
    rho = s.rho.to_numpy()[:, :, 0]
    col = rho[NX // 2, :]
    umax = float(np.abs(s.v.to_numpy()[:NX, :, 0]).max())

    rho_mid = float(col[NY // 2])

    ref = _ref_profile(rho_mid)
    y_ax = np.arange(NY, dtype=np.float64)
    half = slice(NY // 2 - 8, NY // 2 + 8)
    ratio = float(np.polyfit(y_ax[half], col[half], 1)[0]
                  / np.polyfit(y_ax[half], ref[half], 1)[0])
    return umax, ratio


def test_vdw_hydrostatic_matches_continuum_ode_by_default():
    """默认（全权重）：ρ 剖面斜率贴**连续 ODE**（实测 1.155@20k、1.10@120k）。"""
    umax, ratio = _hydrostatic()
    # 20k 步仍在向静水平衡收敛（60k 步时 u_max 降到 7.4e-4），故阈值取 5e-3。
    assert umax < 5e-3, umax
    assert abs(ratio - 1.0) < 0.25, ratio


def test_vdw_legacy_trapezoid_rejected():
    """旧离散平衡模型腿翻转为 assert-raise：逃生舱不再能复现「平 2.8 倍」剖面。"""
    s = _make(FLUID_STATE_EQUATION.VANDERWAALS, "test_vdw_legacy")
    with pytest.raises(ValueError, match=r"set_guo_velocity_shift\(False\) was removed"):
        s.set_guo_velocity_shift(False)
