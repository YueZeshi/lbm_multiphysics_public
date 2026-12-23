"""2D BGK 壁面通道的**实测**稳定边界 —— 把 OMEGA_BGK_MAX 抬高后暴露出来的那扇窗。

根因链（本轮实测，见 ）：

  * `_flow.py:365/950` 的 BGK 流动内核一直在 `omega = ti.min(omega, OMEGA_BGK_MAX)`。
  * `OMEGA_BGK_MAX` 原是字面量 **1.8**（含 10 % 余量）， `9b254748`
    （"tenet(ax): OMEGA_BGK_MAX becomes the DERIVED bound"）把它改成推导界
    `1/TAU_MIN = 1.9996`。**这是一个三格式共用常量**（旧注释自证：「LBM2D._flow /
    LBM3D._evolution / LBM_ax._flow 三套 BGK 流动内核都在这个值上取 min」），
    44 处读取点横跨 2D/3D/ax。
  * 于是 (1.8, 1.9996] 这扇窗被打开：请求的 omega 落在窗内的算例从「被静默钳到 1.8」
    变成「原样放行」。
  * `test_lbm2d_poiseuille` 的夹具请求 omega = 1.9851 —— 在窗内 —— 于是自
    起 NaN（500 步内 ~330 步爆）。测试自 未再修改，没人跑 2D 快道。

**推导界不是壁面通道的实际稳定界。** τ>0.5 ⇔ ω<2 是**无界均匀格子**的线性稳定条件；
本几何（50 格高、体力驱动、halfway 壁）的实测边缘在 ω≈1.94。老的 1.8 余量**恰好**坐在
稳定区内（所以钳位时代一切正常），新的推导界 1.9996 **坐在窗外**。

本门钉住这张实测表（f32，与夹具同几何/同力/同 DT/DX）：

    omega     结局（500 步）
    1.86      稳定斜坡 umax≈f·t
    1.93      稳定斜坡
    1.95      爆炸（umax 13.5 vs 线性斜坡 0.01）
    1.97      NaN @400 步
    1.9851    NaN @330 步（= 旧夹具点）

它有两个方向的齿：方案变**更**稳定（1.95 不再爆）会红，变**更不**稳定（1.86 也爆）
也会红 —— 两条都意味着边缘移动了，需要重测并更新本表。

**为什么 ax 的 `_check_bgk_omega_floor` 拦不住这类算例**：它拒绝的是 omega > 1.9996，
而窗内的 1.9851 通过了它。若要 2D 也有响亮拒绝，阈值必须是实测边缘而非推导界 ——
那是求解器级改动（本门只注册，不实施）。
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, ForceModel

DX = 2e-3
DT = 5e-5
STEPS = 500


def _nu_for_omega(omega: float) -> float:
    """The physical viscosity [m^2/s] whose requested omega is exactly `omega`.

    nu_lu = (1/omega - 0.5)/3 ;  nu_phys = nu_lu * dx^2/dt.
    Written out rather than shared with the fixture so that a change to one
    cannot silently move the other.
    """
    return ((1.0 / omega - 0.5) / 3.0) * DX * DX / DT


@pytest.fixture(scope="module")
def _env():
    ti.init(arch=ti.cpu, default_fp=ti.f32, cpu_max_num_threads=1, log_level=ti.ERROR)
    return True


def _run(omega: float, _env) -> dict:
    """Run the channel at `omega` for STEPS and report the outcome."""
    s = LBM2DSolver(X=0.4, Y=0.1, Z=0.001, dx=DX, dt=DT, name="chan_edge")
    s.visco[None] = _nu_for_omega(omega)
    s.ext_f[None] = ti.Vector([2e-5, 0.0, 0.0])
    s.force_term_model = ForceModel.GUO
    s.init_python()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.init_kernel()
    first_nan = -1
    for i in range(STEPS):
        s.step()
        if first_nan < 0 and not np.all(np.isfinite(s.v.to_numpy())):
            first_nan = i + 1
    v = s.v.to_numpy()
    finite = bool(np.all(np.isfinite(v)))
    return {
        "finite": finite,
        "first_nan": first_nan,
        "umax": float(np.abs(v[..., 0]).max()) if finite else float("nan"),
        # linear-ramp prediction f*t at STEPS: what a healthy, undeveloped
        # channel reads (the fixture never reaches steady state in STEPS).
        "ramp": 2e-5 * STEPS,
    }


def test_edge_low_side_stays_stable(_env):
    """omega = 1.86 must still be a stable ramp — the low side of the edge."""
    r = _run(1.86, _env)
    assert r["finite"], (
        "omega=1.86 NaN within %d steps: the edge has MOVED DOWN. Re-measure"
        " the table in this module and update both the poiseuille fixture and"
        " this gate." % STEPS)
    assert r["umax"] < 100 * r["ramp"], (
        "omega=1.86 exploded (umax=%.4g vs ramp %.4g): the edge has MOVED DOWN."
        % (r["umax"], r["ramp"]))


def test_edge_high_side_explodes(_env):
    """omega = 1.95 must be explosive — the high side of the edge.

    This is the leg that records the WINDOW (1.8, 1.9996] opened by the derived
    OMEGA_BGK_MAX: 1.95 used to be pinned to 1.8, so no run ever sat here.
    """
    r = _run(1.95, _env)
    exploded = (not r["finite"]) or (r["umax"] > 100 * r["ramp"])
    assert exploded, (
        "omega=1.95 reads a healthy ramp (umax=%.4g): the edge has MOVED UP."
        " Re-measure the table; the poiseuille fixture may then want its omega"
        " back." % r["umax"])


def test_edge_nan_within_500_at_old_fixture_point(_env):
    """omega = 1.9851 — the exact point the old fixture requested — NaNs.

    This is why test_lbm2d_poiseuille used to be red: 1.9851 < 1.9996 passes
    the derived clamp, and the channel cannot carry it.
    """
    r = _run(1.9851, _env)
    assert not r["finite"] and r["first_nan"] > 0, (
        "omega=1.9851 did NOT NaN within %d steps (first_nan=%s): the edge has"
        " MOVED UP — re-measure and consider restoring the fixture omega."
        % (STEPS, r["first_nan"]))
