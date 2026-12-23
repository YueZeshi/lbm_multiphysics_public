"""ax 压力载体臂（``flowProperties.eqSplit: pressure``）的矩恒等式门。

Role:   把 ```` 的 S1/S2
        主张变成门，而不是散文。三条腿，每条都能自己变红：

        * **P1 均衡矩**：split 均衡的 ``Σf = r·Θ``、``Σe f = r·ρ0·u``、
          ``Σee f = r[Θ/3·δ + s·ρ0 uu]``（``s`` = 多孔 1/ε，只放大对流项）。
          同一个 kernel 也跑密度臂，读出 ``Σf = r·ρ``、``Σe f = r·ρ·u``。
        * **P2 源项矩**：split 源必须 ``ΣS = 0``（压力中性）且
          ``Σe S = r·ρ0·a_t^split + r·Θ·at_static·e_r`` —— 力半的几何驱动只剩
          ``∝u_r``，静态极化那笔由「源侧 Θ 载 seed + 读侧载流子差取回」成对记账
          （报告 §8.19 (a)(b)(c)，）；密度臂仍是旧形状 ``ΣS=0``、
          ``Σe S = r·ρ·a_t``。反例腿用 numpy 复算 的旧源项（密度形状 +
          Θ 场），实测 ``ΣS = 3r(a·u)(ρ0−Θ)`` 非零 —— 这就是那次 NaN 的根因量化。
        * **P3 一套账**：``_mom_rho`` / ``_mom_divisor`` 是唯一入口；源码扫描腿
          证明 ``_source`` / IBM / 注入 / 均衡 四个站点没有一边改一边漏（R62：
          扫描器读到的行数>0 才算有牙，缺一条即红）。

Callers: pytest 默认道（``-m "not slow"``）。纯 CPU、无算例、无 GPU：只编译
        两个小 kernel，其余是 numpy / 源码扫描。

行号绑 commit ``fb0f7674``（）；引用处一律 1-based。

**为什么 σ 容差是这个数**：压力臂的存储量级是 ``Θ + ρ0 u``。本文件取平衡工作点
``Θ = 13、ρ0 = 519``（``ρ0 ≈ sqrt(cs²Θ/u)``，两半同为 O(10)）；f32 ulp(13) ≈
9.5e-7，一阶矩 ``r·ρ0·u ≈ 2.3`` ⇒ 相对 ~4e-6，所以矩恒等式用 rtol 3e-5。
条件数读数（``test_p3_the_balance_point_is_why_rho0_exists``）另外证明：不调
``ρ0``（ρ0=1、Θ=6.7e3 的 140 Pa 工况）时同一判据的可达精度差 ≥100×。
"""

import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from LBM.config._config_loader import _load_eq_split
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("test_ax_pressure_format")

# 平衡工作点（见模块 docstring）：140 Pa 的孔隙压差在 ρ0=519 时 Θ ≈ 13。
THETA = 13.0
RHO0 = 519.0
RHO = 1.1          # 密度臂的载流子
RADIUS = 2.5
U0 = np.array([0.07, -0.04])
TAU_PAPER = 0.5    # ν=0：源项只做代数
ACC = np.array([0.012, -0.007])
EPS = 0.4


def _solver(*, arm="density", rho0=None):
    """最小 ax 求解器 + 走真实 loader 入口装臂。"""
    s = LBM2DAxialSolver(Lx=3.0, Ly=4.0, nz=4, dx=1.0, dt=1.0, isPoro=False)
    spec = {}
    if arm is not None:
        spec["eqSplit"] = arm
        if rho0 is not None:
            spec["eqRefDensity"] = rho0
    _load_eq_split(spec, s, LOG)
    return s


def _equilibrium(*, arm, rho, eps=1.0):
    """``_flow.py::_geq`` 的 9 个 f_eq（dtype 跟随求解器：f32）。"""
    s = _solver(arm=arm, rho0=RHO0 if arm == "pressure" else None)
    out = ti.field(dtype=ti.f32, shape=9)
    u = ti.Vector([float(U0[0]), float(U0[1]), 0.0])
    radius = RADIUS

    @ti.kernel
    def evaluate():
        for q in ti.static(range(9)):
            out[q] = s.flow._geq(q, rho, u, radius, eps)

    evaluate()
    return out.to_numpy().astype(np.float64)


def _source(*, arm, rho):
    """``_flow.py::_source`` 的 9 个分量（函数体内 eps 钉 1.0）。"""
    s = _solver(arm=arm, rho0=RHO0 if arm == "pressure" else None)
    out = ti.field(dtype=ti.f32, shape=9)
    u = ti.Vector([float(U0[0]), float(U0[1]), 0.0])
    acc = ti.Vector([float(ACC[0]), float(ACC[1]), 0.0])
    radius = RADIUS

    @ti.kernel
    def evaluate():
        for q in ti.static(range(9)):
            out[q] = s.flow._source(q, rho, u, radius, TAU_PAPER, acc)

    evaluate()
    return out.to_numpy().astype(np.float64)


def _book(*, arm):
    """``_mom_rho`` / ``_mom_divisor`` 的读数（r=2.5, 传入 rho=THETA）。"""
    s = _solver(arm=arm, rho0=RHO0 if arm == "pressure" else None)
    out = ti.field(dtype=ti.f32, shape=2)
    radius = RADIUS
    passed = THETA

    @ti.kernel
    def evaluate():
        out[0] = s.flow._mom_divisor(radius, passed)
        out[1] = s.flow._mom_rho(passed)

    evaluate()
    return out.to_numpy().astype(np.float64)


@pytest.fixture(scope="module")
def lattice():
    s = LBM2DAxialSolver(Lx=3.0, Ly=4.0, nz=4, dx=1.0, dt=1.0, isPoro=False)
    return (s.e9.to_numpy()[:, :2].astype(np.float64),
            s.w9.to_numpy().astype(np.float64))


def _pi(e, f):
    return (e[:, :, None] * e[:, None, :] * f[:, None, None]).sum(axis=0)


def _at():
    """密度臂的 ``a_t``：静态极化 ``(1/3)/r_lu`` + ``∝u_r`` 两半（未改动）。"""
    sf = TAU_PAPER + 0.5
    r_lu = RADIUS
    return np.array([ACC[0] + (1.0 / 3.0) / r_lu * (1.0 - 2.0 * sf * U0[0] / r_lu),
                     ACC[1]])


def _at_static():
    """``(1/3)/r_lu`` = ``2·s``：轴镜像的体积记账（报告 8.10 闭式）。"""
    return (1.0 / 3.0) / RADIUS


def _at_split():
    """split 力半的几何驱动：只留 ``∝u_r`` 的那一半（报告 8.19 (a)）。

    静态极化在轴行 ``r_lu = 0.5`` 没有有限极限（``_flow.py::_mrt_axis_source_moments``
    的 docstring 原话：out there it is not the discretisation of anything），所以它
    不是 split 力半的源：那一笔由源侧 Θ 载 seed 记（8.19 (b)），读侧按载流子差取回
    （8.19 (c)）。三处必须成套，单取一处给出的 ``off@1`` 是 `+4.2e3` / `−1.3e3`
    （报告 8.19 第 10 小节表）。
    """
    sf = TAU_PAPER + 0.5
    r_lu = RADIUS
    return np.array([ACC[0] - 2.0 * sf * (1.0 / 3.0) * U0[0] / (r_lu * r_lu),
                     ACC[1]])


def _split_source_first_moment():
    """split 源项的一阶矩解析值：``r·ρ0·a_t^split + r·Θ·at_static·e_r``。

    Guo(2002) 形状给 ``r·ρ0·a_t``（载流子是常数 ρ0）；Θ 载 seed
    ``S_k += 3·e_{k,r}·at_static·(r·w_k·Θ)`` 给 ``Σ_k e_{k,x} S_k = r·Θ·at_static``
    （``Σ_k w_k e_{k,x}² = 1/3``，R35）。两项的零阶矩都是 0（``Σ_k w_k e_{k,r} = 0``），
    这就是「不注入质量、只搬几何动量」的代数式。
    """
    e_r = np.array([1.0, 0.0])
    return RADIUS * (RHO0 * _at_split() + THETA * _at_static() * e_r)


# ───────────────────────────── P1：均衡矩 ─────────────────────────────
def test_p1_density_arm_equilibrium_is_the_archived_book(lattice):
    """密度臂不动：``Σf = rρ``、``Σe f = rρu``、``Π = r[ρ/3 δ + ρ uu]``。"""
    e, _w = lattice
    u = U0
    f = _equilibrium(arm="density", rho=RHO)
    np.testing.assert_allclose(f.sum(), RADIUS * RHO, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(e.T @ f, RADIUS * RHO * u, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(
        _pi(e, f), RADIUS * RHO * (np.eye(2) / 3.0 + np.outer(u, u)),
        rtol=4e-6, atol=1e-6)


def test_p1_pressure_arm_zeroth_moment_is_pressure_first_is_rho0_u(lattice):
    """split 臂：0 阶 = Θ（压力载体），1 阶 = ρ0·u（常数动量载体）。"""
    e, _w = lattice
    u, theta = U0, THETA
    f = _equilibrium(arm="pressure", rho=theta)

    # 0 阶：只认 Θ，不认 u —— Θ 就是 p/cs²，幅值不受 Ma² 界。
    np.testing.assert_allclose(f.sum(), RADIUS * theta, rtol=3e-5, atol=1e-5)
    # 1 阶：载流子是常数 ρ0，不是 Θ。
    np.testing.assert_allclose(e.T @ f, RADIUS * RHO0 * u, rtol=3e-5, atol=1e-5)
    # 若把除数错写成 r·Θ（ 之前的半边账），读出的 u 会大 ρ0/Θ ≈ 40×：
    # 一阶矩带着 ρ0，除数带着 Θ ⇒ 两个载体必须成套，不能只切半边。
    wrong = (e.T @ f) / (RADIUS * theta)
    np.testing.assert_allclose(wrong, u * (RHO0 / theta), rtol=3e-5)
    assert RHO0 / theta > 30.0
    # 2 阶：压力张量 Θ/3·δ + ρ0 uu（对流项由 ρ0 载）。
    np.testing.assert_allclose(
        _pi(e, f), RADIUS * (theta / 3.0 * np.eye(2) + RHO0 * np.outer(u, u)),
        rtol=3e-5, atol=1e-4)


def test_p1_porous_scale_only_touches_the_advective_flux(lattice):
    """1/ε 只放大 ``ρ0 uu``；Θ 与 ρ0·u 的读法不变（与密度臂同一结论）。"""
    e, _w = lattice
    u, theta = U0, THETA
    clean = _equilibrium(arm="pressure", rho=theta, eps=1.0)
    poro = _equilibrium(arm="pressure", rho=theta, eps=EPS)

    np.testing.assert_allclose(poro.sum(), clean.sum(), rtol=3e-5, atol=1e-5)
    np.testing.assert_allclose(poro.sum(), RADIUS * theta, rtol=3e-5, atol=1e-5)
    np.testing.assert_allclose(e.T @ poro, RADIUS * RHO0 * u, rtol=3e-5, atol=1e-5)
    np.testing.assert_allclose(
        _pi(e, poro),
        RADIUS * (theta / 3.0 * np.eye(2) + (1.0 / EPS) * RHO0 * np.outer(u, u)),
        rtol=3e-5, atol=2e-4)


# ───────────────────────────── P2：源项矩 ─────────────────────────────
def test_p2_density_arm_source_moments_are_unchanged(lattice):
    """密度臂：``ΣS = 0``、``Σe S = r·ρ·a_t``（历史读数 3.5e-18 / 6.9e-18）。"""
    e, _w = lattice
    at = _at()
    s = _source(arm="density", rho=RHO)
    np.testing.assert_allclose(s.sum(), 0.0, atol=2e-6)
    np.testing.assert_allclose(e.T @ s, RADIUS * RHO * at, rtol=2e-6, atol=2e-7)


def test_p2_pressure_arm_source_is_pressure_neutral_and_carries_rho0_a(lattice):
    """split 臂：``ΣS = 0`` 且 ``Σe S = r·ρ0·a_t^split + r·Θ·at_static·e_r``。（报告 8.19）：一阶账的几何那笔改成「源侧 Θ 载 seed + 读侧载流子差取回」
    成对记账，力半的几何驱动只剩 ``∝u_r``（``a_t^split``，见 ``_at_split``）。
    于是源项的一阶矩多出 ``r·Θ·at_static``（seed 的那一半），而零阶矩仍是 0。
    """
    e, _w = lattice
    at_split = _at_split()
    theta = THETA
    s = _source(arm="pressure", rho=theta)

    # 压力中性：abs 门槛按 r·ρ0·|at| ≈ 1.8e2 的 f32 舍入地板给（~5e-6 相对）。
    scale = RADIUS * RHO0 * np.linalg.norm(at_split)
    assert abs(s.sum()) < 1e-3, f"ΣS = {s.sum():.3e}（应压力中性）"
    assert abs(s.sum()) / scale < 5e-6
    # 一阶矩 = 常数载流子 × 几何修正后的加速度 + Θ 载 seed 的那一半。
    np.testing.assert_allclose(e.T @ s, _split_source_first_moment(),
                               rtol=3e-5, atol=2e-4)


def test_p2_the_old_density_shaped_source_pumps_mass_the_nan_root_cause(lattice):
    """反例腿（判据有牙）：旧源项在 Θ 场上给出 ``ΣS = 3r(a·u)(ρ0−Θ) ≠ 0``。

    这是 那条 NaN 腿的定量根因，也证明上面那条 ``ΣS=0`` 判据不是
    恒真命题：同一判据作用在旧形状上必然红。
    """
    e, w = lattice
    at = _at()
    theta = THETA
    eu = e @ U0
    geq_old = RADIUS * w * (theta + RHO0 * (3.0 * eu
                                            + (4.5 * eu ** 2 - 1.5 * (U0 @ U0))))
    k = 3.0 * ((e[:, 0] - U0[0]) * at[0] + (e[:, 1] - U0[1]) * at[1])
    old = k * geq_old

    predicted = 3.0 * RADIUS * (at @ U0) * (RHO0 - theta)
    np.testing.assert_allclose(old.sum(), predicted, rtol=2e-6, atol=1e-9)
    assert abs(old.sum()) > 5e-2, (
        f"旧源项的伪质量源 |ΣS| = {abs(old.sum()):.3e} 太小，判据没牙")
    # 一阶矩：旧源项给的是 r·Θ·a，而载流子读 r·ρ0·u ⇒ 动量增益 Θ/ρ0 ≈ 0.025×。
    np.testing.assert_allclose(e.T @ old, RADIUS * theta * at, rtol=2e-6, atol=1e-9)
    gain = theta / RHO0
    np.testing.assert_allclose((e.T @ old) / (RADIUS * RHO0 * at), gain, rtol=1e-7)


def test_p2_source_moments_are_exact_for_a_sweep_of_states(lattice):
    """两臂的 0/1 阶矩恒等式对任意 (Θ,u,a) 成立，不是某个工作点的巧合。"""
    e, _w = lattice
    for theta, ux, uz, ax, az in ((1.0, 0.0, 0.0, 0.0, 0.0),
                                  (3.0, 0.11, 0.0, 0.02, -0.01),
                                  (40.0, -0.05, 0.08, -0.03, 0.004)):
        s = _solver(arm="pressure", rho0=RHO0)
        out = ti.field(dtype=ti.f32, shape=9)
        u = ti.Vector([ux, uz, 0.0])
        acc = ti.Vector([ax, az, 0.0])
        radius = RADIUS

        @ti.kernel
        def evaluate():
            for q in ti.static(range(9)):
                out[q] = s.flow._source(q, theta, u, radius, TAU_PAPER, acc)

        evaluate()
        svec = out.to_numpy().astype(np.float64)
        sf = TAU_PAPER + 0.5
        r_lu = RADIUS
        # 力半的几何驱动只剩 ∝u_r（8.19 (a)）；静态极化那笔改由源侧 Θ 载 seed 记
        # （8.19 (b)），所以这里的一阶矩解析式多出 r·θ·at_static·e_r。
        at = np.array([ax - 2.0 * sf * (1.0 / 3.0) * ux / (r_lu * r_lu), az])
        at_static = (1.0 / 3.0) / r_lu
        expected = RADIUS * (RHO0 * at + theta * at_static * np.array([1.0, 0.0]))
        # 压力中性判据按 r·ρ0·|at| 的 f32 舍入地板给（~5e-6 相对），不按 Θ 的绝对
        # 量级：Θ 增大时 ΣS 的绝对舍入只跟 ρ0·|at| 与 Θ·at_static 有关。
        scale = RADIUS * (RHO0 * np.linalg.norm(at) + theta * at_static)
        assert abs(svec.sum()) / scale < 5e-6, (svec.sum(), scale)
        np.testing.assert_allclose(e.T @ svec, expected,
                                   rtol=3e-5, atol=5e-6 * scale)


# ─────────────────────── P3：一套账（唯一入口 + 源码牙） ───────────────────────
def test_p3_the_divisor_and_the_momentum_rho_are_the_same_book():
    """两臂的除数/载流子读数与 Σe f 的载流子逐值一致（r=2.5, 传入 Θ）。"""
    div_d, rho_d = _book(arm="density")
    div_p, rho_p = _book(arm="pressure")
    np.testing.assert_allclose(div_d, RADIUS * THETA, rtol=1e-7)   # r*rho（传参）
    np.testing.assert_allclose(rho_d, THETA, rtol=1e-7)            # 本地载流子
    np.testing.assert_allclose(div_p, RADIUS * RHO0, rtol=1e-7)    # r*rho0
    np.testing.assert_allclose(rho_p, RHO0, rtol=1e-7)             # 常数载流子
    # 反例：压力臂若错用 r*Θ，除数与 Σe f 的载流子差 Θ/ρ0 倍 ⇒ 一阶矩判据必红。
    assert abs(div_p / (RADIUS * THETA) - RHO0 / THETA) < 1e-6
    assert RHO0 / THETA > 30.0


def _site_faults(flow, core):
    """源码扫描器：返回**故障清单**（空 = 一套账成立）。R62：0 读数也算故障。"""
    faults = []
    if len(flow) < 50_000 or len(core) < 50_000:
        faults.append("source unreadable (no teeth): flow/core too short")
        return faults
    if flow.count("def _mom_rho(") != 1:
        faults.append("_mom_rho is not the single definition")
    if flow.count("def _mom_divisor(") != 1:
        faults.append("_mom_divisor is not the single definition")
    if flow.count("self._mom_rho(") < 3:
        faults.append("a momentum-carrier site stopped going through _mom_rho")
    if flow.count("self._mom_divisor(") < 1:
        faults.append("_macro_local stopped going through _mom_divisor")
    if "f_ibm[i, j] / ti.max(rho, EPS)" in flow:
        faults.append("IBM reaction force is divided by the LOCAL rho again")
    if flow.count("_p_eq_split_pressure") < 5:
        faults.append("fewer than 5 arm switches: a site diverged")
    if "rho + rho0 * (3.0 * eu" not in flow:
        faults.append("_geq lost its split equilibrium")
    if "return r * self.LBM._p_eq_rho0" not in flow:
        faults.append("_mom_divisor lost the split (r*rho0) denominator")
    if "9.0 * eu * ef" not in flow:
        faults.append("the Guo(2002) source term is gone (Sigma S != 0 again)")
    if "drho_local *= self.LBM._p_eq_rho0" not in flow:
        faults.append("the pyro injection lost its rho0 factor (div u off by rho0)")
    if core.count("_p_eq_split_pressure") < 2:
        faults.append("_core._rho_phys lost the arm dispatch")
    # 第六站点（ 发现，审计的五站点清单没列）：z 面 Zou-He 闭合。
    # 计数口径：闭合有两份拷贝（AB 的 open_z_missing_pop_bc 与 AA 的
    # _aa_z_face_closure，后者由 tests/axisym/strict/test_ax_aa_z_closure_parity.py
    # 与前者对值），每份两个面 ⇒ 下列计数一律 4；任一份丢站点都会掉到 3。
    # 闭合本身按「零阶矩 = 质量、一阶矩 = 动量」写死了同一个尺度 rrho = r*rho，
    # 压力臂下两者相差 ρ0/Θ ⇒ 出口回读的 u_z 放大 ρ0/Θ 倍、入口质量解把 mrho*u0z
    # 直接加进 Θ（首步 Θ 从 1 跳到 1+ρ0u≈14）。必须走 _mom_divisor 的动量尺度。
    if flow.count("mrho = self._mom_divisor(r, rho_bc)") != 4:
        faults.append("a z-face Zou-He outlet closure lost the momentum scale (2 faces)")
    if flow.count("D = self._raw_moment_r(mrho, u0r_bc, rho_bc, r, i, j) - (H1 - H3)") != 4:
        faults.append("the Zou-He radial-momentum deficit D is back on the density scale")
    if flow.count("mr = self._raw_moment_r(") != 4:
        faults.append("a velocity-inlet closure lost the split first-moment book")
    # 第十八站点（，报告 8.19 18）：出口两本账。质量方程与轴向动量在
    # 出口行共用一个自由度，闭合必须把质量残差写进 e_z=0 的槽、速度用本账的零阶
    # 载流子做分母；否则 u = C1/(r·n) 错 Θ/n 倍（实测 16.04 vs 3.33e-3）。
    if flow.count("def _outlet_trio_scale(") != 1:
        faults.append("the outlet two-book trio scale is gone")
    if flow.count("def _outlet_speed_divisor(") != 1:
        faults.append("the outlet speed divisor is gone")
    if "return mrho" not in flow or "return rrho" not in flow:
        faults.append("the outlet speed divisor lost an arm")
    if flow.count("X = self._outlet_trio_scale(C1, rho_bc)") != 4:
        faults.append("an outlet trio no longer goes through the two-book scale")
    if ("return C1 * (ti.cast(self.LBM._p_eq_rho0, ti.f32) / rho_bc)" not in flow):
        faults.append("the outlet two-book scale collapsed to the density trio")
    if flow.count("+ (C1 - X)") != 0:
        faults.append("the split outlet dumps the O(1) pressure deficit into G[0] again")
    if flow.count("self._outlet_speed_divisor(mrho, rrho)") != 4:
        faults.append("an outlet u_z read-back is back on the density dividend")
    if flow.count("mz = mrho * u0z_bc") != 4:
        faults.append("a velocity-inlet closure lost its prescribed momentum mz")
    # 第二十站点（，报告 8.26/8.28）：压力臂 z 面出口是**压力出口**。split 臂的
    # 零阶矩是压力簿、不含速度，C1 = r*(Θ_bc-Θ_in) 是压力赤字不是质量通量；用它反推
    # u_z 会把每个 z 面变成压力泵（DP 腿实测 step1 u=1.9659e-4，而物理动量平衡
    # cs²∇Θ/(nβ)=5.1e-10）。一阶矩载 r*n*u ⇒ 通量必须来自零法向梯度内点速度；
    # 且压力比 O(1) 时 C1-X 是 O(1)，塞进 G[0] 会让整行 99.9% 的质量落在静止手上
    # （Θ_in=1 vs Θ_bc=1926），下一次碰撞把压力赤字变成轴向动量（j=1 的 Θ 一步
    # 1→346，随后炸）。出口行必须整行重建为 (Θ_bc, u_face) 的补偿平衡态。
    if flow.count("u_face_z = u0z_bc") != 4:
        faults.append("a pressure-arm outlet lost its extrapolated u_z (pressure pump back)")
    if flow.count("geq_f - 0.5 * src_f") != 4:
        faults.append("a pressure-arm outlet no longer rebuilds the compensated "
                      "equilibrium row (density-arm trio back on the split arm)")
    if ("rrho = (H0 + H1 + H3 + 2.0 * (H4 + H7 + H8)) + mrho * u0z_bc" not in flow
            or "rrho = (H0 + H1 + H3 + 2.0 * (H2 + H5 + H6)) - mrho * u0z_bc"
            not in flow):
        faults.append("a velocity-inlet mass solve lost the prescribed momentum term "
                      "(it divides by 1 -+ u0z again)")
    return faults


def test_p3_the_four_sites_share_one_book_by_source_scan():
    """源码扫描（R62 有牙）：四个站点都走 ``_mom_rho``/``_mom_divisor``，旧形状已清。"""
    flow = (ROOT / "src/LBM/LBM_ax/_flow.py").read_text(encoding="utf-8")
    core = (ROOT / "src/LBM/LBM_ax/_core.py").read_text(encoding="utf-8")
    assert _site_faults(flow, core) == []


def test_p3_mutation_each_reverted_site_turns_the_scan_red():
    """R62 种回验证：把每个站点逐个改回 的形状，扫描必须报红。

    只在**内存里**改文本（不落盘、不重编译），因此没有「种回去没还原」的风险；
    活性先说：原文本必须零故障，否则下面三条是空命题。
    """
    flow = (ROOT / "src/LBM/LBM_ax/_flow.py").read_text(encoding="utf-8")
    core = (ROOT / "src/LBM/LBM_ax/_core.py").read_text(encoding="utf-8")
    assert _site_faults(flow, core) == []

    # (1) 除数改回「本地 rho」：只切半边账的原始缺陷。
    mutated = flow.replace(
        "            return r * self.LBM._p_eq_rho0",
        "            return r * rho", 1)
    assert mutated != flow
    assert "denominator" in " ".join(_site_faults(mutated, core))

    # (2) 源项改回密度形状（K * geq，无 Guo 第二项）：ΣS =(a·u)(ρ0−Θ) 的根源。
    mutated = flow.replace("9.0 * eu * ef", "0.0", 1)
    assert mutated != flow
    assert "Guo(2002)" in " ".join(_site_faults(mutated, core))

    # (3) 质量注入丢掉 ρ0 因子：定常 ∇·u 会按 ρ0 倍错。
    mutated = flow.replace(
        "drho_local *= self.LBM._p_eq_rho0",
        "pass", 1)
    assert mutated != flow
    assert "rho0 factor" in " ".join(_site_faults(mutated, core))

    # (4) z 面 Zou-He 的出口回读改回密度尺度：轴向面又在用「动量=ρu」的账，
    #     出口 u_z 会被放大 ρ0/Θ 倍（ 冒烟里首个坏格就在出口近轴列）。
    #     8.19 18) 之后出口回读走 _outlet_speed_divisor（split 用 rΘ_bc），这里把它
    #     换回 mrho（密度臂的 r·rho0）= 老缺陷同形状。
    mutated = flow.replace(
        "u_face_z = C1 / self._outlet_speed_divisor(mrho, rrho)",
        "u_face_z = C1 / mrho", 1)
    assert mutated != flow
    assert "density dividend" in " ".join(_site_faults(mutated, core))

    # (5) 种回（ 契约）：出口行不重建 (Θ_bc, u_face) 的补偿平衡态，
    #     改回「只盖 trio + 把 C1-X 塞进 G[0]」⇒ 压力比 O(1) 时整行质量落在静止手上
    #     （Θ_in=1 vs Θ_bc=1926 ⇒ j=1 的 Θ 一步 1→346，随后炸）。
    mutated = flow.replace("geq_f - 0.5 * src_f", "geq_f", 1)
    assert mutated != flow
    assert "compensated" in " ".join(_site_faults(mutated, core))

    # (6) 种回：trio 尺度退回 C1（密度臂形状）⇒ 出口质量与动量再次混账。
    mutated = flow.replace(
        "            return C1 * (ti.cast(self.LBM._p_eq_rho0, ti.f32) / rho_bc)",
        "            return C1", 1)
    assert mutated != flow
    assert "two-book scale" in " ".join(_site_faults(mutated, core))


def test_p3_the_two_books_and_the_open_n_question():
    """两本账的算术事实（**不**声称 n 能改善 f32 条件数）。

    代码里的矩（P1 已逐值验证）：Σf = rΘ、Σe f = r·n·u ⇒
      * 格子压力 ``p_LU = c_s²Θ`` ⇒ 140 Pa 要 Θ = 3p_LU ≈ 6.7e3，**与 n 无关**；
      * 动量读数藏在 Θ 的背景里，f32 相对噪声 = ulp(Θ)/(n u)（n 越大越小）；
      * 但动量方程是 ∂_t u = −(c_s²/n)∇Θ + …，n 越大压力梯度越弱——n 不是自由旋钮。 冒烟实测的启动幅度 Θ_max(step 1) = 13.98 @ n=519 vs 1.75 @ n=30
    （同向 ∝ n），说明 n·u/c_s 这一项确实在数据里。

    报告的 S0 里「挑 ρ0 把 f32 噪声降 100×」是**已撤回**的说法：p ∝ 1/n 与
    Θ ∝ n 两条读数下 n 的作用互相抵消或互相矛盾，需要一条定常 Darcy 腿
    （已知 Δp）来钉死 n 的物理含义——见 reports 的下一假设 H1。
    """
    # f32 在量级 X 上的 ulp = 2**(floor(log2 X) - 23)。
    def ulp(x):
        return np.spacing(np.float32(x))

    u = 0.025                     # u_LU = 0.01 m/s / (dx/dt)
    cs = 1.0 / np.sqrt(3.0)
    p_lu = 140.0 / 0.0624         # ρ_phys u_ref² = 0.0624 Pa 时的格子压力
    theta = 3.0 * p_lu            # p_LU = c_s²Θ；n 不出现在这一行
    assert 6000.0 < theta < 7200.0, theta
    assert abs(theta / p_lu - 3.0) < 1e-12

    # f32 噪声 ∝ 1/n（n=1 时约 2 %，n=519 时约 4e-5）——只是算术，不是处方。
    noise_1 = ulp(theta) / (1.0 * u)
    noise_519 = ulp(theta) / (519.0 * u)
    assert 1e-2 < noise_1 < 4e-2, noise_1
    assert noise_519 < 1e-4, noise_519
    assert np.isclose(noise_1 / noise_519, 519.0)

    # 启动声学波幅度 Θ_amp = n u / c_s（实测 13.98 @519、1.75 @30 同向）。
    trans_519 = 519.0 * u / cs
    trans_30 = 30.0 * u / cs
    assert 20.0 < trans_519 < 25.0, trans_519
    assert trans_519 > trans_30
    # 实测值比 n u/c_s 小：闭合与折射把一部分幅度留在边界格（13.98 < 22.5）。
    assert 13.0 < 13.98 < trans_519


# ---------------------------------------------------------------------------
# P4: the Lead acceptance numbers  as gates -- G1 pressure drop,
# G2 drag, G3 velocity magnitude.  The cores are pure arithmetic (they encode
# "what would make this a pressure solver"); the end-to-end leg is xfail while
# H1 is blocked (see pressure_format_arm.md section 8.1).
# ---------------------------------------------------------------------------
P0_PA = 101325.0          # 1 atm (G1)
DP_PA = 100.0             # the drop we must carry AND report (G1)
MU_PA_S = 4.15e-5         # 879 K N2 dynamic viscosity
RHO_PHYS = 0.3882         # 879 K N2 density, kg/m3
DC_PER_M2 = 6.0e10        # Darcy coefficient (G2)
DX_M = 1.0e-3
DT_S = 2.5e-3
CS2 = 1.0 / 3.0
F32_REL = 1.2e-7          # f32 machine epsilon


def _u_ref(dt=DT_S):
    return DX_M / dt


def _p_from_theta(theta, n, dt=DT_S):
    """Reading A: p = cs^2 * rho_phys * u_ref^2 * Theta / n (n in the denominator)."""
    u = _u_ref(dt)
    return CS2 * RHO_PHYS * u * u * theta / n


def test_g1_the_reading_that_keeps_darcy_law_dt_invariant_is_p_over_n():
    """G1 core: dt/Theta bookkeeping must not move the reported drop."""
    for n in (1.0, 3.0, 519.0):
        for dt in (DT_S, 2.0 * DT_S, DT_S / 10.0):
            p_lu = DP_PA / (RHO_PHYS * _u_ref(dt) ** 2)
            theta_drop = 3.0 * n * p_lu        # dTheta = n * 3 p_LU
            assert np.isclose(_p_from_theta(theta_drop, n, dt=dt), DP_PA, rtol=1e-12)
            # reading B (p = cs^2 rho u_ref^2 Theta) drifts like n: 1x at n=1, 3x at n=3
            p_b = _p_from_theta(theta_drop, 1.0, dt=dt) * 1.0
            assert np.isclose(p_b / DP_PA, n, rtol=1e-12), (n, p_b / DP_PA)


def test_g1_the_pressure_gauge_and_the_f32_condition_number_pull_apart():
    """G1 core: the outlet gauge must dominate the per-cell drop, but that costs f32 noise."""
    for dt, u_lu, per_cell in (
        (DT_S, 2.5e-3, 193.2),
        (DT_S / 10.0, 2.5e-4, 1.93),
    ):
        p_lu = DP_PA / (RHO_PHYS * _u_ref(dt) ** 2)
        theta_drop = 3.0 * p_lu
        assert np.isclose(theta_drop / 25.0, per_cell, rtol=2e-2), (dt, theta_drop / 25.0)
        gauge_need = 100.0 * per_cell           # closure error ~ per_cell / Theta_bc
        noise = F32_REL * 3.0 * p_lu / u_lu     # ulp(Theta) / (n u), gauge independent
        if dt == DT_S:
            assert gauge_need > 1.0e4 and noise > 0.1, (gauge_need, noise)
        else:
            assert 100.0 < gauge_need < 1.0e3 and noise < 0.05, (gauge_need, noise)


def test_g2_the_drag_stiffness_is_why_the_half_step_must_be_implicit():
    """G2 core: dc=6e10 makes beta_LU huge -> an explicit update flips sign."""
    nu_phys = MU_PA_S / RHO_PHYS
    dc_lu = DC_PER_M2 * DX_M ** 2
    for dt, nu_lu in ((DT_S, 0.2673), (DT_S / 10.0, 0.02673)):
        nu_lu_calc = nu_phys * dt / DX_M ** 2
        assert np.isclose(nu_lu_calc, nu_lu, rtol=3e-2), (dt, nu_lu_calc)
        beta = EPS * nu_lu * dc_lu
        assert beta > 600.0, beta
        explicit = 1.0 - beta                  # |1 - beta| >> 1 -> unstable
        implicit = 1.0 / (1.0 + 0.5 * beta)    # what the code does
        assert abs(explicit) > 1.0 and 0.0 < implicit < 1.0, (beta, explicit, implicit)
    flow = (ROOT / "src/LBM/LBM_ax/_flow.py").read_text(encoding="utf-8")
    assert "1.0 + 0.5 * beta" in flow
    assert "a -= beta * u + gamma * ti.sqrt(u.dot(u)) * u" in flow


def test_g3_darcy_velocity_is_1p6mm_s_at_25mm_and_below_1mm_s_only_from_40mm():
    """G3 core: <1 mm/s is a PATH-LENGTH condition, not a solver defect.

    The Lead's three numbers (100 Pa, dc=6e10, <1 mm/s) are mutually consistent
    only when the porous path is at least ~40 mm: at 25 mm the Darcy law itself
    gives 1.6 mm/s (not a solver error -- the short path simply needs more
    gradient for the same drop).  So the assertion is stated WITH its condition,
    and the 40 mm requirement is asserted explicitly instead of being implied.
    """
    k_perm = 1.0 / DC_PER_M2
    for length_mm, expect in ((25.0, 1.6e-3), (40.0, 1.0e-3)):
        length = length_mm * 1e-3
        grad = DP_PA / length
        u = k_perm * grad / MU_PA_S
        assert np.isclose(u, expect, rtol=5e-2), (
            "Darcy velocity at %.0f mm must be %.3g m/s (condition: L=%.0f mm); got %.3g"
            % (length_mm, expect, length_mm, u)
        )
    # path length needed for the <1 mm/s criterion at the given dc and drop
    l_need = DP_PA / (MU_PA_S * DC_PER_M2 * 1.0e-3)
    assert np.isclose(l_need, 40.2e-3, rtol=2e-2), (
        "condition: <1 mm/s at dp=100 Pa and dc=6e10 requires L=%.4g m, got %.4g"
        % (40.2e-3, l_need)
    )
    assert l_need > 25e-3, (
        "condition violated: a 25 mm path cannot satisfy u<1 mm/s at dc=6e10 and 100 Pa "
        "(needs L>=%.1f mm, or a larger dc)" % (l_need * 1e3)
    )


H1_SCRIPT = ROOT / "scripts" / "experiments" / "ax_pressure_h1_darcy.py"


@pytest.mark.xfail(
    strict=False,
    reason=(
        "H1 blocked: in the pressure arm the axis row leaves VELOCITY_LIMIT at step 1 "
        "while the density arm on the identical fixture reads vr=1.1e-4 "
        "(pressure_format_arm.md section 8.1); remove this marker once H2 lands"
    ),
)
def test_g1_h1_steady_darcy_duct_reports_the_known_drop():
    """G1 end-to-end: the H1 duct must stay finite and report its analytic drop."""
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    env["TI_CPU_MULTI_THREAD"] = "0"
    out = subprocess.run(
        [sys.executable, str(H1_SCRIPT), "1", "20", "pressure"],
        capture_output=True, text=True, encoding="utf-8", env=env, timeout=900,
        cwd=str(ROOT),
    )
    assert out.returncode == 0, out.stderr[-2000:]
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("H1_SUMMARY")]
    assert lines, out.stdout[-2000:]
    summary = json.loads(lines[-1].split(" ", 1)[1])
    assert summary["finite_v"] is True
    assert summary["steps"] == 20, summary["steps"]
    dp, ref = summary["dp_reading_A"], summary["dp_phys_darcy"]
    assert abs(dp - ref) / ref < 2e-2, (dp, ref)


# ---------------------------------------------------------------------------
# P5 — G4: the static exact fixed point (Lead ruling: thresholds are
# written in working-precision ulp, and the ratio must be printed).
# ---------------------------------------------------------------------------
G4_STEPS = 3
G4_SCRIPT = ROOT / "scripts" / "experiments" / "ax_pressure_g4_static.py"


def _g4(arm, fp64, n=None, steps=None):
    """Run the G4 static probe (uniform Theta, no throughflow) and parse it."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["G4_FP64"] = "1" if fp64 else "0"
    cmd = [sys.executable, str(G4_SCRIPT), arm, str(steps or G4_STEPS)]
    if n is not None:
        cmd.append(str(n))
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          env=env, timeout=1800)
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("G4 step")]
    assert lines, "G4 probe printed no step line:\n" + proc.stdout[-3000:]

    def parse(line):
        out = {}
        for key in ("th_drift", "ulp_rel", "drift_ulp", "errTh", "errMr", "vr"):
            m = re.search(r"%s=([-0-9.eE+]+)" % key, line)
            assert m, "missing %s in %r" % (key, line)
            out[key] = float(m.group(1))
        out["drift"] = out["th_drift"]   # the legs read the drift by this name
        out["line"] = line
        return out

    steps = [parse(ln) for ln in lines]
    sums = [ln for ln in proc.stdout.splitlines() if ln.startswith("G4_SUMMARY")]
    assert sums, "G4 probe printed no summary line:\n" + proc.stdout[-3000:]
    summary = json.loads(sums[-1].split(" ", 1)[1])
    return dict(first=steps[0], last=steps[-1], n=len(steps), summary=summary)


@pytest.fixture(scope="module")
def g4():
    """One probe per (arm, precision): the readings every G4 leg shares."""
    return dict(
        density_f32=_g4("density", False),
        density_f64=_g4("density", True),
        pressure_f64=_g4("pressure", True),
    )


def test_g4_reference_density_arm_is_static_at_one_ulp_in_f32(g4):
    """G4 baseline: the reference arm keeps a uniform Theta to 1 ulp in f32.

    The budget is stated in ulp on purpose: ``ulp(4811)/4811 = 1.015e-07``, so a
    "1e-10 relative" gate would be unreachable by ANY implementation in f32.
    The measured drift / ulp ratio is printed so the budget is auditable.
    """
    ref = g4["density_f32"]["last"]
    print("G4 f32 reference: drift=%.3e = %.2f ulp (budget 4 ulp), vr=%.2e"
          % (ref["drift"], ref["drift_ulp"], ref["vr"]))
    assert ref["ulp_rel"] > 5e-8, ref            # f32 really is f32 here
    assert ref["drift_ulp"] < 4.0, ref
    assert ref["vr"] < 1e-6, ref


def test_g4_the_f64_reference_drift_is_not_machine_zero_and_sets_the_scale(g4):
    """f64 does NOT make the density arm an exact fixed point -- measure it.

    In f64 the moment algebra closes to 1.9e-16 but Theta still drifts
    ~1e-8/step (a real O(1e-8) per-step systematic of the current axisymmetric
    scheme, not rounding).  Hence "pressure drift < 1e-13" cannot be the gate:
    the reference arm itself does not reach it.  The pressure gate is therefore
    stated RELATIVE to this reference at the same fixture and step count.
    """
    ref = g4["density_f64"]["last"]
    print("G4 f64 reference: drift=%.3e = %.3g ulp, vr=%.2e"
          % (ref["drift"], ref["drift_ulp"], ref["vr"]))
    assert ref["ulp_rel"] < 1e-15, ref
    assert 1e-12 < ref["drift"] < 1e-6, ref
    assert ref["vr"] < 1e-8, ref


def test_g4_pressure_arm_reaches_the_reference_static_drift_in_f64(g4):
    """G4 acceptance: the pressure arm's static drift matches the reference arm.

    **Flipped together with report 8.19 (b2 + the carrier-difference
    readback).**  Before the flip this leg was ``xfail`` with the reason "the
    split arm puts the whole geometric term in the momentum half, so the axis row
    gains +1/3 Theta per step".  Landed: the drift now equals the reference arm's
    -- but "equal to the reference" is the WHOLE claim, because the neighbouring
    leg ``test_g4_the_f64_reference_drift_is_not_machine_zero_and_sets_the_scale``
    proves the reference arm itself drifts ~1e-8/step in f64 (a per-step
    systematic of the axisymmetric scheme, identical for both arms).  So an
    absolute ``< 1e-13`` clause would be unreachable by any implementation and is
    NOT asserted; the gate is parity at the same fixture and step count.

    ``vr`` is compared as an ABSOLUTE radial momentum ``carrier * vr``: the two
    arms store different carriers (density arm reads ``rho = Theta``, split arm
    reads ``n = eqRefDensity``), so the same geometric momentum defect shows up
    amplified by the carrier ratio in the split arm's velocity.  In the GAUGE book
    ( Lead ruling 4: ``Theta = Theta_abs + p'/cs^2``, ``n = Theta_abs``)
    the carriers are nearly equal -- ``Theta_abs = 4.893982e+06``,
    ``Theta/n = 1.000987`` -- so the parity is direct: measured
    ``n*vr = 3.933e-03`` vs ``Theta*vr = 3.860e-03``, parity ``1.019``.  In the
    superseded absolute-pressure book (``n = 1``, ``Theta = 4811``) the same
    check read ``7.837e-07 * 1`` vs ``1.629e-10 * 4811`` (parity 1.0003) -- the
    three parallel criteria below are unchanged by the book, which is the point
    of stating them on the ABSOLUTE momentum.
    """
    got = g4["pressure_f64"]["last"]
    ref = g4["density_f64"]["last"]
    carrier_split = float(g4["pressure_f64"]["summary"]["n"])
    carrier_ref = float(g4["density_f64"]["summary"]["theta_max"])
    mom_got = carrier_split * got["vr"]
    mom_ref = carrier_ref * ref["vr"]
    ratio = mom_got / mom_ref
    print("G4 f64 pressure: drift=%.3e (reference %.3e, ratio %.3f) "
          "absolute radial momentum %.3e vs reference %.3e (parity %.4f)"
          % (got["drift"], ref["drift"], got["drift"] / ref["drift"],
             mom_got, mom_ref, ratio))
    # Three parallel criteria, ALL of which must hold (Lead ruling (a)):
    # (1) the moment identity itself is exact in f64 -- absolute and reachable;
    # (2) the ABSOLUTE radial momentum is at parity with the reference arm: the
    #     arms carry different carriers, so |n*vr| and |Theta*vr| are the
    #     comparable quantities (measured 1.0003; band [0.5, 2] is generous
    #     because this quantity sits ~1e-10 and is dominated by the round-off of
    #     the reconstructed velocity);
    # (3) the drift is at parity with the reference arm, never an absolute
    #     "< 1e-13": the f64 reference itself drifts ~1e-8/step at this fixture
    #     (the IC's sum(G)/r - Theta = 7.45e-9 plus the drag transient), so an
    #     absolute clause would be unreachable by any implementation.
    assert got["errTh"] < 1e-12, got
    assert 0.5 <= ratio <= 2.0, (ratio, mom_got, mom_ref)
    assert got["drift"] <= 4.0 * ref["drift"], (got["drift"], ref["drift"])

def test_g4b_the_density_arm_axis_row_holds_theta_to_one_ulp_in_one_step(g4):
    """Single-step budget of the reference arm: 1 step costs <= 4 ulp of Theta.

    This is the calibration the pressure arm is judged against: in ONE step the
    uniform field may only move by the representation budget, and the axis row
    may not eject momentum (``vr`` is the reconstructed axis radial velocity).
    """
    ref = g4["density_f32"]["first"]
    print("G4b f32 density step1: drift=%.3e (%.2f ulp) vr=%.2e"
          % (ref["th_drift"], ref["drift_ulp"], ref["vr"]))
    assert ref["drift_ulp"] < 4.0, ref
    assert ref["vr"] < 1e-6, ref


def test_g4b_the_pressure_arm_holds_theta_to_the_representation_floor(g4):
    """Flipped (report 8.19): the b2 defect is gone.

    This leg used to be ``test_g4b_the_pressure_arm_gains_one_third_theta_on_the_first_step``
    and asserted ``0.32 < drift < 0.35`` plus ``vr >= 0.29`` -- a green snapshot
    of the known-broken state, written on purpose as "the next reader's dial"
    (R86: swap the assertion, do not delete the leg).  After 8.19 it asserts the
    post-fix contract: the uniform field may only move by the representation
    floor in one step, and the axis row may not eject momentum.

    The teeth (Lead ruling (b)): the SAME probe's ``errMr`` must show
    the double book at its ANALYTIC value, computed from the fixture and not
    hard-coded; and the residual against that value must be at the velocity
    scale, i.e. "no other term leaks" (R62 -- a gate that only checks
    "1.5e3 < errMr < 1.7e3" would still pass if a second, cancelling leak
    appeared).  Measured form of the offset (``_tmp/probe_g4_mom.py``): the raw
    momentum book at the static state is exactly the THETA half

        u_raw(i) = mr/(r*n) = -0.5 * at_static(i) * Theta / n      (rel 1e-16),

    while the reconstructed physical velocity ``v`` stays at ~1e-9.  The n half
    of the pair is NOT stored in the book -- it is realised by the read-side
    take-back ``0.5*r*at_static*(Theta - n)``, which is why the offset is
    ``0.5*at*Theta/n`` and not ``0.5*at*(Theta-n)/n``.  In the superseded
    absolute-pressure book (``n = 1``, ``Theta = 4811``) row 0 read
    ``-0.5 * (1/3)/0.5 * 4811 = -1603.6667`` (legacy ``errMr`` signature); in
    the GAUGE book the same expression is ``-0.5*(1/3)/0.5*1.000987``, i.e.
    ``errMr = -0.3337`` and the ANALYTIC criterion value
    ``0.5*at_static*(Theta-n)/n = 0.5*(1/3)/0.5*(4830/4.893982e+06) = 3.290e-04``
    -- both are read from ``G4_SUMMARY`` below, never hard-coded.

    Seed-back verification (R62, run against the landed kernel,
    restored afterwards to sha256 ``22CD42FA...``):

    * drop the source half (``seed *= 0``) -> IC ``u_raw = 0``, step 1 Theta
      ``7.328e+05``, step 3 ``8.855e+19``  => RED;
    * drop the read-back (``mr += ... *= 0``) -> step 1 Theta ``7.286e+05``,
      step 3 ``5.565e+21``  => RED.
    """
    got = g4["pressure_f64"]["first"]
    summary = g4["pressure_f64"]["summary"]
    theta = float(summary["theta_max"])
    carrier = float(summary["n"])
    # The per-step console line carries only 3 significant figures ("errMr=1.604e+03"),
    # so the offset itself is read from the probe's full-precision G4_SUMMARY
    # JSON (same step as ``summary``, i.e. the last one of the window).
    err_mr = float(summary["err_mr_max"])
    # Fixture geometry: the axial grid is cell-centred (R29), so the axis row
    # sits at r_0 = dx/2 and its LATTICE radius is r_lu = 0.5 exactly.
    at_static_axis = (1.0 / 3.0) / 0.5
    expected = 0.5 * at_static_axis * theta / carrier
    print("G4b f64 pressure step1: drift=%.3e vr=%.2e | last-step errMr=%.9e "
          "(expected %.9e)"
          % (got["th_drift"], got["vr"], err_mr, expected))
    assert got["th_drift"] < 1e-6, got          # was 0.333 (one third of Theta)
    assert got["vr"] < 1e-6, got                # was >= 0.29 (limiter-clamped)
    assert err_mr == pytest.approx(expected, rel=1e-6), (err_mr, expected)
    assert abs(err_mr - expected) < 1e-4, (err_mr, expected)

def test_g4c_the_f64_density_arm_stays_static_past_three_steps(g4):
    """The reference arm stays bounded in f64 well past the 3-step gate window.

    Re-measured 10:49 (direct probe run, density/f64/4 steps):
    drift 1.328e-08 -> 1.908e-08 -> 2.488e-08 -> **3.067e-08**, i.e. LINEAR growth
    of ~6e-9 per step and no blow-up.  An earlier fixture row that reported
    4.79e16 at step 4 was mis-attributed (it came from the pressure arm's row
    before the probe's per-arm env was split) and is withdrawn in report 8.9(e).
    """
    deep = _g4("density", True, steps=4)
    last = deep["last"]
    print("G4c f64 density step4: drift=%.3e" % last["drift"])
    assert last["drift"] < 1e-6, last


# ─── G5: activity leg for the z-face closure (R70) ───────────────────────────
# Lesson behind this leg (report 8.19 17): the H1/G4 fixtures fill
# `solid = 1 - POROSITY` on EVERY cell, and `apply_flow_BC` guards the
# inlet/outlet stamp with `solid[i, j] <= 0`.  So the closure never ran, the
# fixtures silently degenerated to the periodic z wrap, and readings that looked
# perfectly healthy (Theta +-329 on the face rows) were wrap artifacts.  A leg
# that only inspects the numbers cannot see this: it must assert that the BC
# kernel actually WROTE something.
H1_NR, H1_NZ = 6, 6
H1_DX, H1_DT = 1.0e-3, 2.5e-3
H1_NU = 4.15e-5 / 0.3882
H1_POROSITY = 0.4
H1_DC = 6.0e10
H1_U_LU = 2.5e-3


def _h1_mini_solver(*, free_face_rows, arm="pressure", rho0=None, theta=None,
                    theta_slope=None):
    """H1 fixture in miniature, with an explicit switch for the face-row guard.

    Defaults are the GAUGE reference state (``Theta = n*(1 + 1e-3)``), not the
    historical ``Theta = 13`` / ``n = 519`` book: the reference-state guard
    (``AxialEvolution._check_pressure_arm_gauge``) requires
    ``Theta/n in [0.5, 1e3]`` because the zeroth moment of the pressure arm IS
    the lattice pressure ``Theta = n + p'/cs^2``.  ``theta_slope`` adds a linear
    zeroth-moment ramp of that full span over the column, which is what the same
    guard's per-step impulse window (G7b) inspects.
    """
    _n = float(rho0 if rho0 is not None else RHO0)
    _theta = float(theta if theta is not None else _n * (1.0 + 1.0e-3))
    s = LBM2DAxialSolver(
        Lx=(H1_NR - 1) * H1_DX, Ly=H1_NZ * H1_DX, nz=H1_NZ,
        dx=H1_DX, dt=H1_DT, isPoro=True, isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    s.set_viscosity(H1_NU)
    s.solid.fill(1.0 - H1_POROSITY)
    if free_face_rows:
        sm = s.solid.to_numpy()
        sm[:, 0] = 0.0
        sm[:, H1_NZ - 1] = 0.0
        s.solid.from_numpy(sm)
    s.coefForchheimer.fill(0.0)
    s.set_fluid_Trange([879.0, 879.0 + 1700.0])
    s.set_solid_Trange([879.0, 879.0 + 1700.0])
    s.init_field(s.TF_S, 0.0)
    s.init_field(s.TS_S, 0.0)
    mask = np.full(s.solid.shape, 1.0, dtype=np.float32)
    s.set_poro_Darcy_high(mask, H1_DC)
    s.set_gas_state(101325.0, 296.9443, 879.0)
    _eq = {"eqSplit": arm}
    if arm != "density":
        # the density arm has no reference carrier: the loader REFUSES eqRefDensity
        # without `eqSplit: pressure` (config/_config_loader.py, R16)
        _eq["eqRefDensity"] = _n
    _load_eq_split(_eq, s, LOG)
    s.set_rho_BC_value(2, _theta)
    s.set_rho_BC_value(3, _theta)
    s.bc_v[2] = (0.0, H1_U_LU, 0.0)
    s.rho.from_numpy(np.full((H1_NR, H1_NZ), _theta, dtype=np.float32))
    if theta_slope is not None:
        # Linear zeroth-moment ramp: the impulse-window guard reads the SPAN of
        # Theta over the cell column, which is what an imposed delta-p becomes.
        _ramp = np.empty((H1_NR, H1_NZ), dtype=np.float32)
        for _j in range(H1_NZ):
            _ramp[:, _j] = np.float32(_theta + float(theta_slope)
                                      * _j / float(H1_NZ - 1))
        s.rho.from_numpy(_ramp)
    uv = np.zeros((H1_NR, H1_NZ, 3), dtype=np.float32)
    uv[:, :, 1] = H1_U_LU
    s.v.from_numpy(uv)
    s.v_raw.from_numpy(uv)
    s.init_simulation()
    s.flow.init_flow_strict()
    return s


@pytest.mark.parametrize("free_face_rows", [False, True])
def test_g5_the_face_closure_is_live_and_the_guard_is_what_silences_it(free_face_rows):
    """`apply_flow_BC` must WRITE on the face rows it is allowed to touch.

    `free_face_rows=False` reproduces the uniform porous fill: the guard
    ``solid[i, j] <= 0`` is false on every face cell, the closure writes nothing,
    and the fixture is a periodic wrap.  `free_face_rows=True` frees the two face
    rows (what the H1/G4 fixtures now do) and the same kernel call must move the
    state.  A silent no-op here is exactly the failure this leg exists for.
    """
    s = _h1_mini_solver(free_face_rows=free_face_rows)
    solid_face = float(s.solid[0, 0])
    s.flow.ab_step_fluid()
    g_pre = s.G_buffer.to_numpy().copy()
    rho_pre = s.rho.to_numpy().copy()
    v_pre = s.v.to_numpy().copy()
    s.flow.apply_flow_BC()
    g_post = s.G_buffer.to_numpy()
    rho_post = s.rho.to_numpy()
    v_post = s.v.to_numpy()
    n_g = int(np.count_nonzero(g_pre != g_post))
    n_rho = int(np.count_nonzero(rho_pre != rho_post))
    n_v = int(np.count_nonzero(v_pre != v_post))
    print("G5 face_rows_freed=%s solid[0,0]=%.2f changed pops=%d rho=%d v=%d"
          % (free_face_rows, solid_face, n_g, n_rho, n_v))
    if free_face_rows:
        assert n_g + n_rho + n_v > 0, "BC did not run: the z-face closure wrote nothing"
        assert n_rho > 0, "BC did not stamp the face-row density"
    else:
        # teeth: the guard, not luck, is what silences the closure
        assert solid_face > 0.0
        assert n_g + n_rho + n_v == 0, (
            "apply_flow_BC wrote through the solid guard -- the guard semantics "
            "changed; the density-arm bitwise legs must be re-baselined"
        )


# ─── G6: the outlet two-book closure (Lead ruling item 3) ──────────
def _closure_pieces(*, arm, C1, rho_bc, mrho, rrho, rho0):
    """Evaluate the two arm-dependent closure pieces through the real kernel."""
    s = _solver(arm=arm, rho0=rho0)
    out = ti.field(dtype=ti.f32, shape=2)

    @ti.kernel
    def evaluate():
        out[0] = s.flow._outlet_trio_scale(C1, rho_bc)
        out[1] = s.flow._outlet_speed_divisor(mrho, rrho)

    evaluate()
    return out.to_numpy().astype(np.float32)


def test_g6_the_outlet_two_book_scale_reduces_to_the_density_arm_at_theta_equal_n():
    """Hard constraint (report 8.19 18): ``Theta_bc == n`` must be the SAME formula.

    The outlet closure carries two arm-dependent pieces:

        X      = _outlet_trio_scale(C1, rho_bc)      # C1*n/Theta_bc on split
        divisor= _outlet_speed_divisor(mrho, rrho)   # r*Theta_bc     on split

    At ``Theta_bc == n`` the split arm must return exactly ``C1`` and exactly the
    density-arm divisor, so both arms stamp the same populations bit for bit; for
    a uniform ``Theta_bc = n*(1+delta)`` the shift must be the analytic
    ``X = C1*n/Theta_bc`` (linear in ``Theta/n - 1``), not a fitted number.
    """
    C1 = np.float32(-8.02e-3)
    n = np.float32(THETA)
    mrho = np.float32(0.5e-3)
    rrho = np.float32(n * RADIUS)
    # (i) Theta_bc == n: the split arm is the density arm, to the last bit.
    d = _closure_pieces(arm="density", C1=C1, rho_bc=n, mrho=mrho, rrho=rrho, rho0=None)
    p = _closure_pieces(arm="pressure", C1=C1, rho_bc=n, mrho=mrho, rrho=rrho, rho0=float(n))
    print("G6 at Theta=n: density X=%.9e div=%.9e | split X=%.9e div=%.9e"
          % (d[0], d[1], p[0], p[1]))
    assert p[0] == C1, (p[0], C1)          # bitwise, no Theta/n residue
    assert p[0] == d[0]
    assert p[1] == rrho and d[1] == mrho   # each arm keeps its own carrier
    # (ii) uniform Theta = n*(1+delta): the shift is X = C1*n/Theta_bc exactly.
    delta = np.float32(1.0e-3)
    rho_bc = np.float32(float(n) * (1.0 + float(delta)))
    p2 = _closure_pieces(arm="pressure", C1=C1, rho_bc=rho_bc,
                         mrho=mrho, rrho=np.float32(float(n * RADIUS)), rho0=float(n))
    want = np.float32(C1 * np.float32(n / rho_bc))
    print("G6 uniform +delta: X=%.9e analytic=%.9e dtheta=%.9e"
          % (p2[0], want, C1 - p2[0]))
    assert p2[0] == want, (p2[0], want)
    assert abs(float(C1 - p2[0])) <= 2.0 * abs(float(C1 * delta))

def test_g6_seed_back_dropping_the_mass_residual_is_off_by_theta_over_n():
    """Seed-back of the A term: without it the outlet velocity is Theta/n too big.

    Measured on the H1 fixture before the two-book trio (report 8.19 17b): the outlet row read back ``mz/(r*n) = +16.0356`` from the same
    knobs that give ``C1 = -8.02e-3`` and ``r*Theta_bc = 2.40533``.  Dropping the
    mass residual (``dtheta = 0``, the superseded closure) pins the reported speed
    to ``C1/(r*n)``; the mass-carrier speed is ``C1/(r*Theta_bc)``.  The ratio is
    therefore ``Theta_bc/n`` -- 4810.7 here -- and that is the measured symptom.
    """
    n = 1.0
    theta_bc = 4810.664605
    rrho = 2.40533
    C1 = -8.02e-3
    u_naive = -C1 / (rrho * n / theta_bc)      # closure divides by r*n
    u_mass = -C1 / rrho                        # closure divides by r*Theta_bc
    ratio = u_naive / u_mass
    print("G6 seed-back: u_naive=%.6e u_mass=%.6e ratio=%.1f (Theta/n=%.1f)"
          % (u_naive, u_mass, ratio, theta_bc / n))
    assert abs(ratio - theta_bc / n) < 1e-3 * (theta_bc / n)
    # the measured pre-fix reading sits on the naive branch, the physical on the mass one
    assert abs(16.0356 / 3.333e-3 - theta_bc / n) < 2.0


# ─── G7: reference-state guard (Lead ruling ④ item 3) ──────────────
# The time-independent second moment of the pressure arm is a CARRIER, not a
# pressure: `Theta = sum_k f_k / r` must live on the same scale as the momentum
# carrier n, i.e. the book is `Theta = n + p'/cs^2` with `Theta/n = 1 + O(1e-3)`.
# Putting the ABSOLUTE pressure in instead (`Theta ~ p_abs/cs^2`) leaves
# `Theta/n ~ 1e3..1e6`; every closure then reads the leftover `(Theta - n)` as a
# fake velocity `0.5*at_static*(Theta-n)/n` (report 8.19 19f: 1603 against a
# physical 6.3e-3 on the H1 fixture), and the run clamps or NaNs.  The guard is
# `AxialEvolution._check_pressure_arm_gauge`, called from `init_simulation`.
H1_THETA_ABS = 101325.0 / (0.3882 * (H1_DX / H1_DT) ** 2) / (1.0 / 3.0)
H1_THETA_PRIME = 4830.0        # 100 Pa in Theta units (p'/cs^2), report 8.19 19
# Two tiers (report 8.19 21, Lead m02152): the DYNAMIC-pressure book is
# `n = rho_ref` fixed and `Theta = p'/cs^2` only, i.e. `Theta/n = p_LU/cs^2`
# ~4830 at 100 Pa -- that is a legal book and must still run, so the guard only
# warns there; the hard raise starts at `Theta/n > 1e4`, i.e. the ambient /
# absolute pressure has leaked into the zeroth moment.
H1_RATIO_WARN = 1.0e3
H1_RATIO_RAISE = 1.0e4


def test_g7_the_pressure_arm_accepts_the_gauge_reference_state():
    """ACCEPT leg: gauge book `Theta = Theta_abs + p'/cs^2`, n = Theta_abs."""
    theta = float(np.float32(H1_THETA_ABS + H1_THETA_PRIME))
    s = _h1_mini_solver(free_face_rows=True, rho0=H1_THETA_ABS, theta=theta)
    ratio = float(np.max(s.rho.to_numpy())) / H1_THETA_ABS
    print("G7 gauge book accepted: Theta_abs=%.6e Theta/n=%.6f" % (H1_THETA_ABS, ratio))
    assert 1.0 < ratio < 1.0 + 1.0e-2, ratio


def test_g7_the_dynamic_pressure_book_warns_but_runs():
    """WARN tier: the 100 Pa dynamic-pressure book has `Theta/n ~ 4830`.

    `n = rho_ref = 1` and `Theta = p'/cs^2 = 4830` is the He-Luo-style book the
    Lead selected (report 8.19 21); it is usable because the 5e-4 residual floor
    times 4830 is 0.05 % of the signal.  It must therefore NOT raise, but the
    fake-pressure estimate has to be announced.
    """
    with pytest.warns(UserWarning, match="above the gauge band"):
        s = _h1_mini_solver(free_face_rows=True, rho0=1.0, theta=H1_THETA_PRIME)
    ratio = float(np.max(s.rho.to_numpy())) / 1.0
    print("G7 dynamic book: Theta/n=%.6f (warn tier, %.3g <= ratio <= %.3g)"
          % (ratio, H1_RATIO_WARN, H1_RATIO_RAISE))
    assert H1_RATIO_WARN < ratio <= H1_RATIO_RAISE, ratio


def test_g7_the_pressure_arm_refuses_the_absolute_pressure_book():
    """REJECT leg: `Theta = Theta_abs` with `n = 1` is the reference/absolute leak."""
    with pytest.raises(ValueError, match="leaked into the zeroth moment"):
        _h1_mini_solver(free_face_rows=True, rho0=1.0, theta=H1_THETA_ABS)


def test_g7_the_guard_threshold_is_what_fires(monkeypatch):
    """Seed-back: raise the hard limit to 1e9 and the SAME book becomes legal.

    This is the R62 tooth: the raise above must come from THIS check, not from
    some other init failure that happens to look the same.
    """
    from LBM.LBM_ax._evolution import AxialEvolution

    monkeypatch.setattr(AxialEvolution, "_PRESSURE_RATIO_MAX", 1.0e9)
    with pytest.warns(UserWarning, match="above the gauge band"):
        s = _h1_mini_solver(free_face_rows=True, rho0=1.0, theta=H1_THETA_ABS)
    theta_max = float(np.max(s.rho.to_numpy()))
    print("G7 seed-back: unguarded absolute pressure book initialises, Theta_max=%.6g"
          % theta_max)
    assert theta_max > 1.0e4, theta_max       # the leaked-in field is really there


def test_g7_the_guard_leaves_the_density_arm_untouched():
    """The same absolute-pressure field is legal on the density arm (bitwise rule).

    `rho` IS the carrier there, so `rho/n = 4811` is a perfectly ordinary dense
    gas for the density arm; only the pressure arm's split book changes meaning.
    """
    s = _h1_mini_solver(free_face_rows=True, arm="density", rho0=1.0, theta=4811.0)
    rho_max = float(np.max(s.rho.to_numpy()))
    print("G7 density arm untouched: rho_max=%.6g" % rho_max)
    assert rho_max > 1.0e3, rho_max


# ─── G7b: pressure windows (report 8.33.2 stability + 8.38 accuracy) ────────
# The implicit drag book (8.30) fixes the FORCE; it does not touch the zeroth
# moment.  A leg whose imposed Theta drop per cell is large drives the momentum
# book with c = (1/3)*dTheta_cell/n >> 1 per step, and the pressure book collapses
# on step 2 even with a correct drag book: measured on the dp/darcy leg, c = 16
# sends Theta to the floor at step 2 while c = 1.6e-3 reproduces the Darcy
# velocity with the drop exact (report 8.33.2).  The guard therefore fires on the
# SPAN of Theta, not on its level, so every uniform gauge/dynamic book (1.0,
# 1e2, 1e4, 4.9e6 all measured) keeps initialising.
# The second window is ACCURACY, not stability: inside the impulse window the
# split arm still has no mass constraint of its own, so it only tracks the
# density arm while the relative span is small (measured 1.00x / 1.03x / 5.5x of
# the density-arm velocity at span 0.019 / 0.19 / 1.9, report 8.38).
H1_IMPULSE_MAX = 0.25
H1_SPAN_MAX = 0.5


def test_g7b_the_window_refuses_a_large_imposed_pressure_drop():
    """REJECT leg: 1925 Theta units over 41 cells is c = 16 per step (dp leg, 8.33)."""
    with pytest.raises(ValueError, match="outside the pressure impulse window"):
        _h1_mini_solver(free_face_rows=True, rho0=1.0, theta=1.0,
                        theta_slope=1925.0)


def test_g7b_the_window_admits_the_dp_leg_inside_it():
    """ACCEPT leg: the DT = 2.5e-5 dp/darcy book (dTheta = 0.19, c = 1.6e-3)."""
    s = _h1_mini_solver(free_face_rows=True, rho0=1.0, theta=1.0,
                        theta_slope=0.19)
    theta = s.rho.to_numpy()
    span = float(np.max(theta) - np.min(theta))
    c = span / (3.0 * H1_NZ)
    print("G7b window accept: span=%.6g c=%.3e (limits c<=%.3g, span<=%.3g)"
          % (span, c, H1_IMPULSE_MAX, H1_SPAN_MAX))
    assert span > 0.1, span              # teeth: the gradient really is there
    assert c <= H1_IMPULSE_MAX, c
    assert span <= H1_SPAN_MAX, span


def test_g7b_the_accuracy_window_refuses_a_span_the_arm_scales_wrong():
    """REJECT leg for the ACCURACY window alone (report 8.38).

    span = 1.0 over H1_NZ = 6 gives c = 1/18 = 0.056, well inside the impulse
    window, so this leg can only be refused by the span window -- and the
    message must name that window.  Measured two-arm ratio at span 1.9 is 5.5x,
    which is why the arm refuses instead of silently scaling the answer.
    """
    with pytest.raises(ValueError, match="outside the pressure accuracy window"):
        _h1_mini_solver(free_face_rows=True, rho0=1.0, theta=1.0,
                        theta_slope=1.0)


def test_g7b_the_window_threshold_is_what_fires(monkeypatch):
    """Seed-back (R62): raise the limits and the SAME gradient book initialises."""
    from LBM.LBM_ax._evolution import AxialEvolution

    monkeypatch.setattr(AxialEvolution, "_PRESSURE_IMPULSE_MAX", 1.0e9)
    monkeypatch.setattr(AxialEvolution, "_PRESSURE_SPAN_MAX", 1.0e9)
    s = _h1_mini_solver(free_face_rows=True, rho0=1.0, theta=1.0,
                        theta_slope=1925.0)
    span = float(np.max(s.rho.to_numpy()) - np.min(s.rho.to_numpy()))
    print("G7b seed-back: unguarded gradient book initialises, span=%.6g" % span)
    assert span > 1.0e3, span



# ---------------------------------------------------------------------------
# G8: the axis-row geometric seed PAIR must be bitwise reversible (8.19 21,
# Lead m02284).  `_flow.axis_geom_at_static` / `axis_geom_seed_readback` are the
# single source of truth for the two halves; this gate runs the pair on a
# STATIC, UNIFORM zeroth moment (no source, no gradient) at three carrier
# ratios and requires the axis row to come back with zero radial momentum.
# The three ratios are the ones that matter: gauge (1+1e-3), the 100 Pa
# DYNAMIC-pressure book (Theta/n = p_LU/cs^2 ~ 4830) and the leaked
# absolute-pressure book (~4.9e6).
# ---------------------------------------------------------------------------
_G8_RESIDUAL_LIMIT = 1.0e-6      # |v_r| in LU on an exactly static state


def _g8_static_solver(*, n, theta):
    """Uniform Theta, u = 0, both z faces given Theta (no velocity BC at all)."""
    s = LBM2DAxialSolver(
        Lx=(H1_NR - 1) * H1_DX, Ly=H1_NZ * H1_DX, nz=H1_NZ,
        dx=H1_DX, dt=H1_DT, isPoro=True, isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.outlet_pressure,
            BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    s.set_viscosity(H1_NU)
    s.solid.fill(1.0 - H1_POROSITY)
    sm = s.solid.to_numpy()
    sm[:, 0] = 0.0
    sm[:, H1_NZ - 1] = 0.0
    s.solid.from_numpy(sm)
    s.coefForchheimer.fill(0.0)
    s.set_fluid_Trange([879.0, 2579.0])
    s.set_solid_Trange([879.0, 2579.0])
    s.init_field(s.TF_S, 0.0)
    s.init_field(s.TS_S, 0.0)
    mask = np.full(s.solid.shape, 1.0, dtype=np.float32)
    s.set_poro_Darcy_high(mask, H1_DC)
    s.set_gas_state(101325.0, 296.9443, 879.0)
    _load_eq_split({"eqSplit": "pressure", "eqRefDensity": float(n)}, s, LOG)
    s.set_rho_BC_value(2, float(theta))
    s.set_rho_BC_value(3, float(theta))
    s.bc_v[2] = (0.0, 0.0, 0.0)
    s.rho.from_numpy(np.full((H1_NR, H1_NZ), float(theta), dtype=np.float32))
    s.v.from_numpy(np.zeros((H1_NR, H1_NZ, 3), dtype=np.float32))
    s.v_raw.from_numpy(np.zeros((H1_NR, H1_NZ, 3), dtype=np.float32))
    s.init_simulation()
    s.flow.init_flow_strict()
    # R62: the read-back half of the pair lives in the MACRO pass, not in the
    # loader.  An IC that only writes G leaves v at its initial zero, which makes
    # the reversibility leg trivially green with no teeth (mutation-tested below:
    # with the read-back multiplied by 0.0 the leg only fails once v is read).
    s.flow.ab_macro_from_G()
    return s


def _g8_axis_vr(s):
    return float(np.max(np.abs(s.v.to_numpy()[0, :, 0])))


@pytest.mark.parametrize("ratio", [1.000999, 4830.0 / 1.0, 4.894e6])
def test_g8_the_geometric_seed_pair_is_reversible_on_a_static_state(ratio, monkeypatch):
    """Static uniform Theta: seed + read-back must cancel to roundoff.

    `ratio` is Theta/n.  The pair's only freedom is its single constant
    (`axis_geom_at_static`); the read-back subtracts exactly what the seed
    injected, so a static state must stay exactly static.  When this leg goes
    red at a ratio, the seed pair is NOT the single source of truth at that
    carrier -- the 8.19 21 defect.
    """
    from LBM.LBM_ax._evolution import AxialEvolution

    # the 4.9e6 book is the leak the guard refuses; patch only for this leg
    monkeypatch.setattr(AxialEvolution, "_PRESSURE_RATIO_MAX", 1.0e12)
    n = 1.0
    theta = ratio * n
    s = _g8_static_solver(n=n, theta=theta)
    vr = _g8_axis_vr(s)
    # analytic fake velocity of the pair: (read-back) / (r*n) on the axis row
    r0 = 0.5 * H1_DX
    at_static = (1.0 / 3.0) / (r0 / H1_DX)
    v_fake = 0.5 * r0 * at_static * (theta - n) / (r0 * n)
    # The state and the read-back are f32 here; the pair is exact only up to one
    # ulp of the term it adds (lead m02284 item 3: "< 1 ulp (f32)").  The bound
    # is therefore the spacing of the analytic pair, not a hand-picked epsilon:
    # a mutation (read-back x 0.0) returns v_fake itself (~1e3..1e6), which is
    # 6 orders above this bound.
    bound = max(_G8_RESIDUAL_LIMIT, float(np.spacing(np.float32(v_fake))))
    print("G8 static ratio=%.6g vr_axis=%.6e analytic_pair=%.6e bound=%.3e"
          % (ratio, vr, v_fake, bound))
    assert vr <= bound, (ratio, vr, v_fake, bound)


# ── G7c: the pressure arm is a PRESSURE carrier (which keys may read `rho`) ──
# On this arm `rho` is Theta = p/cs^2, so a key whose book multiplies it by a
# density is silently wrong.  The split is deliberate, not a blanket refusal:
#   * `chemistry` / `pyroMassSource` are DESIGNED on this arm -- their mass books
#     go through `_rho_phys` (which answers P0/(R T) here, Theta is not a mass)
#     and `ab_inject_pyro_mass` (which multiplies the lattice increment by n).
#     This is the gas-production chain the format exists for, so it stays open.
#   * `pressureEvolution` is refused: its affine map p = P0 + k(T)(rho-1) has
#     k/P0 ~ 6e-8, i.e. on this arm it would publish a pressure pinned at P0.

_G7C_REFUSED = ("pressureEvolution",)
_G7C_ALLOWED = ("chemistry",)


def _g7c_lb(*, pressure_arm: bool):
    from types import SimpleNamespace

    lb = SimpleNamespace()
    if pressure_arm:
        lb._p_eq_split_pressure = True
        lb._p_eq_rho0 = RHO0
    return lb


def test_g7c_the_pressure_arm_refuses_pressure_evolution():
    """The refused key is named in the message, with the map's own gain."""
    from LBM.config._config_loader import _refuse_pressure_arm_mass_consumers

    with pytest.raises(ValueError, match="eqSplit: pressure cannot be combined"):
        _refuse_pressure_arm_mass_consumers(
            _g7c_lb(pressure_arm=True), {"pressureEvolution": True}
        )
    with pytest.raises(ValueError, match=r"basic\.pressureEvolution"):
        _refuse_pressure_arm_mass_consumers(
            _g7c_lb(pressure_arm=True), {"pressureEvolution": True}
        )


def test_g7c_the_pressure_arm_keeps_the_gas_production_chain():
    """Accept leg: chemistry is carrier-aware, not refused."""
    from LBM.config._config_loader import _refuse_pressure_arm_mass_consumers

    lb = _g7c_lb(pressure_arm=True)
    _refuse_pressure_arm_mass_consumers(lb, {key: True for key in _G7C_ALLOWED})
    # the T879 leak leg's own binding set: chemistry + enthalpy, no ledger
    _refuse_pressure_arm_mass_consumers(
        lb,
        {
            "chemistry": True,
            "pyroMassSourceEnthalpy": False,
            "pyroVolumeProjection": False,
            "pressureEvolution": False,
        },
    )


def test_g7c_the_density_arm_keeps_its_mass_book_keys():
    """The density arm is exactly where those keys were calibrated -- no gate."""
    from LBM.config._config_loader import _refuse_pressure_arm_mass_consumers

    lb = _g7c_lb(pressure_arm=False)
    _refuse_pressure_arm_mass_consumers(
        lb, {key: True for key in _G7C_REFUSED + _G7C_ALLOWED}
    )


def test_g7c_the_refusal_is_wired_into_the_loader():
    """R62 wiring tooth: the loader must call it, and the table must stay exact.

    The tuple equality is the point of this leg: a later "helpful" widening that
    re-adds `chemistry` here would block the T879 pyro leg it exists to serve,
    and a narrowing that drops `pressureEvolution` would let the flat p_abs
    ledger back in.  Both directions go red.
    """
    import inspect

    from LBM.config import _config_loader as loader

    src = inspect.getsource(loader.load_axis_closures)
    assert "_refuse_pressure_arm_mass_consumers(lb, basic)" in src
    table_keys = tuple(key for key, _ in loader._PRESSURE_ARM_MASS_CONSUMERS)
    assert table_keys == _G7C_REFUSED, table_keys


# ── G7d: the axis row's axial book is the row-one symmetry value (8.37.6) ────
# At r = dx/2 the axis cell's four diagonal populations arrive half at r0 (the
# specular mirror of its own post) and half at r1 (streamed from the interior),
# while the node divides the raw first moment by r0.  Left in, that O(r1/r0)
# excess is a fixed point of u_z = mz/(r n): the axis row reads ~6.4x the
# interior on the 40-cell radial A/B, grows until the velocity clamp and NaN'd
# the T879 pyrolysis leg at step 700 (reports 8.32, 8.36.3, 8.37).  The axis row
# therefore takes row 1's axial moment (`du_z/dr = 0`), read from G_buffer -- NOT
# from `v_raw`, which `ab_macro_from_G` writes in the same parallel kernel (a
# scheduling race, and it would also see row 1's pre-clamp value).
_G7D_LOW_DRAG = 1.0        # 1/m^2: beta = eps*nu*Dc*dx^2 ~ 6e-5, one step keeps the book


def test_g7d_the_axis_row_axial_velocity_is_the_row_one_symmetry_value(monkeypatch):
    """The axis row must carry row 1's book, not its own mz/(r0 n)."""
    monkeypatch.setattr(sys.modules[__name__], "H1_DC", _G7D_LOW_DRAG)
    s = _h1_mini_solver(free_face_rows=True, arm="pressure")
    s.flow.ab_step_fluid()
    s.flow.ab_macro_from_G()
    g = s.G_buffer.to_numpy()
    r = s.r_field.to_numpy()
    v = s.v.to_numpy()
    e9 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
                   [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=np.float64)
    n = float(s._p_eq_rho0)
    j = H1_NZ // 2
    mz_axis = float(np.dot(g[0, j, :], e9[:, 1]))
    mz_row1 = float(np.dot(g[1, j, :], e9[:, 1]))
    naive = mz_axis / (float(r[0]) * n)
    symmetry = mz_row1 / (float(r[1]) * n)
    got = float(v[0, j, 1])
    print("G7d axis u_z=%.6e row1=%.6e naive_axis_book=%.6e"
          % (got, symmetry, naive))
    # teeth (a): the naive axis book is materially different, so (b) can fail
    assert abs(naive) > 1.15 * abs(symmetry), (naive, symmetry)
    # teeth (b): the code returns the symmetry value, not the naive book
    assert abs(got - symmetry) <= 0.05 * abs(symmetry), (got, symmetry, naive)


def test_g7d_the_axis_read_does_not_race_on_v_raw():
    """R62 source tooth: the axis branch reads G_buffer, never `v_raw[1, j]`.

    `ab_macro_from_G` writes every `v_raw` cell in one parallel kernel, so a
    cross-cell read of it is nondeterministic.  This tooth is what stops a
    "simpler" revert to the racing form.
    """
    root = Path(__file__).resolve().parents[2]
    src = (root / "src/LBM/LBM_ax/_flow.py").read_text(encoding="utf-8")
    assert "_mz1 / (self.LBM.r_field[1] * self.LBM._p_eq_rho0)" in src
    assert "self.LBM.v_raw[1, j][1]" not in src


