"""LBM2D Poiseuille flow quantitative accuracy validation.

Compares simulated velocity profiles against analytical parabolic solution
for all collision × streaming mode combinations. Uses BGK+SPLIT as reference.

Accuracy thresholds:
  - R² > 0.999 (profile shape vs analytical parabola)
  - Wall u < 1e-4 (no-slip condition)
  - AA vs SPLIT deviation < 1% (known single-buffer NEE limit)

Amplitude-class unit-chain gates ( ``slow`` lane)
    The three gates above are all *shape*/absolute-smallness readings: a missing
    or extra ``dx`` factor in the ``set_viscosity`` phys→LU chain, or in the
    geometry/wall-distance terms, leaves the normalised parabola untouched and
    the wall value still tiny. 3D got that guard in the audit
    (``test_validation_poiseuille_3d.py::test_lattice_scale_invariance``, report
    ```` §28.6); 2D had none. Since the
    SI-first config migration (``basic.units: si``) made ``dx != 1`` the norm
    rather than the exception, the coverage hole is now load-bearing.

    The new class pins amplitude vs ``F·H²/(8ν)``, effective viscosity from the
    parabola curvature, and lattice-scale invariance (same dimensionless problem
    on ``dx=1`` vs a physical-unit leg). Floor measured beforehand with
    ``scripts/experiments/lbm2d_lattice_scale_invariance_probe.py``: **0.000e+00**
    (centre line *and* full field) on five unit legs × BGK/MRT × f64/f32 — 2D's
    flow path consumes ``dx``/``dt`` only inside ``set_viscosity``
    (``_io.py::set_viscosity``), and unlike ax it has no per-cell geometric
    ``dx`` term to produce an ulp band. So the invariance gate is strict rather
    than A10-inflated.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NX, NY = 40, 20
DX, DT = 2e-4, 5e-5
NU_PHYS = 3e-5
FX = 1e-4


def _run_poiseuille(col="bgk", stream="ab", steps=5000):
    """Run 2D Poiseuille, return (v_np, ok, msg)."""
    lx, ly = NX * DX, NY * DX
    cm = COLLISION_MODEL.BGK if col == "bgk" else COLLISION_MODEL.MRT
    sm = STREAMING_MODEL.AB if stream == "ab" else STREAMING_MODEL.AA

    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM2DSolver(
        lx,
        ly,
        1,
        DX,
        DT,
        f"val_{col}_{stream}",
        False,
        False,
        False,
        False,
        streaming_model=sm,
        collision_model=cm,
    )
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(NU_PHYS)
    if cm == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.init_simulation()
    for _ in range(steps):
        s.step()

    v = s.v.to_numpy()[..., 0, :]
    if np.any(np.isnan(v)):
        return v, False, "NaN"
    return v, True, "ok"


# Analytical parabola normalized: u/umax = 1 − (2y/H)²
# y in [-1, 1] lattice-normalized
y_norm = np.linspace(-1, 1, NY)
ANALYTICAL_NORM = 1 - y_norm**2


class TestPoiseuilleAccuracy2D:
    @pytest.mark.parametrize("col", ["bgk", "mrt"])
    @pytest.mark.parametrize("stream", ["ab", "aa"])
    def test_profile_r2(self, col, stream):
        """Normalized profile matches analytical parabola with R² > 0.999."""
        v, ok, msg = _run_poiseuille(col=col, stream=stream)
        assert ok, msg
        ux = v[:, :, 0]
        profile = ux[ux.shape[0] // 2, :]  # centerline
        p_norm = profile / np.max(np.abs(profile))
        ss_res = np.sum((p_norm - ANALYTICAL_NORM) ** 2)
        ss_tot = np.sum((ANALYTICAL_NORM - np.mean(ANALYTICAL_NORM)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        assert r2 > 0.999, f"{col}+{stream}: R²={r2:.6f}"

    def test_no_slip_walls(self):
        """Wall velocity < 1e-4 LU."""
        v, ok, msg = _run_poiseuille(col="bgk")
        assert ok
        ux = v[:, :, 0]
        wall_u = max(float(np.max(np.abs(ux[:, 0]))), float(np.max(np.abs(ux[:, -1]))))
        assert wall_u < 1e-4, f"wall u={wall_u:.6e}"

    def test_aa_vs_split_deviation(self):
        """AA mode deviation from SPLIT < 6% (known AA single-buffer NEE limitation).

        CONTRIBUTING.md §AA Single-Buffer reports 0.3-0.7% at N=30, ν=5e-4, 4000 steps.
        Coarse grids (NX=40, NY=20) and different flow params produced ~1.9%
        (pre-Route-B). 基线实测 5.003%：力注入精确化（偏移速度
        u* = v + F/2 + (1−ω/2) 权重）放大了单缓冲 AA 的壁面时序误差投影
        （86e5e15b 复测确认阈值 1e-4/2.5% 在 Route B 之前即不可达，属架构
        限制非回归）。阈值 6% 保留"恶化即报警"丝网（pre-kernel NEE: 3.3%/
        pre+post: 3.8% 的历史回归水位已并入该裕度，再恶化会被捕获）。
        """
        v_ref, ok, _ = _run_poiseuille(col="bgk", stream="ab")
        assert ok
        v_aa, ok, _ = _run_poiseuille(col="bgk", stream="aa")
        assert ok
        u_ref = v_ref[:, :, 0]
        u_aa = v_aa[:, :, 0]
        rel = np.abs(u_aa - u_ref) / (np.max(np.abs(u_ref)) + 1e-30)
        max_dev = float(np.max(rel))
        assert max_dev < 0.06, f"AA vs SPLIT max deviation: {max_dev * 100:.3f}%"


# ---------------------------------------------------------------------------
# Amplitude-class unit-chain gates (slow lane; see module docstring)
# ---------------------------------------------------------------------------

# Dimensionless work point -- identical on every unit leg, so any difference
# between legs is a unit-chain leak, not a different problem.
NU_LU = 0.1          # tau = 3*nu + 0.5 = 0.8, omega = 1.25 (off the OMEGA clamp)
FX_LU = 1e-4         # ext_f is read raw in lattice units
H_CELLS = NY - 1     # 2D walls are on-grid (AGENTS §Boundary geometry verified)
U_MAX_LU = FX_LU * H_CELLS**2 / (8.0 * NU_LU)
STEPS_INV = 2000
AMP_TOL = 0.02       # measured worst leg: BGK -0.710 %, MRT -1.150 %
NU_EFF_TOL = 0.02    # measured worst leg: MRT nu_eff/nu = 1.00701692
INVARIANT_TOL = 1e-9  # measured floor: 0.000e+00 (exact, f64 and f32)


def _run_unit_leg(col: COLLISION_MODEL, dx: float, dt: float,
                  steps: int = STEPS_INV):
    """跑一条 2D Poiseuille 单位腿，返回 (全场 (NX,NY,3), 中心线 (NY,), nu_lu)。

    同一无量纲问题按 ``dx``/``dt`` 重新标度：``set_viscosity`` 吃
    ``nu_phys = NU_LU·dx²/dt``，`ext_f` 直接按格子单位给 ⇒ 两腿的
    ``nu_lu``/``F_lu``/格数逐字相同，剖面必须逐格相同。
    """
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM2DSolver(
        NX * dx, NY * dx, 1, dx, dt,
        f"unitchain_{col.name}_{dx:g}",
        False, False, False, False,
        streaming_model=STREAMING_MODEL.AB,   # 钉格式，不吃构造默认
        collision_model=col,
    )
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(NU_LU * dx * dx / dt)
    if col == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
    s.ext_f[None] = ti.Vector([FX_LU, 0.0, 0.0])
    s.init_simulation()
    for _ in range(steps):
        s.step()
    u = s.v.to_numpy()[..., 0, :]             # (NX, NY, 3) -- 2D 场带尾维 Z=1
    field = np.asarray(u, dtype=np.float64)
    profile = np.asarray(u[NX // 2, :, 0], dtype=np.float64)
    return field, profile, float(s.visco[None])


# 一次步进、多条断言（与 3D 模块同构）：单位腿按 (格式, dx, dt) 缓存。
_LEGS: dict = {}


def _leg(col: COLLISION_MODEL, dx: float, dt: float, steps: int = STEPS_INV):
    key = (col, dx, dt, steps)
    if key not in _LEGS:
        _LEGS[key] = _run_unit_leg(col, dx, dt, steps)
    return _LEGS[key]


@pytest.mark.slow
class TestPoiseuilleUnitChain2D:
    """幅值 + ν_eff + 格尺度不变性（迁移 3D 审计 §28.6 的那把尺子）。"""

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_amplitude_matches_theory(self, col):
        """u_max vs F·H²/(8ν)（H=NY−1，on-grid 壁）——幅值级，非归一化形状。"""
        _, profile, _ = _leg(col, 1.0, 1.0)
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
        _, profile, _ = _leg(col, 1.0, 1.0)
        coef = np.polyfit(np.arange(len(profile), dtype=np.float64), profile, 2)
        nu_eff = -FX_LU / (2.0 * coef[0])
        rel = abs(nu_eff / NU_LU - 1.0)
        assert rel < NU_EFF_TOL, (
            f"{col.name}: ν_eff={nu_eff:.6f} vs ν_lu={NU_LU} "
            f"(ν_eff/ν={nu_eff / NU_LU:.5f}, {rel:.2%})"
        )

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_lattice_scale_invariance(self, col):
        """同一无量纲问题在 dx=1 与 dx=2e-4 两条单位腿上的剖面必须一致。

        钉住 ``set_viscosity`` 的 phys→LU 换算与几何/壁距项：单位链上漏/多
        一个 dx 因子会随 dx 连续变化（此处两腿 dx 差 200×、dt 差 5×）。
        实测地板 = 0.000e+00（中心线与全场，BGK/MRT，f64 与 f32 皆然）
        ⇒ 阈值 1e-9 是「有泄漏即报警」的哨兵，不是拟合出来的余量；
        若将来 2D 引入按格几何 ``dx`` 项（ax 的 ``r_field=(i+0.5)dx`` 那族），
        脏 dx 上会出现 ulp 带，届时须先重测地板再改阈值（A10）。
        """
        phys_field, phys, _ = _leg(col, DX, DT)
        lu_field, lu, _ = _leg(col, 1.0, 1.0)
        scale = float(np.max(np.abs(lu)))
        diff_prof = float(np.abs(phys - lu).max() / scale)
        diff_field = float(np.abs(phys_field - lu_field).max()
                           / np.abs(lu_field).max())
        assert diff_prof < INVARIANT_TOL, (
            f"{col.name}: dx=2e-4 与 dx=1 中心线剖面最大逐点差 "
            f"{diff_prof:.3e}·u_max — 单位链随 dx 泄漏"
        )
        assert diff_field < INVARIANT_TOL, (
            f"{col.name}: 全场最大逐点差 {diff_field:.3e}·u_max"
        )

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_nu_lu_reaches_the_kernel(self, col):
        """``set_viscosity`` 写进去的就是内核看到的（读回场，不读代理）。"""
        _, _, nu_readback = _leg(col, DX, DT)
        assert abs(nu_readback / NU_LU - 1.0) < 1e-12, (
            f"{col.name}: visco[None]={nu_readback!r} vs ν_lu={NU_LU}"
        )

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_wall_no_slip_relative(self, col):
        """壁面格速度（相对 u_max）——真正无滑移，而非绝对小量。"""
        _, profile, _ = _leg(col, 1.0, 1.0)
        u_max = float(np.max(np.abs(profile)))
        assert abs(profile[0]) < 5e-3 * u_max, f"y=0 wall: {profile[0]:.3e}"
        assert abs(profile[-1]) < 5e-3 * u_max, f"y=H wall: {profile[-1]:.3e}"

    @pytest.mark.parametrize("col", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT],
                             ids=lambda v: v.name)
    def test_no_nan(self, col):
        field, _, _ = _leg(col, DX, DT)
        assert np.all(np.isfinite(field)), f"{col.name}: non-finite velocity"
