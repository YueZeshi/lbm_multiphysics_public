"""test_static_audit_fixes2.py — 第三批静态审计修复回归（S5/S6/S7/S18/S19）。

S 系列跨模式语义批量：delay 三模式统一（S5）、SLBM rhos 更新（S6）、
SLBM 粘度单位（S7）、AA inert 不计入 rhos（S18）、DERIVED 固体导热
除零防护（S19）。关键安全性质：**delay=0 时逐位等价**（全部生产配置
delay=0）——各测试同时验证 delay=0 腿不受扰动。

slow 标记：求解器构建 + step JIT。
"""

import numpy as np
import pytest

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import (
    BC_FLOW,
    COLLISION_MODEL,
    STREAMING_MODEL,
    VISCOSITY_MODEL,
)


def _logger():
    import logging

    return logging.getLogger("test_audit3")


def _periodic(s):
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)


# ── S5：delay 门（AB 订源层） ─────────────────────────────────────────────

def _make_ab_exchange_solver(name, dx=1e-3, dt=1e-4):
    s = LBM3DSolver(
        float(0.006), float(0.004), float(0.004), dx, dt, name,
        isThermal=True, isChemical=False, isPoro=True,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    # AGENTS Temperature Init Order：S 必须在 init_simulation 之前填
    # （否则 g_comp 从 0 重建 → 温度坍缩到下限）
    s.solid.fill(0.5)  # 多孔混合格（0<solid<1 → 换热订源门内）
    s.TS.exchangeCoef.fill(1000.0)
    s.TS.exchangeSurface.fill(100.0)
    s.rhos.fill(630.0)  # 物理固相密度（不设 → tol 防护让 dS 爆到钳制区）
    s.set_solid_capacity(1500.0)
    s.set_fluid_capacity(1000.0)
    s.TF.S.fill((873.0 - 300.0) / 1000.0)
    s.TS.S.fill((305.0 - 300.0) / 1000.0)
    s.init_simulation()
    _periodic(s)
    return s


@pytest.mark.slow
def test_s5_delay_blocks_exchange_until_due():
    """TF/TS delay 未到 → 换热订源为零（TS 不被加热）；delay=0 正常加热。"""
    s_on = _make_ab_exchange_solver("s5_delay0")
    s_off = _make_ab_exchange_solver("s5_delayinf")
    s_off.set_TF_delay(1.0e9)
    s_off.set_TS_delay(1.0e9)
    ts0 = s_off.TS.S.to_numpy().copy()
    for _ in range(60):
        s_on.step()
        s_off.step()
    # delay=0：TS 被换热加热（均匀场只有换热通道）
    assert s_on.TS.S.to_numpy().mean() > ts0.mean() + 1e-5
    # delay 未到：TS 逐位保持初值（均匀场 + 零源 → 输运无操作）
    np.testing.assert_array_equal(s_off.TS.S.to_numpy(), ts0)


# ── S7：SLBM 粘度单位按模型换算 ───────────────────────────────────────────

def _make_slbm(name, dx=1e-3, dt=1e-4):
    s = LBM3DSolver(
        float(0.004), float(0.004), float(0.004), dx, dt, name,
        isThermal=False, isChemical=False,
        streaming_model=STREAMING_MODEL.SLBM, collision_model=COLLISION_MODEL.BGK,
    )
    s.init_simulation()
    _periodic(s)
    return s


@pytest.mark.slow
def test_s7_slbm_nu_converts_physical_to_lu():
    """NONE 模型 visco 存物理值 → 同步时必须 ×dt/dx²（原直拷差 dt/dx² 倍）。"""
    s = _make_slbm("s7_nu")
    s.step()
    expected = s.visco[None] * s.dt / s.dx**2
    assert s.slbm._slbm_nu[None] == pytest.approx(expected, rel=1e-6)
    assert s.slbm._slbm_nu[None] == pytest.approx(1e-3, rel=1e-6)  # 1e-5·1e-4/1e-6


@pytest.mark.slow
def test_s7_slbm_rejects_sutherland():
    """Sutherland 需逐格 nu，标量 _slbm_nu 无法表示 → 显式拒绝。"""
    s = _make_slbm("s7_suth")
    s.viscosity_model = VISCOSITY_MODEL.SUTHERLAND
    with pytest.raises(NotImplementedError, match="NONE | CONSTANT"):
        s.step()


# ── S6/S18：rhos = ΣFIX（SLBM 更新 / AA 不加 inert） ──────────────────────

def _seed_wood(s, value):
    for sp in s.species:
        if sp.fix:
            sp.S.fill(value)
            return sp
    raise AssertionError("no FIX species in fixture")


def _make_slbm_chem(name):
    s = LBM3DSolver(
        4.0, 4.0, 4.0, 1.0, 1.0, name,
        isThermal=True, isChemical=True, isPoro=True,
        streaming_model=STREAMING_MODEL.SLBM, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=0.028)
    s.set_inert_specie("N2")
    s.init_simulation()
    _periodic(s)
    return s


@pytest.mark.slow
def test_s6_slbm_rhos_tracks_fix_sum():
    """SLBM rhos 必须随 FIX S 更新（原从不写 → 换热分母停留初值）。"""
    s = _make_slbm_chem("s6_rhos")
    _seed_wood(s, 600.0)
    s.step()
    assert s.rhos.to_numpy().mean() == pytest.approx(600.0, rel=1e-5)


def _make_aa_chem(name):
    s = LBM3DSolver(
        4.0, 4.0, 4.0, 1.0, 1.0, name,
        isThermal=True, isChemical=True, isPoro=True,
        streaming_model=STREAMING_MODEL.AA, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=0.028)
    s.set_inert_specie("N2")
    s.init_simulation()
    _periodic(s)
    s.init_kernel()
    return s


@pytest.mark.slow
def test_s18_aa_rhos_excludes_inert():
    """AA rhos = ΣFIX（不含 inert N2≈1）—— 重订后的 += 残留移除。"""
    s = _make_aa_chem("s18_rhos")
    _seed_wood(s, 600.0)
    s.step()
    rhos = s.rhos.to_numpy()
    assert rhos.mean() == pytest.approx(600.0, rel=1e-3)
    assert rhos.max() < 601.0  # 不含 inert 的 +1


# ── S19：DERIVED 固体导热 rhos=0 防护 ────────────────────────────────────

@pytest.mark.slow
def test_s19_solid_diff_finite_at_zero_rhos():
    """rhos=0 时 DERIVED 导热此前 D=inf → ω=0 静默冻结；现在有限。"""
    s = LBM3DSolver(
        float(0.003), float(0.003), float(0.003), 1e-3, 1e-5, "s19_rhos",
        isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_Trange([300.0, 1300.0])
    s.set_solid_Trange([300.0, 1300.0])
    s.rhos.fill(0.0)
    s.solid.fill(0.5)
    s.TS.S.fill(0.5)
    s.TF.S.fill(0.5)
    s.init_simulation()
    s.init_kernel()
    s.step()
    assert np.isfinite(s.TS.S.to_numpy()).all()


# ── S3：SLBM 流场影子缓冲——方向对称性 ────────────────────────────────────

@pytest.mark.slow
def test_s3_slbm_density_perturbation_stays_symmetric():
    """单遍原位拉取在 CPU x-序调度下方向不对称（+x 拉新值）；快照后
    中心扰动应保持逐位左右对称。"""
    s = LBM3DSolver(
        0.008, 0.006, 0.006, 1e-3, 1e-4, "s3_sym",
        isThermal=False, isChemical=False,
        streaming_model=STREAMING_MODEL.SLBM, collision_model=COLLISION_MODEL.BGK,
    )
    s.init_simulation()
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    # 中心高斯密度扰动（x 方向镜像布置），v=0
    rho = np.ones((s.nx, s.ny, s.nz), dtype=np.float64)
    x = np.arange(s.nx)
    # 扰动中心必须在镜像轴 (nx-1)/2 上（rho[::-1] 映射 x → nx-1-x）
    pert = 0.05 * np.exp(-0.5 * ((x - (s.nx - 1) / 2) / 1.0) ** 2)
    rho += pert[:, None, None]
    s.rho.from_numpy(rho.astype(np.float32))
    for _ in range(10):
        s.step()
    rho_now = s.rho.to_numpy().astype(np.float64)
    mirrored = rho_now[::-1, :, :]
    # 对称轴 = nx/2（网格偶数 → 扰动关于 nx/2 对称）
    asym = np.abs(rho_now - mirrored).max()
    assert asym < 1e-5, f"density field lost mirror symmetry: max|Δ|={asym:.3e}"
