"""test_thermal_diffusivity_models.py — A3 regression: the configured thermal
diffusivity must actually drive TF/TS diffusion (2D/3D × CONSTANT/PRANDTL/DERIVED).

Regression for the cross-format audit finding §3.1
: TemperatureFluid/TemperatureSolid
resolved ``diff_coefficient`` to ScalarField's base implementation returning the
hardcoded ``_D_phys=3e-5``, so every configured ``thermalProperties`` value was
silently ignored and TF/TS always diffused at the default (gas diffusion 3~30×
too slow, solid diffusion 88× too fast in the Park thick-particle case).

The mixin-first MRO fix — ``TemperatureFluid(ThermalFluidMixin, ScalarField)`` —
makes the model-aware ``fluid_diff_coefficient`` / ``solid_diff_coefficient``
win over the base.  Two guard layers:

1. Pure-Python MRO assertions (no JIT): the fix IS the class ordering;
2. Kernel samples of ``diff_coefficient`` (JIT): the resolved value must match
   the model formula and must NOT equal the shadowed ``_D_phys`` value.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import THERMAL_DIFF_MODEL

pytestmark = pytest.mark.scalar

# Hardcoded base diffusivity (m²/s) that used to shadow every configuration.
_DEFAULT_D = 3e-5


# ═══════════════════════════════════════════════════════════════════
# Pure-Python MRO guards — no JIT, run in the default suite
# ═══════════════════════════════════════════════════════════════════

def test_2d_temperature_mro_mixin_first():
    """TemperatureFluid/Solid must resolve diff_coefficient to the mixin."""
    from LBM.common._thermal_base import ThermalFluidMixin, ThermalSolidMixin
    from LBM.LBM2D._scalarField import ScalarField
    from LBM.LBM2D._thermal import TemperatureFluid, TemperatureSolid

    assert TemperatureFluid.__mro__[1] is ThermalFluidMixin
    assert TemperatureFluid.__mro__[2] is ScalarField
    assert TemperatureSolid.__mro__[1] is ThermalSolidMixin
    assert TemperatureSolid.__mro__[2] is ScalarField
    # The resolved implementation must be the model-aware wrapper, NOT the
    # ScalarField base returning _D_phys * dt/dx².
    assert TemperatureFluid.diff_coefficient is ThermalFluidMixin.diff_coefficient
    assert TemperatureSolid.diff_coefficient is ThermalSolidMixin.diff_coefficient


def test_3d_temperature_mro_mixin_first():
    """3D mirrors the 2D mixin-first ordering."""
    from LBM.common._thermal_base import ThermalFluidMixin, ThermalSolidMixin
    from LBM.LBM3D._scalarField import ScalarField
    from LBM.LBM3D._thermal import TemperatureFluid, TemperatureSolid

    assert TemperatureFluid.__mro__[1] is ThermalFluidMixin
    assert TemperatureFluid.__mro__[2] is ScalarField
    assert TemperatureSolid.__mro__[1] is ThermalSolidMixin
    assert TemperatureSolid.__mro__[2] is ScalarField
    assert TemperatureFluid.diff_coefficient is ThermalFluidMixin.diff_coefficient
    assert TemperatureSolid.diff_coefficient is ThermalSolidMixin.diff_coefficient


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def _make_2d(name: str):
    return LBM2DSolver(
        X=0.12, Y=0.12, Z=0.001, dx=0.01, dt=0.001,
        name=name, isThermal=True,
    )


def _make_3d(name: str):
    return LBM3DSolver(
        X=0.06, Y=0.06, Z=0.06, dx=0.01, dt=0.001,
        name=name, isThermal=True,
    )


# ═══════════════════════════════════════════════════════════════════
# 2D JIT tests (closure kernels — module-level template args are not
# supported by Taichi 1.7.4, so each test defines its own tiny kernel)
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_2d_constant_diffusivity_applied():
    """CONSTANT: the configured D (not the 3e-5 default) must drive diffusion."""
    s = _make_2d("a3_2d_const")
    d_phys = 2.0e-4
    s.TF.thermal_diff_model = THERMAL_DIFF_MODEL.CONSTANT
    s.TF.thermal_diff = d_phys
    s.TS.thermal_diff_model = THERMAL_DIFF_MODEL.CONSTANT
    s.TS.thermal_diff = d_phys

    out = ti.field(float, shape=())

    @ti.kernel
    def sample_tf():
        out[None] = s.TF.diff_coefficient(ti.Vector([5, 5, 0]))

    @ti.kernel
    def sample_ts():
        out[None] = s.TS.diff_coefficient(ti.Vector([5, 5, 0]))

    sample_tf()
    tf_d = float(out[None])
    sample_ts()
    ts_d = float(out[None])

    scale = s.dt / s.dx**2
    assert tf_d == pytest.approx(d_phys * scale, rel=1e-6)
    assert ts_d == pytest.approx(d_phys * scale, rel=1e-6)
    # Regression guard: must NOT be the shadowed _D_phys default.
    assert tf_d != pytest.approx(_DEFAULT_D * scale, rel=1e-3)
    assert ts_d != pytest.approx(_DEFAULT_D * scale, rel=1e-3)


@pytest.mark.slow
def test_2d_prandtl_diffusivity():
    """PRANDTL: D = nu/Pr — the configured constant D must be ignored."""
    s = _make_2d("a3_2d_pr")
    s.visco[None] = 1.0e-4
    s.TF.thermal_diff_model = THERMAL_DIFF_MODEL.PRANDTL
    s.TF.Pr = 0.71

    out = ti.field(float, shape=())

    @ti.kernel
    def sample_tf():
        out[None] = s.TF.diff_coefficient(ti.Vector([5, 5, 0]))

    @ti.kernel
    def sample_nu():
        out[None] = s.kinetic_viscosity(ti.Vector([5, 5, 0]))

    sample_tf()
    tf_d = float(out[None])
    sample_nu()
    nu = float(out[None])

    assert nu > 0.0
    assert tf_d == pytest.approx(nu / 0.71, rel=1e-6)
    assert tf_d != pytest.approx(_DEFAULT_D * s.dt / s.dx**2, rel=1e-3)


@pytest.mark.slow
def test_2d_derived_diffusivity():
    """DERIVED: D = kappa/(rho·cp)·dt/dx² (fluid), kappa/(rhos_ref·cp)·dt/dx² (solid).

    固体腿的分母是冻结表观密度 rhos_ref（t=0 的 rhos， 口径定案，
    与 LBM_ax/_step_sources.py::_solid_diffusivity 对齐）。本腿填
    rhos_ref=1.0（非多孔固体，rhos_ref = rhos = 1.0），期望值与口径修复前
    一致；多孔固体（0<solid<1）的冻结表观腿由
    test_2d_derived_frozen_apparent_density 专测。
    """
    s = _make_2d("a3_2d_der")
    s.rho.fill(1.0)
    s.rhos.fill(1.0)
    s.rhos_ref.fill(1.0)  # 冻结表观密度 = rhos（非多孔）
    s.solid.fill(1.0)
    s.TF.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED
    s.TS.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED

    out = ti.field(float, shape=())

    @ti.kernel
    def sample_tf():
        out[None] = s.TF.diff_coefficient(ti.Vector([5, 5, 0]))

    @ti.kernel
    def sample_ts():
        out[None] = s.TS.diff_coefficient(ti.Vector([5, 5, 0]))

    sample_tf()
    tf_d = float(out[None])
    sample_ts()
    ts_d = float(out[None])

    scale = s.dt / s.dx**2
    # Defaults: fluid cond=0.1, cm=1000; solid cond=0.2, cm=1000.
    assert tf_d == pytest.approx(0.1 / 1.0 / 1000.0 * scale, rel=1e-6)
    assert ts_d == pytest.approx(0.2 / 1.0 / 1000.0 * scale, rel=1e-6)
    assert tf_d != pytest.approx(_DEFAULT_D * scale, rel=1e-3)
    assert ts_d != pytest.approx(_DEFAULT_D * scale, rel=1e-3)


@pytest.mark.slow
def test_2d_derived_frozen_apparent_density():
    """DERIVED 多孔固体腿（ 口径定案的活性门）.

    α = k/(ρ_app,ref·cp)：配置的 conductivity 是体相有效导热（Zuk Table 6 /
    OF 配对语义），分母取 t=0 表观密度 rhos_ref（set_porous_solid 冻结）。
    两个有牙负控：
    ① 冻结后 rhos 烧掉 80%（FIX 存量下降，879 K 腿实测 630→95.3），D 必须
       不动——瞬时分母会把 α 抬高 6.6×、颗粒提前变"热薄"；
    ② 改 solid，D 必须不动——矩阵密度分母（rhos/solid）已退役的负控。
    公式与实证推导见 LBM_ax/_step_sources.py::_solid_diffusivity。
    """
    s = _make_2d("a3_2d_der_frozen")
    # set_porous_solid 是 rhos_ref 的真实播种路径：ε=0.4、rhos_app=630
    s.set_porous_solid(
        np.ones((s.nx, s.ny, s.nz), dtype=np.float32), 0.4, 630.0
    )
    assert float(s.rhos_ref.to_numpy()[5, 5, 0]) == pytest.approx(630.0, rel=1e-6), (
        "rhos_ref must be seeded from the t=0 apparent density")
    s.TS.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED

    out = ti.field(float, shape=())

    @ti.kernel
    def sample_ts():
        out[None] = s.TS.diff_coefficient(ti.Vector([5, 5, 0]))

    scale = s.dt / s.dx**2
    cp = 1000.0  # ThermalSolidMixin default cm
    cond = 0.2  # ThermalSolidMixin default cond

    sample_ts()
    d_frozen = float(out[None])
    assert d_frozen == pytest.approx(cond / 630.0 / cp * scale, rel=1e-6)
    # 有牙负控①：冻结后 rhos 630→95.3（燃烧烧穿），D 必须不动
    s.rhos.fill(95.3)
    sample_ts()
    d_burn = float(out[None])
    assert d_burn == pytest.approx(d_frozen, rel=1e-6), (
        f"alpha followed the burn-out instead of the frozen reference "
        f"density: {d_frozen:.3e} -> {d_burn:.3e}")
    # 可分辨性：若误用瞬时分母，rhos=95.3 腿会大 630/95.3 倍
    assert d_burn != pytest.approx(cond / 95.3 / cp * scale, rel=1e-3)
    # 有牙负控②：solid 0.6→0.3，D 必须不动（矩阵密度口径已退役）
    s.solid.fill(0.3)
    sample_ts()
    d_solid = float(out[None])
    assert d_solid == pytest.approx(d_frozen, rel=1e-6)
    # 可分辨性：若误用矩阵密度，solid=0.3 腿会大 2 倍
    assert d_solid != pytest.approx(cond / (630.0 / 0.3) / cp * scale, rel=1e-3)


# ═══════════════════════════════════════════════════════════════════
# 3D JIT tests
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_3d_constant_diffusivity_applied():
    """3D CONSTANT: configured D must drive TF/TS diffusion."""
    s = _make_3d("a3_3d_const")
    d_phys = 5.0e-4
    s.TF.thermal_diff_model = THERMAL_DIFF_MODEL.CONSTANT
    s.TF.thermal_diff = d_phys
    s.TS.thermal_diff_model = THERMAL_DIFF_MODEL.CONSTANT
    s.TS.thermal_diff = d_phys

    out = ti.field(float, shape=())

    @ti.kernel
    def sample_tf():
        out[None] = s.TF.diff_coefficient(ti.Vector([3, 3, 3]))

    @ti.kernel
    def sample_ts():
        out[None] = s.TS.diff_coefficient(ti.Vector([3, 3, 3]))

    sample_tf()
    tf_d = float(out[None])
    sample_ts()
    ts_d = float(out[None])

    scale = s.dt / s.dx**2
    assert tf_d == pytest.approx(d_phys * scale, rel=1e-6)
    assert ts_d == pytest.approx(d_phys * scale, rel=1e-6)
    assert tf_d != pytest.approx(_DEFAULT_D * scale, rel=1e-3)
    assert ts_d != pytest.approx(_DEFAULT_D * scale, rel=1e-3)


@pytest.mark.slow
def test_3d_derived_diffusivity():
    """3D DERIVED: kappa/(rho·cp) (fluid) and kappa/(rhos_ref·cp) (solid).

    rhos_ref=1.0（非多孔）⇒ 分母 = rhos = 1.0，期望值与口径修复前一致；多孔
    冻结表观腿见 test_3d_derived_frozen_apparent_density。
    """
    s = _make_3d("a3_3d_der")
    s.rho.fill(1.0)
    s.rhos.fill(1.0)
    s.rhos_ref.fill(1.0)  # 冻结表观密度 = rhos（非多孔）
    s.solid.fill(1.0)  # 非多孔固体
    s.TF.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED
    s.TS.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED

    out = ti.field(float, shape=())

    @ti.kernel
    def sample_tf():
        out[None] = s.TF.diff_coefficient(ti.Vector([3, 3, 3]))

    @ti.kernel
    def sample_ts():
        out[None] = s.TS.diff_coefficient(ti.Vector([3, 3, 3]))

    sample_tf()
    tf_d = float(out[None])
    sample_ts()
    ts_d = float(out[None])

    scale = s.dt / s.dx**2
    assert tf_d == pytest.approx(0.1 / 1.0 / 1000.0 * scale, rel=1e-6)
    assert ts_d == pytest.approx(0.2 / 1.0 / 1000.0 * scale, rel=1e-6)
    assert tf_d != pytest.approx(_DEFAULT_D * scale, rel=1e-3)
    assert ts_d != pytest.approx(_DEFAULT_D * scale, rel=1e-3)


@pytest.mark.slow
def test_3d_derived_frozen_apparent_density():
    """3D DERIVED 多孔固体腿（同 2D 版：冻结表观密度 + 双负控）.

    α = k/(ρ_app,ref·cp)；有牙负控：① 冻结后 rhos 烧掉 80%，D 必须不动
    （瞬时分母会把 α 抬高 6.6×）；② 改 solid，D 必须不动（矩阵密度口径
    已退役）。
    """
    s = _make_3d("a3_3d_der_frozen")
    s.set_porous_solid(
        np.ones((s.nx, s.ny, s.nz), dtype=np.float32), 0.4, 630.0
    )
    assert float(s.rhos_ref.to_numpy()[3, 3, 3]) == pytest.approx(630.0, rel=1e-6), (
        "rhos_ref must be seeded from the t=0 apparent density")
    s.TS.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED

    out = ti.field(float, shape=())

    @ti.kernel
    def sample_ts():
        out[None] = s.TS.diff_coefficient(ti.Vector([3, 3, 3]))

    scale = s.dt / s.dx**2
    cp = 1000.0
    cond = 0.2

    sample_ts()
    d_frozen = float(out[None])
    assert d_frozen == pytest.approx(cond / 630.0 / cp * scale, rel=1e-6)
    # 有牙负控①：冻结后 rhos 630→95.3（燃烧烧穿），D 必须不动
    s.rhos.fill(95.3)
    sample_ts()
    d_burn = float(out[None])
    assert d_burn == pytest.approx(d_frozen, rel=1e-6), (
        f"alpha followed the burn-out instead of the frozen reference "
        f"density: {d_frozen:.3e} -> {d_burn:.3e}")
    assert d_burn != pytest.approx(cond / 95.3 / cp * scale, rel=1e-3)
    # 有牙负控②：solid 0.6→0.3，D 必须不动（矩阵密度口径已退役）
    s.solid.fill(0.3)
    sample_ts()
    d_solid = float(out[None])
    assert d_solid == pytest.approx(d_frozen, rel=1e-6)
    assert d_solid != pytest.approx(cond / (630.0 / 0.3) / cp * scale, rel=1e-3)
