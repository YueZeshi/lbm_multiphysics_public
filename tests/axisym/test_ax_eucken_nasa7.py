"""Eucken 通道的 Cp 契约：NASA7 系数必须是 **质量基** Cp/Ru（M 单位 kg/mol）。

WHY
---
ax 核里的 NASA7 分支（`_collision.fluid_capacity_model`，`_step_sources` 的
`_fluid_capacity_model` 委派到同一函数）是::

    cp = (a0 + a1*T + ... + a4*T^4) * R

其中 ``R`` 是 `util.constant.R`（8.314441 J/(mol·K)），**没有除摩尔质量**。
OpenFOAM 的 `thermo: janaf` 表给的是摩尔基 Cp/Ru，直接抄进配置会让 cp 虚高
一个摩尔质量的倍数（N2 约 28 倍），Eucken 的 k 与 alpha 随之虚高，而所有有限性
检查全绿——所以契约写在这里、钉在门上：配置 data = 摩尔基系数 ÷ M(kg/mol)。

本门：
  L1 六个工作温度的 cp 与 OF 原始 janaf 系数手算值一致（±0.2%）；
  L2 同样的手算值经 Taichi `fluid_capacity_model` 核（f32）一致（±0.5%）；
  L3 摩尔基陷阱：把 OF 摩尔系数直接喂进同一个核，比值 = M(kg/mol)——
      证明 L1/L2 的数值不是「碰巧」对，而是质量基换算真的生效；
  L4 `set_fluid_capacity_NASA7` 的 accept/raise 成对（Trange 形状、递增、
     2×7 系数）；
  L5 `N2_NASA7` 常量逐系数 = OF janaf 摩尔系数 ÷ 28.0134（出处可追溯）。
"""

import math

import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.LBM_ax._collision import fluid_capacity_model
from LBM.LBM_ax._eucken import N2_NASA7, N2_TRANGE, nasa7_cp_mass
from LBM.util.constant import R
from LBM.util.flag import THERMO_MODEL

# ── OpenFOAM 真值（docs/of/of_reference_case_parameters.yaml，gas/targas/N2
#    三个物种系数完全相同；这里只抄一次，M 用 molWeight=28.0134 g/mol） ──
OF_MOLWEIGHT_G_PER_MOL = 28.0134
M_KG_PER_MOL = OF_MOLWEIGHT_G_PER_MOL / 1000.0
OF_RU = 8.314462618  # OF 的 Ru [J/(mol K)]；仓库 R=8.314441 见 L5
OF_TLOW, OF_TCOMMON, OF_THIGH = 200.0, 1000.0, 5000.0
# janaf 7 系数：前 5 个是 Cp/Ru，后 2 个是 Hf/Ru 与 S/Ru（容量通道只用前 5 个）
OF_LOW_CP = (3.29868, 0.00140824, -3.96322e-06, 5.64152e-09, -2.44486e-12,
             -1020.9, 3.95037)
OF_HIGH_CP = (2.92664, 0.00148798, -5.68476e-07, 1.0097e-10, -6.75335e-15,
              -922.798, 5.98053)

# The six scan temperatures the Lead's arm-B sweep uses, plus 305 K (the
# archived C2 calibration point).
_SCAN_T = (305.0, 633.0, 688.0, 736.0, 783.0, 831.0, 879.0)


def _of_cp_molar_over_ru(T):
    """OF janaf Cp/Ru [-] at T — 独立的第二实现，不复用被测代码。"""
    row = OF_LOW_CP if T < OF_TCOMMON else OF_HIGH_CP
    return sum(a * T ** i for i, a in enumerate(row[:5]))


def _of_cp_mass(T):
    """质量基 cp [J/(kg·K)] = (Cp/Ru) · Ru / M."""
    return _of_cp_molar_over_ru(T) * OF_RU / M_KG_PER_MOL


def _mass_basis_rows():
    """OF janaf 7 系数 ÷ M(kg/mol) ⇒ 配置里的质量基 Cp/Ru 系数。"""
    return [[a / M_KG_PER_MOL for a in OF_LOW_CP],
            [a / M_KG_PER_MOL for a in OF_HIGH_CP]]


def test_L1_mass_basis_cp_matches_the_of_janaf_hand_calc():
    for T in _SCAN_T:
        expected = _of_cp_mass(T)
        got = nasa7_cp_mass(T, N2_TRANGE, N2_NASA7)
        assert got == pytest.approx(expected, rel=2e-3), (
            f"cp({T:g} K): module {got:.3f} vs OF hand calc {expected:.3f} "
            "J/(kg K) — the mass-basis contract broke"
        )


def _cp_in_kernel(s):
    """Read ``fluid_capacity_model`` from inside a Taichi kernel for solver ``s``.

    The probe closes over the solver instance exactly like the live call sites
    (``_step_sources``), so the Python-object argument is resolved at compile
    time and the assertion exercises the wired `ti.static` dispatch rather than
    a Python-level re-implementation.
    """
    out = ti.field(dtype=float, shape=())

    @ti.kernel
    def probe(out: ti.template(), T: ti.f32):
        out[None] = fluid_capacity_model(s, T)

    def call(T):
        probe(out, T)
        ti.sync()
        return float(out[None])

    return call


def test_L2_taichi_capacity_kernel_reads_the_same_mass_basis_cp():
    s = _solver()
    s.set_fluid_capacity_NASA7([OF_TLOW, OF_TCOMMON, OF_THIGH], _mass_basis_rows())
    cp = _cp_in_kernel(s)
    for T in _SCAN_T:
        expected = _of_cp_mass(T)
        got = cp(T)
        assert got == pytest.approx(expected, rel=5e-3), (
            f"kernel cp({T:g} K) = {got:.3f} vs OF hand calc {expected:.3f} "
            "J/(kg K) — the kernel is not on the configured mass basis"
        )


def test_L3_molar_basis_coefficients_would_shrink_cp_by_one_molar_mass():
    """The trap this gate exists for: molar janaf coefficients in the same kernel.

    Feeding OF's molar Cp/Ru rows straight into the kernel gives
    ``cp = Σa·T^i·R`` ≈ molar Cp, i.e. a number ~29 that the kernel reports as
    J/(kg·K) — a factor ``M(kg/mol)`` too **small** (≈ 1/35.7 for N2). k and
    alpha inherit that error, so a silent molar-basis config looks finite and
    plausible while being off by > 30x.
    """
    mass_solver = _solver()
    mass_solver.set_fluid_capacity_NASA7([OF_TLOW, OF_TCOMMON, OF_THIGH],
                                         _mass_basis_rows())
    molar_solver = _solver()
    molar_solver.set_fluid_capacity_NASA7([OF_TLOW, OF_TCOMMON, OF_THIGH],
                                          [list(OF_LOW_CP), list(OF_HIGH_CP)])
    cp_mass = _cp_in_kernel(mass_solver)
    cp_molar = _cp_in_kernel(molar_solver)
    for T in (633.0, 736.0, 879.0):
        mass = cp_mass(T)
        molar = cp_molar(T)
        assert molar / mass == pytest.approx(M_KG_PER_MOL, rel=5e-3), (
            f"cp({T:g} K): molar/mass ratio {molar / mass:.3f} != M = "
            f"{M_KG_PER_MOL:.5f} — the mass-basis contract is not what "
            "the kernel actually multiplies by"
        )


def _solver() -> LBM2DAxialSolver:
    # Taichi is session-initialised by tests/conftest.py (arch=cpu, 1 thread).
    return LBM2DAxialSolver(6.0, 6.0, 6, 1.0, 1.0, "ax_eucken_nasa7",
                            isThermal=True, isChemical=True)


def test_L4_capacity_nasa7_accepts_a_full_three_point_trange():
    s = _solver()
    s.set_fluid_capacity_NASA7([200.0, 1000.0, 6000.0], _mass_basis_rows())
    assert s.TF_capacity_model == THERMO_MODEL.NASA7
    assert s.TF_NASA_ranges == [200.0, 1000.0, 6000.0], (
        "a three-point Trange must be stored verbatim (the Eucken setter needs "
        "the full band)"
    )
    assert s.TF_NASA_coef[0][0] == pytest.approx(OF_LOW_CP[0] / M_KG_PER_MOL)


def test_L4b_capacity_nasa7_accepts_a_two_point_trange_and_synthesises_the_top():
    s = _solver()
    s.set_fluid_capacity_NASA7([200.0, 1000.0], _mass_basis_rows())
    assert s.TF_NASA_ranges == [200.0, 1000.0, 1000.0], (
        "a two-point Trange carries no high-temperature bound; the stored "
        "three-point form must close the band at Tmid rather than invent one"
    )


@pytest.mark.parametrize("trange", [
    [200.0],
    [200.0, 1000.0, 6000.0, 7000.0],
    [1000.0, 200.0, 6000.0],
    [0.0, 1000.0, 6000.0],
], ids=["one-point", "four-point", "not-increasing", "non-positive"])
def test_L4c_capacity_nasa7_rejects_a_bad_trange(trange):
    s = _solver()
    with pytest.raises(ValueError) as exc:
        s.set_fluid_capacity_NASA7(trange, _mass_basis_rows())
    assert "Trange" in str(exc.value)


@pytest.mark.parametrize("rows", [
    [[1.0] * 7],
    [[1.0] * 7, [1.0] * 7, [1.0] * 7],
    [[1.0] * 6, [1.0] * 7],
], ids=["one-row", "three-rows", "short-row"])
def test_L4d_capacity_nasa7_rejects_bad_coefficient_rows(rows):
    s = _solver()
    with pytest.raises(ValueError) as exc:
        s.set_fluid_capacity_NASA7([200.0, 1000.0, 6000.0], rows)
    assert "NASA7 data" in str(exc.value)


def test_L5_n2_constants_are_the_of_janaf_rows_divided_by_the_molar_mass():
    """Provenance: every stored coefficient traces back to the OF file ÷ M."""
    expected = _mass_basis_rows()
    for row, exp in zip(N2_NASA7, expected):
        for got, want in zip(row, exp):
            assert math.isclose(got, want, rel_tol=1e-6), (
                f"N2_NASA7 coefficient {got!r} != OF janaf {want!r} (÷ M); "
                "re-derive from docs/of/of_reference_case_parameters.yaml"
            )
    assert list(N2_TRANGE) == [OF_TLOW, OF_TCOMMON, OF_THIGH]
    assert R == pytest.approx(8.314441), (
        "the repo's R changed; the mass-basis coefficients and every k/alpha "
        "number in tests/docs/experiments/ax_transport_align_2026-10-20.md "
        "were computed with R=8.314441 J/(mol K) and must be re-baselined"
    )
