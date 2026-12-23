"""Eucken 气相导热通道：k 由物种导出（NASA7 Cp + 逐物种 μ），α 走物理密度。

契约（写进 docs，见 ）
-----------------------------------------------------------------------
* 配置：``thermalPropertiesFluid.conductivity.type: eucken`` +
  ``capacity.type: NASA7``（质量基 Cp/Ru，见 test_ax_eucken_nasa7.py）+
  ``thermalDiff.type: derived`` + ``flowProperties.gasState`` +
  每个 FLUID 物种的 ``chemicalProperties.species.<n>.viscosity``。
* 公式（OpenFOAM ``sutherlandTransport::kappa()`` 的同一条修正 Eucken）::

      k = μ · Cv · (1.32 + 1.77 · R_specific / Cv),   Cv = cp − R_specific

  μ [Pa·s] 由逐物种 viscosity 记录导出、按质量分数加权（``_eucken_dynamic_mu``）；
  cp [J/(kg·K)] 由 NASA7 质量基系数导出；R_specific = Ru/M 是载气比气体常数。
* α = k/(ρ_phys·cp)，ρ_phys = p0/(R_specific·T)。**不是**货架 DERIVED 的
  lattice 密度基准（ρ_lu = 1）——两者在 736 K 差 2.16 倍，混用就是「思路对、
  数对不上 OF」。

本门：
  L1 宿主参考界 `_reference_conductivity("TF", T)` 在六个温度上与手算一致；
  L2 核内 `_fluid_diffusivity` 在逐格 T 上与手算 α 一致（活性腿：633 vs 879 K
     读数必须不同，证明读的是格内温度而不是参考温度）；
  L3 密度基准腿：D·ρ_phys == k/cp（若退回 lattice 密度基准，比值差 2.16 倍）；
  L4 accept/raise 成对（缺 NASA7 / 缺 3 点 Trange / 缺 derived / 缺 gasState /
     物种缺黏度）；
  L5 参数活性：μ 的 As 上调 5% ⇒ k 与 D 同比例变（证明核不是把常数烘死）。
"""

import math

import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.LBM_ax._eucken import N2_NASA7, N2_TRANGE
from LBM.LBM_ax._step_sources import AxialScalarSolver
from LBM.util.constant import R as R_UNIVERSAL
from LBM.util.flag import CONDUCTIVITY_MODEL

# OpenFOAM 真值（docs/of/of_reference_case_parameters.yaml）
OF_M_KG_PER_MOL = 0.0280134
OF_AS = 1.67212e-06   # Sutherland As [Pa·s·K^0.5]（OF 是 **动力** 黏度系数）
OF_TS = 170.672       # Sutherland Ts [K]
P0 = 101325.0         # flowProperties.gasState.referencePressure [Pa]

# 仓库 R 与 OF 的 Ru 差 2.6e-6（见 test_ax_eucken_nasa7.py::L5）；LBM 列用仓库 R，
# OF 列用 Ru=8.314462618，文档两列都标基准。
R_SPEC = R_UNIVERSAL * 1000.0 / (OF_M_KG_PER_MOL * 1000.0)  # [J/(kg·K)]
TREF = 736.0          # 逐物种 viscosity 的 Tref 锚（臂 B 的工作点）
_BAND = (633.0, 879.0)  # normalize.Trange = [T_lower, T_upper] 物理 K（v_scale = 246）
_SCAN_T = (305.0, 633.0, 688.0, 736.0, 783.0, 831.0, 879.0)


# ── 手算（独立第二实现，只用 OF 常数 + 公开公式） ──────────────────────
def _mu(T):
    """Sutherland 动力黏度 [Pa·s]（OF 公式，As·T^1.5/(T+Ts)）。"""
    return OF_AS * T ** 1.5 / (T + OF_TS)


def _cp(T):
    """质量基 NASA7 Cp [J/(kg·K)] —— 摩尔基 janaf 系数 × Ru / M，只用前 5 项。"""
    low = (3.29868, 0.00140824, -3.96322e-06, 5.64152e-09, -2.44486e-12)
    high = (2.92664, 0.00148798, -5.68476e-07, 1.0097e-10, -6.75335e-15)
    row = low if T < 1000.0 else high
    return sum(a * T ** i for i, a in enumerate(row)) * R_UNIVERSAL / OF_M_KG_PER_MOL


def _cv(T):
    return _cp(T) - R_SPEC


def _k(T):
    cv = _cv(T)
    return _mu(T) * cv * (1.32 + 1.77 * R_SPEC / cv)


def _rho_phys(T):
    return P0 / (R_SPEC * T)


def _alpha(T):
    return _k(T) / (_rho_phys(T) * _cp(T))


# ── solver 构建 ────────────────────────────────────────────────────────
def _solver():
    # Taichi 由 tests/conftest.py 的 session fixture 初始化（cpu, 1 thread）。
    return LBM2DAxialSolver(6.0, 6.0, 6, 1.0, 1.0, "ax_eucken_cond",
                            isThermal=True, isChemical=True)


def _arm_eucken(s, *, gas_state=True, nasa7=True, derived=True,
                trange=N2_TRANGE, species=True, viscosity=True):
    """按真实 setter 顺序武装 Eucken 通道；参数用于构造 accept/raise 腿。"""
    if gas_state:
        s.set_gas_state(P0, R_SPEC)
    if nasa7:
        s.set_fluid_capacity_NASA7(list(trange), [list(r) for r in N2_NASA7])
    if derived:
        s.set_fluid_thermal_diff_derived()
    s.set_fluid_Trange(list(_BAND))
    if species:
        s.set_specie("N2", False, 28.0134)
        if viscosity:
            s.set_specie_viscosity_sutherland("N2", [OF_AS, OF_TS],
                                              Tref=TREF, dynamic=True)
    s.set_fluid_conductivity_eucken()
    return s


def _d_in_kernel(lb):
    """逐格跑 `_fluid_diffusivity`，返回 (θ → D_lu)。

    与 `tests/axisym/test_ax_fluid_capacity_volumetric.py` 同一探针范式：kernel
    闭包吃真实 solver，走的是产线那条 `ti.static` 分派。
    """
    class _Probe(AxialScalarSolver):
        @ti.kernel
        def d(self, i: ti.i32, j: ti.i32) -> ti.f32:
            T = self.LBM.TF_v_ref + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale
            return self._fluid_diffusivity(T, i, j)

    probe = _Probe(lb)
    lb.rho.fill(1.0)
    lb.solid.fill(0.0)
    # 质量分数必须非零：Eucken 的 μ 是质量加权平均，ΣY≈0 会命中「mu_mix=0」
    # 分支（交接文档里 mixture 腿 NaN 的候选机制之一，见报告「未定位项」）。
    for f in lb.sp_S:
        f.fill(1.0)

    def call(T):
        theta = (T - lb.TF_v_ref) / lb.TF_v_scale
        lb.TF_S[0, 0] = theta
        ti.sync()
        return float(probe.d(0, 0))

    return call


# ── L1 宿主参考界 ──────────────────────────────────────────────────────
def test_L1_reference_conductivity_matches_the_of_eucken_hand_calc():
    s = _arm_eucken(_solver())
    assert s.TF_cond_model == CONDUCTIVITY_MODEL.EUCKEN
    assert s._eucken_mode is True
    for T in _SCAN_T:
        got = s._reference_conductivity("TF", T)
        assert got is not None, f"reference conductivity returned None at {T:g} K"
        assert got == pytest.approx(_k(T), rel=1e-4), (
            f"k({T:g} K) = {got:.6g} vs hand calc {_k(T):.6g} W/(m·K)"
        )


def test_L1b_reference_runtime_dlu_is_alpha_on_the_physical_density_basis():
    s = _arm_eucken(_solver())
    ft = s.dt / s.dx ** 2
    want = max(_alpha(s.TF_v_ref), _alpha(s.TF_v_ref + s.TF_v_scale)) * ft
    got = s._reference_runtime_dlu()["TF"]
    assert got == pytest.approx(want, rel=1e-4), (
        f"d_lu bound {got:.6g} vs alpha*k(physical)/cp bound {want:.6g}; "
        "the CFL advisory must use the same density basis as the kernel"
    )


# ── L2/L3 核内逐格值 + 密度基准 ────────────────────────────────────────
def test_L2_kernel_diffusivity_tracks_the_cell_temperature():
    s = _arm_eucken(_solver())
    d_lu = _d_in_kernel(s)
    ft = s.dt / s.dx ** 2
    got_lo, got_hi = d_lu(633.0), d_lu(879.0)
    assert got_lo == pytest.approx(_alpha(633.0) * ft, rel=3e-3), (
        f"kernel D(633 K) = {got_lo:.6g} vs hand alpha {_alpha(633.0) * ft:.6g}"
    )
    assert got_hi == pytest.approx(_alpha(879.0) * ft, rel=3e-3), (
        f"kernel D(879 K) = {got_hi:.6g} vs hand alpha {_alpha(879.0) * ft:.6g}"
    )
    assert got_hi / got_lo > 1.5, (
        "the Eucken diffusivity did not move with T (633→879 K should grow "
        f"~1.73x); got ratio {got_hi / got_lo:.3f} — the kernel is reading a "
        "reference temperature, not the cell value"
    )


def test_L3_kernel_diffusivity_divides_by_physical_gas_density():
    """α = k/(ρ_phys·cp); the archived DERIVED branch divides by ρ_lu = 1.

    At 736 K ρ_phys = 0.4638, so a lattice-basis kernel would read 2.16x the
    OpenFOAM alpha.  This leg is the difference between "对上 OF" and "思路对、
    数对不上".
    """
    s = _arm_eucken(_solver())
    D = _d_in_kernel(s)(736.0)
    k, cp, rho = _k(736.0), _cp(736.0), _rho_phys(736.0)
    assert D * rho == pytest.approx(k / cp, rel=3e-3), (
        f"D*rho_phys = {D * rho:.6g} vs k/cp = {k / cp:.6g}"
    )
    assert (k / cp) / D == pytest.approx(rho, rel=3e-3), (
        f"the kernel divides by { (k / cp) / D:.4f} kg/m3, expected rho_phys "
        f"{rho:.4f} (1.0 would mean the lattice-density basis)"
    )


# ── L4 accept / raise 成对 ─────────────────────────────────────────────
def test_L4a_accepts_the_full_eucken_prerequisite_set():
    s = _arm_eucken(_solver())
    s.validate_eucken()  # must not raise
    assert s.TF_eucken is True
    assert s.TF_cond_model == CONDUCTIVITY_MODEL.EUCKEN


def test_L4b_rejects_missing_nasa7_capacity():
    s = _solver()
    s.set_gas_state(P0, R_SPEC)
    s.set_fluid_thermal_diff_derived()
    with pytest.raises(ValueError) as exc:
        s.set_fluid_conductivity_eucken()
    assert "capacity.type=NASA7" in str(exc.value)


def test_L4c_rejects_a_two_point_trange():
    s = _solver()
    s.set_gas_state(P0, R_SPEC)
    s.set_fluid_capacity_NASA7([200.0, 1000.0], [list(r) for r in N2_NASA7])
    s.set_fluid_thermal_diff_derived()
    with pytest.raises(ValueError) as exc:
        s.set_fluid_conductivity_eucken()
    assert "full NASA7 Trange" in str(exc.value)


def test_L4d_rejects_missing_derived_thermal_diff():
    s = _solver()
    s.set_gas_state(P0, R_SPEC)
    s.set_fluid_capacity_NASA7(list(N2_TRANGE), [list(r) for r in N2_NASA7])
    with pytest.raises(ValueError) as exc:
        s.set_fluid_conductivity_eucken()
    assert "thermalDiff.type=derived" in str(exc.value)


def test_L4e_rejects_missing_gas_state():
    s = _solver()
    s.set_fluid_capacity_NASA7(list(N2_TRANGE), [list(r) for r in N2_NASA7])
    s.set_fluid_thermal_diff_derived()
    with pytest.raises(ValueError) as exc:
        s.set_fluid_conductivity_eucken()
    assert "gasState" in str(exc.value)


def test_L4f_validate_eucken_names_a_fluid_species_without_viscosity():
    s = _solver()
    s.set_gas_state(P0, R_SPEC)
    s.set_fluid_capacity_NASA7(list(N2_TRANGE), [list(r) for r in N2_NASA7])
    s.set_fluid_thermal_diff_derived()
    s.set_fluid_Trange(list(_BAND))
    s.set_specie("N2", False, 28.0134)      # 没有 viscosity
    s.set_fluid_conductivity_eucken()       # setter 不查物种（加载顺序所限）
    with pytest.raises(ValueError) as exc:
        s.validate_eucken()
    assert "N2" in str(exc.value)
    assert "viscosity" in str(exc.value)


# ── L5 参数活性 ────────────────────────────────────────────────────────
def test_L5_kernel_reacts_to_the_species_sutherland_coefficient():
    base = _arm_eucken(_solver())

    hot = _solver()
    hot.set_gas_state(P0, R_SPEC)
    hot.set_fluid_capacity_NASA7(list(N2_TRANGE), [list(r) for r in N2_NASA7])
    hot.set_fluid_thermal_diff_derived()
    hot.set_fluid_Trange(list(_BAND))
    hot.set_specie("N2", False, 28.0134)
    hot.set_specie_viscosity_sutherland("N2", [OF_AS * 1.05, OF_TS],
                                        Tref=TREF, dynamic=True)
    hot.set_fluid_conductivity_eucken()

    d_base = _d_in_kernel(base)(736.0)
    d_hot = _d_in_kernel(hot)(736.0)
    assert d_hot / d_base == pytest.approx(1.05, rel=1e-3), (
        f"kernel D ratio {d_hot / d_base:.5f} for As*1.05 — the Eucken channel "
        "is not reading the per-species viscosity record (k ∝ μ)"
    )
    assert math.isfinite(d_base) and d_base > 0.0
