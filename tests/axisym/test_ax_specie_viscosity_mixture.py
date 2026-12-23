"""逐物种黏度记录 / mixture 通道 / Schmidt 扩散率（LBM_ax 物性对齐）。

契约（写进 docs，见 ）
-----------------------------------------------------------------------
``chemicalProperties.species.<n>.viscosity`` 在 ax 里落成一条记录
``(kind, first, second, Tref)``（``_io._sp_visco``）：

* ``kind 0``：``type: constant`` 的 ``value``，**运动** ν [m²/s]；
* ``kind 1``：``type: sutherland``（缺省），``As``/``Ts`` 也是**运动**约定，
  ν(T) = As·T^1.5/(T+Ts)，**与 standalone ``flowProperties.viscosity.type:
  sutherland`` 同一约定**（历史行为，不改）；
* ``kind 2``：``type: sutherland`` + ``dynamic: true``，``As`` 是 OpenFOAM
  ``transport: sutherland`` 的**动力**系数 [Pa·s·K^0.5]，μ(T) = As·T^1.5/(T+Ts)，
  换 ν 需要当地 ρ_phys = P0/(R·T)。

冲突点（旧交接文档踩过的坑）：OF 的 As=1.67212e-06 是动力系数，塞进
standalone sutherland 会被当成运动系数，静默差一个 ρ（700 K ≈ 0.49）——
本门 L4 把这条差钉成数值，L5 让混合物通道用 kind 2 给出正确的那条。

``diffusitivity.type: Schmidt`` 只在 ax 上有可实现路径：D = ν(Tref)/Sc，其中
ν 由同一份黏度记录解析（kind 2 需 gasState 才能把 μ 换成 ν）。
"""

import math

import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.LBM_ax._flow import AxialFlowSolver
from LBM.util.flag import VISCOSITY_MODEL

OF_AS = 1.67212e-06      # OF sutherland transport As [Pa·s·K^0.5] = DYNAMIC
OF_TS = 170.672
P0 = 101325.0
R_SPEC = 8.314441 * 1000.0 / 28.0134   # N2，仓库 R 基准 [J/(kg·K)]
TREF = 736.0


def _solver(chemistry=True):
    return LBM2DAxialSolver(6.0, 6.0, 6, 1.0, 1.0, "ax_mixture_visc",
                            isThermal=True, isChemical=chemistry)


def _armed_solver(*, dynamic=True, gas_state=True):
    s = _solver()
    if gas_state:
        s.set_gas_state(P0, R_SPEC)
    s.set_specie("N2", False, 28.0134)
    s.set_specie_viscosity_sutherland("N2", [OF_AS, OF_TS], Tref=TREF,
                                      dynamic=dynamic)
    return s


def _nu(T):
    """OF Sutherland dynamic mu [Pa·s]."""
    return OF_AS * T ** 1.5 / (T + OF_TS)


def _rho(T):
    return P0 / (R_SPEC * T)


# ── L1 记录语义：kind 0/1/2 ────────────────────────────────────────────
def test_L1_constant_viscosity_is_kinematic_and_resolves_as_is():
    s = _solver()
    s.set_gas_state(P0, R_SPEC)
    s.set_specie("N2", False, 28.0134)
    s.set_specie_viscosity("N2", 1.5e-5)
    assert s._sp_visco[0] == (0, 1.5e-5, 0.0, 0.0)
    assert s._specie_nu_ref("N2") == pytest.approx(1.5e-5, rel=1e-12)


def test_L1b_sutherland_without_dynamic_is_kinematic():
    s = _armed_solver(dynamic=False)
    kind, first, second, tref = s._sp_visco[0]
    assert (kind, first, second) == (1, OF_AS, OF_TS)
    assert tref == TREF
    got = s._specie_nu_ref("N2", TREF)
    assert got == pytest.approx(_nu(TREF), rel=1e-12), (
        "kinematic Sutherland must evaluate As*T^1.5/(T+Ts) without density"
    )


def test_L1c_dynamic_sutherland_resolves_mu_over_physical_density():
    s = _armed_solver()
    assert s._sp_visco[0][0] == 2
    got = s._specie_nu_ref("N2")
    assert got == pytest.approx(_nu(TREF) / _rho(TREF), rel=1e-9), (
        "dynamic Sutherland must convert mu(Tref) with rho_phys = P0/(R*Tref)"
    )
    # 交接文档锚（）：700 K
    # mu = 3.5568039e-5 Pa s，nu = 7.2965222e-5 m2/s。
    nu700 = s._specie_nu_ref("N2", 700.0)
    assert nu700 == pytest.approx(7.2965222e-05, rel=1e-3), (
        f"700 K nu = {nu700:.6e} m2/s vs handoff anchor 7.2965222e-05"
    )


def test_L1d_missing_tref_is_loud_for_a_temperature_dependent_record():
    s = _armed_solver()
    # dynamic 记录注册时带了 Tref=736。这里把它换成一条故意没有 Tref 的，
    # 证明「Schmidt 需要单点 ν」不会静默落到某个默认温度。
    s._sp_visco[0] = (2, OF_AS, OF_TS, 0.0)
    with pytest.raises(ValueError) as exc2:
        s._specie_nu_ref("N2")
    assert "Tref" in str(exc2.value)


# ── L2 重复/未注册的响亮失败 ───────────────────────────────────────────
def test_L2_duplicate_viscosity_configuration_raises():
    s = _armed_solver()
    with pytest.raises(ValueError) as exc:
        s.set_specie_viscosity_sutherland("N2", [OF_AS, OF_TS], Tref=TREF,
                                          dynamic=True)
    assert "already configured" in str(exc.value)


def test_L2b_unregistered_species_raises():
    s = _solver()
    with pytest.raises(ValueError) as exc:
        s.set_specie_viscosity("NOPE", 1e-5)
    assert "not registered" in str(exc.value)


# ── L3 Schmidt 扩散率通道 ──────────────────────────────────────────────
def test_L3_schmidt_resolves_d_from_the_same_viscosity_record():
    s = _armed_solver()
    s.set_specie_diff_Schmidt("N2", 0.7, Tref=TREF)
    want = (_nu(TREF) / _rho(TREF)) / 0.7
    assert s.sp__D[0] == pytest.approx(want, rel=1e-9), (
        f"D = {s.sp__D[0]:.6e} vs nu(Tref)/Sc = {want:.6e} m2/s"
    )


def test_L3b_schmidt_rejects_nonpositive_sc():
    s = _armed_solver()
    with pytest.raises(ValueError) as exc:
        s.set_specie_diff_Schmidt("N2", 0.0, Tref=TREF)
    assert "Sc" in str(exc.value)


def test_L3c_dynamic_schmidt_requires_gas_state():
    s = _solver()
    s.set_specie("N2", False, 28.0134)
    s.set_specie_viscosity_sutherland("N2", [OF_AS, OF_TS], Tref=TREF,
                                      dynamic=True)
    with pytest.raises(ValueError) as exc:
        s.set_specie_diff_Schmidt("N2", 0.7, Tref=TREF)
    assert "gasState" in str(exc.value)


# ── L4 standalone Sutherland 契约陷阱（数值化） ───────────────────────
class _FlowStub:
    """`_mu_lu` 只读这些属性；用真 solver 会掩盖「读的是哪条分支」。"""

    def __init__(self, model, records, gas_Rs, dynamic):
        self.TF_S = ti.field(ti.f32, shape=(1, 1))
        self.sp_S = [ti.field(ti.f32, shape=(1, 1)) for _ in records]
        self.TF_v_ref = 633.0
        self.TF_v_scale = 246.0
        self.dt = 1.0
        self.dx = 1.0
        self.visco = 1.0 / 6.0          # 毒化：任何分支若退回 visco 都会被看见
        self.viscosity_model = model
        self.sutherland_coef = [0.0, 0.0]
        self._nonfix_sp_idx = list(range(len(records)))
        self._sp_visco = list(records)
        self._sp_gas_R = list(gas_Rs)
        self._viscosity_has_dynamic_species = dynamic
        self._gas_p0 = P0
        self._gas_R = gas_Rs[0] if gas_Rs else 1.0
        # Standalone Sutherland book: these L4/L5 legs pin the DEFAULT kinematic
        # arm (``basis: kinematic``).  The OF-parity ``basis: dynamic`` arm reads
        # this switch and is gated by test_ax_transport_parity.py, not here.
        self._p_visc_basis_dynamic = False


class _FlowHarness(AxialFlowSolver):
    @ti.kernel
    def nu_lu(self) -> ti.f32:
        return self._mu_lu(0, 0)

    @ti.kernel
    def mu_phys(self) -> ti.f32:
        return self._eucken_dynamic_mu(0, 0)


def _eval(stub, fn="nu_lu", T=700.0, ys=(1.0,)):
    for f, y in zip(stub.sp_S, ys):
        f.fill(y)
    stub.TF_S[0, 0] = (T - stub.TF_v_ref) / stub.TF_v_scale
    ti.sync()
    h = _FlowHarness(stub)
    return float(getattr(h, fn)())


def test_L4_standalone_sutherland_treats_as_as_kinematic():
    """OF's dynamic As in the standalone slot silently loses a factor rho."""
    stub = _FlowStub(VISCOSITY_MODEL.SUTHERLAND, [(1, OF_AS, OF_TS, 0.0)],
                     [R_SPEC], False)
    stub.sutherland_coef = [OF_AS, OF_TS]
    trap = _eval(stub, T=700.0)
    proper_dynamic_nu = _nu(700.0) / _rho(700.0)
    assert trap == pytest.approx(_nu(700.0), rel=5e-3), (
        "standalone sutherland must read As as a KINEMATIC coefficient"
    )
    assert trap / proper_dynamic_nu == pytest.approx(_rho(700.0), rel=5e-3), (
        f"the historical trap factor is rho_phys: {trap / proper_dynamic_nu:.4f} "
        f"vs {_rho(700.0):.4f} — this is why OF's dynamic As must go through "
        "species viscosity dynamic:true under type:mixture"
    )


# ── L5 mixture 通道：质量加权运动平均 + kind 2 的密度换算 ──────────────
def test_L5_mixture_is_a_mass_weighted_kinematic_mean():
    As_k, Ts_k = 1.2e-05, 180.0     # kind 1：运动
    stub = _FlowStub(VISCOSITY_MODEL.MIXTURE,
                     [(1, As_k, Ts_k, 0.0), (2, OF_AS, OF_TS, TREF)],
                     [R_SPEC, 371.0], True)
    T = 700.0
    got = _eval(stub, "nu_lu", T=T, ys=(0.6, 0.4))
    y_sum = 1.0
    R_mix = 0.6 * R_SPEC + 0.4 * 371.0
    rho_mix = P0 / (R_mix * T)
    nu_kin = As_k * T ** 1.5 / (T + Ts_k)
    nu_dyn = _nu(T) / rho_mix
    want = (0.6 / y_sum) * nu_kin + (0.4 / y_sum) * nu_dyn
    assert got == pytest.approx(want, rel=5e-3), (
        f"mixture nu_lu = {got:.6e} vs hand mass-weighted mean {want:.6e}"
    )


def test_L5b_eucken_dynamic_mu_is_the_mass_weighted_dynamic_mean():
    stub = _FlowStub(VISCOSITY_MODEL.MIXTURE,
                     [(1, 1.2e-05, 180.0, 0.0), (2, OF_AS, OF_TS, TREF)],
                     [R_SPEC, 371.0], True)
    T = 700.0
    got = _eval(stub, "mu_phys", T=T, ys=(0.6, 0.4))
    R_mix = 0.6 * R_SPEC + 0.4 * 371.0
    rho_mix = P0 / (R_mix * T)
    want = 0.6 * (1.2e-05 * T ** 1.5 / (T + 180.0)) * rho_mix + 0.4 * _nu(T)
    assert got == pytest.approx(want, rel=5e-3), (
        f"Eucken mu = {got:.6e} Pa s vs hand weighted mean {want:.6e}"
    )


# ── L6 arm 的 accept / raise 成对 ──────────────────────────────────────
def test_L6a_mixture_requires_the_chemistry_module():
    s = _solver(chemistry=False)
    with pytest.raises(ValueError) as exc:
        s.set_viscosity_mixture()
    assert "module.chemistry" in str(exc.value)


def test_L6b_mixture_accepts_dynamic_species_with_gas_state():
    s = _armed_solver()
    s.set_viscosity_mixture()
    assert s.viscosity_model == VISCOSITY_MODEL.MIXTURE
    s.validate_viscosity_mixture()
    assert s._viscosity_has_dynamic_species is True


def test_L6c_mixture_rejects_dynamic_species_without_gas_state():
    s = _solver()
    s.set_specie("N2", False, 28.0134)
    s.set_specie_viscosity_sutherland("N2", [OF_AS, OF_TS], Tref=TREF,
                                      dynamic=True)
    s.set_viscosity_mixture()
    with pytest.raises(ValueError) as exc:
        s.validate_viscosity_mixture()
    assert "gasState.referencePressure" in str(exc.value)


def test_L6d_mixture_names_a_species_without_viscosity():
    s = _solver()
    s.set_gas_state(P0, R_SPEC)
    s.set_specie("N2", False, 28.0134)
    s.set_viscosity_mixture()
    with pytest.raises(ValueError) as exc:
        s.validate_viscosity_mixture()
    assert "N2" in str(exc.value)


def test_L6e_kinematic_mixture_needs_no_gas_state():
    s = _solver()
    s.set_specie("N2", False, 28.0134)
    s.set_specie_viscosity_sutherland("N2", [1.2e-05, 180.0])
    s.set_viscosity_mixture()
    s.validate_viscosity_mixture()      # must not raise
    assert s._viscosity_has_dynamic_species is False


# ── L7 退化：ΣY≈0 时 mixture 分支返回 0（NaN 候选机制） ────────────────
def test_L7_zero_mass_fraction_leaves_mu_lu_at_zero_not_garbage():
    """All-Y-zero is not NaN here, but nu_lu = 0 -> tau = 0.5 -> omega = 2.

    The archived mixture leg died with NaN; this pins what the kernel actually
    returns for the degenerate state so the report can say whether that is a
    sufficient mechanism (it is not, on its own: omega = 2 is the BGK limit,
    not NaN).
    """
    stub = _FlowStub(VISCOSITY_MODEL.MIXTURE,
                     [(1, 1.2e-05, 180.0, 0.0), (2, OF_AS, OF_TS, TREF)],
                     [R_SPEC, 371.0], True)
    got = _eval(stub, "nu_lu", T=700.0, ys=(0.0, 0.0))
    assert got == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(got)
