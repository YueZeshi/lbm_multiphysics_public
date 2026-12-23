"""ax 的 mu(T) 通道：从「声明即失效」到与 2D/3D 同式（）。

缺陷本体：``flowProperties.viscosity: {type: sutherland}`` 在 ax 上只写
``viscosity_model`` 标志，24 个流体位点全部直读标量 ``LBM.visco``；而 loader 的
sutherland 分支**从不调用** ``set_viscosity`` ⇒ 整场按构造默认 1/6 LU 跑，且没有任何
警告。同一角色在 ``LBM2D/_flow.py:93`` 与 ``LBM3D/_evolution.py:2154`` 是活的（逐格读
``get_TF(i)``）⇒ 这是 AGENTS「一个 visco 符号四套 ω」+ 台账 A9「键写了不生效」两族的
交集。修复 = 单点访问器 ``AxialFlowSolver._mu_lu(i, j)``（常驻门
``scripts/experiments/ax_mu_of_temperature_wiring.py --check`` 盯住「不得再直读 visco」）。

判据分三层，缺一不可：

① **单位链**：SUTHERLAND 在参考温度 T0 上必须复现 CONSTANT 的同一 ν_lu
   （As 取使 ``As*T0^1.5/(T0+Ts)*dt/dx^2 == visco`` 的值）。漏乘 dt/dx²、多除一次
   ρ 都会让这条红——比值类判据对公共因子免疫，抓不到它。
② **温度响应**：同夹具两档 T 的 Darcy 端速比 = ν(T_hot)/ν(T_cold) 的倒数
   （u = a/(ν·Dc)，与 eps 无关）⇒ 比值只由 μ(T) 决定，是闭式预言。
③ **归档惰性**：CONSTANT 模式下两档 T 必须**逐位**一致（温度对流体不可见），
   这条同时是修复前的实测读数（见 ax_thermal_flow_coupling_census.py jit 腿）。

道次：全部 slow（要 JIT）；默认道 ``-m 'not slow'`` 一项不跑。
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import (
    BC_FLOW,
    COLLISION_MODEL,
    STREAMING_MODEL,
    VISCOSITY_MODEL,
)

pytestmark = pytest.mark.slow

NR, NZ, STEPS = 14, 16, 200
NU_REF = 0.05           # target nu_lu at the reference temperature
DARCY_LU = 2.0
ACC = 1e-5
TS_SUTH = 170.0         # the solver's own default Sutherland Ts


def mu(T, Ts=TS_SUTH):
    """Sutherland shape factor T^1.5/(T+Ts) (As cancels in every ratio here)."""
    return T ** 1.5 / (T + Ts)


def as_for(nu_lu, T, dx=1.0, dt=1.0):
    """As that makes mu(T) land on exactly nu_lu at (dx, dt)."""
    return nu_lu * (T + TS_SUTH) / T ** 1.5 * dx ** 2 / dt


@pytest.fixture(autouse=True)
def _taichi():
    ti.init(arch=ti.cpu, offline_cache=False)
    yield


def _solver(T_field, *, sutherland=False, as_coef=None, dx=1.0, dt=1.0,
            collision=COLLISION_MODEL.BGK,
            streaming=STREAMING_MODEL.AB,
            thermal=True):
    """Uniform pore-gas temperature, frozen in time, driven Darcy flow.

    ``TF_delay`` is pushed out of reach so the scalar kernels never run: the two
    legs can then differ only through what the FLOW reads from the thermal field.
    """
    s = LBM2DAxialSolver(Lx=float(NR), Ly=float(NZ), nz=NZ, dx=dx, dt=dt,
                         isPoro=True, isThermal=thermal,
                         streaming_model=streaming, collision_model=collision)
    if sutherland:
        s.set_viscosity_sutherland(as_coef, TS_SUTH)
    else:
        # set_viscosity stores visco = mu*dt/dx^2, so ask for the physical value
        # that lands on NU_REF in lattice units on this grid.
        s.set_viscosity(NU_REF * dx ** 2 / dt)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.solid.fill(0.5)
    s.coefDarcy.fill(DARCY_LU)
    s.coefForchheimer.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, ACC, 0.0])
    s.set_fluid_Trange([250.0, 2300.0])
    s.set_solid_Trange([250.0, 2300.0])
    s.set_fluid_thermal_diff(0.05)
    tf = np.full((s.nr, s.nz),
                 (T_field - float(s.TF_v_ref)) / float(s.TF_v_scale),
                 dtype=np.float32)
    s.TF_S.from_numpy(tf)
    s.TS_S.from_numpy(tf)
    s.init_simulation()
    s.TF_delay[None] = 1e12
    s.TS_delay[None] = 1e12
    return s


def _step(s, steps=STEPS):
    for _ in range(steps):
        s.step()
    return s


def _uz_max(s):
    """Peak axial velocity -- the Darcy-balanced component, no geometric seed."""
    return float(np.abs(s.v.to_numpy()[:, :, 1]).max())


def _u_flux(s):
    """Ring-weighted mean axial velocity, ``sum(2 pi r u) / sum(2 pi r)``.

    This is the caliber AGENTS mandates for V&V (row averages over-weight the outer
    annulus).  It is also the cancellation-free readout here: the axis-row peak is
    reconstructed from moments that carry the ``+1/(6 r_lu)`` geometric seed, and a
    1.5e-8 difference in nu was measured to show up as 2.0e-4 in ``u_max`` -- the
    same amplification the repo records for axis readouts ("1 ulp -> 千分位").
    Comparing two viscosity MODELS through u_max therefore needs this metric, not a
    looser threshold on the amplified one.
    """
    v = s.v.to_numpy()[:, :, 1]
    r = s.r_field.to_numpy()[:, None]
    w = 2.0 * np.pi * r
    return float((v * w).sum() / w.sum())


# ---------------------------------------------------------------------------
# ① unit chain, with its own floor calibration
# ---------------------------------------------------------------------------
def test_flux_metric_gain_and_ulp_floor():
    """Calibrate the metric that leg (1) uses: its gain in nu, and its ulp floor.

    Two facts, both measured here rather than asserted elsewhere:

    * gain: a +0.1 % step in nu must move the ring-weighted flux by ~-0.1 %
      (the Darcy balance u = a/(nu Dc) has gain -1).  Without this the metric
      could be blind and leg (1) would pass on noise.
    * floor: a difference of ONE f32 ulp in nu (relative 7.45e-8) already moves the
      same metric by ~1.4e-4 -- this fixture amplifies a one-ulp viscosity
      difference by ~1900x (the same "1 ulp -> 千分位" behaviour AGENTS records for
      axis readouts; measured here on the flux so the number belongs to this gate).
      Leg (1) compares two DIFFERENT code paths whose nu values differ by exactly
      that one ulp (kernel probe: 0.0500000045 vs f32(0.05) = 0.0500000007), so a
      threshold below ~1e-3 would red-light a correct wiring.  If this floor ever
      drops, tighten leg (1) in the same change.
    """
    base = _step(_solver(305.0))
    f_base = _u_flux(base)
    assert f_base > 0.0, "no flow developed -- the fixture is dead"

    pert = _solver(305.0)
    pert.set_viscosity(NU_REF * 1.001)
    f_gain = _u_flux(_step(pert))
    ratio = f_gain / f_base
    expected = 1.0 / 1.001
    assert abs(ratio - expected) / expected < 5e-3, (
        f"a +0.1% viscosity step moved the flux metric by {ratio - 1:+.2e} instead "
        f"of {expected - 1:+.2e} -- the metric does not resolve nu at the level "
        f"leg (1) claims to check")

    one_ulp = float(np.nextafter(np.float32(NU_REF), np.float32(1.0)))
    floor = _solver(305.0)
    floor.set_viscosity(one_ulp)
    f_floor = _u_flux(_step(floor))
    rel_ulp = abs(one_ulp - float(NU_REF)) / float(NU_REF)
    amp = abs(f_floor - f_base) / f_base / rel_ulp
    assert amp > 10.0, (
        f"a 1-ulp nu change now moves the flux by only {amp:.1f}x its own relative "
        f"size -- the fixture stopped amplifying, so leg (1)'s 1e-3 threshold is "
        f"now far looser than it needs to be: tighten it in this change")


def test_sutherland_at_reference_T_reproduces_constant_nu():
    """mu(T0)*dt/dx^2 must land on the CONSTANT nu_lu -- to the fixture's floor.

    The exact half of this claim lives in the kernel-side probe
    ``scripts/experiments/ax_mu_lu_kernel_probe.py`` (nu_lu = 0.050000, rel 8.9e-8,
    and it prints the 1/6 LU ``visco`` the bug used to run the whole case on).
    This leg is the behavioural half: it catches a wrong rho division or a wrong
    conversion factor anywhere between the setter and the flow, at the resolution
    ``test_flux_metric_gain_and_ulp_floor`` establishes (a 1-ulp nu difference is
    1.4e-4 here, so 1e-3 is "same nu within a couple of ulp" and a real unit error
    -- which is always a large factor -- still fails).
    """
    const = _step(_solver(305.0))
    suth = _step(_solver(305.0, sutherland=True, as_coef=as_for(NU_REF, 305.0)))
    f_c, f_s = _u_flux(const), _u_flux(suth)
    assert f_c > 0.0 and f_s > 0.0, "no flow developed -- the fixture is dead"
    rel = abs(f_s / f_c - 1.0)
    assert rel < 1e-3, (
        f"flux constant {f_c:.6e} vs sutherland-at-T0 {f_s:.6e}: rel {rel:.3e} "
        f">= 1e-3 -- the LU conversion of mu(T) does not land on set_viscosity's "
        f"value within a few ulp (check dt/dx^2 and the rho division in _mu_lu)")


# ---------------------------------------------------------------------------
# ② temperature response
# ---------------------------------------------------------------------------
def test_darcy_velocity_ratio_follows_mu_ratio():
    """Closed-form oracle: u(T) = a/(nu(T) Dc) => u(305)/u(900) = mu(900)/mu(305)."""
    cold = _step(_solver(305.0, sutherland=True, as_coef=as_for(NU_REF, 305.0)))
    hot = _step(_solver(900.0, sutherland=True, as_coef=as_for(NU_REF, 305.0)))
    f_cold, f_hot = _u_flux(cold), _u_flux(hot)
    expected = mu(900.0) / mu(305.0)
    got = f_cold / f_hot
    assert f_hot < f_cold, "hot leg did not slow down -- mu(T) is not reaching the drag"
    assert abs(got / expected - 1.0) < 0.02, (
        f"Darcy velocity ratio {got:.4f} vs closed-form mu ratio {expected:.4f} "
        f"(off by {100 * abs(got / expected - 1):.2f}%)")


@pytest.mark.parametrize("dx,dt", [(1.0, 1.0), (2e-3, 4e-6)])
def test_ratio_is_lattice_scale_invariant(dx, dt):
    """The same ratio at dx=1 and at physical units: a stray dx factor moves it.

    dt is tied to dx^2 so nu_lu (and therefore the Darcy rate) is the same number
    on both grids -- the ratio then depends on nothing but mu(T).
    """
    cold = _step(_solver(305.0, sutherland=True, dx=dx, dt=dt,
                         as_coef=as_for(NU_REF, 305.0, dx=dx, dt=dt)))
    hot = _step(_solver(900.0, sutherland=True, dx=dx, dt=dt,
                        as_coef=as_for(NU_REF, 305.0, dx=dx, dt=dt)))
    got = _u_flux(cold) / _u_flux(hot)
    expected = mu(900.0) / mu(305.0)
    assert abs(got / expected - 1.0) < 0.02, (
        f"dx={dx}: ratio {got:.4f} vs {expected:.4f}")


def test_mu_conversion_is_model_invariant_across_grids():
    """The dt/dx^2 factor in _mu_lu must behave like the rest of the flow does.

    First version of this leg asserted "same nu_lu on two grids -> same flux".  It
    failed -- by 15 % -- and the follow-up probe
    (``scripts/experiments/ax_lattice_scale_invariance_probe.py``) showed the
    CONSTANT model gives the SAME 15 % gap (flux A/B = 0.869873 vs 0.869750 for
    Sutherland, equal to 1e-4), so the gap is a **pre-existing lattice-scale
    dependence of the ax flow** (registered A42), not the new accessor.  This leg
    therefore compares the two models against each other across the grids: that
    isolates ``_mu_lu`` (a wrong or doubled dt/dx^2 there would move the
    Sutherland ratio away from the constant one) while keeping the discovered
    defect visible instead of papering over it with a loosened threshold.
    """
    ratios = {}
    for suth in (False, True):
        a = _solver(T_field=305.0, sutherland=suth, dx=1.0, dt=1.0,
                    **({"as_coef": as_for(NU_REF, 305.0, dx=1.0, dt=1.0)} if suth else {}))
        b = _solver(T_field=305.0, sutherland=suth, dx=2e-3, dt=1e-3,
                    **({"as_coef": as_for(NU_REF, 305.0, dx=2e-3, dt=1e-3)} if suth else {}))
        ratios[suth] = _u_flux(_step(a)) / _u_flux(_step(b))
    spread = abs(ratios[True] - ratios[False]) / ratios[False]
    assert spread < 1e-3, (
        f"cross-grid flux ratio differs by {spread:.3e} between the viscosity models "
        f"(constant {ratios[False]:.6f} vs sutherland {ratios[True]:.6f}) -- the "
        f"dt/dx^2 conversion in _mu_lu is applied inconsistently")
    # the pre-existing gap itself: reported, not asserted away
    print(f"\n  A42 lattice-scale gap (both models): flux A/B = {ratios[False]:.6f}, "
          f"{ratios[True]:.6f} -- scale invariance is NOT satisfied by ax flow")


# ---------------------------------------------------------------------------
# ③ archived legs stay where they are
# ---------------------------------------------------------------------------
def test_constant_mode_is_blind_to_temperature():
    """CONSTANT (every archived leg): two T fields -> bit-identical flow.

    This is the pre-fix measured null result, kept as the regression guard: the
    wiring may not let temperature leak into the default path.
    """
    cold = _step(_solver(305.0))
    hot = _step(_solver(900.0))
    np.testing.assert_array_equal(cold.rho.to_numpy(), hot.rho.to_numpy())
    np.testing.assert_array_equal(cold.v.to_numpy(), hot.v.to_numpy())
    np.testing.assert_array_equal(cold.G_buffer.to_numpy(), hot.G_buffer.to_numpy())


# ---------------------------------------------------------------------------
# refusal matrix -- no silent fall-back to a constant viscosity
# ---------------------------------------------------------------------------
def test_visco_no_longer_reaches_the_kernel_under_sutherland():
    """Poisoning the scalar ``visco`` before the run must not move a SUTHERLAND leg.

    The defect was structural, not numeric: the loader's ``sutherland`` branch
    never calls ``set_viscosity``, so ``visco`` stayed at the constructor default
    1/6 LU while all 24 sites kept reading it (on the park2010 suite's own As/Ts
    that is a ~3.3x viscosity error, silently).  After the wiring ``visco`` is not
    an input on this path at all -- the dead ``ti.static`` branch does not even
    trace it, so the fields must be bit-identical.  On the pre-fix tree a poisoned
    visco changes the run, so this leg fails there for the right reason.
    """
    spec = dict(sutherland=True, as_coef=as_for(NU_REF, 305.0))
    ref = _step(_solver(305.0, **spec))
    v_ref = ref.v.to_numpy()
    assert np.abs(v_ref).max() > 0.0, "fixture is dead -- nothing to compare"
    for poison in (1.0 / 6.0, 0.5):
        s = _solver(305.0, **spec)
        s.visco = poison                  # before any step / any tracing
        np.testing.assert_array_equal(
            _step(s).v.to_numpy(), v_ref,
            err_msg=f"visco={poison} still drives the SUTHERLAND run: the scalar "
                    f"is not inert on that path")


def test_config_path_sutherland_reaches_the_kernel():
    """loader -> setter -> kernel, on the real config entry point.

    ``load_flow_properties`` is the function ``initialize_lbm_solver`` uses; its
    ``constant`` branch calls ``set_viscosity`` and its ``sutherland`` branch does
    not -- which is exactly how the dead flag survived.  Running the config path
    and demanding the same velocity as the scripted equivalent closes the
    "the API works but the yaml does not" gap.
    """
    from LBM.config._config_loader import load_flow_properties

    class _Log:
        def __init__(self):
            self.msgs = []

        def error(self, m):
            self.msgs.append(("error", m))

        def warning(self, m):
            self.msgs.append(("warning", m))

        def info(self, m):
            self.msgs.append(("info", m))

    as_val = as_for(NU_REF, 305.0)
    cfg = {"flowProperties": {
        "viscosity": {"type": "sutherland", "As": as_val, "Ts": TS_SUTH},
        "eos": "incompressible"}}
    s = LBM2DAxialSolver(Lx=float(NR), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                         isPoro=True, isThermal=True,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    log = _Log()
    load_flow_properties(cfg, s, log)
    assert s.viscosity_model == VISCOSITY_MODEL.SUTHERLAND
    assert list(s.sutherland_coef) == [float(as_val), float(TS_SUTH)]
    # same fixture as the scripted legs, assembled from the config entry point
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.solid.fill(0.5)
    s.coefDarcy.fill(DARCY_LU)
    s.coefForchheimer.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, ACC, 0.0])
    s.set_fluid_Trange([250.0, 2300.0])
    s.set_solid_Trange([250.0, 2300.0])
    s.set_fluid_thermal_diff(0.05)
    tf = np.full((s.nr, s.nz),
                 (305.0 - float(s.TF_v_ref)) / float(s.TF_v_scale), dtype=np.float32)
    s.TF_S.from_numpy(tf)
    s.TS_S.from_numpy(tf)
    s.init_simulation()
    s.TF_delay[None] = 1e12
    s.TS_delay[None] = 1e12
    for _ in range(STEPS):
        s.step()
    scripted = _step(_solver(305.0, sutherland=True, as_coef=as_val))
    got, want = _uz_max(s), _uz_max(scripted)
    assert got > 0.0 and abs(got - want) / want < 1e-6, (
        f"config path {got:.6e} vs scripted {want:.6e} -- the yaml entry point and "
        f"the API do not reach the same kernel branch")


def test_mrt_and_slbm_refuse_sutherland():
    """MRT rates are baked on the host; SLBM reads scalar visco.  Both must raise."""
    with pytest.raises(ValueError, match="MRT"):
        _solver(305.0, sutherland=True, as_coef=1e-3,
                collision=COLLISION_MODEL.MRT)
    with pytest.raises(ValueError, match="SLBM"):
        _solver(305.0, sutherland=True, as_coef=1e-3,
                streaming=STREAMING_MODEL.SLBM)


def test_coefficients_are_validated():
    s = _solver(305.0)
    for bad_as in (0.0, -1.0, "x", True, float("nan")):
        with pytest.raises(ValueError, match="As"):
            s.set_viscosity_sutherland(bad_as, 170.0)
    for bad_ts in (0.0, -5.0, None):
        with pytest.raises(ValueError, match="Ts"):
            s.set_viscosity_sutherland(1e-3, bad_ts)


def test_sutherland_needs_the_temperature_module():
    """mu(T) has no T to read without module.temperature -- refuse, don't guess."""
    with pytest.raises(ValueError, match="temperature"):
        _solver(305.0, sutherland=True, as_coef=1e-3, thermal=False)
