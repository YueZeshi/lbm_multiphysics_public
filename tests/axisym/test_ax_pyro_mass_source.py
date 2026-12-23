"""Regression: the pyrolysis gas mass source (``drho``) on the strict ax format.

Chemistry writes the net gas-phase production into ``drho`` for the flow's
continuity equation.  Historically only the legacy kernels consumed it
(``G += r*drho*w9``) and SLBM under COMPRESSIBLE — the strict (Guo 2009) format
dropped it silently, so a pyrolysing pellet on the official default format
never pushed its own volatiles (task #24).

The strict AB path always consumes it: the step adds
``r*drho*w9[k]`` to each cell's POST-STREAMED populations, so a local mass
source is read as density at the radius that created it (Δρ = drho exactly in
every row, axis and wall included — the legacy post-collision placement gives
4/3 at the axis and 0.82 at the wall, see below).  There is no OFF switch any
more: the old ``pyroMassSource: false`` arm was a non-conservative dead store,
and ``test_the_off_arm_is_refused`` pins the refusal.

The historical symmetric ``±drho_cap`` clamp (kg/m^3 per lattice step,
hard-coded 1e-4) was REMOVED on (feat/ax-remove-drho-cap): at peak
macro-TGA burn the local production exceeds it by ~2 orders, so it throttled
what the flow saw to 3.7 % of the mass the burn window loses while the species
fields kept full strength — a hidden throttle the 688 K anchor matching
silently leaned on (report §20.1).  The source now reaches the continuity at
its full rate; ``basic.pyroMassSourceCap`` is refused loudly by the loader and
``set_drho_cap`` no longer exists (test_the_cap_is_gone).
"""

import numpy as np
import pytest
import taichi as ti

from LBM.config._config_loader import load_axis_closures
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, FLUID_STATE_EQUATION, STREAMING_MODEL

pytestmark = pytest.mark.slow

_NR, _NZ = 12, 8
_DRHO = 0.05
_T0 = 600.0
# Rows that see only interior arrivals after one step (axis row i=0 mirrors,
# wall row i=nr-1 loses its outward populations to the wall closure, and its
# neighbour reads that stamp one step later).
_CORE = (slice(2, _NR - 2), slice(None))


@pytest.fixture(autouse=True)
def _taichi():
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    yield


def _solver(*, strict=False, aa=False, chemical=False,
            dt=1.0, thermal=False):
    # NOTE: ``ti.init`` is the autouse fixture's job — re-initialising Taichi
    # invalidates fields allocated by a solver built earlier in the same test.
    s = LBM2DAxialSolver(
        Lx=float(_NR), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=dt,
        isChemical=chemical, isThermal=thermal,
        streaming_model=STREAMING_MODEL.AA if aa else STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
        single_buffer_aa=aa,
    )
    # COMPRESSIBLE on both formats: the legacy path reads rho from the EOS, so an
    # incompressible fixture would hide the injection (as in
    # test_smoke_ax_drho.test_drho_source_injects_into_density).
    s.eos = FLUID_STATE_EQUATION.COMPRESSIBLE
    s.visco = 0.05
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    if strict:
        s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def _rho_core(s):
    return s.rho.to_numpy()[_CORE]


# ── switch scoping: refused rather than silently ignored ──────────────────
#
#: the plain leg that stood here was REMOVED, not repaired.
# It read fmt=[plain], reasoning that plain is the only remaining
# consumerless format the setter must refuse.  Plain was REMOVED
#, so that referent no longer exists and the property is
# VACUOUS, not merely broken.  The removal itself stays pinned by
# test_ax_format_hygiene.py::test_plain_flow_is_gone_and_says_so.



def test_strict_aa_is_refused_as_unwired():
    """R86 flip: the setter is a tombstone on every format, AA included."""
    s = _solver(strict=True, aa=True)
    with pytest.raises(ValueError, match="was removed"):
        s.set_pyro_mass_source(True)


def test_the_cap_is_gone():
    """The symmetric ±cap throttle is retired: no setter, no field, no default.

    At peak macro-TGA burn the local production exceeded the ±1e-4 clamp by
    ~35x, so it passed only ~3.7 % of the burn-window mass to the flow while
    species and heat ran at full strength (report §20.1) — a hidden throttle
    the 688 K anchor matching silently leaned on (removal).  The
    config-side refusal lives in test_cap_key_is_refused_loudly.
    """
    s = _solver()
    assert not hasattr(s, "set_drho_cap")
    assert not hasattr(s, "drho_cap")


# ── the non-conservative OFF arm is gone (R86 flip) ───────────────────────

def test_the_off_arm_is_refused():
    """The pre-A19 dead store cannot be armed any more: the setter is a tombstone.

    Old contract: ``set_pyro_mass_source(False)`` reproduced the archived digits.
    New contract: the flow always consumes ``drho``; any call names the removal.
    """
    s = _solver(strict=True)
    for value in (False, True):
        with pytest.raises(ValueError, match="was removed"):
            s.set_pyro_mass_source(value)


# ── ON injects exactly the written mass, at every row ──────────────────────

def test_strict_on_injects_drho_exactly():
    s = _solver(strict=True)
    for _ in range(3):
        s.step()
    before = _rho_core(s).copy()
    s.drho.fill(_DRHO)
    s.step()
    delta = _rho_core(s) - before
    assert np.all(np.isfinite(delta))
    # Σ_k r·drho·w9[k] = r·drho and rho = ΣG/r ⇒ +drho per step, exactly.
    assert float(np.max(np.abs(delta - _DRHO))) < 1e-5, f"delta={delta.mean():.6f}"


def test_strict_on_releases_the_source_for_continuity():
    """A sustained source keeps growing rho (chemistry rewrites drho per step)."""
    s = _solver(strict=True)
    means = []
    for _ in range(20):
        s.drho.fill(_DRHO)
        s.step()
        means.append(float(_rho_core(s).mean()))
    assert np.all(np.isfinite(s.rho.to_numpy()))
    assert np.all(np.isfinite(s.v_raw.to_numpy()))
    # The closed duct has no outlet, so the injected mass stays in the domain:
    # monotone growth of the core mean, first-to-last well above one step's
    # worth.  OFF would keep it flat at 1 (test_strict_off_is_bit_identical).
    assert all(b > a for a, b in zip(means, means[1:])), means
    assert means[-1] - means[0] > 15 * _DRHO, means


# ── AA consumes the same source as AB (one conversion, one mass book) ─────

def _total_G(s):
    """Total lattice mass over the INTERIOR radial rows (layout-invariant).

    The wall row is excluded on purpose: the wall stamp is a boundary closure
    whose book differs between AB and AA, and this gate is about the mass the
    chemistry source puts into the flow, not about the wall closure.
    """
    return float(s.G_comp.to_numpy()[:-1].sum())


@pytest.mark.parametrize("gas_state", [False, True])
def test_aa_injects_the_same_lattice_mass_as_ab(gas_state):
    """AA's phase-A injection uses the AB conversion (``pyro_lattice_increment``).

    With ``flowProperties.gasState`` declared, ``drho`` is a physical kg/m3 and
    the lattice increment is ``drho/rho_g(T)``; the AA kernel used to add the raw
    value.  One step of each format must move the SAME lattice mass.  (It also
    pins the by-value trap: a helper that mutates its vector argument in place
    reads ``drho`` consumed with zero mass delivered.)
    """
    gains = {}
    for aa in (False, True):
        # gasState converts with the LOCAL temperature, so that leg needs the
        # thermal fields to exist at all (pyro_lattice_increment reads TF_S).
        s = _solver(strict=True, aa=aa, thermal=gas_state)
        if gas_state:
            s.set_gas_state(101325.0, 287.0, 300.0)
        before = _total_G(s)
        s.drho.fill(_DRHO)
        s.step()
        gains[aa] = _total_G(s) - before
    assert gains[True] > 0.0, gains
    assert gains[True] == pytest.approx(gains[False], rel=2e-3), gains


# ``test_legacy_placement_is_the_biased_one`` retired with the legacy format
# (removal, feat/ax-remove-legacy): it documented why strict
# injects POST-stream instead of the legacy post-collision placement (the
# newborn mass crossed faces before any readout, and on G = r·f a population
# kept its SOURCE node's radius while the readout divided by the RECEIVING
# node's).  The contrast lives on in benchmark report §20; the code path it
# compared against no longer exists.


# ── where the injection is exact, and where the boundary readout is not ───

def _ring_mass(s):
    """Ring-weighted domain density total, ``Σ_ij ρ_ij·r_i`` (constants drop)."""
    rho = s.rho.to_numpy()
    w = np.arange(rho.shape[0]) + 0.5             # r_i = (i+0.5)·dx, dx = 1
    return float((rho * w[:, None]).sum())


def _one_step_gains(proj):
    """Per-row ``Δρ/drho`` after a single source step from a quiescent state."""
    s = _solver(strict=True)
    if proj:
        s.set_wall_mass_projection(True)
    for _ in range(3):
        s.drho.fill(0.0)
        s.step()
    before = s.rho.to_numpy().copy()
    s.drho.fill(_DRHO)
    s.step()
    d = s.rho.to_numpy() - before
    return d, s


def test_interior_rows_gain_drho_exactly_at_every_source_strength():
    """Interior rings deliver the written mass to machine precision; the factor is
    linear in ``drho`` (so it is the EOS/readout chain being clean, not a fluke).
    """
    for drho in (0.05, 0.01, 0.002):
        s = _solver(strict=True)
        for _ in range(3):
            s.drho.fill(0.0)
            s.step()
        before = s.rho.to_numpy().copy()
        s.drho.fill(drho)
        s.step()
        gain = (s.rho.to_numpy() - before)[1:-1] / drho
        assert np.max(np.abs(gain - 1.0)) < 2e-4, (drho, np.min(gain), np.max(gain))


def test_boundary_rows_gain_drho_like_every_other_row():
    """The fix's pin: the two boundary rows deliver what they create, exactly.

    With the legacy post-collision placement the one-step coverage was the
    CLOSURE's, not the source's: ``2/3 + (1/6)(r_{i-1}+r_{i+1})/r_i``, which
    is 1 on the linear staggered ``r_field`` for interior rows and degenerates
    at both ends — the axis row's mirror weights row 1's inward population by
    ``r_1/r_0 = 3`` and reported **4/3** of the written source, while the wall
    row loses its outward trio to the (source-free) NEES stamp and reported
    **0.82**.  Ring-weighted totals were always exact, so this was local
    delivery rather than a leak — at exactly the row a production pellet's
    centre occupies.  Injecting post-stream makes each cell's own gain
    ``Σ_k r_i·drho·w9[k] / r_i = drho`` by construction, and takes the source
    out of the wall projection's ``m_out`` reference (projection inert).
    """
    d, _ = _one_step_gains(proj=False)
    assert np.max(np.abs(d / _DRHO - 1.0)) < 2e-4, (d[0, 0], d[-1, 0])
    d_on, _ = _one_step_gains(proj=True)
    assert np.allclose(d, d_on, rtol=0, atol=1e-6), "projection is inert to the source"


def test_injection_kernel_is_mass_exact_and_momentum_neutral():
    """The two structural claims of the post-stream fix, read off the populations.

    ``Σ_k r_i·drho·w9[k] / r_i = drho`` per cell (every row, axis and wall
    included) and ``Σ_k e_r,k w9[k] = 0`` — an isotropic rest-mass source creates
    no momentum, so ``u`` changes only through the density dilution the source
    itself produces.  Checked directly on ``G_buffer``: no streaming and no
    macroscopic readout in between, so this pins the algebra of the injection
    rather than the coverage of a whole step.
    """
    s = _solver(strict=True)
    g0 = s.G_buffer.to_numpy().copy()
    s.drho.fill(_DRHO)
    s.flow.ab_inject_pyro_mass()
    dg = s.G_buffer.to_numpy() - g0
    r = np.broadcast_to(s.r_field.to_numpy()[:, None], dg.shape[:2])
    e_r = np.asarray(s.e9.to_numpy())[:, 0][None, None, :]
    per_cell = dg.sum(axis=2) / r
    assert np.max(np.abs(per_cell - _DRHO)) < 1e-5, (per_cell.min(), per_cell.max())
    assert abs(float((dg * e_r).sum())) < 1e-5 * float(np.abs(dg).sum())


def test_negative_source_is_delivered_symmetrically_and_stays_bounded():
    """The gas-consuming side (``tar``/secondary char formation) writes ``drho < 0``.

    Same kernel, opposite sign: it must remove exactly ``|drho|`` from every row
    — the axis row again being the one a pellet's centre occupies.  Since the
    ±cap removal nothing bounds the write upstream, so repeated removal reaching
    only the fixture's own drawn-down density (no negative rho, no NaN) is the
    consumer-side contract; chemistry-level overdraw is the reaction module's
    scarcity scaling, not the flow's.
    """
    s = _solver(strict=True)
    for _ in range(3):
        s.step()
    before = s.rho.to_numpy().copy()
    s.drho.fill(-_DRHO)
    s.step()
    gain = (s.rho.to_numpy() - before) / (-_DRHO)
    assert np.max(np.abs(gain - 1.0)) < 2e-4, (gain.min(), gain.max())
    for _ in range(5):
        s.drho.fill(-_DRHO)
        s.step()
    rho = s.rho.to_numpy()
    assert np.isfinite(rho).all() and np.isfinite(s.v_raw.to_numpy()).all()
    assert rho.min() > 0.5 * (1.0 - 6 * _DRHO), rho.min()


def test_wall_projection_does_not_grossly_rebill_the_injected_mass():
    """Canary on the projection's amplitude, not a parity claim.

    The projection rescales the wall stamp's three incoming slots by the wall
    cell's own outward post-collision H-sum.  Since the gas source is now
    injected AFTER streaming, that reference no longer contains it, so the
    ON/OFF pair is free of the source-interaction this test was written for;
    what still must not happen is a rebill of order ``drho`` itself.  Measured
    0.43 % of the nominal source over 10 steps (``+1.45`` on a ring-weighted
    base of 676 against a nominal gain of 33.8/step), so the gate sits at 5e-3
    of the total — ~10x the measurement and ~1000x looser than a full-row
    rebill, which is what this catches.
    """
    totals = {}
    for proj in (False, True):
        s = _solver(strict=True)
        if proj:
            s.set_wall_mass_projection(True)
        for _ in range(10):
            s.drho.fill(_DRHO)
            s.step()
        assert np.isfinite(s.rho.to_numpy()).all()
        totals[proj] = _ring_mass(s)
    assert totals[True] == pytest.approx(totals[False], rel=5e-3), totals


# ── the cap is the throttle on what the flow sees ─────────────────────────

def _chemistry_solver(thermal=False, ts0=None):
    """A => 1 B at a fixed 600 K: a steady gas-production source.

    ``thermal=True`` also seeds both temperature fields at 600 K — BEFORE
    ``init_simulation``, which is the call that writes them into the D2Q5
    populations (the AGENTS "temperature init order" trap: seed after, and the
    readout stays at the unseeded value).  With ``deltaH=0`` the reaction-heat
    routing is silent, so under ``thermal=True`` the only possible TF input is
    the mass source's enthalpy companion.
    """
    s = _solver(chemical=True, strict=True, dt=0.02, thermal=thermal)
    s.set_specie("A", FIX=True)
    s.set_specie("B", FIX=False)
    s.reactions.add_reaction("A => 1 B", A=0.1, Ea=0.0, Tmin=0.0, deltaH=0.0)
    s.solid.fill(0.0)
    s.sp_FIX_S[0].fill(1.0)
    s.sp_S[0].fill(0.0)
    if thermal:
        s.TF_S.fill(s.TF.get_normalized_value(_T0))
        # ts0 lets a gate seed the solid hotter than the gas; the birth-enthalpy
        # companion is the MIXING form dT = (T_s - T_f)*drho/rho, so it is inert
        # when the two temperatures are equal (default keeps every other gate
        # bit-identical).
        s.TS_S.fill(s.TS.get_normalized_value(_T0 if ts0 is None else ts0))
    s.init_simulation()
    return s


def test_chemistry_source_reaches_the_flow_uncapped():
    """The removal's behavioral pin: the chemistry's production reaches the
    flow at its FULL rate — far above the ±1e-4 ceiling the retired clamp
    imposed (which capped the 5-step gain at ~5e-4).
    """
    s = _chemistry_solver()
    before = _rho_core(s).mean()
    for _ in range(5):
        s.step()
    delta = float(_rho_core(s).mean() - before)
    assert np.isfinite(delta)
    assert delta > 2e-3, f"5-step density gain {delta:.3e} — cap-shaped?"


@pytest.mark.parametrize("inert_declared_first", [True, False], ids=["N2first", "solidFirst"])
def test_inert_gas_product_feeds_the_continuity_book(inert_declared_first: bool):
    """惰性物种里的气化质量必须进连续性方程，且**与物种声明顺序无关**。

    这条门同时钉两个缺陷（，报告 §11），它们是互相抵消的：

    1. **物理筛选错**：`_chemical.py` 的 `total_gas` 套在 `if not sp_isInert[ni]`
       之下，只累加「会反应的气」。连续性只认质量，不认分子是否参与反应，而
       Park/Zuk 的干燥步 `moisture => N2` 恰好把全部产物质量写进惰性物种
       （旗舰 `inertSpecie: N2`）⇒ 那部分气从不推流动。量级：湿球家族
       moisture 63 kg/m³ × V=8.58e-6 m³ = 5.4e-4 kg ≈ 本腿总产气
       （实测 4.21e-3 kg）的 **13 %**。
    2. **索引空间错**（AGENTS 已登记 latent）：那行用「紧凑非 FIX 序号 ni」去读
       按**全物种**序号 append 的 `sp_isInert`。旗舰配置里 N2 排在全列表第 0 位、
       也是非 FIX 紧凑列表第 0 位 ⇒ 两个序号偶然相等 ⇒ 筛选真的生效（第 1 条
       在**全部现有配置**上成立）；而把固相物种先声明（本参数的 solidFirst 腿）
       就会读到 A 的 False ⇒ 偶然正确、掩盖缺陷。第一版门只有 solidFirst 形状，
       在**未修复树上也绿**（=没牙），加了 N2first 才有牙。

    修复 = 删掉该筛选（质量账与反应性无关），索引陷阱随之消失。
    """
    s = _solver(chemical=True, strict=True, dt=0.02)
    if inert_declared_first:
        s.set_specie("N2", FIX=False)
        s.set_specie("A", FIX=True)
    else:
        s.set_specie("A", FIX=True)
        s.set_specie("N2", FIX=False)
    s.set_inert_specie("N2")
    s.reactions.add_reaction("A => 1 N2", A=0.1, Ea=0.0, Tmin=0.0, deltaH=0.0)
    s.solid.fill(0.0)
    # A 是唯一的 FIX 物种、N2 是唯一非 FIX 物种 ⇒ 两个列表下标都恒 0；
    # 声明顺序改变的是**全物种**序号（= `sp_isInert` 的 append 序），
    # 而那正是修复前那行读错的索引空间。
    s.sp_FIX_S[0].fill(1.0)
    gas_idx = 0
    s.sp_S[gas_idx].fill(0.0)
    s.init_simulation()

    # 记账口径（AGENTS 明令）：输运物种的账**必须读分布层**，且分布层存的已经是
    # 体积量 H = r·φ ⇒ 存量 = 2π dx²·ΣΣg，**不能再乘一次 r**（第一版乘了，
    # 读出的比值正好是平均环半径 ≈6.7 倍）。固相 FIX 的 S 与流场 ρ 是逐格浓度，
    # 需要环权重 r。三本账同乘 2π dx²，比值里相消。
    #
    # 必须用**全域**和而不是本模块惯用的 `_CORE` 窗：ρ 起来后压力会驱动外流，
    # 质量从内部行移进壁/轴行（逐步诊断：前 4 步三本账互差 <1 %，第 5-7 步
    # `_CORE` 内的 ρ 增量掉到 0.48 而固相仍 0.57）。这个盒子是闭合的
    # （轴镜面 + 壁不可透 + z 周期），所以全域才是守恒控制体。
    r = s.r_field.to_numpy()[:, None]

    def books():
        solid = float((r * s.sp_FIX_S[0].to_numpy()).sum())
        gas = float(sum(s.sp_g_comp[gas_idx][q].to_numpy().sum()
                        for q in range(5)))
        rho = float((r * s.rho.to_numpy()).sum())
        return solid, gas, rho

    s0, g0, r0 = books()
    for _ in range(40):
        s.step()
    s1, g1, r1 = books()
    d_solid, d_gas, d_rho = s0 - s1, g1 - g0, r1 - r0

    # 活性自检：反应与气化都必须真的在跑，否则三本账「相等」是空转。
    assert d_solid > 1e-3, f"固相没消耗（{d_solid:.3e}）⇒ 夹具空转"
    assert d_gas > 1e-3, f"惰性气没生成（{d_gas:.3e}）⇒ 夹具空转"
    # 输运物种的源由**下一步**的 D2Q5 碰撞打出（FIX 侧在同核消费），
    # 40 步下该相位差 ~2.5 %，取 8 % 容差。
    assert abs(d_gas / d_solid - 1.0) < 0.08, (
        f"固相失去 {d_solid:.5f} != 惰性气得到 {d_gas:.5f} "
        f"(比值 {d_gas / d_solid:.4f})")
    assert d_rho > 0.5 * d_solid, (
        f"连续性账只收到 {d_rho:.5f}，固体已交出 {d_solid:.5f} —— "
        f"惰性产气被 sp_isInert 筛掉了（N2first 腿在修复前该比值 ≈ 0）")
    assert abs(d_rho / d_solid - 1.0) < 0.08, (
        f"ρ 账 {d_rho:.5f} 与固相账 {d_solid:.5f} 应同数（f32/一步相位内）")


# ── the enthalpy companion of the source (§26/§27) ────────────────────────

def _core_pair(s):
    rho = float(s.rho.to_numpy()[_CORE].mean())
    tf = float(s.TF_v_ref + s.TF_S.to_numpy()[_CORE].mean() * s.TF_v_scale)
    return rho, tf


def test_source_without_companion_leaves_the_gas_cold():
    """The §22/§26 defect and its fix, one knob apart.

    The shipped birth-enthalpy companion is the MIXING form
    ``dT = (T_s - T_f)*drho/rho`` (31a02eaf5): gas born from a solid at the
    *same* temperature costs no extra sensible heat, so an isothermal 600 K
    fixture must see no TF gain even with the companion ON.  The old additive
    form ``dT = T_s*drho/rho`` (and its T/rho invariant) was retired; this gate
    used to pin that obsolete law and went red after the change.  Seed the
    solid 100 K hotter than the gas to make the mixing channel non-vacuous:
    the ON arm must warm the pore gas while the OFF arm must not.
    """
    ts0 = 700.0
    runs = {}
    for enthalpy in (True, False):
        s = _chemistry_solver(thermal=True, ts0=ts0)
        s.set_pyro_mass_enthalpy(enthalpy)
        rho0, tf0 = _core_pair(s)
        for _ in range(6):
            s.step()
        runs[enthalpy] = (rho0, tf0) + _core_pair(s)
        assert np.isfinite(s.TF_S.to_numpy()).all()
    for enthalpy, (rho0, tf0, rho1, tf1) in runs.items():
        assert rho1 > rho0 + 1e-4, (enthalpy, "fixture must produce gas")
    on_rho0, on_tf0, on_rho1, on_tf1 = runs[True]
    off_tf0, off_tf1 = runs[False][1], runs[False][3]
    assert on_tf1 > on_tf0 + 0.1, (on_tf0, on_tf1, "companion must warm the gas")
    assert on_tf1 < ts0, (on_tf1, "gas cannot overshoot the solid birth temperature")
    assert off_tf1 <= off_tf0 + 1e-3, \
        f"no companion: TF must not gain ({off_tf0:.4f} -> {off_tf1:.4f})"
    assert abs(off_tf1 - off_tf0) < 0.2 * (on_tf1 - on_tf0), (off_tf1, on_tf1)


# ``test_companion_is_inert_without_the_mass_source`` retired with the OFF arm
# (2026-12-10): it needed a way to disable the mass source while keeping the
# enthalpy companion, and that switch no longer exists -- the source is always
# injected.  The companion's own ON/OFF behaviour is still pinned by
# ``test_source_without_companion_leaves_the_gas_cold`` above.


# ``test_companion_booked_against_the_capped_source`` retired with the cap
# ( feat/ax-remove-drho-cap): it pinned "clamping the mass clamps
# the heat" across cap=1e-4 vs 1e30.  With no clamp there is one source, and
# the companion's mass-proportionality is already pinned by
# test_source_without_companion_leaves_the_gas_cold's T/rho invariant.


# ── config path: basic.pyroMassSource / pyroMassSourceEnthalpy ────────────

class _Log:
    """Recorder for the loader's verdicts (``error`` fails the test)."""

    def __init__(self):
        self.infos, self.warnings = [], []

    def info(self, msg):
        self.infos.append(msg)

    def warning(self, msg):
        self.warnings.append(msg)

    def error(self, msg):
        raise AssertionError(f"loader error: {msg}")


def _cfg(chemistry=True, **basic):
    return {"basic": dict(basic),
            "module": {"chemistry": chemistry}}


def test_cap_key_is_refused_loudly():
    """The removed cap key must die loudly, not warn-and-ignore."""
    s = _solver(strict=True)
    with pytest.raises(ValueError, match="pyroMassSourceCap"):
        load_axis_closures(_cfg(pyroMassSourceCap=0.01), s, _Log())


def test_enthalpy_key_reaches_the_solver_and_loudly_disables():
    s = _solver(strict=True)
    assert s._pyro_mass_enthalpy is True, "default ON: the companion ships enabled"
    log = _Log()
    load_axis_closures(_cfg(pyroMassSourceEnthalpy=False), s, log)
    assert s._pyro_mass_enthalpy is False
    assert any("enthalpy companion" in m for m in log.infos)
    # Disabling it while injecting mass is a known-artificial regime: warn.
    assert any("WITHOUT its birth enthalpy" in m for m in log.warnings), log.warnings


def test_unset_strict_keys_still_state_their_effective_value():
    """§28.3's observability gap: with the defaults flipped to ON, an absent key
    no longer warns, so a leg's own log must still record which side of the flip
    it ran on — otherwise "the archive does not reproduce" has no witness."""
    s = _solver(strict=True)
    log = _Log()
    load_axis_closures(_cfg(), s, log)
    infos = "\n".join(log.infos)
    assert "strict pyrolysis mass source" not in infos
    assert ("pyrolysis mass-source enthalpy companion: True "
            "(basic.pyroMassSourceEnthalpy unset" in infos), infos


def test_default_consumes_drho_without_being_asked():
    """A19's verdict, now unconditional: a bare strict solver consumes drho."""
    s = _solver(strict=True)
    for _ in range(3):
        s.step()
    before = _rho_core(s).mean()
    s.drho.fill(_DRHO)
    s.step()
    assert float(_rho_core(s).mean() - before) == pytest.approx(_DRHO, rel=1e-4)


def test_the_post_stream_kernel_dispatches_only_on_strict():
    """A19 wired drho consumers INTO the plain AB kernel, so the flag's
    ON-by-default must not also deliver the post-stream injection there —
    that would create the same gas twice.  ``_step_ab`` gates the launch on
    ``strict_flow``; this pins that gate.

    Measured by the injection's own SIDE EFFECT, not by monkeypatching: the
    post-stream half is the only thing in the step that *consumes* ``drho``
    (it reads then zeroes each cell).  So filling ``drho`` and stepping leaves
    it cleared exactly when that half ran.  This also survives the dispatch
    point moving into the fused launch ``pyro_inject_and_reset_scalar_G`` --
    an earlier version patched ``flow.ab_inject_pyro_mass`` and broke when the
    two halves were merged, and a class-level patch is not an option either
    (Taichi guards ``@ti.data_oriented`` classes against attribute writes).

    Mass is deliberately NOT the observable: the plain kernel's own consumer
    sits behind ``ti.static(self.LBM.chemistry)``, so Δρ = 0 there either way.
    (The former legacy row retired with the format, which had its own source.)
    """
    #: the ("plain", False) row was REMOVED, not repaired.  The gate it pinned
    # ("must NOT open for plain") has no referent left -- one format remains
    # and the selector itself is gone, so the row count is deliberately not
    # restored with a synthetic format; that would be inventing coverage.
    s = _solver(strict=True)
    assert s.strict_flow is True
    assert not hasattr(s, "set_strict_flow")
    s.drho.fill(1.0e-3)
    s.step()
    left = float(np.abs(s.drho.to_numpy()).max())
    assert left == 0.0, "strict must consume drho in the post-stream launch"


#: test_the_scalar_zero_fill_half_runs_for_plain_too was
# REMOVED with the other plain legs.  It proved the fused launch's
# scalar zero-fill half runs even when the pyro half does not, using
# a plain case as the witness (plain's pyro half was wired in-kernel,
# not post-stream).  Plain was retired, so the witness is
# gone.
#
# REGISTERED COVERAGE GAP: the property is still real and is now
# unguarded in this module.  Re-witnessing it needs a second format
# whose pyro half is off, and no second format exists.  Do NOT
# fabricate a witness by re-adding a format; the guard belongs on the
# dispatch itself.


def test_the_bare_constructor_is_strict_and_has_no_format_selector():
    """No silent no-op: the ``basic.flowFormat`` key is refused by the config
    initializer for EVERY value now (the key itself was removed;
    test_ax_config_flow_format pins the loader refusal).  The closure loader
    cannot see a non-strict solver anymore, so the former "pyroMassSource on
    legacy is refused" test has no subject; what remains checkable is that the
    bare constructor is strict and the selector is gone."""
    s = _solver()
    assert s.strict_flow  # bare constructor = strict; non-strict cannot exist
    assert not hasattr(s, "set_strict_flow")
    assert not hasattr(s, "set_guo2009_flow")


def test_keys_on_a_non_axisymmetric_solver_warn():
    from LBM.LBM2D import LBM2DSolver

    lb = LBM2DSolver(8, 8, 1, dx=1.0, dt=1.0, isThermal=False, isChemical=False)
    assert not hasattr(lb, "set_pyro_mass_source")
    log = _Log()
    # pyroMassSource is a removed key now, so the axisymmetric-only warning is
    # pinned with a key that still is ax-only.
    load_axis_closures(_cfg(outletConvectiveMassConserving=True), lb, log)
    assert any("axisymmetric-only" in m for m in log.warnings), log.warnings



def test_gasstate_nonfix_dS_is_mass_fraction_not_kg_per_m3():
    """Gas-state non-FIX sp_dS is ΔY, not kg/m³; multiply by lam to get drho.

    The T03/T05 report (2026-12-02) read this field as kg/m³ and concluded an
    18.32 % residual plus a 2.3x M1 tar overcount. Both are a units artifact;
    see reviews/2026-12-02_T03_budget_units_correction.md in the doc repo.
    If anyone removes the /lam in _chemical.py, this gate goes red.
    """
    from LBM.util.flag import BC

    s = LBM2DAxialSolver(
        Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=0.1,
        isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    for f in range(4):
        s.set_TF_BC(f, BC.zeroGradient)
        s.set_TS_BC(f, BC.zeroGradient)
    s.set_specie("A", True, 1.0)      # solid -> FIX, sp_FIX_S is kg/m3
    s.set_specie("B", False, 1.0)     # fluid -> non-FIX, sp_S is a fraction
    for f in range(4):
        s.set_species_BC(f, BC.zeroGradient)
    s.reactions.add_reaction("A => B", A=0.15, Ea=0.0, Tmin=0.0,
                             deltaH=0.0, name="A-to-B")
    s.rho.fill(1.0); s.v.fill(0.0); s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    # TF_S is normalised: T = TF_v_ref + TF_S * TF_v_scale = 300 + 0.218*2000
    s.TF_S.fill((736.0 - s.TF_v_ref) / s.TF_v_scale)
    s.TS_S.fill((736.0 - s.TS_v_ref) / s.TS_v_scale)
    s.sp_FIX_S[0].fill(0.4); s.sp_S[0].fill(0.0)
    s._gas_p0 = 100000.0
    s._gas_R = 287.0
    s._p_eq_split_pressure = False
    s.init_simulation()
    for _ in range(5):
        s.step()

    sp = s.sp_dS[0].to_numpy().astype(np.float64)
    drho = s.drho.to_numpy().astype(np.float64)
    active = np.abs(sp) > 1e-12
    assert active.any(), "chemistry never ran: the gate would be vacuous"
    lam = s._gas_p0 / (s._gas_R * 736.0)
    ratio = float((drho[active] / sp[active]).mean())
    assert abs(ratio / lam - 1.0) < 0.02, (ratio, lam)
    assert lam == pytest.approx(0.4734131, rel=1e-5)
