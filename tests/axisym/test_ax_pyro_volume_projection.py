"""产气体积源投影的守恒与配置契约门（feat/ax-pyro-volume-projection）。

这套投影把产气"体积"交给 div(rho*u) 携带：注入核只写密度增量（动量为零），
随后解 div(rho*grad phi) = d 并把 du = grad(phi) 以 Guo 二阶形式写回 G_buffer。
目的是消掉热腿的「产气源过载弱可压压强载体」（rho_max -> 2.6、t>=783K NaN）。

本门覆盖三件事，全部零长程仿真：
1. 守恒恒等式：位移项 `r*rho*w_q*(3 e_q·du + (4.5 (e_q·du)^2 - 1.5 du^2)*scale)`
   对 q 求和必须为零 —— D2Q9 的 sum_q w_q e_q = 0 且 sum_q w_q (e_q·du)^2 = du^2/3
   （c_s^2 = 1/3），故 4.5/3 - 1.5 = 0。投影**只加速度、不加不减质量**。
2. 配置契约：与 pyroMassSourceTCalib 互斥（两者都缩放注入体积）、非严格路径拒绝。
3. 活性腿：给了非零需求场后 phi 必须发散、du 必须非零（否则门是空命题）。
"""
import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 12, 8
W9 = np.array([4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
               1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0])
E9 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
               [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)


def _solver(**kw):
    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=False, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, **kw,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    s.set_specie("wood", True, 18.0, is_solid=True)
    s.set_specie("N2", False, 28.0)
    s.set_inert_specie("N2")
    for f in range(4):
        s.set_specie_BC("N2", f, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.sp_FIX_S[0].fill(1.0)
    s.sp_S[0].fill(1.0)
    s.init_simulation()   # seeds G_buffer / G_comp; without it the buffer is
                          # all zeros and a relative conservation check has no
                          # scale to divide by (it compares f32 noise to 0).
    return s


# ── 1. 守恒恒等式 ────────────────────────────────────────────────────────

def test_displacement_sum_is_exactly_mass_neutral():
    """sum_q w_q * (3 e·du + (4.5 (e·du)^2 - 1.5 du^2) scale) == 0.

    This is what makes the projection a pure velocity injection.  If it ever
    stops holding, every armed step silently creates or destroys mass.
    """
    rng = np.random.default_rng(0)
    for _ in range(200):
        du = rng.normal(size=2)
        for scale in (0.0, 1.0, 0.6):
            eu = E9 @ du
            shift = 3.0 * eu + (4.5 * eu * eu - 1.5 * float(du @ du)) * scale
            total = float((W9 * shift).sum())
            assert abs(total) < 1e-12, (
                f"displacement is not mass-neutral: sum = {total:.3e} "
                f"(du={du}, scale={scale})"
            )


def test_displacement_momentum_book_is_r_rho_du_not_zero():
    """The OTHER half of the same identity, which until now had no gate at all.

    The twin leg above pins the MASS book: sum_q w_q (3 e·du + ...) == 0.  Nobody
    ever wrote down the momentum book, so let it be assumed rather than checked:

        sum_q e_q w_q (3 e_q·du)       = r*rho*du        (NOT zero)
        sum_q e_q w_q (e_q·du)^2 term  = 0                (odd in e)

    The displacement is `feq(rho, u+du) - feq(rho, u)`'s first-order part, so a
    momentum book of exactly `r*rho*du` is the GUO format working as designed --
    this leg exists to make that a checked fact instead of a latent assumption.

    Why it matters even though it measured at zero impact on the 688 K leg
    (projection ON/OFF read identical u_max to 6 digits, see
    ): the quantity is
    unbounded by construction.  It only reads zero because `demand: source` keeps
    the demand small on that leg.  Arm `expansion`, use a hotter leg, or turn
    `mobility` off and the same kernel injects a different amount with nothing
    downstream to remove it.  A latent book of this shape is exactly what the
    repository ledger calls an un-wired knob: nobody will find it by reading the
    docstring, which says "pure velocity injection" and means only the mass half.

    The sign check is the point, not the magnitude: `du` and the injected momentum
    must have the SAME direction, which is what distinguishes a momentum book from
    an isotropic one.
    """
    rng = np.random.default_rng(1)
    for _ in range(200):
        du = rng.normal(size=2)
        for scale in (0.0, 1.0, 0.6):
            eu = E9 @ du
            shift = 3.0 * eu + (4.5 * eu * eu - 1.5 * float(du @ du)) * scale
            q = W9 * shift
            mom = E9 * q[:, None]
            mom = mom.sum(axis=0)          # (2,) == r*rho*du with r=rho=1
            got = np.array([float(mom[0]), float(mom[1])])
            want = du                      # 3 * cs^2 * du = 3 * (1/3) * du
            assert np.allclose(got, want, rtol=1e-12, atol=1e-12), (
                f"momentum book is not r*rho*du: got {got}, want {want} "
                f"(du={du}, scale={scale})"
            )
            assert float(got @ du) > 0.0, (
                "the injected momentum must be ALIGNED with du; an anti-aligned "
                "book would mean the projection is fighting its own demand"
            )


def test_projection_leaves_density_unchanged():
    """End-to-end: rho = sum(G)/r must be untouched by the whole projection call."""
    s = _solver()
    s.set_pyro_projection(True, iters=200)
    # a synthetic, non-trivial demand so the solve actually does something
    r = s.r_field.to_numpy()[:, None]
    demand = (0.05 * (1.0 + 0.3 * r) * np.ones((1, NZ))).astype(np.float32)

    G_before = s.G_buffer.to_numpy()          # (nr, nz, 9)
    Gsum_before = G_before.sum(axis=2)
    rho_now = Gsum_before / r

    s._pyro_demand.from_numpy(demand)
    for _ in range(200):
        s.flow.ab_pyro_projection_jacobi()
        s.flow.ab_pyro_projection_swap()
    s.flow.ab_pyro_projection_zeromean()
    s.flow.ab_pyro_projection_apply()

    rho_after = s.G_buffer.to_numpy().sum(axis=2) / r
    scale = float(np.abs(rho_now).max())
    assert np.abs(rho_after - rho_now).max() < 1e-5 * scale, (
        "the projection changed the density field: max |drho| = "
        f"{np.abs(rho_after - rho_now).max():.3e} on a scale of {scale:.3e}. "
        "It must inject velocity only."
    )


# ── 2. 配置契约 ───────────────────────────────────────────────────────────

def test_projection_allocates_scratch_fields():
    s = _solver()
    assert s._pyro_phi is None, "fields must not exist before arming (lazy alloc)"
    s.set_pyro_projection(True, iters=64)
    for name in ("_pyro_phi", "_pyro_phi_new", "_pyro_demand"):
        assert getattr(s, name) is not None, f"{name} was not allocated"
    assert s._pyro_projection is True
    assert s._pyro_projection_iters == 64


def test_projection_defaults_to_off():
    s = _solver()
    assert s._pyro_projection is False, (
        "the projection must default OFF: it changes the flow trajectory and "
        "every archived leg was recorded without it"
    )


def test_the_retired_tcalib_knob_raises_and_names_its_replacement():
    """`pyroMassSourceTCalib` was retired (ideal-gas gas state).

    It was a fitted multiplier whose sign was OPPOSITE to the ideal-gas volume
    response it claimed to implement, and it broke the species/continuity mass
    identity.  These two legs used to assert a mutual-exclusion contract against
    a knob that no longer exists, which left the DEFAULT lane of this file red
    without anybody noticing: the tests died inside `set_pyro_mass_tcalib`,
    before ever reaching the projection.

    The contract worth pinning now is the retirement itself: the setter must
    refuse, and it must name the derived replacement so someone migrating a leg
    is told what to write instead.
    """
    s = _solver()
    with pytest.raises(ValueError, match="retired"):
        s.set_pyro_mass_tcalib(305.0)
    with pytest.raises(ValueError, match="gasState"):
        s.set_pyro_mass_tcalib(305.0)


def test_projection_arms_with_no_legacy_volume_knob_involved():
    """The projection's volume contract is now `pyroVolumeProjection` alone.

    Nothing else scales the injected volume, so there is no second knob to
    exclude -- which is why the old mutual-exclusion leg is gone rather than
    rewritten.
    """
    s = _solver()
    s.set_pyro_projection(True, iters=64)      # must NOT raise
    assert s._pyro_projection is True
    assert s._pyro_projection_iters == 64


def test_projection_rejects_non_strict_paths():
    """SLBM / plain / legacy cannot honour it -> reject, never silently no-op."""
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=False, streaming_model=STREAMING_MODEL.SLBM,
        collision_model=COLLISION_MODEL.BGK,
    )
    with pytest.raises(ValueError, match="strict"):
        s.set_pyro_projection(True)


def test_iters_must_be_positive():
    s = _solver()
    with pytest.raises(ValueError, match="iters"):
        s.set_pyro_projection(True, iters=0)


def test_relaxation_scales_the_applied_displacement():
    """TEETH for `basic.pyroVolumeProjectionRelaxation` (under-relaxation of `du = alpha*grad(phi)`).

    The knob is a Python float read at TRACE time, so it must be set before the first
    `ab_pyro_projection_apply` -- a fresh solver per alpha, as the loader does.  Two assertions,
    and the second is the one with teeth: the displacement must be SMALLER at alpha = 0.1, not
    merely different (a constant-folded or cached kernel would make them bit-identical, which is
    exactly the假读数 this leg exists to prevent -- measured once already by reading a stale `v`).
    """
    def displacement(alpha: float) -> np.ndarray:
        s = _solver()
        s.set_pyro_projection(True, iters=100)
        s._pyro_projection_alpha = alpha          # before the first trace
        demand = np.zeros((NR, NZ), dtype=np.float32)
        demand[0, :] = 1.0                        # concentrated at the axis -> real gradient
        s._pyro_demand.from_numpy(demand)
        before = s.G_buffer.to_numpy().copy()
        for _ in range(100):
            s.flow.ab_pyro_projection_jacobi()
            s.flow.ab_pyro_projection_swap()
        s.flow.ab_pyro_projection_apply()
        return s.G_buffer.to_numpy() - before

    full = float(np.abs(displacement(1.0)).max())
    relaxed = float(np.abs(displacement(0.1)).max())
    assert full > 0.0, "the projection moved nothing at alpha = 1.0 -- the leg is vacuous"
    assert relaxed > 0.0, "alpha = 0.1 froze the correction instead of scaling it"
    assert relaxed < full, (
        "the displacement did not shrink with alpha -- the knob is not reaching the kernel "
        f"(full {full:.6e} vs relaxed {relaxed:.6e})"
    )


def test_loader_rejects_relaxation_outside_the_unit_interval():
    """The loader contract: alpha > 1 amplifies the very loop gain the knob exists to tame."""
    from LBM.app import run_case
    from LBM.config._case_factory import build_case

    def cfg_with(alpha):
        cfg = build_case(dim=2, axisym=True, nx=8, ny=8, arch="cpu",
                         bc={"left": "symmetric", "right": "wall",
                             "up": "periodic", "down": "periodic"},
                         body_force=[0.0, 0.0, 0.0], temperature=False, precision="f64")
        cfg["outputControl"]["vtk"]["interval"] = 1e9
        cfg["outputControl"]["log"]["interval"] = 1e9
        cfg["basic"]["pyroVolumeProjectionRelaxation"] = alpha
        return cfg

    for bad in (1.5, 0.0, -0.5):
        with pytest.raises(ValueError, match="outside"):
            run_case(cfg_with(bad), steps=0)
    run_case(cfg_with(1.0), steps=0)              # the historical value must stay legal


# ── 3. 活性腿 ────────────────────────────────────────────────────────────

def test_nonzero_demand_actually_moves_the_velocity():
    """Liveness: with a demand present, phi must develop and du must be non-zero."""
    s = _solver()
    s.set_pyro_projection(True, iters=200)
    # demand concentrated at the axis -> a genuine radial gradient to solve for
    demand = np.zeros((NR, NZ), dtype=np.float32)
    demand[0, :] = 1.0
    s._pyro_demand.from_numpy(demand)
    for _ in range(200):
        s.flow.ab_pyro_projection_jacobi()
        s.flow.ab_pyro_projection_swap()
    phi = s._pyro_phi.to_numpy()
    assert np.abs(phi).max() > 1e-6, "phi stayed zero on a non-zero demand"
    assert phi.std() > 0.0, "phi became spatially constant (zero mode only)"
    # Axis row: du_r uses the ONE-SIDED gradient phi[1]-phi[0], matching the
    # `im = max(i-1, 0)` stencil the Jacobi operator actually uses.  It is
    # generally NON-zero — that is the point of the fix: forcing it to zero
    # discarded the solve's radial correction, the achieved divergence at i=0
    # stopped matching the demand, and the leg diverged (NaN at i=0 within 100
    # steps).  What must hold is that the two agree, which the kernel does by
    # construction; here we only pin that it is not identically zero.
    assert not np.allclose(phi[1, :] - phi[0, :], 0.0)


def test_zero_source_must_be_a_no_op_for_the_source_demand():
    """The contract that `demand="source"` exists to satisfy: no gas, no touch.

    This is the regression floor the whole mode was born for.  The archived
    ``residual`` form asks the projection to remove the divergence the DEVELOPED
    field already carries, so with ``drho == 0`` it still reprojects -- measured:
    step-0 inlet ``u_max`` 0.05000 -> 0.06084 (+22 %) on a step where chemistry has
    not started at all, and NaN by index 5000.  The source form drops that
    feedback, so on the SAME fixture it must leave ``G_buffer`` bit-identical.

    Bit-level, not tolerance: the claim is "the solve produced phi == 0", and a
    non-zero phi would move every population even if the effect were small.
    """
    s = _solver()
    s.set_pyro_projection(True, iters=64, demand="source")
    s.rho.fill(1.0)
    s.flow.ab_pyro_projection_prepare_source()
    demand = s._pyro_demand.to_numpy()
    assert np.abs(demand).max() == 0.0, (
        f"the source demand must be identically zero when nothing is produced, "
        f"got max|{np.abs(demand).max():.3e}|"
    )
    before = s.G_buffer.to_numpy().copy()
    s.flow.ab_pyro_projection_solve_apply(64)
    after = s.G_buffer.to_numpy()
    assert np.array_equal(before, after), (
        "zero source must be a bit-identical no-op; max|delta| = "
        f"{np.abs(after - before).max():.3e}"
    )


def test_the_source_demand_carries_a_real_non_zero_demand():
    """Liveness twin of the no-op leg above: a source MUST move the buffer.

    A gate that only ever sees "nothing happened" is a decoration.  The fixture
    arms the same zero gas state the no-op leg uses, then injects into the axis
    row only, and asserts the projection responds.
    """
    s = _solver()
    s.set_pyro_projection(True, iters=64, demand="source")
    s.rho.fill(1.0)
    src = np.zeros((NR, NZ), dtype=np.float32)
    src[0, :] = 1.0e-3            # axis row only: a genuine radial gradient
    s.drho.from_numpy(src)
    s.flow.ab_pyro_projection_prepare_source()
    assert np.abs(s._pyro_demand.to_numpy()).max() > 0.0, (
        "a non-zero injection produced a zero source demand"
    )
    before = s.G_buffer.to_numpy().copy()
    s.flow.ab_pyro_projection_solve_apply(64)
    delta = np.abs(s.G_buffer.to_numpy() - before).max()
    assert delta > 0.0, (
        "a non-zero source demand left G_buffer bit-identical, so the liveness "
        "leg above would pass on a dead projection"
    )


# ── 4. `_PYRO_RHO_FLOOR` 的语义（census X 候选：有机核记录、无门）────────
#
# 事故记录在 `_flow.ab_pyro_projection_jacobi` 的注释里：原先分母写
# `ti.max(rho, EPS)`（EPS = 1e-12），而弱可压格式里"ρ 轻微为负是常事"，
# 于是那些格落到 1e-12，`demand/(4*rr)` 变成 ~1e11 —— 实测第 0 步
# `phi max = 1.39e12` → `rho max = 3.3e13` → NaN。
#
# 也就是说：**这个地板不是防除零，是正则化下限**（名义密度的一个分数）。
# 把它"简化"回 EPS 就等于把已修好的事故装回去，而原来的门一道也看不见
# （census 读数：test mentions = 0）。下面两条把它钉住。

def test_pyro_rho_floor_is_a_fraction_of_nominal_density_not_a_epsilon():
    from LBM.LBM_ax._flow import _PYRO_RHO_FLOOR

    assert _PYRO_RHO_FLOOR > 1e-3, (
        f"_PYRO_RHO_FLOOR = {_PYRO_RHO_FLOOR!r} has been pushed towards a "
        f"machine epsilon; the 2026-09-30 incident was exactly that floor "
        f"being replaced by EPS=1e-12, which turned a divide-by-zero guard "
        f"into a ~1e11 potential (phi 1.39e12 -> rho 3.3e13 -> NaN at step 0). "
        f"It must stay a FRACTION of the nominal lattice density."
    )


def test_a_slightly_negative_density_does_not_blow_up_the_jacobi_solve():
    """Reproduces the incident's precondition and pins the outcome.

    A single cell pushed slightly negative (which the weakly-compressible
    format does routinely) must leave the solve finite and bounded.  The
    failure signature was NOT a NaN from division -- it was phi ~ 1e12, i.e. the
    solve "succeeded" numerically and the density readout exploded a step later.
    So the assertion is on the MAGNITUDE, not merely on finiteness.
    """
    s = _solver()
    s.set_pyro_projection(True, iters=64)
    rho = s.rho.to_numpy().copy()
    rho[NR // 2, NZ // 2] = -1.0e-4          # slightly negative, as in the wild
    s.rho.from_numpy(rho.astype(np.float32))
    demand = np.zeros((NR, NZ), dtype=np.float32)
    demand[:, :] = 1.0e-3
    s._pyro_demand.from_numpy(demand)
    for _ in range(64):
        s.flow.ab_pyro_projection_jacobi()
        s.flow.ab_pyro_projection_swap()
    phi = s._pyro_phi.to_numpy()
    assert np.all(np.isfinite(phi)), "the solve went non-finite on a -1e-4 density"
    assert np.abs(phi).max() < 1.0e3, (
        f"phi reached {np.abs(phi).max():.3e} on a -1e-4 density -- this is the "
        f"incident signature (1.39e12), so the floor is no longer regularising"
    )
