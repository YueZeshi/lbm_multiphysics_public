"""门：darcy-high 高阻力道 × 压强-密度解耦格式（basic.pressureEvolution）。

这两条线在 之前**从未同时出现在一个算例或一条门里**：
`tests/axisym/test_ax_darcy_high.py` 只测阻力道（慢道、无产气源），
`tests/axisym/test_ax_pressure_evolution.py` 只测压强台账（快道、无多孔）。
本文件把两者接上，并钉住 实测到的三件事：

1. **两个开关互不排斥**：darcy-high 道（`poro_model = DARCY_HIGH` +
   dragSeedCompensation + darcyExactIntegrator）与压强-密度解耦
   （`basic.pressureEvolution` + `gasState` + `pressureSourceMomentum`）可以同时
   打开，两组标志各自独立（`_check_darcy_high_admissible` 只查 SLBM / strict
   population path / `_axis_drag_physical`，从不看 `_pres_on`）。
2. **高阻力是真的**：生产工况 DX=1e-3, DT=5e-3, mu=1.5e-5 ⇒ nu_lu=0.075；
   `porosity: 0.4` ⇒ eps=0.4；D_c=6e10 m^-2 ⇒ D_lu = D_c*dx^2 = 6e4 ⇒
   **beta = eps*nu_lu*D_lu = 1800**（经典道 2.5e6 ⇒ beta=0.075）。beta 只随
   DT*D_c 走、与网格无关，所以「加密网格就能过 6e10」在算术上就不成立。
3. **产气与高阻力接上以后账还是自洽的**：
   - 注入的格点增量走**唯一一本密度簿** `rho_lat * P0/(R T)`
     （`_core.py::_rho_phys`， 审计 D3 收口），**不是**压强台账
     公布的 `rho_g = p/(R T)`：台账的斜率 k/P0 ~ 6.1e-8，看不见格子里已经
     注入的质量，两本账在 rho_lat=1.5 处差 1.5 倍。门把这条钉死，**并且**
     钉住「台账播种前后同一个数」（旧实现在 `_p_seeded` 处翻面）。
   - 高阻力把局部速度压到 ~0，**注入动量账随之失效**（注入器读的是碰撞后的
     速度，beta=1800 时那个速度已经是 0）⇒ 高阻力道里
     `pressureSourceMomentum` 开与关给出同一个格点状态。这解释了 实测的 B/F 两条腿（6e10 + 新格式，开/关动量账）**逐位相同**。
   - 被困住的产气体积只能堆在格点载体里（rho_lat 上升），而压强台账是**读数**
     不是**泄压**：p_abs 只动 ~1e-4 Pa。格式不提供体积泄放，这条墙
     （D_c >~ 1e7）与旧格式同高。

为什么这些门有牙：
- 第 2 条把 beta 写成算式（eps*nu_lu*D_lu），门里两档 D_c 的速度衰减必须
  相差两个量级（实测 3.5e-2 vs 6.6e-5，540 倍）；阻力道没生效时两档读数相同 ⇒ 必红。
- 第 3 条第一条把密度簿口径钉死：rho_lat=1.5 时台账口径的注入量差 50 %，任何
  「拿公布的 rho_g 当分母」的写法必红；播种前后不一致的旧实现也必红。
- 第 3 条第二条把「动量账在高阻力下无效」钉死：经典道里开关两档的
  mz/mass 差 4.6e-2（= 局部速度），高阻力道里两档都是 0；哪一档反了都必红。
- 第 3 条第三条钉住**限制**而非能力：p_abs 不动是当前设计的判据（读数不是
  泄压），将来上体积源泄放机制时这条门会红，那是好事（要显式改判据）。

读数来源（，tree = develop + 本次改动）：
``。
"""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, PORO_MODEL, STREAMING_MODEL

NR, NZ = 8, 6
DX, DT = 1.0e-3, 5.0e-3
MU = 1.5e-5                       # 736 K 生产腿的黏度
NU_LU = MU * DT / DX ** 2         # 0.075
POROSITY = 0.4                    # 736 K 生产腿的 porosity（eps = 1 - solid）
P0 = 101325.0
R_GAS = 296.9443
T_REF = 305.0
T_SCALE = 1700.0
DARCY_HIGH = 6.0e10               # m^-2（Zuk Table 的 D_c）
DARCY_CLASSIC = 2.5e6             # m^-2（经典腿回退后的值）
U0 = 0.05                         # 初始轴向速度（格点单位）

E9 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
               [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)


def _solver(darcy, high_lane, source_momentum=True, u0=U0):
    """One fresh ax solver: 8x6, real production DX/DT/viscosity, porous.

    A FRESH solver per call is mandatory, not hygiene: the injector's
    momentum branch is `ti.static(self._pres_on and self._pres_source_momentum)`,
    so the branch is baked into the compiled kernel at the first call.  Re-arming
    the same solver with `source_momentum=False` would silently keep the
    momentum-carrying kernel (measured: the two variants then gave
    identical G_buffer).  Each solver also gets its own `ti.init`.
    """
    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1) * DX, Ly=float(NZ) * DX, nz=NZ, dx=DX, dt=DT,
        isPoro=True, isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    s.set_viscosity(MU)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.drho.fill(0.0)
    s.solid.fill(1.0 - POROSITY)       # eps = 1 - solid = POROSITY
    s.coefForchheimer.fill(0.0)
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.init_field(s.TF_S, 0.0)
    s.init_field(s.TS_S, 0.0)
    mask = np.full(s.solid.shape, 1.0, dtype=np.float32)
    if high_lane:
        s.set_poro_Darcy_high(mask, darcy)
    else:
        s.set_poro_Darcy(mask, darcy)
    s.set_gas_state(P0, R_GAS, T_REF)
    s.set_pressure_evolution(True, source_momentum=source_momentum)
    s.init_simulation()
    if u0:
        uv = np.zeros((NR, NZ, 3), dtype=np.float32)
        uv[:, :, 1] = u0
        s.v.from_numpy(uv)
        s.v_raw.from_numpy(uv)
        s.flow.init_flow_strict()
    return s


def _beta(darcy):
    """beta = eps * nu_lu * D_lu  (the drag rate the collision applies)."""
    return POROSITY * NU_LU * (darcy * DX ** 2)


# ── 1. 两个开关可以同时武装 ──────────────────────────────────────────────

def test_high_drag_lane_arms_next_to_the_pressure_format():
    s = _solver(DARCY_HIGH, high_lane=True)
    assert s.poro_model == PORO_MODEL.DARCY_HIGH, (
        f"darcy-high must arm PORO_MODEL.DARCY_HIGH, got {s.poro_model}")
    assert s._drag_seed_compensation is True, (
        "darcy-high must arm the A22 derived drag velocity "
        "(dragSeedCompensation); it owns the high-Darcy wall")
    assert s._drag_exact_expint is True, (
        "darcy-high must arm the exact exponential integrator "
        "(darcyExactIntegrator); the Padé map flips sign for beta > 2")
    assert s._pres_on is True, "basic.pressureEvolution must be armed"
    assert s._pres_source_momentum is True, (
        "pressureSourceMomentum must default ON with the pressure format")
    # Teeth: the default solver arms none of them.
    t = _solver(DARCY_CLASSIC, high_lane=False, u0=0.0)
    assert t.poro_model == PORO_MODEL.DARCY, (
        f"the plain Darcy lane must stay PORO_MODEL.DARCY, got {t.poro_model}")
    assert t._drag_seed_compensation is False and t._drag_exact_expint is False, (
        "the plain lane must not arm the high-Darcy hooks")


# ── 2. 高阻力真的作用在速度上 ────────────────────────────────────────────

def test_high_drag_damps_the_velocity_orders_of_magnitude_more():
    beta_high = _beta(DARCY_HIGH)
    beta_classic = _beta(DARCY_CLASSIC)
    assert beta_high > 1000.0 and 0.01 < beta_classic < 1.0, (
        f"the fixture's beta arithmetic moved: beta_high={beta_high} "
        f"beta_classic={beta_classic}")

    hi = _solver(DARCY_HIGH, high_lane=True)
    for _ in range(5):
        hi.step()
    u_high = float(np.abs(hi.v.to_numpy()[:, :, 1]).max())

    lo = _solver(DARCY_CLASSIC, high_lane=False)
    for _ in range(5):
        lo.step()
    u_classic = float(np.abs(lo.v.to_numpy()[:, :, 1]).max())

    assert u_classic > 0.3 * U0, (
        f"the classic leg must keep its flow after 5 steps, got {u_classic:.3e} "
        f"(the fixture is broken, not the drag)")
    assert u_high < 0.01 * u_classic, (
        f"beta={beta_high:.0f} must damp the axial velocity orders of magnitude "
        f"more than beta={beta_classic:.3f}: measured {u_high:.3e} vs "
        f"{u_classic:.3e} (ratio {u_high / u_classic:.3e})")
    assert u_high < 0.01 * U0, (
        f"the high-Darcy lane must reach a near standstill, got {u_high:.3e}")


# ── 3a. 注入的格点增量走唯一一本密度簿（rho_lat*P0/RT），不是台账的 rho_g ───

def test_mass_source_conversion_follows_the_one_density_book():
    """The conversion book is ``rho_lat * P0/(R T)`` -- the ledger is a readout. 审计 D3 收口成唯一一本账：格子的 rho 载着化学已经注入的质量，
    所以真实密度必须是 ``rho_lat * P0/(R_mix T)``；压强台账公布的
    ``rho_g = p_abs/(R T)`` 的斜率 k/P0 ~ 6.1e-8，**看不见**格子里已注入的
    质量，两者在 rho_lat=1.5 处差 1.5 倍。旧实现在 `_p_seeded` 处还会翻面
    （播种前用映射、播种后用台账），所以门同时钉住「播种前后同一个数」。
    """
    s = _solver(DARCY_HIGH, high_lane=True, u0=0.0)

    def push_rho(value=1.5):
        # Push the lattice density away from 1 so the two maps disagree by
        # rho_lat.  It has to be re-pushed before the second injection: the
        # injector's macro update rewrites `rho` from the populations (1.0).
        s.rho.from_numpy(np.ones((NR, NZ), dtype=np.float32) * value)

    drho_phys = 1.0e-3
    cell = (3, 2)

    def inject():
        g0 = s.G_buffer.to_numpy().copy()
        s.drho.fill(0.0)
        s.drho[cell] = drho_phys
        # Read the carrier density BEFORE the injector runs: the injector ends
        # with a macro update, so afterwards `rho` is the populations' density
        # again (1.0 here), not the 1.5 the fixture pushed in.
        rho_lat = float(s.rho.to_numpy()[cell])
        s.pyro_inject_and_reset_scalar_G()
        dg = (s.G_buffer.to_numpy() - g0)[cell]
        r_cell = float(s.r_field.to_numpy()[cell[0]])
        return float(dg.sum()) / r_cell, rho_lat

    # BEFORE the pressure seed: the published ledger is still empty.
    push_rho()
    drho_lat_before, rho_lat_before = inject()

    s._ensure_pressure_seeded()
    push_rho()
    s.ab_pressure_evolution_step()          # republish p / rho_g at rho_lat=1.5

    T = T_REF
    k = (P0 / (R_GAS * T)) * (DX / DT) ** 2 / 3.0
    rho_g_ledger = (P0 + k * 0.5) / (R_GAS * T)
    rho_g_archived = 1.5 * P0 / (R_GAS * T)
    published = float(s._p_rho_g.to_numpy()[cell])
    assert abs(published - rho_g_ledger) < 1e-5 * rho_g_ledger, (
        f"the published rho_g must be the ledger value {rho_g_ledger:.6f}, got "
        f"{published:.6f}")
    assert abs(rho_g_archived / rho_g_ledger - 1.5) < 1e-6, (
        "the archived map must differ by exactly rho_lat=1.5 here, otherwise "
        "this gate has no teeth")

    drho_lat_after, rho_lat_after = inject()

    # ONE book: the same number before and after the pressure seed.
    assert abs(drho_lat_before / drho_lat_after - 1.0) < 1e-4, (
        "the conversion must not flip at the pressure seed "
        f"(before={drho_lat_before:.6e}, after={drho_lat_after:.6e}); the old "
        "implementation fell back to the map before seeding and used the "
        "published ledger after it")
    assert abs(rho_lat_before - 1.5) < 1e-3 and abs(rho_lat_after - 1.5) < 1e-3, (
        f"the fixture needs both injections at rho_lat=1.5, got "
        f"{rho_lat_before:.4f} and {rho_lat_after:.4f}")

    expect_one = drho_phys / (rho_lat_after * P0 / (R_GAS * T))
    expect_ledger = drho_phys / rho_g_ledger
    assert abs(drho_lat_after / expect_one - 1.0) < 1e-4, (
        f"the injected lattice increment must be drho/(rho_lat*P0/(R T)) = "
        f"{expect_one:.6e}, measured {drho_lat_after:.6e}")
    assert abs(drho_lat_after / expect_ledger - 1.0) > 0.3, (
        "dividing by the PUBLISHED rho_g would inject a different amount (the "
        "two books differ by exactly rho_lat=1.5, i.e. 33 %); the gate must "
        "discriminate it")
    assert rho_lat_before > 1.0 and rho_lat_after > 1.0, (
        f"the fixture needs rho_lat > 1, got {rho_lat_before:.4f}")


# ── 3b. 高阻力把注入动量账吃掉（开与关等价）─────────────────────────────

def _inject_momentum_ratio(s, drho_phys=1.0e-3, cell=(3, 2)):
    s._ensure_pressure_seeded()
    g0 = s.G_buffer.to_numpy().copy()
    s.drho.fill(0.0)
    s.drho[cell] = drho_phys
    v_local = float(s.v.to_numpy()[cell][1])
    s.pyro_inject_and_reset_scalar_G()
    dg = (s.G_buffer.to_numpy() - g0)[cell]
    mass = float(dg.sum())
    mz = float((dg * E9[:, 1]).sum())
    return v_local, mz / mass


def test_high_drag_neutralizes_the_injection_momentum_book():
    # Classic drag: the momentum book is visible -- the newborn gas carries the
    # local velocity (and with the book OFF it is pure mass).
    classic_on = _solver(DARCY_CLASSIC, high_lane=False, source_momentum=True)
    for _ in range(1):
        classic_on.step()
    v_local, ratio_on = _inject_momentum_ratio(classic_on)
    assert abs(ratio_on - v_local) < 1e-3 * max(abs(v_local), 1e-9), (
        f"the classic lane must carry the local velocity in the source: "
        f"mz/mass={ratio_on:.6e} vs u={v_local:.6e}")
    assert abs(v_local) > 1e-3, (
        f"the fixture needs a non-zero local velocity, got {v_local:.3e}")

    classic_off = _solver(DARCY_CLASSIC, high_lane=False, source_momentum=False)
    classic_off.step()
    _, ratio_off = _inject_momentum_ratio(classic_off)
    assert ratio_off == 0.0, (
        f"with the momentum book OFF the source must be pure mass, got "
        f"mz/mass={ratio_off:.6e}")

    # High drag: the collision has already crushed the local velocity before
    # the injector reads it, so the book has nothing left to carry.
    high_on = _solver(DARCY_HIGH, high_lane=True, source_momentum=True)
    high_on.step()
    v_high, ratio_high_on = _inject_momentum_ratio(high_on)
    assert abs(v_high) < 1e-6 * U0, (
        f"the high-Darcy lane must have crushed the local velocity, got "
        f"{v_high:.3e}")

    high_off = _solver(DARCY_HIGH, high_lane=True, source_momentum=False)
    high_off.step()
    _, ratio_high_off = _inject_momentum_ratio(high_off)
    assert ratio_high_on == 0.0 and ratio_high_off == 0.0, (
        "under the high drag the injection momentum book must be invisible "
        f"(ON={ratio_high_on:.6e}, OFF={ratio_high_off:.6e}); this is why the "
        "6e10 production legs with the book on/off came out bit-identical")


# ── 3c. 被困住的产气体积：载体饱和，而压强台账是读数不是泄压 ───────────

def test_trapped_gas_saturates_the_carrier_while_the_pressure_stays_flat():
    """The decoupled format is a READOUT of the carrier, not a relief valve.

    With the high drag the newborn gas cannot leave the porous cell (the
    velocity it would need is crushed), so the lattice carrier absorbs the
    volume: rho_lattice climbs in the cell it was born in while p_abs stays on
    P0 to within 1e-3 Pa.  This is the wall the 6e10 leg hits -- the format
    does not lift it.

    The contrast arm (classic D_c = 2.5e6) is the teeth: there the gas is
    NOT trapped, the source cell ends up BELOW 1 (measured 0.991956 vs
    1.002165), so a solver that quietly dropped the drag would make the two
    arms equal and go red.
    """
    def run(darcy, high_lane):
        s = _solver(darcy, high_lane=high_lane, u0=0.0)
        s._ensure_pressure_seeded()
        for _ in range(20):
            s.drho.fill(0.0)
            s.drho[3, 2] = 1.0e-3          # kg/m3, born in cell (3, 2)
            s.step()
        return s

    high = run(DARCY_HIGH, high_lane=True)
    rho = high.rho.to_numpy()
    p = high._p_abs.to_numpy()
    rho_g = high._p_rho_g.to_numpy()
    assert np.all(np.isfinite(rho)) and np.all(np.isfinite(p)), (
        "the combination must stay finite")
    assert rho[3, 2] > 1.001, (
        "the trapped gas must pile up in the carrier where it was born, "
        f"rho[3,2]={rho[3, 2]:.6f} (measured 1.002165 on 2026-10-22; the "
        "fixture is broken if the gas left the cell)")
    assert np.abs(p - P0).max() < 1.0e-3, (
        "the pressure ledger is a readout: the trapped volume must NOT show up "
        f"as a physical pressure rise, measured max|dp|={np.abs(p - P0).max():.3e} Pa")
    assert rho_g.min() > 0.0, "rho_g must stay positive"

    classic = run(DARCY_CLASSIC, high_lane=False)
    rho_c = classic.rho.to_numpy()
    assert rho_c[3, 2] < rho[3, 2] - 1.0e-4, (
        "the classic lane must let the newborn gas leave the cell -- that is "
        f"what makes the trapping a DRAG effect and not a fixture artefact: "
        f"classic rho[3,2]={rho_c[3, 2]:.6f} vs high rho[3,2]={rho[3, 2]:.6f}")
