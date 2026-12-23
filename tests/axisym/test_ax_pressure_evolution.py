"""门：显式绝对压力 / 真实气体密度（basic.pressureEvolution，路线1）。

路线1 把「产气体积去哪」从全局 Poisson 投影换成显式的 p / rho_g 台账：
    p = P0 + k(T)*(rho_lattice - 1)，k(T) = rho_ref(T)*u_ref^2/3（仿射映射：LBM 里
    真正的压力变量就是格点密度，斜率由单位换算定 —— rho_ref(T) = P0/(R_mix T) 取
    该格自己的温度（ 修正：斜率曾冻结在 T_ref 上，与注入口径的局地密度
    差 T/T_ref，620 K 腿实测 2.03×）、u_ref = dx/dt；格点连续性就是压力方程，
    显式、无 Poisson、无迭代），
    rho_g = p/(R_mix T) 是真实气体密度（∝1/T，与格点载体解耦）。
本文件钉住以下几条，全部零长程仿真（8x6 网格、几步内核）：

1. **仿射映射与定点**：seed 时 rho == 1 ⇒ p 恰好等于 P0，且 p 对 rho 的斜率必须
   == k(T)（rho 偏 1 个格点单位就涨 k，不是涨 P0 —— 旧口径 p = P0*rho 在这里差 6 个
   量级，这一条直接把它否掉）；无源无流时 p 逐位不动。
2. **源→压强的声速口径**：定容、均匀产气源下，注入的 kg/m3 换成格点密度后 p 每步
   涨 k*mdot/rho_ref = u_ref^2*mdot/3（不是 R*T*mdot —— 那是旧 p = P0*rho 口径的
   产物），rho_g 按 EOS 同步涨；与解析式 p = P0 + N*(u_ref^2/3)*mdot 对齐。
3. **p / rho_g 解耦**：u = 0、无源、T 升 2 倍时 p 不动、rho_g 按 T_old/T_new 掉。
   第一版把这条写成「密封胞 p/T = const」（显式 GPE），在 688 K 实腿上 400 步
   p 从 1e5 走到 7.9e10 Pa —— 格点速度不读 p，密封胞沿 p/T 立刻与流动脱钩。
4. **散度口径**：内核的柱坐标 div(u) 与宿主参考实现逐格一致（面半径 (i+1)dx、
   r_cell=(i+0.5)dx、轴面/外壁面通量零、z 面算术平均 —— R29 的口径）。
5. **注入动量账**：pressureSourceMomentum 开时 Σ_q ΔG e_q / Σ_q ΔG == u；
   关时 Σ_q ΔG e_q == 0（纯质量注入 = 历史口径）。
6. **配置契约**：缺 gasState / 缺温度 / 与投影同开 都响亮失败；referenceTemperature
   是可选声明（不再进斜率），声明与否不改变 p 的映射。

为什么这些门有牙：第 1 条把斜率钉死（P0*rho 与 P0 + k(rho-1) 在 rho=1+1e-3 处
相差 1e8 倍，任何「p 只是 rho 的贴图」的实现必红）；第 2、3 条的解析值来自压力
方程本身；第 5 条的判据与 theta 无关（Σ w (e·u) e = theta/3 u ⇒ 3/theta * theta/3
= 1），所以它在变声速打开时也成立（TDW 于 退役删除，此句保留作历史口径）。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 8, 6
DX = DT = 1.0
P0 = 101325.0
R_GAS = 297.0            # N2, Ru/M [J/(kg K)]
T_REF = 300.0
T_SCALE = 1700.0

E9 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
               [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)


def _solver(gas_state=True, thermal=True, arm=None, init=True):
    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=DX, dt=DT,
        isThermal=thermal, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    if thermal:
        s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
        s.set_solid_Trange([T_REF, T_REF + T_SCALE])
        s.init_field(s.TF_S, 0.0)          # T = T_REF everywhere
        s.init_field(s.TS_S, 0.0)
    if gas_state:
        s.set_gas_state(P0, R_GAS, T_REF)
    if arm is not None:
        s.set_pressure_evolution(True, **arm)
    if init:
        s.init_simulation()
    return s


def _T_of(s):
    """Physical temperature field [K] from the normalized TF field."""
    return s.TF_v_ref + s.TF_S.to_numpy() * s.TF_v_scale


# ── 1. EOS 与「无源 = 定点」 ──────────────────────────────────────────────

def test_seed_stamps_eos_and_no_source_leaves_p_bit_identical():
    s = _solver(arm={"source_momentum": True})
    s._ensure_pressure_seeded()
    p = s._p_abs.to_numpy()
    rho_g = s._p_rho_g.to_numpy()
    T = _T_of(s)
    assert np.allclose(p, P0, rtol=0, atol=0), "seed must stamp exactly P0"
    expect = P0 / (R_GAS * T)
    assert np.allclose(rho_g, expect, rtol=2e-6, atol=0), (
        "seed must satisfy the EOS rho_g = P0/(R T), got "
        f"{(rho_g / expect).min():.6f}..{(rho_g / expect).max():.6f}x")
    p0, rho0 = p.copy(), rho_g.copy()
    # u = 0, T constant, drho = 0 => p' = p + dt * 0 exactly.
    s.drho.fill(0.0)
    for _ in range(5):
        s.ab_pressure_evolution_step()
    assert np.array_equal(s._p_abs.to_numpy(), p0), (
        "source-free step must be a bitwise fixed point")
    assert np.array_equal(s._p_rho_g.to_numpy(), rho0), (
        "rho_g must not drift with no source")


def test_pressure_slope_is_the_affine_map_not_the_ambient_pressure():
    """斜率判据：p 对 rho_lattice 的斜率是 k = rho_ref*u_ref^2/3，不是 P0。

    这条门是「压强内嵌/仿射映射」的判决腿：旧口径 p = P0*rho 在 rho = 1+1e-3 处
    给出 P0+101.3 Pa，仿射口径给出 P0+3.79e-4 Pa，两者差 2.7e5 倍。任何把环境
    压强当成格点密度比例的写法都会在这里红。
    """
    s = _solver(arm={"source_momentum": True})
    delta = 1.0e-3
    s.rho.from_numpy(np.ones((NR, NZ), dtype=np.float32) + np.float32(delta))
    s._ensure_pressure_seeded()
    p = s._p_abs.to_numpy()
    rho_ref = P0 / (R_GAS * T_REF)
    u_ref = DX / DT
    k = rho_ref * u_ref * u_ref / 3.0
    expect = P0 + k * delta
    rel = np.abs(p - expect) / expect
    assert rel.max() < 2e-6, (
        f"seed must publish p = P0 + k(rho-1) with k = rho_ref u_ref^2/3 = "
        f"{k:.6e} Pa; max rel err {rel.max():.3e} "
        f"(measured {p.min():.9f}..{p.max():.9f} vs {expect:.9f})")
    # 判别性：旧口径的答案必须被这条门明确否掉（否则门没有牙）
    old_map = P0 * (1.0 + delta)
    assert (old_map - expect) / (k * delta) > 1.0e5, (
        "the gate must be able to tell the affine map from p = P0*rho")


def test_pressure_slope_follows_the_local_temperature_not_a_frozen_reference():
    """斜率必须取该格自己的 T（与注入口径除的 rho_g 同源），不是冻结的 T_ref。 之前 k 冻结在 gasState.referenceTemperature 上，而注入换算除的是
    局地 p/(R T) ⇒ 两套密度尺度只在 T = T_ref 的格相等，差 T/T_ref（620 K 腿实测
    2.03×）。这条门把 T 升到 T_new 后钉死：p - P0 == k(T_new)*delta，且冻结 T_ref
    的答案必须差出 T_new/T_ref 倍（> 2×，判据有牙）。
    """
    s = _solver(arm={"source_momentum": True})
    delta = 1.0e-3
    T_new = T_REF + 0.6 * T_SCALE                    # 1320 K
    s.init_field(s.TF_S, (T_new - T_REF) / T_SCALE)  # heat the whole field
    s.rho.from_numpy(np.ones((NR, NZ), dtype=np.float32) + np.float32(delta))
    s._ensure_pressure_seeded()
    p = s._p_abs.to_numpy()
    T = _T_of(s)
    u_ref = DX / DT
    k_local = (P0 / (R_GAS * T)) * u_ref * u_ref / 3.0
    expect = P0 + k_local * delta
    rel = np.abs(p - expect) / expect
    assert rel.max() < 2e-6, (
        f"p must follow k(T) = P0/(R T) u_ref^2/3 per cell: max rel err "
        f"{rel.max():.3e} (T = {T.min():.1f}..{T.max():.1f} K)")
    k_frozen = (P0 / (R_GAS * T_REF)) * u_ref * u_ref / 3.0
    frozen = P0 + k_frozen * delta
    ratio = float(np.mean((frozen - P0) / (expect - P0)))
    assert ratio > 1.5, (
        f"the gate must be able to tell the local-T slope from the frozen T_ref "
        f"slope: ratio {ratio:.3f} (T_new/T_ref = {T_new / T_REF:.3f})")


# ── 2. 定容均匀产气：p 按声速口径涨（真实求解，不是贴图）───────────────────

def test_uniform_source_raises_pressure_at_the_sound_speed_rate():
    s = _solver(arm={"source_momentum": True})
    s._ensure_pressure_seeded()
    mdot = 3.0e-6                       # kg/m3 per step
    T = _T_of(s)
    n_steps = 40
    # The step order of `_step_ab`: the injector converts `drho` into a lattice
    # density increment (dividing by the REAL rho_g), then the pressure kernel
    # publishes the affine map.  Calling the two halves in that order IS the mode.
    rho = s.rho.to_numpy().astype(np.float64)
    for _ in range(n_steps):
        s.drho.fill(mdot)
        g0 = s.G_buffer.to_numpy()
        s.pyro_inject_and_reset_scalar_G()
        # the injected lattice mass per cell (the injector's own book)
        # The G book is volumetric (G = r*f), so the density increment is the
        # injected mass divided by the cell radius -- the injector writes
        # `r * drho_lat * w_k`, so sum(dG)/r IS the lattice density increment.
        r_coord = np.arange(NR, dtype=np.float64) * DX + 0.5 * DX
        rho = rho + (s.G_buffer.to_numpy() - g0).sum(axis=-1) / r_coord[:, None]
        s.rho.from_numpy(rho.astype(np.float32))   # what `ab_macro_from_G` would write
        s.ab_pressure_evolution_step()
    p = s._p_abs.to_numpy()
    rho_g = s._p_rho_g.to_numpy()
    rho_ref = P0 / (R_GAS * T_REF)
    u_ref = DX / DT
    k = rho_ref * u_ref * u_ref / 3.0
    # (a) the map is affine in the MEASURED lattice density, per cell
    p_map = P0 + k * (rho - 1.0)
    rel_map = np.abs(p - p_map) / p_map
    assert rel_map.max() < 2e-9, (
        f"p must equal P0 + k(rho_lattice-1) cell by cell: max rel err "
        f"{rel_map.max():.3e}")
    # (b) the analytic increment: the injected kg/m3 becomes drho_lat = mdot/rho_ref,
    # so dp = k * drho_lat = u_ref^2 * mdot / 3 per step (NOT R*T*mdot -- that was
    # the old p = P0*rho map's artifact, and the two differ by ~2.7e5 here).
    expect_dp = n_steps * mdot * u_ref * u_ref / 3.0
    got_dp = float((p - P0).mean())
    assert abs(got_dp - expect_dp) < 5e-3 * abs(expect_dp), (
        f"p must rise by N*u_ref^2*mdot/3 = {expect_dp:.6e} Pa: measured "
        f"{got_dp:.6e} Pa (ratio {got_dp / expect_dp:.6f})")
    # (c) the REAL density follows the EOS from that pressure: drho_g = dp/(R T)
    expect_rho_g = (P0 + expect_dp) / (R_GAS * T.astype(np.float64))
    rel_g = np.abs(rho_g - expect_rho_g) / expect_rho_g
    assert rel_g.max() < 2e-9, (
        f"rho_g must equal p/(R T) from the published p: max rel err "
        f"{rel_g.max():.3e}")
    # Liveness: the fields really moved (a no-op injector would pass (a) and (c))
    assert expect_dp > 0.0 and abs(got_dp) > 0.5 * expect_dp, (
        "the source must actually move the pressure")


# ── 3. 闭胞升温：p/T 不变、rho_g 不变（p 不是 rho 的贴图）─────────────────

def test_sealed_heating_moves_rho_g_but_not_the_pressure_carrier():
    """p / rho_g 解耦的判据：T 升 2 倍只动 rho_g（∝1/T），不动 p（仿射映射）。

    第一版实现把这条写成「密封胞 p/T = const」（GPE），它在实腿上把 p 从
    1e5 抬到 7.9e10 Pa（400 步、无化学源）：格点的速度不读 p，密封胞只能
    沿 p/T 走，很快与流动脱钩。现在 p 由格点连续性给出（u = 0、无源 ⇒ p 不动），
    真实密度按 EOS 随 1/T 掉 —— 这才是「格点只背压力、实密度另算」的解耦。
    """
    s = _solver(arm={"source_momentum": True})
    s.drho.fill(0.0)
    T_old = T_REF
    T_new = T_REF + 0.5 * T_SCALE
    rho_g_ratio_expected = T_old / T_new
    s.init_field(s.TF_S, 0.0)
    s._ensure_pressure_seeded()          # p = P0 + k(rho-1), rho_g = p/(R T_old)
    s.TF_S.fill(0.5)                     # this scalar update heats every cell
    p_before = s._p_abs.to_numpy().copy()
    rho_before = s._p_rho_g.to_numpy().copy()
    s.ab_pressure_evolution_step()
    p_after = s._p_abs.to_numpy()
    rho_after = s._p_rho_g.to_numpy()
    assert np.array_equal(p_after, p_before), (
        "sealed cell with no source: the affine p must not move with T; measured "
        f"{p_after.min():.6e}..{p_after.max():.6e} vs {p_before.min():.6e}")
    ratio = rho_after / rho_before
    assert np.allclose(ratio, rho_g_ratio_expected, rtol=2e-6, atol=0), (
        f"sealed heating: the REAL rho_g must fall as T_old/T_new; measured "
        f"{ratio.min():.6f}..{ratio.max():.6f} vs {rho_g_ratio_expected:.6f}")


# ── 4. 柱坐标散度口径（与宿主参考逐格一致）────────────────────────────────


@ti.kernel
def _probe_rho_phys(s: ti.template(), out: ti.template()):
    """Read the conversion density the production kernels would use."""
    for i, j in out:
        out[i, j] = s._rho_phys(i, j)


def _div_reference(u, dx):
    """Host mirror of `ab_pressure_evolution_step`'s cylindrical divergence."""
    nr, nz = u.shape[0], u.shape[1]
    div = np.zeros((nr, nz))
    for i in range(nr):
        im, ip = max(i - 1, 0), min(i + 1, nr - 1)
        for j in range(nz):
            jm, jp = max(j - 1, 0), min(j + 1, nz - 1)
            u_r, u_z = u[i, j, 0], u[i, j, 1]
            u_r_f = 0.5 * (u_r + u[ip, j, 0])
            u_r_b = 0.5 * (u_r + u[im, j, 0])
            u_r_f = 0.0 if i >= nr - 1 else u_r_f
            u_r_b = 0.0 if i <= 0 else u_r_b
            r_cell, r_f, r_b = (i + 0.5) * dx, (i + 1.0) * dx, i * dx
            u_z_f = 0.5 * (u_z + u[i, jp, 1])
            u_z_b = 0.5 * (u_z + u[i, jm, 1])
            div[i, j] = ((r_f * u_r_f - r_b * u_r_b) / (r_cell * dx)
                         + (u_z_f - u_z_b) / dx)
    return div


def test_cylindrical_divergence_matches_host_reference():
    s = _solver(arm={"source_momentum": True})
    s._ensure_pressure_seeded()
    s.drho.fill(0.0)
    r = (np.arange(NR) + 0.5) * DX
    z = (np.arange(NZ) + 0.5) * DX
    R, L = r[-1], z[-1]
    ur = 0.011 * (1.0 - (r / R) ** 2)[:, None] * np.cos(np.pi * z / L)[None, :]
    uz = 0.007 * np.sin(np.pi * r / R)[:, None] * np.sin(np.pi * z / L)[None, :]
    u = np.zeros((NR, NZ, 3), dtype=np.float32)
    u[:, :, 0] = ur
    u[:, :, 1] = uz
    s.v.from_numpy(u)
    s.ab_pressure_evolution_step()
    got = s._p_div.to_numpy()
    ref = _div_reference(u.astype(np.float64), DX)
    scale = np.abs(ref).max()
    err = np.abs(got - ref).max()
    assert err < 1e-6 * max(scale, 1e-12), (
        f"kernel div(u) disagrees with the host reference: max|err| {err:.3e} "
        f"against scale {scale:.3e}")
    # Liveness: this velocity field really does diverge (otherwise the gate
    # would compare two zeros).
    assert scale > 1e-3, (
        f"test velocity field has no divergence to check (scale {scale:.3e})")


# ── 5. 注入动量账 ────────────────────────────────────────────────────────

def _inject_and_measure(s, drho_value, cells, u_lat):
    uv = np.zeros((NR, NZ, 3), dtype=np.float32)
    uv[:, :, 1] = u_lat
    s.v.from_numpy(uv)
    g0 = s.G_buffer.to_numpy().copy()
    s.drho.fill(0.0)
    for (i, j) in cells:
        s.drho[i, j] = drho_value
    s.pyro_inject_and_reset_scalar_G()
    dg = s.G_buffer.to_numpy() - g0            # (NR, NZ, 9)
    out = []
    for (i, j) in cells:
        mass = float(dg[i, j].sum())
        mom = (float((dg[i, j] * E9[:, 0]).sum()),
               float((dg[i, j] * E9[:, 1]).sum()))
        out.append((mass, mom))
    assert np.all(s.drho.to_numpy() == 0.0), "the injector must consume drho"
    return out


def test_injection_carries_mass_and_the_local_velocity():
    s = _solver(arm={"source_momentum": True})
    s._ensure_pressure_seeded()
    u_lat = 0.05
    cells = [(3, 2), (4, 3)]
    for mass, (mx, mz) in _inject_and_measure(s, 2.0e-6, cells, u_lat):
        assert mass > 0.0, "the source must add mass"
        assert abs(mx) < 1e-6 * mass, (
            f"no radial momentum expected, got {mx:.3e} vs mass {mass:.3e}")
        ratio = mz / mass
        assert abs(ratio - u_lat) < 1e-4 * max(abs(u_lat), 1e-6), (
            "momentum book: sum(dG e_z)/sum(dG) must equal "
            f"u={u_lat}, got {ratio:.6f}")


def test_injection_without_momentum_book_is_pure_mass():
    s = _solver(arm={"source_momentum": False})
    s._ensure_pressure_seeded()
    cells = [(3, 2), (4, 3)]
    for mass, (mx, mz) in _inject_and_measure(s, 2.0e-6, cells, 0.05):
        assert mass > 0.0
        assert abs(mz) < 1e-6 * mass, (
            "source_momentum=False must inject zero momentum, got "
            f"{mz:.3e} vs mass {mass:.3e}")


# ── 6. 配置契约（响亮失败）──────────────────────────────────────────────

def test_contract_requires_gas_state():
    s = _solver(gas_state=False)
    with pytest.raises(ValueError, match="gasState"):
        s.set_pressure_evolution(True)


def test_contract_requires_temperature():
    s = _solver(thermal=False)
    with pytest.raises(ValueError, match="temperature"):
        s.set_pressure_evolution(True)


def test_contract_reference_temperature_is_an_optional_declaration():
    """referenceTemperature 不再是斜率锚点：不声明也能 arm，声明也不改映射。 起斜率取局地 T，所以这个键只剩「声明参考态」的作用。门必须同时
    证明两个方向：(a) 清掉 T_ref 仍能 arm；(b) 声明 T_ref 不改变 p（否则它又
    偷偷回到了斜率里）。
    """
    s = _solver(gas_state=True)
    s.set_gas_state(P0, R_GAS)          # deliberately no T_ref
    s.set_pressure_evolution(True)      # must NOT raise any more
    s._ensure_pressure_seeded()
    p_no_ref = s._p_abs.to_numpy().copy()
    assert s.pressure_summary()["reference_temperature"] == 0.0, (
        "no declared reference temperature must be echoed as 0, not invented")
    # Arming WITH a reference temperature must publish the same map.
    s2 = _solver(gas_state=True, arm={"source_momentum": True})
    s2._ensure_pressure_seeded()
    p_with_ref = s2._p_abs.to_numpy()
    assert np.allclose(p_no_ref, p_with_ref, rtol=0, atol=1e-9), (
        "declaring gasState.referenceTemperature must not move the affine map "
        "any more (the slope follows the local T)")


def test_contract_rejects_the_projection():
    s = _solver()
    s.set_pyro_projection(True, iters=2, demand="source")
    with pytest.raises(ValueError, match="two answers|counts it twice"):
        s.set_pressure_evolution(True)


def test_contract_projection_rejects_the_pressure_solve():
    s = _solver()
    s.set_pressure_evolution(True)
    with pytest.raises(ValueError, match="two answers|counts it twice"):
        s.set_pyro_projection(True, iters=2, demand="source")


# ── 7. 步级活性：armed 步进存活，且 p/rho_g 有限 ─────────────────────────

def test_armed_step_is_alive_and_finite():
    s = _solver(arm={"source_momentum": True})
    for _ in range(5):
        s.step()
    p = s._p_abs.to_numpy()
    rho = s._p_rho_g.to_numpy()
    assert np.all(np.isfinite(p)) and np.all(np.isfinite(rho)), (
        "armed steps must stay finite")
    assert p.min() > 0.0 and rho.min() > 0.0, (
        "no negative absolute pressure/density")


def test_the_conversion_density_sees_the_lattice_mass():
    """ONE density book (audit D3): rho_phys = rho_lattice * P0/(R T).

    The armed branch used to return the PUBLISHED ``p_abs/(R T)``, which cannot
    see the lattice mass the chemistry already injected: the two differ by
    ``(rho_lattice - 1)`` -- 3.85 % on the 736 K leg, 2.6x on the sealed
    ``rho ~ 2.6`` legs -- and the value flipped at the first-step seed.  This leg
    pins the map book on an armed solver and pins that it is NOT the published
    pressure divided by R T (which would be a factor rho_lattice smaller).
    """
    s = _solver(arm={"source_momentum": True})
    s.rho.fill(1.04)
    s._ensure_pressure_seeded()
    s.ab_pressure_evolution_step()
    out = ti.field(ti.f32, shape=(NR, NZ))
    _probe_rho_phys(s, out)
    rho_phys = out.to_numpy().astype(np.float64)
    T = _T_of(s)
    expect = 1.04 * (P0 / (R_GAS * T))
    assert np.allclose(rho_phys, expect, rtol=1e-5), (
        "rho_phys must be rho_lattice * P0/(R T); the published-pressure book "
        "would give P0/(R T) alone")
    published = s._p_rho_g.to_numpy().astype(np.float64)
    ratio = published / rho_phys
    assert np.allclose(ratio, 1.0 / 1.04, rtol=1e-3), (
        "the published rho_g is a DIAGNOSTIC (p_abs/(R T)); the conversion book "
        f"must still carry the lattice mass. ratio={ratio.mean():.6f}")
