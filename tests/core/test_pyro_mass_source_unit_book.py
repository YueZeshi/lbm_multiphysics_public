"""门：gasState 打开时 drho 是格点增量，物理质量账必须逐格闭合（审计 §4 B11）。

3D 的 ``Reactions.update_dS`` 把气相产物的**物理** kg/m³ 源项写进 ``total_gas_source``，再经
``pyro_lattice_increment`` 除以 ``rho_g(T) = rho_lat*P0/(R*T)`` 变成流动内核消费的格子密度
增量（``common/_reaction_base.py:665-698``、``LBM3D/_pressure.py:134-150``）。

**为什么要有这条门**：拿 ``Σdrho``（格子增量）去比 ``Σ 气相 dS``（物理 kg/m³）会得到一个
纯口径的倍数（park6 783 K 150 s 实测 1.6674），曾被读成「3D 凭空多注入 67 % 质量」的缺陷。
两者只有在 gasState **关闭**时才相等（那时格点密度只是归一化，2D/3D 归档腿靠这条保数字）。
本门钉三件事：

1. gasState ON：逐格 ``drho * rho_g == Σ 非 FIX 非惰性 dS``（相对 1e-5）；
2. gasState ON：``drho / ΣdS`` 等于 ``1/rho_g`` 而**不等于** 1（口径差是真的，别当 bug 修）；
3. gasState OFF：``drho == ΣdS``（恒等，归档腿的数字不动）。
"""
import numpy as np
import taichi as ti

from LBM.util.flag import STREAMING_MODEL

P0 = 1.0e5
R_SPEC = 8314.462618 / 28.0134  # N2 载气
T_REF = 305.0
T_HOT = 800.0
DX = 1.0e-3
DT = 1.0e-3
N = 6
A_RXN = 1.0e6
EA_RXN = 60000.0
WOOD0 = 0.5


@ti.kernel
def _chem(s: ti.template()):
    for i in ti.grouped(s.rho):
        s.reactions.update_dS(i)


@ti.kernel
def _rho_g(s: ti.template(), out: ti.template()):
    for i in ti.grouped(s.rho):
        out[i] = s._rho_phys(i)


def _build(gas_state):
    from LBM.LBM3D import LBM3DSolver as Solver

    s = Solver(
        X=N * DX, Y=N * DX, Z=N * DX, dx=DX, dt=DT,
        isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
    )
    if gas_state:
        s.set_gas_state(P0, R_SPEC, T_REF)
    s.set_specie("wood", Fix=True, molemass=1.0, is_solid=True)
    s.set_specie("tar", Fix=False, molemass=1.0)
    s.set_solid_capacity(1800.0)
    s.add_reaction("wood => tar", A=A_RXN, Ea=EA_RXN, b=0.0, Tmin=0.0, deltaH=0.0)
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.TS.S.fill((T_HOT - s.TS.v_ref) / s.TS.v_scale)
    s.TF.S.fill((T_HOT - s.TF.v_ref) / s.TF.v_scale)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    names = list(s.specieName)
    s.species[names.index("wood")].S.fill(WOOD0)
    s.species[names.index("tar")].raw_S.fill(0.0)
    return s, names


def _read(s, names):
    """一次化学反应估值：drho、气相 dS 之和、rho_g 场。"""
    _chem(s)
    drho = np.asarray(s.drho.to_numpy(), float)[:N, :N, :N]
    gas = np.zeros_like(drho)
    for name in names:
        sp = s.species[names.index(name)]
        if not sp.fix and not sp.isInert:
            gas += np.asarray(sp.dS.to_numpy(), float)[:N, :N, :N]
    probe = ti.field(float, shape=(N, N, N))
    _rho_g(s, probe)
    return drho, gas, np.asarray(probe.to_numpy(), float)[:N, :N, :N]


def test_gas_state_mass_book_closes_per_cell():
    """drho 是格点增量：乘回 rho_g 必须逐格等于气相 dS 之和。"""
    s, names = _build(True)
    drho, gas, rho_g = _read(s, names)
    live = np.abs(gas) > 1e-14
    assert live.sum() > 0, "反应一个格都没触发：腿是空命题"
    assert rho_g[live].max() < 0.9, (
        "gasState 没生效：rho_g 仍接近 1（%.4f），口径差会被藏起来" % rho_g[live].max()
    )
    rel = np.abs(drho[live] * rho_g[live] - gas[live]) / np.abs(gas[live])
    assert rel.max() < 1e-5, (
        "drho*rho_g 与气相 dS 逐格不闭合：max rel=%.3e（物理质量账破了，不是口径问题）" % rel.max()
    )
    ratio = np.median(drho[live] / gas[live])
    expect = np.median(1.0 / rho_g[live])
    assert abs(ratio - expect) <= 1e-4 * expect, (ratio, expect)
    assert ratio > 1.5, (
        "drho/dS = %.3f 没偏离 1：这条腿读不到口径差，测不出「1.67x 误判」" % ratio
    )
    print("gasState ON: sum drho=%.6e  sum gas dS=%.6e  naive=%.4f  median 1/rho_g=%.4f"
          % (drho.sum(), gas.sum(), drho.sum() / gas.sum(), expect))


def test_without_gas_state_the_conversion_is_the_identity():
    """gasState 关闭：格点密度只是归一化 ⇒ drho 必须逐格等于气相 dS（归档 2D/3D 腿的口径）。"""
    s, names = _build(False)
    drho, gas, rho_g = _read(s, names)
    live = np.abs(gas) > 1e-14
    assert live.sum() > 0, "反应一个格都没触发：腿是空命题"
    assert abs(np.median(rho_g[live]) - 1.0) < 1e-6, np.median(rho_g[live])
    rel = np.abs(drho[live] - gas[live]) / np.abs(gas[live])
    assert rel.max() < 1e-6, (
        "gasState 关闭时 drho != 气相 dS：归档腿的密度源被动过（max rel=%.3e）" % rel.max()
    )
    print("gasState OFF: sum drho=%.6e  sum gas dS=%.6e  ratio=%.6f"
          % (drho.sum(), gas.sum(), drho.sum() / gas.sum()))
