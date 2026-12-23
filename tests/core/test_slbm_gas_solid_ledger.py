"""门：SLBM 的固相库存与气相消费必须同相位（审计 B7 / R89）。

3D 的 AA（``_evolution.py:681-689``）与 AB（``:1894-1904``）都在 ``update_dS`` **之前**
应用 FIX 物种的上一宏量步 dS，因为气相要到**下一步**碰撞相才消费那份 dS。SLBM 的
``_slbm_macro_chemistry`` 原来先 ``update_dS`` 再应用 FIX，固相比气相早一步 ⇒ 气→固
反应（``tar => char``）会在第一步就凭空多出固相质量。本门钉两件事：

1. 首步不得动固相库存（dS 还没被气相消费）；
2. 多步后「气相丢失的质量 == 固相得到的质量」（差值只能是恰好一步 dS，随步数趋于 0）。
"""
import numpy as np

from LBM.util.flag import STREAMING_MODEL

# k(900 K) = A·exp(-Ea/(R·900)) ≈ 3.29e2 1/s；dt=1e-3 ⇒ k·dt ≈ 0.33（每步消耗 28 %）
A_RXN = 1.0e6
EA_RXN = 60000.0
T_RXN = 900.0
TAR0 = 0.5          # kg/m³（单一非 FIX 物种 ⇒ 归一化后 S=1，raw_S 保持绝对浓度）
DX = 1.0e-3
DT = 1.0e-3
NX = NY = NZ = 6


def _build():
    from LBM.LBM3D import LBM3DSolver as Solver

    s = Solver(
        X=NX * DX, Y=NY * DX, Z=NZ * DX, dx=DX, dt=DT,
        isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.SLBM,
    )
    s.set_specie("tar", Fix=False, molemass=1.0)
    s.set_specie("char", Fix=True, molemass=1.0, is_solid=True)
    s.set_solid_capacity(1800.0)
    s.add_reaction("tar => char", A=A_RXN, Ea=EA_RXN, b=0.0, Tmin=0.0, deltaH=0.0)
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.TS.S.fill((T_RXN - s.TS.v_ref) / s.TS.v_scale)
    s.TF.S.fill((T_RXN - s.TF.v_ref) / s.TF.v_scale)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    names = list(s.specieName)
    tar = s.species[names.index("tar")]
    tar.S.fill(TAR0)
    # raw_S 是绝对浓度（kg/m³）：t=0 读数直接可用；首步 init_scalar_g_comp 会按 S 重播同一值。
    tar.raw_S.fill(TAR0)
    return s, names


def _totals(s, names):
    tar = s.species[names.index("tar")]
    char = s.species[names.index("char")]
    cell = DX ** 3
    # 只数流体域内的格子（固体/越界壳层不参与气相库存）
    mask = np.asarray(s.solid.to_numpy()) < 1.0
    mask &= np.asarray(s.wall_mask.to_numpy()) < 1.0
    mask = mask[:NZ, :NY, :NX]
    m_tar = float(np.asarray(tar.raw_S.to_numpy())[:NZ, :NY, :NX][mask].sum()) * cell
    m_char = float(np.asarray(char.S.to_numpy())[:NZ, :NY, :NX][mask].sum()) * cell
    return m_tar, m_char


def test_slbm_first_step_does_not_move_solid_stock():
    """首步 dS 刚被算出、气相尚未消费 ⇒ 固相库存必须一动不动（旧顺序会立刻加料）。"""
    s, names = _build()
    tar0, char0 = _totals(s, names)
    assert tar0 > 0.0 and char0 == 0.0, (tar0, char0)
    s.step()
    tar1, char1 = _totals(s, names)
    assert char1 == 0.0, (
        "SLBM 首步就把 %+0.6e kg 记进了固相库存：固相早于气相一步（R89）" % char1
    )
    # 活性腿（R70）：这一步确实算了反应（dS 是「本步 ΔS」，不是速率），否则上面那条是空命题
    tar_field = s.species[names.index("tar")]
    dS_step = abs(float(np.asarray(tar_field.dS.to_numpy()).sum())) * DX ** 3
    assert 0.1 * tar0 < dS_step < tar0, (
        "首步反应量 %.3e kg 不在 (0.1, 1.0)×%.3e 之间：腿没读到反应" % (dS_step, tar0)
    )
    print("slbm first step: tar=%.6e char=%.6e (dS_step=%.3e = %.1f%%)"
          % (tar0, char1, dS_step, 100.0 * dS_step / tar0))


def test_slbm_gas_solid_ledger_closes():
    """气→固：气相丢多少，固相就得多少（差恰好一步 dS，随步数收敛）。"""
    s, names = _build()
    tar0, char0 = _totals(s, names)
    for _ in range(25):
        s.step()
    tar1, char1 = _totals(s, names)
    lost = tar0 - tar1
    gained = char1 - char0
    assert lost > 0.0
    assert gained > 0.0, "固相一步都没加料：反应链没跑起来"
    assert abs(lost - gained) <= 0.02 * lost, (
        "气固账不平：气相丢 %.6e、固相得 %.6e（相对差 %.3e）—— 固相与气相不同相位"
        % (lost, gained, abs(lost - gained) / lost)
    )
    print("slbm ledger: lost=%.6e gained=%.6e rel=%.3e char_final=%.6e"
          % (lost, gained, abs(lost - gained) / lost, char1))

def test_slbm_ledger_closes_before_saturation():
    """中段对账（未烧完）：气固两条流在同一相，差值不该是一步 dS 的量级。"""
    s, names = _build()
    tar0, char0 = _totals(s, names)
    for _ in range(3):
        s.step()
    tar1, char1 = _totals(s, names)
    lost = tar0 - tar1
    gained = char1 - char0
    assert 0.0 < gained < 0.9 * tar0, ("还剩 %.1f%% 气相：腿跑到了饱和尾巴上"
                                      % (100.0 * tar1 / tar0))
    assert lost > 0.0
    rel = abs(lost - gained) / lost
    assert rel <= 0.02, (
        "3 步后气固账差了 %.3e（lost=%.6e gained=%.6e）：固相与气相差相"
        % (rel, lost, gained)
    )
    print("slbm ledger@3: lost=%.6e gained=%.6e rel=%.3e tar_left=%.1f%%"
          % (lost, gained, rel, 100.0 * tar1 / tar0))
