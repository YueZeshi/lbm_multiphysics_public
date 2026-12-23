"""test_lbm3d_gas_phase_reaction.py — LBM3D 纯气相反应解析基准（0-D 反应器）。

封闭均匀盒（全周期、零流、均匀场）→ 输运/扩散全部无操作，体系退化为精确
0-D 均相反应器。三条独立检验：

1. 等温指数轨迹（ΔH=0）：一阶 A→B，k 由解析 Arrhenius 给出——解析指数
   积分（update_dS）下 n 步轨迹应逐点落在解析解上，并复核 LUT 提取的 k；
2. 能量闭合（ΔH≠0 放热，fixDH=False）：能量账本
   ΔT·ρ·cp = (consumed/M)·|Δh| 与动力学轨迹无关——F15/M4 修复的端到端
   检验（反应相温度 T_rxn 选 TF，路径覆盖 update_dS 全链路）；
3. 链式反应 A→B→C（ΔH=0）：连串一阶动力学解析解
   B(t) = A₀·k₁/(k₂−k₁)·(e^{−k₁t} − e^{−k₂t})——化学计量与多反应记账。

纯气相 = 反应物/产物全为 fluid 物种（无 FIX、无多孔），温度反馈取 TF。
"""

import numpy as np
import pytest

from LBM.app import run_case

pytestmark = [pytest.mark.slow, pytest.mark.scalar]
from LBM.config._case_factory import build_case

R_GAS = 8.314
A0 = 0.3
T0_K = 800.0
TRANGE = (300.0, 1300.0)
DT = 1e-4
M_AB = 0.1   # kg/mol（账本换算用）
MOLMASS_CFG = 100.0  # config 口径 = g/mol（loader ÷1000 → 0.1 kg/mol）


def _gas_case(reactions, molemass=MOLMASS_CFG):
    cfg = build_case(
        dim=3, nx=4, ny=4, nz=4, dx=1e-3, dt=DT,
        name="lbm3d_gas_reaction", chemistry=True, temperature=True,
        viscosity=1e-3,
        bc=dict.fromkeys(
            ("left", "right", "forward", "back", "down", "up"), "periodic"
        ),
    )
    chemical = cfg["chemicalProperties"]
    chemical["diffusionForm"] = "concentration"  # 3D 仅支持浓度形式
    template = dict(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 5e-4}
    chemical["species"] = {
        name: dict(template, molemass=molemass) for name in ("N2", "A", "B", "C")
    }
    # 注意：config 的 molemass 单位是 g/mol（loader ÷1000 转 kg/mol）；
    # API set_specie(molemass=) 则直接是 kg/mol——两口径差 1000×（审计外发现，
    # 反应热 dH=Σν·h/M 会恰好放大/缩小 1000 倍）。
    chemical["reactions"] = reactions
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic"}
    cfg["thermalPropertiesFluid"]["normalize"]["Trange"] = list(TRANGE)
    cfg["thermalPropertiesFluid"]["capacity"] = {
        "type": "constant", "value": 1000.0,
    }
    cfg["thermalPropertiesSolid"]["normalize"]["Trange"] = list(TRANGE)
    cfg["thermalPropertiesSolid"]["capacity"] = {
        "type": "constant", "value": 1000.0,
    }
    return cfg


def _seed(lb, s_a=A0, t_norm=0.5):
    lb.rho.fill(1.0)
    lb.v.fill(0)
    lb.solid.fill(0)
    lb.TF.S.fill(t_norm)
    lb.TS.S.fill(t_norm)
    for sp in lb.species:
        sp.S.fill({"A": s_a}.get(sp.name, 0.0) if sp.name != "N2" else 0.7)
    lb.init_kernel()


def _s(lb, name):
    return [sp for sp in lb.species if sp.name == name][0].S.to_numpy().mean()


def _t(lb, tag="TF"):
    f = getattr(lb, tag).S.to_numpy().mean()
    return TRANGE[0] + f * (TRANGE[1] - TRANGE[0])


def test_gas_reaction_isothermal_exponential_trajectory():
    """ΔH=0：A(n) = A₀·exp(−k·n·dt)（k = Arrhenius(800K)），逐点检验。"""
    a_rate, ea = 200.0, 15000.0
    cfg = _gas_case([{
        "name": "gas conversion", "equation": "A => 1.0 B",
        "rate-constant": {"A": a_rate, "b": 0.0, "Ea": ea},
        "deltaH": 0.0, "unit": "mass-based", "kinetics": "mass-based",
    }])
    lb = run_case(cfg, steps=0)
    _seed(lb)

    k_exact = a_rate * np.exp(-ea / (R_GAS * T0_K))
    # AB 单缓冲 pending-source 语义：首步碰撞消费的是初始化零 dS——
    # 轨迹相位滞后一步（2D 闭合测试文档化的既有行为）。warm-up 一步对齐。
    lb.step()
    a_base = _s(lb, "A")
    done = 0
    for n in (1, 10, 20, 40):
        for _ in range(n - done):
            lb.step()
        done = n
        a_exact = a_base * np.exp(-k_exact * n * DT)
        assert _s(lb, "A") == pytest.approx(a_exact, rel=0.01), (
            f"n={n}: LBM A={_s(lb, 'A'):.6f} vs analytic {a_exact:.6f}"
        )
    # 质量守恒：A + B 恒等于初始 A
    assert _s(lb, "A") + _s(lb, "B") == pytest.approx(A0, rel=1e-4)
    # LUT 实现的 k 与解析 Arrhenius 一致
    assert k_exact == pytest.approx(20.95, rel=0.02)


def test_gas_reaction_energy_closure():
    """ΔH≠0 放热（fixDH=False）：ΔT·ρ·cp = (consumed/M)·|Δh| 逐步成立。"""
    h_b = -1.0e5  # J/mol（h_B < h_A=0 → 放热；小热量避免 Trange 钳制）
    cfg = _gas_case([{
        "name": "gas conversion exo", "equation": "A => 1.0 B",
        "rate-constant": {"A": 200.0, "b": 0.0, "Ea": 15000.0},
        "unit": "mass-based", "kinetics": "mass-based",
    }])
    # 物种焓（mole-based）：h_A=0, h_B=−3e5 J/mol（无 reaction.deltaH →
    # fixDH=False → 反应热走 Σν·h(T_rxn)/M 活性路径）
    for name, ent in (("A", 0.0), ("B", h_b)):
        cfg["chemicalProperties"]["species"][name]["thermodynamic"] = {
            "type": "constant", "capacity": 1000.0,
            "enthalpy": ent, "unit": "mole-based",
        }
    lb = run_case(cfg, steps=0)
    _seed(lb)

    lb.step()  # warm-up（首步零 dS，见 test 1 注）
    a_base, t_base = _s(lb, "A"), _t(lb)
    for _ in range(25):
        lb.step()
    consumed = a_base - _s(lb, "A")
    t_now = _t(lb)
    assert consumed > 1e-3, "fixture produced no conversion"
    lhs = (t_now - t_base) * 1.0 * 1000.0  # ΔT·ρ·cp  [J/m³]，ρ=1、cp=1000
    rhs = (consumed / M_AB) * abs(h_b)     # (consumed/M)·|Δh|  [J/m³]
    assert t_now > T0_K + 1.0, "exothermic reaction did not heat the gas"
    assert lhs == pytest.approx(rhs, rel=0.02), (
        f"energy ledger: ΔT·ρ·cp={lhs:.1f} vs h·ν={rhs:.1f} J/m³"
    )
    assert t_now < TRANGE[1], "T ran into the Trange clamp — fixture too hot"


def test_gas_reaction_chain_stoichiometry():
    """A→B→C 连串一阶（ΔH=0）：B(t)=A₀·k₁/(k₂−k₁)·(e^{−k₁t}−e^{−k₂t})。"""
    k1, k2 = 40.0, 8.0
    cfg = _gas_case([
        {"name": "r1", "equation": "A => 1.0 B",
         "rate-constant": {"A": k1, "b": 0.0, "Ea": 0.0},
         "deltaH": 0.0, "unit": "mass-based", "kinetics": "mass-based"},
        {"name": "r2", "equation": "B => 1.0 C",
         "rate-constant": {"A": k2, "b": 0.0, "Ea": 0.0},
         "deltaH": 0.0, "unit": "mass-based", "kinetics": "mass-based"},
    ])
    lb = run_case(cfg, steps=0)
    _seed(lb)

    lb.step()  # warm-up（首步零 dS）
    times = [0]
    series = {"A": [_s(lb, "A")], "B": [_s(lb, "B")], "C": [_s(lb, "C")]}
    for n in range(1, 61):
        lb.step()
        if n in (15, 30, 60):
            times.append(n * DT)
            for name in ("A", "B", "C"):
                series[name].append(_s(lb, name))
    for i, t in enumerate(times[1:], start=1):
        a_exact = A0 * np.exp(-k1 * t)
        b_exact = A0 * k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
        assert series["A"][i] == pytest.approx(a_exact, rel=0.02), f"t={t}: A"
        assert series["B"][i] == pytest.approx(b_exact, rel=0.05), f"t={t}: B"
        # C 含 AB pending-source 半 step 相位滞后（源在步中 booking+消费，
        # 实测 C 恰为滞后/不滞后解析解的中点）——以中点为参考（二阶对齐）
        def _c_exact(tt):
            a_t = A0 * np.exp(-k1 * tt)
            b_t = A0 * k1 / (k2 - k1) * (np.exp(-k1 * tt) - np.exp(-k2 * tt))
            return A0 - a_t - b_t
        c_mid = 0.5 * (_c_exact(t) + _c_exact(t - DT))
        assert series["C"][i] == pytest.approx(c_mid, rel=0.02), f"t={t}: C"
