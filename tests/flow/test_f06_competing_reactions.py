"""test_f06_competing_reactions.py — F06 竞争反应联合解析积分回归。

static_multiphysics_review F06 精确反例：A=>B 与 A=>C 竞争同一 A，
各 k=ln2、dt_eff=1。旧实现（逐支全库存积分 + 全局稀缺缩放）：
每支各消耗 1/2 → dS_A=−1 恰好等于 −avail（缩放不触发）→ A=0、B=C=1/2。
联合解析积分（本修复）：K=Σk=2ln2、总消耗 1−exp(−K·dt)=3/4、
按 k_r/K 各分 3/8 → A=1/4、B=C=3/8（首步）；n 步 A(n)=4^{−n}。

夹具 = 0-D 均相反应器（全周期封闭盒、零流、均匀场、ΔH=0 等温），
镜像 test_lbm3d_gas_phase_reaction 的既有模式。
"""

import numpy as np
import pytest

from LBM.app import run_case
from LBM.config._case_factory import build_case

pytestmark = [pytest.mark.slow, pytest.mark.scalar]

LN2 = float(np.log(2.0))
DT = 1e-4
K_PER_BRANCH = LN2 / DT  # A_coef 使 k(T)=A·exp(0)·T⁰=ln2/dt → 每步 k·dt=ln2


def _competing_case():
    cfg = build_case(
        dim=3, nx=4, ny=4, nz=4, dx=1e-3, dt=DT,
        name="f06_competing", chemistry=True, temperature=True,
        viscosity=1e-3,
        bc=dict.fromkeys(
            ("left", "right", "forward", "back", "down", "up"), "periodic"
        ),
    )
    chemical = cfg["chemicalProperties"]
    chemical["diffusionForm"] = "concentration"
    template = dict(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 5e-4}
    chemical["species"] = {
        name: dict(template, molemass=100.0) for name in ("N2", "A", "B", "C")
    }
    chemical["reactions"] = [
        {
            "name": "A to B", "equation": "A => 1.0 B",
            "rate-constant": {"A": K_PER_BRANCH, "b": 0.0, "Ea": 0.0},
            "deltaH": 0.0, "unit": "mass-based", "kinetics": "mass-based",
        },
        {
            "name": "A to C", "equation": "A => 1.0 C",
            "rate-constant": {"A": K_PER_BRANCH, "b": 0.0, "Ea": 0.0},
            "deltaH": 0.0, "unit": "mass-based", "kinetics": "mass-based",
        },
    ]
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic"}
    cfg["thermalPropertiesFluid"]["normalize"]["Trange"] = [300.0, 1300.0]
    cfg["thermalPropertiesFluid"]["capacity"] = {"type": "constant", "value": 1000.0}
    cfg["thermalPropertiesSolid"]["normalize"]["Trange"] = [300.0, 1300.0]
    cfg["thermalPropertiesSolid"]["capacity"] = {"type": "constant", "value": 1000.0}
    return cfg


def _seed(lb):
    lb.rho.fill(1.0)
    lb.v.fill(0)
    lb.solid.fill(0)
    lb.TF.S.fill(0.5)
    lb.TS.S.fill(0.5)
    # N2（inert）填 0：Yall = Σ非FIX = A+B+C = 1 → 归一化 S 即原始浓度，
    # 断言直接对标 phi 解析值（否则全部读数 ÷1.7）。
    for sp in lb.species:
        sp.S.fill({"A": 1.0}.get(sp.name, 0.0))
    lb.init_kernel()


def _s(lb, name):
    return [sp for sp in lb.species if sp.name == name][0].S.to_numpy().mean()


def test_competing_branches_joint_integration():
    """n 步（warm-up 1 步后）A = 4^{−n}、B=C=(1−A)/2——联合积分解析解。

    旧实现签名：首反应步后 A 恰好清零且 B=C=1/2 恒定（缩放不触发的
    退化轨迹）——A>0 且按 4^{−n} 衰减即判据。"""
    cfg = _competing_case()
    lb = run_case(cfg, steps=0)
    _seed(lb)
    lb.step()  # warm-up（AB 首步消费零 dS，文档化 pending-source 语义）

    a_base = _s(lb, "A")
    assert a_base == pytest.approx(1.0, rel=1e-6)
    n = 3
    for _ in range(n):
        lb.step()
    a_now, b_now, c_now = _s(lb, "A"), _s(lb, "B"), _s(lb, "C")
    # 联合解析：K=2k、A(n) = exp(−2·ln2·n) = 4^{−n}
    a_exact = 4.0 ** (-n)
    assert a_now == pytest.approx(a_exact, rel=0.01), (
        f"A={a_now:.6f} vs 联合解析 {a_exact:.6f}"
        "（旧逐支+缩放实现给 A=0）"
    )
    # 对称分支均分：B=C=(1−A)/2（单位质量计量、等速率）
    assert b_now == pytest.approx(c_now, rel=1e-9)
    share_exact = (1.0 - a_exact) / 2.0
    assert b_now == pytest.approx(share_exact, rel=0.01), (
        f"B={b_now:.6f} vs 联合解析 {share_exact:.6f}"
    )
    # 质量守恒
    assert a_now + b_now + c_now == pytest.approx(1.0, rel=1e-4)
