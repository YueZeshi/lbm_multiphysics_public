"""ax 物种 mass_fraction 扩散形式（2D 形式移植，）。

本文件钉三件事：
  1. 配置管线：ax + AB + BGK 显式 opt-in 被接受、非法形式拒绝（ax 专属，
     2D/3D 通用矩阵在 tests/core/test_species_diffusion_config.py）。
  2. 惰性守卫：∇ρ=0 的静止场里，mass_fraction 与 concentration 两形式
     的物种轨迹必须逐位一致（修正项零梯度即零贡献——这是它的回归地板，
     防止修正项演变成无条件源）。
  3. 集成冒烟：mass_fraction + 真水库入口（A8 修复）一起跑有限。

强反捕获数值契约（均匀 Y + ∇ρ ⇒ 零物种通量）需要 2D 式"只跑标量核、冻结
ρ/u"的独立夹具——ax 的融合核做不到场冻结，暂以 aligned 生产腿的稳定性
（`_tmp/axgrid/REPORT.md` Part 5）替代验收。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

NR, NZ, STEPS = 12, 24, 300


@pytest.fixture(autouse=True)
def _taichi():
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    yield


def _solver(form: str):
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=False, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_specie("N2", False, 28.0)
    s.set_specie_diff("N2", 0.02)
    s.set_inert_specie("N2")
    s.set_species_diffusion_form(form)
    s.init_simulation()
    s.set_time_lattice(1.0)  # step() re-runs the IC branch at t=0 and would wipe the state
    return s


def test_setter_validation() -> None:
    s = _solver("concentration")
    assert s.species_diffusion_form == "concentration"
    with pytest.raises(ValueError, match="concentration"):
        s.set_species_diffusion_form("mass_fraction_porous")
    s.set_species_diffusion_form("mass_fraction")
    assert s.species_diffusion_form == "mass_fraction"


def test_zero_density_gradient_is_bit_identical_across_forms() -> None:
    """∇ρ=0 ⇒ 修正项必须严格零贡献：静止均匀场里两形式逐位一致。"""
    finals = {}
    for form in ("concentration", "mass_fraction"):
        s = _solver(form)
        s.sp_g_comp[0][0].fill(0.25)
        for q in (1, 2, 3, 4):
            s.sp_g_comp[0][q].fill(0.25 / 2)
        for _ in range(STEPS):
            s.step()
        finals[form] = s.sp_S[0].to_numpy()
        assert np.isfinite(finals[form]).all()
    assert np.array_equal(finals["concentration"], finals["mass_fraction"]), (
        "∇ρ=0 时两形式必须逐位一致（修正项不惰性 = 无条件源 bug）"
    )


def test_mass_fraction_with_reservoir_inlet_runs_finite() -> None:
    """集成冒烟：mass_fraction + fixedValue 水库入口（A8 修复）同跑。"""
    s = _solver("mass_fraction")
    s.set_species_BC(2, BC.fixedValue)
    s.set_specie_BC_value("N2", 2, 1.0)
    s.init_simulation()
    s.set_time_lattice(1.0)
    for _ in range(STEPS):
        s.step()
    n2 = sum(s.sp_g_comp[0][q].to_numpy() for q in range(5))
    assert np.isfinite(n2).all() and n2.min() >= 0.0
    # 水库入口把 N2 送进域内：60 步域内已有真实组成（不再是零穿透时代的 0）
    assert n2.max() > 0.5
