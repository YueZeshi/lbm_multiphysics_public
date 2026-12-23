"""ax 物种 `fixedValue` 面 = 真 Dirichlet 水库（A8 修复，）。

历史语义（ 登记的台账 A8）：`sync_scalar_g_at_boundary` 用本格自带
库存 `phi_own = Σg_comp/r` 重播输运分布 ⇒ 配置值**永不入库**。当时判"数值上
无害"（全部 84 处 fixedValue 都是入口 N2:1.0 且与初值相同）。 的
688 K 无钳位基准帧推翻了该判读：开放通道流动下初始 N2 库存 ~2 个冲刷时间
（≈7 s）即被吹出出口，而入口组成永不再补入 —— t=30 s 起全域 2788 格只剩
入口面 41 个读出格 N2=1.0（`test_ax_species_fixedvalue_advisory.py` 随语义
退役；其 docstring 预埋的"两半同时报警"正是本次触发方式）。

修复 = fixedValue 面的重播种源从 `phi_own` 换成**处方值** `sp_bc_val[face]`
（对齐 TF/TS 的真 Dirichlet 惯例），轴入口角 (0,0) 同步喂入。告示
`_warn_species_fixedvalue` 随零穿透语义一并退役。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

NR, NZ = 8, 3


def _solver(sp_bc_face, rho: float = 1.0, bc_val: float = 1.0) -> LBM2DAxialSolver:
    """净管 + 单一惰性物种；`sp_bc_face` 面上的物种 BC 是被测对象（None = 全
    zeroGradient 的对照腿）。"""
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_fluid_Trange([0.0, 1000.0])
    s.set_solid_Trange([0.0, 1000.0])
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
        s.set_species_BC(face, BC.zeroGradient)
    s.solid.fill(0.0)
    s.rho.fill(rho)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_fluid_thermal_diff(0.2)
    s.set_specie("N2", False, 28.0)
    s.set_specie_diff("N2", 0.2)
    s.set_inert_specie("N2")
    s.TF_S.fill(0.3)
    s.TS_S.fill(0.3)
    s.sp_S[0].fill(0.0)
    if sp_bc_face is not None:
        s.set_species_BC(sp_bc_face, BC.fixedValue)
        s.set_specie_BC_value("N2", sp_bc_face, bc_val)
    s.init_simulation()
    return s


def test_reservoir_feeds_interior_through_wall() -> None:
    """修复后的正向契约：壁 fixedValue=1.0、内部 0 ⇒ 内部被推向 1.0。

    零穿透时代这一断言精确为反（内部恒 0，60 步 <1e-6）；语义切换后它钉住
    "处方组成真实入库"。"""
    s = _solver(1)
    for _ in range(60):
        s.step()
    interior = s.sp_S[0].to_numpy()[1: NR - 1]
    assert interior.mean() > 0.5, f"内部未被水库喂入（mean={interior.mean():.3e}）"


def test_reservoir_feeds_the_axis_inlet_corner() -> None:
    """轴入口角 (0, 0)：ZH 流场盖章覆盖该角，物种水库也必须喂到（
    前该角既不在 `elif i != 0` 的重播种里、也没有任何其它写入者）。"""
    s = _solver(2)
    for _ in range(60):
        s.step()
    corner = float(s.sp_S[0].to_numpy()[0, 0])
    assert corner > 0.5, f"轴入口角未被水库喂入（N2={corner:.3e}）"


def test_fixed_value_reservoir_reseeds_rho_times_mass_fraction() -> None:
    """固定值是质量分数 Y，而 g 携带绝对浓度 rho*Y。

    rho_in=1.2 的入口若只按 Y=0.8 重播种，宏观恢复会得到 Y=0.667，
    这个缺口随后被输运到全域。这里直接钉住重播种后的绝对浓度。"""
    s = _solver(2, rho=1.2, bc_val=0.8)
    s.rho.fill(1.2)
    s.sp_S[0].fill(0.0)
    s.scalar.sync_scalar_g_at_boundary()
    r = (0 + 0.5) * s.dx
    phi = sum(float(s.sp_g_comp[0][q][0, 0]) for q in range(5)) / r
    assert phi == pytest.approx(1.2 * 0.8, rel=1e-6)


def test_zero_gradient_faces_stay_inventory_preserving() -> None:
    """zeroGradient 面的本格库存重播不变：全 zeroGradient + 内部 0 ⇒ 内部
    恒 0（没有面会注入）。守恒语义与修复前逐位同族。"""
    s = _solver(None)
    for _ in range(60):
        s.step()
    interior = s.sp_S[0].to_numpy()
    assert np.max(np.abs(interior)) < 1e-6, interior.max()


def test_advisory_is_retired(caplog) -> None:
    """零穿透告示随语义一并退役：函数不存在、步进不刷 "zero penetration"。"""
    s = _solver(1)
    assert not hasattr(s, "_warn_species_fixedvalue"), (
        "A8 告示应已随零穿透语义退役（2026-09-28）"
    )
    with caplog.at_level("WARNING"):
        for _ in range(3):
            s.step()
    msgs = "\n".join(r.getMessage() for r in caplog.records)
    assert "zero penetration" not in msgs, msgs
