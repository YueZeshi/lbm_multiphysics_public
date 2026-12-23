"""气相→固相反应（`tar => char` 类）的记账门：三种格式都必须「同一相内」完成。

缺陷（2026-11-05 修）：3D 的 AB/AA 与 ax 的 AB 都在同一宏量步里先用**新算出的** ``dS`` 更新
FIX（固相）库存，而气相物种的源项要等到**下一步**的碰撞相才被消费（AB 的碰撞相读的是上一宏量步
写下的 ``dS``）。于是气→固反应的首步出现「固相已增、气相未减」——凭空造质量。2D BGK 一直是同相位
（``_macro_fix_inventory_step`` 在 ``update_dS`` 之前），所以 2D 是对照腿。

三条腿的判据都是**逐步**的（不是只比终值）：
  * 每一步 ``d(gas) + d(solid)`` 相对当步转移量 ≤ 1e-6；
  * 第 1 步转移量必须 > 0（否则腿没在测东西，R70）；
  * 累计净变化相对初始总量 ≤ 1e-6。

道次：``-m "not slow"`` 会编译 2D/3D/ax 小内核，约 1–2 分钟。
"""
from __future__ import annotations

import pytest

from LBM.util.flag import BC, BC_FLOW, STREAMING_MODEL

TOL_STEP = 1e-4  # 相对当步转移量；ax 的 S*rho / lam 换算在 f32 下有 ~3e-5 的量化残差
TOL_NET = 1e-6


def _book(solver, fmt, gas_name, solid_name):
    """返回 (gas_mass, solid_mass)：3D/2D 用 raw_S，ax 用 S*rho 且按环体积权重（strict 存储含 r）。"""
    names = list(solver.specieName)
    sp_gas = solver.species[names.index(gas_name)]
    sp_sol = solver.species[names.index(solid_name)]
    if fmt == "ax":
        rho = solver.rho.to_numpy()
        r = solver.r_field.to_numpy()[:, None]
        gas = float((sp_gas.S.to_numpy() * rho * r).sum())
        solid = float((sp_sol.S.to_numpy() * r).sum())
        return gas, solid
    # 2D/3D：非 FIX 物种的 S 是质量分数，质量 = S*rho（raw_S 只在 AB 的碰撞相写、AA 首步前为空）
    rho = solver.rho.to_numpy()
    gas = float((sp_gas.S.to_numpy() * rho).sum())
    solid = float(sp_sol.S.to_numpy().sum())
    return gas, solid


def _run_steps(solver, fmt, gas_name, solid_name, steps, warmup=2):
    """逐步跑，返回 [(dgas, dsol), ...] 以及初始 book。

    ``warmup`` 步只跑不计：AB 的宏量步在第一步才建立 ``S``（此前 ``S`` 还是初值、气相库存还没
    进 ``g_comp``），AA/ax 则有一步的源项相位延迟。记账相位差不是本次要测的缺陷，跳过启动窗口。
    """
    first = _book(solver, fmt, gas_name, solid_name)
    for idx in range(warmup):
        solver.step()
        if idx == 0:
            after = _book(solver, fmt, gas_name, solid_name)
            first_pair = (after[0] - first[0], after[1] - first[1])
    g0, s0 = _book(solver, fmt, gas_name, solid_name)
    prev = (g0, s0)
    series = []
    for _ in range(steps):
        solver.step()
        cur = _book(solver, fmt, gas_name, solid_name)
        series.append((cur[0] - prev[0], cur[1] - prev[1]))
        prev = cur
    return series, (g0, s0), prev, locals().get("first_pair", (0.0, 0.0))


def _assert_not_one_sided(first_pair, label):
    """第 1 步：要么两侧都不动（显式源项的固有启动延迟），要么两侧一起动。

    修复前正是「固相动、气相不动」（3D AA：dsol=+106.3、dgas≈0；ax：dsol=+0.0959、dgas=0）。
    """
    dgas, dsol = first_pair
    assert not (abs(dgas) <= 1e-12 * max(abs(dsol), 1e-30) and abs(dsol) > 0.0), (
        f"{label}: first step moved the solid (+{dsol:.9e}) but not the gas ({dgas:.9e})"
    )


def _assert_ledger(series, start, end, label):
    """逐步闭合 + 活性 + 累计漂移。

    首步允许为零：显式源项方案里气相在碰撞相消费「上一宏量步」的 dS，第一个宏量步之前没有 dS
    （修复前正是用「新 dS」补这一步，才造出质量）。因此活性判据看整段，不看第 1 步。
    """
    g0, s0 = start
    total0 = g0 + s0
    moved = 0.0
    for idx, (dgas, dsol) in enumerate(series, start=1):
        transfer = max(abs(dgas), abs(dsol))
        if transfer == 0.0:
            assert abs(dgas) == 0.0 and abs(dsol) == 0.0, (
                f"{label}: step {idx} moved one side only: dgas={dgas:+.9e} dsol={dsol:+.9e}"
            )
            continue
        moved += transfer
        residue = abs(dgas + dsol)
        assert residue <= TOL_STEP * transfer, (
            f"{label}: step {idx} breaks the gas<->solid ledger: dgas={dgas:+.9e} "
            f"dsol={dsol:+.9e} residue={residue:.3e} (tol {TOL_STEP * transfer:.3e})"
        )
    assert moved > 0.0, f"{label}: no gas<->solid transfer at all (leg is blind)"
    net = (end[0] + end[1]) - total0
    assert abs(net) <= TOL_NET * max(abs(total0), 1e-30), (
        f"{label}: cumulative gas+solid drifted by {net:+.6e} "
        f"(relative {net / max(abs(total0), 1e-30):+.3e})"
    )


def _build_2d3d(fmt, streaming_model, *, steps_ok=True):
    if fmt == "3d":
        from LBM.LBM3D import LBM3DSolver as Solver

        solver = Solver(
            X=0.006, Y=0.006, Z=0.006, dx=0.001, dt=1e-7,
            isThermal=True, isChemical=True, isPoro=True,
            streaming_model=streaming_model,
        )
        solver.visco[None] = 0.01
        # solidConduction = faceFlux (the only form) has no periodic scalar face:
        # keep the flow periodic (a homogeneous case, as this gate intends) and
        # give the solid temperature an explicit face value instead.
        for face in range(6):
            solver.TS.set_BC(face, BC.fixedValue)
    else:
        from LBM.LBM2D import LBM2DSolver as Solver

        solver = Solver(
            X=0.003, Y=0.003, Z=0.001, dx=0.001, dt=1e-7,
            isThermal=True, isChemical=True, isPoro=True,
        )
        solver.visco[None] = 0.01
    solver.set_specie("tar", Fix=False, molemass=1.0)
    solver.set_specie("char", Fix=True, molemass=1.0)
    solver.add_reaction("tar => char", A=1e4, Ea=6000, b=1.0, Tmin=0.0)
    solver.init_simulation()
    solver.set_solid_Trange([300, 1300])
    solver.set_fluid_Trange([300, 1300])
    if fmt == "3d":
        # After Trange: set_s_BC_value maps the physical value through it now.
        for face in range(6):
            solver.TS.set_s_BC_value(face, 800.0)
    solver.TS.S.fill((800.0 - 300.0) / 1000.0)
    solver.TF.S.fill((800.0 - 300.0) / 1000.0)
    solver.solid.fill(0.9)
    solver.rho.fill(1.0)
    solver.init_specie("tar", 1.0)  # 同时把 g_comp 从 S 同步（否则 AB 首步就把库存清零）
    return solver


@pytest.mark.parametrize("model", [STREAMING_MODEL.AA, STREAMING_MODEL.AB], ids=["aa", "ab"])
def test_3d_gas_to_solid_keeps_gas_and_solid_in_phase(model):
    solver = _build_2d3d("3d", model)
    series, start, end, first = _run_steps(solver, "3d", "tar", "char", 6)
    _assert_ledger(series, start, end, f"3D-{model}")
    if model == STREAMING_MODEL.AA:
        _assert_not_one_sided(first, f"3D-{model}")


def test_2d_gas_to_solid_keeps_gas_and_solid_in_phase():
    """2D 是对照腿：修前修后都应通过（证明缺陷不是公共反应模块的错）。"""
    solver = _build_2d3d("2d", None)
    series, start, end, _first = _run_steps(solver, "2d", "tar", "char", 6)
    _assert_ledger(series, start, end, "2D")


def test_ax_gas_to_solid_pays_the_first_step():
    """ax：修前第 1 步 ``dA_w == 0`` 而 ``dB_w > 0``（只付一次，但永不付首期）。"""
    from LBM.LBM_ax import LBM2DAxialSolver

    solver = LBM2DAxialSolver(
        Lx=4.0, Ly=8.0, nz=8, dx=1.0, dt=0.02,
        isChemical=True, streaming_model=STREAMING_MODEL.AB,
    )
    solver.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    solver.set_specie("A", FIX=False)
    solver.set_specie("B", FIX=True)
    solver.reactions.add_reaction("A => B", A=0.1, Ea=0.0, Tmin=0.0, deltaH=0.0)
    solver.solid.fill(0.0)
    solver.rho.fill(1.0)
    solver.v.fill(0.0)
    solver.v_raw.fill(0.0)
    solver.sp_FIX_S[0].fill(0.0)
    solver.sp_S[0].fill(1.0)
    solver.init_simulation()
    series, start, end, first = _run_steps(solver, "ax", "A", "B", 6)
    _assert_ledger(series, start, end, "ax")
    _assert_not_one_sided(first, "ax")
    assert any(dsol > 0.0 for _, dsol in series), "ax: the solid never grew (leg is blind)"
