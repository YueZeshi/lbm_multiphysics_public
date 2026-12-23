"""Role: 3D checkpoint 重启的**连续性**门——不是「场能存能读」，而是「存读之后再跑，与一口气跑到底同一条轨迹」。

Callers: 长腿分块（README §7.25.31：150 s 的腿要按 25 s 分块跑，块间让 GPU 降温）、§8.3 第 5 条
「全长生产腿」；`pytest tests/core/test_restart_continuity_3d.py`。

与 `tests/core/test_checkpoint_restart.py` 的分工：那边验 export→import 后**当场**逐位一致；这边验
**继续步进以后**仍然一致——AB 的半步状态（`f`/`F` 镜像、`even_step`）、BC 积分器（`flow_error_int`）、
物种待处理源项（`dS`）、气体源（`drho`）、`gasState` 台账种子（`_pres_seeded`）都会在这条路径上被
重新初始化，漏一个就表现为「分块跑与连跑差一点点」，而那正是长腿分块最容易踩的坑。

牙齿（R62）：轨迹短于 6 步 ⇒ 断言「跑动过」（两臂终值必须与初值不同），否则「两臂相同」是空命题。

第二条腿 `test_restart_rebuilds_bc_profiles_and_rhos_ref` 补的是闭盒夹具天生看不见的两件事
（README 8.92 / OI-12，2026-11-21）：① `v_bc_profile`/`rho_bc_profile` 只由 `init_boundary()`
填，而它只在 `init_kernel()`←`init_simulation()` 里跑 —— 重启路径从不跑那串，于是入口盖章 v=0、
出口盖章 rho=0，出口整面塌成 `f=feq(0,.)=0`（实测第一步就 `|v|` 顶到 VELOCITY_LIMIT、rho 变负）；
② `rhos_ref`（t=0 表观固相密度）是 `thermalDiff: derived` 的分母，未入 ckpt ⇒ 重启后恒 0 ⇒
`max(0,tol)` ⇒ D≈2.8e7、ω≈9e-9，壳层固相导热被冻死。夹具因此带 inlet/outlet_pressure 两面 +
derived 固相导热，并照抄 runner 的重启序列（`prepare_restart_fields` → `import_checkpoint` →
`resume_python_init`），两条修复各自都有独立断言（`v_bc_profile[4]` 必须是 0.02、`rho_bc_profile[5]`
必须是 1.0、`rhos_ref` 和必须回到种子值）。
"""

from __future__ import annotations

import numpy as np
import pytest

TOL = 2e-5  # f32 场经 npz 往返 + 半步状态重建后的相对容差；实测 ~1e-7


def _build():
    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import STREAMING_MODEL

    # AB 是唯一能挂 p/rho_g 台账的格式（`set_pressure_evolution` 对 AA/ET 响亮拒绝），也正是长腿
    # 分块跑的那条路径：半步状态最多、最容易在 restart 处断。
    solver = LBM3DSolver(
        X=0.006, Y=0.006, Z=0.006, dx=0.001, dt=1e-7,
        isThermal=True, isChemical=True, isPoro=True,
        streaming_model=STREAMING_MODEL.AB,
    )
    solver.visco[None] = 0.01
    solver.set_specie("tar", Fix=False, molemass=1.0)
    solver.set_specie("char", Fix=True, molemass=1.0)
    solver.add_reaction("tar => char", A=1e4, Ea=6000, b=1.0, Tmin=0.0)
    solver.init_simulation()
    solver.set_solid_Trange([300, 1300])
    solver.set_fluid_Trange([300, 1300])
    solver.TS.S.fill((800.0 - 300.0) / 1000.0)
    solver.TF.S.fill((800.0 - 300.0) / 1000.0)
    solver.solid.fill(0.9)
    solver.rho.fill(1.0)
    solver.init_specie("tar", 1.0)
    # 台账臂：没有它，`_pres_seeded` 之类的状态根本不会参与，门就测不到分块最容易断的那一条。
    solver.set_gas_state(101325.0, 296.803, 879.0)
    solver.set_pressure_evolution(True, source_momentum=False)
    return solver


def _snapshot(solver):
    names = list(solver.specieName)
    out = {
        "rho": solver.rho.to_numpy().copy(),
        "v": solver.v.to_numpy().copy(),
        "TS": solver.TS.S.to_numpy().copy(),
        "TF": solver.TF.S.to_numpy().copy(),
    }
    for name in names:
        sp = solver.species[names.index(name)]
        out[f"S_{name}"] = sp.S.to_numpy().copy()
        # `raw_S` 才是 AB 碰撞相真正写入的库存（`S` 每步由 `g_comp` 恢复）；反应轨迹全靠它承载，
        # 只比 `S` 会得到「一动不动」的假象。
        out[f"raw_{name}"] = sp.raw_S.to_numpy().copy()
    summary = solver.pressure_summary()
    if summary.get("enabled"):
        out["p_abs"] = solver._p_abs.to_numpy().copy()
    return out


def _max_rel(a, b):
    scale = max(float(np.abs(a).max()), 1e-30)
    return float(np.abs(a - b).max()) / scale


class _QuietLogger:
    """`import_checkpoint` 要一个 logger；门里不需要它把每行都打出来。"""

    def info(self, *_a, **_k):
        pass

    def warning(self, *_a, **_k):
        pass

    def error(self, *_a, **_k):
        pass

    def debug(self, *_a, **_k):
        pass


def test_restart_reproduces_the_single_run_trajectory():
    straight = _build()
    # 活性判据必须比「init vs final」，不能比「final vs 常数场」：这个夹具的 `deltaH=0`、`rho` 均匀、
    # 速度为零，温度和密度**本来就一动不动**（拿它们当活性腿只会得到一条假红）。
    init = _snapshot(straight)
    for _ in range(12):
        straight.step()
    ref = _snapshot(straight)

    chunked = _build()
    for _ in range(6):
        chunked.step()
    import pathlib
    import shutil
    import tempfile

    from LBM.util.checkpoint import find_latest_checkpoint

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="ckpt3d_"))
    try:
        # `import_checkpoint` 吃的是**文件**，不是目录（喂目录会在 np.load 处 PermissionError）；
        # 目录入口是 `find_latest_checkpoint`，与 `cli.py --restart` 用的是同一个。
        chunked.export_checkpoint(str(tmp / "c0"))
        resumed = _build()
        resumed.import_checkpoint(find_latest_checkpoint(str(tmp / "c0")), {}, _QuietLogger())
        for _ in range(6):
            resumed.step()
        got = _snapshot(resumed)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 活性腿：两臂都必须真的动过，否则「相同」是空命题。气相看 `raw_S`、固相（FIX）看 `S`——两族的
    # 库存各写各的数组；`rho`/`TS`/`TF` 不在名单里（`deltaH=0`、闭盒、零速 ⇒ 恒初值，列进来只会假红）。
    moved = max(_max_rel(ref[k], init[k]) for k in ("raw_tar", "S_char"))
    assert moved > 1e-6, f"the straight run never moved any inventory (leg is blind): {moved:.3e}"

    worst = {k: _max_rel(ref[k], got[k]) for k in ref}
    bad = {k: v for k, v in worst.items() if v > TOL}
    assert not bad, (
        "restart broke the trajectory (chunked 6+6 vs straight 12): "
        + ", ".join(f"{k}={v:.3e}" for k, v in sorted(bad.items()))
        + f"; worst ok={max(worst.values()):.3e} (tol {TOL:.0e})"
    )


def test_restart_twice_is_still_continuous():
    """分块跑会重启多次，所以顺带把「重启后的重启」也钉住（第二次 import 的 s 点钟）。"""
    import pathlib
    import shutil
    import tempfile

    ref = _build()
    for _ in range(9):
        ref.step()
    expect = _snapshot(ref)

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="ckpt3d2_"))
    try:
        from LBM.util.checkpoint import find_latest_checkpoint

        solver = _build()
        for _ in range(3):
            solver.step()
        for idx in range(2):
            solver.export_checkpoint(str(tmp / f"c{idx}"))
            nxt = _build()
            nxt.import_checkpoint(
                find_latest_checkpoint(str(tmp / f"c{idx}")), {}, _QuietLogger()
            )
            solver = nxt
            for _ in range(3):
                solver.step()
        got = _snapshot(solver)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    worst = max(_max_rel(expect[k], got[k]) for k in expect)
    assert worst <= TOL, f"double restart drifted: {worst:.3e} (tol {TOL:.0e})"


def _build_flow():
    """Through-flow twin of `_build`: inlet on face 4, outlet_pressure on face 5, derived solid k.

    Two restart defects are invisible to a closed box (README 8.92 / OI-12):

    * `v_bc_profile` / `rho_bc_profile` are filled only by `init_boundary()`, which runs inside
      `init_kernel()` <- `init_simulation()`. A restart never runs that sequence, so both profiles
      stayed zero and the first `step_ab_bc_tail()` stamped v=0 on the inlet and rho=0 on the
      outlet. A closed box has no fixedValue/outlet_pressure face -> nothing to stamp.
    * `rhos_ref` (the frozen t=0 apparent solid density) is the denominator of the DERIVED solid
      diffusivity. A closed-box fixture with `thermal_diff_model == CONSTANT` never reads it.

    Deliberately chemistry-free and poro-free: this leg is JIT-bound (each `LBM3DSolver` instance
    re-specialises every kernel), and neither repair needs a species field -- `rhos_ref` is seeded
    from `solid` + `rhos`, both of which exist without chemistry.
    """
    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC_FLOW, STREAMING_MODEL

    solver = LBM3DSolver(
        X=0.006, Y=0.006, Z=0.008, dx=0.001, dt=1e-3,
        isThermal=True, isChemical=False, isPoro=False,
        streaming_model=STREAMING_MODEL.AB,
    )
    solver.visco[None] = 0.01
    # Composite solid: k/(rhos_ref*cp) -- the only model that consumes rhos_ref.
    solver.TS.cond = 0.25
    solver.TS.cm = 1500.0
    solver.set_solid_thermal_diff_derived()
    # Face 4 / 5 are the z-normal pair (profile shape (nx, ny, 1)), the same port the production
    # T783 leg uses (`forward` inlet / `back` outlet_pressure).
    for face in range(6):
        solver.set_BC(face, BC_FLOW.wall)
    solver.set_BC(4, BC_FLOW.inlet)
    solver.set_v_BC_value(4, [0.0, 0.0, 0.02])
    solver.set_rho_BC_value(4, 1.0)
    solver.set_BC(5, BC_FLOW.outlet_pressure)
    solver.set_rho_BC_value(5, 1.0)
    solver.init_simulation()
    solver.set_solid_Trange([300, 1300])
    solver.set_fluid_Trange([300, 1300])
    solver.TS.S.fill((800.0 - 300.0) / 1000.0)
    solver.TF.S.fill((600.0 - 300.0) / 1000.0)
    solid = np.zeros((solver.nx, solver.ny, solver.nz))
    solid[:, :, : solver.nz // 2] = 0.6          # partly solid half -> volumetric exchange runs
    solver.solid.from_numpy(solid)
    solver.rhos.fill(630.0)
    solver.rho.fill(1.0)
    solver.v.fill(0.0)
    # The production seeding path (`init_simulation` -> `_seed_rhos_ref`) ran before `solid`
    # existed in this fixture; re-run it now that the apparent density is set.
    solver._seed_rhos_ref()
    return solver


@pytest.mark.slow  # ~12 min, JIT-bound: two fresh LBM3DSolver instances (see below)
def test_restart_rebuilds_bc_profiles_and_rhos_ref():
    """A restart must rebuild both BC profiles and restore `rhos_ref` (README 8.92).

    Two solver instances only: the straight arm exports its own mid-run frame at step 10 and keeps
    going (an export is a pure read), so the resumed arm is compared against the same trajectory
    rather than against a third instance.
    """
    import pathlib
    import shutil
    import tempfile

    from LBM.util.checkpoint import find_latest_checkpoint

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="ckpt3dp_"))
    try:
        straight = _build_flow()
        init = _snapshot(straight)
        rhos_ref_seed = float(straight.rhos_ref.to_numpy().sum())
        for _ in range(10):
            straight.step()
        straight.export_checkpoint(str(tmp / "c0"))
        for _ in range(10):
            straight.step()
        ref = _snapshot(straight)

        resumed = _build_flow()
        # Exactly the sequence the runner takes on `--restart` (runner._load_initial).
        resumed.prepare_restart_fields()
        resumed.import_checkpoint(find_latest_checkpoint(str(tmp / "c0")), {}, _QuietLogger())
        resumed.resume_python_init()
        # Teeth on the two repairs, taken on the fields the kernels actually read.
        v_prof = resumed.v_bc_profile[4].to_numpy()
        rho_prof = resumed.rho_bc_profile[5].to_numpy()
        print(
            f"[profiles] v_bc_profile[4] z-max={float(v_prof[..., 2].max()):.6f}"
            f" rho_bc_profile[5] min={float(rho_prof.min()):.6f}"
            f" rhos_ref sum={float(resumed.rhos_ref.to_numpy().sum()):.6g}"
            f" (seed {rhos_ref_seed:.6g})"
        )
        assert float(v_prof[..., 2].max()) == pytest.approx(0.02, rel=1e-6), (
            "the restart did not rebuild v_bc_profile from v_BC: the NEE inlet kernel would stamp"
            " v=0 and the first step collapses the through-flow"
        )
        assert float(rho_prof.min()) == pytest.approx(1.0, rel=1e-6), (
            "the restart did not rebuild rho_bc_profile from rho_BC: the outlet_pressure face would"
            " stamp rho=0 and the outlet plane collapses to f=feq(0,.)=0"
        )
        assert rhos_ref_seed > 0.0, "fixture is blind: rhos_ref was never seeded"
        assert float(resumed.rhos_ref.to_numpy().sum()) == pytest.approx(rhos_ref_seed, rel=1e-6), (
            "rhos_ref did not survive the restart: thermalDiff: derived divides by it, so the solid"
            " conduction freezes at D ~ 2.8e7 LU"
        )
        for _ in range(10):
            resumed.step()
        got = _snapshot(resumed)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    moved = max(_max_rel(ref[k], init[k]) for k in ("rho", "v", "TF", "TS"))
    assert moved > 1e-6, f"the straight run never moved any field (leg is blind): {moved:.3e}"

    worst = {k: _max_rel(ref[k], got[k]) for k in ref}
    bad = {k: v for k, v in worst.items() if v > TOL}
    assert not bad, (
        "restart broke the through-flow trajectory (10 + resume 10 vs straight 20): "
        + ", ".join(f"{k}={v:.3e}" for k, v in sorted(bad.items()))
        + f"; worst ok={max(worst.values()):.3e} (tol {TOL:.0e})"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))



