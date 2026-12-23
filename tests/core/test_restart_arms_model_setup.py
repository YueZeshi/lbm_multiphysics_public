"""restart 只恢复状态，不恢复“模型武装” —— 曾让整条分段腿的固相演化静默冻死。

`SimulationRunner._load_initial(restart_path)` 的 restart 分支以前只做
`prepare_restart_fields()` + `import_checkpoint()`，**整段跳过**
`load_initial_conditions()`。而 porosityEvolution（`_evo_mask` / `rho_matrix` /
`solid0` / `_evo_fix_solid_S`）、`darcyUdf`、`emissivityUdf`、演化刷新后端与
间隔、`seed_rhos_refresh_envelope`、`geometry.<zone>.fixedWall` 全部由那次调用武装
⇒ restart 腿带着 `poro_evo = False` 和空掩码跑：`solid` / `rhos` / `coefDarcy`
逐位冻在 checkpoint 值上，只有物种在转化。2026-11-23 实测：五段 879 K faceFlux 腿
t = 150 s 时 842,700 格里 `solid` 与初始条件逐位相同（`runs/_fv879`），而同一次
分段跑的第 1 段是 fresh、武装过的 —— 冻结恰好从第一次 restart 开始。

判据（同一个 8^3 夹具，fresh 臂导出 checkpoint，第二个求解器走真 restart 路径）：
1. `poro_evo is True`；
2. `_evo_mask` 非空（区间 == 几何固相区）；
3. `solid0` 等于几何初始固相（不是被转化过的 checkpoint 固相 ⇒ Darcy 的
   `X = 1 - solid/solid0` 从 0 开始）；
4. `_evo_fix_solid_S` 非空（否则 refresh 直接 ValueError）；
5. `evo_refresh_backend == "kernel"` 且 `evo_refresh_interval == 2`（config 里
   显式声明，缺省是 numpy / 1）；
6. 把 wood 写成 315 kg/m^3 后 `refresh_evolution_fields()` 真的把 `solid` 写成
   0.3 —— 不是冻在 0.6。

修复前这六条全红（`_evo_restart_stale_probe.py` 在修复前的树上打印
`captured=[]`、`solid_env` 为 nan）；修复只把 `load_initial_conditions()` 挪回
restart 分支，import 仍然覆盖种子场，所以恢复的状态逐位不变。

道次：slow（真建两个 3D 求解器，各 8^3 格）。
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from LBM.config._case_factory import build_case
from LBM.run.runner import SimulationRunner

DX = 0.125
DT = 0.015625
RHO_MATRIX = 630.0 / (1.0 - 0.4)


def _cfg() -> dict:
    c = build_case(
        dim=3, nx=8, ny=8, nz=8, dx=DX, dt=DT, name="restart_arms_model_setup",
        chemistry=True, porous_media=True, temperature=True, viscosity=0.05,
        bc=dict.fromkeys(("left", "right", "down", "up", "forward", "back"), "wall"),
    )
    size = 8 * DX
    c["geometry"] = {"blob": {
        "type": "box",
        "center": [0.5 * size] * 3,
        "size": [0.5 * size] * 3,
    }}
    ic = c["initialCondition"]
    ic["solid"] = {"solid1": {
        "zone": "blob", "type": "poro", "porosity": 0.4, "rho": 630.0,
        "porousModel": "darcy", "darcy": 2.5e6,
        "exchangeSurface": 100.0, "exchangeCoef": 10.0, "emissivity": 0.6,
        "porosityEvolution": True,
        "refreshBackend": "kernel",
        "refreshInterval": 2,
    }}
    ic["chemical"] = {"wood": {"zone": "ALL", "value": 630.0},
                      "char": {"zone": "ALL", "value": 0.0}}
    c["chemicalProperties"]["diffusionForm"] = "concentration"
    c["chemicalProperties"]["reactions"] = [{
        "name": "wood decomposition", "equation": "wood <=> char",
        "rate-constant": {"A": 1.08e9, "b": 0.0, "Ea": 60000.0},
        "deltaH": 0.0, "unit": "mass-based", "kinetics": "mass-based",
    }]
    c["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    return c


def _runner(log):
    runner = SimulationRunner(_cfg(), log)
    runner.mode = "production"
    runner._load_all(False)
    return runner


def _solid_env(lb):
    env = lb._evo_mask.to_numpy() > 0
    assert env.any(), "the evolution mask is empty"
    return env


@pytest.mark.slow
def test_restart_rearms_the_model_setup(tmp_path):
    pytest.importorskip("taichi")
    import taichi as ti
    ti.init(arch=ti.cpu, offline_cache=False)
    log = logging.getLogger("restart-arms-test")
    log.addHandler(logging.NullHandler())

    # --- fresh arm: this is the only path that ever called load_initial_conditions
    fresh = _runner(log)
    fresh._load_initial(None)
    lb = fresh.lb
    lb.init_simulation()
    assert lb.poro_evo is True
    env = _solid_env(lb)
    solid0_ic = lb.solid0.to_numpy().copy()
    assert float(solid0_ic[env].mean()) == pytest.approx(0.6, abs=1e-6)
    assert len(lb._evo_fix_solid_S) >= 1

    frames = tmp_path / "ckpt"
    frames.mkdir()
    lb.export_checkpoint(str(frames))
    exported = sorted(frames.glob("step_*.npz"))
    assert exported, "export_checkpoint wrote no frame"

    # --- restart: exactly what run_segmented does at every segment boundary
    resumed = _runner(log)
    resumed._load_initial(str(exported[-1]))
    lb2 = resumed.lb
    lb2.resume_python_init()

    assert lb2.poro_evo is True, "restart left porosityEvolution unarmed"
    env2 = _solid_env(lb2)
    assert int(env2.sum()) == int(env.sum()), "restart armed a different evolution mask"
    np.testing.assert_array_equal(lb2.solid0.to_numpy(), solid0_ic)
    assert lb2._evo_fix_solid_S, "restart left _evo_fix_solid_S empty (refresh would raise)"
    assert lb2.evo_refresh_backend == "kernel", "refreshBackend was not re-armed"
    assert int(lb2.evo_refresh_interval) == 2, "refreshInterval was not re-armed"

    # The restored state still wins: solid is the checkpoint value, not the IC
    solid_ckpt = lb2.solid.to_numpy().copy()
    assert float(solid_ckpt[env2].mean()) == pytest.approx(0.6, abs=1e-6)

    # Teeth: a converted species must move solid through the refresh, not stay frozen
    for sp in lb2.species:
        if not getattr(sp, "is_solid", False):
            continue
        arr = sp.S.to_numpy()
        arr[env2] = 315.0 if sp.name.lower().startswith("wood") else 0.0
        sp.S.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    lb2.refresh_evolution_fields()
    solid_after = lb2.solid.to_numpy()
    expected = min(315.0 / RHO_MATRIX, 1.0)
    assert float(solid_after[env2].mean()) == pytest.approx(expected, abs=1e-5), (
        "solid did not follow the converted species after restart: "
        f"{float(solid_after[env2].mean()):.6f} != {expected:.6f}"
    )
