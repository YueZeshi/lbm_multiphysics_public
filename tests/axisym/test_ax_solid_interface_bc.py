"""内边界气固界面（solid>=1）—— 现在是**标准路径**，没有臂。

修的是 ax 标量输运的结构性缺口：`_ab_scalar_stream` 从来没有 `solid` 障碍
判据（只处理域界/周期面/开口面），所以 TF 分布**直接穿过**全固格，气相温度
以 alpha_g 而不是 alpha_s 扩散。流场侧早就有正确做法
（`_flow.ab_step_fluid` 的 `solid>=1 → opp[k]` half-way bounce-back），
标量侧缺同一分支。生产算例上的现象：cone 内 TF 976-996 K 而 TS 956 K
（1000 K 壁）——壁里躺着一层气相。

2026-11-15 起 `wall` 与 `flux` 两臂折进标准路径（`flowProperties
.solidInterfaceBC` 已退休），所以本文件断言的是**默认行为**：

1. **块必须被切断**：TF_S 在全固格上等于 TS_S 的镜像（口径换成 TF 的
   v_ref/v_scale）。
2. **界面必须传热**：冷固块被加热（绝热界面会让 TS 一步都不动）。
3. **物种同一条规则**（用户 2026-11-01：「物种能扩散进 solid>=1，这个不合理」）：
   块内恒 0，气侧 400 步内偏离 1.0 不到 5e-6。
4. **反面控制**：掩膜里没有 solid>=1 时，同一个算例的 TF 必须一步不动 ——
   证明上面两条不是空断言（门自证有牙）。

精确守恒不在这里做数值断言：两侧用同一个 q（同一函数、同一入参，dT 逐位反
对称），守恒是结构性的；生产腿上的读数见
`tests/docs/experiments/qz350_cone_outer_film_seal_2026-11-15.md`。
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

NR, NZ = 16, 10
BLOCK = [(i, j) for i in (8, 9) for j in range(2, 8)]
_SOLVER = {}


def solver(species=False, sealed=True):
    """One solver per (species, sealed): `sealed=False` 只是把掩膜留空。

    重跑 `ti.init` 会让先前创建的 field 指向死掉的 runtime（本套件里有过
    documented 的 access violation），所以 runtime 只初始化一次。
    """
    key = (bool(species), bool(sealed))
    if key in _SOLVER:
        return _SOLVER[key]
    if not _SOLVER:
        ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True,
        isChemical=bool(species),
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
        if species:
            s.set_species_BC(face, BC.zeroGradient)
    s.set_fluid_thermal_diff(0.05)
    s.set_solid_thermal_diff(0.005)
    # 容量必须显式给：`_fluid_capacity` 与 `solid_capacity_model` 都是 cp·rho，
    # 缺省 cp=0 会让界面 h=2·alpha·cap/dx 退化成 0 —— 通量静默为零。
    s.set_fluid_capacity(1.0)
    s.set_solid_capacity(1.0)
    if species:
        # 惰性示踪剂：它本来就不该出现在 solid>=1 里，所以"初始 1.0 全场"就是
        # 最好的探针——界面一挡，全固块必须保持 0（而不是被邻居不断补回来）。
        s.set_specie("N2", False, 28.0)
        s.set_specie_diff("N2", 0.05)
        s.set_inert_specie("N2")
    m = np.zeros((s.nr, s.nz), dtype=np.float32)
    if sealed:
        for (i, j) in BLOCK:
            m[i, j] = 1.0
    s.solid.from_numpy(m)
    # rhos（固相表观密度）是界面固侧容量 c_s 的因子；缺省 0 会让 c_s=tol，
    # 解析式 exchange 的 a→∞ ⇒ q→0，通量静默为零。体积式交换同样以
    # `rhos > tol` 为固相存在判据，这里直接把块填上。
    s.rhos.from_numpy(np.where(m > 0.0, 1.0, 0.0).astype(np.float32))
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.TF_S.fill(1.0)     # 热"气"
    s.TS_S.fill(0.0)     # 冷固块
    if species:
        s.init_specie("N2", 1.0)
    s.init_simulation()
    _SOLVER[key] = s
    return s


def run(species=False, sealed=True, steps=200):
    s = solver(species=species, sealed=sealed)
    for _ in range(steps):
        s.step()
    ti.sync()
    out = {
        "TF": s.TF_S.to_numpy().copy(),
        "TS": s.TS_S.to_numpy().copy(),
        "tf_ref": float(s.TF_v_ref), "tf_scale": float(s.TF_v_scale),
        "ts_ref": float(s.TS_v_ref), "ts_scale": float(s.TS_v_scale),
    }
    if species:
        out["N2"] = s.sp_S[0].to_numpy().copy()
    return out


def _mirror(S, ts_ref, ts_scale, tf_ref, tf_scale):
    return (ts_ref + S * ts_scale - tf_ref) / tf_scale


def _cells():
    return ([i for i, _ in BLOCK], [j for _, j in BLOCK])


def test_gas_does_not_penetrate_the_solid_block():
    """全固格里的 TF 不再是 1.0（热"气"），而是 TS 的镜像。"""
    r = run()
    want = _mirror(r["TS"], r["ts_ref"], r["ts_scale"], r["tf_ref"], r["tf_scale"])
    np.testing.assert_allclose(r["TF"][_cells()], want[_cells()], rtol=0, atol=2e-6)


def test_interface_moves_heat_into_the_cold_block():
    """冷固块必须被加热：绝热界面会让 TS 一步都不动。"""
    r = run()
    ts_phys = r["ts_ref"] + r["TS"] * r["ts_scale"]
    hot = ts_phys[_cells()].max()
    assert hot > 0.05, f"固块最高温只到 {hot:.4g}：界面热流没有接上"


def test_empty_mask_control_changes_nothing():
    """反面控制：没有 solid>=1 时 TF 必须一步不动，证明上面的断言不是空的。"""
    r = run(sealed=False)
    assert np.allclose(r["TF"], 1.0, atol=1e-9), (
        "掩膜为空时 TF 仍在变 —— 说明被测量到的变化不是来自界面门")


def test_species_stay_out_of_the_solid_block():
    r = run(species=True, steps=400)
    blk = r["N2"][_cells()]
    assert blk.max() == 0.0, f"固块里出现了物种：max={blk.max():.6g}"
    gas = np.ones_like(r["N2"], dtype=bool)
    gas[_cells()] = False
    inside = r["N2"][gas]
    assert np.abs(inside - 1.0).max() < 5e-6, (
        f"气相侧被放空/污染：max|d|={np.abs(inside - 1.0).max():.3e}")


def test_interface_h_override_and_auto():
    s = LBM2DAxialSolver(Lx=4.0, Ly=8.0, nz=8, dx=1.0, dt=1.0, isThermal=True,
                         streaming_model=STREAMING_MODEL.AB)
    assert float(s._solid_gas_h) == -1.0, "缺省必须是 auto"
    s.set_solid_interface_h(250.0)
    assert float(s._solid_gas_h) == 250.0
    s.set_solid_interface_h(-1.0)
    assert float(s._solid_gas_h) == -1.0


def test_interior_temperature_mode_is_validated():
    s = LBM2DAxialSolver(Lx=4.0, Ly=8.0, nz=8, dx=1.0, dt=1.0, isThermal=True,
                         streaming_model=STREAMING_MODEL.AB)
    s.set_solid_interior_temperature("none")
    assert s._solid_gas_ts_from_wall is False
    with pytest.raises(ValueError, match="solidInteriorTemperature"):
        s.set_solid_interior_temperature("wallbc")
