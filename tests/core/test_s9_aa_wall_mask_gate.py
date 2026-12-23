"""S9（静态审计）：AA 标量/宏量内核的 wall_mask 门。

AB/SLBM 的流体/纯固体分区谓词是 ``wall_mask<1 ∧ solid<1``：wall 角色
格（含 PLIC 部分格，app._merge_geometry_roles 按 occupancy>0 打
wall_mask）不进流体支路。AA 流场内核同门，但标量与宏量内核此前缺门
——wall 部分格被按多孔处理（TF 以冻结流速完整碰撞+演化），与 SLBM
不一致。修复后 AA 与 SLBM 同语义：wall 格走纯固体支路（TS 传导 +
固相源，TF 冻结）。

已知残留（修复时发现，未动 AB）：AB 的 wall 格 TF 既不碰撞也不订源，
但仍被邻居流体的 TF 流送写入（_ab_fluid_streaming 对 solid[ip]<1 的
格一律写 TF）——"被动流送缓冲"quirk，与 AA/SLBM 的纯固体语义仍有
出入；改 AB 会触及 wall 几何生产配置，留作独立语义项。

夹具：中格 solid=0.5 + wall_mask=1（wall 部分格），对照格 solid=0.5
无 wall_mask（多孔格）。加 TF/TS 梯度后步进：
  - AA：wall 格 TF 逐位冻结；TS 继续导热；对照多孔格 TF 正常扩散。
  - AB：共同不变式（有限性、TS 演化、对照格演化）；TF 行为见上注。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

NX = NY = NZ = 10
WALL = (5, 5, 5)
CTRL = (7, 7, 7)


def _make(streaming):
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[streaming]
    s = LBM3DSolver(
        NX, NY, NZ, 1.0, 1.0, "s9_wall_gate",
        isThermal=True, isChemical=False, isPoro=False,
        isRadiation=False, streaming_model=sm,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.solid.fill(0.0)
    s.solid[WALL] = 0.5
    s.solid[CTRL] = 0.5
    # wall 部分格：occupancy>0 → wall_mask=1（app._merge_geometry_roles 语义）
    s.wall_mask.fill(0.0)
    s.wall_mask[WALL] = 1.0
    # TF/TS 初始条件：单邻格扰动（D_lu=3e-5 极小，30 步内信号只达相邻格）
    #   wall=(5,5,5) 的 +x 邻格 (6,5,5) 扰动 → wall 格 TS 有传导信号；
    #   ctrl=(7,7,7) 的 +x 邻格 (8,7,7) 扰动 → ctrl 格 TF 有扩散信号。
    tf = np.full((NX, NY, NZ), 0.7, dtype=np.float32)
    tf[6, 5, 5] = 0.3
    tf[8, 7, 7] = 0.3
    s.init_field(s.TF.S, tf)
    ts = np.full((NX, NY, NZ), 0.3, dtype=np.float32)
    ts[6, 5, 5] = 0.6
    ts[8, 7, 7] = 0.6
    s.init_field(s.TS.S, ts)
    s.init_simulation()
    s.init_kernel()
    return s


@pytest.mark.slow
def test_aa_wall_partial_cell_tf_frozen():
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = _make("aa")
    tf_wall_0 = float(s.TF.S.to_numpy()[WALL])
    ts_wall_0 = float(s.TS.S.to_numpy()[WALL])
    tf_ctrl_0 = float(s.TF.S.to_numpy()[CTRL])
    for _ in range(30):
        s.step()
    tf = s.TF.S.to_numpy()
    ts = s.TS.S.to_numpy()
    assert np.all(np.isfinite(tf)) and np.all(np.isfinite(ts))
    # wall 部分格 TF 逐位冻结（修复前：被按多孔处理而以冻结流速碰撞演化）
    assert float(tf[WALL]) == tf_wall_0, (
        f"AA: wall 部分格 TF 被演化 {tf_wall_0} → {float(tf[WALL])} "
        "（S9：wall_mask>=1 ∧ solid<1 应走纯固体支路，镜像 SLBM）"
    )
    # wall 部分格 TS 继续导热（邻格 0.6 → 本格 0.3 有传导信号）
    assert float(ts[WALL]) != ts_wall_0
    # 对照多孔格 TF 正常扩散（邻格扰动信号）
    assert float(tf[CTRL]) != tf_ctrl_0
    # 对照多孔格 TS 同样演化（TS 演化不因本修复改变）
    assert float(ts[CTRL]) != 0.3
