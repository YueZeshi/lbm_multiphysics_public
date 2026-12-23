"""轴链接 (0,1) 记账精确性——常驻回归门（逐链接预算/望远镜计账）。

结案证据的固化（结案报告 ）：
绝热壁空管、无源、z 周期下，每链接净交换从格库存望远镜递推：
    dH_0 = E_1；dH_i = E_i − E_{i+1}
目标 = 右格 F_des = −d_lu·(i·dx)·(S_i − S_{i−1})。历史缺陷签名 =
轴链接欠交付 1e-4..1e-2（ 面半径量纲修复前读数，已证伪）。
本门防止任何未来的流送/记账改动重新引入该缺陷。
"""
import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ, STEPS = 12, 4, 40
D_LU = 0.10


def _run_column():
    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_fluid_Trange([0.0, 1000.0])
    s.set_solid_Trange([0.0, 1000.0])
    s.set_TF_BC(0, BC.zeroGradient)
    s.set_TF_BC(1, BC.zeroGradient)          # 绝热壁：全场无重播种
    s.set_TF_BC(2, BC.periodic)
    s.set_TF_BC(3, BC.periodic)
    s.set_fluid_thermal_diff(D_LU)
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    r = s.r_field.to_numpy().astype(np.float64)
    blob = 200.0 + 120.0 * np.exp(-0.5 * ((r - 7.0) / 2.5) ** 2)
    s.TF_S.from_numpy(
        np.repeat(blob[:, None].astype(np.float32), NZ, axis=1)
    )
    s.init_simulation()
    return s


def test_axis_link_realizes_booking_target_exactly():
    s = _run_column()
    inv = np.zeros((NR, STEPS + 1))
    macros = np.zeros((NR, STEPS + 1))

    def snap(k):
        h = np.zeros(NR)
        for q in range(5):
            h += s.TF_g_comp[q].to_numpy().astype(np.float64).sum(axis=1)
        inv[:, k] = h
        macros[:, k] = h / s.r_field.to_numpy()

    snap(0)
    for k in range(1, STEPS + 1):
        s.step()
        snap(k)

    dH = np.diff(inv, axis=1)
    E = np.zeros((NR, STEPS))
    E[1] = dH[0]                              # 轴链接
    for i in range(2, NR):
        E[i] = E[i - 1] + dH[i - 1]
    tau = 3.0 * D_LU + 0.5
    d_lu = (tau - 0.5) / 3.0
    face = np.arange(1, NR, dtype=np.float64)
    tgt = d_lu * face[:, None] * (macros[1:, :-1] - macros[:-1, :-1])

    scale = float(np.abs(E[1:]).max())
    worst = float(np.abs(E[1:] - tgt).max())
    assert worst / scale < 1e-4, (
        f"逐链接交付偏离记账目标 {worst:.2e}（相对 {worst / scale:.2e}）；"
        f"轴链接 (0,1) 列: meas {E[1].mean():.6e} vs tgt {tgt[0].mean():.6e}"
    )
    # 轴链接单独收紧一个数量级（历史缺陷特征线）
    # 带符号累计口径：系统性欠交付（历史缺陷签名 1e-2..1e-4）存留于均值，
    # f32 快照噪声对消——这是缺陷探测口径，而非噪声地板口径。
    bias = float(np.sum(E[1] - tgt[0])) / float(np.sum(np.abs(tgt[0])))
    assert abs(bias) < 5e-5, (
        f"轴链接 (0,1) 累计交付偏离 {bias:.2e}（历史缺陷签名）"
    )
