"""ax IBM 环加权判据的标定读数（门限出处 = tests/axisym/test_ax_ibm_guard.py）。

三件事：

1. **实测**（Taichi 腿）：标记在 r=i+0.5（格中心）与 r=i（整数半径）时，
   场环加权 ``2πΣ r_i,lu f_ibm`` 与标记环加权 ``2π r_m F_m`` 的相对偏差；
2. **纯 Python 格架预测**（无 JIT）：同一标记在「cell-centred（现行）」与
   「node-frame（回归形态：``_node_position`` 退回 ``i``）」两种口径下的
   径向质心偏差 ⟨r⟩−r_m —— 这条给出**门的齿**；
3. 未加权和 / 环加权和 的倍数（反例门的齿）。

**控制台编码纪律**：判据仪器的 print 只用 GBK 可编码字符（中文 + ASCII 数学）。
第一版在标题里打了 ``⟨r⟩−r_m``，在 Windows 原生 GBK 控制台上直接
``UnicodeEncodeError`` 退出——判决仪器不能靠 ``PYTHONIOENCODING`` 才跑得动。

**关键发现（ 实测，与写门限前的预期相反）**：现行约定
``i0 = floor(p−0.5)`` + 节点位 ``i+0.5`` 让 4 点 φ4 的一阶矩在
**p=i+0.5 与 p=i 两处都精确为 0**（偏移集 {−1,0,1,2} 权重 {.25,.5,.25,0}
与 {−1.5,−0.5,0.5,1.5} 权重 {.073,.427,.427,.073} 各自对称），只在两者之间
（如 p=i+0.8）露出 ~1.85e-2 lu 的核离散偏差。⇒ 质心门**无法**靠「把标记
挪到另一个位置」获得判别力（两种位置在现行代码下同为 1e-8 实测）。

**门的齿来自口径一致性**（环权重恒读 ``r_field=(i+0.5)dx`` 而核也必须把
格点 i 当成 ``i+0.5``）：node-frame 回归在 p=i+0.5/i 两处都给整架平移
⟨r⟩−r_m = **+0.5 lu**（相对 8.3 % @ r=6.0、3.4 % @ r=14.5），比实测门限
1e-5 大 **3 个量级**、比同位置核误差（那里为 0）更是无穷大；在 p=i+0.8
它给 +0.521 = 0.5 + 自身核误差，仍是核离散（2.7e-3 相对）的 ~19 倍。
⇒ 门限取在 1e-5：比实测地板（8.7e-8）高 ~2 个量级，比最小回归签名低 ~3 个
量级。
"""
from __future__ import annotations

import argparse

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, IBM_MODEL


def phi4(r: float) -> float:
    """与内核 _phi4 同一维数核（|r|<=2 支撑）。"""
    return 0.25 * (1.0 + np.cos(np.pi * r * 0.5)) if abs(r) <= 2.0 else 0.0


def ring_centroid(p: float, cell_centred: bool) -> float:
    """4 点支撑在**环权重口径**下的径向质心（复刻 _support_origin/_node_position）。

    ``cell_centred=False`` = 回归形态：核把格点 i 当成位于 ``i``（偏移按 i 算、
    支撑原点 floor(p)），但场环加权读的仍是 ``r_field=(i+0.5)dx`` ⇒ 质心整架
    外移半格（在 p=i+0.5 / p=i 两处精确 +0.5；p=i+0.8 处为 0.5+自身核误差）。
    这正是 修掉的那个 bug 的几何签名。
    """
    i0 = int(np.floor(p - 0.5)) if cell_centred else int(np.floor(p))
    idx = np.arange(i0 - 1, i0 + 3)
    # 核用的“格架位置”：现行 = 节点中心 i+0.5；回归 = 节点号 i
    kernel_pos = idx + 0.5 if cell_centred else idx.astype(float)
    w = np.array([phi4(kp - p) for kp in kernel_pos])
    # 环权重（hydro_force 用的量）永远是 r_field = (i+0.5)
    ring_pos = idx + 0.5
    return float((ring_pos * w).sum() / w.sum())


def make(nr=24, nz=80, nu=0.02):
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0)
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.rho.fill(1.0); s.v.fill(0.0); s.v_raw.fill(0.0)
    # ax ext_f 布局 = [径向, 轴向, 未使用]（_ext_acc 硬编码第三分量为 0）
    s.ext_f[None] = ti.Vector([0.0, 2e-5, 0.0])
    s.flow.init_flow_strict()
    s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    s.ibm.update_guo_factor()
    return s


def ring_rel(s, r_m: float, j: int = 40) -> tuple[float, float]:
    pos = np.array([[r_m, float(j)]], dtype=np.float32)
    vel = np.array([[0.0, 1e-3]], dtype=np.float32)
    s.ibm.set_markers(pos, vel)
    s.step()
    f = s.ibm.f_ibm.to_numpy().astype(np.float64)
    r_lu = s.ibm.ring_volume_weight_lu().astype(np.float64)
    field_ring = 2.0 * np.pi * np.einsum("i,ijk->k", r_lu, f)
    mk = s.ibm.marker_force.to_numpy()[:1].astype(np.float64)
    marker_ring = 2.0 * np.pi * r_m * mk[0, 1]
    unweighted = f.sum(axis=(0, 1))[1]
    return abs(field_ring[1] - marker_ring) / abs(marker_ring), abs(unweighted / marker_ring)


def leg_predict() -> None:
    # 控制台编码纪律：本脚本的 print 只用 GBK 可编码字符（中文 + ASCII 数学），
    # ⟨r⟩/−/%-号宽度等字符在 Windows 原生 GBK 控制台上会 UnicodeEncodeError
    # ——判决仪器必须能在任何机器上一键复现，不能靠 PYTHONIOENCODING。
    print("== 格架口径预测（纯 Python，无 JIT）：径向质心偏差 <r>-r_m ==")
    print("  现行 cell-centred vs 回归 node-frame；门限 1e-5 的齿 = 右两列")
    for i in (6, 10, 14):
        for p in (i + 0.5, float(i), i + 0.8):
            cc = ring_centroid(p, True) - p
            nd = ring_centroid(p, False) - p
            print(f"    r_m={p:>6.1f}: cell-centred {cc:+.3e} ({abs(cc) / p:.3e} rel)"
                  f" | node-frame {nd:+.3e} ({abs(nd) / p:.3e} rel)")


def leg_jit() -> None:
    print("== 实测（nr=24, nz=80, 单标记, j=40）：一阶矩偏差 + 未加权/环加权倍数 ==")
    s = make()                  # 单进程单求解器：多次 ti.init 在本机是 SIGSEGV 族
    for i in (6, 10, 14):
        rel_cc, ratio_cc = ring_rel(s, i + 0.5)
        rel_nd, ratio_nd = ring_rel(s, float(i))
        rel_of, ratio_of = ring_rel(s, i + 0.8)
        print(f"    i={i:>2} r=i+0.5: 偏差 {rel_cc:.3e} | 未加权/环加权 {ratio_cc:.3f}")
        print(f"    i={i:>2} r=i    : 偏差 {rel_nd:.3e} | 未加权/环加权 {ratio_nd:.3f}")
        print(f"    i={i:>2} r=i+0.8: 偏差 {rel_of:.3e} | 未加权/环加权 {ratio_of:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("leg", choices=["predict", "jit"], nargs="?", default="predict")
    args = ap.parse_args()
    (leg_predict if args.leg == "predict" else leg_jit)()
