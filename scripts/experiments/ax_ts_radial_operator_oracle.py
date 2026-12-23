"""ax 径向标量输运**算子判别**：求解器解的是柱坐标 (1/r)T_r 还是球坐标 (2/r)T_r？

背景（ OF 对标 + 全场回归不可辨识）：
  · `_flow.py` 注释记载：H=r·g 的 r-重标 D2Q5 恢复
    `dg/dt = D[∂²g/∂r² + (2/r)∂g/∂r + ∂²g/∂z²]`——**球**坐标项，柱坐标需要
    (1/r)；补偿源 S_H = −D·r·g_r 的**面通量 C_r 路线**「 实现试验
    发散（格点单位校准错误），已撤」⇒ 默认 `TS_cyl_correction=0.0` 下残余项仍在。
  · 用生产场做最小二乘（`ax_solid_energy_ledger.py`）判不动：T_rr、T_r/r、T_zz
    在光滑场上强共线（四元系数随窗口单调漂移、α_z 塌到 0.34×）⇒ 必须合成实验。

实验：整盘固体、z 向周期（场在 z 均匀 ⇒ 纯径向）、无流动/无化学/无辐射、
TF=TS（换热驱动恒零）。初始条件取**柱坐标无流壁基模** J0(3.8317·r/R)，演化到
Fo=αt/R²。同格架、同 r_face=i·dx 约定下用**独立一维守恒 FV 参考解**跑两遍：
  β=1（柱）：V=2πr_c·dr, S_f=2πr_f, d⟨r²⟩/dt=4α
  β=2（球）：V=4πr²_c·dr, S_f=4πr_f², d⟨r²⟩/dt=6α
LBM 剖面贴 β=1 ⇒ 圆柱闭合正确；贴 β=2 ⇒ 残余球坐标项即平剖面根因
（生产场 α_implied=1.50× 恰为 6α/4α，已是强指示）。

用法：
    python scripts/experiments/ax_ts_radial_operator_oracle.py [D_lu] [Fo]
默认 D_lu=8.67e-4（生产 park_macro_ax：α=2.168e-7, DT=1e-3, DX=5e-4）、Fo=0.12。
"""
import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ax_ts_effective_diffusivity_probe import build  # 复用求解器构造

DX, DT = 5e-4, 1e-3
NR, NZ = 26, 4
J0_ROOT = 3.8317059702075125          # 柱坐标基模：J0'(λR)=0 → λR = 3.8317


def j0(x):
    """整阶 Bessel J0（幂级数，本题 |x|≤3.84 收敛到机器精度）。"""
    term = np.ones_like(np.asarray(x, dtype=float))
    s = term.copy()
    for k in range(40):
        term = term * -(x * x) / (4.0 * (k + 1) * (k + 1))
        s = s + term
    return s


def fv_reference(beta, n_r, dx, alpha, t_end, init):
    """一维守恒径向 FV（β=1 柱 / β=2 球）。面在 i·dx（与求解器 r_face 同约定）：
    轴面 r=0 面积 0 ⇒ 自动无流；外壁 no-flux（初始基模本身 dT/dr|_R=0）。"""
    rc = (np.arange(n_r) + 0.5) * dx
    T = init.astype(np.float64).copy()
    if beta == 1:
        vol = 2.0 * np.pi * rc *dx
    else:
        r_in, r_out = np.arange(n_r) * dx, (np.arange(n_r) + 1) * dx
        vol = (4.0 / 3.0) * np.pi * (r_out ** 3 - r_in ** 3)
    face_r = np.arange(1, n_r) * dx                      # 内部面（不含轴/壁）
    area = 2.0 * np.pi * face_r if beta == 1 else 4.0 * np.pi * face_r ** 2
    n_sub = max(1, int(np.ceil(t_end / (0.2 * dx * dx / alpha))))
    dt_ref = t_end / n_sub
    for _ in range(n_sub):
        F = -alpha * area * np.diff(T) / dx              # 面 (i−1,i) 外向通量
        div = np.zeros_like(T)
        div[1:] += F / vol[1:]
        div[:-1] -= F / vol[:-1]
        T += dt_ref * div
    return T


def main():
    ti.init(arch=ti.cpu)
    d_lu = float(sys.argv[1]) if len(sys.argv) > 1 else 2.168e-7 * DT / DX**2
    fo = float(sys.argv[2]) if len(sys.argv) > 2 else 0.12
    s, _ = build(NR, NZ, DX, DT, d_lu)
    nr, nz = s.nr, s.nz
    R = nr * DX                                   # 壁在最后格外半格（halfway）
    rc = (np.arange(nr) + 0.5) * DX
    alpha = d_lu * DX * DX / DT
    t_end = fo * R * R / alpha
    n_steps = int(round(t_end / DT))
    init = 0.1 + 0.05 * j0(J0_ROOT * rc / R)      # 基线 0.1 使读数为正（钳位已删）
    grid = np.tile(init[:, None], (1, nz)).astype(np.float32)
    s.init_field(s.TS_S, 0.0)
    s.TS_S.from_numpy(grid)
    s.init_field(s.TF_S, 0.0)
    s.TF_S.from_numpy(grid)
    s.init_simulation()
    print(f"D_lu={d_lu:.4e}  α={alpha:.4e} m²/s  nr={nr} R={R*1000:.2f}mm  "
          f"Fo={fo}  t_end={t_end:.2f}s ({n_steps} 步)  nz={nz}（z 均匀 ⇒ 纯径向）")
    for step in range(1, n_steps + 1):
        s.step()
    prof = s.TS_S.to_numpy().mean(axis=1).astype(np.float64)
    ref = {b: fv_reference(b, nr, DX, alpha, t_end, init) for b in (1, 2)}

    def rms_vs(a):
        return float(np.sqrt(np.mean((prof - a) ** 2)) / 0.05)

    d_cs = lambda p: float(p[0] - p[-1])
    print(f"  剖面 RMS/amp :  vs 柱(β=1) = {rms_vs(ref[1]):.4f}   "
          f"vs 球(β=2) = {rms_vs(ref[2]):.4f}")
    print(f"  ΔT(心−表)    :  LBM = {d_cs(prof):.5f}   柱 = {d_cs(ref[1]):.5f}   "
          f"球 = {d_cs(ref[2]):.5f}   (初始 {d_cs(init):.5f})")
    print(f"  衰减比 ΔT/ΔT0:  LBM = {d_cs(prof)/d_cs(init):.4f}   "
          f"柱 = {d_cs(ref[1])/d_cs(init):.4f}   球 = {d_cs(ref[2])/d_cs(init):.4f}")
    print("  r/R     : " + " ".join(f"{r/R:7.3f}" for r in rc[::3]))
    print("  LBM     : " + " ".join(f"{v:7.4f}" for v in prof[::3]))
    print("  柱(β=1) : " + " ".join(f"{v:7.4f}" for v in ref[1][::3]))
    print("  球(β=2) : " + " ".join(f"{v:7.4f}" for v in ref[2][::3]))
    # 库存（应各自守恒，作为参考解自身的正确性核验）
    v1 = 2.0 * np.pi * rc * DX
    print(f"  库存漂移: LBM = {(np.dot(rc, prof)/np.dot(rc, init)-1):+.2e}"
          f"   柱参考 = {(np.dot(v1, ref[1])/np.dot(v1, init)-1):+.2e}")


if __name__ == "__main__":
    main()
