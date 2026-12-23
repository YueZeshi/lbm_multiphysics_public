"""ax 固相能量账本 —— 用 VTK 全场上式校验 TS 方程的输运项。

动机（ OF 对标）：ax macro-TGA 688 K 腿的固相径向剖面比 OF 平 2 倍
（t=30 s：LBM 心 325.8 / 表 384.3 = 58.5 K，OF 306.5 / 427.0 = 120.5 K），
表而冷 43 K、中心热 19 K。Arrhenius（Ea=148 kJ/mol）对 43 K 的响应是 100 倍
速率差 —— 这正是 3D/ax 两条腿「te>600 s、char≈0」的量级来源。所以必须判定：
**是固相径向输运过快（数值/闭合），还是源项错位（辐射体吸收/换热太弱）**。

做法：对相邻两帧（Δt=10 s = 10000 步）在全固格上做最小二乘

    ΔTs/Δt  =  a · dTs  +  b · ∇²_cyl Ts

其中 dTs 是求解器自己写出的 pending 源场（TS.dS），∇²_cyl 由 Ts 场中心差分
（含 1/r 柱坐标项）。
  · 若 b ≈ α_config = k/(ρc_p) = 2.17e-7 m²/s ⇒ 输运项正确，平剖面另有原因；
  · 若 b ≫ α_config ⇒ 固相导热被放大（ω 钳位/闭合/量纲），即为根因。
a 的读数顺带标定源的换算约定（dS 是 W/m³ 则 a = 1/(ρcp)；是 K/s 则 a = 1）。

用法：
    python scripts/experiments/ax_solid_energy_ledger.py <vtk_dir> [step_lo step_hi]
"""
import re
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

K_SOLID = 0.20487        # configs/park_macro_ax_m3_688_zukrad_sep.yaml thermalPropertiesSolid
CP_SOLID = 1500.0        # J/kgK
DT_PHYS = 1e-3           # s —— VTK 帧号是格子步
ALPHA_CONFIG = K_SOLID / (630.0 * CP_SOLID)


def load_frames(vtk_dir: Path):
    frames = {}
    for p in sorted(vtk_dir.glob("*.vts")):
        step = int(re.search(r"_(\d+)\.vts$", p.name).group(1))
        frames[step] = read(pv.read(p))
    return frames


def read(grid):
    nr, nz, _ = grid.dimensions
    out = {"dims": (nr, nz), "x": np.asarray(grid.points)[:, 0]}
    for name in grid.point_data:
        out[name] = np.asarray(grid.point_data[name])
    return out


def to_grid(vec, dims):
    """VTK 结构化点序 = x(i=r) 最快：n = i + j*nr ⇒ Fortran-order reshape。"""
    return vec.reshape(dims, order="F")


def cyl_laplacian(T, dx, split=False):
    """∇²_cyl T（+ 可选：把 (1/r)T_r 项单列，用于判别求解器实际算的是柱(1/r)
    还是球(2/r) —— H=r·g 的 r-重标 D2Q5 天然恢复**球坐标**项，圆柱修复 C_r
    仍未实现（`_flow.py` 注释）。三/四元回归里若
    b(T_rr) ≈ b(T_r/r) ⇒ 实际为 (2/r)T_r；b(T_r/r) ≈ 0 ⇒ 已圆柱化。"""
    d2 = np.full_like(T, np.nan)
    d2[1:-1] = (T[2:] - 2 * T[1:-1] + T[:-2]) / dx**2
    dTdr = (T[2:] - T[:-2]) / (2 * dx)
    r = ((np.arange(1, T.shape[0] - 1) + 0.5) * dx)[:, None]   # 交错 r_field
    first = np.full_like(T, np.nan)
    first[1:-1] = dTdr / r
    d2z = np.full_like(T, np.nan)
    d2z[:, 1:-1] = (T[:, 2:] - 2 * T[:, 1:-1] + T[:, :-2]) / dx**2
    if split:
        return d2, first, d2z
    return d2 + first + d2z


def fit(cols, y):
    """多列最小二乘：cols = [c1, c2, ...]（同形、非有限处为 nan）。"""
    m = np.isfinite(y)
    for c in cols:
        m &= np.isfinite(c)
    A = np.column_stack([c[m] for c in cols])
    coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    resid = A @ coef - y[m]
    r2 = 1 - resid.var() / y[m].var()
    return coef, r2, int(m.sum())


def main():
    vtk_dir = Path(sys.argv[1])
    frames = load_frames(vtk_dir)
    steps = [s for s in sorted(frames) if s > 0]
    if len(sys.argv) > 3:
        steps = [int(sys.argv[2]), int(sys.argv[3])]
    print(f"帧: {sorted(frames)}  配置 α_solid = {ALPHA_CONFIG:.3e} m^2/s (k={K_SOLID}, ρcp={630*CP_SOLID:.3g})")
    for lo, hi in zip(steps[:-1], steps[1:]):
        a, b = frames[lo], frames[hi]
        nr, nz = b["dims"]
        Ts = to_grid(b["Ts"], (nr, nz))
        Ts0 = to_grid(a["Ts"], (nr, nz))
        solid = to_grid(b["solid"], (nr, nz))
        dS = to_grid(b["dTs"], (nr, nz))
        rho_s = to_grid(b["rho_solid"], (nr, nz))
        dx = float(np.unique(b["x"])[1] - np.unique(b["x"])[0])
        dt = (hi - lo) * DT_PHYS

        core = solid > 0.55
        # 只有「四邻也是固格」才可用中心差分（跨固/流界面的 Laplacian 无意义）
        neigh_r = core[1:-1, 1:-1] & core[2:, 1:-1] & core[:-2, 1:-1]
        neigh_z = core[1:-1, 1:-1] & core[1:-1, 2:] & core[1:-1, :-2]
        stencil = np.zeros_like(core)
        stencil[1:-1, 1:-1] = neigh_r & neigh_z
        interior = np.zeros_like(core)
        interior[2:-2, 2:-2] = True
        mask = stencil & interior
        dTdt = (Ts - Ts0) / dt
        lap = cyl_laplacian(Ts, dx)
        t_rr, t_r_over_r, t_zz = cyl_laplacian(Ts, dx, split=True)
        nan = np.nan
        maskf = lambda v: np.where(mask, v, nan)
        (aa, bb), r2, n = fit(
            [maskf(dS), maskf(lap)], maskf(dTdt)
        )
        (a4, b_rr, b_r, b_z), r2_4, _ = fit(
            [maskf(dS), maskf(t_rr), maskf(t_r_over_r), maskf(t_zz)], maskf(dTdt)
        )
        print(f"\n[{lo}->{hi}] dt={dt:g}s dx={dx:g} cells={n}")
        print(f"  量级: mean|dT/dt|={np.nanmean(np.abs(dTdt[mask])):.3e} K/s"
              f"  mean|dS|={np.nanmean(np.abs(dS[mask])):.3e}"
              f"  mean|∇²Ts|={np.nanmean(np.abs(lap[mask])):.3e} K/m²")
        print(f"  [二元] ΔTs/Δt = {aa:.4e}·dS + {bb:.4e}·∇²Ts      R²={r2:.4f}")
        print(f"  ⇒ 有效热扩散率 α = {bb:.3e} m²/s   vs 配置 {ALPHA_CONFIG:.3e}  → 倍率 {bb/ALPHA_CONFIG:.2f}×")
        print(f"  [四元] = {a4:.3e}·dS + {b_rr:.3e}·T_rr + {b_r:.3e}·(T_r/r) + {b_z:.3e}·T_zz   R²={r2_4:.4f}")
        print(f"      ⇒ 球坐标判据 b(T_rr)≈b(T_r/r)（比值 {b_r/b_rr if b_rr else float('nan'):.2f}，"
              f"柱坐标应 ≈1.0、球 ≈2.0 之间偏高 ⇒ 携带 +(1/r)T_r 残余）；轴向 b(T_zz)={b_z:.3e}"
              f" → α_z/α={b_z/ALPHA_CONFIG:.2f}")
        cap = float(np.mean(rho_s[mask])) * CP_SOLID
        print(f"  ⇒ 源换算：若 dS 为 W/m³ 则应有 a=1/(ρcp)={1/cap:.3e}；实测 a={aa:.3e}"
              f"（若 dS 为 K/s 则 a≈1）")
        # 剖面读数（中截面）；r 用求解器的交错 r_field = (i+0.5)dx
        jm = nz // 2
        idx = [i for i in range(nr) if mask[i, jm]]
        print("  中截面 z=%.1fmm  r[mm]=" % (jm * dx * 1000)
              + " ".join(f"{(i + 0.5) * dx * 1000:.2f}" for i in idx[::4]))
        print("    Ts " + " ".join(f"{Ts[i, jm]:.1f}" for i in idx[::4])
              + " | ∇²Ts " + " ".join(f"{lap[i, jm]:.2e}" for i in idx[::4])
              + " | dS " + " ".join(f"{dS[i, jm]:.2e}" for i in idx[::4]))


if __name__ == "__main__":
    main()
