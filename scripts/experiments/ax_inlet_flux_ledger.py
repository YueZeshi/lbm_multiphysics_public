"""开口 z 面的动量交付台账：从一帧 .vts 沿程量体积通量，判断入口 BC 是否真把标称流量送进域。

背景（CONTRIBUTING.md「定向 z 面开口 BC = Zou-He 缺失种群重建」）：历史整列盖章的入口
只交付标称质量流量的 78.1 %，中心线停在 1.684× u_in（圆管发育完应为 2×）。那组数字
来自小夹具（nr=9/nz=…）；本脚本用**生产网格**（nr=41, nz=68, DX=5e-4）复核，
并且只读物后处理（不触碰生产内核）。

口径（与 CONTRIBUTING.md「通量口径必须固定」一致）：
  Q(j) = Σ_i ρ_{i,j} · u_z_{i,j} · 2π r_i · dx ,  r_i=(i+0.5)dx, u_z 在 `velocity` 第 1 列
  —— 环加权宏量通量 [m³/s]（ρ 为格子密度 ≈1，乘 ρ_ref=1 kg/m³ 即 kg/s）。
  沿程水平性（max|Q−Q̄|/Q̄ 在颗粒以上的开截面区间）= 开口 BC + 流送的净质量误差；
  Q_out/Q_in = 交付率。

用法：
  python scripts/experiments/ax_inlet_flux_ledger.py <file.vts | vtk_dir> [...]
      [--u-in 0.01] [--dx 5e-4] [--dt 1e-3]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv


def _read_frame(path: Path) -> dict:
    g = pv.read(str(path))
    nr, nz, _ = g.dimensions
    npts = nr * nz

    def a(key, nc=1):
        v = np.asarray(g.point_data[key]).reshape(npts, nc)
        return [v[:, c].reshape((nr, nz), order="F") for c in range(nc)]

    u = np.stack(a("velocity", 3), axis=-1)
    out = {"shape": (nr, nz), "ur": u[..., 0], "uz": u[..., 1], "spd": np.sqrt((u ** 2).sum(-1))}
    for key, name in (("rho", "rho"), ("solid", "solid"), ("Tf", "TF"), ("Ts", "TS")):
        if key in g.point_data:
            out[name] = a(key)[0]
    return out


def ledger(path: Path, u_in: float, dx: float, dt: float, quiet: bool = False) -> dict:
    f = _read_frame(path)
    nr, nz = f["shape"]
    r = (np.arange(nr) + 0.5) * dx                       # cell-centre radius [m]
    w = 2.0 * np.pi * r * dx                             # annulus area weight per cell [m^2]
    rho = f.get("rho", np.ones((nr, nz)))
    sol = f.get("solid", np.zeros((nr, nz)))
    # 格子速度 -> 物理速度：u_lu * dx/dt
    uz = f["uz"] * dx / dt
    Q = (rho * uz * w[:, None]).sum(axis=0)              # [m^3/s] per z-station (rho~1 ⇒ kg/s)
    # 有向拆分：同一 station 上正向（出流）与负向（回流）通量分开计，
    # 否则「净通量水平」会把出口面的轴线回流藏起来（strict 腿实测有此结构）。
    Qf = (rho * np.maximum(uz, 0.0) * w[:, None]).sum(axis=0)
    Qb = (rho * np.minimum(uz, 0.0) * w[:, None]).sum(axis=0)
    A_pipe = np.pi * (nr * dx) ** 2                      # halfway wall at r = nr*dx
    Q_nom = 1.0 * (u_in * dx / dt) * A_pipe              # nominal stamped throughput [m3/s]
    open_j = np.where((sol[2:-2, :] < 0.05).all(axis=0))[0]   # stations with no particle
    band = [j for j in open_j if 2 <= j <= nz - 3]
    Qband = Q[band]
    res = {
        "frame": path.name, "nr": nr, "nz": nz, "Q_nom": Q_nom,
        "Q_in": Q[0], "Q_out": Q[-1], "Q_min": Qband.min(), "Q_max": Qband.max(),
        "Q_band_mean": Qband.mean(), "flatness": np.abs(Qband - Qband.mean()).max() / Qband.mean(),
        "deliver_in": Q[0] / Q_nom, "deliver_out": Q[-1] / Q_nom,
        "fwd_in": Qf[0], "back_in": Qb[0], "fwd_out": Qf[-1], "back_out": Qb[-1],
        "uz_axis_out": f["uz"][0, -1], "uz_axis_in": f["uz"][0, 0],
        "uz_axis_max": f["uz"][0].max(), "uz_max": f["uz"].max(),
        "uz_axis_argmax_j": int(np.argmax(f["uz"][0])), "uz_axis_min": f["uz"][0].min(),
        "rho_max": rho.max(), "rho_min": rho.min(),
        "rho_corner": rho[-1, 0], "rho_axis_in": rho[0, 0],
        "band": (int(band[0]), int(band[-1])) if band else None,
    }
    if not quiet:
        print(f"\n=== {path.name}  ({nr}x{nz}, Q_nom={Q_nom:.4e} m3/s) ===")
        print(f"  Q(j=0) 入口 {res['Q_in']:.4e}   Q(j=-1) 出口 {res['Q_out']:.4e}   "
              f"交付率 in/out = {res['deliver_in']:.4f}/{res['deliver_out']:.4f}")
        print(f"  开截面带 j∈{res['band']}  Q∈[{res['Q_min']:.4e},{res['Q_max']:.4e}]  "
              f"均值 {res['Q_band_mean']:.4e}  沿程水平性 {res['flatness']*100:.3f} %")
        print(f"  轴线 u_z [LU]: 入口 {res['uz_axis_in']:.5f} 出口 {res['uz_axis_out']:.5f} "
              f"沿程最大 {res['uz_axis_max']:.5f} (÷u_in={res['uz_axis_max']/u_in:.3f}) @j={res['uz_axis_argmax_j']} "
              f"沿程最小 {res['uz_axis_min']:.5f}   |u|max {res['uz_max']:.5f}")
        print(f"  有向拆分 [m3/s]: 入口 正 {res['fwd_in']:.4e} / 负 {res['back_in']:.4e}   "
              f"出口 正 {res['fwd_out']:.4e} / 负 {res['back_out']:.4e} "
              f"(出口回流占正向 {abs(res['back_out'])/res['fwd_out']*100:.2f} %)")
        print(f"  rho: min {res['rho_min']:.4f} max {res['rho_max']:.4f}  "
              f"入口壁角 {res['rho_corner']:.4f}  入口轴心 {res['rho_axis_in']:.4f}")
    return res


def main(argv):
    u_in, dx, dt = 0.01, 5e-4, 1e-3
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--u-in":
            u_in = float(argv[i + 1]); i += 2
        elif a == "--dx":
            dx = float(argv[i + 1]); i += 2
        elif a == "--dt":
            dt = float(argv[i + 1]); i += 2
        else:
            pos.append(a); i += 1
    frames = []
    for p in pos:
        q = Path(p)
        if q.is_dir():
            frames += sorted(q.glob("*.vts"))
        else:
            frames.append(q)
    rows = []
    for fr in frames:
        try:
            rows.append(ledger(fr, u_in, dx, dt))
        except Exception as e:  # noqa: BLE001 — 读帧失败逐帧报告，不中断台账
            print(f"{fr}: SKIP {type(e).__name__}: {e}")
    if len(rows) > 1:
        print("\n=== 汇总（按帧） ===")
        print(f"{'frame':<34} {'Q_in/Q_nom':>10} {'Q_out/Q_nom':>11} {'flat%':>7} {'axis/u_in':>9} {'rho_max':>8}")
        for r in rows:
            print(f"{r['frame']:<34} {r['deliver_in']:10.4f} {r['deliver_out']:11.4f} "
                  f"{r['flatness']*100:7.3f} {r['uz_axis_max']/u_in:9.4f} {r['rho_max']:8.4f}")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
