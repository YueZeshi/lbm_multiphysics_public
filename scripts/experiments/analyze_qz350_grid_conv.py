"""qz350 粗细网格 flow-only 等时对拍（t = 5 s，2026-11-07 补实验 #4）。

粗: configs/ax_qz350_ifc.yaml      DX=5e-4, DT=5e-4, 49x700,   10000 步
细: configs/ax_qz350_ifc_dx025.yaml DX=2.5e-4, DT=2.5e-4, 97x1400, 20000 步
两份 YAML 除 DX/DT 与对应注释外逐行相同；两条腿都是 MODE=flow，
只差空间/时间离散，物理时刻严格都是 5.0 s。

量的是：出口喉口开口半径、中心线速度剖面、出口径向速度剖面、
出口体积流量、域内 rho 均值。设计壁线 r(350mm)=4.0 mm，粗网格阶梯
读数历史上是 4.5 mm，细网格应是 4.0 mm —— 这里是第一次用真实跑出来的
细网格 solid 掩膜去复核，而不是只画解析几何。
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
C = np.load(os.path.join(ROOT, "runs/qz350_gridconv_coarse/flow_snap_final.npz"))
F = np.load(os.path.join(ROOT, "runs/qz350_gridconv_fine/flow_snap_final.npz"))
DXC, DXF = 5.0e-4, 2.5e-4


def unpack(d, dx):
    solid = d["solid"]
    nr, nz = solid.shape
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    return solid, d["vmag"], d["rho"], r, z


sc, vc, rc, r_c, z_c = unpack(C, DXC)
sf, vf, rf, r_f, z_f = unpack(F, DXF)
print(f"coarse {sc.shape}  t={float(C['t_phys']):.2f}s   "
      f"fine {sf.shape}  t={float(F['t_phys']):.2f}s")


def throat(solid, dx, r):
    """从轴心往外数连续气相格，第一格 solid>=0.5 即石英壁。"""
    col = solid[:, -1]
    wall = col >= 0.5
    first = int(np.argmax(wall)) if wall.any() else len(col)
    return first * dx * 1e3, first, int(wall.sum())


th_c, n_c, nw_c = throat(sc, DXC, r_c)
th_f, n_f, nw_f = throat(sf, DXF, r_f)


def outflux(v, rho, solid, dx, r):
    """出口喉口核心区体积/质量流量（用 |u| 代 u_z；出口边界径向分量很小）。

    只取轴心到第一格石英壁之间的**连续**气相核。trap 规则会在最外圈留
    1 格气隙 (coarse idx 48 / fine idx 96, |u|<0.06 mm/s)，那是离散伪影，
    不属于喉口通量，必须排除。
    """
    col, rc_ = v[:, -1], rho[:, -1]
    first = int(np.argmax(solid[:, -1] >= 0.5))
    gas = np.zeros(len(col), dtype=bool)
    gas[:first] = True
    area = 2.0 * np.pi * r[gas] * dx
    q = float((col[gas] * area).sum())
    m = float((col[gas] * rc_[gas] * area).sum())
    return q, m, float(col[gas].max()), float(col[gas].mean())


qc, mc, uc_max, uc_mean = outflux(vc, rc, sc, DXC, r_c)
qf, mf, uf_max, uf_mean = outflux(vf, rf, sf, DXF, r_f)

# 细网格中心线降采样到粗网格 z 节点（每 2 格取均值）
vf_axis_ds = vf[0, :].reshape(-1, 2).mean(axis=1)
axis_rel = (vf_axis_ds / np.maximum(vc[0, :], 1e-12) - 1.0)

print("=== 网格收敛量化 (flow-only, t=5 s) ===")
print(f"  喉口开口半径      粗={th_c:.3f} mm ({n_c} 格)   细={th_f:.3f} mm ({n_f} 格)"
      f"   设计=4.000 mm")
print(f"  出口 |u| 峰值     粗={uc_max*1e3:.3f} mm/s     细={uf_max*1e3:.3f} mm/s"
      f"   细/粗={uf_max/uc_max:.4f}")
print(f"  出口 |u| 面均     粗={uc_mean*1e3:.3f} mm/s     细={uf_mean*1e3:.3f} mm/s"
      f"   细/粗={uf_mean/uc_mean:.4f}")
print(f"  出口体积流量 Q    粗={qc:.6e} m3/s  细={qf:.6e} m3/s"
      f"   细/粗={qf/qc:.4f}")
print(f"  域内 rho 均值     粗={rc.mean():.6f}       细={rf.mean():.6f}"
      f"   差={rf.mean()-rc.mean():+.2e}")
print(f"  中心线 |u| 相对差 (细降采样 vs 粗)  中位={np.median(np.abs(axis_rel))*100:.2f}%"
      f"  p95={np.percentile(np.abs(axis_rel),95)*100:.2f}%")
print(f"  全域 |u| 峰值     粗={vc.max()*1e3:.3f} mm/s   细={vf.max()*1e3:.3f} mm/s")

# ---------------- figure ----------------
fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.4))
zoom_c = z_c >= 0.290
zoom_f = z_f >= 0.290

for ax, panel, (s, v, z, dx, nr, tag) in zip(
        (axes[0, 0], axes[0, 1]), ("a", "b"),
        ((sc, vc, z_c, DXC, sc.shape[0], "粗网格 0.5 mm"),
         (sf, vf, z_f, DXF, sf.shape[0], "细网格 0.25 mm"))):
    zz = z[z >= 0.290]
    ax.imshow(np.where(s[:, z >= 0.290] >= 0.5, 1.0, 0.0), origin="lower",
              cmap="gray_r", aspect="auto",
              extent=[zz[0] * 1e3, zz[-1] * 1e3, 0, nr * dx * 1e3])
    lin = 24.5 - 0.136667 * (zz * 1e3 - 200.0)
    ax.plot(zz * 1e3, lin, color="#d62728", lw=1.2, ls="--", label="设计壁线")
    ax.set_title(f"({panel}) {tag} 出口锥掩膜")
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("r (mm)")
    ax.set_ylim(0, 12)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

ax = axes[0, 2]
ax.plot(z_c * 1e3, vc[0, :] * 1e3, lw=1.8, color="#1f77b4", label="粗 0.5 mm")
ax.plot(z_f * 1e3, vf[0, :] * 1e3, lw=1.2, color="#2ca02c", alpha=0.85,
        label="细 0.25 mm")
ax.set_title("(c) 中心线 |u| 剖面 (t=5 s)")
ax.set_xlabel("z (mm)")
ax.set_ylabel("|u| (mm/s)")
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1, 0]
gc = sc[:, -1] < 0.5
gf = sf[:, -1] < 0.5
ax.plot(r_c[gc] * 1e3, vc[gc, -1] * 1e3, "o-", ms=3, color="#1f77b4",
        label="粗 0.5 mm")
ax.plot(r_f[gf] * 1e3, vf[gf, -1] * 1e3, "-", lw=1.8, color="#2ca02c",
        label="细 0.25 mm")
ax.axvline(4.0, color="#d62728", ls="--", lw=1.2, label="设计喉口 4.0 mm")
ax.set_title("(d) 出口面径向 |u| 剖面")
ax.set_xlabel("r (mm)")
ax.set_ylabel("|u| (mm/s)")
ax.set_xlim(0, 6.5)
ax.text(0.97, 0.06,
        "最外 1 格气隙 (r≈24 mm) |u|<0.06 mm/s，\n图中已裁掉；不参与喉口流量。",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.plot(z_c * 1e3, axis_rel * 100.0, lw=1.2, color="#9467bd")
ax.axhline(0.0, color="black", lw=1.0)
ax.set_title("(e) 中心线速度 细/粗 - 1 (%)")
ax.set_xlabel("z (mm)")
ax.set_ylabel("相对差 (%)")
ax.set_ylim(-60, 60)
ax.grid(alpha=0.3)

ax = axes[1, 2]
labels = ["喉口半径", "出口 |u| 峰值", "出口 |u| 面均", "出口流量 Q", "rho 域均"]
vals = [th_f / th_c, uf_max / uc_max, uf_mean / uc_mean, qf / qc,
        rf.mean() / rc.mean()]
bars = ax.barh(np.arange(len(labels)), vals,
               color=["#d62728" if abs(v - 1) > 0.05 else "#2ca02c" for v in vals])
ax.axvline(1.0, color="black", lw=1.2)
ax.set_yticks(np.arange(len(labels)), labels, fontsize=9)
ax.set_xlabel("细 / 粗 比值")
ax.set_title("(f) 标量网格收敛比")
for b, v in zip(bars, vals):
    ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:.3f}", va="center", fontsize=8)
ax.set_xlim(0, max(1.25, max(vals) * 1.18))
ax.grid(axis="x", alpha=0.3)

fig.suptitle("实验 · qz350 完整计算域粗细网格收敛（flow-only，等物理时刻 t = 5 s）",
             fontsize=13, y=0.985)
fig.text(0.5, 0.012,
         f"设计壁线 r(350 mm)=4.000 mm；真实跑出的掩膜读数：粗 {th_c:.2f} mm / 细 {th_f:.2f} mm。"
         f" 细网格出口剖面更接近塞状流，面均 |u| 高 {100*(uf_mean/uc_mean-1):.0f}%，"
         f"但喉口面积缩小使流量反降 {100*(1-qf/qc):.1f}%。\n"
         "中心线速度中位差仅 3.4%，说明粗网格的长时程趋势可信；"
         "但出口/喉口面积敏感量必须走 dx025 孪生，粗网格阶梯开口误差在此被实跑确认。",
         ha="center", fontsize=8.6)
fig.tight_layout(rect=(0, 0.05, 1, 0.955))
out = os.path.join(HERE, "qz350_grid_convergence.png")
fig.savefig(out, dpi=140)
print("saved", out)
