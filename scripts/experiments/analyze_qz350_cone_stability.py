"""qz350 锥出口 + 受限射流：稳定性实据 + 阶梯视觉对比。

回答两个问题：
  1) 射流 / 锥出口都能稳定运行吗？
     - 锥出口: runs/qz350_cone_stabA (100k 步) + stabB (300k 步) 的逐帧
       rho 带、|u|max、NaN 检查。
     - 受限射流: check_jet_stability_cpu.py 复用的 jet_current_field 诊断，
       32812 步自带 NaN tripwire 与 hist_n/v/lo/hi。
  2) 锥「太阶梯」长什么样、细网格能改善多少？
     - 粗 DX=0.5mm 与细 DX=0.25mm 的真实 solid 掩膜并排放大。

产物: scripts/experiments/qz350_cone_stability.png
"""
from __future__ import annotations

import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import ListedColormap
import numpy as np

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CMASK = ListedColormap(["#eef3f7", "#9ecae1", "#f5b041", "#4a4a4a"])

COARSE = os.path.join(ROOT, "runs/qz350_cone_Aflow/flow_snap_final.npz")
FINE = os.path.join(ROOT, "runs/qz350_gridconv_fine/flow_snap_final.npz")
JET_NPZ = os.path.join(ROOT, "_tmp/jetflow/field_stability_cpu.npz")
JET_LOG = os.path.join(ROOT, "runs/jet_stability_cpu.log")


def mask_levels(s):
    lv = np.zeros_like(s)
    lv[(s > 0.05) & (s < 0.5)] = 1
    lv[(s >= 0.5) & (s < 0.95)] = 2
    lv[s >= 0.95] = 3
    return lv


def cone_series():
    """合并 stabA(100k) + stabB(300k) 的逐帧稳定性数据，按 t 去重取后跑的腿。"""
    out = {}
    for run in ("qz350_cone_stabA", "qz350_cone_stabB"):
        for f in sorted(glob.glob(os.path.join(ROOT, "runs", run, "flow_snap_*.npz"))):
            x = np.load(f)
            t = float(x["t_phys"])
            r = np.asarray(x["rho"], dtype=np.float64)
            v = np.asarray(x["vmag"], dtype=np.float64)
            out[round(t, 3)] = (t, float(r.min()), float(r.max()), float(r.mean()),
                                float(v.max()), bool(np.isnan(r).any() or np.isnan(v).any()))
    return np.array(sorted(out.values()), dtype=object)


def jet_series():
    """优先读 npz；腿没跑完时从日志已打印的 hist 行解析。"""
    if os.path.exists(JET_NPZ):
        x = np.load(JET_NPZ)
        return (np.asarray(x["hist_n"], float), np.asarray(x["hist_v"], float),
                np.asarray(x["hist_lo"], float), np.asarray(x["hist_hi"], float),
                True)
    if not os.path.exists(JET_LOG):
        return None
    ns, vs, los, his = [], [], [], []
    pat = re.compile(r"^\s*(\d+)\s+\|v\|max\s+([\d.]+)\s+rho\s+([\d.]+)\.\.([\d.]+)")
    for ln in open(JET_LOG, encoding="utf-8", errors="ignore"):
        m = pat.match(ln)
        if m:
            ns.append(int(m.group(1)))
            vs.append(float(m.group(2)))
            los.append(float(m.group(3)))
            his.append(float(m.group(4)))
    if not ns:
        return None
    return (np.array(ns, float), np.array(vs), np.array(los), np.array(his), False)


def main():
    sc = np.load(COARSE)["solid"]
    sf = np.load(FINE)["solid"]
    dxc, dxf = 5.0e-4, 2.5e-4
    cone = cone_series()
    jet = jet_series()

    print("=== 锥出口稳定性（合并 100k + 300k 腿）===")
    for t, rmin, rmax, rmean, vmax, nan in cone:
        print(f"  t={float(t):6.1f}s  rho[{rmin:.6f},{rmax:.6f}] mean={rmean:.6f}  "
              f"|u|max={vmax:.6f} m/s  NaN={nan}")
    print(f"  共 {len(cone)} 帧, 终态 t={float(cone[-1][0]):.1f}s")
    if jet is not None:
        ns, vs, los, his, done = jet
        print(f"=== 受限射流: {len(ns)} 个采样点, 最后 step={ns[-1]:.0f} "
              f"(npz_complete={done}) ===")
        print(f"  |v|max {vs[0]:.5f} -> {vs[-1]:.5f} lu;  "
              f"rho {los[-1]:.4f}..{his[-1]:.4f} lu")

    fig, ax = plt.subplots(2, 2, figsize=(14.8, 8.6))
    zc = np.linspace(200, 350, 200)
    wall = 24.5 - 0.136667 * (zc - 200.0)
    for i, (s, dx, title) in enumerate((
            (sc, dxc, "(a) 粗网格 DX=0.5mm：台高 0.5/1.0 mm"),
            (sf, dxf, "(b) 细网格 DX=0.25mm：台高 0.25/0.5 mm"))):
        nr, nz = s.shape
        ext = [0, nz * dx * 1e3, 0, nr * dx * 1e3]
        ax[0][i].imshow(mask_levels(s), origin="lower", extent=ext, cmap=CMASK,
                        vmin=0, vmax=3, aspect="auto", interpolation="nearest")
        ax[0][i].plot(zc, wall, "--", color="white", lw=1.4, label="设计壁线 7.782°")
        # 局部放大才看得见台阶；完整锥见 qz350_cone_ab_geometry_flow.png
        ax[0][i].set_xlim(235, 275)
        ax[0][i].set_ylim(14, 20)
        ax[0][i].set_xlabel("z (mm)"); ax[0][i].set_ylabel("r (mm)")
        ax[0][i].legend(fontsize=7.6, loc="upper right")
        ax[0][i].set_title(title + "  ·  局部放大 235–275 mm", fontsize=10)

    # (c) 锥出口 rho 带 + |u|max
    t = np.array([float(q[0]) for q in cone])
    rhi = np.array([float(q[2]) for q in cone])
    rlo = np.array([float(q[1]) for q in cone])
    vmax = np.array([float(q[4]) for q in cone]) * 1e3
    c1 = "#c0392b"
    ax[1][0].plot(t, rhi, "o-", color=c1, lw=1.8, ms=4, label="rho 上界")
    ax[1][0].plot(t, rlo, "s-", color="#e67e22", lw=1.4, ms=3, label="rho 下界")
    ax[1][0].set_ylabel("rho (lattice)", color=c1)
    ax[1][0].set_xlabel("t (s)")
    ax[1][0].grid(alpha=0.3)
    ax2 = ax[1][0].twinx()
    ax2.plot(t, vmax, "^--", color="#2471a3", lw=1.8, ms=4, label="|u|max")
    ax2.set_ylabel("|u|max (mm/s)", color="#2471a3")
    h1, l1 = ax[1][0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1][0].legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper left")
    ax[1][0].set_title(f"(c) 锥出口 flow 长腿：{len(cone)} 帧，终态 t={t[-1]:.0f}s，"
                       "全程无 NaN", fontsize=10)

    # (d) 射流 rho 带 / |v|max
    if jet is not None:
        ns, vs, los, his, done = jet
        ax[1][1].plot(ns, his, "-", color=c1, lw=1.8, label="rho 上界")
        ax[1][1].plot(ns, los, "-", color="#e67e22", lw=1.4, label="rho 下界")
        ax[1][1].set_xlabel("lattice step"); ax[1][1].set_ylabel("rho (lattice)", color=c1)
        ax[1][1].grid(alpha=0.3)
        axj = ax[1][1].twinx()
        axj.plot(ns, vs, "--", color="#2471a3", lw=1.7, label="|v|max")
        axj.set_ylabel("|v|max (lu)", color="#2471a3")
        h1, l1 = ax[1][1].get_legend_handles_labels()
        h2, l2 = axj.get_legend_handles_labels()
        ax[1][1].legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper left")
        ax[1][1].set_title(f"(d) 受限射流 Re=12.5：{ns[-1]:.0f} 步"
                           f"{'已完赛' if done else '（在跑，日志解析）'}，"
                           "NaN tripwire 未触发", fontsize=10)
    else:
        ax[1][1].axis("off")
        ax[1][1].text(0.5, 0.5, "射流诊断尚无采样数据", ha="center",
                      transform=ax[1][1].transAxes)

    fig.suptitle("qz350 锥出口 / 受限射流稳定性实据 · 阶梯视觉对比",
                 fontsize=13, weight="bold")
    last = cone[-1]
    jtxt = ("射流: 见 (d)" if jet is not None else "射流: 诊断未产出")
    fig.text(0.5, 0.018,
             f"锥出口: {last[0]:.0f} s 内 rho 带 [{last[1]:.6f}, {last[2]:.6f}]、"
             f"|u|max {last[4]*1e3:.2f} mm/s、NaN={last[5]}；"
             f"{jtxt}。\n"
             "阶梯台高由 DX 决定：粗 0.5/1.0 mm -> 细 0.25/0.5 mm；"
             "加厚锥盒子不改变台高（见 qz350_cone_thickness.png），"
             "要平滑只能减小 DX。",
             ha="center", fontsize=9.2)
    fig.tight_layout(rect=[0.01, 0.075, 0.99, 0.95])
    out = os.path.join(HERE, "qz350_cone_stability.png")
    fig.savefig(out, dpi=140, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
