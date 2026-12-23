# -*- coding: utf-8 -*-
"""qz350 完整计算域可视化：入口 → 三层多孔介质 → 长缓收口锥 → 4 mm 出口。

几何取自生产配置 configs/ax_qz350_ifc.yaml（纯配置，不含任何 default 车道结果）。
叠加的床段场取自 darcy-high 算例 runs/qz350_sens_rate20_dh（t=2500 s）。

输出：
  scripts/experiments/qz350_full_domain_geometry.png   完整域几何横幅
  scripts/experiments/qz350_full_domain_dh.png         几何 + darcy-high 场综合图
"""
import logging
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
from matplotlib import font_manager as fm

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DX_MM = 0.5
R_TUBE = 24.5
Z_MAX = 350.0
V_REF, V_SCALE = 300.0, 1000.0
WALL = lambda z: np.where(z >= 200.0, 24.5 - 0.136667 * (np.maximum(z - 200.0, 0.0)), 24.5)

ZONES = [
    (182.0, 187.0, "石英棉 1", 0.10),
    (187.0, 190.0, "生物质床", 0.60),
    (190.0, 195.0, "石英棉 2", 0.10),
]


def analytic_mask():
    nr, nz = 49, 700
    r = (np.arange(nr) + 0.5) * DX_MM
    z = (np.arange(nz) + 0.5) * DX_MM
    s = np.zeros((nr, nz))
    for z0, z1, _, val in ZONES:
        s[:, (z >= z0) & (z < z1)] = val
    wall = WALL(z)
    s = np.where((r[:, None] > wall[None, :]) & (z[None, :] >= 200.0), 1.0, s)
    s[-1, :] = 0.0                       # 径向 trap 格恒为气隙
    return s


def load_mask():
    """优先用真实 loader 的体素化掩膜；失败则回退解析几何。"""
    try:
        from LBM.config import load_config
        from LBM.run.runner import SimulationRunner
        logging.disable(logging.CRITICAL)
        cfg = load_config("configs/ax_qz350_ifc.yaml")
        cfg["basic"]["arch"] = "cpu"
        runner = SimulationRunner(cfg, logging.getLogger("viz"))
        runner.mode = "verify"
        runner.restart_path = None
        runner._load_all()
        lb = runner.lb
        runner._load_initial()
        lb.init_simulation()
        s = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
        print("mask from loader:", s.shape, "solid>=1:", int((s >= 1).sum()))
        return s, True
    except Exception as e:                       # noqa: BLE001
        print("loader unavailable -> analytic geometry:", type(e).__name__, e)
        return analytic_mask(), False


def zone_colors(s):
    """把 solid 拆成 气道 / 石英棉 / 生物质床 / 石英锥 四类离散色。"""
    out = np.zeros(s.shape + (3,))
    out[:] = (0.90, 0.95, 0.99)              # 气道：浅蓝
    wool = (s > 0.001) & (s < 0.3)
    bed = (s >= 0.3) & (s < 0.99)
    quartz = s >= 0.99
    out[wool] = (0.98, 0.80, 0.42)           # 石英棉：橙黄
    out[bed] = (0.78, 0.30, 0.24)            # 生物质床：砖红
    out[quartz] = (0.38, 0.40, 0.44)         # 石英锥/壁：深灰
    return out


def draw_full(ax, s, from_loader, with_labels=True, show_title=True):
    nr, nz = s.shape
    ext = [0, nz * DX_MM, 0, nr * DX_MM]
    ax.imshow(zone_colors(s), origin="lower", extent=ext, aspect="auto",
              interpolation="nearest")
    zz = np.linspace(200, 350, 400)
    ax.plot(zz, WALL(zz), "r--", lw=1.4, label="设计壁线  r(z)=24.5−0.136667(z−200) mm")
    ax.plot([0, 200], [R_TUBE, R_TUBE], "r--", lw=1.4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlim(0, 350)
    ax.set_ylim(0, 24.5)
    ax.set_xlabel("轴向 z (mm)")
    ax.set_ylabel("半径 r (mm)")
    ax.set_xticks(np.arange(0, 351, 50))
    ax.set_yticks(np.arange(0, 25, 5))
    ax.grid(alpha=0.18, lw=0.4)
    if not with_labels:
        return
    if show_title:
        ax.set_title("qz350 完整计算域（生产配置 ax_qz350_ifc.yaml，49×700 格）\n"
                     "入口 → 三层多孔介质 → 长缓收口锥 → 4 mm 出口", fontsize=11, pad=9)
    # 分区标注：床段仅 13 mm 宽，三个名字横向排会重叠 → 用引线统一标注
    ax.annotate("入口 z=0\n300 K 冷载气 / N2\n0.001 m/s", xy=(3, 12),
                fontsize=8.5, va="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1a4f8b", alpha=0.9))
    ax.annotate("三层多孔介质 z=182–195 mm\n"
                "石英棉 1 (182–187)　→　生物质床 (187–190)　→　石英棉 2 (190–195)\n"
                "直管段 195–200 mm",
                xy=(188.5, 12.5), xytext=(72, 15.5), fontsize=8, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color="#c64d3d", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c64d3d", alpha=0.93))
    ax.annotate("长缓收口锥 z=200–350 mm\n半角 7.782°（石英固相，φ=0）",
                xy=(265, 18.5), fontsize=8.5, ha="center", color="white",
                bbox=dict(boxstyle="round,pad=0.3", fc="#38383cdd", ec="none"))
    ax.annotate("出口 z=350\nr = 4.0 mm", xy=(340, 6.5), xytext=(298, 2.2),
                fontsize=8.5, ha="center", color="#1a4f8b",
                arrowprops=dict(arrowstyle="->", color="#1a4f8b", lw=1.3))
    ax.add_patch(FancyArrowPatch((8, 22), (55, 22), arrowstyle="-|>",
                                 mutation_scale=13, color="#1a4f8b", lw=1.6))
    ax.text(31, 23.0, "流向", fontsize=8, color="#1a4f8b", ha="center")
    src = "掩膜：真实体素化（loader）" if from_loader else "掩膜：配置解析几何"
    ax.text(0.995, 0.03, src + "　|　几何与阻力格式无关", transform=ax.transAxes,
            fontsize=7, color="#555555", ha="right")


def dh_fields():
    p = "runs/qz350_sens_rate20_dh/full_snap_final.npz"
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return {
        "TS": V_REF + np.asarray(d["TS"], float) * V_SCALE,
        "TF": V_REF + np.asarray(d["TF"], float) * V_SCALE,
        "vmag": np.asarray(d["vmag"], float),
        "char": np.asarray(d["sp_char"], float),
        "tar": np.asarray(d["sp_tar"], float),
        "solid": np.asarray(d["solid"], float),
        "t": float(d["t_phys"]),
    }


def main():
    s, from_loader = load_mask()
    f = dh_fields()

    # ---- 图 1：完整域几何横幅 ----
    fig1, ax1 = plt.subplots(figsize=(16, 4.2))
    draw_full(ax1, s, from_loader)
    h = [plt.Line2D([], [], color="#e6f2fb", marker="s", markersize=9, lw=0, label="气相流道"),
         plt.Line2D([], [], color="#f9cc6b", marker="s", markersize=9, lw=0, label="石英棉（ε=0.9）"),
         plt.Line2D([], [], color="#c64d3d", marker="s", markersize=9, lw=0, label="生物质床（ε=0.4，wood 600 kg/m³）"),
         plt.Line2D([], [], color="#61666f", marker="s", markersize=9, lw=0, label="石英锥壁（φ=0 不可透）"),
         plt.Line2D([], [], color="red", ls="--", lw=1.4, label="设计壁线")]
    ax1.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.18),
               ncol=5, fontsize=8.5, frameon=False)
    fig1.tight_layout()
    out1 = "scripts/experiments/qz350_full_domain_geometry.png"
    fig1.savefig(out1, dpi=150, bbox_inches="tight")
    print("saved", out1)

    # ---- 图 2：几何 + darcy-high 场综合 ----
    fig2 = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, height_ratios=[2.0, 1.25], hspace=0.42, wspace=0.24)
    fig2.subplots_adjust(top=0.93, bottom=0.27)
    axA = fig2.add_subplot(gs[0, :])
    draw_full(axA, s, from_loader, show_title=False)

    # B：床段放大（三层 + darcy-high 固相温度）
    axB = fig2.add_subplot(gs[1, 0])
    if f is not None:
        nr, nz = f["TS"].shape
        im = axB.imshow(f["TS"], origin="lower", extent=[165, 165 + nz * DX_MM, 0, nr * DX_MM],
                        aspect="auto", cmap="inferno")
        axB.contour(np.linspace(165, 165 + nz * DX_MM, nz),
                    np.linspace(0, nr * DX_MM, nr), f["solid"], levels=[0.3],
                    colors="cyan", linewidths=0.8)
        plt.colorbar(im, ax=axB, fraction=0.046, pad=0.02, label="TS (K)")
        axB.set_title("床段放大 z=165–200 mm：darcy-high 固相温度场\n"
                      "（qz350_sens_rate20_dh，t=%.0f s）" % f["t"], fontsize=9.5)
    for z0, z1, name, _ in ZONES:
        axB.axvline(z0, color="w", lw=0.8, ls=":")
        axB.axvline(z1, color="w", lw=0.8, ls=":")
        axB.text((z0 + z1) / 2, 1.6, name, ha="center", fontsize=7.5, color="white",
                 bbox=dict(boxstyle="round,pad=0.15", fc="#00000088", ec="none"))
    axB.set_xlim(175, 200)
    axB.set_ylim(0, 24.5)
    axB.set_xlabel("z (mm)")
    axB.set_ylabel("r (mm)")

    # C：喉口放大
    axC = fig2.add_subplot(gs[1, 1])
    imC = axC.imshow(zone_colors(s), origin="lower",
                     extent=[0, 350, 0, 24.5], aspect="auto", interpolation="nearest")
    zz = np.linspace(200, 350, 400)
    axC.plot(zz, WALL(zz), "r--", lw=1.3)
    axC.set_xlim(300, 350)
    axC.set_ylim(0, 9)
    axC.set_title("出口收窄嘴放大：半角 7.782° → r(350)=4.0 mm", fontsize=9.5)
    axC.set_xlabel("z (mm)")
    axC.set_ylabel("r (mm)")
    axC.annotate("粗网格阶梯开口 4.5 mm\n细网格孪生读数 4.0 mm", xy=(348, 4.0),
                 xytext=(307, 7.3), fontsize=8,
                 arrowprops=dict(arrowstyle="->", color="#1a4f8b", lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#b8c4d0"))
    axC.grid(alpha=0.2, lw=0.4)

    # D：darcy-high 床段四联场
    if f is not None:
        panels = [("vmag", "流速 |v| (m/s)", "viridis"),
                  ("TF", "气相温度 TF (K)", "plasma"),
                  ("tar", "tar 质量分数 Y", "magma"),
                  ("char", "char (kg/m³)", "YlOrBr")]
        # 底部 1×4 细条：绝对定位，避开上方 GridSpec 区域
        for k, (key, title, cmap) in enumerate(panels):
            ax = fig2.add_axes([0.06 + k * 0.235, 0.045, 0.205, 0.155])
            arr = f[key]
            im = ax.imshow(arr, origin="lower",
                           extent=[165, 165 + arr.shape[1] * DX_MM, 0, arr.shape[0] * DX_MM],
                           aspect="auto", cmap=cmap)
            ax.set_title(title, fontsize=8)
            ax.set_xlim(175, 200)
            ax.set_xticks([180, 190, 200])
            ax.set_yticks([0, 12, 24])
            ax.tick_params(labelsize=7)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig2.suptitle("qz350 完整仿真配置可视化：入口 → 多孔介质 → 出口收窄嘴"
                  "　|　场数据均来自 darcy-high 车道（不含 default 结果）",
                  fontsize=12.5, fontweight="bold", y=0.985)
    out2 = "scripts/experiments/qz350_full_domain_dh.png"
    fig2.savefig(out2, dpi=150, bbox_inches="tight")
    print("saved", out2)


if __name__ == "__main__":
    main()
