"""对照三方 qz350 solid 掩膜：附件 base_2 / 旧 qz350_flow.png / 当前 ifc.yaml。

附件 `ax_qz_350mm_m3_base_2.yaml` 头部自述「straight-bore, no inlet nozzle or
outlet taper」——它根本**没有 outlet_cone**，整根 350mm 是直管，只有 z=182–195mm
三段多孔床。用真实 loader 初始化得到 solid 只有 0/0.1/0.6 三档、solid>=0.95
格数为 0。所以上一轮 qz350_flow.png 里那条 200→350mm 收口锥斜线，不可能来自
这份配置。

三方：
  A 附件 base_2     : 直筒，wall=0 格（本脚本从 loader 直接导出）
  B 旧 qz350_flow   : 1mm 薄壁锥，wall=570 格（runs/qz350_full/flow_snap_0008000.npz）
  C 当前 ifc.yaml   : 24mm 实心全掩膜，wall=5897 格（runs/qz350_gridconv_coarse/...）
"""
from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ATT = os.path.join(ROOT, "output/attachments/ax_qz_350mm_m3_base_2.yaml")
CACHE = os.path.join(ROOT, "output/attachments/base2_solid.npz")

logging.disable(logging.CRITICAL)


def base2_solid():
    if os.path.exists(CACHE):
        return np.load(CACHE)["solid"]
    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner
    cfg = load_config(ATT)
    cfg["basic"]["arch"] = "cpu"
    r = SimulationRunner(cfg, logging.getLogger("v"))
    r.mode = "verify"
    r.restart_path = None
    r._load_all()
    lb = r.lb
    r._load_initial()
    lb.init_simulation()
    s = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    np.savez_compressed(CACHE, solid=s)
    print("loader 导出 base_2 solid:", s.shape, np.unique(np.round(s, 3)))
    return s


A = base2_solid()
B = np.load(os.path.join(ROOT, "runs/qz350_full/flow_snap_0008000.npz"))["solid"]
C = np.load(os.path.join(ROOT, "runs/qz350_gridconv_coarse/flow_snap_final.npz"))["solid"]
OLD = np.load(os.path.join(ROOT, "runs/qz350_full/flow_snap_0008000.npz"))
NEW = np.load(os.path.join(ROOT, "runs/qz350_gridconv_coarse/flow_snap_final.npz"))

CMAP = ListedColormap(["#f4f6f8", "#9ecae1", "#fdae6b", "#4a4a4a"])


def classes(s):
    out = np.zeros_like(s)
    out[(s > 0.05) & (s < 0.5)] = 1
    out[(s >= 0.5) & (s < 0.95)] = 2
    out[s >= 0.95] = 3
    return out


DX = 5e-4
ext = [0, 700 * DX * 1e3, 0, 49 * DX * 1e3]

fig = plt.figure(figsize=(15.5, 10.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.25], hspace=0.28, wspace=0.22)

panels = [
    (A, "(a) 附件 ax_qz_350mm_m3_base_2.yaml\n直筒无锥 · solid>=0.95 = 0 格"),
    (B, "(b) 旧 qz350_flow.png\n1mm 薄壁锥 · solid=1 = 570 格"),
    (C, "(c) 当前 ax_qz350_ifc.yaml\n24mm 实心全掩膜 · solid=1 = 5897 格"),
]
for i, (s, title) in enumerate(panels):
    ax = fig.add_subplot(gs[0, i])
    ax.imshow(classes(s), origin="lower", extent=ext, cmap=CMAP,
              vmin=0, vmax=3, aspect="auto", interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("r (mm)")
    ax.set_xticks(np.arange(0, 351, 100))
    ax.set_yticks(np.arange(0, 26, 5))
    ax.grid(alpha=0.15, lw=0.4)

ax = fig.add_subplot(gs[1, :])
ax.axis("off")
rows = [
    ("几何", "直筒，无入口喷嘴/出口锥", "长缓锥 200-350mm, 出口 4.0mm"),
    ("geometry 区", "3 个 box（棉/床/棉）", "3 box + outlet_cone"),
    ("solid 档位", "0 / 0.1 / 0.6（无实心墙）", "0 / 0.1 / 0.6 / 1.0（5897 格墙）"),
    ("DX / 网格", "0.5 mm / 49x700", "0.5 mm / 49x700（同）"),
    ("DT / endTime", "1.2683e-3 s / 2400 s", "5e-4 s / 2500 s"),
    ("入口速度", "0.02 m/s", "约 0.001 m/s"),
    ("壁温", "ramp 15 K/min -> 800 K", "固定 800 K（或 env 20 K/min -> 1100 K）"),
    ("阻力车道", "darcy（default，已判定失真）", "darcy-high"),
    ("气固换热 h*S", "100x100（棉）/ 8x468（床）", "2 x 100000"),
    ("内边界", "无 solidInterfaceBC", "wall + flux:auto + solidTemperature:wallBC"),
]
tbl = ax.table(cellText=[list(r) for r in rows],
               colLabels=["参数", "附件 base_2", "当前 ax_qz350_ifc.yaml"],
               cellLoc="left", colLoc="left", colWidths=[0.16, 0.42, 0.42],
               loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(9.2)
tbl.scale(1.0, 1.42)
for (rr, cc), cell in tbl.get_celld().items():
    cell.set_edgecolor("#c8c8c8")
    cell.set_linewidth(0.6)
    if rr == 0:
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", weight="bold")
    else:
        cell.set_facecolor("#f7f9fb" if rr % 2 else "#ffffff")
    cell.PAD = 0.04
ax.set_title("关键口径对照（附件是另一条独立的 Park-M3 重建基线，不是生产配置）",
             fontsize=11, pad=8)

handles = [Patch(facecolor="#f4f6f8", edgecolor="0.6", label="气相 solid=0"),
           Patch(facecolor="#9ecae1", edgecolor="0.6", label="石英棉 0.1"),
           Patch(facecolor="#fdae6b", edgecolor="0.6", label="生物质床 0.6"),
           Patch(facecolor="#4a4a4a", edgecolor="0.6", label="实心石英墙 1.0")]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
           bbox_to_anchor=(0.5, 0.015), frameon=False)
fig.suptitle("附件 ax_qz_350mm_m3_base_2.yaml 与 qz350 三方 solid 掩膜对照",
             fontsize=14, y=0.985)
fig.text(0.5, 0.055,
         "结论：附件是直筒（wall=0 格），qz350_flow.png 里那条 200->350mm 收口锥斜线不可能来自它；"
         "上一轮那张图来自 ax_qz350_full_physics.yaml（570 格薄壁锥），当前生产口径是 ifc.yaml（5897 格实心墙）。",
         ha="center", fontsize=9)
fig.tight_layout(rect=(0.01, 0.075, 0.99, 0.96))
out = os.path.join(HERE, "qz350_base2_mask_compare.png")
fig.savefig(out, dpi=145, facecolor="white")
print("saved", out)
for tag, s in (("base_2", A), ("old_flow", B), ("ifc", C)):
    print(f"  {tag:10s} solid=1 cells = {int((s >= 0.95).sum()):5d}"
          f"   0.1 = {int(((s>=0.05)&(s<0.5)).sum()):5d}"
          f"   0.6 = {int(((s>=0.5)&(s<0.95)).sum()):5d}")
