"""诊断：为什么 qz350_flow 的 solid mask 看起来「不是这个 YAML」，但 flow 是对的。

两份真实快照（都是 49x700, DX=0.5mm）：
  旧  runs/qz350_full/flow_snap_0008000.npz
      -> scripts/experiments/qz350_flow.png (11-01 01:33, steps=8000)
  新  runs/qz350_gridconv_coarse/flow_snap_final.npz
      -> configs/ax_qz350_ifc.yaml (11-07 16:14)

结论分两层：
  1. qz350_flow.png 生成于 11-01 01:33，那时 run_qz350_full.py 的默认 CFG 还是
     configs/ax_qz350_full_physics.yaml（冻结归档：1mm 薄壁锥 + 无内边界）。
     22478162 (11-01 09:59) 才把默认切到 ax_qz350_ifc.yaml（24mm 实心全掩膜）。
     实测 solid=1 格数 570 (旧) vs 5897 (新)，差 10.3x —— 掩膜真的不是同一份。
  2. 但两条配置的**内壁线相同** r(z)=24.5-0.136667(z-200)，气相流道几乎不变，
     所以速度场看起来一样。这就是「flow 对、mask 不对」的原因。
  3. 即便用当前 YAML 重画，run_qz350_full.py::show() 只画 contour(levels=[0.5])
     一条等值线：solid 是四档 0 / 0.1 / 0.6 / 1.0，0.1 的石英棉 (960 格) 被整段
     漏画，5897 格实心墙只留下一条边界线、内部不显示 => 视觉上仍「对不上 YAML」。
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import ListedColormap

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OLD = np.load(os.path.join(ROOT, "runs/qz350_full/flow_snap_0008000.npz"))
NEW = np.load(os.path.join(ROOT, "runs/qz350_gridconv_coarse/flow_snap_final.npz"))
DX = 5e-4
ext = [0, 700 * DX * 1e3, 0, 49 * DX * 1e3]

CMAP = ListedColormap(["#f4f6f8", "#9ecae1", "#fdae6b", "#4a4a4a"])
# classes() 已经把 solid 折成 0/1/2/3 四类，直接用 vmin/vmax 线性取色；
# 再套一层 BoundaryNorm 会把 1/2/3 全 clamp 到最后一档（全变深灰）。


def classes(s):
    lv = np.zeros_like(s)
    lv[(s > 0.05) & (s < 0.5)] = 1      # 石英棉 0.1
    lv[(s >= 0.5) & (s < 0.95)] = 2    # 生物质床 0.6
    lv[s >= 0.95] = 3                    # 实心石英墙 1.0
    return lv


def counts(s):
    return (int((s < 0.05).sum()), int(((s >= 0.05) & (s < 0.5)).sum()),
            int(((s >= 0.5) & (s < 0.95)).sum()), int((s >= 0.95).sum()))


def cone_start(s):
    yy, xx = np.where(s >= 0.95)
    if not len(xx):
        return float("nan")
    return xx.min() * DX * 1e3


def throat(s):
    col = s[:, -1]
    k = int(np.argmax(col >= 0.5)) if (col >= 0.5).any() else len(col)
    return k * DX * 1e3


for tag, d in (("旧 qz350_flow.png", OLD), ("当前 ax_qz350_ifc.yaml", NEW)):
    s = d["solid"]
    a, b, c, e = counts(s)
    print(f"{tag:26s} 气相={a:6d} 石英棉={b:4d} 生物质床={c:4d} 实心墙={e:5d}"
          f"  锥起 z={cone_start(s):.1f}mm  出口开口={throat(s):.2f}mm")

fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.2))

ax = axes[0, 0]
ax.imshow(classes(OLD["solid"]), origin="lower", extent=ext, cmap=CMAP,
          vmin=0, vmax=3, aspect="auto", interpolation="nearest")
ax.set_title("(a) qz350_flow.png 的真实 solid 场（旧归档配置）\n"
             "1mm 薄壁锥：solid=1 只有 570 格", fontsize=10)
ax.set_ylabel("r (mm)")

ax = axes[0, 1]
ax.imshow(classes(NEW["solid"]), origin="lower", extent=ext, cmap=CMAP,
          vmin=0, vmax=3, aspect="auto", interpolation="nearest")
ax.set_title("(b) 当前 ax_qz350_ifc.yaml 的真实 solid 场\n"
             "24mm 实心全掩膜：solid=1 有 5897 格（10.3x）", fontsize=10)

# 下排：复刻 run_qz350_full.py::show() 的画法 vs 修复后画法，都叠在当前 flow 速度场上
x = np.linspace(0, ext[1], 700)
y = np.linspace(0, ext[3], 49)
for ax, mode in ((axes[1, 0], "old"), (axes[1, 1], "new")):
    im = ax.imshow(NEW["vmag"], origin="lower", extent=ext, cmap="viridis",
                   aspect="auto", vmin=0, vmax=0.047)
    if mode == "old":
        ax.contour(x, y, NEW["solid"], levels=[0.5], colors="k", linewidths=0.7)
        ax.set_title("(c) 现有 show(): 只画 levels=[0.5] 一条线\n"
                     "石英棉 960 格全漏、实心墙只剩一条边界", fontsize=10)
    else:
        ax.contour(x, y, NEW["solid"], levels=[0.05, 0.5, 0.95],
                   colors=["#7fb3d5", "#e67e22", "k"], linewidths=[0.6, 0.9, 0.9])
        ax.contourf(x, y, (NEW["solid"] >= 0.95).astype(float), levels=[0.5, 1.5],
                    colors=["#ffffff"], alpha=0.16)
        ax.set_title("(d) 修复后：0.05 / 0.5 / 0.95 三条线 + 实心墙淡填充\n"
                     "三段床与整块石英墙都可见", fontsize=10)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("r (mm)")
    ax.set_xticks(np.arange(0, 351, 50))
    ax.set_yticks(np.arange(0, 26, 5))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="|v| (m/s)")

for ax in (axes[0, 0], axes[0, 1]):
    ax.set_xlabel("z (mm)")
    ax.set_xticks(np.arange(0, 351, 50))
    ax.set_yticks(np.arange(0, 26, 5))

# 图例（四个色块）
from matplotlib.patches import Patch
handles = [Patch(facecolor="#f4f6f8", edgecolor="0.6", label="气相 solid=0"),
           Patch(facecolor="#9ecae1", edgecolor="0.6", label="石英棉 0.1"),
           Patch(facecolor="#fdae6b", edgecolor="0.6", label="生物质床 0.6"),
           Patch(facecolor="#4a4a4a", edgecolor="0.6", label="实心石英墙 1.0")]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
           bbox_to_anchor=(0.5, 0.055), frameon=False)

fig.suptitle("诊断 · qz350_flow 的 solid mask 为什么「不是这个 YAML」",
             fontsize=14, y=0.985)
fig.text(0.5, 0.012,
         "qz350_flow.png 生成于 11-01 01:33，默认 CFG 还是 ax_qz350_full_physics.yaml（1mm 薄壁）；"
         "22478162 (09:59) 才切到 ax_qz350_ifc.yaml（24mm 实心全掩膜）。\n"
         "两份配置内壁线相同，气相流道不变 => 速度场看起来对；但 solid=1 是 570 vs 5897 格。"
         "即便用新 YAML，旧 show() 的单等值线也会把 0.1 石英棉和整块实心墙画丢。",
         ha="center", fontsize=9)
fig.tight_layout(rect=(0.02, 0.09, 0.98, 0.95))
out = os.path.join(HERE, "qz350_flow_mask_diagnosis.png")
fig.savefig(out, dpi=145, facecolor="white")
print("saved", out)
