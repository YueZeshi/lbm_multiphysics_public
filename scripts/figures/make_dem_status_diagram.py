# -*- coding: utf-8 -*-
"""One-off status diagram: which physics channels the DEM module is wired to.

Facts are read from the current tree (develop @ 6bed5cc16, 2026-12-01):
  * DEM fields: no temperature / species array (src/DEM/_core.py:92-118)
  * LbmCoupler samples lb.v only (src/DEM/_couple.py:89-104)
  * particle1d is an offline NumPy package (src/LBM/particle1d/__init__.py)

Gate readouts quoted in the figure header are bound to their own ledgers,
NOT to this documentation-only tree:
  * 23 gates @ 1c46938e0: tests/docs/experiments/dem_validation_benchmarks_2026-12-01.md
  * pytest @ c64591c84: tests/docs/experiments/dem_round4_pytest_sync_2026-12-01.md

Run from the repository root:
  .venv/Scripts/python.exe scripts/figures/make_dem_status_diagram.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

CHOSEN = None
for name in ("Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"):
    try:
        font_manager.findfont(name, fallback_to_default=False)
    except Exception:
        continue
    plt.rcParams["font.sans-serif"] = [name]
    CHOSEN = name
    break
plt.rcParams["axes.unicode_minus"] = False
print("font:", CHOSEN)

GREEN = "#1b7f3a"
GREEN_FILL = "#e6f4ea"
AMBER = "#b26a00"
GREY = "#7f7f7f"
GREY_FILL = "#f2f2f2"
ORANGE = "#c2410c"
ORANGE_FILL = "#fff1e8"
BLUE = "#1f4e79"
BLUE_FILL = "#e8f0f8"
INK = "#202124"

fig = plt.figure(figsize=(15.5, 8.6), dpi=170)
fig.patch.set_facecolor("white")
fig.text(0.015, 0.955, "DEM 模块现在能耦合什么？", fontsize=20, fontweight="bold", color=INK)
fig.text(0.015, 0.918,
         "当前树 6bed5cc16（文档整理，未重跑门）· 2026-12-01 · 读数：23 门 @ 1c46938e0、pytest @ c64591c84",
         fontsize=9.5, color="#5f6368")

# ---------------------------------------------------------------- panel A
axA = fig.add_axes([0.015, 0.045, 0.585, 0.83])
axA.set_xlim(0, 100)
axA.set_ylim(0, 100)
axA.axis("off")
axA.set_title("A · 现在连上了谁（实线＝已通，虚线＝未接）", loc="left", fontsize=14,
              fontweight="bold", color=INK, pad=6)


def box(ax, x0, y0, x1, y1, fill, edge, title, lines, ls="-", title_size=11.5, line_size=8.7):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0.5,rounding_size=1.8",
                                fc=fill, ec=edge, lw=1.8, ls=ls))
    cx = (x0 + x1) / 2
    ax.text(cx, y1 - 2.6, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", color=INK)
    for i, line in enumerate(lines):
        ax.text(cx, y1 - 7.0 - i * 3.4, line, ha="center", va="top",
                fontsize=line_size, color="#3c4043")


box(axA, 3, 30, 37, 78, BLUE_FILL, BLUE, "DEM 核  Taichi · 单 kernel · F64", [
    "位置 / 速度 / 角速度 / 四元数",
    "半径 / 质量 / 转动惯量",
    "法向 · 切向 · 滚动接触力",
    "力 / 力矩 / 冲量记账",
    "",
    "零 LBM import（静态门 4 文件 0 违规）",
])
box(axA, 64, 64, 97, 92, GREEN_FILL, GREEN, "LBM 流场", [
    "u、rho、力项 dem_force",
    "双向时冲量回写动量槽",
])
box(axA, 64, 38, 97, 57, GREY_FILL, GREY, "LBM 标量场（T / 组分 Y）", [
    "温度场、组分场",
    "当前没有颗粒通道",
], ls="--")
box(axA, 64, 7, 97, 28, ORANGE_FILL, ORANGE, "particle1d 颗粒内热解", [
    "离线 NumPy，可单独跑",
    "未与 DEM 接线",
], ls="--")


def arrow(p0, p1, color, ls="-", style="<|-|>", lw=2.2):
    axA.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=17,
                                  lw=lw, color=color, linestyle=ls,
                                  shrinkA=3, shrinkB=3))


arrow((37.5, 69), (63.5, 79), GREEN)
arrow((37.5, 51), (63.5, 47), GREY, ls="--", style="-|>")
arrow((37.5, 33), (63.5, 18), ORANGE, ls="--", style="-|>")

axA.text(45.8, 76.4, "动量 / 阻力", fontsize=10.2, color=GREEN,
         ha="center", fontweight="bold")
axA.text(45.8, 74.8, "one-way | two-way  已通", fontsize=8.6, color=GREEN, ha="center")
axA.text(50.3, 55.2, "未接：无 T/Y 字段、无热源项", fontsize=8.8, color="#5f6368", ha="center")
axA.text(50.3, 28.2, "未接：无颗粒级 T、无质量源", fontsize=8.8, color=ORANGE, ha="center")
axA.text(50, 1.6, "唯一 LBM 桥 = _couple.py（ParticleCoupler 协议：NullCoupler / LbmCoupler）",
         fontsize=8.6, color="#5f6368", ha="center", style="italic")

# ---------------------------------------------------------------- panel B
axB = fig.add_axes([0.625, 0.045, 0.365, 0.83])
axB.set_xlim(0, 100)
axB.set_ylim(0, 100)
axB.axis("off")
axB.set_title("B · 八条通道的状态", loc="left", fontsize=14, fontweight="bold", color=INK, pad=6)

rows = [
    ("纯 DEM（NullCoupler）", "可用，不启 LBM", GREEN),
    ("流场：单向阻力", "2D 有门；3D 未单独设门", GREEN),
    ("流场：双向动量记账", "2D 有门；3D 记账门 v2 债", AMBER),
    ("传热：颗粒 <-> T 场", "未实现：无 T 字段、无热源项", GREY),
    ("组分：颗粒 <-> Y 场", "未实现：无 Y 字段、无源项", GREY),
    ("辐射热流 <-> 颗粒", "未实现", GREY),
    ("颗粒内热解（particle1d）", "离线可用，未接线", ORANGE),
    ("接触 / 堆积力学", "23 门 0 FAIL", GREEN),
]
y = 89.0
for label, verdict, color in rows:
    axB.add_patch(Circle((4.2, y), 1.45, color=color, ec="white", lw=1.2, zorder=3))
    axB.text(9.5, y + 0.4, label, fontsize=9.8, va="center", color=INK)
    axB.text(9.5, y - 4.3, verdict, fontsize=8.5, va="center",
             color=color if color != GREY else "#5f6368")
    axB.plot([9.5, 97], [y - 7.3, y - 7.3], color="#e8eaed", lw=0.9)
    y -= 10.6

for i, (c, txt) in enumerate([(GREEN, "已通"), (AMBER, "部分"), (GREY, "未实现"), (ORANGE, "离线待接")]):
    axB.add_patch(Circle((6 + i * 25, 3.2), 1.25, color=c, ec="white", lw=1.0))
    axB.text(8.6 + i * 25, 3.2, txt, fontsize=8.6, va="center", color="#3c4043")

fig.text(0.625, 0.008,
         "扩展方式：新增一条通道 = 实现 ParticleCoupler 的新 sample / deposit（T、Y、热解源），DEM 内核不动。",
         fontsize=8.4, color="#5f6368")

fig.savefig("docs/figures/dem_coupling_status_2026-12-01.png", dpi=170,
            facecolor="white", bbox_inches="tight")
print("saved")
