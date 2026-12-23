"""qz350 仿真实验缺口盘点 · 状态看板（2026-11-08）。

一屏回答「还有什么缺的 / 补了哪些 / 还剩哪些」。状态分三档：
  DONE  完赛并出结论    RUNNING 已启动、后台在跑    TODO 尚未补
"""
from __future__ import annotations

import os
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

ROWS = [
    ("1", "canonical 全炉 3 份配置仍写 darcy",
     "严格 A/B 后统一切 darcy-high；default 只留 env 覆盖复现",
     "床段轴线 1.32 vs 13.24 mm/s (10.03x)", "DONE"),
    ("2", "完整计算域没有真实全炉实跑场",
     "100k 步 darcy-high 全炉腿，四联场 + 轴线 + 喉口放大",
     "锥内 N2=0，气相 N2≈1，出口 59 mm/s", "DONE"),
    ("3", "出口密度堆积风险（convective 1→16.14x）",
     "确认 ifc 用 outlet_pressure；并修好 AX convective 密度锚",
     "全炉 rho 域均 1.0096 稳定", "DONE"),
    ("4", "细网格 ifc_dx025 从无生产腿",
     "flow-only t=5s 对拍 + 全物理 t=12.5/25s 两帧等时对拍（100k 步完赛）",
     "喉口 4.50/4.00 mm；细网格出口面均 +23.0%", "DONE"),
    ("5", "速率轴三腿终态物理时长不同",
     "逐帧核验 wood 全归零、char 末 3 帧 Δ=0",
     "52.38 / 48.01 / 44.11 % 是渐近产率", "DONE"),
    ("6", "全腿守恒 / 内边界闸门无统一账本",
     "10 腿账本；修正空掩膜判据，墙检验移到全炉腿",
     "纯气相 char 10/10 全 0", "DONE"),
    ("7", "多轴灵敏度图未出齐",
     "rate/peak/poro/darcy/kin/kin20 六轴 + bedR/tubeR 几何轴 + te50/te05 时间尺度",
     "动力学 43.51 / 48.01 / 52.60 %；几何 te05 仅 +15~17%", "DONE"),
    ("8", "bedR012 / tubeR028 几何配置从未冒烟",
     "各 3000 步 full 前置冒烟，无 NaN、ramp 正常",
     "solid max=0.600（床段无石英墙）", "DONE"),
    ("9", "rate20 平台只停 100 s，syngas 滞留",
     "需补一条平台更长的 20 K/min 腿冲掉滞留气相",
     "ΣY-1 = +0.317（其余腿 |·|<0.005）", "TODO"),
    ("10", "直筒 vs 收口锥缺严格几何 A/B",
     "ifc_nocone 只删两处锥块；flow t=5s + full t=50s 四腿等时对拍",
     "面积 28.44x / 速度 26.24x / 流量 0.9691，床段仅 +5.27%", "DONE"),
]

STATUS_COLOR = {"DONE": "#d7f0d9", "RUNNING": "#fff0c9", "TODO": "#f8d7d7"}
STATUS_TEXT = {"DONE": "完成", "RUNNING": "在跑", "TODO": "待补"}

fig, ax = plt.subplots(figsize=(17.5, 8.6))
ax.axis("off")
col_labels = ["#", "原始缺口", "本轮处理", "关键读数", "状态"]
# 10 行之后固定 scale() 会让表格只占 axes 上半截、下方一大片空白；
# 用 bbox 精确铺满 axes，行数增减都不再需要手调缩放。
table = ax.table(
    cellText=[[r[0], r[1], r[2], r[3], STATUS_TEXT[r[4]]] for r in ROWS],
    colLabels=col_labels,
    cellLoc="left",
    colLoc="left",
    colWidths=[0.035, 0.245, 0.335, 0.295, 0.065],
    bbox=[0.0, 0.12, 1.0, 0.86],
)
table.auto_set_font_size(False)
table.set_fontsize(10.4)
for (rr, cc), cell in table.get_celld().items():
    cell.set_edgecolor("#c8c8c8")
    cell.set_linewidth(0.7)
    if rr == 0:
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", weight="bold", fontsize=10)
    else:
        cell.set_facecolor("#f7f9fb" if rr % 2 else "#ffffff")
        if cc == 4:
            st = ROWS[rr - 1][4]
            cell.set_facecolor(STATUS_COLOR[st])
            cell.set_text_props(ha="center", weight="bold", fontsize=9)
        if cc == 0:
            cell.set_text_props(ha="center")
        cell.PAD = 0.06

ax.set_title("qz350 仿真实验缺口盘点 · 2026-11-08 状态",
             fontsize=15, weight="bold", pad=18)
fig.text(0.5, 0.04,
         "本轮补跑/补分析 8 组实验（全炉 A/B 温场污染、粗细网格收敛、几何前置冒烟、"
         "kin20 三点动力学、10 腿守恒账本、dx025 全物理生产腿、\n"
         "几何轴转化时刻时间尺度、直筒 vs 收口锥四腿严格 A/B）。"
         "10 项缺口：9 完成 / 1 待补。\n"
         "尚缺：rate20 平台长腿（冲掉滞留 syngas，ΣY-1=+0.317）；"
         "A/B 的 A 臂与既有生产腿 3 帧 x 11 场逐位相同（复现性验证）。",
         ha="center", fontsize=9.3)
fig.tight_layout(rect=(0.01, 0.115, 0.99, 0.97))
out = os.path.join(HERE, "qz350_experiment_status.png")
fig.savefig(out, dpi=150, facecolor="white")
print("saved", out)
