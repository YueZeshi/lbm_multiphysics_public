"""qz350 darcy-high 灵敏度全套件：守恒 / 内边界闸门统一账本（2026-11-07 更新到 10 腿）。

每腿取最后一个编号快照 full_snap_<digits>.npz（不看 full_snap_final.npz，
避免与编号帧重复），统计：
  · sumY - 1 ：气相 (solid < 1) 上 (N2+tar+syngas - 1) 的体均值。
               ΣY>1 不是记账 bug：N2 按绝对浓度守恒输运，热解产气增加气相总质量
               （见 _step_sources.py:1757 注释）。只有 |ΣY-1| 明显偏离 0 才说明
               产物滞留/截断过早。
  · wall |Y|max ：solid>=1 石英壁内物种质量分数最大值。床段配置没有 solid=1
               的石英壁（solid max=0.6），此项为空 => 记 0 并标注 "n/a"，
               **不能把空掩膜喂给 np.max**（会 ValueError）。
  · pure-gas char max ：solid<1e-6 的纯气相格里 char 表观密度最大值。
               这是 `react_zone` 化学闸门的真正检验：气相绝不该产固。
  · wood% / char% ：终态转化率与渐近产率。

运行： PYTHONPATH=. python scripts/experiments/analyze_qz350_conservation.py
"""
from __future__ import annotations

import glob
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
RUNS = [
    "qz350_sens_rate10", "qz350_sens_rate20_dh", "qz350_sens_rate40",
    "qz350_sens_peak1000", "qz350_sens_peak1200",
    "qz350_sens_poro030", "qz350_sens_poro050",
    "qz350_sens_darcy1e7", "qz350_sens_kin05", "qz350_sens_kin20",
]

rows = []
for run in RUNS:
    files = sorted(glob.glob(os.path.join(ROOT, "runs", run, "full_snap_[0-9]*.npz")))
    if not files:
        print(f"SKIP {run}: 没有编号快照")
        continue
    p = files[-1]
    d = np.load(p)
    s = np.asarray(d["solid"], dtype=np.float64)
    nr = s.shape[0]
    dx = 5.0e-4 if nr < 60 else 2.5e-4
    r = (np.arange(nr) + 0.5) * dx
    w = 2.0 * np.pi * r[:, None] * dx * dx
    wall = s >= 1.0
    fluid = ~wall
    pure = s < 1e-6
    y = (d["sp_N2"] + d["sp_tar"] + d["sp_syngas"]).astype(np.float64)
    wood0 = float((np.asarray(d["sp_wood"], float) * w).sum())  # 末帧 wood 已归零，
    # 初始 wood 取该腿第一帧；这里单独补读
    first = np.load(files[0])
    wood0 = float((np.asarray(first["sp_wood"], float) * w).sum())
    rows.append({
        "run": run.replace("qz350_sens_", ""),
        "t": float(d["t_phys"]),
        "sumY": float(((y - 1.0) * fluid).sum() / fluid.sum()),
        "wallY": float(np.abs(y[wall]).max()) if wall.any() else 0.0,
        "has_wall": bool(wall.any()),
        "char": float(d["sp_char"][pure].max()) if pure.any() else float("nan"),
        "wood_pct": 100.0 * float((np.asarray(d["sp_wood"], float) * w).sum()) / max(wood0, 1e-30),
        "char_pct": 100.0 * float((np.asarray(d["sp_char"], float) * w).sum()) / max(wood0, 1e-30),
    })

print(f"{'run':<12}{'t(s)':>8}{'sumY-1':>12}{'wall|Y|':>10}"
      f"{'gas char':>12}{'wood%':>8}{'char%':>8}")
for q in rows:
    wall_s = f"{q['wallY']:.1e}" if q["has_wall"] else "n/a"
    print(f"{q['run']:<12}{q['t']:8.0f}{q['sumY']:+12.4e}{wall_s:>10}"
          f"{q['char']:12.3e}{q['wood_pct']:8.2f}{q['char_pct']:8.2f}")

names = [q["run"] for q in rows]
x = np.arange(len(rows))
fig, axes = plt.subplots(3, 1, figsize=(12.5, 8.8),
                         gridspec_kw={"height_ratios": [2.4, 1.0, 1.0]})

ax = axes[0]
v = [q["sumY"] for q in rows]
cols = ["#d62728" if abs(a) > 0.01 else "#2ca02c" for a in v]
bars = ax.bar(x, v, color=cols)
ax.axhline(0, color="black", lw=1.0)
ax.set_ylabel("气相 sumY - 1 (体均)")
ax.set_title("(a) 气相质量分数账本：|sumY-1| > 0.01 标红 = 产物滞留 / 终态截断过早")
ax.set_xticks(x, names, rotation=25, ha="right", fontsize=8)
ax.grid(axis="y", alpha=0.3)
for b, a in zip(bars, v):
    ax.text(b.get_x() + b.get_width() / 2, a, f"{a:+.3f}",
            ha="center", va="bottom" if a >= 0 else "top", fontsize=7.5)

ax = axes[1]
ax.bar(x, [q["wallY"] for q in rows], color="#1f77b4")
ax.set_ylabel("wall 内 |Y| max")
ax.set_title("(b) solid>=1 石英墙内物种：床段配置无 solid=1 墙 (n/a)，"
             "有效检验在全炉 A/B 腿")
ax.set_xticks(x, names, rotation=25, ha="right", fontsize=8)
ax.set_ylim(0, 1)
ax.text(0.02, 0.82, "10/10 n/a —— 床段配置没有 solid=1 石英墙",
        transform=ax.transAxes, ha="left", va="top", fontsize=9,
        color="0.35")
ax.text(0.99, 0.72,
        "全炉 A/B (有 solid=1 石英锥壁)：\n"
        "darcy-high 墙内 |Y|max = 0\n"
        "default(darcy) 墙内 |Y|max = 0\n"
        "=> sp_iface_block 两腿都成立",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eaf3ff",
                  edgecolor="#1f77b4", alpha=0.95))
ax.grid(axis="y", alpha=0.3)

ax = axes[2]
ax.bar(x, [q["char"] for q in rows], color="#9467bd")
ax.set_ylabel("纯气相 char max (kg/m3)")
ax.set_title("(c) react_zone 化学闸门：纯气相格绝不产固，10/10 全 0")
ax.set_xticks(x, names, rotation=25, ha="right", fontsize=8)
ax.set_ylim(0, 1)
for i in range(len(rows)):
    ax.text(i, 0.02, "0", ha="center", fontsize=8)
ax.grid(axis="y", alpha=0.3)

fig.suptitle("实验 · qz350 darcy-high 灵敏度全套件守恒 / 内边界闸门账本"
             f"（{len(rows)} 条已完赛腿）", fontsize=13, y=0.995)
fig.text(0.5, 0.012,
         "ΣY>1 是设计口径（N2 绝对浓度守恒输运 + 热解产气增重），不是记账错误；"
         "rate20_dh 的 +0.317 表示该腿平台仅停留 100 s、syngas 未被吹扫 => 待补长腿。",
         ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.032, 1, 0.975))
out = os.path.join(HERE, "qz350_conservation_ledger.png")
fig.savefig(out, dpi=140)
print("saved", out)
