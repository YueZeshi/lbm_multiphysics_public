"""qz350 几何轴灵敏度 —— 终态产率不看几何，转化时刻才看几何。

背景：viz_qz350_sensitivity.py 画出的 bedR / tubeR 两轴显示终态 char 产率
几乎不变（46.47 / 46.83 / 48.01 % 与 47.81 / 48.01 / 48.19 %）。这不代表
几何不重要：五条腿都跑到 wood 全归零，比的是**渐近产率**。
缩小床半径这个"唯一便宜杠杆"作用在滞后时间（解析基线 βR²/(4α)），
因此本脚本改比转化时刻 te50 / te05（wood 剩余降到 50% / 5% 的物理时刻）。

口径：
  · 体积权 w = 2πr·dx²，wood 是 kg/m3 表观密度 → mass = Σwood·w (kg)
  · 快照 TF/TS 是归一化 S（Trange=[300,1300]）→ T = 300 + 1000·S
  · 时间序列用线性插值求穿越时刻，帧间隔 250 s 时误差 ≤ 250 s，
    仅用于比较五条腿的相对次序，不作绝对精度断言。
  · tubeR 两腿的 nr 变了（40 / 56 / 49），DX 仍 0.5mm，w 按各自 nr 重算。

用法: python scripts/experiments/analyze_qz350_geom_timescale.py
"""
from __future__ import annotations

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
T_REF, T_SCALE = 300.0, 1000.0

BED = [("qz350_sens_bedR012", 12.0), ("qz350_sens_bedR018", 18.0),
       ("qz350_sens_rate20_dh", 24.5)]
TUBE = [("qz350_sens_tubeR020", 20.0), ("qz350_sens_rate20_dh", 24.5),
        ("qz350_sens_tubeR028", 28.0)]


def load_series(run):
    d = os.path.join(ROOT, "runs", run)
    if not os.path.isdir(d):
        raise SystemExit(f"缺目录 {d}")
    frames = []
    for f in sorted(os.listdir(d)):
        m = re.match(r"^full_snap_(\d+)\.npz$", f)
        if not m:
            continue
        x = np.load(os.path.join(d, f))
        s = np.asarray(x["solid"], dtype=np.float64)
        nr, nz = s.shape
        dx = 5.0e-4 if nr < 60 else 2.5e-4
        r = (np.arange(nr) + 0.5) * dx
        w = np.broadcast_to(2.0 * np.pi * r[:, None] * dx * dx, (nr, nz))
        wood = np.asarray(x["sp_wood"], dtype=np.float64)
        ts = T_REF + T_SCALE * np.asarray(x["TS"], dtype=np.float64)
        bed = (s > 1e-6) & (s < 0.95)
        frames.append((float(x["t_phys"]), float((wood * w).sum()),
                       float(ts[bed].max()) if bed.any() else float("nan"),
                       s.shape[0]))
    if not frames:
        raise SystemExit(f"{d} 里没有 full_snap_*.npz")
    frames.sort(key=lambda q: q[0])
    t = np.array([q[0] for q in frames])
    m = np.array([q[1] for q in frames])
    p = 100.0 * m / max(m[0], 1e-30)
    tsmax = np.array([q[2] for q in frames])
    return {"run": run, "t": t, "p": p, "TS": tsmax,
            "nr": frames[0][3], "char": None}


def crossing(t, p, level):
    """p 单调下降时求 p=level 的线性插值时刻；不穿越返回 nan。"""
    for i in range(1, len(t)):
        if p[i] == p[i - 1]:
            continue
        if (p[i - 1] - level) * (p[i] - level) <= 0:
            return t[i - 1] + (level - p[i - 1]) * (t[i] - t[i - 1]) / (p[i] - p[i - 1])
    return float("nan")


def final_char(run):
    d = os.path.join(ROOT, "runs", run)
    fs = [f for f in os.listdir(d) if re.match(r"^full_snap_final\.npz$", f)]
    x = np.load(os.path.join(d, fs[0]))
    s = np.asarray(x["solid"], dtype=np.float64)
    nr, nz = s.shape
    dx = 5.0e-4 if nr < 60 else 2.5e-4
    r = (np.arange(nr) + 0.5) * dx
    w = np.broadcast_to(2.0 * np.pi * r[:, None] * dx * dx, (nr, nz))
    first = sorted(f for f in os.listdir(d) if re.match(r"^full_snap_\d+\.npz$", f))[0]
    x0 = np.load(os.path.join(d, first))
    m0 = float((np.asarray(x0["sp_wood"], float) * w).sum())
    mc = float((np.asarray(x["sp_char"], float) * w).sum())
    return 100.0 * mc / max(m0, 1e-30)


def measure(pairs):
    out = []
    for run, par in pairs:
        s = load_series(run)
        out.append({"par": par, "run": run,
                    "te50": crossing(s["t"], s["p"], 50.0),
                    "te05": crossing(s["t"], s["p"], 5.0),
                    "char": final_char(run), "s": s})
    return out


def main():
    b, u = measure(BED), measure(TUBE)
    print(f"{'axis':>6s}{'param(mm)':>11s}{'nr':>5s}{'te50(s)':>10s}"
          f"{'te05(s)':>10s}{'char%':>9s}  run")
    for tag, rows in (("bedR", b), ("tubeR", u)):
        for q in rows:
            print(f"{tag:>6s}{q['par']:11.1f}{q['s']['nr']:5d}{q['te50']:10.0f}"
                  f"{q['te05']:10.0f}{q['char']:9.2f}  {q['run']}")

    fig, ax = plt.subplots(2, 2, figsize=(13.2, 8.6))
    # (a) 床半径：转化时刻 vs R，附 R² 参考线（归一化到 24.5mm 点）
    for i, (lev, mk, col) in enumerate(((50, "o", "#c0392b"), (5, "s", "#2980b9"))):
        key = "te50" if lev == 50 else "te05"
        ax[0][0].plot([q["par"] for q in b], [q[key] for q in b], mk + "-",
                      color=col, lw=2, ms=8, label=f"te{lev} 实测")
    ref = b[-1]["te05"]
    rs = np.linspace(11, 25, 60)
    ax[0][0].plot(rs, ref * (rs / 24.5) ** 2, "--", color="0.55", lw=1.4,
                  label="te05 ∝ R² 纯导热预期")
    ax[0][0].set_xlabel("床/料柱半径 (mm)")
    ax[0][0].set_ylabel("wood 转化时刻 (s)")
    ax[0][0].grid(alpha=0.3)
    ax[0][0].legend(fontsize=8)
    ax[0][0].set_title("(a) 床半径轴：R² 标度远未成立", fontsize=10)

    # (b) 管半径：同样对比
    for lev, mk, col, key in ((50, "o", "#c0392b", "te50"),
                             (5, "s", "#2980b9", "te05")):
        ax[0][1].plot([q["par"] for q in u], [q[key] for q in u], mk + "-",
                      color=col, lw=2, ms=8, label=f"te{lev}")
    ax[0][1].set_xlabel("管/炉半径 (mm)")
    ax[0][1].set_ylabel("wood 转化时刻 (s)")
    ax[0][1].grid(alpha=0.3)
    ax[0][1].legend(fontsize=8)
    ax[0][1].set_title("(b) 管半径轴：单调但幅度仅 17%", fontsize=10)

    # (c) 终态 char 产率 —— 两轴一起，说明渐近值不敏感
    w = 0.36
    xs = np.arange(2)
    ax[1][0].bar(xs - w / 2, [b[0]["char"], b[-1]["char"]], w,
                 color=["#e67e22", "#7f8c8d"], label="床 12 / 24.5 mm")
    ax[1][0].bar(xs + w / 2, [u[0]["char"], u[-1]["char"]], w,
                 color=["#3498db", "#95a5a6"], label="管 20 / 28 mm")
    ax[1][0].set_xticks(xs)
    ax[1][0].set_xticklabels(["bedR 12 / 24.5 mm", "tubeR 20 / 28 mm"])
    ax[1][0].set_ylim(44, 50)
    ax[1][0].set_ylabel("终态 char 产率 %")
    ax[1][0].grid(alpha=0.3, axis="y")
    ax[1][0].legend(fontsize=8)
    ax[1][0].set_title("(c) 渐近产率几乎不动（全腿 wood 归零）", fontsize=10)

    # (d) 五条腿的 wood 转化序列，直观看出时序偏移
    for q, c in zip(b, ["#e67e22", "#d35400", "0.35"]):
        ax[1][1].plot(q["s"]["t"], q["s"]["p"], "-", color=c, lw=1.8,
                      label=f"bedR {q['par']:g} mm")
    for q, c in zip(u, ["#3498db", "0.35", "#2980b9"]):
        if q["run"] == "qz350_sens_rate20_dh":
            continue
        ax[1][1].plot(q["s"]["t"], q["s"]["p"], "--", color=c, lw=1.6,
                      label=f"tubeR {q['par']:g} mm")
    ax[1][1].set_xlabel("t (s)")
    ax[1][1].set_ylabel("wood 剩余 %")
    ax[1][1].set_xlim(1000, 2400)
    ax[1][1].set_ylim(-3, 103)
    ax[1][1].grid(alpha=0.3)
    ax[1][1].legend(fontsize=7.4, ncol=2)
    ax[1][1].set_title("(d) 几何只平移转化锋面，不改变终态", fontsize=10)

    fig.suptitle("qz350 几何轴灵敏度：时间尺度才是几何的杠杆（20 K/min，darcy-high）",
                 fontsize=13, weight="bold")
    fig.text(0.5, 0.025,
             "床半径 12->24.5 mm: te05 1727->1985 s (+15%)，终态 char 46.47->48.01 %；"
             "管半径 20->28 mm: te05 1870->2181 s (+17%)，终态 char 47.81->48.19 %。\n"
             "纯导热 R² 预期应给 ~4x / ~2x，实测远弱 => 该工况由 20 K/min 炉温 ramp "
             "（300->1100 K 需 2400 s）主导，几何只造成一阶 10~17% 偏移。",
             ha="center", fontsize=9.2)
    fig.tight_layout(rect=[0.01, 0.075, 0.99, 0.955])
    out = os.path.join(HERE, "qz350_sens_geom_timescale.png")
    fig.savefig(out, dpi=140, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
