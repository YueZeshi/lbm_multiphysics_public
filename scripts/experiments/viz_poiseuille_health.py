"""Render the Poiseuille health battery into one diagnostic figure.

Reads tests/docs/experiments/data/poiseuille_health_2026-11-07.jsonl and
writes tests/docs/experiments/poiseuille_health_2026-11-07.png.

ASCII only in source (Windows GBK console); Chinese labels are rendered by
matplotlib with Microsoft YaHei when available.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests/docs/experiments/data/poiseuille_health_2026-11-07.jsonl"
OUT = ROOT / "tests/docs/experiments/poiseuille_health_2026-11-07.png"

_names = {f.name for f in fm.fontManager.ttflist}
_font = "Microsoft YaHei" if "Microsoft YaHei" in _names else "DejaVu Sans"
plt.rcParams["font.sans-serif"] = [_font, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROWS = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
K = [r for r in ROWS if r["family"] == "kernel"]
C = [r for r in ROWS if r["family"] == "config"]
I = [r for r in ROWS if r["family"] == "inlet_ladder"]


def cfg(fmt, bc, porous, cons=False, lane="bare", prof="uniform", nu=0.1):
    return next(r for r in C if r["fmt"] == fmt and r["bc"] == bc
                and r["porous"] == porous and r["conserve"] == cons
                and r["lane"] == lane and r["inlet_profile"] == prof
                and r["nu_lu"] == nu)


def kernel(label):
    return next(r for r in K if r["label"] == label)


COL = {
    "pressure": "#2563eb", "parabolic": "#059669",
    "conv_off": "#dc2626", "conv_on": "#7c3aed",
    "drag": "#ea580c", "2d": "#0891b2",
}


def panel_kernel(ax):
    for label, color, title in (
        ("kernel_2d", COL["2d"], "2D 平板"),
        ("kernel_ax", COL["pressure"], "AX 圆管"),
    ):
        m = kernel(label)["metrics"]
        prof = np.asarray(m["profile"], dtype=float)
        n = len(prof)
        if label == "kernel_2d":
            # on-grid walls: half-gap = (n-1)/2
            x = (np.arange(n) - (n - 1) / 2.0) / ((n - 1) / 2.0)
        else:
            # staggered AX: wall at r = nr
            x = (np.arange(n) + 0.5) / n
        u = prof / m["umax_ana"]
        ax.plot(x, u, "o-", ms=3.2, lw=1.4, color=color,
                label="%s  err=%+.1e  ν_eff=%+.1e"
                      % (title, m["umax_ratio"] - 1.0,
                         m["nu_eff_ratio"] - 1.0))
    xx = np.linspace(-1, 1, 200)
    ax.plot(xx, 1 - xx ** 2, "k--", lw=1.0, alpha=0.6, label="解析抛物线")
    ax.set_title("① 基核：周期+体力 Poiseuille 达论文级精度\n"
                 "R²=1.0000000（两格式）  |ΔM|/M≈3e-5", fontsize=9.2, pad=5)
    ax.set_xlabel("归一化横向坐标 r/R 或 y/H", fontsize=8)
    ax.set_ylabel("u / u_max,解析", fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=6.9, loc="lower center", framealpha=0.92)
    ax.tick_params(labelsize=7.5)


def panel_profiles(ax):
    curves = [
        ("AX 均匀入口", cfg("ax", "outlet_pressure", "off"), COL["pressure"], "-"),
        ("AX 抛物线入口", cfg("ax", "outlet_pressure", "off", prof="parabolic"),
         COL["parabolic"], "-"),
        ("AX 对流出口 OFF", cfg("ax", "outlet_convective", "off"),
         COL["conv_off"], "--"),
    ]
    p0 = np.asarray(curves[0][1]["samples"][-1]["profile"], float)
    n = len(p0)                     # AX loader gives nr = int(R/DX)+1 = 21
    x = (np.arange(n) + 0.5) / n
    ana = 2.0 * 0.02 * (1 - x ** 2)
    for label, rec, color, ls in curves:
        p = np.asarray(rec["samples"][-1]["profile"], float)
        ax.plot(x, p, ls, lw=1.6, color=color, label=label, ms=3,
                marker="o" if ls == "-" else None)
    ax.plot(x, ana, "k-", lw=2.0, alpha=0.75, label="解析 2·U·(1−r²/R²)")
    ax.text(0.02, 0.04, "Dc=1e9 阻力腿 u_max=0.157 LU (3.9×)，见面板 ③④",
            transform=ax.transAxes, fontsize=7.0, color=COL["drag"],
            bbox=dict(fc="white", ec=COL["drag"], alpha=0.9, lw=0.6))
    ax.set_title("② 充分发展剖面（step=30000），解析 u_max=0.04 LU", fontsize=10)
    ax.set_xlabel("r / R", fontsize=8)
    ax.set_ylabel("轴向速度 u_z (LU)", fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.2, loc="upper right")
    ax.tick_params(labelsize=7.5)
    ax.set_ylim(-0.002, 0.046)


def panel_transient(ax):
    recs = [
        ("压力出口（干净）", cfg("ax", "outlet_pressure", "off"), COL["pressure"]),
        ("对流出口 OFF", cfg("ax", "outlet_convective", "off"), COL["conv_off"]),
        ("对流出口 ON（修复）", cfg("ax", "outlet_convective", "off", cons=True),
         COL["conv_on"]),
        ("Dc=1e9 阻力", cfg("ax", "outlet_pressure", "drag"), COL["drag"]),
    ]
    for label, rec, color in recs:
        s = rec["samples"]
        ax.plot([x["step"] for x in s], [x["umax_ratio"] for x in s],
                "o-", ms=3, lw=1.4, color=color, label=label)
    ax.axhline(1.0, color="k", ls="--", lw=1.0, alpha=0.7)
    ax.set_xscale("symlog", linthresh=1000)
    ax.set_title("③ 出口中心速度 / 解析值：启动声波 ~2000 步才衰减", fontsize=10)
    ax.set_xlabel("步数", fontsize=8)
    ax.set_ylabel("u_max / u_max,解析", fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.2, loc="upper right")
    ax.tick_params(labelsize=7.5)
    ax.set_ylim(-0.2, 4.3)


def panel_mass(ax):
    recs = [
        ("压力出口（干净）", cfg("ax", "outlet_pressure", "off"), COL["pressure"]),
        ("对流出口 OFF", cfg("ax", "outlet_convective", "off"), COL["conv_off"]),
        ("对流出口 ON（修复）", cfg("ax", "outlet_convective", "off", cons=True),
         COL["conv_on"]),
        ("Dc=1e9 阻力", cfg("ax", "outlet_pressure", "drag"), COL["drag"]),
    ]
    for label, rec, color in recs:
        s = rec["samples"]
        ax.plot([x["step"] for x in s], [x["mass"] for x in s],
                "o-", ms=3, lw=1.4, color=color, label=label)
    ax.axhline(1.0, color="k", ls="--", lw=1.0, alpha=0.7)
    ax.set_title("④ 域质量 M：对流出口 OFF 线性充气 1→3.044（无多孔！）", fontsize=10)
    ax.set_xlabel("步数", fontsize=8)
    ax.set_ylabel("环加权平均密度 M", fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.2, loc="upper left")
    ax.tick_params(labelsize=7.5)


def panel_inlet(ax):
    for fmt, color, marker in (("ax", COL["pressure"], "o"),
                               ("2d", COL["2d"], "s")):
        for prof, ls, c2 in (("uniform", "-", color),
                             ("parabolic", "--", COL["parabolic"])):
            pts = sorted((r["n_trans"], r["bulk_over_declared"]) for r in I
                         if r["fmt"] == fmt and r["inlet_profile"] == prof
                         and "error" not in r)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker=marker,
                    ms=3.5, lw=1.5, color=c2,
                    label="%s %s" % (fmt.upper(), prof))
    ax.axhline(1.0, color="k", ls=":", lw=1.0, alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks([10, 20, 40, 80, 160])
    ax.set_xticklabels(["10", "20", "40", "80", "160"])
    ax.set_title("⑤ 入口实际流量 / 声明值：均匀入口被壁角点吃掉 2/nr", fontsize=10)
    ax.set_xlabel("横向格数 n", fontsize=8)
    ax.set_ylabel("环加权/面积平均入口速度 / U_声明", fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.2, loc="lower right")
    ax.tick_params(labelsize=7.5)
    ax.set_ylim(0.80, 1.02)


def panel_summary(ax):
    ax.axis("off")
    text = (
        "Poiseuille 体检判决\n"
        "────────────────────────────\n"
        "基核健康：2D / AX 稳态 Poiseuille\n"
        "  umax 误差  −9.1e-5 / +4.8e-5\n"
        "  ν_eff 误差  +9.3e-5 / +5.1e-4\n"
        "  R² = 1.000000，质量漂移 ~3e-5\n"
        "\n"
        "问题不在碰撞/流式，在边界层：\n"
        " ① AX outlet_convective 无密度锚\n"
        "     干净管 30000 步 M: 1→3.044\n"
        "     速度锁死在解析值的 59.1%\n"
        "     → 开关 ON 后与压力出口逐位相同\n"
        " ② 均匀入口被壁角点截掉最外圈\n"
        "     AX 损失 ≈2/nr（nr=20 → −9.3%）\n"
        "     → velocityProfile: parabolic\n"
        " ③ 强 Darcy 使格子密度升到 4.06×\n"
        "     这是 p=c_s²ρ 的弱可压台阶，\n"
        "     darcy-high 组合道消不掉\n"
        " ④ 启动声波：step<2000 的快照\n"
        "     umax 摆幅 0.79→1.42→0.92\n"
        "\n"
        "配置核查：374 份 YAML 中仅 2 份\n"
        "真正使用 outlet_convective，均为 jet；\n"
        "管/床算例已统一 outlet_pressure。"
    )
    ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", ha="left",
            fontsize=8.0, linespacing=1.30,
            bbox=dict(fc="#f8fafc", ec="#cbd5e1", lw=0.8))


def main():
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 8.4), dpi=150)
    panel_kernel(axes[0, 0])
    panel_profiles(axes[0, 1])
    panel_transient(axes[0, 2])
    panel_mass(axes[1, 0])
    panel_inlet(axes[1, 1])
    panel_summary(axes[1, 2])
    fig.suptitle("Poiseuille 流场体检 | 2026-11-07 | 干净基线 vs 生产配置路径 "
                 "| Dc=0 与 Dc=1e9 对照", fontsize=12.5, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT, bbox_inches="tight")
    print("WROTE", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
