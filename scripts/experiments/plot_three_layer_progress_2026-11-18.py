"""Role: 三层多孔介质热解汇报的 4 张结论图（数据逐条回指 docs/devlog e-39/e-40/e-42..46 与 configs/ax_qz350_ifc.yaml）。
Callers: 无（2026-11-18 汇报用证据脚本，输出 tests/docs/experiments/figs_2026-11-18/）。
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch
from pathlib import Path

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

OUT = Path("tests/docs/experiments/figs_2026-11-18")
OUT.mkdir(parents=True, exist_ok=True)

C_FINE = "#1f4e79"
C_COARSE = "#5b9bd5"
C_ZERO = "#c00000"
C_GREY = "#7f7f7f"
C_PURPLE = "#7030a0"


def fig_validation():
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    labels = ["M3 三反应\n(Park model-3)", "R1..R6 六反应\n(COMSOL)"]
    zero = [24.69, 48.79]
    coarse = [24.94, 48.01]
    fine = [25.18, 48.49]
    x = np.arange(2)
    w = 0.26
    ax.bar(x - w, zero, w, color=C_ZERO, label="0 维间歇反应器 (solve_ivp BDF)")
    ax.bar(x, coarse, w, color=C_COARSE, label="LBM 粗网格 DX 0.5 mm")
    ax.bar(x + w, fine, w, color=C_FINE, label="LBM 细网格 DX 0.25 mm")
    for xi, vals in zip(x, zip(zero, coarse, fine)):
        for off, v in zip((-w, 0, w), vals):
            ax.text(xi + off, v + 0.8, f"{v:.2f}", ha="center", fontsize=9.5)
    ax.text(0, 31.5, "0 维 vs 细网格\n-0.49 pp", ha="center", fontsize=10, color=C_FINE, weight="bold")
    ax.text(1, 53.0, "0 维 vs 细网格  +0.30 pp", ha="center", fontsize=10, color=C_FINE, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylabel("char 收率 [% of 初始 wood]", fontsize=10.5)
    ax.set_ylim(0, 62)
    ax.set_title("(a) 与 0 维间歇反应器差 <=0.5 pp", fontsize=11, loc="left")
    ax.legend(fontsize=8.6, loc="upper left", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    for y0, col in ((24.94, C_GREY), (48.49, C_GREY)):
        ax.annotate("", xy=(0.60, y0), xytext=(0.10, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3))
    ax.text(0.32, 23.6, "粗网格 DX 0.5 mm", fontsize=8.8, color=C_GREY, ha="center")
    ax.text(0.32, 47.2, "粗网格 DX 0.5 mm", fontsize=8.8, color=C_GREY, ha="center")
    ax.plot([0.60, 0.95], [24.94, 25.18], "o-", color=C_FINE, lw=1.8, ms=6)
    ax.plot([0.60, 0.95], [48.01, 48.49], "o-", color=C_FINE, lw=1.8, ms=6)
    ax.text(0.97, 25.18, "细网格 +0.24 pp", fontsize=9.6, va="center", color=C_FINE)
    ax.text(0.97, 48.49, "细网格 +0.48 pp", fontsize=9.6, va="center", color=C_FINE)
    ax.annotate("", xy=(1.72, 48.01), xytext=(1.72, 24.94),
                arrowprops=dict(arrowstyle="<->", color=C_ZERO, lw=1.9))
    ax.text(1.78, 36.5, "换机理\n23.07 pp\n(1.92x)", fontsize=10.5, color=C_ZERO, weight="bold", va="center")
    ax.set_xlim(0, 2.35)
    ax.set_ylim(0, 62)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("(b) 网格加密的位移 << 换机理的位移", fontsize=11, loc="left")
    fig.tight_layout()
    p = OUT / "fig1_validation_vs_0d.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_waterfall():
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    labels = ["M3 三反应\n基准", "速率常数\n+ R2 通道", "化学计量\nintermediate->char", "R1..R6\n合计"]
    heights = [24.69, 7.38, 16.72, 48.79]
    bottoms = [0, 24.69, 24.69 + 7.38, 0]
    colors = ["#4472c4", "#ed7d31", "#70ad47", "#4472c4"]
    x = np.arange(4)
    for i in range(4):
        ax.bar(x[i], heights[i], 0.56, bottom=bottoms[i], color=colors[i], edgecolor="black", lw=0.6)
    tops = [24.69, 24.69, 32.07]
    for i in range(3):
        ax.plot([x[i] + 0.28, x[i + 1] - 0.28], [tops[i], tops[i]], ls=":", color=C_GREY, lw=1.2)
    ax.text(0, 12.3, "24.69", ha="center", fontsize=11.5, color="white", weight="bold")
    ax.text(1, 28.4, "+7.38", ha="center", fontsize=11.5, weight="bold")
    ax.text(2, 36.0, "+16.72", ha="center", fontsize=11.5, color="white", weight="bold")
    ax.text(3, 24.0, "48.79", ha="center", fontsize=11.5, color="white", weight="bold")
    ax.text(1.5, 14.2, "R1 A=1.08e10 (M1 的一半)\nR3 1e7 (M2 的 0.4x)\n另加 wood -> syngas",
            fontsize=8.8, color="#555555", ha="center")
    ax.text(2.0, 29.4, "其中 tar 二次转化仅 1.02 pp", fontsize=9.2, color="#555555", ha="center")
    ax.text(3.32, 50.2, "24.69 + 7.38 + 16.72 = 48.79\n(逐位闭合, 残差 0.00 pp)", fontsize=9.6, color=C_FINE,
            ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("char 收率 [% of 初始 wood]", fontsize=10.5)
    ax.set_ylim(0, 58)
    ax.set_title("25% 与 49% 的差是机理, 不是网格: 化学计量占 16.72 pp, 速率常数占 7.38 pp", fontsize=11.5, loc="left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = OUT / "fig2_mechanism_waterfall.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_tornado():
    base = 48.01
    rows = [
        ("机理 (M3 vs 6rxn)", -23.07, None, "24.94 / 48.01"),
        ("动力学 A x0.5 / x2", -4.50, 4.59, "43.51 / 52.60"),
        ("升温速率 40 / 10 K/min", -3.90, 4.37, "44.11 / 52.38"),
        ("床半径 12 / 18 mm", -1.54, -1.18, "46.47 / 46.83"),
        ("管半径 20 / 28 mm", -0.20, 0.18, "47.81 / 48.19"),
        ("孔隙率 0.3 / 0.5", -0.14, 0.09, "47.87 / 48.10"),
        ("Darcy x1e7", -0.01, 0.0, "48.00"),
        ("峰值温度 1000 / 1200 K", -0.01, 0.0, "48.00 / 48.01"),
    ]
    fig, ax = plt.subplots(figsize=(11.4, 5.0))
    y = np.arange(len(rows))[::-1]
    for yi, (name, lo, hi, txt) in zip(y, rows):
        if hi is None:
            ax.barh(yi, abs(lo), left=base + lo, height=0.55, color=C_ZERO, alpha=0.9)
            ax.text(base + 5.6, yi, f"跨度 {abs(lo):.2f} pp   ({txt})", va="center", fontsize=9.8,
                    color=C_ZERO, weight="bold")
        else:
            ax.barh(yi, hi, left=base, height=0.55, color=C_FINE, alpha=0.9)
            ax.barh(yi, -lo, left=base, height=0.55, color=C_COARSE, alpha=0.9)
            ax.text(base + 5.6, yi, f"跨度 {hi - lo:.2f} pp   ({txt})", va="center", fontsize=9.4)
    ax.axvline(base, color="black", lw=1.1, ls="--")
    ax.text(base + 0.6, -1.15, "基准 48.01 (6rxn 粗网格 49x70)", fontsize=9.0, ha="left", va="top")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_xlim(22.5, 74)
    ax.set_ylim(-1.3, 7.7)
    ax.set_xlabel("char 收率 [%]", fontsize=10.5)
    ax.set_title("灵敏度: 换机理 23.1 pp 远大于其它单旋钮 (<=9.1 pp), 峰值温度几乎无影响 (0.01 pp)",
                 fontsize=11.2, loc="left")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p = OUT / "fig3_sensitivity_tornado.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_rho():
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    t3 = [0, 250, 1250, 1500, 2000, 2250, 2500]
    r3 = [1.00048, 1.00249, 1.00268, 1.00501, 1.00428, 1.00250, 1.00249]
    t6 = [0, 1500, 1625, 2500]
    r6 = [1.00091, 1.00124, 1.00411, 1.00249]
    tm = [0, 1500, 2400]
    rm = [1.00091, 1.00146, 1.00091]
    ax.plot(t3, r3, "o-", color=C_FINE, lw=1.7, ms=6, label="qx350_bed_ramp20_3rxn_coarse (M3, 49x71)")
    ax.plot(t6, r6, "s--", color=C_COARSE, lw=1.5, ms=6, label="qz350_sens_rate20_dh (6rxn, 49x70)")
    ax.plot(tm, rm, "^:", color="#c55a11", lw=1.6, ms=6, label="qz350_bed_ramp20 (M3, 97x140)")
    ax.axhline(1.0, color=C_GREY, lw=0.9)
    ax.annotate("峰值 <= +0.15 % (t~1500 s, 热解产气窗)\n之后单调回落到起点水平", xy=(1500, 1.00501),
                xytext=(1620, 1.00542), fontsize=9.6,
                arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
    ax.text(60, 1.00012, "N2 质量 6.6213e-05 kg 恒定 (0.00 %)  =>  rho 不是守恒漏", fontsize=9.4, color=C_FINE)
    ax.set_xlim(-60, 2560)
    ax.set_ylim(0.9998, 1.0059)
    ax.set_xlabel("物理时间 t [s]", fontsize=10.5)
    ax.set_ylabel("rho_max [-]", fontsize=10.5)
    ax.set_title("数值稳健性: 三条全长腿 rho 有界且回落 (采样点之间为直线连接, 非真实轨迹)", fontsize=11, loc="left")
    ax.legend(fontsize=8.6, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = OUT / "fig4_rho_bounded.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_bed():
    fig, ax = plt.subplots(figsize=(12.8, 5.6))
    R = 24.5
    ax.add_patch(Rectangle((0, -R), 350, 2 * R, facecolor="#eef3f8", edgecolor="none"))
    ax.plot([0, 350], [R, R], color="black", lw=2.2)
    ax.plot([0, 350], [-R, -R], color="black", lw=2.2)
    ax.plot([0, 350], [0, 0], color=C_GREY, lw=0.9, ls=":")
    layers = [(182, 187, "#f4b183", "石英棉 1\nphi=0.9"), (187, 190, "#70ad47", "生物质床\nphi=0.4"),
              (190, 195, "#f4b183", "石英棉 2\nphi=0.9")]
    for z0, z1, col, name in layers:
        ax.add_patch(Rectangle((z0, -R), z1 - z0, 2 * R, facecolor=col, edgecolor="#333333", lw=0.7))
    cone_z = np.linspace(200, 350, 80)
    cone_r = R - 0.136667 * (cone_z - 200)
    ax.fill_between(cone_z, cone_r, R, color="#d9d9d9", hatch="///", edgecolor="#999999", lw=0.5)
    ax.fill_between(cone_z, -R, -cone_r, color="#d9d9d9", hatch="///", edgecolor="#999999", lw=0.5)
    ax.plot(cone_z, cone_r, color="black", lw=1.9)
    ax.plot(cone_z, -cone_r, color="black", lw=1.9)
    ax.plot([200, 350], [0, 0], color=C_GREY, lw=0.9, ls=":")
    ax.add_patch(Rectangle((204, R - 0.5), 145.5, 0.5, facecolor="none", edgecolor=C_ZERO, lw=1.8, ls="--"))
    ax.add_patch(Rectangle((182, R - 1.0), 12.5, 1.0, facecolor="none", edgecolor=C_PURPLE, lw=1.8))
    ax.add_patch(FancyArrowPatch((18, 2.5), (18, 20), arrowstyle="-|>", mutation_scale=18, color="#2e75b6", lw=2.2))
    ax.add_patch(FancyArrowPatch((346, 2.0), (368, 2.0), arrowstyle="-|>", mutation_scale=16, color=C_ZERO, lw=2.2))
    ax.text(92, 13.0, "入口 down 面\n1 mm/s, 300 K, N2=1", fontsize=9.6, color="#2e75b6", ha="center")
    ax.text(163, 0.0, "三层床 z=182-195 mm\n占满内径, 上下是空腔", fontsize=9.4, ha="center", va="center",
            rotation=90)
    ax.text(96, -19.0, "斜线区 = ifc 的数值填实 (24 mm 板, phi=0)\n薄壁口径 (1 mm 板) 下这里是气相空腔", fontsize=9.2, ha="center", color="#555555")
    ax.text(206, -27.9, "收口锥: 半角 7.782 deg, 出口 r=4.0 mm", fontsize=9.4, ha="left")
    ax.text(238, 27.2, "外壁 fixedValue 800 K (整圈)", fontsize=9.6, ha="left")
    ax.text(292, 10.5, "出口 outlet_pressure", fontsize=8.8, color=C_ZERO, ha="center")
    ax.set_xlim(-8, 378)
    ax.set_ylim(-30, 30)
    ax.set_xlabel("轴向 z [mm]", fontsize=10.5)
    ax.set_ylabel("径向 r [mm]  (轴对称, 下半为镜像)", fontsize=10.5)
    ax.set_title("几何与装配口径: nr=49 x nz=700, DX=0.5 mm, 34 300 格; DT=0.5 ms; 2500 s = 5e6 步\n"
                 "上 = configs/ax_qz350_ifc.yaml (生产域, 含锥); 现有长腿用的是 z=165-200 mm 床段切片 | 装置层次: 射流-空腔-石英棉-生物质-石英棉-空腔-出口",
                 fontsize=11, loc="left")
    fig.text(0.012, 0.015,
             "红线: 原 292 格死腔列 (i=48, r=24.0-24.5 mm, z=204-349.5 mm), 根因 = 掩膜采样点 i*dx 对格心 (i+0.5)*dx, 已封\n"
             "紫框: 曾误盖 26 格 (i=48, z=182-194.5 mm), 把占用掩膜当固相分数, 已修 (判据改 solid_frac=(1-phi)*s)",
             fontsize=8.8, color="#333333", va="bottom")
    fig.tight_layout(rect=(0.012, 0.075, 0.995, 1))
    p = OUT / "fig5_geometry.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    for fn in (fig_validation, fig_waterfall, fig_tornado, fig_rho, fig_bed):
        p = fn()
        print(p, p.stat().st_size, "bytes")
