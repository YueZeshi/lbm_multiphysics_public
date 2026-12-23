"""analyze_zuk_macro_tga.py — LBM_ax Zuk 2022 macro-TGA 结果分析与绘图。

读取 output_zuk_ax_879 / output_zuk_ax_688 的 ax_timeseries.csv + ax_final.json
与场快照 .npz, 产出:
  output_zuk_ax/:
    metrics.csv                      # 关键指标表 (te_90/75/50/25, 中心800K, 终态产率)
    timeseries_879.png               # 879K: TS_c/TS_s + X(t) + 产率
    timeseries_688.png               # 688K: 同上
    mass_loss_Yt.png                 # 固体质量分数 Y(t) 双温度 + OF te 锚点
    final_yields_vs_park.png         # char/tar/gas 终态 vs Park 2010 实验 (六温度)
    fields_879.png                   # 879K 多时刻 (r,z) 场: TS/wood/char/tar
    fields_688.png                   # 688K 多时刻场
    summary.txt                      # 控制台同款汇总文本

用法: python scripts/analyze_zuk_macro_tga.py [--root output_zuk_ax]
"""
import argparse
import csv
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Park 2010 实验终态 (Fig.10/12 数字化, data/reference/park2010_yields.csv)
PARK = {638: (0.31, 0.47, 0.22), 688: (0.27, 0.49, 0.24), 736: (0.24, 0.49, 0.27),
        783: (0.21, 0.46, 0.33), 831: (0.19, 0.41, 0.40), 879: (0.17, 0.35, 0.48)}
# porGasiFoam macro-TGA 锚点。688K = OF **实跑**曲线（benchmarks/of8/macroTGA_688K-full3D/
# yields.csv），Y_solid 阈值分档与本脚本 crossings 同判据；char = m_char/m0@end。
# paper_te = Zuk 论文文字给的 "first time Y_char=1" 图读数（实跑曲线 char 纯度
# 0.99~0.999 之间 = 548~703 s），与上面各档不同口径 —— 只画图注，不参与比值。
# 879K 盘内无结果（各档 None），只有论文读数 280 s，不可复核。
# 重算：python scripts/cases/of_macro_tga_anchors.py
# "leg" 会进 matplotlib 图注 → 必须 ASCII（默认 DejaVu 无 CJK 字形，中文会变方框）。
ZUK_OF = {
    688: {"Y90": 199.5, "Y75": 244.8, "Y50": 320.0, "Y25": 450.7,
          "char": 0.2302, "paper_te": 591.0, "leg": "full3D run"},
    879: {"Y90": None, "Y75": None, "Y50": None, "Y25": None,
          "char": None, "paper_te": 280.0, "leg": "paper reading, no OF run"},
}


def load_ts(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def solid_y(rows):
    """Y(t) = (wood+intermediate+char)/m0 固体质量分数。"""
    m0 = float(rows[0]["wood"]) + float(rows[0]["intermediate"]) + float(rows[0]["char"])
    return np.array([(float(r["t"]),
                      (float(r["wood"]) + float(r["intermediate"]) + float(r["char"])) / m0,
                      float(r["TS_center"])) for r in rows])


def crossing(curve, target):
    for i in range(1, len(curve)):
        y0, y1 = curve[i - 1][1], curve[i][1]
        if (y0 >= target >= y1) or (y0 <= target <= y1):
            if y1 != y0:
                return curve[i - 1][0] + (target - y0) / (y1 - y0) * (curve[i][0] - curve[i - 1][0])
    return None


def max_slope(curve):
    ms, mt = 0.0, 0.0
    for i in range(1, len(curve)):
        dt = curve[i][0] - curve[i - 1][0]
        if dt > 0:
            s = (curve[i][1] - curve[i - 1][1]) / dt
            if s < ms:
                ms, mt = s, curve[i][0]
    return abs(ms), mt


def t_to_T(curve, T):
    for i in range(1, len(curve)):
        if curve[i - 1][2] <= T <= curve[i][2]:
            return curve[i - 1][0] + (T - curve[i - 1][2]) / (curve[i][2] - curve[i - 1][2]) * (
                curve[i][0] - curve[i - 1][0])
    return None


def load_final(dirpath):
    with open(os.path.join(dirpath, "ax_final.json")) as f:
        return json.load(f)


def fmt_t(v):
    return f"{v:7.1f}s" if v is not None else "   N/A"


def plot_timeseries(rows, twall, outpath):
    t = np.array([float(r["t"]) for r in rows])
    conv = np.array([float(r["conversion"]) for r in rows])
    char = np.array([float(r["char_mf"]) for r in rows])
    tar = np.array([float(r["tar"]) / float(rows[0]["wood"]) for r in rows])
    gas = np.array([float(r["syngas"]) / float(rows[0]["wood"]) for r in rows])
    ts_c = np.array([float(r["TS_center"]) for r in rows])
    ts_s = np.array([float(r["TS_surface"]) for r in rows])

    fig, axs = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    ax = axs[0]
    ax.plot(t, ts_c, "b-", lw=1.8, label=r"$T_{\mathrm{S,center}}$")
    ax.plot(t, ts_s, "r-", lw=1.8, label=r"$T_{\mathrm{S,surface}}$")
    ax.axhline(twall, color="gray", ls="--", lw=1, label=f"furnace {twall} K")
    ax.set_ylabel("Solid temperature (K)")
    ax.set_title(f"LBM_ax macro-TGA @ {twall} K (25.4 mm wood sphere, Park model-3)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axs[1]
    ax.plot(t, conv, "k-", lw=1.8, label="conversion X(t)")
    ax.plot(t, char, color="tab:brown", lw=1.5, label="char/m$_0$")
    ax.plot(t, tar, color="tab:orange", lw=1.5, label="tar/m$_0$")
    ax.plot(t, gas, color="tab:green", lw=1.5, label="syngas/m$_0$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mass fraction")
    ax.legend(loc="center left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_mass_loss(curves, outpath):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = {879: "tab:red", 688: "tab:blue"}
    for tw, curve in curves.items():
        ref = ZUK_OF[tw]
        te_line = ref["Y50"] if ref["Y50"] is not None else ref["paper_te"]
        kind = "OF Y<=0.5" if ref["Y50"] is not None else "paper te(Y_char=1)"
        ax.plot(curve[:, 0], curve[:, 1], color=colors[tw], lw=2,
                label=f"LBM_ax {tw} K")
        ax.axvline(te_line, color=colors[tw], ls=":", lw=1.5)
        ax.annotate(f"{kind} {te_line:.0f} s ({ref['leg']})", xy=(te_line, 0.30),
                    xytext=(te_line + 20, 0.38), color=colors[tw], fontsize=8,
                    arrowprops=dict(arrowstyle="->", color=colors[tw]))
    ax.axhline(0.17, color="gray", ls="--", lw=1)
    ax.axhline(0.27, color="gray", ls="--", lw=1)
    ax.text(610, 0.18, "Park exp char 0.17 (879K)", fontsize=8, color="dimgray")
    ax.text(610, 0.28, "Park exp char 0.27 (688K)", fontsize=8, color="dimgray")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Solid mass fraction $Y(t)=(m_{\mathrm{wood+inter+char}})/m_0$")
    ax.set_title("Macro-TGA mass loss: LBM_ax vs OF/experiment anchors")
    ax.set_xlim(0, 620)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_final_yields(summaries, outpath):
    temps = sorted(PARK)
    pc = np.array([PARK[t][0] for t in temps])
    pt = np.array([PARK[t][1] for t in temps])
    pg = np.array([PARK[t][2] for t in temps])
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.plot(temps, pc, "o-", color="tab:brown", label="Park exp char")
    ax.plot(temps, pt, "s-", color="tab:orange", label="Park exp tar")
    ax.plot(temps, pg, "^-", color="tab:green", label="Park exp gas")
    # 仿真散点水平微偏 (避开实验数据点正上方), 加黑边强调
    for tw, s in summaries.items():
        m0 = s["initial_wood_kg"]
        m = s["final_masses_kg"]
        char = m["char"] / m0
        tar = m["tar"] / m0
        gas = m["syngas"] / m0
        x = tw - 7 if tw == 879 else tw + 7
        ax.plot(x, char, "o", ms=11, mec="k", mfc="tab:brown",
                label=f"LBM_ax {tw} K char")
        ax.plot(x, tar, "s", ms=11, mec="k", mfc="tab:orange",
                label=f"LBM_ax {tw} K tar")
        ax.plot(x, gas, "^", ms=11, mec="k", mfc="tab:green",
                label=f"LBM_ax {tw} K syngas")
    ax.set_xlabel("Furnace temperature (K)")
    ax.set_ylabel("Final mass fraction (of initial wood)")
    ax.set_title("Final yields: LBM_ax (25.4 mm, model-3) vs Park 2010 experiments")
    ax.legend(fontsize=8, ncol=2, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.grid(alpha=0.3)
    fig.tight_layout(rect=[0, 0, 0.78, 1])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def _ax_extent(npz):
    nz = npz["TS_K"].shape[1]
    dx = float(npz["dx"])
    r = npz["r_field"]
    rmax = float(r[-1]) + dx / 2.0
    zmax = nz * dx
    return (0, rmax, 0, zmax)


def plot_fields(twall, snapdir, outpath):
    snaps = sorted(f for f in os.listdir(snapdir) if f.startswith("fields_t") and f.endswith(".npz"))
    fields = ["TS_K", "wood", "char", "tar"]
    cmaps = {"TS_K": "inferno", "wood": "YlGn", "char": "YlOrBr", "tar": "YlOrRd"}
    nrow, ncol = len(snaps), len(fields)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.6 * nrow))
    if nrow == 1:
        axes = axes[None, :]
    for ri, sname in enumerate(snaps):
        npz = np.load(os.path.join(snapdir, sname))
        ext = _ax_extent(npz)
        tag = sname.replace("fields_", "").replace(".npz", "")
        t_phys = float(tag[1:])
        for ci, fld in enumerate(fields):
            ax = axes[ri, ci]
            data = npz[fld]
            vmin, vmax = 0.0, data.max()
            title_suffix = ""
            if fld == "TS_K":
                vmin, vmax = 300.0, float(twall)
            elif fld in ("char", "tar"):
                # char/tar 为 ax 物种场 (sp_S: FIX=密度 kg/m³, 非FIX=分数式,
                # 近轴 r 缩放伪影使非 FIX 峰值虚高) — 色标按 99 分位截断便于显示。
                pos = data[data > 0]
                if pos.size:
                    vmax = float(np.percentile(pos, 99)) or 1.0
                if fld == "tar":
                    title_suffix = " (99% cap)"
            im = ax.imshow(data.T, origin="lower", aspect="equal", extent=ext,
                           cmap=cmaps[fld], vmin=vmin, vmax=vmax)
            ax.set_title(f"{fld} @ t={t_phys:.0f}s{title_suffix}", fontsize=9)
            if ri == nrow - 1:
                ax.set_xlabel("r (m)")
            if ci == 0:
                ax.set_ylabel("z (m)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(f"LBM_ax macro-TGA @ {twall} K — (r, z) plane fields (z: 0→34 mm)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(outpath, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(REPO, "output_zuk_ax"))
    ap.add_argument("--dir-879", dest="dir_879", default=os.path.join(REPO, "output_zuk_ax_879"))
    ap.add_argument("--dir-688", dest="dir_688", default=os.path.join(REPO, "output_zuk_ax_688"))
    args = ap.parse_args()

    os.makedirs(args.root, exist_ok=True)
    cases = {879: args.dir_879, 688: args.dir_688}

    rows_by_t = {}
    curves = {}
    summaries = {}
    metrics = []
    lines = []
    for tw, d in cases.items():
        ts_path = os.path.join(d, "ax_timeseries.csv")
        if not os.path.exists(ts_path):
            print(f"skip {tw}K: no {ts_path}")
            continue
        rows = load_ts(ts_path)
        if not rows:
            print(f"skip {tw}K: empty {ts_path} (run still in progress?)")
            continue
        if not os.path.exists(os.path.join(d, "ax_final.json")):
            print(f"skip {tw}K: no ax_final.json yet (run still in progress?)")
            continue
        rows_by_t[tw] = rows
        curve = solid_y(rows)
        curves[tw] = curve
        summaries[tw] = load_final(d)
        crosses = {k: crossing(curve, k) for k in (0.90, 0.75, 0.50, 0.25)}
        ms, mt = max_slope(curve)
        t800 = t_to_T(curve, 800.0)
        m0 = summaries[tw]["initial_wood_kg"]
        m = summaries[tw]["final_masses_kg"]
        char = m["char"] / m0
        tar = m["tar"] / m0
        gas = m["syngas"] / m0
        total = sum(m.values()) / m0
        ref = ZUK_OF[tw]
        of_rung = {0.90: "Y90", 0.75: "Y75", 0.50: "Y50", 0.25: "Y25"}
        ratios = {k: (crosses[k] / ref[tag]) if (crosses[k] is not None
                                                 and ref[tag] is not None) else None
                  for k, tag in of_rung.items()}
        line = (f"=== {tw} K ===\n"
                f"  终态 char={char:.4f} tar={tar:.4f} syngas={gas:.4f}  (Park 实验 "
                f"char={PARK[tw][0]:.2f} tar={PARK[tw][1]:.2f} gas={PARK[tw][2]:.2f})\n"
                f"  te_90={fmt_t(crosses[0.90])} te_75={fmt_t(crosses[0.75])} "
                f"te_50={fmt_t(crosses[0.50])} te_25={fmt_t(crosses[0.25])}\n"
                f"  max|dY/dt|={ms:.4f}/s @ t={mt:.0f}s; 中心达 800K: "
                f"{fmt_t(t800)}\n"
                f"  时间比 LBM/OF（逐档同判据, {ref['leg']}）: "
                + ", ".join(f"te_{int(k * 100)}={f'{v:.2f}x' if v is not None else '-'}"
                            for k, v in ratios.items()) + "\n"
                f"  (论文 te(Y_char=1)={ref['paper_te']:.0f}s 为图读数, 与上列不同口径"
                + (f"; OF 实跑 char={ref['char']}" if ref['char'] is not None else "")
                + ")\n"
                f"  TS_c 终态={summaries[tw]['TS_center_K']:.1f}K "
                f"TS_s 终态={summaries[tw]['TS_surface_K']:.1f}K u_max={summaries[tw]['u_max']:.4f}\n"
                f"  质量守恒 total/m0={total:.4f} (最终质量/初始 wood)")
        lines.append(line)
        metrics.append({"T_wall": tw, "char_final": char, "tar_final": tar,
                        "gas_final": gas, "park_char": PARK[tw][0],
                        "te_90": crosses[0.90], "te_75": crosses[0.75],
                        "te_50": crosses[0.50], "te_25": crosses[0.25],
                        "max_slope": ms, "slope_t": mt, "t_800K": t800,
                        "of_te90": ref["Y90"], "of_te75": ref["Y75"],
                        "of_te50": ref["Y50"], "of_te25": ref["Y25"],
                        "of_char": ref["char"], "of_paper_te": ref["paper_te"],
                        "ratio_te90": ratios[0.90], "ratio_te75": ratios[0.75],
                        "ratio_te50": ratios[0.50], "ratio_te25": ratios[0.25],
                        "TS_center_final": summaries[tw]["TS_center_K"],
                        "TS_surface_final": summaries[tw]["TS_surface_K"],
                        "total_over_m0": total, "u_max": summaries[tw]["u_max"]})
        # 时间序列图
        plot_timeseries(rows, tw, os.path.join(args.root, f"timeseries_{tw}.png"))
        # 场快照图
        plot_fields(tw, d, os.path.join(args.root, f"fields_{tw}.png"))

    print("\n".join(lines))
    with open(os.path.join(args.root, "summary.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")

    if curves:
        plot_mass_loss(curves, os.path.join(args.root, "mass_loss_Yt.png"))
    if summaries:
        plot_final_yields(summaries, os.path.join(args.root, "final_yields_vs_park.png"))

    if metrics:
        with open(os.path.join(args.root, "metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
            w.writeheader()
            w.writerows(metrics)
    print(f"\nplots -> {args.root}/ (timeseries_*.png, mass_loss_Yt.png, "
          f"final_yields_vs_park.png, fields_*.png)")


if __name__ == "__main__":
    main()
