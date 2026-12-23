"""分析 scripts/compare_pyrolysis_2d_ax_3d.py 的输出: 三格式对比表 + 图。

用法: python scripts/analyze_pyrolysis_compare.py [OUT_DIR]
"""
import csv
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "output_cfg_compare")

FMTS = ["2d", "ax", "3d"]


def load_ts(fmt):
    path = os.path.join(OUT, f"{fmt}_timeseries.csv")
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def main():
    data = {}
    for fmt in FMTS:
        ts = load_ts(fmt)
        if not ts:
            print(f"[{fmt}] no data yet — skipped")
            continue
        with open(os.path.join(OUT, f"{fmt}_final.json")) as f:
            fin = json.load(f)
        data[fmt] = {"ts": ts, "final": fin}
        print(f"[{fmt}] rows={len(ts)} final: conv={fin['conversion']:.4f} "
              f"char_mf={fin['char_mf']:.4f} TS_c={fin['TS_center_K']:.1f}K "
              f"TS_s={fin['TS_surface_K']:.1f}K u_max={fin['u_max']:.2e}")

    avail = list(data.keys())
    if not avail:
        print("no data")
        return

    # 对齐时间网格 (取交集)
    t_all = sorted(set().union(*(set(d["ts"][i]["t"] for i in range(len(d["ts"])))
                                 for d in data.values())))
    print("\n=== 三格式对比 (时间对齐, 最近邻) ===")
    print(f"{'t(s)':>6} {'2d conv':>9} {'ax conv':>9} {'3d conv':>9} "
          f"{'2d char':>9} {'ax char':>9} {'3d char':>9} "
          f"{'2d TSc':>7} {'ax TSc':>7} {'3d TSc':>7}")

    def interp(fmt, key, t):
        if fmt not in data:
            return float("nan")
        ts = data[fmt]["ts"]
        arr = np.array([r[key] for r in ts])
        tt = np.array([r["t"] for r in ts])
        return float(np.interp(t, tt, arr))

    for t in [1.0, 3.0, 6.0, 10.0, 15.0, 20.0, 30.0, 40.0, 45.0]:
        if t > max(t_all):
            continue
        row = [f"{t:6.1f}"]
        for key in ["conversion", "char_mf"]:
            for fmt in FMTS:
                row.append(f"{interp(fmt, key, t):9.4f}")
        for fmt in FMTS:
            row.append(f"{interp(fmt, 'TS_center', t):7.1f}")
        print(" ".join(row))

    # 关键结论: ax vs 3d (球) 与 2d vs 球 的差异
    t_end = max(t_all)
    print(f"\n=== 终态差异 (t={t_end:.0f}s) ===")
    for f in FMTS:
        if f in data:
            fin = data[f]["final"]
            print(f"  {f}: conv={fin['conversion']:.4f} char_mf={fin['char_mf']:.4f} "
                  f"TS_c={fin['TS_center_K']:.1f}K u_max={fin['u_max']:.2e}")

    # 保存合并 CSV 供绘图
    out_csv = os.path.join(OUT, "compare_merged.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"{fmt}_{k}" for fmt in FMTS
                            for k in ("conv", "char_mf", "TS_center", "TS_surface")])
        for t in t_all:
            row = [t]
            for fmt in FMTS:
                for key in ("conversion", "char_mf", "TS_center", "TS_surface"):
                    row.append(interp(fmt, key, t))
            w.writerow(row)
    print(f"\n合并时间序列 -> {out_csv}")

    # 简单绘图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available — skipping plots")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    colors = {"2d": "tab:blue", "ax": "tab:red", "3d": "tab:green"}
    for ax, key, ylab, title in [
        (axes[0], "TS_center", "T (K)", "颗粒中心固相温度"),
        (axes[1], "TS_surface", "T (K)", "颗粒表面固相温度"),
        (axes[2], "conversion", "1 - wood/wood0", "wood 转化率"),
    ]:
        for fmt in FMTS:
            ts = data[fmt]["ts"]
            ax.plot([r["t"] for r in ts], [r[key] for r in ts],
                    color=colors[fmt], label=fmt)
        ax.set_xlabel("t (s)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig_path = os.path.join(OUT, "compare_pyrolysis.png")
    fig.savefig(fig_path, dpi=130)
    print(f"图 -> {fig_path}")


if __name__ == "__main__":
    main()
