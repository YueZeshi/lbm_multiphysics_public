"""compare_ax_vs_3d.py — 当前代码状态下 LBM_ax vs LBM3D 热解行为对比。

读取 compare_pyrolysis_2d_ax_3d.py 的输出 (ax_timeseries.csv/ax_final.json +
3d_timeseries.csv/3d_final.json), 输出:
  控制台 + <out>/ax_vs_3d_compare.csv  逐时刻对比表 (TS_c, X, 各产率)
  <out>/ax_vs_3d.png                   2x2 对比图 (TS_c, X, char, tar/syngas)
可选 --ax-long 目录: 叠加延长的 ax 轨迹 (虚线), 显示 ax 满转化后与 3D 的收敛。

用法: python scripts/compare_ax_vs_3d.py [--dir DIR] [--ax-long DIR] [--out DIR]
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


def load_ts(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_final(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "output_ax3d_compare"))
    ap.add_argument("--dir", default=os.path.join(REPO, "output_ax3d_compare"))
    ap.add_argument("--ax-long", default=None,
                    help="延长的 ax 运行目录 (如 output_ax3d_compare_ax90), 叠加显示")
    args = ap.parse_args()

    ax_ts = load_ts(os.path.join(args.dir, "ax_timeseries.csv"))
    d3_ts = load_ts(os.path.join(args.dir, "3d_timeseries.csv"))
    ax_fin = load_final(os.path.join(args.dir, "ax_final.json"))
    d3_fin = load_final(os.path.join(args.dir, "3d_final.json"))

    # 对齐时间轴 (两格式 diag 间隔相同, t 应一致)
    t = np.array([float(r["t"]) for r in ax_ts])

    def col(rows, k):
        return np.array([float(r[k]) for r in rows])

    def massfrac(rows, k, m0):
        return col(rows, k) / m0

    ax_m0 = ax_fin["initial_wood_kg"]
    d3_m0 = d3_fin["initial_wood_kg"]

    # 产率 (char/tar/syngas 占初始 wood; 逃逸并入 — 本闭炉工况逃逸≈0)
    fields = {}
    for tag, rows, m0 in (("ax", ax_ts, ax_m0), ("3d", d3_ts, d3_m0)):
        fields[tag] = {
            "TS_c": col(rows, "TS_center"),
            "TS_s": col(rows, "TS_surface"),
            "X": 1.0 - massfrac(rows, "wood", m0),
            "char": massfrac(rows, "char", m0),
            "tar": massfrac(rows, "tar", m0),
            "syngas": massfrac(rows, "syngas", m0),
            "inter": massfrac(rows, "intermediate", m0),
        }

    # 关键时刻对比表
    print(f"{'t(s)':>6} {'ax TS_c':>8} {'3d TS_c':>8} {'Δ':>6} | "
          f"{'ax X':>7} {'3d X':>7} | {'ax char':>8} {'3d char':>8} | "
          f"{'ax tar':>7} {'3d tar':>7} | {'ax gas':>7} {'3d gas':>7}")
    rows_out = []
    for i, ti in enumerate(t):
        if round(float(ti)) % 5 == 0 or i == len(t) - 1:
            dt = fields["3d"]["TS_c"][i] - fields["ax"]["TS_c"][i]
            print(f"{ti:6.1f} {fields['ax']['TS_c'][i]:8.1f} {fields['3d']['TS_c'][i]:8.1f} "
                  f"{dt:+6.1f} | {fields['ax']['X'][i]:7.4f} {fields['3d']['X'][i]:7.4f} | "
                  f"{fields['ax']['char'][i]:8.4f} {fields['3d']['char'][i]:8.4f} | "
                  f"{fields['ax']['tar'][i]:7.4f} {fields['3d']['tar'][i]:7.4f} | "
                  f"{fields['ax']['syngas'][i]:7.4f} {fields['3d']['syngas'][i]:7.4f}")
        rows_out.append({"t": ti, "ax_TS_c": fields["ax"]["TS_c"][i],
                         "3d_TS_c": fields["3d"]["TS_c"][i],
                         "dTS_c": fields["3d"]["TS_c"][i] - fields["ax"]["TS_c"][i],
                         "ax_X": fields["ax"]["X"][i], "3d_X": fields["3d"]["X"][i],
                         "ax_char": fields["ax"]["char"][i], "3d_char": fields["3d"]["char"][i],
                         "ax_tar": fields["ax"]["tar"][i], "3d_tar": fields["3d"]["tar"][i],
                         "ax_syngas": fields["ax"]["syngas"][i], "3d_syngas": fields["3d"]["syngas"][i]})

    # 终态汇总
    print("\n=== 终态 (45 s) ===")
    print(f"{'':>10} {'ax':>10} {'3d':>10} {'3d/ax 或 Δ':>12}")
    for k, lab in (("conversion", "conv"), ("char_mf", "char_mf"),
                   ("TS_center_K", "TS_c(K)"), ("TS_surface_K", "TS_s(K)")):
        a, d = ax_fin[k], d3_fin[k]
        rel = (f"{d/a:.2f}x" if a != 0 and k not in ("TS_center_K", "TS_surface_K")
               else f"{d-a:+.1f}")
        print(f"{lab:>10} {a:10.4f} {d:10.4f} {rel:>12}")
    for sp in ("intermediate", "char", "tar", "syngas"):
        a = ax_fin["final_masses_kg"][sp] / ax_m0
        d = d3_fin["final_masses_kg"][sp] / d3_m0
        print(f"{sp:>10} {a:10.4f} {d:10.4f} {f'{d/a:.2f}x' if a > 1e-9 else 'N/A':>12}")
    print(f"{'u_max':>10} {ax_fin['u_max']:10.2e} {d3_fin['u_max']:10.2e}")
    print(f"{'m0(kg)':>10} {ax_m0:10.2e} {d3_m0:10.2e}")

    with open(os.path.join(args.out, "ax_vs_3d_compare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    # 可选: 延长的 ax 轨迹 (满转化收敛诊断)
    axl = None
    if args.ax_long:
        axl_ts = load_ts(os.path.join(args.ax_long, "ax_timeseries.csv"))
        axl_m0 = load_final(os.path.join(args.ax_long, "ax_final.json"))["initial_wood_kg"]
        axl = {
            "t": np.array([float(r["t"]) for r in axl_ts]),
            "TS_c": col(axl_ts, "TS_center"),
            "X": 1.0 - massfrac(axl_ts, "wood", axl_m0),
            "char": massfrac(axl_ts, "char", axl_m0),
            "tar": massfrac(axl_ts, "tar", axl_m0),
            "syngas": massfrac(axl_ts, "syngas", axl_m0),
            "inter": massfrac(axl_ts, "intermediate", axl_m0),
        }
        axl_fin = load_final(os.path.join(args.ax_long, "ax_final.json"))
        axl_char = axl_fin["final_masses_kg"]["char"] / axl_m0
        axl_gas = axl_fin["final_masses_kg"]["syngas"] / axl_m0
        print(f"\n=== ax 满转化收敛诊断 (ax-long {os.path.basename(args.ax_long)}) ===")
        print(f"  ax(满) char_mf={axl_char:.4f} vs 3D char_mf={d3_fin['char_mf']:.4f} "
              f"(Δ={axl_char-d3_fin['char_mf']:+.4f})")
        print(f"  ax(满) syngas_mf={axl_gas:.4f} vs 3D syngas_mf={d3_fin['final_masses_kg']['syngas']/d3_m0:.4f}")

    # 绘图
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    axs[0, 0].plot(t, fields["ax"]["TS_c"], "b-", lw=1.6, label="ax TS_c")
    axs[0, 0].plot(t, fields["3d"]["TS_c"], "r-", lw=1.6, label="3D TS_c")
    if axl:
        axs[0, 0].plot(axl["t"], axl["TS_c"], "b--", lw=1.2, label="ax long")
    axs[0, 0].axhline(873, color="gray", ls="--", lw=1, label="furnace 873 K")
    axs[0, 0].set_title("Center solid temperature")
    axs[0, 0].set_ylabel("K"); axs[0, 0].legend(fontsize=8); axs[0, 0].grid(alpha=0.3)

    axs[0, 1].plot(t, fields["ax"]["X"], "b-", lw=1.6, label="ax")
    axs[0, 1].plot(t, fields["3d"]["X"], "r-", lw=1.6, label="3D")
    if axl:
        axs[0, 1].plot(axl["t"], axl["X"], "b--", lw=1.2, label="ax long")
    axs[0, 1].set_title("Conversion X(t)")
    axs[0, 1].set_ylabel("X"); axs[0, 1].legend(fontsize=8); axs[0, 1].grid(alpha=0.3)

    axs[1, 0].plot(t, fields["ax"]["char"], "b-", lw=1.6, label="ax char")
    axs[1, 0].plot(t, fields["3d"]["char"], "r-", lw=1.6, label="3D char")
    axs[1, 0].plot(t, fields["ax"]["inter"], "b:", lw=1.3, label="ax inter")
    axs[1, 0].plot(t, fields["3d"]["inter"], "r:", lw=1.3, label="3D inter")
    if axl:
        axs[1, 0].plot(axl["t"], axl["char"], "b--", lw=1.2, label="ax long char")
    axs[1, 0].set_title("char / intermediate mass fraction")
    axs[1, 0].set_xlabel("t (s)"); axs[1, 0].set_ylabel("m/m0")
    axs[1, 0].legend(fontsize=8); axs[1, 0].grid(alpha=0.3)

    axs[1, 1].plot(t, fields["ax"]["syngas"], "b-", lw=1.6, label="ax syngas")
    axs[1, 1].plot(t, fields["3d"]["syngas"], "r-", lw=1.6, label="3D syngas")
    axs[1, 1].plot(t, fields["ax"]["tar"], "b--", lw=1.3, label="ax tar")
    axs[1, 1].plot(t, fields["3d"]["tar"], "r--", lw=1.3, label="3D tar")
    if axl:
        axs[1, 1].plot(axl["t"], axl["syngas"], "b-.", lw=1.2, label="ax long gas")
    axs[1, 1].set_title("syngas / tar mass fraction")
    axs[1, 1].set_xlabel("t (s)"); axs[1, 1].set_ylabel("m/m0")
    axs[1, 1].legend(fontsize=8); axs[1, 1].grid(alpha=0.3)

    fig.suptitle("LBM_ax vs LBM3D — closed furnace R=3 mm sphere, proposed model, 873 K "
                 "(current code)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(args.out, "ax_vs_3d.png"), dpi=150)
    plt.close(fig)
    print(f"\n-> {os.path.join(args.out, 'ax_vs_3d.png')} + ax_vs_3d_compare.csv")


if __name__ == "__main__":
    main()
