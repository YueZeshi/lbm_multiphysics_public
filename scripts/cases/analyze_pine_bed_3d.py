"""analyze_pine_bed_3d.py — 松木堆积层 3D 热解产物分布识别.

输入: run_pine_bed_3d_pyrolysis.py 的输出目录 (timeseries.csv + fields_*.npz + final.json)
输出 (每案例 <out>/analysis/):
  - curves.png        转化率 / 五物种质量 / 探针温度 时序
  - profiles.png      终态轴向柱平均剖面 (tar/syngas/char/TS)
  - maps.png          终态中心 (y,z) 剖面云图 (tar/syngas/char/TS)
  - distribution.json 产物分布量化 (产率/峰值位置/反应前沿)

多案例对比: --compare outA outB outC 额外生成 comparison.png (产率柱状 + 转化曲线).

用法:
    python scripts/analyze_pine_bed_3d.py --out output_pine_bed_A
    python scripts/analyze_pine_bed_3d.py \
        --compare output_pine_bed_A output_pine_bed_B output_pine_bed_C
"""
import argparse
import csv
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPECIES = ["wood", "intermediate", "char", "tar", "syngas"]
YIELDS = ["char", "tar", "syngas"]


def _load_csv(out):
    rows = []
    with open(os.path.join(out, "timeseries.csv")) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def _inside_mask(npz):
    """反应器内域 (solid<0.99): 排除圆柱容器壁."""
    return npz["solid"] < 0.99


def _axial_profile(npz, field, inside):
    """沿 z 的面平均 (仅内域): 返回 (nz,) 与层内格数."""
    w = inside.astype(np.float64)                      # (nx, ny, nz)
    area = w.sum(axis=(0, 1))
    area[area == 0] = 1.0
    return (npz[field] * w).sum(axis=(0, 1)) / area


def _peaks(npz, inside):
    """产物空间分布特征: tar/syngas 面平均峰位 z 与 char 前沿."""
    z = np.arange(npz["wood"].shape[2]) * float(npz["dx"])
    tar_p = _axial_profile(npz, "tar", inside)
    syg_p = _axial_profile(npz, "syngas", inside)
    char_p = _axial_profile(npz, "char", inside)
    wood_p = _axial_profile(npz, "wood", inside)
    return {
        "z_m": z.tolist(),
        "tar_peak_z_m": float(z[np.argmax(tar_p)]),
        "syngas_peak_z_m": float(z[np.argmax(syg_p)]),
        "char_peak_z_m": float(z[np.argmax(char_p)]),
        "wood_front_z_m": float(z[wood_p > 0.5 * wood_p.max()].max())
        if wood_p.max() > 0 else None,
    }


def analyze_one(out):
    final = json.load(open(os.path.join(out, "final.json")))
    ts = _load_csv(out)
    ana = os.path.join(out, "analysis")
    os.makedirs(ana, exist_ok=True)
    m0 = final["initial_wood_kg"]

    # ── 时序曲线 ──
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    t = ts["t"] / 60.0
    ax[0].plot(t, ts["conv"], "k-", lw=2)
    ax[0].set_ylabel("wood conversion")
    for name, c in zip(["tar", "syngas", "char"], ["tab:orange", "tab:green", "tab:brown"]):
        ax[1].plot(t, ts[name] / m0, color=c, lw=1.8, label=name)
    ax[1].set_ylabel("yield / m0_wood")
    ax[1].legend()
    ax[2].plot(t, ts["T_wall"], "r--", label="wall (ramp)")
    ax[2].plot(t, ts["TF_c"], "b-", label="TF bed-center")
    ax[2].plot(t, ts["TS_c"], "k-", label="TS bed-center")
    ax[2].set_ylabel("T [K]")
    ax[2].legend()
    for a in ax:
        a.set_xlabel("t [min]")
        a.grid(alpha=0.3)
    fig.suptitle(os.path.basename(out.rstrip("/\\")))
    fig.tight_layout()
    fig.savefig(os.path.join(ana, "curves.png"), dpi=130)
    plt.close(fig)

    # ── 终态剖面 / 云图 ──
    npz = np.load(os.path.join(out, "fields_tend.npz"))
    inside = _inside_mask(npz)
    peaks = _peaks(npz, inside)

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2), sharey=True)
    z = np.array(peaks["z_m"]) * 1000
    for a, name, c in zip(ax[:3], ["tar", "syngas", "char"],
                          ["tab:orange", "tab:green", "tab:brown"]):
        a.plot(z, _axial_profile(npz, name, inside), color=c, lw=2)
        a.set_title(f"{name} (axial mean)")
    prof_ts = _axial_profile(npz, "TS_K", inside)
    ax[3].plot(z, prof_ts, "k-", lw=2, label="TS")
    ax[3].plot(z, _axial_profile(npz, "TF_K", inside), "b--", lw=1.5, label="TF")
    ax[3].set_title("temperature (axial mean)")
    ax[3].legend()
    for a in ax:
        a.set_xlabel("z [mm]")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("axial-mean value")
    out_name = os.path.basename(out.rstrip('/\\'))
    fig.suptitle(f"{out_name} — end state")
    fig.tight_layout()
    fig.savefig(os.path.join(ana, "profiles.png"), dpi=130)
    plt.close(fig)

    iy = npz["wood"].shape[1] // 2   # 中心 x 平面 → (y, z) 剖面
    panels = [("tar", "viridis"), ("syngas", "viridis"),
              ("char", "magma"), ("TS_K", "inferno")]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for a, (name, cmap) in zip(ax.ravel(), panels):
        sl = npz[name][:, iy, :].T          # (z, y)
        im = a.imshow(sl, origin="lower", aspect="auto", cmap=cmap,
                      extent=[0, sl.shape[1] * npz["dx"] * 1000,
                              0, sl.shape[0] * npz["dx"] * 1000])
        a.set_title(name)
        a.set_xlabel("y [mm]")
        a.set_ylabel("z [mm]")
        fig.colorbar(im, ax=a, shrink=0.85)
    fig.suptitle(f"{out_name} — center-plane (x=cx) end state")
    fig.tight_layout()
    fig.savefig(os.path.join(ana, "maps.png"), dpi=130)
    plt.close(fig)

    distribution = {
        "conversion": final["conversion"],
        "char_mf": final["char_mf"],
        "tar_yield_mf": final["tar_yield_mf"],
        "syngas_yield_mf": final["syngas_yield_mf"],
        "intermediate_mf": final["final_masses_kg"]["intermediate"] / m0,
        "T_wall_end_K": final["T_wall_end_K"],
        "peaks": peaks,
    }
    with open(os.path.join(ana, "distribution.json"), "w") as f:
        json.dump(distribution, f, indent=2)
    return distribution


def compare(outs, ana_path):
    dists = [json.load(open(os.path.join(o, "analysis", "distribution.json")))
             for o in outs]
    labels = [os.path.basename(o.rstrip("/\\")) for o in outs]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(YIELDS))
    w = 0.8 / len(outs)
    for i, (d, lab) in enumerate(zip(dists, labels)):
        ax[0].bar(x + i * w, [d[f"{n}_mf"] for n in YIELDS], w, label=lab)
        ts = _load_csv(outs[i])
        ax[1].plot(ts["t"] / 60, ts["conv"], lw=2, label=lab)
    ax[0].set_xticks(x + w * (len(outs) - 1) / 2)
    ax[0].set_xticklabels(YIELDS)
    ax[0].set_ylabel("yield / m0_wood")
    ax[0].legend()
    ax[1].set_xlabel("t [min]")
    ax[1].set_ylabel("wood conversion")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.suptitle("product distribution comparison (10 K/min)")
    fig.tight_layout()
    fig.savefig(ana_path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs="+", default=None)
    args = ap.parse_args()
    if args.out:
        d = analyze_one(args.out)
        print(json.dumps({k: v for k, v in d.items() if k != "peaks"}, indent=2))
    if args.compare:
        cmp_png = os.path.join(os.path.dirname(args.compare[0].rstrip("/\\")),
                               "analysis_comparison.png")
        compare(args.compare, cmp_png)
        rows = {os.path.basename(o.rstrip("/\\")): json.load(
            open(os.path.join(o, "analysis", "distribution.json")))
            for o in args.compare}
        with open(cmp_png.replace(".png", ".json"), "w") as f:
            json.dump(rows, f, indent=2)
        print(f"comparison -> {cmp_png}")


if __name__ == "__main__":
    main()
