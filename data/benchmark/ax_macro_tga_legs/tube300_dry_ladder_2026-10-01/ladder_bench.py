"""Park macro-TGA 温度梯尺对标：LBM(638-879K, 300mm 管新几何) vs OF 双构型 vs 实验。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
REF = os.path.join(_REPO, "data", "reference", "park_macro_tga")
LEVELS = [(633, "638"), (688, None), (736, "736"), (783, "783"),
          (831, "831"), (879, "879")]   # (ref_dir, lbm_tag; 688 用 h300 归档)


def read_csv(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith('"#'):
                continue
            p = line.strip().split(",")
            try:
                rows.append([float(x) for x in p])
            except ValueError:
                pass
    return np.asarray(rows) if rows else np.zeros((0, 0))


def crossing(t, y, level):
    for k in range(1, len(t)):
        if y[k - 1] >= level > y[k]:
            return t[k - 1] + (y[k - 1] - level) / (y[k - 1] - y[k]) * (t[k] - t[k - 1])
    return float("nan")


data = {}
for ref_lvl, tag in LEVELS:
    entry = {}
    for side in ("of3d", "ofax"):
        p = f"{REF}/{ref_lvl}K/{side}/mass_yields.csv"
        try:
            my = read_csv(p)
            entry[side] = {"t": my[:, 0], "ys": my[:, 5], "char": my[:, 8]} if my.size else None
        except FileNotFoundError:
            entry[side] = None
        try:
            tp = read_csv(f"{REF}/{ref_lvl}K/{side}/temperature_probes_1s.csv")
            # col 4 = Ts_solid_center_K (header: time, gas c/m/s, solid c/m/s)
            if entry[side] is not None and tp.size:
                entry[side]["tp_t"], entry[side]["Ts_c"] = tp[:, 0], tp[:, 4]
        except FileNotFoundError:
            pass
    try:
        e = read_csv(f"{REF}/{ref_lvl}K/experiment/massdrop_688K_column.csv")
        entry["exp_t"], entry["exp_y"] = e[:, 0], e[:, 1]
    except FileNotFoundError:
        pass
    if tag is None:
        p = os.path.join(_REPO, "data", "benchmark", "tube300_first_run", "h300_ofdiag", "_tmp_h300_diag.csv")
        d = read_csv(p)
    else:
        p = os.path.join(_HERE, f"diag_{tag}.csv")
        d = read_csv(p)
    if d.size:
        entry["lbm"] = {"t": d[:, 0], "ys": d[:, 1], "char": d[:, 2],
                        "Tsc": d[:, 7] if d.shape[1] > 7 else d[:, 0]}
    data[ref_lvl] = entry

print(f"{'level':>6s} {'src':>6s} {'te90':>8s} {'te75':>8s} {'te50':>8s} {'te25':>8s} {'char@end':>9s}")
ladder = []
for ref_lvl, _ in LEVELS:
    e = data[ref_lvl]
    for src, key in (("lbm", "lbm"), ("of3d", "of3d"), ("ofax", "ofax")):
        s = e.get(key)
        if not s:
            continue
        cr = [crossing(s["t"], s["ys"], lv) for lv in (0.90, 0.75, 0.50, 0.25)]
        print(f"{ref_lvl:6d} {src:>6s} " + " ".join(f"{c:8.1f}" for c in cr)
              + f" {s['char'][-1]:9.4f}")
        if src == "lbm":
            ladder.append((ref_lvl, cr, s["char"][-1]))
    if "exp_t" in e and len(e["exp_t"]):
        cr = [crossing(e["exp_t"], e["exp_y"], lv) for lv in (0.90, 0.75, 0.50, 0.25)]
        print(f"{ref_lvl:6d} {'exp':>6s} " + " ".join(f"{c:8.1f}" for c in cr))
    print()

# 梯尺图
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
cmap = plt.get_cmap("plasma")
lvls = [lv for lv, _ in LEVELS]
for i, (ref_lvl, _) in enumerate(LEVELS):
    e = data[ref_lvl]
    c = cmap(i / 5.0)
    if "lbm" in e:
        axes[0].plot(e["lbm"]["t"], e["lbm"]["ys"], "-", c=c, lw=1.8,
                     label=f"LBM {ref_lvl}+5K")
    if e.get("of3d") is not None:
        axes[0].plot(e["of3d"]["t"], e["of3d"]["ys"], "--", c=c, lw=1.1, alpha=0.8)
    if e.get("ofax") is not None:
        axes[0].plot(e["ofax"]["t"], e["ofax"]["ys"], ":", c=c, lw=1.4, alpha=0.9)
    if "exp_t" in e and len(e["exp_t"]):
        axes[0].plot(e["exp_t"], e["exp_y"], ".", ms=3, c=c, alpha=0.6)
axes[0].set_title("Y_solid: LBM solid / OF dashed / exp dots")
axes[0].set_xlabel("t [s]"); axes[0].set_ylabel("Y_solid"); axes[0].set_xlim(0, 1200)

for i, (ref_lvl, _) in enumerate(LEVELS):
    e = data[ref_lvl]
    c = cmap(i / 5.0)
    if "lbm" in e:
        axes[1].plot(e["lbm"]["t"], e["lbm"]["Tsc"], "-", c=c, lw=1.6,
                     label=f"LBM {ref_lvl}+5K")
    of3d = e.get("of3d") or {}
    if "Ts_c" in of3d:
        axes[1].plot(of3d["tp_t"], of3d["Ts_c"], "--", c=c, lw=1.1)
    axes[1].set_title("Ts center: LBM solid / OF 3-D dashed")
    axes[1].set_xlabel("t [s]"); axes[1].set_ylabel("T [K]"); axes[1].set_xlim(0, 1200)

for i, (lv, cr, ch) in enumerate(ladder):
    c = cmap(i / 5.0)
    ok = [x for x in cr if not np.isnan(x)]
    if ok:
        axes[2].plot([lv] * len(ok), ok, "o", c=c, ms=6)
    axes[2].plot(lv, ch * 100 + 600, "s", c=c, ms=8)
axes[2].set_title("te crossings (o) & char%+600 (sq) vs furnace T")
axes[2].set_xlabel("furnace T [K]"); axes[2].set_ylabel("te [s] / char%+600")
fig.tight_layout()
fig.savefig(os.path.join(_HERE, "ladder_bench.png"), dpi=140)
print("saved ladder_bench.png")
