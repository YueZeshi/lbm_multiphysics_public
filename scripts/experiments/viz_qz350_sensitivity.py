"""qz350 工况灵敏度可视化：多算例终态产率 vs 工况参数 + 时间序列叠加。

读各 run 的 full_snap_*.npz（run_qz350_full.py 的 LBM_QZ_SNAP 产物），
按轴对称体积权重 2*pi*r*dx^2 统计（与 viz_qz350_pyro.py 同口径）：
  · wood/char/intermediate 是 kg/m3 表观密度 → mass = kg
  · tar/syngas 是质量分数 Y → mass = ΣY·V（体积权，无量纲，不能和 kg 相加）

用法：
  python scripts/experiments/viz_qz350_sensitivity.py OUTNAME AXIS run1:param1 run2:param2 ...
    OUTNAME : 输出图基名（如 rate / peak）
    AXIS    : x 轴含义（如 "升温速率 K/min" / "峰值炉温 K"）
    run:param : 每个算例目录 + 它对应的工况参数值（数值）
               （例如 qz350_sens_rate10:10 qz350_sens_rate20:20 qz350_sens_rate40:40）
"""
import os
import re
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

V_REF, V_SCALE = 300.0, 1000.0


def _snaps(run):
    d = os.path.join("runs", run)
    if not os.path.isdir(d):
        raise SystemExit(f"没有目录 {d}")
    out = []
    for f in sorted(os.listdir(d)):
        m = re.match(r"^full_snap_(\d+)\.npz$", f)
        if m:
            out.append((int(m.group(1)), os.path.join(d, f)))
    if not out:
        raise SystemExit(f"{d} 里没有 full_snap_*.npz")
    return out


def _load(path):
    d = np.load(path)
    s = np.asarray(d["solid"], dtype=np.float64)
    nr, nz = s.shape
    dx = 5.0e-4 if nr < 60 else 2.5e-4
    r = (np.arange(nr) + 0.5) * dx
    w = 2.0 * np.pi * r[:, None] * dx * dx
    w = np.broadcast_to(w, (nr, nz))
    sp = {k[3:]: np.asarray(d[k], dtype=np.float64)
          for k in d.files if k.startswith("sp_")}
    return {"t": float(d["t_phys"]), "dx": dx, "solid": s, "w": w,
            "TF": V_REF + np.asarray(d["TF"], float) * V_SCALE,
            "TS": V_REF + np.asarray(d["TS"], float) * V_SCALE, "sp": sp}


def mass(d, name):
    a = d["sp"].get(name)
    return float("nan") if a is None else float((a * d["w"]).sum())


def series(run):
    sn = _snaps(run)
    data = [_load(p) for _, p in sn]
    wood0 = mass(data[0], "wood")
    bed = lambda d: ((d["solid"] > 0) & (d["solid"] < 1))
    out = {
        "run": run, "dx": data[-1]["dx"], "wood0": wood0,
        "t": [d["t"] for d in data],
        "wood_pct": [100 * mass(d, "wood") / max(wood0, 1e-30) for d in data],
        "char_pct": [100 * mass(d, "char") / max(wood0, 1e-30) for d in data],
        "tar": [mass(d, "tar") for d in data],
        "syngas": [mass(d, "syngas") for d in data],
        "bedTSmax": [d["TS"][bed(d)].max() if bed(d).any() else float("nan")
                     for d in data],
    }
    dN = data[-1]
    out["final"] = {"char_pct": out["char_pct"][-1], "tar": out["tar"][-1],
                    "syngas": out["syngas"][-1], "wood_pct": out["wood_pct"][-1],
                    "t": dN["t"]}
    return out


def main():
    if len(sys.argv) < 4:
        raise SystemExit("用法: OUTNAME AXIS run1:param1 run2:param2 ...")
    OUT = sys.argv[1]
    AXIS = sys.argv[2]
    pairs = []
    for tok in sys.argv[3:]:
        run, par = tok.split(":")
        pairs.append((run, float(par)))
    pairs.sort(key=lambda x: x[1])
    runs = [series(r) for r, _ in pairs]
    params = [p for _, p in pairs]

    cols = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9.4))

    # (0,0) 终态 char 产率% vs 工况参数
    ax[0][0].plot(params, [r["final"]["char_pct"] for r in runs], "o-",
                  color="0.35", lw=2, ms=9)
    for p, r in zip(params, runs):
        ax[0][0].annotate(f"{r['final']['char_pct']:.1f}", (p, r["final"]["char_pct"]),
                          textcoords="offset points", xytext=(0, 8), fontsize=8,
                          ha="center")
    ax[0][0].set_xlabel(AXIS)
    ax[0][0].set_ylabel("终态 char 产率 %（归一初始 wood）")
    ax[0][0].grid(alpha=0.25)
    ax[0][0].set_title("终态 char 产率 vs 工况", fontsize=10)

    # (0,1) 终态 tar / syngas ΣY·V vs 工况参数（双轴，syngas 量级可能差很多）
    ax[0][1].plot(params, [r["final"]["tar"] for r in runs], "o-",
                  color="C0", lw=2, ms=8, label="tar ΣY·V")
    ax[0][1].plot(params, [r["final"]["syngas"] for r in runs], "s-",
                  color="C2", lw=2, ms=8, label="syngas ΣY·V")
    ax[0][1].set_xlabel(AXIS)
    ax[0][1].set_ylabel("终态 气相产物 ΣY·V（无量纲）")
    ax[0][1].set_yscale("log")
    ax[0][1].grid(alpha=0.25, which="both")
    ax[0][1].legend(fontsize=8)
    ax[0][1].set_title("终态 气相产物 vs 工况（log）", fontsize=10)

    # (1,0) wood 剩余% vs t 叠加
    for r, c in zip(runs, cols):
        ax[1][0].plot(r["t"], r["wood_pct"], "-", color=c, lw=1.8,
                      label=f"{r['run']} ({r['final']['t']:.0f}s)")
    ax[1][0].set_xlabel("t (s)")
    ax[1][0].set_ylabel("wood 剩余 %")
    ax[1][0].grid(alpha=0.25)
    ax[1][0].legend(fontsize=7, loc="lower left")
    ax[1][0].set_title("wood 转化序列叠加", fontsize=10)

    # (1,1) 床 TS max vs t 叠加
    for r, c in zip(runs, cols):
        ax[1][1].plot(r["t"], r["bedTSmax"], "-", color=c, lw=1.8, label=r["run"])
    ax[1][1].set_xlabel("t (s)")
    ax[1][1].set_ylabel("床 TS max (K)")
    ax[1][1].grid(alpha=0.25)
    ax[1][1].legend(fontsize=7, loc="lower right")
    ax[1][1].set_title("床层最高温 vs t 叠加", fontsize=10)

    fig.suptitle(f"qz350 灵敏度 | {OUT}（{AXIS}）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = f"scripts/experiments/qz350_sens_{OUT}.png"
    fig.savefig(out, dpi=125)
    print(f"saved {out}")

    # 文本汇总
    print(f"\n{'param':>10s}{'DX(mm)':>8s}{'t_end':>9s}{'wood%':>9s}"
          f"{'char%':>9s}{'tar':>12s}{'syngas':>12s}")
    for p, r in zip(params, runs):
        f = r["final"]
        print(f"{p:10.1f}{r['dx']*1e3:8.2f}{f['t']:9.0f}{f['wood_pct']:9.2f}"
              f"{f['char_pct']:9.2f}{f['tar']:12.4e}{f['syngas']:12.4e}")


if __name__ == "__main__":
    main()
