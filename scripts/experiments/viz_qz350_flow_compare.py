"""两张算例的流场/温度场对比图（固定同一色标，凸显差异）。
读 runs/<RUN>/full_snap_*.npz，取最接近目标时刻的那一帧，四联：
  vmag(算例1) | vmag(算例2)   —— 同一 vmax（取两者全局最大值），看默认车道轴行过冲 vs darcy-high
  TS(算例1)   | TS(算例2)     —— 同一 300..1150K，看温度场是否被流场失真影响

用法:
  python scripts/experiments/viz_qz350_flow_compare.py RUN1 RUN2 TIME [OUT.png]
"""
import os
import re
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
           "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_fp):
        try:
            fm.fontManager.addfont(_fp)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

V_REF, V_SCALE = 300.0, 1000.0


def _snaps(run):
    d = os.path.join("runs", run)
    out = []
    for f in sorted(os.listdir(d)):
        m = re.match(r"^full_snap_(\d+)\.npz$", f)
        if m:
            out.append((int(m.group(1)), os.path.join(d, f)))
    if not out:
        raise SystemExit(f"没有目录 {d}")
    return out


def _load(path):
    d = np.load(path)
    s = np.asarray(d["solid"], dtype=np.float64)
    nr, nz = s.shape
    dx = 5.0e-4 if nr < 60 else 2.5e-4
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    return {"t": float(d["t_phys"]), "r": r, "z": z,
            "TF": V_REF + np.asarray(d["TF"], float) * V_SCALE,
            "TS": V_REF + np.asarray(d["TS"], float) * V_SCALE,
            "vmag": np.asarray(d["vmag"], float)}


def _nearest(snaps, target):
    best, bi = None, 0
    for i, (_, p) in enumerate(snaps):
        t = float(np.load(p)["t_phys"])
        if best is None or abs(t - target) < abs(best - target):
            best, bi = t, i
    return bi, best


def main():
    if len(sys.argv) < 4:
        raise SystemExit("用法: RUN1 RUN2 TIME [OUT.png]")
    run1, run2, target = sys.argv[1], sys.argv[2], float(sys.argv[3])
    out = (sys.argv[4] if len(sys.argv) > 4
           else f"scripts/experiments/qz350_flow_cmp_{run1}_vs_{run2}.png")

    s1, s2 = _snaps(run1), _snaps(run2)
    i1, t1 = _nearest(s1, target)
    i2, t2 = _nearest(s2, target)
    f1 = _load(s1[i1][1])
    f2 = _load(s2[i2][1])

    vmag_vmax = max(f1["vmag"].max(), f2["vmag"].max())
    ext1 = [f1["z"][0], f1["z"][-1], f1["r"][0], f1["r"][-1]]
    ext2 = [f2["z"][0], f2["z"][-1], f2["r"][0], f2["r"][-1]]

    fig, ax = plt.subplots(2, 2, figsize=(11, 7.2))
    im0 = ax[0][0].imshow(f1["vmag"], origin="lower", extent=ext1,
                          vmin=0, vmax=vmag_vmax, cmap="viridis")
    ax[0][0].set_title(f"vmag | {run1}  t={t1:.0f}s  (max={f1['vmag'].max():.4g})",
                       fontsize=9)
    ax[0][0].set_xlabel("z (m)"); ax[0][0].set_ylabel("r (m)")
    fig.colorbar(im0, ax=ax[0][0], fraction=0.046, pad=0.04)
    im1 = ax[0][1].imshow(f2["vmag"], origin="lower", extent=ext2,
                          vmin=0, vmax=vmag_vmax, cmap="viridis")
    ax[0][1].set_title(f"vmag | {run2}  t={t2:.0f}s  (max={f2['vmag'].max():.4g})",
                       fontsize=9)
    ax[0][1].set_xlabel("z (m)")
    fig.colorbar(im1, ax=ax[0][1], fraction=0.046, pad=0.04)

    im2 = ax[1][0].imshow(f1["TS"], origin="lower", extent=ext1,
                          vmin=300, vmax=1150, cmap="inferno")
    ax[1][0].set_title(f"TS | {run1}  t={t1:.0f}s", fontsize=9)
    ax[1][0].set_xlabel("z (m)"); ax[1][0].set_ylabel("r (m)")
    fig.colorbar(im2, ax=ax[1][0], fraction=0.046, pad=0.04)
    im3 = ax[1][1].imshow(f2["TS"], origin="lower", extent=ext2,
                          vmin=300, vmax=1150, cmap="inferno")
    ax[1][1].set_title(f"TS | {run2}  t={t2:.0f}s", fontsize=9)
    ax[1][1].set_xlabel("z (m)")
    fig.colorbar(im3, ax=ax[1][1], fraction=0.046, pad=0.04)

    fig.suptitle(f"流场/温度场对比（同一色标）| 目标 t={target:.0f}s  "
                 f"vmag 共用色标={vmag_vmax:.4g} m/s", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=110)
    print(f"saved {out}  (vmag 共用色标={vmag_vmax:.4g}, "
          f"左max={f1['vmag'].max():.4g}, 右max={f2['vmag'].max():.4g})")


if __name__ == "__main__":
    main()
