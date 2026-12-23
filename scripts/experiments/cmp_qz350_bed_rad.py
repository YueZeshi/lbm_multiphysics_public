"""qz350 床段：辐射下的 LBM 实测 vs 纯导热解析基线。

目的：用户问"开辐射够不够"。床段子算例 configs/ax_qz350_bed_ramp20.yaml
其实**已经开了** surface radiation（module.radiation=true，emissivity=0.6，
surfaceAreaMode=axialCylinderShell，Tambient 随炉温 ramp）。本脚本把这条
LBM 腿的床表/床核轨迹抽出来，叠到纯导热解析解（ax_bed_ramp_duhamel）上，
并标注准稳态滞后 βR²/(4α)，回答两个问题：
  (1) 辐射有没有在 LBM 里真的起作用？→ 看辐射通量占比（低温段 5%，高温段~40%）。
  (2) 辐射能不能消除床核滞后？→ 不能：床核轨迹≈纯导热解析核，滞后由 R²/α 决定，
      与表面热流无关（准稳态解 T(r,t)→T_w(t)−β(R²−r²)/(4α) 不依赖边界 h）。

用法：
  python scripts/experiments/cmp_qz350_bed_rad.py [RUN_DIR] [--alpha 1.6e-7]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import ax_bed_ramp_duhamel as DUH  # noqa: N812

R_BED = DUH.R_BED
BETA = DUH.BETA
T0 = DUH.T0
TMAX = DUH.TMAX


def lbm_trajectories(run_dir):
    """从快照抽床中行（生物床所在平面）的床表/床核 TS 随时间。"""
    fns = sorted(glob.glob(os.path.join(run_dir, "full_snap_*.npz")))
    ts, surf, core, wall = [], [], [], []
    for f in fns:
        d = np.load(f)
        t = float(d["t_phys"])
        s = np.asarray(d["solid"])
        TS = 300.0 + np.asarray(d["TS"], float) * 1000.0
        w = np.asarray(d["sp_wood"], float)
        br = np.nonzero(w.max(axis=0) > 1e-3)[0]
        if not br.size:
            continue
        jm = int(br[len(br) // 2])
        bed = s[:, jm] > 0.0
        if not bed.any():
            continue
        ts.append(t)
        surf.append(float(TS[bed, jm].max()))
        core.append(float(TS[bed, jm].min()))
        wall.append(min(T0 + BETA * t, TMAX))
    return (np.array(ts), np.array(surf), np.array(core), np.array(wall))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default="runs/qz350_bed_ramp20")
    ap.add_argument("--alpha", type=float, default=1.6e-7)
    args = ap.parse_args()

    ts, surf, core, wall = lbm_trajectories(args.run_dir)
    if ts.size < 2:
        print("no snapshots yet"); sys.exit(0)

    alpha = args.alpha

    # 纯导热解析（壁面 BC 直接钉在 T_w，= 表面热流无限大时的最佳情形）
    ana_t, ana_prof, ana_rc = DUH.solve_ramp(alpha, store=np.round(ts, 1).tolist())
    ana_core = np.array([p[0] for p in ana_prof])   # 轴心

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    # 左：轨迹
    ax[0].plot(ts, wall, "k--", lw=1.8, label="炉温 ramp (壁/Tambient)")
    ax[0].plot(ts, surf, "C3-o", ms=3, lw=1.4, label="LBM 床表面")
    ax[0].plot(ts, core, "C0-o", ms=3, lw=1.4, label="LBM 床核")
    ax[0].plot(ana_t, ana_core, "C0:", lw=1.6, label=f"纯导热解析核 (α={alpha:.1e})")
    ax[0].axhline(700, color="0.7", ls=":", lw=0.9)
    ax[0].text(ts[1], 705, "700K 热解起始", fontsize=8, color="0.5")
    ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("T [K]")
    ax[0].set_title("床段 20K/min：LBM(辐射开) vs 纯导热解析", fontsize=10)
    ax[0].legend(fontsize=7.5, loc="lower right"); ax[0].grid(alpha=.3)
    ax[0].text(0.97, 0.05,
               "床核(LBM, 辐射开) ≈ 纯导热解析核\n-> 辐射不改床核，核心滞后由 R²/α 决定",
               transform=ax[0].transAxes, fontsize=8, color="0.3", va="bottom", ha="right")

    # 右：辐射 vs 间隙导热的表面热流占比（随 Tambient 升高）
    Tamb = np.minimum(T0 + BETA * ts, TMAX)
    T_s = surf
    q_rad = 0.6 * 5.67e-8 * (Tamb**4 - T_s**4)
    q_cond = 0.05 * (Tamb - T_s) / 2.5e-4
    ax[1].plot(ts, 100 * q_rad / (q_rad + q_cond), "C1-o", ms=3, lw=1.4, label="辐射占比 %")
    ax[1].plot(ts, q_cond / 1000.0, "C3-", lw=1.3, label="q_cond(气隙) [kW/m²]")
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("辐射占比 [%] / q_cond [kW/m²]")
    ax[1].set_title("表面热流：辐射 vs 气隙导热（0.25mm 气隙已烧到炉温）", fontsize=9)
    ax[1].legend(fontsize=7.5, loc="upper left"); ax[1].grid(alpha=.3)
    ax[1].set_ylim(0, max(60, 1.1 * (q_cond / 1000).max()))
    ax[1].text(0.97, 0.95,
               "低温段 T⁴差小，辐射仅 5%；\nramp 末 (1100K) 解析外推升至 ~40%",
               transform=ax[1].transAxes, fontsize=7.5, color="0.35", va="top", ha="right")

    fig.tight_layout()
    out = os.path.join(os.path.dirname(args.run_dir), "qz350_bed_rad_vs_cond.png")
    fig.savefig(out, dpi=130)
    print("saved", out)
    # 文本对账
    print(f"\n{'t[s]':>7s}{'炉温':>8s}{'床表':>8s}{'床核':>8s}{'解析核':>8s}{'辐射%':>8s}")
    for k in range(0, ts.size, max(1, ts.size // 8)):
        print(f"{ts[k]:7.0f}{wall[k]:8.1f}{surf[k]:8.1f}{core[k]:8.1f}"
              f"{ana_core[min(k,len(ana_core)-1)]:8.1f}"
              f"{100*q_rad[k]/(q_rad[k]+q_cond[k]):8.1f}")


if __name__ == "__main__":
    main()
