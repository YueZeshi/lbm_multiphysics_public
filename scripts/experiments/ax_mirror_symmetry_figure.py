"""Draw the z-mirror test: forward arm, mirrored-back reverse arm, and their difference.

Reads `_tmp/mirror/mirror_<mode>.npz` written by `ax_mirror_symmetry.py`.  The mirror of a
velocity field in z is `(u_r, -u_z)` with the index flipped -- the SIGN matters, and getting
it wrong shows the inlet stamp as a 2*u "asymmetry" (that mistake was made and caught once
already, see `compare()` in the runner).

WHAT THE FIGURE HAS TO MAKE VISIBLE
  * the two arms side by side, so a reader can see they are the same field;
  * the DIFFERENCE field, at its own colour scale, because the point of the test is the
    residual -- with the number attached, and with the solid masks' own mismatch, which is
    integer and exact;
  * the profile and the flux at stations, which is where a one-sided BC error accumulates;
  * for the tube arm, the Poiseuille parabola, so the test carries a theory anchor as well.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent.parent
FIGS = ROOT / "tests" / "docs" / "experiments" / "figs"


def load(mode: str) -> dict:
    p = ROOT / "_tmp" / "mirror" / f"mirror_{mode}.npz"
    z = np.load(p)
    d = {k: z[k] for k in z.files}
    for k in ("dx", "dt", "lz", "u_in", "u_lu", "seconds"):
        d[k] = float(d[k])
    d["n_steps"] = int(d["n_steps"])
    d["mask_mismatch"] = int(d["mask_mismatch"])
    d["mode"] = mode
    d["r_mm"] = (np.arange(d["fwd_uz"].shape[0]) + 0.5) * d["dx"] * 1e3
    d["z_mm"] = (np.arange(d["fwd_uz"].shape[1]) + 0.5) * d["dx"] * 1e3
    # the mirror of a vector field in z: flip the index AND negate the axial component
    d["uz_m"] = -d["rev_uz"][:, ::-1]
    d["ur_m"] = d["rev_ur"][:, ::-1]
    d["rho_m"] = d["rev_rho"][:, ::-1]
    d["duz"] = d["uz_m"] - d["fwd_uz"]
    d["drho"] = d["rho_m"] - d["fwd_rho"]
    d["mask_f"] = d["solid_fwd"] > 0.5
    d["mask_m"] = d["solid_rev"][:, ::-1] > 0.5
    d["mask_diff"] = d["mask_f"] != d["mask_m"]
    area = 2.0 * np.pi * (np.arange(d["fwd_uz"].shape[0]) + 0.5) * d["dx"] * d["dx"]
    d["area"] = area
    d["Q_f"] = (d["fwd_uz"] * area[:, None]).sum(axis=0)
    d["Q_m"] = (d["uz_m"] * area[:, None]).sum(axis=0)
    return d


def field_panel(fig, cell, arr, d, title, cmap, symmetric=False, log=False,
                peak_ref=None):
    ax = fig.add_subplot(cell)
    a = np.array(arr, dtype=float)
    lim = {}
    if log:
        m = max(float(np.nanmax(np.abs(a))), 1e-30)
        lim = dict(norm=LogNorm(vmin=max(m * 1e-4, 1e-30), vmax=m))
        title += "（对数）"
    elif symmetric:
        m = float(np.nanmax(np.abs(a))) or 1e-30
        lim = dict(vmin=-m, vmax=m)
    else:
        lim = dict(vmin=float(np.nanmin(a)), vmax=float(np.nanmax(a)))
    ext = [d["z_mm"][0], d["z_mm"][-1], d["r_mm"][0], d["r_mm"][-1]]
    im = ax.imshow(a, origin="lower", extent=ext, aspect="auto", cmap=cmap, **lim)
    ax.contour(d["z_mm"], d["r_mm"], d["mask_f"].astype(float), levels=[0.5],
               colors="0.15", linewidths=0.8)
    if "差" in title and d["mask_diff"].any():
        ys, xs = np.nonzero(d["mask_diff"])
        ax.plot(d["z_mm"][xs], d["r_mm"][ys], "r.", ms=3.0)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("z  [mm]")
    ax.set_ylabel("r  [mm]")
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    return ax


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("tube", "jet", "sink"), required=True)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    d = load(args.mode)
    peak = max(float(np.abs(d["fwd_uz"]).max()), 1e-30)
    r_rel = float(np.abs(d["duz"]).max() / peak)

    fig = plt.figure(figsize=(16.5, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.28)
    field_panel(fig, gs[0, 0], d["fwd_uz"], d,
                "正向：u_z（入口在下端 z=0）" if d["mode"] != "sink"
                else "正向：u_z（大面入口在上端，小孔出口在下端）", "inferno")
    field_panel(fig, gs[0, 1], d["uz_m"], d,
                "反向臂 z 翻转 + 分量取反：u_z", "inferno")
    field_panel(fig, gs[0, 2], d["duz"], d,
                f"差场（对称色标）：max {np.abs(d['duz']).max():.2e} lu\n"
                f"= 峰值的 {r_rel*100:.4f} %", "coolwarm", symmetric=True)

    j1, j2 = int(0.55 * d["fwd_uz"].shape[1]), int(0.85 * d["fwd_uz"].shape[1])
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(d["fwd_uz"][:, j2], d["r_mm"], lw=1.8, label=f"正向 z={d['z_mm'][j2]:.1f} mm")
    ax.plot(d["uz_m"][:, j2], d["r_mm"], "r--", lw=1.3,
            label="反向（已翻转）同站")
    ax.set_xlabel("u_z  [lu]")
    ax.set_ylabel("r  [mm]")
    ax.set_title("同一 z 站的剖面：两臂重合", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    if d["mode"] == "tube":
        # theory anchor: the azimuthal mean of the two stations against the exact parabola
        area = d["area"]
        prof = 0.5 * (d["fwd_uz"][:, j1] + d["fwd_uz"][:, j2])
        A = np.vstack([np.ones_like(d["r_mm"]), d["r_mm"] ** 2]).T
        coef, *_ = np.linalg.lstsq(A, prof, rcond=None)
        u_c, slope = float(coef[0]), float(coef[1])
        R_eff = float(np.sqrt(-u_c / slope)) if slope < 0 else float("nan")
        ax.plot(A @ coef, d["r_mm"], "g:", lw=1.2,
                label=f"抛物线拟合 $u_c(1-(r/R_{{eff}})^2)$\n"
                      f"$u_c$={u_c:.4f} lu  $R_{{eff}}$={R_eff:.3f} mm")
        ax.legend(fontsize=7.5)

    ax = fig.add_subplot(gs[1, 1])
    j_ref = int(0.15 * len(d["z_mm"]))
    # PERCENT DEVIATION, not a ratio: matplotlib parks a "+1" offset label on a ratio curve
    # that hovers at 1, and a reader then cannot tell 1.0006 from 1.6.
    ax.plot(d["z_mm"], (d["Q_f"] / d["Q_f"][j_ref] - 1.0) * 100.0, lw=1.7,
            label="正向 Q(z)/Q(参考站) - 1")
    ax.plot(d["z_mm"], (d["Q_m"] / d["Q_m"][j_ref] - 1.0) * 100.0, "r--", lw=1.3,
            label="反向（已翻转）")
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("z  [mm]")
    ax.set_ylabel("Q(z)/Q(参考站) - 1   [%]")
    ax.set_title("轴向通量沿程（两臂重合；平 = 守恒）" if d["mode"] == "tube"
                 else "轴向通量沿程（两臂重合；沿程上升 = 储存项，见报告）", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    lines = [
        f"模式：{d['mode']}   {d['n_steps']} 步 / {d['seconds']:g} s",
        f"u_in = {d['u_in']:.5f} m/s   u_lu = {d['u_lu']:g}   DX = {d['dx']*1e3:.4f} mm",
        f"网格 {d['fwd_uz'].shape[0]} x {d['fwd_uz'].shape[1]}",
        "",
        f"max|du_z| / 峰值 = {r_rel:.3e}",
        f"max|du_r| = {np.abs(d['ur_m'] - d['fwd_ur']).max():.3e} lu",
        f"max|drho| = {np.abs(d['drho']).max():.3e} lu",
        "",
        f"固壁掩码镜像失配格数 = {d['mask_mismatch']}"
        f"（整数判据，无容差）",
        "",
        "掩码失配处已在差场面板上用红点标出。",
        "",
        "本图由 scripts/experiments/ax_mirror_symmetry_figure.py",
        "从 _tmp/mirror/*.npz 生成，可零重跑复现。",
    ]
    ax.text(0.0, 0.98, "\n".join(lines), va="top", ha="left", fontsize=9.5,
            family=matplotlib.rcParams["font.sans-serif"])

    title = ("轴对称求解器的 z 镜像检验：把整个工况镜像（入口换到 up 面、速度取反"
             + ("、几何 z 反置）" if d["mode"] == "jet" else "）")
             + "，再翻转回来与正向对比")
    fig.suptitle(f"{title}\n差值与峰值之比 {r_rel:.2e}"
                 f"（修复前该比值在步 2 即为 1.9e+00，量级为 O(1)）", fontsize=12)
    fig.subplots_adjust(top=0.86, bottom=0.07, left=0.055, right=0.975)
    FIGS.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else FIGS / f"ax_mirror_{args.mode}_2026-10-08.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  mode {args.mode}: max|duz|/peak {r_rel:.3e}  max|drho| "
          f"{np.abs(d['drho']).max():.3e}  mask mismatches {d['mask_mismatch']}")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
