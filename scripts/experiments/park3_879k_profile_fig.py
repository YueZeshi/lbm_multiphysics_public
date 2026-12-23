"""Radial-profile figure: park3 879 K, LBM legs vs OpenFOAM, cell by cell.

The integral overlay (`park3_879k_legs_overlay.py`) hides the one thing that
actually drives the conversion-curve gap: *where* the energy lands.  This
figure shows the same cells the reconciliation table prints.

Panels (rows = time, columns = solid temperature / remaining wood fraction):
    t = 20 / 50 / 100 s,  shell-average Ts(r) and Y_wood(r)

Usage
-----
    python scripts/experiments/park3_879k_profile_fig.py --legs ofp ofp_sc
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from park3_879k_of_profile import (  # noqa: E402
    ROOT,
    of_mesh,
    read_lbm,
    read_of_scalar,
)

R_SPHERE = 12.7e-3
STYLE = {
    "ofp": ("tab:red", "-", "ofp (PLIC, band)"),
    "ofp_sc": ("tab:cyan", "-", "ofp_sc (digital sphere)"),
    "ofp_an": ("tab:brown", "-.", "ofp_an (analyticSphere, PLIC)"),
    "ofp500": ("tab:red", "--", "ofp 500 s"),
    "base": ("tab:blue", "-", "base (shipped)"),
}


def shell(r, z, vol, val, w, mask, edges):
    rs = np.hypot(r, z)
    num = np.histogram(rs[mask], edges, weights=(w * val)[mask])[0]
    den = np.histogram(rs[mask], edges, weights=w[mask])[0]
    return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)


def lbm_shell(ckpt, t, dt, dx, field, total=True):
    d = read_lbm(ckpt, t, dt)
    arr = d[field]
    nr, nz = arr.shape
    rl = (np.arange(nr) + 0.5) * dx
    jc = int(round(0.150 / dx))
    band = int(round(0.008 / dx))
    j0, j1 = max(jc - band, 0), min(jc + band, nz)
    zl = (np.arange(j0, j1) + 0.5) * dx - 0.150
    R2 = np.hypot(rl[:, None], zl[None, :])
    sub = slice(j0, j1)
    w = d["rhos"][:, sub] * (2 * np.pi * rl * dx * dx)[:, None]
    msk = (d["rhos"][:, sub] > 1.0) & (R2 < R_SPHERE)
    return R2, w, msk, arr[:, sub]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legs", nargs="+", default=["ofp", "ofp_sc"])
    ap.add_argument("--times", type=float, nargs="+", default=[20.0, 50.0, 100.0])
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--dt", type=float, default=2.5e-3)
    ap.add_argument("--out", default=str(ROOT / "_tmp" / "figs_879"
                                        / "profiles_879k.png"))
    args = ap.parse_args()

    r_of, z_of, vol = of_mesh()
    edges = np.linspace(0.0, R_SPHERE + 0.6e-3, 27)
    rc = 0.5 * (edges[1:] + edges[:-1]) * 1e3

    nrow, ncol = len(args.times), 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(11.0, 3.1 * nrow),
                             sharex=True, squeeze=False)
    for i, t in enumerate(args.times):
        tt = int(round(t))
        poro = read_of_scalar(tt, "porosityF")
        st = poro < 0.99
        ms = read_of_scalar(tt, "rhos") * (1.0 - poro) * vol
        Ts_of = shell(r_of, z_of, vol, read_of_scalar(tt, "Ts"), ms, st, edges)
        Yw_of = shell(r_of, z_of, vol, read_of_scalar(tt, "Ywood"), ms, st, edges)

        ax_t, ax_y = axes[i, 0], axes[i, 1]
        ax_t.plot(rc, Ts_of, "k-", lw=2.4, label="OpenFOAM ax")
        ax_y.plot(rc, Yw_of, "k-", lw=2.4, label="OpenFOAM ax")

        for leg in args.legs:
            ck = ROOT / "runs" / f"ckpt_ax_T879_{leg}"
            if not ck.exists():
                continue
            col, ls, lab = STYLE.get(leg, ("tab:green", ":", leg))
            R2, w, msk, sub = lbm_shell(ck, t, args.dt, args.dx, "T")
            Ts_l = shell(R2, np.zeros_like(R2), None, sub, w, msk, edges)
            ax_t.plot(rc, Ts_l, ls, color=col, lw=1.7, label=lab)
            _, w2, msk2, sub2 = lbm_shell(ck, t, args.dt, args.dx, "wood")
            d = read_lbm(ck, t, args.dt)
            nr, nz = d["T"].shape
            rl = (np.arange(nr) + 0.5) * args.dx
            jc = int(round(0.150 / args.dx))
            band = int(round(0.008 / args.dx))
            j0, j1 = max(jc - band, 0), min(jc + band, nz)
            zl = (np.arange(j0, j1) + 0.5) * args.dx - 0.150
            R2b = np.hypot(rl[:, None], zl[None, :])
            wb = d["rhos"][:, j0:j1] * (2 * np.pi * rl * args.dx * args.dx)[:, None]
            mskb = (d["rhos"][:, j0:j1] > 1.0) & (R2b < R_SPHERE)
            frac = d["wood"][:, j0:j1] / np.maximum(d["rhos"][:, j0:j1], 1e-9)
            Yw_l = shell(R2b, np.zeros_like(R2b), None, frac, wb, mskb, edges)
            ax_y.plot(rc, Yw_l, ls, color=col, lw=1.7, label=lab)

        ax_t.set_title(f"solid temperature, t = {t:g} s", fontsize=10)
        ax_y.set_title(f"remaining wood fraction, t = {t:g} s", fontsize=10)
        ax_t.set_ylabel("T_s [K]")
        ax_y.set_ylabel(r"$Y_{wood}$ [-]")
        for ax in (ax_t, ax_y):
            ax.grid(alpha=0.25)
            ax.set_xlim(0, 13.3)
        ax_t.axvline(12.7, color="0.6", ls="--", lw=0.9)
        ax_y.axvline(12.7, color="0.6", ls="--", lw=0.9)
        ax_t.axhline(879.0, color="0.6", ls=":", lw=0.9)
        if i == 0:
            ax_t.legend(fontsize=7.5, loc="lower right")
            ax_y.legend(fontsize=7.5, loc="lower left")
        ax_t.set_ylim(300, 960)
        ax_y.set_ylim(-0.03, 1.03)
    for ax in axes[-1]:
        ax.set_xlabel("r [mm]   (sphere-radius shell average, equator band)")
    fig.suptitle("park3 ax 879 K — where the energy actually lands  "
                 "(dashed = R = 12.7 mm, dotted = T_furnace = 879 K)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("figure:", out)


if __name__ == "__main__":
    main()
