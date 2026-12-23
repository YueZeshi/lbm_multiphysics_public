# -*- coding: utf-8 -*-
"""One-page picture of the 736 K Park-leg runaway (read-only, forensics).

Panels
  (a) rho map around the porous sphere, with the |u| maximum and the rho maximum marked
  (b) |u| map + velocity vectors (net outward venting through the porous surface)
  (c) equatorial profiles rho(r) / u_r(r): interior pile-up 1.43 vs surface ~1.01
  (d) vmax(t) of the arm from the solver log (0.30 = VELOCITY_LIMIT clamp)

ax vector layout: v[...,0]=u_r, v[...,1]=u_z, v[...,2]=u_theta (identically 0).
"""
import argparse
import json
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def read_progress(log):
    t, vmax, tmax = [], [], []
    pat = re.compile(r"__LBM_PROGRESS__ (\{.*\})")
    for line in open(log, "r", encoding="utf-8", errors="replace"):
        m = pat.search(line)
        if not m:
            continue
        try:
            d = json.loads(m.group(1))
        except Exception:
            continue
        t.append(float(d.get("t", np.nan)))
        vmax.append(float(d.get("vmax", np.nan)))
        tmax.append(float(d.get("tmax", np.nan)))
    return np.array(t), np.array(vmax), np.array(tmax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("log")
    ap.add_argument("--out", default="runs/ax_runaway_picture.png")
    args = ap.parse_args()

    d = np.load(args.ckpt)
    rho = d["rho"].astype(np.float64)
    v = d["v"].astype(np.float64)
    dr = d["drho"].astype(np.float64)
    T = 250.0 + d["TF_S"].astype(np.float64) * 2050.0
    t_ck = float(d["t"])
    dx = 1e-3
    nr, nz = rho.shape
    rmm = (np.arange(nr) + 0.5) * dx * 1e3
    zmm = np.arange(nz) * dx * 1e3
    ur, uz = v[..., 0], v[..., 1]
    spd = np.hypot(ur, uz)
    iM, jM = np.unravel_index(int(np.argmax(spd)), spd.shape)
    iR, jR = np.unravel_index(int(np.argmax(rho)), rho.shape)

    i_hi = int(np.searchsorted(rmm, 26.0))
    j_lo = int(np.searchsorted(zmm, 126.0))
    j_hi = int(np.searchsorted(zmm, 180.0))
    sl = (slice(0, i_hi), slice(j_lo, j_hi))
    rz, zz = rmm[sl[0]], zmm[sl[1]]
    R, Z = np.meshgrid(rz, zz, indexing="ij")

    fig = plt.figure(figsize=(17.5, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0])

    # (a) rho
    ax = fig.add_subplot(gs[0, 0])
    im = ax.pcolormesh(zz, rz, rho[sl], shading="nearest", cmap="viridis")
    ax.add_patch(Circle((150.0, 0.0), 12.7, fill=False, ec="w", lw=1.3, ls="--"))
    ax.plot(zmm[jR], rmm[iR], "o", mfc="none", mec="red", ms=13, mew=1.8)
    ax.plot(zmm[jM], rmm[iM], "x", color="cyan", ms=12, mew=2.4)
    ax.annotate(f"rho_max={rho[iR, jR]:.3f}\n(r={rmm[iR]:.1f}, z={zmm[jR]:.1f}) mm",
                (zmm[jR], rmm[iR]), xytext=(zmm[jR] + 14, rmm[iR] + 7),
                color="red", fontsize=9, arrowprops=dict(arrowstyle="->", color="red", lw=1))
    ax.annotate(f"|u|max={spd[iM, jM]:.3f} LU\n(r={rmm[iM]:.1f}, z={zmm[jM]:.1f}) mm",
                (zmm[jM], rmm[iM]), xytext=(zmm[jM] + 12, rmm[iM] + 14),
                color="cyan", fontsize=9, arrowprops=dict(arrowstyle="->", color="cyan", lw=1))
    ax.set_xlabel("z [mm]"); ax.set_ylabel("r [mm]"); ax.set_aspect("equal")
    ax.set_title(f"(a) rho (lattice density / pressure carrier), t={t_ck:.1f} s")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    # (b) |u| + vectors
    ax = fig.add_subplot(gs[1, 0])
    im = ax.pcolormesh(zz, rz, spd[sl], shading="nearest", cmap="magma")
    step = 3
    X, Y = np.meshgrid(zz[::step], rz[::step], indexing="ij")
    uu = uz[sl][::step, ::step].T
    vv = ur[sl][::step, ::step].T
    mag = np.hypot(uu, vv) + 1e-12
    ax.quiver(X, Y, uu / mag, vv / mag, mag, cmap="cool", scale=38, width=0.003, alpha=0.9)
    ax.add_patch(Circle((150.0, 0.0), 12.7, fill=False, ec="w", lw=1.3, ls="--"))
    ax.set_xlabel("z [mm]"); ax.set_ylabel("r [mm]"); ax.set_aspect("equal")
    ax.set_title("(b) |u| + velocity direction: gas vents OUT through the porous surface")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    # (c) profiles
    ax = fig.add_subplot(gs[0, 1])
    jE = int(round(0.150 / dx))
    jU = int(round(0.156 / dx))
    ax.plot(rmm[:26], rho[:26, jE], "o-", ms=4, color="tab:blue", label=f"rho(z={zmm[jE]:.0f} mm)")
    ax.plot(rmm[:26], rho[:26, jU], "s-", ms=3, color="tab:cyan", label=f"rho(z={zmm[jU]:.0f} mm)")
    ax.axvline(12.7, color="k", ls="--", lw=1, label="sphere surface r=12.7 mm")
    ax.set_xlabel("r [mm]"); ax.set_ylabel("rho")
    ax2 = ax.twinx()
    ax2.plot(rmm[:26], ur[:26, jE], "^-", ms=4, color="tab:orange", label="u_r (z=150 mm)")
    ax2.set_ylabel("u_r [LU]", color="tab:orange")
    ax.set_title("(c) interior pile-up vs surface: no density jump at the surface")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    # (d) vmax(t) from the log
    ax = fig.add_subplot(gs[1, 1])
    t, vm, tm = read_progress(args.log)
    ok = np.isfinite(vm) & (vm > -1e6)
    ax.plot(t[ok], vm[ok], "-", color="tab:red", lw=1.6, label="vmax")
    ax.axhline(0.30, color="k", ls="--", lw=1.2, label="VELOCITY_LIMIT clamp = 0.30")
    ax.axhline(0.10, color="tab:gray", ls=":", lw=1, label="u=0.10 (Ma≈0.17, comfort limit)")
    ax.axvline(t_ck, color="tab:blue", ls=":", lw=1.2, label=f"field snapshot t={t_ck:.0f} s")
    ax.set_xlabel("t [s]"); ax.set_ylabel("vmax [LU]")
    ax.set_title("(d) vmax(t): clamp is reached inside the particle; 0.30 = sentinel")
    ax.set_ylim(0, 0.34); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle("736 K Park macro-TGA leg (DT=5e-3, porousModel=darcy): where the runaway happens")
    fig.savefig(args.out, dpi=120)
    print("wrote", args.out)

    # numbers for the report / answer
    j = int(round(0.150 / dx))
    inside = np.where(d["solid"][:, j] > 0)[0]
    iS = int(inside.max())
    print(f"rho_max {rho.max():.4f} at r={rmm[iR]:.1f} z={zmm[jR]:.1f} mm (solid {d['solid'][iR, jR]:.1f})")
    print(f"|u|max {spd.max():.4f} at r={rmm[iM]:.1f} z={zmm[jM]:.1f} mm (solid {d['solid'][iM, jM]:.1f})")
    print(f"surface: rho_in={rho[iS, j]:.4f} rho_out={rho[iS+1, j]:.4f} "
          f"u_r_in={ur[iS, j]:+.4f} u_r_out={ur[iS+1, j]:+.4f}")
    print(f"drho max {dr.max():.4f} at r={rmm[np.unravel_index(int(np.argmax(dr)), dr.shape)[0]]:.1f} "
          f"z={zmm[np.unravel_index(int(np.argmax(dr)), dr.shape)[1]]:.1f} mm")
    # vent flux at the outlet plane (top)
    u = uz[:, 250]
    r = rmm * 1e-3
    Q = float(np.sum(2 * np.pi * r * u * (dx / 5e-3) * dx))
    print(f"vent flux at z=250 mm: {Q:.3e} m3/s  -> mean u_z {Q/(np.pi*r[-1]**2):.4f} m/s "
          f"= {Q/(np.pi*r[-1]**2)/(dx/5e-3):.3f} LU")


if __name__ == "__main__":
    main()
