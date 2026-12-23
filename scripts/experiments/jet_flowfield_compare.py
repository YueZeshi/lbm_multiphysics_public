"""The jet flow field at two resolutions, side by side -- what refinement changes.

WHY A COMPARISON AND NOT A SINGLE FIELD
The whole finding of this line of work is that the measured cone angle is inflated at
coarse resolution: theta0 = 7.99 deg at 40 cells across the nozzle against 5.92 at 80,
with the free round jet at 5.7.  A single field would show a jet; two fields at the
recommended refinement and one step below it show WHAT THE REFINEMENT DOES, which is
the thing that has been under discussion.

WHAT EACH ARM PLOTS
  * u_z, u_r and |v| normalised by their own peak, with the plate, the nozzle radius
    and the MEASURED cone drawn on each, so the cone is checked against the field
    rather than asserted;
  * the radial profile of u_z at several z, so the spreading is read as curves;
  * r_1/2 against z with both the measured cone and the free-jet 5.7 deg reference;
  * Q(z)/Q(0) AND M(z)/M(0), because the velocity flux carries a 1.4 % offset that is
    the density change across the contraction while the MASS flux is flat -- reading
    only Q would look like a defect.

COST, stated: 40 cells = 120 400 cells x 37 499 steps ~ 22 min; 80 cells at Lz 12 mm
= 288 000 cells x 56 250 steps ~ 1.3 h.  Both at u_lu = 0.02, which is the
recommended upper bound (the u_lu-corrected values are 7.99 and 5.92 deg).

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

from jet_inlet_blocking_probe import R_NOZ, R_TUBE, build  # noqa: E402

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                          "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
FIGS = ROOT / "tests" / "docs" / "experiments" / "figs"

NU = 1.5e-5
D_NOZ = 2.0 * R_NOZ
FREE = 5.7


def one(re_t, cells_noz, u_lu, seconds, lz):
    dx = D_NOZ / cells_noz
    u_jet = re_t * NU / D_NOZ
    dt = u_lu * dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(dx, dt, u_in, True, lz)
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger(f"vis{cells_noz}")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(seconds / dt)
    nu_lu = NU * dt / dx**2
    print(f"  {cells_noz:.0f} cells/nozzle  DX={dx*1e3:.4f} mm  DT={dt:.3e}  "
          f"nu_LU={nu_lu:.4f} tau={3*nu_lu+0.5:.3f}  grid {lb.nr}x{lb.nz}  "
          f"steps {n_steps}  cell-steps {n_steps*lb.nr*lb.nz:.2e}")
    sys.stdout.flush()
    for n in range(1, n_steps + 1):
        lb.step()
        if n % 10000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"    NaN at step {n}")
                return None
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    ur = v[:, :, 0]
    mag = np.sqrt(ur**2 + uz**2)
    r_c = (np.arange(lb.nr) + 0.5) * dx
    area = 2.0 * np.pi * r_c * dx
    z_mm = np.arange(lb.nz) * dx * 1e3
    half = np.full(lb.nz, np.nan)
    for j in range(lb.nz):
        ua = uz[0, j]
        if ua <= 1e-12:
            continue
        above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
        half[j] = r_c[above.max()] if above.size else np.nan
    sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < lz * 1e3 * 0.9)
    slope = np.polyfit(z_mm[sel], half[sel], 1)[0] if sel.sum() > 3 else np.nan
    ang = float(np.degrees(np.arctan(slope / 1e-3)))
    Q = (uz * area[:, None]).sum(axis=0)
    M = (rho * uz * area[:, None]).sum(axis=0)
    print(f"    measured theta = {ang:.2f} deg   "
          f"Q(last)/Q(0) = {Q[-1]/Q[0]:.4f}   M(last)/M(0) = {M[-1]/M[0]:.4f}")
    sys.stdout.flush()
    return dict(cells=cells_noz, dx=dx, uz=uz, ur=ur, mag=mag, half=half,
                z_mm=z_mm, r_c=r_c, ang=ang, Q=Q, M=M, nr=lb.nr, nz=lb.nz,
                u_lu=u_lu)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.3)
    ap.add_argument("--lz", type=float, default=0.012)
    ap.add_argument("--re", type=float, default=12.5)
    ap.add_argument("--u-lu", type=float, default=0.02)
    args = ap.parse_args()
    print(f"Re={args.re:g}  u_lu={args.u_lu}  Lz={args.lz*1e3:.0f} mm  "
          f"{args.seconds:.2f} s")
    res = []
    for cells in (40.0, 80.0):
        r = one(args.re, cells, args.u_lu, args.seconds, args.lz)
        if r:
            res.append(r)
        print()
    if not res:
        return 1

    n = len(res)
    fig = plt.figure(figsize=(6.2 * n, 11.0))
    gs = fig.add_gridspec(4, n, height_ratios=[1.0, 1.0, 1.0, 1.15],
                          hspace=0.55, wspace=0.28)
    for k, r in enumerate(res):
        ext = [0, r["z_mm"][-1], 0, (r["nr"] - 1) * r["dx"] * 1e3]
        zz = np.linspace(3.5, r["z_mm"][-1], 40)
        for row, (arr, title, cmap) in enumerate((
            (r["uz"] / max(abs(r["uz"]).max(), 1e-30), "轴向速度 u_z / 峰值",
             "inferno"),
            (r["mag"] / max(r["mag"].max(), 1e-30), "速度大小 |v| / 峰值", "viridis"),
            (r["ur"] / max(abs(r["ur"]).max(), 1e-30), "径向速度 u_r（归一化）",
             "coolwarm"),
        )):
            ax = fig.add_subplot(gs[row, k])
            lim = dict(vmin=float(arr.min()), vmax=float(arr.max()))
            if "径向" in title:
                a = max(abs(lim["vmin"]), abs(lim["vmax"]))
                lim = dict(vmin=-a, vmax=a)
            im = ax.imshow(arr, origin="lower", extent=ext, aspect="auto",
                           cmap=cmap, **lim)
            ax.axhline(R_NOZ * 1e3, color="cyan", lw=1.0, ls="--")
            ax.axvspan(1.0, 3.5, color="none", ec="red", lw=1.2)
            ax.plot(zz, R_NOZ * 1e3 + zz * np.tan(np.radians(r["ang"])),
                    color="lime", lw=1.4, ls="--")
            ax.plot(zz, R_NOZ * 1e3 + zz * np.tan(np.radians(FREE)),
                    color="white", lw=1.1, ls=":")
            ax.set_title(f"{r['cells']:.0f} 格/喷嘴   {title}", fontsize=10)
            ax.set_xlabel("z  [mm]")
            ax.set_ylabel("r  [mm]")
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)

        ax = fig.add_subplot(gs[3, k])
        ax.plot(r["z_mm"], r["half"] * 1e3, "o-", ms=2.2, lw=1.0,
                label="实测 r_1/2")
        ax.plot(zz, R_NOZ * 1e3 + zz * np.tan(np.radians(r["ang"])), "r--", lw=1.3,
                label=f"实测半角 {r['ang']:.2f}°")
        ax.plot(zz, R_NOZ * 1e3 + zz * np.tan(np.radians(FREE)), "g:", lw=1.3,
                label=f"自由射流 {FREE}°")
        ax.axhline(R_NOZ * 1e3, color="cyan", lw=1.0, ls="--",
                   label="喷嘴半径 1 mm")
        ax.set_xlabel("z  [mm]")
        ax.set_ylabel("r_1/2  [mm]")
        ax.set_title(f"半宽与锥角：{r['ang']:.2f}°（自由射流 {FREE}°）\n"
                     f"Q 末值 {r['Q'][-1]/r['Q'][0]:.4f}   "
                     f"M 末值 {r['M'][-1]/r['M'][0]:.4f}", fontsize=9)
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 3.2)

    fig.suptitle(f"孔板射流流场：Re={args.re:g}，u_lu={args.u_lu}，"
                 f"{args.seconds:.2f} s —— 40 格 vs 80 格（推荐档）\n"
                 f"绿虚线 = 实测锥角，白点线 = 自由射流 {FREE}°；"
                 f"Q 与 M 分别是速度通量与质量通量",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "jet_flowfield_40_vs_80_2026-10-08.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
    for r in res:
        print(f"  {r['cells']:.0f} cells: theta {r['ang']:.2f} deg, "
              f"peak uz {r['uz'].max():.5f} lu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
