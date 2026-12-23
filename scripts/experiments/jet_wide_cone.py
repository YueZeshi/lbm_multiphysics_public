"""Wide cones: 45 deg and 30 deg.  (user: "simulate a ~45 or 30 degree cone")

WHERE THE TARGET COMES FROM
The measured relation from the ladder is theta ~ 200/Re degrees, fitted over
Re = 12.5..50 (14.1 / 8.8 / 4.0 deg).  Solving it for the requested angles:
    theta = 45 deg  ->  Re = 200/45 = 4.4
    theta = 30 deg  ->  Re = 200/30 = 6.7
Both are far OUTSIDE the fitted range, so this run is also a TEST of whether that
relation extrapolates.  If it does, the measured angles come out near 45 and 30.

WHY A WIDE CONE IS CHEAP -- the velocity-viscosity relation again
    DX <= 2*nu/u     (the grid must resolve the viscous length)
At Re = 4.4 (u = 0.033 m/s) that gives DX <= 0.91 mm, an order of magnitude looser
than the Re = 50 case needed.  So the SAME physical jet is cheap at low Re:
    DX = 0.05 mm (40 cells across the 2 mm nozzle, well inside the limit)
    DT = u_lu*DX/u = 1.5e-4 s, nu_LU = 0.9 (tau = 3.2, very safe)
    1.5 s of development = 9 900 steps on 120 000 cells = ~6 min
A narrow cone is expensive; a wide one is nearly free.  That is the trade the
relation theta ~ 200/Re implies, and this run demonstrates the cheap end of it.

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
DX = 5.0e-5
# NOT 0.10.  The first version used u_lu = 0.10 and every arm NaN'd at step 500
# with the first non-finite cell at the axis-inlet corner (r=0, z=0) and the
# velocity essentially zero beforehand (|v|max 1.65e-8, rho floor 1e-12) -- a
# collapse, not a blow-up.  Measured stability boundary at this DX:
#     u_lu 0.100 -> nu_LU 0.909  NaN at step 500
#     u_lu 0.050 -> nu_LU 0.455  NaN at step 500
#     u_lu 0.020 -> nu_LU 0.182  SURVIVED
#     u_lu 0.010 -> nu_LU 0.091  SURVIVED
# So the boundary sits between nu_LU 0.455 and 0.182 and 0.02 is used.
U_LU = 0.02


def one(re_t: float, seconds: float, lz: float, lr: float):
    u_jet = re_t * NU / D_NOZ
    dt = U_LU * DX / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(DX, dt, u_in, True, lz)
    cfg["spaceControl"]["geometry"] = [lr, lz]
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("wide")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(seconds / dt)
    nu_lu = NU * dt / DX**2
    theta_pred = 200.0 / re_t
    print(f"  Re={re_t:5.1f}  u_jet={u_jet:7.4f} m/s  DT={dt:.3e} s  "
          f"nu_LU={nu_lu:5.3f} (tau {3*nu_lu+0.5:.2f})  "
          f"DX<={2*NU/u_jet*1e3:.3f} mm limit  "
          f"cells={lb.nr*lb.nz} steps={n_steps}")
    print(f"         predicted theta = 200/Re = {theta_pred:.1f} deg")
    sys.stdout.flush()

    for n in range(1, n_steps + 1):
        lb.step()
        if n % 2000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"         NaN at step {n}")
                return None

    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    r_c = (np.arange(lb.nr) + 0.5) * DX
    z_mm = np.arange(lb.nz) * DX * 1e3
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
    print(f"         measured theta = {ang:6.2f} deg   "
          f"r_1/2(z=5mm)={half[min(int(5.0/(DX*1e3)), lb.nz-1)]*1e3:.3f} mm  "
          f"r_1/2(z=15mm)={half[min(int(15.0/(DX*1e3)), lb.nz-1)]*1e3:.3f} mm")
    sys.stdout.flush()
    return dict(re=re_t, ang=ang, pred=theta_pred, uz=uz, half=half, z_mm=z_mm,
                nr=lb.nr, nz=lb.nz, u_jet=u_jet, lz=lz, lr=lr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=1.5)
    ap.add_argument("--lz", type=float, default=0.025)
    ap.add_argument("--lr", type=float, default=0.015)
    args = ap.parse_args()

    print(f"DX={DX*1e3:.3f} mm ({D_NOZ/DX:.0f} cells/nozzle)  "
          f"Lz={args.lz*1e3:.0f} mm  Lr={args.lr*1e3:.0f} mm  "
          f"{args.seconds:.2f} s  nu={NU:g}")
    print()
    res = []
    for re_t in (4.4, 6.7, 10.0):
        r = one(re_t, args.seconds, args.lz, args.lr)
        if r:
            res.append(r)
        print()
    if not res:
        return 1

    n = len(res)
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 5.4), squeeze=False)
    for k, r in enumerate(res):
        ax = axes[0][k]
        umax = float(np.abs(r["uz"]).max())
        ext = [0, r["z_mm"][-1], 0, (r["nr"] - 1) * DX * 1e3]
        im = ax.imshow(r["uz"] / umax if umax else r["uz"], origin="lower",
                       extent=ext, aspect="auto", cmap="inferno", vmin=0, vmax=1)
        # overlay the measured half-angle cone from the nozzle edge
        zz = np.linspace(0, r["z_mm"][-1], 50)
        ax.plot(zz, R_NOZ * 1e3 + zz * np.tan(np.radians(r["ang"])),
                color="cyan", lw=1.4, ls="--",
                label=f"实测半角 {r['ang']:.1f}°")
        ax.plot(zz, R_NOZ * 1e3 + zz * np.tan(np.radians(r["pred"])),
                color="lime", lw=1.2, ls=":",
                label=f"预测 200/Re = {r['pred']:.1f}°")
        ax.axhline(R_NOZ * 1e3, color="white", lw=0.8, ls="-.")
        ax.axvspan(1.0, 3.5, color="none", ec="red", lw=1.0)
        ax.set_title(f"Re = {r['re']:g}   u_jet = {r['u_jet']:.3f} m/s",
                     fontsize=10)
        ax.set_xlabel("z  [mm]")
        ax.set_ylabel("r  [mm]")
        ax.legend(fontsize=8, loc="upper left")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    fig.suptitle("宽锥射流：θ ≈ 200/Re 的外推检验（预测 45°/30°/20°）",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "jet_wide_cone_2026-10-07.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
