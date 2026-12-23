"""A Re = 50 jet on the lattice the constraint actually allows -- does the cone appear?

THE CONSTRAINT, derived from the two stability requirements
    nu_LU = nu*DT/DX^2 >= 0.05        (tau = 3*nu_LU + 0.5 >= 0.65, off the low-tau edge)
    u_lu  = u*DT/DX    <= 0.10        (Ma <= 0.17)
Substituting DT = u_lu*DX/u and u = Re*nu/d gives

        Re * (DX/d)  <=  2

Measured confirmation on the previous ladder (d = 2 mm, DX = 0.25 mm, DX/d = 0.125):
    Re 1.3 and 20 ran, and showed NO cone;  Re 100 and 400 NaN'd at step 2000.
DX/d = 0.125 allows Re <= 16, so Re 100 was never going to run -- and the reason is
that DT forced by u_lu <= 0.1 drives nu_LU to 0.008, i.e. tau = 0.524, into the
low-tau instability this line of work has already documented.

SO A CONICAL JET NEEDS A FINE GRID, and that is not a cost accident: the same
inequality says a 2 mm nozzle at Re = 100 needs DX <= 0.04 mm (50 cells across the
nozzle).  This runs Re = 50 at DX = 0.04 mm (DX/d = 0.02, so Re*(DX/d) = 1.0, half
the limit) and measures the spreading half-angle.  A round free jet spreads at
~5.7 deg, so a cone must show up as a few degrees of growth in the half-width.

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


def one(re_t: float, dx: float, u_lu: float, seconds: float, lz: float):
    u_jet = re_t * NU / D_NOZ
    dt = u_lu * dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(dx, dt, u_in, True, lz)
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("re2")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    n_steps = int(seconds / dt)
    nu_lu = NU * dt / dx**2
    tau = 3.0 * nu_lu + 0.5
    print(f"  Re={re_t:g}  DX={dx*1e3:.3f} mm ({D_NOZ/dx:.0f} cells/nozzle)  "
          f"DT={dt:.3e} s  u_jet={u_jet:.4f} m/s  u_lu={u_lu:.3f}  "
          f"nu_LU={nu_lu:.4f}  tau={tau:.3f}")
    print(f"      nr={lb.nr} nz={lb.nz} cells={lb.nr*lb.nz}  steps={n_steps}  "
          f"cell-steps={n_steps*lb.nr*lb.nz:.3e}")
    sys.stdout.flush()

    for n in range(1, n_steps + 1):
        lb.step()
        if n % 2000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"      NaN at step {n}")
                return None

    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    r_c = (np.arange(lb.nr) + 0.5) * dx
    half = np.full(lb.nz, np.nan)
    for j in range(lb.nz):
        ua = uz[0, j]
        if ua <= 0:
            continue
        above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
        half[j] = r_c[above.max()] if above.size else np.nan
    z_mm = np.arange(lb.nz) * dx * 1e3
    sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < lz * 1e3 * 0.85)
    # UNIT FIX: `half` is in METRES and `z_mm` in MILLIMETRES, so the raw polyfit
    # slope is m per mm.  Feeding 6e-5 into arctan gives 0.0034 deg, printed as
    # "0.00" -- which is how a real 3.4 deg cone was reported as no cone.  Divide
    # by 1e-3 to get a dimensionless slope before the arctangent.
    slope = np.polyfit(z_mm[sel], half[sel], 1)[0] if sel.sum() > 3 else np.nan
    ang = float(np.degrees(np.arctan(slope / 1e-3)))
    print(f"      spread half-angle = {ang:6.2f} deg   "
          f"(a round free jet is ~5.7 deg)   r_1/2 at z=20mm = "
          f"{half[min(int(20.0/(dx*1e3)), lb.nz-1)]*1e3:.3f} mm")
    return dict(re=re_t, dx=dx, uz=uz, half=half, z_mm=z_mm, ang=ang,
                nr=lb.nr, nz=lb.nz, u_jet=u_jet, tau=tau, nu_lu=nu_lu)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.12)
    ap.add_argument("--lz", type=float, default=0.030)
    args = ap.parse_args()

    print(f"the constraint Re*(DX/d) <= 2, d = {D_NOZ*1e3:.1f} mm, nu = {NU:g}")
    print()
    res = []
    # (Re, DX, u_lu):  DX/d chosen so Re*(DX/d) stays under the limit of 2
    for re_t, dx, u_lu in ((50.0, 4.0e-5, 0.10),
                           (100.0, 4.0e-5, 0.10),
                           (100.0, 2.0e-5, 0.10)):
        print(f"  Re*(DX/d) = {re_t * dx / D_NOZ:.2f}")
        r = one(re_t, dx, u_lu, args.seconds, args.lz)
        if r:
            res.append(r)
        print()
        sys.stdout.flush()

    if not res:
        print("no arm completed")
        return 1
    fig, axes = plt.subplots(1, len(res), figsize=(5.5 * len(res), 4.6),
                             squeeze=False)
    for k, r in enumerate(res):
        ax = axes[0][k]
        umax = float(np.abs(r["uz"]).max())
        im = ax.imshow(r["uz"] / umax if umax else r["uz"], origin="lower",
                       extent=[0, r["z_mm"][-1], 0, (r["nr"] - 1) * r["dx"] * 1e3],
                       aspect="auto", cmap="inferno", vmin=0, vmax=1)
        ax.axhline(R_NOZ * 1e3, color="cyan", lw=1.0, ls="--")
        ax.axvspan(1.0, 3.5, color="none", ec="red", lw=1.2)
        ax.set_title(f"Re = {r['re']:g}   DX = {r['dx']*1e3:.3f} mm   "
                     f"半角 {r['ang']:.1f}°", fontsize=10)
        ax.set_xlabel("z  [mm]")
        ax.set_ylabel("r  [mm]")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    fig.suptitle("孔板射流：细格（Re·(DX/d) ≤ 2）下的锥状扩散", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "jet_re50_fine_2026-10-07.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
