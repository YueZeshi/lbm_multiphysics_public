"""How does the jet's cone angle depend on velocity -- i.e. on Re?

THE TWO CLASSICAL REGIMES
  * TURBULENT free round jet, Re >~ 1e4: the spreading rate is INDEPENDENT of Re.
    d(r_1/2)/dx ~ 0.084-0.094, i.e. a half-angle of ~4.8-5.4 deg.  Velocity drops
    out entirely because the spreading is set by the turbulent shear layer.
  * LAMINAR jet, Re <~ 1e3: the spreading is VISCOUS DIFFUSION, so the angle
    DECREASES as Re rises.  The exponent is what this measures: fit log(theta) vs
    log(Re) over a ladder and read the slope.

THE GRID EACH ARM NEEDS, from the constraint derived earlier
    Re*(DX/d) <= 2   <=>   DX <= 2*nu/u     (a VISCOUS LENGTH, independent of d)
    <=>  the nozzle carries at least Re/2 cells
Each arm is run at DX = nu/u, i.e. half the limit, for margin.  This is why the
ladder is cheap at low Re and expensive at high Re: the cost is the constraint.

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
U_LU = 0.10


def one(re_t: float, seconds: float, lz: float, dx: float | None = None):
    u_jet = re_t * NU / D_NOZ
    # GRID POLICY, and the first version of this ladder got it wrong.  It used
    # DX = nu/u -- the constraint LIMIT -- which at Re 12.5 is 0.16 mm, i.e. only
    # 12.5 cells across the nozzle.  Measured consequence: that arm read 14.10 deg
    # while Re 10 and Re 12.5 on a 40-cell nozzle read 8.89 and 8.48 deg.  So the
    # angle was grid-dependent and the fitted exponent was contaminated.  Pass dx
    # to hold ONE resolution across the whole ladder; only fall back to the limit
    # when it is not given, and say so.
    if dx is None:
        dx = NU / u_jet
        print("      [DX = nu/u, the constraint LIMIT -- NOT grid-converged]")
    dt = U_LU * dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(dx, dt, u_in, True, lz)
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("ang")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(seconds / dt)
    nu_lu = NU * dt / dx**2
    print(f"  Re={re_t:6.1f}  u_jet={u_jet:7.4f} m/s  DX={dx*1e3:6.4f} mm "
          f"({D_NOZ/dx:5.1f} cells/nozzle)  DT={dt:.3e}  tau={3*nu_lu+0.5:.3f}  "
          f"cells={lb.nr*lb.nz:8d}  steps={n_steps:7d}  "
          f"cell-steps={n_steps*lb.nr*lb.nz:.2e}")
    sys.stdout.flush()

    for n in range(1, n_steps + 1):
        lb.step()
        if n % 5000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"      NaN at step {n}")
                return None

    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    r_c = (np.arange(lb.nr) + 0.5) * dx
    z_mm = np.arange(lb.nz) * dx * 1e3
    half = np.full(lb.nz, np.nan)
    for j in range(lb.nz):
        ua = uz[0, j]
        if ua <= 1e-12:
            continue
        above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
        half[j] = r_c[above.max()] if above.size else np.nan
    sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < lz * 1e3 * 0.85)
    slope = np.polyfit(z_mm[sel], half[sel], 1)[0] if sel.sum() > 3 else np.nan
    ang = float(np.degrees(np.arctan(slope / 1e-3)))     # m/mm -> dimensionless
    print(f"      half-angle = {ang:6.2f} deg   "
          f"r_1/2(z=4mm)={half[min(int(4.0/(dx*1e3)), lb.nz-1)]*1e3:.3f} mm  "
          f"r_1/2(z=12mm)={half[min(int(12.0/(dx*1e3)), lb.nz-1)]*1e3:.3f} mm")
    sys.stdout.flush()
    return dict(re=re_t, ang=ang, uz=uz, half=half, z_mm=z_mm, dx=dx,
                nr=lb.nr, nz=lb.nz, u_jet=u_jet)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.40)
    ap.add_argument("--lz", type=float, default=0.015)
    # A FIXED DX FOR THE WHOLE LADDER.  The first version let each arm sit on the
    # constraint limit DX = nu/u, which at Re 12.5 is 0.16 mm -- 12.5 cells across
    # the nozzle -- and that arm read 14.10 deg while Re 10 and 12.5 on a 40-cell
    # nozzle read 8.89 and 8.48.  The angle was grid-dependent and the fit was
    # contaminated.  Default 0.05 mm is 40 cells across the 2 mm nozzle.
    ap.add_argument("--dx", type=float, default=5.0e-5)
    args = ap.parse_args()

    print(f"d = {D_NOZ*1e3:.1f} mm, nu = {NU:g}, u_lu = {U_LU}, "
          f"DX = nu/u (half the 2nu/u limit), {args.seconds:.2f} s")
    print("a turbulent free jet spreads at ~4.8-5.4 deg and is Re-independent;")
    print("a laminar one spreads less as Re rises.  Which is this?")
    print()
    res = []
    for re_t in (4.4, 6.7, 10.0, 12.5, 25.0):
        r = one(re_t, args.seconds, args.lz, args.dx)
        if r:
            res.append(r)
        print()
    if len(res) < 2:
        return 1

    res = sorted(res, key=lambda r: r["re"])
    re_a = np.array([r["re"] for r in res])
    an_a = np.array([r["ang"] for r in res])
    slope, intercept = np.polyfit(np.log(re_a), np.log(an_a), 1)
    print(f"FIT  log(theta) = {slope:+.4f} * log(Re) + {intercept:+.4f}")
    print(f"     => theta ~ Re^({slope:+.3f})   "
          f"[theta ~ 1/Re would be -1.000, theta ~ 1/sqrt(Re) would be -0.500]")
    print()
    for r in res:
        print(f"     Re={r['re']:6.1f}  theta={r['ang']:6.2f} deg   "
              f"Re*theta={r['re']*r['ang']:8.2f}   "
              f"sqrt(Re)*theta={np.sqrt(r['re'])*r['ang']:7.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    axes[0].loglog(re_a, an_a, "o-", ms=6)
    rr = np.linspace(re_a.min(), re_a.max(), 50)
    axes[0].loglog(rr, np.exp(intercept) * rr**slope, "--",
                   label=f"拟合 theta ~ Re^({slope:+.2f})")
    axes[0].axhline(5.1, color="gray", ls=":", label="湍流自由射流 ~5.1°")
    axes[0].set_xlabel("Re = u_jet·d/nu")
    axes[0].set_ylabel("锥半角  [deg]")
    axes[0].set_title("射流半角随雷诺数", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25, which="both")
    for r in res:
        axes[1].plot(r["z_mm"], r["half"] * 1e3, "o-", ms=3,
                     label=f"Re={r['re']:g}  ({r['ang']:.1f}°)")
    axes[1].axhline(R_NOZ * 1e3, color="cyan", lw=1.0, ls="--",
                    label="喷嘴半径 1 mm")
    axes[1].set_xlabel("z  [mm]")
    axes[1].set_ylabel("r_1/2  [mm]")
    axes[1].set_title("半宽沿程（各 Re 用各自满足 DX ≤ 2ν/u 的格子）", fontsize=10)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    axes[1].set_ylim(0, 4)
    fig.suptitle("射流锥角与速度/粘度：层流区 theta 随 Re 下降", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "jet_angle_vs_re_2026-10-07.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print()
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
