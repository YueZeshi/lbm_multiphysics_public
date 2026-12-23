"""Does the jet SPREAD CONICALLY?  It depends entirely on the Reynolds number.

USER: "a jet should theoretically develop as a cone spreading outward from the
central axis -- it doesn't look like that now.  Run a flow-only test."

They are right, and the reason is a number I did not check: the REYNOLDS NUMBER.
    Re = u_jet * d / nu
My earlier "jet" ran at u_jet = 0.01 m/s through a d = 2 mm nozzle with
nu = 1.5e-5 m^2/s:
    Re = 0.01 * 0.002 / 1.5e-5 = 1.33
That is CREEPING flow.  At Re ~ 1 there is no potential core, no shear-layer
roll-up and no conical spreading -- the "jet" is a diffusing trickle, which is
exactly what the figure showed.  A round free jet needs Re >~ 100 before the
familiar cone appears (spreading half-angle ~5.7 deg, d(delta)/dx ~ 0.09-0.11).

WHAT THIS SCRIPT DOES
Runs the SAME orifice geometry flow-only at a ladder of Reynolds numbers and
measures the spreading directly, rather than eyeballing it:
    Re = u*d/nu, with d = 2 mm and nu = 1.5e-5 fixed
    the jet half-width r_1/2(z) where u_z falls to half its axis value
    the cone half-angle from a fit of r_1/2 over z
A cone shows up as r_1/2 growing roughly linearly with z at a measurable slope.

COST: the jet develops in L/u, so a fast jet needs almost no physical time --
0.75 m/s over a 30 mm domain is 0.04 s.  The binding cost is DT, which is set by
u_lu = u*DT/DX, so the Re ladder is affordable for a FLOW-ONLY test even though
the same jet inside the 3400 s thermal ramp is not.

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
D_NOZ = 2.0 * R_NOZ          # 2 mm
DX = 2.5e-4
U_LU_MAX = 0.10              # keep Ma ~ 0.17


def run_one(re_target: float, seconds: float, lz: float) -> dict | None:
    u_jet = re_target * NU / D_NOZ                 # m/s
    dt = U_LU_MAX * DX / u_jet                     # u_lu = 0.10 at the jet
    area_ratio = (R_NOZ / R_TUBE) ** 2
    u_in = u_jet * area_ratio                      # recipe item 3
    cfg = build(DX, dt, u_in, True, lz)
    cfg["timeControl"]["endTime"] = seconds

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("re")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    n_steps = int(seconds / dt)
    for n in range(1, n_steps + 1):
        lb.step()
        if n % 2000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                return dict(re=re_target, ok=False, why=f"NaN at step {n}")

    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[:, :, 1]
    r_c = (np.arange(lb.nr) + 0.5) * DX
    # jet half-width: outermost r where uz >= half the axis value
    half = np.full(lb.nz, np.nan)
    for j in range(lb.nz):
        ua = uz[0, j]
        if ua <= 0:
            continue
        above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
        half[j] = r_c[above.max()] if above.size else np.nan
    return dict(re=re_target, ok=True, u_jet=u_jet, dt=dt, u_lu=U_LU_MAX,
                n_steps=n_steps, uz=uz, half=half, nr=lb.nr, nz=lb.nz,
                u_in=u_in)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.12)
    ap.add_argument("--lz", type=float, default=0.030)
    args = ap.parse_args()

    res = []
    print(f"orifice d = {D_NOZ*1e3:.1f} mm, DX = {DX*1e3:.2f} mm "
          f"({D_NOZ/DX:.0f} cells), nu = {NU:g}, u_lu(jet) = {U_LU_MAX}")
    print(f"{args.seconds:.3f} s of flow; Lz = {args.lz*1e3:.0f} mm")
    print()
    hdr = (f"{'Re':>6} {'u_jet[m/s]':>11} {'DT[s]':>10} {'steps':>8} "
           f"{'spread deg':>11} {'r_half@20mm':>12}  verdict")
    print(hdr)
    print("-" * len(hdr))
    for re_t in (1.33, 20.0, 100.0, 400.0):
        r = run_one(re_t, args.seconds, args.lz)
        if r is None or not r["ok"]:
            print(f"{re_t:6.1f} {'-':>11} {'-':>10} {'-':>8} {'-':>11} "
                  f"{'-':>12}  FAIL: {(r or {}).get('why')}")
            continue
        half, uz = r["half"], r["uz"]
        z_mm = np.arange(r["nz"]) * DX * 1e3
        ok = np.isfinite(half)
        # fit the half-width over the region past the plate, where a cone would show
        sel = ok & (z_mm > 4.0) & (z_mm < args.lz * 1e3 * 0.8)
        # UNIT FIX: see jet_re50_fine.py -- m per mm, divide by 1e-3.
        slope = np.polyfit(z_mm[sel], half[sel], 1)[0] if sel.sum() > 3 else np.nan
        ang = np.degrees(np.arctan(slope / 1e-3))
        j20 = int(round(20.0 / (DX * 1e3)))
        j20 = min(j20, r["nz"] - 1)
        print(f"{re_t:6.1f} {r['u_jet']:11.4f} {r['dt']:10.2e} "
              f"{r['n_steps']:8d} {ang:11.2f} {half[j20]*1e3:12.3f}  "
              f"{'CONE' if ang > 2.0 else 'no cone (creeping)'}")
        res.append((re_t, r, z_mm, half, ang))
        sys.stdout.flush()

    if not res:
        return 1

    n = len(res)
    fig, axes = plt.subplots(2, n, figsize=(5.0 * n, 8.0), squeeze=False)
    for k, (re_t, r, z_mm, half, ang) in enumerate(res):
        ax = axes[0][k]
        uz = r["uz"]
        umax = float(np.abs(uz).max())
        im = ax.imshow(uz / umax if umax else uz, origin="lower",
                       extent=[0, z_mm[-1], 0, (r["nr"] - 1) * DX * 1e3],
                       aspect="auto", cmap="inferno", vmin=0, vmax=1)
        ax.axhline(R_NOZ * 1e3, color="cyan", lw=1.0, ls="--")
        ax.axvspan(1.0, 3.5, color="none", ec="red", lw=1.2)
        ax.set_title(f"Re = {re_t:g}   u_jet = {r['u_jet']:.3g} m/s", fontsize=10)
        ax.set_xlabel("z  [mm]")
        ax.set_ylabel("r  [mm]")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        ax = axes[1][k]
        ax.plot(z_mm, half * 1e3, "o-", ms=3)
        ax.set_title(f"jet half-width, fitted half-angle {ang:.1f} deg",
                     fontsize=10)
        ax.set_xlabel("z  [mm]")
        ax.set_ylabel("r_1/2  [mm]")
        ax.grid(alpha=0.25)
    fig.suptitle("孔板射流：锥状扩散只在 Re 足够大时出现"
                 "（Re = u_jet·d/nu，d = 2 mm）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "jet_reynolds_ladder_2026-10-07.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print()
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
