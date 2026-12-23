"""How fine is fine enough?  Extract the convergence trend from both knobs.

THE DATA SO FAR (Re = 12.5 held fixed, so the physical answer is ONE number)
    fixed u_lu = 0.02, refining DX:  20 cells -> 9.80 deg
                                     40 cells -> 8.39
                                     80 cells -> 7.20
    fixed DX = 0.025 mm, lowering u_lu: 0.02 -> 7.20
                                        0.01 -> 6.56
Both knobs still move and the DX trend is SLOW: the successive differences are 1.41
then 1.19, a ratio of 1.19, i.e. an apparent order p = log(1.19)/log(2) = 0.245.
Extrapolating a p = 0.245 power law gives theta_inf ~ 0.8 deg, which is BELOW the
free round-jet value of 5.7 deg -- impossible, so the power law does not extrapolate
and the trend must flatten somewhere.

THE GAP THIS FILLS
The u_lu direction has only TWO points, which cannot distinguish a line from a curve.
`nu_LU = nu*u_lu/(u*DX)`, so at fixed DX and u, u_lu and nu_LU are the SAME knob and
cannot be varied independently -- which is why the sweep is run at ONE DX with four
u_lu values rather than trying to separate them.

WHY AT DX = 0.05 mm (40 cells) AND NOT THE FINEST
The u_lu effect is largest where the numerical viscosity is largest, i.e. on the
coarser grid, and the coarse grid is 8x cheaper.  The question "does the u_lu trend
flatten, and where does it point" is answered just as well there.

BUDGET: 4 arms, Lz = 12 mm (the angle needs z up to ~10 mm), 0.3 s each.
At DX 0.05 mm that is 300 x 240 cells and 56 000 steps for the slowest arm, ~20 min.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

from jet_inlet_blocking_probe import R_NOZ, R_TUBE, build  # noqa: E402

NU = 1.5e-5
D_NOZ = 2.0 * R_NOZ


def one(re_t: float, dx: float, u_lu: float, seconds: float, lz: float):
    u_jet = re_t * NU / D_NOZ
    dt = u_lu * dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(dx, dt, u_in, True, lz)
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("fine")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(seconds / dt)
    nu_lu = NU * dt / dx**2
    for n in range(1, n_steps + 1):
        lb.step()
        if n % 5000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                return dict(ok=False, why=f"NaN@{n}", u_lu=u_lu, nu_lu=nu_lu)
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
    sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < lz * 1e3 * 0.9)
    slope = np.polyfit(z_mm[sel], half[sel], 1)[0] if sel.sum() > 3 else np.nan
    ang = float(np.degrees(np.arctan(slope / 1e-3)))
    return dict(ok=True, ang=ang, u_lu=u_lu, nu_lu=nu_lu, steps=n_steps,
                cells=lb.nr * lb.nz)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=12.5)
    ap.add_argument("--dx", type=float, default=5.0e-5)
    ap.add_argument("--seconds", type=float, default=0.3)
    ap.add_argument("--lz", type=float, default=0.012)
    args = ap.parse_args()

    print(f"Re={args.re:g} FIXED at DX={args.dx*1e3:.3f} mm "
          f"({D_NOZ/args.dx:.0f} cells/nozzle), Lz={args.lz*1e3:.0f} mm, "
          f"{args.seconds:.2f} s")
    print("  nu_LU = nu*u_lu/(u*DX): u_lu and nu_LU are the SAME knob at fixed DX/u")
    print()
    print(f"  {'u_lu':>7} {'nu_LU':>7} {'tau':>6} {'steps':>7} {'cells':>8} "
          f"{'theta':>7}")
    rows = []
    for u_lu in (0.005, 0.01, 0.02, 0.05, 0.10):
        r = one(args.re, args.dx, u_lu, args.seconds, args.lz)
        if not r["ok"]:
            print(f"  {u_lu:7.3f} {r['nu_lu']:7.4f} {3*r['nu_lu']+0.5:6.3f} "
                  f"{'':>7} {'':>8} {'-':>7}  {r['why']}")
            continue
        print(f"  {u_lu:7.3f} {r['nu_lu']:7.4f} {3*r['nu_lu']+0.5:6.3f} "
              f"{r['steps']:7d} {r['cells']:8d} {r['ang']:7.2f}")
        rows.append(r)
        sys.stdout.flush()
    print()
    if len(rows) >= 3:
        u = np.array([r["u_lu"] for r in rows])
        a = np.array([r["ang"] for r in rows])
        print("  the u_lu trend:")
        for i in range(1, len(rows)):
            print(f"    u_lu {u[i-1]:.3f} -> {u[i]:.3f} : theta "
                  f"{a[i-1]:.2f} -> {a[i]:.2f}   delta {a[i]-a[i-1]:+.3f}")
        # is it flattening as u_lu -> 0?  compare the successive slopes
        slopes = [(a[i] - a[i-1]) / (u[i] - u[i-1]) for i in range(1, len(rows))]
        print("    d(theta)/d(u_lu) at each interval: "
              + "  ".join(f"{s:+.1f}" for s in slopes))
        lin = np.polyfit(u, a, 1)
        print(f"    linear fit: theta = {lin[0]:+.1f}*u_lu + {lin[1]:.2f}  "
              f"-> intercept at u_lu=0 is {lin[1]:.2f} deg")
        quad = np.polyfit(u, a, 2)
        print(f"    quadratic fit intercept at u_lu=0: {quad[2]:.2f} deg")
        print()
        print("  free round jet reference: 5.7 deg")
        print(f"  the two extrapolations bracket the physical value from "
              f"{'above' if min(lin[1], quad[2]) > 5.7 else 'both sides'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
