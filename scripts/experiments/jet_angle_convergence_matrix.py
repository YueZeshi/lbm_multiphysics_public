"""The cone angle needs convergence in BOTH DX and u_lu.  Matrix at fixed Re.

WHY THIS EXISTS -- a retraction in progress
The relation theta ~ 200/Re was fitted over Re 12.5..50 and reported to the user.
It is NOT trustworthy, and the measurements that broke it are:
    Re 12.5  DX 0.16 mm (12.5 cells)  u_lu 0.02  -> 14.10 deg   (NaN'd on re-run)
    Re 12.5  DX 0.05 mm (40 cells)    u_lu 0.02  ->  8.48 deg
    Re 12.5  DX 0.05 mm (40 cells)    u_lu 0.10  -> 11.50 deg
Same Reynolds number, three answers spanning 8.5 to 14.1 deg, and the two knobs
that move it are the NOZZLE RESOLUTION and the LATTICE VELOCITY -- neither of which
was held fixed across the ladder.  So the exponent was fitted through grid- and
u_lu-contaminated points.

WHAT IS MEASURED HERE
Re = 12.5 held fixed; DX and u_lu swept as a small matrix, so the angle's dependence
on each is visible rather than confounded.  A trustworthy angle is one that stops
moving when both are refined.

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

    log = logging.getLogger("cv")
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
                return dict(ok=False, why=f"NaN@{n}", nu_lu=nu_lu,
                            cells=D_NOZ / dx, steps=n_steps)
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
    return dict(ok=True, ang=ang, nu_lu=nu_lu, cells=D_NOZ / dx, steps=n_steps,
                nr=lb.nr, nz=lb.nz)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=12.5)
    ap.add_argument("--seconds", type=float, default=0.4)
    ap.add_argument("--lz", type=float, default=0.020)
    args = ap.parse_args()
    re_t = args.re
    u_jet = re_t * NU / D_NOZ

    print(f"Re={re_t:g} FIXED, u_jet={u_jet:.4f} m/s, {args.seconds:.2f} s, "
          f"Lz={args.lz*1e3:.0f} mm")
    print("the question: does the angle stop moving when DX and u_lu both refine?")
    print()
    hdr = (f"{'DX[mm]':>8} {'cells/noz':>10} {'u_lu':>6} {'nu_LU':>7} "
           f"{'tau':>6} {'steps':>7} {'theta[deg]':>11}  note")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for dx, u_lu in ((5.0e-5, 0.02), (5.0e-5, 0.05), (5.0e-5, 0.10),
                     (1.0e-4, 0.02), (2.5e-5, 0.02), (2.5e-5, 0.01)):
        r = one(re_t, dx, u_lu, args.seconds, args.lz)
        cells = D_NOZ / dx
        nu_lu = NU * (u_lu * dx / u_jet) / dx**2
        if not r["ok"]:
            print(f"{dx*1e3:8.4f} {cells:10.1f} {u_lu:6.3f} {nu_lu:7.3f} "
                  f"{3*nu_lu+0.5:6.2f} {r['steps']:7d} {'-':>11}  {r['why']}")
        else:
            print(f"{dx*1e3:8.4f} {cells:10.1f} {u_lu:6.3f} {r['nu_lu']:7.3f} "
                  f"{3*r['nu_lu']+0.5:6.2f} {r['steps']:7d} {r['ang']:11.2f}  "
                  f"{'nu_LU over the ~0.2 ceiling' if r['nu_lu'] > 0.25 else ''}")
            rows.append((dx, u_lu, r["ang"]))
        sys.stdout.flush()
    print()
    if rows:
        print("  the angle at each setting, grouped by the knob that moved:")
        for dx in sorted({r[0] for r in rows}):
            sub = [(u, a) for d, u, a in rows if d == dx]
            print(f"    DX={dx*1e3:.4f} mm ({D_NOZ/dx:.0f} cells): "
                  + "  ".join(f"u_lu={u:.2f}->{a:.2f}deg" for u, a in sub))
    print()
    print("  Reading it: a trustworthy angle is one that stops moving as BOTH knobs")
    print("  refine.  If it still moves with u_lu at the finest DX, then every angle")
    print("  reported so far -- including theta ~ 200/Re -- is an artefact of an")
    print("  unconverged setting and must be retracted, not adjusted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
