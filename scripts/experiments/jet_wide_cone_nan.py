"""Where does the wide-cone run NaN, and is nu_LU the cause?

Three wide-cone arms (Re 4.4 / 6.7 / 10) all NaN'd at step 2000 with nu_LU =
0.909 / 0.597 / 0.400 -- against 0.10 for the Re = 50 arm that ran clean.  Since
    nu_LU = nu * DT / DX^2 = nu * u_lu / (u * DX)
the wide-cone lattices are viscous in LATTICE units by construction: low Re means
low u, which means a large DT for a given u_lu, which means a large nu_LU.

This does two things rather than guessing:
  1. runs until the first non-finite value and reports WHICH FIELD, WHERE, and the
     last finite state -- so the failure is located instead of assumed;
  2. sweeps u_lu at fixed DX, which is the direct lever on nu_LU
     (nu_LU = nu*u_lu/(u*DX)), to find the value that survives.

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


def probe(re_t: float, dx: float, u_lu: float, seconds: float, lz: float):
    u_jet = re_t * NU / D_NOZ
    dt = u_lu * dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(dx, dt, u_in, True, lz)
    cfg["timeControl"]["endTime"] = seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("nan")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    n_steps = int(seconds / dt)
    nu_lu = NU * dt / dx**2
    print(f"  Re={re_t:5.1f} u_lu={u_lu:.3f} DX={dx*1e3:.3f}mm DT={dt:.3e} "
          f"nu_LU={nu_lu:6.3f} tau={3*nu_lu+0.5:5.2f} steps={n_steps}")
    sys.stdout.flush()

    for n in range(1, n_steps + 1):
        lb.step()
        if n % 500:
            continue
        fields = {}
        for name in ("rho", "v"):
            f = getattr(lb, name, None)
            if f is None or not hasattr(f, "to_numpy"):
                continue
            a = np.asarray(f.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(a)):
                bad = ~np.isfinite(a)
                idx = np.argwhere(bad)
                i, j = int(idx[0][0]), int(idx[0][1])
                print(f"      NON-FINITE in lb.{name} at step {n}: "
                      f"{bad.sum()}/{a.size} entries, first at "
                      f"(r={i}->{i*dx*1e3:.2f} mm, z={j}->{j*dx*1e3:.2f} mm)")
                for nm in ("rho", "v"):
                    g = getattr(lb, nm, None)
                    if g is None or not hasattr(g, "to_numpy"):
                        continue
                    b = np.asarray(g.to_numpy(), dtype=np.float64)
                    fin = b[np.isfinite(b)]
                    if fin.size:
                        print(f"        last finite lb.{nm}: min={fin.min():.4e} "
                              f"max={fin.max():.4e}")
                vv = np.asarray(lb.v.to_numpy(), dtype=np.float64)
                fin = vv[np.isfinite(vv)]
                if fin.size:
                    print(f"        |v|max over finite = {np.abs(fin).max():.5f} "
                          f"(clamp is 0.3)")
                return dict(ok=False, step=n, nu_lu=nu_lu)
        # a running magnitude report so growth is visible before the blow-up
        if n % 1000 == 0:
            vv = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            rr = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
            print(f"      step {n:6d}  |v|max={np.abs(vv).max():8.5f}  "
                  f"rho[{rr.min():.4f},{rr.max():.4f}]")
            sys.stdout.flush()
    return dict(ok=True, nu_lu=nu_lu)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=4.4)
    ap.add_argument("--seconds", type=float, default=1.5)
    ap.add_argument("--lz", type=float, default=0.025)
    args = ap.parse_args()

    print("locating the failure, then sweeping u_lu at DX = 0.05 mm")
    print("nu_LU = nu*u_lu/(u*DX): the direct lever")
    print()
    probe(args.re, 5.0e-5, 0.10, 0.6, args.lz)
    print()
    for u_lu in (0.05, 0.02, 0.01):
        r = probe(args.re, 5.0e-5, u_lu, args.seconds, args.lz)
        if r and r["ok"]:
            print(f"      SURVIVED {args.seconds:.2f} s at u_lu={u_lu} "
                  f"(nu_LU={r['nu_lu']:.3f})")
        print()
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
