"""Is the axial flux conserved in the ax orifice jet?  Watch it over time.

USER: "the jet feels wrong -- is the flux conserved?  check with a 2D or 3D jet."

THE READING THAT RAISED IT
The ax visualisation reported Q(z)/Q(0) drifting monotonically to 1.0334 -- a 3.3 %
mass imbalance.  For a steady incompressible flow Q(z) must be flat at 1, so this is
either
    (a) a TRANSIENT: the confined jet's recirculation is not established yet, so the
        mass stored in the domain is still changing; or
    (b) a real defect: a source or sink in the ax flow pipeline.
Those separate by RUNNING LONGER and watching, not by argument.

WHY THE INLET FACE IS A VALID REFERENCE HERE
The plate sits at z = 1..3.5 mm, OFFSET downstream of the inlet face, so z = 0 is
free of solid and Q(0) is the real inflow.  (With the plate flush at z = 0 the inlet
BC stamps its velocity into blocked cells and Q(0) stops being the real inflow -- the
measured Q(last)/Q(0) was 1.5874 there, which is why the plate was offset.)
A drift with the plate offset is therefore a genuine imbalance between the inflow and
whatever passes a downstream station.

WHAT IS PLOTTED AND PRINTED
Q(z)/Q(0) at several z, sampled as a function of time, so a transient shows as a
curve that flattens and a defect shows as one that does not.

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=12.5)
    ap.add_argument("--dx", type=float, default=1.0e-4)
    ap.add_argument("--u-lu", type=float, default=0.02)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--lz", type=float, default=0.020)
    ap.add_argument("--sample", type=int, default=20)
    args = ap.parse_args()

    u_jet = args.re * NU / D_NOZ
    dt = args.u_lu * args.dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(args.dx, dt, u_in, True, args.lz)
    cfg["timeControl"]["endTime"] = args.seconds
    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("flux")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    nu_lu = NU * dt / args.dx**2
    n_steps = int(args.seconds / dt)
    print(f"Re={args.re:g}  DX={args.dx*1e3:.3f} mm ({D_NOZ/args.dx:.0f} cells/nozzle)"
          f"  DT={dt:.3e}  u_lu={args.u_lu}  nu_LU={nu_lu:.4f} "
          f"tau={3*nu_lu+0.5:.3f}")
    print(f"  grid {lb.nr}x{lb.nz} = {lb.nr*lb.nz} cells   {n_steps} steps = "
          f"{args.seconds:.2f} s   cell-steps {n_steps*lb.nr*lb.nz:.2e}")
    print(f"  one through-flow = Lz/u_jet = {args.lz/u_jet:.4f} s")
    print()

    r_c = (np.arange(lb.nr) + 0.5) * args.dx
    # the ax ring area is 2*pi*r*dr = 2*pi*r*dx
    area = 2.0 * np.pi * r_c * args.dx
    j_in = min(int(2.2 / (args.dx * 1e3)), lb.nz - 1)
    stations = [0, j_in, min(int(5.0 / (args.dx * 1e3)), lb.nz - 1),
                min(int(10.0 / (args.dx * 1e3)), lb.nz - 1),
                min(int(15.0 / (args.dx * 1e3)), lb.nz - 1), lb.nz - 1]
    stations = sorted(set(stations))
    print(f"  stations z [mm]: "
          f"{' '.join(f'{j*args.dx*1e3:.1f}' for j in stations)}")
    print()
    print(f"  {'t[s]':>6}  " + "  ".join(f"{'Q/Q0@'+str(round(j*args.dx*1e3,1)):>9}"
                                         for j in stations))
    every = max(1, n_steps // args.sample)
    hist = []
    for n in range(1, n_steps + 1):
        lb.step()
        if n % every and n != n_steps:
            continue
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        if not np.all(np.isfinite(v)):
            print(f"  NaN at step {n}")
            return 1
        uz = v[:, :, 1]
        Q = (uz * area[:, None]).sum(axis=0)
        ratios = [Q[j] / Q[0] for j in stations]
        hist.append((n * dt, ratios))
        print(f"  {n*dt:6.3f}  "
              + "  ".join(f"{r:9.5f}" for r in ratios))
        sys.stdout.flush()
    print()
    t_end, r_end = hist[-1]
    spread = max(r_end) - min(r_end)
    print(f"  at t={t_end:.2f} s the ratios span {min(r_end):.5f} .. "
          f"{max(r_end):.5f}  (spread {spread:.5f})")
    # is it still moving?  compare the last two samples
    _, r_prev = hist[-2]
    dmax = max(abs(a - b) for a, b in zip(r_end, r_prev))
    print(f"  change over the last sample = {dmax:.6f}  "
          f"({'STILL MOVING' if dmax > 1e-4 else 'SETTLED'})")
    print()
    print("  Reading it: for a steady incompressible flow every ratio must be 1.")
    print("  A curve that flattens toward 1 is a TRANSIENT (the confined jet's")
    print("  recirculation still filling).  A curve that flattens AWAY from 1, or")
    print("  keeps drifting, is a genuine imbalance between the inflow and the")
    print("  downstream station, i.e. a defect in the flow pipeline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
