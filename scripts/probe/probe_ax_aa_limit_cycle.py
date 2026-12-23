"""Is the strict single-buffer AA steady state a 2-step (even/odd) limit cycle?

Motivation: ``test_guo2009_aa_single_buffer_convergence.py`` fails its
``min(orders) > 1.6`` criterion at tau=0.75 while the same fixture in AB mode
converges at order ~1.9.  Removing the best *multiplicative* amplitude from the
AA profile leaves a residual that does converge at order ~1.9, i.e. the
shortfall is a resolution-independent amplitude offset of order 0.8 % of the
driven profile.

The AA single-buffer scheme alternates two phases (local reverse / neighbour
scatter) and the test samples ``v_raw`` at the final step only.  This probe
records several consecutive steps of the converged state, so a persistent
period-2 limit cycle shows up directly as an alternating amplitude while AB
stays stationary.  It prints, per step, the best-fit amplitude and the cellwise
change between consecutive samples (both in % of the peak velocity), plus the
amplitude of the 2-step parity average.

Run:  python scripts/probe_ax_aa_limit_cycle.py [--nr 12,16] [--taus 0.75,1.25]
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

import taichi as ti  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NZT = 8


def build(nr, tau, streaming):
    s = LBM2DAxialSolver(
        Lx=float(nr - 1), Ly=float(NZT), nz=NZT, dx=1.0, dt=1.0,
        streaming_model=streaming, collision_model=COLLISION_MODEL.BGK,
        single_buffer_aa=(streaming == STREAMING_MODEL.AA),
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = tau / 3
    s.ext_f[None] = ti.Vector([0.0, 2e-4 / nr**2, 0.0])
    s.rho.fill(1)
    s.v.fill(0)
    s.v_raw.fill(0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nr", default="12,16")
    ap.add_argument("--taus", default="0.75,1.25")
    ap.add_argument("--extra", type=int, default=6, help="consecutive steps to sample")
    args = ap.parse_args()

    ti.init(arch=ti.cpu)
    nrs = [int(v) for v in args.nr.split(",")]
    taus = [float(v) for v in args.taus.split(",")]

    for nr in nrs:
        r = np.arange(nr, dtype=float) + 0.5
        for tau in taus:
            exact = 2e-4 / nr**2 * nr**2 / (4 * (tau / 3)) * (1 - (r / nr) ** 2)
            peak = float(exact.max())
            print(f"\n=== nr={nr} tau={tau} (peak U = {peak:.6e}) ===")
            for streaming in (STREAMING_MODEL.AB, STREAMING_MODEL.AA):
                s = build(nr, tau, streaming)
                for _ in range(60 * nr * nr):
                    s.step()
                profs = []
                for k in range(args.extra):
                    s.step()
                    profs.append(s.v_raw.to_numpy()[:, 1:-1, 1].mean(1))
                profs = np.asarray(profs)
                amps = [float(np.sum(r * p * exact) / np.sum(r * exact**2)) for p in profs]
                print(f"  {streaming.name:>2}: amplitude per consecutive step (x1e3 of peak):")
                print("      " + " ".join(f"{(a - 1) * 100:+.4f}%" for a in amps))
                dmax = [float(np.abs(profs[i] - profs[i - 1]).max()) / peak * 100
                        for i in range(1, len(profs))]
                print("      consecutive-step max change (% peak): "
                      + " ".join(f"{d:.4f}" for d in dmax))
                # parity average over the last full 2-step cycle
                avg = 0.5 * (profs[-1] + profs[-2])
                amp_avg = float(np.sum(r * avg * exact) / np.sum(r * exact**2))
                err_avg = float(np.sqrt(np.sum(r * (avg - exact) ** 2) /
                                        np.sum(r * exact**2)))
                print(f"      parity average: amplitude {amp_avg:.6f}, "
                      f"relative L2 error {err_avg:.6e}")


if __name__ == "__main__":
    main()
