"""Strict-format Poiseuille: is the AB/AA difference a converged (fixed-point) gap?

The failing test
``test_guo2009_aa_single_buffer_convergence.py`` iterates a fixed ``60*nr**2``
steps.  This probe asks two questions with a bounded cost instead of iterating to
a 1e-6 machine tolerance (which the fixture never reaches — the tail drifts
slower than that):

1. How much does the measured error / amplitude still move between the test's
   step count ``N = 60*nr^2`` and ``4N``?  (If it moves much less than the AB/AA
   gap, the gap is a converged property of the two schemes.)
2. What does the amplitude-removed *shape* error do across resolutions, and
   what is the format's steady-state amplitude (effective-viscosity) bias?

Usage:
  python scripts/probe_ax_aa_poiseuille_order.py [--nr 12,16] [--taus 0.75,1.25]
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


def analyse(s, nr, tau):
    r = np.arange(nr, dtype=float) + 0.5
    exact = 2e-4 / nr**2 * nr**2 / (4 * (tau / 3)) * (1 - (r / nr) ** 2)
    prof = s.v_raw.to_numpy()[:, 1:-1, 1].mean(1)
    amp = float(np.sum(r * prof * exact) / np.sum(r * exact**2))
    err = float(np.sqrt(np.sum(r * (prof - exact) ** 2) / np.sum(r * exact**2)))
    res = float(np.sqrt(np.sum(r * (prof - amp * exact) ** 2) / np.sum(r * exact**2)))
    return err, amp, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nr", default="12,16")
    ap.add_argument("--taus", default="0.75,1.25")
    ap.add_argument("--factor", type=int, default=4,
                    help="also measure at factor*N steps (N = 60*nr^2)")
    args = ap.parse_args()

    ti.init(arch=ti.cpu)
    nrs = [int(v) for v in args.nr.split(",")]
    taus = [float(v) for v in args.taus.split(",")]

    print(f"{'nr':>3} {'tau':>5} {'stream':>6} {'steps':>8} "
          f"{'err':>12} {'amp':>10} {'res(shape)':>12} {'d_amp_vs_N':>11}")
    for nr in nrs:
        for tau in taus:
            for streaming in (STREAMING_MODEL.AB, STREAMING_MODEL.AA):
                s = build(nr, tau, streaming)
                n0 = 60 * nr * nr
                amp_n = None
                for n_target in (n0, args.factor * n0):
                    while s.tLattice < n_target:
                        s.step()
                    err, amp, res = analyse(s, nr, tau)
                    drift = "" if amp_n is None else f"{amp - amp_n:+.2e}"
                    if amp_n is None:
                        amp_n = amp
                    print(f"{nr:>3} {tau:>5} {streaming.name:>6} "
                          f"{n_target:>8} {err:>12.6e} {amp:>10.6f} "
                          f"{res:>12.4e} {drift:>11}")

    # cross-resolution shape order + AB/AA amplitude gap, at 4N
    print("\n[summary at factor*N]")
    for tau in taus:
        rows = {}
        for streaming in (STREAMING_MODEL.AB, STREAMING_MODEL.AA):
            s_err, s_res, s_amp = [], [], []
            for nr in nrs:
                s = build(nr, tau, streaming)
                n_target = args.factor * 60 * nr * nr
                while s.tLattice < n_target:
                    s.step()
                err, amp, res = analyse(s, nr, tau)
                s_err.append(err)
                s_amp.append(amp)
                s_res.append(res)
            rows[streaming.name] = (s_err, s_amp, s_res)
            order_err = [np.log(s_err[i] / s_err[i + 1]) / np.log(nrs[i + 1] / nrs[i])
                         for i in range(len(nrs) - 1)]
            order_res = [np.log(s_res[i] / s_res[i + 1]) / np.log(nrs[i + 1] / nrs[i])
                         for i in range(len(nrs) - 1)]
            print(f"  tau={tau} {streaming.name:>2}: err="
                  + " ".join(f"{e:.4e}" for e in s_err)
                  + "  order=" + " ".join(f"{o:.3f}" for o in order_err))
            print("            res="
                  + " ".join(f"{e:.4e}" for e in s_res)
                  + "  order=" + " ".join(f"{o:.3f}" for o in order_res)
                  + "  amp=" + " ".join(f"{a:.6f}" for a in s_amp))
        print("  tau=%s AA/AB amp ratio: " % tau
              + " ".join(f"nr={nrs[i]}:{rows['AA'][1][i] / rows['AB'][1][i]:.6f}"
                         for i in range(len(nrs))))
        print("  tau=%s AA/AB shape ratio: " % tau
              + " ".join(f"nr={nrs[i]}:{rows['AA'][2][i] / rows['AB'][2][i]:.6f}"
                         for i in range(len(nrs))))


if __name__ == "__main__":
    main()
