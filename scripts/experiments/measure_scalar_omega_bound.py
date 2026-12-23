"""Measure the D2Q5 scalar relaxation bound instead of assuming it., after the ruling "reject magic numbers and clamps": the old
`OMEGA_SCALAR_MAX = 1.95` was replaced by the DERIVED bound `1/TAU_MIN ~
1.9996` (BGK stability: tau > 0.5, omega < 2).  That leaves the ACCURACY edge
unmeasured, and this file is the instrument meant to measure it.: this instrument was itself broken and said so —

    no rung passed -- the fixture or the ladder is wrong

— because at Fo = 0.005 / L = 20 it read RMS ~ 0.10 on EVERY rung, including
a rung that tests/axisym/test_ax_conduction_analytic.py passes at 0.012-0.025.
A measure that cannot separate the rungs cannot license a bound.

WHAT WAS WRONG, AND THE FIX
---------------------------
1. **Fo far too small.**  The leading edge of a semi-infinite slab penetrates
   ~sqrt(Fo)*L cells.  At Fo = 0.005, L = 20 that is 1.4 cells — the edge is
   inside one cell and the "error" is discretisation, not relaxation.  The rung
   that passes uses Fo = 0.05-0.3, i.e. 4-8 cells.  Here: Fo is the SAME for
   every rung and is large enough to resolve the edge.
2. **Fixed L = 20 could not afford the production rung.**  steps = Fo*L^2/d_lu,
   so at d_lu = 2.5e-4 a discriminating geometry is 10^5-10^6 steps.  Here
   L = 24 (NZ = 25) keeps sqrt(Fo)*L ~ 7 cells at the price of ~3e5 steps for
   the tightest rung — minutes, not an hour.
3. **One RMS per rung, at one Fo, discards most of a run.**  Each rung here
   samples RMS along the WHOLE trajectory and reports the worst value over the
   band Fo in [Fo_lo, Fo_hi].  One run therefore yields the accuracy history of
   that relaxation rate instead of a single number.

Method is otherwise unchanged: slab transient vs the Fourier sine series, the
same oracle as tests/axisym/test_ax_conduction_analytic.py.

Usage
-----
    python scripts/experiments/measure_scalar_omega_bound.py
    python scripts/experiments/measure_scalar_omega_bound.py --json out.json
    python scripts/experiments/measure_scalar_omega_bound.py --d-lu 2.17e-4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import taichi as ti

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))
# The slab series is one criterion shared with the conduction gates, not a
# per-instrument copy (AGENTS A38).
if os.path.join(REPO, "tests") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "tests"))

from conduction_oracle import series_slab  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

T_I, T_1 = 300.0, 873.0
T_REF, T_SCALE = 300.0, 1700.0
S1 = (T_1 - T_REF) / T_SCALE
S0 = (T_I - T_REF) / T_SCALE

NZ = 25                     # L = 24 cells; see "WHAT WAS WRONG" above
FO_HI = 0.15                # leading edge spans sqrt(0.15)*24 ~ 9 cells
FO_LO = 0.03                # ignore the start-up transient
GATE = 0.06                 # same gate as the conduction test
SAMPLE_EVERY = 0.004         # in Fo


def _solver(alpha):
    s = LBM2DAxialSolver(Lx=9.0, Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                         isThermal=True, isChemical=False, isPoro=False,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 1e-5
    s.rho.fill(1.0)
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_thermal_diff(alpha)
    s.set_fluid_thermal_diff(alpha)
    for face in range(4):
        s.set_TS_BC(face, BC.zeroGradient)
        s.set_TF_BC(face, BC.zeroGradient)
    s.solid.fill(1.0)
    s.init_field(s.TS_S, 0.0)
    s.TS_S.from_numpy(np.full((s.nr, NZ), S0, dtype=np.float32))
    s.init_field(s.TF_S, 0.0)
    s.init_simulation()
    return s


def run(d_lu, dt=1.0, dx=1.0):
    """One run; return (list of (Fo, RMS), steps)."""
    alpha = d_lu * dx * dx / dt
    s = _solver(alpha)
    nr = s.nr
    L = NZ - 1
    w5 = s.w5.to_numpy()
    r = s.r_field.to_numpy()
    face_idx = np.arange(nr)
    zl = (np.arange(NZ) + 0.5) / L
    m = zl > 0.04

    def stamp():
        for q in range(5):
            g = s.TS_g_comp[q].to_numpy()
            g[face_idx, 0] = r[face_idx] * w5[q] * S1
            s.TS_g_comp[q].from_numpy(g)
            g = s.TS_G_comp[q].to_numpy()
            g[face_idx, 0] = r[face_idx] * w5[q] * S1
            s.TS_G_comp[q].from_numpy(g)
        arr = s.TS_S.to_numpy()
        arr[face_idx, 0] = S1
        s.TS_S.from_numpy(arr)

    total = int(round(FO_HI * L * L / alpha))
    sample_every = max(1, int(round(SAMPLE_EVERY * L * L / alpha)))
    out = []
    for step in range(1, total + 1):
        s.step()
        stamp()
        if step % sample_every == 0:
            fo = step * alpha / (L * L)
            if fo < FO_LO:
                continue
            prof = s.TS_S.to_numpy().mean(axis=0)
            cool = (prof - S1) / (S0 - S1)
            rms = float(np.sqrt(((cool[m] - series_slab(zl, fo)[m]) ** 2).mean()))
            out.append((fo, rms))
            sys.stdout.write(".")
            sys.stdout.flush()
    print()
    return out, total


LADDER = [
    (5.0e-2, "gate rung (the one the conduction test passes)"),
    (1.0e-2, ""),
    (8.2672e-4, "688 K production leg"),
    (2.4802e-4, "879 K production leg"),
    # The two lattice diffusivities the fleet census (ae819c32) found OUTSIDE
    # the measured edge, added so "past the edge" can be followed by
    # "and by how much" on the SAME instrument that placed the edge.
    (2.17e-4, "census OUTSIDE: ax688_diag_surf_dtr2p5e4 / _finedt2 (TS)"),
    (1.61e-4, "census OUTSIDE: biomass_gasifier_ax (TS)"),
    (5.0e-5, "below the derived stability floor"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--rungs", type=int, default=len(LADDER))
    ap.add_argument("--d-lu", type=float, action="append", default=None,
                    metavar="D_LU",
                    help="run this lattice diffusivity INSTEAD of the ladder "
                         "(repeatable).  One rung costs FO_HI*L^2/d_lu steps, so "
                         "re-running the whole ladder to add a single point is "
                         "the expensive way to ask one question.")
    args = ap.parse_args()
    ladder = ([(d, "requested with --d-lu") for d in args.d_lu]
              if args.d_lu else LADDER[: args.rungs])

    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    print(f"slab RMS vs the Fourier series;  L = {NZ - 1}, "
          f"Fo in [{FO_LO}, {FO_HI}],  gate = {GATE}")
    print("  (one run per rung; RMS sampled along the trajectory, worst over "
          "the band reported)")
    print(f"{'D_lu':>12} {'omega':>9} {'steps':>9} {'worst RMS':>10} {'at Fo':>7}  verdict")
    print("-" * 74)

    rows, any_ok = [], False
    for d_lu, note in ladder:
        tau = 3.0 * d_lu + 0.5
        omega = 1.0 / tau
        history, steps = run(d_lu)
        if not history:
            print(f"{d_lu:12.4e} {omega:9.5f} {steps:9d} {'(no sample)':>10}")
            continue
        worst = max(history, key=lambda p: p[1])
        ok = worst[1] < GATE
        any_ok |= ok
        rows.append({"d_lu": d_lu, "omega": omega, "steps": steps,
                     "worst_rms": worst[1], "worst_fo": worst[0],
                     "pass": ok, "history": history})
        print(f"{d_lu:12.4e} {omega:9.5f} {steps:9d} {worst[1]:10.5f} "
              f"{worst[0]:7.3f}  {'PASS' if ok else 'FAIL'}  {note}")
        sys.stdout.flush()

    print()
    if not rows:
        print("INCONCLUSIVE -- no rung produced a sample")
        return 2
    ok_rows = [r for r in rows if r["pass"]]
    if not ok_rows:
        if args.d_lu:
            print("this rung FAILS the gate on its own. It cannot bracket an "
                  "edge by itself -- the edge needs a PASSING rung below it in "
                  "the same ladder, e.g. --d-lu 8.2672e-4 --d-lu <this one>.")
        else:
            print("no rung passed: the ladder still cannot separate them --")
            print("the fixture is not discriminating, so it still cannot license")
            print("a relaxation bound.")
        return 2
    tightest = min(ok_rows, key=lambda r: r["omega"])
    print(f"tightest PASSING rung : D_lu = {tightest['d_lu']:.4e}, "
          f"omega = {tightest['omega']:.5f}, worst RMS {tightest['worst_rms']:.5f}")
    failed = [r for r in rows if not r["pass"]]
    if failed:
        # The bracket is only as tight as its NEAREST failing rung, so pick the
        # failing one with the SMALLEST omega.  Taking the first failing row in
        # list order was correct only while the ladder was hard-coded descending;
        # `--d-lu` lets the caller pass the rungs in any order, and then it
        # silently reported the loosest failure as the edge.
        closest = min(failed, key=lambda r: r["omega"])
        print(f"closest FAILING rung : D_lu = {closest['d_lu']:.4e}, "
              f"omega = {closest['omega']:.5f}, worst RMS "
              f"{closest['worst_rms']:.5f}")
        print()
        print("=> the accuracy edge sits BETWEEN those two omegas.")
        print("   That is the measured number that may go back into the code,")
        print("   with the gate and the rung list it was measured under.")
    else:
        print("every rung passed -- raise the ladder until one fails, or the")
        print("gate is too loose to bound anything.")
    if args.json:
        args.json.write_text(json.dumps(
            {"L": NZ - 1, "fo_band": [FO_LO, FO_HI], "gate": GATE,
             "rows": rows}, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
