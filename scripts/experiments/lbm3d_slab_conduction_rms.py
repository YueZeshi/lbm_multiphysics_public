r"""Ladder readout for the 3D analytic slab-conduction gate.

Thin CLI over ``tests/core/test_lbm3d_conduction_analytic.py`` -- the fixture
lives there once, so the number printed here and the number the gate asserts
cannot drift apart (AGENTS A38: a criterion copied into a second file is two
criteria, and the second one is the one that rots).

What it is for (parity report tests/docs/experiments/
 section 12.4):

    ax and 3D disagree by 22.4 K at the particle centre on the DT-matched
    thick-particle legs, and 3D's shell-minus-centre gradient is weaker
    (6.6 K vs ax 10.5 K).  That report forbids calling it "3D is wrong" until a
    standard that is NEITHER solver adjudicates, and names this analytic
    conduction gate as item 1.  ax has had it since ladder item #4; 3D had zero
    coverage.  Whether 3D reproduces the analytic transient to ax's tolerance is
    what decides if the 22.4 K is a discretisation gap or a defect.

Why the setup is contamination-free: gas-solid exchange is gated on
0 < solid < 1 and every cell in the slab has solid = 1, so no exchange term can
enter; chemistry and radiation are off; the field is 1-D by lateral periodicity.
What is left is exactly the solid conduction operator.

Each rung prints three reads that must be sane before the RMS means anything --
a Dirichlet that never enters the transport leaves a flat profile, and a flat
profile scored against a slowly-varying reference is the empty proposition this
repository keeps paying for:

    theta[0]   ~ 0    the stamped face really reached the transport
    theta[-1]  ~ 1    the insulated face really is insulated
    monotonic  True   shell hotter than centre

Usage (one process; the printed RMS is what the gate's threshold binds to):

    .venv/Scripts/python.exe scripts/experiments/lbm3d_slab_conduction_rms.py
    .venv/Scripts/python.exe scripts/experiments/lbm3d_slab_conduction_rms.py --fo 0.03,0.1,0.3
    .venv/Scripts/python.exe scripts/experiments/lbm3d_slab_conduction_rms.py --nz 25,49
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "core"))

import taichi as ti  # noqa: E402
from test_lbm3d_conduction_analytic import (  # noqa: E402
    ALPHA,
    FO,
    NZ,
    run_rung,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nz", default=str(NZ), help="comma list of axial cell counts")
    ap.add_argument("--fo", default=str(FO), help="comma list of Fourier numbers")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    args = ap.parse_args()

    nz_list = [int(v) for v in str(args.nz).split(",")]
    fo_list = [float(v) for v in str(args.fo).split(",")]
    ti.init(arch=ti.cpu, cpu_max_num_threads=1)

    print(f"alpha={args.alpha}   (ax gate reference: RMS 0.012-0.025 at L=48, "
          "gate 0.06)")
    worst = 0.0
    for nz in nz_list:
        for fo in fo_list:
            t0 = time.time()
            rms, end, steps = run_rung(nz, fo, args.alpha)
            # theta GROWS away from the stamped face (0 there, 1 = initial state)
            mono = bool(all(b >= a - 1e-4 for a, b in zip(end, end[1:])))
            print(f"  nz={nz:3d} L={nz - 1:3d} Fo={fo:<6g} steps={steps:<6d} "
                  f"RMS={rms:.5f}  theta[0]={end[0]:+.5f} "
                  f"theta[-1]={end[-1]:.5f} monotonic={mono}  "
                  f"{time.time() - t0:.1f}s")
            worst = max(worst, rms)
    print(f"WORST_RMS={worst:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
