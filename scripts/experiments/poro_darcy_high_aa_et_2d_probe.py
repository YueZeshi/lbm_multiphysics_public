"""Is the 2D DARCY_HIGH lane actually AB-only, or just gated that way?

`set_poro_Darcy_high` raises for every non-AB streaming model. But 2D injects the
porous force through `force(i)`, which the AA/ET single-buffer kernels call too
(`_fp_collide_bgk/mrt`), and the 2D DARCY ladder already proves the *force
channel* is single-channel on AA and ET (+/-2 %). So the rejection may be
stricter than the arithmetic requires.

Method: bypass the setter (write `poro_model` + `coefDarcy` by hand) and ask the
kernel directly. Two coefficients, both far outside the explicit lane:

    K = 2     -> rate = eps*nu*K = 0.0375      (explicit lane would still cope)
    K = 1e5   -> rate = 1875                   (explicit lane is ~1000x over beta=2)

Closed form for both: u = F/(eps*nu*K).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

NX, NY = 24, 16
EPS, NU = 0.5, 0.0375
STEPS = 6000
# (K, F): the first row is a sanity/consistency leg; the second is the real
# question. rate = eps*nu*K = 10 at F = 1e-3 -> u = 1e-4, which is (a) 10x the
# f32 cancellation floor of sum(e*f) (~6e-9) and (b) deep in the region where the
# EXPLICIT lane has |1 - rate| = 9 and diverges. A first attempt at K = 1e5
# (rate 1875) was unresolvable: u = 5.3e-8 sits inside the cancellation noise, and
# its transient factor (1-rate/2)/(1+rate/2) = -0.9989 needs ~10^4 steps anyway.
CASES = ((2.0, 1.0e-4), (10.0 / (EPS * NU), 1.0e-3))


def _one(streaming_name: str, k: float, fx: float) -> float:
    import taichi as ti

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import (
        BC_FLOW,
        COLLISION_MODEL,
        PORO_MODEL,
        STREAMING_MODEL,
    )

    ti.init(arch=ti.cpu, default_fp=ti.f32)
    streaming = getattr(STREAMING_MODEL, streaming_name)
    s = LBM2DSolver(float(NX), float(NY), 1.0, 1.0, 1.0, "dh_aa_et",
                    isThermal=False, isChemical=False, isPoro=True,
                    streaming_model=streaming,
                    collision_model=COLLISION_MODEL.BGK)
    s._allocate_fields()
    for face in range(4):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_viscosity(NU)
    s.ext_f[None] = [fx, 0.0, 0.0]
    s.init_simulation()
    s.solid.fill(EPS)
    # bypass the setter so the AA/ET kernels are asked directly (dx = 1)
    s.poro_model = PORO_MODEL.DARCY_HIGH
    s.coefDarcy.fill(float(k))
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()
    assert np.all(np.isfinite(v)), f"{streaming_name} K={k}: NaN"
    return float(v[..., 0].mean())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(f"{_one(sys.argv[1], float(sys.argv[2]), float(sys.argv[3])):.10e}")
        raise SystemExit(0)

    print(f"{'streaming':10s} {'K':>9s} {'rate':>8s} {'F':>8s} {'u':>13s} {'ana':>13s} {'rel':>9s}")
    for name in ("AB", "AA", "ET"):
        for k, fx in CASES:
            out = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), name, str(k), str(fx)],
                capture_output=True, text=True, cwd=str(ROOT), env={**os.environ},
            )
            ana = fx / (EPS * NU * k)
            if out.returncode != 0:
                tail = (out.stderr.strip().splitlines() or ["?"])[-1]
                print(f"{name:10s} {k:9.4g} FAILED: {tail[:80]}")
                continue
            u = float(out.stdout.strip().splitlines()[-1])
            print(f"{name:10s} {k:9.4g} {EPS * NU * k:8.3g} {fx:8.1g} "
                  f"{u:13.6e} {ana:13.6e} {u / ana - 1:+8.2%}")
