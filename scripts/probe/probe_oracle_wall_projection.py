"""Oracle verification of the wall mass-projection transcription.

Runs native_guo2009_axisym.step() with wall_nees on a driven channel
(constant axial acceleration) and measures the H-total drift with the
projection OFF vs ON.  Kernel reference (dc=1.0, projection OFF): -31 %/8k
steps; with ON: <0.001 %/8k steps.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "tests", "axisym", "strict"))

import numpy as np  # noqa: E402

import native_guo2009_axisym as oracle  # noqa: E402

NR, NZ, TAU, ACC, STEPS = 16, 16, 0.6, 2e-5, 8000


def run(mass_projection):
    r, ghat = oracle.initialize(NR, NZ, rho=1.0, tau=TAU, acceleration=(0.0, ACC))
    base = None
    for k in range(STEPS):
        ghat = oracle.step(ghat, r, TAU, acceleration=(0.0, ACC),
                           wall_nees=True, wall_mass_projection=mass_projection)
        if k == 0:
            base = float(ghat.sum())
    drift = float(ghat.sum()) / base - 1.0
    rho_ax = float(ghat[0].sum(axis=-1).mean() / r[0])
    print(f"oracle wall_mass_projection={int(mass_projection)}: "
          f"sumH drift {drift:+.3e} over {STEPS} steps  "
          f"rho_ax {rho_ax:.4f}  finite {bool(np.all(np.isfinite(ghat)))}")
    return drift


if __name__ == "__main__":
    run(False)
    run(True)
