"""Plan C full gate: the axis cell as a pure FV boundary node.

Oracle variant "exchange|fvC" closes the axis link pre-stream (both q1 of
cell 0 and q3 of cell 1 folded home) and applies the explicit physical face
flux dSH_ax = D*(phi_1 - phi_ax) post-stream (pairwise on q0).  The axis
pump never exists because cell 0 never runs the r-weighted link machinery.

Gates (TS working condition D_lu = 1.4e-3):
  1. uniform field stays machine-flat (max |phi - phi0| <= 1e-13);
  2. eigenmode relative error <= 1e-3 at three resolutions, drift ~ 0.

Usage: uv run python scripts/probe_fvaxis.py
"""
import os
import sys

import numpy as np
from scipy.special import j0, jn_zeros

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts", "experiments"))
from ax_scalar_numpy_oracle import make_state, step

D = 1.4e-3
nz = 4
lam_e = float(jn_zeros(1, 1)[0])


def run(nr, steps, D=D, mode="none", uniform=False):
    rr = np.arange(nr) + 0.5
    field = np.full(nr, 0.5) if uniform else 0.5 + 0.2 * j0(lam_e * rr / nr)
    st = make_state(nr, nz, field, D=D)
    m0 = st["g"].sum()
    for _ in range(steps):
        step(st, mode)
    exact = np.full(nr, 0.5) if uniform else 0.5 + 0.2 * j0(lam_e * rr / nr) * np.exp(
        -D * (lam_e / nr) ** 2 * steps)
    num = st["S"]  # recovered phi (all radial cells)
    w = rr / rr.sum()
    ii = np.arange(1, nr)
    ea = np.sqrt((w[ii] * (num[ii] - exact[ii]) ** 2).sum()) / np.sqrt((w[ii] * exact[ii] ** 2).sum())
    return ea, st["g"].sum() / m0 - 1.0, float(np.abs(num - exact).max())


if __name__ == "__main__":
    # Gate 1: uniform machine-flatness
    print("== gate 1: uniform field, 2000 steps, nr=12 (want max_dev <= 1e-13)")
    for tag, mode in (("none", "none"), ("exchange", "exchange"), ("exchange|fvC", "exchange|fvC")):
        ea, drift, dev = run(12, 2000, mode=mode, uniform=True)
        ok = "PASS" if dev <= 1e-13 else "FAIL"
        print(f"{tag:14s} max_dev={dev:.2e} drift={drift:+.1e} [{ok}]")
    # Gate 2: eigenmode decay accuracy
    print("== gate 2: eigenmode (want ea <= 1e-3, drift ~ 0)")
    for tag, mode in (("none", "none"), ("exchange", "exchange"), ("exchange|fvC", "exchange|fvC")):
        print(f"-- {tag}")
        for nr, steps in ((12, 2000), (24, 8000), (48, 32000)):
            ea, drift, dev = run(nr, steps, mode=mode)
            ok = "PASS" if (ea <= 1e-3 and abs(drift) < 1e-10) else "FAIL"
            print(f"   nr={nr:3d} err={ea:.5f} drift={drift:+.1e} ax_dev={dev:+.2e} [{ok}]")
