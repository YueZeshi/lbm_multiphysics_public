"""Find the first step and the first cells where a leg's fields go non-finite.

Role:
    Step-by-step NaN bisect for the transport A/B.  ``run_case`` only
    reports "NaN in velocity field" at the end, which is enough to reject a leg
    but not enough to say *which* term produced it.  This builds the solver the
    way ``run_case`` does, steps one lattice step at a time, and on the first
    non-finite step prints the field, the component, the cell, and the local
    state (rho, u, nu_lu, tau, T) around it.

Callers:
    scripts/experiments (manual debugging).

Usage:
    python scripts/experiments/probe_nan_onset.py <leg.yaml> [max_steps]
"""

from __future__ import annotations

import logging
import sys
import time

import numpy as np

from LBM.config import load_config
from LBM.run.runner import SimulationRunner

LEG = sys.argv[1]
MAX_STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 4000

log = logging.getLogger("probe")
log.setLevel(logging.ERROR)
cfg = load_config(LEG)
runner = SimulationRunner(cfg, log)
runner.mode = "verify"
runner._t_start = time.time()
runner._load_all()
runner._load_initial(None)
lb = runner.lb


def nu_lu_at(i: int, j: int) -> float:
    T = float(lb.TF_v_ref + lb.TF_S[i, j] * lb.TF_v_scale)
    As, Ts = (float(x) for x in lb.sutherland_coef)
    mu = As * T**1.5 / (T + Ts)
    if getattr(lb, "_p_visc_basis_dynamic", False):
        mu = mu * (lb._gas_R * T / lb._gas_p0)
    return mu * lb.dt / lb.dx**2


def dump(tag: str) -> bool:
    v = lb.v_raw.to_numpy()
    rho = lb.rho.to_numpy()
    bad = ~np.isfinite(v)
    if not bad.any():
        return False
    cells = np.argwhere(bad.any(axis=2))
    i, j = int(cells[0][0]), int(cells[0][1])
    comp = int(np.flatnonzero(bad[i, j])[0])
    print(f"ONSET {tag}: {len(cells)} cells non-finite; first at (i={i}, j={j}) comp={comp}")
    print(f"  v[{i},{j}] = {v[i, j]}")
    print(f"  rho[{i},{j}] = {rho[i, j]:.6g}  solid = {float(lb.solid[i, j]):.3f}")
    print(f"  T[{i},{j}] = {float(lb.TF_v_ref + lb.TF_S[i, j] * lb.TF_v_scale):.2f} K")
    print(f"  nu_lu[{i},{j}] = {nu_lu_at(i, j):.6g}  tau = {3 * nu_lu_at(i, j) + 0.5:.6g}")
    # neighbours along r and z
    for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        ii, jj = i + di, j + dj
        if 0 <= ii < v.shape[0] and 0 <= jj < v.shape[1]:
            print(
                f"  nb({ii:3d},{jj:3d}) rho={rho[ii, jj]:.6g} "
                f"v=({v[ii, jj, 0]:.4g},{v[ii, jj, 1]:.4g}) nu_lu={nu_lu_at(ii, jj):.4g}"
            )
    rho_bad = ~np.isfinite(rho)
    print(f"  non-finite rho cells = {int(rho_bad.sum())}")
    return True


for k in range(1, MAX_STEPS + 1):
    lb.step()
    if dump(f"step {k}") if k % 1 == 0 else False:
        break
else:
    print(f"NO NAN within {MAX_STEPS} steps (arm dynamic={getattr(lb, '_p_visc_basis_dynamic', False)})")
