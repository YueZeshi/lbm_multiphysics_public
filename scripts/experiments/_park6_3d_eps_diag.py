"""Print the fluid-fraction (eps = 1 - solid) distribution of a 3D twin.

Why: the porous correction in the 3D collision scales the equilibrium's second-order
term by ``scale = min(1/eps, 1e6)`` (``src/LBM/LBM3D/_collision.py``, AB path
``_evolution.py`` ``scale = ti.min(1.0 / (eps + EPS), 1e6)``).  A near-solid cut cell
(eps -> 0) turns that into a mass amplifier once the local velocity is non-zero.  This
script only LOADS the case (no kernel compile) and reports how many transport cells sit
in the dangerous band, plus the occupied-solid volume so the number is auditable.

Run::

    .venv/Scripts/python.exe scripts/experiments/_park6_3d_eps_diag.py -c <config>

Exit codes: 0 = report written, 1 = no transport cells / unreadable fields.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--arch", default="cpu")
    args = ap.parse_args()

    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("eps_diag")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(h)

    cfg = load_config(args.config, plain=True)
    cfg.setdefault("basic", {})["arch"] = args.arch
    runner = SimulationRunner(cfg, logger)
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb

    solid = lb.solid.to_numpy().astype(np.float64)
    wall = lb.wall_mask.to_numpy().astype(np.float64)
    transport = (wall < 1.0) & (solid < 1.0)
    eps = 1.0 - solid
    eps_t = eps[transport]
    if eps_t.size == 0:
        print("NO TRANSPORT CELLS — the mask read nothing (no teeth)")
        return 1

    print(f"grid               : {solid.shape}  cells={solid.size}")
    print(f"solid occupied vol  : {solid.sum():.6e} m^3  fraction={solid.mean():.6e}")
    print(f"transport cells     : {eps_t.size}")
    print(f"eps min/median/max  : {eps_t.min():.6e} / {np.median(eps_t):.6e} / {eps_t.max():.6e}")
    for thr in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 1e-3, 1e-4, 1e-5):
        n = int((eps_t < thr).sum())
        if n:
            scale_max = None
            if eps_t[eps_t < thr].size:
                scale_max = float(np.min(1.0 / (eps_t[eps_t < thr] + 1e-12), 1e6).max())
            print(f"  eps < {thr:<7g} : {n:8d} cells  max scale={scale_max:.3e}")
    idx = np.argwhere(transport & (eps < 1e-3))
    print(f"near-solid transport cells (eps<1e-3): {len(idx)}")
    for i in idx[:10]:
        print(f"   idx=({i[0]},{i[1]},{i[2]}) solid={solid[tuple(i)]:.6e} eps={1.0 - solid[tuple(i)]:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
