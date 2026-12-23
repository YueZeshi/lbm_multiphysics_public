"""Role: diagnose the solid radiation source magnitude per cell on the 3D park6 twins.

Callers: ``scripts/experiments/_park6_3d_nan_probe.py`` (context), manual runs while
         chasing the 879 K blow-up. One-shot instrument, not a gate.

Prints, after initial conditions are loaded:
  * solid volume fraction, rhos, radiation_surface (dimensionless S/V*dx),
  * the implied per-step solid temperature increment from the radiation source
    ``dT/dt = eps*sigma*(S/V)*(Tamb^4 - T^4) / (cp_s * rhos)``
    (the kernel then multiplies by dt),
  * the cells with the largest increment and where they sit relative to the sphere.

Exit code: 1 if the largest implied increment exceeds 1e-3 K/step (i.e. a cut cell
receives the shell power with almost no heat capacity to absorb it), 0 otherwise.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from LBM.config import load_config  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402

SIGMA = 5.670374419e-08


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", "-c", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, plain=True)
    cfg.setdefault("basic", {})["arch"] = "cpu"
    logger = logging.getLogger("rad_diag")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    runner = SimulationRunner(cfg, logger)
    runner.mode = "verify"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    solid = lb.solid.to_numpy()
    rhos = lb.rhos.to_numpy()
    rs = lb.TS.radiation_surface.to_numpy()
    emis = lb.TS.emissivity.to_numpy()
    dx = float(lb.dx)
    tamb = float(lb.TS.Tambient[None])
    fd = lb.TS.S.to_numpy()
    # solid mixing capacity: use the same kernel expression via a small numpy copy
    # cp_s = sum(specie.capacity_m * S_i) / max(rhos, tol) -> capacity = cp_s * rhos
    t_phys = 250.0 + (2300.0 - 250.0) * fd  # Trange from the twin config
    quartic = tamb**4 - t_phys**4
    sv = rs / dx
    # capacity = cp_s * rhos; cp_s from the mixture (constant species cp here)
    cp_wood = 1800.0
    cap = cp_wood * np.maximum(rhos, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dT = np.where(cap > 1e-12, emis * SIGMA * sv * quartic / cap, 0.0)
    nz = np.argwhere(np.isfinite(dT) & (dT != 0.0))
    print(f"grid={solid.shape} dx={dx} Tamb={tamb} rhos_max={rhos.max():.4g}")
    print(f"radiating cells (rs!=0)={int((rs != 0).sum())}")
    if nz.size:
        flat = dT.ravel()
        order = np.argsort(np.nan_to_num(flat))[::-1][:10]
        center = np.array(solid.shape) / 2.0
        print("top implied dT/step (K):  idx  solid  rhos  sv[1/m]  dT")
        for k in order:
            idx = np.unravel_index(int(k), solid.shape)
            dist = np.linalg.norm((np.array(idx) - center) * dx)
            print(
                f"  {flat[k]:12.6g}  {idx}  solid={solid[idx]:.4g} "
                f"rhos={rhos[idx]:.4g} sv={sv[idx]:.6g} "
                f"dist_center={dist * 1e3:.2f}mm"
            )
        worst = float(np.nanmax(np.nan_to_num(flat)))
        print(f"worst implied dT per step = {worst:.6g} K")
        return 1 if worst > 1e-3 else 0
    print("no radiating cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
