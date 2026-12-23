"""Probe: is the 3D real-K (`darcy = 1e13`) failure a LANE fault or a CONSTRAINT fault?

The 4-leg probe (`_tmp/probe_bed2d_darcyhigh_realk.py`) measured::

    2D darcy       -> NaN inside 400 steps
    2D darcy-high  -> finite, rho in [0.9918, 1.0416]
    3D darcy       -> finite but garbage, rho in [-94,    7.96e11]
    3D darcy-high  -> finite but garbage, rho in [-83.99, 1.0128]

The 3D implicit lane is supposed to be unconditionally stable, so either the lane
is broken on 3D or the CASE is broken (a 1 mm/s inlet through a 1e-13 m^2 bed
needs dp/dx ~ 9e5 Pa/m, which a weakly-compressible lattice carrier cannot hold;
2D only survived 0.8 s because its cell count is 20x smaller, so it had not yet
accumulated the head).

Separation: hold everything fixed and drop ONLY the imposed through-flow
(`inlet velocity -> 0`). If the bed then sits at rest with rho = 1, the lane is
healthy and the failure is the constraint. If it still wanders, the lane is the
suspect and 3D needs its own investigation.

Also prints the rho range every 100 steps so a slow drift and an instantaneous
blow-up are distinguishable.
"""

from __future__ import annotations

import copy
import logging
import pathlib
import sys

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from LBM.app import run_case  # noqa: E402

CFG = "bed3d_flow_dp22.yaml"
STEPS = 400


def _cfg(u_in: float) -> dict:
    cfg = copy.deepcopy(yaml.safe_load((ROOT / "configs" / CFG).read_text("utf-8")))
    bed = cfg["initialCondition"]["solid"]["bed"]
    bed["porousModel"] = "darcy-high"
    bed["darcy"] = 1.0e13
    cfg["boundaryCondition"]["left"]["flow"]["velocity"] = [u_in, 0.0, 0.0]
    cfg["basic"]["name"] = f"probe3d_highK_u{str(u_in).replace('.', 'p')}"
    return cfg


def _leg(u_in: float) -> None:
    logger = logging.getLogger(f"probe3d.u{u_in}")
    logger.setLevel(logging.INFO)
    lb = run_case(_cfg(u_in), steps=STEPS, logger=logger)
    rho = np.asarray(lb.rho.to_numpy(), dtype=float)
    v = np.asarray(lb.v.to_numpy(), dtype=float)
    d = np.abs(rho - 1.0)
    idx = np.unravel_index(int(np.argmax(d)), d.shape)
    print(
        f"  [u_in={u_in:g}] finite={bool(np.all(np.isfinite(rho)))} "
        f"max|u|={np.abs(v).max():.4g} rho=[{rho.min():.6g}, {rho.max():.6g}] "
        f"worst |rho-1| at idx={idx} value={rho[idx]:.6g}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    print(f"3D bed dp22, darcy-high 1e13 m^-2, {STEPS} steps")
    for u_in in (0.01, 0.0):
        _leg(u_in)
