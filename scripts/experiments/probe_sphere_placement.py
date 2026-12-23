"""Locate the pellet's effective surface in each format's own lattice.

Why: `probe_ladder_occupancy.py` shows cell 162 carrying `solid=0.600` on ax (fully
covered) but `solid=0.416` on 3D (69 % covered), and cell 163 carrying 0.108 on ax vs
0.000 on 3D.  A sphere of R=12.7 mm centred at z=0.150 has its top at z=0.1627, which
sits *inside* cell 162 if the cell spans [0.1620, 0.1630].  A full 0.600 there means
ax's fill lattice puts the cell/face boundary at 0.1625, i.e. ax fills on a
node-centred z map (cell j at z = j*dx) while 3D fills on the cell-centred map
(cell k spanning [k*dx, (k+1)*dx]).

This probe quantifies the consequence instead of arguing about conventions:
  * top-of-sphere z (pole line, first vanishing occupancy),
  * half-width at the equator,
  * total solid volume (ax weight 2*pi*r*dx^2, 3D weight dx^3),
so the two formats' effective centre and radius can be compared in metres.

Read-only, CPU, no kernel launch.

Usage: python scripts/experiments/probe_sphere_placement.py
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys

os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402
from ruamel.yaml import YAML  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CASES = [
    ("ax", "configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge.yaml"),
    ("3D", "configs/park6_3d_2026-11-01/parity/T879_park6_3d_lam184_150s.yaml"),
]


def load(cfg_path: str):
    with open(ROOT / cfg_path, "r", encoding="utf-8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = "cpu"
    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("probe")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.ERROR)
    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    return lb


def ax_slice(lb):
    """Return (r_centres, z_centres, coverage) with coverage = solid/0.6."""
    solid = lb.solid.to_numpy()[:, :, 0] if lb.solid.to_numpy().ndim == 3 else lb.solid.to_numpy()
    dx = float(lb.dx)
    nr, nz = solid.shape
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    return r, z, solid / 0.6


def td_slice(lb):
    solid = lb.solid.to_numpy()
    dx = float(lb.dx)
    a, b = solid.shape[0] // 2, solid.shape[1] // 2
    z = (np.arange(solid.shape[2]) + 0.5) * dx
    return solid[a, b, :] / 0.6, z, dx


def main() -> int:
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR)
    for label, cfg in CASES:
        lb = load(cfg)
        if label == "ax":
            r, z, cov = ax_slice(lb)
            pole = cov[0, :]
            solid2d = cov * 0.6
            vol = float(np.sum(solid2d * 2 * np.pi * r[:, None] * float(lb.dx) ** 2))
            eq = cov[:, 149]
            half = float(np.sum(eq) * float(lb.dx))
            print(f"\n== {label}  dx={float(lb.dx):g}  cells={cov.shape}")
            print("  pole coverage 158..166: " + " ".join(f"{v:5.3f}" for v in pole[158:167]))
            print("  z_centres      158..166: " + " ".join(f"{v * 1e3:5.2f}" for v in z[158:167]))
            print(f"  equator half-width (sum coverage*dx) = {half * 1e3:7.3f} mm")
            print(f"  total solid volume = {vol:12.4e} m^3   (analytic 4/3 pi R^3 x 0.6 = "
                  f"{4.0 / 3.0 * np.pi * 0.0127 ** 3 * 0.6:12.4e})")
            cw = 2 * np.pi * r[:, None] * float(lb.dx) ** 2
            zbar = float(np.sum(solid2d * cw * z[None, :]) / np.sum(solid2d * cw))
            covered = np.where(pole > 0.0)[0]
            print(f"  pole bottom/top (mm) = {z[covered[0]] * 1e3:7.2f} / {z[covered[-1]] * 1e3:7.2f}")
            print(f"  centroid z = {zbar * 1e3:8.4f} mm   (config centre 150.0000)")
        else:
            cov, z, dx = td_slice(lb)
            vol = float(np.sum(lb.solid.to_numpy()) * dx**3)
            eq = lb.solid.to_numpy()[cov.shape[0] * 0 + 26, :, 149] / 0.6
            half = float(np.sum(eq) * dx)
            print(f"\n== {label}  dx={dx:g}  nz={cov.size}")
            print("  pole coverage 158..166: " + " ".join(f"{v:5.3f}" for v in cov[158:167]))
            print("  z_centres      158..166: " + " ".join(f"{v * 1e3:5.2f}" for v in z[158:167]))
            print(f"  equator half-width (sum coverage*dx) = {half * 1e3:7.3f} mm")
            print(f"  total solid volume = {vol:12.4e} m^3   (analytic 4/3 pi R^3 x 0.6 = "
                  f"{4.0 / 3.0 * np.pi * 0.0127 ** 3 * 0.6:12.4e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
