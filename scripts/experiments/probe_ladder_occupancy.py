"""Report the solid occupancy of each depth-ladder cell, per format.

Why: the park6 judge reads `TF` at cells 160/162/163/165/170/180.  In the 3D box the
sphere surface is cut by the grid, so a cell labelled "free gas +0.8 mm" can still
carry solid occupancy (the PLIC cut cell is jagged), which would make the 3D gas
reading interstitial rather than free-stream — the candidate explanation for the
observed inversion (3D `TF` rises toward the pellet, ax `TF` falls).

Read-only: builds each config through the loader, never steps, prints
`cell | z_centre | solid | rhos | class`.  CPU only, one format per process is not
required here because no kernel is launched (both formats only read host arrays).

Usage:
    python scripts/experiments/probe_ladder_occupancy.py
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

import taichi as ti  # noqa: E402
from ruamel.yaml import YAML  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CASES = [
    ("ax", "configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge.yaml"),
    ("3D", "configs/park6_3d_2026-11-01/parity/T879_park6_3d_lam184_150s.yaml"),
]
CELLS = (160, 162, 163, 165, 170, 180)


def classify(solid: float) -> str:
    if solid <= 1e-9:
        return "free gas"
    if solid >= 1.0 - 1e-9:
        return "pure solid"
    return f"mixed eps={1.0 - solid:.3f}"


def main() -> int:
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR)
    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("probe")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.ERROR)

    for label, cfg_path in CASES:
        with open(ROOT / cfg_path, "r", encoding="utf-8") as f:
            cfg = YAML().load(f)
        cfg["basic"]["arch"] = "cpu"
        runner = SimulationRunner(cfg, logger)
        runner.mode = "production"
        runner._load_all()
        lb = runner.lb
        runner._load_initial()

        solid = lb.solid.to_numpy()
        rhos = lb.rhos.to_numpy()
        dx = float(lb.dx)
        is_ax = solid.ndim == 2
        print(f"\n== {label}  dx={dx:g} m  shape={solid.shape}")
        for k in CELLS:
            if is_ax:
                s, r = float(solid[0, k]), float(rhos[0, k])
            else:
                a, b = solid.shape[0] // 2, solid.shape[1] // 2
                s, r = float(solid[a, b, k]), float(rhos[a, b, k])
            print(
                f"  cell {k:3d}  z={(k + 0.5) * dx * 1e3:7.2f} mm  "
                f"solid={s:6.3f}  rhos={r:7.1f}  {classify(s)}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
