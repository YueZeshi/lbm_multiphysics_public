"""Test whether making the last axial column solid is a viable workaround.

This is intentionally a rejection probe: AX applies flow BC only on fluid
boundary rows, so a solid last column means no pressure face. It records whether
that workaround seals the domain or makes the boundary closure inactive.
"""
import argparse
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["TI_CPU_MULTI_THREAD"] = "0"

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402


def run_variant(variant: str, steps: int, porous: bool) -> dict:
    nr, nz, nu, uin = 9, 64, 0.03, 0.01
    solver = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz,
                              dx=1.0, dt=1.0, streaming_model=STREAMING_MODEL.AB,
                              collision_model=COLLISION_MODEL.BGK)
    solver.eos = 1
    solver.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet_pressure]
    solver.set_v_BC_value(2, [0.0, uin, 0.0])
    solver.set_rho_BC_value(2, 1.0)
    solver.set_rho_BC_value(3, 1.0)
    solver.visco = nu
    solver.rho.fill(1.0)
    solver.v.fill(0.0)
    solver.v_raw.fill(0.0)
    solver.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    if porous:
        solid = np.zeros((nr, nz), dtype=np.float32)
        solid[:, 20:36] = 0.5
        solid[-1, :] = 1.0
        solver.solid.from_numpy(solid)
        dc = np.zeros((nr, nz), dtype=np.float32)
        dc[:, 20:36] = 2.0
        solver.coefDarcy.from_numpy(dc)
        solver.poro = True
    if variant == "solid_face":
        solid = solver.solid.to_numpy()
        solid[:-1, -1] = 1.0
        solver.solid.from_numpy(solid)
    solver.flow.init_flow_strict()
    solver.set_time_lattice(1.0)
    for _ in range(steps):
        solver.step()
    rho = solver.rho.to_numpy().astype(float)
    uz = solver.v.to_numpy().astype(float)[:, :, 1]
    fluid = solver.solid.to_numpy() < 1.0
    r = np.arange(nr, dtype=float) + 0.5
    ring = 2 * np.pi * r
    result = []
    for j in (nz - 4, nz - 3, nz - 2, nz - 1):
        mask = fluid[:-1, j]
        if not np.any(mask):
            result.append({"j": j, "fluid_rows": 0, "mean": None,
                           "min": None, "max": None, "reverse_fraction": None,
                           "rho_min": None, "rho_max": None})
            continue
        u = uz[:-1, j][mask]
        w = ring[:-1][mask]
        result.append({"j": j, "fluid_rows": int(mask.sum()), "mean": float(np.average(u, weights=w)),
                       "min": float(u.min()), "max": float(u.max()),
                       "reverse_fraction": float(w[u < 0].sum() / w.sum()),
                       "rho_min": float(rho[:-1, j][mask].min()),
                       "rho_max": float(rho[:-1, j][mask].max())})
    return {"variant": variant, "porous": porous, "steps": steps,
            "rho_range": [float(rho[fluid].min()), float(rho[fluid].max())],
            "sections": result}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ti.init(arch=ti.cpu, offline_cache=True)
    variants = ("baseline", "solid_face")
    runs = [run_variant(v, args.steps, porous) for porous in (False, True) for v in variants]
    target = ROOT / args.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"runs": runs,
                                  "caveat": "solid_face makes the outlet column fully solid; apply_flow_BC skips it, so this explicitly tests a sealed/inactive pressure face, not a ghost-layer outlet."}, indent=2), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
