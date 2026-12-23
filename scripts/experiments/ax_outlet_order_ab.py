"""Order A/B for the same strict AX pressure-outlet closure.

The standard sequence is collide/stream -> macro recovery -> pressure-face
closure -> macro reflects the face value. Candidate order runs collide/stream
-> closure -> macro recovery. This second ordering is meaningful only if the
closure is reapplied after macro recovery; otherwise the recovered macro is
not the boundary condition at all. Compare both explicitly on a clean duct.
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


def run(order: str, steps: int) -> dict:
    nr, nz, nu, uin = 9, 64, 0.03, 0.01
    s = LBM2DAxialSolver(float(nr - 1), float(nz), nz, 1.0, 1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet_pressure]
    s.set_v_BC_value(2, [0.0, uin, 0.0])
    s.set_rho_BC_value(2, 1.0)
    s.set_rho_BC_value(3, 1.0)
    s.visco = nu
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    history = []
    for step in range(steps):
        s.flow.ab_step_fluid()
        ti.sync()
        if order == "closure_before_macro":
            s.flow.apply_flow_BC()
            ti.sync()
            s.flow.ab_macro_from_G()
            ti.sync()
            # Restore the pressure-face macro consistency after macro recovery.
            s.flow.apply_flow_BC()
            ti.sync()
        else:
            s.flow.ab_macro_from_G()
            ti.sync()
            s.flow.apply_flow_BC()
            ti.sync()
        s.flow.swap_G()
        ti.sync()
        s.tLattice += 1
        s.t[None] += s.dt
        if step in (0, 99, 399, 799, steps - 1):
            rho = s.rho.to_numpy().astype(float)
            u = s.v.to_numpy().astype(float)[:, :, 1]
            history.append({"step": step + 1, "rho_range": [float(rho.min()), float(rho.max())],
                            "outlet_mean": float(u[:-1, -1].mean()),
                            "outlet_min": float(u[:-1, -1].min()),
                            "outlet_reverse_fraction": float(np.mean(u[:-1, -1] < 0))})
    rho = s.rho.to_numpy().astype(float)
    u = s.v.to_numpy().astype(float)[:, :, 1]
    r = np.arange(nr, dtype=float) + 0.5
    fits = []
    for j in (24, 32, 40, 48):
        a, b = np.linalg.lstsq(np.column_stack((np.ones(nr), -r * r)), u[:, j], rcond=None)[0]
        pred = a - b * r * r
        residual = np.sum((u[:, j] - pred) ** 2)
        total = np.sum((u[:, j] - u[:, j].mean()) ** 2)
        fits.append(float(1.0 - residual / total))
    return {"order": order, "rho_range": [float(rho.min()), float(rho.max())],
            "outlet_reverse_fraction": float(np.mean(u[:-1, -1] < 0)),
            "min_outlet_uz": float(u[:-1, -1].min()), "profile_r2": fits,
            "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ti.init(arch=ti.cpu, offline_cache=True)
    runs = [run(order, args.steps) for order in ("macro_then_closure", "closure_before_macro")]
    target = ROOT / args.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"runs": runs,
                                  "note": "Custom order probe reproduces only flow AB sequence; closure_before_macro reapplies closure to restore macro face consistency. Not production code."}, indent=2), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
