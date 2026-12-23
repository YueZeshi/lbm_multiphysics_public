"""PSC vs IBM on the same 2D cylinder: drag and step cost at one resolution.

One case per process (the repo's Taichi multi-solver caveat, R60): build a
channel with a fixed blockage, run to quasi-steady state, average the drag,
time a sampling-free block, and write a JSON row.

Usage:
    python scripts/experiments/psc_vs_ibm_cylinder.py --method ibm --diameter 16 --out row.json
"""
import argparse
import json
import time

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.WARN, random_seed=42,
        offline_cache=False)

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, IBM_MODEL, STREAMING_MODEL


def _markers(cx, cy, radius, spacing=1.0):
    n = max(12, int(round(2.0 * np.pi * radius / spacing)))
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([cx + radius * np.cos(a),
                            cy + radius * np.sin(a)]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["ibm", "psc"], required=True)
    ap.add_argument("--diameter", type=int, required=True)
    ap.add_argument("--u0", type=float, default=0.05)
    ap.add_argument("--re", type=float, default=10.0)
    ap.add_argument("--warmup", type=int, default=3000)
    ap.add_argument("--sample", type=int, default=1500)
    ap.add_argument("--timing", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    D = args.diameter
    H = 8 * D
    nx, ny = 16 * D, H
    cx, cy = 4.0 * D, 4.0 * D
    radius = 0.5 * D
    U0 = args.u0
    nu = U0 * D / args.re

    s = LBM2DSolver(X=float(nx), Y=float(ny), Z=1.0, dx=1.0, dt=1.0,
                    name=f"{args.method}_D{D}",
                    streaming_model=STREAMING_MODEL.AB)
    s.set_viscosity(nu)
    markers = None
    if args.method == "ibm":
        s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
        s.ibm.update_guo_factor()
        markers = _markers(cx, cy, radius)
    else:
        s.enable_psc()
        s.psc.add_body([cx, cy], radius, moving=False)

    s.init_python()
    s.set_BC(0, BC_FLOW.inlet)
    s.v_BC[0] = ti.Vector([U0, 0.0, 0.0])
    s.set_BC(1, BC_FLOW.outlet_pressure)
    s.rho_BC[1] = 1.0
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)

    v_init = np.zeros((nx, ny, 1, 3), dtype=np.float32)
    v_init[..., 0] = U0
    s.v.from_numpy(v_init)
    s.rho.from_numpy(np.ones((nx, ny, 1), dtype=np.float32))
    if args.method == "ibm":
        s.ibm.set_markers(markers, np.zeros_like(markers))
    else:
        s.psc.initialise_b()
    s.init_kernel()

    for _ in range(args.warmup):
        s.step()

    denom = 0.5 * 1.0 * U0 * U0 * D
    cd = []
    for step in range(args.sample):
        s.step()
        if step % 50 == 0:
            if args.method == "ibm":
                f = s.ibm.f_ibm.to_numpy()
                w = float(s.ibm.guo_factor[None])
                cd.append(float(-np.sum(f[..., 0]) * w / denom))
            else:
                cd.append(float(s.psc.body_force(0)[0] / denom))

    t0 = time.perf_counter()
    for _ in range(args.timing):
        s.step()
    ti.sync()
    sec_step = (time.perf_counter() - t0) / args.timing

    cd = np.asarray(cd, dtype=np.float64)
    row = {
        "method": args.method,
        "diameter": D,
        "re": args.re,
        "u0": U0,
        "nu": nu,
        "grid": [nx, ny],
        "steps": args.warmup + args.sample,
        "cd_mean": float(cd.mean()),
        "cd_std": float(cd.std()),
        "cd_last_mean": float(cd[-max(1, len(cd) // 2):].mean()),
        "ms_per_step": sec_step * 1e3,
        "mlups": nx * ny / sec_step / 1e6,
        "markers": None if markers is None else int(markers.shape[0]),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(row, fh, indent=2)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
