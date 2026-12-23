"""Bitwise A/B for the AB empty-launch cleanup (2026-12-14).

Compares a pre-edit source tree (snapshot) with the current tree on the exact
subset the host gate targets: all-periodic pure-flow 2D/3D, where the NEE BC
tail compiles to nothing.  Also runs an active-leg control (one wall face) so
the gate's liveness is demonstrated: the BC tail still runs and stamps rho/v.

Usage:
    python scripts/experiments/ab_empty_launch_bitwise.py --tree <path-to-src> --out <json>
Each tree is run in its own process; compare the two JSON field digests.
"""
import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np


def _digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _run_3d(periodic):
    import taichi as ti

    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC_FLOW

    ti.init(arch=ti.cpu, default_fp=ti.f64)
    nx, ny, nz, dx, dt = 8, 6, 6, 2e-4, 5e-5
    s = LBM3DSolver(nx * dx, ny * dx, nz * dx, dx, dt, "ab_empty_3d")
    for f in range(6):
        s.set_BC(f, BC_FLOW.periodic if periodic or f != 2 else BC_FLOW.wall)
    s.set_viscosity(3e-5)
    s.ext_f[None] = ti.Vector([1e-4, 0.0, 0.0])
    s.init_simulation()
    for _ in range(30):
        s.step()
    out = {"rho": _digest(s.rho.to_numpy()), "v": _digest(s.v.to_numpy())}
    for k in (0, 3, 8, 18):
        out[f"f_comp_{k}"] = _digest(s.f_comp[k].to_numpy())
    peak = float(np.abs(s.v.to_numpy()).max())
    return out, peak


def _run_2d(periodic):
    import taichi as ti

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW

    ti.init(arch=ti.cpu, default_fp=ti.f64)
    nx, ny, dx, dt = 12, 8, 2e-4, 5e-5
    s = LBM2DSolver(nx * dx, ny * dx, dx=dx, dt=dt, name="ab_empty_2d")
    for f in range(4):
        s.set_BC(f, BC_FLOW.periodic if periodic or f != 2 else BC_FLOW.wall)
    s.set_viscosity(3e-5)
    s.ext_f[None] = ti.Vector([1e-4, 0.0, 0.0])
    s.init_simulation()
    for _ in range(30):
        s.step()
    out = {"rho": _digest(s.rho.to_numpy()), "v": _digest(s.v.to_numpy())}
    for k in (0, 3, 8):
        out[f"f_comp_{k}"] = _digest(s.f_comp[k].to_numpy())
    peak = float(np.abs(s.v.to_numpy()).max())
    return out, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, help="absolute path to a `src` directory")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = pathlib.Path(args.tree).resolve()
    sys.path.insert(0, str(root.parent))
    result = {}
    for dim in ("3d", "2d"):
        for periodic in (True, False):
            fn = _run_3d if dim == "3d" else _run_2d
            try:
                fields, peak = fn(periodic)
                result[f"{dim}_{'periodic' if periodic else 'wall'}"] = {
                    "fields": fields, "peak_u": peak, "finite": bool(np.isfinite(peak)),
                }
            except Exception as exc:  # noqa: BLE001 - report, do not mask
                result[f"{dim}_{'periodic' if periodic else 'wall'}"] = {
                    "error": f"{type(exc).__name__}: {exc}",
                }
    pathlib.Path(args.out).write_text(
        json.dumps({"tree": str(root), "result": result}, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
