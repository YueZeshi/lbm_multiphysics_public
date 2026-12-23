"""Matched planar-vs-axisymmetric open Poiseuille duct and outlet-length probe.

Both cases are force-driven, periodic axially for the fully-developed reference,
then open pressure-outlet versions at matched radius/height resolution. The
radius/height are deliberately represented by the same cell-centred profile
coordinates to compare shape; the planar duct is a slit with equal half-width.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import taichi as ti

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_MAX_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["TI_CPU_MULTI_THREAD"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import (  # noqa: E402
    BC_FLOW,
    COLLISION_MODEL,
    STREAMING_MODEL,
    ForceModel,
)


def metrics(u, rho, x, outlet_cols):
    rows = []
    for j in outlet_cols:
        y = u[:, j]
        design = np.column_stack((np.ones_like(x), -(x * x)))
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        fit = design @ coef
        denom = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum((y - fit) ** 2)) / max(denom, 1e-30)
        rows.append({"column": int(j), "u_min": float(y.min()), "u_max": float(y.max()),
                     "reverse_fraction": float(np.mean(y < 0)), "profile_R2": r2,
                     "macro_flux": float(np.sum(rho[:, j] * y))})
    return rows


def make_ax(nr, nz, nu, force, outlet):
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1., dt=1.,
                         streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall,
            BC_FLOW.periodic if not outlet else BC_FLOW.inlet,
            BC_FLOW.periodic if not outlet else BC_FLOW.outlet]
    s.visco = nu
    s.ext_f[None] = ti.Vector([0., 0. if outlet else force, 0.])
    if outlet:
        s.set_v_BC_value(2, [0., 0.01, 0.])
        s.set_rho_BC_value(2, 1.)
        s.set_rho_BC_value(3, 1.)
    s.rho.fill(1.)
    s.v.fill(0.)
    s.v_raw.fill(0.)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.)
    return s


def make_2d(n, nz, nu, force, outlet):
    s = LBM2DSolver(X=float(nz), Y=float(2 * n), Z=.001, dx=1., dt=1., name="matched2d")
    s.visco[None] = nu
    force_2d = 0. if outlet else force * 0.5
    s.ext_f[None] = ti.Vector([force_2d, 0., 0.])
    s.force_term_model = ForceModel.GUO
    s.init_python()
    s.set_BC(0, BC_FLOW.periodic if not outlet else BC_FLOW.inlet)
    s.set_BC(1, BC_FLOW.periodic if not outlet else BC_FLOW.outlet)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    if outlet:
        s.set_v_BC_value(0, [0.01, 0., 0.])
        s.set_rho_BC_value(0, 1.)
        s.set_rho_BC_value(1, 1.)
    s.init_kernel()
    s.init_simulation()
    return s


def run_one(kind, n, nz, nu, force, steps, outlet):
    s = make_ax(n, nz, nu, force, outlet) if kind == "ax" else make_2d(n, nz, nu, force, outlet)
    for _ in range(steps):
        s.step()
    if kind == "ax":
        rho = s.rho.to_numpy().astype(float)[:n, :]
        vel = s.v.to_numpy().astype(float)[:n, :, 1]
        r = s.r_field.to_numpy().astype(float)[:n]
        # Remove outer wall row: it is owned by radial wall closure, not z-face BC.
        rho, vel, x = rho[:-1], vel[:-1], r[:-1]
        columns = [nz - 4, nz - 3, nz - 2, nz - 1] if outlet else [nz // 2]
    else:
        rho0 = s.rho.to_numpy().astype(float)[:, :, 0]
        vel0 = s.v.to_numpy().astype(float)[:, :, 0, 0]
        # 2D coordinates are (axial x, transverse y); transpose to (y, x).
        rho, vel = rho0.T, vel0.T
        rho, vel = rho[1:-1], vel[1:-1]
        x = np.arange(1, rho0.shape[1] - 1, dtype=float) - (rho0.shape[1] - 1) / 2.0
        columns = [nz - 4, nz - 3, nz - 2, nz - 1] if outlet else [nz // 2]
    return {"solver": kind, "outlet": outlet, "steps": steps,
            "rho_range": [float(rho.min()), float(rho.max())],
            "samples": metrics(vel, rho, x, columns)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ti.init(arch=ti.cpu, offline_cache=True)
    n, nu, force = 17, .1, 2e-5
    results = []
    for nz in (64, 128):
        for kind in ("ax", "2d"):
            for outlet in (False, True):
                results.append(run_one(kind, n, nz, nu, force, a.steps, outlet))
    payload = {"design": {"radial_or_half_height_cells": n, "axial_lengths": [64, 128],
                           "nu_lu": nu, "force_lu": force,
                           "note": "Diagnostic comparison at matched nominal duct diameter/gap, viscosity and inlet mean speed (uniform inlet). Periodic reference is force-driven; open runs use a fixed velocity inlet and density outlet. AX wall row excluded from z-face-driven section metrics; 2D on-grid wall nodes excluded. AX ring area differs from planar area measure, so compare normalized profiles/reverse fractions, not raw flow-rate values. Poiseuille fits use each solver's geometric center coordinate."},
               "results": results}
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
