"""Compare a porous sphere in a circular tube with LBM_ax and LBM3D.

The comparison uses a periodic streamwise body-force setup so both solvers
share the same forcing semantics and avoid inlet/outlet discretisation noise.
The 2D axial case is the meridional (r,z) representation of the same sphere;
the 3D case is a Cartesian circular tube containing a spherical porous region.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import (
    BC_FLOW,
    COLLISION_MODEL,
    FLUID_STATE_EQUATION,
    PORO_MODEL,
    STREAMING_MODEL,
)

NU = 0.20
FORCE_REF = 2.0e-5 * 5.0**2
FORCE = 2.0e-5
DARCY = 0.30
FORCHHEIMER = 0.0
EPS = 0.40
R_TUBE = 5.0
R_SPHERE = 2.0
L_STREAM = 32


def configure_geometry(scale):
    global R_TUBE, R_SPHERE, L_STREAM, FORCE
    R_TUBE = float(scale)
    R_SPHERE = max(1.0, float(scale) / 2.0)
    L_STREAM = max(12, int(round(6.0 * scale)))
    FORCE = FORCE_REF / (R_TUBE * R_TUBE)


def _axial_mask(nr, nz, include_sphere=True):
    r = np.arange(nr, dtype=np.float64) + 0.5
    z = np.arange(nz, dtype=np.float64)
    rr, zz = np.meshgrid(r, z, indexing="ij")
    sphere = ((rr**2 + (zz - nz / 2.0) ** 2) <= R_SPHERE**2) if include_sphere else np.zeros_like(rr, dtype=bool)
    tube = rr <= R_TUBE
    solid = np.where(~tube, 1.0, np.where(sphere, 1.0 - EPS, 0.0))
    return r, z, solid.astype(np.float32)

def _cartesian_mask(nx, ny, nz, include_sphere=True):
    x = np.arange(nx, dtype=np.float64)
    y = np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0
    z = np.arange(nz, dtype=np.float64) - (nz - 1) / 2.0
    yy, zz = np.meshgrid(y, z, indexing="ij")
    tube = yy**2 + zz**2 <= R_TUBE**2
    xx, y3, z3 = np.meshgrid(x, y, z, indexing="ij")
    sphere = (((xx - nx / 2.0) ** 2 + y3**2 + z3**2) <= R_SPHERE**2) if include_sphere else np.zeros_like(xx, dtype=bool)
    solid = np.where(~tube[None, :, :], 1.0, np.where(sphere, 1.0 - EPS, 0.0))
    return x, y, z, solid.astype(np.float32)


def _region_metrics(values, solid, axis, center, weights=None):
    n = values.shape[axis]
    windows = {
        "upstream": (0, max(1, int(center - R_SPHERE - 2))),
        "sphere_window": (max(0, int(center - R_SPHERE)), min(n, int(center + R_SPHERE + 1))),
        "downstream": (min(n, int(center + R_SPHERE + 2)), n),
    }
    out = {}
    for name, (lo, hi) in windows.items():
        if hi <= lo:
            continue
        sl = [slice(None)] * values.ndim
        sl[axis] = slice(lo, hi)
        field = values[tuple(sl)]
        mask = solid[tuple(sl)] < 1.0
        sample = field[mask]
        if sample.size:
            if weights is None:
                mean_u = float(sample.mean())
            else:
                local_weights = np.broadcast_to(weights, values.shape)[tuple(sl)][mask]
                mean_u = float(np.sum(sample * local_weights) / np.sum(local_weights))
            out[name] = {"mean_u": mean_u, "samples": int(sample.size)}
    return out


def _effective_resistance(mean_u):
    return float(FORCE / mean_u) if abs(mean_u) > 1e-30 else float("inf")


def _metrics_ax(s, r, solid):
    u = s.v_raw.to_numpy()[:, :, 1]
    fluid = solid < 1.0
    weights = r[:, None]
    mean_u = float(np.sum(u * weights * fluid) / np.sum(weights * fluid))
    z_probe = int(round(L_STREAM / 2.0 + R_SPHERE + 2.0)) % solid.shape[1]
    profile = u[:, z_probe].copy()
    profile[solid[:, z_probe] >= 1.0] = np.nan
    rho = s.rho.to_numpy()
    regions = _region_metrics(u, solid, axis=1, center=L_STREAM / 2.0, weights=weights)
    return {
        "mean_axial_velocity": mean_u,
        "effective_resistance": _effective_resistance(mean_u),
        "centerline_probe_velocity": float(u[0, z_probe]),
        "downstream_profile": profile.tolist(),
        "regions": regions,
        "rho_min": float(np.min(rho[fluid])),
        "rho_max": float(np.max(rho[fluid])),
        "finite": bool(np.isfinite(u).all() and np.isfinite(rho).all()),
        "fluid_measure": float(np.sum(weights * fluid)),
    }


def _metrics_3d(s, x, y, z, solid):
    v = s.v.to_numpy()[..., 0]
    fluid = solid < 1.0
    mean_u = float(v[fluid].mean())
    x_probe = int(round(solid.shape[0] / 2.0 + R_SPHERE + 2.0)) % solid.shape[0]
    plane = v[x_probe].copy()
    plane[solid[x_probe] >= 1.0] = np.nan
    rho = s.rho.to_numpy()
    regions = _region_metrics(v, solid, axis=0, center=solid.shape[0] / 2.0)
    return {
        "mean_axial_velocity": mean_u,
        "effective_resistance": _effective_resistance(mean_u),
        "centerline_probe_velocity": float(v[x_probe, solid.shape[1] // 2, solid.shape[2] // 2]),
        "downstream_plane": plane.tolist(),
        "regions": regions,
        "rho_min": float(np.min(rho[fluid])),
        "rho_max": float(np.max(rho[fluid])),
        "finite": bool(np.isfinite(v).all() and np.isfinite(rho).all()),
        "fluid_measure": float(np.sum(fluid)),
    }


def run_ax(steps, include_sphere=True):
    nr, nz = int(R_TUBE + 1), L_STREAM
    s = LBM2DAxialSolver(Lx=nr - 1, Ly=nz, nz=nz, dx=1.0, dt=1.0,
                         isPoro=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_viscosity(NU)
    s.ext_f[None] = ti.Vector([0.0, FORCE, 0.0])
    r, z, solid = _axial_mask(nr, nz, include_sphere)
    s.solid.from_numpy(solid)
    s.coefDarcy.fill(DARCY)
    s.coefForchheimer.fill(FORCHHEIMER)
    s.poro_model = PORO_MODEL.DARCY
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    for _ in range(steps):
        s.step()
    return {"format": "2Dax", "grid": [nr, nz], "metrics": _metrics_ax(s, r, solid)}


def run_3d(steps, include_sphere=True):
    nx, ny, nz = L_STREAM, 2 * int(R_TUBE) + 2, 2 * int(R_TUBE) + 2
    s = LBM3DSolver(X=nx, Y=ny, Z=nz, dx=1.0, dt=1.0, isPoro=True,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_BCs([BC_FLOW.periodic, BC_FLOW.periodic, BC_FLOW.wall,
               BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall])
    s.eos = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    s.set_viscosity(NU)
    s.ext_f[None] = ti.Vector([FORCE, 0.0, 0.0])
    x, y, z, solid = _cartesian_mask(nx, ny, nz, include_sphere)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.solid.from_numpy(solid)
    s.coefDarcy.fill(DARCY)
    s.coefForchheimer.fill(FORCHHEIMER)
    s.poro_model = PORO_MODEL.DARCY
    s.init_simulation()
    s.solid.from_numpy(solid)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.init_kernel()
    s.set_time_lattice(1.0)
    s.tLattice = 0
    for _ in range(steps):
        s.step()
    return {"format": "3D", "grid": [nx, ny, nz], "metrics": _metrics_3d(s, x, y, z, solid)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--out", default="output_porous_sphere_ax_3d/compare.json")
    parser.add_argument("--scale", type=float, default=5.0)
    parser.add_argument("--no-sphere", action="store_true", help="remove the porous sphere for a tube-only baseline")
    args = parser.parse_args()
    configure_geometry(args.scale)
    include_sphere = not args.no_sphere
    ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False, log_level=ti.WARN)
    ax = run_ax(args.steps, include_sphere)
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False, log_level=ti.WARN)
    d3 = run_3d(args.steps, include_sphere)
    comparison = {
        "steps": args.steps,
        "include_sphere": include_sphere,
        "parameters": {"nu": NU, "force": FORCE, "darcy": DARCY,
                       "forchheimer": FORCHHEIMER, "porosity": EPS,
                       "tube_radius": R_TUBE, "sphere_radius": R_SPHERE},
        "ax": ax,
        "d3": d3,
        "mean_velocity_relative_difference": abs(
            ax["metrics"]["mean_axial_velocity"] /
            d3["metrics"]["mean_axial_velocity"] - 1.0),
        "probe_velocity_relative_difference": abs(
            ax["metrics"]["centerline_probe_velocity"] /
            d3["metrics"]["centerline_probe_velocity"] - 1.0),
        "finite": ax["metrics"]["finite"] and d3["metrics"]["finite"],
        "note": "AB/BGK periodic-force baseline; compare weighted macroscopic metrics, not raw grid points.",
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2)
    print(json.dumps(comparison, indent=2))
    assert comparison["finite"]


if __name__ == "__main__":
    main()
