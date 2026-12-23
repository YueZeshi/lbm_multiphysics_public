"""Re=20 sphere wake flow comparison: LBM_ax meridional vs LBM3D.

This is a flow-field-only baseline. It deliberately does not report Cd.
Both geometries use a binary solid mask (`0=fluid`, `1=solid`) and the same
native solver initialization path; initialization is not used as a comparison
knob.

Usage:
  python scripts/compare_sphere_ax_3d_re20.py --steps 2000 --out output_sphere_re20
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

D = 24.0
R = D / 2.0
U = 0.05
RE = 20.0
NU = U * D / RE
DX = 1.0
DT = 1.0


def run_ax(steps: int, sample_interval: int = 100):
    nr, nz = 37, 240
    # Ball center is on the symmetry axis at r=0; r_field is staggered, so the
    # first fluid center is 0.5 dx.  The nominal geometric radius is unchanged.
    zc = 60.0
    s = LBM2DAxialSolver(Lx=nr - 1, Ly=nz, nz=nz, dx=DX, dt=DT,
                         isPoro=False, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.set_viscosity(NU)
    # Keep the strict axial viscosity compensation enabled: for this forced
    # Guo path it makes the requested nu the effective viscosity.
    s.set_BCs([BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet])
    s.set_v_BCs_value([[0, 0, 0], [0, 0, 0], [0, U, 0], [0, 0, 0]])
    s.set_rho_BCs_value([1, 1, 1, 1])
    r = (np.arange(nr) + 0.5) * DX
    z = np.arange(nz, dtype=float) * DX
    mask = ((r[:, None] ** 2 + (z[None, :] - zc) ** 2) <= R ** 2).astype(np.float32)
    s.init_field(s.solid, mask)
    s.rho.fill(1.0)
    s.init_simulation()
    s.v.fill([0.0, U, 0.0])
    s.v_raw.fill([0.0, U, 0.0])
    history = []
    for step in range(1, steps + 1):
        s.step()
        if step == 1 or step % sample_interval == 0 or step == steps:
            current = {"format": "ax", "s": z, "u_axial": s.v_raw.to_numpy()[:, :, 1],
                       "u_radial": s.v_raw.to_numpy()[:, :, 0], "rho": s.rho.to_numpy(),
                       "solid": s.solid.to_numpy()}
            history.append({"step": step, "metrics": _finite_metrics(current),
                            "regions": _regional_metrics(current)})
    return {
        "format": "ax",
        "shape": [nr, nz],
        "r": r,
        "s": z,
        "u_axial": s.v_raw.to_numpy()[:, :, 1],
        "u_radial": s.v_raw.to_numpy()[:, :, 0],
        "rho": s.rho.to_numpy(),
        "solid": s.solid.to_numpy(),
        "history": history,
    }


def run_3d(steps: int, sample_interval: int = 100, init_mode: str = "native"):
    # Use a 36-cell-radius cylinder in the exploratory CPU case.
    nx, ny, nz = 120, 80, 80
    cx, cy, cz = 36.0, 40.0, 40
    s = LBM3DSolver(X=nx, Y=ny, Z=nz, dx=DX, dt=DT,
                    isPoro=False, streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_viscosity(NU)
    s.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet, BC_FLOW.periodic,
               BC_FLOW.periodic, BC_FLOW.periodic, BC_FLOW.periodic])
    s.set_v_BCs_value([[U, 0, 0], [0, 0, 0], [0, 0, 0],
                       [0, 0, 0], [0, 0, 0], [0, 0, 0]])
    s.set_rho_BCs_value([1, 1, 1, 1, 1, 1])
    x = np.arange(nx, dtype=float)
    y = np.arange(ny, dtype=float)
    z = np.arange(nz, dtype=float)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    sphere_mask = (((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2) <= R ** 2)
    mask = sphere_mask.astype(np.float32)
    # Add circular-cylinder wall outside radius 36; periodic Cartesian faces
    Yc, Zc = np.meshgrid(y, z, indexing="ij")
    cylinder_mask = ((Yc - cy) ** 2 + (Zc - cz) ** 2 > 36.0 ** 2)
    mask[:, cylinder_mask] = 1.0
    s.init_simulation()
    s.init_field(s.solid, mask)
    solid_np = s.solid.to_numpy()
    if not np.array_equal(solid_np, mask):
        raise RuntimeError("LBM3D solid mask was not retained after initialization")
    s.init_field(s.v, np.full((nx, ny, nz, 3), [U, 0, 0], dtype=np.float32))
    history = []
    for step in range(1, steps + 1):
        s.step()
        if step == 1 or step % sample_interval == 0 or step == steps:
            vv = s.v.to_numpy()
            current = {"format": "3d", "s": x, "u_axial": vv[:, :, cz, 0],
                       "u_radial": vv[:, :, cz, 1], "rho": s.rho.to_numpy(),
                       "solid": solid_np}
            history.append({"step": step, "metrics": _finite_metrics(current),
                            "regions": _regional_metrics(current)})
    v = s.v.to_numpy()
    solid_np = s.solid.to_numpy()
    x_probe = int(round(cx + R + 12.0))
    return {
        "format": "3d",
        "shape": [nx, ny, nz],
        "s": x,
        "r": np.arange(ny, dtype=float) - cy,
        "u_axial": v[:, :, cz, 0],
        "u_radial": v[:, :, cz, 1],
        "u_plane": v[x_probe, :, :, 0],
        "solid_plane": solid_np[x_probe, :, :],
        "rho": s.rho.to_numpy(),
        "solid": solid_np,
        "history": history,
    }


def _finite_metrics(result):
    """Return fluid-only finite-field diagnostics used by the CLI baseline."""
    solid = result["solid"]
    axial_solid = solid
    if axial_solid.ndim != result["u_axial"].ndim:
        axial_solid = solid[:, :, solid.shape[2] // 2]
    fluid = solid < 0.5
    axial_fluid = axial_solid < 0.5
    rho = result["rho"][fluid]
    ua = result["u_axial"][axial_fluid]
    ur = result["u_radial"][axial_fluid]
    return {
        "rho_min": float(np.min(rho)),
        "rho_max": float(np.max(rho)),
        "rho_mean": float(np.mean(rho)),
        "u_axial_max": float(np.max(np.abs(ua))),
        "u_transverse_max": float(np.max(np.abs(ur))),
        "finite": bool(np.isfinite(rho).all() and np.isfinite(ua).all() and np.isfinite(ur).all()),
        "fluid_cells": int(fluid.sum()),
        "solid_cells": int((~fluid).sum()),
    }


def _regional_metrics(result):
    """Summarize upstream, obstacle, and downstream axial velocity regions."""
    s = result["s"]
    ua = result["u_axial"]
    solid = result["solid"]
    if result["format"] == "ax":
        fluid = solid < 0.5
        regions = (("upstream", s < 36), ("sphere_window", (s >= 36) & (s <= 84)),
                   ("downstream", s > 84))
        values = [(name, ua[:, sel][fluid[:, sel]]) for name, sel in regions]
    else:
        fluid = solid[:, :, solid.shape[2] // 2] < 0.5
        regions = (("upstream", s < 12), ("sphere_window", (s >= 24) & (s <= 48)),
                   ("downstream", s > 48))
        values = [(name, ua[sel, :][fluid[sel, :]]) for name, sel in regions]
    out = {}
    for name, values_i in values:
        out[name] = {"u_axial_mean": float(np.mean(values_i)),
                     "u_axial_abs_max": float(np.max(np.abs(values_i))),
                     "samples": int(values_i.size)}
    return out

def summarize_profiles(result):
    """Extract centerline and downstream radial profiles from final fields."""
    ua = result["u_axial"]
    ur = result["u_radial"]
    solid = result["solid"]
    if result["format"] == "ax":
        center = ua[0, :].copy()
        z_probe = int(round(60.0 + R + 12.0))
        transverse = ua[:, z_probe].copy()
        transverse[solid[:, z_probe] >= 0.5] = np.nan
        return {"centerline_s": result["s"], "centerline_u": center,
                "transverse_r": result["r"], "transverse_u": transverse,
                "max_ur": float(np.nanmax(np.abs(ur))), "probe_offset": 12.0}
    cy = ua.shape[1] // 2
    center = ua[:, cy].copy()
    plane_u = result["u_plane"]
    plane_solid = result["solid_plane"]
    yy, zz = np.meshgrid(np.arange(plane_u.shape[0]), np.arange(plane_u.shape[1]), indexing="ij")
    cy0 = (plane_u.shape[0] - 1) / 2.0
    cz0 = (plane_u.shape[1] - 1) / 2.0
    rr = np.sqrt((yy - cy0) ** 2 + (zz - cz0) ** 2)
    bins = np.arange(0.0, min(plane_u.shape) / 2.0 + 1.0, 1.0)
    radial = np.full(bins.size - 1, np.nan, dtype=np.float32)
    for b in range(radial.size):
        sel = (rr >= bins[b]) & (rr < bins[b + 1]) & (plane_solid < 0.5)
        if np.any(sel):
            radial[b] = np.mean(plane_u[sel])
    return {"centerline_s": result["s"], "centerline_u": center,
            "transverse_r": 0.5 * (bins[:-1] + bins[1:]),
            "transverse_u": radial, "max_ur": float(np.nanmax(np.abs(ur))),
            "probe_offset": 12.0}

def save_result(result, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    arrays = {k: v for k, v in result.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(os.path.join(out_dir, f"{result['format']}_fields.npz"), **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", default="output_sphere_re20")
    ap.add_argument("--sample-interval", type=int, default=100)
    ap.add_argument("--init-mode", choices=("native", "uniform"), default="native",
                    help="initial velocity mode; uniform is diagnostic only")
    args = ap.parse_args()
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.WARN)
    ax = run_ax(args.steps, args.sample_interval)
    save_result(ax, args.out)
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.WARN)
    d3 = run_3d(args.steps, args.sample_interval)
    save_result(d3, args.out)
    ax_profile = summarize_profiles(ax)
    d3_profile = summarize_profiles(d3)
    np.savez_compressed(
        os.path.join(args.out, "profiles.npz"),
        ax_centerline_u=ax_profile["centerline_u"],
        ax_centerline_s=ax_profile["centerline_s"],
        ax_transverse_r=ax_profile["transverse_r"],
        ax_transverse_u=ax_profile["transverse_u"],
        d3_centerline_u=d3_profile["centerline_u"],
        d3_centerline_s=d3_profile["centerline_s"],
        d3_transverse_r=d3_profile["transverse_r"],
        d3_transverse_u=d3_profile["transverse_u"],
    )
    meta = {"Re_nominal": RE, "D": D, "U": U, "nu": NU, "steps": args.steps,
            "ax_grid": [37, 240], "d3_grid": [120, 80, 80],
            "sphere_center_ax": [0.0, 60.0],
            "sphere_center_3d": [36.0, 40.0, 40.0],
            "channel_radius": 36.0,
            "transverse_bc_3d": "periodic with circular solid mask wall",
            "note": "flow-field baseline only; Cd not reported",
            "ax_metrics": _finite_metrics(ax), "d3_metrics": _finite_metrics(d3),
            "ax_regions": _regional_metrics(ax), "d3_regions": _regional_metrics(d3),
            "history": {"ax": ax["history"], "d3": d3["history"]},
            "sample_interval": args.sample_interval}
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
