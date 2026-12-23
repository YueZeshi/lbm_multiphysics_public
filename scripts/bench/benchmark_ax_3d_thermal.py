#!/usr/bin/env python3
"""Serialized 3-D sphere / axisymmetric thermal benchmark.

The benchmark is intentionally split into independent workers.  A worker process
initializes Taichi once, constructs one solver, runs one trajectory, and writes a
lossless ``.npz`` snapshot plus a human-readable ``.json`` summary.  The
``aggregate`` format reads the two snapshots and computes volume-weighted radial
errors without importing or initializing Taichi.

Examples::

    python scripts/benchmark_ax_3d_thermal.py --format 3d --exchange 100 \
        --steps 20 --output out/thermal-3d
    python scripts/benchmark_ax_3d_thermal.py --format ax --exchange 100 \
        --steps 20 --output out/thermal-ax
    python scripts/benchmark_ax_3d_thermal.py --format aggregate \
        --input-3d out/thermal-3d.npz --input-ax out/thermal-ax.npz \
        --output out/thermal-aggregate
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Keep worker thread counts bounded before importing Taichi/numpy.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

# ----------------------------- worker utilities -----------------------------

def _normalise(value: float, ref: float, scale: float) -> float:
    return (value - ref) / scale


def _sphere_mask_for_solver(s, radius: float) -> np.ndarray:
    x = np.asarray(s.x, dtype=np.float64)
    y = np.asarray(s.y, dtype=np.float64)
    z = np.asarray(s.z, dtype=np.float64)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    cx, cy, cz = (0.5 * (a[0] + a[-1]) for a in (x, y, z))
    return (((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2) <= radius**2).astype(np.float32)


def _ax_mask(nr: int, nz: int, dx: float, radius: float) -> np.ndarray:
    r = (np.arange(nr, dtype=np.float64) + 0.5) * dx
    z = np.arange(nz, dtype=np.float64) * dx
    zc = 0.5 * (z[0] + z[-1])
    return ((r[:, None]**2 + (z[None, :] - zc)**2) <= radius**2).astype(np.float32)


def _configure_3d(n: int, dx: float, dt: float, exchange: float, args):
    from LBM.LBM3D import LBM3DSolver

    # LBM3D receives the cell-count extent X=n*dx (coordinates 0..(n-1)dx).
    L = n * dx
    s = LBM3DSolver(
        X=L, Y=L, Z=L, dx=dx, dt=dt,
        name=f"benchmark_3d_h{exchange:g}", isThermal=True,
        isChemical=False, isPoro=True, isRadiation=args.radiation, collision_model=COLLISION_MODEL.BGK,
        streaming_model=(STREAMING_MODEL.AA if args.streaming == "AA" else STREAMING_MODEL.AB),
    )
    s.set_fluid_Trange([args.tref, args.tmax])
    s.set_solid_Trange([args.tref, args.tmax])
    s.set_fluid_thermal_diff(args.diffusivity)
    s.set_solid_thermal_diff(args.diffusivity)
    s.set_fluid_capacity(args.cp_fluid)
    s.set_solid_capacity(args.cp_solid)
    s.set_BCs([BC_FLOW.wall] * 6)
    for face in range(6):
        s.set_TF_BC(face, BC.fixedValue)
        s.set_TS_BC(face, BC.fixedValue)
        s.set_TF_BC_value(face, args.wall_temperature)
        s.set_TS_BC_value(face, args.wall_temperature)
    mask = _sphere_mask_for_solver(s, args.radius)
    s.set_porous_solid(mask, args.porosity, args.rho_solid, 1.0, exchange)
    if args.radiation:
        s.set_radiation_surface(mask, args.radiation_sv, args.emissivity)
        s.TS.Tambient[None] = args.wall_temperature
        s.TS.radiation_model = 1
    cold = _normalise(args.initial_fluid, args.tref, args.tmax - args.tref)
    hot = _normalise(args.initial_solid, args.tref, args.tmax - args.tref)
    s.TF.S.fill(cold)
    s.TS.S.from_numpy(np.where(mask > 0, hot, cold).astype(np.float32))
    # S must be populated before init_simulation: init reads S into distributions.
    s.init_simulation()
    return s, mask


def _configure_ax(n: int, dx: float, dt: float, exchange: float, args):
    from LBM.LBM_ax import LBM2DAxialSolver

    # LBM3D receives the cell-count extent X=n*dx and stores n coordinates
    # 0..(n-1)dx.  LBM_ax receives the coordinate span Lx=(n-1)dx and stores
    # staggered radial centers (i+1/2)dx.  With --length, both therefore cover
    # the same physical span while refinement changes only dx.
    if args.length is not None:
        ax_Lx = 0.5 * args.length
    else:
        ax_Lx = (n - 1) * dx
    s = LBM2DAxialSolver(
        Lx=ax_Lx, Ly=(n - 1) * dx, nz=n, dx=dx, dt=dt,
        name=f"benchmark_ax_h{exchange:g}", isThermal=True,
        isChemical=False, isPoro=True, isRadiation=args.radiation,
        streaming_model=(STREAMING_MODEL.AA if args.streaming == "AA" else STREAMING_MODEL.AB),
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 0
    s.rho.fill(1.0)
    s.set_viscosity(args.viscosity)
    s.set_fluid_Trange([args.tref, args.tmax])
    s.set_solid_Trange([args.tref, args.tmax])
    s.set_fluid_thermal_diff(args.diffusivity)
    s.set_solid_thermal_diff(args.diffusivity)
    s.set_fluid_capacity(args.cp_fluid)
    s.set_solid_capacity(args.cp_solid)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    s.set_TF_BC(0, BC.zeroGradient)
    s.set_TS_BC(0, BC.zeroGradient)
    for face in (1, 2, 3):
        s.set_TF_BC(face, BC.fixedValue)
        s.set_TS_BC(face, BC.fixedValue)
        s.set_TF_BC_value(face, args.wall_temperature)
        s.set_TS_BC_value(face, args.wall_temperature)
    mask = _ax_mask(s.nr, s.nz, dx, args.radius)
    cold = _normalise(args.initial_fluid, args.tref, args.tmax - args.tref)
    hot = _normalise(args.initial_solid, args.tref, args.tmax - args.tref)
    s.set_porous_solid(mask, args.porosity, args.rho_solid, 1.0, exchange)
    if args.radiation:
        s.set_radiation_surface(mask, args.radiation_sv, args.emissivity)
        s.TS_Tambient[None] = args.wall_temperature
        s.TS_isRadiation = True
    cold = _normalise(args.initial_fluid, args.tref, args.tmax - args.tref)
    s.TF_S.fill(cold)
    s.TS_S.from_numpy(np.where(mask > 0, hot, cold).astype(np.float32))
    s.init_simulation()
    return s, mask


def _physical_fields(fmt: str, solver):
    if fmt == "3d":
        tf = solver.TF.get_physical_value(solver.TF.S.to_numpy())
        ts = solver.TS.get_physical_value(solver.TS.S.to_numpy())
    else:
        tf = solver.TF.get_physical_value(solver.TF_S.to_numpy())
        ts = solver.TS.get_physical_value(solver.TS_S.to_numpy())
    return np.asarray(tf, dtype=np.float64), np.asarray(ts, dtype=np.float64)


def _total_heat(fmt: str, tf, ts, mask, args):
    solid = np.asarray(mask, dtype=np.float64)
    heat = np.where(solid > 0, args.rho_solid * args.cp_solid * ts,
                    args.rho_fluid * args.cp_fluid * tf)
    if fmt == "3d":
        return float(np.sum(heat) * args.dx**3)
    r = (np.arange(tf.shape[0], dtype=np.float64) + 0.5) * args.dx
    return float(np.sum(heat * (2.0 * np.pi * r[:, None] * args.dx**2)))


def _interface_masks(mask):
    solid = np.asarray(mask) > 0
    adjacent_solid = np.zeros_like(solid)
    adjacent_fluid = np.zeros_like(solid)
    # Non-periodic cardinal stencil: np.roll would incorrectly wrap wall faces.
    for axis in range(solid.ndim):
        src = [slice(None)] * solid.ndim
        dst = [slice(None)] * solid.ndim
        src[axis], dst[axis] = slice(1, None), slice(None, -1)
        adjacent_solid[tuple(dst)] |= solid[tuple(src)]
        adjacent_fluid[tuple(dst)] |= (~solid)[tuple(src)]
        src[axis], dst[axis] = slice(None, -1), slice(1, None)
        adjacent_solid[tuple(dst)] |= solid[tuple(src)]
        adjacent_fluid[tuple(dst)] |= (~solid)[tuple(src)]
    return solid & adjacent_fluid, (~solid) & adjacent_solid


def _interface_diagnostics(fmt: str, tf, ts, mask, coordinates):
    solid = np.asarray(mask) > 0
    solid_interface, fluid_shell = _interface_masks(mask)
    # The reported center is the nearest stored cell to the geometric center.
    if fmt == "3d":
        center = tuple(int(np.argmin(np.abs(np.asarray(coordinates[k]) -
                                           0.5 * (coordinates[k][0] + coordinates[k][-1]))))
                       for k in ("x", "y", "z"))
    else:
        center = (int(np.argmin(np.abs(np.asarray(coordinates["r"]) - coordinates["r"][0]))),
                  int(np.argmin(np.abs(np.asarray(coordinates["z"]) -
                                       0.5 * (coordinates["z"][0] + coordinates["z"][-1])))))
    return {
        "center_coordinates": [int(i) for i in center],
        "center_ts": float(ts[center]),
        "interface_ts": float(np.mean(ts[solid_interface])) if np.any(solid_interface) else float("nan"),
        "interface_tf": float(np.mean(tf[fluid_shell])) if np.any(fluid_shell) else float("nan"),
        "solid_cells": int(np.count_nonzero(solid)),
        "interface_solid_cells": int(np.count_nonzero(solid_interface)),
        "interface_fluid_cells": int(np.count_nonzero(fluid_shell)),
    }


def _output_paths(output: str) -> tuple[Path, Path]:
    path = Path(output)
    if path.suffix.lower() in {".npz", ".json"}:
        stem = path.with_suffix("")
    else:
        stem = path
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def run_worker(args) -> tuple[Path, Path]:
    import taichi as ti

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    if args.format == "3d":
        solver, mask = _configure_3d(args.n, args.dx, args.dt, args.exchange, args)
        coordinates = {"x": np.asarray(solver.x), "y": np.asarray(solver.y), "z": np.asarray(solver.z)}
    else:
        solver, mask = _configure_ax(args.n, args.dx, args.dt, args.exchange, args)
        coordinates = {"r": (np.arange(solver.nr, dtype=np.float64) + 0.5) * solver.dx,
                       "z": np.arange(solver.nz, dtype=np.float64) * solver.dx}

    tf0, ts0 = _physical_fields(args.format, solver)
    h0 = _total_heat(args.format, tf0, ts0, mask, args)
    exchange_power_initial, radiation_power_initial = _integrated_heat_rate(args.format, solver, mask, args)
    exchange_integral = 0.0
    radiation_integral = 0.0
    for _ in range(args.steps):
        solver.step()
        ep, rp = _integrated_heat_rate(args.format, solver, mask, args)
        exchange_integral += ep * float(args.dt)
        radiation_integral += rp * float(args.dt)
    tf, ts = _physical_fields(args.format, solver)
    hf = _total_heat(args.format, tf, ts, mask, args)
    exchange_power, radiation_power = _integrated_heat_rate(args.format, solver, mask, args)
    dt = float(args.dt)
    diagnostics = _interface_diagnostics(args.format, tf, ts, mask, coordinates)
    diagnostics.update({
        "format": args.format, "exchange": float(args.exchange),
        "radiation": bool(args.radiation), "radiation_sv": float(args.radiation_sv),
        "steps": int(args.steps), "total_heat_initial": h0,
        "total_heat_final": hf,
        "energy_error": (hf - h0) / max(abs(h0), 1e-30),
        "exchange_power_W": exchange_power,
        "radiation_power_W": radiation_power,
        "exchange_power_initial_W": exchange_power_initial,
        "radiation_power_initial_W": radiation_power_initial,
        "exchange_heat_estimate_J": 0.5 * (exchange_power_initial + exchange_power) * args.steps * dt,
        "radiation_heat_estimate_J": 0.5 * (radiation_power_initial + radiation_power) * args.steps * dt,
        "exchange_heat_integrated_J": exchange_integral,
        "radiation_heat_integrated_J": radiation_integral,
    })

    npz_path, json_path = _output_paths(args.output)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    solid_interface, fluid_shell = _interface_masks(mask)
    arrays = {"tf_initial": tf0, "ts_initial": ts0, "tf": tf, "ts": ts,
              "mask": np.asarray(mask, dtype=np.float32),
              "interface_solid": solid_interface.astype(np.uint8),
              "interface_fluid": fluid_shell.astype(np.uint8)}
    arrays.update(coordinates)
    np.savez_compressed(npz_path, **arrays)
    metadata = {"schema_version": 1, "parameters": vars(args), "diagnostics": diagnostics,
                "coordinate_convention": "3d solver coordinates; ax r=(i+0.5)dx,z=i*dx",
                "units": {"tf": "K", "ts": "K", "coordinates": "m", "mask": "binary"},
                "npz": str(npz_path), "arrays": sorted(arrays)}
    json_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(diagnostics, ensure_ascii=False))
    print(f"wrote {npz_path} and {json_path}")
    return npz_path, json_path


# ------------------------------ aggregation ---------------------------------

def _radial_average_volume(field, x, y, z):
    """Average all z planes into cell-centered radial bins."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    dx = float(np.mean(np.diff(x)))
    cx, cy = 0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1])
    X, Y = np.meshgrid(x, y, indexing="ij")
    radii = np.sqrt((X - cx)**2 + (Y - cy)**2)
    bins = (np.arange(field.shape[0], dtype=np.float64) + 0.5) * dx
    indices = np.floor(radii / dx).astype(np.int32)
    indices = np.clip(indices, 0, len(bins) - 1)
    out = np.zeros(len(bins), dtype=np.float64)
    counts = np.zeros(len(bins), dtype=np.float64)
    for k in range(field.shape[2]):
        np.add.at(out, indices.ravel(), field[:, :, k].ravel())
        np.add.at(counts, indices.ravel(), 1.0)
    return out / np.maximum(counts, 1.0), bins, counts


def _radial_average(field, x, y, z):
    plane_index = int(np.argmin(np.abs(z - 0.5 * (z[0] + z[-1]))))
    X, Y = np.meshgrid(x, y, indexing="ij")
    dx = float(np.mean(np.diff(x)))
    radii = np.sqrt((X - 0.5 * (x[0] + x[-1]))**2 + (Y - 0.5 * (y[0] + y[-1]))**2)
    bins = (np.arange(field.shape[0], dtype=np.float64) + 0.5) * dx
    indices = np.clip(np.floor(radii / dx + 0.5).astype(np.int32), 0, len(bins) - 1)
    out = np.zeros(len(bins), dtype=np.float64)
    counts = np.zeros(len(bins), dtype=np.float64)
    np.add.at(out, indices.ravel(), field[:, :, plane_index].ravel())
    np.add.at(counts, indices.ravel(), 1.0)
    return out / np.maximum(counts, 1.0), bins, counts


def _integrated_heat_rate(fmt: str, solver, mask, args):
    """Return instantaneous volumetric exchange/radiation powers from fields."""
    if not getattr(args, "radiation", False) and float(args.exchange) == 0.0:
        return 0.0, 0.0
    if fmt == "3d":
        solid = np.asarray(mask) > 0
        tf = solver.TF.get_physical_value(solver.TF.S.to_numpy())
        ts = solver.TS.get_physical_value(solver.TS.S.to_numpy())
        vol = np.full(tf.shape, args.dx**3, dtype=np.float64)
        ex_s = solver.TS.exchangeSurface.to_numpy()
        ex_h = solver.TS.exchangeCoef.to_numpy()
        rad_s = (solver.TS.radiation_surface.to_numpy() / args.dx
                 if hasattr(solver.TS, "radiation_surface") else np.zeros_like(tf))
        emis = (solver.TS.emissivity.to_numpy()
                if hasattr(solver.TS, "emissivity") else np.zeros_like(tf))
    else:
        solid = np.asarray(mask) > 0
        tf = solver.TF.get_physical_value(solver.TF_S.to_numpy())
        ts = solver.TS.get_physical_value(solver.TS_S.to_numpy())
        vol = _volume_weights(fmt, tf.shape, args.dx)
        ex_s = solver.TS_exchangeSurface.to_numpy()
        ex_h = solver.TS_exchangeCoef.to_numpy()
        rad_s = solver.TS_radiation_surface.to_numpy() / args.dx
        emis = solver.TS_emissivity.to_numpy()
    q_exchange = np.where(solid, ex_h * ex_s * (tf - ts), 0.0)
    q_radiation = np.where(solid, emis * 5.67e-8 * rad_s * (args.wall_temperature**4 - ts**4), 0.0)
    return float(np.sum(q_exchange * vol)), float(np.sum(q_radiation * vol))

def _volume_weights(fmt: str, shape, dx: float):
    if fmt == "3d":
        return np.full(shape, dx**3, dtype=np.float64)
    r = (np.arange(shape[0], dtype=np.float64) + 0.5) * dx
    return 2.0 * np.pi * r[:, None] * dx**2


def _solid_volume_3d(mask, dx):
    return float(np.count_nonzero(mask) * dx**3)


def _solid_volume_ax(mask, dx):
    r = (np.arange(mask.shape[0], dtype=np.float64) + 0.5) * dx
    return float(np.sum(mask * (2.0 * np.pi * r[:, None] * dx**2)))


def _equivalent_ax_radius(n, dx, target_volume):
    """Choose an ax radius whose *discrete annular* volume matches 3-D."""
    lo, hi = 0.0, 0.5 * (n - 1) * dx
    best = 0.0
    best_err = float("inf")
    for radius in np.linspace(lo, hi, 2001):
        vol = _solid_volume_ax(_ax_mask(n, dx, radius), dx)
        err = abs(vol - target_volume)
        if err < best_err:
            best, best_err = radius, err
    return float(best)


def _weighted_error(a, b, weights):
    delta = np.asarray(a) - np.asarray(b)
    w = np.asarray(weights, dtype=np.float64)
    w /= max(float(np.sum(w)), 1.0)
    return {"l2": float(np.sqrt(np.sum(w * delta**2))), "linf": float(np.max(np.abs(delta)))}


def run_aggregate(args):
    p3 = Path(args.input_3d)
    pa = Path(args.input_ax)
    with np.load(p3) as d3, np.load(pa) as da:
        tf3, ts3, mask3 = d3["tf"], d3["ts"], d3["mask"]
        tfa, tsa, maska = da["tf"], da["ts"], da["mask"]
        if tf3.ndim != 3 or tfa.ndim != 2 or ts3.shape != tf3.shape or tsa.shape != tfa.shape:
            raise ValueError("worker fields have invalid 3d/ax shapes")
        avg_tf, radii, counts = _radial_average_volume(tf3, d3["x"], d3["y"], d3["z"])
        avg_ts, _, _ = _radial_average_volume(ts3, d3["x"], d3["y"], d3["z"])
        ax_tf = np.average(tfa, axis=1, weights=np.ones(tfa.shape[1]))
        ax_ts = np.average(tsa, axis=1, weights=np.ones(tsa.shape[1]))
        n = min(len(avg_tf), len(ax_tf))
        valid = (counts[:n] > 0.0)
        if not np.any(valid):
            raise ValueError("3-D radial profile contains no occupied bins")
        w = counts[:n][valid]
        errors = {"weighted_l2_ts": _weighted_error(avg_ts[:n][valid], ax_ts[:n][valid], w)["l2"],
                  "weighted_linf_ts": _weighted_error(avg_ts[:n][valid], ax_ts[:n][valid], w)["linf"],
                  "weighted_l2_tf": _weighted_error(avg_tf[:n][valid], ax_tf[:n][valid], w)["l2"],
                  "weighted_linf_tf": _weighted_error(avg_tf[:n][valid], ax_tf[:n][valid], w)["linf"]}
        volume3 = _solid_volume_3d(mask3, float(np.mean(np.diff(d3["x"]))))
        volumea = _solid_volume_ax(maska, float(np.mean(np.diff(da["r"]))))
        payload = {"format": "aggregate", "input_3d": str(p3), "input_ax": str(pa),
                   "errors": errors, "geometry": {"solid_volume_3d": volume3,
                   "solid_volume_ax": volumea,
                   "volume_ratio_ax_to_3d": volumea / max(volume3, 1e-30)},
                   "profile": {"radius": radii[:n].tolist(),
                   "3d_ring_count": counts[:n].tolist(), "ts_3d_ring_average": avg_ts[:n].tolist(),
                   "ts_ax_z_average": ax_ts[:n].tolist(), "tf_3d_ring_average": avg_tf[:n].tolist(),
                   "tf_ax_z_average": ax_tf[:n].tolist()},
                   "mask_cells": {"3d": int(np.count_nonzero(mask3)), "ax": int(np.count_nonzero(maska))}}
    _, json_path = _output_paths(args.output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    print(f"wrote {json_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--format", choices=("3d", "ax", "aggregate"), required=True)
    p.add_argument("--exchange", type=float, default=100.0, help="worker exchange coefficient")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--output", required=True, help="output stem (or .npz/.json path)")
    p.add_argument("--input-3d", help="aggregate: 3-D worker .npz")
    p.add_argument("--input-ax", help="aggregate: axisymmetric worker .npz")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--dx", type=float, default=1e-3)
    p.add_argument("--length", type=float, default=None,
                   help="fixed physical coordinate span; dx is derived as length/(n-1)")
    p.add_argument("--dt", type=float, default=None)
    p.add_argument("--t-end", type=float, default=None,
                   help="fixed physical end time; derives dt and steps from --lu-diff")
    p.add_argument("--lu-diff", type=float, default=0.03,
                   help="target lattice diffusivity alpha*dt/dx^2")
    p.add_argument("--radius", type=float, default=None)
    p.add_argument("--tref", type=float, default=300.0)
    p.add_argument("--tmax", type=float, default=1300.0)
    p.add_argument("--wall-temperature", type=float, default=300.0)
    p.add_argument("--initial-fluid", type=float, default=300.0)
    p.add_argument("--initial-solid", type=float, default=800.0)
    p.add_argument("--diffusivity", type=float, default=3e-3)
    p.add_argument("--viscosity", type=float, default=0.1)
    p.add_argument("--cp-fluid", type=float, default=1000.0)
    p.add_argument("--cp-solid", type=float, default=1500.0)
    p.add_argument("--rho-fluid", type=float, default=1.185)
    p.add_argument("--rho-solid", type=float, default=400.0)
    p.add_argument("--porosity", type=float, default=0.0)
    p.add_argument("--streaming", choices=("AB", "AA"), default="AB")
    p.add_argument("--radiation", action="store_true",
                   help="enable surface-uniform radiation in worker")
    p.add_argument("--emissivity", type=float, default=0.8)
    p.add_argument("--radiation-sv", type=float, default=100.0)
    args = p.parse_args()
    if args.format != "aggregate":
        if args.n < 5:
            p.error("worker requires --n >= 5")
        if args.length is not None:
            if args.length <= 0.0:
                p.error("--length must be positive")
            args.dx = args.length / (args.n - 1)
        if args.t_end is not None:
            if args.t_end <= 0.0 or args.lu_diff <= 0.0:
                p.error("--t-end and --lu-diff must be positive")
            args.dt = args.lu_diff * args.dx**2 / args.diffusivity
            args.steps = max(1, int(round(args.t_end / args.dt)))
        elif args.dt is None:
            args.dt = 1e-5
        if args.steps < 0:
            p.error("worker requires --steps >= 0")
        if args.radius is None:
            args.radius = (0.25 * args.length if args.length is not None
                           else 0.25 * (args.n - 1) * args.dx)
    elif not args.input_3d or not args.input_ax:
        p.error("aggregate requires --input-3d and --input-ax")
    return args


def main():
    args = parse_args()
    if args.format == "aggregate":
        run_aggregate(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
