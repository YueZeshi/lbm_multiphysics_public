"""Short startup trial for the reconstructed 350 mm ax reactor schematic."""
import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CONFIG = ROOT / "configs/ax_qz_biomass_qz_350mm_schematic.yaml"
OUT = ROOT / "tests/docs/experiments/ax_qz_biomass_qz_350mm_trial_2026-10-30"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    out_dir = parser.parse_args().out
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run artifacts: {out_dir}")
    out_dir.mkdir(parents=True)
    cfg = load_config(str(CONFIG), plain=True)
    for key in ("vtk", "snapshot", "log"):
        cfg["outputControl"][key]["interval"] = 1e9
    logger = logging.getLogger("ax_350mm_trial")
    logger.setLevel(logging.ERROR)
    runner = SimulationRunner(cfg, logger)
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()
    solid = lb.solid.to_numpy().copy()
    nr, nz = solid.shape
    dx, dt = float(lb.dx), float(lb.dt)
    nsteps = int(cfg["timeControl"]["endTime"] / dt)
    r = (np.arange(nr) + 0.5) * dx
    z = np.arange(nz) * dx
    sample_columns = [j for j in (5, 100, 200, 360, 370, 380, 400, 600, 699) if j < nz]
    rho_hist, vel_hist, samples = [], [], []
    material_fields = {}
    for key in ("porosity", "coefDarcy", "rho_solid"):
        field = getattr(lb, key, None)
        if field is not None:
            try:
                material_fields[key] = field.to_numpy().copy()
            except (AttributeError, TypeError):
                pass
    tic = time.perf_counter()
    nonfinite_at = None
    for step in range(1, nsteps + 1):
        lb.step()
        rho = lb.rho.to_numpy().astype(np.float64)
        v = lb.v.to_numpy().astype(np.float64)
        fluid = solid < 1.0
        finite = np.isfinite(rho[fluid]).all() and np.isfinite(v[fluid]).all()
        rho_hist.append(rho)
        vel_hist.append(v[:, :, 1])
        speed = np.linalg.norm(v, axis=2)
        uz = v[:, :, 1]
        radial_weights = 2.0 * np.pi * r
        area_mean_uz = np.average(uz[fluid], weights=np.broadcast_to(radial_weights[:, None], (nr, nz))[fluid])
        def band_mean(z0, z1):
            j0, j1 = max(0, int(z0/dx)), min(nz, int(z1/dx))
            mask = fluid[:, j0:j1]
            if not np.any(mask):
                return None
            w = np.broadcast_to(radial_weights[:, None], mask.shape)
            return float(np.average(uz[:, j0:j1][mask], weights=w[mask]) * dx/dt)
        samples.append({
            "step": step,
            "time_s": step * dt,
            "finite_fluid_state": bool(finite),
            "rho_min": float(np.min(rho[fluid])),
            "rho_max": float(np.max(rho[fluid])),
            "max_speed_lu": float(np.max(speed[fluid])),
            "max_speed_m_s": float(np.max(speed[fluid]) * dx / dt),
            "section_uz_m_s": {str(j): float(np.average(uz[fluid[:, j], j], weights=radial_weights[fluid[:, j]]) * dx/dt)
                                for j in sample_columns if np.any(fluid[:, j])},
            "domain_area_weighted_uz_m_s": float(area_mean_uz * dx/dt),
            "zone_mean_uz_m_s": {
                "inlet_0_5mm": band_mean(0.0, 0.005),
                "chamber_5_180mm": band_mean(0.005, 0.180),
                "upper_wool_180_185mm": band_mean(0.180, 0.185),
                "bio_185_188mm": band_mean(0.185, 0.188),
                "lower_wool_188_193mm": band_mean(0.188, 0.193),
                "outlet_taper_200_350mm": band_mean(0.200, 0.350)},
        })
        if not finite:
            nonfinite_at = step
            break
    elapsed = time.perf_counter() - tic
    rho_arr, uz_arr = np.stack(rho_hist), np.stack(vel_hist)
    # LBM_ax stores porous occupancy in the solid fraction itself:
    # 0=fluid, 0<solid<1=porous skeleton, solid>=1=impermeable wall.
    material = np.zeros((nr, nz), dtype=np.uint8)
    material[solid >= 1.0] = 2
    material[(solid > 0.0) & (solid < 1.0)] = 1
    config_sha = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    report = {
        "case": "350 mm axisymmetric reactor reconstructed from schematic",
        "config": CONFIG.relative_to(ROOT).as_posix(),
        "config_sha256": config_sha,
        "source_mesh": "exp_33757.msh was not supplied; this is a dimension-based reconstruction, not a mesh import",
        "git_commit": __import__("subprocess").run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True, encoding="utf-8").stdout.strip(),
        "grid": {"nr": nr, "nz": nz, "cells": nr*nz, "dx_m": dx,
                 "radial_domain_m": nr*dx, "axial_domain_m": nz*dx,
                 "target_fluent_quad_cells": 33757},
        "model": {"collision": cfg["basic"].get("collision"),
                  "streaming": cfg["basic"].get("streaming"),
                  "precision": cfg["basic"].get("precision", "f32"),
                  "viscosity_m2_s": cfg["flowProperties"]["viscosity"]["value"],
                  "inlet_velocity_m_s": cfg["boundaryCondition"]["down"]["flow"]["velocity"][1]},
        "trial": {"steps_completed": len(samples), "requested_steps": nsteps,
                  "simulated_time_s": len(samples)*dt, "wall_clock_s": elapsed,
                  "seconds_per_step": elapsed/max(len(samples),1),
                  "nonfinite_first_step": nonfinite_at},
        "geometry_mask": {
            "mask_solid_cells": int(np.count_nonzero(solid >= 1.0)),
            "porous_cells": int(np.count_nonzero(material == 1)),
            "fluid_cells": int(np.count_nonzero(material == 0)),
            "inlet_open_radial_cells": int(np.count_nonzero(material[:, 0] == 0)),
            "wall_outer_row_cells": int(np.count_nonzero(material[-1] == 2)),
            "material_layer_axial_cells": {
                "upper_wool_180_185mm": [int(0.180/dx), int(0.185/dx)],
                "bio_185_188mm": [int(0.185/dx), int(0.188/dx)],
                "lower_wool_188_193mm": [int(0.188/dx), int(0.193/dx)]},
            "material_counts": {"fluid": int(np.count_nonzero(material == 0)),
                                "porous": int(np.count_nonzero(material == 1)),
                                "wall": int(np.count_nonzero(material == 2))}},
        "samples": samples,
        "note": "Inlet velocity 0.01 m/s was assumed from the related qz ax benchmark because the schematic gives no inlet speed. Short startup only, not steady-state verification.",
    }
    (out_dir / "trial_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "trial_fields.npz", rho=rho_arr, uz=uz_arr,
                        solid=solid, material=material, r_m=r, z_m=z,
                        **material_fields)
    extent = [z[0]*1e3, z[-1]*1e3, 0.0, nr*dx*1e3]
    fig, ax = plt.subplots(figsize=(15, 5), constrained_layout=True)
    ax.imshow(material, origin="lower", aspect="auto", interpolation="nearest",
              extent=extent, cmap=ListedColormap(["#dcecf7", "#79c99e", "#26394b"]),
              vmin=0, vmax=2)
    for x in (0.180, 0.185, 0.188, 0.193):
        ax.axvline(x*1e3, color="#d28a2e", linewidth=0.7, linestyle="--")
    ax.set(xlabel="Axial z (mm)", ylabel="Radius r (mm)",
           title="Actual loaded mask/material classes: fluid (blue), porous layer (green), wall (dark)")
    fig.savefig(out_dir / "actual_material_mask.png", dpi=170)
    plt.close(fig)
    speed = np.hypot(uz_arr[-1], lb.v.to_numpy()[:, :, 0].astype(np.float64)) * dx/dt
    speed[material == 2] = np.nan
    fig, ax = plt.subplots(figsize=(15, 5), constrained_layout=True)
    ax.imshow(speed, origin="lower", aspect="auto", interpolation="nearest",
              extent=extent, cmap="viridis")
    for x in (0.180, 0.185, 0.188, 0.193):
        ax.axvline(x*1e3, color="white", linewidth=0.7, linestyle="--")
    ax.set(xlabel="Axial z (mm)", ylabel="Radius r (mm)",
           title=f"Axial/radial speed magnitude at step {len(samples)} (m/s)")
    fig.colorbar(ax.images[0], ax=ax, label="Speed (m/s)")
    fig.savefig(out_dir / "velocity_final.png", dpi=170)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
