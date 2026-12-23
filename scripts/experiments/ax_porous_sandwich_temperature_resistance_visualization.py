"""Visualize AX flow/density at temperature and porous-resistance levels.

Thermal transport is enabled with chemistry and all reaction/mass sources off.
The requested initial fluid/solid temperatures are independently controllable.
The diagnostic exchange coefficient and surface factor are explicit probes, not
material-calibrated values. Constant viscosity is retained; this is a controlled
sensitivity plot, not a temperature-dependent material model.
"""
import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs/ax_qz_biomass_three_layer_pyrolysis_KC_screening.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--temperatures", default="688,800,1000")
    ap.add_argument("--scales", default="0,0.1,1")
    ap.add_argument("--lane", choices=("darcy", "darcy-high"), default="darcy-high")
    ap.add_argument("--zero-exchange", action="store_true", help="disable solid-fluid heat exchange for an isolation probe")
    ap.add_argument("--zero-flow", action="store_true", help="replace flow inlet/outlet with stationary walls while retaining thermal BCs")
    ap.add_argument("--initial-tf", type=float, help="initial fluid temperature K; default is each --temperatures value")
    ap.add_argument("--initial-ts", type=float, help="initial solid temperature K; default is each --temperatures value")
    ap.add_argument("--exchange-coef", type=float, default=2.0, help="explicit porous heat-transfer coefficient; multiplied by configured exchangeSurface")
    ap.add_argument("--exchange-surface", type=float, default=1000.0, help="explicit porous volumetric-area factor")
    ap.add_argument("--adiabatic-scalars", action="store_true", help="set all TF/TS faces to zeroGradient for a closed thermal inventory baseline")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner

    temperatures = [float(x) for x in args.temperatures.split(",")]
    scales = [float(x) for x in args.scales.split(",")]
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    arrays = {}
    z = r = None
    dx = dt = None
    for temp in temperatures:
        for scale in scales:
            cfg = load_config(str(BASE), plain=True)
            cfg["basic"]["name"] = f"ax_visual_T{temp:g}_D{scale:g}"
            cfg["flowProperties"]["openZScalarBC"] = True
            cfg["flowProperties"]["openZScalarSecondOrder"] = True
            cfg["basic"]["pyroMassSource"] = False
            cfg["basic"]["pyroMassSourceEnthalpy"] = False
            cfg["module"]["temperature"] = True
            cfg["module"]["chemistry"] = False
            cfg.pop("chemicalProperties", None)
            cfg["initialCondition"].pop("chemical", None)
            for side in cfg["boundaryCondition"].values():
                side.pop("chemical", None)
            thermal = cfg["initialCondition"]["thermal"]
            initial_tf = temp if args.initial_tf is None else args.initial_tf
            initial_ts = temp if args.initial_ts is None else args.initial_ts
            thermal["T"] = temp
            thermal["TF"] = initial_tf
            thermal["TS"] = initial_ts
            for side in cfg["boundaryCondition"].values():
                for key in ("thermalFluid", "thermalSolid"):
                    bc = side.get(key)
                    if isinstance(bc, dict) and bc.get("type") == "fixedValue":
                        bc["value"] = temp
            if args.adiabatic_scalars:
                for side in cfg["boundaryCondition"].values():
                    side["thermalFluid"] = {"type": "zeroGradient"}
                    side["thermalSolid"] = {"type": "zeroGradient"}
            if args.zero_flow:
                cfg["boundaryCondition"]["down"]["flow"] = {"type": "wall"}
                cfg["boundaryCondition"]["up"]["flow"] = {"type": "wall"}
            for region in cfg["initialCondition"]["solid"].values():
                region["darcy"] *= scale
                region["porousModel"] = args.lane
                region["exchangeCoef"] = args.exchange_coef
                region["exchangeSurface"] = 0.0 if args.zero_exchange else args.exchange_surface
                region["exchangeCoef"] = 0.0 if args.zero_exchange else args.exchange_coef
            cfg["timeControl"]["endTime"] = args.steps * cfg["timeControl"]["DT"]
            for key in ("log", "vtk", "snapshot"):
                if key in cfg["outputControl"]:
                    cfg["outputControl"][key]["interval"] = 1e9
            runner = SimulationRunner(cfg, logging.getLogger(f"ax-vis-T{temp:g}-D{scale:g}"))
            runner.mode = "verify"
            runner._load_all()
            runner._load_initial()
            lb = runner.lb
            lb.init_simulation()
            dx, dt = float(lb.dx), float(lb.dt)
            r = lb.r_field.to_numpy().astype(np.float64)[:lb.nr]
            z = np.arange(lb.nz, dtype=np.float64) * dx
            rho = lb.rho.to_numpy().astype(np.float32)
            v = lb.v.to_numpy().astype(np.float32)
            uz = v[:, :, 1] * (dx / dt)
            ur = v[:, :, 0] * (dx / dt)
            tf_s = lb.TF_S.to_numpy().astype(np.float32)
            ts_s = lb.TS_S.to_numpy().astype(np.float32)
            tf_initial = lb.TF_v_ref + tf_s * lb.TF_v_scale
            ts_initial = lb.TS_v_ref + ts_s * lb.TS_v_scale
            initial_tf_range = [float(np.nanmin(tf_initial)), float(np.nanmax(tf_initial))]
            initial_ts_range = [float(np.nanmin(ts_initial)), float(np.nanmax(ts_initial))]
            initial_uz_max = float(np.nanmax(np.abs(uz)))
            initial_rho_range = [float(np.nanmin(rho)), float(np.nanmax(rho))]
            initial_rho_field = rho.copy()
            initial_solid = lb.solid.to_numpy().astype(np.float32)
            initial_rhos = lb.rhos.to_numpy().astype(np.float32)
            initial_tf_field = tf_initial.copy()
            initial_ts_field = ts_initial.copy()
            for _ in range(args.steps):
                lb.step()
            rho = lb.rho.to_numpy().astype(np.float32)
            v = lb.v.to_numpy().astype(np.float32)
            uz = v[:, :, 1] * (dx / dt)
            ur = v[:, :, 0] * (dx / dt)
            tf_s = lb.TF_S.to_numpy().astype(np.float32)
            ts_s = lb.TS_S.to_numpy().astype(np.float32)
            tf = lb.TF_v_ref + tf_s * lb.TF_v_scale
            ts = lb.TS_v_ref + ts_s * lb.TS_v_scale
            stem = f"T{temp:g}_D{scale:g}"
            arrays[f"rho_{stem}"] = rho
            arrays[f"uz_{stem}"] = uz
            arrays[f"ur_{stem}"] = ur
            arrays[f"TF_{stem}"] = tf
            arrays[f"TS_{stem}"] = ts
            eps = np.clip(1.0 - lb.solid.to_numpy().astype(np.float32), 0, 1)
            fluid = eps > 0
            finite = fluid & np.isfinite(rho) & np.isfinite(uz)
            outlet_active = finite[:, -1]
            outlet_weights = 2 * np.pi * r[outlet_active] * dx
            outlet_u = uz[outlet_active, -1]
            outlet_rho = rho[outlet_active, -1]
            outlet_backflow = (
                float(np.sum(outlet_weights[outlet_u < 0]) / np.sum(outlet_weights))
                if outlet_active.any() else None
            )
            inlet_flux = float(np.sum(2 * np.pi * r * dx * rho[:, 0] * uz[:, 0]))
            outlet_flux = float(np.sum(2 * np.pi * r * dx * rho[:, -1] * uz[:, -1]))
            inlet_T_flux = float(np.sum(2 * np.pi * r * dx * rho[:, 0] * uz[:, 0] * tf[:, 0]))
            outlet_T_flux = float(np.sum(2 * np.pi * r * dx * rho[:, -1] * uz[:, -1] * tf[:, -1]))
            outlet_outflow = float(np.sum(outlet_weights[outlet_u > 0] * outlet_rho[outlet_u > 0] * outlet_u[outlet_u > 0]))
            outlet_inflow = float(np.sum(outlet_weights[outlet_u < 0] * outlet_rho[outlet_u < 0] * outlet_u[outlet_u < 0]))
            column_flux = np.sum(2 * np.pi * r[:, None] * dx * rho * uz, axis=0)
            cell_volume = 2.0 * np.pi * r[:, None] * dx * dx
            ring_volume = float(np.sum(cell_volume) * lb.nz)
            initial_tf_mean = float(np.sum(cell_volume * tf_initial) / ring_volume)
            ring_inventory = float(np.sum(cell_volume * (tf - tf_initial)))
            final_tf_mean = float(np.sum(cell_volume * tf) / ring_volume)
            final_solid = lb.solid.to_numpy().astype(np.float64)
            final_rhos = lb.rhos.to_numpy().astype(np.float64)
            eps_initial = np.clip(1.0 - initial_solid.astype(np.float64), 0.0, 1.0)
            eps_final = np.clip(1.0 - final_solid, 0.0, 1.0)
            cp_f = float(lb.TF_capacity)
            cp_s = float(lb.TS_capacity)
            fluid_initial_capacity = initial_rho_field.astype(np.float64) * eps_initial
            fluid_final_capacity = rho.astype(np.float64) * eps_final
            solid_initial_capacity = np.where(
                initial_rhos > float(lb.tol), initial_rhos.astype(np.float64), 0.0
            )
            solid_final_capacity = np.where(final_rhos > float(lb.tol), final_rhos, 0.0)
            tf_i = initial_tf_field.astype(np.float64)
            ts_i = initial_ts_field.astype(np.float64)
            tf_f = tf.astype(np.float64)
            ts_f = ts.astype(np.float64)
            h_f_initial = float(np.sum(cell_volume * fluid_initial_capacity * cp_f * tf_i))
            h_f_final = float(np.sum(cell_volume * fluid_final_capacity * cp_f * tf_f))
            h_s_initial = float(np.sum(cell_volume * solid_initial_capacity * cp_s * ts_i))
            h_s_final = float(np.sum(cell_volume * solid_final_capacity * cp_s * ts_f))
            tf_argmax = np.unravel_index(int(np.nanargmax(tf)), tf.shape)
            cases.append({
                "temperature_set_K": temp, "initial_TF_set_K": initial_tf,
                "initial_TS_set_K": initial_ts, "fixed_boundary_set_K": temp,
                "darcy_scale": scale, "lane": args.lane,
                "steps": args.steps, "time_s": args.steps * dt,
                "initial_TF_range_K": initial_tf_range,
                "initial_TS_range_K": initial_ts_range,
                "initial_abs_uz_max_m_s": initial_uz_max,
                "initial_rho_range": initial_rho_range,
                "rho_min": float(np.nanmin(rho[finite])), "rho_max": float(np.nanmax(rho[finite])),
                "uz_abs_max_m_s": float(np.nanmax(np.abs(uz[finite]))),
                "outlet_backflow_ring_fraction": outlet_backflow,
                "lattice_density_weighted_volume_flow_in_proxy_m3_s": inlet_flux,
                "lattice_density_weighted_volume_flow_out_proxy_m3_s": outlet_flux,
                "lattice_density_weighted_volume_flow_out_in_ratio": outlet_flux / inlet_flux if abs(inlet_flux) > 1e-30 else None,
                "lattice_density_weighted_volume_flow_column_min_proxy_m3_s": float(np.min(column_flux)),
                "lattice_density_weighted_volume_flow_column_max_proxy_m3_s": float(np.max(column_flux)),
                "outlet_forward_lattice_density_weighted_flow_proxy_m3_s": outlet_outflow,
                "outlet_backflow_lattice_density_weighted_signed_flow_proxy_m3_s": outlet_inflow,
                "inlet_lattice_rho_u_T_field_flow_proxy": inlet_T_flux,
                "outlet_lattice_rho_u_T_field_flow_proxy": outlet_T_flux,
                "TF_min_K": float(np.nanmin(tf)), "TF_max_K": float(np.nanmax(tf)),
                "TF_inventory_reference_K": initial_tf,
                "TF_initial_ring_mean_K": initial_tf_mean,
                "TF_ring_mean_K": final_tf_mean,
                "TF_field_volume_delta_from_initial_K_m3": ring_inventory,
                "TF_field_volume_delta_normalized_K_m3": ring_inventory / ring_volume,
                "fluid_capacity_integral_delta_proxy": h_f_final - h_f_initial,
                "solid_capacity_integral_delta_proxy": h_s_final - h_s_initial,
                "TF_argmax_rz_mm": [float(r[tf_argmax[0]] * 1000.0), float(z[tf_argmax[1]] * 1000.0)],
                "TS_min_K": float(np.nanmin(ts)), "TS_max_K": float(np.nanmax(ts)),
                "fluid_cells_finite": int(finite.sum()),
            })
            print(f"T={temp:g} K Dscale={scale:g}: rho=[{cases[-1]['rho_min']:.4g},{cases[-1]['rho_max']:.4g}] "
                  f"|uz|max={cases[-1]['uz_abs_max_m_s']:.4g} m/s", flush=True)
            del runner, lb
    data_path = out / "fields.npz"
    np.savez_compressed(data_path, z_m=z, r_m=r, dx_m=dx, dt_s=dt, **arrays)
    import subprocess
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True,
            text=True, encoding="utf-8",
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--", str(Path(__file__).relative_to(ROOT))],
            cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8",
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unavailable", None
    manifest = {
        "script_sha256": script_sha256,
        "git_head": revision,
        "script_worktree_dirty": dirty,
        "case": "AX three-layer temperature x Darcy visual sensitivity",
        "source_config": "configs/ax_qz_biomass_three_layer_pyrolysis_KC_screening.yaml",
        "temperature_K": temperatures, "darcy_scales": scales, "lane": args.lane,
        "cli_parameters": {
            "steps": args.steps, "temperatures": temperatures, "scales": scales,
            "lane": args.lane, "zero_exchange": args.zero_exchange,
            "zero_flow": args.zero_flow, "initial_tf_K": args.initial_tf,
            "initial_ts_K": args.initial_ts, "adiabatic_scalars": args.adiabatic_scalars,
            "exchange_coef": args.exchange_coef, "exchange_surface": args.exchange_surface,
            "fixed_boundary_T_K": temperatures,
            "scalar_boundary_mode": "all zeroGradient" if args.adiabatic_scalars else "configured inlet/wall fixedValue; outlet zeroGradient",
        },
        "open_z_scalar_bc": True, "open_z_scalar_second_order": True,
        "solid_fluid_heat_exchange": "disabled" if args.zero_exchange else "explicit diagnostic coefficient",
        "exchange_coef_W_m2K": args.exchange_coef,
        "exchange_surface_factor": 0.0 if args.zero_exchange else args.exchange_surface,
        "exchange_product_used_by_kernel": 0.0 if args.zero_exchange else args.exchange_coef * args.exchange_surface,
        "exchange_note": "loader occupancy-scales exchangeSurface once; explicit diagnostic parameters are not material calibration",
        "flow_drive": "disabled; z faces stationary walls" if args.zero_flow else "baseline inlet and pressure outlet",
        "scalar_boundary_mode": "all zeroGradient (closed inventory probe)" if args.adiabatic_scalars else "configured inlet/wall fixedValue; pressure-outlet zeroGradient",
        "viscosity_model": "constant 1.5e-5 m2/s; no temperature-dependent viscosity",
        "initial_temperature_control": {"TF_K": args.initial_tf, "TS_K": args.initial_ts, "default": "both follow temperature setpoint"},
        "energy_inventory_method": "capacity-weighted macro-temperature proxy: sum(rho_lattice*eps*cp_f*T_F*dV)+sum(rhos*cp_s*T_S*dV); density/capacity physical mapping is not validated, so values are not reported as joules and are not an energy-closure claim",
        "flux_diagnostic_method": "cell-centred sum(2*pi*r*dr*rho_lattice*u_z) proxy; rho_lattice is dimensionless, so this is not SI mass flow or face-population flux; rho_lattice*u_z*T is not enthalpy flux",
        "boundary_conditions": {"axis": "zeroGradient", "outer_radial_wall": "zeroGradient" if args.adiabatic_scalars else "fixedValue(T_set)", "z_inlet": "zeroGradient" if args.adiabatic_scalars else "fixedValue(T_set)", "z_pressure_outlet": "zeroGradient + openZScalarBC"},
        "fields_npz": data_path.name, "cases": cases,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nr, nz = arrays[f"rho_T{temperatures[0]:g}_D{scales[0]:g}"].shape[:2]
    extent = [z[0]*1000, z[-1]*1000, r[0]*1000, r[-1]*1000]
    fig, axs = plt.subplots(len(temperatures), len(scales)*3, figsize=(4.2*len(scales)*3, 3.3*len(temperatures)), squeeze=False, constrained_layout=True)
    for i, temp in enumerate(temperatures):
        for j, scale in enumerate(scales):
            stem = f"T{temp:g}_D{scale:g}"
            fields = [(arrays[f"uz_{stem}"], "Axial velocity $u_z$ [m/s]", "coolwarm", None),
                      (arrays[f"rho_{stem}"], "Lattice density $\\rho$ [-]", "viridis", None),
                      (arrays[f"TF_{stem}"], "Fluid temperature [K]", "inferno", None)]
            for k, (field, title, cmap, limits) in enumerate(fields):
                ax = axs[i, j*3+k]
                image = ax.imshow(field.T, origin="lower", aspect="auto", extent=extent, cmap=cmap,
                                  vmin=limits[0] if limits else None, vmax=limits[1] if limits else None)
                ax.set_title(f"T={temp:g} K, Darcy×{scale:g}\n{title}", fontsize=9)
                ax.set_xlabel("z [mm]")
                ax.set_ylabel("r [mm]")
                for boundary in (30, 33, 36, 38, 41):
                    ax.axvline(boundary, color="white", linewidth=0.45, alpha=0.7)
                fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(f"AX 三层多孔介质：速度/密度 × 阻力（温度场诊断，{args.steps} steps, t={args.steps*dt:.3f} s）")
    png_path = out / "temperature_resistance_flow_density.png"
    fig.savefig(png_path, dpi=170)
    plt.close(fig)
    print("saved", png_path)


if __name__ == "__main__":
    main()
