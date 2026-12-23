"""No-source Darcy resistance ladder for the AX porous sandwich.

Only the three porous drag coefficients are scaled. Geometry, porosity,
velocity inlet, pressure outlet, time step, viscosity and strict-AB solver are
held fixed. Output flux is a lattice proxy, not SI mass flow.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs/ax_qz_biomass_three_layer_pyrolysis_KC_screening.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--scales", default="0,0.01,0.03,0.1,0.3,1")
    parser.add_argument("--lane", choices=("darcy", "darcy-high"), default="darcy-high")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner

    scales = [float(x) for x in args.scales.split(",")]
    results = []
    for scale in scales:
        cfg = load_config(str(BASE), plain=True)
        cfg["basic"]["name"] = f"ax_qz_darcy_ladder_{scale:g}"
        cfg["basic"]["pyroMassSource"] = False
        cfg["basic"]["pyroMassSourceEnthalpy"] = False
        # The chemistry module is disabled below, so no drho can be produced;
        # strict AX does not consume the archival pyroMassSource toggle.
        cfg["module"]["temperature"] = False
        cfg["module"]["chemistry"] = False
        cfg.pop("thermalPropertiesFluid", None)
        cfg.pop("thermalPropertiesSolid", None)
        cfg.pop("chemicalProperties", None)
        cfg["initialCondition"].pop("thermal", None)
        cfg["initialCondition"].pop("chemical", None)
        for side in cfg["boundaryCondition"].values():
            for key in ("thermalFluid", "thermalSolid", "chemical"):
                side.pop(key, None)
        for region in cfg["initialCondition"]["solid"].values():
            region["darcy"] *= scale
            region["porousModel"] = args.lane
        cfg["timeControl"]["endTime"] = args.steps * cfg["timeControl"]["DT"]
        for key in ("log", "vtk", "snapshot"):
            if key in cfg["outputControl"]:
                cfg["outputControl"][key]["interval"] = 1e9
        runner = SimulationRunner(cfg, logging.getLogger(f"ax-darcy-scale-{scale:g}"))
        runner.mode = "verify"
        runner._load_all()
        runner._load_initial()
        lb = runner.lb
        lb.init_simulation()
        dx, dt = float(lb.dx), float(lb.dt)
        r = lb.r_field.to_numpy().astype(np.float64)[:lb.nr]
        ring = 2 * np.pi * r * dx
        eps = np.clip(1.0 - lb.solid.to_numpy().astype(np.float64), 0.0, 1.0)
        fluid = eps > 0
        probes = {"inlet": 5, "upstream_plenum": 124, "bed_in": 147,
                  "biomass_out": 160, "bed_out": 181, "downstream": 260,
                  "outlet_near": 300, "outlet": lb.nz - 1}
        snapshots = []
        for step in range(args.steps + 1):
            if step in {0, args.steps // 10, args.steps // 2, args.steps}:
                rho = lb.rho.to_numpy().astype(np.float64)
                v = lb.v.to_numpy().astype(np.float64)
                uz = v[:, :, 1] * dx / dt
                ur = v[:, :, 0] * dx / dt
                sec = {}
                for label, j in probes.items():
                    active = fluid[:, j] & np.isfinite(uz[:, j]) & np.isfinite(rho[:, j])
                    if not active.any():
                        sec[label] = {"finite_cells": 0}
                        continue
                    u = uz[active, j]
                    w = ring[active]
                    sec[label] = {
                        "z_mm": float(j * dx * 1000),
                        "uz_ring_mean_m_s": float(np.average(u, weights=w)),
                        "uz_min_m_s": float(np.min(u)), "uz_max_m_s": float(np.max(u)),
                        "ur_min_m_s": float(np.min(ur[active, j])), "ur_max_m_s": float(np.max(ur[active, j])),
                        "backflow_area_fraction": float(np.sum(w[u < 0]) / np.sum(w)),
                        "rho_min": float(np.min(rho[active, j])), "rho_max": float(np.max(rho[active, j])),
                        "lattice_flux_proxy": float(np.sum(w * rho[active, j] * u)),
                        "finite_cells": int(active.sum()),
                    }
                outlet = sec["outlet"]
                snapshots.append({
                    "step": step, "time_s": step * dt,
                    "rho_domain_min": float(np.nanmin(rho[fluid])),
                    "rho_domain_max": float(np.nanmax(rho[fluid])),
                    "uz_abs_max_m_s": float(np.nanmax(np.abs(uz[fluid]))),
                    "speed_limiter_m_s": 0.3 * dx / dt,
                    "outlet_backflow_area_fraction": outlet.get("backflow_area_fraction"),
                    "sections": sec,
                })
            if step < args.steps:
                lb.step()
        results.append({"darcy_scale": scale, "lane": args.lane, "steps": args.steps,
                        "dx_m": dx, "dt_s": dt, "snapshots": snapshots})
        print(f"scale={scale:g} rho=[{snapshots[-1]['rho_domain_min']:.4g},{snapshots[-1]['rho_domain_max']:.4g}] "
              f"umax={snapshots[-1]['uz_abs_max_m_s']:.4g} m/s "
              f"outlet_backflow={snapshots[-1]['outlet_backflow_area_fraction']}", flush=True)
        del runner, lb
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "case": "AX three-layer sandwich, flow-only Darcy resistance ladder",
        "source_config": "configs/ax_qz_biomass_three_layer_pyrolysis_KC_screening.yaml",
        "solver_tree": "local working tree; see run metadata in report",
        "lane": args.lane, "steps": args.steps,
        "disabled": ["temperature", "chemistry", "pyroMassSource", "pyroMassSourceEnthalpy"],
        "scales": scales,
        "note": "Velocity inlet and lattice-density pressure outlet held fixed. Lattice flux proxy is not physical kg/s. Darcy scale 0 sets coefficients to zero while retaining the porous geometry/porosity.",
        "cases": results,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
