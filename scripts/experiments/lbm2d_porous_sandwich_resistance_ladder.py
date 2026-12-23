"""Cartesian 2D qualitative cross-check for the AX Darcy resistance ladder."""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/qz_wool_biomass_bed_2d.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--scales", default="0,0.1,0.3,1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner

    cases = []
    for scale in map(float, args.scales.split(",")):
        cfg = load_config(str(CONFIG), plain=True)
        cfg["basic"]["name"] = f"qz_biomass_2d_ladder_{scale:g}"
        cfg["timeControl"]["endTime"] = args.steps * cfg["timeControl"]["DT"]
        for zone in cfg["initialCondition"]["solid"].values():
            zone["darcy"] *= scale
        runner = SimulationRunner(cfg, logging.getLogger(f"2d-darcy-{scale:g}"))
        runner.mode = "verify"
        runner._load_all()
        runner._load_initial()
        lb = runner.lb
        lb.init_simulation()
        dx, dt = float(lb.dx), float(lb.dt)
        solid = lb.solid.to_numpy()[:, :, 0]
        fluid = (1.0 - solid) > 0
        nx = lb.nx
        probe_x = {"inlet_plenum": int(0.015 / dx), "wool1": int(0.0325 / dx),
                   "biomass": int(0.0425 / dx), "wool2": int(0.0525 / dx),
                   "outlet_plenum": int(0.075 / dx), "outlet": nx-1}
        rows = []
        capture_steps = {0, args.steps//10, args.steps//2, args.steps}
        for step in range(args.steps + 1):
            if step in capture_steps:
                v = lb.v.to_numpy()[:, :, 0, :].astype(np.float64) * dx / dt
                rho = lb.rho.to_numpy()[:, :, 0].astype(np.float64)
                sections = {}
                for name, i in probe_x.items():
                    active = fluid[i, :] & np.isfinite(v[i, :, 0]) & np.isfinite(rho[i, :])
                    ux = v[i, active, 0]
                    sections[name] = {
                        "x_mm": i*dx*1000,
                        "ux_mean_m_s": float(np.mean(ux)) if ux.size else None,
                        "ux_min_m_s": float(np.min(ux)) if ux.size else None,
                        "ux_max_m_s": float(np.max(ux)) if ux.size else None,
                        "backflow_fraction": float(np.mean(ux < 0)) if ux.size else None,
                        "rho_min": float(np.min(rho[i, active])) if ux.size else None,
                        "rho_max": float(np.max(rho[i, active])) if ux.size else None,
                    }
                rows.append({"step":step,"time_s":step*dt,
                             "rho_domain_min":float(np.nanmin(rho[fluid])),
                             "rho_domain_max":float(np.nanmax(rho[fluid])),
                             "speed_max_m_s":float(np.nanmax(np.linalg.norm(v[fluid],axis=1))),
                             "sections":sections})
            if step < args.steps:
                lb.step()
        cases.append({"scale":scale,"steps":args.steps,"dx_m":dx,"dt_s":dt,"snapshots":rows})
        print(f"2D scale={scale:g}: rho=[{rows[-1]['rho_domain_min']:.4g},{rows[-1]['rho_domain_max']:.4g}], "
              f"outlet backflow={rows[-1]['sections']['outlet']['backflow_fraction']}",flush=True)
        del runner, lb
    out=ROOT/args.out
    out.parent.mkdir(parents=True,exist_ok=True)
    data={"case":"LBM2D planar qualitative cross-check; source config qz_wool_biomass_bed_2d.yaml",
          "held_fixed":["geometry","porosity","velocity inlet","pressure outlet","viscosity","grid","time step"],
          "disabled":["temperature","chemistry"],"steps":args.steps,
          "note":"Not geometry-equivalent to AX: planar channel, distinct porosity/layer thickness/DX/inlet. Darcy scaling only qualitative. Outlet backflow fraction counts Cartesian fluid cells, not area-weighted mass flux.","cases":cases}
    out.write_text(json.dumps(data,indent=2),encoding="utf-8")
    print("saved",out)

if __name__=="__main__":
    main()
