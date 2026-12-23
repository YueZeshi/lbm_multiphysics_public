"""Pressure-carrier-aware Darcy diagnostic for the AX three-layer case.

No production behavior is altered. The experiment starts from the user-style
KC screening sandwich, then removes thermal/chemistry/source physics to isolate
the flow solver's response to its porous-bed pressure demand. Both the archived
density carrier and pressure/equilibrium split can be selected.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def build_config(args):
    sys.path.insert(0, str(ROOT / "src"))
    from LBM.config import load_config

    cfg = load_config(str(ROOT / "configs/ax_qz_biomass_three_layer_pyrolysis_KC_screening.yaml"), plain=True)
    for region in cfg["initialCondition"]["solid"].values():
        region["porousModel"] = args.drag_lane
    cfg["module"]["temperature"] = False
    cfg["module"]["chemistry"] = False
    cfg["basic"]["pyroMassSource"] = False
    cfg.pop("thermalPropertiesFluid", None)
    cfg.pop("thermalPropertiesSolid", None)
    cfg.pop("chemicalProperties", None)
    cfg["initialCondition"].pop("thermal", None)
    cfg["initialCondition"].pop("chemical", None)
    for side in cfg["boundaryCondition"].values():
        for key in ("thermalFluid", "thermalSolid", "chemical"):
            side.pop(key, None)
    if args.carrier == "pressure":
        cfg["flowProperties"]["eqSplit"] = "pressure"
        cfg["flowProperties"]["eqRefDensity"] = args.eq_ref_density
    if args.initial_u is not None:
        cfg["initialCondition"]["flow"]["velocity"] = [0.0, args.initial_u, 0.0]
    cfg["timeControl"]["endTime"] = args.steps * float(cfg["timeControl"]["DT"])
    for key in ("log", "vtk", "snapshot"):
        if key in cfg["outputControl"]:
            cfg["outputControl"][key]["interval"] = 1e9
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--drag-lane", choices=("darcy", "darcy-high"), default="darcy-high")
    parser.add_argument("--carrier", choices=("density", "pressure"), default="density")
    parser.add_argument("--eq-ref-density", type=float, default=1.0)
    parser.add_argument("--initial-u", type=float)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from LBM.run.runner import SimulationRunner

    cfg = build_config(args)
    runner = SimulationRunner(cfg, logging.getLogger("ax_sandwich_pressure_probe"))
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    solver = runner.lb
    solver.init_simulation()

    dx, dt = float(solver.dx), float(solver.dt)
    r = solver.r_field.to_numpy().astype(np.float64)[:solver.nr]
    z = np.arange(solver.nz, dtype=np.float64) * dx
    ring = 2.0 * np.pi * r * dx
    solid = solver.solid.to_numpy()
    eps = np.clip(1.0 - solid, 0.0, 1.0)
    fluid = eps > 0.0
    dc = solver.coefDarcy.to_numpy()
    sections = [int(round(z0 / dx)) for z0 in (0.015, 0.024, 0.030, 0.039, 0.040, 0.042, 0.044, 0.045, 0.047, 0.059, 0.061, 0.065)]

    def capture(step):
        rho = solver.rho.to_numpy().astype(np.float64)
        v = solver.v.to_numpy().astype(np.float64)
        uz = v[:, :, 1] * dx / dt
        rho_fluid_proxy = rho * eps
        rows = {}
        for j in sections:
            active = fluid[:, j]
            weights = ring[active]
            rows[str(j)] = {
                "z_m": float(z[j]),
                "rho_lattice_ring_mean": float(np.average(rho[active, j], weights=weights)),
                "eps_rho_lattice_ring_mean": float(np.average(rho_fluid_proxy[active, j], weights=weights)),
                "uz_axis_m_s": float(uz[0, j]),
                "uz_ring_mean_m_s": float(np.average(uz[active, j], weights=weights)),
                "rho_lattice_min": float(rho[active, j].min()),
                "rho_lattice_max": float(rho[active, j].max()),
                "darcy_ring_mean_m2inv": float(np.average(dc[active, j], weights=weights)),
            }
        flux = []
        for j in range(solver.nz):
            active = fluid[:, j]
            # rho*u is lattice mass flux. It is not physical kg/s unless mapped
            # by a verified dimensional density carrier and cell volume.
            flux.append(float(np.sum(ring[active] * rho[active, j] * uz[active, j])))
        return {
            "step": step, "time_s": step * dt,
            "rho_lattice_min": float(rho[fluid].min()),
            "rho_lattice_max": float(rho[fluid].max()),
            "rho_eps_proxy_min": float(rho_fluid_proxy[fluid].min()),
            "rho_eps_proxy_max": float(rho_fluid_proxy[fluid].max()),
            "uz_global_abs_max_m_s": float(np.abs(uz[fluid]).max()),
            "uz_limiter_m_s": 0.3 * dx / dt,
            "lattice_pressure_span_lu": float(np.ptp(rho[fluid]) / 3.0),
            "sections": rows,
            "section_lattice_mass_flux": flux,
        }

    history = [capture(0)]
    checkpoints = sorted({max(1, args.steps // 10), max(1, args.steps // 2), args.steps})
    for step in range(1, args.steps + 1):
        solver.step()
        if step in checkpoints:
            history.append(capture(step))
    result = {
        "case": "AX KC screening sandwich, flow-only pressure-carrier probe",
        "config_source": "configs/ax_qz_biomass_three_layer_pyrolysis_KC_screening.yaml",
        "carrier": args.carrier, "eq_ref_density": args.eq_ref_density if args.carrier == "pressure" else None,
        "drag_lane": args.drag_lane,
        "disabled": ["temperature", "chemistry", "pyroMassSource"],
        "steps": args.steps, "dx_m": dx, "dt_s": dt,
        "note": "No physical EOS pressure boundary or physical kg/s closure is applied. rho_lattice/3 is a mechanical pressure proxy in LU; eps*rho_lattice is a pore-volume inventory proxy, not real gas density.",
        "history": history,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"carrier": args.carrier, "drag_lane": args.drag_lane,
                      "history": [{k: row[k] for k in ("step", "rho_lattice_min", "rho_lattice_max", "uz_global_abs_max_m_s", "lattice_pressure_span_lu")} for row in history],
                      "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
