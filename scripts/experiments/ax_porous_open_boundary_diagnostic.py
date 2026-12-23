"""Flow-only AX open-z porous outlet diagnostic.

Run the resistance scales serially: Taichi CPU solver instances must not run
concurrently. This script retains the production pressure outlet and samples
material and outlet-adjacent sections to locate onset of local reversal.
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_MAX_THREADS", "VECLIB_MAXIMUM_THREADS", "TI_CPU_MULTI_THREAD"):
    os.environ[_key] = "0" if _key == "TI_CPU_MULTI_THREAD" else "1"

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.config import load_config  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402


def run(scale, steps, parabolic_inlet=False, downstream_extension_mm=0.0):
    cfg = load_config(str(ROOT / "configs/ax_qz_biomass_three_layer_pyrolysis_KC_screening.yaml"), plain=True)
    cfg["spaceControl"]["geometry"][1] += downstream_extension_mm * 1e-3
    cfg["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, 0.005, 0.0]
    cfg["basic"]["pyroMassSource"] = False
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
    cfg["timeControl"]["endTime"] = steps * float(cfg["timeControl"]["DT"])
    for out in cfg["outputControl"].values():
        if isinstance(out, dict) and "interval" in out:
            out["interval"] = 1e9
    runner = SimulationRunner(cfg, logging.getLogger(f"ax-outlet-audit-{scale:g}"))
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    s = runner.lb
    dx, dt = float(s.dx), float(s.dt)
    s.init_simulation()
    if parabolic_inlet:
        rr = s.r_field.to_numpy().astype(np.float64)
        wall_radius = float(s.nr) * dx
        profile = np.zeros((s.nr, 3), dtype=np.float32)
        profile[:, 1] = (0.005 * dt / dx) * np.maximum(0.0, 1.0 - (rr / wall_radius) ** 2)
        s.set_v_bc_profile(2, profile)
    r = s.r_field.to_numpy().astype(np.float64)[:s.nr]
    ring = 2 * np.pi * r * dx
    eps = np.clip(1.0 - s.solid.to_numpy().astype(np.float64), 0, 1)
    fluid = eps > 0
    sample_steps = sorted({0, steps // 10, steps // 2, steps})
    result = {"scale": scale, "parabolic_inlet": parabolic_inlet,
              "downstream_extension_mm": downstream_extension_mm,
              "domain_length_m": float(s.nz) * dx, "nr": int(s.nr), "nz": int(s.nz),
              "inlet_bc_lu": list(s.bc_v[2]),
              "dx_m": dx, "dt_s": dt, "samples": []}
    for step in range(steps + 1):
        if step in sample_steps:
            rho = s.rho.to_numpy().astype(np.float64)
            v = s.v.to_numpy().astype(np.float64)
            uz, ur = v[:, :, 1] * dx / dt, v[:, :, 0] * dx / dt
            outlet = s.nz - 1
            bed_out_j = int(round(0.039 / dx))
            js = sorted({0, 5, 147, 160, 181, 260, 300, bed_out_j,
                         max(0, outlet - 8), max(0, outlet - 4), outlet - 3,
                         outlet - 2, outlet - 1, outlet} & set(range(s.nz)))
            sections = []
            for j in js:
                mask = fluid[:, j] & np.isfinite(rho[:, j]) & np.isfinite(uz[:, j])
                w, u = ring[mask], uz[mask, j]
                sections.append({"j": j, "uz_mean": float(np.average(u, weights=w)),
                                 "uz_min": float(u.min()), "uz_max": float(u.max()),
                                 "ur_min": float(ur[mask, j].min()), "ur_max": float(ur[mask, j].max()),
                                 "reverse_ring_fraction": float(w[u < 0].sum() / w.sum()),
                                 "rho_min": float(rho[mask, j].min()), "rho_max": float(rho[mask, j].max()),
                                 "macro_rho_u_flux": float(np.sum(w * rho[mask, j] * u))})
            radial_rows = {}
            for j in (147, 160, 181, 260, 300, s.nz - 2, s.nz - 1):
                if 0 <= j < s.nz:
                    radial_rows[str(j)] = {
                        "r_over_dx": r[:s.nr].tolist(),
                        "fluid": fluid[:s.nr, j].tolist(),
                        "rho": rho[:s.nr, j].tolist(),
                        "uz": uz[:s.nr, j].tolist(),
                        "ur": ur[:s.nr, j].tolist(),
                    }
            pop = s.G_comp.to_numpy().astype(np.float64)
            # At the upper z face, {2,5,6} cross outward and {4,7,8}
            # cross inward. The solver stores G=r*f, so sum G across radial
            # rows is proportional to the annular population flux (r cancels
            # the 2*pi*r face-area weight). Include only open face rows.
            open_rows = np.flatnonzero(fluid[:, s.nz - 1])
            outgoing = float(np.sum(pop[open_rows, s.nz - 1][:, [2, 5, 6]]))
            incoming = float(np.sum(pop[open_rows, s.nz - 1][:, [4, 7, 8]]))
            link_flux = outgoing - incoming
            cut_fluxes = {}
            for j in sorted({260, 300, 304, 305, 306, 307} & set(range(s.nz))):
                rows = np.flatnonzero(fluid[:, j])
                cut = pop[rows, j]
                cut_fluxes[str(j)] = {
                    "outgoing_sum_G": float(np.sum(cut[:, [2, 5, 6]])),
                    "incoming_sum_G": float(np.sum(cut[:, [4, 7, 8]])),
                    "net_outward_G_proxy": float(np.sum(cut[:, [2, 5, 6]]) - np.sum(cut[:, [4, 7, 8]])),
                }
            result["samples"].append({"step": step, "rho_domain_range": [float(np.nanmin(rho[fluid])), float(np.nanmax(rho[fluid]))],
                                      "outlet_population_flux": {"outgoing_sum_G": outgoing,
                                                                  "incoming_sum_G": incoming,
                                                                  "net_outward_G_proxy": link_flux},
                                      "axial_population_cuts": cut_fluxes,
                                      "sections": sections, "radial_rows": radial_rows})
        if step < steps:
            s.step()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--scales", default="0,1")
    parser.add_argument("--inlets", default="uniform")
    parser.add_argument("--extensions-mm", default="0,10,20")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ti.init(arch=ti.cpu, offline_cache=True)
    scales = [float(s) for s in args.scales.split(",")]
    inlets = [x.strip() for x in args.inlets.split(",")]
    extensions = [float(x) for x in args.extensions_mm.split(",")]
    if any(x not in {"uniform", "parabolic"} for x in inlets):
        raise ValueError("--inlets accepts uniform,parabolic")
    runs = []
    for inlet in inlets:
        for extension in extensions:
            for scale in scales:
                runs.append(run(scale, args.steps, parabolic_inlet=(inlet == "parabolic"),
                                downstream_extension_mm=extension))
    output = ROOT / args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"scales": scales, "inlets": inlets,
                                  "extensions_mm": extensions, "runs": runs,
                                  "note": "ring-weighted macro rho*u proxy; not physical gas flux or population-link flux"}, indent=2),
                      encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
