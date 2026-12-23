"""Probe the actual AX outlet stamp against nearby raw macroscopic rows.

This script samples every step without changing kernels. It distinguishes the
observable boundary-cell macro (which may be stamped before the next step) from
the neighboring interior profile and records incoming/outgoing population
sums as proxies only, not exact crossing fluxes.
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"
os.environ["TI_CPU_MULTI_THREAD"] = "0"

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.config import load_config  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402


def run(scale: float, steps: int) -> dict:
    cfg = load_config(str(ROOT / "configs/ax_qz_biomass_three_layer_pyrolysis_KC_screening.yaml"), plain=True)
    cfg["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, 0.005, 0.0]
    cfg["basic"]["pyroMassSource"] = False
    cfg["module"]["temperature"] = False
    cfg["module"]["chemistry"] = False
    for key in ("thermalPropertiesFluid", "thermalPropertiesSolid", "chemicalProperties"):
        cfg.pop(key, None)
    cfg["initialCondition"].pop("thermal", None)
    cfg["initialCondition"].pop("chemical", None)
    for side in cfg["boundaryCondition"].values():
        for key in ("thermalFluid", "thermalSolid", "chemical"):
            side.pop(key, None)
    for region in cfg["initialCondition"]["solid"].values():
        region["darcy"] *= scale
    cfg["timeControl"]["endTime"] = steps * float(cfg["timeControl"]["DT"])
    for item in cfg["outputControl"].values():
        if isinstance(item, dict) and "interval" in item:
            item["interval"] = 1e9
    runner = SimulationRunner(cfg, logging.getLogger(f"phase-probe-{scale:g}"))
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    s = runner.lb
    s.init_simulation()
    dx, dt = float(s.dx), float(s.dt)
    r = s.r_field.to_numpy().astype(float)[:s.nr]
    ring = 2 * np.pi * r * dx
    solid = s.solid.to_numpy().astype(float)
    fluid = solid < 1
    outlet = s.nz - 1
    samples = []
    for n in range(steps + 1):
        rho = s.rho.to_numpy().astype(float)
        u = s.v.to_numpy().astype(float)[:, :, 1] * dx / dt
        u_raw = s.v_raw.to_numpy().astype(float)[:, :, 1] * dx / dt
        bed_exit = int(round(0.039 / dx))
        columns = sorted(set((bed_exit, bed_exit + 8, 200, 260, 300, outlet - 2, outlet - 1, outlet)))
        cols = []
        for j in columns:
            mask = fluid[:s.nr - 1, j] & np.isfinite(u[:s.nr - 1, j])
            values = u[:s.nr - 1, j][mask]
            raw_values = u_raw[:s.nr - 1, j][mask]
            weights = ring[:s.nr - 1][mask]
            cols.append({"j": j, "mean": float(np.average(values, weights=weights)),
                         "raw_mean": float(np.average(raw_values, weights=weights)),
                         "min": float(values.min()), "max": float(values.max()),
                         "reverse_fraction": float(weights[values < 0].sum() / weights.sum())})
        pop = s.G_comp.to_numpy().astype(float)[:s.nr - 1, outlet, :]
        buf = s.G_buffer.to_numpy().astype(float)[:s.nr - 1, outlet, :]
        row_open = fluid[:s.nr - 1, outlet]
        p = pop[row_open]
        pb = buf[row_open]
        incoming = float(p[:, [4, 7, 8]].sum())
        outgoing = float(p[:, [2, 5, 6]].sum())
        incoming_buffer = float(pb[:, [4, 7, 8]].sum())
        outgoing_buffer = float(pb[:, [2, 5, 6]].sum())
        if n == 0 or n <= 100 or n % 100 == 0 or n == steps:
            samples.append({"step": n, "rho_range": [float(np.nanmin(rho[fluid])), float(np.nanmax(rho[fluid]))],
                            "outlet_columns": cols,
                            "outlet_population_sum_proxy": {"G_comp_incoming": incoming,
                                                             "G_comp_outgoing": outgoing,
                                                             "G_buffer_incoming": incoming_buffer,
                                                             "G_buffer_outgoing": outgoing_buffer}})
        if n < steps:
            s.step()
    return {"darcy_scale": scale, "dx_m": dx, "dt_s": dt, "nr": s.nr, "nz": s.nz,
            "outlet_bc": int(s.bc[3]), "outlet_rho": float(s.bc_rho[3]),
            "samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--scales", default="0,0.2")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ti.init(arch=ti.cpu, offline_cache=True)
    results = [run(float(scale), args.steps) for scale in args.scales.split(",")]
    target = ROOT / args.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"steps": args.steps, "runs": results,
                                  "note": "Per-step state series. Population sums from G_comp are not exact crossing flux because collision/stream timing and r-indexed storage must be accounted separately."}, indent=2), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
