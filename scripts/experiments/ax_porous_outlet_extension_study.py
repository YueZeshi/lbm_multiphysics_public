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
from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402


def run(extension_mm: float, steps: int) -> dict:
    cfg = load_config(str(ROOT / "configs/ax_qz_biomass_three_layer_pyrolysis_KC_screening.yaml"), plain=True)
    cfg["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, 0.005, 0.0]
    cfg["basic"]["pyroMassSource"] = False
    cfg["basic"]["pyroMassSourceEnthalpy"] = False
    cfg["module"]["temperature"] = False
    cfg["module"]["chemistry"] = False
    for key in ("thermalPropertiesFluid", "thermalPropertiesSolid", "chemicalProperties"):
        cfg.pop(key, None)
    cfg["initialCondition"].pop("thermal", None)
    cfg["initialCondition"].pop("chemical", None)
    for side in cfg["boundaryCondition"].values():
        for key in ("thermalFluid", "thermalSolid", "chemical"):
            side.pop(key, None)
    cfg["timeControl"]["endTime"] = steps * float(cfg["timeControl"]["DT"])
    for item in cfg["outputControl"].values():
        if isinstance(item, dict) and "interval" in item:
            item["interval"] = 1e9
    runner = SimulationRunner(cfg, logging.getLogger(f"extension-{extension_mm:g}"))
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    base = runner.lb
    dx, dt = float(base.dx), float(base.dt)
    nz_add = int(round(extension_mm * 1e-3 / dx))
    if nz_add < 0:
        raise ValueError("extension must be nonnegative")
    if nz_add:
        # Construct a genuinely longer axial domain while keeping nr, dx and
        # all radial geometry fixed. Copy config-constructed fields by overlap.
        s = LBM2DAxialSolver(float(base.Lr), float(base.Lz + nz_add * dx),
                             base.nz + nz_add, dx, dt, base.name,
                             base.temperature, base.chemistry, base.poro,
                             base.radiation, streaming_model=base.streaming_model,
                             collision_model=base.collision_model)
        s.bc = list(base.bc)
        s.bc_v = [list(v) for v in base.bc_v]
        s.bc_rho = list(base.bc_rho)
        s.visco = base.visco
        s.ext_f[None] = base.ext_f[None]
        for field_name in ("rho", "v", "v_raw", "solid", "coefDarcy", "solid0",
                           "rho_matrix", "_evo_mask"):
            src = getattr(base, field_name, None)
            dst = getattr(s, field_name, None)
            if src is None or dst is None:
                continue
            arr = src.to_numpy()
            target = dst.to_numpy()
            target[:, :base.nz] = arr[:, :base.nz]
            if base.nz < s.nz:
                target[:, base.nz:] = arr[:, base.nz - 1:base.nz]
            dst.from_numpy(target)
        s.init_simulation()
        # Reapply porous coefficients, because init_simulation may seed fields.
        for field_name in ("solid", "coefDarcy", "solid0", "rho_matrix", "_evo_mask"):
            src = getattr(base, field_name, None)
            dst = getattr(s, field_name, None)
            if src is None or dst is None:
                continue
            arr = src.to_numpy()
            target = dst.to_numpy()
            target[:, :base.nz] = arr[:, :base.nz]
            target[:, base.nz:] = arr[:, base.nz - 1:base.nz]
            dst.from_numpy(target)
        s.flow.init_flow_strict()
    else:
        s = base
        s.init_simulation()
    # Keep inlet velocity identical in lattice units and set identical pressure
    # at the outlet across all variants.
    s.set_v_BC_value(2, [0.0, 0.005 * dt / dx, 0.0])
    s.set_rho_BC_value(2, 1.0)
    s.set_rho_BC_value(3, 1.0)
    s.tLattice = 0
    s.set_time_lattice(1.0)
    r = s.r_field.to_numpy().astype(float)[:s.nr]
    ring = 2 * np.pi * r * dx
    solid = s.solid.to_numpy().astype(float)
    fluid = solid < 1.0
    sample = []
    sample_steps = {0, steps // 10, steps // 2, steps}
    for step in range(steps + 1):
        if step in sample_steps:
            rho = s.rho.to_numpy().astype(float)
            vel = s.v.to_numpy().astype(float)
            uz = vel[:, :, 1] * dx / dt
            js = sorted(set([147, 160, 181, 260, 300, s.nz - 9, s.nz - 5, s.nz - 2, s.nz - 1]))
            sections = []
            for j in (k for k in js if 0 <= k < s.nz):
                mask = fluid[:, j] & np.isfinite(rho[:, j]) & np.isfinite(uz[:, j])
                u = uz[mask, j]
                w = ring[mask]
                sections.append({"j": j, "z_mm": j * dx * 1e3,
                                 "uz_ring_mean_m_s": float(np.average(u, weights=w)),
                                 "uz_min_m_s": float(u.min()), "uz_max_m_s": float(u.max()),
                                 "reverse_ring_fraction": float(w[u < 0].sum() / w.sum()),
                                 "macro_rho_u_flux": float(np.sum(w * rho[mask, j] * u)),
                                 "rho_min": float(rho[mask, j].min()),
                                 "rho_max": float(rho[mask, j].max())})
            sample.append({"step": step, "sections": sections,
                           "rho_domain_range": [float(np.nanmin(rho[fluid])), float(np.nanmax(rho[fluid]))]})
        if step < steps:
            s.step()
    return {"extension_mm": extension_mm, "nr": int(s.nr), "nz": int(s.nz),
            "dx_m": dx, "dt_s": dt, "inlet_bc_lu": list(s.bc_v[2]),
            "samples": sample}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--extensions-mm", default="0,5,10")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    ti.init(arch=ti.cpu, offline_cache=True)
    extensions = [float(x) for x in args.extensions_mm.split(",")]
    results = [run(x, args.steps) for x in extensions]
    target = ROOT / args.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"steps": args.steps, "extensions_mm": extensions,
                                  "runs": results,
                                  "note": "AX spacing, radial cell count, bed geometry, viscosity and inlet LU speed are fixed; outlet pressure remains rho=1. Extension only adds axial cells."}, indent=2), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
