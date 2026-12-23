import argparse
import logging
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.config import load_config  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402

CONFIG = ROOT / "configs/ax_qz_biomass_three_layer_pyrolysis_KC_screening.yaml"
OUT_DEFAULT = ROOT / "tests/docs/experiments/ax_middle_darcy_high_flowfields_2026-11-04.png"


THREADS = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "NUMEXPR_MAX_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "TI_CPU_MULTI_THREAD": "0"}
for key, value in THREADS.items():
    os.environ[key] = value


def init_solver(factor, steps):
    cfg = load_config(str(CONFIG), plain=True)
    cfg["basic"]["name"] = f"ax_middle_darcy_high_field_x{factor:g}"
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
    middle = cfg["initialCondition"]["solid"]["biomass"]
    middle["darcy"] = float(middle["darcy"]) * factor
    middle["porousModel"] = "darcy-high"
    for name in ("qz_up", "qz_down"):
        cfg["initialCondition"]["solid"][name]["porousModel"] = "darcy"
    cfg["timeControl"]["endTime"] = steps * float(cfg["timeControl"]["DT"])
    for section in ("log", "vtk", "snapshot"):
        if section in cfg.get("outputControl", {}):
            cfg["outputControl"][section]["interval"] = 1e9
    runner = SimulationRunner(cfg, logging.getLogger(f"middle-darcy-field-{factor:g}"))
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    solver = runner.lb
    solver.init_simulation()
    return solver


def main():
    import taichi as ti

    parser = argparse.ArgumentParser(description="Plot AX axial velocity fields for middle-layer Darcy factors.")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--factors", default="1,2,4,8")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--snapshot", choices=("final", "half", "third"), default="final")
    args = parser.parse_args()
    factors = [float(item) for item in args.factors.split(",")]
    ti.init(arch=ti.cpu, offline_cache=True)

    fields = []
    for factor in factors:
        solver = init_solver(factor, args.steps)
        for _ in range(args.steps):
            solver.step()
        dx, dt = float(solver.dx), float(solver.dt)
        velocity = solver.v.to_numpy().astype(float)
        uz = velocity[:, :, 1] * dx / dt
        ur = velocity[:, :, 0] * dx / dt
        rho = solver.rho.to_numpy().astype(float)
        solid = solver.solid.to_numpy().astype(float)
        r_mm = solver.r_field.to_numpy()[:solver.nr] * 1000
        z_mm = np.arange(solver.nz) * dx * 1000
        ring = 2 * np.pi * (r_mm / 1000) * dx
        out_mask = (1 - solid[:, -1]) > 0
        out_mask &= np.isfinite(uz[:, -1])
        outlet_weights = ring[out_mask]
        outlet_u = uz[out_mask, -1]
        fields.append({
            "factor": factor,
            "uz": uz,
            "ur": ur,
            "rho": rho,
            "solid": solid,
            "r_mm": r_mm,
            "z_mm": z_mm,
            "dx_m": dx,
            "dt_s": dt,
            "max_speed": float(np.nanmax(np.hypot(uz, ur))),
            "rho_max": float(np.nanmax(rho[(1-solid)>0])),
            "outlet_u_min": float(np.min(outlet_u)),
            "outlet_reverse_area": float(np.sum(outlet_weights[outlet_u < 0])/np.sum(outlet_weights)),
        })
        print(f"Darcy x{factor:g}: max_speed={fields[-1]['max_speed']:.5f} m/s, "
              f"rho_max={fields[-1]['rho_max']:.5f}, "
              f"outlet_min_uz={fields[-1]['outlet_u_min']:.5f} m/s, "
              f"reverse_area={fields[-1]['outlet_reverse_area']:.3%}", flush=True)

    # Focus the colormap on the through-flow range; strong outlet reversal
    # saturates blue so its spatial extent remains visible in every panel.
    limit = 0.01
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True, sharex=True, sharey=True)
    image = None
    for ax, field in zip(axes.flat, fields, strict=False):
        image = ax.pcolormesh(field["z_mm"], field["r_mm"], field["uz"],
                              shading="auto", cmap="coolwarm", norm=norm)
        ax.contour(field["z_mm"], field["r_mm"], field["solid"], levels=[0.02],
                   colors=["black"], linewidths=0.8)
        ax.axvline(field["z_mm"][-1], color="black", linestyle="--", linewidth=0.8)
        ax.set_title(f"Middle Darcy ×{field['factor']:g} | outlet min uz={field['outlet_u_min']:.3f} m/s, "
                     f"reverse area={field['outlet_reverse_area']:.1%}")
        ax.set_xlabel("Axial z (mm)")
        ax.set_ylabel("Radius r (mm)")
        ax.grid(alpha=0.15)
    fig.colorbar(image, ax=axes.ravel().tolist(),
                 label="Axial velocity $u_z$ (m/s), shared scale ±0.01; blue clipped below scale", shrink=0.88)
    fig.suptitle(f"LBM_ax: middle-layer darcy-high coefficient ×1/2/4/8; axial velocity at t≈{args.steps * fields[0]['dt_s']:.3f} s")
    fig.savefig(args.out, dpi=180)
    plt.close(fig)
    print(args.out)


if __name__ == "__main__":
    main()
