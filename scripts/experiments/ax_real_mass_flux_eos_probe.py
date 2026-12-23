"""Compare lattice and EOS physical mass flux on the AX open-duct control.

Diagnostic only: this reproduces configs/ax_poi_comp.yaml and does not alter
solver kernels. The fixture declares neither a gas state nor an EOS-aware
pressure outlet; the ideal-gas mapping is an explicit post-processing assumption,
not a pressure-feedback solve.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.config import load_config  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices=("f32", "f64"), default="f32")
    args = parser.parse_args()
    config_path = ROOT / "configs/ax_poi_comp.yaml"
    output_path = ROOT / f"tests/docs/experiments/ax_real_flux_probe_2026-11-02/eos_flux_{args.precision}.json"
    config = load_config(str(config_path), plain=True)
    config["basic"]["precision"] = args.precision
    config["timeControl"]["endTime"] = 8.0
    for output_key in ("log", "vtk", "snapshot"):
        config["outputControl"][output_key]["interval"] = 1e9
    runner = SimulationRunner(config, logging.getLogger("ax_eos_flux_probe"))
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    solver = runner.lb
    solver.init_simulation()
    # Post-processing ambient assumption, deliberately not configured in solver.
    p0 = 101325.0  # Pa
    mixture_r = 296.8  # J/(kg K), assumed N2
    temperature_k = 300.0  # K, isothermal assumption
    sections = [6, 8, 10, 12, 16, 20, 24, 28]
    dx = float(solver.dx)
    dt = float(solver.dt)
    u_ref = dx / dt
    r = (np.arange(solver.nr) + 0.5) * dx
    ring_area = 2.0 * np.pi * r * dx
    fluid = solver.solid.to_numpy() < 1
    samples = []

    for step in range(1, 8001):
        solver.step()
        if step < 7001:
            continue
        rho_lat = solver.rho.to_numpy().astype(np.float64)
        uz_lu = solver.v.to_numpy().astype(np.float64)[:, :, 1]
        pressure = np.empty_like(rho_lat)
        rho_g = np.empty_like(rho_lat)
        pressure_scale = np.empty_like(rho_lat)
        for j in range(solver.nz):
            local_t = np.full(solver.nr, temperature_k, dtype=np.float64)
            # This is the affine diagnostic map, not a momentum feedback.
            k_pa = (p0 / (mixture_r * local_t)) * (u_ref * u_ref) / 3.0
            p = np.maximum(p0 + k_pa * (rho_lat[:, j] - 1.0), 1.0)
            pressure[:, j] = p
            rho_g[:, j] = p / (mixture_r * local_t)
            pressure_scale[:, j] = k_pa

        sample = {"step": step}
        for j in sections:
            active = fluid[:, j]
            q_lattice = np.sum(ring_area[active] * rho_lat[active, j] * uz_lu[active, j])
            uz_phys = uz_lu[:, j] * u_ref
            q_physical = np.sum(ring_area[active] * rho_g[active, j] * uz_phys[active])
            q_volume = np.sum(ring_area[active] * uz_phys[active])
            sample[str(j)] = {
                "rho_lat_area_mean": float(np.average(rho_lat[active, j], weights=ring_area[active])),
                "uz_area_mean_m_s": float(np.average(uz_phys[active], weights=ring_area[active])),
                "rho_g_area_mean": float(np.average(rho_g[active, j], weights=ring_area[active])),
                "p_area_mean_pa": float(np.average(pressure[active, j], weights=ring_area[active])),
                "pressure_scale_mean_pa_per_rho_lu": float(np.average(pressure_scale[active, j], weights=ring_area[active])),
                "Q_lattice_lu": float(q_lattice),
                "Q_phys_kg_s": float(q_physical),
                "Q_volume_m3_s": float(q_volume),
            }
        samples.append(sample)

    means = {
        str(j): {
            key: float(np.mean([sample[str(j)][key] for sample in samples]))
            for key in samples[0][str(j)]
        }
        for j in sections
    }
    q_physical = np.array([means[str(j)]["Q_phys_kg_s"] for j in sections])
    q_lattice = np.array([means[str(j)]["Q_lattice_lu"] for j in sections])
    result = {
        "case": "AX production open-z Poiseuille diagnostic; postprocessed ideal-gas map",
        "config": "configs/ax_poi_comp.yaml",
        "precision": args.precision,
        "samples": [7001, 8000],
        "P0_Pa": p0,
        "R_J_kgK": mixture_r,
        "T_K": temperature_k,
        "temperature_assumption": "isothermal 300 K; temperature module disabled in ax_poi_comp",
        "DX_m": dx,
        "DT_s": dt,
        "u_ref_m_s": u_ref,
        "lattice_sound_speed_m_s": u_ref / np.sqrt(3.0),
        "sections_j": sections,
        "section_means": means,
        "Q_lattice_rel_span": float(q_lattice.max() / q_lattice.min() - 1.0),
        "Q_physical_EOS_rel_span": float(q_physical.max() / q_physical.min() - 1.0),
        "Q_phys_section_rel_to_first": [float(q / q_physical[0] - 1.0) for q in q_physical],
        "note": "Postprocessed ideal-gas conversion only; this fixture has no gasState or EOS pressure feedback, and strict AB advances lattice flux.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
