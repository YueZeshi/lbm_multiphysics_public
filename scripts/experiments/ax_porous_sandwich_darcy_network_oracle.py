"""Isothermal Darcy pressure-gradient reference for the AX sandwich geometry.

Independent 1-D series-resistance oracle; it is not an LBM pressure solver.
For ideal-gas compressible flow at uniform T, Darcy's law and rho=p/(R T)
produce a linear p^2 profile in resistance coordinate and constant rho*u.
"""
import argparse
import json
from pathlib import Path

import numpy as np

LAYERS = (
    ("upstream_wool", 0.0285, 0.0335, 5.25e7),
    ("biomass", 0.0335, 0.0365, 1.01e9),
    ("downstream_wool", 0.0365, 0.0415, 5.25e7),
)


def solve_network(p_in_pa, p_out_pa, mu_pa_s, temperature_k, gas_r_j_kg_k, samples_per_layer=3):
    if not (p_in_pa > p_out_pa > 0 and mu_pa_s > 0 and temperature_k > 0 and gas_r_j_kg_k > 0):
        raise ValueError("require p_in > p_out > 0 and positive gas properties")
    lengths = np.array([z1 - z0 for _, z0, z1, _ in LAYERS], dtype=np.float64)
    darcy = np.array([dc for *_, dc in LAYERS], dtype=np.float64)
    resistances = mu_pa_s * darcy * lengths
    total_resistance = float(resistances.sum())
    mass_flux = (p_in_pa ** 2 - p_out_pa ** 2) / (
        2.0 * gas_r_j_kg_k * temperature_k * total_resistance)
    resistance_prefix = np.concatenate(([0.0], np.cumsum(resistances)))
    pressure_edges = [float(p_in_pa * np.sqrt(
        1.0 - ((p_in_pa ** 2 - p_out_pa ** 2) / p_in_pa ** 2)
        * (value / total_resistance))) for value in resistance_prefix]
    pressure_edges[0], pressure_edges[-1] = float(p_in_pa), float(p_out_pa)
    z_values, pressure_values, density_values, velocity_values = [], [], [], []
    for k, (name, z0, z1, _) in enumerate(LAYERS):
        for q in range(samples_per_layer + 1):
            if k and q == 0:
                continue
            f = q / samples_per_layer
            z_values.append(z0 + f * (z1 - z0))
            p = pressure_edges[k] + f * (pressure_edges[k + 1] - pressure_edges[k])
            rho = p / (gas_r_j_kg_k * temperature_k)
            pressure_values.append(p)
            density_values.append(rho)
            velocity_values.append(mass_flux / rho)
    point_mass_flux = np.asarray(density_values) * np.asarray(velocity_values)
    return {
        "layers": [{"name": item[0], "z0_m": item[1], "z1_m": item[2],
                    "darcy_m2_inv": item[3], "pressure_in_pa": pressure_edges[i],
                    "pressure_out_pa": pressure_edges[i + 1],
                    "delta_p_pa": pressure_edges[i] - pressure_edges[i + 1],
                    "delta_p2_pa2": pressure_edges[i] ** 2 - pressure_edges[i + 1] ** 2}
                   for i, item in enumerate(LAYERS)],
        "p_in_pa": p_in_pa, "p_out_pa": p_out_pa,
        "temperature_k": temperature_k, "gas_r_j_kg_k": gas_r_j_kg_k,
        "mu_pa_s": mu_pa_s,
        "superficial_velocity_m_s": float(velocity_values[0]),
        "mass_flux_in_kg_m2_s": float(point_mass_flux[0]),
        "mass_flux_out_kg_m2_s": float(point_mass_flux[-1]),
        "mass_flux_relative_span": float((point_mass_flux.max() - point_mass_flux.min()) / point_mass_flux.mean()),
        "z_m": z_values, "pressure_pa": pressure_values,
        "gas_density_kg_m3": density_values,
        "superficial_velocity_profile_m_s": velocity_values,
        "equation": "u=-grad(p)/(mu*Dc); rho=p/(R*T); d(p^2)/dz=-2*mu*Dc*R*T*mass_flux",
    }


def pressure_drop_for_inlet_velocity(p_in_pa, velocity_in_m_s, mu_pa_s, temperature_k, gas_r_j_kg_k):
    if not (p_in_pa > 0 and velocity_in_m_s >= 0 and mu_pa_s > 0 and temperature_k > 0 and gas_r_j_kg_k > 0):
        raise ValueError("require positive pressure and gas properties, nonnegative velocity")
    total_resistance = sum(mu_pa_s * dc * (z1 - z0) for _, z0, z1, dc in LAYERS)
    rho_in = p_in_pa / (gas_r_j_kg_k * temperature_k)
    mass_flux = rho_in * velocity_in_m_s
    p_out_sq = p_in_pa ** 2 - 2.0 * gas_r_j_kg_k * temperature_k * mass_flux * total_resistance
    if p_out_sq <= 0:
        raise ValueError("requested flow exceeds positive-pressure range")
    p_out = float(np.sqrt(p_out_sq))
    return {"p_in_pa": p_in_pa, "p_out_pa": p_out, "delta_p_pa": p_in_pa - p_out,
            "inlet_superficial_velocity_m_s": velocity_in_m_s,
            "mass_flux_kg_m2_s": mass_flux, "total_resistance_pa_s_m_inv": total_resistance}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", type=float, default=101325.0)
    parser.add_argument("--dp", type=float, default=0.26662535)
    parser.add_argument("--mu", type=float, default=1.5e-5)
    parser.add_argument("--temperature", type=float, default=688.0)
    parser.add_argument("--gas-r", type=float, default=296.8)
    parser.add_argument("--inlet-velocity", type=float, default=0.005)
    parser.add_argument("--out", default="tests/docs/experiments/ax_porous_sandwich_darcy_network_2026-11-02.json")
    args = parser.parse_args()
    result = solve_network(args.pin, args.pin - args.dp, args.mu, args.temperature, args.gas_r)
    result["velocity_driven_reference"] = pressure_drop_for_inlet_velocity(
        args.pin, args.inlet_velocity, args.mu, args.temperature, args.gas_r)
    result["pinned_assumptions"] = {"p_in_pa": args.pin, "delta_p_pa": args.dp,
                                    "mu_pa_s": args.mu, "temperature_k": args.temperature,
                                    "gas_r_j_kg_k": args.gas_r, "inlet_velocity_m_s": args.inlet_velocity,
                                    "note": "Darcy coefficients are provisional screening assumptions, not measured wool/biomass permeability."}
    path = Path(__file__).resolve().parents[2] / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "p_in_pa", "p_out_pa", "superficial_velocity_m_s", "mass_flux_in_kg_m2_s",
        "mass_flux_out_kg_m2_s", "mass_flux_relative_span", "velocity_driven_reference")}, indent=2))


if __name__ == "__main__":
    main()
