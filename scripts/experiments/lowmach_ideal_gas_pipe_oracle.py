"""Finite-volume mass balance for a compressible ideal-gas pipe.

Steady isothermal fully-developed laminar circular pipe: dp/dz is linear in
p^2. The velocity profile remains parabolic, with its mean fixed by global
mass conservation, mdot = rho*U*A. This differs from the earlier prescribed
constant mass-flux oracle: here mass flow is an output determined by the
pressure drop, length, radius and viscosity.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def solve_pipe(length_m, radius_m, pressure_in_pa, pressure_out_pa,
               temperature_k, gas_constant, dynamic_viscosity_pa_s,
               samples=33):
    values = (length_m, radius_m, pressure_out_pa, temperature_k,
              gas_constant, dynamic_viscosity_pa_s)
    if not all(v > 0 for v in values) or pressure_in_pa <= pressure_out_pa:
        raise ValueError("need positive L,r,pout,T,R,mu and pin>pout>0")
    if samples < 2:
        raise ValueError("samples must be >= 2")
    z = np.linspace(0.0, length_m, samples)
    p2 = pressure_in_pa**2 + (pressure_out_pa**2 - pressure_in_pa**2) * z / length_m
    pressure = np.sqrt(p2)
    density = pressure / (gas_constant * temperature_k)
    # From q = pi*R^4/(8*mu)*(-dp/dz) and mdot=rho*q,
    # mdot = pi*R^4*(Pin^2-Pout^2)/(16*mu*L*Rgas*T).
    mass_flow = (np.pi * radius_m**4 * (pressure_in_pa**2 - pressure_out_pa**2)
                 / (16.0 * dynamic_viscosity_pa_s * length_m
                    * gas_constant * temperature_k))
    area = np.pi * radius_m**2
    mean_velocity = mass_flow / (density * area)
    mass_flux = density * mean_velocity
    return {
        "z_m": z.tolist(), "pressure_pa": pressure.tolist(),
        "density_kg_m3": density.tolist(),
        "mean_velocity_m_s": mean_velocity.tolist(),
        "mass_flux_kg_m2_s": mass_flux.tolist(),
        "mass_flow_kg_s": float(mass_flow),
        "mass_flux_relative_span": float(np.ptp(mass_flux) / mass_flux[0]),
        "velocity_ratio_out_in": float(mean_velocity[-1] / mean_velocity[0]),
        "density_ratio_out_in": float(density[-1] / density[0]),
        "volume_flow_ratio_out_in": float(mean_velocity[-1] / mean_velocity[0]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=float, default=0.3)
    parser.add_argument("--radius", type=float, default=0.004)
    parser.add_argument("--pin", type=float, default=101325.0)
    parser.add_argument("--pout", type=float, default=101324.9973)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--gas-constant", type=float, default=296.8)
    parser.add_argument("--viscosity", type=float, default=1.8e-5)
    parser.add_argument("--samples", type=int, default=33)
    parser.add_argument("--out", default="tests/docs/experiments/ax_real_flux_probe_2026-11-02/lowmach_pipe_oracle.json")
    args = parser.parse_args()
    result = solve_pipe(args.length, args.radius, args.pin, args.pout,
                        args.temperature, args.gas_constant, args.viscosity,
                        args.samples)
    result.update({
        "model": "isothermal compressible Hagen-Poiseuille finite-volume oracle",
        "length_m": args.length, "radius_m": args.radius,
        "pressure_in_pa": args.pin, "pressure_out_pa": args.pout,
        "temperature_k": args.temperature,
        "specific_gas_constant_J_kgK": args.gas_constant,
        "dynamic_viscosity_Pa_s": args.viscosity,
        "note": "Physical analytical reference; mdot is determined by pressure drop, not prescribed.",
    })
    if result["mass_flux_relative_span"] > 2e-14:
        raise AssertionError("finite-volume oracle violated its mass-flux invariant")
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "model", "mass_flow_kg_s", "density_ratio_out_in",
        "velocity_ratio_out_in", "volume_flow_ratio_out_in",
        "mass_flux_relative_span", "note")}, indent=2))


if __name__ == "__main__":
    main()
