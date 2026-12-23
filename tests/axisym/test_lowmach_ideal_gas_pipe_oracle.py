"""Analytic finite-volume ideal-gas pipe oracle tests."""
import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/experiments/lowmach_ideal_gas_pipe_oracle.py"
SPEC = importlib.util.spec_from_file_location("lowmach_pipe_oracle", SCRIPT)
ORACLE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ORACLE)


def test_pressure_driven_pipe_conserves_mass_and_has_physical_density_velocity_response():
    result = ORACLE.solve_pipe(
        length_m=0.3,
        radius_m=0.004,
        pressure_in_pa=101325.0,
        pressure_out_pa=101324.9973,
        temperature_k=300.0,
        gas_constant=296.8,
        dynamic_viscosity_pa_s=1.8e-5,
        samples=101,
    )
    mass_flux = np.asarray(result["mass_flux_kg_m2_s"])
    assert result["mass_flow_kg_s"] > 0.0
    assert result["mass_flux_relative_span"] < 2e-14
    assert np.ptp(mass_flux) < 2e-14 * mass_flux[0]
    assert np.isclose(result["density_ratio_out_in"], 101324.9973 / 101325.0,
                      rtol=2e-15)
    assert np.isclose(result["velocity_ratio_out_in"], 101325.0 / 101324.9973,
                      rtol=2e-15)
    # At fixed area, local volume flux increases downstream although mdot stays fixed.
    assert np.isclose(result["volume_flow_ratio_out_in"],
                      101325.0 / 101324.9973, rtol=2e-15)


def test_oracle_rejects_nonphysical_or_ambiguous_input():
    base = (0.024, 0.008, 101325.0, 100000.0, 300.0, 296.8, 1.8e-5, 10)
    invalid = (
        (0.0,) + base[1:],
        base[:2] + (100000.0, 101325.0) + base[4:],
        base[:-1] + (1,),
    )
    for args in invalid:
        try:
            ORACLE.solve_pipe(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid oracle input accepted: {args!r}")
