"""Analytic pressure-driven Darcy network gates for the AX sandwich case."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/ax_porous_sandwich_darcy_network_oracle.py"
SPEC = importlib.util.spec_from_file_location("ax_darcy_network_oracle", SCRIPT)
ORACLE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ORACLE)


def test_serial_layer_pressure_drops_follow_darcy_resistance_and_sum_to_dp():
    result = ORACLE.solve_network(101325.0, 101269.0, 1.5e-5, 688.0, 296.8)
    pressure_sq_drops = np.array([
        layer["pressure_in_pa"] ** 2 - layer["pressure_out_pa"] ** 2
        for layer in result["layers"]
    ])
    resistances = np.array([layer["darcy_m2_inv"] * (layer["z1_m"] - layer["z0_m"])
                            for layer in result["layers"]])
    assert sum(layer["delta_p_pa"] for layer in result["layers"]) == pytest.approx(56.0, rel=1e-13)
    assert pressure_sq_drops / pressure_sq_drops.sum() == pytest.approx(
        resistances / resistances.sum(), rel=1e-12)
    assert all(layer["pressure_out_pa"] < layer["pressure_in_pa"] for layer in result["layers"])
    assert result["pressure_pa"][0] == pytest.approx(101325.0)
    assert result["pressure_pa"][-1] == pytest.approx(101269.0)
    assert result["z_m"][0] == pytest.approx(0.0285)
    assert result["z_m"][-1] == pytest.approx(0.0415)
    assert result["layers"][1]["z0_m"] == pytest.approx(0.0335)
    assert result["layers"][1]["z1_m"] == pytest.approx(0.0365)


def test_isothermal_gas_eos_makes_mass_flux_constant_across_pressure_drop():
    result = ORACLE.solve_network(101325.0, 101269.0, 1.5e-5, 688.0, 296.8)
    assert result["mass_flux_relative_span"] < 2e-15
    assert result["mass_flux_in_kg_m2_s"] == pytest.approx(
        result["mass_flux_out_kg_m2_s"], rel=2e-15)
    rho_ratio = result["gas_density_kg_m3"][-1] / result["gas_density_kg_m3"][0]
    assert rho_ratio == pytest.approx(101269.0 / 101325.0, rel=2e-15)
    assert result["superficial_velocity_m_s"] > 0.0
    np.testing.assert_allclose(
        np.asarray(result["gas_density_kg_m3"])
        * np.asarray(result["superficial_velocity_profile_m_s"]),
        result["mass_flux_in_kg_m2_s"], rtol=2e-15, atol=0.0)
    assert result["superficial_velocity_profile_m_s"][-1] > result["superficial_velocity_m_s"]


def test_velocity_driven_reference_predicts_small_physical_pressure_drop():
    result = ORACLE.pressure_drop_for_inlet_velocity(101325.0, 0.005, 1.5e-5, 688.0, 296.8)
    assert result["delta_p_pa"] == pytest.approx(0.26662535, rel=2e-7)
    assert result["mass_flux_kg_m2_s"] == pytest.approx(
        101325.0 / (296.8 * 688.0) * 0.005, rel=2e-15)
    assert result["p_out_pa"] < result["p_in_pa"]
def test_pressure_network_rejects_nonphysical_inputs():
    with pytest.raises(ValueError, match="p_in > p_out"):
        ORACLE.solve_network(100000.0, 101000.0, 1.5e-5, 688.0, 296.8)
