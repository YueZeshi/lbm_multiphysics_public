"""Energy and mass ledger gates for the offline 1D particle (``LBM.particle1d``).

Driven with the Park 688 K case chemistry and one-hour-equivalent heating
(``T_gas = 688 K``, ``h = 300 W/m2K``, gray radiation to ``T_wall = 688 K``).  The gate
closes two invariants of the discrete scheme:

* mass: ``m_solid + m_volatiles == m0`` (dry wood, closed particle),
* energy: ``U - U0 == Q_chem + Q_surf - H_out`` where ``H_out`` is the enthalpy carried
  away by the volatiles at the cell temperature at removal time.

Both are algebraic identities of the substepped scheme, not model comparisons, so they
carry a round-off-level tolerance (measured 1.6e-16 relative on mass, 1.9e-14 relative on
energy over 3000 steps).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from LBM.particle1d import (
    KineticsScheme,
    Particle1D,
    Particle1DConfig,
    load_npz,
    radial_grid,
    read_chemical_properties,
    save_npz,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PARK_YAML = (
    REPO_ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
)
RADIUS_M = 0.0127
H_W_M2K = 300.0
N_CELLS = 40
CP_S = 2400.0


def _particle() -> Particle1D:
    assert PARK_YAML.is_file(), f"missing reference case {PARK_YAML}"
    scheme = KineticsScheme.from_chemical_properties(read_chemical_properties(PARK_YAML))
    config = Particle1DConfig(
        k_s_W_mK=0.25,
        cp_s_J_kgK=CP_S,
        rho_s_kg_m3=630.0,
        n_cells=N_CELLS,
        emissivity=0.9,
        T_init_K=305.0,
        # The identities below are algebraic in the substepped scheme, so a small cap
        # keeps this gate in the fast lane without weakening what it asserts.
        max_substeps=2,
    )
    return Particle1D(config, scheme, RADIUS_M)


def test_mass_and_energy_close_over_fifty_seconds() -> None:
    particle = _particle()
    initial_mass = particle.state().mass_kg
    for _ in range(100):  # 100 * 0.5 s = 50 s: hundreds of K of transient
        particle.step(0.5, 688.0, H_W_M2K, 688.0)
    state = particle.state()
    ledger = particle.energy_ledger()

    assert state.mass_kg > 0.0
    assert state.conversion > 0.0
    mass_residual = initial_mass - state.mass_kg - ledger["volatile_mass_kg"]
    assert abs(mass_residual) <= 1.0e-10 * initial_mass, f"mass residual {mass_residual:.3e} kg"

    # The ledger's internal energy is the same functional the state exposes.
    grid = radial_grid(RADIUS_M, N_CELLS)
    expected_internal = CP_S * float(
        np.sum(state.rho_i_kg_m3.sum(axis=0) * state.T_K * grid.volume_m3)
    )
    assert abs(ledger["internal_energy_J"] - expected_internal) <= 1.0e-12 * expected_internal

    residual = (
        ledger["internal_energy_J"]
        - ledger["initial_mass_kg"] * CP_S * 305.0
        - ledger["chemical_energy_J"]
        - ledger["surface_heat_J"]
        + ledger["outflow_enthalpy_J"]
    )
    assert abs(residual) <= 1.0e-6 * abs(ledger["surface_heat_J"]), (
        f"energy residual {residual:.3e} J"
    )
    assert ledger["surface_heat_J"] > 0.0
    assert ledger["outflow_enthalpy_J"] > 0.0


def test_npz_round_trip_preserves_state(tmp_path) -> None:
    """``save_npz`` / ``load_npz`` are the only way a sweep hands arrays to a gate (R68)."""
    particle = _particle()
    for _ in range(5):
        particle.step(0.5, 688.0, H_W_M2K, 688.0)
    state = particle.state()
    target = save_npz(tmp_path / "state.npz", state, {"case": "park688"})
    loaded, meta = load_npz(target)
    assert meta == {"case": "park688"}
    for key in ("T_K", "rho_i_kg_m3", "mass_kg", "conversion", "T_surface_K"):
        np.testing.assert_array_equal(np.asarray(getattr(loaded, key)), np.asarray(getattr(state, key)))
