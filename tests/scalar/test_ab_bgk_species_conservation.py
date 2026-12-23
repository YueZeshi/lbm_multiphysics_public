"""Small real-solver regressions for 2D AB BGK species mass and inert closure."""

from copy import deepcopy

import numpy as np
import pytest
import taichi as ti

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config

pytestmark = [pytest.mark.scalar, pytest.mark.slow, pytest.mark.regression]


def _case(n_active):
    cfg = build_case(
        dim=2, nx=12, ny=6, dx=1e-3, dt=1e-4,
        name="ab_bgk_species", chemistry=True, viscosity=1e-3,
        bc=dict.fromkeys(("left", "right", "down", "up"), "periodic"),
    )
    template = deepcopy(cfg["chemicalProperties"]["species"]["N2"])
    species = {"N2": deepcopy(template)}
    for k in range(n_active):
        species[f"gas{k}"] = deepcopy(template)
        species[f"gas{k}"]["diffusitivity"]["value"] = 5e-4 + k * 1e-4
    # Include a fixed species so registered and active counts differ.
    species["solid"] = deepcopy(cfg["chemicalProperties"]["species"]["wood"])
    cfg["chemicalProperties"]["species"] = species
    cfg["chemicalProperties"]["reactions"] = []
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic"}
    return cfg


@pytest.mark.parametrize("n_active,variable_rho", [(0, False), (2, False), (6, True)])
def test_no_reaction_mixture_mass_and_inert_closure(n_active, variable_rho, tmp_path, monkeypatch):
    """Transport conserves each sum(rho*S); inert is a residual, not a DDF."""
    monkeypatch.chdir(tmp_path)
    # The config loader resets Taichi; constrain its initialization too.
    original_init = ti.init

    def serial_init(*args, **kwargs):
        kwargs["cpu_max_num_threads"] = 1
        original_init(*args, **kwargs)

    monkeypatch.setattr(ti, "init", serial_init)
    cfg = _case(n_active)
    assert validate_config(cfg, dim=2) == 0
    lb = run_case(cfg, steps=0)
    active = [sp for sp in lb.species if not sp.fix and not sp.isInert]
    assert len(active) == n_active
    shape = lb.rho.to_numpy().shape
    wave = np.broadcast_to(np.cos(2 * np.pi * np.arange(shape[0]) / shape[0])[:, None, None], shape)
    rho = np.full(shape, 1.3, dtype=np.float32)
    if variable_rho:
        rho += np.asarray(0.03 * wave, dtype=np.float32)
    lb.rho.from_numpy(rho)
    lb.v.fill(0)
    total = np.zeros(shape)
    for k, sp in enumerate(active):
        value = 0.04 + k * 0.012 + 0.008 * wave * (-1) ** k
        sp.S.from_numpy(np.asarray(value, dtype=np.float32))
        total += value
    lb.inertSpecie.S.from_numpy(np.asarray(1 - total, dtype=np.float32))
    lb.init_kernel()
    initial_mass = [np.sum(rho * sp.S.to_numpy(), dtype=np.float64) for sp in active]
    initial_inert_mass = np.sum(rho * lb.inertSpecie.S.to_numpy(), dtype=np.float64)
    initial_total_mass = np.sum(rho, dtype=np.float64)
    initial_profiles = [sp.S.to_numpy().copy() for sp in active]

    for _ in range(12):
        lb.step()
        rho_now = lb.rho.to_numpy()
        assert np.all(np.isfinite(rho_now))
        assert np.min(rho_now) > 1.1  # Ensure the normalization check is not rho=1.
        total_now = np.zeros(shape)
        for sp, mass in zip(active, initial_mass):
            scalar = sp.S.to_numpy()
            phi = sum(field.to_numpy() for field in sp.g_comp)
            np.testing.assert_allclose(scalar[..., 0], phi / rho_now[..., 0], rtol=2e-6, atol=2e-7)
            np.testing.assert_allclose(np.sum(phi, dtype=np.float64), mass, rtol=4e-6, atol=2e-6)
            np.testing.assert_allclose(sp.dS.to_numpy(), 0, atol=0)
            assert np.min(scalar) > 0
            total_now += scalar
        inert = lb.inertSpecie.S.to_numpy()
        np.testing.assert_allclose(inert, 1 - total_now, rtol=2e-6, atol=2e-7)
        # Algebraic inert closure inherits any flow-density mass drift.
        expected_inert_mass = initial_inert_mass
        if variable_rho:
            expected_inert_mass += np.sum(rho_now, dtype=np.float64) - initial_total_mass
        np.testing.assert_allclose(np.sum(rho_now * inert, dtype=np.float64), expected_inert_mass, rtol=4e-6, atol=2e-6)
        assert np.min(inert) > 0
    for sp, initial in zip(active, initial_profiles):
        assert np.max(np.abs(sp.S.to_numpy() - initial)) > 1e-4

    if n_active > 4:
        # Distinct pending sources include active-species indices beyond 3.
        # An inactive macro preserves them without changing the stored moment.
        expected_active = []
        old_sources = []
        lb._chem_active[None] = 0
        for k, sp in enumerate(active):
            phi = sum(field.to_numpy() for field in sp.G_comp)
            old_source = 0.001 * (k + 1)
            sp.dS.fill(old_source)
            old_sources.append(old_source)
            expected_active.append(phi / rho_now[..., 0])
        lb.step_ab_macro_scalar()
        for sp, expected, source in zip(active, expected_active, old_sources):
            np.testing.assert_allclose(sp.S.to_numpy()[..., 0], expected, rtol=2e-6, atol=2e-7)
            np.testing.assert_allclose(sp.dS.to_numpy(), source, rtol=1e-7)

        # The next active collision consumes each pending source exactly once.
        old_mass = [np.sum(sum(f.to_numpy() for f in sp.g_comp), dtype=np.float64) for sp in active]
        lb._chem_active[None] = 1
        lb.step_ab_scalar_sources()
        lb.step_ab_macro_scalar()  # Empty reactions prepare zero new sources.
        for sp, mass, source in zip(active, old_mass, old_sources):
            phi = sum(field.to_numpy() for field in sp.g_comp)
            np.testing.assert_allclose(np.sum(phi, dtype=np.float64), mass + source * phi.size, rtol=4e-6, atol=2e-6)
            np.testing.assert_allclose(sp.S.to_numpy()[..., 0], phi / rho_now[..., 0], rtol=2e-6, atol=2e-7)
            np.testing.assert_allclose(sp.dS.to_numpy(), 0, atol=0)

        # A negative final raw moment exercises raw_phi beyond index 3.
        # mass_fraction (default) keeps the algebraic moment S=phi/rho; the
        # negative composition is the transport-error flag's job, not a silent
        # legacy concentration clamp (S=max(0, phi/rho)).
        last = active[-1]
        for field in last.G_comp:
            field.fill(-0.002)
        lb.step_ab_macro_scalar()
        total_phi = sum(sum(field.to_numpy() for field in sp.G_comp) for sp in active)
        phi_last = sum(field.to_numpy() for field in last.G_comp)[0]
        np.testing.assert_allclose(
            last.S.to_numpy()[..., 0], phi_last / rho_now[..., 0], rtol=2e-6, atol=2e-7
        )
        np.testing.assert_allclose(lb.inertSpecie.S.to_numpy()[..., 0], 1 - total_phi / rho_now[..., 0], rtol=2e-6, atol=2e-7)
