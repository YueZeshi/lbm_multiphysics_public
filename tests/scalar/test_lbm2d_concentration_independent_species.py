"""2D concentration form: every species is transported on its own book.

The concentration form used to treat the inert as an algebraic remainder:
each active species was clamped to ``S = max(0, sum(g)/rho)`` and the inert was
rewritten as ``(rho - sum(active phi))/rho`` every macro step, while its own
populations were never collided or streamed.  A negative (diverging) active
moment therefore read back as "all species zero, inert = 1" with no error.

These legs pin the independent-transport contract (the ax contract): the inert
keeps its own concentration, nothing is clamped into it, and a negative
population stays visible and is reported instead of being hidden.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC, BC_FLOW, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow]

N = 6


def _solver(form="concentration", rho0=1.0, streaming=None, n=N,
            diff_a=1e-4, diff_n2=1e-4):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    extra = {} if streaming is None else {"streaming_model": streaming}
    s = LBM2DSolver(
        X=n * 1e-3, Y=n * 1e-3, Z=1e-4, dx=1e-3, dt=1e-4,
        name=f"conc_independent_{form}", isThermal=False, isChemical=True,
        **extra,
    )
    s.set_BCs([BC_FLOW.periodic] * 4)
    s.add_species("A", fixed=False, molar_mass=1.0)
    s.add_species("N2", fixed=False, molar_mass=0.028)
    s.set_inert_specie("N2")
    s.set_specie_diff("A", diff_a)
    s.set_specie_diff("N2", diff_n2)
    for name in ("A", "N2"):
        for face in range(4):
            s.set_specie_BC(name, face, BC.periodic)
    s.set_species_diffusion_form(form)
    s.init_simulation()
    s.rho.fill(rho0)
    s.v.fill(0)
    s.init_kernel()
    return s


def _seed(s, active, inert):
    s.species[0].S.fill(active)
    s.inertSpecie.S.fill(inert)
    s.init_kernel()


def _moment(specie):
    return float(sum(field.to_numpy().sum() for field in specie.g_comp))


def test_inert_is_transported_not_recomputed():
    """The inert keeps its own value and mass instead of becoming the remainder."""
    s = _solver()
    _seed(s, 0.5, 1.0)
    mass_active = _moment(s.species[0])
    mass_inert = _moment(s.inertSpecie)
    for _ in range(10):
        s.step()
    assert s.inertSpecie.S.to_numpy().mean() == pytest.approx(1.0, rel=1e-6)
    assert _moment(s.species[0]) == pytest.approx(mass_active, rel=1e-6)
    assert _moment(s.inertSpecie) == pytest.approx(mass_inert, rel=1e-6)


def test_inert_survives_active_moment_above_rho():
    """A > rho used to pin the inert to zero; it must now keep its own book."""
    s = _solver()
    _seed(s, 3.0, 1.0)
    for _ in range(5):
        s.step()
    assert s.species[0].S.to_numpy().mean() == pytest.approx(3.0, rel=1e-6)
    assert s.inertSpecie.S.to_numpy().mean() == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
def test_inert_diffuses_like_any_species(streaming):
    """The inert must actually be collided/streamed, not merely left alone."""
    s = _solver(streaming=streaming)
    blob = np.zeros((s.nx, s.ny, s.nz), dtype=np.float32)
    blob[2:4, 2:4, :] = 1.0
    s.inertSpecie.S.from_numpy(blob)
    s.init_kernel()
    mass0 = _moment(s.inertSpecie)
    peak0 = float(s.inertSpecie.S.to_numpy().max())
    for _ in range(40):
        s.step()
    assert _moment(s.inertSpecie) == pytest.approx(mass0, rel=1e-6)
    assert float(s.inertSpecie.S.to_numpy().max()) < 0.9 * peak0


def test_init_specie_matches_transport_convention():
    """init_g_from_S seeds the moment transport recovers (rho*S), not S."""
    s = _solver(rho0=2.0)
    s.init_specie("A", 0.5)
    s.step()
    assert s.species[0].S.to_numpy().mean() == pytest.approx(0.5, rel=1e-6)


def test_negative_populations_are_not_hidden_as_inert():
    """A negative population stays visible and is reported, never folded into N2."""
    s = _solver()
    _seed(s, 0.5, 1.0)
    for field in list(s.species[0].g_comp) + list(s.species[0].G_comp):
        field.fill(-0.01)
    s.step_ab_macro_scalar()
    assert s.species[0].S.to_numpy().mean() < 0.0
    assert s.inertSpecie.S.to_numpy().mean() == pytest.approx(1.0, rel=1e-6)
    assert not np.any(np.isnan(s.species[0].S.to_numpy()))


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
def test_correction_velocity_keeps_the_mixture_sum(streaming):
    """Unequal diffusivities make sum(D grad Y) nonzero.

    Without the correction velocity the pointwise mixture sum drifts (measured
    1.1e-2 at N=16 after 20 steps); with it only the discretization residual is
    left (2.5e-4), so the 2e-3 bound separates the two regimes.
    """
    s = _solver(streaming=streaming, n=16, diff_a=1e-4, diff_n2=5e-4)
    x = np.arange(16)[:, None, None] / 16.0
    a = 0.5 + 0.1 * np.cos(2 * np.pi * x)
    shape = (s.nx, s.ny, s.nz)
    s.species[0].S.from_numpy(np.broadcast_to(a, shape).astype(np.float32))
    s.inertSpecie.S.from_numpy(np.broadcast_to(1.0 - a, shape).astype(np.float32))
    s.init_kernel()
    assert s.species_correction_needed()
    for _ in range(20):
        s.step()
    total = s.species[0].S.to_numpy() + s.inertSpecie.S.to_numpy()
    assert np.max(np.abs(total - 1.0)) < 2e-3
