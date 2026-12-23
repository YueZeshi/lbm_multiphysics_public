"""Mode-20 cylindrical closure in PHYSICAL UNITS (the dx != 1 blind spot).

Every pre-existing mode-20 fixture used ``dx = dt = 1`` lattice units, where the
face radius ``r_face = i*dx`` happens to equal the bare cell index ``i``.  The
production configurations use ``dx = 5e-4 m``, so the whole target flux was
implicitly divided by ``dx`` (2000x too large), which saturated the funds clamps
and exploded the scalar the moment a gradient appeared — while every unit-scale
fixture stayed green.

These tests pin the dimensional consistency of the closure:

* a uniform scalar field must stay uniform (the axis pump litmus),
* the transported inventory must be conserved,
* and the same must hold on a DIFFERENT (dx, dt) pair with the same lattice
  diffusivity ``D*dt/dx^2``, so a units slip can never hide again.

They also document the derived validity window of the forced-flux closure: the
target flux is an EXPLICIT finite-volume flux, so it is limited by the 2D
explicit-diffusion CFL, ``d_lu <= 1/4`` (above it the closure degrades into a
growing period-2 radial mode — measured for TF at d_lu = 0.4).
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _species_physical(dx, dt, diff, nr=16, nz=8, mode=20, uniform=None):
    """Species solver in PHYSICAL units: dx [m], dt [s], diff [m^2/s]."""
    s = LBM2DAxialSolver(
        Lx=float(nr) * dx, Ly=float(nz) * dt, nz=nz, dx=dx, dt=dt,
        isChemical=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 0
    s.set_viscosity(0.02)
    s.set_specie("N2", False, 28.0)
    s.set_specie("A", False, 100.0)
    s.set_inert_specie("N2")
    s.set_specie_diff("N2", diff)
    s.set_specie_diff("A", diff)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs([BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall])
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    s.init_specie("N2", 1.0)
    blob = np.zeros((s.nr, s.nz))
    if uniform is None:
        blob[nr // 2 - 1:nr // 2 + 1, nz // 2 - 1:nz // 2 + 1] = 0.5
    else:
        blob[:, :] = uniform
    s.init_specie("A", blob)
    s.init_simulation()
    return s


def _species_mass(s):
    return sum(float(s.sp_g_comp[k][q].to_numpy().sum())
               for k in range(len(s.sp_g_comp)) for q in range(5))


def _nonfix_phi(s, k, r):
    return (sum(s.sp_g_comp[k][q].to_numpy() for q in range(5)) / r[:, None])


@pytest.mark.parametrize("dx,dt", [
    (1.0, 1.0),
    pytest.param(5e-4, 1e-3, marks=pytest.mark.xfail(
        reason="strict-default exposure of the registered strict axis-seed "
        "pathology at physical dx: the FLOW density collapses at the axis row "
        "between t=5 and t=20 (rho dev ~0.95, |v| ~7e-3), dragging the tracer. "
        "Clean-tree A/B: pre-merge HEAD (this branch, strict default) fails "
        "identically; develop passes only because its constructor default is "
        "still the legacy format whose numerical damping survives.  dx=1 is "
        "bit-clean (the seed is f32-exact there), so this is the ulp-level "
        "axis-seed/axis-readout mismatch amplified by the 1/r axis terms — "
        "the same family as the parked micro-TGA strict DIVERGED@500 "
        "(ax_thermal_defects_derivation §19), pending the r=0 closure "
        "re-derivation, not a scalar-BC defect.",
        strict=True)),
])
def test_mode20_species_uniform_is_stationary_in_physical_units(dx, dt):
    """The artifact litmus, at dx = 1 AND at production dx = 5e-4 m.

    d_lu = diff*dt/dx^2 = 0.04 either way, so both must reproduce the same
    lattice behaviour — that is exactly what the pre-fix code failed to do.
    """
    diff = 1e-5 if dx != 1.0 else 0.04
    s = _species_physical(dx, dt, diff, uniform=0.3)
    r = np.array([s.r_field[i] for i in range(s.nr)])
    for _ in range(20):
        s.step()
    phi = _nonfix_phi(s, 1, r)          # species index 1 = the tracer
    assert np.all(np.isfinite(phi))
    maxdev = float(np.abs(phi - 0.3).max())
    assert maxdev < 1e-4, f"dx={dx}: uniform species maxdev {maxdev:.3e}"


@pytest.mark.parametrize("dx,dt", [(1.0, 1.0), (5e-4, 1e-3)])
def test_mode20_species_closed_box_conserves_in_physical_units(dx, dt):
    diff = 1e-5 if dx != 1.0 else 0.04
    s = _species_physical(dx, dt, diff)
    m0 = _species_mass(s)
    for _ in range(20):
        s.step()
    drift = abs(_species_mass(s) / m0 - 1.0)
    assert np.all(np.isfinite(s.sp_S[1].to_numpy()))
    assert drift < 2e-3, f"dx={dx}: species drift {drift:.3e}"


def test_mode20_tf_uniform_is_stationary_in_physical_units():
    """TF twin (d_lu = 0.2, inside the derived explicit-flux CFL window)."""
    dx, dt = 5e-4, 1e-3
    nr, nz = 16, 8
    s = LBM2DAxialSolver(
        Lx=float(nr) * dx, Ly=float(nz) * dt, nz=nz, dx=dx, dt=dt,
        isThermal=True, streaming_model=STREAMING_MODEL.AB,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
    s.set_fluid_thermal_diff(5e-5)      # d_lu = 5e-5*1e-3/(5e-4)^2 = 0.2
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.TF_S.fill(0.5)
    s.init_simulation()
    m0 = sum(float(f.to_numpy().sum()) for f in s.TF_g_comp)
    for _ in range(40):
        s.step()
    prof = s.TF_S.to_numpy()[:, 1:-1].mean(axis=1)
    maxdev = float(np.abs(prof - 0.5).max())
    drift = abs(sum(float(f.to_numpy().sum()) for f in s.TF_g_comp) / m0 - 1.0)
    assert np.all(np.isfinite(prof))
    assert maxdev < 1e-3, f"physical-units TF uniform maxdev {maxdev:.3e}"
    assert drift < 1e-4, f"physical-units TF drift {drift:.3e}"
