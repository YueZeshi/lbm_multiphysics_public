"""Axis read-out consistency: the transported average must win at r = 0.

The ax axis cell (i=0) is a real annulus [0, dx] with the finite volume radius
r_0 = dx/2, so its own average ``phi = ΣH/r_0`` is physically meaningful — it is
also what the collision equilibrium, the conservation diagnostics and the
cylindrical closure all use.

``apply_scalar_BC`` / the species macro kernel must NOT overwrite that value
with the neighbour's (a zeroGradient "mirror"): the mirror hands the chemistry
(and the output field) a concentration/temperature that contradicts the
transported distribution exactly where the ax pyrolysis cases put the particle
centre.

Pinned rule: ``sp_S[0]*rho == ΣH[0]/r_0`` (authoritative transported average).
"""
from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _species_solver(dx=1.0, dt=1.0, diff=0.04, nr=16, nz=8):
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
    # tracer blob centred on the axis: the axis and its neighbour must differ
    blob = np.zeros((s.nr, s.nz))
    for i in range(s.nr):
        blob[i, :] = 0.6 * np.exp(-(i * dx) ** 2 / (2 * (2.0 * dx) ** 2))
    s.init_specie("A", blob)
    s.init_simulation()
    return s


def _axis_values(s, k=1):
    """(transported ΣH/r_0, the chemistry/output input sp_S*rho) at i=0."""
    r0 = float(s.r_field[0])
    phi_H = float(sum(s.sp_g_comp[k][q][0, 2] for q in range(5))) / r0
    rho0 = float(s.rho[0, 2])
    return phi_H, float(s.sp_S[k][0, 2]) * rho0, rho0


def test_axis_readout_follows_transported_average():
    s = _species_solver()
    for _ in range(5):
        s.step()
    phi_H, phi_S, rho0 = _axis_values(s)
    assert np.isfinite(phi_H) and phi_H > 0.0
    assert abs(phi_S - phi_H) <= 1e-5 * max(1.0, abs(phi_H)), (
        f"axis sp_S*rho={phi_S:.6e} != ΣH/r_0={phi_H:.6e}")
