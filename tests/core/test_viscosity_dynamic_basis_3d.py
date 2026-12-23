"""3D must honour ``flowProperties.viscosity.basis: dynamic``, not refuse it.

Defect (found 2026-11-15 while pricing the park6 3D-vs-ax caliber): the parity twin
generator copied ax's ``basis: dynamic`` into every 3D twin, and the solver refused
it at construction --

    ValueError: flowProperties.viscosity.basis: dynamic is not supported on 3D:
    ... 3D has no gas-state book (only LBM_ax does).

That message had gone stale: ``src/LBM/LBM3D/_pressure.py`` already owns
``set_gas_state`` and ``_rho_phys`` (the capacity book uses it). The consequence was
that the six "same-caliber" twins could not run at all, so every 3D leg in the
campaign silently used ``kinematic`` while its ax reference used ``dynamic`` -- a
book worth +4.2 K on the pellet surface at 30 s (measured on the ax side, same
config otherwise).

The two books differ by ``rho_g = P0/(R T)``: ``As T^1.5/(T + Ts)`` is either a
kinematic nu (historical) or OpenFOAM's DYNAMIC mu (``transport: sutherland``), and
reading the latter as nu under-predicts viscosity by rho_g (2.58x at 879 K).

What this file pins:

1. **The dynamic arm converts with the gas state** -- ``kinetic_viscosity`` equals
   ``mu(T) * R * T / P0 * dt/dx^2``, i.e. it divides by ``_rho_phys`` exactly as
   ``LBM_ax/_flow.py:210-214`` does.
2. **The kinematic arm is untouched** -- same solver, same numbers, no rho division,
   so archived 3D digits cannot move.
3. **A missing gas state is loud** -- ``basis: dynamic`` without
   ``flowProperties.gasState`` raises at ``init_simulation`` naming the key, instead
   of silently dividing by the identity (R16).

Role:
    Gate for the 3D dynamic-Sutherland book (``flowProperties.viscosity.basis``).
Callers:
    ``pytest`` (fast lane). Related: ``src/LBM/LBM3D/_io.py::set_viscosity_sutherland``,
    ``src/LBM/LBM3D/_evolution.py::kinetic_viscosity``,
    ``src/LBM/LBM3D/_initialize.py::init_simulation``.
"""

import pytest
import taichi as ti

pytestmark = [pytest.mark.flow, pytest.mark.regression]

P0 = 1.0e5
R_GAS = 287.0
T_REF = 879.0
AS = 1.67212e-06
TS = 170.672


def _build(dynamic: bool, with_gas_state: bool = True):
    """A 3D thermal solver whose Sutherland arm is settled before ``init_simulation``."""
    from LBM.LBM3D import LBM3DSolver

    s = LBM3DSolver(X=0.006, Y=0.006, Z=0.006, dx=0.001, dt=1e-6, isThermal=True)
    if with_gas_state:
        s.set_gas_state(P0, R_GAS, T_REF)
    s.set_viscosity_sutherland(AS, TS, dynamic=dynamic)
    s.init_simulation()
    s.rho.fill(1.0)
    s.TF.S.fill(0.0)  # T = v_ref + S*v_scale
    s.TF.v_ref, s.TF.v_scale = T_REF, 1.0
    ti.sync()
    return s


def _probe_nu_dynamic(s, flat_idx: int) -> float:
    """``kinetic_viscosity`` at a flat C-order cell (distinct name: kernel cache)."""
    ny, nz = int(s.ny), int(s.nz)
    out = ti.field(float, shape=())

    @ti.kernel
    def _read_nu_dynamic(out: ti.template(), a: ti.i32):
        vec = ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])
        out[None] = s.kinetic_viscosity(vec)

    _read_nu_dynamic(out, flat_idx)
    ti.sync()
    return float(out[None])


def _probe_nu_kinematic(s, flat_idx: int) -> float:
    """Same read for the kinematic book, under its own kernel name."""
    ny, nz = int(s.ny), int(s.nz)
    out = ti.field(float, shape=())

    @ti.kernel
    def _read_nu_kinematic(out: ti.template(), a: ti.i32):
        vec = ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])
        out[None] = s.kinetic_viscosity(vec)

    _read_nu_kinematic(out, flat_idx)
    ti.sync()
    return float(out[None])


def _mu_lu(s) -> float:
    """Sutherland mu at T_REF, already converted to lattice units."""
    return AS * T_REF**1.5 / (T_REF + TS) * float(s.dt) / float(s.dx) ** 2


def test_dynamic_basis_divides_by_the_physical_density():
    s = _build(dynamic=True)
    nu = _probe_nu_dynamic(s, 0)
    rho_phys = P0 / (R_GAS * T_REF)  # 0.396 kg/m3 at 879 K
    mu_lu = _mu_lu(s)
    # nu = mu_lu / rho_phys, the ax conversion nu = mu*R*T/P0.
    assert nu == pytest.approx(mu_lu / rho_phys, rel=1e-5), (
        f"dynamic basis must divide the dynamic mu by rho_g={rho_phys:.4f}; "
        f"got nu={nu:.6e}, mu_lu={mu_lu:.6e}"
    )
    # Teeth: the two books must not coincide (rho_g != 1 at 879 K).
    assert nu != pytest.approx(mu_lu, rel=1e-3)


def test_kinematic_basis_stays_on_the_archived_book():
    s = _build(dynamic=False)
    nu = _probe_nu_kinematic(s, 0)
    mu_lu = _mu_lu(s)
    assert nu == pytest.approx(mu_lu, rel=1e-5), (
        f"kinematic basis must NOT divide by rho (archived digits); got nu={nu:.6e} "
        f"vs mu_lu={mu_lu:.6e}"
    )


def test_dynamic_basis_without_gas_state_raises_loudly():
    with pytest.raises(ValueError, match="gasState"):
        _build(dynamic=True, with_gas_state=False)
