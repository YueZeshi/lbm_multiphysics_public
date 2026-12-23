"""`tau` comes from ONE kinematic book; Eucken's mu is `rho_g * nu`.

Two defects of the same family (2026-11-26 correctness audit), both caused by
2D/3D reading the stored `visco` as a DYNAMIC mu while it is KINEMATIC nu:

1. ``kinetic_viscosity`` divided that nu by ``rho`` again under
   ``eos != INCOMPRESSIBLE`` (2D) / ``eos == COMPRESSIBLE`` (3D).  The division
   is invisible while ``rho ~ 1`` and costs ``1/rho`` as soon as the gas really
   compresses (rho peaks at 1.3 in an ax pyrolysis leg -> nu 23 % low, omega
   23 % high).  ax forbids the pattern in so many words
   (``LBM_ax/_flow.py::_mu_lu``: "Do NOT reintroduce ``3*visco/rho`` -- that
   divides a kinematic viscosity by the lattice density, is invisible only
   because rho ~ 1").  2D/3D kept it, so the two formats disagreed with ax by
   ``rho_lat``.

2. ``eucken_dynamic_mu`` returned ``nu_phys`` (``*dx^2/dt`` on a kinematic
   value) where the Eucken formula wants ``mu = rho_g * nu``.  ax multiplies by
   ``rho_mix`` at the same place.  2D/3D's ``init_simulation`` even refuses
   ``eucken + basis: kinematic`` Sutherland *because* the polynomial would be
   read as a mu -- but the CONSTANT and MIXTURE arms had no such guard and were
   silently ``rho_g`` too small (~1.18x for air), so the gas conductivity and
   the DERIVED alpha were short by that factor.

What this file pins (white box, no time integration -- the numbers are read out
of the kernels, so a drift cannot hide behind a converged profile):

1. ``tau(i) == 0.5 + 3*nu_lu`` with ``nu_lu = nu_phys*dt/dx^2``, for BOTH EOS
   books and for ``rho = 1.0`` AND ``rho = 1.3``.  Density must not enter.
2. ``eucken_dynamic_mu(i) == rho_phys(i) * nu_phys`` for the CONSTANT arm
   (the one combination that used to slip through), and ``== mu`` directly when
   ``basis: dynamic``.

Taichi note: ``eos`` is consumed inside ``ti.static``, so a fresh ``ti.init`` per
test keeps the traced specialisations apart (same pattern as
``tests/core/test_eucken_conductivity_2d3d.py``).
"""

import pytest
import taichi as ti

from LBM.util.flag import FLUID_STATE_EQUATION

pytestmark = [pytest.mark.flow, pytest.mark.regression]

DX = 2e-4
DT = 5e-5
NU_PHYS = 3e-5
#: Lattice nu the two books must both reduce to.
NU_LU = NU_PHYS * DT / DX**2
P0 = 1.0e5
R_SPEC = 287.0
T_REF = 300.0
#: A pyrolysis leg's peak lattice density -- where the old division cost 23 %.
RHO_HOT = 1.3


@pytest.fixture(autouse=True)
def _fresh_runtime():
    ti.init(arch=ti.cpu, default_fp=ti.f32)


def _build_2d(eos):
    from LBM.LBM2D import LBM2DSolver as Solver

    s = Solver(X=0.006, Y=0.006, Z=0.001, dx=DX, dt=DT, isThermal=True)
    s.TF.v_ref, s.TF.v_scale = T_REF, 1.0
    s.set_gas_state(P0, R_SPEC, T_REF)
    s.set_viscosity(NU_PHYS)  # CONSTANT, physical m^2/s
    s.eos = eos
    s.init_simulation()
    s.rho.fill(1.0)
    s.TF.S.fill(0.0)
    ti.sync()
    return s


def _build_3d(eos):
    from LBM.LBM3D import LBM3DSolver as Solver

    s = Solver(X=0.006, Y=0.006, Z=0.006, dx=DX, dt=DT, isThermal=True)
    s.TF.v_ref, s.TF.v_scale = T_REF, 1.0
    s.set_gas_state(P0, R_SPEC, T_REF)
    s.set_viscosity(NU_PHYS)
    s.eos = eos
    s.init_simulation()
    s.rho.fill(1.0)
    s.TF.S.fill(0.0)
    ti.sync()
    return s


# ---------------------------------------------------------------------------
# 1. tau must not see the density field
# ---------------------------------------------------------------------------


@ti.kernel
def _probe_tau_2d(s: ti.template(), out: ti.template()):
    i = ti.Vector([2, 2, 0])
    out[0] = s.flow.tau(i)
    out[1] = s.flow.kinetic_viscosity(i)
    out[2] = s.rho[i]


@ti.kernel
def _probe_tau_3d(s: ti.template(), out: ti.template()):
    i = ti.Vector([2, 2, 2])
    out[0] = s.tau(i)
    out[1] = s.kinetic_viscosity(i)
    out[2] = s.rho[i]


def _check_tau(probe, s, tag):
    out = ti.field(ti.f32, shape=3)
    for rho0 in (1.0, RHO_HOT):
        s.rho.fill(rho0)
        ti.sync()
        probe(s, out)
        ti.sync()
        tau, nu, rho_seen = float(out[0]), float(out[1]), float(out[2])
        assert rho_seen == pytest.approx(rho0, rel=1e-6), (
            f"{tag}: the probe saw rho={rho_seen}, not the {rho0} that was written -- "
            f"the leg has no teeth"
        )
        assert nu == pytest.approx(NU_LU, rel=1e-5), (
            f"{tag}: kinetic_viscosity = {nu:.6g} at rho={rho0}, the input is "
            f"nu_lu = nu_phys*dt/dx^2 = {NU_LU:.6g}. A ratio of ~{rho0:.2f} means the "
            f"kernel divided a KINEMATIC nu by the lattice density again"
        )
        assert tau == pytest.approx(0.5 + 3.0 * NU_LU, rel=1e-5), (
            f"{tag}: tau = {tau:.6g} at rho={rho0}, expected 0.5 + 3*nu_lu = "
            f"{0.5 + 3.0 * NU_LU:.6g}"
        )


def test_2d_tau_is_density_independent_compressible():
    _check_tau(_probe_tau_2d, _build_2d(FLUID_STATE_EQUATION.COMPRESSIBLE), "2D/compressible")


def test_2d_tau_is_density_independent_incompressible():
    _check_tau(_probe_tau_2d, _build_2d(FLUID_STATE_EQUATION.INCOMPRESSIBLE), "2D/incompressible")


def test_3d_tau_is_density_independent_compressible():
    _check_tau(_probe_tau_3d, _build_3d(FLUID_STATE_EQUATION.COMPRESSIBLE), "3D/compressible")


def test_3d_tau_is_density_independent_incompressible():
    _check_tau(_probe_tau_3d, _build_3d(FLUID_STATE_EQUATION.INCOMPRESSIBLE), "3D/incompressible")


# ---------------------------------------------------------------------------
# 2. Eucken's mu is rho_g * nu
# ---------------------------------------------------------------------------


@ti.kernel
def _probe_mu_2d(s: ti.template(), out: ti.template()):
    i = ti.Vector([2, 2, 0])
    out[0] = s.eucken_dynamic_mu(i)
    out[1] = s._rho_phys(i)


@ti.kernel
def _probe_mu_3d(s: ti.template(), out: ti.template()):
    i = ti.Vector([2, 2, 2])
    out[0] = s.eucken_dynamic_mu(i)
    out[1] = s._rho_phys(i)


def _check_eucken_mu(probe, s, tag):
    out = ti.field(ti.f32, shape=2)
    for rho0 in (1.0, RHO_HOT):
        s.rho.fill(rho0)
        ti.sync()
        probe(s, out)
        ti.sync()
        mu, rho_phys = float(out[0]), float(out[1])
        assert rho_phys > 1.05, (
            f"{tag}: rho_phys = {rho_phys:.4g} is still the lattice identity -- no gas "
            f"state, the leg has no teeth"
        )
        assert mu == pytest.approx(rho_phys * NU_PHYS, rel=2e-4), (
            f"{tag}: eucken_dynamic_mu = {mu:.6g} Pa s at rho_lat={rho0}, expected "
            f"rho_phys*nu_phys = {rho_phys * NU_PHYS:.6g}. Reporting nu_phys here "
            f"(ratio 1/{rho_phys:.3f}) makes the Eucken k and the DERIVED alpha short "
            f"by rho_g"
        )
        assert not mu == pytest.approx(NU_PHYS, rel=1e-3), (
            f"{tag}: eucken_dynamic_mu fell back to the kinematic value"
        )


def test_2d_eucken_mu_is_dynamic_not_kinematic():
    _check_eucken_mu(_probe_mu_2d, _build_2d(FLUID_STATE_EQUATION.COMPRESSIBLE), "2D")


def test_3d_eucken_mu_is_dynamic_not_kinematic():
    _check_eucken_mu(_probe_mu_3d, _build_3d(FLUID_STATE_EQUATION.COMPRESSIBLE), "3D")


# ---------------------------------------------------------------------------
# 3. the dynamic-Sutherland arm keeps its own book (no double conversion)
# ---------------------------------------------------------------------------


AS_SUTH = 1.67212e-06
TS_SUTH = 170.672


def test_dynamic_sutherland_reports_mu_directly():
    """`basis: dynamic` already stores a mu: eucken_dynamic_mu must NOT re-multiply."""
    from LBM.LBM2D import LBM2DSolver as Solver

    s = Solver(X=0.006, Y=0.006, Z=0.001, dx=DX, dt=DT, isThermal=True)
    s.TF.v_ref, s.TF.v_scale = T_REF, 1.0
    s.set_gas_state(P0, R_SPEC, T_REF)
    s.set_viscosity_sutherland(AS_SUTH, TS_SUTH, dynamic=True)
    s.eos = FLUID_STATE_EQUATION.COMPRESSIBLE
    s.init_simulation()
    s.rho.fill(RHO_HOT)
    s.TF.S.fill(0.0)
    ti.sync()

    out = ti.field(ti.f32, shape=2)
    _probe_mu_2d(s, out)
    ti.sync()
    mu, rho_phys = float(out[0]), float(out[1])
    mu_poly = AS_SUTH * T_REF**1.5 / (T_REF + TS_SUTH)
    assert mu == pytest.approx(mu_poly, rel=2e-4), (
        f"dynamic basis: eucken_dynamic_mu = {mu:.6g}, the polynomial is {mu_poly:.6g} "
        f"Pa s; multiplying by rho_phys={rho_phys:.4g} again would be a second "
        f"conversion"
    )
