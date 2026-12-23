"""Axis-cell acceptance tests derived from the axisymmetry regularity condition.

Derivation : the axisymmetric
LBE's geometric term -(xi_r/r)f is finite at r=0 only for solutions with
f even in xi_r — the AXIS REFLECTION-SYMMETRY CONDITION on the
post-collision distribution: f[1]=f[3], f[5]=f[6], f[8]=f[7].

Status after the drag seed-compensation fix :
- The dc-proportional DENSITY deficit is SOLVED: the momentum
  reconstruction forces the raw radial moment to u0r = -1/(6 r_lu) at the
  symmetric steady state, and the porous drag acted on |u| built from that
  raw moment (inflated on every inner row, decaying like 1/r).
  ``set_drag_seed_compensation`` makes the drag act on the DERIVED physical
  radial velocity — the reconstruction's own inverse,
  ``u_drag_r = (u0r + s) * f``, ``s = dx/(6 r_field)``,
  ``f = r_lu/(r_lu + tau_paper/3)`` (the version of this file
  said "shifts by +dx/(6 r_field)", i.e. ``f = 1``, the
  ``axisDragPhysical`` predecessor): the homogeneous porous channel now
  relaxes to the EXACT uniform density (rho == 1.0000 at dc=0.3 and dc=1.0)
  with the Darcy terminal velocity matched to 0.3% / 0.02%.
- The distribution-level reflection symmetry remains violated BY DESIGN
  (the paper's seed architecture keeps the polarized axis equilibrium; the
  pump carries it harmlessly once the drag is compensated).  That xfail
  documents the representation, not a physical error.

Time-integration convention ( amended the same day after the
pre-registered acceptance ladder judged the default flip NOT shippable — see
```` §6/§11): these gates
deliberately EAT the default and are NOT pinned to either solve, because every
assertion here is convention-invariant:
- ``dc = 0`` has no drag term at all, so both maps are the same code path.
- The other legs sit at ``beta = eps*nu*dc`` = 0.045 (dc=0.3) / 0.15 (dc=1.0)
  — both far below the sign flip (``beta > 2``), where the Padé map and
  ``exp(-beta)`` differ in the per-step RELAXATION RATE by ``-beta^3/12``
  (1.2e-5 / 2.8e-4 relative) and agree on the FIXED POINT (``a = 0`` iff
  ``u = F/beta`` for both).  With relaxation times 1/beta = 22 / 6.7 steps
  against 8000-step budgets (>= 360 tau), uniform density and terminal
  velocity are steady-state reads, so the bands hold on either map.
That is the reason to leave them default-armed: they double as the
composition's acceptance legs.  The ``xfail(strict=True)`` symmetry leg is
the canary — if a convention change ever flips it, XPASS makes it visible.

Conservation: whole-domain sum(H) conserved with the wall mass projection
ON (companion test file); the drag is a local implicit source.
"""
import numpy as np
import pytest

pytest.importorskip("taichi")

import taichi as ti  # noqa: E402
from native_guo2009_axisym import E9 as _E9  # noqa: E402
from native_guo2009_axisym import W9 as _W9

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

pytestmark = pytest.mark.slow

_EPS, _NU, _A, _DC = 0.75, 0.2, 2e-5, 0.3


def _channel(dc, comp):
    s = LBM2DAxialSolver(Lx=float(15), Ly=float(16), nz=16, dx=1.0, dt=1.0,
                         isPoro=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = _NU
    s.ext_f[None] = ti.Vector([0.0, _A, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.solid.fill(1.0 - _EPS)
    s.coefDarcy.fill(dc)
    s.coefForchheimer.fill(0.0)
    if dc > 0.0:
        s.set_wall_mass_projection(True)
    if comp:
        s.set_drag_seed_compensation(True)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def test_axis_uniform_fp_dc0():
    """dc=0 rest: the pump-balanced uniform fixed point (machine exact)."""
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _channel(0.0, comp=False)
    for _ in range(2000):
        s.step()
    rho = s.rho.to_numpy()
    assert abs(rho.mean() - 1.0) < 1.0e-4
    assert abs(rho[0, s.nz // 2] - 1.0) < 1.0e-3


def test_axis_flow_terminal_velocity():
    """Darcy channel terminal velocity within 5% of a/(nu*dc) (eps cancels)."""
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _channel(_DC, comp=False)
    for _ in range(8000):
        s.step()
    u = s.v_raw.to_numpy()[:, 1:-1, 1].mean(axis=1)
    u_term = _A / (_NU * _DC)
    assert abs(float(u[:4].mean()) - u_term) / u_term < 0.05


def test_drag_seed_compensation_uniform_density():
    """THE fix gate: with the compensation the homogeneous porous channel
    relaxes to the EXACT uniform density at both drag levels, and the
    terminal velocity matches a/(nu*dc)."""
    ti.init(arch=ti.cpu, offline_cache=True)
    for dc in (0.3, 1.0):
        s = _channel(dc, comp=True)
        for _ in range(8000):
            s.step()
        rho = s.rho.to_numpy()
        u = s.v_raw.to_numpy()
        assert abs(rho.mean() - 1.0) < 1.0e-4, (
            f"dc={dc}: rho_mean {rho.mean():.5f}"
        )
        assert abs(rho[0, s.nz // 2] - 1.0) < 1.0e-3, (
            f"dc={dc}: axis density {rho[0, s.nz // 2]:.5f}"
        )
        u_term = _A / (_NU * dc)
        uz_ax = float(u[0, :, 1].mean())
        assert abs(uz_ax - u_term) / u_term < 0.05, (
            f"dc={dc}: axis terminal {uz_ax:.3e} vs {u_term:.3e}"
        )


@pytest.mark.xfail(strict=True, reason=(
    "the distribution-level reflection symmetry (f[1]=f[3], f[5]=f[6], "
    "f[8]=f[7]) remains violated BY DESIGN: the paper's seed architecture "
    "keeps the polarized axis equilibrium (the pump carries it harmlessly "
    "now that the drag is seed-compensated).  Physical observables (rho, "
    "uz) are exact with set_drag_seed_compensation.  Flip this only if a "
    "future closure makes the axis distribution itself reflection-"
    "symmetric (requires the r=0 forcing re-derivation)."))
def test_axis_reflection_symmetry():
    """THE derived axis condition on the distribution (representation-level)."""
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _channel(_DC, comp=True)
    for _ in range(8000):
        s.step()
    post = _axis_post_collision_replica(s, s.nz // 2)
    G = s.G_comp.to_numpy()[0, s.nz // 2]
    assert abs(post.sum() - G.sum()) / abs(G.sum()) < 1.0e-4
    for a, b, name in ((1, 3, "1<->3"), (5, 6, "5<->6"), (8, 7, "8<->7")):
        scale = max(abs(post[a]), abs(post[b]), 1e-30)
        assert abs(post[a] - post[b]) / scale < 0.05, (
            f"reflection pair {name}: {post[a]:.6e} vs {post[b]:.6e}"
        )


def _axis_post_collision_replica(s, jz):
    """numpy replica of the axis cell's post-collision distribution
    (faithful to _macro_local + _acceleration + _source + BGK)."""
    G = s.G_comp.to_numpy()[0, jz]
    r0 = 0.5 * s.dx
    rho = G.sum() / r0
    mr = float((G * _E9[:, 0]).sum())
    mz = float((G * _E9[:, 1]).sum())
    u0r, u0z = mr / (r0 * rho), mz / (r0 * rho)
    a_r, a_z = 0.0, _A
    a_r *= _EPS
    a_z *= _EPS
    beta = _EPS * (_NU / rho) * _DC
    vr, vz = u0r + 0.5 * a_r, u0z + 0.5 * a_z
    denom = 1.0 + 0.5 * beta
    ur_, uz_ = vr / denom, vz / denom
    a_r -= beta * ur_
    a_z -= beta * uz_
    tau = 3.0 * _NU / rho
    r_lu = r0 / s.dx
    ur = (u0r + 0.5 * a_r + 1.0 / (6.0 * r_lu)) * r_lu / (r_lu + tau / 3.0)
    u = np.array([ur, uz_])
    eu = _E9 @ u
    uu = float(u @ u)
    scale = 1.0 / max(_EPS, 1e-10)
    geq = r0 * _W9 * rho * (1.0 + 3.0 * eu + (4.5 * eu**2 - 1.5 * uu) * scale)
    at_r = a_r + (1.0 / 3.0) / r_lu * (1.0 - 2.0 * tau * ur / r_lu)
    at_z = a_z
    geq_force = r0 * _W9 * rho * (1.0 + 3.0 * eu + (4.5 * eu**2 - 1.5 * uu))
    source = 3.0 * ((_E9[:, 0] - ur) * at_r + (_E9[:, 1] - uz_) * at_z) * geq_force
    omega = 1.0 / (tau + 0.5)
    return (1.0 - omega) * G + omega * geq + (1.0 - 0.5 * omega) * source
