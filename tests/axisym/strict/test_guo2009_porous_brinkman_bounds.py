"""Acceptance: ax strict porous media against the **analytic Brinkman bounds**,
at both ends of the resistance range.

Physics (steady, axial-periodic duct of NEES radius ``Rw = nr + 0.5``, uniform
porosity, axial body force ``a``):

    nu*(u_rr + u_r/r) - beta*u + eps*a = 0,  beta = eps*nu*Dc,  lam = sqrt(eps*Dc)
    u(r) = (eps*a/beta) * [1 - I0(lam*r)/I0(lam*Rw)]

The dimensionless control is the Brinkman number ``lamR = Rw*sqrt(eps*Dc)``, i.e.
how many cells resolve the Brinkman boundary layer ``delta = Rw/lamR = sqrt(nu/beta)``:

  lamR -> 0    u_max -> eps*a*Rw^2/(4*nu)     (Poiseuille; **proportional to eps**)
  lamR -> inf  u_max -> a/(nu*Dc)             (plug; **eps cancels**)

Measured on (scripts/experiments/ax_porous_theory_bounds.py), which this
test locks in:

  * eps bookkeeping is exact — the ratio u(eps=.9)/u(eps=.5) = 1.8000 both at fixed
    lamR and in the Poiseuille limit at fixed Dc (theory 1.8000).
  * low-resistance amplitude error falls FIRST ORDER with nr
    (1-|u/u_exact| = 0.10 at nr=8 -> 0.055 at nr=16), so the residual is the
    wall-position discretization, not a wrong factor.
  * the archived "beta stability ceiling ~0.5-1.9" is NOT a beta ceiling: holding
    delta = 0.5 cells fixed and driving beta down to 0.2 still diverges.  delta >= 4
    cells gives <= 5% profile error; this test gates the accurate end.

All legs are AB + BGK (the supported ax combination) and uniform-porosity, i.e. no
eps jump — deliberately outside the interfacial convective window located the same
day , so these gates
measure physics and not that instability.
"""
import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

NU = 0.2
ACC = 1e-4
STEPS = 3000


def _steps_for(nr: int) -> int:
    """3 x the viscous time Rw^2/nu — coarser grids need proportionally more."""
    rw = nr + 0.5
    return max(STEPS, int(np.ceil(3.0 * rw * rw / NU)))


def _run(nr: int, dc: float, eps: float) -> np.ndarray:
    nz = max(8, nr)
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         isPoro=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.visco = NU
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.solid.fill(1.0 - eps)
    s.coefDarcy.fill(dc)
    s.coefForchheimer.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, ACC, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    for _ in range(_steps_for(nr)):
        s.step()
    v = s.v.to_numpy()
    assert np.isfinite(v).all(), f"diverged (nr={nr}, Dc={dc}, eps={eps})"
    return np.asarray(v[:, 0, 1], dtype=np.float64)


def _brinkman(nr: int, dc: float, eps: float) -> np.ndarray:
    rw, r = nr + 0.5, np.arange(nr, dtype=np.float64) + 0.5
    beta = eps * NU * dc
    lam = np.sqrt(beta / NU)
    return (eps * ACC / beta) * (1.0 - np.i0(lam * r) / np.i0(lam * rw))


def _dc_at(nr: float, eps: float, lam_r: float) -> float:
    return (lam_r / nr) ** 2 / eps


def test_epsilon_bookkeeping_hits_both_theory_limits():
    """eps must enter the force once and the drag once — no more, no less."""
    nr = 16
    # (a) same Brinkman number (Dc ~ 1/eps): u = (a/(nu*Dc)) * f(lamR) ~ eps
    lam_r = 0.4
    u = {eps: _run(nr, _dc_at(nr + 0.5, eps, lam_r), eps).max()
         for eps in (0.5, 0.9)}
    assert u[0.9] / u[0.5] == pytest.approx(1.8, rel=5e-3)
    # (b) same Dc in the Poiseuille limit: u_max = eps*a*Rw^2/(4*nu) ~ eps
    dc = 1e-5
    u2 = {eps: _run(nr, dc, eps).max() for eps in (0.5, 0.9)}
    assert u2[0.9] / u2[0.5] == pytest.approx(1.8, rel=5e-3)


def test_low_drag_profile_converges_first_order_to_brinkman():
    """lamR ~ 0.4: error must shrink ~2x per halved dx (wall-position discretization)."""
    lam_r = 0.4
    errs, shapes = {}, {}
    for nr in (8, 16):
        dc = _dc_at(nr + 0.5, 0.5, lam_r)
        prof = _run(nr, dc, 0.5)
        exact = _brinkman(nr, dc, 0.5)
        errs[nr] = 1.0 - prof.max() / exact.max()
        shapes[nr] = np.linalg.norm(prof - exact) / np.linalg.norm(exact)
    assert 0.0 < errs[16] < 0.08, f"nr=16 amplitude error {errs[16]:.4f}"
    assert errs[8] / errs[16] > 1.4, (
        f"amplitude error is not converging with resolution: "
        f"nr=8 {errs[8]:.4f} vs nr=16 {errs[16]:.4f} (ratio "
        f"{errs[8] / errs[16]:.2f}; first order expects ~2)")
    assert shapes[8] / shapes[16] > 1.4, "profile L2 error is not converging"


def test_high_drag_plug_limit_inside_the_resolved_window():
    """delta >= 4 cells of Brinkman layer: Darcy plug within a few percent."""
    nr = 32
    rw = nr + 0.5
    dc = 1.0 / (4.0 ** 2 * 0.5)              # delta = sqrt(nu/beta) = 4 cells
    prof = _run(nr, dc, 0.5)
    exact = _brinkman(nr, dc, 0.5)
    lam_r = rw * np.sqrt(0.5 * dc)
    assert lam_r == pytest.approx(8.0, rel=0.05)
    assert prof.max() / exact.max() == pytest.approx(1.0, rel=0.05)
    # plug => the interior is flat: the core (r < Rw/2) spans < 2 % of u_max
    core = prof[: nr // 2]
    assert (core.max() - core.min()) / core.max() < 0.02
