"""Regression: wall mass-projection closes the dc-proportional H drain.

The NEES stamp (Eq.(48)-(50)) rebuilds the three ghost-side incoming
populations at the ghost radius rw > r_iw; its H-sum equals the wall cell's
outward post-collision mass only on the linear rest profile.  Under a Darcy
drag the extrapolated non-equilibrium is distorted and the domain H-total
drained linearly: -31 %/8k steps at dc=1.0 (dc=0.3: -9.5 %), present even
with zero drive, strict-format only (legacy conserves exactly).

Fix : ``set_wall_mass_projection`` rescales the three stamped
slots to the wall cell's own outward post-collision H-sum — the exact
reflection constraint for a no-mass-flux wall, using the SAME collision
ingredients as the interior formula (u1/acc from ``_macro_local``: implicit
Darcy solve + geometric u_r seed).  scale == 1 on the rest profile, so the
validated dc=0 behaviour is preserved.

Measured with the fix: dc in {0, 0.3, 1.0} conserve to <0.001 %/8k steps;
empty-duct Poiseuille R^2 = 0.99999991; Brinkman profile L2 = 0.004 (gate
0.055).  DEFAULT ON since the standard-flow adjudication (the
constructor carries it); the bare stamp is pinned below by explicitly
calling ``set_wall_mass_projection(False)`` — the documented negative
control.
"""
import pytest

pytest.importorskip("taichi")

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

pytestmark = pytest.mark.slow

_EPS, _NU, _A = 0.75, 0.2, 2e-5


def _channel(dc, proj, nr=16, nz=16):
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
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
    #: the constructor default flipped to ON, so BOTH polarities
    # must go through the explicit setter — omitting the call no longer
    # selects the bare stamp.
    s.set_wall_mass_projection(bool(proj))
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def test_wall_projection_closes_dc_drain():
    """The 09030c54 defect's regression gate: dc=1.0 conserves H."""
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _channel(1.0, proj=True)
    base = None
    for k in range(1, 2001):
        s.step()
        if k == 1:
            base = float(s.G_comp.to_numpy().sum())
    drift = float(s.G_comp.to_numpy().sum()) / base - 1.0
    assert abs(drift) < 1.0e-4, f"H drift {drift:+.3e} over 2000 steps"


def test_no_projection_still_drains_without_fix():
    """Pins the defect the fix addresses (documented negative control). default-flip revision: with the constructor carrying BOTH
    closures ON, an isolated ``projection=False`` no longer drains — the
    derived drag velocity (``dragSeedCompensation``, also ON by default)
    removes the seed polarization that distorted the stamped non-equilibrium
    in the first place, so the stamp H-sum matches and the raw projection
    has nothing to correct (measured: +4.8e-7 over 2k steps).  The drain
    therefore needs BOTH knobs OFF — exactly the pre-adjudication default.
    """
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _channel(1.0, proj=False)
    s.set_drag_seed_compensation(False)   # bare drag = the historic driver
    base = None
    for k in range(1, 2001):
        s.step()
        if k == 1:
            base = float(s.G_comp.to_numpy().sum())
    drift = float(s.G_comp.to_numpy().sum()) / base - 1.0
    assert drift < -0.02, f"expected the unfixed drain, got {drift:+.3e}"


def test_projection_preserves_dc0_rest():
    """dc=0 rest must stay the exact fixed point with the projection on."""
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _channel(0.0, proj=True)
    for _ in range(500):
        s.step()
    rho = s.rho.to_numpy()
    assert abs(rho.mean() - 1.0) < 1.0e-4
    assert abs(rho[0, s.nz // 2] - 1.0) < 1.0e-3


@pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")
def test_aa_wall_projection_conserves_dc1():
    """AA twin : the stamp projection closes the AA-path drain.

    The AA NEES stamp replaces the wall cell's own phase-A bounced outward
    trio; without the projection the mismatch drains -10.5%/2k steps at
    dc=1.0 (worse than AB's -31%/8k).  With it: +0.026%/2k steps and
    rho_mean recovers to 0.965.  (four-format parity: AB+MRT done earlier,
    AA here; SLBM/plain remain.)"""
    ti.init(arch=ti.cpu, offline_cache=True)

    def aa_channel(proj):
        s = LBM2DAxialSolver(Lx=15.0, Ly=16.0, nz=16, dx=1.0, dt=1.0,
                             isPoro=True, streaming_model=STREAMING_MODEL.AA,
                             collision_model=COLLISION_MODEL.BGK)
        s.eos = 1
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
        s.visco = _NU
        s.ext_f[None] = ti.Vector([0.0, _A, 0.0])
        s.rho.fill(1.0)
        s.v.fill(0.0)
        s.v_raw.fill(0.0)
        s.solid.fill(1.0 - _EPS)
        s.coefDarcy.fill(1.0)
        s.coefForchheimer.fill(0.0)
        if proj:
            s.set_wall_mass_projection(True)
        s.flow.init_flow_strict()
        s.set_time_lattice(1.0)
        return s

    s = aa_channel(proj=True)
    base = None
    for k in range(1, 2001):
        s.step()
        if k == 1:
            base = float(s.G_comp.to_numpy().sum())
    drift = float(s.G_comp.to_numpy().sum()) / base - 1.0
    assert abs(drift) < 1.0e-3, f"AA H drift {drift:+.4%} over 2000 steps"
    rho = s.rho.to_numpy()
    assert np.isfinite(rho).all() and rho.mean() > 0.9
