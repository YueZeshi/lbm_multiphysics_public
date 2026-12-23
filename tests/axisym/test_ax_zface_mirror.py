"""The ax z-face Zou-He closure must be MIRROR-COVARIANT, not keyed on the BC type.

FOUND while mirroring the orifice jet
(``scripts/experiments/ax_mirror_symmetry.py``; report
````).
``AxialFlowSolver.open_z_missing_pop_bc`` chose WHICH population trio to rebuild from the BC
TYPE -- ``inlet``/``inlet_flow`` -> rebuild {2,5,6}, anything else -> rebuild {4,7,8} -- while
``j = 0 if face == 2 else nz - 1`` came from the FACE.  The docstring itself stated the
coupling it broke ("the inlet (j=0 ...) is missing q=2,5,6 ... the outlet (j=nz-1) is the
mirror image"): both halves were keyed on the same thing, so a velocity inlet on ``up``
rebuilt the trio that had arrived from the INTERIOR and left the trio wrapped in from the far
face untouched.  Its density came out of ``/(1 - u0z)`` evaluated with ``u0z < 0``:

    velocity inlet on ``up``:  rho_inlet = 1/(1 + |u|) < 1

i.e. an inlet that holds a LOWER pressure than the outlet it feeds -- the flow would have to
run backwards.  Measured on the config-level tube at step 1, before the fix: the mirrored
arm's inlet cell read 0.980392 against the forward arm's 1.020408 (a factor
(1-u)/(1+u) = 4 % at u_lu = 0.02, i.e. O(u), not rounding), and by step 2 the z-flipped
difference was 1.9x the field peak.  After the fix the same comparison is 4.5e-5 of the peak
at step 199 -- round-off, because the two faces are mathematically equivalent but not
term-by-term identical.

WHY NOTHING CAUGHT IT
Every directed-z fixture in ``tests/`` put the inlet on face 2 and the outlet on face 3, and
neither the config loader nor the validator had an orientation guard.  The two legs below are
the guard: the SIGN of the inlet density (a physics statement the broken closure cannot
satisfy) and the mirror comparison itself (which the broken closure fails by O(1)).

``_duct(reverse=True)`` is the SAME duct with the WHOLE configuration mirrored in z, geometry
aside: inlet on face 3 with velocity ``[0, -u]``, outlet on face 2.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("taichi")

import taichi as ti  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NR, NZ, U_IN, VISCO = 9, 32, 0.01, 0.03


def _duct(reverse: bool):
    s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    if reverse:
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.outlet, BC_FLOW.inlet]
        s.set_v_BC_value(3, [0.0, -U_IN, 0.0])
    else:
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
        s.set_v_BC_value(2, [0.0, U_IN, 0.0])
    s.set_rho_BC_value(2, 1.0)
    s.set_rho_BC_value(3, 1.0)
    s.visco = VISCO
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def _fields(s):
    rho = s.rho.to_numpy().astype(np.float64)
    v = s.v.to_numpy().astype(np.float64)
    return rho, v[:, :, 1], v[:, :, 0]


def _driven_rows(s):
    """Radial rows the axial z-face BC actually stamps: ``i = 0 .. nr-2``.

    ``_flow.apply_flow_BC`` loops ``range(self.LBM.nr - 1)`` by design (2a54d9c7:
    stamping ``u_z = bc_v`` on the no-slip WALL row ``i = nr-1`` injected mass at the
    inlet x wall corner -- measured root cause of the diverging bed leg; see
    ``tests/axisym/test_ax_axial_bc_skips_wall_row.py`` and
    ``docs/devlog/2026-10/2026-10-20.md``).  The wall row therefore carries NO imposed
    flux, so the delivered flux and the nominal it is judged against must be summed
    over the same driven rows.  Measured on this fixture 2026-11-01 (HEAD 02dcf562):
    full-annulus ratio 0.8692, driven-rows ratio 1.0120 (both arms).  Keeping the
    undriven ring in the base would make this gate re-assert the corner-injection
    behaviour it is here to guard against (R63: the base is the injectable flux).
    """
    return slice(0, int(s.nr) - 1)


def _flux(s):
    """Annulus-integrated mass flux per z column over the driven rows, 2*pi*r*rho*u_z*dx."""
    rho, uz, _ = _fields(s)
    rows = _driven_rows(s)
    r = s.r_field.to_numpy().astype(np.float64)[:int(s.nr)][rows]
    ring = (2.0 * np.pi * r * float(s.dx))[:, None]
    return (ring * rho[rows] * uz[rows]).sum(axis=0)


def _nominal(s):
    r = s.r_field.to_numpy().astype(np.float64)[:int(s.nr)][_driven_rows(s)]
    return float((2.0 * np.pi * r * float(s.dx) * U_IN).sum())


def test_velocity_inlet_on_the_up_face_raises_the_density():
    """A velocity inlet must be the HIGH-pressure end of the duct it drives.

    The BC-type-keyed closure evaluated the ``1/(1 - u0z)`` denominator with ``u0z < 0`` and
    the inlet row came out at **1.000760** on this fixture (u_in = 0.01) -- below the 1.005
    bound, and below the outlet's imposed 1.0 by nothing at all; the mirror-covariant closure
    gives ``1/(1 - |u|) = 1.0101``.  On the config-level tube at u_lu = 0.02 the same defect
    read 0.980392 against the forward arm's 1.020408.

    Asserting the sign of that difference is a physics statement rather than a comparison
    against a stored number, so it stays valid at any u.
    """
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _duct(reverse=True)
    for _ in range(30):
        s.step()
    rho_in = s.rho.to_numpy().astype(np.float64)[:, -1]
    rho_out = s.rho.to_numpy().astype(np.float64)[:, 0]
    assert rho_in.mean() > 1.0 + 0.5 * U_IN, (
        f"inlet row density {rho_in.mean():.6f} is not above the outlet's "
        f"{rho_out.mean():.6f} -- an inlet that lowers the density drives nothing")
    assert rho_in.mean() > rho_out.mean()


def test_z_face_closure_is_mirror_covariant():
    """Mirror the WHOLE configuration and flip the result back: it must be the same run.

    Each arm is also checked to deliver its own flux, so the comparison cannot be satisfied
    by two arms that are equally wrong.
    """
    ti.init(arch=ti.cpu, offline_cache=True)
    sf, sr = _duct(False), _duct(True)
    for _ in range(200):
        sf.step()
        sr.step()

    rho_f, uz_f, ur_f = _fields(sf)
    rho_r, uz_r, ur_r = _fields(sr)
    peak = max(float(np.abs(uz_f).max()), float(np.abs(ur_f).max()), 1e-30)
    duz = np.abs(-uz_r[:, ::-1] - uz_f).max() / peak
    dur = np.abs(ur_r[:, ::-1] - ur_f).max() / peak
    drho = np.abs(rho_r[:, ::-1] - rho_f).max()
    assert duz < 2e-3, f"axial velocity is not mirror-covariant: {duz:.3e} of peak"
    assert dur < 2e-3, f"radial velocity is not mirror-covariant: {dur:.3e} of peak"
    assert drho < 2e-3, f"density is not mirror-covariant: {drho:.3e}"

    # ... and each arm is a working duct in its own right (mirror of a dud is a dud)
    nominal = _nominal(sf)
    q_f, q_r = _flux(sf), _flux(sr)
    assert q_f[1] / nominal > 0.9, f"forward arm delivered {q_f[1]/nominal:.4f}"
    assert abs(q_r[-2]) / nominal > 0.9, f"reversed arm delivered {abs(q_r[-2])/nominal:.4f}"
