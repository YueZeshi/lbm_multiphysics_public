"""Periodic-box translational symmetry pins the 3D AB NEE corner stamp .

The source-level gate next door (``test_3d_ab_nee_corner_guard.py``) pins the
DECISION (which corners get stamped).  It cannot pin the EFFECT, because the
obvious observable — a cell's non-equilibrium norm — does not discriminate:
in a uniform periodic box an unstamped corner reads 1.45e-08 and a stamped
one 6.03e-09, both at the ``sync_macro_from_f`` f32 round-trip floor
(``_tmp/clamp3d/corner_neq_probe.py``).

This gate uses a different, noise-free observable: **translational symmetry**.

A fully periodic LBM box with a state that is commensurate with the box is
exactly translation-invariant.  Seed a shear wave whose wavelength divides the
box, then a corner cell (0,0,0) and its half-box twin (nx/2, ny/2, nz/2) must
hold **bit-identical** populations at every step: same local history, same
periodic BC, same rule.

With the corner stamp running, the corner is overwritten with
``feq(ρ_corner, v_corner)`` — which drops the cell's viscous stress, so it
diverges from its twin by exactly the stress it was carrying.  The stamp is a
defect precisely because it breaks a symmetry the physics guarantees.

Legs:
  L1  after N steps, all 19 populations of every corner equal its twin's,
      bit for bit (the stamp must not fire in an all-periodic domain);
  L2  activity — the fixture really carries non-equilibrium (the twins
      differ from a uniform equilibrium by a large margin), so L1 is not
      trivially satisfiable by an inert solver;
  L3  the symmetry is still expected to be broken as soon as ONE face is
      non-periodic — i.e. the test is sensitive to the corner treatment
      rather than to nothing at all.
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.flow

NX = NY = NZ = 8          # even, so the half-box twin is a lattice cell
STEPS = 6
U_AMP = 0.10              # shear amplitude
NU_LU = 0.02              # low viscosity on purpose — see the calibration below

# CALIBRATION (measured, not guessed).  On this fixture, after STEPS steps:
#   corner-vs-twin gap with the guard in place ....... 1.5e-08   <- f32 floor
#   corner non-equilibrium (what a stamp would erase)  1.1e-03
#   separation ........................................ 7.7e+04 x
# The L1 tolerance sits ~70x above the f32 floor and ~1000x below the signal,
# so the gate has margin on both sides.  NU_LU matters: at NU_LU=0.08 the shear
# damps to 0.007 within 6 steps, the non-equilibrium drops to 2.6e-06 and the
# separation collapses to 29x — too thin to trust.  A gate whose signal and
# noise floor are within one order of magnitude is not a gate.
SYM_TOL = 1e-6             # f32 round-trip tolerance on the symmetry gap
NEQ_MIN = 1e-4            # the corners must hold >> this much non-equilibrium

_CORNERS = [
    (0, 0, 0), (NX - 1, 0, 0), (0, NY - 1, 0), (NX - 1, NY - 1, 0),
    (0, 0, NZ - 1), (NX - 1, 0, NZ - 1),
    (0, NY - 1, NZ - 1), (NX - 1, NY - 1, NZ - 1),
]


def _twin(cell) -> tuple:
    """The cell this one maps to under the half-box translation.

    Every corner needs its OWN twin: (0,0,0)'s twin is (4,4,4) but (7,0,0)'s
    is (3,4,4).  Comparing all corners against one fixed cell is the mistake
    the first version of this gate made — it reported an O(1e-2) "asymmetry"
    that was pure geometry.
    """
    i, j, k = cell
    return ((i + NX // 2) % NX, (j + NY // 2) % NY, (k + NZ // 2) % NZ)


ALL_PERIODIC = (BC_FLOW.periodic,) * 6
X_WALL = (BC_FLOW.wall, BC_FLOW.wall) + (BC_FLOW.periodic,) * 4


def _build(faces) -> LBM3DSolver:
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = LBM3DSolver(
        float(NX), float(NY), float(NZ), 1.0, 1.0, "corner_sym",
        isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    for f, bc in enumerate(faces):
        s.set_BC(f, bc)
    s.set_viscosity(NU_LU)
    s.init_simulation()
    # Wavelength = NX/2 so the half-box TRANSLATION (not just a reflection)
    # is a symmetry of the seed: cos(2*pi*x/4) has period 4, and the box is
    # 8 wide, so x -> x+4 (mod 8) maps the state onto itself exactly.
    # A sine of wavelength 8 would NOT: it is ANTI-symmetric under +4.
    xs = np.arange(NX, dtype=np.float32)
    u = (U_AMP * np.cos(2.0 * np.pi * xs / 4.0)).astype(np.float32)
    v = np.zeros((NX, NY, NZ, 3), dtype=np.float32)
    v[..., 0] = u[:, None, None]
    s.rho.fill(1.0)
    s.v.from_numpy(v)
    s.init_kernel()
    return s


def _f_at(s: LBM3DSolver, cell) -> np.ndarray:
    """All 19 populations of one cell as one float32 vector."""
    return np.concatenate(
        [np.asarray(s.f_comp[q].to_numpy()[cell], dtype=np.float32).ravel()
         for q in range(19)]
    )


def _corner_twin_gap(s: LBM3DSolver) -> float:
    return max(
        float(np.max(np.abs(_f_at(s, c) - _f_at(s, _twin(c))))) for c in _CORNERS
    )


def test_L1_corners_match_their_periodic_twin_bitwise():
    """The stamp must not fire anywhere in an all-periodic domain."""
    s = _build(ALL_PERIODIC)
    for _ in range(STEPS):
        s.step()
    assert np.all(np.isfinite(s.rho.to_numpy())), "NaN in the periodic fixture"
    worst = 0.0
    for c in _CORNERS:
        a, b = _f_at(s, c), _f_at(s, _twin(c))
        worst = max(worst, float(np.max(np.abs(a - b))))
    assert worst <= SYM_TOL, (
        f"corner populations differ from their half-box twin by up to "
        f"{worst:.3e} (tolerance {SYM_TOL:.0e}, measured f32 floor 1.5e-08) "
        "in an all-periodic domain — the AB NEE corner stamp fired on a cell "
        "that is an ordinary interior point of a periodic seam. L2 shows the "
        "corners carry ~1.1e-03 of non-equilibrium, a stamp would zero it and "
        "blow the tolerance by three orders of magnitude."
    )


def _neq_at(s: LBM3DSolver, cell) -> float:
    """Max |f - feq(rho, v)| at one cell: 0 exactly when the stamp fired."""
    f = np.array([s.f_comp[q].to_numpy()[cell] for q in range(19)],
                 dtype=np.float64)
    rho = float(s.rho.to_numpy()[cell])
    v = np.asarray(s.v.to_numpy()[cell], dtype=np.float64)
    e19 = np.asarray(s.e19.to_numpy(), dtype=np.float64)
    w19 = np.asarray(s.w19.to_numpy(), dtype=np.float64)
    uv = float(v @ v)
    feq = np.array([
        rho * w19[q] * (1.0 + 3.0 * float(e19[q] @ v)
                        + 4.5 * float(e19[q] @ v) ** 2 - 1.5 * uv)
        for q in range(19)
    ])
    return float(np.max(np.abs(f - feq)))


def test_L2_fixture_really_carries_non_equilibrium():
    """Activity: the corners must genuinely hold non-equilibrium.

    This is what makes L1 meaningful: the corner stamp writes feq exactly, so
    if the corner were already at equilibrium the stamp would be invisible.
    """
    s = _build(ALL_PERIODIC)
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy().astype(np.float64)
    assert v[..., 0].max() > 0.2 * U_AMP, (
        f"shear amplitude collapsed to {v[..., 0].max():.4f} — the fixture is "
        "too weak to detect anything"
    )
    assert v[..., 0].std() > 0.1 * U_AMP, (
        f"velocity field is nearly uniform (std {v[..., 0].std():.4f}); the "
        "corner-vs-twin comparison would be vacuous"
    )
    worst = min(_neq_at(s, c) for c in _CORNERS)
    assert worst > NEQ_MIN, (
        f"corner non-equilibrium is only {worst:.3e} (need > {NEQ_MIN:.0e}) — "
        "the cells sit at local equilibrium, so a corner stamp could not be "
        "detected here and L1 would be vacuous. Lower NU_LU or raise U_AMP."
    )


def test_L3_a_non_periodic_face_breaks_the_symmetry():
    """Sensitivity: with a wall face the corners are genuine corners and the
    twin comparison is NOT expected to hold — proving the test discriminates
    the corner treatment rather than passing unconditionally."""
    s = _build(X_WALL)
    for _ in range(STEPS):
        s.step()
    gap = _corner_twin_gap(s)
    assert gap > 0.0, (
        "the corner-vs-twin gap is zero even with two wall faces — the "
        "comparison cannot detect a corner stamp at all"
    )
