"""Regression: LBM_ax ``set_porous_solid`` must preserve fractional occupancy.

The ax override binarized the geometry mask (``mask_s > 0``), so a
``geometry.<zone>.volumeFraction`` cut-cell occupancy was flattened to the
full envelope: on the 3 mm pyrolysis sphere (dx = 0.5 mm) the thermal solid
volume came out 138.2 mm³ (all touched cells at 1.0) while the chemistry
initial condition kept the exact 113.1 mm³ — thermally +22 % heavy, and the
surface displaced one cell outward, which slowed core heating (conv
2.08 -> 1.22 % @20 s, TS_c −13 K; audit).  The shared 2D/3D path
uses ``_occupancy_fraction`` and deliberately does NOT re-binary; the ax
override now does the same.  Binary inputs are bit-identical to the old
behaviour.
"""
import numpy as np
import pytest

taichi = pytest.importorskip("taichi")

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL  # noqa: E402


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB])
def test_set_porous_solid_preserves_fraction(streaming):
    s = LBM2DAxialSolver(
        Lx=7.0, Ly=6.0, nz=6, dx=1.0, dt=1.0,
        isThermal=True, isChemical=False, isPoro=True,
        streaming_model=streaming, collision_model=COLLISION_MODEL.BGK,
    )
    mask = np.zeros((s.nr, s.nz), dtype=np.float32)
    mask[1, 1] = 1.0     # full cell
    mask[2, 2] = 0.25    # cut cell
    mask[3, 3] = 1e-6    # touched cell (old code dilated this to 1.0)
    s.set_porous_solid(mask, 0.4, 400.0, 100.0, 1000.0)

    solid = s.solid.to_numpy()
    assert solid[1, 1] == pytest.approx(0.6)          # (1-eps)*1
    assert solid[2, 2] == pytest.approx(0.6 * 0.25)   # fraction preserved
    assert solid[3, 3] == pytest.approx(0.6e-6)       # NOT dilated to 0.6

    rhos = s.rhos.to_numpy()
    assert rhos[2, 2] == pytest.approx(400.0 * 0.25)

    assert s.TS_exchangeSurface.to_numpy()[2, 2] == pytest.approx(100.0 * 0.25)
    # h is an intensive per-area coefficient: the occupancy belongs on the AREA
    # only.  Scaling the coefficient too made h_sav = h*SAV*occ^2 against a
    # cp*rhos = cp*rho*occ storage, i.e. dT/dt proportional to occ and a total
    # convective dose 4.2 % low at dx = 1 mm on the park3 pellet (8.0 % at
    # 2 mm).  Binary masks are unaffected either way (occ = 1).
    assert s.TS_exchangeCoef.to_numpy()[2, 2] == pytest.approx(1000.0)


def test_set_porous_solid_binary_unchanged():
    """0/1 masks behave exactly as before the fix (production baseline)."""
    s = LBM2DAxialSolver(
        Lx=7.0, Ly=6.0, nz=6, dx=1.0, dt=1.0,
        isThermal=True, isChemical=False, isPoro=True,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    mask = np.zeros((s.nr, s.nz), dtype=np.float32)
    mask[:3] = 1.0
    s.set_porous_solid(mask, 0.4, 400.0, 100.0, 1000.0)
    solid = s.solid.to_numpy()
    assert np.all(solid[:3] == 0.6)
    assert np.all(solid[3:] == 0.0)
