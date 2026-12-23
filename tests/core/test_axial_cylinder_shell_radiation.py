"""Gate for ``surfaceAreaMode: axialCylinderShell`` (the lateral surface of a bed
that fills an axisymmetric tube).

Why this mode exists, and what the gate has to prove
----------------------------------------------------
A packed bed filling a tube radiates to the furnace through the glass wall.  The
surface that sees the furnace is the outer LATERAL cylinder, ``2*pi*R_built*L``.
Neither shipped mode can express it for this shape: ``analyticSphere`` needs
spheres, ``strictGeometry`` (via ``volumeFraction: true``) raises on a cylinder
clipped by the domain, and the ``volumetricSV`` fallback puts S/V on EVERY porous
cell -- measured on the real bed at 100000 m^-1 on all 18876 cells including the
axis row, 750x the true outer area.

So the gate must show three things, and the third is the one that has teeth:

  1. ALGEBRA: ``sum(S/V * V) == 2*pi*R_built*L`` exactly, i.e. the distributed
     area equals the analytic lateral area.  Not "close" -- the construction is
     an identity, so the tolerance is the f64 floor.
  2. SURFACE-ONLY: the outgoing field is nonzero on the outermost solid row and
     ZERO on every other row, the axis row included.
  3. IT CHANGES THE ANSWER: against the ``volumetricSV`` fallback the radiating
     area differs by a large factor.  A mode that produced the same number as the
     fallback would be a rename, and this leg is what would catch that.

Plus the two guards (Cartesian solver refused, zone not reaching the axis
refused), because both are contracts the mode silently depends on.

Pure numpy with a stub solver: no Taichi, no JIT, no field allocation.
"""
from __future__ import annotations

import numpy as np
import pytest

from LBM.app import _cylinder_shell_surface_sv


class _StubLb:
    """The only solver surface the helper touches: r_field, nr, dx."""

    def __init__(self, nr: int, dx: float, axisymmetric: bool = True) -> None:
        self.nr = nr
        self.dx = dx
        if axisymmetric:
            self.r_field = np.arange(nr, dtype=np.float64)


def _full_section_mask(nr: int, nz: int, i_out: int | None = None,
                       z_lo: int = 0, z_hi: int | None = None) -> np.ndarray:
    """Solid fraction of a cylinder FILLING the cross-section over a z band."""
    if i_out is None:
        i_out = nr - 1
    if z_hi is None:
        z_hi = nz
    s = np.zeros((nr, nz), dtype=np.float64)
    s[: i_out + 1, z_lo:z_hi] = 0.6
    return s


NR, DX = 66, 2.276e-4
NZ = 1164


def test_distributed_area_equals_the_analytic_lateral_area():
    """sum(S/V * V) == 2*pi*R_built*L to the f64 floor."""
    lb = _StubLb(NR, DX)
    s = _full_section_mask(NR, NZ)
    local_sv, target, integrated = _cylinder_shell_surface_sv(lb, s)

    i_out = NR - 1
    r_built = (i_out + 1) * DX
    nz_zone = int(np.count_nonzero(s[i_out]))
    expect = 2.0 * np.pi * r_built * nz_zone * DX

    assert target == pytest.approx(expect, rel=1e-14)
    assert integrated == pytest.approx(expect, rel=1e-14)
    # the two independent routes must agree with each other, not just with me
    assert integrated == pytest.approx(target, rel=1e-14)


def test_radiation_lands_on_the_outer_row_only():
    """Nonzero on the outermost solid row, exactly zero everywhere else."""
    lb = _StubLb(NR, DX)
    s = _full_section_mask(NR, NZ)
    local_sv, _t, _i = _cylinder_shell_surface_sv(lb, s)

    rows = np.nonzero(local_sv.any(axis=1))[0]
    assert rows.tolist() == [NR - 1], (
        f"radiation must sit on the outermost row only, got rows {rows.tolist()}"
    )
    assert local_sv[0].max() == 0.0, "the AXIS row must not radiate"
    assert np.count_nonzero(local_sv) == int(np.count_nonzero(s[NR - 1]))


def test_per_cell_sv_is_the_ratio_of_the_two_geometries():
    """S/V = cell_area/cell_volume, with the ax annular volume, per cell."""
    lb = _StubLb(NR, DX)
    s = _full_section_mask(NR, NZ)
    local_sv, _t, _i = _cylinder_shell_surface_sv(lb, s)

    i_out = NR - 1
    r_built = (i_out + 1) * DX
    r_centre = (i_out + 0.5) * DX
    expect = (2.0 * np.pi * r_built * DX) / (2.0 * np.pi * r_centre * DX**2)
    assert local_sv[i_out, 0] == pytest.approx(expect, rel=1e-14)


def test_the_mode_changes_the_answer_versus_the_volumetric_fallback():
    """HAS TEETH: the fallback puts S/V on every porous cell.

    If this mode returned the fallback's number it would be a rename.  The
    fallback's radiating area over the same zone is S/V_uniform * V_porous, and
    with the value the real bed showed (100000 m^-1, which is what
    ``volumetricSV`` writes from ``radiationProperties.surfaceSV``) the ratio to
    the true lateral area is the size of the error being fixed.
    """
    lb = _StubLb(NR, DX)
    s = _full_section_mask(NR, NZ)
    _local_sv, target, _i = _cylinder_shell_surface_sv(lb, s)

    radius = (np.arange(NR, dtype=np.float64) + 0.5) * DX
    cell_volume = 2.0 * np.pi * radius[:, None] * DX**2
    v_porous = float(np.sum((s > 0) * cell_volume))
    fallback_area = 100000.0 * v_porous          # measured on the real bed

    ratio = fallback_area / target
    assert ratio > 100.0, (
        f"the fallback would have to be materially different from the lateral "
        f"area for this mode to be worth having; ratio = {ratio:.1f}"
    )
    # and pin the actual figure so a drift in either quantity is visible
    assert ratio == pytest.approx(750.0, rel=0.05)


def test_it_refuses_a_cartesian_solver():
    lb = _StubLb(NR, DX, axisymmetric=False)
    with pytest.raises(ValueError, match="axisymmetric"):
        _cylinder_shell_surface_sv(lb, _full_section_mask(NR, NZ))


def test_it_refuses_a_zone_that_does_not_reach_the_axis():
    """A partial or annular zone would get its area on the wrong row."""
    lb = _StubLb(NR, DX)
    s = _full_section_mask(NR, NZ, i_out=40)
    s[:10, :] = 0.0                     # carve away the axis rows
    with pytest.raises(ValueError, match="does not reach the axis"):
        _cylinder_shell_surface_sv(lb, s)


def test_it_refuses_an_empty_zone():
    lb = _StubLb(NR, DX)
    with pytest.raises(ValueError, match="no solid cell"):
        _cylinder_shell_surface_sv(lb, np.zeros((NR, NZ)))


def test_a_short_zone_uses_its_own_length_not_the_domain():
    """The target area must follow the ZONE, not the whole domain."""
    lb = _StubLb(NR, DX)
    long_s = _full_section_mask(NR, NZ)
    short_s = _full_section_mask(NR, NZ, z_lo=500, z_hi=522)     # 22 cells
    _l1, t_long, _i1 = _cylinder_shell_surface_sv(lb, long_s)
    _l2, t_short, _i2 = _cylinder_shell_surface_sv(lb, short_s)
    assert t_short < t_long
    assert t_long / t_short == pytest.approx(
        np.count_nonzero(long_s[NR - 1]) / np.count_nonzero(short_s[NR - 1]),
        rel=1e-12,
    )
