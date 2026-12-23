"""Gate: the 3-D analytic band integral (``sdf.band_cell_integrals_3d``).

Role: ``band_cell_integrals_3d`` is the reference implementation that OI-36
needs to replace the EDT cell-centre band weights on the 3-D path.  It has no
call site yet, so nothing else exercises it; these legs pin it against closed
forms and against the failure mode it exists for (the dose piling up in the
first cell).

Callers: audit 5.127 / OI-36 record the numbers; ``src/LBM/app.py`` will call
the function once ``bandSdfMode`` lands.
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.GEO.sdf import band_cell_integrals_3d

DX = 1.0e-3
RADIUS = 12.7e-3
BAND = 1.5e-3
ABSORPTION = 180.0
SHAPE = (30, 30, 30)
CENTRE = ((14 + 0.5) * DX, (14 + 0.5) * DX, (14 + 0.5) * DX)


def _cells():
    n = SHAPE[0]
    idx = np.arange(n)
    return (idx[:, None, None] + 0.5) * DX, (idx[None, :, None] + 0.5) * DX, (idx[None, None, :] + 0.5) * DX


def _rho():
    x, y, z = _cells()
    cx, cy, cz = CENTRE
    return np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)


def _analytic_shell_absorption() -> float:
    r"""``\int_0^B a*exp(-a*s) * 4*pi*(R-s)^2 ds`` (the sphere is thick).

    Closed form, no ``4*pi*R^2*(1-exp(-a*B))`` thin-shell shortcut: the band is
    11.8 % of the radius here, so the shortcut would be 2-4 % off and the gate
    would stop measuring the quadrature.
    """
    s = np.linspace(0.0, BAND, 200001)
    dens = ABSORPTION * np.exp(-ABSORPTION * s) * 4.0 * np.pi * (RADIUS - s) ** 2
    return float(np.trapezoid(dens, s))


def test_total_absorption_matches_the_closed_form():
    integral, _ = band_cell_integrals_3d(
        SHAPE, DX, CENTRE, RADIUS, ABSORPTION, BAND, sub=8)
    total = float(integral.sum())
    want = _analytic_shell_absorption()
    assert want > 0.0  # NO TEETH guard: the closed form must resolve
    rel = abs(total - want) / want
    assert rel < 0.01, (total, want, rel)


def test_fill_volume_is_the_sphere():
    _, fill = band_cell_integrals_3d(SHAPE, DX, CENTRE, RADIUS, ABSORPTION, BAND, sub=8)
    got = float(fill.sum()) * DX ** 3
    want = 4.0 / 3.0 * np.pi * RADIUS ** 3
    assert want > 0.0
    assert abs(got - want) / want < 0.01, (got, want)


def test_band_is_cubic_symmetric():
    integral, _ = band_cell_integrals_3d(SHAPE, DX, CENTRE, RADIUS, ABSORPTION, BAND, sub=4)
    assert integral.sum() > 0.0
    for a in range(3):
        for b in range(3):
            assert np.allclose(integral, np.swapaxes(integral, a, b), atol=0.0, rtol=1e-12)


def test_mass_weighted_depth_matches_beer_lambert():
    integral, _ = band_cell_integrals_3d(
        SHAPE, DX, CENTRE, RADIUS, ABSORPTION, BAND, sub=8)
    rho = _rho()
    w = integral
    assert w.sum() > 0.0
    depth = np.clip(RADIUS - rho, 0.0, None)
    got = float((depth * w).sum() / w.sum())
    a_b = ABSORPTION * BAND
    e = np.exp(-a_b)
    want = (1.0 / ABSORPTION) * (1.0 - (1.0 + a_b) * e) / (1.0 - e)
    assert abs(got - want) / want < 0.03, (got, want)


def test_nothing_deposits_outside_the_band():
    """Cells whose whole volume is outside the band (or the sphere) get nothing.

    The test has to use the cell BOUNDS, not the centre: a cut cell whose centre
    is deeper than the band still owns a sliver inside it, and that sliver is
    exactly the physics the volume integral is there to keep.
    """
    integral, fill = band_cell_integrals_3d(SHAPE, DX, CENTRE, RADIUS, ABSORPTION, BAND, sub=4)
    x, y, z = _cells()
    cx, cy, cz = CENTRE
    half = 0.5 * DX
    dx_ = np.abs(x - cx)
    dy_ = np.abs(y - cy)
    dz_ = np.abs(z - cz)
    rho_max = np.sqrt((dx_ + half) ** 2 + (dy_ + half) ** 2 + (dz_ + half) ** 2)
    rho_min = np.sqrt(np.maximum(dx_ - half, 0.0) ** 2
                      + np.maximum(dy_ - half, 0.0) ** 2
                      + np.maximum(dz_ - half, 0.0) ** 2)
    too_deep = (RADIUS - rho_max) > BAND
    outside = rho_min >= RADIUS
    assert too_deep.sum() > 1000 and outside.sum() > 1000  # both legs must be live
    assert float(np.abs(integral[too_deep]).max()) == 0.0
    assert float(np.abs(integral[outside]).max()) == 0.0
    assert float(np.abs(fill[outside]).max()) == 0.0
    # and the complementary claim: cut cells at the band edge do deposit
    assert float(integral[~too_deep & ~outside].max()) > 0.0


def test_dose_is_not_piled_up_in_the_first_cell():
    """The failure mode this function exists for (audit 5.127).

    The 3-D path currently weights cells by a cell-CENTRE depth, so every cell
    whose centre sits on the boundary is assigned depth ~0 and the deposit piles
    up in the outermost layer (audit 5.127: 40.2 % of the dose in the first
    0.5 mm of depth against 26.5 % for the analytic shell).  Both arms below use
    the SAME cells and the SAME depth bin, so the comparison isolates the
    quadrature: the volume integral must hand the first 0.5 mm clearly less than
    the point test does.  (The absolute accuracy is pinned by the mean-depth and
    total-absorption legs above; a discrete bin cannot be compared directly with
    the continuous closed form, because a 1 mm surface cell spans 1 mm of depth.)
    """
    integral, _ = band_cell_integrals_3d(
        SHAPE, DX, CENTRE, RADIUS, ABSORPTION, BAND, sub=8)
    depth = RADIUS - _rho()
    in_band = (depth >= 0.0) & (depth <= BAND)
    assert in_band.sum() > 1000  # NO TEETH guard
    point = np.where(in_band, ABSORPTION * np.exp(-ABSORPTION * depth), 0.0)
    point = point / point.sum()
    volume = integral / integral.sum()
    first = (depth >= 0.0) & (depth < 0.5e-3)
    assert first.sum() > 100
    share_point = float(point[first].sum())
    share_volume = float(volume[first].sum())
    print(f"[band-3d] first 0.5 mm: point={share_point:.4f} volume={share_volume:.4f}")
    assert share_point > 0.35 and share_volume > 0.20
    assert share_volume < share_point - 0.05, (share_volume, share_point)


def test_sub_below_one_is_rejected():
    with pytest.raises(ValueError, match="sub must be >= 1"):
        band_cell_integrals_3d(SHAPE, DX, CENTRE, RADIUS, ABSORPTION, BAND, sub=0)


def test_disabled_inputs_return_zeros():
    for kwargs in ({"absorption_coeff": 0.0}, {"band_thickness": 0.0}, {"radius_m": 0.0}):
        args = dict(shape=SHAPE, dx=DX, centre=CENTRE, radius_m=RADIUS,
                    absorption_coeff=ABSORPTION, band_thickness=BAND)
        args.update(kwargs)
        integral, fill = band_cell_integrals_3d(**args)
        assert float(integral.sum()) == 0.0 and float(fill.sum()) == 0.0


def test_cut_cells_carry_the_dose_that_the_point_test_misplaces():
    """Teeth: the deposit must live largely in partly filled surface cells.

    Those are exactly the cells whose centre depth is misleading (0 < fill < 1,
    a PLIC sliver), so a gate that only looked at fully filled cells would be
    blind to the defect this function fixes.
    """
    integral, fill = band_cell_integrals_3d(
        SHAPE, DX, CENTRE, RADIUS, ABSORPTION, BAND, sub=4)
    total = float(integral.sum())
    assert total > 0.0
    cut = (fill > 0.0) & (fill < 0.999)
    solid = fill >= 0.999
    assert cut.sum() > 100 and solid.sum() > 100  # both classes must exist
    cut_share = float(integral[cut].sum() / total)
    solid_share = float(integral[solid].sum() / total)
    print(f"[band-3d] cut cells {cut.sum()} carry {cut_share:.3f}, "
          f"solid cells {solid.sum()} carry {solid_share:.3f}")
    assert cut_share > 0.30, cut_share
    assert solid_share > 0.30, solid_share


def test_dropping_the_cut_cells_is_visible():
    """Mutation leg: zeroing every partly filled cell must move the total a lot."""
    integral, fill = band_cell_integrals_3d(
        SHAPE, DX, CENTRE, RADIUS, ABSORPTION, BAND, sub=4)
    total = float(integral.sum())
    cut = (fill > 0.0) & (fill < 0.999)
    assert cut.any() and total > 0.0
    mutated = np.where(cut, 0.0, integral)
    assert abs(total - float(mutated.sum())) / total > 0.10
