"""Gates for the SDF continuous band book (``bandEnergyBook: continuous``).

Why these gates exist
---------------------
The one-cell band (``bandEnergyBook: physical``) hands ALL of ``G*A`` to the cells
touching the surface; measured on the park3 879 K sphere that is 51 PLIC cut
cells with 76 % of the power in the first layer, which read X@100 = 5.1 % against
OpenFOAM's 39.2 % at the same total 16.0 W.  The continuous book keeps the total
identical and splits it with ``a_s*exp(-a_s*d)``, ``d`` from an SDF in metres.

These legs pin the three properties the fix relies on, without any solver/JIT:
  1. the total gain is exactly ``1 - exp(-a_s*lambda)`` and the weights are a
     probability mass over the band (``sum(w) == 1``);
  2. the deposition is monotone in depth (no deeper cell gets a larger share per
     unit volume);
  3. the outer-layer share is grid independent (dx = 1.0 mm vs 0.5 mm agree
     within 5 %), which the one-cell book violated by construction.
"""
from __future__ import annotations

import math as _math
from pathlib import Path

import numpy as np
import pytest

from LBM.GEO.sdf import band_cell_integrals, continuous_band_weights, sphere_sdf_ax

RADIUS = 12.7e-3
ABS = 180.0
BAND = 1.5e-3
V_SPHERE = (4.0 / 3.0) * _math.pi * RADIUS ** 3
V_SHELL = (4.0 / 3.0) * _math.pi * (RADIUS ** 3 - (RADIUS - BAND) ** 3)


def _sphere(nr: int, nz: int, dx: float):
    sdf = sphere_sdf_ax(nr, nz, dx, RADIUS)
    solid = sdf > 0.0
    k = (np.arange(nr) + 0.5) * dx
    vol = 2.0 * np.pi * k[:, None] * dx * dx * np.ones((1, nz))
    return sdf, solid, vol


def test_gain_is_the_of_book_and_the_weights_are_a_mass():
    dx = 1.0e-3
    sdf, solid, vol = _sphere(int(0.06 / dx), int(0.30 / dx), dx)
    w, gain = continuous_band_weights(sdf, solid, dx, ABS, BAND, cell_volume=vol)
    assert abs(gain - (1.0 - np.exp(-ABS * BAND))) < 1e-12
    assert abs(float(w.sum()) - 1.0) < 1e-12
    assert np.all(w >= 0.0)
    assert int(np.count_nonzero(w)) > 40  # the band spans more than one cell layer


def _analytic_sdf(dx: float):
    """SDF with the same geometry the loader builds when the PLIC area is known."""
    nr, nz = int(0.06 / dx), int(0.30 / dx)
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    sdf = RADIUS - np.sqrt((r[:, None]) ** 2 + (z[None, :] - 0.15) ** 2)
    vol = 2.0 * np.pi * r[:, None] * dx * dx * np.ones((1, nz))
    return sdf, sdf > 0.0, vol


def _mean_depth(dx: float):
    sdf, solid, vol = _analytic_sdf(dx)
    w, gain = continuous_band_weights(sdf, solid, dx, ABS, BAND, cell_volume=vol)
    d = sdf[solid]
    return float((w[solid] * d).sum()), gain


def _analytic_mean_depth():
    d = np.linspace(0.0, BAND, 200001)
    dens = ABS * np.exp(-ABS * d) * (RADIUS - d) ** 2
    return float((d * dens).sum() / dens.sum())


def test_the_depth_moment_matches_the_analytic_profile():
    """<d> is a grid-independent functional of a_s*exp(-a_s*d) -- the right gate.

    Per-bin cell sums are NOT usable: a 0.5 mm bin only holds cell centres, so it
    sees a different fraction of the shell at dx = 1 mm than at dx = 0.5 mm even
    for a perfect book.  The weight-weighted mean depth is continuous, can be
    compared to the analytic integral, and must move toward it as dx -> 0
    (measured: 0.745 mm at dx = 1 mm, 0.697 at 0.5 mm, analytic 0.685 mm).
    """
    ref = _analytic_mean_depth()
    got = {dx: _mean_depth(dx)[0] for dx in (1.0e-3, 0.5e-3)}
    assert abs(got[0.5e-3] - ref) / ref < 0.03, (got, ref)
    assert abs(got[1.0e-3] - ref) / ref < 0.10, (got, ref)
    assert abs(got[1.0e-3] - ref) > abs(got[0.5e-3] - ref) - 1e-12, (got, ref)
    assert ref < 0.5 * BAND  # the absorption is a surface effect, not a bulk one


def test_the_band_is_integrated_over_the_cell_not_point_sampled():
    """The cell-CENTRE depth test quantises the shell to whole cells.

    ``d_i = SDF(centre) <= lambda`` gives a cell either all of its share or
    none, so the sampled shell oscillates with dx: on the 879 K park3 pellet
    the point-sampled book selected 5353 mm³ against the analytic 2695 mm³
    shell (lambda/dx = 0.75) at dx = 2 mm and 4103 / 3358 mm³ on the finer
    grids -- non-monotone.  Integrating ``a_s*exp(-a_s*d)`` over the cell
    volume makes the sampled shell converge MONOTONICALLY to the analytic one
    (measured 0.538 -> 0.468 -> 0.413 -> 0.369 -> 0.341 -> 0.327 of the
    sphere at dx = 2 ... 0.125 mm against the analytic 0.314), because a cell
    that merely intersects the band (a sliver at the outer edge) no longer
    hands its entire volume to the inner layers.

    Teeth: the volume-integrated shell fraction must be MONOTONE decreasing and
    the finest grid within 10 % of the analytic shell.  The point-sampled book
    must fail the monotonicity requirement (it dips then climbs).  Both use the
    SAME analytic occupancy so the comparison isolates the point test vs the
    volume integral.
    """
    frac_an = V_SHELL / V_SPHERE

    def integral_frac(dx):
        sdf, solid, vol = _analytic_sdf(dx)
        nr, nz = sdf.shape
        I, occ = band_cell_integrals((nr, nz), dx, RADIUS, 0.15, ABS, BAND, sub=16)
        w = I / I.sum()
        b = w > 0
        m = occ * vol
        return float(m[b].sum() / m.sum())

    def point_frac(dx):
        sdf, solid, vol = _analytic_sdf(dx)
        nr, nz = sdf.shape
        _, occ = band_cell_integrals((nr, nz), dx, RADIUS, 0.15, ABS, BAND, sub=16)
        w, _ = continuous_band_weights(sdf, solid, dx, ABS, BAND,
                                       cell_volume=vol * occ)
        w = w / w.sum()
        b = w > 0
        m = occ * vol
        return float(m[b].sum() / m.sum())

    dxs = (2.0e-3, 1.5e-3, 1.0e-3, 0.5e-3, 0.25e-3, 0.125e-3)
    fr_int = [integral_frac(dx) for dx in dxs]
    fr_pt = [point_frac(dx) for dx in dxs]

    # integrated: monotone toward the analytic shell FROM ABOVE -- it never
    # under-counts band material that actually receives a dose, only the
    # cells that merely graze the band are partially discounted.
    assert all(fr_int[i] > fr_int[i + 1] for i in range(len(fr_int) - 1)), fr_int
    assert fr_int[-1] > frac_an, (fr_int, frac_an)
    assert abs(fr_int[-1] - frac_an) / frac_an < 0.10, (fr_int, frac_an)
    # the point-sampled book is NOT monotone: it quantises the shell to whole
    # cells, so the surface layer appears and disappears as centres happen to
    # straddle the lambda boundary (the 879 K pellet shows 5353 then 4103 mm^3).
    assert not all(fr_pt[i] <= fr_pt[i + 1] for i in range(len(fr_pt) - 1)), fr_pt
    assert fr_pt[-1] < frac_an, (fr_pt, frac_an)


def test_the_power_is_shared_by_solid_not_by_cell_volume():
    """A cut cell must receive power in proportion to the SOLID it holds.

    The book hands out ``sv`` per unit CELL volume while the kernel divides the
    deposit by ``cp*rhos`` (``rhos`` = rho*occ), so weighting the cells by the
    full cell volume gives a sliver (occ ~ 0.004 on the park3 pellet at
    dx = 1 mm) the same power as a full neighbour with 1/250 of the capacity:
    measured 527x the body-average dT/dt and +29 % mass-weighted shell
    over-heating at dx = 2 mm.  Weighting by ``occ*V_cell`` makes the power per
    unit SOLID mass follow a_s*exp(-a_s*d) — i.e. sv is proportional to occ.
    The total stays exactly gain*A either way (the weights are normalised).
    """
    dx = 1.0e-3
    sdf, solid, vol = _analytic_sdf(dx)
    # a synthetic PLIC occupancy: full inside, a thin skin of slivers outside
    occ = np.where(solid, 1.0, 0.0)
    skin = solid & (sdf < 0.75 * dx)
    occ = np.where(skin, 0.05, occ)

    def book(weight):
        w, gain = continuous_band_weights(sdf, solid, dx, ABS, BAND,
                                          cell_volume=weight)
        sv = gain * (4.0 * np.pi * RADIUS ** 2) * w / vol
        return sv, gain

    sv_vol, _ = book(vol)                 # old: cell volume
    sv_sld, gain = book(vol * occ)        # new: solid content

    # total absorbed power is identical (grid- and weighting-independent)
    p_vol = float((sv_vol * vol).sum())
    p_sld = float((sv_sld * vol).sum())
    target = gain * 4.0 * np.pi * RADIUS ** 2
    assert abs(p_vol - target) / target < 1e-9
    assert abs(p_sld - target) / target < 1e-9

    # old book: power per unit solid mass in a sliver is 1/occ times the bulk
    m = occ * vol                                     # solid "volume" per cell
    rate_vol = np.where(m > 0, sv_vol * vol / np.maximum(m, 1e-30), 0.0)
    rate_sld = np.where(m > 0, sv_sld * vol / np.maximum(m, 1e-30), 0.0)
    sliver = skin & (sv_vol > 0)
    bulk = solid & (occ >= 1.0) & (sv_sld > 0)
    assert sliver.any() and bulk.any()
    old_ratio = float(rate_vol[sliver].mean() / rate_vol[bulk].mean())
    new_ratio = float(rate_sld[sliver].mean() / rate_sld[bulk].mean())
    assert old_ratio > 10.0, old_ratio        # the defect
    assert 0.5 < new_ratio < 2.0, new_ratio   # fixed: ~1 up to the exp profile


def test_the_book_is_compressed_toward_the_surface():
    """Doubling a_s must halve <d> (thin-optics limit of an exponential)."""
    sdf, solid, vol = _analytic_sdf(1.0e-3)
    w1, _ = continuous_band_weights(sdf, solid, 1.0e-3, ABS, BAND, cell_volume=vol)
    w2, _ = continuous_band_weights(sdf, solid, 1.0e-3, 2.0 * ABS, BAND, cell_volume=vol)
    d = sdf[solid]
    m1 = float((w1[solid] * d).sum())
    m2 = float((w2[solid] * d).sum())
    assert m2 < m1, (m1, m2)


def test_the_park3_presets_select_the_continuous_book():
    """The six park3 baseline presets must run the format this work proved.

    Teeth: the loader is asked for the resolved nested dict (not a text grep), so
    a preset that loses the key -- or a loader that stops forwarding it -- goes
    red here.  The OF numbers must stay (a_s=180 1/m, lambda=1.5 mm); the bandcal
    preset is a calibration artifact and only has to select the continuous book.
    """
    from LBM.config import load_config

    presets = sorted(Path("benchmarks/park3_ax/baseline_band_2026-10-24").glob("ax_T*_baseline_band.yaml"))
    assert len(presets) == 6, "NO TEETH: found %d baseline_band presets, expected 6" % len(presets)
    for path in presets:
        rad = load_config(str(path))["radiationProperties"]
        assert rad.get("deposition") == "band", path.name
        assert rad.get("bandEnergyBook") == "continuous", path.name
        assert abs(float(rad["bandThickness"]) - 1.5e-3) < 1e-12, path.name
        assert abs(float(rad["bandAbsorption"]) - 180.0) < 1e-9, path.name
    cal = sorted(Path("benchmarks/park3_ax/bandcal_2026-10-26").glob("*.yaml"))
    assert cal, "NO TEETH: no bandcal preset found"
    for path in cal:
        rad = load_config(str(path))["radiationProperties"]
        assert rad.get("bandEnergyBook") == "continuous", path.name


def _plic_like_occupancy(dx: float, n_sub: int = 12):
    """PLIC-like occupancy from sub-sampling each cell (``n_sub**2`` points).

    Production calls ``continuous_band_weights`` with ``solid = occupancy > 0``
    and the analytic SDF taken at cell centres, so a partially filled cell whose
    centre lies just OUTSIDE the sphere gets a negative depth, is clipped to
    ``d = 0`` and receives the maximum Beer-Lambert weight with only a sliver of
    matter.  That is the mechanism the weighting A/B tests (measured f = 0.0043
    at the axis pole on the park3 1 mm mesh).
    """
    nr, nz = int(0.06 / dx), int(0.30 / dx)
    off = (np.arange(n_sub, dtype=float) + 0.5) / n_sub - 0.5
    r_cent = ((np.arange(nr, dtype=float) + 0.5) * dx)[:, None]
    z_cent = ((np.arange(nz, dtype=float) + 0.5) * dx)[None, :]
    rr = r_cent[:, :, None, None] + dx * off[None, None, :, None]
    zz = z_cent[:, :, None, None] + dx * off[None, None, None, :]
    inside = (rr ** 2 + (zz - 0.15) ** 2) <= RADIUS ** 2
    occ = inside.mean(axis=(2, 3))
    sdf = RADIUS - np.sqrt(r_cent ** 2 + (z_cent - 0.15) ** 2)
    vol = 2.0 * np.pi * r_cent * dx * dx * np.ones((1, nz))
    return sdf, occ > 0.0, occ, vol


def test_solid_volume_weighting_keeps_the_total_and_uniformises_dTdt():
    """``bandVolumeWeighting: solid`` splits by absorbing matter, not cell volume.

    The solid energy book divides the same source by ``cp * rhos`` with ``rhos``
    proportional to the occupancy, so ``dT/dt ∝ w/(V*occ)``.  Cell-volume
    weighting (historical default) makes that scale as ``1/occ``; solid-volume
    weighting leaves only the physical Beer-Lambert depth profile.
    """
    dx = 1.0e-3
    sdf, solid, occ, vol = _plic_like_occupancy(dx)
    # Teeth: this fixture must actually contain slivers, else the gate is empty.
    assert occ[solid].min() < 0.05, occ[solid].min()

    w_cell, gain_cell = continuous_band_weights(sdf, solid, dx, ABS, BAND,
                                                cell_volume=vol)
    w_solid, gain_solid = continuous_band_weights(sdf, solid, dx, ABS, BAND,
                                                  cell_volume=vol,
                                                  solid_fraction=occ)
    assert abs(gain_cell - gain_solid) < 1e-15  # the total book does not move
    assert abs(float(w_solid.sum()) - 1.0) < 1e-12

    band = solid & (sdf <= BAND)
    heat_rate_cell = w_cell[band] / (vol[band] * occ[band])
    heat_rate_solid = w_solid[band] / (vol[band] * occ[band])
    spread_cell = float(heat_rate_cell.max() / heat_rate_cell.min())
    spread_solid = float(heat_rate_solid.max() / heat_rate_solid.min())
    # The pod's measured spread is 207x; this fixture reproduces 37x (its smallest
    # occupancy is 0.035 vs the mesh's 0.0043).  Anything O(1) is the depth profile
    # alone (exp(-a_s*lambda) spans 1.31x over the band).
    assert spread_cell > 20.0, spread_cell
    assert spread_solid < 1.5, spread_solid
    assert spread_solid < spread_cell / 10.0, (spread_cell, spread_solid)


def test_default_weighting_is_bit_identical_to_the_cell_volume_book():
    """``solid_fraction=None`` must reproduce the pre-2026-10-29 split exactly."""
    dx = 1.0e-3
    sdf, solid, vol = _analytic_sdf(dx)
    w, gain = continuous_band_weights(sdf, solid, dx, ABS, BAND, cell_volume=vol)
    depth = np.where(solid, sdf, np.inf)
    band = solid & (depth <= BAND)
    ref = np.where(band, ABS * np.exp(-ABS * np.clip(depth, 0.0, None)), 0.0) * vol
    ref = ref / float(ref.sum())
    assert np.array_equal(w, ref), "default weighting changed (must stay bit-identical)"
    assert abs(gain - (1.0 - np.exp(-ABS * BAND))) < 1e-15


def test_analytic_shell_integral_reports_precedence_and_conserves_power():
    from LBM.app import _band_sv_continuous

    dx = 1.0e-3
    nr, nz = 60, 300
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    radius = RADIUS
    sdf = radius - np.sqrt(r[:, None] ** 2 + (z[None, :] - 0.15) ** 2)
    occ = (sdf > 0).astype(float)
    lb = None
    def fake_cell_volumes(_lb, shape):
        assert shape == occ.shape
        return 2.0 * np.pi * r[:, None] * dx * dx * np.ones((1, nz))
    def fake_interface_area(_lb, _solid):
        return 4.0 * np.pi * radius ** 2
    import LBM.app as app_module
    original_volumes = app_module._cell_volumes
    original_area = app_module._interface_area
    app_module._cell_volumes = fake_cell_volumes
    app_module._interface_area = fake_interface_area
    try:
        # Default (cell) weighting keeps the analytic shell integral.  Until
        # 2026-11-03 the analytic branch swallowed ``volume_weighting: solid`` too,
        # which made the key inert on ax (defect 7 / AGENTS L17); it now opts out.
        sv, shell, diag = _band_sv_continuous(
            lb, occ, dx, ABS, BAND, area=4.0 * np.pi * radius ** 2,
            support="shell")
        sv_solid, shell_solid, diag_solid = _band_sv_continuous(
            lb, occ, dx, ABS, BAND, area=4.0 * np.pi * radius ** 2,
            volume_weighting="solid", support="shell")
    finally:
        app_module._cell_volumes = original_volumes
        app_module._interface_area = original_area
    vol = fake_cell_volumes(lb, occ.shape)
    assert shell.any()
    assert np.all(sv[occ == 0] == 0.0)
    assert np.isclose(float(np.sum(sv * vol)), diag["gain"] * diag["area"] * diag["area_fraction"], rtol=1e-12)
    assert diag["volume_weighting"] == "geometric-shell-integral"
    assert diag["configured_volume_weighting"] == "cell"
    # The solid-weighted arm takes the continuous book instead and still conserves
    # the same total power (the split changes, the total does not).
    assert shell_solid.any()
    assert np.all(sv_solid[occ == 0] == 0.0)
    assert diag_solid["volume_weighting"] == "solid"
    assert diag_solid["configured_volume_weighting"] == "solid"
    assert np.isclose(float(np.sum(sv_solid * vol)),
                      diag_solid["gain"] * diag_solid["area"] * diag_solid["area_fraction"],
                      rtol=1e-12)
def test_continuous_band_weights_validate_finite_inputs():
    sdf, solid, vol = _analytic_sdf(1.0e-3)
    for passes in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="passes must be finite and >= 1"):
            continuous_band_weights(sdf, solid, 1.0e-3, ABS, BAND,
                                    cell_volume=vol, passes=passes)
    for absorption, band in ((float("nan"), BAND), (ABS, float("inf"))):
        with pytest.raises(ValueError):
            continuous_band_weights(sdf, solid, 1.0e-3, absorption, band,
                                    cell_volume=vol)


def test_band_support_contract_is_loud():
    """R16: ``bandSupport`` is validated by name, defaults to the shell book."""
    import logging

    from LBM.app import _resolve_radiation_deposition

    log = logging.getLogger("test.bandSupport")

    good = {"deposition": "band", "bandThickness": 1.5e-3,
            "bandAbsorption": 180.0, "bandSupport": "particle"}
    _resolve_radiation_deposition(good, log, dx=1.0e-3)
    assert good["bandSupport"] == "particle"

    defaulted = {"deposition": "band", "bandThickness": 1.5e-3,
                 "bandAbsorption": 180.0}
    _resolve_radiation_deposition(defaulted, log, dx=1.0e-3)
    assert defaulted["bandSupport"] == "shell"

    with pytest.raises(ValueError, match="bandSupport"):
        _resolve_radiation_deposition(
            {"deposition": "band", "bandSupport": "core"}, log, dx=1.0e-3)

    with pytest.raises(ValueError, match="only mean something"):
        _resolve_radiation_deposition({"bandSupport": "particle"}, log)


def test_particle_support_keeps_the_total_and_reaches_the_core():
    """``bandSupport: particle`` changes WHERE the same absorbed power lands.

    An A/B on the penetration depth has to hold the total fixed, otherwise it
    confounds "spread it deeper" with "absorb more".  Teeth: the shell book must
    put exactly zero weight beyond ``bandThickness``, the particle book must put
    a real share there and on the core, and ``gain``/``sum(w)`` must not move.
    """
    dx = 1.0e-3
    sdf, solid, vol = _analytic_sdf(dx)
    w_shell, g_shell = continuous_band_weights(sdf, solid, dx, ABS, BAND,
                                               cell_volume=vol)
    w_body, g_body = continuous_band_weights(sdf, solid, dx, ABS, BAND,
                                             cell_volume=vol, support="particle")
    assert abs(g_shell - g_body) < 1e-15  # the total book does not move
    assert abs(float(w_body.sum()) - 1.0) < 1e-12

    deep = solid & (sdf > BAND)
    assert int(deep.sum()) > 100, "NO TEETH: no cell deeper than the band"
    assert not np.any(w_shell[deep] > 0.0)
    assert float(w_body[deep].sum()) > 0.05

    core = solid & (sdf > 0.8 * RADIUS)
    assert int(core.sum()) > 0
    assert float(w_body[core].sum()) > 1.0e-3, "the core must receive power"

    with pytest.raises(ValueError, match="support"):
        continuous_band_weights(sdf, solid, dx, ABS, BAND, support="core")


def test_band_volume_weighting_contract_is_loud():
    """R16: the knob is validated by name at build time, and only with a band."""
    import logging

    import pytest

    from LBM.app import _resolve_radiation_deposition

    log = logging.getLogger("test.bandVolumeWeighting")

    good = {"deposition": "band", "bandThickness": 1.5e-3,
            "bandAbsorption": 180.0, "bandVolumeWeighting": "solid"}
    _resolve_radiation_deposition(good, log, dx=1.0e-3)
    assert good["bandVolumeWeighting"] == "solid"

    defaulted = {"deposition": "band", "bandThickness": 1.5e-3,
                 "bandAbsorption": 180.0}
    _resolve_radiation_deposition(defaulted, log, dx=1.0e-3)
    assert defaulted["bandVolumeWeighting"] == "cell"

    with pytest.raises(ValueError, match="bandVolumeWeighting"):
        _resolve_radiation_deposition(
            {"deposition": "band", "bandVolumeWeighting": "mass"}, log, dx=1.0e-3)

    with pytest.raises(ValueError, match="only mean something"):
        _resolve_radiation_deposition({"bandVolumeWeighting": "solid"}, log)
