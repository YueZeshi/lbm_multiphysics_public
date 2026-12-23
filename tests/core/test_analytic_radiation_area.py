"""Analytic sphere radiation-area mapping regression tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from LBM.app import _analytic_sphere_surface_sv, _load_radiation_props


def _config(radius: float, center: list[float]) -> dict:
    return {
        "geometry": {
            "particle": {"type": "sphere", "center": center, "radius": radius}
        },
        "radiationProperties": {
            "surfaceAreaMode": "analyticSphere",
        },
    }


def _axis_border(dx: float, radius: float, zc: float) -> tuple[SimpleNamespace, np.ndarray]:
    nr = int(round(1.5 * radius / dx)) + 2
    nz = int(round(3.0 * radius / dx)) + 3
    border = np.zeros((nr, nz), dtype=np.float64)
    r = (np.arange(nr) + 0.5) * dx
    z = np.arange(nz) * dx
    for j, zj in enumerate(z):
        if abs(zj - zc) <= radius + 0.5 * dx:
            target = np.sqrt(max(radius**2 - (zj - zc) ** 2, 0.0))
            border[int(np.argmin(np.abs(r - target))), j] = 1.0
    # `Lr`/`Lz` are what `_validate_analytic_spheres` reads on the axisymmetric
    # branch (app.py:1321-1324).  They were missing here, so 6 of this file's 10
    # legs died inside the validator with
    #     AttributeError: 'types.SimpleNamespace' object has no attribute 'Lr'
    # and the analytic-sphere area DISTRIBUTION was therefore ungated -- which is
    # how the uniform-S/V defect survived.  See
    # test_area_share_is_solid_weighted below for the gate that now covers it.
    return SimpleNamespace(
        dx=dx, nr=nr, nz=nz, r_field=object(),
        Lx=nr * dx, Ly=nz * dx, Lr=nr * dx, Lz=nz * dx,
    ), border


def _cartesian_border(dx: float, radius: float, center: np.ndarray) -> tuple[SimpleNamespace, np.ndarray]:
    shape = tuple(int(round(2.8 * radius / dx)) + 3 for _ in range(3))
    points = np.indices(shape, dtype=np.float64)
    xyz = np.moveaxis(points, 0, -1) * dx
    distance = np.linalg.norm(xyz - center, axis=-1)
    border = (np.abs(distance - radius) <= 0.8 * dx).astype(np.float64)
    return SimpleNamespace(
        dx=dx, X=shape[0] * dx, Y=shape[1] * dx, Z=shape[2] * dx
    ), border


@pytest.mark.parametrize("dx", [5.0e-4, 2.5e-4, 1.25e-4])
def test_axis_analytic_sphere_area_is_grid_independent(dx):
    radius = 3.0e-3
    zc = 4.0e-3
    lb, border = _axis_border(dx, radius, zc)

    local_sv, target, integrated = _analytic_sphere_surface_sv(
        lb, {"zone": "particle"}, _config(radius, [0.0, zc, 0.0]), border
    )

    ring_volume = 2.0 * np.pi * (np.arange(lb.nr) + 0.5)[:, None] * dx**3
    assert integrated == pytest.approx(4.0 * np.pi * radius**2, rel=1e-13)
    assert np.sum(local_sv * ring_volume) == pytest.approx(target, rel=1e-13)
    assert np.count_nonzero(local_sv) > 0


@pytest.mark.parametrize("dx", [1.0e-3, 7.5e-4, 5.0e-4])
def test_3d_analytic_sphere_area_is_grid_independent(dx):
    radius = 3.0e-3
    center = np.full(3, 4.5e-3)
    lb, border = _cartesian_border(dx, radius, center)

    local_sv, target, integrated = _analytic_sphere_surface_sv(
        lb, {"zone": "particle"}, _config(radius, center.tolist()), border
    )

    assert integrated == pytest.approx(4.0 * np.pi * radius**2, rel=1e-12)
    assert np.sum(local_sv) * dx**3 == pytest.approx(target, rel=1e-12)
    assert np.count_nonzero(local_sv) > 0


def test_3d_area_book_covers_every_cut_cell_and_keeps_archimedes():
    """The 3-D S/V DISTRIBUTION must be geometric, not sampled.

    Why this gate exists.  Until 2026-11-05 the 3-D book was Monte Carlo: surface
    samples were dropped whole into the cell owning the sample's LOWER CORNER
    (``cKDTree``), so on the Park R = 12.7 mm sphere at DX = 1 mm 1047 of the 3002
    cells that contain a real patch received NO area (35 % of the surface was never
    heated) and the rest were off by a median factor 2 -- while the summed area was
    exact by construction, which is why the old total-area leg was green.

    Teeth: a sampled book fails all three legs below (missing cells, row invariant,
    area per cut cell) while the exact patch integral passes at round-off.
    """
    from LBM.GEO._volume_fraction import (
        cartesian_sphere_occupancy,
        cartesian_sphere_patch_areas,
    )

    radius = 3.0e-3
    dx = 5.0e-4
    center = np.full(3, 4.5e-3)
    shape = tuple(int(round(2.8 * radius / dx)) + 3 for _ in range(3))
    alpha = cartesian_sphere_occupancy(shape, dx, center, radius)
    patch = cartesian_sphere_patch_areas(shape, dx, center, radius)

    cut = (alpha > 1.0e-9) & (alpha < 1.0 - 1.0e-9)
    assert np.count_nonzero(cut) > 200, "fixture carries too few cut cells to judge"
    # leg 1 -- every genuinely cut cell carries a patch (the sampled book loses 35 %).
    # Cells whose surface only grazes a face plane are excluded: there the patch is
    # measure-zero and the area belongs to the neighbouring cell.
    assert np.count_nonzero(patch[cut] <= 0.0) == 0, (
        "cut cells with no radiating area: those cells can never be heated by the "
        "sphere they intersect"
    )
    # leg 2 -- total area is exact
    assert float(patch.sum()) == pytest.approx(4.0 * np.pi * radius**2, rel=1e-12)
    # leg 3 -- Archimedes: any slab between two cell faces carries exactly 2 pi R h
    band = 2.0 * np.pi * radius * dx
    interior = []
    for axis in range(3):
        rows = patch.sum(axis=tuple(index for index in range(3) if index != axis))
        lo, hi = center[axis] - radius, center[axis] + radius
        for index, value in enumerate(rows):
            face_lo, face_hi = index * dx, (index + 1) * dx
            if face_lo >= lo and face_hi <= hi:
                interior.append(value / band - 1.0)
    assert len(interior) > 30, "no fully-interior slabs, the row leg is toothless"
    assert np.max(np.abs(interior)) < 1e-9, (
        f"row areas deviate from 2 pi R h by {np.max(np.abs(interior)):.2e}: the "
        "radiating area is not distributed geometrically"
    )


def test_3d_area_book_rejects_retired_sampling_key():
    """``surfaceAreaSamplesPerCell`` is gone; the exact book cannot be tuned."""
    radius = 3.0e-3
    center = np.full(3, 4.5e-3)
    lb, border = _cartesian_border(1.0e-3, radius, center)
    config = _config(radius, center.tolist())
    config["radiationProperties"]["surfaceAreaSamplesPerCell"] = 12
    with pytest.raises(ValueError, match="was removed"):
        _analytic_sphere_surface_sv(lb, {"zone": "particle"}, config, border)


class _Field:
    def __init__(self, shape):
        self.value = np.zeros(shape, dtype=np.float64)

    def to_numpy(self):
        return self.value.copy()

    def from_numpy(self, value):
        self.value = np.asarray(value, dtype=np.float64).copy()


class _Logger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)


def test_loader_writes_3d_field_with_exact_analytic_area():
    """The 3-D writer path must distribute the exact patch, not a sample.

    Same three teeth as the distribution gate, but through ``_load_radiation_props``
    -> ``set_radiation_surface``: that is the path a config actually drives.
    """
    from LBM.GEO._volume_fraction import cartesian_sphere_occupancy

    dx = 5.0e-4
    radius = 3.0e-3
    center = np.full(3, 4.53e-3)  # deliberately off the grid: no tangent faces
    lb, border = _cartesian_border(dx, radius, center)
    shape = border.shape
    lb.TS = SimpleNamespace(
        radiation_surface=_Field(shape), emissivity=_Field(shape)
    )
    from LBM.common._shared_io import SharedIOMixin

    lb.set_radiation_surface = SharedIOMixin.set_radiation_surface.__get__(lb)
    config = _config(radius, center.tolist())
    logger = _Logger()

    _load_radiation_props(
        {"zone": "particle", "emissivity": 0.6},
        lb,
        config,
        logger,
        np.ones(shape),
        border,
        np.zeros(shape),
        0.6,
    )

    sv = lb.TS.radiation_surface.value / dx
    integrated = float(np.sum(sv) * dx**3)
    assert integrated == pytest.approx(4.0 * np.pi * radius**2, rel=1e-12)
    alpha = cartesian_sphere_occupancy(shape, dx, center, radius)
    cut = (alpha > 1.0e-9) & (alpha < 1.0 - 1.0e-9)
    assert np.count_nonzero(cut) > 200
    assert np.count_nonzero((sv <= 0.0) & cut) == 0, (
        "the written radiation field skips cut cells, so part of the sphere's "
        "surface can never exchange heat"
    )
    assert any("analytic sphere radiation" in message for message in logger.messages)


def test_loader_writes_axis_field_with_exact_analytic_area():
    dx = 2.5e-4
    radius = 3.0e-3
    zc = 4.0e-3
    lb, border = _axis_border(dx, radius, zc)
    shape = border.shape
    lb.TS = SimpleNamespace(
        radiation_surface=_Field(shape), emissivity=_Field(shape)
    )
    from LBM.common._shared_io import SharedIOMixin

    lb.set_radiation_surface = SharedIOMixin.set_radiation_surface.__get__(lb)
    config = _config(radius, [0.0, zc, 0.0])
    logger = _Logger()

    _load_radiation_props(
        {"zone": "particle", "emissivity": 0.6},
        lb,
        config,
        logger,
        np.ones(shape),
        border,
        np.zeros(shape),
        0.6,
    )

    ring_volume = 2.0 * np.pi * (np.arange(lb.nr) + 0.5)[:, None] * dx**3
    integrated = np.sum(lb.TS.radiation_surface.value / dx * ring_volume)
    assert integrated == pytest.approx(4.0 * np.pi * radius**2, rel=1e-13)
    assert np.all(lb.TS.emissivity.value[lb.TS.radiation_surface.value > 0.0] == 0.6)
    assert any("analytic sphere radiation" in message for message in logger.messages)


def test_analytic_sphere_rejects_truncated_geometry():
    dx = 5.0e-4
    radius = 3.0e-3
    zc = 2.0e-3
    lb, border = _axis_border(dx, radius, zc)
    with pytest.raises(ValueError, match="truncated"):
        _analytic_sphere_surface_sv(
            lb, {"zone": "particle"}, _config(radius, [0.0, zc, 0.0]), border
        )


def test_analytic_sphere_requires_one_zone_per_solid_entry():
    dx = 5.0e-4
    radius = 3.0e-3
    zc = 4.0e-3
    lb, border = _axis_border(dx, radius, zc)
    config = _config(radius, [0.0, zc, 0.0])
    config["geometry"]["particle_2"] = config["geometry"]["particle"].copy()
    with pytest.raises(ValueError, match="one sphere zone"):
        _analytic_sphere_surface_sv(
            lb, {"zone": ["particle", "particle_2"]}, config, border
        )


def test_analytic_sphere_uniform_temperature_power_matches_stefan_boltzmann():
    dx = 2.5e-4
    radius = 3.0e-3
    zc = 4.0e-3
    emissivity = 0.6
    sigma = 5.670374419e-8
    ambient = 879.0
    solid_temperature = 500.0
    lb, border = _axis_border(dx, radius, zc)
    local_sv, area, _ = _analytic_sphere_surface_sv(
        lb, {"zone": "particle"}, _config(radius, [0.0, zc, 0.0]), border
    )
    ring_volume = 2.0 * np.pi * (np.arange(lb.nr) + 0.5)[:, None] * dx**3
    numerical = np.sum(
        emissivity
        * sigma
        * local_sv
        * (ambient**4 - solid_temperature**4)
        * ring_volume
    )
    analytical = emissivity * sigma * area * (ambient**4 - solid_temperature**4)
    assert numerical == pytest.approx(analytical, rel=1e-13)


def _axis_border_with_solid(dx, radius, zc, eps=0.4):
    """Axis fixture whose border cells carry DIFFERENT solid occupancies.

    The profile is the one a sphere cut by a Cartesian grid really produces: cells
    near the poles hold a sliver of solid, cells near the equator hold the full
    ``1 - eps``.  A UNIFORM solid field would make the two weightings identical
    and the gate toothless, so the spread is the point of this fixture.
    """
    nr = int(round(1.5 * radius / dx)) + 2
    nz = int(round(3.0 * radius / dx)) + 3
    border = np.zeros((nr, nz), dtype=np.float64)
    solid = np.zeros((nr, nz), dtype=np.float64)
    r = (np.arange(nr) + 0.5) * dx
    z = np.arange(nz) * dx
    for j, zj in enumerate(z):
        dz_ax = abs(zj - zc)
        if dz_ax > radius + 0.5 * dx:
            continue
        target = np.sqrt(max(radius**2 - dz_ax**2, 0.0))
        i = int(np.argmin(np.abs(r - target)))
        border[i, j] = 1.0
        # How much of the cell's axial extent lies inside the sphere, as a proxy
        # for the cut-cell occupancy: ~0 at the poles, 1 at the equator.  Floored
        # so no border cell is exactly empty (a real cut cell never is).
        frac = float(np.clip((radius - dz_ax) / dx, 0.0, 1.0))
        solid[i, j] = max((1.0 - eps) * frac, 0.002)
    lb = SimpleNamespace(
        dx=dx, nr=nr, nz=nz, r_field=object(),
        Lx=nr * dx, Ly=nz * dx, Lr=nr * dx, Lz=nz * dx,
    )
    lb.solid = SimpleNamespace(to_numpy=lambda: solid)
    return lb, border, solid


def test_area_share_is_solid_weighted():
    """The per-cell area share must follow ``solid_i * V_i``, not ``V_i``.

    Why this gate exists.  ``_axis_sphere_cell_areas`` computed
    ``share = area_sphere * vol / total``, giving every border cell the SAME S/V.
    That was deliberate -- the docstring called it "the discrete statement of
    uniform flux over the sphere" and said it "makes the staircase skin
    isothermal" -- but the temperature increment is ``A / (rho * cp)`` and
    ``rho_solid = 1050 * solid`` exactly, so a cell holding 18 % of a full cell's
    solid was heated 5.5x faster per unit mass than a full one.

    Measured, on ``vtk_ofcp_T688_rhosfix_0.vts``: ``radiation_surface`` was
    1.1279022 on all 36 border cells (a single unique value) while their occupancy
    ran 0.0026..0.6000; the bottom-pole probe then sat 5-9x above the experiment in
    the phase portrait while the equator probe sat 1.4-1.9x, and two points on ONE
    surface read 61 K apart at t = 100 s.

    Three legs, and the second is the one with teeth:

      1. the total is still exactly 4*pi*R^2;
      2. S/V is NOT uniform when the solid is not uniform -- the old volume-only
         form fails here, which is what gives this gate teeth;
      3. ``S/V / solid`` IS uniform, which is the property that makes ``A/(rho*cp)``
         uniform over the surface, i.e. what "uniform flux" actually requires.
    """
    dx = 2.5e-4
    radius = 3.0e-3
    zc = 4.0e-3
    lb, border, solid = _axis_border_with_solid(dx, radius, zc)
    local_sv, target, integrated = _analytic_sphere_surface_sv(
        lb, {"zone": "particle"}, _config(radius, [0.0, zc, 0.0]), border
    )
    ring_volume = 2.0 * np.pi * (np.arange(lb.nr) + 0.5)[:, None] * dx**3

    # leg 1 -- total preserved exactly, which the solid weighting must not break
    assert integrated == pytest.approx(4.0 * np.pi * radius**2, rel=1e-13)
    assert np.sum(local_sv * ring_volume) == pytest.approx(target, rel=1e-13)

    m = local_sv > 0.0
    assert np.count_nonzero(m) >= 8, "too few surface cells to test a distribution"
    sv = local_sv[m]
    so = solid[m]

    # leg 2 -- the occupancy varies, and the share follows it
    assert so.max() / so.min() > 10.0, "fixture carries no occupancy spread"
    assert sv.max() / sv.min() > 5.0, (
        "S/V is near-uniform across cells whose solid differs by more than 10x, so "
        "the share is still weighted by cell volume alone"
    )

    # leg 3 -- the per-unit-mass increment is uniform
    ratio = sv / so
    assert ratio.max() / ratio.min() == pytest.approx(1.0, rel=1e-9), (
        "S/V does not scale with occupancy, so A/(rho*cp) is not uniform over the "
        "surface and the skin cannot be isothermal"
    )
