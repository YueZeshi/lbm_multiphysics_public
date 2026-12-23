"""Signed distance field (SDF) of the declared geometry, in metres, + inside.

Role:
    Let a radiation book deposit power as a continuous Beer-Lambert profile
    ``a_s·exp(-a_s·d)`` instead of quantising the absorbing layer to whole cells
    (the one-cell band put all 16 W on ~51 PLIC cut cells: area share read
    X@100 = 5.1 % against OF's 39 % boundary absorption).
Callers:
    ``src/LBM/app.py::_load_radiation_props`` (band branch, once per leg).

``distance_transform_edt(mask)`` (``GEO/stl_reader.py``) only counts cells from a
solid cell to the nearest air cell; an analytically known sphere can be described
to ``dx/10``, which is what makes the layer profile grid independent.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "sphere_sdf_ax",
    "cylinder_sdf_2d",
    "sphere_sdf_3d",
    "sdf_from_mask",
    "continuous_band_weights",
    "band_cell_integrals",
]


def _ax_centres(nr: int, nz: int, dx: float):
    """Cell centres of the axisymmetric grid: ``r=(i+1/2)dx``, ``z=(j+1/2)dx``."""
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    return np.meshgrid(r, z, indexing="ij")


def sphere_sdf_ax(nr: int, nz: int, dx: float, radius_m: float,
                  centre_rz_m=(0.0, 0.150)) -> np.ndarray:
    """Exact SDF of a sphere on the axisymmetric grid (metres, + inside)."""
    R, Z = _ax_centres(nr, nz, dx)
    dr = R - float(centre_rz_m[0])
    dz = Z - float(centre_rz_m[1])
    return float(radius_m) - np.sqrt(dr * dr + dz * dz)


def cylinder_sdf_2d(nx: int, ny: int, dx: float, radius_m: float,
                    centre_xy_m=(0.0, 0.0)) -> np.ndarray:
    """Exact SDF of a disk on a 2D grid (metres, + inside)."""
    x = (np.arange(nx) + 0.5) * dx - float(centre_xy_m[0])
    y = (np.arange(ny) + 0.5) * dx - float(centre_xy_m[1])
    X, Y = np.meshgrid(x, y, indexing="ij")
    return float(radius_m) - np.sqrt(X * X + Y * Y)


def sphere_sdf_3d(nx: int, ny: int, nz: int, dx: float, radius_m: float,
                  centre_xyz_m=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Exact SDF of a sphere on a 3D grid (metres, + inside)."""
    ax = [(np.arange(n) + 0.5) * dx - float(c) for n, c in zip((nx, ny, nz), centre_xyz_m)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    return float(radius_m) - np.sqrt(X * X + Y * Y + Z * Z)


def sdf_from_mask(mask: np.ndarray, dx: float) -> np.ndarray:
    """Fallback SDF from a voxel mask (metres, + inside), half-cell corrected.

    ``EDT(mask)`` counts inside and ``EDT(~mask)`` outside, both from cell centres,
    so subtracting half a cell per side crosses zero at the mid-plane between the
    last solid and the first air cell.
    """
    from scipy.ndimage import distance_transform_edt

    solid = np.asarray(mask, dtype=bool)
    if not solid.any():
        return np.full(solid.shape, -np.inf)
    d_in = (distance_transform_edt(solid) - 0.5) * dx
    d_out = (distance_transform_edt(~solid) - 0.5) * dx
    return np.where(solid, d_in, -d_out)


def continuous_band_weights(sdf_m: np.ndarray, solid: np.ndarray, dx: float,
                            absorption_coeff: float, band_thickness: float, *,
                            cell_volume: np.ndarray | None = None,
                            solid_fraction: np.ndarray | None = None,
                            support: str = "shell",
                            passes: float = 1.0,
                            ) -> tuple[np.ndarray, float]:
    """Beer-Lambert per-cell weights over the absorbing band, plus its gain.

    ``gain = 1 - exp(-a_s * band)`` is the absorbed fraction (OF's
    ``1-e^{-borderAs*borderL} = 0.2366``).  Weights are ``a_s e^{-a_s d}`` for
    ``0 <= d <= band`` (``d`` = SDF depth), normalised to one; deeper cells get
    nothing unless the geometry is thinner than the band, in which case every
    solid cell participates.  The caller scales power with
    ``gain * A * sigma * (Tamb^4 - T^4)`` and splits it with these weights.

    ``solid_fraction`` (PLIC occupancy) switches the split from cell volume to
    absorbing solid volume: the total is unchanged, but a cut cell receives power
    in proportion to its solid matter.  It matters because the solid energy
    equation divides the source by ``cp * rhos`` with ``rhos`` proportional to that
    occupancy, so cell-volume weighting makes ``dT/dt`` of a sliver scale as
    ``1/f``.  ``support`` selects the participating cells (``shell`` = band only,
    ``particle`` = every solid cell); ``passes`` scales the total absorbed fraction
    as ``1 - exp(-passes*a_s*band)`` without changing the depth profile.
    """
    a_s = float(absorption_coeff)
    band = float(band_thickness)
    n_passes = float(passes)
    if not np.isfinite(n_passes) or n_passes < 1.0:
        raise ValueError("continuous_band_weights: passes must be finite and >= 1")
    if not np.isfinite(a_s) or a_s <= 0.0:
        raise ValueError("continuous_band_weights: absorption_coeff must be finite and > 0")
    if not np.isfinite(band) or band <= 0.0:
        raise ValueError("continuous_band_weights: band_thickness must be finite and > 0")
    if support not in ("shell", "particle"):
        raise ValueError(
            f"continuous_band_weights: unknown support {support!r}; "
            "use shell | particle"
        )
    inside = np.asarray(solid) > 0.0
    sdf = np.asarray(sdf_m, dtype=float)
    if not inside.any():
        return np.zeros_like(sdf), 0.0
    gain = 1.0 - np.exp(-n_passes * a_s * band)
    depth = np.where(inside, sdf, np.inf)
    if support == "particle":
        in_band = inside
    else:
        in_band = inside & (depth <= band)
        if not in_band.any():  # thinner than one band: fall back to every solid cell
            in_band = inside
    w = np.where(in_band, a_s * np.exp(-a_s * np.clip(depth, 0.0, None)), 0.0)
    if cell_volume is not None:
        w = w * np.asarray(cell_volume, dtype=float)
    if solid_fraction is not None:
        occ = np.clip(np.asarray(solid_fraction, dtype=float), 0.0, 1.0)
        if occ.shape != w.shape:
            raise ValueError(
                "continuous_band_weights: solid_fraction shape "
                f"{occ.shape} does not match the weight grid {w.shape}"
            )
        w = w * np.where(inside, occ, 0.0)
    total = float(w.sum())
    if total <= 0.0:
        return np.zeros_like(w), gain
    return w / total, gain


def band_cell_integrals(shape, dx, radius_m, z_centre, absorption_coeff,
                        band_thickness, *, sub=8):
    """Per-cell VOLUME INTEGRAL of ``a_s*exp(-a_s*d)`` over the band.

    Replaces the cell-CENTRE test (``d_i <= band``) of ``continuous_band_weights``:
    a point test quantises the shell to whole cells, so at ``lambda/dx = 0.75`` the
    shell carrying the whole dose came out 5353 mm3 on the 879 K park3 pellet at
    dx = 2 mm against the true 2695 mm3 (31.4 % of the sphere), and the
    mass-weighted amplification ``M/M_band`` made it heat 29 % too fast.  The
    volume integral converges to the analytic shell at any ``lambda/dx``.

    Returns ``(integral, fill)``: the band absorption above (only used through its
    ratio between cells) and the analytic fraction of each cell inside the sphere.
    The caller needs ``fill`` to reconcile the analytic geometry with the PLIC
    occupancy: the two agree in total but differ per cell, and scaling the deposit
    by ``occ/fill`` makes the heating rate depend on depth only.

    Parameters: ``shape`` (nr, nz), cell ``(i, j)`` spanning
    ``r in [i*dx, (i+1)*dx]``, ``z in [j*dx, (j+1)*dx]`` (ring volume
    ``2*pi*r*dr*dz``); ``radius_m`` / ``z_centre`` the analytic sphere the PLIC
    patches were calibrated against; ``absorption_coeff`` [1/m] and
    ``band_thickness`` [m]; ``sub`` midpoint subdivisions per direction (the
    integrand is cut at ``d = 0`` and ``d = lambda``, so cut cells converge as
    O(1/sub); 8 gives sub-percent shell volume).
    """
    nr, nz = int(shape[0]), int(shape[1])
    out = np.zeros((nr, nz), dtype=np.float64)
    fill = np.zeros((nr, nz), dtype=np.float64)
    a_s = float(absorption_coeff)
    band = float(band_thickness)
    if a_s <= 0.0 or band <= 0.0 or radius_m <= 0.0:
        return out, fill
    dx = float(dx)
    # Bounding box of the sphere with one cell of margin; every other cell is
    # either deeper than the band or outside the body and contributes nothing.
    i1 = min(nr, int(np.ceil(radius_m / dx)) + 1)
    j0 = max(0, int(np.floor((z_centre - radius_m) / dx)) - 1)
    j1 = min(nz, int(np.ceil((z_centre + radius_m) / dx)) + 1)
    if i1 <= 0 or j1 <= j0:
        return out, fill
    k = (np.arange(sub) + 0.5) / sub
    dsub = dx / sub
    rr = (np.arange(i1)[:, None] + k[None, :]) * dx          # (i1, sub)
    dV = 2.0 * np.pi * rr * (dsub * dsub)                    # ring volume
    vcell = 2.0 * np.pi * (np.arange(i1) + 0.5) * dx * dx * dx
    for jj in range(j1 - j0):
        zz = (j0 + jj + k) * dx                              # (sub,)
        rho = np.sqrt(rr[:, :, None] ** 2
                      + (zz[None, None, :] - z_centre) ** 2)  # (i1, sub, sub)
        d = radius_m - rho
        in_sphere = rho < radius_m
        inside = in_sphere & (d >= 0.0) & (d <= band)
        integ = np.where(inside, a_s * np.exp(-a_s * np.clip(d, 0.0, None)), 0.0)
        out[:i1, j0 + jj] = (integ * dV[:, :, None]).sum(axis=(1, 2))
        fill[:i1, j0 + jj] = (in_sphere * dV[:, :, None]).sum(axis=(1, 2)) / vcell
    return out, fill

def band_cell_integrals_3d(shape, dx, centre, radius_m, absorption_coeff,
                           band_thickness, *, sub=4):
    """Per-cell VOLUME INTEGRAL of ``a_s*exp(-a_s*d)`` over a 3-D band.

    3-D counterpart of :func:`band_cell_integrals` (which is axisymmetric 2-D).
    The 3-D path currently uses :func:`continuous_band_weights` with an
    EDT-based depth, i.e. a cell-CENTRE test: on the park6 12.7 mm pellet at
    dx = 1 mm it puts 40.2 % of the dose in the first 0.5 mm of depth where the
    analytic shell integral puts 26.5 % (audit 5.127), because the quantised
    depth over-weights the surface cells.

    Parameters: ``shape`` (nx, ny, nz); cell ``(i, j, k)`` spanning
    ``[i*dx, (i+1)*dx] x ...`` with cell centres at ``(i+0.5)*dx``; ``centre``
    the analytic sphere centre in metres; ``radius_m`` its radius; ``dx`` [m];
    ``absorption_coeff`` [1/m]; ``band_thickness`` [m]; ``sub`` midpoint
    subdivisions per direction (the integrand is cut at ``d = 0`` and
    ``d = band``, so cut cells converge as O(1/sub)).

    Returns ``(integral, fill)``: the band absorption per cell (only its ratio
    between cells is used, and only inside the band) and the analytic fraction
    of each cell inside the sphere -- the caller needs ``fill`` to reconcile
    analytic geometry with PLIC occupancy, exactly as in the 2-D version.
    ``sum(integral)`` converges to ``4*pi*R^2*(1 - exp(-a_s*band))`` for
    ``band << R``, which is the check the gate uses.
    """
    nx, ny, nz = int(shape[0]), int(shape[1]), int(shape[2])
    out = np.zeros((nx, ny, nz), dtype=np.float64)
    fill = np.zeros((nx, ny, nz), dtype=np.float64)
    a_s = float(absorption_coeff)
    band = float(band_thickness)
    radius = float(radius_m)
    if a_s <= 0.0 or band <= 0.0 or radius <= 0.0:
        return out, fill
    dx = float(dx)
    cx, cy, cz = (float(v) for v in centre)
    i0 = max(0, int(np.floor((cx - radius) / dx)) - 1)
    i1 = min(nx, int(np.ceil((cx + radius) / dx)) + 1)
    j0 = max(0, int(np.floor((cy - radius) / dx)) - 1)
    j1 = min(ny, int(np.ceil((cy + radius) / dx)) + 1)
    k0 = max(0, int(np.floor((cz - radius) / dx)) - 1)
    k1 = min(nz, int(np.ceil((cz + radius) / dx)) + 1)
    if i1 <= i0 or j1 <= j0 or k1 <= k0:
        return out, fill
    sub = int(sub)
    if sub < 1:
        raise ValueError('band_cell_integrals_3d: sub must be >= 1')
    off = (np.arange(sub) + 0.5) / sub
    dsub = dx / sub
    xs = (np.arange(i0, i1)[:, None] + off[None, :]) * dx - cx
    ys = (np.arange(j0, j1)[:, None] + off[None, :]) * dx - cy
    zs = (np.arange(k0, k1)[:, None] + off[None, :]) * dx - cz
    rr = (xs[:, :, None, None, None, None] ** 2
          + ys[None, None, :, :, None, None] ** 2
          + zs[None, None, None, None, :, :] ** 2)
    rho = np.sqrt(rr)
    d = radius - rho
    in_sphere = rho < radius
    inside = in_sphere & (d >= 0.0) & (d <= band)
    integ = np.where(inside, a_s * np.exp(-a_s * np.clip(d, 0.0, None)), 0.0)
    dV = dsub ** 3
    out[i0:i1, j0:j1, k0:k1] = integ.sum(axis=(1, 3, 5)) * dV
    fill[i0:i1, j0:j1, k0:k1] = in_sphere.sum(axis=(1, 3, 5)) * dV / dx ** 3
    return out, fill



if __name__ == "__main__":  # self-check on the park3 sphere (879 K preset)
    dx = 1.0e-3
    nr, nz = 54, 300
    sdf = sphere_sdf_ax(nr, nz, dx, 12.7e-3, (0.0, 0.150))
    solid = sdf > 0.0
    r = (np.arange(nr) + 0.5) * dx
    vol = 2.0 * np.pi * r[:, None] * dx * dx
    a_s, lam = 180.0, 1.5e-3
    w, gain = continuous_band_weights(sdf, solid, dx, a_s, lam, cell_volume=vol)
    print(f"solid cells={int(solid.sum())} dmax={sdf.max()*1e3:.2f} mm gain={gain:.4f}")
    for d_mm in (0.5, 1.0, 1.5, 2.0, 3.0, 6.0):
        m = solid & (np.abs(sdf - d_mm * 1e-3) < dx / 2)
        print(f"  depth {d_mm:4.1f} mm: solid cells={int(m.sum()):4d} "
              f"power share={float((w * m).sum() * 100):5.2f} %")
    cells = int((w > 0).sum())
    print(f"cells receiving power={cells} (one-cell band today: 51)")
