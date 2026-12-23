"""Role: geometry-only reproduction of the packaged-bed band-radiation depth split
    (3D voxel-mask EDT against the ax analytic sphere SDF), no solver run.
Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.116 and OI-36;
    the solver-side counterpart is scripts/experiments/format_depth_budget.py.
    Reads LBM.GEO.sdf (sdf_from_mask, sphere_sdf_ax, continuous_band_weights).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

from LBM.GEO.sdf import (
    band_cell_integrals,
    band_cell_integrals_3d,
    continuous_band_weights,
    sdf_from_mask,
    sphere_sdf_ax,
)

CENTRE_XY = 0.0265
CENTRE_Z = 0.150
DOMAIN_XY = 0.053
DOMAIN_Z = 0.300
_RADIUS_FRAME = 0.0127


def _bins(depth, weight, bin_w, depth_max):
    edges = np.arange(0.0, depth_max + 1e-12, bin_w)
    total = float(weight.sum())
    rows = []
    for lo in edges[:-1]:
        hi = lo + bin_w
        m = (depth >= lo) & (depth < hi)
        share = 100.0 * float(weight[m].sum()) / total if total > 0.0 else 0.0
        rows.append((lo, hi, int(np.count_nonzero(m)), share))
    return rows


def _weights_3d(dx, radius, layer, a_s, passes, solid, abs_grid=True):
    nx = int(round(DOMAIN_XY / dx))
    ny = nx
    nz = int(round(DOMAIN_Z / dx))
    x = (np.arange(nx) + 0.5) * dx - CENTRE_XY
    y = (np.arange(ny) + 0.5) * dx - CENTRE_XY
    z = (np.arange(nz) + 0.5) * dx - CENTRE_Z
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    dist = np.sqrt(X * X + Y * Y + Z * Z)
    mask = dist <= radius
    sdf = sdf_from_mask(mask, dx) if abs_grid else radius - dist
    frac = np.where(mask, solid, 0.0)
    vol = np.full(mask.shape, dx ** 3)
    w, _gain = continuous_band_weights(sdf, mask, dx, a_s, layer,
                                       cell_volume=vol, solid_fraction=frac,
                                       support="shell", passes=passes)
    return radius - dist, w, sdf, mask


def _weights_ax(dx, radius, layer, a_s, passes, solid):
    nr = int(np.ceil(CENTRE_XY / dx)) + 1
    nz = int(round(DOMAIN_Z / dx))
    sdf = sphere_sdf_ax(nr, nz, dx, radius, (0.0, CENTRE_Z))
    mask = sdf >= 0.0
    r = (np.arange(nr) + 0.5) * dx
    vol = 2.0 * np.pi * r[:, None] * dx * dx
    vol = np.broadcast_to(vol, (nr, nz)).copy()
    frac = np.where(mask, solid, 0.0)
    w, _gain = continuous_band_weights(sdf, mask, dx, a_s, layer,
                                       cell_volume=vol, solid_fraction=frac,
                                       support="shell", passes=passes)
    return sdf, w, sdf, mask


def _analytic_shell_ax(solid, dx, radius, layer, a_s):
    """Reproduce the solver's analytic-shell branch for an ax frame.

    src/LBM/app.py derives the sphere radius from the PLIC interface area and the
    centre from the volume-weighted centroid, then (volume_weighting != solid)
    calls band_cell_integrals and scales the deposit by solid/fill.  Here the
    radius is passed in (the frame carries no area) and the centre is recomputed
    the same way, which is what the vwcell probe leg will see up to the radius
    the PLIC patches give back.
    """
    r = (np.arange(solid.shape[0]) + 0.5) * dx
    z = (np.arange(solid.shape[1]) + 0.5) * dx
    wgt = np.where(solid > 0.0, r[:, None], 0.0)
    z0 = float((wgt * z[None, :]).sum() / max(wgt.sum(), 1e-30))
    integral, fill = band_cell_integrals(solid.shape, dx, radius, z0, a_s, layer)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(fill > 1e-12, solid * integral / np.where(fill > 1e-12, fill, 1.0), 0.0)
    w = np.where(solid > 0.0, w, 0.0)
    return w, z0


def _from_frame(spec, layer, a_s, passes, bin_w, depth_max, ax_analytic=False,
                d3_analytic=False, sub=4):
    parts = spec.split(":")
    directory, fmt, dx = parts[0], parts[1], float(parts[2])
    frames = sorted(pathlib.Path(directory).glob("step_*.npz"))
    if not frames:
        raise SystemExit("NO TEETH: no frame in " + directory)
    data = np.load(frames[-1])
    solid = np.asarray(data["solid"], dtype=float)
    rad = np.asarray(data["TS_radiation_surface"], dtype=float)
    mask = solid > 0.0
    if fmt == "3d":
        sdf = sdf_from_mask(mask, dx)
        vol = np.full(mask.shape, dx ** 3)
        nx, ny, nz = mask.shape
        x = (np.arange(nx) + 0.5) * dx - CENTRE_XY
        y = (np.arange(ny) + 0.5) * dx - CENTRE_XY
        z = (np.arange(nz) + 0.5) * dx - CENTRE_Z
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        depth = _RADIUS_FRAME - np.sqrt(X * X + Y * Y + Z * Z)
    else:
        sdf = sphere_sdf_ax(mask.shape[0], mask.shape[1], dx, _RADIUS_FRAME,
                            (0.0, CENTRE_Z))
        r = (np.arange(mask.shape[0]) + 0.5) * dx
        vol = np.broadcast_to(2.0 * np.pi * r[:, None] * dx * dx, mask.shape).copy()
        depth = sdf
    if fmt == "ax" and ax_analytic:
        w, z0 = _analytic_shell_ax(solid, dx, _RADIUS_FRAME, layer, a_s)
        total = float(w.sum())
        if total <= 0.0:
            raise SystemExit("NO TEETH: empty analytic shell weight on " + spec)
        w = w / total
        depth = _RADIUS_FRAME - np.sqrt(
            ((np.arange(mask.shape[0]) + 0.5) * dx)[:, None] ** 2
            + (((np.arange(mask.shape[1]) + 0.5) * dx) - z0)[None, :] ** 2
        )
    elif fmt == "3d" and d3_analytic:
        integ, _fill = band_cell_integrals_3d(
            mask.shape, dx, (CENTRE_XY, CENTRE_XY, CENTRE_Z), _RADIUS_FRAME,
            a_s, layer, sub=sub)
        w = integ * mask
        total = float(w.sum())
        if total <= 0.0:
            raise SystemExit("NO TEETH: empty analytic 3D shell weight on " + spec)
        w = w / total
    else:
        w, _gain = continuous_band_weights(sdf, mask, dx, a_s, layer,
                                           cell_volume=vol, solid_fraction=solid,
                                           support="shell", passes=passes)
    return depth, w, rad * vol, int(mask.sum())


def _compare_frame(spec, layer, a_s, passes, bin_w, depth_max, ax_analytic=False,
                   d3_analytic=False, sub=4):
    depth, w, rad_w, n_solid = _from_frame(spec, layer, a_s, passes, bin_w, depth_max,
                                           ax_analytic, d3_analytic, sub)
    if w.sum() <= 0.0 or rad_w.sum() <= 0.0:
        print("NO TEETH: empty weight or empty radiation on " + spec)
        return 2
    tag = "3d analytic (volume integral)" if d3_analytic else (
        "ax analytic shell" if ax_analytic else "mask weighting")
    print("frame %s  solid cells = %d  weights = %s" % (spec, n_solid, tag))
    print("| band [mm] | predicted [%%] | stored [%%] |")
    pred = _bins(depth, w, bin_w, depth_max)
    stored = _bins(depth, rad_w, bin_w, depth_max)
    for a, b in zip(pred, stored):
        print("| %.2f-%.2f | %.1f | %.1f |" % (a[0] * 1e3, a[1] * 1e3, a[3], b[3]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dx", type=float, default=0.001)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--layer", type=float, default=0.0015)
    ap.add_argument("--abs-coeff", type=float, default=180.0)
    ap.add_argument("--passes", type=float, default=3.25)
    ap.add_argument("--solid", type=float, default=0.6)
    ap.add_argument("--bin", type=float, default=0.0005)
    ap.add_argument("--depth-max", type=float, default=0.004)
    ap.add_argument("--analytic-3d", action="store_true",
                    help="use the analytic sphere SDF for the 3D leg too (candidate-A probe)")
    ap.add_argument("--frame", action="append", default=None,
                    help="LABEL=DIR:3d|ax:DX to check a stored frame instead")
    ap.add_argument("--d3-analytic-shell", action="store_true",
                    help="predict the 3D analytic volume integral (band_cell_integrals_3d) "
                         "instead of the EDT mask weighting")
    ap.add_argument("--sub", type=int, default=4,
                    help="midpoint subdivisions per direction (3D analytic shell)")
    ap.add_argument("--ax-analytic-shell", action="store_true",
                    help="predict the ax volumeWeighting=cell branch "
                         "(analytic shell integral) instead of the mask weighting")
    args = ap.parse_args(argv)
    if args.frame:
        rc = 0
        for item in args.frame:
            spec = item.split("=", 1)[-1]
            rc = max(rc, _compare_frame(spec, args.layer, args.abs_coeff,
                                        args.passes, args.bin, args.depth_max,
                                        args.ax_analytic_shell,
                                        args.d3_analytic_shell, args.sub))
        return rc

    d3, w3, sdf3, mask3 = _weights_3d(args.dx, args.radius, args.layer, args.abs_coeff,
                                      args.passes, args.solid, not args.analytic_3d)
    da, wa, _sdfa, maska = _weights_ax(args.dx, args.radius, args.layer, args.abs_coeff,
                                       args.passes, args.solid)
    if w3.sum() <= 0.0 or wa.sum() <= 0.0:
        print("NO TEETH: empty band weight on one side")
        return 2
    tag3 = "3d-analytic" if args.analytic_3d else "3d-edt"
    print("dx = %.4f m  layer = %.4f m  solid = %.2f  solid cells 3d/ax = %d/%d"
          % (args.dx, args.layer, args.solid, int(mask3.sum()), int(maska.sum())))
    uniq = np.unique(np.round(np.where(mask3, sdf3, np.nan), 6))[:8] * 1e3
    print("unique 3D sdf depths [mm]: %s" % np.array2string(uniq, precision=3))
    rows3 = _bins(d3, w3, args.bin, args.depth_max)
    rowsa = _bins(da, wa, args.bin, args.depth_max)
    print("| band [mm] | cells %s | share %s [%%] | cells ax | share ax [%%] |" % (tag3, tag3))
    for r3, ra in zip(rows3, rowsa):
        print("| %.2f-%.2f | %d | %.1f | %d | %.1f |" % (r3[0] * 1e3, r3[1] * 1e3, r3[2], r3[3], ra[2], ra[3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
