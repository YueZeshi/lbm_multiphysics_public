
"""Role: Split an early-time surface deficit into a scale error and a shape error.

Callers: scripts/experiments/{cb_judge,gd_judge,solid_power_parts}.py read the same frames;
    the readings land in docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.155 and the
    criteria proposal in docs/design/acceptance_rescoping_2026-11-23.md 8.37.

A "surface too hot at 20 s" reading can be two very different defects: the whole profile is
scaled (too much energy in, shape right) or the skin alone is over-energised (shape wrong).
This tool separates them.  For every requested time it prints, on our frame and on the
reference at the same time, the particle cell-count mean (the estimator the reference's own
Ts_avg_K column uses -- audit 5.109), the equatorial surface value, the centre probe, and the
normalised shape ratio

    ratio = (T_surface - 305 K) / (T_cell_mean - 305 K)

Two identical ratios mean the profiles differ only by a scale factor; then the surface error is
the bulk error, and only the integral input (not the deposition depth, not the capacity book)
can move it.  A ratio that falls behind the reference means the profile is too flat.

The reference side reads data/reference/park_macro_tga/783K/of3d/ only: the ax dataset is a
wedge artefact whose surface runs 117..145 K below the 3D one at the same time (audit 5.147,
scripts/experiments/ax_multitemp_exp_target.py).

Field keys: TS_S (normalised by V_REF/V_SCALE, the 3D checkpoint convention), solid.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
REF_DIR = Path("data/reference/park_macro_tga/783K/of3d")
PROBES = REF_DIR / "temperature_probes_1s.csv"
YIELDS = REF_DIR / "mass_yields.csv"


def t_phys(normalised):
    return V_REF + V_SCALE * normalised


def axes(shape, dx):
    """Physical cell-centre coordinates; the checkpoint stores z on the long axis."""
    n0, n1, n2 = shape
    if n0 == n2:
        raise SystemExit("cannot tell the axial axis from shape %s" % (shape,))
    idx = [np.arange(n) * dx + 0.5 * dx for n in shape]
    if n0 > n2:  # (nz, ny, nx)
        z, y, x = np.meshgrid(idx[0], idx[1], idx[2], indexing="ij")
        return x, y, z, 0
    x, y, z = np.meshgrid(idx[0], idx[1], idx[2], indexing="ij")
    return x, y, z, 2


def frame_stats(path, dx, centre, radius):
    data = np.load(path)
    temp = t_phys(data["TS_S"].astype(np.float64))
    solid = data["solid"].astype(np.float64)
    x, y, z, zax = axes(temp.shape, dx)
    r = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2)
    inside = (solid > 0) & (r <= radius)
    if not inside.any():
        raise SystemExit("no solid cells inside the particle in %s" % path)
    plane = int(round(centre[2] / dx - 0.5))
    r_plane = np.take(r, plane, axis=zax)
    s_plane = np.take(solid, plane, axis=zax)
    band = (s_plane > 0) & (r_plane >= radius - 1.2e-3) & (r_plane <= radius)
    ijk = [int(round(centre[0] / dx)), int(round(centre[1] / dx)), plane]
    centre_cell = temp[tuple(ijk)] if zax == 2 else temp[(plane, ijk[1], ijk[0])]
    return {
        "n": int(inside.sum()),
        "cell_mean": float(temp[inside].mean()),
        "vol_mean": float((temp[inside] * solid[inside]).sum() / solid[inside].sum()),
        "surface": float(np.take(temp, plane, axis=zax)[band].mean()) if band.any() else float("nan"),
        # depth of the outermost sampled cell centre: the probe-depth convention of audit 5.153.32
        "depth_mm": float(radius - r_plane[band].max()) * 1e3 if band.any() else float("nan"),
        "centre": float(centre_cell),
    }


def table(path):
    lines = [ln for ln in io.open(path, encoding="utf-8").read().splitlines() if ln.strip()]
    head, rows = None, []
    for line in lines:
        if line.startswith("#"):
            if head is None and "time_s" in line:
                head = [c.strip() for c in line.lstrip("# ").split(",")]
            continue
        rows.append([c.strip() for c in line.split(",")])
    if head is None:
        raise SystemExit("no '# time_s' header in %s" % path)
    return [dict(zip(head, row)) for row in rows]


def at(rows, seconds):
    best = min(rows, key=lambda r: abs(float(r["time_s"]) - seconds))
    return best if abs(float(best["time_s"]) - seconds) <= 1.5 else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", default=[], required=True,
                    metavar="LABEL=NPZ:T", help="frame path and the time it was written at")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--centre", default="0.0265,0.0265,0.150")
    ap.add_argument("--ref-dir", default=str(REF_DIR))
    args = ap.parse_args(argv)

    centre = tuple(float(v) for v in args.centre.split(","))
    probes = table(Path(args.ref_dir) / "temperature_probes_1s.csv")
    yields = table(Path(args.ref_dir) / "mass_yields.csv")
    print("%-10s %6s %9s %9s %9s %9s %7s | %8s %8s %8s | %7s %7s %7s" % (
        "leg", "n", "cell", "vol", "surf", "ctr", "depth",
        "ref_avg", "ref_surf", "ref_ctr", "bulk/ref", "ratio", "ref_ratio"))
    for spec in args.leg:
        if "=" not in spec or ":" not in spec:
            raise SystemExit("--leg wants LABEL=NPZ:T, got %r" % spec)
        label, rest = spec.split("=", 1)
        path, seconds = rest.rsplit(":", 1)
        seconds = float(seconds)
        st = frame_stats(path, args.dx, centre, args.radius)
        probe = at(probes, seconds)
        mass = at(yields, seconds)
        ravg = float(mass["Ts_avg_K"]) if mass else float("nan")
        rsurf = float(probe["Ts_solid_surface_K"]) if probe else float("nan")
        rctr = float(probe["Ts_solid_center_K"]) if probe else float("nan")
        ratio = (st["surface"] - 305.0) / (st["cell_mean"] - 305.0)
        ref_ratio = (rsurf - 305.0) / (ravg - 305.0)
        print("%-10s %6d %9.3f %9.3f %9.3f %9.3f %7.3f | %8.3f %8.3f %8.3f | "
              "%+7.3f %7.3f %7.3f" % (
                  label, st["n"], st["cell_mean"], st["vol_mean"], st["surface"],
                  st["centre"], st["depth_mm"], ravg, rsurf, rctr,
                  (st["cell_mean"] - 305.0) / (ravg - 305.0), ratio, ref_ratio))
    return 0


if __name__ == "__main__":
    sys.exit(main())
