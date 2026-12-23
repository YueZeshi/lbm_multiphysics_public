"""Compare the radiation-band deposit profile of the ax and 3D books.

Role:
    Loads an ax (2D axisymmetric) case and a 3D case, reads the ``TS.radiation_surface``
    field (which stores ``S/V * dx``), and reports where the band power actually lands:
    total ``sum(sv * dV)`` plus the share inside depth shells measured from the particle
    surface.  Answers "is the 3D-vs-ax surface-temperature gap a total-power difference
    or a depth-distribution difference?" without running a solver.

Callers:
    Manual investigation tool for ``CONTRIBUTING.md`` L17 / evidence README defect 7.

Why it exists:
    The 150 s T879 comparison showed 3D heating its surface probe cell 1.7-1.8x more than
    ax at the same total band power.  This tool pins the cause to the deposit book: ax
    uses the analytic volume integral (``GEO/sdf.band_cell_integrals``) while 3D uses the
    cell-centre solid-weighted split.  Two rulers are printed: whole cells against their
    CENTRE depth (cannot be compared across grids) and a ``volume-sample`` table that
    spreads each cell's power over ``sub^3`` interior samples and bins by the sample's own
    depth (the cross-grid comparison).

Usage:
    .venv/Scripts/python.exe -X utf8 scripts/experiments/analyze_band_deposit_profile.py \
        --ax configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_narrow.yaml \
        --3d configs/park6_3d_2026-11-01/T879_park6_3d.yaml \
        --out tests/docs/experiments/park6_3d_2026-11-01/band_deposit_profile.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from LBM.config import load_config  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402

SIGMA = 5.670374419e-8
SHELLS_MM = ((0.0, 1.25), (1.25, 2.5), (2.5, 5.0), (5.0, 10.0), (10.0, 12.5))
FIELDS = ("arm", "kind", "shell", "cells", "share_pct", "mean_sv", "mean_dTdt",
          "sv_cells", "total_sv_dV", "max_sv", "max_dTdt")


def _load(path: str):
    cfg = load_config(path, plain=True)
    cfg["basic"]["arch"] = "cpu"
    logger = logging.getLogger("band-profile")
    logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.ERROR)
    runner = SimulationRunner(cfg, logger)
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    return runner.lb


def _fields_and_depth(lb, centre: tuple[float, ...], radius: float):
    dx = float(lb.dx)
    solid = np.asarray(lb.solid.to_numpy(), dtype=float)
    rhos = np.asarray(lb.rhos.to_numpy(), dtype=float)
    sv = np.asarray(lb.TS.radiation_surface.to_numpy(), dtype=float)
    if solid.ndim == 2:  # LBM_ax: revolved annulus volume 2*pi*r*dx^2
        nr, nz = solid.shape
        r = (np.arange(nr) + 0.5) * dx
        z = (np.arange(nz) + 0.5) * dx
        dV = np.broadcast_to((2.0 * np.pi * r[:, None] * dx * dx), (nr, nz))
        rr, zz = np.meshgrid(r, z, indexing="ij")
        dist = np.sqrt((rr - centre[0]) ** 2 + (zz - centre[1]) ** 2)
    else:  # LBM3D: cubic cells
        nx, ny, nz = solid.shape
        xs = (np.arange(nx) + 0.5) * dx
        ys = (np.arange(ny) + 0.5) * dx
        zs = (np.arange(nz) + 0.5) * dx
        dV = np.full(solid.shape, dx**3)
        dist = np.sqrt(
            (xs[:, None, None] - centre[0]) ** 2
            + (ys[None, :, None] - centre[1]) ** 2
            + (zs[None, None, :] - centre[2]) ** 2
        )
    return solid, rhos, sv, dV, radius - dist


def _profile(tag: str, lb, centre, radius, tamb, t0, cp_s) -> list[dict]:
    solid, rhos, sv, dV, depth = _fields_and_depth(lb, centre, radius)
    mask = sv > 0.0
    q = sv * dV
    total = float(q.sum())
    dtdt = SIGMA * sv * (tamb**4 - t0**4) / (cp_s * np.maximum(rhos, 1e-30))
    base = {
        "arm": tag, "sv_cells": int(mask.sum()), "total_sv_dV": total,
        "max_sv": float(sv.max()), "max_dTdt": float(dtdt[mask].max()),
    }
    rows = [{**base, "kind": "cell-centre", "shell": "all", "cells": int(mask.sum()),
             "share_pct": 100.0, "mean_sv": float(sv[mask].mean()),
             "mean_dTdt": float(dtdt[mask].mean())}]
    for lo_mm, hi_mm in SHELLS_MM:
        sel = mask & (depth >= lo_mm * 1e-3) & (depth < hi_mm * 1e-3)
        if not sel.any():
            rows.append({**base, "kind": "cell-centre", "shell": f"{lo_mm:g}-{hi_mm:g}",
                         "cells": 0, "share_pct": 0.0, "mean_sv": 0.0,
                         "mean_dTdt": 0.0})
            continue
        rows.append({**base, "kind": "cell-centre", "shell": f"{lo_mm:g}-{hi_mm:g}",
                     "cells": int(sel.sum()),
                     "share_pct": 100.0 * float(q[sel].sum()) / total,
                     "mean_sv": float(sv[sel].mean()),
                     "mean_dTdt": float(dtdt[sel].mean())})
    rows.extend(_sampled_profile(tag, lb, centre, radius, sv, q, total, base))
    return rows


def _sampled_profile(tag, lb, centre, radius, sv, q, total, base, sub: int = 6) -> list[dict]:
    """Power share by the depth of the volume element it lands on (cross-grid ruler)."""
    dx = float(lb.dx)
    mask = sv > 0.0
    q = np.where(mask, q, 0.0)
    k = (np.arange(sub) + 0.5) / sub
    if sv.ndim == 2:
        i_idx, j_idx = np.nonzero(mask)
        qq = q[i_idx, j_idx]
        r = (i_idx[:, None, None] + k[None, :, None]) * dx
        z = (j_idx[:, None, None] + k[None, None, :]) * dx
        _tgt = (len(i_idx), sub, sub)
        rr = np.broadcast_to(r, _tgt)
        zz = np.broadcast_to(z, _tgt)
        dist = np.sqrt((rr - centre[0]) ** 2 + (zz - centre[1]) ** 2)
        sample_shape = (len(i_idx), sub, sub)
    else:
        i_idx, j_idx, k_idx = np.nonzero(mask)
        qq = q[i_idx, j_idx, k_idx]
        x = (i_idx[:, None, None, None] + k[None, :, None, None]) * dx
        y = (j_idx[:, None, None, None] + k[None, None, :, None]) * dx
        zz = (k_idx[:, None, None, None] + k[None, None, None, :]) * dx
        _tgt = (len(i_idx), sub, sub, sub)
        x = np.broadcast_to(x, _tgt)
        y = np.broadcast_to(y, _tgt)
        zz = np.broadcast_to(zz, _tgt)
        dist = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (zz - centre[2]) ** 2)
        sample_shape = (len(i_idx), sub, sub, sub)
    depth = radius - dist
    _w = qq.reshape((len(qq),) + (1,) * (len(sample_shape) - 1)) / float(sub**3)
    weight = np.broadcast_to(_w, sample_shape)
    rows = []
    for lo_mm, hi_mm in SHELLS_MM:
        sel = (depth >= lo_mm * 1e-3) & (depth < hi_mm * 1e-3)
        rows.append({**base, "kind": "volume-sample", "shell": f"{lo_mm:g}-{hi_mm:g}",
                     "cells": int(sel.any(axis=tuple(range(1, sel.ndim))).sum()),
                     "share_pct": 100.0 * float(weight[sel].sum()) / total,
                     "mean_sv": float("nan"), "mean_dTdt": float("nan")})
    return rows


def _analytic_share(abs_coeff: float, band: float, radius: float, hi_mm: float) -> float:
    d = np.linspace(0.0, band, 40001)
    area = 4.0 * np.pi * np.maximum(radius - d, 0.0) ** 2
    p = abs_coeff * np.exp(-abs_coeff * d) * area
    total = float(np.trapezoid(p, d))
    sel = d <= hi_mm * 1e-3
    return 100.0 * float(np.trapezoid(p[sel], d[sel])) / total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=True, help="ax (2D axisymmetric) config")
    ap.add_argument("--3d", dest="d3", required=True, help="3D config")
    ap.add_argument("--radius", type=float, default=0.0127, help="particle radius [m]")
    ap.add_argument("--ax-centre", default="0.0,0.150", help="ax (r,z) sphere centre [m]")
    ap.add_argument("--3d-centre", default="0.0265,0.0265,0.150", help="3D centre [m]")
    ap.add_argument("--tamb", type=float, default=879.0)
    ap.add_argument("--t0", type=float, default=305.0)
    ap.add_argument("--cp-solid", type=float, default=1800.0)
    ap.add_argument("--band", type=float, default=1.5e-3)
    ap.add_argument("--absorption", type=float, default=180.0)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    centre_3d = getattr(args, "3d_centre")
    rows = _profile("ax", _load(args.ax),
                    tuple(float(v) for v in args.ax_centre.split(",")),
                    args.radius, args.tamb, args.t0, args.cp_solid)
    rows += _profile("3d", _load(args.d3),
                     tuple(float(v) for v in centre_3d.split(",")),
                     args.radius, args.tamb, args.t0, args.cp_solid)

    ax_total = next(r["total_sv_dV"] for r in rows if r["arm"] == "ax")
    d3_total = next(r["total_sv_dV"] for r in rows if r["arm"] == "3d")
    analytic = _analytic_share(args.absorption, args.band, args.radius, SHELLS_MM[0][1])
    print(f"total sum(sv*dV): ax={ax_total:.6e} 3d={d3_total:.6e} "
          f"ratio={d3_total / ax_total:.9f}")
    print(f"analytic Beer-Lambert share in 0-{SHELLS_MM[0][1]:g} mm = {analytic:.2f} %")
    for kind, title in (("cell-centre", "whole cells vs CENTRE depth (grid-dependent)"),
                        ("volume-sample", "volume samples vs own depth (cross-grid)")):
        print()
        print(f"### {title}")
        print("| arm | shell [mm] | cells | share [%] | mean sv [1/m] | mean dT/dt [K/s] |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            if r["kind"] != kind:
                continue
            if kind == "cell-centre":
                sv_txt = f"{r['mean_sv']:.4f}"
                dt_txt = f"{r['mean_dTdt']:.6f}"
            else:
                sv_txt = dt_txt = "n/a"
            print(f"| {r['arm']} | {r['shell']} | {r['cells']} | {r['share_pct']:.2f} | "
                  f"{sv_txt} | {dt_txt} |")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(FIELDS))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
