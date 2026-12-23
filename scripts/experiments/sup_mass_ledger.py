# -*- coding: utf-8 -*-
"""Mass ledger for the axisymmetric pyrolysis cases, from the VTK snapshot series.

Reads `runs/sup_2026-11-04/<case>/` (vts every 60 s) plus the sampling CSVs of the
same run, and reports per instant:

    M_sol     integral of the bulk solid density  (kg)      -> m0 at t = 0
    M_vol     integral of rho*(Y_tar + Y_syngas)  (kg)      -> volatiles still in the domain
    M_out     cumulative outlet ledger of tar+syngas (kg)
    M_prod    M_vol + M_out                                  (kg of volatiles made)
    consumed  m0 - M_sol                                     (kg of solid consumed)
    err       M_prod/consumed - 1                            (mass-closure error)

Axisymmetric volume element dV = 2*pi*r*dr*dz.  The radial coordinate is taken
from the point coordinates, not from the array index, because the ax VTK series
stores the (nr, nz) grid in an order that is neither natural reshape order.
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np
import pyvista as pv

CASE = sys.argv[1] if len(sys.argv) > 1 else "vtk_736"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VTK = os.path.join(ROOT, "runs", "sup_2026-11-04", CASE)
SAMP = os.path.join(ROOT, "runs", "sup_2026-11-04", CASE + "_samp")


def field_2d(grid, name):
    pts = grid.points
    r = np.round(pts[:, 0], 9)
    z = np.round(pts[:, 1], 9)
    ru, zu = np.unique(r), np.unique(z)
    vals = np.asarray(grid.point_data[name])
    out = np.full((len(ru), len(zu)), np.nan)
    out[np.searchsorted(ru, r), np.searchsorted(zu, z)] = vals
    return ru, zu, out


def read_csv(path):
    rows = [r for r in csv.reader(open(path, encoding="utf-8")) if r and not r[0].startswith("#")]
    return rows[0], [[float(x) for x in r] for r in rows[1:]]


def outlet_series():
    series = []
    for name in ("tar", "syngas"):
        p = os.path.join(SAMP, f"{name}_outlet_outlet_flux.csv")
        if not os.path.exists(p):
            continue
        _, dat = read_csv(p)
        series.append((np.array([r[0] for r in dat]), np.array([r[2] for r in dat])))
    return series


def snapshot_table():
    """Physical time (s) -> snapshot file, from the .pvd collection (files are
    named by step count, so the index alone is not a time)."""
    import re

    text = open(os.path.join(VTK, CASE + ".pvd"), encoding="utf-8").read()
    pairs = re.findall(r'timestep="([0-9.eE+-]+)"[^>]*file="([^"]+)"', text)
    return [(float(t), os.path.join(VTK, f)) for t, f in pairs]


def main():
    snaps = snapshot_table()
    if not snaps:
        raise SystemExit("no snapshots found")
    out = outlet_series()
    print(f"{'t':>6} {'M_sol':>10} {'M_vol':>10} {'M_out':>10} {'M_prod':>10} {'consumed':>10} {'err':>9}")
    m0 = None
    for t, path in snaps:
        grid = pv.read(path)
        ru, zu, rho = field_2d(grid, "rho")
        _, _, wood = field_2d(grid, "wood(S)")
        _, _, inter = field_2d(grid, "intermediate(S)")
        _, _, char = field_2d(grid, "char(S)")
        _, _, ytar = field_2d(grid, "tar")
        _, _, ysyn = field_2d(grid, "syngas")
        dr, dz = np.gradient(ru), np.gradient(zu)
        dV = 2.0 * np.pi * ru[:, None] * dr[:, None] * dz[None, :]
        m_sol = float(np.nansum((wood + inter + char) * dV))
        m_vol = float(np.nansum(rho * (ytar + ysyn) * dV))
        m_out = sum(float(np.interp(t, ts, cs)) for ts, cs in out)
        if m0 is None:
            m0 = m_sol
        consumed = m0 - m_sol
        prod = m_vol + m_out
        err = (prod / consumed - 1.0) if consumed > 1e-9 else 0.0
        print(
            f"{t:6.0f} {m_sol:10.4e} {m_vol:10.4e} {m_out:10.4e} "
            f"{prod:10.4e} {consumed:10.4e} {err:9.2e}"
        )


if __name__ == "__main__":
    main()
