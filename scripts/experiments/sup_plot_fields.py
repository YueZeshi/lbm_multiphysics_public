# -*- coding: utf-8 -*-
"""Redraw the meridional-field figures of the paper from the VTK snapshot series.

Outputs (both sized for their printed width so the fonts survive the scale down):

  fig_t_fields_series.pdf  paper Fig. 4: wood / intermediate / char bulk density,
                           solid temperature, tar and syngas mass fraction, six
                           instants, half meridian, full width (5.42 in).
  fig_s_fields_extra.pdf   supplement: gas temperature, gas density, velocity
                           magnitude on the same window and instants.

Usage:  python scripts/experiments/sup_plot_fields.py [case]   (default vtk_736)
"""
from __future__ import annotations

import os
import re
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, ScalarFormatter

CASE = sys.argv[1] if len(sys.argv) > 1 else "vtk_736"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VTK = os.path.join(ROOT, "runs", "sup_2026-11-04", CASE)
FIGDIR = os.path.join(
    ROOT, "..", "MyDocument", "projects", "lbm_paper_cf_combustion_flame", "paper", "figures"
)

TIMES = (120, 180, 240, 300, 360, 420)
Z_WIN = (0.132, 0.174)  # m, 42 mm window about the particle
X_WIN = (0.0, 0.036)  # m, crop the empty outer radial half

plt.rcParams.update(
    {
        "font.size": 6.5,
        "axes.labelsize": 6.5,
        "axes.titlesize": 6.5,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
    }
)


def snapshot_table():
    """Physical time (s) -> snapshot file, read off the .pvd collection.

    The vts files are named by step count (24000 steps = 60 s at dt = 2.5 ms), so
    the .pvd is the only reliable time -> file map.
    """
    text = open(os.path.join(VTK, CASE + ".pvd"), encoding="utf-8").read()
    pairs = re.findall(r'timestep="([0-9.eE+-]+)"[^>]*file="([^"]+)"', text)
    return {int(round(float(t))): os.path.join(VTK, f) for t, f in pairs}


def frame_at(t, table=None):
    table = table or snapshot_table()
    if t not in table:
        raise SystemExit(f"missing snapshot at t = {t} s; have {sorted(table)}")
    grid = pv.read(table[t])
    pts = grid.points
    r = np.round(pts[:, 0], 9)
    z = np.round(pts[:, 1], 9)
    ru, zu = np.unique(r), np.unique(z)
    ir = np.searchsorted(ru, r)
    iz = np.searchsorted(zu, z)

    def to2d(vals):
        arr = np.full((len(ru), len(zu)), np.nan)
        arr[ir, iz] = vals
        return arr

    out = {}
    for name in ("wood(S)", "intermediate(S)", "char(S)", "Ts", "Tf", "rho", "tar", "syngas"):
        out[name] = to2d(np.asarray(grid.point_data[name], dtype=float))
    vel = np.asarray(grid.point_data["velocity"], dtype=float)
    out["|u|"] = to2d(np.linalg.norm(vel[:, :2], axis=1) * 1.0e-3 / 2.5e-3)  # LU -> m/s
    return ru, zu, out


def draw(ax, ru, zu, arr, cmap, norm, title=None):
    zmask = (zu >= Z_WIN[0]) & (zu <= Z_WIN[1])
    xmask = (ru >= X_WIN[0]) & (ru <= X_WIN[1])
    im = ax.imshow(
        arr[xmask][:, zmask].T,
        origin="lower",
        aspect="equal",
        extent=[ru[xmask][0] * 1e3, ru[xmask][-1] * 1e3, zu[zmask][0] * 1e3, zu[zmask][-1] * 1e3],
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )
    ax.tick_params(length=1.5, pad=1.5)
    if title:
        ax.set_title(title, pad=2)
    return im


def build(rows, figsize, gridspec, outfile, cbar_w=0.011, cbar_pad=0.010):
    table = snapshot_table()
    ru, zu, frames = frame_at(TIMES[0], table)
    frames = {t: frame_at(t, table)[2] for t in TIMES}
    nrow = len(rows)
    fig, axes = plt.subplots(
        nrow, 6, figsize=figsize, dpi=300, sharex=True, sharey=True, gridspec_kw=gridspec
    )
    for irow, (key, name, cmap, vmax) in enumerate(rows):
        stack = np.concatenate([frames[t][key].ravel() for t in TIMES])
        stack = stack[np.isfinite(stack)]
        vmin = 0.0 if key not in ("Ts", "Tf") else float(np.nanmin(stack))
        vmax_eff = vmax if vmax is not None else float(np.nanmax(stack))
        norm = Normalize(vmin=vmin, vmax=vmax_eff)
        for jcol, t in enumerate(TIMES):
            ax = axes[irow, jcol]
            im = draw(ax, ru, zu, frames[t][key], cmap, norm, title=rf"$t$ = {t} s" if irow == 0 else None)
            if jcol == 0:
                ax.set_ylabel(r"$z$ (mm)", labelpad=1.5)
            if irow == nrow - 1:
                ax.set_xlabel(r"$r$ (mm)", labelpad=1)
        box = axes[irow, -1].get_position()
        cax = fig.add_axes([box.x1 + cbar_pad, box.y0, cbar_w, box.height])
        cb = fig.colorbar(im, cax=cax)
        cb.locator = MaxNLocator(nbins=4)
        cb.formatter = ScalarFormatter(useOffset=False)
        cb.update_ticks()
        cb.ax.tick_params(length=1.5, pad=1.5, labelsize=6.5)
    for irow, row in enumerate(rows):
        box = axes[irow, 0].get_position()
        fig.text(0.018, box.y0 + box.height / 2.0, row[1], rotation=90, ha="center", va="center")
    fig.savefig(os.path.join(FIGDIR, outfile))
    plt.close(fig)
    print("written", os.path.join(FIGDIR, outfile))


def main():
    paper_rows = [
        ("wood(S)", "wood", "Blues", 630.0),
        ("intermediate(S)", "intermediate", "Greens", 400.0),
        ("char(S)", "char", "Oranges", 300.0),
        ("Ts", r"$T_s$ (K)", "inferno", None),
        ("tar", "tar", "Purples", None),
        ("syngas", "syngas", "BuGn", None),
    ]
    build(
        paper_rows,
        figsize=(5.42, 5.35),
        gridspec={"wspace": 0.06, "hspace": 0.10, "left": 0.085, "right": 0.875, "top": 0.95, "bottom": 0.075},
        outfile="fig_t_fields_series.pdf",
    )

    si_rows = [
        ("Tf", r"$T_f$ (K)", "inferno", None),
        ("rho", r"$\rho$ (kg m$^{-3}$)", "viridis", None),
        ("|u|", r"$|\mathbf{u}|$ (m s$^{-1}$)", "cividis", None),
    ]
    build(
        si_rows,
        figsize=(5.42, 2.75),
        gridspec={"wspace": 0.06, "hspace": 0.14, "left": 0.075, "right": 0.875, "top": 0.92, "bottom": 0.14},
        outfile="fig_s_fields_extra.pdf",
    )


if __name__ == "__main__":
    main()
