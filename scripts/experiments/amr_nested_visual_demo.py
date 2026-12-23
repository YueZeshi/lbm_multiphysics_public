"""Visualize a static three-level 2D AMR tree and its density field.

Role:
    Small self-contained demonstration of ``NestedAMR2D``: three fixed levels,
    r=2, one coarse patch containing one finer patch. Writes a grid-layout
    figure, a density montage and a JSON readings file. Not a gate.
Callers:
    Run manually with the repository virtualenv.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import taichi as ti

from LBM.amr import NestedAMR2D, RefinementRegion
from LBM.amr._fixed_2d import _read_scalar

OUT = Path("tests/docs/experiments/nested_grid_amr_2d_2026-12-06")


def gaussian(gi, gj):
    """Gaussian pulse in ROOT coarse-cell index coordinates (not metres)."""
    r2 = (gi - 20.0) ** 2 + (gj - 10.0) ** 2
    rho = 1.0 + 0.02 * np.exp(-r2 / (2 * (4.0 ** 2)))
    return rho, np.zeros_like(rho), np.zeros_like(rho)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ti.init(arch=ti.cpu, cpu_max_num_threads=1)
    inner = RefinementRegion(4, 36, 4, 20)
    outer = RefinementRegion(10, 30, 4, 16, children=(inner,))
    amr = NestedAMR2D(0.04, 0.02, 0.001, 0.001, (outer,), r=2, halo=1)
    amr.init_simulation()
    amr.set_equilibrium(gaussian)
    m0 = amr.mass()
    for _ in range(30):
        amr.step()
    m1 = amr.mass()

    levels = list(amr._levels())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    for lv, color in zip(levels, colors):
        # origin_* is in root coarse-cell index units; convert to metres.
        x0 = (lv.origin_x - 0.5) * 0.001
        y0 = (lv.origin_y - 0.5) * 0.001
        w = int(lv.solver.nx) * lv.dx
        h = int(lv.solver.ny) * lv.dx
        ax.add_patch(plt.Rectangle((x0, y0), w, h, fill=False,
                                   lw=2, edgecolor=color,
                                   label=f"L{lv.depth}  dx={lv.dx*1000:.2f} mm"))
        if lv.parent is not None:
            ax.add_patch(plt.Rectangle(
                ((lv.origin_x + lv.halo - 0.5) * 0.001,
                 (lv.origin_y + lv.halo - 0.5) * 0.001),
                lv.active_nx * lv.dx, lv.active_ny * lv.dx,
                fill=True, alpha=0.12, color=color))
    ax.set_xlim(0, 0.04)
    ax.set_ylim(0, 0.02)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Fixed three-level AMR: nested patches")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    fig.tight_layout()
    fig.savefig(OUT / "grid_layout.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, lv, color in zip(axes, levels, colors):
        rho = _read_scalar(lv.solver.rho)
        im = ax.imshow(rho.T, origin="lower", cmap="viridis")
        ax.set_title(f"L{lv.depth}: {rho.shape[0]}x{rho.shape[1]} cells")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle(f"Density after 30 coarse steps (m/m0-1={abs(m1/m0-1):.2e})")
    fig.savefig(OUT / "density_nested.png", dpi=160)
    plt.close(fig)

    readings = {
        "case": "40x20 coarse, r=2, nested patch(10:30,4:16)->(4:36,4:20), "
                "Gaussian pulse, 30 coarse steps",
        "levels": [{"depth": lv.depth, "nx": int(lv.solver.nx),
                    "ny": int(lv.solver.ny), "dx_mm": lv.dx * 1000,
                    "cells": int(lv.solver.nx) * int(lv.solver.ny)}
                   for lv in levels],
        "mass_initial": m0,
        "mass_final": m1,
        "relative_mass_drift": (m1 - m0) / m0,
        "finite": all(np.isfinite(_read_scalar(lv.solver.rho)).all() for lv in levels),
        "elapsed_steps": amr._steps,
        "notes": "readings from CPU single-thread Taichi 1.7.4",
    }
    (OUT / "readings.json").write_text(json.dumps(readings, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps(readings, indent=2))
    assert math.isfinite(readings["relative_mass_drift"])


if __name__ == "__main__":
    main()
