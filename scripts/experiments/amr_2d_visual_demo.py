#!/usr/bin/env python3
"""Reproducible fixed-grid AMR demo: grid partition + field evolution figures.

Role:
    Run one static two-level D2Q9/AB/BGK case with a localised density pulse
    crossing two refined patches, and write PNG figures plus a JSON reading
    under tests/docs/experiments/fixed_grid_amr_2d_demo_2026-12-06/.
Callers:
    Human operators via
    ``.venv/Scripts/python.exe scripts/experiments/amr_2d_visual_demo.py``.

The pulse is a smooth, small-amplitude acoustic perturbation on a uniform
flow. It is NOT a validated physics benchmark: the figures show the mesh
partition and whether the coarse/fine interface introduces visible artefacts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False)

from LBM.amr import FixedAMR2D, RefinementRegion  # noqa: E402
from LBM.amr._fixed_2d import _read_scalar, _read_vector  # noqa: E402
from LBM.util.flag import BC_FLOW  # noqa: E402

OUT = ROOT / "tests" / "docs" / "experiments" / "fixed_grid_amr_2d_demo_2026-12-06"
OUT.mkdir(parents=True, exist_ok=True)

DX = DT = 1.0e-3
X, Y = 0.04, 0.02
R, HALO = 2, 1
NU_PHYSICAL = 1.0e-5
U0 = 0.03
REGIONS = (
    RefinementRegion(7, 17, 4, 12),
    RefinementRegion(25, 34, 5, 13),
)
SNAPSHOTS = (0, 12, 24, 36, 48)
FINAL = SNAPSHOTS[-1]

# The continuous field is parameterised in coarse cell-index coordinates:
# coarse cell centres sit at integer indices.
BUMP_CENTRE = (9.0, 10.0)
BUMP_SIGMA = 2.0
BUMP_AMPLITUDE = 0.02


def initial_field(gi: np.ndarray, gj: np.ndarray):
    g2 = ((gi - BUMP_CENTRE[0]) ** 2 + (gj - BUMP_CENTRE[1]) ** 2) / (2.0 * BUMP_SIGMA ** 2)
    rho = 1.0 + BUMP_AMPLITUDE * np.exp(-g2)
    return rho, np.full_like(rho, U0), np.zeros_like(rho)


def coarse_view(amr):
    rho = _read_scalar(amr.coarse.rho)
    v = _read_vector(amr.coarse.v)
    return rho, np.hypot(v[..., 0], v[..., 1])


def fine_view(amr, index: int):
    lv = amr.levels[index]
    h = amr.halo
    sl = (slice(h, h + lv["active_nx"]), slice(h, h + lv["active_ny"]))
    rho = _read_scalar(lv["solver"].rho)[sl]
    v = _read_vector(lv["solver"].v)[sl]
    return rho, np.hypot(v[..., 0], v[..., 1])


def draw_patches(ax, amr, edgecolor="#d62728"):
    for reg in amr.regions:
        ax.add_patch(Rectangle(
            (reg.i0 * amr.coarse.dx, reg.j0 * amr.coarse.dx),
            (reg.i1 - reg.i0) * amr.coarse.dx,
            (reg.j1 - reg.j0) * amr.coarse.dx,
            fill=False, edgecolor=edgecolor, linewidth=1.6,
        ))


def plot_grid(amr):
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=150)
    dx = amr.coarse.dx
    nx, ny = int(amr.coarse.nx), int(amr.coarse.ny)
    for i in range(nx + 1):
        ax.axvline(i * dx, color="#b8bec6", lw=0.45, zorder=1)
    for j in range(ny + 1):
        ax.axhline(j * dx, color="#b8bec6", lw=0.45, zorder=1)
    for idx, lv in enumerate(amr.levels):
        reg = lv["region"]
        x0, y0 = reg.i0 * dx, reg.j0 * dx
        w, h = (reg.i1 - reg.i0) * dx, (reg.j1 - reg.j0) * dx
        ax.add_patch(Rectangle(
            (x0, y0), w, h,
            facecolor="#cfe6ff", edgecolor="#1f77b4", linewidth=2.2,
            alpha=0.55, zorder=2,
        ))
        # Fine cells inside the patch (r per coarse cell).
        for a in range(1, lv["active_nx"]):
            ax.axvline(x0 + a * dx / amr.r, color="#4c8fc7", lw=0.35, zorder=3)
        for b in range(1, lv["active_ny"]):
            ax.axhline(y0 + b * dx / amr.r, color="#4c8fc7", lw=0.35, zorder=3)
        # Halo ring (one fine cell wide): ghost layer, not integrated mass.
        hg = amr.halo * dx / amr.r
        ax.add_patch(Rectangle(
            (x0 - hg, y0 - hg), w + 2 * hg, h + 2 * hg,
            fill=False, edgecolor="#ff7f0e", linewidth=1.4,
            linestyle="--", zorder=4,
        ))
        ax.text(x0 + w / 2, y0 + h / 2, f"fine patch {idx}\nr={amr.r}",
                ha="center", va="center", fontsize=9, color="#12395c", zorder=5)
    ax.set_xlim(-0.002, X + 0.002)
    ax.set_ylim(-0.002, Y + 0.002)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(
        f"Fixed-grid AMR mesh: {nx}x{ny} coarse cells, r={amr.r}, halo={amr.halo}\n"
        f"dx_L0={dx:g} m, dx_L1={dx / amr.r:g} m; dt_L0={amr.coarse.dt:g} s, "
        f"dt_L1={amr.coarse.dt / amr.r:g} s"
    )
    ax.legend(handles=[
        Patch(facecolor="#cfe6ff", edgecolor="#1f77b4", label="fine active cells"),
        Patch(facecolor="none", edgecolor="#ff7f0e", linestyle="--", label="Dirichlet halo"),
    ], loc="upper right", fontsize=8)
    fig.tight_layout()
    path = OUT / "grid_layout.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_density(amr, snapshots):
    coarse_rho = [s[0] for s in snapshots]
    fine0_rho = [s[1] for s in snapshots]
    vmax = max(
        max(float(np.max(np.abs(r - 1.0))) for r in coarse_rho),
        max(float(np.max(np.abs(r - 1.0))) for r in fine0_rho),
    )
    vmax = max(vmax, 1e-6)
    fig, axes = plt.subplots(2, len(SNAPSHOTS), figsize=(16, 6.2), dpi=150)
    for col, (step, rc, rf) in enumerate(zip(SNAPSHOTS, coarse_rho, fine0_rho)):
        ax = axes[0, col]
        im = ax.imshow(
            (rc - 1.0).T, origin="lower", extent=(0, X, 0, Y),
            cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal",
        )
        draw_patches(ax, amr)
        ax.set_title(f"t={step * amr.coarse.dt:.3f} s (coarse view)", fontsize=9)
        ax.set_xlabel("x [m]", fontsize=8)
        ax.set_ylabel("y [m]", fontsize=8)
        ax.tick_params(labelsize=7)

        reg = amr.regions[0]
        ax = axes[1, col]
        ax.imshow(
            (rf - 1.0).T, origin="lower",
            extent=(reg.i0 * amr.coarse.dx, reg.i1 * amr.coarse.dx,
                    reg.j0 * amr.coarse.dx, reg.j1 * amr.coarse.dx),
            cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal",
        )
        ax.set_title("fine patch 0 (active cells)", fontsize=9)
        ax.set_xlabel("x [m]", fontsize=8)
        ax.set_ylabel("y [m]", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(r"Density perturbation $\rho - 1$ (initial Gaussian acoustic pulse)",
                 fontsize=11, y=0.96)
    fig.subplots_adjust(left=0.045, right=0.88, top=0.88, bottom=0.10,
                        wspace=0.18, hspace=0.30)
    cax = fig.add_axes([0.90, 0.13, 0.012, 0.70])
    fig.colorbar(im, cax=cax)
    path = OUT / "density_evolution.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_speed(amr, rc, rf):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    vmax = max(float(np.max(rc)), float(np.max(rf)))
    ax = axes[0]
    ax.imshow(rc.T, origin="lower", extent=(0, X, 0, Y),
              cmap="viridis", vmin=0, vmax=vmax, aspect="equal")
    draw_patches(ax, amr)
    ax.set_title(f"coarse |u| at t={FINAL * amr.coarse.dt:.3f} s")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    reg = amr.regions[0]
    ax = axes[1]
    ax.imshow(rf.T, origin="lower",
              extent=(reg.i0 * amr.coarse.dx, reg.i1 * amr.coarse.dx,
                      reg.j0 * amr.coarse.dx, reg.j1 * amr.coarse.dx),
              cmap="viridis", vmin=0, vmax=vmax, aspect="equal")
    ax.set_title("fine patch 0 |u| (active cells)")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    fig.subplots_adjust(left=0.06, right=0.86, top=0.88, bottom=0.13, wspace=0.24)
    cax = fig.add_axes([0.89, 0.15, 0.012, 0.70])
    fig.colorbar(ax.images[0], cax=cax)
    path = OUT / "speed_final.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    amr = FixedAMR2D(
        X=X, Y=Y, dx=DX, dt=DT, regions=REGIONS, r=R, halo=HALO,
        bcs=(BC_FLOW.periodic,) * 4, viscosity=NU_PHYSICAL,
    )
    amr.init_simulation()
    amr.set_equilibrium(initial_field)
    m0 = amr.mass()

    snapshots = []
    history = []
    for step in range(FINAL + 1):
        if step in SNAPSHOTS:
            rc_rho, rc_speed = coarse_view(amr)
            rf_rho, rf_speed = fine_view(amr, 0)
            snapshots.append((rc_rho, rf_rho))
            history.append({
                "step": step,
                "time_s": step * amr.coarse.dt,
                "mass": m0,  # replaced below
                "mass_over_m0": amr.mass() / m0,
                "coarse_rho_min": float(np.min(rc_rho)),
                "coarse_rho_max": float(np.max(rc_rho)),
                "fine_rho_min": float(np.min(rf_rho)),
                "fine_rho_max": float(np.max(rf_rho)),
                "all_finite": bool(np.all(np.isfinite(rc_rho)) and np.all(np.isfinite(rf_rho))),
            })
        if step < FINAL:
            amr.step(1)
    for row in history:
        row["mass"] = m0 * row["mass_over_m0"]

    paths = [
        plot_grid(amr),
        plot_density(amr, snapshots),
        plot_speed(amr, coarse_view(amr)[1], fine_view(amr, 0)[1]),
    ]
    report = {
        "case": "static two-level D2Q9/AB/BGK acoustic pulse, fixed patches",
        "grid": {"nx": int(amr.coarse.nx), "ny": int(amr.coarse.ny),
                 "r": amr.r, "halo": amr.halo, "dx_L0": DX, "dx_L1": DX / amr.r,
                 "regions": [list(vars(v).values()) for v in REGIONS]},
        "initial_condition": {"rho_amplitude": BUMP_AMPLITUDE,
                              "sigma_coarse_cells": BUMP_SIGMA,
                              "centre_coarse_cells": list(BUMP_CENTRE),
                              "u0": U0, "nu_physical": NU_PHYSICAL},
        "m0": m0,
        "snapshots": history,
        "figures": [p.name for p in paths],
        "note": "Qualitative interface visualisation, not a validated benchmark.",
    }
    (OUT / "readings.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"mass m0={m0:.8e} m_final/m0={history[-1]['mass_over_m0']:.9f}")
    print(f"finite all snapshots: {all(h['all_finite'] for h in history)}")
    for p in paths:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
