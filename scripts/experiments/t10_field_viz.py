"""Render T10 field maps from segmented-run checkpoints (no pyvista needed).

Usage (repo root, .venv python):
    python scripts/experiments/t10_field_viz.py

Reads npz checkpoints and writes PNGs under runs/t10_2026-12-01/viz/.
Temperature decoding follows the SI config Trange [250, 2300] K:
    T_K = 250 + 2050 * TF_S (same for TS_S).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("runs/t10_2026-12-01")
VIZ = ROOT / "viz"
VIZ.mkdir(parents=True, exist_ok=True)
DX = {"ext_dx08": 0.0008, "ext_dx10": 0.0010, "sep_dx10_dt125": 0.0010, "fine_dx05": 0.0005}
DT = {"ext_dx08": 0.0016, "ext_dx10": 0.0025, "sep_dx10_dt125": 0.00125, "fine_dx05": 0.000625}
T_REF, T_SCALE = 250.0, 2050.0


def load(case: str, step: int):
    p = ROOT / f"checkpoint_{case}" / f"step_{step:07d}.npz"
    z = np.load(p)
    dx = DX[case]
    nr, nz = z["rho"].shape
    r = np.arange(nr) * dx
    zv = np.arange(nz) * dx
    # fields are [r, z]; drawing axes are (z vertical, r horizontal)
    F = lambda key: np.asarray(z[key], dtype=float).T
    return {
        "t": float(z["t"]),
        "r": r, "z": zv, "extent": [0.0, nr * dx, 0.0, nz * dx],
        "TF": T_REF + T_SCALE * F("TF_S"),
        "TS": T_REF + T_SCALE * F("TS_S"),
        "solid": F("solid"),
        "wood": F("specie_wood_S"),
        "char": F("specie_char_S"),
        "inter": F("specie_intermediate_S"),
        "tar": F("specie_tar_S"),
        "ur": np.asarray(z["v"], dtype=float)[:, :, 0].T * dx / DT[case],
        "uz": np.asarray(z["v"], dtype=float)[:, :, 1].T * dx / DT[case],
    }


def panel(ax, data, key, title, cmap, lo=None, hi=None, unit=""):
    arr = data[key]
    if lo is None or hi is None:
        lo, hi = np.nanpercentile(arr, [1, 99])
    if hi - lo < 1e-12:
        hi = lo + 1e-9
    im = ax.imshow(arr, origin="lower", extent=data["extent"], aspect="auto",
                   cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_title(f"{title}\n{unit}", fontsize=10)
    ax.set_xlabel("r (m)")
    ax.set_ylabel("z (m)")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=8)
    cb.set_label(f"{lo:.3g}–{hi:.3g}", fontsize=8)
    return im


def figure(case: str, step: int, out: str):
    d = load(case, step)
    fig, axes = plt.subplots(2, 4, figsize=(19, 10), constrained_layout=True)
    fig.suptitle(f"T10 633 K — case {case}, t = {d['t']:.1f} s, DX = {DX[case]*1000:.1f} mm", fontsize=15)

    panel(axes[0, 0], d, "TF", "Gas temperature TF", "inferno", 300, 800, "K")
    panel(axes[0, 1], d, "TS", "Solid temperature TS", "inferno", 300, 800, "K")
    panel(axes[0, 2], d, "tar", "Tar (gas phase)", "viridis", unit="kg/m³")
    panel(axes[0, 3], d, "solid", "Solid volume fraction", "gray_r", 0, 1, "–")

    panel(axes[1, 0], d, "wood", "Wood (solid phase)", "YlGn", unit="kg/m³")
    panel(axes[1, 1], d, "inter", "Intermediate (solid)", "YlOrBr", unit="kg/m³")
    panel(axes[1, 2], d, "char", "Char (solid phase)", "Greys", unit="kg/m³")
    ax = axes[1, 3]
    im = panel(ax, d, "uz", "Axial velocity u_z", "RdBu_r", unit="m/s")
    # sparse velocity quiver to show flow shape
    rr, zz = np.meshgrid(d["r"][::10], d["z"][::12], indexing="ij")
    ax.quiver(rr, zz, d["ur"][::12, ::10], d["uz"][::12, ::10],
              color="k", scale_units="xy", scale=None, width=0.0015, alpha=0.5)

    for ax in axes.ravel():
        ax.set_xlim(0, d["extent"][1])
        ax.set_ylim(0, d["extent"][3])
    path = VIZ / out
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}  ({path.stat().st_size/1024:.0f} KiB), t={d['t']:.1f}s")


def comparison():
    a = load("ext_dx08", 250000)   # 399.1 s
    b = load("ext_dx10", 160000)   # 400.0 s
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), constrained_layout=True)
    fig.suptitle("T10 633 K — same-time grid comparison near t = 400 s (0.8 mm vs 1.0 mm)", fontsize=15)
    specs = [
        ("TF", "Gas temperature TF", "inferno", 300, 800, "K"),
        ("tar", "Tar (gas)", "viridis", 0, 0.56, "kg/m³"),
        ("solid", "Solid volume fraction", "gray_r", 0, 1, "–"),
        ("uz", "Axial velocity u_z", "RdBu_r", -0.006, 0.018, "m/s"),
    ]
    for row, (label, d) in enumerate((("0.8 mm, t=%.1f s" % a["t"], a), ("1.0 mm, t=%.1f s" % b["t"], b))):
        for col, (key, title, cmap, lo, hi, unit) in enumerate(specs):
            panel(axes[row, col], d, key, title, cmap, lo, hi, unit)
            axes[row, col].set_ylabel(label + " / z (m)")
    for ax in axes.ravel():
        ax.set_xlim(0, 0.053)
        ax.set_ylim(0, 0.3)
    path = VIZ / "t10_grid_comparison_t400.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}  ({path.stat().st_size/1024:.0f} KiB)")


def comparison3():
    cases = [
        ("ext_dx08", 250000, "0.8 mm / DT 1.6 ms"),
        ("ext_dx10", 160000, "1.0 mm / DT 2.5 ms"),
        ("sep_dx10_dt125", 320000, "1.0 mm / DT 1.25 ms"),
    ]
    data = [(title, load(case, step)) for case, step, title in cases]
    fig, axes = plt.subplots(3, 4, figsize=(19, 13), constrained_layout=True)
    fig.suptitle("T10 633 K — same-time spatial/temporal-step comparison near t = 400 s", fontsize=15)
    specs = [
        ("TF", "Gas temperature TF", "inferno", 300, 800, "K"),
        ("tar", "Tar (gas)", "viridis", 0, 0.56, "kg/m³"),
        ("solid", "Solid volume fraction", "gray_r", 0, 1, "–"),
        ("uz", "Axial velocity u_z", "RdBu_r", -0.006, 0.018, "m/s"),
    ]
    for row, (label, d) in enumerate(data):
        for col, (key, title, cmap, lo, hi, unit) in enumerate(specs):
            panel(axes[row, col], d, key, title, cmap, lo, hi, unit)
            axes[row, col].set_ylabel(f"{label}\nt={d['t']:.1f}s / z (m)", fontsize=9)
    for ax in axes.ravel():
        ax.set_xlim(0, 0.053)
        ax.set_ylim(0, 0.3)
    path = VIZ / "t10_space_time_comparison_t400.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}  ({path.stat().st_size/1024:.0f} KiB)")


def comparison4():
    cases = [
        ("fine_dx05", 640000, "0.5 mm / DT 0.625 ms"),
        ("ext_dx08", 250000, "0.8 mm / DT 1.6 ms"),
        ("ext_dx10", 160000, "1.0 mm / DT 2.5 ms"),
        ("sep_dx10_dt125", 320000, "1.0 mm / DT 1.25 ms"),
    ]
    data = [(title, load(case, step)) for case, step, title in cases]
    fig, axes = plt.subplots(4, 4, figsize=(19, 17), constrained_layout=True)
    fig.suptitle("T10 633 K — four-case field comparison near t = 400 s", fontsize=15)
    specs = [
        ("TF", "Gas temperature TF", "inferno", 300, 800, "K"),
        ("tar", "Tar (gas)", "viridis", 0, 0.56, "kg/m³"),
        ("solid", "Solid volume fraction", "gray_r", 0, 1, "–"),
        ("uz", "Axial velocity u_z", "RdBu_r", -0.006, 0.018, "m/s"),
    ]
    for row, (label, d) in enumerate(data):
        for col, (key, title, cmap, lo, hi, unit) in enumerate(specs):
            panel(axes[row, col], d, key, title, cmap, lo, hi, unit)
            axes[row, col].set_ylabel(label + "  t=" + format(d["t"], ".1f") + "s", fontsize=9)
    for ax in axes.ravel():
        ax.set_xlim(0, 0.053)
        ax.set_ylim(0, 0.3)
    path = VIZ / "t10_four_cases_t400.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}  ({path.stat().st_size/1024:.0f} KiB)")


if __name__ == "__main__":
    figure("ext_dx08", 250000, "t10_fields_0p8mm_t400.png")     # ~400 s, tar peak window
    figure("ext_dx10", 1200000, "t10_fields_1mm_t3000.png")     # ~3000 s, final
    comparison()
    comparison3()
    comparison4()
