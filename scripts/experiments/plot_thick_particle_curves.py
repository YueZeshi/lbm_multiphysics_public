"""Role: plot thick-particle (park6) temperature / conversion curves from run CSVs.

Callers: manual only -- `.venv/Scripts/python.exe scripts/experiments/plot_thick_particle_curves.py`.
Reads `runs/` artefacts, writes PNGs under
`tests/docs/experiments/park6_3d_2026-11-01/figures/`.  Nothing here is imported by tests.

Figure 1 `thick_particle_six_150s.png`: six wall temperatures x {surface, centre, conversion}
and the three 3D-ax gaps, 0-150 s.  Figure 2 `thick_particle_long_300s.png`: the 783/879 K
300 s legs.  Conventions: 3D solid, ax dashed, one colour per wall temperature; the gap is
`3D - ax` interpolated onto the 3D time grid.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = ROOT / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01" / "figures"

TEMPS = [633, 688, 736, 783, 831, 879]
COLOURS = plt.get_cmap("viridis")(np.linspace(0.05, 0.90, len(TEMPS)))

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.30,
    "font.size": 9,
})


def _find(run_dir, name):
    hits = sorted(Path(run_dir).rglob(name))
    if not hits:
        raise FileNotFoundError("{} not under {}".format(name, run_dir))
    return hits[0]


def _read(path):
    # line 1 = "#,<banner>", line 2 = "t (s),<name>", data from line 3
    return np.genfromtxt(path, delimiter=",", skip_header=2)


def series(run_dir, which):
    """Return (t, y) for one quantity of one leg."""
    if which == "surface":
        d = _read(_find(run_dir, "TS_surface_point.csv"))
        return d[:, 0], d[:, 1]
    if which == "centre":
        d = _read(_find(run_dir, "TS_center_point.csv"))
        return d[:, 0], d[:, 1]
    if which == "conversion":
        d = _read(_find(run_dir, "wood_S_global_integral.csv"))
        return d[:, 0], 100.0 * (1.0 - d[:, 1] / d[0, 1])
    raise ValueError(which)


def legs(T):
    ax = RUNS / "park6_six" / "T{}_ax150".format(T)
    if T == 879:
        three_d = RUNS / "park6_long" / "T879_3d300"
    else:
        three_d = RUNS / "park6_six" / "T{}_3d150".format(T)
    return ax, three_d


def _clip(t, y, tmax):
    m = t <= tmax + 1e-9
    return t[m], y[m]


def _on_grid(t, y, grid):
    return np.interp(grid, t, y)


def fig_six():
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.2))
    ax_s, ax_c, ax_x = axes[0]
    ax_ds, ax_dc, ax_dx = axes[1]
    panels = {"surface": ax_s, "centre": ax_c, "conversion": ax_x}
    dpanels = {"surface": ax_ds, "centre": ax_dc, "conversion": ax_dx}
    for T, colour in zip(TEMPS, COLOURS):
        ax_dir, d_dir = legs(T)
        for which in ("surface", "centre", "conversion"):
            ta, ya = _clip(*series(ax_dir, which), 150.0)
            td, yd = _clip(*series(d_dir, which), 150.0)
            ax = panels[which]
            ax.plot(td, yd, color=colour, lw=1.9, label="{} K".format(T))
            ax.plot(ta, ya, color=colour, lw=1.4, ls="--", alpha=0.85)
            dpanels[which].plot(td, yd - _on_grid(ta, ya, td), color=colour, lw=1.6)
    for ax, title, ylab in (
        (ax_s, "\u56fa\u76f8\u8868\u9762\u6e29\u5ea6", "TS_surface [K]"),
        (ax_c, "\u56fa\u76f8\u7403\u5fc3\u6e29\u5ea6", "TS_center [K]"),
        (ax_x, "\u8f6c\u5316\u7387 X = 1 - m/m0", "X [%]"),
        (ax_ds, "\u8868\u9762\u6e29\u5dee 3D - ax", "dTS_surface [K]"),
        (ax_dc, "\u7403\u5fc3\u6e29\u5dee 3D - ax", "dTS_center [K]"),
        (ax_dx, "\u8f6c\u5316\u7387\u5dee 3D - ax", "dX [pp]"),
    ):
        ax.set_title(title)
        ax.set_xlabel("t [s]")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, 150)
    for ax in (ax_s, ax_c, ax_x):
        ax.legend(ncol=2, fontsize=7.5, loc="upper left", framealpha=0.85)
    ax_x.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.0f"))
    ax_ds.axhline(0.0, color="k", lw=0.6)
    ax_dc.axhline(0.0, color="k", lw=0.6)
    ax_dx.axhline(0.0, color="k", lw=0.6)
    ax_s.text(0.99, 0.02, "\u5b9e\u7ebf 3D\uff0c\u865a\u7ebf ax",
              transform=ax_s.transAxes, ha="right", va="bottom",
              fontsize=7.5, alpha=0.75)
    fig.suptitle("\u70ed\u539a\u9897\u7c92 park6\uff1a\u516d\u58c1\u6e29 \u00d7 150 s"
                 "\uff08R=12.7 mm\uff0cDX=1 mm\uff0cDT=2.5 ms\uff09", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = OUT / "thick_particle_six_150s.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_long():
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.2))
    ax_s, ax_c, ax_x = axes[0]
    ax_ds, ax_dc, ax_dx = axes[1]
    panels = {"surface": ax_s, "centre": ax_c, "conversion": ax_x}
    dpanels = {"surface": ax_ds, "centre": ax_dc, "conversion": ax_dx}
    for T, colour in ((783, COLOURS[3]), (879, COLOURS[5])):
        ax_dir = RUNS / "park6_long" / "T{}_ax300".format(T)
        d_dir = RUNS / "park6_long" / "T{}_3d300".format(T)
        for which in ("surface", "centre", "conversion"):
            ta, ya = series(ax_dir, which)
            td, yd = series(d_dir, which)
            ax = panels[which]
            ax.plot(td, yd, color=colour, lw=2.0, label="{} K 3D".format(T))
            ax.plot(ta, ya, color=colour, lw=1.5, ls="--", label="{} K ax".format(T))
            dpanels[which].plot(td, yd - _on_grid(ta, ya, td), color=colour, lw=1.7)
    for ax, title, ylab in (
        (ax_s, "\u56fa\u76f8\u8868\u9762\u6e29\u5ea6", "TS_surface [K]"),
        (ax_c, "\u56fa\u76f8\u7403\u5fc3\u6e29\u5ea6", "TS_center [K]"),
        (ax_x, "\u8f6c\u5316\u7387 X = 1 - m/m0", "X [%]"),
        (ax_ds, "\u8868\u9762\u6e29\u5dee 3D - ax", "dTS_surface [K]"),
        (ax_dc, "\u7403\u5fc3\u6e29\u5dee 3D - ax", "dTS_center [K]"),
        (ax_dx, "\u8f6c\u5316\u7387\u5dee 3D - ax", "dX [pp]"),
    ):
        ax.set_title(title)
        ax.set_xlabel("t [s]")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, 300)
    for ax in (ax_s, ax_c):
        ax.axvline(150.0, color="grey", ls=":", lw=1.0)
    ax_s.text(152.0, 320.0, "150 s", fontsize=7.5, color="grey")
    ax_s.legend(fontsize=7.5, loc="lower right", ncol=2, framealpha=0.85)
    ax_x.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.0f"))
    ax_x.set_ylim(0, 100)
    for ax in (ax_ds, ax_dc, ax_dx):
        ax.axhline(0.0, color="k", lw=0.6)
    ax_dc.text(0.02, 0.04, "\u5708 = \u6e29\u5dee\u8fc7\u96f6\uff08\u65b9\u5411\u7ffb\u8f6c\uff09",
               transform=ax_dc.transAxes, fontsize=7.0, color="0.35")
    fig.suptitle("\u70ed\u539a\u9897\u7c92 park6\uff1a300 s \u957f\u7a0b\uff08783 / 879 K\uff09", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = OUT / "thick_particle_long_300s.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (fig_six(), fig_long()):
        print("wrote {} ({:.0f} KiB)".format(path, os.path.getsize(path) / 1024.0))


if __name__ == "__main__":
    main()
