"""Role: Render the six-temperature 150 s lbm3D-vs-ax figure from archived sampling.

Callers: the evidence bundle in ``tests/docs/experiments/park6_3d_2026-11-01/``
(§7.5); invoked by ``finalize_park6_150s.py`` and by hand. Reads legs through the
helpers of ``compare_3d_vs_ax_park6.py`` so the NUL-tolerant CSV reader and the
``T{T}`` directory convention are shared with the tables (R13/R62).

Three panels (conversion, surface solid temperature, centre solid temperature),
one curve per temperature: ax is a thin solid line, lbm3D a thick dashed line,
both coloured by the leg temperature. Labels stay ASCII because the figure is
committed and DejaVu Sans has no CJK glyphs. The script exits 1 when no
temperature produced an overlapping leg pair, so a blank figure can never be
mistaken for agreement.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: the evidence dir is checked into git

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compare_3d_vs_ax_park6 as cmp  # noqa: E402

TEMPS = (633, 688, 736, 783, 831, 879)
DEFAULT_EVID = ROOT / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01"

# (key in the leg dict, axis label, multiplier)
SERIES = (
    ("X", "conversion X [%]", 100.0),
    ("TS_surface", "solid surface T [K]", 1.0),
    ("TS_center", "solid centre T [K]", 1.0),
)


def series_of(leg: dict[str, np.ndarray], key: str) -> np.ndarray:
    """Return the requested series (``X`` is derived from the solid inventory)."""
    if key == "X":
        return cmp.conversion(leg)
    return leg[key]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--d3-root", type=Path, required=True, help="3D run/archive root")
    p.add_argument("--d3-tag", default="3d", help="3D directory suffix (default: 3d)")
    p.add_argument("--ax-root", type=Path, action="append", required=True,
                   help="ax root (repeatable; first root wins per temperature)")
    p.add_argument("--temps", default=",".join(str(t) for t in TEMPS),
                   help="comma separated temperatures (default: all six)")
    p.add_argument("--end", type=float, default=150.0, help="common window [s]")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_EVID)
    p.add_argument("--name", default="park6_3d_vs_ax_150s_curves.png")
    p.add_argument("--collapse-name", default="park6_3d_vs_ax_150s_collapse.png")
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    temps = [int(item) for item in args.temps.replace(" ", "").split(",") if item]
    cmap = plt.get_cmap("inferno")
    colors = {t: cmap(0.15 + 0.7 * i / max(1, len(temps) - 1)) for i, t in enumerate(temps)}

    fig, axes = plt.subplots(1, len(SERIES), figsize=(16.0, 4.6), layout="constrained")
    plotted = 0
    legs: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for temp in temps:
        try:
            ax_dir, ax_leg = cmp.pick_ax_leg(list(args.ax_root), temp)
        except FileNotFoundError:
            print(f"T{temp}: no ax leg under {[str(r) for r in args.ax_root]}")
            continue
        d3_dir = cmp.find_dir(args.d3_root, temp, args.d3_tag)
        if not d3_dir.is_dir():
            print(f"T{temp}: no 3D leg at {d3_dir}")
            continue
        d3_leg = cmp.load_leg(d3_dir)
        if "t" not in ax_leg or "t" not in d3_leg:
            print(f"T{temp}: leg without a time column (ax={ax_dir}, d3={d3_dir})")
            continue
        ax_leg = cmp.truncate(ax_leg, args.end)
        d3_leg = cmp.truncate(d3_leg, args.end)
        legs[temp] = (ax_leg, d3_leg)
        for axis, (key, label, mult) in zip(axes, SERIES):
            axis.plot(ax_leg["t"], mult * series_of(ax_leg, key), color=colors[temp],
                      lw=1.4, ls="-")
            axis.plot(d3_leg["t"], mult * series_of(d3_leg, key), color=colors[temp],
                      lw=1.9, ls="--")
            axis.set_xlabel("t [s]")
            axis.set_ylabel(label)
            axis.grid(alpha=0.25)
        plotted += 1

    if plotted == 0:
        print("no overlapping leg pair -> refusing to draw an empty figure")
        return 1

    style_handles = [
        plt.Line2D([], [], color="0.25", lw=1.4, ls="-", label="ax (2D axisym)"),
        plt.Line2D([], [], color="0.25", lw=1.9, ls="--", label="lbm3D (3D box)"),
    ]
    axes[0].legend(handles=style_handles, loc="upper left", fontsize=9, frameon=False)
    axes[0].set_title("mass conversion X")
    axes[1].set_title("solid surface temperature")
    axes[2].set_title("solid centre temperature")
    sm = plt.cm.ScalarMappable(
        cmap=plt.get_cmap("inferno"), norm=plt.Normalize(min(temps), max(temps))
    )
    cbar = fig.colorbar(sm, ax=list(axes), shrink=0.9, pad=0.01)
    cbar.set_label("wall / ambient temperature [K]")
    fig.suptitle(
        f"park6 six-temperature {args.end:g} s window: lbm3D vs ax "
        "(darcy=1e7, polynomial-kappa book)"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / args.name
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)
    print(f"wrote {out} ({plotted}/{len(temps)} temperatures)")

    # collapse figure: conversion against the temperature history instead of time
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.0, 4.6), layout="constrained")
    for temp, (ax_leg, d3_leg) in legs.items():
        for axis, probe in zip(axes2, ("TS_center", "TS_surface")):
            if probe not in ax_leg or probe not in d3_leg:
                continue
            axis.plot(ax_leg[probe], 100.0 * cmp.conversion(ax_leg),
                      color=colors[temp], lw=1.4, ls="-")
            axis.plot(d3_leg[probe], 100.0 * cmp.conversion(d3_leg),
                      color=colors[temp], lw=1.9, ls="--")
            axis.set_xlabel(f"{probe} [K]")
            axis.set_ylabel("conversion X [%]")
            axis.grid(alpha=0.25)
    axes2[0].set_title("X vs solid centre T (collapse => same kinetics)")
    axes2[1].set_title("X vs solid surface T")
    style2 = [
        plt.Line2D([], [], color="0.25", lw=1.4, ls="-", label="ax (2D axisym)"),
        plt.Line2D([], [], color="0.25", lw=1.9, ls="--", label="lbm3D (3D box)"),
    ]
    axes2[0].legend(handles=style2, loc="upper left", fontsize=9, frameon=False)
    cbar2 = fig2.colorbar(sm, ax=list(axes2), shrink=0.9, pad=0.01)
    cbar2.set_label("wall / ambient temperature [K]")
    fig2.suptitle(
        f"park6 six-temperature {args.end:g} s: conversion vs temperature history"
    )
    out2 = args.out_dir / args.collapse_name
    fig2.savefig(out2, dpi=args.dpi)
    plt.close(fig2)
    print(f"wrote {out2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
