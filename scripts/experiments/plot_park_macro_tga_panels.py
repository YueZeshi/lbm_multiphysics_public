"""Plot the park3 ax macro-TGA comparison with OF ax only (no OF 3D).

The user asked for a version without the OF 3D legs (those results are known to be
wrong).  Everything else mirrors scripts/experiments/compare_park_macro_tga_scan.py
so the LBM / OF ax / experiment / digitised Fig.3 curves stay identical.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "scripts" / "experiments"))
import compare_park_macro_tga_scan as C  # noqa: E402, N812

STYLE = {
    "fig3": {"color": "black", "linestyle": "-", "linewidth": 1.8},
    "ofax": {"color": "tab:orange", "linestyle": "--", "linewidth": 1.4},
    "lbm": {"color": "tab:blue", "linestyle": "-", "linewidth": 2.4},
    "exp": {"color": "black", "linestyle": "-", "linewidth": 1.6},
}


def _shade(axis, curve, already, label):
    if curve.plateau_start is None or curve.plateau_start >= curve.t_end - 1e-9:
        return already
    axis.axvspan(
        curve.plateau_start,
        curve.t_end,
        color="gold",
        alpha=0.12,
        linewidth=0,
        label=None if already else label,
    )
    return True


def _short(path: Path) -> str:
    try:
        return str(path.relative_to(C.ROOT))
    except ValueError:
        return str(path)


def make_figure(level: int, sampling: Path, out_dir: Path) -> Path:
    lbm = C.LbmLeg(sampling, "explicit")
    fig3_center = C.fig3_curve(level, "center")
    fig3_surface = C.fig3_curve(level, "surface")
    ofax_center = C.of_probe_curve(level, "ofax", "center")
    ofax_surface = C.of_probe_curve(level, "ofax", "surface")
    ofax_conv = C.of_conversion_curve(level, "ofax")
    exp_conv = C.experiment_conversion_curve(level)

    fig, axes = plt.subplots(3, 1, figsize=(10.0, 12.0), constrained_layout=True)

    axes[0].set_title(f"Centre temperature - {level} K furnace")
    axes[0].plot(fig3_center.t, fig3_center.y, label=fig3_center.label, **STYLE["fig3"])
    axes[0].plot(ofax_center.t, ofax_center.y, label="OpenFOAM ax centre", **STYLE["ofax"])
    shaded = _shade(axes[0], ofax_center, False, "OF probe tail filled (frozen)")
    axes[0].plot(lbm.center.t, lbm.center.y, label="LBM TS centre", **STYLE["lbm"])

    axes[1].set_title(f"Surface temperature - {level} K furnace")
    axes[1].plot(fig3_surface.t, fig3_surface.y, label=fig3_surface.label, **STYLE["fig3"])
    axes[1].plot(ofax_surface.t, ofax_surface.y, label="OpenFOAM ax surface", **STYLE["ofax"])
    shaded = _shade(axes[1], ofax_surface, shaded, "OF probe tail filled (frozen)")
    axes[1].plot(lbm.surface.t, lbm.surface.y, label="LBM TS surface", **STYLE["lbm"])

    axes[2].set_title(f"Conversion X = 1 - m/m0 - {level} K furnace")
    axes[2].plot(exp_conv.t, exp_conv.y, label=exp_conv.label, **STYLE["exp"])
    axes[2].plot(ofax_conv.t, ofax_conv.y, label="OpenFOAM ax", **STYLE["ofax"])
    axes[2].plot(lbm.conversion.t, lbm.conversion.y, label="LBM conversion", **STYLE["lbm"])
    axes[2].axvline(lbm.t_end, color="tab:blue", linestyle=":", linewidth=1.0)

    x_max = max(fig3_center.t_end, fig3_surface.t_end, ofax_center.t_end, ofax_surface.t_end,
                exp_conv.t_end, lbm.t_end)
    for axis in axes:
        axis.set_xlim(0.0, x_max)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("T [K]")
    axes[1].set_ylabel("T [K]")
    axes[2].set_ylabel("X [%]")
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylim(-2.0, 105.0)
    for axis in axes[:2]:
        low, high = axis.get_ylim()
        axis.set_ylim(low - 5.0, high + 15.0)

    axes[2].text(
        0.01,
        0.04,
        f"LBM leg: {_short(lbm.sampling)} | {lbm.t_end:.0f} s | {lbm.rows} samples",
        transform=axes[2].transAxes,
        fontsize=8.0,
        color="tab:blue",
        va="bottom",
    )
    axes[2].text(
        0.01,
        0.99,
        "OpenFOAM 3D legs are omitted: those results are known to be wrong (user 2026-10-25).\n"
        "gold band = OpenFOAM probe tail is a filled constant (frozen), not new data\n"
        "OpenFOAM 879 K leg runs to t=500 s only; 600 s rows are the frozen tail value",
        transform=axes[2].transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        color="0.35",
    )
    for axis in axes:
        axis.legend(loc="upper left" if axis is not axes[2] else "lower right",
                    fontsize=8.0, framealpha=0.85)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"park_macro_tga_lbm_ofax_T{level}K.png"
    fig.savefig(png, dpi=160)
    fig.savefig(out_dir / f"park_macro_tga_lbm_ofax_T{level}K.pdf")
    plt.close(fig)
    return png


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=int, default=879)
    parser.add_argument("--lbm-dir", required=True, help="sampling directory of the LBM leg")
    parser.add_argument("--out-dir", default="_tmp/figs_lbm_ofax")
    args = parser.parse_args(argv)
    sampling = Path(args.lbm_dir)
    if not sampling.is_absolute():
        sampling = C.ROOT / sampling
    png = make_figure(args.temperature, sampling, Path(args.out_dir))
    print(f"figure: {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
