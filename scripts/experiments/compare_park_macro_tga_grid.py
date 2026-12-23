"""Coarse vs fine grid comparison for the 879 K park3 macro-TGA leg.

Plots centre temperature, surface temperature and conversion for the coarse
(dx = 1 mm) and fine (dx = 0.5 mm) LBM legs on top of the experiment and the
OpenFOAM ax reference, and prints the endpoint metrics side by side.

Both legs keep ``dt / dx^2`` fixed (tau unchanged), so this isolates the spatial
discretisation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
import compare_park_macro_tga_scan as C  # noqa: E402, N812


def _curve(level: int, source: str):
    return C.fig3_curve(level, source) if source.startswith("fig3") else None


def _metrics(sampling: Path, level: int) -> dict[str, float]:
    leg = C.LbmLeg(sampling, "explicit")
    m = leg.metrics()
    return {
        "t_end_s": leg.t_end,
        "samples": leg.rows,
        "X_end_pct": m["conversion_end_pct"],
        "m0_kg": m["m0_kg"],
        "te_Ys_090": m.get("te_Ys_090", math.nan),
        "te_Ys_075": m.get("te_Ys_075", math.nan),
        "Tc_peak_K": float(np.max(leg.center.y)),
        "Ts_peak_K": float(np.max(leg.surface.y)),
        "Tc_at_250s": float(np.interp(250.0, leg.center.t, leg.center.y)),
        "Ts_at_100s": float(np.interp(100.0, leg.surface.t, leg.surface.y)),
    }


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def make_figure(level: int, coarse: Path, fine: Path | None, out_dir: Path,
                labels: dict[str, str]) -> dict[str, object]:
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = C.load_reference(C.DEFAULT_REFERENCE)
    co = C.LbmLeg(coarse, "explicit")
    fi = C.LbmLeg(fine, "explicit") if fine is not None else None
    exp = C.experiment_conversion_curve(level)
    ofax_conv = C.of_conversion_curve(level, "ofax")
    ofax_c = C.of_probe_curve(level, "ofax", "center")
    ofax_s = C.of_probe_curve(level, "ofax", "surface")
    fig3_c = C.fig3_curve(level, "center")
    fig3_s = C.fig3_curve(level, "surface")

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), constrained_layout=True)
    style_of = {"color": "tab:orange", "linestyle": "--", "linewidth": 1.6}
    style_fig = {"color": "black", "linestyle": "-", "linewidth": 1.0, "alpha": 0.85}

    axis = axes[0]
    axis.plot(fig3_c.t, fig3_c.y, label="Park Fig.3 centre", **style_fig)
    axis.plot(ofax_c.t, ofax_c.y, label="OpenFOAM ax centre", **style_of)
    axis.plot(co.center.t, co.center.y, color="tab:blue", linewidth=2.0, label=labels["coarse"])
    if fi is not None:
        axis.plot(fi.center.t, fi.center.y, color="tab:red", linewidth=2.0, linestyle="-.",
                  label=labels["fine"])
    axis.set_xlabel("time [s]")
    axis.set_ylabel("T centre [K]")
    axis.set_title(f"Centre temperature — {level} K furnace")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8.0)

    axis = axes[1]
    axis.plot(fig3_s.t, fig3_s.y, label="Park Fig.3 surface", **style_fig)
    axis.plot(ofax_s.t, ofax_s.y, label="OpenFOAM ax surface", **style_of)
    axis.plot(co.surface.t, co.surface.y, color="tab:blue", linewidth=2.0, label=labels["coarse"])
    if fi is not None:
        axis.plot(fi.surface.t, fi.surface.y, color="tab:red", linewidth=2.0, linestyle="-.",
                  label=labels["fine"])
    axis.set_xlabel("time [s]")
    axis.set_ylabel("T surface [K]")
    axis.set_title("Surface temperature")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8.0)

    axis = axes[2]
    axis.plot(exp.t, exp.y, color="black", linewidth=2.0, label="experiment (mass loss)")
    axis.plot(ofax_conv.t, ofax_conv.y, label="OpenFOAM ax", **style_of)
    axis.plot(co.conversion.t, co.conversion.y, color="tab:blue", linewidth=2.0,
              label=labels["coarse"])
    if fi is not None:
        axis.plot(fi.conversion.t, fi.conversion.y, color="tab:red", linewidth=2.0,
                  linestyle="-.", label=labels["fine"])
    axis.set_xlabel("time [s]")
    axis.set_ylabel("X = 1 - m/m0 [%]")
    axis.set_title("Conversion")
    axis.set_ylim(-2.0, 100.0)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8.0)

    png = out_dir / f"park_macro_tga_grid_{level}K.png"
    fig.savefig(png, dpi=150)
    fig.savefig(out_dir / f"park_macro_tga_grid_{level}K.pdf")
    plt.close(fig)

    payload = {
        "level_K": level,
        "coarse": {"sampling": _rel(coarse), **_metrics(coarse, level)},
        "fine": ({"sampling": _rel(fine), **_metrics(fine, level)}
                 if fine is not None else None),
        "reference": {
            "X_exp": float(ref[(level, "exp_mass")]["conversion_end_pct"]),
            "X_ofax": float(ref[(level, "ofax")]["conversion_end_pct"]),
            "te90_exp": float(ref[(level, "exp_mass")]["te_Ys_090"]),
            "te90_ofax": float(ref[(level, "ofax")]["te_Ys_090"]),
            "Tc_peak_ofax": float(ref[(level, "ofax")]["T_center_peak_K"]),
            "Tc_peak_fig3": float(ref[(level, "fig3_center")]["T_center_peak_K"]),
        },
        "figure": _rel(png),
    }
    (out_dir / f"grid_metrics_{level}K.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=int, default=879)
    parser.add_argument("--coarse", required=True, help="coarse sampling directory")
    parser.add_argument("--fine", default=None, help="fine sampling directory")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--coarse-label", default="LBM coarse")
    parser.add_argument("--fine-label", default="LBM fine")
    args = parser.parse_args(argv)
    coarse = Path(args.coarse)
    if not coarse.is_absolute():
        coarse = ROOT / coarse
    fine = Path(args.fine) if args.fine else None
    if fine is not None and not fine.is_absolute():
        fine = ROOT / fine
    payload = make_figure(args.temperature, coarse, fine, Path(args.out_dir),
                          {"coarse": args.coarse_label, "fine": args.fine_label})
    for key in ("coarse", "fine"):
        block = payload[key]
        if block is None:
            continue
        print(f"{key:6s} t_end={block['t_end_s']:.0f}s samples={block['samples']:3d} "
              f"X_end={block['X_end_pct']:6.2f}% te90={block['te_Ys_090']:6.1f}s "
              f"Tc_peak={block['Tc_peak_K']:7.2f}K Ts_peak={block['Ts_peak_K']:7.2f}K "
              f"Tc@250={block['Tc_at_250s']:7.1f}K Ts@100={block['Ts_at_100s']:6.1f}K")
    print("reference", payload["reference"])
    print("figure", payload["figure"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
