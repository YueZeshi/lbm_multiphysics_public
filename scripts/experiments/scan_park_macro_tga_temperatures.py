"""Aggregate the park3 ax temperature scan (OF ax only, no OF 3D).

Reads one LBM sampling directory per furnace temperature, writes:
  * one three-panel figure per temperature (via plot_park_macro_tga_panels.py),
  * a metrics CSV + JSON (reference values from the repository's own
    tests/docs/experiments/data/park_macro_tga_reference.csv, so the OF ax and
    experiment numbers use the same definitions as the shipped comparison),
  * one summary figure: X(t) for every temperature, endpoint bars, endpoint parity.

The OF 3D legs are deliberately skipped: the user ruled those results invalid
.  OF ax, the digitised Park Fig.3 and the experiment stay.
"""
from __future__ import annotations

import argparse
import csv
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
import plot_park_macro_tga_panels as P  # noqa: E402, N812

REPORT_KEYS = (
    ("conversion_end_pct", ("exp_mass",), "X_end"),
    ("te_Ys_090", ("exp_mass", "ofax"), "te90"),
    ("te_Ys_075", ("exp_mass", "ofax"), "te75"),
    ("T_center_peak_K", ("fig3_center", "ofax"), "Tc_peak"),
    ("T_surface_peak_K", ("fig3_surface", "ofax"), "Ts_peak"),
)


def _ref(reference, level: int, source: str, quantity: str) -> float:
    return float(reference.get((level, source), {}).get(quantity, math.nan))


def build_leg(sampling: Path, level: int, reference) -> dict[str, object]:
    lbm = C.LbmLeg(sampling, "explicit")
    metrics = lbm.metrics()
    exp = C.experiment_conversion_curve(level)
    ofax = C.of_conversion_curve(level, "ofax")
    row: dict[str, object] = {
        "T": level,
        "sampling": str(sampling.relative_to(ROOT)),
        "t_end_s": lbm.t_end,
        "X_lbm": metrics["conversion_end_pct"],
        "X_exp": _ref(reference, level, "exp_mass", "conversion_end_pct"),
        "X_ofax": _ref(reference, level, "ofax", "conversion_end_pct"),
        "m0_lbm_kg": metrics["m0_kg"],
        "m0_ofax_kg": _ref(reference, level, "ofax", "m0_kg"),
        "Tc_peak_lbm": float(np.max(lbm.center.y)),
        "Tc_peak_ofax": _ref(reference, level, "ofax", "T_center_peak_K"),
        "Tc_peak_fig3": _ref(reference, level, "fig3_center", "T_center_peak_K"),
        "Ts_peak_lbm": float(np.max(lbm.surface.y)),
        "Ts_peak_ofax": _ref(reference, level, "ofax", "T_surface_peak_K"),
        "Ts_peak_fig3": _ref(reference, level, "fig3_surface", "T_surface_peak_K"),
    }
    for quantity, tag in (("te_Ys_090", "te90"), ("te_Ys_075", "te75"), ("te_Ys_050", "te50")):
        row[f"{tag}_lbm"] = metrics.get(quantity, math.nan)
        row[f"{tag}_exp"] = _ref(reference, level, "exp_mass", quantity)
        row[f"{tag}_ofax"] = _ref(reference, level, "ofax", quantity)
    return {"row": row, "lbm": lbm, "exp": exp, "ofax": ofax}


def summary_figure(legs: list[dict[str, object]], out_dir: Path, tag: str) -> Path:
    temps = [int(leg["row"]["T"]) for leg in legs]
    cmap = plt.get_cmap("viridis")
    colors = {T: cmap(i / max(1, len(temps) - 1)) for i, T in enumerate(sorted(temps))}

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), constrained_layout=True)

    axis = axes[0]
    for leg in legs:
        row = leg["row"]
        T = int(row["T"])
        axis.plot(leg["lbm"].conversion.t, leg["lbm"].conversion.y, color=colors[T],
                  linewidth=2.0, label=f"LBM {T} K")
        axis.plot(leg["exp"].t, leg["exp"].y, color=colors[T], linewidth=1.0,
                  linestyle="--", alpha=0.9)
        axis.plot(leg["ofax"].t, leg["ofax"].y, color=colors[T], linewidth=1.0,
                  linestyle=":", alpha=0.9)
    axis.set_xlabel("time [s]")
    axis.set_ylabel("X [%]")
    axis.set_title("Conversion: LBM (solid), experiment (dashed), OF ax (dotted)")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7.0, ncol=2)

    axis = axes[1]
    width = 0.27
    idx = np.arange(len(temps))
    for offset, key, label, color in (
        (-width, "X_exp", "experiment", "black"),
        (0.0, "X_ofax", "OpenFOAM ax", "tab:orange"),
        (width, "X_lbm", "LBM", "tab:blue"),
    ):
        axis.bar(idx + offset, [float(leg["row"][key]) for leg in legs], width=width,
                 label=label, color=color, alpha=0.85)
    axis.set_xticks(idx)
    axis.set_xticklabels([str(T) for T in temps])
    axis.set_xlabel("furnace temperature [K]")
    axis.set_ylabel("X at leg end [%]")
    axis.set_title("Endpoint conversion")
    axis.set_ylim(0.0, 100.0)
    axis.grid(alpha=0.25, axis="y")
    axis.legend(fontsize=8.0)

    axis = axes[2]
    for key, label, color, marker in (
        ("X_ofax", "OpenFOAM ax vs experiment", "tab:orange", "s"),
        ("X_lbm", "LBM vs experiment", "tab:blue", "o"),
    ):
        axis.scatter([float(leg["row"]["X_exp"]) for leg in legs],
                     [float(leg["row"][key]) for leg in legs],
                     color=color, marker=marker, label=label, s=46)
    for leg in legs:
        axis.annotate(str(int(leg["row"]["T"])),
                      (float(leg["row"]["X_exp"]), float(leg["row"]["X_lbm"])),
                      textcoords="offset points", xytext=(4, -9), fontsize=7.0,
                      color="tab:blue")
    axis.plot([0, 100], [0, 100], color="0.5", linewidth=1.0, linestyle="--")
    axis.set_xlabel("experiment X [%]")
    axis.set_ylabel("model X [%]")
    axis.set_title("Endpoint parity")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8.0)
    axis.set_xlim(40, 100)
    axis.set_ylim(40, 100)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"park_macro_tga_scan_{tag}.png"
    fig.savefig(png, dpi=150)
    fig.savefig(out_dir / f"park_macro_tga_scan_{tag}.pdf")
    plt.close(fig)
    return png


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leg", action="append", required=True, help="T=sampling_dir")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tag", default="ours_scan")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    reference = C.load_reference(C.DEFAULT_REFERENCE)
    legs = []
    for item in args.leg:
        level_text, dir_text = item.split("=", 1)
        sampling = Path(dir_text)
        if not sampling.is_absolute():
            sampling = ROOT / sampling
        legs.append(build_leg(sampling, int(level_text), reference))
        if not args.no_figures:
            P.make_figure(int(level_text), sampling, Path(args.out_dir))
    legs.sort(key=lambda leg: int(leg["row"]["T"]))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = list(legs[0]["row"].keys())
    csv_path = out_dir / f"scan_metrics_{args.tag}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for leg in legs:
            writer.writerow(leg["row"])
    (out_dir / f"scan_metrics_{args.tag}.json").write_text(
        json.dumps([leg["row"] for leg in legs], indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    png = summary_figure(legs, out_dir, args.tag)
    print(f"{'T':>5} {'X_exp':>7} {'X_ofax':>7} {'X_lbm':>7} {'dX_vs_exp':>10} "
          f"{'te90_exp':>9} {'te90_ofax':>10} {'te90_lbm':>9} {'Tc_lbm':>8} {'Tc_ofax':>8}")
    for leg in legs:
        row = leg["row"]
        print(f"{int(row['T']):>5} {row['X_exp']:>7.2f} {row['X_ofax']:>7.2f} {row['X_lbm']:>7.2f} "
              f"{row['X_lbm'] - row['X_exp']:>+10.2f} "
              f"{row['te90_exp']:>9.1f} {row['te90_ofax']:>10.1f} {row['te90_lbm']:>9.1f} "
              f"{row['Tc_peak_lbm']:>8.1f} {row['Tc_peak_ofax']:>8.1f}")
    print(f"metrics: {csv_path}")
    print(f"scan figure: {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
