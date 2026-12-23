"""Role: Draw the controlled darcy-vs-darcy-high lane comparison on one base config.

Callers: manual (diagnostic for the pore-drag lane audit); writes into
         runs/benchmarks/park3_ax/darcy_model_ab/visualizations/.

The four legs share benchmarks/park3_ax/ax_T736_park3_test1.yaml (viscosity,
thermal diffusivity, kinetics, emissivity identical) and differ only in
`solid.porousModel` and `darcy`:

    darcy      2.5e5   runs/benchmarks/park3_ax/darcy_model_ab/2.5e05
    darcy      2.5e6   runs/benchmarks/park3_ax/darcy_model_ab/2.5e06
    darcy-high 2.5e6   runs/benchmarks/park3_ax/darcy_high_sweep/2.5e06
    darcy-high 1.0e7   runs/benchmarks/park3_ax/darcy_high_sweep/1.0e07

Every leg is a completed 800 s run, so this figure carries no NaN truncation.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/benchmarks/park3_ax/darcy_model_ab/visualizations"
LEGS = (
    ("darcy D_c=2.5e4", ROOT / "runs/benchmarks/park3_ax/darcy_model_ab/2.5e04/sampling", "#9467bd", ":"),
    ("darcy D_c=2.5e5", ROOT / "runs/benchmarks/park3_ax/darcy_model_ab/2.5e05/sampling", "#1f77b4", "-"),
    ("darcy D_c=2.5e6", ROOT / "runs/benchmarks/park3_ax/darcy_model_ab/2.5e06/sampling", "#2ca02c", "-"),
    ("darcy-high D_c=2.5e6", ROOT / "runs/benchmarks/park3_ax/darcy_high_sweep/2.5e06/sampling", "#d62728", "--"),
    ("darcy-high D_c=1.0e7", ROOT / "runs/benchmarks/park3_ax/darcy_high_sweep/1.0e07/sampling", "#ff7f0e", "--"),
)
FILES = {
    "TS": ("TS_center_point.csv", "TS_center (K)"),
    "wood": ("wood_S_global_integral.csv", "wood_S"),
    "inter": ("intermediate_S_global_integral.csv", "intermediate_S"),
    "char": ("char_S_global_integral.csv", "char_S"),
    "syngas_out": ("syngas_outlet_outlet_flux.csv", "syngas_outlet_cumulative (kg)"),
    "tar_out": ("tar_outlet_outlet_flux.csv", "tar_outlet_cumulative (kg)"),
}


def read(samples: Path, key: str) -> tuple[np.ndarray, np.ndarray]:
    name, column = FILES[key]
    with (samples / name).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    t = np.array([float(row["t (s)"]) for row in rows])
    y = np.array([float(row[column]) for row in rows])
    return t, y


def curves(samples: Path) -> dict[str, np.ndarray]:
    out = {key: read(samples, key)[1] for key in FILES}
    out["t"] = read(samples, "TS")[0]
    solids = out["wood"] + out["inter"] + out["char"]
    out["conversion"] = 100.0 * (1.0 - solids / solids[0])
    out["syngas"] = out["syngas_out"] + out["tar_out"]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {label: curves(path) for label, path, _, _ in LEGS}

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))
    for label, _, color, style in LEGS:
        frame = data[label]
        axes[0].plot(frame["t"], frame["conversion"], style, color=color, lw=2.0, label=label)
        axes[1].plot(frame["t"], frame["TS"], style, color=color, lw=2.0, label=label)
        axes[2].plot(frame["t"], frame["syngas"], style, color=color, lw=2.0, label=label)

    axes[0].set_ylabel("Solid conversion [%]  (1 - (wood+inter+char)/m0)")
    axes[1].set_ylabel("Solid centre temperature [K]")
    axes[2].set_ylabel("Cumulative escaped volatiles [kg]  (syngas + tar)")
    axes[0].set_ylim(0, 85)
    for axis in axes:
        axis.set_xlabel("time [s]")
        axis.grid(True, alpha=0.3)
        axis.set_xlim(0, 800)
    axes[0].legend(loc="lower right", fontsize=9, frameon=True)
    fig.suptitle(
        "Darcy lane vs Darcy-high lane on one base config (Test1: same viscosity, "
        "thermal diffusivity, kinetics, emissivity)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    stem = OUT / "darcy_lane_ab"
    fig.savefig(stem.with_suffix(".png"), dpi=170)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)

    lines = [
        "case,darcy,porousModel,final_conversion_pct,char_fraction_pct,peak_TS_K,peak_TS_time_s,"
        "final_TS_K,escaped_kg,peak_escape_rate_kg_per_s"
    ]
    for label, _, _, _ in LEGS:
        frame = data[label]
        peak = int(np.argmax(frame["TS"]))
        rate = np.gradient(frame["syngas"], frame["t"])
        lane, darcy = label.split(" D_c=")
        lines.append(
            f"{label},{darcy},{lane},{frame['conversion'][-1]:.4f},"
            f"{100.0 * frame['char'][-1] / (frame['wood'][0] + frame['inter'][0] + frame['char'][0]):.4f},"
            f"{frame['TS'][peak]:.2f},{frame['t'][peak]:.1f},{frame['TS'][-1]:.2f},"
            f"{frame['syngas'][-1]:.5e},{rate.max():.3e}"
        )
    (OUT / "darcy_lane_ab_metrics.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
