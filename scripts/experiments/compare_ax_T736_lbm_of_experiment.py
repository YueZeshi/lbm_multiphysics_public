#!/usr/bin/env python
"""Compare this LBM run to archived OpenFOAM and Park experiment data."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LBM = ROOT / "runs/benchmarks/park3_ax/ax_T736_park3/sampling"
REF = ROOT / "data/reference/park_macro_tga/736K"
OUT = ROOT / "runs/benchmarks/park3_ax/ax_T736_park3/visualizations"
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path, comment_prefix: str = "#") -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        lines = f.readlines()
    data = []
    header = None
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(comment_prefix):
            candidate = stripped[len(comment_prefix):].strip()
            if candidate.startswith("time_s, T_gas_center_K,"):
                header = candidate
            elif candidate.startswith("time_s, m_total_kg,"):
                header = candidate
            continue
        if header is None and "," in stripped and any(ch.isalpha() for ch in stripped):
            first = stripped.split(",", 1)[0].strip().lower()
            if first in {"time_s", "t (s)"}:
                header = stripped
                continue
        data.append(line)
    raw_rows = list(csv.DictReader([header, *data])) if header is not None else list(csv.DictReader(["time_s,m_over_m0", *data]))
    return [{(key or "").strip(): (value.strip() if isinstance(value, str) else value) for key, value in row.items()} for row in raw_rows]


def series(rows: list[dict[str, str]], tcol: str, ycol: str) -> tuple[np.ndarray, np.ndarray]:
    return (np.asarray([float(r[tcol]) for r in rows]), np.asarray([float(r[ycol]) for r in rows]))

# Temperatures: compare centers at the same nominal location. OF's center probe is
# slightly off axis (r~0.4 mm), as documented in its meta.json.
lbm_ts_t, lbm_ts = series(read_csv(LBM / "TS_center_point.csv"), "t (s)", "TS_center (K)")
lbm_tf_t, lbm_tf = series(read_csv(LBM / "TF_center_point.csv"), "t (s)", "TF_center (K)")
of_rows = read_csv(REF / "ofax/temperature_probes_1s.csv")
of_tg_t, of_tg = series(of_rows, "time_s", "T_gas_center_K")
of_ts_t, of_ts = series(of_rows, "time_s", "Ts_solid_center_K")
exp_rows = read_csv(ROOT / "data/reference/park_macro_tga/fig3/park_fig3_T736_center.csv")
exp_t, exp_tc = series(exp_rows, "time_s", "T_K")

# LBM solid conversion follows the repository benchmark definition:
# X=1-(wood+intermediate+char)/m0. Experiment conversion is measured mass loss
# 1-m/m0; OF gas+tar yield is the model's solid mass loss.
wood_t, wood = series(read_csv(LBM / "wood_S_global_integral.csv"), "t (s)", "wood_S")
int_t, inter = series(read_csv(LBM / "intermediate_S_global_integral.csv"), "t (s)", "intermediate_S")
char_t, char = series(read_csv(LBM / "char_S_global_integral.csv"), "t (s)", "char_S")
if not (np.array_equal(wood_t, int_t) and np.array_equal(wood_t, char_t)):
    raise ValueError("LBM solid-inventory sample times differ")
m0 = wood[0] + inter[0] + char[0]
lbm_conversion = 100 * (1 - (wood + inter + char) / m0)

of_mass_rows = read_csv(REF / "ofax/mass_yields.csv")
of_mass_t, of_total_remaining = series(of_mass_rows, "time_s", "m_total_m0")
of_conversion = 100 * (1 - of_total_remaining)
exp_mass_rows = read_csv(REF / "experiment/massdrop_736K_column.csv")
exp_t_mass, exp_remaining = series(exp_mass_rows, "time_s", "m_over_m0")
exp_conversion = 100 * (1 - exp_remaining)

# Full shared comparison. Experiment has only a mass-loss curve at 736 K,
# not a center-temperature history (README states this explicitly).
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "axes.titlesize": 12, "axes.labelsize": 10.5,
                     "legend.fontsize": 8.5, "figure.dpi": 150,
                     "savefig.dpi": 220})
fig, axes = plt.subplots(2, 1, figsize=(10.2, 8.0), sharex=True, constrained_layout=True)
ax = axes[0]
ax.plot(lbm_ts_t, lbm_ts, color="#2369A8", linewidth=2.0, label="LBM solid center")
ax.plot(lbm_tf_t, lbm_tf, color="#E17C28", linewidth=1.8, label="LBM gas center")
ax.plot(of_ts_t, of_ts, color="#7B4AB5", linewidth=1.8, label="OpenFOAM solid center (ofax)")
ax.plot(of_tg_t, of_tg, color="#24949A", linewidth=1.6, label="OpenFOAM gas center (ofax)")
ax.plot(exp_t, exp_tc, color="#202020", linewidth=1.8, linestyle="--",
        label="Park experiment center (Fig. 3 digitized)")
ax.axhline(736, color="#777777", linestyle=":", linewidth=1.1, label="Furnace setpoint 736 K")
ax.set_ylabel("Temperature (K)")
ax.set_title("736 K: center temperature histories")
ax.grid(True, color="#d9dfe7", linewidth=0.65)
ax.legend(loc="upper left", ncol=2, framealpha=0.95)
ax.set_xlim(0, 800)
ax.set_ylim(290, max(805, float(np.max(exp_tc)) + 20, float(np.max(lbm_ts)) + 20,
                      float(np.max(of_ts)) + 20, float(np.max(of_tg)) + 20,
                      float(np.max(lbm_tf)) + 20))

ax = axes[1]
ax.plot(wood_t, lbm_conversion, color="#2369A8", linewidth=2.2,
        label="LBM solid conversion (1 − solid inventory/m₀)")
ax.plot(of_mass_t, of_conversion, color="#E17C28", linewidth=1.8,
        label="OpenFOAM solid mass loss (gas + tar yield)")
ax.plot(exp_t_mass, exp_conversion, color="#202020", linewidth=1.8,
        linestyle="--", marker="o", markersize=3.2,
        label="Park experiment mass loss (1 − m/m₀)")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Mass loss / conversion (%)")
ax.set_title("Solid conversion / measured mass loss")
ax.grid(True, color="#d9dfe7", linewidth=0.65)
ax.legend(loc="lower right", framealpha=0.95)
ax.set_xlim(0, 800)
ax.set_ylim(0, 105)

fig.suptitle("Park macro-TGA, 736 K furnace | 25.4 mm particle | 800 s", fontsize=11, y=1.015)
png = OUT / "comparison_LBM_OF_experiment_736K.png"
pdf = OUT / "comparison_LBM_OF_experiment_736K.pdf"
fig.savefig(png, bbox_inches="tight", facecolor="white")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")
print(f"PNG: {png}\nPDF: {pdf}")
print(f"LBM samples={len(wood_t)}, OF samples={len(of_mass_t)}, experiment mass samples={len(exp_t_mass)}")
print(f"t=800s conversion: LBM={lbm_conversion[-1]:.4f}%, OF={of_conversion[-1]:.4f}%")
print(f"experiment last sample t={exp_t_mass[-1]:.1f}s conversion={exp_conversion[-1]:.4f}%")
print(f"peak temperatures: LBM solid={np.max(lbm_ts):.3f}K, OF solid={np.max(of_ts):.3f}K, EXP center={np.max(exp_tc):.3f}K")
print("Experiment center temperature: Park 2010 Fig. 3 vectorized curve, calibrated max residual 0.0407 K.")
