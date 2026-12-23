"""Plot centre-temperature histories of every Darcy-high sweep case on ONE axes.

Role: one-picture summary of the 736 K macro-TGA Darcy sweep centre temperature
      (solid centre = thick line, gas centre = thin dashed line of the same colour);
      cases that NaN out are truncated at their last finite sample and marked with
      an X at the moment the t~145 s thermal/gas-release surge turns into divergence.
Callers: none (one-off analysis script; driven from the command line).

Usage: python scripts/experiments/plot_ax_T736_darcy_centre_temperature.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/benchmarks/park3_ax/darcy_high_sweep"
OUT = BASE / "visualizations"
VALUES = (6e10, 1e9, 1e8, 1e7, 2.5e6)
END_TIME_S = 800.0
REF = ROOT / "data/reference/park_macro_tga/736K"


def tag_of(value: float) -> str:
    return f"{value:.1e}".replace("+", "")


def read_samples(samples: Path, name: str, column: str) -> tuple[np.ndarray, np.ndarray]:
    with (samples / name).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not rows:
        raise ValueError(f"Empty sample file {samples / name}")
    return (
        np.array([float(r["t (s)"]) for r in rows]),
        np.array([float(r[column]) for r in rows]),
    )


def read_reference_csv(path: Path) -> dict[str, list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        lines = f.readlines()
    header = None
    data: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            candidate = stripped.lstrip("#").strip()
            if "time_s" in candidate and "," in candidate:
                header = candidate
            continue
        if header is None and stripped.lower().startswith("time_s"):
            header = stripped
            continue
        data.append(line)
    if header is None:
        raise ValueError(f"No header found in {path}")
    rows = list(csv.DictReader([header, *data]))
    return [
        {(key or "").strip(): (value.strip() if isinstance(value, str) else value)
         for key, value in row.items()}
        for row in rows
    ]


def trim(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    finite = np.isfinite(y)
    last = int(np.nonzero(finite)[0][-1]) if finite.any() else 0
    t, y = t[: last + 1], y[: last + 1]
    return t, y, float(t[-1]) < END_TIME_S - 1.0


def main() -> None:
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10.5, "figure.dpi": 150, "savefig.dpi": 220}
    )
    fig, ax = plt.subplots(figsize=(9.4, 6.2), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.06, 0.94, len(VALUES)))

    rows_of_table: list[str] = []
    for value, color in zip(VALUES, colors):
        samples = BASE / tag_of(value) / "sampling"
        ts_t, ts = read_samples(samples, "TS_center_point.csv", "TS_center (K)")
        tf_t, tf = read_samples(samples, "TF_center_point.csv", "TF_center (K)")
        ts_t, ts, diverged_ts = trim(ts_t, ts)
        tf_t, tf, diverged_tf = trim(tf_t, tf)
        diverged = diverged_ts or diverged_tf

        label = f"Darcy {value:.1e}"
        ax.plot(ts_t, ts, color=color, lw=2.2, label=label)
        if not diverged:
            ax.plot(tf_t, tf, color=color, lw=1.0, ls="--", alpha=0.85)
        if diverged:
            ax.plot(
                ts_t[-1], ts[-1], marker="x", ms=10, mew=2.6,
                color=color, linestyle="none", zorder=5,
            )
            ax.annotate(
                f"NaN after {ts_t[-1]:.0f} s",
                xy=(ts_t[-1], ts[-1]),
                xytext=(26, -22),
                textcoords="offset points",
                fontsize=8.2,
                color=color,
                arrowprops={"arrowstyle": "-", "lw": 0.8, "color": color},
            )
            rows_of_table.append(
                f"{value:.1e}: NaN after t={ts_t[-1]:.0f} s "
                f"(T_S={ts[-1]:.2f} K, T_F={tf[-1]:.2f} K)"
            )
        else:
            peak = int(np.argmax(ts))
            ax.annotate(
                f"{value:.1e}: peak {ts[peak]:.0f} K @ {ts_t[peak]:.0f} s",
                xy=(ts_t[peak], ts[peak]),
                xytext=(10, 12),
                textcoords="offset points",
                fontsize=8.5,
                color=color,
            )
            rows_of_table.append(
                f"{value:.1e}: completed 800 s, T_S_end={ts[-1]:.2f} K, "
                f"T_S_max={np.max(ts):.1f} K"
            )

    # Primary leg: same coefficient 2.5e6 but `porousModel: darcy` (not darcy-high),
    # i.e. the model-form counterpart of the weakest sweep point.
    primary_samples = ROOT / "runs/benchmarks/park3_ax/ax_T736_park3_v1/sampling"
    p_t, p_ts = read_samples(primary_samples, "TS_center_point.csv", "TS_center (K)")
    p_t, p_ts, p_diverged = trim(p_t, p_ts)
    if p_diverged:
        raise ValueError(f"Primary leg is not complete (ends at {p_t[-1]:.0f} s)")
    ax.plot(p_t, p_ts, color="#111111", lw=2.0, ls="-", label="darcy (model) 2.5e6 - primary")
    p_peak = int(np.argmax(p_ts))
    ax.annotate(
        f"primary darcy 2.5e6: {p_ts[p_peak]:.0f} K @ {p_t[p_peak]:.0f} s",
        xy=(p_t[p_peak], p_ts[p_peak]),
        xytext=(18, 16),
        textcoords="offset points",
        fontsize=8.5,
        color="#111111",
    )
    rows_of_table.append(
        f"darcy 2.5e6 (primary): completed 800 s, T_S_end={p_ts[-1]:.2f} K, "
        f"T_S_max={np.max(p_ts):.1f} K"
    )

    # OpenFOAM centre-temperature reference (same 736 K macro-TGA case).
    of_rows = read_reference_csv(REF / "ofax/temperature_probes_1s.csv")
    of_t = np.asarray([float(r["time_s"]) for r in of_rows])
    of_tg = np.asarray([float(r["T_gas_center_K"]) for r in of_rows])
    ax.plot(of_t, of_tg, color="#555555", lw=1.6, ls=(0, (5, 2)), label="OpenFOAM gas centre")

    ax.axhline(736.0, color="#444444", ls=":", lw=1.2)
    ax.text(4.0, 741.0, "wall / inlet 736 K", fontsize=8.5, color="#444444")
    ax.axvspan(140.0, 155.0, color="#E4572E", alpha=0.10, lw=0)
    ax.text(
        156.0, 318.0, "t~145 s: thermal/gas-release surge\n(higher drag -> NaN here)",
        fontsize=8.5, color="#A33A1D", va="bottom",
    )

    ax.set_xlabel("Physical time (s)")
    ax.set_ylabel("Centre temperature (K)")
    ax.set_xlim(0.0, END_TIME_S)
    ax.set_ylim(295.0, 1110.0)
    ax.grid(True, alpha=0.28)
    main_legend = ax.legend(
        title="Cases (solid centre, thick)", loc="upper right", fontsize=8.6
    )
    ax.add_artist(main_legend)

    proxy_solid = plt.Line2D([], [], color="#333333", lw=2.2, label="solid centre (thick)")
    proxy_gas = plt.Line2D([], [], color="#333333", lw=1.0, ls="--", label="gas centre (thin dashed)")
    ax.legend(
        handles=[proxy_solid, proxy_gas],
        loc="lower right",
        fontsize=8.8,
        framealpha=0.9,
    )
    ax.set_title(
        "Park 25.4 mm wood sphere in 736 K N2 - centre temperature; "
        "Darcy-high sweep + darcy-model primary leg (DX=1e-3 m, DT=5e-3 s)"
    )

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = OUT / f"darcy_high_sweep_centre_temperature.{ext}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        print(path)
    for line in rows_of_table:
        print(line)


if __name__ == "__main__":
    main()
