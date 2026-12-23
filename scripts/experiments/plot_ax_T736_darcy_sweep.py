"""Plot the Test1-based Darcy-high sensitivity runs (NaN-tolerant).

Each case is truncated at its last finite sample; cases that diverge are marked
with an X at their last valid time instead of silently disappearing.  The
comparison panel uses the LATEST time every case still has finite data for, so
the figures never mix a converged point with an extrapolated one.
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
PRE_SURGE_S = 120.0
FILES = {
    "TS": ("TS_center_point.csv", "TS_center (K)"),
    "TF": ("TF_center_point.csv", "TF_center (K)"),
    "wood": ("wood_S_global_integral.csv", "wood_S"),
    "inter": ("intermediate_S_global_integral.csv", "intermediate_S"),
    "char": ("char_S_global_integral.csv", "char_S"),
    "syngas_out": ("syngas_outlet_outlet_flux.csv", "syngas_outlet_cumulative (kg)"),
    "tar_out": ("tar_outlet_outlet_flux.csv", "tar_outlet_cumulative (kg)"),
}


def tag_of(value: float) -> str:
    return f"{value:.1e}".replace("+", "")


def read(samples: Path, name: str, column: str) -> tuple[np.ndarray, np.ndarray]:
    path = samples / name
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not rows:
        raise ValueError(f"Empty sample file {path}")
    return (
        np.array([float(r["t (s)"]) for r in rows]),
        np.array([float(r[column]) for r in rows]),
    )


def load(value: float) -> dict[str, object]:
    samples = BASE / tag_of(value) / "sampling"
    series = {key: read(samples, name, column) for key, (name, column) in FILES.items()}
    t = series["TS"][0]
    for key, (t_key, _) in series.items():
        if not np.array_equal(t, t_key):
            raise ValueError(f"Mismatched sample times in {samples} ({key})")
    finite = np.ones(t.shape, dtype=bool)
    for _, values in series.values():
        finite &= np.isfinite(values)
    last = int(np.nonzero(finite)[0][-1]) if finite.any() else -1
    if last < 1:
        raise ValueError(f"No usable samples for Darcy={value:g} in {samples}")
    wood, inter, char = series["wood"][1], series["inter"][1], series["char"][1]
    m0 = wood[0] + inter[0] + char[0]
    if not np.isfinite(m0) or m0 <= 0.0:
        raise ValueError(f"Non-physical initial solid inventory for Darcy={value:g}")
    conversion = 100.0 * (1.0 - (wood + inter + char) / m0)
    # An early-stopped run may stop writing samples *before* a NaN row is flushed,
    # so "no NaN row" alone is not proof of a completed run.
    diverged = last < t.size - 1 or float(t[last]) < END_TIME_S - 1.0
    return {
        "t": t[: last + 1],
        "TS": series["TS"][1][: last + 1],
        "TF": series["TF"][1][: last + 1],
        "conversion": conversion[: last + 1],
        "char_fraction": 100.0 * char[: last + 1] / m0,
        "syngas_kg": series["syngas_out"][1][: last + 1],
        "tar_kg": series["tar_out"][1][: last + 1],
        "t_last": float(t[last]),
        "t_nan": float(t[last + 1]) if last + 1 < t.size else None,
        "diverged": diverged,
    }


def main() -> None:
    data = {value: load(value) for value in VALUES}
    t_common = min(d["t_last"] for d in data.values())
    colors = plt.cm.viridis(np.linspace(0.06, 0.94, len(VALUES)))

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 150, "savefig.dpi": 220}
    )
    fig, axes = plt.subplots(4, 1, figsize=(9.6, 12.6), constrained_layout=True)
    panels = (
        (axes[0], "TS", "Solid centre temperature (K)"),
        (axes[1], "conversion", "Solid conversion (%)"),
        (axes[2], "char_fraction", "Char mass fraction (%)"),
        (axes[3], "syngas_kg", "Cumulative syngas escaped (kg)"),
    )
    for (value, d), color in zip(data.items(), colors):
        label = f"{value:.2g}"
        for ax, key, _ in panels:
            ax.plot(d["t"], d[key], color=color, lw=1.8, label=label)
            if d["diverged"]:
                ax.plot(
                    d["t"][-1],
                    d[key][-1],
                    marker="x",
                    ms=9,
                    mew=2.2,
                    color=color,
                    linestyle="none",
                )
    axes[0].axhline(736.0, color="#555", ls=":", lw=1)
    for ax, _, ylabel in panels:
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(title="Darcy coefficient", ncol=3, fontsize=8.5)
    axes[3].set_xlabel("Physical time (s)    (X = last finite sample, NaN afterwards)")
    axes[0].set_title(
        "Test1-based Darcy-high sweep (darcy-high, DX=1e-3, DT=5e-3); "
        f"all cases finite up to t={t_common:.0f} s"
    )
    for ext in ("png", "pdf"):
        path = OUT / f"darcy_high_sweep_transients.{ext}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        print(path)

    vals = np.array(list(data))
    # The pre-surge window ends while every case is still in the smooth heat-up
    # branch (the thermal/gas-release surge starts at t ~ 145 s and is exactly
    # what triggers the high-drag divergences).  Use it for the fair comparison.
    t_eval = min(PRE_SURGE_S, t_common)
    common_conv = np.array(
        [np.interp(t_eval, d["t"], d["conversion"]) for d in data.values()]
    )
    common_syngas = np.array(
        [np.interp(t_eval, d["t"], d["syngas_kg"]) for d in data.values()]
    )
    ts_eval = np.array(
        [float(np.interp(t_eval, d["t"], d["TS"])) for d in data.values()]
    )
    fig2, axes2 = plt.subplots(3, 1, figsize=(8.6, 10.4), constrained_layout=True)
    ax2 = axes2[0]
    ax2.semilogx(vals, common_conv, "o-", color="#276FBF")
    ax2.set_ylabel(f"Solid conversion at t={t_eval:.0f} s (%)")
    ax3 = axes2[1]
    ax3.semilogx(vals, ts_eval, "s--", color="#D95F02")
    ax3.axhline(736.0, color="#555", ls=":", lw=1)
    ax3.set_ylabel(f"Solid centre temperature at t={t_eval:.0f} s (K)")
    ax3.set_ylim(float(ts_eval.min()) - 3.0, float(ts_eval.max()) + 3.0)
    ax4b = axes2[2]
    ax4b.semilogx(vals, 1e3 * common_syngas, "o-", color="#1B7837")
    ax4b.set_ylabel(f"Cumulative syngas escaped at t={t_eval:.0f} s (g)")
    for ax in axes2:
        ax.grid(True, which="both", alpha=0.3)
        ax.invert_xaxis()
        ax.set_xlabel("Darcy coefficient (log scale; right = weaker drag)")
    axes2[0].set_title(
        f"Darcy-high coefficient vs response in the common pre-surge window (t <= {t_eval:.0f} s)"
    )
    for ext in ("png", "pdf"):
        path = OUT / f"darcy_high_sweep_summary.{ext}"
        fig2.savefig(path, bbox_inches="tight", facecolor="white")
        print(path)

    # Cases that survived the whole 800 s: final-state comparison.
    stable = {v: d for v, d in data.items() if not d["diverged"]}
    if stable:
        labels = [f"{v:.2g}" for v in stable]
        conv_end = [d["conversion"][-1] for d in stable.values()]
        char_end = [d["char_fraction"][-1] for d in stable.values()]
        syngas_end = [1e3 * d["syngas_kg"][-1] for d in stable.values()]
        tar_end = [1e3 * d["tar_kg"][-1] for d in stable.values()]
        fig3, (b1, b2) = plt.subplots(
            1, 2, figsize=(10.2, 4.6), constrained_layout=True
        )
        x = np.arange(len(labels))
        w = 0.36
        b1.bar(x - w / 2, conv_end, w, color="#276FBF", label="conversion")
        b1.bar(x + w / 2, char_end, w, color="#7570B3", label="char remaining")
        for xi, v in zip(x - w / 2, conv_end):
            b1.text(xi, v - 5.0, f"{v:.2f}%", ha="center", fontsize=8.5, color="white")
        for xi, v in zip(x + w / 2, char_end):
            b1.text(xi, v - 5.0, f"{v:.2f}%", ha="center", fontsize=8.5, color="white")
        b1.set_xticks(x, labels)
        b1.set_xlabel("Darcy coefficient")
        b1.set_ylabel("Fraction of initial solid mass (%)")
        b1.set_ylim(0.0, 100.0)
        b1.legend(fontsize=8.5, loc="upper right")
        b1.grid(True, axis="y", alpha=0.3)
        b2.bar(x - w / 2, syngas_end, w, color="#1B7837", label="syngas escaped")
        b2.set_ylabel("Cumulative syngas escaped (g)", color="#1B7837")
        b2.tick_params(axis="y", labelcolor="#1B7837")
        for xi, v in zip(x - w / 2, syngas_end):
            b2.text(xi, v, f"{v * 1e3:.2f} mg", ha="center", va="bottom", fontsize=8.5)
        b2b = b2.twinx()
        b2b.bar(x + w / 2, tar_end, w, color="#D95F02", label="tar escaped")
        b2b.set_ylabel("Cumulative tar escaped (g)", color="#D95F02")
        b2b.tick_params(axis="y", labelcolor="#D95F02")
        for xi, v in zip(x + w / 2, tar_end):
            b2b.text(xi, v, f"{v:.3f} g", ha="center", va="bottom", fontsize=8.5)
        b2.set_xticks(x, labels)
        b2.set_xlabel("Darcy coefficient")
        b2.grid(True, axis="y", alpha=0.3)
        fig3.suptitle("End state after 800 s (only the runs that stayed stable)")
        for ext in ("png", "pdf"):
            path = OUT / f"darcy_high_sweep_stable_final.{ext}"
            fig3.savefig(path, bbox_inches="tight", facecolor="white")
            print(path)
    else:
        print("No case reached the end time — final-state figure skipped.")

    table = OUT / "darcy_high_sweep_metrics.csv"
    with table.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "darcy",
                "t_last_valid_s",
                "t_first_nan_s",
                "diverged",
                f"conversion_at_{t_eval:.0f}s_pct",
                f"TS_centre_at_{t_eval:.0f}s_K",
                f"syngas_kg_at_{t_eval:.0f}s",
                f"conversion_at_{t_common:.0f}s_pct",
                "char_fraction_last_pct",
                "conversion_at_end_pct",
                "syngas_kg_at_end",
                "tar_kg_at_end",
            ]
        )
        for value, d, conv, peak, gas in zip(
            data, data.values(), common_conv, ts_eval, common_syngas
        ):
            writer.writerow(
                [
                    f"{value:.6e}",
                    f"{d['t_last']:.1f}",
                    "" if d["t_nan"] is None else f"{d['t_nan']:.1f}",
                    d["diverged"],
                    f"{conv:.4f}",
                    f"{peak:.3f}",
                    f"{gas:.6e}",
                    f"{np.interp(t_common, d['t'], d['conversion']):.4f}",
                    f"{d['char_fraction'][-1]:.4f}",
                    "" if d["diverged"] else f"{d['conversion'][-1]:.4f}",
                    "" if d["diverged"] else f"{d['syngas_kg'][-1]:.6e}",
                    "" if d["diverged"] else f"{d['tar_kg'][-1]:.6e}",
                ]
            )
    print(table)
    for value, d in data.items():
        conv_end = "n/a" if d["diverged"] else f"{d['conversion'][-1]:.3f}%"
        print(
            f"Darcy={value:.3e} t_last={d['t_last']:.0f}s diverged={d['diverged']} "
            f"conv_at_{t_eval:.0f}s={np.interp(t_eval, d['t'], d['conversion']):.3f}% "
            f"TS_at_{t_eval:.0f}s={np.interp(t_eval, d['t'], d['TS']):.2f}K "
            f"conv_end={conv_end}"
        )


if __name__ == "__main__":
    main()
