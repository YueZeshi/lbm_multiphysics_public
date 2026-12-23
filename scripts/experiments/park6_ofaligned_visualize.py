"""Visualise the Park6 (six-reaction, paper values) 879 K A/B as a 2x2 panel.

Role:
    Read the same trajectories the analyzer reads (``park6`` / ``m3latest`` from
    ``runs/park6_ofaligned_2026-10-29``, ``previous`` from
    ``runs/park3_ofaligned_2026-10-28``, OpenFOAM ax and experiment from
    ``data/reference/park_macro_tga``) and draw four panels: mass loss, centre
    solid temperature, mass-loss rate (dX/dt) and the centre-temperature
    residual against the experiment. Purely a view of already-computed data; no
    new physics and no new numbers beyond what the analyzer's metrics carry.

Callers:
    Run directly after ``park6_ofaligned_analyze.py``; writes
    ``visualization_T879.{png,pdf}`` into
    ``tests/docs/experiments/park6_ofaligned_2026-10-29/``.

Usage:
    python scripts/experiments/park6_ofaligned_visualize.py
    python scripts/experiments/park6_ofaligned_visualize.py --temp 879
"""
import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests/docs/experiments/park6_ofaligned_2026-10-29"
PREV = ROOT / "runs/park3_ofaligned_2026-10-28"
RUNS = ROOT / "runs/park6_ofaligned_2026-10-29"
REF = ROOT / "data/reference/park_macro_tga"

_SPEC = importlib.util.spec_from_file_location(
    "park6_analyze", Path(__file__).resolve().parent / "park6_ofaligned_analyze.py"
)
analyze = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(analyze)


def main(temp=879):
    legs = {
        "park6": analyze.lbm(RUNS / f"park6_T{temp}" / f"T{temp}"),
        "m3latest": analyze.lbm(RUNS / f"m3latest_T{temp}" / f"T{temp}"),
        "previous": analyze.lbm(PREV / f"T{temp}"),
    }
    of_mass = analyze.read_series(REF / f"{temp}K/ofax/mass_yields.csv")[:, [0, 5]]
    of_mass[:, 1] = 100 * (1 - of_mass[:, 1])
    of_temp = analyze.read_series(REF / f"{temp}K/ofax/temperature_probes_1s.csv")[:, [0, 4]]
    exp_mass = analyze.read_series(REF / f"{temp}K/experiment/massdrop_{temp}K_column.csv")
    exp_mass[:, 1] = 100 * (1 - exp_mass[:, 1])
    exp_temp = analyze.read_series(REF / f"fig3/park_fig3_T{temp}_center.csv", digitized=True)
    changes = np.flatnonzero(np.diff(of_temp[:, 1]) != 0)
    verified_end = int(changes[-1] + 1) if len(changes) else len(of_temp) - 1
    of_temp = of_temp[: verified_end + 1]

    style = {
        "park6": dict(color="tab:purple", lw=2.2, label="park6 (Table 10 published)"),
        "m3latest": dict(color="tab:red", lw=2.0, label="model-3 (same tree)"),
        "previous": dict(color="0.55", lw=1.4, ls=":", label="model-3 (previous tree)"),
        "of": dict(color="tab:orange", lw=2.0, ls="--", label="OpenFOAM ax"),
        "exp": dict(color="black", lw=2.0, label="experiment"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    ax_mass, ax_temp, ax_rate, ax_res = axes.ravel()

    for leg, data in legs.items():
        ax_mass.plot(data["mass_loss"][:, 0], data["mass_loss"][:, 1], **style[leg])
        ax_temp.plot(data["centre"][:, 0], data["centre"][:, 1], **style[leg])
        t = data["mass_loss"][:, 0]
        rate = np.gradient(data["mass_loss"][:, 1], t)
        kernel = np.ones(9) / 9.0
        ax_rate.plot(t, np.convolve(rate, kernel, mode="same"), **style[leg])
    ax_mass.plot(of_mass[:, 0], of_mass[:, 1], **style["of"])
    ax_temp.plot(of_temp[:, 0], of_temp[:, 1], **style["of"])
    ax_mass.plot(exp_mass[:, 0], exp_mass[:, 1], **style["exp"])
    ax_temp.plot(exp_temp[:, 0], exp_temp[:, 1], **style["exp"])

    # dX/dt of the experiment is too noisy to differentiate directly; skip it.
    ax_mass.set_title("879 K: mass loss")
    ax_mass.set_xlabel("Time [s]")
    ax_mass.set_ylabel("Mass loss [%]")
    ax_mass.set_xlim(0, 500)
    ax_mass.legend(fontsize=8, loc="lower right")
    ax_mass.grid(alpha=0.25)

    ax_temp.set_title("879 K: centre solid temperature")
    ax_temp.set_xlabel("Time [s]")
    ax_temp.set_ylabel("Temperature [K]")
    ax_temp.set_xlim(0, 500)
    ax_temp.legend(fontsize=8, loc="lower right")
    ax_temp.grid(alpha=0.25)

    ax_rate.set_title("879 K: mass-loss rate (9-point smoothed)")
    ax_rate.set_xlabel("Time [s]")
    ax_rate.set_ylabel("dX/dt [%/s]")
    ax_rate.set_xlim(0, 200)
    ax_rate.legend(fontsize=8, loc="upper right")
    ax_rate.grid(alpha=0.25)

    for leg, data in legs.items():
        # Same window as the metrics: skip the digitisation's first sample and
        # keep only the span the experiment actually covers.
        mask = (exp_temp[:, 0] >= 1.0) & (exp_temp[:, 0] <= exp_temp[-1, 0])
        residual = np.interp(exp_temp[mask, 0], data["centre"][:, 0], data["centre"][:, 1]) - exp_temp[
            mask, 1
        ]
        ax_res.plot(exp_temp[mask, 0], residual, **style[leg])
    ax_res.axhline(0.0, color="black", lw=0.8, ls="-")
    ax_res.set_title("879 K: centre temperature residual (LBM - experiment)")
    ax_res.set_xlabel("Time [s]")
    ax_res.set_ylabel("$\\Delta T$ [K]")
    ax_res.grid(alpha=0.25)
    ax_res.legend(fontsize=8, loc="upper left")

    for leg, data in legs.items():
        t50 = analyze.crossing(data["mass_loss"])
        ax_mass.plot([t50], [50.0], marker="o", ms=5, mfc=style[leg]["color"], mec="none")
        if leg == "previous":
            continue
        ax_temp.plot(
            [analyze.crossing(data["centre"], 700.0)],
            [700.0],
            marker="D",
            ms=5,
            mfc=style[leg]["color"],
            mec="none",
        )
    ax_mass.axhline(50.0, color="0.4", lw=0.7, ls=":")
    ax_temp.axhline(700.0, color="0.4", lw=0.7, ls=":")

    t50_parts = [f"{name} {analyze.crossing(data['mass_loss']):.1f}" for name, data in legs.items()]
    t50_parts.append(f"OF {analyze.crossing(of_mass):.1f}")
    t50_parts.append(f"exp {analyze.crossing(exp_mass):.1f}")
    t700_parts = [
        f"{name} {analyze.crossing(data['centre'], 700.0):.1f}" for name, data in legs.items()
    ]
    t700_parts.append(f"OF {analyze.crossing(of_temp, 700.0):.1f}")
    t700_parts.append(f"exp {analyze.crossing(exp_temp, 700.0):.1f}")
    fig.text(
        0.5,
        0.928,
        "t50 [s]  " + " | ".join(t50_parts) + "\n" + "T$_{centre}$=700 K [s]  " + " | ".join(t700_parts),
        ha="center",
        va="top",
        fontsize=8.5,
        color="0.15",
    )

    fig.suptitle(
        "Park3 879 K: six-reaction (Table 10, published A) vs model-3 on the same tree\n"
        "properties / geometry / radiation unchanged; experiment as the target, OF ax as reference",
        fontsize=11,
        y=0.995,
    )
    # Explicit margins: tight_layout would reserve space for fig.text and leave a
    # gap between the header block and the panels.
    fig.subplots_adjust(top=0.855, bottom=0.07, left=0.06, right=0.985, hspace=0.33, wspace=0.22)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"visualization_T{temp}.png", dpi=150)
    fig.savefig(OUT / f"visualization_T{temp}.pdf")
    plt.close(fig)
    print(f"[park6] wrote {OUT / f'visualization_T{temp}.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temp", type=int, default=879)
    main(parser.parse_args().temp)
