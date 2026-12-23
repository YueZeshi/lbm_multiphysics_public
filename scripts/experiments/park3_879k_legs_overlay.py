"""879 K park3: overlay every LBM leg of the property-alignment study against
OpenFOAM ax and the Park experiment.

Usage
-----
    ./.venv/Scripts/python.exe scripts/experiments/park3_879k_legs_overlay.py \\
        --legs base ofp ofp_f033 ofp_k341 ofp_an ofp_nox ofp500 --out _tmp/figs_879/overlay.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from park3_879k_ofax_compare import (  # noqa: E402
    read_lbm_ckpt,
    read_lbm_sampling,
    read_of,
    read_exp,
)

ROOT = Path(__file__).resolve().parents[2]

STYLE = {
    "base": ("tab:blue", "-", "base (shipped)"),
    "ofp": ("tab:red", "-", "ofp: OF-aligned props"),
    "ofp500": ("tab:red", "-", "ofp (500 s)"),
    "ofp_f033": ("tab:orange", "--", "ofp, f=0.33"),
    "ofp_k341": ("tab:purple", "--", "ofp, k=0.341"),
    "ofp_an": ("tab:brown", "-.", "ofp, analyticSphere"),
    "ofp_nox": ("tab:green", ":", "ofp, h=0"),
    "ofp_sc": ("tab:cyan", "-", "ofp, digital sphere"),
    "ofp_sc_b1": ("tab:green", "-", "ofp, band on digital sphere"),
    "ofp_sc_b2": ("tab:olive", "-", "ofp, band on digital sphere (power-matched)"),
    "ofp_sc_b3": ("tab:pink", "-", "ofp, 2mm band on digital sphere"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("_tmp/figs_879/overlay.png"))
    args = ap.parse_args()

    of, exp = read_of(), read_exp()
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.0))

    a = ax[0]
    a.plot(exp["t_X"], exp["X"], "k-", lw=2.5, label="experiment (mass drop)")
    a.plot(of["t"], of["X"], "--", color="0.4", lw=2.5, label="OpenFOAM ax")
    a = ax[1]
    a.plot(exp["t_T"], exp["Ts_center"], "k-", lw=2.5, label="exp centre")
    a.plot(of["probe_t"], of["Ts_center"], "--", color="0.4", lw=2.5,
           label="OF centre (r=0.4 mm)")
    a = ax[2]
    a.plot(of["t"], of["Ts_avg"], "--", color="0.4", lw=2.5, label="OF Ts_avg (mass wtd)")

    for tag in args.legs:
        col, ls, lab = STYLE.get(tag, (None, "-", tag))
        s = ROOT / "runs" / f"sampling_ax_T879_{tag}"
        c = ROOT / "runs" / f"ckpt_ax_T879_{tag}"
        if not s.exists():
            print(f"  skip {tag}: no {s}")
            continue
        lbm = read_lbm_sampling(s)
        ax[0].plot(lbm["t"], lbm["X"], color=col, ls=ls, lw=1.8, label=lab)
        if "TS_center" in lbm:
            ax[1].plot(*lbm["TS_center"], color=col, ls=ls, lw=1.8, label=lab)
        if c.exists():
            ck = read_lbm_ckpt(c, (250.0, 2300.0))
            ax[2].plot(ck["t"], ck["Ts_mw"], color=col, ls=ls, lw=1.8, label=lab)

    ax[0].set_title("Conversion X(t) — 879 K")
    ax[0].set_ylabel("conversion [%]")
    ax[1].set_title("Solid centre temperature")
    ax[1].set_ylabel("T [K]")
    ax[2].set_title("Mass-weighted solid temperature")
    ax[2].set_ylabel("T [K]")
    for a in ax:
        a.set_xlabel("t [s]")
        a.grid(alpha=0.3)
        a.legend(fontsize=7.5)
    fig.suptitle("park3 ax 879 K — LBM legs vs OpenFOAM ax vs experiment", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
