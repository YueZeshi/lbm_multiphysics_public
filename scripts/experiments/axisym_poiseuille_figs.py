"""Generate validation figures for the axisymmetric-LBM Poiseuille prototype.

Reads the CSVs written by ``axisym_poiseuille_numpy.py`` /
``axisym_poiseuille_battery.py`` from ``output_axisym_numpy/`` and writes
``profiles.png`` / ``refinement.png`` / ``convergence.png``.

Usage:
    python scripts/experiments/axisym_poiseuille_figs.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "output_axisym_numpy"
COLORS = {"reis": "tab:blue", "zhou": "tab:red"}


def apex(csv: Path) -> tuple[float, float]:
    """Parabola apex of the numeric and analytic columns of a profile CSV."""
    d = np.loadtxt(csv, delimiter=",", skiprows=1)
    r, un, ua = d[:, 0], d[:, 1], d[:, 2]
    cn = np.polyfit(r * r, un, 1)
    ca = np.polyfit(r * r, ua, 1)
    return cn[1], ca[1]


def profiles():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    for ax, case in zip(axes, ("repo", "paper")):
        for scheme in ("reis", "zhou"):
            d = np.loadtxt(OUT / f"profile_{case}_{scheme}.csv", delimiter=",", skiprows=1)
            r, un, ua = d[:, 0], d[:, 1], d[:, 2]
            ax.plot(r / r.max(), un, "o", ms=3.5, color=COLORS[scheme], label=f"{scheme} (num)")
            if scheme == "zhou":
                rr = np.linspace(0, 1, 100)
                ax.plot(rr, ua.max() * (1 - rr**2), "k-", lw=1.2, label="analytic")
        errs = {}
        for scheme in ("reis", "zhou"):
            un_max, ua_max = apex(OUT / f"profile_{case}_{scheme}.csv")
            errs[scheme] = (un_max - ua_max) / ua_max
        ax.set_xlabel("r / R")
        ax.set_ylabel("u_x")
        ax.set_title(
            f"{case}: "
            f"umax err reis={errs['reis']:+.1e}, zhou={errs['zhou']:+.1e}"
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "profiles.png")


def refinement():
    fig, ax = plt.subplots(figsize=(5.2, 4.0), dpi=130)
    nrs = np.array([20, 40, 80])
    for scheme in ("reis", "zhou"):
        err = []
        for nr in nrs:
            un, ua = apex(OUT / f"profile_refine{nr}_{scheme}.csv")
            err.append(abs((un - ua) / ua))
        ax.loglog(nrs, err, "o-", color=COLORS[scheme], label=f"{scheme} |umax rel err|")
    ax.loglog(nrs, err[0] * (nrs[0] / nrs) ** 2, "k--", lw=1, label="O(nr$^{-2}$)")
    ax.set_xlabel("nr (radial cells)")
    ax.set_ylabel("|umax relative error|")
    ax.set_title("Spatial refinement (nu=0.2, g=2e-5)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "refinement.png")


def convergence():
    fig, ax = plt.subplots(figsize=(5.2, 4.0), dpi=130)
    for scheme in ("reis", "zhou"):
        d = np.loadtxt(OUT / f"convergence_repo_{scheme}.csv", delimiter=",", skiprows=1)
        _, ua = apex(OUT / f"profile_repo_{scheme}.csv")
        ax.semilogx(
            d[:, 0] + 1,
            d[:, 1] / ua,
            "-",
            color=COLORS[scheme],
            label=f"{scheme} umax/umax_ana",
        )
    ax.axhline(1.0, color="k", lw=1, ls="--")
    ax.set_xlabel("step")
    ax.set_ylabel("umax / umax_analytic")
    ax.set_title("Convergence (repo case)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png")


if __name__ == "__main__":
    profiles()
    refinement()
    convergence()
    print(f"figures -> {OUT}")
