r"""Figures for the LTNE pure-diffusion oracle run.

Reads tests/docs/experiments/figs/ltne_pure_diffusion/ltne_pure_diffusion.json
(written by scripts/experiments/ltne_pure_diffusion_oracle.py) and renders:

    fig1_L1_relaxation.png   0-D two-temperature relaxation, all h rungs
    fig2_L2_mode.png         single-mode amplitude decay vs closed form
    fig3_L2b_ladder.png      space convergence + the float32 solid-signal floor
    fig4_summary.png         L1 scoreboard (per-step ratio + residual)
    fig5_L2c_dt_ladder.png   time convergence: splitting error vs dt

Run:
    .venv/Scripts/python.exe scripts/experiments/ltne_pure_diffusion_plot.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(
    ROOT, "tests", "docs", "experiments", "figs", "ltne_pure_diffusion"
)
JSON = os.path.join(OUT, "ltne_pure_diffusion.json")

BLUE = "#1E4FA8"
RED = "#D9534F"
GREY = "#4A5568"
YELLOW = "#FFC107"


def _load() -> dict:
    with open(JSON, "r", encoding="utf-8") as fh:
        return json.load(fh)


def fig1(data: dict) -> None:
    rows = data["l1_lumped"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for r in rows:
        t = np.array(r["times"])
        num = np.abs(np.array(r["dT_num"]))
        ana = np.array(r["dT_ana"])
        ax[0].semilogy(t, num, "o", ms=3, color=BLUE, alpha=0.75)
        ax[0].semilogy(t, ana, "-", lw=1.4, color=RED)
    ax[0].set_xlabel("t [s]")
    ax[0].set_ylabel("|Tf - Ts| [K]")
    ax[0].set_title("0-D LTNE relaxation: solver (dots) vs closed form (lines)")
    ax[0].grid(alpha=0.3, which="both")

    # The step ratio is the hard test: q is integrated analytically over the
    # step, so EVERY step must multiply dT by exactly exp(-a) whatever the
    # stiffness.  The fitted-slope number is resolution limited on the stiffest
    # rung (only ~8 samples per relaxation time), so it is plotted as context.
    a = [r["a_step"] for r in rows]
    e_step = [abs(r["step_ratio_err"]) for r in rows]
    e_fit = [abs(r["rate_rel_err"]) for r in rows]
    ax[1].loglog(a, e_step, "s-", color=BLUE, label="per-step dT ratio vs exp(-a)")
    ax[1].loglog(a, e_fit, "^--", color=GREY, alpha=0.8,
                 label="fitted decay rate (fit-resolution limited)")
    ax[1].axhline(1e-4, color=RED, ls=":", lw=1, label="1e-4")
    ax[1].set_xlabel("a = dt*h*(1/Cf + 1/Cs)  (stiffness per step)")
    ax[1].set_ylabel("relative error")
    ax[1].set_title("Exchange is an exact exponential integrator (a=2 is past\n"
                    "explicit blow-up for q = h*dT*dt)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_L1_relaxation.png"), dpi=170)
    plt.close(fig)


def fig2(data: dict) -> None:
    rows = [r for r in data["l2_mode"]]
    n = len(rows)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows), squeeze=False)
    for idx, r in enumerate(rows):
        ax = axes[idx // ncols][idx % ncols]
        t = np.array(r["times"])
        ax.plot(t, r["num_f"], "o", ms=3, color=BLUE, label="Tf numeric")
        ax.plot(t, r["ana_f"], "-", lw=1.5, color=BLUE, alpha=0.6, label="Tf closed form")
        ax.plot(t, r["num_s"], "s", ms=3, color=RED, label="Ts numeric")
        ax.plot(t, r["ana_s"], "--", lw=1.5, color=RED, alpha=0.6, label="Ts closed form")
        ax.set_title(
            f"h = {r['h']:.0e} W/(m3 K)   rms_TF = {r['rms_rel_TF']:.2e}"
        )
        ax.set_xlabel("t [s]")
        ax.set_ylabel("mode amplitude [K]")
        ax.grid(alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle(
        "LTNE single mode: coupled diffusion + exchange vs closed form (2x2 exp(Mt))",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "fig2_L2_mode.png"), dpi=170)
    plt.close(fig)


def fig3(data: dict) -> None:
    bal = data.get("l2b_ladder_balanced", [])
    cold = data.get("l2b_ladder_cold_solid", [])
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))

    dx = np.array([r["dx"] for r in bal])
    f = np.array([r["rms_TF"] for r in bal])
    s = np.array([r["rms_TS_own"] for r in bal])
    ax[0].loglog(dx, f, "o-", color=BLUE, label="Tf (relative to 200 K)")
    ax[0].loglog(dx, s, "s-", color=RED, label="Ts (relative to its own amplitude)")
    if len(dx) >= 2:
        ax[0].loglog(dx, f[0] * (dx / dx[0]) ** 2, "--", color=GREY,
                     label=r"$\sim dx^2$ reference")
    for xv, yv, lbl in zip(dx, f, [f"{v:.1e}" for v in f]):
        ax[0].annotate(lbl, (xv, yv), textcoords="offset points",
                       xytext=(0, 8), fontsize=7, color=BLUE, ha="center")
    ax[0].set_xlabel("dx [m]  (dt scaled as dx^2 so D_lu stays fixed)")
    ax[0].set_ylabel("RMS mode-amplitude error (relative)")
    ax[0].set_title("Space convergence, solid mode amplitude 100 K")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, which="both")

    # Same ladder with a COLD solid: the gas only drives a ~0.09 K solid mode,
    # which is ~3000 float32 ULP wide at the 600 K base.  Its error stops
    # converging and goes non-monotone -- a test-design floor, not a scheme defect.
    if cold:
        dxc = np.array([r["dx"] for r in cold])
        sc = np.array([r["rms_TS_own"] for r in cold])
        ax[1].loglog(dxc, sc, "s-", color=RED,
                     label="Ts, cold solid (|ana_s|max = 0.09 K)")
        ax[1].loglog(dx, s, "o-", color=BLUE,
                     label="Ts, solid amplitude 100 K")
        if len(dx) >= 2:
            ax[1].loglog(dx, s[0] * (dx / dx[0]) ** 2, "--", color=GREY,
                         label=r"$\sim dx^2$ reference")
        q = data.get("quantization", {})
        ax[1].set_title(
            "Solid signal vs the float32 floor\n"
            f"ULP(600 K) = {q.get('ulp_K_at_600K', float('nan')):.2e} K, "
            f"Cs/Cf = {q.get('Cs_over_Cf', float('nan')):.0f}"
        )
        ax[1].set_xlabel("dx [m]")
        ax[1].set_ylabel("Ts RMS error (relative to its own amplitude)")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_L2b_ladder.png"), dpi=170)
    plt.close(fig)

    # Coupling sweep panel (kept as its own figure row for legibility)
    fig2b, axb = plt.subplots(figsize=(11, 4.2))
    hs = [r["h"] for r in data["l2_mode"]]
    ef = [r["rms_rel_TF"] for r in data["l2_mode"]]
    es = [r["rms_TS_own"] for r in data["l2_mode"]]
    de = [r["energy_drift"] for r in data["l2_mode"]]
    x = np.arange(len(hs))
    axb.bar(x - 0.26, ef, 0.26, color=BLUE, label="RMS Tf")
    axb.bar(x, es, 0.26, color=RED, label="RMS Ts (own amplitude)")
    axb.bar(x + 0.26, de, 0.26, color=YELLOW, label="energy drift")
    axb.set_yscale("log")
    axb.set_xticks(x)
    axb.set_xticklabels([f"{h:.0e}" for h in hs])
    axb.set_xlabel("h [W/(m^3 K)]")
    axb.set_ylabel("relative error")
    axb.set_title("Coupling sweep: accuracy and energy conservation")
    axb.legend(fontsize=8)
    axb.grid(alpha=0.3, axis="y")
    fig2b.tight_layout()
    fig2b.savefig(os.path.join(OUT, "fig3b_coupling_sweep.png"), dpi=170)
    plt.close(fig2b)


def fig4(data: dict) -> None:
    rows = data["l1_lumped"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    labels = [f"h={r['h']:.0e}\na={r['a_step']:.2e}" for r in rows]
    step = [abs(r["step_ratio_err"]) for r in rows]
    res = [r["max_rel_err_TF"] for r in rows]
    fit = [abs(r["rate_rel_err"]) for r in rows]
    x = np.arange(len(rows))
    ax.bar(x - 0.26, step, 0.26, color=BLUE,
           label="per-step ratio vs exp(-a)  (hard test)")
    ax.bar(x, res, 0.26, color=RED,
           label="trajectory residual (phase-corrected)")
    ax.bar(x + 0.26, fit, 0.26, color=GREY, alpha=0.8,
           label="fitted decay rate (resolution limited)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("relative error")
    ax.set_title("L1 scoreboard: 0-D LTNE exchange against the closed form\n"
                 "(a = 2.0 is past the explicit-integrator blow-up)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_summary.png"), dpi=170)
    plt.close(fig)


def fig5(data: dict) -> None:
    lad = data.get("l2c_dt_ladder", [])
    if not lad:
        return
    dt = np.array([r["dt"] for r in lad])
    f = np.array([r["rms_TF"] for r in lad])
    s = np.array([r["rms_TS_own"] for r in lad])
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.loglog(dt, f, "o-", color=BLUE, label="Tf error")
    ax.loglog(dt, s, "s-", color=RED, label="Ts error (own amplitude)")
    if len(dt) >= 2:
        ax.loglog(dt, f[0] * (dt / dt[0]), "--", color=GREY,
                  label=r"$\sim dt$ reference (operator splitting)")
    ax.set_xlabel("dt [s]   (h = 1e5, so lambda*dt = 0.20 / 0.10 / 0.05)")
    ax.set_ylabel("RMS mode-amplitude error (relative)")
    ax.set_title("Time convergence at stiff coupling: Tf error is O(dt) splitting,\n"
                 "Ts error is dt-independent (it is the dx^2 space error)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_L2c_dt_ladder.png"), dpi=170)
    plt.close(fig)


def main() -> int:
    if not os.path.exists(JSON):
        print(f"missing {JSON}; run ltne_pure_diffusion_oracle.py first")
        return 1
    data = _load()
    fig1(data)
    fig2(data)
    fig3(data)
    fig4(data)
    fig5(data)
    for f in sorted(os.listdir(OUT)):
        if f.endswith(".png"):
            print("wrote", os.path.join(OUT, f))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
