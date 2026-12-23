r"""Figures for the ax LTNE oracles.

Reads
    tests/docs/experiments/figs/ltne_ax/ltne_ax.json        (exchange + modes at rest)
    tests/docs/experiments/figs/ltne_ax/ltne_ax_flow.json   (porous + through-flow)
    tests/docs/experiments/figs/ltne_pure_diffusion/ltne_pure_diffusion.json  (2D, for parity)

and renders fig1..fig5 into tests/docs/experiments/figs/ltne_ax/.

    fig1  A1  0-D exchange in ax, with 2D parity
    fig2  A2  radial J0 mode + dx ladder
    fig3  A3  axial cosine mode, ax vs 2D parity
    fig4  B1/B1L uniform relaxation under porous plug flow and laminar flow
    fig5  B2  equilibrium wave: retardation + composite diffusivity + lock sweep

Run:
    .venv/Scripts/python.exe scripts/experiments/ltne_ax_plot.py
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AX = os.path.join(ROOT, "tests", "docs", "experiments", "figs", "ltne_ax")
TWO_D = os.path.join(
    ROOT, "tests", "docs", "experiments", "figs", "ltne_pure_diffusion",
    "ltne_pure_diffusion.json")

BLUE = "#1E4FA8"
RED = "#D9534F"
GREY = "#4A5568"
TEAL = "#2A9D8F"
YELLOW = "#FFC107"


def _load(p):
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def fig1(ax, two_d):
    rows = ax["a1_exchange"]
    fig, axx = plt.subplots(1, 2, figsize=(13.5, 4.8))

    for r in rows:
        t = np.array(r["times"])
        d = np.abs(np.array(r["dT_num"]))
        axx[0].semilogy(t, d, "o", ms=2.5, color=BLUE, alpha=0.7)
        axx[0].semilogy(t, np.abs(np.array(r["dT_ana"])), "-", lw=1.3, color=RED)
    axx[0].set_xlabel("t [s]")
    axx[0].set_ylabel("|Tf - Ts| [K]")
    axx[0].set_title("A1  0-D exchange in ax: solver (dots) vs closed form (lines)")
    axx[0].grid(alpha=0.3, which="both")

    a = [r["a_step"] for r in rows]
    e = [abs(r["step_ratio_err"]) for r in rows]
    axx[1].loglog(a, e, "s-", color=BLUE, label="ax: per-step ratio vs exp(-a)")
    if two_d and two_d.get("l1_lumped"):
        r2 = two_d["l1_lumped"]
        axx[1].loglog([r["a_step"] for r in r2],
                      [abs(r["step_ratio_err"]) for r in r2],
                      "o--", color=TEAL, alpha=0.9, label="2D: same test (parity)")
    axx[1].axhline(1e-4, color=RED, ls=":", lw=1, label="1e-4")
    axx[1].set_xlabel("a = dt*h*(1/Cf + 1/Cs)")
    axx[1].set_ylabel("relative error")
    axx[1].set_title("A1  exact exponential integrator, a up to 2.0\n"
                     "(explicit q = h*dT*dt blows up past a = 2)")
    axx[1].legend(fontsize=8)
    axx[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(AX, "fig1_A1_exchange.png"), dpi=170)
    plt.close(fig)


def fig2(ax):
    rows = ax["a2_radial"]
    fig = plt.figure(figsize=(14, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0])

    a0 = fig.add_subplot(gs[0, 0])
    for r in rows:
        t = np.array(r["times"])
        a0.plot(t, r["num_f"], "o", ms=2.5, color=BLUE, label="Tf numeric")
        a0.plot(t, r["ana_f"], "-", lw=1.4, color=RED, label="Tf closed form")
        a0.plot(t, r["num_s"], "s", ms=2.5, color=RED, alpha=0.7, label="Ts numeric")
        a0.plot(t, r["ana_s"], "--", lw=1.4, color=GREY, label="Ts closed form")
    a0.set_title(f"A2  radial J0 mode, h={rows[0]['h']:.0e}\n"
                 f"lambda={rows[0]['k_or_lambda']:.1f} 1/m, R={rows[0]['R']} m")
    a0.set_xlabel("t [s]")
    a0.set_ylabel("mode amplitude [K]")
    a0.grid(alpha=0.3)
    a0.legend(fontsize=7)

    a1 = fig.add_subplot(gs[0, 1])
    r = rows[-1]
    rr = np.array(r["r"])
    prof = np.array(r["profile_num_f"])
    a1.plot(rr * 1e3, prof, "o-", ms=3, color=BLUE, label="Tf profile (numeric)")
    from scipy.special import j0  # noqa: E402
    lam = r["k_or_lambda"]
    amp = r["num_f"][-1]
    a1.plot(rr * 1e3, amp * j0(lam * rr), "-", lw=1.4, color=RED,
            label="J0(lambda r) closed form")
    a1.set_xlabel("r [mm]")
    a1.set_ylabel("Tf - 600 K [K]")
    a1.set_title("A2  radial shape at the last sample")
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)

    lad = ax["a2_radial_ladder"]
    a2 = fig.add_subplot(gs[0, 2])
    dx = np.array([r["dx"] for r in lad])
    f = np.array([r["rms_TF"] for r in lad])
    s = np.array([r["rms_TS_own"] for r in lad])
    a2.loglog(dx, f, "o-", color=BLUE, label="Tf")
    a2.loglog(dx, s, "s-", color=RED, label="Ts (own amplitude)")
    if len(dx) >= 2:
        a2.loglog(dx, f[0] * (dx / dx[0]) ** 2, "--", color=GREY,
                  label=r"$\sim dx^2$")
    a2.set_xlabel("dx [m]")
    a2.set_ylabel("RMS amplitude error")
    a2.set_title("A2b  radial dx ladder\n(ratio "
                 f"{f[0]/f[-1]:.1f}x for {dx[0]/dx[-1]:.0f}x refinement)")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(AX, "fig2_A2_radial.png"), dpi=170)
    plt.close(fig)


def fig3(ax, two_d):
    rows = ax["a3_axial"]
    fig, axx = plt.subplots(1, 2, figsize=(13.5, 4.8))
    r = rows[0]
    t = np.array(r["times"])
    axx[0].plot(t, r["num_f"], "o", ms=2.5, color=BLUE, label="Tf numeric (ax)")
    axx[0].plot(t, r["ana_f"], "-", lw=1.4, color=RED, label="Tf closed form")
    axx[0].plot(t, r["num_s"], "s", ms=2.5, color=RED, alpha=0.7, label="Ts numeric (ax)")
    axx[0].plot(t, r["ana_s"], "--", lw=1.4, color=GREY, label="Ts closed form")
    axx[0].set_xlabel("t [s]")
    axx[0].set_ylabel("mode amplitude [K]")
    axx[0].set_title(f"A3  axial cosine mode in ax (h={r['h']:.0e}), "
                     f"k={r['k_or_lambda']:.1f} 1/m")
    axx[0].grid(alpha=0.3)
    axx[0].legend(fontsize=8)

    # cross-format parity: same test in 2D
    if two_d and two_d.get("l2_mode"):
        r2 = two_d["l2_mode"]
        hs = [x["h"] for x in rows]
        ef_ax = [x["rms_rel_TF"] for x in rows]
        es_ax = [x["rms_TS_own"] for x in rows]
        # 2D rungs are 0/3e2/1e3/3e3/1e4/1e5 -- match by nearest h
        ef_2d, es_2d = [], []
        for h in hs:
            best = min(r2, key=lambda x: abs(x["h"] - h))
            ef_2d.append(best["rms_rel_TF"])
            es_2d.append(best["rms_TS_own"])
        x = np.arange(len(hs))
        axx[1].bar(x - 0.2, ef_ax, 0.4, color=BLUE, label="ax: RMS Tf")
        axx[1].bar(x + 0.2, ef_2d, 0.4, color=TEAL, alpha=0.85, label="2D: RMS Tf")
        axx[1].set_yscale("log")
        axx[1].set_xticks(x)
        axx[1].set_xticklabels([f"{h:.0e}" for h in hs])
        axx[1].set_xlabel("h [W/(m^3 K)]")
        axx[1].set_ylabel("RMS mode-amplitude error")
        axx[1].set_title("A3  cross-format parity: ax vs the validated 2D line\n"
                         "(same physical setup, same closed form)")
        axx[1].legend(fontsize=8)
        axx[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(AX, "fig3_A3_axial_parity.png"), dpi=170)
    plt.close(fig)


def fig4(flow):
    """B1/B1L: uniform two-temperature relaxation while the bed is flowing."""
    fig, axx = plt.subplots(1, 3, figsize=(15.5, 4.6))

    for k, (key, title) in enumerate([
            ("b1_uniform_porous", "B1  porous plug flow (Dc=1e7, eps=0.6)"),
            ("b1l_uniform_laminar", "B1L  laminar Poiseuille flow (Dc=0)")]):
        a = axx[k]
        for r in flow[key]:
            t = np.array(r["times"])
            d = np.abs(np.array(r["dT_num"]))
            scale = max(abs(d[0]), 1e-12)
            floor = scale * 1e-8
            a.semilogy(t, np.maximum(d, floor), "o", ms=2.5, color=BLUE,
                       alpha=0.75, label=f"h={r['h']:.0e}")
            lam = r["lambda_theory"]
            a.semilogy(t, np.maximum(scale * np.exp(-lam * t), floor), "-",
                       lw=1.2, color=RED, alpha=0.85)
        a.set_xlabel("t [s]")
        a.set_ylabel("|Tf - Ts| [K]")
        a.set_title(f"{title}\n"
                    f"ubar={flow[key][0]['ubar']:.3e} m/s "
                    f"(Co={flow[key][0]['Courant']:.3f})")
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=7, loc="upper right")

    # velocity profiles: measured vs analytic
    a = axx[2]
    lam_row = next(r for r in flow["b1l_uniform_laminar"]
                   if "poiseuille" in r)
    por_row = flow["b1_uniform_porous"][0]
    r_mm = np.array(lam_row["r_field"]) * 1e3
    a.plot(r_mm, lam_row["vz_profile"], "o", ms=4, color=BLUE,
           label="measured (laminar)")
    a.plot(r_mm, lam_row["poiseuille"]["profile"], "-", lw=1.4, color=RED,
           label="eps*Hagen-Poiseuille")
    a.plot(np.array(por_row["r_field"]) * 1e3, por_row["vz_profile"], "s",
           ms=4, color=TEAL, label="measured (porous plug)")
    a.set_xlabel("r [mm]")
    a.set_ylabel("u_z [LU]")
    p = lam_row["poiseuille"]
    a.set_title("velocity field of the two lanes\n"
                f"u_max err {p['u_max_rel_err']:.2%}, "
                f"ubar err {p['ubar_rel_err']:.2%}, "
                f"profile rms {p['profile_rms_rel_err']:.2%}\n"
                f"(solver reports eps*v: measured scale "
                f"{p.get('porosity_scale_meas', float('nan')):.3f} "
                f"vs eps={p.get('eps', float('nan'))})")
    a.grid(alpha=0.3)
    a.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(AX, "fig4_B1_uniform_under_flow.png"), dpi=170)
    plt.close(fig)


def fig5(flow):
    """B2: the equilibrium wave -- retardation and composite diffusivity."""
    rows = [r for r in flow["b2_equilibrium_wave"] if r["h"] > 0]
    if not rows:
        return
    fig, axx = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # panel 1: mode magnitude vs time, every rung, against the exact theory
    a = axx[0]
    for r in rows:
        t = np.array(r["times"])
        m = np.maximum(np.array(r["te_mag"]), 1e-3)
        a.semilogy(t, m, "o", ms=2.5, alpha=0.75, color=BLUE,
                   label=f"h={r['h']:.0e}")
    r0 = rows[-1]
    t = np.array(r0["times"])
    a.semilogy(t, r0["te_mag"][0]
               * np.exp(-r0["alpha_exact"] * r0["k"] ** 2 * t),
               "-", lw=1.5, color=RED,
               label=r"exact eigenvalue at h=1e6")
    a.set_xlabel("t [s]")
    a.set_ylabel("|Te mode| [K]")
    a.set_title("B2  equilibrium-mode magnitude\n(cs/cf=10, reduced on purpose)")
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=7)

    # panel 2: unwrapped phase of the strongest rung against the theory slope
    a = axx[1]
    ph = np.unwrap(np.arctan2(r0["te_phase"], r0["te_amp"]))
    a.plot(t, ph, "o", ms=3, color=BLUE, label="unwrapped phase (numeric)")
    a.plot(t, r0["k"] * r0["u_e_theory"] * t, "-", lw=1.4, color=RED,
           label=f"theory k*u_e, u_e={r0['u_e_theory']:.3e} m/s")
    a.plot(t, r0["k"] * r0["u_e_fit"] * t, "--", lw=1.2, color=GREY,
           label=f"fit u_e={r0['u_e_fit']:.3e} m/s")
    a.set_xlabel("t [s]")
    a.set_ylabel("phase [rad]")
    a.set_title(f"B2  phase advance at h={r0['h']:.0e}\n"
                f"ubar={r0['ubar']:.3e} m/s -> retardation "
                f"{r0['retardation']:.3f} (1/(1+Cs/Cf))")
    a.grid(alpha=0.3)
    a.legend(fontsize=7)

    # panel 3: both observables against the EXACT continuum eigenvalue
    a = axx[2]
    allr = flow["b2_equilibrium_wave"]
    lk = np.array([max(r["lock_ratio"], 1e-3) for r in allr])
    # the phase-velocity ratio is meaningless where the exact wave is itself
    # ~0 (h <= 1e3: the slow root is the stationary solid mode), so those
    # rungs are masked out rather than plotted as noise
    uv = np.array([(r["u_e_fit"] / r["u_e_exact"])
                   if (r["h"] > 0 and r["u_e_exact"] > 0.02 * r["u_e_theory"])
                   else np.nan for r in allr])
    av = np.array([r["alpha_fit"] / r["alpha_exact"] for r in allr])
    a.semilogx(lk, uv, "s-", color=BLUE,
               label=r"$u_e^{fit}/u_e^{exact}$  (phase velocity)")
    a.semilogx(lk, av, "o-", color=TEAL,
               label=r"$\alpha^{fit}/\alpha^{exact}$  (decay rate)")
    a.axhline(1.0, color=RED, ls=":", lw=1.2)
    for r, x, y in zip(allr, lk, av):
        a.annotate(f"h={r['h']:.0e}", (x, y), fontsize=7,
                   textcoords="offset points", xytext=(4, 4))
    a.set_xlabel(r"lock ratio $= \lambda\,dt / (u\,dt/dx)$")
    a.set_ylabel("measured / exact")
    a.set_title("B2  exact continuum eigen-decomposition\n"
                "reproduced at every coupling strength\n"
                r"($u_e=C_fu/(C_f+C_s)$ is the $h\to\infty$ asymptote)")
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(AX, "fig5_B2_equilibrium_wave.png"), dpi=170)
    plt.close(fig)


def main() -> int:
    p_ax = os.path.join(AX, "ltne_ax.json")
    p_fl = os.path.join(AX, "ltne_ax_flow.json")
    if not os.path.exists(p_ax):
        print(f"missing {p_ax}; run ltne_ax_oracle.py first")
        return 1
    ax = _load(p_ax)
    two_d = _load(TWO_D) if os.path.exists(TWO_D) else None
    flow = _load(p_fl) if os.path.exists(p_fl) else None
    fig1(ax, two_d)
    fig2(ax)
    fig3(ax, two_d)
    if flow:
        fig4(flow)
        fig5(flow)
    for f in sorted(os.listdir(AX)):
        if f.endswith(".png"):
            print("wrote", os.path.join(AX, f))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
