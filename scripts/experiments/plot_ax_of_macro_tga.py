"""Plot the ax macro-TGA leg against porousGasificationFoam + Park experiment.

Benchmark panel set for the 688 K Park macro-TGA family:
  (a) Y_solid(t) = m_total/m0     — LBM leg vs of3d vs ofax vs experiment
  (b) char/m0(t)                  — LBM vs of3d vs ofax
  (c) solid temperature probes    — center + near-surface, LBM vs of3d vs ofax
  (d) volatiles (tar+syngas)/m0   — LBM vs OF m_gas_plus_tar_m0

Data sources (all archived, no re-simulation):
  LBM: data/benchmark/ax_macro_tga_legs/<leg>/*.csv   (runner sampling, kg / K)
  OF : data/reference/park_macro_tga/688K/{of3d,ofax}/*  (1 s resolution)
  exp: data/reference/park_macro_tga/688K/experiment/massdrop_688K_column.csv

Usage:
    .venv/Scripts/python.exe scripts/experiments/plot_ax_of_macro_tga.py \
        [--leg ax688_long1200_ofEa]
Output: <leg>/bench_vs_OF.png + anchor crossing table on stdout.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LEGS = os.path.join(ROOT, "data", "benchmark", "ax_macro_tga_legs")
REF = os.path.join(ROOT, "data", "reference", "park_macro_tga", "688K")


def read_csv(path):
    """Runner/reference CSV: skip leading '#' comment lines, header, 1st col=t."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith('"#'):
                continue
            parts = line.strip().split(",")
            if len(parts) < 2 or parts[0] in ("t (s)", "time_s"):
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    return np.asarray(rows)


def crossing(t, y, level):
    """First downward crossing of `level`, linearly interpolated (anchor口径)."""
    for k in range(1, len(t)):
        if y[k - 1] >= level > y[k]:
            return t[k - 1] + (y[k - 1] - level) / (y[k - 1] - y[k]) * (t[k] - t[k - 1])
    return float("nan")


def col(rows, idx):
    return rows[:, 0], rows[:, idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", default="ax688_long1200_ofEa")
    args = ap.parse_args()
    leg = os.path.join(LEGS, args.leg)

    # ── LBM leg ──────────────────────────────────────────────────────────
    lb_wood = read_csv(os.path.join(leg, "wood_S_global_integral.csv"))
    lb_inter = read_csv(os.path.join(leg, "intermediate_S_global_integral.csv"))
    lb_char = read_csv(os.path.join(leg, "char_S_global_integral.csv"))
    lb_tar = read_csv(os.path.join(leg, "tar_S_global_integral.csv"))
    lb_syn = read_csv(os.path.join(leg, "syngas_S_global_integral.csv"))
    lb_tsc = read_csv(os.path.join(leg, "TS_center_point.csv"))
    lb_tss = read_csv(os.path.join(leg, "TS_surface_point.csv"))
    m0 = lb_wood[0, 1]                      # t=0 wood = m0 (7-digit m0 repro)
    t_lb = lb_wood[:, 0]
    y_solid_lb = ((lb_wood[:, 1] + lb_inter[:, 1] + lb_char[:, 1])
                  / m0)
    # align the auxiliary series onto the wood sampling grid
    def on_grid(t_src, v_src):
        return np.interp(t_lb, t_src, v_src)
    char_lb = on_grid(lb_char[:, 0], lb_char[:, 1]) / m0
    vol_lb = (on_grid(lb_tar[:, 0], lb_tar[:, 1])
              + on_grid(lb_syn[:, 0], lb_syn[:, 1])) / m0
    tsc_lb = on_grid(lb_tsc[:, 0], lb_tsc[:, 1])
    tss_lb = on_grid(lb_tss[:, 0], lb_tss[:, 1])

    # ── OF 3-D / axisymmetric ────────────────────────────────────────────
    of = {}
    for side in ("of3d", "ofax"):
        my = read_csv(os.path.join(REF, side, "mass_yields.csv"))
        tp = read_csv(os.path.join(REF, side, "temperature_probes_1s.csv"))
        of[side] = {
            "t": my[:, 0], "ys": my[:, 5], "char": my[:, 8],
            "vol": my[:, 9],
            "tsc": tp[:, 0], "Ts_c": tp[:, 4], "Ts_s": tp[:, 6],
        }
    # ── experiment ───────────────────────────────────────────────────────
    exp = read_csv(os.path.join(REF, "experiment", "massdrop_688K_column.csv"))

    # ── anchor crossing table ────────────────────────────────────────────
    print(f"\n=== {args.leg}  vs  porousGasificationFoam 688 K + Park exp ===")
    print(f"{'criterion':22s} {'LBM':>8s} {'of3d':>8s} {'ofax':>8s} {'exp':>8s} "
          f"{'LBM/of3d':>9s}")
    for level in (0.90, 0.75, 0.50, 0.25):
        r = [crossing(t_lb, y_solid_lb, level),
             crossing(of["of3d"]["t"], of["of3d"]["ys"], level),
             crossing(of["ofax"]["t"], of["ofax"]["ys"], level),
             crossing(exp[:, 0], exp[:, 1], level)]
        tag = "—" if np.isnan(r[3]) else f"{r[3]:8.1f}"
        print(f"Y_solid<={level:.2f} [s]   {r[0]:8.1f} {r[1]:8.1f} "
              f"{r[2]:8.1f} {tag:>8s} {r[0]/r[1]:9.2f}x")
    print(f"char/m0 @end        {char_lb[-1]:8.3f} "
          f"{of['of3d']['char'][-1]:8.3f} {of['ofax']['char'][-1]:8.3f}")
    print(f"Ts_center @end [K]  {tsc_lb[-1]:8.1f} "
          f"{of['of3d']['Ts_c'][-1]:8.1f} {of['ofax']['Ts_c'][-1]:8.1f}")

    # ── panels ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    ax = axes[0][0]
    ax.plot(t_lb, y_solid_lb, "-", c="C3", lw=2, label="LBM (ax, this leg)")
    ax.plot(of["of3d"]["t"], of["of3d"]["ys"], "-", c="C0", lw=1.6,
            label="OF 3-D (porousGasificationFoam)")
    ax.plot(of["ofax"]["t"], of["ofax"]["ys"], "--", c="C2", lw=1.6,
            label="OF axisymmetric")
    ax.plot(exp[:, 0], exp[:, 1], "o", ms=3, c="k", alpha=0.5,
            label="Park experiment")
    ax.set_ylabel("Y_solid = m_total/m0")
    ax.set_title("(a) solid conversion (macro-TGA)")
    ax.set_xlim(0, 1200)

    ax = axes[0][1]
    ax.plot(t_lb, char_lb, "-", c="C3", lw=2, label="LBM")
    ax.plot(of["of3d"]["t"], of["of3d"]["char"], "-", c="C0", lw=1.6,
            label="OF 3-D")
    ax.plot(of["ofax"]["t"], of["ofax"]["char"], "--", c="C2", lw=1.6,
            label="OF axisym")
    ax.set_ylabel("char / m0")
    ax.set_title("(b) char yield")
    ax.set_xlim(0, 1200)

    ax = axes[1][0]
    ax.plot(t_lb, tsc_lb, "-", c="C3", lw=2, label="LBM center")
    ax.plot(t_lb, tss_lb, "-", c="C1", lw=1.4, label="LBM near-surface")
    ax.plot(of["of3d"]["tsc"], of["of3d"]["Ts_c"], "-", c="C0", lw=1.6,
            label="OF 3-D center")
    ax.plot(of["of3d"]["tsc"], of["of3d"]["Ts_s"], "-", c="C9", lw=1.2,
            label="OF 3-D near-surface")
    ax.plot(of["ofax"]["tsc"], of["ofax"]["Ts_c"], "--", c="C2", lw=1.4,
            label="OF axisym center")
    ax.axhline(873, c="gray", lw=0.8, ls=":")
    ax.text(1180, 880, "furnace 873 K", ha="right", fontsize=8, color="gray")
    ax.set_ylabel("T_solid [K]")
    ax.set_title("(c) solid temperature probes")
    ax.set_xlim(0, 1200)

    ax = axes[1][1]
    ax.plot(t_lb, vol_lb, "-", c="C3", lw=2, label="LBM (tar+syngas)/m0")
    ax.plot(of["of3d"]["t"], of["of3d"]["vol"], "-", c="C0", lw=1.6,
            label="OF 3-D m_gas_plus_tar/m0")
    ax.plot(of["ofax"]["t"], of["ofax"]["vol"], "--", c="C2", lw=1.6,
            label="OF axisym")
    ax.set_ylabel("(tar+syngas) / m0")
    ax.set_title("(d) volatiles")
    ax.set_xlim(0, 1200)

    for ax in axes.flat:
        ax.set_xlabel("t [s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Park 25.4 mm macro-TGA, 688 K — {args.leg} vs porousGasificationFoam "
        "+ experiment", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(leg, "bench_vs_OF.png")
    fig.savefig(out, dpi=150)
    print("figure:", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
