"""879 K park3: OpenFOAM ax vs experiment (plus an older OF snapshot) on one figure.

Reads raw benchmark CSVs:
  OF live : //wsl$/.../879K/ofax/{mass_yields,temperature_probes}.csv
  OF old  : ./.wt_integ_20261023/data/reference/park_macro_tga/879K/ofax/
            {mass_yields,temperature_probes_1s}.csv   (snapshot imported)
  exp     : //wsl$/.../879K/experiment/{massdrop_879K_column,temperature_park}.csv

No LBM involved.  The two OF snapshots bracket the experiment: the old one
tracks it closely (te50 128.5 vs 139.9 s, surface never exceeds ambient), the
live one runs fast and exotherm-overshoots (te50 114.1 s, Ts_surf ~915 K).

Usage
-----
    ./.venv/Scripts/python.exe scripts/experiments/park3_879k_of_vs_exp.py \
        --out _tmp/figs_879/of_vs_exp_879k.png
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WSL = Path("//wsl$/Ubuntu2204/home/yzs/dev/benchmarks/park_macroTGA_benchmark/879K")
OLD = Path(".wt_integ_20261023/data/reference/park_macro_tga/879K/ofax")


def _read_csv(path: Path) -> list[list[float]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append([float(v) for v in line.split(",")])
            except ValueError:
                continue
    return rows


def read_of(base: Path, probes_name: str = "temperature_probes.csv") -> dict[str, np.ndarray]:
    a = np.array(_read_csv(base / "mass_yields.csv"), dtype=float)
    b = np.array(_read_csv(base / probes_name), dtype=float)
    return {
        "t": a[:, 0],
        "X": 100.0 * (1.0 - a[:, 5]),
        "Ts_avg": a[:, 10],
        "probe_t": b[:, 0],
        "Ts_center": b[:, 4],
        "Ts_mid": b[:, 5],
        "Ts_surface": b[:, 6],
    }


def read_exp() -> dict[str, np.ndarray]:
    a = np.array(_read_csv(WSL / "experiment" / "massdrop_879K_column.csv"), dtype=float)
    b = np.array(_read_csv(WSL / "experiment" / "temperature_park.csv"), dtype=float)
    return {
        "t_X": a[:, 0],
        "X": 100.0 * (1.0 - a[:, 1]),
        "t_T": b[:, 0],
        "Ts_surface": b[:, 1],
        "Ts_center": b[:, 2],
    }


def at(t: np.ndarray, y: np.ndarray, tq: float) -> float:
    if t.size == 0:
        return math.nan
    return float(np.interp(tq, t, y))


def te(t: np.ndarray, X: np.ndarray, level: float) -> float:
    idx = np.nonzero(X >= level)[0]
    if idx.size == 0:
        return math.nan
    i = idx[0]
    if i == 0:
        return float(t[0])
    t0, t1, y0, y1 = t[i - 1], t[i], X[i - 1], X[i]
    return float(t0 + (level - y0) / (y1 - y0) * (t1 - t0))


def summarize(name: str, d: dict[str, np.ndarray], t_key: str, x_key: str) -> tuple:
    t, X = d[t_key], d[x_key]
    t10, t50, t75 = te(t, X, 10), te(t, X, 50), te(t, X, 75)
    print(f"{name:14s} t_end={t[-1]:6.0f}  te10={t10:6.1f}  te50={t50:6.1f}  "
          f"te75={t75:6.1f}  X@200={at(t, X, 200):5.1f}%  X_end={X[-1]:5.1f}%")
    return t10, t50, t75


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("_tmp/figs_879/of_vs_exp_879k.png"))
    args = ap.parse_args()

    of = read_of(WSL / "ofax")
    old = read_of(OLD, "temperature_probes_1s.csv")
    exp = read_exp()

    print(f"{'':14s} {'t_end':>6} {'te10':>7} {'te50':>7} {'te75':>7} {'X@200':>7} {'X_end':>7}")
    e_of = summarize("OF live", of, "t", "X")
    e_old = summarize("OF old snap", old, "t", "X")
    e_exp = summarize("experiment", exp, "t_X", "X")

    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9.2))
    C_OLD = "tab:green"

    # (1) conversion
    a = ax[0][0]
    a.plot(exp["t_X"], exp["X"], "k-", lw=2.6, label="experiment (mass drop)")
    a.plot(of["t"], of["X"], "--", color="tab:orange", lw=2.2, label="OF ax — live WSL")
    a.plot(old["t"], old["X"], "-", color=C_OLD, lw=1.8, alpha=0.9, label="OF ax — old snapshot")
    for (lvl, col) in ((10, "tab:olive"), (50, "tab:red"), (75, "tab:blue")):
        for tt in (e_exp[[10, 50, 75].index(lvl)],):
            a.axvline(tt, color=col, ls=":", lw=1.2, alpha=0.8)
    for (tt, col) in zip(e_of, ("tab:green", "tab:red", "tab:blue")):
        a.axvline(tt, color=col, ls="-.", lw=1.0, alpha=0.6)
    for (tt, col) in zip(e_old, ("tab:green", "tab:red", "tab:blue")):
        a.axvline(tt, color=col, ls=(0, (1, 1)), lw=1.0, alpha=0.45)
    a.set_xlabel("t [s]"); a.set_ylabel("conversion X [%]")
    a.set_title("Conversion X(t) — 879 K (vertical ticks: te10/50/75 of each curve)")
    a.legend(fontsize=9, loc="lower right"); a.grid(alpha=0.3)
    cap = (f"te10/50/75 [s]:  OF live {e_of[0]:.0f}/{e_of[1]:.0f}/{e_of[2]:.0f}   "
           f"OF old {e_old[0]:.0f}/{e_old[1]:.0f}/{e_old[2]:.0f}   exp {e_exp[0]:.0f}/{e_exp[1]:.0f}/{e_exp[2]:.0f}\n"
           f"X@200:  OF live {at(of['t'], of['X'], 200):.1f}%   "
           f"OF old {at(old['t'], old['X'], 200):.1f}%   exp {at(exp['t_X'], exp['X'], 200):.1f}%\n"
           f"X_end:  OF live {of['X'][-1]:.1f}% (t={of['t'][-1]:.0f}s)   "
           f"OF old {old['X'][-1]:.1f}% (t={old['t'][-1]:.0f}s)   exp {exp['X'][-1]:.1f}% (t={exp['t_X'][-1]:.0f}s)")
    a.text(0.02, 0.98, cap, transform=a.transAxes, va="top", fontsize=7.6,
           family="monospace", bbox=dict(boxstyle="round", fc="wheat", alpha=0.25))

    # (2) surface temperature
    a = ax[0][1]
    a.plot(exp["t_T"], exp["Ts_surface"], "k-", lw=2.6, label="exp surface")
    a.plot(of["probe_t"], of["Ts_surface"], "--", color="tab:orange", lw=2.2, label="OF live surface (r=12.2mm)")
    a.plot(old["probe_t"], old["Ts_surface"], "-", color=C_OLD, lw=1.8, alpha=0.9, label="OF old surface (r=12.2mm)")
    a.axhline(879, color="grey", lw=1, ls=":", alpha=0.8)
    a.text(420, 882, "879 K ambient", fontsize=8, color="grey")
    a.set_xlabel("t [s]"); a.set_ylabel("T_solid [K]")
    a.set_title("Near-surface solid temperature")
    a.legend(fontsize=8.5); a.grid(alpha=0.3)

    # (3) center temperature
    a = ax[1][0]
    a.plot(exp["t_T"], exp["Ts_center"], "k-", lw=2.6, label="exp center")
    a.plot(of["probe_t"], of["Ts_center"], "--", color="tab:orange", lw=2.2, label="OF live center (r~0)")
    a.plot(old["probe_t"], old["Ts_center"], "-", color=C_OLD, lw=1.8, alpha=0.9, label="OF old center (r~0)")
    a.axhline(879, color="grey", lw=1, ls=":", alpha=0.8)
    a.set_xlabel("t [s]"); a.set_ylabel("T_solid [K]")
    a.set_title("Center solid temperature")
    a.legend(fontsize=8.5); a.grid(alpha=0.3)

    # (4) mass-weighted solid T
    a = ax[1][1]
    a.plot(of["t"], of["Ts_avg"], color="tab:orange", lw=2.2, label="OF live Ts_avg (mass-weighted)")
    a.plot(old["t"], old["Ts_avg"], color=C_OLD, lw=1.8, alpha=0.9, label="OF old Ts_avg (mass-weighted)")
    a.plot(exp["t_T"], exp["Ts_center"], "k-", lw=1.4, alpha=0.7, label="exp center (ref)")
    a.plot(exp["t_T"], exp["Ts_surface"], "k--", lw=1.4, alpha=0.7, label="exp surface (ref)")
    a.set_xlabel("t [s]"); a.set_ylabel("T_solid [K]")
    a.set_title("Mass-weighted solid T (exp has no MW equivalent)")
    a.legend(fontsize=8); a.grid(alpha=0.3)

    fig.suptitle("park3 879 K — OpenFOAM ax (two snapshots) vs Park experiment (no LBM)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"\nfigure: {args.out}")


if __name__ == "__main__":
    main()
