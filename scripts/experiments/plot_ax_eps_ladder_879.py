"""Emissivity ladder at 879 K: does a single constant epsilon reproduce the Park timeline?

Role:
    Three legs differ only in how the radiative loss/gain at the particle surface is
    weighted: a surface shell with a ramp (0.70 -> 0.92), the same shell with a fitted
    constant (0.65), and the same shell with the OF P1 optical depth (0.2366).  This
    script reads their sampler CSVs plus the experiment/OpenFOAM references and draws
    (a) mass loss, (b) centre temperature, (c) te50 against epsilon with the two-point
    exponential fit that picked 0.65, so the fit can be judged instead of asserted.
Callers:
    manual inspection; ``--write`` drops png+pdf under tests/docs/experiments/figs/ and
    the printed table under tests/docs/experiments/data/.
    Run: python scripts/experiments/plot_ax_eps_ladder_879.py --write
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
REF = REPO / "data/reference/park_macro_tga_of_v2606"
FIGS = REPO / "tests/docs/experiments/figs"
DATA = REPO / "tests/docs/experiments/data"

LEGS = (
    # label, sampling dir, epsilon used for the x axis (None = ramp)
    ("$\\varepsilon$ ramp 0.70$\\to$0.92 (baseline)", "sampling_axT879_final_u01", None),
    ("$\\varepsilon$ = 0.65 (fitted constant)", "sampling_ax_T879_epsfit_e0.65", 0.65),
    ("$\\varepsilon$ = 0.2366 (OF P1 depth)", "sampling_axT879_eps_of", 0.2366),
)
EXP_TE50 = 139.9
EXP = REF / "exp_level879.csv"
OF = REF / "of_ax_level879.csv"


def read_col(path: Path, col: int = 1) -> tuple[np.ndarray, np.ndarray]:
    t, v = [], []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].lstrip().startswith("#"):
                continue
            head = row[0].strip().lower()
            if head.startswith("t") and not head[0].isdigit():
                continue
            try:
                t.append(float(row[0]))
                v.append(float(row[col]))
            except (ValueError, IndexError):
                continue
    return np.array(t), np.array(v)


def read_reference(path: Path, m_col: str, t_col: str) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def col(name: str) -> np.ndarray:
        out = []
        for r in rows:
            try:
                out.append(float(r[name]))
            except (TypeError, ValueError):
                out.append(np.nan)
        return np.array(out)

    return {"t": col(t_col), "m": col(m_col), "T": col("T_center_K" if "exp" in path.name else "T_solid_center_K")}


def leg_series(sampling: Path) -> dict[str, np.ndarray]:
    t, w = read_col(sampling / "wood_S_global_integral.csv")
    _, i = read_col(sampling / "intermediate_S_global_integral.csv")
    _, c = read_col(sampling / "char_S_global_integral.csv")
    _, tc = read_col(sampling / "TS_center_point.csv")
    m0 = w[0] + i[0] + c[0]
    return {"t": t, "m": (w + i + c) / m0, "T": tc, "m0": m0}


def te_at(t: np.ndarray, ys: np.ndarray, level: float) -> float:
    k = np.argmax(ys <= level)
    if ys[k] > level or k == 0:
        return float("nan")
    return float(t[k - 1] + (ys[k - 1] - level) / (ys[k - 1] - ys[k]) * (t[k] - t[k - 1]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    exp = read_reference(EXP, "m_over_m0", "time_s")
    of = read_reference(OF, "m_total_m0", "time_s")

    fig, (ax_m, ax_t, ax_e) = plt.subplots(
        1, 3, figsize=(15.2, 4.9), dpi=165, gridspec_kw={"width_ratios": (1.05, 1.05, 1.0)}
    )
    colours = {"sampling_axT879_final_u01": "#2b6cb0",
               "sampling_ax_T879_epsfit_e0.65": "#c0392b",
               "sampling_axT879_eps_of": "#2f855a"}
    eps_pts: list[tuple[float, float, str]] = []
    rows = []
    for label, sdir, eps in LEGS:
        d = leg_series(RUNS / sdir)
        te50 = te_at(d["t"], d["m"], 0.5)
        te75 = te_at(d["t"], d["m"], 0.75)
        te25 = te_at(d["t"], d["m"], 0.25)
        ax_m.plot(d["t"], d["m"], lw=2.0, color=colours[sdir], label=label)
        ax_t.plot(d["t"], d["T"], lw=2.0, color=colours[sdir], label=label)
        if eps is not None:
            eps_pts.append((eps, te50, label))
        rows.append((label, eps, te75, te50, te25, 100 * (1 - d["m"][-1]), d["T"].max()))

    ax_m.plot(exp["t"], exp["m"], "o", ms=3.6, mfc="none", mec="#111111", mew=1.1,
              label="Park experiment (Fig. 3)", zorder=6)
    ax_m.plot(of["t"], of["m"], "-.", color="#d35400", lw=1.6, label="OpenFOAM ax v2606", zorder=5)
    ax_t.plot(exp["t"], exp["T"], "o", ms=3.6, mfc="none", mec="#111111", mew=1.1,
              label="Park experiment (Fig. 3)", zorder=6)
    ax_t.plot(of["t"], of["T"], "-.", color="#d35400", lw=1.6, label="OpenFOAM ax v2606", zorder=5)

    for ax, ylab, title in (
        (ax_m, "solid mass fraction  $m/m_0$  (-)", "(a) mass loss"),
        (ax_t, "centre temperature  (K)", "(b) centre temperature"),
    ):
        ax.set_xlabel("physical time (s)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 520)
        ax.grid(alpha=0.25, lw=0.6)
    ax_m.legend(fontsize=7.4, frameon=False, loc="upper right")

    # te50(eps): the two-point exponential fit used to pick 0.65
    ramp = leg_series(RUNS / "sampling_axT879_final_u01")
    te_ramp = te_at(ramp["t"], ramp["m"], 0.5)
    order = np.argsort([p[0] for p in eps_pts])
    ax_e.plot([eps_pts[i][0] for i in order], [eps_pts[i][1] for i in order], "o", ms=7,
              color="#2b6cb0", zorder=5, label="measured te50 (constant $\\varepsilon$)")
    ax_e.plot([0.92], [te_ramp], "s", ms=7, mfc="none", mec="#2b6cb0", mew=1.6, zorder=5,
              label="ramp 0.70$\\to$0.92 (at its hot end)")
    for eps, te, lab in list(eps_pts) + [(0.92, te_ramp, "ramp")]:
        ax_e.annotate(f"{eps:.4g}", (eps, te), textcoords="offset points", xytext=(6, 7), fontsize=8)
    e0, t0 = 0.2366, next(p[1] for p in eps_pts if abs(p[0] - 0.2366) < 1e-9)
    e1, t1 = 0.65, next(p[1] for p in eps_pts if abs(p[0] - 0.65) < 1e-9)
    k = np.log(t0 / t1) / (e1 - e0)
    grid = np.linspace(0.18, 1.0, 120)
    ax_e.plot(grid, t1 * np.exp(-k * (grid - e1)), "--", lw=1.2, color="#4a5568",
              label=f"fit through 0.2366 and 0.65 (k = {k:.2f})")
    ax_e.axhline(EXP_TE50, color="#111111", ls=":", lw=1.2, label=f"experiment {EXP_TE50:.1f} s")
    ax_e.axhline(128.5, color="#d35400", ls="-.", lw=1.2, label="OpenFOAM 128.5 s")
    ax_e.set_xlabel("surface emissivity  $\\varepsilon$  (-)")
    ax_e.set_ylabel("te50  (s)")
    ax_e.set_title("(c) te50 against the emissivity (saturates above 0.65)", fontsize=10)
    ax_e.set_ylim(80, 260)
    ax_e.grid(alpha=0.25, lw=0.6)
    ax_e.legend(fontsize=7.4, frameon=False)

    fig.suptitle(
        "879 K park_macro - a single constant emissivity, calibrated on the shell deposition\n"
        f"te50: experiment {EXP_TE50:.1f} s | OpenFOAM 128.5 s | measured points vs the fit",
        fontsize=10.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    print(f"{'leg':52s} {'eps':>7s} {'te75':>7s} {'te50':>7s} {'te25':>7s} {'X_end':>7s} {'Ts_pk':>7s}")
    for label, eps, te75, te50, te25, xend, tspk in rows:
        e = "ramp" if eps is None else f"{eps:.4f}"
        print(f"{label[:52]:52s} {e:>7s} {te75:7.1f} {te50:7.1f} {te25:7.1f} {xend:7.2f} {tspk:7.1f}")
    print(f"te50 LBM/exp: " + ", ".join(f"{r[3] / EXP_TE50:.3f}" for r in rows))

    if args.write:
        FIGS.mkdir(parents=True, exist_ok=True)
        DATA.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGS / "ax_T879_eps_ladder_2026-10-23.png")
        fig.savefig(FIGS / "ax_T879_eps_ladder_2026-10-23.pdf")
        print(f"figure {FIGS / 'ax_T879_eps_ladder_2026-10-23.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
