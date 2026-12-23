"""Plot one finished leg of the all-corrected family against experiment and OpenFOAM.

Role:
    Per-temperature visual check for runs/sampling_axT{T}_final_u01: solid mass
    fraction (wood + intermediate + char) and centre temperature, overlaid with
    Park 2010 Fig.3 (digitised) and OpenFOAM v2606 (upstream a9da3e5).
Callers: the operator after each leg; scripts/experiments/ax_final_u01_watch.py.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_final_u01_plot_leg.py --level 879
"""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
REF = REPO / "data/reference/park_macro_tga_of_v2606"
FIGS = REPO / "tests/docs/experiments/figs"
DATA = REPO / "tests/docs/experiments/data"

FIELDS = ("wood", "intermediate", "char")


def read_sampling(path: Path) -> dict[str, np.ndarray]:
    """Sampler CSVs start with '#' banner lines; the real header is line k+1."""
    lines = path.read_text(encoding="utf-8").splitlines()
    k = next(i for i, ln in enumerate(lines) if not ln.startswith("#"))
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[k:]))))
    out: dict[str, list[float]] = {}
    for col in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[col]))
            except (TypeError, ValueError):
                vals.append(math.nan)
        out[col] = np.array(vals)
    return out


def read_plain(path: Path, cols: dict[str, str]) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for key, col in cols.items():
        vals = []
        for r in rows:
            try:
                vals.append(float((r.get(col) or "").strip()))
            except ValueError:
                vals.append(np.nan)
        out[key] = np.array(vals)
    return out


def te50(t: np.ndarray, ys: np.ndarray) -> float:
    """First crossing of m/m0 = 0.5, linear interpolation; nan when never reached."""
    below = np.where(ys <= 0.5)[0]
    if below.size == 0:
        return math.nan
    i = int(below[0])
    if i == 0:
        return float(t[0])
    y0, y1 = ys[i - 1], ys[i]
    if not math.isfinite(y0) or not math.isfinite(y1) or y0 == y1:
        return float(t[i])
    return float(t[i - 1] + (y0 - 0.5) * (t[i] - t[i - 1]) / (y0 - y1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level", type=int, required=True, help="furnace temperature [K]")
    ap.add_argument("--suffix", default="", help="leg suffix, e.g. _eps06")
    args = ap.parse_args()
    level = args.level
    suffix = args.suffix

    sdir = REPO / f"runs/sampling_axT{level}_final_u01{suffix}"
    if not sdir.is_dir():
        raise SystemExit(f"no sampling directory: {sdir}")

    parts = {f: read_sampling(sdir / f"{f}_S_global_integral.csv") for f in FIELDS}
    t = parts["wood"]["t (s)"]
    total = sum(parts[f][list(parts[f])[1]] for f in FIELDS)  # column 2 = the integral
    m0 = float(total[0])
    ys = total / m0

    ts = read_sampling(sdir / "TS_center_point.csv")
    tf = read_sampling(sdir / "TF_center_point.csv")

    exp = read_plain(REF / f"exp_level{level}.csv",
                     {"t": "time_s", "m": "m_over_m0", "T": "T_center_K"})
    of = read_plain(REF / f"of_ax_level{level}.csv",
                    {"t": "time_s", "m": "m_total_m0", "T": "T_solid_center_K"})

    t50, t50_of, t50_exp = te50(t, ys), te50(of["t"], of["m"]), te50(exp["t"], exp["m"])
    ts_col = list(ts)[1]
    tf_col = list(tf)[1]
    ts_peak, tf_peak = float(np.nanmax(ts[ts_col])), float(np.nanmax(tf[tf_col]))

    fig, (ax_m, ax_t) = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=160)
    ax_m.plot(exp["t"], exp["m"], color="#000000", lw=2.4, marker="o", ms=4.2, mfc="none",
              mew=1.4, markevery=6, zorder=8, label="Park experiment (Fig. 3)")
    ax_m.plot(of["t"], of["m"], color="#c0392b", lw=2.0, ls=(0, (7, 3)), zorder=7,
              label="OpenFOAM ax v2606")
    ax_m.plot(t, ys, color="#1f5fa8", lw=2.0, zorder=6,
              label=("LBM final (6e10, NASA-7 cp, derived alpha, "
                     + ("eps 0.6 constant)" if suffix else "eps 0.70->0.92 ramp)")))
    ax_m.axhline(0.5, color="#999999", lw=0.9, ls="--")
    ax_m.set_xlabel("physical time (s)")
    ax_m.set_ylabel(r"solid mass fraction  $m/m_0$ (-)")
    ax_m.set_title("(a) mass loss")

    ax_t.plot(exp["t"], exp["T"], color="#000000", lw=2.4, marker="o", ms=4.2, mfc="none",
              mew=1.4, markevery=6, zorder=8, label="Park experiment (Fig. 3)")
    ax_t.plot(of["t"], of["T"], color="#c0392b", lw=2.0, ls=(0, (7, 3)), zorder=7,
              label="OpenFOAM ax v2606")
    ax_t.plot(ts["t (s)"], ts[ts_col], color="#1f5fa8", lw=2.0, zorder=6,
              label="LBM solid centre")
    ax_t.plot(tf["t (s)"], tf[tf_col], color="#4a90d9", lw=1.4, ls="--", zorder=5,
              label="LBM gas centre")
    ax_t.set_xlabel("physical time (s)")
    ax_t.set_ylabel("centre temperature (K)")
    ax_t.set_title("(b) centre temperature")

    for ax in (ax_m, ax_t):
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_xlim(0, float(t[-1]) + 2.0)
        ax.legend(frameon=False, fontsize=8.0, loc="best")

    fig.suptitle(
        f"{level} K  Park 25.4 mm wood sphere  —  LBM final family vs experiment and OpenFOAM v2606\n"
        f"te50:  LBM {t50:.1f} s   |   experiment {t50_exp:.1f} s   |   OpenFOAM {t50_of:.1f} s"
        f"      centre peak:  solid {ts_peak:.1f} K, gas {tf_peak:.1f} K",
        fontsize=9.6,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    FIGS.mkdir(parents=True, exist_ok=True)
    png = FIGS / f"ax_T{level}_final_u01{suffix}_vs_exp_of_2026-10-22.png"
    fig.savefig(png)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)

    DATA.mkdir(parents=True, exist_ok=True)
    txt = DATA / f"ax_T{level}_final_u01{suffix}_vs_exp_of_2026-10-22.txt"
    lines = [
        f"leg              runs/sampling_axT{level}_final_u01{suffix}",
        f"temperature      {level} K",
        f"m0 [kg]          {m0:.6e}",
        f"te50 LBM [s]     {t50:.2f}",
        f"te50 exp [s]     {t50_exp:.2f}",
        f"te50 OF [s]      {t50_of:.2f}",
        f"LBM/exp          {t50 / t50_exp:.3f}" if t50_exp and math.isfinite(t50) else "LBM/exp          nan",
        f"LBM/OF           {t50 / t50_of:.3f}" if t50_of and math.isfinite(t50) else "LBM/OF           nan",
        f"y_end LBM        {ys[-1]:.4f}",
        f"y_end exp        {exp['m'][np.isfinite(exp['m'])][-1]:.4f}",
        f"y_end OF         {of['m'][-1]:.4f}",
        f"Ts centre peak   {ts_peak:.2f} K",
        f"Tg centre peak   {tf_peak:.2f} K",
        f"figure           {png.relative_to(REPO)}",
    ]
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
