"""One figure with the latest `final_u01` legs: mass loss and centre temperature per reactor temperature.

Role:
    Turns whatever legs of `benchmarks/park3_ax/final_u01_2026-10-22/` have
    finished into a single comparison against the Park experiment (Fig. 3) and
    the upstream OpenFOAM v2606 ax run, so a partially finished scan can still be
    shown honestly (missing levels are dropped, not faked).
Callers: operator (2026-10-22 "visualise the latest run").

Usage:
    .venv/Scripts/python.exe scripts/experiments/plot_ax_final_u01_latest.py
    .venv/Scripts/python.exe scripts/experiments/plot_ax_final_u01_latest.py --levels 879,831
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
RUNS = REPO / "runs"
REF = REPO / "data/reference/park_macro_tga_of_v2606"
FIGS = REPO / "tests/docs/experiments/figs"
DATA = REPO / "tests/docs/experiments/data"
FIELDS = ("wood", "intermediate", "char")
LEVELS = (633, 688, 736, 783, 831, 879)


def read_sampling(path: Path) -> dict[str, np.ndarray]:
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


def te(t: np.ndarray, ys: np.ndarray, level: float) -> float:
    below = np.where(ys <= level)[0]
    if below.size == 0:
        return math.nan
    i = int(below[0])
    if i == 0:
        return float(t[0])
    y0, y1 = ys[i - 1], ys[i]
    if not (math.isfinite(y0) and math.isfinite(y1)) or y0 == y1:
        return float(t[i])
    return float(t[i - 1] + (y0 - level) * (t[i] - t[i - 1]) / (y0 - y1))


def finished(level: int) -> bool:
    """A leg counts only when its log says DONE (a running leg writes partial CSVs)."""
    log = RUNS / f"final_u01_2026-10-22/ax_T{level}_final_u01.log"
    if not log.exists():
        return False
    return "DONE in " in log.read_text(encoding="utf-8", errors="replace")[-4000:]


def leg(level: int) -> dict[str, np.ndarray] | None:
    sdir = RUNS / f"sampling_axT{level}_final_u01"
    if not (sdir / "wood_S_global_integral.csv").exists() or not finished(level):
        return None
    parts = {f: read_sampling(sdir / f"{f}_S_global_integral.csv") for f in FIELDS}
    t = parts["wood"]["t (s)"]
    total = sum(parts[f][list(parts[f])[1]] for f in FIELDS)
    ts = read_sampling(sdir / "TS_center_point.csv")
    tf = read_sampling(sdir / "TF_center_point.csv")
    return {"t": t, "ys": total / float(total[0]), "ts": ts[list(ts)[1]], "tf": tf[list(tf)[1]]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--levels", default=None, help="comma separated, default: every finished leg")
    args = ap.parse_args()

    wanted = [int(x) for x in args.levels.split(",")] if args.levels else list(LEVELS)
    have = [(lv, d) for lv in wanted if (d := leg(lv)) is not None]
    if not have:
        raise SystemExit("no finished final_u01 leg found")
    missing = [lv for lv in wanted if lv not in {lv for lv, _ in have}]

    n = len(have)
    fig, axes = plt.subplots(n, 2, figsize=(13.0, 3.5 * n + 0.9), dpi=160, squeeze=False)
    lines = ["final_u01 legs vs Park experiment and OpenFOAM v2606",
             "LBM = darcy 6e10, NASA-7 gas cp, solid alpha = k/(cp*rhos_ref), eps 0.70->0.92, inlet 0.010 m/s",
             f"{'T [K]':>6}{'te50 [s]':>10}{'exp':>8}{'OF':>8}{'X_end %':>10}{'exp':>8}{'OF':>8}{'Ts_peak':>9}"]

    for row, (level, d) in enumerate(have):
        exp = read_plain(REF / f"exp_level{level}.csv", {"t": "time_s", "m": "m_over_m0", "T": "T_center_K"})
        of = read_plain(REF / f"of_ax_level{level}.csv",
                        {"t": "time_s", "m": "m_total_m0", "T": "T_solid_center_K"})
        te_lbm = te(d["t"], d["ys"], 0.5)
        te_exp = te(exp["t"], exp["m"], 0.5)
        te_of = te(of["t"], of["m"], 0.5)
        x_lbm = 100.0 * (1.0 - float(d["ys"][-1]))
        x_exp = 100.0 * (1.0 - float(exp["m"][np.isfinite(exp["m"])][-1]))
        x_of = 100.0 * (1.0 - float(of["m"][-1]))
        pk = float(np.nanmax(d["ts"]))

        ax_m, ax_t = axes[row]
        ax_m.plot(exp["t"], exp["m"], color="#000000", lw=2.2, marker="o", ms=4.0, mfc="none",
                  mew=1.3, markevery=6, zorder=6, label="Park experiment (Fig. 3)")
        ax_m.plot(of["t"], of["m"], color="#c0392b", lw=1.8, ls=(0, (7, 3)), zorder=5,
                  label="OpenFOAM ax v2606")
        ax_m.plot(d["t"], d["ys"], color="#1f5fa8", lw=2.2, zorder=7, label="LBM final_u01")
        ax_m.axhline(0.5, color="#999999", lw=0.9, ls="--")
        ax_m.set_xlabel("physical time (s)")
        ax_m.set_ylabel(r"solid mass  $m/m_0$ (-)")
        ax_m.set_title(f"({chr(97 + 2 * row)}) {level} K  mass loss    "
                       f"te50  LBM {te_lbm:.1f} s | exp {te_exp:.1f} | OF {te_of:.1f}", fontsize=9.5)

        ax_t.plot(exp["t"], exp["T"], color="#000000", lw=2.2, marker="o", ms=4.0, mfc="none",
                  mew=1.3, markevery=6, zorder=6, label="Park experiment (Fig. 3)")
        ax_t.plot(of["t"], of["T"], color="#c0392b", lw=1.8, ls=(0, (7, 3)), zorder=5,
                  label="OpenFOAM ax v2606")
        ax_t.plot(d["t"], d["ts"], color="#1f5fa8", lw=2.2, zorder=7, label="LBM solid centre")
        ax_t.plot(d["t"], d["tf"], color="#1f5fa8", lw=1.4, ls=(0, (4, 2)), alpha=0.85,
                  zorder=7, label="LBM gas centre")
        ax_t.axhline(level + 0.0, color="#000000", lw=0.8, ls=":", zorder=4)
        ax_t.set_xlabel("physical time (s)")
        ax_t.set_ylabel("centre temperature (K)")
        ax_t.set_title(f"({chr(98 + 2 * row)}) {level} K  centre temperature    "
                       f"peak {pk:.1f} K", fontsize=9.5)

        for ax in (ax_m, ax_t):
            ax.grid(alpha=0.25, lw=0.6)
            ax.set_xlim(0, float(d["t"][-1]) + 5.0)
        ax_m.legend(frameon=False, fontsize=7.4, loc="upper right")
        ax_t.legend(frameon=False, fontsize=7.4, loc="lower right")
        lines.append(f"{level:6d}{te_lbm:10.1f}{te_exp:8.1f}{te_of:8.1f}{x_lbm:10.2f}{x_exp:8.2f}{x_of:8.2f}{pk:9.1f}")

    note = ("finished legs: " + ", ".join(str(lv) for lv, _ in have)
            + (f"   |   still running / queued: {', '.join(str(lv) for lv in missing)}" if missing else ""))
    fig.suptitle("ax Park 25.4 mm wood sphere — latest final_u01 legs against experiment and OpenFOAM\n" + note,
                 fontsize=9.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIGS.mkdir(parents=True, exist_ok=True)
    png = FIGS / "ax_final_u01_latest_2026-10-22.png"
    fig.savefig(png)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)

    DATA.mkdir(parents=True, exist_ok=True)
    txt = DATA / "ax_final_u01_latest_2026-10-22.txt"
    txt.write_text("\n".join(lines) + f"\nfigure {png.relative_to(REPO)}\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(f"figure {png.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
