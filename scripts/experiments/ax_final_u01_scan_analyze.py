"""Six-temperature summary of the all-corrected `final_u01` pyrolysis scan.

Role:
    Reads `runs/sampling_axT{level}_final_u01/` for the six Park temperatures,
    rebuilds the solid mass fraction from the species pool integrals, takes the
    te75/te50/te25 anchors, the terminal char yield and the centre-temperature
    peaks, and prints + plots them against the PCHIP-v2606 OpenFOAM ax runs and
    the Park (2010) Fig. 3 experiment.
Callers: operator (2026-10-22 "all temperatures" scan request).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_final_u01_scan_analyze.py [--levels 633,...]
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
LEVELS = (633, 688, 736, 783, 831, 879)


def read_columns(path: Path) -> dict[str, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    k = next(i for i, ln in enumerate(lines) if not ln.startswith("#"))
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[k:]))))
    out: dict[str, list[float]] = {c: [] for c in rows[0]}
    for r in rows:
        for c in rows[0]:
            try:
                out[c].append(float(r[c]))
            except (TypeError, ValueError):
                out[c].append(math.nan)
    return {c: np.array(v) for c, v in out.items()}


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
                vals.append(math.nan)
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


def leg(level: int) -> dict[str, float | np.ndarray]:
    sdir = REPO / f"runs/sampling_axT{level}_final_u01"
    parts = {}
    for f in FIELDS:
        cols = read_columns(sdir / f"{f}_S_global_integral.csv")
        col = [c for c in cols if c != "t (s)"][0]
        parts[f] = cols[col]
    t = read_columns(sdir / "wood_S_global_integral.csv")["t (s)"]
    total = sum(parts[f] for f in FIELDS)
    m0 = float(total[0])
    ys = total / m0
    ts = read_columns(sdir / "TS_center_point.csv")
    tf = read_columns(sdir / "TF_center_point.csv")
    return {
        "t": t, "ys": ys,
        "m0": m0, "y_end": float(ys[-1]), "x_end": 100.0 * (1.0 - float(ys[-1])),
        "te75": te(t, ys, 0.75), "te50": te(t, ys, 0.5), "te25": te(t, ys, 0.25),
        "ts": ts[[c for c in ts if c != "t (s)"][0]],
        "tf": tf[[c for c in tf if c != "t (s)"][0]],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default=",".join(str(v) for v in LEVELS))
    ap.add_argument("--write", action="store_true", help="write the data table + figure")
    args = ap.parse_args()
    levels = [int(s) for s in args.levels.split(",") if s.strip()]

    rows = []
    curves = {}
    for level in levels:
        d = leg(level)
        exp = read_plain(REF / f"exp_level{level}.csv", {"t": "time_s", "m": "m_over_m0", "T": "T_center_K"})
        of = read_plain(REF / f"of_ax_level{level}.csv", {"t": "time_s", "m": "m_total_m0", "T": "T_solid_center_K"})
        ys_of = of["m"]
        ys_exp = exp["m"]
        rows.append({
            "level": level,
            "lbm_te50": d["te50"], "lbm_te75": d["te75"], "lbm_te25": d["te25"],
            "lbm_x": d["x_end"], "lbm_yend": d["y_end"],
            "exp_te50": te(exp["t"], ys_exp, 0.5), "exp_x": 100.0 * (1.0 - float(ys_exp[np.isfinite(ys_exp)][-1])),
            "of_te50": te(of["t"], ys_of, 0.5), "of_x": 100.0 * (1.0 - float(ys_of[-1])),
            "lbm_tspeak": float(np.nanmax(d["ts"])), "exp_tpeak": float(np.nanmax(exp["T"])),
            "of_tpeak": float(np.nanmax(of["T"])),
            "t_end": float(d["t"][-1]),
        })
        curves[level] = d

    hdr = (f"{'T[K]':>6}{'te75':>9}{'te50':>9}{'te25':>9}{'X_end%':>9}{'y_end':>8}"
           f"{'| exp te50':>11}{'X%':>7}{'| OF te50':>10}{'X%':>7}{'| Ts_pk':>8}{'exp':>7}{'OF':>7}{'t_end':>7}")
    print(hdr)
    lines = [hdr]
    for r in rows:
        line = (f"{r['level']:>6}{r['lbm_te75']:>9.1f}{r['lbm_te50']:>9.1f}{r['lbm_te25']:>9.1f}"
                f"{r['lbm_x']:>9.2f}{r['lbm_yend']:>8.4f}"
                f"{r['exp_te50']:>11.1f}{r['exp_x']:>7.2f}"
                f"{r['of_te50']:>10.1f}{r['of_x']:>7.2f}"
                f"{r['lbm_tspeak']:>8.1f}{r['exp_tpeak']:>7.1f}{r['of_tpeak']:>7.1f}{r['t_end']:>7.0f}")
        print(line)
        lines.append(line)

    ratio = [r["lbm_te50"] / r["exp_te50"] for r in rows]
    print(f"\nte50 LBM/exp: {', '.join(f'{v:.3f}' for v in ratio)}   mean {np.nanmean(ratio):.3f}")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=160)
    T = [r["level"] for r in rows]
    ax_a.plot(T, [r["exp_te50"] for r in rows], "o--", color="#000000", label="Park experiment (Fig. 3)")
    ax_a.plot(T, [r["of_te50"] for r in rows], "s--", color="#c0392b", label="OpenFOAM ax v2606")
    ax_a.plot(T, [r["lbm_te50"] for r in rows], "o-", color="#1f5fa8", lw=2.0,
              label="LBM final (6e10, NASA-7, derived $\\alpha$, $\\varepsilon$ ramp, 0.010 m/s)")
    ax_a.set_xlabel("reactor temperature (K)")
    ax_a.set_ylabel("te50  [s]")
    ax_a.set_title("(a) time to 50 % solid mass loss", fontsize=10)
    ax_a.set_yscale("log")

    ax_b.plot(T, [r["exp_x"] for r in rows], "o--", color="#000000", label="Park experiment (Fig. 3)")
    ax_b.plot(T, [r["of_x"] for r in rows], "s--", color="#c0392b", label="OpenFOAM ax v2606")
    ax_b.plot(T, [r["lbm_x"] for r in rows], "o-", color="#1f5fa8", lw=2.0, label="LBM final")
    ax_b.set_xlabel("reactor temperature (K)")
    ax_b.set_ylabel("X_end [%]")
    ax_b.set_title("(b) terminal conversion from the solid pool", fontsize=10)

    for ax in (ax_a, ax_b):
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(frameon=False, fontsize=7.6)
    fig.tight_layout()

    if args.write:
        FIGS.mkdir(parents=True, exist_ok=True)
        DATA.mkdir(parents=True, exist_ok=True)
        png = FIGS / "ax_final_u01_scan_2026-10-22.png"
        fig.savefig(png, bbox_inches="tight")
        fig.savefig(png.with_suffix(".pdf"))
        (DATA / "ax_final_u01_scan_2026-10-22.txt").write_text(
            "\n".join(lines) + f"\n\nte50 LBM/exp: {', '.join(f'{v:.3f}' for v in ratio)}"
            f"   mean {np.nanmean(ratio):.3f}\n", encoding="utf-8", newline="\n")
        print(f"wrote {png.relative_to(REPO)}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
