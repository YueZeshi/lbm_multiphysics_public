"""Four-corner comparison at 879 K: surface emissivity (Park ramp vs OpenFOAM P1 equivalent) x birth enthalpy.

Role:
    Draws the 2x2 radiation / birth-enthalpy study against the Park experiment (Fig. 3) and the
    upstream OpenFOAM v2606 ax run: mass loss, centre temperature, and a te50 bar chart with the
    two reference lines. Legs come from `runs/sampling_axT879_*`; the corner that is missing is
    skipped instead of being faked.
Callers: operator (2026-10-23 "visualise the radiation/enchthalpy 2x2").

Usage:
    .venv/Scripts/python.exe scripts/experiments/plot_ax_rad_ab_879.py
"""

from __future__ import annotations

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

# (key, label, colour, linestyle)
CORNERS = [
    ("final_u01", r"$\varepsilon$ ramp 0.70→0.92, birth enth. OFF  (baseline)", "#1f5fa8", "-"),
    ("eps_of", r"$\varepsilon$ 0.2366 (OF P1), birth enth. OFF", "#148f77", "-"),
    ("eps_of_endo", r"$\varepsilon$ 0.2366 (OF P1), birth enth. ON", "#8e44ad", "-"),
    ("endo", r"$\varepsilon$ ramp 0.70→0.92, birth enth. ON", "#d35400", "-"),
]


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


def read_ref(path: Path, cols: dict[str, str]) -> dict[str, np.ndarray]:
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
    idx = np.where(np.isfinite(ys) & (ys <= level))[0]
    if idx.size == 0:
        return math.nan
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    y0, y1 = ys[i - 1], ys[i]
    if not (math.isfinite(y0) and math.isfinite(y1)) or y0 == y1:
        return float(t[i])
    return float(t[i - 1] + (y0 - level) * (t[i] - t[i - 1]) / (y0 - y1))


def load(key: str) -> dict[str, np.ndarray] | None:
    d = RUNS / f"sampling_axT879_{key}"
    if not (d / "wood_S_global_integral.csv").exists():
        return None
    parts = {f: read_sampling(d / f"{f}_S_global_integral.csv") for f in ("wood", "intermediate", "char")}
    t = parts["wood"]["t (s)"]
    total = sum(parts[f][list(parts[f])[1]] for f in ("wood", "intermediate", "char"))
    ts = read_sampling(d / "TS_center_point.csv")
    tf = read_sampling(d / "TF_center_point.csv")
    return {"t": t, "ys": total / float(total[0]), "ts": ts[list(ts)[1]], "tf": tf[list(tf)[1]]}


def main() -> int:
    exp = read_ref(REF / "exp_level879.csv", {"t": "time_s", "m": "m_over_m0", "T": "T_center_K"})
    of = read_ref(REF / "of_ax_level879.csv", {"t": "time_s", "m": "m_total_m0", "T": "T_solid_center_K"})
    te_exp = te(exp["t"], exp["m"], 0.5)
    te_of = te(of["t"], of["m"], 0.5)

    have = [(k, lab, col, ls, load(k)) for k, lab, col, ls in CORNERS]
    have = [(k, lab, col, ls, d) for k, lab, col, ls, d in have if d is not None]
    if not have:
        raise SystemExit("no 879 K leg found")

    fig = plt.figure(figsize=(13.4, 8.2), dpi=160)
    gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 0.72), hspace=0.34, wspace=0.22)
    ax_m = fig.add_subplot(gs[0, 0])
    ax_t = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[1, :])

    ax_m.plot(exp["t"], exp["m"], color="#000000", lw=2.4, marker="o", ms=4.2, mfc="none",
              mew=1.3, markevery=6, zorder=8, label="Park experiment (Fig. 3)")
    ax_m.plot(of["t"], of["m"], color="#c0392b", lw=2.0, ls=(0, (7, 3)), zorder=7,
              label="OpenFOAM ax v2606")
    ax_t.plot(exp["t"], exp["T"], color="#000000", lw=2.4, marker="o", ms=4.2, mfc="none",
              mew=1.3, markevery=6, zorder=8, label="Park experiment (Fig. 3)")
    ax_t.plot(of["t"], of["T"], color="#c0392b", lw=2.0, ls=(0, (7, 3)), zorder=7,
              label="OpenFOAM ax v2606")

    rows = [f"879 K, corrected baseline (OF solid k/Cp), darcy 6e10, NASA-7 gas cp, inlet 0.010 m/s",
            f"OpenFOAM P1 border equivalent emissivity = 1 - exp(-180*1.5e-3) = {1-math.exp(-0.27):.4f}",
            f"reference: experiment te50 {te_exp:.1f} s, OpenFOAM te50 {te_of:.1f} s",
            "",
            "corner".ljust(52) + "te75    te50    te25   X_end%  Ts@100  Ts@150"]
    names, tes = [], []
    for key, lab, col, ls, d in have:
        ax_m.plot(d["t"], d["ys"], color=col, lw=2.0, ls=ls, alpha=0.92, zorder=6, label=lab)
        ax_t.plot(d["t"], d["ts"], color=col, lw=2.0, ls=ls, alpha=0.92, zorder=6, label=lab)
        t50 = te(d["t"], d["ys"], 0.5)
        names.append(lab)
        tes.append(t50)
        rows.append(f"{lab:52s}{te(d['t'], d['ys'], 0.75):6.1f} {t50:7.1f} {te(d['t'], d['ys'], 0.25):7.1f} "
                    f"{100 * (1 - d['ys'][-1]):7.2f} {np.interp(100, d['t'], d['ts']):7.1f} "
                    f"{np.interp(150, d['t'], d['ts']):7.1f}")

    ax_m.axhline(0.5, color="#999999", lw=0.9, ls="--", zorder=1)
    ax_m.set_xlabel("physical time (s)")
    ax_m.set_ylabel(r"solid mass  $m/m_0$ (-)")
    ax_m.set_title("(a) mass loss", fontsize=10)
    ax_m.legend(frameon=False, fontsize=7.2, loc="upper right")
    ax_m.grid(alpha=0.25, lw=0.6)
    ax_m.set_xlim(0, 520)

    ax_t.set_xlabel("physical time (s)")
    ax_t.set_ylabel("centre temperature (K)")
    ax_t.set_title("(b) centre temperature", fontsize=10)
    ax_t.axhline(879.0, color="#888888", lw=0.8, ls=":", zorder=1)
    ax_t.legend(frameon=False, fontsize=7.0, loc="lower right")
    ax_t.grid(alpha=0.25, lw=0.6)
    ax_t.set_xlim(0, 520)

    ypos = np.arange(len(have))[::-1]
    colours = [c for _, _, c, _, _ in have]
    ax_b.barh(ypos, tes, color=colours, alpha=0.88, height=0.62)
    for y, v in zip(ypos, tes):
        ax_b.text(v - 3.0, y, f"{v:.1f} s", va="center", ha="right", color="white",
                  fontsize=9.0, fontweight="bold")
    ax_b.axvline(te_exp, color="#000000", lw=1.6, ls="--")
    ax_b.axvline(te_of, color="#c0392b", lw=1.6, ls=(0, (6, 3)))
    ax_b.annotate(f"OpenFOAM {te_of:.1f} s", xy=(te_of, -0.30), xytext=(te_of - 12.0, -0.95),
                  ha="right", va="center", fontsize=8.2, color="#c0392b",
                  arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#c0392b"})
    ax_b.annotate(f"experiment {te_exp:.1f} s", xy=(te_exp, -0.30), xytext=(te_exp + 14.0, -1.35),
                  ha="left", va="center", fontsize=8.2, color="#000000",
                  arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#000000"})
    ax_b.set_ylim(-1.7, len(have) - 0.45)
    ax_b.set_yticks(ypos)
    ax_b.set_yticklabels([lab for _, lab, _, _, _ in have], fontsize=8.2)
    ax_b.set_xlabel("time to 50 % solid mass loss  [s]")
    ax_b.set_title("(c) te50 by corner   (879 K, 500 s window)", fontsize=10, pad=8)
    ax_b.grid(alpha=0.25, lw=0.6, axis="x")
    ax_b.set_xlim(0, max(tes + [te_exp]) * 1.12)

    fig.suptitle("879 K Park sphere — surface emissivity x birth enthalpy, both against the OF v2606 reference",
                 fontsize=10.6)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIGS.mkdir(parents=True, exist_ok=True)
    png = FIGS / "ax_T879_rad_ab_2x2_2026-10-23.png"
    fig.savefig(png, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    DATA.mkdir(parents=True, exist_ok=True)
    txt = DATA / "ax_T879_rad_ab_2x2_2026-10-23.txt"
    txt.write_text("\n".join(rows) + f"\nfigure {png.relative_to(REPO)}\n", encoding="utf-8", newline="\n")
    print("\n".join(rows))
    print(f"figure {png.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
