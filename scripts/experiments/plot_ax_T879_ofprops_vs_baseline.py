"""879 K: does the OpenFOAM solid k/Cp pair change the answer? (parameter test #1)

Role:
    Compares two legs that differ only in the solid thermophysical numbers --
    `final_u01` (our Zuk-paired k=0.25/Cp=2400 @ rho_bulk=630) and `ofprops`
    (the OpenFOAM v2606 pair, folded to the same bulk basis: k=0.2046/0.0936,
    Cp=1800/1054) -- against the Park experiment and the upstream OF ax run.
    Both legs must exist under `runs/sampling_axT879_*`.
Callers: operator (2026-10-23 "test the parameters first").

Usage:
    .venv/Scripts/python.exe scripts/experiments/plot_ax_T879_ofprops_vs_baseline.py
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
FIELDS = ("wood", "intermediate", "char")


def read_samples(path: Path) -> dict[str, np.ndarray]:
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


def leg(tag: str) -> dict[str, np.ndarray]:
    d = RUNS / f"sampling_{tag}"
    if not d.exists():
        raise SystemExit(f"missing {d}")
    parts = {f: read_samples(d / f"{f}_S_global_integral.csv") for f in FIELDS}
    t = parts["wood"]["t (s)"]
    total = sum(parts[f][list(parts[f])[1]] for f in FIELDS)
    ts = read_samples(d / "TS_center_point.csv")
    return {"t": t, "ys": total / float(total[0]), "ts": ts[list(ts)[1]]}


def te(t: np.ndarray, y: np.ndarray, level: float) -> float:
    idx = np.where(y <= level)[0]
    if idx.size == 0:
        return float("nan")
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    y0, y1 = y[i - 1], y[i]
    if y0 == y1:
        return float(t[i])
    return float(t[i - 1] + (y0 - level) * (t[i] - t[i - 1]) / (y0 - y1))


def main() -> int:
    base = leg("axT879_final_u01")
    ofp = leg("axT879_ofprops")
    exp = read_plain(REF / "exp_level879.csv", {"t": "time_s", "m": "m_over_m0", "T": "T_center_K"})
    of = read_plain(REF / "of_ax_level879.csv",
                    {"t": "time_s", "m": "m_total_m0", "T": "T_solid_center_K"})

    fig, (ax_m, ax_t) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    ax_m.plot(exp["t"], exp["m"], color="#000000", lw=2.2, marker="o", ms=4.0, mfc="none",
              mew=1.3, markevery=6, zorder=6, label="Park experiment (Fig. 3)")
    ax_m.plot(of["t"], of["m"], color="#c0392b", lw=1.8, ls=(0, (7, 3)), zorder=5,
              label="OpenFOAM ax v2606")
    ax_m.plot(base["t"], base["ys"], color="#1f5fa8", lw=2.2, zorder=7,
              label="LBM: Zuk k/Cp (0.25/2400)")
    ax_m.plot(ofp["t"], ofp["ys"], color="#7f8c8d", lw=2.0, ls=(0, (5, 2)), zorder=7,
              label="LBM: OF k/Cp (0.2046/1800)")
    ax_m.axhline(0.5, color="#999999", lw=0.9, ls="--")
    ax_m.set_xlabel("physical time (s)")
    ax_m.set_ylabel(r"solid mass  $m/m_0$ (-)")
    ax_m.set_title("(a) mass loss", fontsize=10)
    ax_m.legend(frameon=False, fontsize=7.6)
    ax_m.grid(alpha=0.25, lw=0.6)

    ax_t.plot(exp["t"], exp["T"], color="#000000", lw=2.2, marker="o", ms=4.0, mfc="none",
              mew=1.3, markevery=6, zorder=6, label="Park experiment (Fig. 3)")
    ax_t.plot(of["t"], of["T"], color="#c0392b", lw=1.8, ls=(0, (7, 3)), zorder=5,
              label="OpenFOAM ax v2606")
    ax_t.plot(base["t"], base["ts"], color="#1f5fa8", lw=2.2, zorder=7, label="LBM: Zuk k/Cp")
    ax_t.plot(ofp["t"], ofp["ts"], color="#7f8c8d", lw=2.0, ls=(0, (5, 2)), zorder=7,
              label="LBM: OF k/Cp")
    ax_t.set_xlabel("physical time (s)")
    ax_t.set_ylabel("solid centre temperature (K)")
    ax_t.set_title("(b) centre temperature", fontsize=10)
    ax_t.legend(frameon=False, fontsize=7.6, loc="lower right")
    ax_t.grid(alpha=0.25, lw=0.6)
    for ax in (ax_m, ax_t):
        ax.set_xlim(0, 320)

    teb, tep = te(base["t"], base["ys"], 0.5), te(ofp["t"], ofp["ys"], 0.5)
    fig.suptitle(
        "879 K  park_macro — solid k/Cp pair: Zuk (0.25/2400) vs OpenFOAM (0.2046/1800, same bulk basis)\n"
        f"te50  LBM Zuk {teb:.1f} s | LBM OF {tep:.1f} s | OF ax 128.5 s | exp 139.9 s", fontsize=9.4)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    FIGS.mkdir(parents=True, exist_ok=True)
    png = FIGS / "ax_T879_ofprops_vs_baseline_2026-10-23.png"
    fig.savefig(png)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)

    lines = ["879 K solid k/Cp parameter test (everything else = final_u01)",
             f"{'quantity':28}{'Zuk k/Cp':>10}{'OF k/Cp':>10}{'OF ax':>10}{'exp':>10}"]
    for label, a, b, o, e in (
        ("te75 [s]", te(base["t"], base["ys"], 0.75), te(ofp["t"], ofp["ys"], 0.75), float("nan"), 83.2),
        ("te50 [s]", teb, tep, 128.5, 139.9),
        ("te25 [s]", te(base["t"], base["ys"], 0.25), te(ofp["t"], ofp["ys"], 0.25), float("nan"), 223.0),
        ("X_end [%]", 100 * (1 - base["ys"][-1]), 100 * (1 - ofp["ys"][-1]), 80.77, 82.90),
        ("Ts_peak [K]", float(np.nanmax(base["ts"])), float(np.nanmax(ofp["ts"])), 865.1, 862.6),
        ("Ts_c @100 s [K]", float(np.interp(100, base["t"], base["ts"])),
         float(np.interp(100, ofp["t"], ofp["ts"])), float(np.interp(100, of["t"], of["T"])),
         float(np.interp(100, exp["t"], exp["T"]))),
        ("Ts_c @150 s [K]", float(np.interp(150, base["t"], base["ts"])),
         float(np.interp(150, ofp["t"], ofp["ts"])), float(np.interp(150, of["t"], of["T"])),
         float(np.interp(150, exp["t"], exp["T"]))),
        ("Ts_c @200 s [K]", float(np.interp(200, base["t"], base["ts"])),
         float(np.interp(200, ofp["t"], ofp["ts"])), float(np.interp(200, of["t"], of["T"])),
         float(np.interp(200, exp["t"], exp["T"]))),
    ):
        lines.append(f"{label:28}{a:10.2f}{b:10.2f}{o:10.2f}{e:10.2f}")
    DATA.mkdir(parents=True, exist_ok=True)
    txt = DATA / "ax_T879_ofprops_vs_baseline_2026-10-23.txt"
    txt.write_text("\n".join(lines) + f"\nfigure {png.relative_to(REPO)}\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(f"figure {png.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
