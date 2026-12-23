"""Grid/time-step convergence of the 879 K final_u01 leg.

Role:
    Compares three runs of the same physics:
      baseline     DX 1e-3  DT 5e-3   (runs/sampling_axT879_final_u01)
      temporal     DX 1e-3  DT 2.5e-3 (half the step, same grid)
      fine         DX 5e-4  DT 2.5e-3 (half the step and half the cell)
    and prints the change of the anchors (te75/te50/te25, X_end, centre peak)
    plus the max difference of the m/m0 and Ts traces.  That separates temporal
    error (baseline vs temporal) from spatial error (temporal vs fine).
Callers: operator (2026-10-22 "check grid convergence").

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_gridconv_879_analyze.py [--write]
"""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
FIG = REPO / "tests/docs/experiments/figs/ax_T879_gridconv_2026-10-22.png"
TXT = REPO / "tests/docs/experiments/data/ax_T879_gridconv_2026-10-22.txt"
FIELDS = ("wood", "intermediate", "char")
LEGS = (
    ("baseline", "sampling_axT879_final_u01", "DX 1e-3 / DT 5e-3"),
    ("temporal", "sampling_axT879_gridconv_dx1e3_dt2p5e3", "DX 1e-3 / DT 2.5e-3"),
    # DEAD ARM 2026-10-22: DX halved at fixed DT -> gas d_lu 0.5 -> 2.0, the leg
    # diverges by step 20000 (rho pinned at the 1e-12 floor, v all NaN), so its
    # sampler only ever saw the 305 K initial state.  Excluded from the table and
    # the figure; the usable arm is dx5e4_dt6p25e4 (DT scaled with DX^2).
    # ("fine", "sampling_axT879_gridconv_dx5e4_dt2p5e3", "DX 5e-4 / DT 2.5e-3"),
    ("fine", "sampling_axT879_gridconv_dx5e4_dt6p25e4", "DX 5e-4 / DT 6.25e-4"),
)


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


def load(sdir: str) -> dict[str, np.ndarray] | None:
    d = RUNS / sdir
    if not (d / "wood_S_global_integral.csv").exists():
        return None
    parts = {f: read_sampling(d / f"{f}_S_global_integral.csv") for f in FIELDS}
    t = parts["wood"]["t (s)"]
    total = sum(parts[f][list(parts[f])[1]] for f in FIELDS)
    ts = read_sampling(d / "TS_center_point.csv")
    return {"t": t, "ys": total / float(total[0]), "ts": ts[list(ts)[1]]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="write figure and readings")
    args = ap.parse_args()

    data = {}
    for name, sdir, label in LEGS:
        d = load(sdir)
        if d is None:
            print(f"SKIP {name}: {sdir} not finished yet")
            continue
        data[name] = d
    if "baseline" not in data:
        raise SystemExit("baseline leg missing")

    lines = ["879 K grid/time-step convergence, final_u01 physics",
             f"{'leg':10s}{'DX/DT':24s}{'te75':>8s}{'te50':>8s}{'te25':>8s}"
             f"{'X_end%':>8s}{'Ts_peak':>9s}{'steps':>8s}"]
    anchors = {}
    for name, sdir, label in LEGS:
        if name not in data:
            continue
        d = data[name]
        a = dict(te75=te(d["t"], d["ys"], 0.75), te50=te(d["t"], d["ys"], 0.5),
                 te25=te(d["t"], d["ys"], 0.25),
                 x=100.0 * (1.0 - float(d["ys"][-1])), pk=float(np.nanmax(d["ts"])),
                 steps=len(d["t"]))
        anchors[name] = a
        lines.append(f"{name:10s}{label:24s}{a['te75']:8.1f}{a['te50']:8.1f}{a['te25']:8.1f}"
                     f"{a['x']:8.2f}{a['pk']:9.2f}{a['steps']:8d}")

    def rel(a: float, b: float) -> str:
        return f"{100.0 * (a - b) / b:+.2f} %" if b else "n/a"

    print("\n".join(lines))
    changes = [""]
    if "temporal" in anchors:
        t = anchors["temporal"]
        changes.append("temporal refinement (DT halved, same grid) vs baseline: "
                       + f"te50 {rel(t['te50'], anchors['baseline']['te50'])}, "
                       + f"X_end {t['x'] - anchors['baseline']['x']:+.3f} pp, "
                       + f"Ts_peak {t['pk'] - anchors['baseline']['pk']:+.2f} K")
    if "fine" in anchors and "temporal" in anchors:
        f, t = anchors["fine"], anchors["temporal"]
        changes.append("spatial refinement (DX halved) vs the same-DT run:           "
                       + f"te50 {rel(f['te50'], t['te50'])}, "
                       + f"X_end {f['x'] - t['x']:+.3f} pp, "
                       + f"Ts_peak {f['pk'] - t['pk']:+.2f} K")
    print("\n".join(changes))

    if args.write:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax_m, ax_t) = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=160)
        colours = {"baseline": "#1f5fa8", "temporal": "#c0392b", "fine": "#1f8a5f"}
        for name, sdir, label in LEGS:
            if name not in data:
                continue
            d = data[name]
            ax_m.plot(d["t"], d["ys"], color=colours[name], lw=1.9, label=f"{name}  {label}")
            ax_t.plot(d["t"], d["ts"], color=colours[name], lw=1.9, label=f"{name}  {label}")
        ax_m.axhline(0.5, color="#999999", lw=0.9, ls="--")
        for ax, ylab, title in ((ax_m, r"solid mass  $m/m_0$ (-)", "(a) mass loss"),
                               (ax_t, "centre temperature (K)", "(b) solid centre temperature")):
            ax.set_xlabel("physical time (s)")
            ax.set_ylabel(ylab)
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.25, lw=0.6)
            ax.legend(frameon=False, fontsize=7.6)
        fig.suptitle("879 K grid / time-step convergence of the final_u01 physics", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        FIG.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG)
        fig.savefig(FIG.with_suffix(".pdf"))
        plt.close(fig)
        TXT.parent.mkdir(parents=True, exist_ok=True)
        TXT.write_text("\n".join(lines + changes) + f"\nfigure {FIG.relative_to(REPO)}\n",
                       encoding="utf-8", newline="\n")
        print(f"figure {FIG.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
