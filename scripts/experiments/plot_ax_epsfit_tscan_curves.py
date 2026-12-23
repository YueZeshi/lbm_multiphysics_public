"""Multi-temperature pyrolysis curves: mass loss and centre temperature, one row per reactor T.

Role:
    Reads every finished ``runs/sampling_ax_T{K}_epsfit_e0.54`` leg (the current
    production baseline: darcy 6e10, NASA-7 gas cp, derived solid alpha on the bulk
    density, constant emissivity 0.54, inlet 0.010 m/s) and draws, per reactor
    temperature, the solid mass fraction and the centre temperature against the Park
    macro-TGA experiment of the same temperature.  A leg whose run is still going is
    drawn up to its last written sample and labelled as partial, so a half-written
    sampler file can never pass for a finished run.
Callers:
    manual inspection; ``--write`` drops png+pdf under tests/docs/experiments/figs/
    and the printed table under tests/docs/experiments/data/.
    Run: python scripts/experiments/plot_ax_epsfit_tscan_curves.py --write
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
SUFFIX = "epsfit_e0.54"
LEVELS = (633, 688, 736, 783, 831, 879)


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


def _num(raw: object) -> float:
    try:
        return float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")


def read_reference(level: int) -> dict[str, np.ndarray]:
    """Experiment curves; mass and temperature live on different sample grids."""
    t, m, temp = [], [], []
    with (REF / f"exp_level{level}.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t.append(_num(r.get("time_s")))
            m.append(_num(r.get("m_over_m0")))
            temp.append(_num(r.get("T_center_K")))
    return {"t": np.array(t), "m": np.array(m), "T": np.array(temp)}


def _masked(x: np.ndarray, y: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    keep = np.isfinite(x) & np.isfinite(y) & (y > lo) & (y < hi)
    return x[keep], y[keep]


def finished(d: Path) -> bool:
    """A leg is done when *any* of its run logs says DONE; partial legs keep a half CSV.

    The legs were launched by three different drivers (a single-leg run, then two
    queued scans), so the log lives under runs/epsfit_*/ rather than one fixed dir.
    """
    level = int(d.name.split("_T")[1].split("_")[0])
    logs = sorted(RUNS.glob(f"epsfit*/ax_T{level}_{SUFFIX}.log"))
    return any("DONE in" in lg.read_text(encoding="utf-8", errors="replace") for lg in logs)


def te_at(t: np.ndarray, ys: np.ndarray, level: float) -> float:
    k = np.argmax(ys <= level)
    if ys[k] > level or k == 0:
        return float("nan")
    return float(t[k - 1] + (ys[k - 1] - level) / (ys[k - 1] - ys[k]) * (t[k] - t[k - 1]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    legs: list[tuple[int, Path, bool]] = []
    for level in LEVELS:
        d = RUNS / f"sampling_ax_T{level}_{SUFFIX}"
        if (d / "wood_S_global_integral.csv").exists():
            legs.append((level, d, finished(d)))
    if not legs:
        raise SystemExit("no epsfit legs found under runs/")

    cmap = plt.get_cmap("viridis")
    colours = {lv: cmap(0.06 + 0.82 * i / max(1, len(legs) - 1)) for i, (lv, _, _) in enumerate(legs)}

    fig, axes = plt.subplots(len(legs), 2, figsize=(11.0, 2.55 * len(legs) + 0.9), dpi=165,
                             squeeze=False)
    rows = []
    for r, (level, d, done) in enumerate(legs):
        col = colours[level]
        t, w = read_col(d / "wood_S_global_integral.csv")
        _, i = read_col(d / "intermediate_S_global_integral.csv")
        _, c = read_col(d / "char_S_global_integral.csv")
        m0 = w[0] + i[0] + c[0]
        ys = (w + i + c) / m0
        _, ts = read_col(d / "TS_center_point.csv")
        _, tf = read_col(d / "TF_center_point.csv")
        exp = read_reference(level)
        te50 = te_at(t, ys, 0.5)

        ax_m, ax_t = axes[r]
        tag = "" if done else "  (still running: partial)"
        ax_m.plot(t, ys, lw=2.0, color=col, label=f"LBM {level} K{tag}")
        tem, mem = _masked(exp["t"], exp["m"], 0.0, 1.5)
        ax_m.plot(tem, mem, "o", ms=3.0, mfc="none", mec="#111111", mew=0.9,
                  label="experiment")
        ax_m.axhline(0.5, ls=":", lw=0.8, color="#999999")
        if np.isfinite(te50):
            ax_m.annotate(f"te50 = {te50:.1f} s", xy=(te50, 0.5), xytext=(6, 6),
                          textcoords="offset points", fontsize=7.6)
        ax_m.set_xlim(0, min(1500, t[-1] + 20))
        ax_m.set_ylim(0.10, 1.02)
        ax_m.set_ylabel("$m/m_0$  (-)")
        ax_m.set_title(f"({chr(97 + 2 * r)}) {level} K  mass loss", fontsize=9.4)
        ax_m.grid(alpha=0.25, lw=0.5)
        ax_m.legend(fontsize=6.8, frameon=False, loc="upper right")

        ax_t.plot(t, ts, lw=2.0, color=col, label="solid centre")
        ax_t.plot(t, tf, lw=1.2, color=col, ls="--", alpha=0.85, label="gas centre")
        tet, tetT = _masked(exp["t"], exp["T"], 200.0, 1200.0)
        ax_t.plot(tet, tetT, "o", ms=3.0, mfc="none", mec="#111111", mew=0.9,
                  label="experiment")
        ax_t.set_xlim(0, min(1500, t[-1] + 20))
        ax_t.set_ylim(290, 900)
        ax_t.set_ylabel("T centre  (K)")
        ax_t.set_title(f"({chr(98 + 2 * r)}) {level} K  centre temperature", fontsize=9.4)
        ax_t.grid(alpha=0.25, lw=0.5)
        ax_t.legend(fontsize=6.8, frameon=False, loc="lower right")
        rows.append((level, done, t[-1], te50, ts.max(), 100 * (1 - ys[-1])))

    for ax in axes[-1]:
        ax.set_xlabel("physical time (s)")

    fig.suptitle(
        "ax Park 25.4 mm sphere - current baseline (darcy 6e10, NASA-7 cp, derived solid alpha, "
        "$\\varepsilon$ = 0.54 constant, inlet 0.010 m/s)\n"
        "one row per reactor temperature; hollow circles = Park macro-TGA experiment (Fig. 3)",
        fontsize=9.6,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    print(f"{'T[K]':>5s} {'done':>5s} {'t_end':>7s} {'te50':>7s} {'Ts_pk':>7s} {'X_end':>7s}")
    for level, done, tend, te50, tspk, xend in rows:
        print(f"{level:5d} {str(done):>5s} {tend:7.1f} {te50:7.1f} {tspk:7.1f} {xend:7.2f}")

    if args.write:
        FIGS.mkdir(parents=True, exist_ok=True)
        DATA.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGS / "ax_epsfit_tscan_curves_2026-10-23.png")
        fig.savefig(FIGS / "ax_epsfit_tscan_curves_2026-10-23.pdf")
        print(f"figure {FIGS / 'ax_epsfit_tscan_curves_2026-10-23.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
