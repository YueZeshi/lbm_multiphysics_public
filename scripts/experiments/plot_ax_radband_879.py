"""Compare the two radiation deposition geometries (surface shell vs border band) at 879 K.

Role:
    Reads the two band legs (`runs/sampling_axT879_radband*`), overlays the two shell
    corners measured earlier (``eps ramp`` 107.2 s and the OpenFOAM-optical-depth
    ``eps 0.2366`` 206.8 s), the Park experiment (Fig.3) and OpenFOAM v2606, and writes
    one figure + one readings file.  The point of the figure is the ordering: the band
    geometry buys ~75 s relative to the same blackbody flux on a thin shell, and it lands
    on the SLOW side of the experiment.
Callers:
    scripts/experiments/ax_radband_879_runner.py output -> this script -> docs report.
    Run: python scripts/experiments/plot_ax_radband_879.py [--write]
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
    ("axT879_radband", "band a_s=180 1/m, lambda=1.5 mm, eps 0.70->0.92", "#1f77b4"),
    ("axT879_radband_eps1", "band, eps = 1.0", "#2ca02c"),
)
SHELL = (
    ("shell, eps 0.70->0.92", 107.2),
    ("shell, eps 0.2366 (OF P1 depth)", 206.8),
)


def read_samples(tag: str) -> dict[str, np.ndarray]:
    """Time axis (s), solid mass fraction, centre solid temperature."""
    d = RUNS / f"sampling_{tag}"
    pools = {}
    for field in ("wood", "intermediate", "char"):
        path = d / f"{field}_S_global_integral.csv"
        with path.open(encoding="utf-8", newline="") as fh:
            rows = [r for r in csv.reader(fh) if len(r) >= 2 and _isnum(r[0])]
        for r in rows:
            pools.setdefault(float(r[0]), 0.0)
            pools[float(r[0])] += float(r[1])
    ts = np.array(sorted(pools))
    ms = np.array([pools[t] for t in ts])
    ts_c, tsc = _column(d / "TS_center_point.csv", 1)
    return {
        "t": ts,
        "m": ms / ms[0],
        "t_ts": ts_c,
        "ts": tsc,
    }


def _isnum(text: str) -> bool:
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True


def _column(path: Path, idx: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.reader(fh):
            if len(r) > idx and _isnum(r[0]) and _isnum(r[idx]):
                xs.append(float(r[0]))
                ys.append(float(r[idx]))
    return np.array(xs), np.array(ys)


def read_reference() -> tuple[dict, dict]:
    exp = {}
    with (REF / "exp_level879.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    exp["t"] = np.array([_num(r["time_s"]) for r in rows])
    exp["m"] = np.array([_num(r["m_over_m0"]) for r in rows])
    exp["T"] = np.array([_num(r["T_center_K"]) for r in rows])
    of = {}
    with (REF / "of_ax_level879.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    of["t"] = np.array([float(r["time_s"]) for r in rows])
    of["m"] = np.array([float(r["m_total_m0"]) for r in rows])
    of["T"] = np.array([float(r["T_solid_center_K"]) for r in rows])
    keep = of["t"] <= 520.0
    for key in of:
        of[key] = of[key][keep]
    return exp, of


def _num(text: str) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def te50(ms: np.ndarray, ts: np.ndarray) -> float:
    prev = None
    for t, m in zip(ts, ms):
        if m <= 0.5:
            if prev is None:
                return float(ts[0])
            t0, m0 = prev
            return float(t0 + (0.5 - m0) * (t - t0) / (m - m0))
        prev = (t, m)
    return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    data = {tag: read_samples(tag) for tag, _label, _c in LEGS}
    exp, of = read_reference()

    fig, (ax_m, ax_t) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    for tag, label, colour in LEGS:
        d = data[tag]
        ax_m.plot(d["t"], d["m"], color=colour, lw=1.7, label=f"LBM {label}")
        ax_t.plot(d["t_ts"], d["ts"], color=colour, lw=1.7, label=f"LBM {label}")
    ax_m.plot(exp["t"], exp["m"], "o", ms=4.0, mfc="none", mec="#111111", mew=1.1,
              label="Park experiment (Fig. 3)")
    ax_m.plot(of["t"], of["m"], "-.", color="#c0392b", lw=1.5, label="OpenFOAM ax v2606")
    ax_t.plot(exp["t"], exp["T"], "o", ms=4.0, mfc="none", mec="#111111", mew=1.1,
              label="Park experiment (Fig. 3)")
    ax_t.plot(of["t"], of["T"], "-.", color="#c0392b", lw=1.5, label="OpenFOAM ax v2606")
    for ax in (ax_m, ax_t):
        ax.set_xlim(0, 520)
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_xlabel("physical time (s)")
    ax_m.set_ylabel("solid mass fraction  $m/m_0$ (-)")
    ax_m.axhline(0.5, ls="--", lw=0.8, color="#999999")
    ax_m.legend(frameon=False, fontsize=7.2, loc="upper right")
    ax_t.set_ylabel("solid centre temperature (K)")
    ax_t.legend(frameon=False, fontsize=7.2, loc="lower right")
    ax_m.set_title("(a) mass loss", fontsize=10)
    ax_t.set_title("(b) centre temperature", fontsize=10)

    fig.suptitle(
        "879 K Park sphere - radiation deposition geometry: border band vs surface shell\n"
        "band = Zuk Eq.22 / OpenFOAM borderAs-borderL (a_s x lambda layer, 52 border cells)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    rows = []
    for tag, label, _c in LEGS:
        d = data[tag]
        rows.append((label, te50(d["m"], d["t"]), 100.0 * (1.0 - d["m"][-1]),
                     float(d["ts"].max())))
    for label, value in SHELL:
        rows.append((label, value, float("nan"), float("nan")))
    print(f"{'deposition':46s} {'te50 [s]':>9s} {'X_end [%]':>10s} {'Ts_peak [K]':>12s}")
    for label, t50, xend, tpk in rows:
        print(f"{label:46s} {t50:9.1f} {xend:10.2f} {tpk:12.1f}")
    print(f"{'Park experiment (Fig. 3)':46s} {139.9:9.1f} {82.90:10.2f} {862.6:12.1f}")
    print(f"{'OpenFOAM ax v2606':46s} {128.5:9.1f} {80.77:10.2f} {865.1:12.1f}")

    if args.write:
        FIG2 = FIGS
        FIG2.mkdir(parents=True, exist_ok=True)
        DATA.mkdir(parents=True, exist_ok=True)
        out = FIG2 / "ax_T879_radband_vs_shell_2026-10-23.png"
        fig.savefig(out)
        fig.savefig(out.with_suffix(".pdf"))
        print(f"figure {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
