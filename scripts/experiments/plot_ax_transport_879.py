"""879 K: centre temperature and mass loss for the corrected viscosity book.

Role:
    Plot ``runs/sampling_*`` of the 879 K legs against the Park experiment
    (Fig. 3) and the OpenFOAM-v2606 reference:
      * baseline            -> epsfit e0.54  (kinematic nu, DT 5e-3)
      * kinematic, DT 2.5e-3 -> isolates the TIME STEP
      * dynamic,   DT 2.5e-3 -> the corrected OF mu book (nu = mu/rho_g)
    Writes ``tests/docs/experiments/figs/ax_T879_transport_.png``
    (+ .pdf) and ``.../data/ax_T879_transport_.txt``.

Callers:
    ``python scripts/experiments/plot_ax_transport_879.py`` (manual)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "tests" / "docs" / "experiments" / "figs" / "ax_T879_transport_2026-10-24"
TXT = ROOT / "tests" / "docs" / "experiments" / "data" / "ax_T879_transport_2026-10-24.txt"
REF = ROOT / "data" / "reference" / "park_macro_tga_of_v2606"

LEGS = [
    ("kinematic nu, DT 5e-3 (baseline)",
     ROOT / "runs" / "sampling_ax_T879_epsfit_e0.54", "#1f77b4", "-"),
    ("kinematic nu, DT 2.5e-3 (time-step control)",
     ROOT / "runs" / "sampling_ax_T879_trsp_kin_dt2p5", "#2ca02c", "--"),
    ("dynamic nu = mu/rho_g, DT 2.5e-3 (OF book)",
     ROOT / "runs" / "sampling_ax_T879_trsp_dynvisc_dt2p5_dt2p5", "#d62728", "-"),
]


def _rows(path: Path) -> np.ndarray:
    data = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].lstrip().startswith("#"):
                continue
            try:
                data.append([float(row[0]), float(row[1])])
            except (ValueError, IndexError):
                continue
    return np.array(data, dtype=float)


def series(leg: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, m/m0, T_centre) on the sampling grid."""
    fields = ("wood", "intermediate", "char")
    stacks = [_rows(leg / f"{f}_S_global_integral.csv") for f in fields]
    m0 = floats_at_zero = sum(arr[0, 1] for arr in stacks)
    times = stacks[0][:, 0]
    mass = np.zeros_like(times)
    for arr in stacks:
        mass += np.interp(times, arr[:, 0], arr[:, 1])
    temp = _rows(leg / "TS_center_point.csv")
    return times, mass / floats_at_zero if m0 else mass, np.interp(times, temp[:, 0], temp[:, 1])


def read_ref(name: str, y: str) -> tuple[np.ndarray, np.ndarray]:
    path = REF / name
    header: list[str] | None = None
    rows: list[list[str]] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row:
                continue
            if header is None:
                header = [c.strip() for c in row]
                continue
            rows.append(row)
    assert header is not None
    ix = header.index("time_s")
    iy = header.index(y)
    t, v = [], []
    for row in rows:
        try:
            yv = float(row[iy])
        except (ValueError, IndexError):
            continue
        if not np.isfinite(yv):
            continue
        t.append(float(row[ix]))
        v.append(yv)
    return np.array(t), np.array(v)


def te50(t: np.ndarray, m: np.ndarray) -> float:
    below = np.where(m <= 0.5)[0]
    if below.size == 0:
        return float("nan")
    i = int(below[0])
    if i == 0:
        return float(t[0])
    t0, t1, m0, m1 = t[i - 1], t[i], m[i - 1], m[i]
    return float(t0 + (m0 - 0.5) * (t1 - t0) / (m0 - m1)) if m0 != m1 else float(t1)


def main() -> int:
    FIG.parent.mkdir(parents=True, exist_ok=True)
    TXT.parent.mkdir(parents=True, exist_ok=True)

    exp_t, exp_m = read_ref("exp_level879.csv", "m_over_m0")
    exp_tt, exp_T = read_ref("exp_level879.csv", "T_center_K")
    of_t, of_m = read_ref("of_ax_level879.csv", "m_total_m0")
    of_tt, of_T = read_ref("of_ax_level879.csv", "T_solid_center_K")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    lines = []

    for label, leg, colour, style in LEGS:
        if not (leg / "TS_center_point.csv").exists():
            print(f"skip (no sampling): {leg.name}")
            continue
        t, m, T = series(leg)
        axes[0].plot(t, m, color=colour, ls=style, lw=1.9, label=label)
        axes[1].plot(t, T, color=colour, ls=style, lw=1.9, label=label)
        lines.append((label, leg.name, te50(t, m), float(np.max(T)), float(t[np.argmax(T)]), float(m[-1])))

    axes[0].plot(exp_t, exp_m, "o-", color="black", ms=3.4, lw=1.4, label="Park experiment (Fig. 3)", zorder=6)
    axes[0].plot(of_t, of_m, color="#ff7f0e", lw=2.2, ls=(0, (5, 2)), label="OpenFOAM v2606", zorder=5)
    axes[0].axhline(0.5, color="0.7", lw=0.9, ls=":")
    axes[0].set_xlabel("time [s]")
    axes[0].set_ylabel("m / m0 [-]")
    axes[0].set_title("(a) mass loss")
    axes[0].set_xlim(0, 520)
    axes[0].set_ylim(0.12, 1.04)

    axes[1].plot(exp_tt, exp_T, "o-", color="black", ms=3.4, lw=1.4, label="Park experiment (Fig. 3)", zorder=6)
    axes[1].plot(of_tt, of_T, color="#ff7f0e", lw=2.2, ls=(0, (5, 2)), label="OpenFOAM v2606", zorder=5)
    axes[1].axhline(879.0, color="0.55", lw=0.9, ls="--")
    axes[1].annotate("wall 879 K", xy=(6, 879.0), xytext=(6, 856), fontsize=9, color="0.35")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("centre temperature [K]")
    axes[1].set_title("(b) centre temperature")
    axes[1].set_xlim(0, 520)

    for ax in axes:
        ax.grid(alpha=0.28, lw=0.6)
        ax.legend(fontsize=7.6, loc="best", framealpha=0.9)

    fig.suptitle("879 K Park pellet - the viscosity book (OF mu vs kinematic nu), ax AB/BGK", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG.with_suffix(".png"), dpi=160)
    fig.savefig(FIG.with_suffix(".pdf"))

    texp = read_ref("exp_level879.csv", "m_over_m0")
    lines.append(("Park experiment", "exp_level879", te50(*texp), float(np.max(exp_T)), float(exp_tt[np.argmax(exp_T)]), float(exp_m[-1])))
    lines.append(("OpenFOAM v2606", "of_ax_level879", te50(of_t, of_m), float(np.max(of_T)), float(of_tt[np.argmax(of_T)]), float(of_m[-1])))

    with TXT.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("# 879 K transport book comparison (ax AB/BGK, DT 2.5e-3 unless noted)\n")
        fh.write("# leg, dir, te50 [s], T_centre peak [K], t(peak) [s], m/m0 end\n")
        for label, d, a, b, c, e in lines:
            fh.write(f"{label}, {d}, {a:.2f}, {b:.2f}, {c:.1f}, {e:.4f}\n")
    for label, d, a, b, c, e in lines:
        print(f"{label:52s} te50={a:7.2f}s  Tpk={b:7.2f}K @{c:6.1f}s  m/m0_end={e:.4f}")
    print(f"wrote {FIG.with_suffix('.png').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
