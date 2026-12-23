"""Radiation-fraction sensitivity table for the 879 K park3 leg.

Compares every finished 879 K leg that differs only in how much radiation the
bed absorbs:

    baseline (old book)    absorbed fraction 0.332  (a_s*lambda/dx at dx=1 mm)
    book (physical)        absorbed fraction 0.237  (1-exp(-a_s*lambda))
    absmatch               absorbed fraction 0.146  (bandAbsorption 180 -> 79)
    noemis                 absorbed fraction 0     (emissivity 0)

Prints X_end, the 50/75/90 % conversion times, the peak dX/dt and when it
happens, plus the centre temperature at a few probe times.  Read-only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import compare_park_macro_tga_scan as C  # noqa: E402, N812

LEGS = {
    "baseline (old book, 0.332)": ROOT / "runs" / "sampling_ax_T879_baseline_band",
    "book (physical, 0.237)": ROOT / "runs" / "_ours_T879_book" / "sampling",
    "absmatch (0.146)": ROOT / "runs" / "_ab2_absmatch" / "sampling",
    "noemis (0)": ROOT / "runs" / "_ab2_noemis" / "sampling",
}


def curve(leg: C.LbmLeg, t_query: float) -> float:
    c = leg.conversion
    t = np.asarray(c.t, dtype=float)
    x = np.asarray(c.y, dtype=float)
    if len(t) == 0:
        return float("nan")
    return float(np.interp(t_query, t, x))


def center_at(leg: C.LbmLeg, t_query: float) -> float:
    c = leg.center
    t = np.asarray(c.t, dtype=float)
    y = np.asarray(c.y, dtype=float)
    if len(t) == 0:
        return float("nan")
    return float(np.interp(t_query, t, y))


def main() -> int:
    first = True
    print(
        f"{'leg':22s} {'X_end':>6s} {'te50':>7s} {'te75':>7s} {'te90':>7s}"
        f" {'peak%':>6s} {'@t':>6s} {'X@100':>6s} {'X@150':>6s}"
        f" {'Tc@100':>7s} {'Tc@250':>7s}"
    )
    for name, path in LEGS.items():
        if not path.is_dir():
            print(f"{name:22s} MISSING {path}")
            continue
        leg = C.LbmLeg(path, "ours")
        if first:
            print("  metrics keys:", sorted(leg.metrics().keys()))
            first = False
        m = leg.metrics()
        conv = leg.conversion
        t = np.asarray(conv.t, dtype=float)
        x = np.asarray(conv.y, dtype=float)
        if len(t) > 10:
            d = np.gradient(x, t)
            i = int(np.argmax(d))
            peak, peak_t = float(d[i]), float(t[i])
        else:
            peak, peak_t = float("nan"), float("nan")
        print(
            f"{name:22s} {m['conversion_end_pct']:6.2f}"
            f" {m['te_Ys_050']:7.1f} {m['te_Ys_075']:7.1f} {m['te_Ys_090']:7.1f}"
            f" {peak:6.3f} {peak_t:6.0f}"
            f" {curve(leg, 100.0):6.2f} {curve(leg, 150.0):6.2f}"
            f" {center_at(leg, 100.0):7.1f} {center_at(leg, 250.0):7.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
