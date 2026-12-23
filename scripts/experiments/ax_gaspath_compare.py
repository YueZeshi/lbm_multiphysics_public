"""Compare the gas path around the pellet: our ax legs vs the OpenFOAM v2606 run.

Role:
    Print the gas and solid temperature on both sides of the particle surface,
    plus the pellet velocity, for a chosen temperature, so the early-time heat
    path can be compared channel by channel instead of inferred:

    * OpenFOAM: ``T_gas_surface_K`` / ``T_solid_surface_K`` from
      ``data/reference/park_macro_tga_of_v2606/of_ax_level{K}.csv``;
    * Park experiment: ``T_center_K`` / ``T_surface_K`` from
      ``exp_level{K}.csv``;
    * our ax legs: ``runs/sampling_ax_T{K}_<tag>/TS_surface_point.csv`` and
      ``TF_surface_point.csv`` (the probe sits at the pellet top, z = 162 mm).

    Reading it: if the OpenFOAM gas just outside the particle stays near the
    wall temperature while ours collapses by hundreds of kelvin, the missing
    step is a gas-side one (radiation into the gas, or the gas energy book),
    not the solid conductivity or the kinetics.

Callers:
    ``python scripts/experiments/ax_gaspath_compare.py --level 879 --tag baseline_band``
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data" / "reference" / "park_macro_tga_of_v2606"


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return [r for r in csv.reader(fh) if r and not r[0].startswith("#")]


def _float(value: str, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _series(path: Path, t_col: int, v_col: int) -> list[tuple[float, float]]:
    """Return (t, value) pairs skipping rows whose value cell is not numeric."""
    out: list[tuple[float, float]] = []
    rows = _rows(path)
    if not rows:
        return out
    header = [c.strip() for c in rows[0]]
    for raw in rows[1:]:
        if len(raw) <= max(t_col, v_col):
            continue
        t = _float(raw[t_col])
        v = _float(raw[v_col])
        if t == t or v == v:  # both finite
            out.append((t, v))
    return out


def _at(series: list[tuple[float, float]], t: float) -> float:
    if not series:
        return float("nan")
    best = min(series, key=lambda kv: abs(kv[0] - t))
    return best[1] if abs(best[0] - t) <= 3.0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=879)
    ap.add_argument("--tag", default="baseline_band")
    ap.add_argument("--times", default="10,25,50,75,100,150,200,250")
    args = ap.parse_args()
    times = [float(t) for t in args.times.split(",")]

    of_path = REF / f"of_ax_level{args.level}.csv"
    of_rows = _rows(of_path)
    of_cols = [c.strip() for c in of_rows[0]] if of_rows else []
    exp_g = _series(REF / f"exp_level{args.level}.csv", 0, 3)  # T_center_K
    exp_s = _series(REF / f"exp_level{args.level}.csv", 0, 4)  # T_surface_K
    leg = ROOT / "runs" / f"sampling_ax_T{args.level}_{args.tag}"
    ts_s = _series(leg / "TS_surface_point.csv", 0, 1)
    tf_s = _series(leg / "TF_surface_point.csv", 0, 1)
    ts_c = _series(leg / "TS_center_point.csv", 0, 1)
    yseries = _series(leg / "wood_S_global_integral.csv", 0, 1)

    def of_val(col: str, t: float) -> float:
        if col not in of_cols:
            return float("nan")
        idx = of_cols.index(col)
        for r in of_rows[1:]:
            if _float(r[0]) == t:
                return _float(r[idx])
        return float("nan")

    print(f"level {args.level} K   our leg tag = {args.tag}")
    print(f"{'t[s]':>5} {'our Ts_s':>8} {'OF Ts_s':>8} {'exp Ts_s':>8} {'our Tf_s':>8} {'OF Tg_s':>8} "
          f"{'our Ts_c':>8} {'OF Ts_c':>8} {'exp Tc':>7} {'OF Tg_c':>8}")
    print("-" * 100)
    for t in times:
        print(
            f"{t:5.0f} {_at(ts_s, t):8.1f} {of_val('T_solid_surface_K', t):8.1f} {_at(exp_s, t):8.1f} "
            f"{_at(tf_s, t):8.1f} {of_val('T_gas_surface_K', t):8.1f} "
            f"{_at(ts_c, t):8.1f} {of_val('T_solid_center_K', t):8.1f} {_at(exp_g, t):7.1f} "
            f"{of_val('T_gas_center_K', t):8.1f}"
        )
    if yseries:
        t_end = yseries[-1][0]
        print(f"\nsolid inventory end: m/m0 = {yseries[-1][1]:.4f} at t = {t_end:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
