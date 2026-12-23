"""Attribute the 3D-vs-ax conversion offset: is ``X`` a function of one temperature alone?

Role:
    The 150 s comparison shows 3D converting faster than ax (``X`` +4.7 pp at 879 K, +10.9 pp at 831 K) while
    its surface is also hotter (+58 K / +42 K mean bias). This script tests whether the conversion offset is
    *explained* by the temperature offset: it diffs ``X`` against ``TS_surface`` and against ``TS_center``
    instead of against time, so two legs that share one X(T) law collapse onto one curve even when their
    heating histories differ. Whichever field collapses better names the temperature that actually drives the
    conversion comparison.

Callers:
    ``tests/docs/experiments/park6_3d_2026-11-01/README.md`` §7.5 (residual attribution of the 150 s
    six-temperature campaign). Reads the archived ``raw_sampling/`` legs through the comparator helpers.

Reading the output:
    ``rmse_pp`` is the leftover conversion difference at equal temperature; ``collapse_ratio =
    rmse_pp / |bias_time_pp|``. Ratio below ~0.35 means "the offset is explained by that temperature".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import compare_3d_vs_ax_park6 as cmp
import numpy as np

TEMPS = (633, 688, 736, 783, 831, 879)
FIELDS = (("TS_surface", "表面"), ("TS_center", "中心"))


def paired(leg: dict, field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(t, T_field, X)`` from one leg, keeping only rows where all three are finite."""
    t = np.asarray(leg["t"], dtype=float)
    temp = np.asarray(leg[field], dtype=float)
    x = cmp.conversion(leg)
    ok = np.isfinite(t) & np.isfinite(temp) & np.isfinite(x)
    return t[ok], temp[ok], x[ok]


def collapse(d3: dict, ax: dict, field: str, n: int = 61) -> dict:
    """Interpolate both legs' ``X`` onto a shared ``T_field`` grid and measure the leftover difference."""
    t3, s3, x3 = paired(d3, field)
    ta, sa, xa = paired(ax, field)
    if t3.size < 3 or ta.size < 3:
        return {"overlap_K": 0.0}
    lo = max(float(np.min(s3)), float(np.min(sa)))
    hi = min(float(np.max(s3)), float(np.max(sa)))
    if not hi > lo:
        return {"overlap_K": 0.0}
    grid = np.linspace(lo, hi, n)
    o3 = np.argsort(s3)
    oa = np.argsort(sa)
    y3 = np.interp(grid, s3[o3], x3[o3])
    ya = np.interp(grid, sa[oa], xa[oa])
    diff = y3 - ya
    # Time-based bias over the common window (the number the comparator already reports).
    common_t = min(float(t3.max()), float(ta.max()))
    tg = np.linspace(0.0, common_t, n)
    keep3 = t3 <= common_t + 1e-9
    keepa = ta <= common_t + 1e-9
    bias_t = float(np.mean(np.interp(tg, t3[keep3], x3[keep3]) - np.interp(tg, ta[keepa], xa[keepa])))
    rmse = float(np.sqrt(np.mean(diff**2)))
    return {
        "overlap_K": hi - lo,
        "ts_lo": lo,
        "ts_hi": hi,
        # conversion is a FRACTION here; report in percentage points
        "bias_time_pp": bias_t * 100.0,
        "rmse_pp": rmse * 100.0,
        "max_abs_pp": float(np.max(np.abs(diff))) * 100.0,
        "collapse_ratio": rmse / abs(bias_t) if bias_t else float("nan"),
    }


def main() -> int:
    """Print the collapse table (one row per temperature, one column pair per temperature field)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--d3-root", default="runs/park6_3d_2026-11-01_w150poly")
    ap.add_argument("--d3-tag", default="3d")
    ap.add_argument("--ax-root", action="append", default=None)
    ap.add_argument("--temps", default=",".join(str(t) for t in TEMPS))
    ap.add_argument("--end", type=float, default=150.0)
    args = ap.parse_args()

    temps = [int(t) for t in args.temps.replace(" ", ",").split(",") if t]
    ax_roots = [Path(p) for p in (args.ax_root or ["runs/park6_ax_2026-11-02_dar1e7_narrow"])]
    header = ["| T | 时间偏差 [pp] |"]
    sep = ["|---|---|"]
    for field, label in FIELDS:
        header.append(f"{label}温等温残差 RMSE [pp] | {label}温 collapse_ratio |")
        sep.extend(["---", "---"])
    print("".join(header))
    print("".join(sep))

    any_overlap = False
    for temp in temps:
        d3_dir = cmp.find_dir(Path(args.d3_root), temp, args.d3_tag)
        ax_dir, _leg = cmp.pick_ax_leg(ax_roots, temp)
        if not d3_dir.is_dir() or not ax_dir.is_dir():
            print(f"| {temp} | 缺腿 |" + " — | — |" * len(FIELDS))
            continue
        d3 = cmp.truncate(cmp.load_leg(d3_dir), args.end)
        ax = cmp.truncate(cmp.load_leg(ax_dir), args.end)
        cells = [f"| {temp} |"]
        bias_t = None
        for field, _label in FIELDS:
            res = collapse(d3, ax, field)
            if res.get("overlap_K", 0.0) <= 0:
                cells.extend([" — |", " — |"])
                continue
            any_overlap = True
            bias_t = res["bias_time_pp"]
            cells.append(f" {res['rmse_pp']:.2f} | {res['collapse_ratio']:.2f} |")
        if bias_t is None:
            cells.insert(1, " 无重叠 |")
        else:
            cells.insert(1, f" {bias_t:+.2f} |")
        print("".join(cells))

    if not any_overlap:
        print("no leg pairs with overlap — refusing to conclude", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
