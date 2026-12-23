"""Role: trend-agreement metrics for the park6 3D-vs-ax matched-darcy comparison.

Callers: none (developer evidence tool, run by hand or from the evidence README).

The 50 s campaign window ends with almost no conversion on either side, so a
point-wise table cannot answer "do the two formats follow the SAME TREND".
This tool compares the two time series on their common window and reports, per
temperature and per series (surface solid temperature, centre solid temperature,
mass-loss fraction):

  * RMSE / MAE / bias against the ax curve,
  * the linear slope of each curve and their ratio (trend magnitude),
  * the ax-relative RMSE scaled by the ax curve's own rise (a slope-blind
    amplitude can still score well; the normalised number is the honest one),
  * the time each curve needs to reach half of its own end-to-end rise
    (timing agreement, insensitive to an offset).

Everything is read through ``compare_3d_vs_ax_park6`` helpers so the file
layout, units and the NUL-tolerant CSV reader stay single-sourced (R13).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_3d_vs_ax_park6 as cmp  # noqa: E402

EVID = Path("tests/docs/experiments/park6_3d_2026-11-01")

#: (series label, leg key, scale) — the scale only affects the printed units.
SERIES = (
    ("TS_surface", "TS_surface", 1.0),
    ("TS_center", "TS_center", 1.0),
    ("X", "X", 100.0),
)


def _series(leg: dict[str, np.ndarray], key: str) -> np.ndarray:
    if key == "X":
        return cmp.conversion(leg) * 100.0
    return leg[key]


def _half_rise_time(t: np.ndarray, y: np.ndarray) -> float:
    """Time at which ``y`` has covered half of its own total rise (nan if flat)."""
    if t.size == 0 or not np.all(np.isfinite(y)):
        return float("nan")
    rise = float(y[-1] - y[0])
    if abs(rise) < 1e-12:
        return float("nan")
    level = y[0] + 0.5 * rise
    idx = np.nonzero((y - level) * np.sign(rise) >= 0.0)[0]
    if idx.size == 0:
        return float("nan")
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    y0, y1 = float(y[i - 1]), float(y[i])
    if y1 == y0:
        return float(t[i])
    return float(t[i - 1] + (level - y0) * (t[i] - t[i - 1]) / (y1 - y0))


def _slope(t: np.ndarray, y: np.ndarray) -> float:
    if t.size < 2 or not np.all(np.isfinite(y)):
        return float("nan")
    return float(np.polyfit(t, y, 1)[0])


def _metrics(name: str, temp: int, t: np.ndarray, y_ax: np.ndarray, y_d3: np.ndarray) -> dict:
    diff = y_d3 - y_ax
    rmse = float(np.sqrt(np.mean(diff**2))) if diff.size else float("nan")
    mae = float(np.mean(np.abs(diff))) if diff.size else float("nan")
    bias = float(np.mean(diff)) if diff.size else float("nan")
    rise_ax = float(y_ax[-1] - y_ax[0]) if y_ax.size else float("nan")
    norm = abs(rise_ax)
    s_ax = _slope(t, y_ax)
    s_d3 = _slope(t, y_d3)
    return {
        "series": name,
        "T": temp,
        "n": int(t.size),
        "window_s": float(t[-1] - t[0]) if t.size else 0.0,
        "ax_start": float(y_ax[0]) if y_ax.size else float("nan"),
        "ax_end": float(y_ax[-1]) if y_ax.size else float("nan"),
        "d3_start": float(y_d3[0]) if y_d3.size else float("nan"),
        "d3_end": float(y_d3[-1]) if y_d3.size else float("nan"),
        "rmse": rmse,
        "mae": mae,
        "bias_d3_minus_ax": bias,
        "ax_rise": rise_ax,
        "rel_rmse": (rmse / norm) if norm > 1e-12 else float("nan"),
        "slope_ax": s_ax,
        "slope_d3": s_d3,
        "slope_ratio": (s_d3 / s_ax) if abs(s_ax) > 1e-12 else float("nan"),
        "t_half_ax": _half_rise_time(t, y_ax),
        "t_half_d3": _half_rise_time(t, y_d3),
    }


def _verdict(row: dict, threshold: float) -> str:
    rel = row["rel_rmse"]
    ratio = row["slope_ratio"]
    if not np.isfinite(rel) or not np.isfinite(ratio):
        return "flat (no trend to compare)"
    if rel <= threshold and 0.5 <= ratio <= 2.0:
        return "trend agrees"
    if 0.5 <= ratio <= 2.0:
        return "same trend, offset too large"
    return "different trend"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d3-root", default="runs/park6_3d_2026-11-01_w150",
                    help="3D run root (default: the 150 s matched-window campaign)")
    ap.add_argument("--d3-tag", default="3d", help="3D leg directory suffix (default: 3d)")
    ap.add_argument("--ax-root", action="append", dest="ax_roots", default=None,
                    help="ax matched-darcy root; repeat for fallbacks "
                         "(default: runs/park6_ax_2026-11-02_dar1e7)")
    ap.add_argument("--temps", nargs="*", type=int, default=list(cmp.TEMPS))
    ap.add_argument("--end", type=float, default=None, help="cap the common window [s]")
    ap.add_argument("--dt", type=float, default=1.0, help="common sampling grid [s]")
    ap.add_argument("--rel-rmse-threshold", type=float, default=0.35,
                    help="relative RMSE at/below which a series counts as agreeing")
    ap.add_argument("--out-dir", default=str(EVID))
    args = ap.parse_args()
    return run(args, Path(args.out_dir))


def run(args, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    ax_roots = [Path(p) for p in (args.ax_roots or ["runs/park6_ax_2026-11-02_dar1e7"])]
    rows: list[dict] = []
    missing: list[str] = []
    for temp in args.temps:
        d3_dir = cmp.find_dir(Path(args.d3_root), temp, args.d3_tag)
        d3 = cmp.load_leg(d3_dir) if d3_dir.is_dir() else {}
        ax_dir, ax = cmp.pick_ax_leg(ax_roots, temp)
        if "t" not in d3 or "t" not in ax:
            missing.append(f"T{temp}: d3={bool(d3.get('wood') is not None and 't' in d3)} "
                           f"ax={'t' in ax} (d3_dir={d3_dir}, ax_dir={ax_dir})")
            continue
        t_max = min(float(d3["t"][-1]), float(ax["t"][-1]))
        if args.end is not None:
            t_max = min(t_max, float(args.end))
        if t_max <= 0.0:
            missing.append(f"T{temp}: empty common window")
            continue
        times = np.arange(0.0, t_max + 1e-9, args.dt)
        ax_c = cmp.truncate(ax, t_max)
        d3_c = cmp.truncate(d3, t_max)
        for name, key, _scale in SERIES:
            # "X" is a derived series (mass-loss conversion), not a leg column:
            # only the point-temperature series need the column-presence check.
            if key != "X" and (key not in ax_c or key not in d3_c):
                missing.append(f"T{temp}/{name}: series missing")
                continue
            y_ax = cmp.interp(ax_c, key, times) if key != "X" else np.interp(
                times, ax_c["t"], cmp.conversion(ax_c))
            y_d3 = cmp.interp(d3_c, key, times) if key != "X" else np.interp(
                times, d3_c["t"], cmp.conversion(d3_c))
            if key == "X":
                y_ax = y_ax * 100.0
                y_d3 = y_d3 * 100.0
            row = _metrics(name, temp, times, y_ax, y_d3)
            row["verdict"] = _verdict(row, args.rel_rmse_threshold)
            rows.append(row)
            print(f"T{temp} {name:10s} n={row['n']:3d} rmse={row['rmse']:.4g} "
                  f"bias={row['bias_d3_minus_ax']:+.4g} rel={row['rel_rmse']:.3f} "
                  f"slope_ratio={row['slope_ratio']:.3f} -> {row['verdict']}")

    if not rows:
        print("no overlapping legs — refusing to write an empty trend table", file=sys.stderr)
        for line in missing:
            print(f"  {line}", file=sys.stderr)
        return 1

    csv_path = out_dir / "park6_3d_vs_ax_trend.csv"
    fields = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(fields) + "\n")
        for row in rows:
            fh.write(",".join(str(row[k]) for k in fields) + "\n")

    md = ["# park6 3D vs ax 趋势一致性（阻力匹配 darcy=1e7）", "",
          f"- 3D 根：`{args.d3_root}`（tag=`{args.d3_tag}`）",
          f"- ax 根：{', '.join(f'`{p}`' for p in ax_roots)}",
          f"- 公共窗口按每温度两侧较短者截断，网格 {args.dt:g} s；"
          f"`rel_rmse` = RMSE / |ax 曲线自身总变化|；`slope_ratio` = 3D 斜率 / ax 斜率。", "",
          "| 系列 | T[K] | n | 窗口[s] | RMSE | 偏差(3D−ax) | rel_rmse | 斜率比 | t½ ax | t½ 3D | 判读 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        md.append(
            f"| {row['series']} | {row['T']} | {row['n']} | {row['window_s']:.0f} | "
            f"{row['rmse']:.4g} | {row['bias_d3_minus_ax']:+.4g} | {row['rel_rmse']:.3f} | "
            f"{row['slope_ratio']:.3f} | {row['t_half_ax']:.1f} | {row['t_half_d3']:.1f} | "
            f"{row['verdict']} |")
    if missing:
        md += ["", "未比较：", *[f"- {line}" for line in missing]]
    (out_dir / "park6_3d_vs_ax_trend.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nwrote {csv_path} ({len(rows)} rows)")
    print(f"wrote {out_dir / 'park6_3d_vs_ax_trend.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
