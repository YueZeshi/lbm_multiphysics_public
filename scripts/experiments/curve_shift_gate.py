"""Role: Decide the pre-registered H-shift / H-slope question for a long-horizon pair.

Callers: `scripts/experiments/run_*` drivers and the audit table in
    `docs/audit/lbm3d_vs_lbm_ax_parity_2026-11-16.md` §3.5.

The pre-registration (experiment README §8.42) says, before the 300 s legs land:

* H-shift  -- the 3D curve is the ax curve shifted left by the measured onset lag:
             after shifting, every point |ΔX| ≤ 2 pp and X(300 s) within 2 pp.
* H-slope  -- a real rate/power difference: the post-shift |ΔX| grows monotonically
             or exceeds 2 pp at the end.

This tool measures exactly that and prints one verdict.  It is deliberately unable to
look at temperature: the clock-free temperature comparison lives in `curve_align.py`.

Both trees are read with `wood_S_global_integral.csv` (solid wood inventory), and
`X(t) = 1 - m(t)/m(0)` is formed per side with each side's OWN `m(0)`.  That matters:
the two calipers start from the same 5.4056e-03 kg, but anchoring each side to its own
initial value keeps the comparison meaningful if a side ever starts slightly off.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

WOOD = "wood_S_global_integral.csv"
BAND_PP = 2.0


def read_curve(tree: str | Path) -> tuple[list[float], list[float]]:
    """Return (times, X) for one leg tree; raise SystemExit on an unusable file."""
    base = Path(tree)
    hits = sorted(base.rglob(WOOD))
    if len(hits) != 1:
        raise SystemExit(
            f"NO TEETH: {base} contains {len(hits)} {WOOD} files, need exactly 1"
        )
    path = hits[0]
    times: list[float] = []
    mass: list[float] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if len(row) != 2:
                continue
            try:
                t = float(row[0])
                m = float(row[1])
            except ValueError:
                continue
            times.append(t)
            mass.append(m)
    if len(times) < 3:
        raise SystemExit(f"NO TEETH: {path} has {len(times)} numeric rows, need >= 3")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise SystemExit(f"NO TEETH: {path} time is not strictly increasing")
    if mass[0] <= 0.0:
        raise SystemExit(f"NO TEETH: {path} starts at m(0)={mass[0]:.6e} kg")
    x = [1.0 - m / mass[0] for m in mass]
    return times, x


def sample(times: list[float], values: list[float], t: float) -> float | None:
    """Linear interpolation; None outside the sampled window."""
    if t < times[0] or t > times[-1]:
        return None
    lo, hi = 0, len(times) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if times[mid] <= t:
            lo = mid
        else:
            hi = mid
    span = times[hi] - times[lo]
    if span <= 0.0:
        return values[lo]
    w = (t - times[lo]) / span
    return values[lo] + w * (values[hi] - values[lo])


def onset(times: list[float], values: list[float], level: float) -> float | None:
    """First crossing time of `level` (linear interpolation), None if never reached."""
    for i in range(1, len(values)):
        if values[i] >= level and values[i - 1] < level:
            span = values[i] - values[i - 1]
            if span <= 0.0:
                return times[i]
            w = (level - values[i - 1]) / span
            return times[i - 1] + w * (times[i] - times[i - 1])
    return None


def shifted_gap(
    ax_t: list[float],
    ax_x: list[float],
    d3_t: list[float],
    d3_x: list[float],
    lag: float,
    start: float,
) -> tuple[list[tuple[float, float, float, float]], float]:
    """Compare at matched thermal age: ax(t) against 3D(t − lag).

    3D LEADS, so 3D's state at clock time `t − lag` equals ax's state at `t`; sampling the
    3D curve at `t + lag` would double the shift instead of cancelling it.
    """
    rows: list[tuple[float, float, float, float]] = []
    worst = 0.0
    for t, xa in zip(ax_t, ax_x):
        if t < start:
            continue
        xd = sample(d3_t, d3_x, t - lag)
        if xd is None:
            continue
        gap = xd - xa
        worst = max(worst, abs(gap))
        rows.append((t, xa, xd, gap))
    return rows, worst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=True, help="axisymmetric leg tree")
    ap.add_argument("--three-d", required=True, dest="three_d", help="3D leg tree")
    ap.add_argument("--lag", type=float, default=None,
                    help="thermal-age lag in seconds; default = onset(ax) - onset(3D) at 1 %%")
    ap.add_argument("--level", type=float, default=1.0,
                    help="percent conversion used to measure the lag (default 1 %%)")
    ap.add_argument("--band", type=float, default=BAND_PP,
                    help=f"pre-registered half-band in percentage points (default {BAND_PP})")
    ap.add_argument("--start", type=float, default=None,
                    help="only compare after this time; default = the 3D onset")
    ap.add_argument("--every", type=float, default=10.0, help="row spacing in seconds")
    args = ap.parse_args(argv)

    ax_t, ax_x = read_curve(args.ax)
    d3_t, d3_x = read_curve(args.three_d)

    lag = args.lag
    if lag is None:
        a1 = onset(ax_t, ax_x, args.level / 100.0)
        d1 = onset(d3_t, d3_x, args.level / 100.0)
        if a1 is None or d1 is None:
            raise SystemExit(
                f"NO TEETH: one side never reaches {args.level:g} % "
                f"(ax={a1}, 3D={d1}); pass --lag explicitly"
            )
        lag = a1 - d1

    if args.start is not None:
        start = args.start
    else:
        # first time whose shifted 3D lookup is still inside the 3D curve
        start = max(ax_t[0], d3_t[0] + lag)
    rows, worst = shifted_gap(ax_t, ax_x, d3_t, d3_x, lag, start)
    if not rows:
        raise SystemExit("NO TEETH: no overlapping samples after the requested start time")

    print(f"ax    : {args.ax}  t_max={ax_t[-1]:.1f}s  X_end={ax_x[-1] * 100:.3f}%")
    print(f"3D    : {args.three_d}  t_max={d3_t[-1]:.1f}s  X_end={d3_x[-1] * 100:.3f}%")
    print(f"thermal-age lag used : {lag:+.3f} s  (compare ax(t) with 3D(t-lag))")
    print("")
    print("| t [s] | X_ax [%] | X_3D(t-lag) [%] | delta [pp] |")
    print("|---|---|---|---|")
    last_t = -1e9
    for t, xa, xd, gap in rows:
        if t - last_t < args.every - 1e-9:
            continue
        last_t = t
        print(f"| {t:.1f} | {xa * 100:.3f} | {xd * 100:.3f} | {gap * 100:+.3f} |")

    gaps = [gap for _, _, _, gap in rows]
    final_gap = gaps[-1] * 100.0
    monotone = all(b >= a - 1e-9 for a, b in zip(gaps, gaps[1:]))
    print("")
    print(f"worst post-shift |delta| : {worst * 100:.3f} pp   (band {args.band:g} pp)")
    print(f"final post-shift delta   : {final_gap:+.3f} pp")
    print(f"gap grows monotonically  : {monotone}")

    h_shift = worst * 100.0 <= args.band and abs(final_gap) <= args.band
    if h_shift:
        print("VERDICT: H-SHIFT -- after removing the onset lag the curves agree within "
              f"{args.band:g} pp")
        return 0
    why = []
    if worst * 100.0 > args.band:
        why.append(f"post-shift gap reaches {worst * 100:.3f} pp")
    if monotone and final_gap > args.band:
        why.append("and it grows monotonically")
    print("VERDICT: H-SLOPE -- " + ("; ".join(why) or "final delta out of band"))
    return 1


if __name__ == "__main__":
    sys.exit(main())
