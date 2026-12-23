#!/usr/bin/env python3
"""Pair-wise leg comparison at two strengths: printed-row identity, then drift.

Usage:
  python scripts/experiments/ax_leg_bitwise_diff.py <sampling_A> <sampling_B> [--grep PATTERN]

Row identity is the claim the pre-registered criteria actually rest on
("the cap never binds", "the switch is inert") — f32 sampling CSVs print full
precision, so equal printed rows mean the trajectories share every bit.  When
they differ, the numeric columns say *where* and by how much, per series.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def _series(path: Path) -> dict[float, float]:
    rows = [r for r in csv.reader(path.open(encoding="utf-8")) if r and not r[0].startswith("#")]
    return {float(r[0]): float(r[1]) for r in rows[1:]}


def _data_lines(path: Path) -> list[str]:
    """Printed rows only: the comment header carries the run *name*, so comparing
    whole files across legs can never be equal."""
    return [ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("legs", nargs=2, type=Path)
    ap.add_argument("--grep", default="", help="only files whose name contains this")
    args = ap.parse_args()
    a_dir, b_dir = args.legs
    names = sorted(p.name for p in a_dir.glob("*.csv") if args.grep in p.name)
    if not names:
        print(f"no CSVs matched in {a_dir}", file=sys.stderr)
        return 1

    identical, drift = [], []
    print(f"{'series':38s} {'frames':>7s} {'max|A-B|':>11s} {'max|A-B|/|A|':>14s}  identical")
    for name in names:
        a, b = a_dir / name, b_dir / name
        if not b.exists():
            print(f"{name:38s} {'-':>7s} {'-':>11s} {'-':>14s}  missing in B")
            continue
        if _data_lines(a) == _data_lines(b):
            identical.append(name)
            print(f"{name:38s} {'-':>7s} {'-':>11s} {'-':>14s}  IDENTICAL")
            continue
        sa, sb = _series(a), _series(b)
        ts = sorted(set(sa) & set(sb))
        only_a = set(sa) ^ set(sb)
        diffs = [(abs(sa[t] - sb[t]), t) for t in ts]
        if not diffs:
            print(f"{name:38s} {len(ts):>7d} {'-':>11s} {'-':>14s}  no common frames")
            continue
        d, t_at = max(diffs)
        rel = max((abs(sa[t] - sb[t]) / abs(sa[t])) for t in ts if sa[t] != 0.0) if any(
            sa[t] != 0.0 for t in ts) else float("inf")
        drift.append((name, d, t_at))
        print(f"{name:38s} {len(ts):>7d} {d:>11.4e} {rel:>14.4e}"
              f"{'  (+%d frames only in one leg)' % len(only_a) if only_a else ''}")

    print(f"\nA = {a_dir}\nB = {b_dir}")
    print(f"row-identical: {len(identical)}/{len(names)}"
          + (f"  -> {', '.join(identical)}" if identical else ""))
    if drift:
        worst = max(drift, key=lambda r: r[1])
        print(f"largest drift: {worst[0]} max|Δ|={worst[1]:.4e} at t={worst[2]:g} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
