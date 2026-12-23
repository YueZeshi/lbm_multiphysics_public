"""Role: Centre-temperature heating-rate agreement between two legs.

Callers: manual campaign tooling (C7-R re-scoping), no imports from src.

Reads ``TS_center_point.csv`` from each leg directory, fits a least-squares
slope over a time window, and prints the per-leg rate plus the pairwise
difference.  The rate is the observable the C7 re-scoping moves to; see
docs/design/acceptance_rescoping_2026-11-23.md 8.11 and the audit 5.124.

Exit codes: 0 = at least one pair printed, 2 = NO TEETH (fewer than two
points in the window for a leg, or no pair survived).
"""

from __future__ import annotations

import argparse
import csv
import pathlib


def read_series(path: pathlib.Path) -> dict[float, float]:
    if not path.is_file():
        return {}
    out: dict[float, float] = {}
    with path.open(encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    for row in rows[1:]:
        try:
            out[float(row[0])] = float(row[1])
        except (ValueError, IndexError):
            continue
    return out


def rate(series: dict[float, float], lo: float, hi: float) -> tuple[float, int, float, float]:
    pts = [(t, v) for t, v in sorted(series.items()) if lo - 1e-9 <= t <= hi + 1e-9]
    if len(pts) < 2:
        return float("nan"), len(pts), float("nan"), float("nan")
    n = float(len(pts))
    st = sum(t for t, _ in pts)
    sv = sum(v for _, v in pts)
    stt = sum(t * t for t, _ in pts)
    stv = sum(t * v for t, v in pts)
    den = n * stt - st * st
    if den == 0.0:
        return float("nan"), len(pts), pts[0][0], pts[-1][0]
    slope = (n * stv - st * sv) / den
    return slope, len(pts), pts[0][0], pts[-1][0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True, help="LABEL=DIR")
    ap.add_argument("--pair", action="append", default=None, help="LABEL_A:LABEL_B (repeatable)")
    ap.add_argument("--window", default="50,150", help="least-squares window in s")
    ap.add_argument("--tol", type=float, default=0.6, help="unused guard kept for symmetry")
    args = ap.parse_args(argv)
    lo_s, hi_s = args.window.split(",")
    lo, hi = float(lo_s), float(hi_s)

    legs: dict[str, tuple[float, int, float, float]] = {}
    for raw in args.leg:
        if "=" not in raw:
            print(f"NO TEETH: --leg expects LABEL=DIR, got {raw!r}")
            return 2
        label, d = raw.split("=", 1)
        series = read_series(pathlib.Path(d) / "TS_center_point.csv")
        r, n, t0, t1 = rate(series, lo, hi)
        legs[label] = (r, n, t0, t1)
        span = "n/a" if n < 2 else f"{t0:g}..{t1:g} s"
        print(f"LEG {label:<12} rate={r:+.5f} K/s  n={n:<4d} window={span}")

    pairs = args.pair or []
    ok = False
    for spec in pairs:
        if ":" not in spec:
            print(f"NO TEETH: --pair expects A:B, got {spec!r}")
            return 2
        a, b = spec.split(":", 1)
        for name in (a, b):
            if name not in legs:
                print(f"NO TEETH: pair names {name!r} which is not a --leg")
                return 2
        ra, na, _, _ = legs[a]
        rb, nb, _, _ = legs[b]
        if na < 2 or nb < 2:
            print(f"PAIR {a}:{b} skipped -- a leg has <2 points in the window")
            continue
        mean = 0.5 * (ra + rb)
        if mean == 0.0:
            print(f"PAIR {a}:{b} skipped -- zero mean rate")
            continue
        d = rb - ra
        print(
            f"PAIR {a}:{b}  dRate={d:+.5f} K/s  "
            f"|dRate|/mean={100.0 * abs(d) / abs(mean):.3f} %  (rate0={ra:+.4f})"
        )
        ok = True

    if not ok:
        print("NO TEETH: no pair produced a rate difference")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
