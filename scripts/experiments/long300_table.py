"""Role: 300 s long-horizon twin table (surface / centre / conversion at a chosen time).

Callers: manual experiment reporting (``scripts/experiments/long300_table.py --time 300``),
and the pre-registered H-shift/H-slope judgement in README 8.42.

Trees: ``runs/park6_long/<TAG>_ax300`` and ``runs/park6_long/<TAG>_3d300`` (produced by
``scripts/experiments/make_long_twins.py``). The probe CSV is located with ``rglob``
because the case directory sits one level below the tree root.

Both sides are read at the SAME requested time (default 300 s) and the cross-check
column repeats 150 s so the 300 s leg can be compared with the published 150 s rows.

NO TEETH (exit 2): missing tree, missing probe CSV, no sample at or before the requested
time, non-increasing time, or a non-positive initial wood mass.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TAGS = ("T879", "T783")
PROBES = ("TS_surface_point.csv", "TS_center_point.csv")


def _find(tree: Path, stem: str) -> Path:
    hits = sorted(tree.rglob(stem)) if tree.exists() else []
    if len(hits) != 1:
        print(f"NO TEETH: {stem}: {len(hits)} hit(s) under {tree}", file=sys.stderr)
        raise SystemExit(2)
    return hits[0]


def _read(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = [ln.split(",") for ln in path.read_text(encoding="utf-8").splitlines() if ln and ln[0].isdigit()]
    if len(rows) < 2:
        print(f"NO TEETH: {path} has {len(rows)} sample(s)", file=sys.stderr)
        raise SystemExit(2)
    t = np.array([float(r[0]) for r in rows])
    v = np.array([float(r[1]) for r in rows])
    if not np.all(np.diff(t) > 0):
        print(f"NO TEETH: {path} time is not increasing", file=sys.stderr)
        raise SystemExit(2)
    return t, v


def _at(t: np.ndarray, v: np.ndarray, want: float) -> float | None:
    """Last sample at or before ``want`` -- but ONLY if the leg actually reached ``want``.

    A partial leg must never be quoted as a horizon value (the six150_column.py trap):
    a leg at 8 s would otherwise print its 8 s reading in the 300 s column.
    """
    if t[-1] < want - 1e-6:
        return None
    m = t <= want + 1e-9
    return float(v[m][-1]) if m.any() else None


def _conversion(tree: Path, want: float) -> tuple[float | None, float]:
    t, m = _read(_find(tree, "wood_S_global_integral.csv"))
    if m[0] <= 0:
        print(f"NO TEETH: {tree}: wood(0) = {m[0]!r}", file=sys.stderr)
        raise SystemExit(2)
    cur = _at(t, m, want)  # None while the leg is still short of `want`
    if cur is None:
        return None, float(t[-1])
    return float(1.0 - cur / m[0]) * 100.0, float(t[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "runs/park6_long"))
    ap.add_argument("--time", type=float, default=300.0)
    ap.add_argument("--cross-check", type=float, default=150.0)
    args = ap.parse_args()

    root = Path(args.root)
    together = (root / "T879_ax300").exists()
    if not together:
        print(f"NO TEETH: {root / 'T879_ax300'} missing", file=sys.stderr)
        return 2

    for tag in TAGS:
        ax = root / f"{tag}_ax300"
        d3 = root / f"{tag}_3d300"
        print(f"\n### {tag}: t = {args.time:g} s, same caliber (300 s twins)")
        if not d3.exists():
            print(f"(3D leg not started: {d3} does not exist -- nothing to compare yet)")
            continue
        print("| quantity | ax | 3D | d (3D-ax) | 3D reached |")
        print("|---|---|---|---|---|")
        for stem in PROBES:
            ta, va = _read(_find(ax, stem))
            td, vd = _read(_find(d3, stem))
            a = _at(ta, va, args.time)
            b = _at(td, vd, args.time)
            name = stem.replace("_point.csv", "").replace("_", " ")
            if a is None or b is None:
                print(f"| {name} [K] | {'--' if a is None else f'{a:.2f}'} | "
                      f"{'--' if b is None else f'{b:.2f}'} | -- | {td[-1]:.1f} s |")
            else:
                print(f"| {name} [K] | {a:.2f} | {b:.2f} | {b - a:+.2f} | {td[-1]:.1f} s |")
        xa, ea = _conversion(ax, args.time)
        xd, ed = _conversion(d3, args.time)
        if xa is None or xd is None:
            print(f"| X [%] | {'--' if xa is None else f'{xa:.3f}'} | "
                  f"{'--' if xd is None else f'{xd:.3f}'} | -- | {ed:.1f} s |")
        else:
            print(f"| X [%] | {xa:.3f} | {xd:.3f} | {xd - xa:+.3f} pp | {ed:.1f} s |")
        t_ax, m_ax = _read(_find(ax, "wood_S_global_integral.csv"))
        cross = _at(t_ax, m_ax, args.cross_check)
        cross_txt = "--" if cross is None else f"{(1.0 - cross / m_ax[0]) * 100.0:.3f}"
        print(f"| cross-check: ax X @{args.cross_check:g} s [%] | {cross_txt} | -- | -- | -- |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
