"""Judge the conduction-only twins (§8.50) by their centre/surface probes.

Role:
    Read the `TS_center` / `TS_surface` probe CSVs from an ``ax`` and a ``3D`` leg and apply
    the thresholds that README §8.50 registered BEFORE the pair was ever run:

        |dT_center| <= 5 K and |dT_surface| <= 10 K   -> conduction-equivalent at this resolution
        |dT_center| > 10 K                            -> effective conductivity differs materially
        anything between                              -> inconclusive (the band is deliberately wide)

Callers:
    - ``tests/misc/test_heatpath_compare.py`` (synthetic legs, one per verdict branch)

The probe FILE NAMES differ between trees (`TS_center.csv` vs `TS_center_point.csv` both occur in
this repository), so the reader globs ``TS_center*`` / ``TS_surface*`` and refuses unless exactly
one candidate exists. That is deliberate: a name mismatch must fail loudly instead of silently
comparing nothing.

Exit codes: 0 within band, 1 out of band (a real finding), 2 NO TEETH.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

CENTER_BAND = 5.0
SURFACE_BAND = 10.0
MATERIAL = 10.0


def _no_teeth(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(2)


def _find(tree: Path, prefix: str) -> Path:
    hits = sorted(tree.rglob(f"{prefix}*.csv"))
    if not hits:
        _no_teeth(f"NO TEETH: {tree}: no {prefix}*.csv")
    if len(hits) > 1:
        names = ", ".join(h.name for h in hits)
        _no_teeth(f"NO TEETH: {tree}: ambiguous {prefix}*.csv ({names})")
    return hits[0]


def _at(path: Path, time: float) -> tuple[float, float]:
    """Last sample at or before ``time``; also return how far the leg actually got."""
    rows: list[tuple[float, float]] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#"):
                continue
            try:
                rows.append((float(row[0]), float(row[1])))
            except (ValueError, IndexError):
                continue
    if not rows:
        _no_teeth(f"NO TEETH: {path}: no numeric samples")
    rows.sort()
    last_t = rows[-1][0]
    if last_t < time:
        _no_teeth(
            f"NO TEETH: {path}: leg only reached {last_t:.3f} s, cannot read t={time:.3f} s"
        )
    value = None
    for t, v in rows:
        if t <= time + 1e-12:
            value = v
    if value is None:
        _no_teeth(f"NO TEETH: {path}: no sample at or before {time:.3f} s")
    return value, last_t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ax", required=True)
    ap.add_argument("--three-d", required=True)
    ap.add_argument("--time", type=float, default=30.0)
    args = ap.parse_args(argv)

    ax = Path(args.ax)
    td = Path(args.three_d)
    for tree in (ax, td):
        if not tree.is_dir():
            _no_teeth(f"NO TEETH: {tree} is not a directory")

    rows = []
    for prefix in ("TS_center", "TS_surface"):
        pa, pt = _find(ax, prefix), _find(td, prefix)
        va, _ = _at(pa, args.time)
        vt, _ = _at(pt, args.time)
        rows.append((prefix, pa.name, pt.name, va, vt, vt - va))

    print(f"## conduction-only twins, t = {args.time:g} s")
    print("| probe | ax file | 3d file | ax [K] | 3D [K] | d [K] |")
    print("|---|---|---|---|---|---|")
    for name, fa, ft, va, vt, d in rows:
        print(f"| {name} | {fa} | {ft} | {va:.3f} | {vt:.3f} | {d:+.3f} |")

    d_center = rows[0][5]
    d_surface = rows[1][5]
    within = abs(d_center) <= CENTER_BAND and abs(d_surface) <= SURFACE_BAND
    material = abs(d_center) > MATERIAL
    print(
        f"\nbands (pre-registered, §8.50): |dT_center| <= {CENTER_BAND:g} K, "
        f"|dT_surface| <= {SURFACE_BAND:g} K; material departure at |dT_center| > {MATERIAL:g} K"
    )
    if within:
        print("VERDICT: CONDUCTION-EQUIVALENT -- the two scalar lattices conduct the same way here")
        return 0
    if material:
        print("VERDICT: MATERIAL DIFFERENCE -- effective conductivity differs; L18 mechanism confirmed")
        return 1
    print("VERDICT: INCONCLUSIVE -- inside the grey band, neither statement is supported")
    print("(this is a NO-TEETH-free inconclusive: the legs did run, the band is simply wide)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
