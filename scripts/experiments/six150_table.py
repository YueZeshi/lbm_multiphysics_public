"""Role: One table for the six-temperature 150 s comparison — ax vs 3D at the
experiment horizon, with the surface gap, the centre gap and both conversions.

Callers: manual after the 3D 150 s legs land
(`python scripts/experiments/six150_table.py`); the printed table is pasted into
`tests/docs/experiments/park6_3d_2026-11-01/README.md` as §8.25.

Why a separate script: `six150_column.py` prints only the ax column (it was
written when no 3D 150 s leg existed), and `judge_tolerance_bench.py` judges one
temperature at a time against explicit bands. This one answers the single
question "six temperatures, one horizon, what is the gap?".

Two traps it is built against:
  * a leg that is still running must NOT be quoted as if it had reached the
    horizon (the first draft silently printed the t=83 s row of a leg that had
    died at 83/150 s as its "150 s" value) — a leg is complete only if its last
    sample is at or past the requested time;
  * one temperature's 3D tree lives outside `runs/park6_six` (the 879 K twin is
    the campaign tree), so `--map TAG=DIR` exists instead of copying trees
    around.

Exit codes: 0 = at least one complete pair printed; 2 = NO TEETH (no
temperature has a complete pair).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_TAGS = ("T633", "T688", "T736", "T783", "T831", "T879")
# Legs that do not live under runs/park6_six: the 879 K 3D 150 s leg predates that tree
# and sits in the parity campaign directory quoted in README §8.23.1.  Without this a
# bare run prints "no 3D leg" for a leg that has in fact been measured.
DEFAULT_MAP = {"T879": "runs/park6_3d_2026-11-01_parity/park6_T879_3d_parity/T879"}
WOOD0 = 5.405555e-03  # kg, the park6 pellet's initial wood inventory


def _rows(path: Path) -> list[tuple[float, float]]:
    """All numeric (t, value) rows, skipping `#` comments and the header line."""
    if not path.is_file():
        return []
    out: list[tuple[float, float]] = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row or row[0].startswith("#"):
                continue
            try:
                out.append((float(row[0]), float(row[1])))
            except (ValueError, IndexError):
                continue
    return out


def _read_point(path: Path, time: float) -> tuple[float | None, float | None]:
    rows = _rows(path)
    if not rows:
        return None, None
    hits = [(t, v) for t, v in rows if t <= time + 1e-9]
    if not hits:
        return None, rows[-1][0]
    return hits[-1][1], rows[-1][0]


def _read_wood(path: Path, time: float) -> float | None:
    """Wood inventory AT `time`, not at the end of the file.

    Taking the last row regardless of `--time` made `--time 30` print the 150 s
    conversions (X up to 53 % at 30 s), which is nonsense on its face — caught by
    re-running the tool at 30 s against the published §8.24 numbers.
    """
    value, _ = _read_point(path, time)
    return value


def _leg(tree: Path, time: float) -> dict[str, float | None]:
    surface, last_t = _read_point(tree / "TS_surface_point.csv", time)
    center, _ = _read_point(tree / "TS_center_point.csv", time)
    return {
        "surface": surface,
        "center": center,
        "wood": _read_wood(tree / "wood_S_global_integral.csv", time),
        "last_t": last_t,
    }


def _fmt(value: float | None, spec: str) -> str:
    return "--" if value is None else format(value, spec)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", type=float, default=150.0)
    parser.add_argument("--tags", default=",".join(DEFAULT_TAGS))
    parser.add_argument("--root", default=str(REPO / "runs" / "park6_six"))
    parser.add_argument(
        "--map",
        action="append",
        default=[],
        metavar="TAG=DIR",
        help="override a leg's directory (e.g. T879=runs/.../park6_T879_3d_parity/T879)",
    )
    args = parser.parse_args()
    root = Path(args.root)
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    overrides = {}
    for tag, directory in DEFAULT_MAP.items():
        # The 879 K 3D leg lives in the older parity tree (see README §8.23.1), so a bare
        # invocation would otherwise print "no 3D leg" for a leg that has been measured.
        if (REPO / directory).is_dir():
            overrides[tag] = REPO / directory
    for item in args.map:
        tag, _, directory = item.partition("=")
        overrides[tag.strip()] = Path(directory.strip())

    print(f"### t = {args.time:g} s, same caliber, sphere geometry fixed (cd8b1ce3)")
    print()
    print("| T [K] | TS_surface ax | 3D | dT [K] | dT % | TS_center ax | 3D | dT [K] "
          "| X ax [%] | X 3D [%] | dX [pp] |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    complete = 0
    for tag in tags:
        ax = _leg(root / f"{tag}_ax150" / tag, args.time)
        d3_dir = overrides.get(tag, root / f"{tag}_3d150" / tag)
        d3 = _leg(d3_dir, args.time)
        notes: list[str] = []
        ax_ok = ax["last_t"] is not None and ax["last_t"] >= args.time - 1e-6
        d3_ok = d3["last_t"] is not None and d3["last_t"] >= args.time - 1e-6
        if not ax_ok and ax["last_t"] is not None:
            notes.append(f"ax partial t={ax['last_t']:.0f}s")
        if not d3_ok and d3["last_t"] is not None:
            notes.append(f"3D partial t={d3['last_t']:.0f}s")
        if not ax_ok or not d3_ok:
            missing = "both" if ax["surface"] is None and d3["surface"] is None else (
                "3D" if d3["surface"] is None else "ax"
            )
            note = ("; ".join(notes)) if notes else f"no {missing} leg"
            # A partial leg's instantaneous value must NOT be printed in a
            # horizon column: 389.63 K at t=18 s is not "the 150 s surface".
            ax_cell = _fmt(ax["surface"], ".2f") if ax_ok else "--"
            d3_cell = _fmt(d3["surface"], ".2f") if d3_ok else "--"
            print(
                f"| {tag[1:]} | {ax_cell} | {d3_cell} | "
                f"-- | -- | -- | -- | -- | -- | -- | -- | {note} |"
            )
            continue
        complete += 1
        ds = d3["surface"] - ax["surface"]
        dc = (d3["center"] or 0.0) - (ax["center"] or 0.0)
        xa = 100.0 * (1.0 - (ax["wood"] or WOOD0) / WOOD0)
        x3 = 100.0 * (1.0 - (d3["wood"] or WOOD0) / WOOD0)
        print(
            f"| {tag[1:]} | {ax['surface']:.2f} | {d3['surface']:.2f} | {ds:+.2f} | "
            f"{100.0 * ds / ax['surface']:+.2f} | {ax['center']:.2f} | {d3['center']:.2f} | "
            f"{dc:+.2f} | {xa:.3f} | {x3:.3f} | {x3 - xa:+.2f} | |"
        )
    print()
    print(f"complete pairs: {complete}/{len(tags)}")
    if complete == 0:
        print("NO TEETH: no temperature has both sides — check --root/--tags/--map")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
