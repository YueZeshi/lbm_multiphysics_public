"""Emit the six-temperature 150 s column for whichever legs exist (evidence file, no doc churn).

Reads runs/park6_six/<tag>_ax150/<tag> and runs/park6_six/<tag>_3d150/<tag> (the 3D tree may be
missing; T633's 3D tree is T633_3d150/T633) and prints one markdown row per temperature with
TS_surface, TS_center, wood, and the conversion X computed against the canonical wood inventory.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

WOOD0 = 5.405555e-03
TAGS = ["T633", "T688", "T736", "T783", "T831", "T879"]

# T879's only full-horizon 3D leg lives in the 2026-11-01 parity tree; keep both tools in
# step (six150_table.py has the same map) instead of silently printing "--" for a leg that
# exists.  Used only when the directory is really there.
TREE_OVERRIDE = {
    "T879": {"3d": Path("runs/park6_3d_2026-11-01_parity/park6_T879_3d_parity/T879")},
}
TIME = 150.0


def _value(path: Path) -> float | None:
    """Value at TIME (last sample at or before it), or None when the leg has not got there.

    The first version demanded that the LAST row be exactly 150.0 s, which is a false
    negative for any leg that runs past 150 s while still holding a 150 s sample.  The
    selection is now the same "last sample at or before t" rule as six150_table.py.
    """
    if not path.is_file():
        return None
    value = None
    last_t = None
    with io.open(path, encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            try:
                t = float(row[0])
            except ValueError:
                continue
            last_t = t
            if t <= TIME + 1e-6:
                value = float(row[1])
    # A leg that has not reached TIME must print "--": printing its last available sample
    # would look exactly like a 150 s reading (736 K at t=15 s reads 372.68 K).
    if last_t is None or last_t < TIME - 1e-6:
        return None
    return value


def _row(tree: Path, tag: str) -> tuple[float | None, float | None, float | None]:
    base = tree / tag
    return (
        _value(base / "TS_surface_point.csv"),
        _value(base / "TS_center_point.csv"),
        _value(base / "wood_S_global_integral.csv"),
    )


def main() -> int:
    print("| T [K] | ax TS_surf | ax TS_c | ax X % | 3D TS_surf | 3D TS_c | 3D X % |")
    print("|---|---|---|---|---|---|---|")
    rows = 0
    for tag in TAGS:
        ax = _row(Path("runs/park6_six") / f"{tag}_ax150", tag)
        override = TREE_OVERRIDE.get(tag, {}).get("3d")
        if override is not None and override.is_dir():
            three = _row(override.parent, override.name)
        else:
            three = _row(Path("runs/park6_six") / f"{tag}_3d150", tag)
        if ax[0] is None and three[0] is None:
            continue
        def fmt(v):
            return "--" if v is None else f"{v:.2f}"
        def xpct(w):
            return "--" if w is None else f"{100.0 * (1.0 - w / WOOD0):.3f}"
        print(
            f"| {tag[1:]} | {fmt(ax[0])} | {fmt(ax[1])} | {xpct(ax[2])} | "
            f"{fmt(three[0])} | {fmt(three[1])} | {xpct(three[2])} |"
        )
        rows += 1
    if rows == 0:
        print("NO DATA")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
