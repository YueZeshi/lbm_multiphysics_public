"""Role: print how the 3D-minus-ax temperature gap evolves in time for each park6 pair.

Callers: `tests/docs/experiments/park6_3d_2026-11-01/README.md` (verdict discussion),
`tests/misc/test_gap_trajectory.py`.

Why: a constant gap means a steady loss/resistance difference (geometry or a book), while a
gap that grows with time means positive feedback (hotter particle -> more reaction ->
hotter), and those two need different remedies.  Reading a single horizon value cannot tell
them apart, which is how "＋17 K at 150 s" stayed unexplained for a while.

Exit codes (R62): 0 = every requested pair printed, 1 = a requested pair is incomplete,
2 = NO TEETH (no pair at all, a directory missing, or surface and centre series identical).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "experiments"))

from six150_table import _read_point  # noqa: E402

DEFAULT_ROOT = REPO / "runs" / "park6_six"
DEFAULT_TAGS = ("T633", "T688", "T736", "T783", "T831", "T879")
# The 879 K 3D leg predates runs/park6_six (see six150_table.DEFAULT_MAP).
DEFAULT_MAP = {"T879": "runs/park6_3d_2026-11-01_parity/park6_T879_3d_parity/T879"}
TIMES = (5.0, 10.0, 15.0, 30.0, 60.0, 90.0, 120.0, 150.0)


def _series(csv: Path, times: tuple[float, ...]) -> dict[float, float]:
    if not csv.exists():
        return {}
    out: dict[float, float] = {}
    for t in times:
        value, last = _read_point(csv, t)
        if value is not None and last is not None and last + 1e-9 >= t:
            out[t] = value
    return out


def _gap(root: Path, tag: str, override: dict[str, str]) -> tuple[list[str], list[str]]:
    ax_tree = root / f"{tag}_ax150" / tag
    three_tree = root / f"{tag}_3d150" / tag
    if not three_tree.is_dir() and tag in override:
        three_tree = REPO / override[tag]
    if not ax_tree.is_dir() or not three_tree.is_dir():
        return [], []

    surf, cent = [], []
    for stem, bucket in (("TS_surface_point", surf), ("TS_center_point", cent)):
        a = _series(ax_tree / f"{stem}.csv", TIMES)
        b = _series(three_tree / f"{stem}.csv", TIMES)
        for t in TIMES:
            if t in a and t in b:
                bucket.append(f"{t:g}s {b[t] - a[t]:+.2f}")
    return surf, cent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--tags", nargs="*", default=list(DEFAULT_TAGS))
    args = ap.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        print(f"NO TEETH: {root} does not exist")
        return 2

    printed = 0
    missing = 0
    for tag in args.tags:
        surf, cent = _gap(root, tag, DEFAULT_MAP)
        if not surf and not cent:
            print(f"{tag}: no complete pair")
            missing += 1
            continue
        printed += 1
        print(f"\n{tag}  Delta = 3D - ax  [K]")
        print(f"  surface: {' | '.join(surf) if surf else '--'}")
        print(f"  centre : {' | '.join(cent) if cent else '--'}")
        if surf and surf == cent:
            print("  NO TEETH: surface and centre series are identical")
            return 2

    if printed == 0:
        print("NO TEETH: not one complete pair was found")
        return 2
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
