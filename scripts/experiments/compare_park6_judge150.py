"""Role: Judge table for the 879 K / 150 s thermally-thick pyrolysis pair (3D vs ax).

Callers: `tests/docs/experiments/park6_3d_2026-11-01/README.md` (judge section),
`docs/devlog/2026-11/2026-11-15.md`.

Reads the per-leg sampling trees written by `src/cli.py` (point probes + global
integrals + outlet ledgers) and prints one markdown row per requested time with the
3D-minus-ax difference.  Column names are matched by CSV stem, so the same table works
for the axis ladder legs and the campaign trees.

Exit codes (R62, the gate must have teeth):
  0  every requested leg/time was read and at least two legs differ somewhere
  2  NO TEETH: a leg directory/CSV is missing, a requested time is absent, or all
     legs print identical numbers (a stale copy of the same tree)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# (label, csv stem) — the value column is the first float-parsable column after the
# time column.  CORE fields must exist in every leg (else the comparison is void);
# the rest are printed only when every leg has them (the campaign twins sample fewer
# probes than the ladder legs).
CORE: tuple[tuple[str, str], ...] = (
    ("wood [kg]", "wood_S_global_integral"),
    ("TS_center [K]", "TS_center_point"),
    ("TS_surface [K]", "TS_surface_point"),
)
OPTIONAL: tuple[tuple[str, str], ...] = (
    ("char [kg]", "char_S_global_integral"),
    ("syngas [kg]", "syngas_S_global_integral"),
    ("tar [kg]", "tar_S_global_integral"),
    ("TF_surface [K]", "TF_surface_point"),
    ("TS_i160 [K]", "TS_i160_point"),
    ("TF_i180 [K]", "TF_i180_point"),
)
FIELDS: tuple[tuple[str, str], ...] = CORE + OPTIONAL

WOOD0_DEFAULT = 5.405555e-03


def read_series(path: Path) -> dict[float, float]:
    """Return {time: value} for one sampling CSV (time in column 0)."""
    out: dict[float, float] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            try:
                t = float(row[0])
            except ValueError:
                continue
            for cell in row[1:]:
                try:
                    out[round(t, 4)] = float(cell)
                except ValueError:
                    continue
                break
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--side",
        action="append",
        default=[],
        metavar="LABEL=DIR",
        help="sampling tree, repeatable; the FIRST side is the reference (ax)",
    )
    ap.add_argument("--times", nargs="+", type=float, default=[30.0, 60.0, 90.0, 120.0, 150.0])
    ap.add_argument("--wood0", type=float, default=WOOD0_DEFAULT, help="initial wood mass [kg]")
    args = ap.parse_args(argv)

    if len(args.side) < 2:
        print("need at least two --side LABEL=DIR", file=sys.stderr)
        return 2

    legs: list[tuple[str, Path]] = []
    for spec in args.side:
        if "=" not in spec:
            print(f"--side expects LABEL=DIR, got {spec!r}", file=sys.stderr)
            return 2
        label, raw = spec.split("=", 1)
        path = Path(raw)
        if not path.is_dir():
            print(f"NO TEETH: {label}: not a directory: {path}", file=sys.stderr)
            return 2
        legs.append((label.strip(), path))

    data: dict[str, dict[str, dict[float, float]]] = {}
    for label, path in legs:
        series: dict[str, dict[float, float]] = {}
        for _, stem in FIELDS:
            hit = sorted(path.glob(f"{stem}*.csv"))
            if not hit or not read_series(hit[0]):
                if any(stem == core_stem for _, core_stem in CORE):
                    print(f"NO TEETH: {label}: missing or empty {stem}*.csv in {path}", file=sys.stderr)
                    return 2
                continue
            series[stem] = read_series(hit[0])
        data[label] = series

    usable = [
        (name, stem)
        for name, stem in OPTIONAL
        if all(stem in data[lb] for lb in data)
    ]
    fields = CORE + tuple(usable)

    labels = [label for label, _ in legs]
    ref = labels[0]
    printed = 0
    seen_values: set[tuple[float, ...]] = set()

    for t in args.times:
        key = round(t, 4)
        missing = [lb for lb in labels if any(key not in data[lb][stem] for _, stem in fields)]
        if missing:
            print(f"NO TEETH: t={t:g} s missing in {', '.join(missing)}", file=sys.stderr)
            return 2

        print(f"### t = {t:g} s")
        cols = list(labels)
        if len(labels) == 2:
            cols.append(f"{labels[1]} − {ref}")
        print("| quantity | " + " | ".join(cols) + " |")
        print("|---|" + "---|" * len(cols))
        for name, stem in fields:
            vals = [data[lb][stem][key] for lb in labels]
            cells = [f"{v:.6g}" for v in vals]
            if len(labels) == 2:
                cells.append(f"{vals[1] - vals[0]:+.4g}")
            print(f"| {name} | " + " | ".join(cells) + " |")
        conv = [100.0 * (1.0 - data[lb]["wood_S_global_integral"][key] / args.wood0) for lb in labels]
        cells = [f"{v:.3f}" for v in conv]
        if len(labels) == 2:
            cells.append(f"{conv[1] - conv[0]:+.3f}")
        print("| conversion X [%] | " + " | ".join(cells) + " |")
        print()
        seen_values.add(tuple(round(data[lb]["TS_surface_point"][key], 9) for lb in labels))
        printed += 1

    if printed == 0:
        print("NO TEETH: nothing was printed", file=sys.stderr)
        return 2
    if len(labels) > 1 and all(len(set(v)) == 1 for v in seen_values):
        print("NO TEETH: every leg printed the identical TS_surface — stale/duplicated tree", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
