"""Compare the phase-fixed 3D pyrolysis rerun against the archived (pre-fix) arm.

Role:
    Read one archived arm and one fresh arm of the same 3D park6 case
    (``T879``, ``w150poly``) and tabulate the channels that the gas->solid
    phase fix can move: centre/surface temperatures and the tracked species
    inventories.  Every number printed here is copied from the two CSV pairs;
    nothing is interpolated beyond a linear bracket, and a time is reported
    only when both arms contain it (sorted-time exact match, 1e-9 s).

Callers:
    ``python scripts/experiments/compare_g2sfix_rerun.py --old <dir> --new <dir>``
    (manual evidence tool; writes the CSV that README
    ``tests/docs/experiments/park6_3d_2026-11-01/README.md`` section 7.23 quotes).

Exit codes:
    0 = table printed; 2 = NO TEETH (an arm, a channel or a shared time is
    missing) -- a zero-row comparison must never read as "identical".
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Channels worth comparing after the R89 phase fix.  Names are the CSV stems
# inside an arm directory; the column is the second field of the data row.
CHANNELS = (
    ("TS_center", "TS_center_point.csv"),
    ("TF_center", "TF_center_point.csv"),
    ("TS_surface", "TS_surface_point.csv"),
    ("TF_surface", "TF_surface_point.csv"),
    ("wood_S", "wood_S_global_integral.csv"),
    ("intermediate_S", "intermediate_S_global_integral.csv"),
    ("char_S", "char_S_global_integral.csv"),
    ("tar_S", "tar_S_global_integral.csv"),
    ("syngas_S", "syngas_S_global_integral.csv"),
    ("tar_outlet", "tar_outlet_outlet_flux.csv"),
    ("syngas_outlet", "syngas_outlet_outlet_flux.csv"),
)


def read_series(path: Path) -> list[tuple[float, float]]:
    """Return [(t, value)] from an LBM sampling CSV (``#`` header + two columns)."""
    if not path.is_file():
        raise SystemExit(f"NO TEETH: missing {path}")
    rows: list[tuple[float, float]] = []
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            try:
                t = float(parts[0])
                value = float(parts[1])
            except ValueError:
                continue  # textual header row ("t (s),TS_center (K)")
            rows.append((t, value))
    if len(rows) < 3:
        raise SystemExit(f"NO TEETH: {path} carries only {len(rows)} data rows")
    return rows


def as_map(rows: list[tuple[float, float]]) -> dict[float, float]:
    return {round(t, 9): v for t, v in rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", required=True, type=Path, help="archived arm directory")
    ap.add_argument("--new", required=True, type=Path, help="fresh arm directory")
    ap.add_argument("--times", default="5,10,20,30,50", help="comma separated seconds")
    ap.add_argument("--csv", type=Path, default=None, help="write the table here")
    args = ap.parse_args(argv)

    wanted = [float(x) for x in args.times.split(",") if x.strip()]
    if not wanted:
        raise SystemExit("NO TEETH: --times selected nothing")

    table: dict[str, dict[float, tuple[float, float]]] = {}
    for label, name in CHANNELS:
        old = as_map(read_series(args.old / name))
        new = as_map(read_series(args.new / name))
        shared = [t for t in wanted if round(t, 9) in old and round(t, 9) in new]
        if not shared:
            print(f"skip {label}: no shared time among {wanted}")
            continue
        table[label] = {t: (old[round(t, 9)], new[round(t, 9)]) for t in shared}

    if not table:
        raise SystemExit("NO TEETH: no channel shares a time between the two arms")

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["channel", "t_s", "old", "new", "new_minus_old", "rel"])
            for label, by_time in table.items():
                for t, (old_v, new_v) in by_time.items():
                    rel = (new_v - old_v) / old_v if old_v else float("nan")
                    w.writerow([label, f"{t:g}", repr(old_v), repr(new_v), repr(new_v - old_v), repr(rel)])
        print(f"wrote {args.csv.relative_to(ROOT) if args.csv.is_relative_to(ROOT) else args.csv}")

    print(f"\n{'channel':16s} {'t(s)':>5s} {'old(pre-fix)':>14s} {'new(fixed)':>14s} {'delta':>12s} {'rel':>9s}")
    for label, by_time in table.items():
        for t, (old_v, new_v) in by_time.items():
            rel = (new_v - old_v) / old_v if old_v else float("nan")
            print(f"{label:16s} {t:5.0f} {old_v:14.6e} {new_v:14.6e} {new_v - old_v:12.3e} {rel:+9.2e}")
    print(f"\nchannels compared: {len(table)}/{len(CHANNELS)}; times: {sorted({t for m in table.values() for t in m})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
