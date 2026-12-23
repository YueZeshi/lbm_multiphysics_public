"""Print the species budget of a pair at one time (mass integrals + outlet fluxes)."""
from __future__ import annotations

import csv
import sys

PAIRS = {
    "T736": ("runs/park6_six/T736_ax150/T736", "runs/park6_six/T736_3d150/T736"),
    "T783": ("runs/park6_six/T783_ax150/T783", "runs/park6_six/T783_3d150/T783"),
}
STEMS = [
    "wood_S_global_integral",
    "intermediate_S_global_integral",
    "char_S_global_integral",
    "tar_S_global_integral",
    "syngas_S_global_integral",
]


def read(path: str, time: float):
    try:
        rows = list(csv.reader(open(path, encoding="utf-8")))
    except OSError:
        return None
    for row in rows[1:]:
        try:
            t, v = float(row[0]), float(row[1])
        except (ValueError, IndexError):
            continue
        if abs(t - time) < 1e-9:
            return v
    return None


def main() -> int:
    time = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0
    tags = sys.argv[2:] or list(PAIRS)
    for tag in tags:
        ax, td = PAIRS[tag]
        print(f"\n=== {tag}  t={time:g} s   (kg)   ax | 3d | ratio")
        for stem in STEMS:
            a = read(f"{ax}/{stem}.csv", time)
            b = read(f"{td}/{stem}.csv", time)
            if a is None or b is None:
                print(f"  {stem:34s}  -- (missing)")
                continue
            ratio = (b / a) if a else float("nan")
            print(f"  {stem:34s}  {a:.4e} | {b:.4e} | {ratio:6.3f}x")
        print("  -- outlet (kg/s, last sample at or before t):")
        for stem in ("tar_outlet_outlet_flux", "syngas_outlet_outlet_flux"):
            a = read(f"{ax}/{stem}.csv", time)
            b = read(f"{td}/{stem}.csv", time)
            if a is None or b is None:
                print(f"  {stem:34s}  -- (missing)")
                continue
            ratio = (b / a) if a else float("nan")
            print(f"  {stem:34s}  {a:.4e} | {b:.4e} | {ratio:6.3f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
