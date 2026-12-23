"""Compare the 53 mm campaign box (3D) with the geometrically matched ax tube.

Role:
    Read the archived 3D ``w150poly`` campaign sampling (53 mm box, ``darcy 1e7``,
    polynomial conductivity) and the archived ax reference whose radial extent is
    also 26.5 mm (``park3_T*_park6_dar1e7_e150_narrow``), then print, per furnace
    temperature, the surface/centre temperatures and the conversion at a common
    window.  The point of the table is that the *campaign* comparison used the
    106 mm ax tube (``configs/park6_ofaligned_2026-10-29``), so a 53 mm box was
    being read against an enclosure four times wider; this script re-reads the
    same 3D legs against the enclosure they actually have.

Callers:
    ``python scripts/experiments/compare_park6_box53_vs_axnarrow.py [--time 150]``

Exit codes:
    0  table printed
    2  NO TEETH (an input CSV set is missing, or the 3D and ax archives are
       identical, which would mean the comparison reads the same file twice)
"""
from __future__ import annotations

import argparse
import pathlib
import sys

TEMPS = ("633", "688", "736", "783", "831", "879")
ROOT = pathlib.Path("tests/docs/experiments/park6_3d_2026-11-01/raw_sampling")
BOX3D = ROOT / "3d_w150poly"
AX = ROOT / "ax_narrow_1e7_150s"


def read_column(path: pathlib.Path, column: str) -> list[tuple[float, float]]:
    """Return ``[(t, value), ...]`` from a sampling CSV (first line is a ``#`` header)."""
    if not path.exists():
        raise FileNotFoundError(path)
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    header = [h.strip() for h in lines[0].split(",")]
    if column not in header:
        raise KeyError(f"{path}: no column {column!r} in {header}")
    idx = header.index(column)
    return [(float(parts[0]), float(parts[idx])) for parts in (ln.split(",") for ln in lines[1:])]


def at(series: list[tuple[float, float]], t: float) -> float | None:
    """Value at the sample whose time is closest to ``t`` (None if the window is short)."""
    if not series:
        return None
    best = min(series, key=lambda tv: abs(tv[0] - t))
    return best[1] if abs(best[0] - t) <= 1.0 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", type=float, default=150.0)
    args = ap.parse_args()

    rows = []
    for temp in TEMPS:
        d3 = BOX3D / f"park6_T{temp}_3d" / f"T{temp}"
        ax = AX / f"park6_T{temp}" / f"T{temp}"
        try:
            s3 = at(read_column(d3 / "TS_surface_point.csv", "TS_surface (K)"), args.time)
            a3 = at(read_column(d3 / "TS_center_point.csv", "TS_center (K)"), args.time)
            w3 = at(read_column(d3 / "wood_S_global_integral.csv", "wood_S"), args.time)
            w3_0 = read_column(d3 / "wood_S_global_integral.csv", "wood_S")[0][1]
            sa = at(read_column(ax / "TS_surface_point.csv", "TS_surface (K)"), args.time)
            aa = at(read_column(ax / "TS_center_point.csv", "TS_center (K)"), args.time)
            wa = at(read_column(ax / "wood_S_global_integral.csv", "wood_S"), args.time)
            wa_0 = read_column(ax / "wood_S_global_integral.csv", "wood_S")[0][1]
        except (FileNotFoundError, KeyError) as exc:
            print(f"NO TEETH: {exc}", file=sys.stderr)
            return 2
        if None in (s3, a3, w3, sa, aa, wa):
            print(f"NO TEETH: T{temp} has no sample at t={args.time}", file=sys.stderr)
            return 2
        x3 = 100.0 * (1.0 - w3 / w3_0)
        xa = 100.0 * (1.0 - wa / wa_0)
        rows.append((temp, s3, sa, a3, aa, x3, xa))

    print(f"3D  = {BOX3D} (53 mm box, darcy 1e7, polynomial kappa)")
    print(f"ax  = {AX} (26.5 mm radius => 53 mm tube, darcy 1e7)  t = {args.time:g} s")
    print()
    print("| T [K] | TS_surf 3D | TS_surf ax | dTS | TS_c 3D | TS_c ax | dTS_c | X 3D [%] | X ax [%] | X ratio |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for temp, s3, sa, a3, aa, x3, xa in rows:
        ratio = (x3 / xa) if xa > 1e-12 else float("nan")
        print(
            f"| {temp} | {s3:.2f} | {sa:.2f} | {s3 - sa:+.2f} | {a3:.2f} | {aa:.2f} | "
            f"{a3 - aa:+.2f} | {x3:.3f} | {xa:.3f} | {ratio:.2f} |"
        )
    d_surf = [row[1] - row[2] for row in rows]
    print()
    print(f"dTS_surface: min {min(d_surf):+.2f} K, max {max(d_surf):+.2f} K")
    if all(abs(v) < 1e-9 for v in d_surf):
        print("NO TEETH: every dTS is zero (the two archives are the same data)", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
