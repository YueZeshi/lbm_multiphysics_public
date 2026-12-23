"""Print the six-temperature same-caliber table for the park6 3D-vs-ax comparison.

Reads, for each temperature and each side, the CSVs that the judging pair writes, and
prints one row per temperature with the surface / centre / conversion deltas.  This is the
deliverable table for "3D agrees with LBM_ax", so the tool refuses to invent numbers:

    exit 0  every requested temperature had both sides at the requested time
    exit 2  NO TEETH -- a side is missing, a core CSV has no sample at that time, or the
            two sides printed bit-identical surface values (a duplicated tree)

Layout produced by ``scripts/experiments/make_park6_short_pair.py``:

    runs/park6_six/T{T}_ax{end}/{T}/{csv}
    runs/park6_six/T{T}_3d{end}/{T}/{csv}

Usage:
    python scripts/experiments/summarize_park6_six.py --end 30 --time 30 \
        [--tags T633,T688,...] [--root runs/park6_six]
"""

from __future__ import annotations

import argparse
from pathlib import Path

CORE = ("TS_surface_point.csv", "TS_center_point.csv", "wood_S_global_integral.csv")
WOOD0_DEFAULT = 5.405555e-03


def read_at(path: Path, time_s: float) -> float | None:
    """Return the value at ``time_s`` (first column is time), or None."""
    if not path.is_file() or path.stat().st_size == 0:
        return None
    best: tuple[float, float] | None = None
    with path.open("r", encoding="utf-8") as fh:
        next(fh, None)
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            try:
                t, value = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            if best is None or abs(t - time_s) < abs(best[0] - time_s):
                best = (t, value)
    if best is None or abs(best[0] - time_s) > 0.51:
        return None
    return best[1]


def find_sample_dir(root: Path, tag: str, side: str, end: float) -> Path | None:
    base = root / f"{tag}_{side}{end:g}"
    if not base.is_dir():
        return None
    # The generator writes the sampling tree at <base>/<tag>; an earlier batch used
    # <base>/_<tag>.  Accept either rather than guessing.
    for candidate in (base / tag, base / f"_{tag}", base):
        if (candidate / CORE[0]).is_file():
            return candidate
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/park6_six")
    ap.add_argument("--end", type=float, default=30.0)
    ap.add_argument("--time", type=float, default=30.0)
    ap.add_argument("--tags", default="T633,T688,T736,T783,T831,T879")
    ap.add_argument("--wood0", type=float, default=WOOD0_DEFAULT)
    args = ap.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f"NO TEETH: {root} does not exist")
        return 2

    rows: list[tuple[str, float, float, float, float, float, float]] = []
    missing: list[str] = []
    identical: list[str] = []

    for tag in [t.strip() for t in args.tags.split(",") if t.strip()]:
        ax_dir = find_sample_dir(root, tag, "ax", args.end)
        fd_dir = find_sample_dir(root, tag, "3d", args.end)
        if ax_dir is None or fd_dir is None:
            missing.append(f"{tag}: {'ax' if ax_dir is None else '3d'} tree absent")
            continue
        vals: dict[str, dict[str, float]] = {}
        for label, directory in (("ax", ax_dir), ("3d", fd_dir)):
            got: dict[str, float] = {}
            for name in CORE:
                value = read_at(directory / name, args.time)
                if value is None:
                    missing.append(f"{tag}/{label}: {name} has no sample at t={args.time}")
                    break
                got[name] = value
            if len(got) == len(CORE):
                vals[label] = got
        if len(vals) != 2:
            continue
        if vals["ax"]["TS_surface_point.csv"] == vals["3d"]["TS_surface_point.csv"]:
            identical.append(f"{tag}: both sides printed the same TS_surface")
        x_ax = 100.0 * (1.0 - vals["ax"]["wood_S_global_integral.csv"] / args.wood0)
        x_fd = 100.0 * (1.0 - vals["3d"]["wood_S_global_integral.csv"] / args.wood0)
        rows.append((tag, vals["ax"]["TS_surface_point.csv"], vals["3d"]["TS_surface_point.csv"],
                     vals["ax"]["TS_center_point.csv"], vals["3d"]["TS_center_point.csv"],
                     x_ax, x_fd))

    if missing:
        for line in missing:
            print(f"NO TEETH: {line}")
        return 2
    if identical:
        for line in identical:
            print(f"NO TEETH: {line}")
        return 2
    if not rows:
        print("NO TEETH: no temperature had both sides; nothing to tabulate")
        return 2

    print(f"### t = {args.time:g} s, endTime = {args.end:g} s, same caliber\n")
    print("| T [K] | TS_surface ax | 3D | Δ [K] | Δ [%] | TS_center ax | 3D | Δ [K] | X ax [%] | X 3D [%] |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for tag, sa, sf, ca, cf, xa, xf in rows:
        d = sf - sa
        frac = 100.0 * d / sa if sa else float("nan")
        print(f"| {tag.lstrip('T')} | {sa:.3f} | {sf:.3f} | {d:+.2f} | {frac:+.2f} | "
              f"{ca:.3f} | {cf:.3f} | {cf - ca:+.3f} | {xa:.3f} | {xf:.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
