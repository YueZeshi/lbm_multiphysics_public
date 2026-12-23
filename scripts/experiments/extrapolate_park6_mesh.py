"""Role: Richardson-extrapolate the 3D shell temperature from three mesh arms and compare it to ax.

Callers: ``scripts/experiments/`` evidence workflow for the park6 3D-vs-ax value comparison
(README ``tests/docs/experiments/park6_3d_2026-11-01/README.md`` §7.10).  Reads only the
sampling CSVs of already-run legs, writes nothing unless ``--csv`` is given.

The 3D arms are the same 53 mm box at ``DX = 2.0 / 1.0 / 0.6625 mm``; the ax arms are the
matched reference at ``DX = 1.0 / 0.5 mm``.  For every common time we fit
``T(h) = T0 + C * h**p`` (grid search on ``p``, closed-form least squares on ``T0, C``) and
report the extrapolated ``T0`` next to both ax meshes.  A 3D ``T0`` inside the ax mesh band
means the residual is discretisation, not bookkeeping.

``--temp`` retargets every arm to another furnace temperature (the file names carry ``T879``),
and ``--ax-depth`` swaps the ax 0.5 mm arm to its ``TS_d115`` probe so both formats compare at
the same 11.5 mm depth (the 3D ``TS_surface`` probe sits at 11.5 mm while the ax ``TS_surface``
probe sits at 12.0 mm — without this flag the residual is understated).

Usage::

    .venv/Scripts/python.exe scripts/experiments/extrapolate_park6_mesh.py --times 3,5,10
    .venv/Scripts/python.exe scripts/experiments/extrapolate_park6_mesh.py --temp 831 --ax-depth
"""

from __future__ import annotations

import argparse
import csv
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]

D3_ARMS = (
    (2.0, "runs/park6_3d_dx2mm/park6_T879_3d/T879/TS_surface_point.csv"),
    (1.0, "runs/park6_3d_2026-11-01_w50poly/park6_T879_3d/T879/TS_surface_point.csv"),
    (0.6625, "runs/park6_3d_dx0p66mm_e20/park6_T879_3d/T879/TS_surface_point.csv"),
)
AX_ARMS = (
    (1.0, "runs/park6_ax_2026-11-02_dar1e7_narrow/park6_T879/T879/TS_surface_point.csv"),
    (0.5, "runs/_probe_axdepth5e4/park6_T879/T879/TS_surface_point.csv"),
)
P_GRID = np.linspace(0.25, 4.0, 751)


def load_series(path: pathlib.Path, temp: float = 879.0) -> dict[int, float]:
    """Read ``<t>,<value>`` rows and bucket them on the integer second."""
    out: dict[int, float] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").replace("\x00", "").splitlines():
        parts = line.strip().split(",")
        if len(parts) != 2:
            continue
        try:
            t, v = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if not np.isfinite(v):
            continue
        out[int(round(t))] = v
    return out


def richardson(arm_values: list[tuple[float, float]]) -> tuple[float, float]:
    """Fit ``T(h) = T0 + C*h**p``; return ``(T0, p)`` for the best grid ``p``."""
    h = np.asarray([a[0] for a in arm_values], dtype=float)
    y = np.asarray([a[1] for a in arm_values], dtype=float)
    best = (float("nan"), float("nan"), float("inf"))
    for p in P_GRID:
        design = np.column_stack([np.ones_like(h), h**p])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        resid = float(np.sum((design @ coef - y) ** 2))
        if resid < best[2]:
            best = (float(coef[0]), float(p), resid)
    return best[0], best[1]


def retarget(paths: tuple[tuple[float, str], ...], temp: int, ax_depth: bool) -> tuple[tuple[float, str], ...]:
    """Swap the temperature tag in the arm paths (and the ax probe depth file when asked)."""
    out: list[tuple[float, str]] = []
    for dx, rel in paths:
        rel = rel.replace("T879", f"T{temp}")
        if ax_depth and dx == 0.5:
            rel = rel.replace("TS_surface_point.csv", "TS_d115_point.csv")
        out.append((dx, rel))
    return tuple(out)


def apply_overrides(
    arms: tuple[tuple[float, str], ...], overrides: dict[float, str | None]
) -> tuple[tuple[float, str], ...]:
    """Replace individual arm paths (used when a leg lives outside the default run root)."""
    out: list[tuple[float, str]] = []
    for dx, rel in arms:
        override = overrides.get(dx)
        out.append((dx, override if override else rel))
    return tuple(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--times", default="3,5,10", help="comma separated integer seconds")
    ap.add_argument("--temp", type=int, default=879, help="furnace temperature tag (default 879)")
    ap.add_argument(
        "--ax-depth",
        action="store_true",
        help="use the ax 0.5 mm TS_d115 probe (11.5 mm depth) so both formats share the depth ruler",
    )
    ap.add_argument("--csv", type=pathlib.Path, default=None, help="optional CSV output path")
    ap.add_argument("--d3-2mm", default=None, help="override the 3D 2.0 mm arm CSV path")
    ap.add_argument("--d3-1mm", default=None, help="override the 3D 1.0 mm arm CSV path")
    ap.add_argument("--d3-0p66mm", default=None, help="override the 3D 0.6625 mm arm CSV path")
    ap.add_argument("--ax-1mm", default=None, help="override the ax 1.0 mm arm CSV path")
    ap.add_argument("--ax-0p5mm", default=None, help="override the ax 0.5 mm arm CSV path")
    args = ap.parse_args()
    times = [int(t) for t in str(args.times).split(",") if t.strip()]

    d3_arms = apply_overrides(
        retarget(D3_ARMS, int(args.temp), False),
        {2.0: args.d3_2mm, 1.0: args.d3_1mm, 0.6625: args.d3_0p66mm},
    )
    ax_arms = apply_overrides(
        retarget(AX_ARMS, int(args.temp), bool(args.ax_depth)),
        {1.0: args.ax_1mm, 0.5: args.ax_0p5mm},
    )
    d3 = {dx: load_series(ROOT / p) for dx, p in d3_arms}
    ax = {dx: load_series(ROOT / p) for dx, p in ax_arms}
    if any(not series for series in d3.values()):
        print("! one or more 3D arms are missing (leg not run yet)")
    common = set.intersection(*(set(s) for s in d3.values()))
    common_ax = set.intersection(*(set(s) for s in ax.values()))
    times = [t for t in times if t in common and t in common_ax]
    if not times:
        print("no time is available in every arm — nothing to extrapolate")
        return 1

    rows: list[dict[str, str]] = []
    print("| t [s] | 3D 2.0 mm | 3D 1.0 mm | 3D 0.66 mm | 3D T0 (p) | ax 1.0 mm | ax 0.5 mm | T0 − ax0.5 |")
    print("|---|---|---|---|---|---|---|---|")
    for t in times:
        vals = [(dx, d3[dx][t]) for dx, _ in D3_ARMS]
        t0, p = richardson(vals)
        ax1, ax05 = ax[1.0][t], ax[0.5][t]
        print(
            f"| {t} | {vals[0][1]:.1f} | {vals[1][1]:.1f} | {vals[2][1]:.1f} | "
            f"**{t0:.1f}** ({p:.2f}) | {ax1:.1f} | {ax05:.1f} | {t0 - ax05:+.1f} |"
        )
        rows.append(
            {
                "t_s": str(t),
                "d3_2p0mm": f"{vals[0][1]:.3f}",
                "d3_1p0mm": f"{vals[1][1]:.3f}",
                "d3_0p66mm": f"{vals[2][1]:.3f}",
                "d3_T0": f"{t0:.3f}",
                "fit_p": f"{p:.3f}",
                "ax_1p0mm": f"{ax1:.3f}",
                "ax_0p5mm": f"{ax05:.3f}",
                "T0_minus_ax0p5": f"{t0 - ax05:+.3f}",
            }
        )

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
