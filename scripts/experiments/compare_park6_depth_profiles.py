"""Role: compare surface temperature at a COMMON physical depth across mesh resolutions.

Callers: diagnostic for the park6 3D-vs-ax surface comparison; writes a table the README quotes.

Why: the point sampler addresses a cell with `int(round(z / dx))` (`src/LBM/sampling.py:422-424`),
so a fixed sampling `z` lands at a different physical depth for every mesh. The depth-profile legs
(built by `build_park6_depth_profiles.py`) sample each mesh at several known cell centres, and this
tool interpolates every arm onto one common depth before comparing.

Run:  python scripts/experiments/compare_park6_depth_profiles.py --at 11.5,12.0
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVID = ROOT / "tests/docs/experiments/park6_3d_2026-11-01"
DEFAULT_ROOT = ROOT / "runs/park6_depth"

ARMS = (
    ("3d_2mm", "3D 2.0 mm", 2.0e-3),
    ("3d_1mm", "3D 1.0 mm", 1.0e-3),
    ("3d_0p66mm", "3D 0.66 mm", 6.625e-4),
    ("ax_1mm", "ax 1.0 mm", 1.0e-3),
    ("ax_0p5mm", "ax 0.5 mm", 5.0e-4),
)

# probe names inherited from the older single-depth configs; their tag depth does NOT describe the
# cell they actually land in (round(z/dx) collapses several of them onto one cell), so they are
# excluded from the profile reconstruction.
LEGACY_TAGS = {"d115", "d120", "d125"}

TAG_RE = re.compile(r"^TS_(d[0-9p]+)_point\.csv$")


def tag_depth(tag: str) -> float:
    return float(tag[1:].replace("p", "."))


def read_points(arm_dir: Path, time_s: float) -> dict[float, float]:
    """depth_mm -> TS value interpolated to ``time_s`` (K); arms that stop early are dropped."""
    files = sorted(arm_dir.glob("**/TS_d*_point.csv"))
    out: dict[float, float] = {}
    for path in files:
        match = TAG_RE.match(path.name)
        if not match or match.group(1) in LEGACY_TAGS:
            continue
        rows = [line.split(",") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) < 2:
            continue
        times: list[float] = []
        values: list[float] = []
        for row in rows[1:]:
            try:
                tt, vv = float(row[0]), float(row[-1])
            except ValueError:
                continue  # header row
            if np.isfinite(tt) and np.isfinite(vv):
                times.append(tt)
                values.append(vv)
        if not times or max(times) < time_s - 1e-6:
            continue  # leg has not reached the comparison time yet
        out[tag_depth(match.group(1))] = float(np.interp(time_s, times, values))
    return out


def interp_to(profile: dict[float, float], depth: float) -> float | None:
    if not profile:
        return None
    depths = np.array(sorted(profile))
    temps = np.array([profile[d] for d in depths])
    if depth < depths.min() or depth > depths.max():
        return None
    return float(np.interp(depth, depths, temps))



def fit_mesh_limit(profiles: dict[str, dict[float, float]], depth: float) -> tuple[float, float] | None:
    """Fit T(h) = T0 + C * h^p on the three 3D arms at one depth; return (T0, p)."""
    hs: list[float] = []
    ts: list[float] = []
    for key, _label, dx in ARMS:
        if not key.startswith("3d_"):
            continue
        value = interp_to(profiles.get(key, {}), depth)
        if value is None:
            return None
        hs.append(dx * 1e3)  # h in mm, from the ARMS table
        ts.append(value)
    if len(hs) < 3:
        return None
    h = np.array(hs)
    y = np.array(ts)
    best: tuple[float, float, float] | None = None
    for p in np.linspace(0.25, 4.0, 751):
        basis = np.column_stack([np.ones_like(h), h ** p])
        coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
        resid = float(np.sum((basis @ coef - y) ** 2))
        if best is None or resid < best[2]:
            best = (float(coef[0]), float(p), resid)
    return (best[0], best[1])

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--at", default="11.5,12.0", help="comma separated depths [mm]")
    ap.add_argument("--time", type=float, default=10.0, help="common comparison time [s]")
    ap.add_argument("--csv", default=str(EVID / "park6_depth_profiles.csv"))
    args = ap.parse_args(argv)

    depths = [float(x) for x in args.at.split(",") if x.strip()]
    root = Path(args.root)

    profiles: dict[str, dict[float, float]] = {}
    for key, _label, _dx in ARMS:
        arm_dir = root / key
        if not arm_dir.is_dir():
            print(f"! missing arm dir: {arm_dir}")
            continue
        profiles[key] = read_points(arm_dir, args.time)

    if not profiles:
        print("no arms found — refusing to print an empty table")
        return 1

    header = "| arm | dx [mm] | samples at depth [mm] | " + " | ".join(f"TS @ {d:g} mm" for d in depths) + " |"
    print(header)
    print("|---" * (3 + len(depths)) + "|")
    rows = []
    for key, label, dx in ARMS:
        profile = profiles.get(key)
        if not profile:
            print(f"| {label} | {dx*1e3:g} | - | " + " | ".join("-" for _ in depths) + " |")
            continue
        cells = []
        for depth in depths:
            value = interp_to(profile, depth)
            cells.append("-" if value is None else f"{value:.2f}")
        print(f"| {label} | {dx*1e3:g} | " + ", ".join(f"{d:g}" for d in sorted(profile)) + " | " + " | ".join(cells) + " |")
        rows.append({"arm": key, "dx_mm": dx * 1e3, **{f"TS@{d:g}": interp_to(profile, d) for d in depths}})

    # residuals of the 3D arms against the two ax references at every requested depth
    print()
    for depth in depths:
        ax1 = interp_to(profiles.get("ax_1mm", {}), depth)
        ax05 = interp_to(profiles.get("ax_0p5mm", {}), depth)
        parts = []
        for key in ("3d_2mm", "3d_1mm", "3d_0p66mm"):
            value = interp_to(profiles.get(key, {}), depth)
            if value is None:
                continue
            d1 = "-" if ax1 is None else f"{value - ax1:+.2f}"
            d05 = "-" if ax05 is None else f"{value - ax05:+.2f}"
            parts.append(f"{key}: vs ax1mm {d1} / vs ax0.5mm {d05}")
        print(f"@ {depth:g} mm — " + "; ".join(parts))


    # three-mesh extrapolation at each requested depth (needs all three 3D arms)
    print()
    for depth in depths:
        fit = fit_mesh_limit(profiles, depth)
        ax05 = interp_to(profiles.get("ax_0p5mm", {}), depth)
        if fit is None:
            print(f"@ {depth:g} mm — 3D mesh limit: (needs all three 3D arms)")
            continue
        t0, p = fit
        delta = "-" if ax05 is None else f"{t0 - ax05:+.2f}"
        print(f"@ {depth:g} mm — 3D three-mesh limit T0 = {t0:.2f} K (p = {p:.2f}); "
              f"T0 - ax0.5mm = {delta}")

    out = Path(args.csv)
    if rows:
        import csv as _csv

        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = _csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        try:
            shown = out.relative_to(ROOT)
        except ValueError:
            shown = out
        print(f"\nwrote {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
