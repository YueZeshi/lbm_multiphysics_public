"""Role: reference-side (LBM_ax) mesh-convergence check for the park6 T879 depth arms,
on BOTH enclosures (narrow tube nx=27 and wide tube nx=54).

Callers: manual evidence tool for
    tests/docs/experiments/park6_3d_2026-11-01/README.md (section on the outermost cell),
    regeneration command is quoted there.

Why this exists: README section 7.16 showed the ax surface band only converges to about +-3 K
between dx = 1.0 / 0.5 / 0.25 mm in the NARROW tube, and the enclosure-matched comparisons use the
WIDE tube.  A 0.5 mm leg now exists on the wide tube too, so the same 1 -> 0.5 mm drift can be
measured on the matched geometry.  A 1 mm mesh can only sample depths at .5 mm offsets and a
0.5 mm mesh at .25/.75 mm offsets, so the coarse series is linearly interpolated to the fine arm's
depths (inside the coarse probe span; anything outside is reported as '-' rather than extrapolated).

Usage: ax_reference_convergence.py [--time 10.0] [--csv PATH]
Exit codes: 0 = table built, 2 = NO TEETH (an arm or probe is missing / empty).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEPTH_ROOT = ROOT / "runs/park6_depth"
EVID = ROOT / "tests/docs/experiments/park6_3d_2026-11-01"

# enclosure -> {mesh label: (arm dir, {depth_mm: probe basename})}
ARMS: dict[str, dict[str, tuple[Path, dict[float, str]]]] = {
    "narrow": {
        "1.0mm": (
            DEPTH_ROOT / "ax_1mm",
            {10.5: "TS_d10p5", 11.5: "TS_d11p5", 12.5: "TS_d12p5"},
        ),
        "0.5mm": (
            DEPTH_ROOT / "ax_0p5mm",
            {10.25: "TS_d10p25", 11.25: "TS_d11p25", 12.25: "TS_d12p25"},
        ),
        "0.25mm": (
            DEPTH_ROOT / "ax_0p25mm",
            {11.625: "TS_d115", 12.125: "TS_d120", 12.625: "TS_d125"},
        ),
    },
    "wide": {
        "1.0mm": (
            DEPTH_ROOT / "ax_wide_1mm",
            {10.5: "TS_d10p5", 11.5: "TS_d11p5", 12.5: "TS_d12p5"},
        ),
        "0.5mm": (
            DEPTH_ROOT / "ax_wide_0p5mm",
            {10.25: "TS_d10p25", 11.25: "TS_d11p25", 12.25: "TS_d12p25"},
        ),
    },
}

TIME_TOL = 0.05


def read_series(path: Path, time_s: float) -> float | None:
    if not path.exists():
        return None
    rows = [
        r
        for r in csv.reader(path.open(encoding="utf-8", newline=""))
        if r and r[0].strip() and not r[0].startswith("#")
    ]
    if not rows:
        return None
    pairs: list[tuple[float, float]] = []
    for row in rows:
        try:
            pairs.append((float(row[0]), float(row[1])))
        except (ValueError, IndexError):
            continue  # header row written by the sampler: `t (s),TS_d10p25 (K)`
    if not pairs:
        return None
    t = np.array([p[0] for p in pairs])
    v = np.array([p[1] for p in pairs])
    order = np.argsort(t)
    t, v = t[order], v[order]
    if time_s > t[-1] + 1e-9:
        return None
    return float(np.interp(time_s, t, v))


def arm_curve(arm_dir: Path, probes: dict[float, str], time_s: float) -> dict[float, float]:
    out: dict[float, float] = {}
    for depth, base in probes.items():
        hits = sorted(arm_dir.rglob(f"{base}_point.csv"))
        value = read_series(hits[0], time_s) if hits else None
        if value is not None:
            out[depth] = value
    return out


def interp_to(curve: dict[float, float], targets: list[float]) -> dict[float, float]:
    if len(curve) < 2:
        return {}
    xs = np.array(sorted(curve))
    ys = np.array([curve[x] for x in xs])
    lo, hi = float(xs.min()), float(xs.max())
    out: dict[float, float] = {}
    for target in targets:
        if lo - 1e-9 <= target <= hi + 1e-9:
            out[target] = float(np.interp(target, xs, ys))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--time", type=float, default=10.0)
    ap.add_argument("--csv", default=str(EVID / "ax_reference_convergence_T879.csv"))
    args = ap.parse_args(argv)

    rows: list[dict[str, str]] = []
    missing: list[str] = []
    for enclosure, arms in ARMS.items():
        print(f"\n=== {enclosure} tube, t = {args.time:g} s")
        curves: dict[str, dict[float, float]] = {}
        for mesh, (arm_dir, probes) in arms.items():
            if not arm_dir.is_dir():
                missing.append(f"{enclosure}/{mesh}: directory {arm_dir} missing")
                continue
            curve = arm_curve(arm_dir, probes, args.time)
            if not curve:
                missing.append(f"{enclosure}/{mesh}: no probe reached t = {args.time:g} s")
                continue
            curves[mesh] = curve
            print(f"  {mesh}: " + "  ".join(f"{d:.3f}mm={v:.3f}" for d, v in sorted(curve.items())))
        fine = curves.get("0.5mm")
        coarse = curves.get("1.0mm")
        if fine and coarse:
            targets = sorted(fine)
            coarse_at = interp_to(coarse, targets)
            print("  drift coarser(1.0mm, interpolated) - 0.5mm:")
            for depth in targets:
                if depth not in coarse_at:
                    print(f"    {depth:.3f}mm: -  (outside the coarse probe span)")
                    continue
                drift = coarse_at[depth] - fine[depth]
                print(f"    {depth:.3f}mm: {coarse_at[depth]:.3f} - {fine[depth]:.3f} = {drift:+.3f} K")
                rows.append(
                    {
                        "enclosure": enclosure,
                        "depth_mm": f"{depth:.3f}",
                        "t_s": f"{args.time:g}",
                        "T_dx1mm_interp": f"{coarse_at[depth]:.6f}",
                        "T_dx0p5mm": f"{fine[depth]:.6f}",
                        "drift_dx1_to_dx0p5_K": f"{drift:+.6f}",
                    }
                )
        finest = curves.get("0.25mm")
        if enclosure == "narrow" and finest and fine:
            targets = sorted(finest)
            fine_at = interp_to(fine, targets)
            print("  drift 0.5mm(interpolated) - 0.25mm (narrow only):")
            for depth in targets:
                if depth not in fine_at:
                    print(f"    {depth:.3f}mm: -  (outside the 0.5 mm probe span)")
                    continue
                drift = fine_at[depth] - finest[depth]
                print(f"    {depth:.3f}mm: {fine_at[depth]:.3f} - {finest[depth]:.3f} = {drift:+.3f} K")

    if not rows:
        print("\nNO TEETH: no converged pair produced a drift row", file=sys.stderr)
        return 2
    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out} ({len(rows)} rows)")
    for item in missing:
        print(f"  missing arm: {item}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
