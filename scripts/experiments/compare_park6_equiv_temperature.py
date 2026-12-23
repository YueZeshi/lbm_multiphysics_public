"""Role: Map the 3D conversion onto an equivalent ax furnace temperature.

Callers: the §7.5 evidence bundle; run by hand after the six 150 s legs land.
For each temperature it takes the 3D conversion at the common window end and
inverts the ax ``X_end(T)`` curve (six reference temperatures, monotone) to find
the ax temperature that would give the same conversion. The difference
``dT_eff = T_ax_equivalent - T`` is the "same chemistry, warmer thermal history"
offset: if the two formats shared both kinetics and the heat-up curve, dT_eff
would be 0 for every temperature.

Exit 1 when fewer than three ax reference temperatures are usable, so an empty
table cannot be mistaken for a small offset (R62).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compare_3d_vs_ax_park6 as cmp  # noqa: E402

TEMPS = (633, 688, 736, 783, 831, 879)
AX_REF = ROOT / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01" / "raw_sampling" / "ax_narrow_1e7_150s"
D3_ROOT = ROOT / "runs" / "park6_3d_2026-11-01_w150poly"


def x_at(leg: dict[str, np.ndarray], t_end: float) -> float:
    """Conversion (percent) at the last sample not after ``t_end``."""
    if "t" not in leg or leg["t"].size == 0:
        raise ValueError("leg has no samples")
    keep = leg["t"] <= t_end + 1e-9
    if not keep.any():
        raise ValueError(f"leg has no sample <= {t_end}")
    return 100.0 * float(cmp.conversion(leg)[keep][-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ax-root", action="append", default=None)
    ap.add_argument("--d3-root", default=str(D3_ROOT))
    ap.add_argument("--d3-tag", default="3d")
    ap.add_argument("--temps", default=",".join(str(t) for t in TEMPS))
    ap.add_argument("--end", type=float, default=150.0)
    ap.add_argument("--min-x", type=float, default=1.0,
                    help="conversion [%%] below which the inversion is noise (both legs must exceed it)")
    args = ap.parse_args()

    temps = [int(t) for t in args.temps.replace(" ", ",").split(",") if t]
    ax_roots = [Path(p) for p in (args.ax_root or [str(AX_REF)])]

    ax_curve: dict[int, float] = {}
    for temp in temps:
        try:
            _dir, leg = cmp.pick_ax_leg(ax_roots, temp)
            ax_curve[temp] = x_at(leg, args.end)
        except (FileNotFoundError, ValueError) as exc:
            print(f"T{temp}: ax leg unusable ({exc})")
    if len(ax_curve) < 3:
        print(f"only {len(ax_curve)} usable ax temperatures -> refusing to invert")
        return 1

    ref_t = np.array(sorted(ax_curve))
    ref_x = np.array([ax_curve[t] for t in ref_t])
    rows = ["| T [K] | X_ax@%g s [%%] | X_3d@%g s [%%] | 等效 ax 炉温 [K] | dT_eff [K] |"
            % (args.end, args.end), "|---|---|---|---|---|"]
    offsets: list[float] = []
    for temp in temps:
        try:
            d3_dir = cmp.find_dir(Path(args.d3_root), temp, args.d3_tag)
            if not d3_dir.is_dir():
                continue
            x3 = x_at(cmp.load_leg(d3_dir), args.end)
        except ValueError as exc:
            print(f"T{temp}: 3D leg unusable ({exc})")
            continue
        xa = ax_curve.get(temp, float("nan"))
        if not np.isfinite(xa):
            print(f"T{temp}: no ax reference at this temperature")
            continue
        if x3 < ref_x.min() or x3 > ref_x.max():
            where = "<min" if x3 < ref_x.min() else ">max"
            print(f"T{temp}: X_3d={x3:.3f} % is outside the ax reference span ({where}); "
                  f"extrapolation not attempted")
            rows.append(f"| {temp} | {xa:.4g} | {x3:.4g} | {where} | — |")
            continue
        if min(x3, xa) < args.min_x:
            print(f"T{temp}: conversion too small to invert (ax {xa:.4g} %, 3D {x3:.4g} %, "
                  f"threshold {args.min_x:g} %)")
            rows.append(f"| {temp} | {xa:.4g} | {x3:.4g} | 信号太小 | — |")
            continue
        t_eq = float(np.interp(x3, ref_x, ref_t))
        offsets.append(t_eq - temp)
        rows.append(f"| {temp} | {xa:.4g} | {x3:.4g} | {t_eq:.1f} | {t_eq - temp:+.1f} |")

    print("\n".join(rows))
    if offsets:
        print(f"\nmean dT_eff = {np.mean(offsets):+.1f} K over {len(offsets)} temperatures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
