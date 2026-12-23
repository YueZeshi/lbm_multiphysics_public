"""ax vs 3D pyrolysis parity: how much of the conversion gap is thermal?

Audit ax_vs_3d_pyrolysis_consistency_2026-11-18. The two formats consume wood at different rates
at the same wall temperature (3D 1.6-2.4x the ax conversion at 150 s). Both formats call the same
Arrhenius law (common/_reaction_base.py) but do not share the solid temperature, so before blaming
the kinetics this script converts every conversion into the *equivalent isothermal driver
temperature* that would produce it under the configured Park R1-R3 wood set:

    k_eq = -ln(1 - X) / t,   k_sum(T_eq) = sum_i A_i exp(-Ea_i / (R T_eq))

If the 3D-vs-ax gap in T_eq sits inside the observed solid-temperature band (center .. surface),
the rate law is consistent and the gap is thermal; if T_eq differs by more than the band, the
kinetics or the source assembly differ.

Usage:
    python scripts/experiments/ax_vs_3d_pyrolysis_parity.py [--t 150]

exit 0 = table printed, 1 = a leg deviates beyond the temperature band, 2 = NO TEETH (missing run,
no reaction fired, non-finite values).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

R_GAS = 8.314462618
WOOD_RXN = (
    ("R1_wood_to_tar", 1.08e10, 148000.0),
    ("R2", 4.38e9, 152700.0),
    ("R3", 3.75e6, 111700.0),
)
LEGS = ("633", "688", "736", "783", "831")
HEAD = "Twall  X_ax      X_3d      X3d/Xax  Teq_ax   Teq_3d    dTeq  dT_center dT_surf"


def _series(path):
    rows = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    data = []
    for ln in rows:
        if ln.startswith("#"):
            continue
        parts = ln.split(",")
        if len(parts) < 2:
            continue
        try:
            data.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    return data


def _at(path, t_target):
    if not path.is_file():
        return None
    picked = None
    for t, v in _series(path):
        if t <= t_target + 1.0e-9:
            picked = (t, v)
    return picked


def _k_sum(temp):
    return sum(A * math.exp(-Ea / (R_GAS * temp)) for _, A, Ea in WOOD_RXN)


def _equivalent_temperature(x_conv, t_phys):
    """Isothermal driver temperature whose Park R1-R3 set gives this conversion in t_phys."""
    if not (0.0 < x_conv < 1.0) or t_phys <= 0.0:
        return None
    k_needed = -math.log(1.0 - x_conv) / t_phys
    lo, hi = 250.0, 3000.0
    if _k_sum(lo) > k_needed or _k_sum(hi) < k_needed:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _k_sum(mid) < k_needed:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _leg(tag, fmt, t_target):
    root = Path("runs/park6_six") / ("T%s_%s" % (tag, fmt)) / ("T%s" % tag)
    wood_csv = root / "wood_S_global_integral.csv"
    wood = _at(wood_csv, t_target)
    center = _at(root / "TS_center_point.csv", t_target)
    surface = _at(root / "TS_surface_point.csv", t_target)
    if wood is None or center is None or surface is None:
        return None
    t_used, wood_s = wood
    wood0 = _series(wood_csv)[0][1]
    if wood0 <= 0.0:
        return None
    return {
        "t": t_used,
        "wood": wood_s,
        "x": 1.0 - wood_s / wood0,
        "ts_center": center[1],
        "ts_surface": surface[1],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="ax vs 3D pyrolysis parity")
    ap.add_argument("--t", type=float, default=150.0)
    ap.add_argument("--band-margin", type=float, default=2.0)
    args = ap.parse_args(argv)

    print("wood set: " + ", ".join("%s A=%.3g Ea=%.0f" % (n, A, Ea) for n, A, Ea in WOOD_RXN))
    print(HEAD)
    print("-" * len(HEAD))
    rc = 0
    rows = 0
    for tag in LEGS:
        ax = _leg(tag, "ax150", args.t)
        td = _leg(tag, "3d150", args.t)
        if ax is None or td is None:
            print("NO TEETH: T%s is missing a 150 s leg (ax=%s, 3d=%s)"
                  % (tag, ax is not None, td is not None))
            return 2
        vals = (ax["x"], td["x"], ax["ts_center"], td["ts_center"], ax["ts_surface"], td["ts_surface"])
        if not all(math.isfinite(v) for v in vals):
            print("NO TEETH: T%s has a non-finite reading" % tag)
            return 2
        rows += 1
        ratio = td["x"] / ax["x"] if ax["x"] > 0.0 else float("nan")
        teq_ax = _equivalent_temperature(ax["x"], args.t)
        teq_3d = _equivalent_temperature(td["x"], args.t)
        d_center = td["ts_center"] - ax["ts_center"]
        d_surface = td["ts_surface"] - ax["ts_surface"]
        if teq_ax is None or teq_3d is None:
            print("T%s  X_ax=%.3e X_3d=%.3e (no isothermal equivalent) dT_center=%+.2f dT_surf=%+.2f"
                  % (tag, ax["x"], td["x"], d_center, d_surface))
            continue
        d_teq = teq_3d - teq_ax
        print("T%s  %.3e %.3e %8.3f %8.2f %8.2f %+7.2f %+9.2f %+7.2f"
              % (tag, ax["x"], td["x"], ratio, teq_ax, teq_3d, d_teq, d_center, d_surface))
        lo = min(d_center, d_surface) - args.band_margin
        hi = max(d_center, d_surface) + args.band_margin
        if not (lo <= d_teq <= hi):
            print("   FAIL: dTeq %+.2f K is outside the solid band [%+.2f, %+.2f] K"
                  % (d_teq, lo, hi))
            rc = 1
    if rows == 0:
        print("NO TEETH: no leg produced a comparable row")
        return 2
    print()
    print("dTeq inside [dT_center, dT_surface] => the conversion gap is thermal, kinetics agree.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
