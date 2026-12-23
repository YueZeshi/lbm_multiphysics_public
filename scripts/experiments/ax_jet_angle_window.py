"""Is the cone angle a well-defined observable at all?  Window sensitivity, from dumps only.

The convergence report (`` 3b) flagged, and did not
separate, a third confound: the fitted angle depends on the FITTING WINDOW (DX 0.05 mm read
8.39 deg with the z 4..18 mm window and 8.92 deg with z 4..10.8 mm -- ~6 %, the same order as
the effect under discussion).  No solver run is needed to settle that: the two-arm dumps hold
the whole field, so every window can be re-fitted from the same data.

WHAT THIS PRINTS
  * the LOCAL slope dr_1/2/dz as a function of z -- if there is a plateau, "the angle" is a
    property of the flow and the fit window only has to sit inside it; if there is not, the
    window IS the answer and the number is an extraction artefact;
  * the fitted angle over a TABLE of windows (start..end), both raw and as excess over the free
    round jet 5.7 deg, so the spread can be read against the effect it is used to measure;
  * the same for the axis-velocity decay exponent, as a second, rotation-invariant check of
    where the jet is in its similarity regime.

Only fields are read (`_tmp/jetflow/field_<tag>.npz` from `jet_current_field.py`), so this is
the cheapest instrument in the line of work and it can be re-run for any dump.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

from jet_inlet_blocking_probe import R_NOZ  # noqa: E402

FREE = 5.7


def load(tag: str):
    z = np.load(ROOT / "_tmp" / "jetflow" / f"field_{tag}.npz")
    dx = float(z["dx"])
    lz = float(z["lz"])
    uz = np.asarray(z["uz"], dtype=np.float64)
    r = (np.arange(uz.shape[0]) + 0.5) * dx
    z_mm = np.arange(uz.shape[1]) * dx * 1e3
    return uz, r, z_mm, dx, lz


def half_width(uz, r, dx):
    """r where u_z falls to half of its AXIS value, per z station."""
    half = np.full(uz.shape[1], np.nan)
    for j in range(uz.shape[1]):
        ua = uz[0, j]
        if ua <= 1e-12:
            continue
        above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
        half[j] = r[above.max()] if above.size else np.nan
    return half


def fit_angle(z_mm, half, z0, z1):
    sel = np.isfinite(half) & (z_mm >= z0) & (z_mm <= z1)
    if sel.sum() < 4:
        return float("nan"), float("nan")
    p = np.polyfit(z_mm[sel], half[sel] * 1e3, 1)
    # z and r are BOTH in mm here, so the slope is already dimensionless; the /1e-3 that the
    # metre-based original needs would divide the angle by 1000 (the first version did exactly
    # that and printed 0.007 deg for a 9 deg jet).
    ang = float(np.degrees(np.arctan(p[0])))
    resid = float(np.abs(np.polyval(p, z_mm[sel]) - half[sel] * 1e3).max())
    return ang, resid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["40c", "80c"])
    args = ap.parse_args()
    data = {t: load(t) for t in args.tags}

    for tag, (uz, r, z_mm, dx, lz) in data.items():
        cells = 2.0 * R_NOZ / dx
        half = half_width(uz, r, dx)
        print(f"\n=== {tag}: {cells:.0f} cells/nozzle  DX={dx*1e3:.4f} mm  "
              f"Lz={lz*1e3:.1f} mm ===")
        # local slope in a 2 mm sliding window: the observable's own shape
        print("  z [mm]   r_1/2 [mm]   local slope over +-2 mm [deg]")
        for j in range(0, len(z_mm), max(1, len(z_mm) // 20)):
            z0, z1 = z_mm[j] - 2.0, z_mm[j] + 2.0
            sel = np.isfinite(half) & (z_mm >= z0) & (z_mm <= z1)
            if sel.sum() < 6:
                continue
            p = np.polyfit(z_mm[sel], half[sel] * 1e3, 1)
            print(f"  {z_mm[j]:6.2f}   {half[j]*1e3:9.4f}   "
                  f"{np.degrees(np.arctan(p[0])):8.3f}")

        print("\n  window study: theta [deg] over z in [z0, z1]  (excess over 5.7 in brackets)")
        starts = [3.0, 4.0, 5.0, 6.0, 7.0]
        ends = [0.6, 0.7, 0.8, 0.9, 1.0]
        hdr = "   z0\\z1 " + "".join(f"{e*lz*1e3:>13.1f}" for e in ends)
        print(hdr)
        vals = {}
        for z0 in starts:
            row = f"   {z0:5.1f} "
            for e in ends:
                z1 = e * lz * 1e3
                ang, res = fit_angle(z_mm, half, z0, z1)
                vals[(z0, e)] = ang
                row += f"{ang:8.3f}({ang-FREE:+5.2f})"
            print(row)
        ok = [v for v in vals.values() if np.isfinite(v)]
        if ok:
            print(f"   spread over the table: {min(ok):.3f} .. {max(ok):.3f} deg "
                  f"= {max(ok)-min(ok):.2f} deg ({100*(max(ok)-min(ok))/np.mean(ok):.1f} % "
                  f"of the mean {np.mean(ok):.2f})")
            print(f"   the free-jet reference is {FREE}, so the table's own spread is "
                  f"{100*(max(ok)-min(ok))/abs(np.mean(ok)-FREE) if abs(np.mean(ok)-FREE)>1e-9 else float('nan'):.0f} %"
                  f" of the excess it is used to measure")
        # second, rotation-invariant check: where does the axis velocity follow 1/z?
        ua = uz[0, :] * dx
        print("\n  axis decay: local exponent d(ln u_axis)/d(ln z)  (-1 = the 1/z similarity law)")
        for j in range(0, len(z_mm), max(1, len(z_mm) // 12)):
            z0, z1 = z_mm[j], min(z_mm[j] + 2.0, z_mm[-1])
            sel = (z_mm >= z0) & (z_mm <= z1) & (z_mm > 0.5) & (ua > 1e-9)
            if sel.sum() < 6:
                continue
            p = np.polyfit(np.log(z_mm[sel]), np.log(ua[sel]), 1)
            print(f"  {z_mm[j]:6.2f}   {p[0]:+8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
