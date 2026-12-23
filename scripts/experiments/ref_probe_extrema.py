"""Role: locate local extrema in the OpenFOAM reference probe history so the
118-127 s surface overshoot can be classified as a moving front (appears later
at mid radius) or a surface-only effect (appears only at r = 12.2 mm).

Callers: scripts/experiments/cb_mid_deficit.py (the 118 s deficit peak),
docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.183, and the
OI-49 candidates in docs/design/acceptance_rescoping_2026-11-23.md 8.61.3.

Reads data/reference/park_macro_tga/783K/of3d/temperature_probes_1s.csv
(six columns, 1 s grid). Prints, per probe, every local maximum/minimum whose
amplitude clears --min-amp, plus the gas-solid gap at the requested times.
Exits 1 with NO TEETH when the CSV is missing, shorter than 60 samples, or when
no column parses as a finite series.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

COLS = [
    "T_gas_center_K",
    "T_gas_mid_K",
    "T_gas_surface_K",
    "Ts_solid_center_K",
    "Ts_solid_mid_K",
    "Ts_solid_surface_K",
]
DEFAULT = "data/reference/park_macro_tga/783K/of3d/temperature_probes_1s.csv"


def load(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].lstrip().startswith("#"):
                continue
            rows.append(row)
    if len(rows) < 60:
        sys.exit("NO TEETH: only %d data rows in %s" % (len(rows), path))
    t = np.array([float(r[0]) for r in rows])
    data = {}
    for k, name in enumerate(COLS, start=1):
        try:
            v = np.array([float(r[k]) for r in rows])
        except (IndexError, ValueError):
            continue
        if np.all(np.isfinite(v)):
            data[name] = v
    if not data:
        sys.exit("NO TEETH: no column parsed in %s" % path)
    return t, data


def smooth(v, win):
    if win <= 1:
        return v
    kernel = np.ones(win) / float(win)
    return np.convolve(v, kernel, mode="same")


def extrema(t, v, min_amp, win):
    s = smooth(v, win)
    d = np.gradient(s, t)
    out = []
    for i in range(2, len(d) - 2):
        if not (d[i - 1] > 0.0 and d[i + 1] <= 0.0):
            continue
        lo = max(0, i - 12)
        hi = min(len(v), i + 13)
        amp = float(s[i] - np.min(s[lo:hi]))
        out.append(("max", float(t[i]), float(s[i]), amp))
    for i in range(2, len(d) - 2):
        if not (d[i - 1] < 0.0 and d[i + 1] >= 0.0):
            continue
        lo = max(0, i - 12)
        hi = min(len(v), i + 13)
        amp = float(np.max(s[lo:hi]) - s[i])
        out.append(("min", float(t[i]), float(s[i]), amp))
    out.sort(key=lambda r: -r[3])
    keep = [r for r in out if r[3] >= min_amp]
    keep.sort(key=lambda r: r[1])
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT)
    ap.add_argument("--min-amp", type=float, default=1.0)
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--times", default="5,20,50,100,119,127,150")
    a = ap.parse_args()
    path = Path(a.csv)
    if not path.is_file():
        sys.exit("NO TEETH: %s not found" % path)
    t, data = load(path)
    print("reference probe extrema  file=%s  samples=%d  t=[%.0f, %.0f] s"
          % (path.name, len(t), t[0], t[-1]))
    print("columns: " + ", ".join(sorted(data)))
    for name in COLS:
        v = data.get(name)
        if v is None:
            continue
        print("")
        print("%-20s start %.2f  end %.2f  peak %.2f @%.0fs  trough %.2f @%.0fs"
              % (name, v[0], v[-1], v.max(), t[int(v.argmax())],
                 v.min(), t[int(v.argmin())]))
        ex = extrema(t, v, a.min_amp, a.smooth)
        if not ex:
            print("   monotone above %.2f K (no interior extremum)" % a.min_amp)
        for kind, tt, val, amp in ex:
            print("   %-3s %.2f K @ %6.1f s  amp %.2f K" % (kind, val, tt, amp))
    times = [float(x) for x in a.times.split(",") if x.strip()]
    print("")
    print("gas - solid gap [K] (positive = gas hotter)")
    print("  t     center    mid   surface")
    for want in times:
        i = int(np.argmin(np.abs(t - want)))
        gaps = []
        for tag in ("center", "mid", "surface"):
            g = data.get("T_gas_%s_K" % tag)
            s = data.get("Ts_solid_%s_K" % tag)
            gaps.append(float(g[i] - s[i]) if g is not None and s is not None else float("nan"))
        if np.all(np.isfinite(gaps)):
            print("  %5.1f %8.2f %7.2f %7.2f" % (t[i], gaps[0], gaps[1], gaps[2]))


if __name__ == "__main__":
    main()
