"""Compare ax vs 3D pyrolysis core-temperature curves around the R4 runaway.

Reads peak_cmp/ (next to this script){ax,3d}_timeseries.csv (0.5 s / 0.25 s resolution) and
prints the peak-window comparison: TS_center(t), d(TS_c)/dt, intermediate
and char inventories, conversion.
"""
import csv
import os
import sys


def load(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    return rows


def show(tag, rows, t0, t1):
    print(f"--- {tag}: t in [{t0}, {t1}] ---")
    print(f"{'t':>7} {'TS_c':>8} {'dTS/dt':>8} {'inter':>10} {'char':>10} {'conv':>7}")
    prev = None
    pt = t0  # paired with `prev`; keeps the slope denominator bound (ruff F821)
    for r in rows:
        if t0 <= r["t"] <= t1:
            d = "" if prev is None or r["t"] == t0 else f"{(r['TS_center'] - prev) / (r['t'] - pt):6.1f}"
            print(f"{r['t']:7.2f} {r['TS_center']:8.1f} {d:>8} {r['intermediate']:10.3e} "
                  f"{r['char']:10.3e} {r['conversion']:7.4f}")
            prev, pt = r["TS_center"], r["t"]
    peak = max(r["TS_center"] for r in rows)
    t_peak = max(rows, key=lambda r: r["TS_center"])["t"]
    print(f"{tag}: TS_c max = {peak:.1f} K at t = {t_peak:.2f} s "
          f"(overshoot {peak - 873.0:+.1f} K vs furnace)")


if __name__ == "__main__":
    base = os.path.join(os.path.dirname(__file__), "peak_cmp")
    for tag, fn in (("ax", "ax_timeseries.csv"), ("3d", "3d_timeseries.csv")):
        p = os.path.join(base, fn)
        if os.path.exists(p):
            rows = load(p)
            show(tag, rows, 20.0, 60.0)
        else:
            print(f"{tag}: {p} missing")
