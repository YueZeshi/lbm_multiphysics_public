# -*- coding: utf-8 -*-
"""Paired readout for the mu(T) single-knob A/B on the h300 flagship.

Role:
    reads the two sampling directories emitted by
    ``scripts/experiments/ax_sutherland_ab_legs.py`` plus the two run logs, and
    prints the heat-delivery ladder (wall -> annulus -> gap -> surface -> centre)
    side by side with the difference, together with wood remaining and the peak
    velocity.  Nothing here runs a solver, so the verdict can be re-read any time
    without machine time -- the repo's rule for judgement instruments.
Callers:
    manual, after the two legs finish; the numbers are quoted in
    ````.

Reading discipline (why the table is shaped this way):
* the gas-side probes are TF only -- a TS probe on a cell with solid=0 reports its
  initial value forever (25.7.2 (2)), and the gap/annulus cells are pure gas;
* the surface probes were moved to the full-solid cell z=0.162 (commit ac385d61);
  the _ofalign_kt copy still pointed them at the centre;
* differences are read at matched times only (same t column in both CSVs);
* wood/tar/char integrals are in kg (volume-weighted), converted to conversion
  fraction by the initial wood mass so the two legs can be compared without
  quoting absolute masses.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

SERIES = ["TF_wall", "TF_ann", "TF_gap", "TF_surface", "TF_center",
          "TS_surface", "TS_center"]
INTEGRALS = ["wood", "tar", "syngas", "char", "intermediate"]


def read_point(directory, name):
    path = os.path.join(directory, f"{name}_point.csv")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        rows = [ln for ln in fh if not ln.startswith("#")]
    out = {}
    for row in csv.reader(rows):
        if len(row) < 2 or not row[0].strip():
            continue
        try:
            out[round(float(row[0]), 3)] = float(row[1])
        except ValueError:
            continue
    return out


def read_integral(directory, name):
    path = os.path.join(directory, f"{name}_S_global_integral.csv")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        rows = [ln for ln in fh if not ln.startswith("#")]
    out = {}
    for row in csv.reader(rows):
        if len(row) < 2 or not row[0].strip():
            continue
        try:
            out[round(float(row[0]), 3)] = float(row[1])
        except ValueError:
            continue
    return out


def read_progress(log_path):
    """(t, vmax, tmax) from the runner's __LBM_PROGRESS__ json lines."""
    out = []
    if not log_path or not os.path.exists(log_path):
        return out
    with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "__LBM_PROGRESS__" in line:
                payload = line.split("__LBM_PROGRESS__", 1)[1].strip()
                try:
                    d = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                out.append((float(d.get("t", 0.0)), float(d.get("vmax", 0.0)),
                            float(d.get("tmax", 0.0))))
    return out


def matched_times(a, b):
    return sorted(set(a) & set(b)) if a and b else []


def table(base, suth, times):
    print(f"== gas/solid temperature ladder, matched times {times} ==")
    head = f"  {'probe':<12}" + "".join(f"{t:>10.0f}" for t in times)
    print(head + "     (K; second line per probe = suth - const)")
    rows = {}
    for name in SERIES:
        a = read_point(base, name)
        b = read_point(suth, name)
        if not a or not b:
            print(f"  {name:<12} MISSING in one leg")
            continue
        vals = [a[t] for t in times]
        diffs = [b[t] - a[t] for t in times]
        rows[name] = diffs
        print(f"  {name:<12}" + "".join(f"{v:>10.1f}" for v in vals))
        print(f"  {'  delta':<12}" + "".join(f"{d:>+10.2f}" for d in diffs))
    return rows


def yields(base, suth, times):
    print("== conversion (wood fraction remaining, and gas inventories in kg) ==")
    for name in INTEGRALS:
        a = read_integral(base, name)
        b = read_integral(suth, name)
        if not a or not b:
            continue
        w0 = max(a.values()) if name == "wood" else None
        line = f"  {name:<12}"
        for t in times:
            v = b[t] - a[t]
            rel = (v / a[t]) if a[t] else float("nan")
            line += f"  t={t:.0f}: d={v:+.3e} ({100 * rel:+.2f}%)"
        if w0:
            line += f"   [m0={w0:.6e} kg]"
        print(line)


def dynamics(log_base, log_suth):
    print("== peak velocity / peak gas temperature from the run logs ==")
    pa = read_progress(log_base)
    pb = read_progress(log_suth)
    if not pa or not pb:
        print("  (one log missing -- pass --log-const/--log-suth; vmax matters here "
              "because mu(T) changes the Darcy resistance inside the pellet)")
        return
    tb = {round(t, 0): (v, T) for t, v, T in pb}
    print(f"  {'t[s]':>7} {'vmax const':>12} {'vmax suth':>12} {'ratio':>8}"
          f" {'tmax const':>11} {'tmax suth':>11}")
    for t, v, T in pa:
        key = round(t, 0)
        if key in tb and (key % 20 == 0 or t == pa[-1][0]):
            vs, Ts = tb[key]
            ratio = vs / v if v else float("nan")
            print(f"  {t:>7.0f} {v:>12.5e} {vs:>12.5e} {ratio:>8.4f}"
                  f" {T:>11.2f} {Ts:>11.2f}")
    print(f"  vmax peak: const {max(x[1] for x in pa):.5e}  "
          f"suth {max(x[1] for x in pb):.5e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default=os.path.join(ROOT, "sampling_const"))
    ap.add_argument("--suth", default=os.path.join(ROOT, "sampling_suth"))
    ap.add_argument("--log-const", default=None)
    ap.add_argument("--log-suth", default=None)
    ap.add_argument("--at", default="50,100,150,200",
                    help="comma-separated times (s) to read")
    args = ap.parse_args(argv)

    a = read_point(args.base, "TF_center")
    b = read_point(args.suth, "TF_center")
    if not a or not b:
        print(f"no paired sampling under {args.base} / {args.suth} yet")
        return 1
    want = [float(x) for x in args.at.split(",")]
    common = matched_times(a, b)
    times = [t for t in want if t in common] or common[-4:]
    rows = table(args.base, args.suth, times)
    yields(args.base, args.suth, times)
    dynamics(args.log_const, args.log_suth)
    cold = [k for k, v in rows.items() if v and min(v) < -0.5]
    hot = [k for k, v in rows.items() if v and max(v) > 0.5]
    print("== verdict ==")
    print(f"  probes where the mu(T) leg is warmer: {hot or 'none'}")
    print(f"  probes where it is colder: {cold or 'none'}")
    print("  read: mu(T) raises the hot shell's Darcy resistance -> less "
          "transpiration blowing -> more heat reaches the pellet, IF the coupling "
          "matters at all. A table of |delta| < 1 K says the flagship is "
          "not viscosity-limited and the search goes back to C2/C3/C4/h_conv.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
