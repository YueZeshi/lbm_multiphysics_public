#!/usr/bin/env python
"""Report one radiation-probe army: surface history plus the frame-resolved heat budget.

Role:
    Reads the sampling CSVs (TS_surface_point / TS_center_point) and the checkpoint
    frames of one probe arm and prints, per frame, the stored solid enthalpy, its rate,
    the volume-exchange power and the radiative deposit power.  The point of the arm is
    Ts_surface at the probe time; the budget columns say where the heat came from.
Callers:
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (section 5.98) and the
    pre-registered discrimination in docs/design/acceptance_rescoping_2026-11-23.md
    section 9.  No production code calls it.
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
SIGMA = 5.67e-8
CAP = 1.134e6  # J/(m3 K): 630 kg/m3 bed density x 1800 J/(kg K)


def _columns(path):
    rows = []
    with io.open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = next(csv.reader([line]))
            if len(parts) < 2:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return rows


def _at(rows, t):
    return min(rows, key=lambda item: abs(item[0] - t))[1]


def _field(z, name, default=0.0):
    if name not in z:
        return np.asarray(default, dtype=float)
    return np.asarray(z[name], dtype=float)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", required=True,
                        help="LABEL=SAMPLING_DIR:CKPT_DIR:DX (repeatable)")
    parser.add_argument("--time", type=float, default=20.0, help="probe time [s]")
    args = parser.parse_args(argv)

    for spec in args.arm:
        if "=" not in spec:
            raise SystemExit(f"NO TEETH: --arm expects LABEL=SAMPLING:CKPT:DX, got {spec!r}")
        label, rest = spec.split("=", 1)
        parts = rest.split(":")  # repo-relative paths only (a drive letter would add a colon)
        if len(parts) != 3:
            raise SystemExit(f"NO TEETH: --arm expects LABEL=SAMPLING:CKPT:DX, got {spec!r}")
        sampling, ckpt, dxs = parts
        dx = float(dxs)
        surf_path = os.path.join(sampling, "TS_surface_point.csv")
        cent_path = os.path.join(sampling, "TS_center_point.csv")
        frames = sorted(glob.glob(os.path.join(ckpt, "step_*.npz")))
        if not os.path.isfile(surf_path) or not os.path.isfile(cent_path):
            raise SystemExit(f"NO TEETH: {sampling} lacks the point CSVs")
        if not frames:
            raise SystemExit(f"NO TEETH: {ckpt} has no frames")
        surf = _columns(surf_path)
        cent = _columns(cent_path)
        print(f"== {label}: Ts_surface(t={args.time:g}) = {_at(surf, args.time):.2f} K, "
              f"Ts_center = {_at(cent, args.time):.2f} K")
        prev = None
        v = dx ** 3
        for path in frames:
            z = np.load(path, allow_pickle=True)
            t = float(np.asarray(z["t"]))
            solid = _field(z, "solid")
            ts = V_REF + V_SCALE * _field(z, "TS_S")
            tf = V_REF + V_SCALE * _field(z, "TF_S")
            coef = _field(z, "TS_exchangeCoef")
            area = _field(z, "TS_exchangeSurface")
            rad = _field(z, "TS_radiation_surface")
            em = _field(z, "TS_emissivity")
            tamb = float(np.asarray(z.get("TS_Tambient", 879.0)))
            energy = float((solid * CAP * ts * v).sum())
            # Upper bound: the kernel damps q by (1-exp(-a))/a with a=dt*h*(1/c_f+1/c_s)~1,
            # which the checkpoint does not carry; label the column as an upper bound.
            q_vol = float((solid * coef * area * (tf - ts) * v).sum())
            q_rad = float((em * SIGMA * (rad / dx) * (tamb ** 4 - ts ** 4) * v).sum())
            rate = "" if prev is None else f" dE/dt={ (energy - prev[1]) / (t - prev[0]):+7.2f} W"
            print(f"   t={t:7.3f} s  E={energy:9.2f} J  Q_ex<={q_vol:+7.2f} W  "
                  f"Q_rad={q_rad:+7.2f} W{rate}")
            prev = (t, energy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
