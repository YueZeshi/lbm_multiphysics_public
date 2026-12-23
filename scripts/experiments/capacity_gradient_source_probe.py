"""Role: test whether the capacity-gradient source term can fix the interface enthalpy leak.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.39, tests/core/
test_capacity_gradient_source_is_singular.py, docs/devlog e-2026-11-22-41.

The proposal (audit 5.37, P3 route A) was to add S_corr = D*grad(ln C).grad(T) to the solid
temperature equation so that the diffusion operator conserves enthalpy rather than the affine
temperature S. This probe evaluates that term on archived park6 frames:

  * per-cell magnitude distribution (p50 / p99 / max) inside the particle shell;
  * the energy it would inject, W = sum(cp*rhos*(S_corr*V_SCALE)/DT*V), against the measured
    transport channel of the same legs (audit 5.27: ax 1.0 mm = 10.910 J/s at 0-25 s).

Result: the term is 16 orders of magnitude concentrated in the surface cells where rhos drops to
zero (p50 2e-12 per step, p99 5e4). It is not a smooth closure and cannot represent the leak;
the integral it would add (1e10 W) has nothing to do with any physical rate. Route A is rejected;
the leak is a discretisation artefact of the capacity jump and needs a per-face capacity (route B).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
DT = 0.0025
SOLID_FLOOR = 0.05
RHOS_FLOOR = 1.0
K_SOLID = {"wood": 0.2046, "intermediate": 0.0936, "char": 0.0936, "moisture": 0.2046}
CP_SOLID = {"wood": 1800.0, "intermediate": 1054.0, "char": 1054.0, "moisture": 1800.0}


def mixture(d, table):
    num = None
    den = None
    for name, value in table.items():
        arr = np.asarray(d["specie_" + name + "_S"], dtype=np.float64)
        num = arr * value if num is None else num + arr * value
        den = arr.copy() if den is None else den + arr
    return num / np.maximum(den, 1e-30), den


def probe_frame(path, dx, fmt):
    d = np.load(path, allow_pickle=True)
    S = np.asarray(d["TS_S"], dtype=np.float64)
    solid = np.asarray(d["solid"], dtype=np.float64)
    rhos = np.asarray(d["rhos"], dtype=np.float64)
    ref = np.asarray(d["rhos_ref"], dtype=np.float64) if "rhos_ref" in d else rhos
    cp, _ = mixture(d, CP_SOLID)
    k, _ = mixture(d, K_SOLID)
    T = V_REF + V_SCALE * S
    C = cp * np.maximum(rhos, 1e-30)
    gate = (solid > SOLID_FLOOR) & (rhos > RHOS_FLOOR)
    D = np.where(gate, k / np.maximum(ref, 1e-30) / np.maximum(cp, 1e-30) * DT / dx**2, 0.0)
    gcr, gcz = np.gradient(C, dx)
    gtr, gtz = np.gradient(T, dx)
    dotsig = np.where(gate, (gcr * gtr + gcz * gtz) / np.maximum(C, 1e-30), 0.0)
    s_corr = D * dotsig
    if fmt == "ax":
        r = (np.arange(S.shape[0]) + 0.5) * dx
        vol = 2.0 * np.pi * r[:, None] * dx * dx * np.ones((1, S.shape[1]))
    else:
        vol = np.full(S.shape, dx**3)
    watts = cp * np.maximum(rhos, 1e-30) * (s_corr * V_SCALE) / DT * vol
    watts = np.where(gate, watts, 0.0)
    mag = np.abs(s_corr[gate])
    return {
        "cells": int(gate.sum()),
        "p50": float(np.percentile(mag, 50)),
        "p99": float(np.percentile(mag, 99)),
        "max": float(mag.max()),
        "median_T": float(np.median(T[gate])),
        "w_net": float(watts.sum()),
        "w_abs": float(np.abs(watts).sum()),
        "v_solid": float(vol[gate].sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", default=[],
                    help="LABEL=DIR:dx[:fmt] (fmt is ax or 3d, default ax)")
    ap.add_argument("--frame", default="middle", help="middle (default) or a step_*.npz name")
    ap.add_argument("--transport", type=float, default=10.910,
                    help="measured transport channel of the 1.0 mm ax leg [J/s] (audit 5.27)")
    ap.add_argument("--out", default="_tmp_capacity_source_probe.txt")
    args = ap.parse_args()
    if not args.leg:
        print("NO TEETH: pass at least one --leg LABEL=DIR:dx[:fmt]")
        return 2
    lines = []
    for spec in args.leg:
        label, _, rest = spec.partition("=")
        parts = rest.rsplit(":", 2)
        root, dx = Path(parts[0]), float(parts[1])
        fmt = parts[2] if len(parts) > 2 else "ax"
        frames = sorted(root.glob("step_*.npz"))
        if not frames:
            print("NO TEETH: %s has no step_*.npz under %s" % (label, root))
            return 2
        frame = frames[len(frames) // 2] if args.frame == "middle" else root / args.frame
        got = probe_frame(frame, dx, fmt)
        lines.append("%s (%s, dx=%.4g m, %s)" % (label, fmt, dx, frame.name))
        lines.append("  shell cells %d, median T %.1f K" % (got["cells"], got["median_T"]))
        lines.append("  |S_corr| per step: p50 %.3e  p99 %.3e  max %.3e" % (got["p50"], got["p99"], got["max"]))
        lines.append("  p99/p50 = %.3e  -> the term lives in the %s of cells where C drops"
                     % (got["p99"] / max(got["p50"], 1e-300), "surface"))
        lines.append("  as an energy source: net %+.3e W, abs %.3e W (V_solid %.4e m3)"
                     % (got["w_net"], got["w_abs"], got["v_solid"]))
    lines.append("")
    lines.append("reference: measured transport channel 10.910 J/s (ax 1.0 mm, 0-25 s, audit 5.27)")
    text = chr(10).join(lines)
    Path(args.out).write_text(text + chr(10), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())