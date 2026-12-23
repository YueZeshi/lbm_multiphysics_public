"""Decompose the modelled gas-solid exchange into "delivered" and "saturation loss" (audit 5.55).

Role:
    Explain why the booked exchange (the part of the solid enthalpy rise the solver writes through
    TS_dS) is 11 % smaller in 3D than in ax at the same dx, and test whether the held-back part is
    the analytic saturation factor (1-exp(-a))/a acting on voxelised near-gas cells that carry
    almost no solid capacity. For every gated cell this probe evaluates the same algebra the
    solver does (LBM/common/_thermal_base.py::analytic_exchange_heat) and splits the per-step
    heat into the delivered term q and the unsaturated limit q_lin = dT*h*dt, so
    loss = q_lin - q is exactly what the exponential factor holds back.

Callers:
    scripts/experiments/park6_channel_budget.py (shares the capacity book)
    tests/core/test_exchange_saturation_book.py

Usage:
    python scripts/experiments/exchange_saturation_book.py \
      --leg ax=runs/_axprobe/T783_ax150_eqdepth/ckpt:0.001:ax \
      --leg 3d=runs/park6_six/T783_3d150/ckpt:0.001:3d
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "experiments"))

import park6_channel_budget as cb  # noqa: E402

DT = cb.DT
FLOOR = 1.0e-30
BUCKETS = (
    ("saturated", 0.0, 0.5),
    ("half", 0.5, 0.9),
    ("linear", 0.9, float("inf")),
)


def ratio_of(a):
    """The solver ratio, with its small-a Taylor branch (f32 cancellation safe)."""
    a = np.maximum(a, 1.0e-12)
    small = a <= 1.0e-3
    return np.where(small, 1.0 - 0.5 * a + a * a / 6.0, -np.expm1(-a) / a)


def frame_terms(st, dx):
    """Per-frame exchange split for one checkpoint: scalar sums (W) plus the cell arrays."""
    tf, ts, vol, gate, c_f, c_s = cb.solver_capacities(st, dx)
    h_a = st["TS_exchangeCoef"] * st["TS_exchangeSurface"]
    a = DT * h_a * (1.0 / np.maximum(c_f, FLOOR) + 1.0 / np.maximum(c_s, FLOOR))
    r = ratio_of(a)
    d_t = tf - ts
    q = np.where(gate, d_t * h_a * DT * r, 0.0)
    q_lin = np.where(gate, d_t * h_a * DT, 0.0)
    # exchange_heat carries dt (J/m^3 per STEP); divide by DT to speak watts.
    q_rad = np.where(gate, st["TS_emissivity"] * cb.SIGMA
                     * (st["TS_radiation_surface"] / dx)
                     * (np.power(st["TS_Tambient"], 4.0) - np.power(ts, 4.0)), 0.0)
    q_w = q * vol / DT
    q_lin_w = q_lin * vol / DT
    return {
        "t": st["t"],
        "q": float(q_w.sum()),
        "q_lin": float(q_lin_w.sum()),
        "h_v": float(np.where(gate, h_a * vol, 0.0).sum()),
        "warm_h": float(np.where(gate & (d_t < 0.0), h_a * vol, 0.0).sum()),
        "warm_cells": int((gate & (d_t < 0.0)).sum()),
        "gate_cells": int(gate.sum()),
        "q_abs": float(np.abs(q_w).sum()),
        "rad": float((q_rad * vol).sum()),
        "cell": dict(h_v=np.where(gate, h_a * vol, 0.0), q=q_w, q_lin=q_lin_w,
                     ratio=r, a=a, c_s=c_s),
    }


def integrate(rows):
    """Trapezoid the per-frame scalar keys over the leg."""
    keys = ("q", "q_lin", "h_v", "q_abs", "rad")
    out = {k: 0.0 for k in keys}
    out["span"] = 0.0
    out["frames"] = len(rows)
    if len(rows) < 2:
        out["t0"] = out["t1"] = float("nan")
        return out
    out["t0"], out["t1"] = rows[0]["t"], rows[-1]["t"]
    for lo, hi in zip(rows[:-1], rows[1:]):
        dt = hi["t"] - lo["t"]
        out["span"] += dt
        for k in keys:
            out[k] += 0.5 * (lo[k] + hi[k]) * dt
    return out


def buckets(cell):
    """Share of the exchange capacity, delivered heat and loss, by saturation bucket."""
    out = []
    total = max(float(cell["h_v"].sum()), FLOOR)
    for name, lo, hi in BUCKETS:
        take = (cell["ratio"] > lo) & (cell["ratio"] <= hi)
        out.append(dict(
            name=name,
            cells=int(take.sum()),
            h_share=100.0 * float(cell["h_v"][take].sum()) / total,
            q=float(cell["q"][take].sum()),
            q_lin=float(cell["q_lin"][take].sum()),
            c_s=float(np.median(cell["c_s"][take])) if take.any() else float("nan"),
            a=float(np.median(cell["a"][take])) if take.any() else float("nan"),
        ))
    return out


def split_spec(spec):
    label, sep, rest = spec.partition("=")
    if not sep:
        raise SystemExit("bad --leg %r; expected LABEL=DIR:DX[:FMT]" % spec)
    parts = rest.split(":")
    fmt = "3d"
    if len(parts) > 1 and parts[-1] in ("3d", "3D", "ax"):
        fmt = parts[-1].lower()
        parts = parts[:-1]
    return label, Path(":".join(parts[:-1])), float(parts[-1]), fmt


def frames(root):
    """Raw checkpoint dicts in step order (cb.series would hand back snapshot() dicts)."""
    return [cb.load(f) for f in sorted(root.glob("ckpt/*.npz")) + sorted(root.glob("*.npz"))]


def leg(spec, window=None):
    label, root, dx, _fmt = split_spec(spec)
    snaps = frames(root)
    if window is not None:
        snaps = [s for s in snaps if window[0] <= s["t"] <= window[1]]
    rows = [frame_terms(s, dx) for s in snaps]
    total = integrate(rows)
    total["label"] = label
    total["rows"] = rows
    print("%-3s  %d frames under %s" % (label, len(snaps), root))
    return total


def report(legs):
    lines = ["%-4s %5s %8s %10s %10s %10s %7s" % (
        "leg", "frames", "span [s]", "booked [W]", "limit [W]", "loss [W]", "loss %")]
    for item in legs:
        span = max(item["span"], FLOOR)
        booked, limit = item["q"] / span, item["q_lin"] / span
        loss = limit - booked
        gross = item["q_abs"] / span
        rad = item["rad"] / span
        lines.append("%-4s %5d %8.1f %10.3f %10.3f %10.3f %6.1f%%" % (
            item["label"], item["frames"], item["span"], booked, limit, loss,
            100.0 * loss / max(abs(limit), FLOOR)))
        lines.append("     gross |q| %8.3f W   net/gross %5.1f %%   radiation %8.3f W   ex+rad %8.3f W"
                     % (gross, 100.0 * abs(booked) / max(gross, FLOOR), rad, booked + rad))
        last = item["rows"][-1]
        last_net = last["q"]
        last_gross = last["q_abs"]
        lines.append("     last frame t=%.1f s: net %+8.3f W  gross %8.3f W  net/gross %5.1f %%"
                     "  intensity %7.3f W per h*V"
                     % (last["t"], last_net, last_gross,
                        100.0 * abs(last_net) / max(last_gross, FLOOR),
                        last_gross / max(last["h_v"], FLOOR)))
        lines.append("     last frame t=%.1f s: %d of %d gate cells solid-hotter, carrying %5.1f %% of h*V"
                     % (last["t"], last["warm_cells"], last["gate_cells"],
                        100.0 * last["warm_h"] / max(last["h_v"], FLOOR)))
    if len(legs) == 2:
        ax, td = legs
        booked = (td["q"] / max(td["span"], FLOOR)) / max(ax["q"] / max(ax["span"], FLOOR), FLOOR)
        limit = (td["q_lin"] / max(td["span"], FLOOR)) / max(ax["q_lin"] / max(ax["span"], FLOOR), FLOOR)
        lines.append("3D/ax booked %.3f  limit %.3f  =>  the booked gap is %.0f %% of the saturation gap"
                     % (booked, limit, 100.0 * (1.0 - booked) / max(1.0 - limit, 1e-12)))
    for item in legs:
        if not item["rows"]:
            lines.append("%-4s  (no frames)" % item["label"])
            continue
        lines.append("%-4s  %-10s %7s %10s %9s %11s %12s %9s" % (
            item["label"], "bucket", "cells", "h*V share", "q [W]", "q_lin [W]", "median Cs", "median a"))
        for b in buckets(item["rows"][-1]["cell"]):
            lines.append("%-4s  %-10s %7d %9.2f%% %9.3f %11.3f %12.3g %9.3g" % (
                item["label"], b["name"], b["cells"], b["h_share"], b["q"], b["q_lin"], b["c_s"], b["a"]))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="Split the gas-solid exchange into delivered and saturation loss")
    ap.add_argument("--leg", action="append", default=[], metavar="LABEL=DIR:DX[:FMT]")
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    args = ap.parse_args(argv)
    if not args.leg:
        print("NO TEETH: needs at least one --leg LABEL=DIR:DX[:FMT]")
        return 2
    window = None
    if args.t0 is not None and args.t1 is not None:
        window = (args.t0, args.t1)
    for line in report([leg(spec, window) for spec in args.leg]):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
