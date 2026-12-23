"""Measure how much thermal energy the temperature-form scalar operator invents or destroys on a
REAL park6 solid field (audit 5.49 follow-up, AGENTS L23).

Role:
    Takes one solver checkpoint, rebuilds the solid capacity field C = cp_s*rhos and the solid
    conductivity field k, then advances the same initial temperature with two operators over the
    same stencil, the same face areas, the same cell volumes and the same dt:
      temp - what the solver runs today: T is the moment, per-cell D = k/C, face coefficient =
             harmonic mean of the two cells D (what BGK does), update T += dt*sum(A*flux)/V,
             no capacity in the update;
      fv   - the conservative operator: face coefficient = harmonic mean of k, update
             T += dt*sum(A*flux)/V/C, i.e. enthalpy is what moves.
    Both are adiabatic at the active mask edge (fluxes to inactive cells are dropped), zero flow,
    zero source. The temp scheme cannot conserve sum(C*T) when C varies; the question is how many
    joules per simulated second that costs on the park6 shell, against the measured 26-31 %
    unbooked share (audit 5.46). Cylindrical legs use r-weighted face areas and ring volumes,
    exactly as the ax scalar solver does.

Callers:
    pytest tests/core/test_capacity_drift_real_field.py
    python scripts/experiments/capacity_drift_on_real_field.py --leg ax=DIR:0.001:ax --steps 400
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
DT = 0.0025
CP_SOLID = {"wood": 1800.0, "intermediate": 1054.0, "char": 1054.0, "moisture": 1800.0}
K_SOLID = {"wood": 0.2046, "intermediate": 0.0936, "char": 0.0936, "moisture": 0.2046}
SMALL = 1e-30


def load_leg(spec: str):
    label, _, rest = spec.partition("=")
    path_s, _, left = rest.rpartition(":")
    folder, _, dx_s = path_s.rpartition(":")
    if not folder:
        raise SystemExit(f"bad --leg {spec!r}: want LABEL=DIR:DX[:FMT]")
    dx = float(dx_s)
    fmt = left or "3d"
    d = dict(np.load(folder, allow_pickle=False))
    ts_s = np.asarray(d["TS_S"], dtype=np.float64)
    solid = np.asarray(d["solid"], dtype=np.float64)
    rhos = np.asarray(d["rhos"], dtype=np.float64)
    mass = {}
    for name in CP_SOLID:
        key = f"specie_{name}_S"
        if key in d:
            mass[name] = np.asarray(d[key], dtype=np.float64)
    total = np.zeros_like(solid)
    cp = np.zeros_like(solid)
    kk = np.zeros_like(solid)
    for name, arr in mass.items():
        total += arr
        cp += arr * CP_SOLID[name]
        kk += arr * K_SOLID[name]
    safe = np.maximum(total, SMALL)
    return {
        "label": label,
        "dx": dx,
        "fmt": fmt,
        "t": float(np.asarray(d["t"]).ravel()[0]),
        "temp": V_REF + V_SCALE * ts_s,
        "cap": (cp / safe) * np.maximum(rhos, 0.0),
        "k": kk / safe,
        "active": solid > 0.0,
    }


def geometry(leg, temp):
    """Return (volume, [area_x, area_y, area_z]) broadcast to the padded field shape."""
    dx = leg["dx"]
    shape = temp.shape
    if leg["fmt"] == "ax":
        nr = shape[0]
        r_c = (np.arange(nr) + 0.5) * dx
        r_f = np.arange(nr + 1) * dx
        ring = (2.0 * np.pi * r_c * dx * dx)[:, None, None]
        vol = np.broadcast_to(ring, shape).copy()
        a_r = np.broadcast_to((2.0 * np.pi * r_f * dx)[:, None, None], (nr + 1, 1, shape[2]))
        a_z = np.broadcast_to((2.0 * np.pi * r_c * dx)[:, None, None], (nr, 1, shape[2] + 1))
        return vol, [np.ascontiguousarray(a_r), np.zeros((1, 1, 1)), np.ascontiguousarray(a_z)]
    vol = np.full(shape, dx ** 3)
    areas = [np.full((shape[0] + 1, shape[1], shape[2]), dx * dx),
             np.full((shape[0], shape[1] + 1, shape[2]), dx * dx),
             np.full((shape[0], shape[1], shape[2] + 1), dx * dx)]
    return vol, areas


def pad(leg):
    temp = leg["temp"]
    if temp.ndim == 2:
        temp = temp[:, None, :]
        leg = dict(leg, temp=temp, cap=leg["cap"][:, None, :], k=leg["k"][:, None, :],
                   active=leg["active"][:, None, :])
    return leg, temp


def rate_of(leg, temp, mode):
    dx = leg["dx"]
    vol, areas = geometry(leg, temp)
    cap = leg["cap"]
    cond = leg["k"]
    active = leg["active"]
    rate = np.zeros_like(temp)
    drift_rate = 0.0
    drift_big = 0.0
    for axis in range(3):
        n = temp.shape[axis]
        if n < 2:
            continue
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(None, -1)
        hi[axis] = slice(1, None)
        lo = tuple(lo)
        hi = tuple(hi)
        fs = [slice(None)] * 3
        fs[axis] = slice(1, -1)
        area = areas[axis][tuple(fs)]
        both = active[lo] & active[hi]
        gap = np.where(both, temp[hi] - temp[lo], 0.0)
        if mode == "fv":
            kl = cond[lo]
            kh = cond[hi]
            coef = 2.0 * kl * kh / np.maximum(kl + kh, SMALL)
            flux = np.where(both, coef * gap / dx, 0.0)
            rate[lo] += area * flux / vol[lo] / np.maximum(cap[lo], SMALL)
            rate[hi] -= area * flux / vol[hi] / np.maximum(cap[hi], SMALL)
        else:
            dl = cond[lo] / np.maximum(cap[lo], SMALL)
            dh = cond[hi] / np.maximum(cap[hi], SMALL)
            coef = 2.0 * dl * dh / np.maximum(dl + dh, SMALL)
            flux = np.where(both, coef * gap / dx, 0.0)
            rate[lo] += area * flux / vol[lo]
            rate[hi] -= area * flux / vol[hi]
            # Exact energy bookkeeping of the temperature form: a face moves T, so it moves
            # C_i*T on one side and C_j*T on the other; the mismatch is (C_i - C_j)*A*flux.
            pair = np.where(both, area * flux * (cap[lo] - cap[hi]), 0.0)
            drift_rate += float(pair.sum())
            big = np.where(both, np.maximum(cap[lo], cap[hi]) /
                           np.maximum(np.minimum(cap[lo], cap[hi]), SMALL), 1.0)
            drift_big += float(np.where(big > 2.0, pair, 0.0).sum())
    return rate, drift_rate, drift_big


def energy(leg, temp):
    vol, _ = geometry(leg, temp)
    return float((leg["cap"] * (temp - V_REF) * vol * np.where(leg["active"], 1.0, 0.0)).sum())


def substeps_needed(leg, dt=DT):
    """Explicit stability count for the conservative arm: dt*6*max(k/C)/dx^2 must stay below 1."""
    act = leg["active"]
    if not act.any():
        return 1
    dmax = float((leg["k"][act] / np.maximum(leg["cap"][act], SMALL)).max())
    stab = 6.0 * dmax * dt / (leg["dx"] ** 2)
    return max(1, int(np.ceil(stab * 1.1)))


def probe(leg, steps, dt=DT):
    leg, _ = pad(leg)
    e0 = energy(leg, leg["temp"])
    out = {"label": leg["label"], "dx": leg["dx"], "fmt": leg["fmt"], "t": leg["t"],
           "cells": int(leg["active"].sum()), "e0": e0, "dt": dt, "steps": steps,
           "cap_min": float(leg["cap"][leg["active"]].min()),
           "cap_max": float(leg["cap"][leg["active"]].max())}
    temps = {}
    out["substeps"] = substeps_needed(leg, dt)
    for mode in ("temp", "fv"):
        temp = leg["temp"].copy()
        drift_rate = 0.0
        drift_big = 0.0
        ident_total = 0.0
        n_sub = 1 if mode == "temp" else out["substeps"]
        h = dt / n_sub
        for _ in range(steps):
            for _ in range(n_sub):
                rate, faces_rate, faces_big = rate_of(leg, temp, mode)
                drift_rate = faces_rate
                drift_big = faces_big
                ident_total += h * faces_rate
                temp = temp + h * rate
        temps[mode] = temp
        e1 = energy(leg, temp)
        out[mode] = {"e1": e1, "drift": e1 - e0,
                     "pct": 100.0 * (e1 - e0) / e0 if e0 else 0.0,
                     "t_min": float(temp[leg["active"]].min()),
                     "t_max": float(temp[leg["active"]].max()),
                     "face_rate": drift_rate,
                     "face_big": drift_big,
                     "ident_total": ident_total}
    diff = np.abs(temps["temp"] - temps["fv"])
    out["dv"] = {"max": float(diff[leg["active"]].max()),
                 "mean": float(diff[leg["active"]].mean())}
    return out


def format_row(row):
    secs = row["steps"] * row["dt"]
    lines = [f"leg {row['label']} fmt={row['fmt']} dx={row['dx']:.4g} t={row['t']:.3f} "
             f"cells={row['cells']} E0={row['e0']:.6e} J over {secs:.3f} s "
             f"cap=[{row['cap_min']:.4e}, {row['cap_max']:.4e}] J/(m3 K) "
             f"substeps={row['substeps']}"]
    for mode in ("temp", "fv"):
        m = row[mode]
        lines.append(f"  {mode:4s} drift={m['drift']:+.6e} J ({m['pct']:+.4f} % of E0) "
                     f"T=[{m['t_min']:.2f}, {m['t_max']:.2f}] K")
    m = row["temp"]
    secs = row["steps"] * row["dt"]
    rate = m["drift"] / secs
    rel = abs(m["ident_total"] - m["drift"]) / max(abs(m["drift"]), 1e-12)
    lines.append(f"  temp drift rate={rate:+.4f} J/s; per-step face identity summed={m['ident_total']:+.6e} J "
                 f"(rel dev {rel:.2e})")
    if rate:
        share = 100.0 * m["face_big"] / m["face_rate"] if m["face_rate"] else 0.0
        lines.append(f"  faces with a >2x capacity ratio carry {share:.1f} % of it")
    lines.append(f"  |temp-fv| max={row['dv']['max']:.4f} K mean={row['dv']['mean']:.4f} K")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", default=[], help="LABEL=DIR:DX[:FMT]")
    ap.add_argument("--steps", type=int, default=400)
    args = ap.parse_args(argv)
    if not args.leg:
        print("NO TEETH: needs at least one --leg LABEL=DIR:DX[:FMT]")
        return 2
    for spec in args.leg:
        print(format_row(probe(load_leg(spec), args.steps)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
