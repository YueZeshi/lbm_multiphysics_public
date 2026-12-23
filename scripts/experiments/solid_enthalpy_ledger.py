"""Solid enthalpy ledger: the sources the solver writes vs the temperature it moves.

Role:
    Closes OI-14 from a second, independent direction.  park6_channel_budget.py --windows
    splits the frame-to-frame solid enthalpy change into a source part (exchange +
    radiation, recomputed from the closed forms) and a residual.  This script instead reads
    the source field the solver itself wrote (TS_dS, in affine S units per STEP) and asks
    how much of the observed dT it explains:

        dE      = sum cp_s rhos dT V            (what the solid actually gained)
        booked  = sum cp_s rhos (dS v_scale) V  (what the source field says it gained)
        gap     = dE - booked                   (flux through the shared scalar lattice)

    Two independent books agreeing means the residual is not an artifact of either
    capacity split: it is enthalpy that crosses the gas/solid interface inside the scalar
    streaming, which never appears in any body source.
Callers:
    tests/core/test_solid_enthalpy_ledger.py (the gate).
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.41 (the readings).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "experiments"))
import park6_channel_budget as cb  # noqa: E402
import park6_interface_area as pai  # noqa: E402

DT = 0.0025
V_SCALE = 2050.0
RHOS_FLOOR = 1.0
CAP_FLOOR = 1.0


def load(path, dx):
    """Curated snapshot plus the raw source field (cb.load drops TS_dS)."""
    snap = cb.load(path)
    snap["TS_dS"] = np.load(path)["TS_dS"]
    tf, ts, v, _, c_f, c_s = cb.solver_capacities(snap, dx)
    snap["_c_f"] = c_f
    snap["_tf"] = tf
    snap["_ts"] = ts
    snap["_v"] = v
    snap["_c_s"] = c_s
    snap["_t"] = float(np.asarray(snap["t"]).ravel()[0])
    return snap


def window(a, b, dt=DT, v_scale=V_SCALE):
    """Enthalpy gained vs enthalpy the source field explains, over one frame pair.

    dE is STATE based: sum c_s(T-305) at b minus the same at a.  Booking it as
    c_s(a)*dT -- what this function used to do -- over-counts a burning particle,
    because the capacity itself drains as wood becomes char and mass leaves the cell:
    at 879 K that read dE 65 % high on ax and 111 % high on 3D against the state book
    (audit 5.57).  The drained part is reported separately so the pieces still sum:
        dE = d_kin + d_cap,   d_kin = sum c_s(a) dT V,
        d_cap = sum (c_s(b) - c_s(a)) (T_b - 305) V.
    """
    steps = (b["_t"] - a["_t"]) / dt
    rhos_a = np.asarray(a["rhos"], np.float64)
    rhos_b = np.asarray(b["rhos"], np.float64)
    gate = (
        (rhos_a > RHOS_FLOOR)
        & (rhos_b > RHOS_FLOOR)
        & (a["_c_s"] > CAP_FLOOR)
        & (b["_c_s"] > CAP_FLOOR)
    )
    dT = b["_ts"] - a["_ts"]
    dS = 0.5 * (np.asarray(a["TS_dS"], np.float64) + np.asarray(b["TS_dS"], np.float64))
    dS = dS * steps * v_scale
    ca, cbb, vol = a["_c_s"], b["_c_s"], a["_v"]
    e_a = float((ca[gate] * (a["_ts"][gate] - 305.0) * vol[gate]).sum())
    e_b = float((cbb[gate] * (b["_ts"][gate] - 305.0) * vol[gate]).sum())
    d_e = e_b - e_a
    d_kin = float((ca[gate] * dT[gate] * vol[gate]).sum())
    booked = float((ca[gate] * dS[gate] * vol[gate]).sum())
    return {
        "t0": a["_t"],
        "t1": b["_t"],
        "steps": steps,
        "cells": int(gate.sum()),
        "dE": d_e,
        "d_kin": d_kin,
        "d_cap": d_e - d_kin,
        "booked": booked,
        "gap": d_e - booked,
        "share": 100.0 * (d_e - booked) / max(abs(d_e), 1e-30),
    }


def face_drop(a, dx, fmt):
    """Area-weighted mean (T_gas - T_solid) over gate/gas faces, plus that area."""
    solid = np.asarray(a["solid"], np.float64)
    ts, tf = a["_ts"], a["_tf"]
    floor = pai.FLOOR
    w_sum = 0.0
    dt_sum = 0.0
    n_face = 0
    if fmt == "3d":
        specs = [(axis, np.full(1, dx * dx)) for axis in range(3)]
    else:
        nr, nz = solid.shape
        r_face = (np.arange(1, nr) * dx)[:, None]
        rad = 2.0 * np.pi * r_face * dx
        r_c = ((np.arange(nr) + 0.5) * dx)[:, None]
        axial = 2.0 * np.pi * r_c * dx
        specs = []
        if nr > 1:
            specs.append((0, rad))
        if nz > 1:
            specs.append((1, axial))
    for axis, w in specs:
        n = solid.shape[axis]
        sa = np.take(solid, range(n - 1), axis=axis)
        sb = np.take(solid, range(1, n), axis=axis)
        ta = np.take(ts, range(n - 1), axis=axis)
        tb = np.take(ts, range(1, n), axis=axis)
        fa = np.take(tf, range(n - 1), axis=axis)
        fb = np.take(tf, range(1, n), axis=axis)
        gate_a = (sa > floor) & (sa < 1.0 - floor)
        gate_b = (sb > floor) & (sb < 1.0 - floor)
        pairs = ((gate_a & (sb <= floor), fb - ta), (gate_b & (sa <= floor), fa - tb))
        for hit, drop in pairs:
            if not hit.any():
                continue
            ww = np.broadcast_to(w, hit.shape)[hit]
            w_sum += float(ww.sum())
            dt_sum += float((ww * drop[hit]).sum())
            n_face += int(hit.sum())
    mean_dt = dt_sum / w_sum if w_sum > 0.0 else float("nan")
    return {"area": w_sum, "mean_dt": mean_dt, "faces": n_face}


def flux_rate(a, dx, fmt, k_solid):
    """Gas-to-solid heat rate implied by solid conduction across the interface [W]."""
    got = face_drop(a, dx, fmt)
    got["rate"] = k_solid * got["mean_dt"] / dx * got["area"]
    return got

def near_solid_mask(solid, floor=None):
    """Gas cells that touch at least one gate cell (0 < solid < 1)."""
    floor = pai.FLOOR if floor is None else floor
    gate = (solid > floor) & (solid < 1.0 - floor)
    near = np.zeros_like(gate)
    for axis in range(gate.ndim):
        n = gate.shape[axis]
        grow = np.zeros_like(gate)
        grow |= np.roll(gate, 1, axis=axis)
        grow |= np.roll(gate, -1, axis=axis)
        if n > 0:
            sl = [slice(None)] * gate.ndim
            sl[axis] = 0
            grow[tuple(sl)] = gate[tuple(sl)] | (gate.take(1, axis=axis) if n > 1 else gate.take(0, axis=axis))
            sl[axis] = n - 1
            grow[tuple(sl)] = gate[tuple(sl)] | (gate.take(n - 2, axis=axis) if n > 1 else gate.take(n - 1, axis=axis))
        near |= grow
    return (solid <= floor) & near


def gas_side(a, b, dx, dt=DT):
    """Enthalpy change of the gas cells that touch the particle, over one frame pair."""
    solid = np.asarray(a["solid"], np.float64)
    layer = near_solid_mask(solid) & near_solid_mask(np.asarray(b["solid"], np.float64))
    c_f = a["_c_f"]
    vol = a["_v"]
    d_t = b["_tf"] - a["_tf"]
    gate = layer & (c_f > CAP_FLOOR)
    d_e = float((c_f[gate] * d_t[gate] * vol[gate]).sum())
    return {"cells": int(gate.sum()), "dE": d_e}

def contact_area(snaps, dx, fmt):
    """Gas/solid contact area of the first frame, same algebra as park6_interface_area."""
    return pai.contact_area(np.asarray(snaps[0]["solid"], np.float64), dx, fmt)


def per_area(rows, area):
    """Turn the three totals into J/m2 of interface (area must be > 0)."""
    if area <= 0.0:
        raise ValueError("contact area must be positive, got %r" % (area,))
    total_e = sum(r["dE"] for r in rows)
    total_b = sum(r["booked"] for r in rows)
    return {"dE": total_e / area, "booked": total_b / area,
            "gap": (total_e - total_b) / area, "area": area}


def frames(root, dx):
    out = [load(p, dx) for p in sorted(Path(root).glob("step_*.npz"))]
    out.sort(key=lambda s: s["_t"])
    return out


def report(root, dx, dt=DT, v_scale=V_SCALE):
    snaps = frames(root, dx)
    return [window(a, b, dt, v_scale) for a, b in zip(snaps[:-1], snaps[1:])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", default=[], metavar="LABEL=DIR:dx[:v_scale]")
    ap.add_argument("--dt", type=float, default=DT)
    ap.add_argument("--contact", action="append", default=[], metavar="LABEL:fmt")
    ap.add_argument("--flux", type=float, default=None, metavar="K_SOLID")
    ap.add_argument("--gas-side", action="store_true")
    ap.add_argument("--until", type=float, default=None,
                    metavar="SECONDS", help="drop frames past this time, so a 300 s"
                    " leg can be trimmed to the window its twin ran on")
    args = ap.parse_args(argv)
    if not args.leg:
        print("NO TEETH: give at least one --leg LABEL=DIR:dx[:v_scale]")
        return 2
    fmts = {}
    for spec in args.contact:
        label, _, fmt = spec.partition(":")
        fmts[label] = fmt
    for item in args.leg:
        label, _, spec = item.partition("=")
        parts = spec.rsplit(":", 2)
        root, dx = parts[0], float(parts[1])
        v_scale = float(parts[2]) if len(parts) > 2 else V_SCALE
        snaps = frames(root, dx)
        if args.until is not None:
            snaps = [st for st in snaps if st["_t"] <= args.until + 1e-9]
        rows = [window(a, b, args.dt, v_scale) for a, b in zip(snaps[:-1], snaps[1:])]
        if not rows:
            print("%s: no frames in %s" % (label, root))
            continue
        print("== %s  dx=%.4g m  v_scale=%.1f" % (label, dx, v_scale))
        for row, (fa, fb) in zip(rows, zip(snaps[:-1], snaps[1:])):
            print("  %5.2f->%5.2f s  dE=%+9.4f  kin=%+9.4f  cap=%+9.4f  booked=%+9.4f"
                  "  gap=%+9.4f (%+6.2f%%)  cells=%d"
                  % (row["t0"], row["t1"], row["dE"], row["d_kin"], row["d_cap"],
                     row["booked"], row["gap"], row["share"], row["cells"]))
            if args.flux is not None:
                got = flux_rate(fa, dx, fmts.get(label, "3d"), args.flux)
                est = got["rate"] * (row["t1"] - row["t0"])
                print("           flux k=%.4g  dT=%+7.3f K  A=%.4e m2  rate=%+8.3f W  E=%+8.3f J  (gap %+8.3f J)"
                      % (args.flux, got["mean_dt"], got["area"], got["rate"], est, row["gap"]))
            if args.gas_side:
                gs = gas_side(fa, fb, dx, args.dt)
                print("           gas layer: dE=%+9.3f J  cells=%d  (solid gap %+9.3f J, sum %+9.3f J)"
                      % (gs["dE"], gs["cells"], row["gap"], row["gap"] + gs["dE"]))
        if label in fmts:
            area = contact_area(frames(root, dx), dx, fmts[label])
            scaled = per_area(rows, area)
            print("  per area [J/m2]: dE=%+.4e booked=%+.4e gap=%+.4e area=%.4e m2"
                  % (scaled["dE"], scaled["booked"], scaled["gap"], scaled["area"]))
        total_e = sum(r["dE"] for r in rows)
        total_b = sum(r["booked"] for r in rows)
        total_cap = sum(r["d_cap"] for r in rows)
        print("  total dE=%+.4f booked=%+.4f gap=%+.4f (%+.2f%%)  cap=%+.4f (%.1f %% of dE)"
              % (total_e, total_b, total_e - total_b, 100.0 * (total_e - total_b) / max(abs(total_e), 1e-30),
                 total_cap, 100.0 * total_cap / max(abs(total_e), 1e-30)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
