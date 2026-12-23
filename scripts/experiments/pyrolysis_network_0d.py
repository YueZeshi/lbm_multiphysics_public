#!/usr/bin/env python
"""Integrate the lumped pyrolysis network in 0-D inside spherical shells.

Role:
    Reads the solid temperature history and the solid-phase species inventory from a
    leg's checkpoints, bins the pellet into spherical shells of independent 0-D reactors
    (each shell keeps its own measured mean temperature history) and integrates a lumped
    reaction network in each shell.  With the same thermal history the two published
    networks (park6's six reactions, OpenFOAM's three) can be compared without touching
    the solver, which separates "the kinetic set is too temperature steep" from "the
    thermal field is wrong".
Callers:
    Offline diagnosis only; nothing in src/ imports it.  Evidence and readings live in
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (section 5.99).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
R_GAS = 8.314

# name, reactant, product, A [1/s], Ea [J/mol], mass yield of the product
SCHEMES = {
    "park6": [
        ("wood", "tar", 1.08e10, 148000.0, 1.0),
        ("wood", "syngas", 4.38e9, 152700.0, 1.0),
        ("wood", "intermediate", 3.75e6, 111700.0, 1.0),
        ("intermediate", "char", 1.38e10, 161000.0, 1.0),
        ("tar", "char", 1.0e5, 108000.0, 1.0),
        ("tar", "syngas", 4.28e6, 108000.0, 1.0),
    ],
    "of": [
        ("wood", "volatile", 2.0e10, 147989.0, 1.0),
        ("wood", "char1", 2.51e7, 116396.0, 1.0),
        ("char1", "char", 1.38e10, 157966.0, 0.65),
        ("char1", "gas", 1.38e10, 157966.0, 0.35),
    ],
}

SOLID_STATE = {"wood", "intermediate", "char", "char1", "char_inert"}
# park6 keeps tar and syngas as *fluid* species (config chemicalProperties.species), so a
# wood->tar step removes mass from the bed at once and tar->char puts mass back.;
SOLID_PRODUCTS = {"park6": {"wood", "intermediate", "char"},
                  "of": {"wood", "char1", "char"}}


def frame_files(leg):
    files = sorted(glob.glob(os.path.join(leg, "ckpt", "step_*.npz")))
    if not files:
        files = sorted(glob.glob(os.path.join(leg, "step_*.npz")))
    return files


def cell_volumes(fmt, dr, dz, shape):
    if fmt == "ax":
        nx, ny = shape
        r = (np.arange(nx) + 0.5) * dr
        return np.outer(r, np.ones(ny)) * 2.0 * np.pi * dr * dz
    if dr != dz:
        raise SystemExit("3d legs need dx == dy == dz; got dx=%g dz=%g" % (dr, dz))
    return np.full(shape, dr * dz * dz)


def cell_radius(fmt, dr, dz, shape, centre, axes):
    if fmt == "ax":
        nx, ny = shape
        r = (np.arange(nx) + 0.5) * dr
        z = (np.arange(ny) + 0.5) * dz
        rr, zz = np.meshgrid(r, z, indexing="ij")
        return np.sqrt(rr ** 2 + (zz - centre[2]) ** 2)
    nx, ny, nz = shape
    x = (np.arange(nx) + 0.5) * dr
    y = (np.arange(ny) + 0.5) * dr
    z = (np.arange(nz) + 0.5) * dz
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    return np.sqrt((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (zz - centre[2]) ** 2)


def read_leg(leg, fmt, dr, dz, centre):
    files = frame_files(leg)
    if len(files) < 2:
        raise SystemExit("NO TEETH: %s has %d checkpoint frame(s)" % (leg, len(files)))
    out = []
    for path in files:
        z = np.load(path)
        solid = np.asarray(z["solid"], dtype=np.float64)
        ts = V_REF + V_SCALE * np.asarray(z["TS_S"], dtype=np.float64)
        shape = solid.shape
        vol = cell_volumes(fmt, dr, dz, shape)
        rad = cell_radius(fmt, dr, dz, shape, centre, None)
        inv = {}
        for key in z.files:
            if key.startswith("specie_") and key.endswith("_S"):
                inv[key[len("specie_"):-2]] = np.asarray(z[key], dtype=np.float64)
        if not inv:
            raise SystemExit("NO TEETH: %s has no specie_*_S fields" % path)
        out.append({"t": float(np.asarray(z["t"])), "solid": solid, "ts": ts, "vol": vol,
                    "r": rad, "inv": inv})
    return out


def read_temp_csv(path, cols=(1, 2, 3)):
    """Read time in column 0 and the three temperatures in ``cols`` (comments with #)."""
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p for p in line.replace(",", " ").split() if p]
            if len(parts) < 1 + max(cols):
                continue
            rows.append([float(parts[0])] + [float(parts[c]) for c in cols])
    if len(rows) < 2:
        raise SystemExit("NO TEETH: %s has %d usable rows" % (path, len(rows)))
    arr = np.asarray(rows)
    return arr[:, 0], arr[:, 1:4]


def make_temp_profile(times, temps, probe_radii):
    """Quadratic in r through the three probes per time, interpolated in t."""
    coef = np.asarray([np.polyfit(probe_radii, temps[i], 2) for i in range(temps.shape[0])])

    def prof(radius, t):
        a = float(np.interp(t, times, coef[:, 0]))
        b = float(np.interp(t, times, coef[:, 1]))
        c = float(np.interp(t, times, coef[:, 2]))
        return a * radius * radius + b * radius + c

    return prof


def apply_temp_profile(tabs, radii, prof):
    """Replace every shell mean temperature by the profile at the shell centre."""
    centres = 0.5 * (np.asarray(radii[:-1]) + np.asarray(radii[1:]))
    for tab in tabs:
        for s, sh in enumerate(tab["shells"]):
            if sh is not None:
                sh["T"] = prof(float(centres[s]), tab["t"])
    return tabs


def shell_table(frames, radii):
    n_shell = len(radii) - 1
    tabs = []
    for f in frames:
        solid_mask = f["solid"] > 1.0e-6
        idx = np.digitize(f["r"], radii) - 1
        idx = np.clip(idx, 0, n_shell - 1)
        row = []
        for s in range(n_shell):
            sel = (idx == s) & solid_mask
            v = float(np.sum(np.where(sel, f["vol"], 0.0)))
            if v <= 0.0:
                row.append(None)
                continue
            t_mean = float(np.sum(np.where(sel, f["vol"] * f["ts"], 0.0)) / v)
            inv = {k: float(np.sum(np.where(sel, f["vol"] * a, 0.0))) for k, a in f["inv"].items()}
            row.append({"vol": v, "T": t_mean, "inv": inv})
        tabs.append({"t": f["t"], "shells": row})
    return tabs


def integrate(net, t0, t1, T_of_t, state, dt_sub=0.05):
    """Integrate the network with a piecewise-linear temperature history."""
    steps = max(int(round((t1 - t0) / dt_sub)), 1)
    dt = (t1 - t0) / steps
    for step in range(steps):
        t = t0 + (step + 0.5) * dt
        temp = T_of_t(t)
        rate = {}
        for reactant, product, A, Ea, yield_ in net:
            k = A * np.exp(-Ea / (R_GAS * temp))
            r = k * state.get(reactant, 0.0)
            if r <= 0.0:
                continue
            rate[reactant] = rate.get(reactant, 0.0) + r
            rate["_" + product] = rate.get("_" + product, 0.0) + yield_ * r
        for key, value in rate.items():
            if key.startswith("_"):
                name = key[1:]
                state[name] = state.get(name, 0.0) + dt * value
            else:
                state[key] = state.get(key, 0.0) - dt * value
    return state


def run_leg(leg, fmt, dr, dz, centre, radii, scheme, t_end, shells_out, t_scale=1.0,
            temp_prof=None, inv_out=None):
    frames = read_leg(leg, fmt, dr, dz, centre)
    if t_scale != 1.0:
        for f in frames:
            f["ts"] = 305.0 + t_scale * (f["ts"] - 305.0)
    tabs = shell_table(frames, radii)
    if temp_prof is not None:
        tabs = apply_temp_profile(tabs, radii, temp_prof)
    if t_end is None:
        t_end = tabs[-1]["t"]
    net = SCHEMES[scheme]
    names = set()
    for entry in net:
        names.add(entry[0])
        names.add(entry[1])
    solid_names = sorted(name for name in names if name in SOLID_PRODUCTS[scheme])
    tracked = sorted(names)
    wood0_total = 0.0
    wood_end = 0.0
    solid0_total = 0.0
    solid_end = 0.0
    inv0 = {n: 0.0 for n in tracked}
    inv_end = {n: 0.0 for n in tracked}
    for shell_idx in range(len(radii) - 1):
        series = []
        for tab in tabs:
            sh = tab["shells"][shell_idx]
            if sh is not None:
                series.append((tab["t"], sh["T"]))
        if not series:
            continue
        m0 = None
        for tab in tabs:
            sh = tab["shells"][shell_idx]
            if sh is not None:
                m0 = sh["inv"].get("wood", 0.0)
                base = sh["inv"]
                break
        if m0 is None or m0 <= 0.0:
            continue
        t_lo = series[0][0]
        t_hi = min(series[-1][0], t_end)
        state = {n: float(base.get(n, 0.0)) for n in tracked}
        state.setdefault("wood", m0)

        def T_of_t(t, series=series):
            tt = [p[0] for p in series]
            tt = np.asarray(tt)
            vv = np.asarray([p[1] for p in series])
            return float(np.interp(t, tt, vv))

        state = integrate(net, t_lo, t_hi, T_of_t, state)
        wood0_total += m0
        wood_end += state.get("wood", 0.0)
        solid0_total += sum(base.get(n, 0.0) for n in solid_names)
        solid_end += sum(state.get(n, 0.0) for n in solid_names)
        for n in tracked:
            inv0[n] += float(base.get(n, 0.0))
            inv_end[n] += float(state.get(n, 0.0))
        shells_out.append((shell_idx, radii[shell_idx], radii[shell_idx + 1], m0,
                           state.get("wood", 0.0), series[0][1], series[-1][1]))
    x_wood = 1.0 - wood_end / max(wood0_total, 1e-30)
    x_mass = 1.0 - solid_end / max(solid0_total, 1e-30)
    if inv_out is not None:
        # Every species as a percentage of the INITIAL wood inventory: that is the only
        # normalisation that lets the two kinetic sets be compared (they do not share
        # species names, and char/char1/gas are different lumpings of the same carbon).
        inv_out.clear()
        for n in tracked:
            inv_out[n] = (100.0 * inv0[n] / max(wood0_total, 1e-30),
                          100.0 * inv_end[n] / max(wood0_total, 1e-30))
    return x_wood, x_mass, tabs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True,
                    metavar="LABEL=DIR:FMT:DX:DZ", help="repeatable; FMT is ax or 3d")
    ap.add_argument("--scheme", action="append", required=True, choices=sorted(SCHEMES))
    ap.add_argument("--shells", type=int, default=8)
    ap.add_argument("--radius", type=float, default=0.0125)
    ap.add_argument("--centre", default=None, help="x,y,z in metres")
    ap.add_argument("--time", type=float, default=None)
    ap.add_argument("--t-scale", type=float, default=1.0,
                    help="multiply (T - 305 K) by this factor inside every shell")
    ap.add_argument("--temp-csv", default=None,
                    help="drive every shell from this t,centre,mid,surface profile (K)")
    ap.add_argument("--temp-radii", default="0.0004,0.00625,0.0122",
                    help="probe radii of --temp-csv columns 2-4, metres")
    ap.add_argument("--temp-cols", default="1,2,3",
                    help="0-based columns of centre,mid,surface in --temp-csv")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    centre = (0.0265, 0.0265, 0.15)
    if args.centre:
        centre = tuple(float(v) for v in args.centre.split(","))
    radii = np.linspace(0.0, args.radius, args.shells + 1)
    temp_prof = None
    if args.temp_csv:
        probe_r = np.asarray([float(v) for v in args.temp_radii.split(",")])
        if probe_r.size != 3:
            raise SystemExit("--temp-radii needs exactly three radii")
        tcols = tuple(int(v) for v in args.temp_cols.split(","))
        if len(tcols) != 3:
            raise SystemExit("--temp-cols needs exactly three columns")
        times, temps = read_temp_csv(args.temp_csv, tcols)
        temp_prof = make_temp_profile(times, temps, probe_r)
    for spec in args.leg:
        if "=" not in spec:
            raise SystemExit("leg must be LABEL=DIR:FMT:DX:DZ, got %r" % spec)
        label, rest = spec.split("=", 1)
        parts = rest.split(":")
        if len(parts) != 4:
            raise SystemExit("leg must be LABEL=DIR:FMT:DX:DZ, got %r" % spec)
        leg, fmt, dx, dz = parts[0], parts[1], float(parts[2]), float(parts[3])
        if fmt not in ("ax", "3d"):
            raise SystemExit("FMT must be ax or 3d, got %r" % fmt)
        frames = frame_files(leg)
        if len(frames) < 2:
            raise SystemExit("NO TEETH: %s has too few frames" % leg)
        for scheme in args.scheme:
            out = []
            inv = {}
            x_wood, x_mass, tabs = run_leg(leg, fmt, dx, dz, centre, radii, scheme,
                                           args.time, out, args.t_scale,
                                           temp_prof=temp_prof, inv_out=inv)
            print("%-10s %-6s t_end=%7.2f s  X_wood=%7.3f %%  X_mass=%7.3f %%"
                  % (label, scheme, tabs[-1]["t"], 100.0 * x_wood, 100.0 * x_mass))
            parts = []
            for n in sorted(inv, key=lambda k: -inv[k][1]):
                i0, i1 = inv[n]
                if i1 > 1.0e-3 or i0 > 1.0e-3:
                    parts.append("%s %.2f->%.2f" % (n, i0, i1))
            print("    inventory % of initial wood: " + " | ".join(parts))
            if args.verbose:
                for row in out:
                    print("    shell %d [%.1f-%.1f mm] m0=%.4e wood_end=%.4e T %.1f -> %.1f K"
                          % (row[0], 1e3 * row[1], 1e3 * row[2], row[3], row[4], row[5], row[6]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
