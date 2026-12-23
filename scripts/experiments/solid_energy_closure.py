"""Integrated solid-phase energy closure for a faceFlux leg.

Role:
    Compare the solid-side enthalpy change of a parked leg against the two
    volumetric sources the solver actually applies on the solid (band
    radiation and damped gas/solid exchange), plus the enthalpy that leaves
    with the mass the chemistry removes.  Per-frame shell budgets cannot do
    this: with chemistry the capacity itself shrinks, so

        dH/dt = integral(q) dt + integral(T dcap) dt

    and a budget that forgets the second term reads the mass loss as a
    negative source (audit 5.117).  Reported per leg: dH, int rad, int ex,
    the mass term and the residual dH - int rad - int ex - mass.

Callers:
    scripts/experiments/solid_shell_budget.py  (per-shell variant; needs a
        no-chemistry window or an explicit mass term)
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.117
"""

import argparse
import glob
import sys

import numpy as np

REF = 250.0
SCALE = 2050.0
SIGMA = 5.670374419e-8
CP_SPECIES = {"wood": 1800.0, "intermediate": 1054.0, "char": 1054.0}
CP_FLUID = 1139.0
P0 = 101325.0
RS = 296.8


def no_teeth(message):
    print("NO TEETH: " + message)
    raise SystemExit(2)


def frames(directory):
    return [p for p in sorted(glob.glob(directory + "/step_*.npz")) if not p.endswith(".tmp.npz")]


def volumes(shape, fmt, dx):
    if fmt == "3d":
        return np.full(shape, dx ** 3)
    nr, nz = shape
    r = (np.arange(nr) + 0.5) * dx
    return (2.0 * np.pi * r * dx * dx)[:, None] * np.ones((1, nz))


def load(path):
    z = np.load(path)
    out = {
        "t": float(z["t"]),
        "T": REF + SCALE * np.asarray(z["TS_S"], np.float64),
        "Tf": REF + SCALE * np.asarray(z["TF_S"], np.float64),
        "s": np.asarray(z["solid"], np.float64),
        "rad": np.asarray(z["TS_radiation_surface"], np.float64),
        "coef": np.asarray(z["TS_exchangeCoef"], np.float64),
        "surf": np.asarray(z["TS_exchangeSurface"], np.float64),
    }
    cap = np.zeros_like(out["s"])
    for name, cp in CP_SPECIES.items():
        key = "specie_" + name + "_S"
        if key in z.files:
            cap = cap + cp * np.asarray(z[key], np.float64)
    out["cap"] = cap
    return out


def damping(a, dt):
    cf = CP_FLUID * P0 / (RS * np.maximum(a["Tf"], 1.0))
    h = a["coef"] * a["surf"]
    arg = dt * h * (1.0 / cf + 1.0 / np.maximum(a["cap"], 1e-6))
    small = 1.0 - 0.5 * arg
    big = (1.0 - np.exp(-np.minimum(arg, 60.0))) / np.maximum(arg, 1e-12)
    return np.where(arg > 1e-3, big, small)


def quartic(T, tamb):
    return -(T - tamb) * (T + tamb) * (T * T + tamb * tamb)


def sources(a, m, v, dx, tamb, eps, dt):
    p = eps * SIGMA * (a["rad"] / dx) * quartic(a["T"], tamb)
    e = a["coef"] * a["surf"] * (a["Tf"] - a["T"]) * damping(a, dt)
    return float((p * v)[m].sum()), float((e * v)[m].sum())


def report(tag, directory, fmt, dx, dt, tamb, eps, verbose, t_min=None, t_max=None):
    paths = frames(directory)
    if len(paths) < 2:
        no_teeth(tag + " has " + str(len(paths)) + " frame(s) under " + directory)
    data = [load(p) for p in paths]
    if t_min is not None:
        data = [a for a in data if a["t"] >= t_min - 1e-9]
    if t_max is not None:
        data = [a for a in data if a["t"] <= t_max + 1e-9]
    if len(data) < 2:
        no_teeth(tag + " has " + str(len(data)) + " frame(s) inside the requested window")
    paths = paths[:len(data)]
    m = data[-1]["s"] > 0
    if not m.any():
        no_teeth(tag + " has no solid cell in the last frame")
    v = volumes(data[-1]["s"].shape, fmt, dx)
    t = np.array([a["t"] for a in data])
    h = np.array([float((a["cap"] * a["T"] * v)[m].sum()) for a in data])
    src = [sources(a, m, v, dx, tamb, eps, dt) for a in data]
    rad = np.array([s[0] for s in src])
    ex = np.array([s[1] for s in src])
    rows = []
    mass = 0.0
    for k in range(len(data) - 1):
        span = max(t[k + 1] - t[k], 1e-12)
        dh = h[k + 1] - h[k]
        q = 0.5 * (rad[k] + rad[k + 1] + ex[k] + ex[k + 1]) * span
        dcap = data[k + 1]["cap"] - data[k]["cap"]
        tmid = 0.5 * (data[k + 1]["T"] + data[k]["T"])
        term = float((dcap * tmid * v)[m].sum())
        mass += term
        rows.append((t[k], t[k + 1], dh, q, term, dh - q - term, 0.5 * (rad[k] + rad[k + 1]), 0.5 * (ex[k] + ex[k + 1])))
    dh = h[-1] - h[0]
    iq = sum(r[3] for r in rows)
    irad = sum(r[6] * (r[1] - r[0]) for r in rows)
    iex = sum(r[7] * (r[1] - r[0]) for r in rows)
    res = dh - iq - mass
    print("== %s  %s  %s dx=%.5g dt=%.5g Tamb=%.1f" % (tag, directory, fmt, dx, dt, tamb))
    print("   frames %d   t %.3f -> %.3f s   solid cells %d" % (len(paths), t[0], t[-1], int(m.sum())))
    print("   dH        %+11.3f J" % dh)
    print("   int rad   %+11.3f J   (%.3f -> %.3f W)" % (irad, rad[0], rad[-1]))
    print("   int ex    %+11.3f J   (%.3f -> %.3f W, damped)" % (iex, ex[0], ex[-1]))
    print("   mass term %+11.3f J" % mass)
    print("   residual  %+11.3f J   (%.2f %% of int rad+ex)" % (res, 100.0 * res / iq if abs(iq) > 0 else float("nan")))
    if verbose:
        print("   %8s %8s %12s %12s %12s %12s" % ("t0", "t1", "dH[J]", "int q[J]", "mass[J]", "res[J]"))
        for r in rows:
            print("   %8.3f %8.3f %+12.3f %+12.3f %+12.3f %+12.3f" % r[:6])
    return res


def parse_leg(text):
    if "=" not in text:
        no_teeth("--leg expects TAG=DIR:FMT:DX:DT:TAMB, got " + repr(text))
    tag, rest = text.split("=", 1)
    parts = rest.split(":")
    if len(parts) != 5:
        no_teeth("--leg expects TAG=DIR:FMT:DX:DT:TAMB, got " + repr(text))
    directory, fmt, dx, dt, tamb = parts
    if fmt not in ("3d", "ax"):
        no_teeth("--leg FMT must be 3d or ax, got " + repr(fmt))
    return tag, directory, fmt, float(dx), float(dt), float(tamb)


def main(argv=None):
    ap = argparse.ArgumentParser(description="integrated solid-phase energy closure")
    ap.add_argument("--leg", action="append", required=True, help="TAG=DIR:FMT:DX:DT:TAMB")
    ap.add_argument("--eps", type=float, default=1.0, help="surface emissivity (0 turns radiation off)")
    ap.add_argument("--verbose", action="store_true", help="print the per-interval table")
    ap.add_argument("--t-min", type=float, default=None, help="drop frames before this time [s]")
    ap.add_argument("--t-max", type=float, default=None, help="drop frames after this time [s]")
    args = ap.parse_args(argv)
    for text in args.leg:
        tag, directory, fmt, dx, dt, tamb = parse_leg(text)
        report(tag, directory, fmt, dx, dt, tamb, args.eps, args.verbose, args.t_min, args.t_max)
    return 0


if __name__ == "__main__":
    sys.exit(main())
