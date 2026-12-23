"""Distance to the 783 K reference for every arm we have run.

Role:
    One table: X_wood, X_mass, Ts_surface and Ts_center for each leg, next to the OpenFOAM
    reference at the same time, with the signed differences. Keeps the absolute-accuracy
    question mechanical instead of a table typed by hand each round.
Callers:
    Operator. Reference reader: data/reference/park_macro_tga/783K/of3d (mass_yields.csv and
    temperature_probes_1s.csv, produced by docs/audit/tools/regen_refdata.py).
"""
import argparse
import glob
import os
import sys

import numpy as np


def no_teeth(msg):
    print("NO TEETH: " + msg)
    sys.exit(2)


def series(path, time, tol, col=1):
    best = None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#") or s[0].isalpha():
                continue
            parts = s.split(",")
            try:
                t = float(parts[0])
                v = float(parts[col])
            except (ValueError, IndexError):
                continue
            if best is None or abs(t - time) < abs(best[0] - time):
                best = (t, v)
    if best is None or abs(best[0] - time) > tol:
        return None
    return best


def ref_row(directory, time, tol):
    my = os.path.join(directory, "mass_yields.csv")
    pr = os.path.join(directory, "temperature_probes_1s.csv")
    for p in (my, pr):
        if not os.path.exists(p):
            no_teeth("missing " + p)
    out = {}
    for name, col in (("m_total", 1), ("m_wood", 2), ("m_char1", 3), ("m_char", 4)):
        got = series(my, time, tol, col)
        if got is None:
            no_teeth("no %s sample near %.1f s" % (name, time))
        out[name] = got[1]
    start = None
    with open(my, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#") or s[0].isalpha():
                continue
            parts = s.split(",")
            try:
                start = (float(parts[0]), float(parts[1]))
            except (ValueError, IndexError):
                continue
            break
    if start is None:
        no_teeth("no first row in " + my)
    out["X_mass"] = 100.0 * (1.0 - out["m_total"] / start[1])
    got_wood0 = None
    with open(my, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#") or s[0].isalpha():
                continue
            parts = s.split(",")
            got_wood0 = float(parts[2])
            break
    out["X_wood"] = 100.0 * (1.0 - out["m_wood"] / got_wood0)
    for name, col in (("Ts_center", 4), ("Ts_mid", 5), ("Ts_surface", 6)):
        got = series(pr, time, tol, col)
        if got is None:
            no_teeth("no %s sample near %.1f s" % (name, time))
        out[name] = got[1]
    out["t"] = series(pr, time, tol, 0)[0]
    return out


def leg_row(leg, ckpt, time, tol, dx):
    for name in ("wood_S_global_integral.csv", "TS_surface_point.csv", "TS_center_point.csv"):
        if not os.path.exists(os.path.join(leg, name)):
            no_teeth("missing %s in %s" % (name, leg))
    w0 = series(os.path.join(leg, "wood_S_global_integral.csv"), 0.0, 5.0)
    w = series(os.path.join(leg, "wood_S_global_integral.csv"), time, tol)
    surf = series(os.path.join(leg, "TS_surface_point.csv"), time, tol)
    cent = series(os.path.join(leg, "TS_center_point.csv"), time, tol)
    if None in (w0, w, surf, cent):
        no_teeth("leg %s has no sample near t=%.1f s" % (leg, time))
    frames = sorted(p for p in glob.glob(os.path.join(ckpt, "step_*.npz")) if not p.endswith(".tmp.npz"))
    if not frames:
        no_teeth("no frames in " + ckpt)
    mass = []
    for f in frames:
        with np.load(f) as d:
            mass.append((float(d["t"]), float(np.sum(np.asarray(d["rhos"], float))) * dx ** 3))
    mass.sort()
    x_mass = None
    if mass[0][0] <= 1.0:
        x_mass = 100.0 * (1.0 - mass[-1][1] / mass[0][1])
    return {
        "t": w[0],
        "X_wood": 100.0 * (1.0 - w[1] / w0[1]),
        "X_mass": x_mass,
        "Ts_surface": surf[1],
        "Ts_center": cent[1],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True, help="LABEL=SAMPLING_DIR:CKPT_DIR")
    ap.add_argument("--ref", default="data/reference/park_macro_tga/783K/of3d")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    args = ap.parse_args(argv)

    ref = ref_row(args.ref, args.time, max(args.tol, 1.0))
    print("reference %s at t=%.1f s" % (args.ref, ref["t"]))
    print("  X_wood %.3f %%  X_mass %.3f %%  Ts_surface %.3f K  Ts_center %.3f K"
          % (ref["X_wood"], ref["X_mass"], ref["Ts_surface"], ref["Ts_center"]))
    print("")
    print("  %-12s %8s %8s %9s %9s %9s %9s %9s %9s"
          % ("leg", "X_wood", "X_mass", "Ts_surf", "Ts_cent", "dX_wood", "dX_mass", "dTs_srf", "dTs_cnt"))
    for item in args.leg:
        label, _, spec = item.partition("=")
        parts = spec.rsplit(":", 1)
        if len(parts) != 2:
            no_teeth("--leg wants LABEL=SAMPLING_DIR:CKPT_DIR")
        row = leg_row(parts[0], parts[1], args.time, args.tol, args.dx)
        xm = "-" if row["X_mass"] is None else "%8.3f" % row["X_mass"]
        dxm = "-" if row["X_mass"] is None else "%+9.3f" % (row["X_mass"] - ref["X_mass"])
        print("  %-12s %8.3f %s %9.3f %9.3f %+9.3f %s %+9.3f %+9.3f"
              % (label, row["X_wood"], xm, row["Ts_surface"], row["Ts_center"],
                 row["X_wood"] - ref["X_wood"], dxm,
                 row["Ts_surface"] - ref["Ts_surface"], row["Ts_center"] - ref["Ts_center"]))
    print("")
    print("deltas are leg minus reference; X_mass uses each side's own first sample as m0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
