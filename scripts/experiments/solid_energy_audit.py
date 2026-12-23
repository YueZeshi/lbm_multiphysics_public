"""Role: energy audit of a solid-conduction leg from its checkpoint frames.

Callers: `scripts/experiments/` only (an operator runs it by hand); the audit
`docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md` section 5.145 owns the
reading.

For every checkpoint frame it prints the stored solid sensible enthalpy
`E = sum(cp * rhos * (Ts - 305) * dx^3)` (capacity `cp*rhos`, `rhos` already the
bed density), the solid mass `m_s = sum(rhos * dx^3)`, the volume-weighted mean
solid temperature and `C_tot = sum(cp * rhos * dx^3)`.  Between consecutive
frames it then prints

    dE/dt                      stored enthalpy rate                     [W]
    -dm/dt * cp * (T_bar-305)  enthalpy carried out by the mass that left  [W]
    dE/dt + that term          rate the operator actually had to supply   [W]

The last column matters as soon as chemistry runs: pyrolysis removes solid mass
at the local temperature, so `E` drops for a reason that is not a heat flux.
With `--rad-closure off` it also prints the band source the E = 0 closure gives,
`sigma * Tamb^4 * sum(rad_surface * dx^2)`.  The band gain is already inside
`rad_surface` (its sum times `dx^2` is the dose-carrying area, 1.184e-03 m^2 for
the analytic park6 book), so no gain factor belongs here; unlike the T^4
subtracting book this number does not fall as the surface heats up.

Exit codes: 0 ok, 2 NO TEETH (no frames, no `rhos` field, fewer than two frames
for the rate columns).
"""

import argparse
import os
import sys

import numpy as np

CP_SOLID = 1800.0
RHO_MATRIX = 1050.0
V_REF = 250.0
V_SCALE = 2050.0
SIGMA = 5.670374419e-8


def no_teeth(msg):
    print("NO TEETH: " + msg)
    raise SystemExit(2)


def frames(ckpt_dir):
    if not os.path.isdir(ckpt_dir):
        no_teeth("missing checkpoint directory " + ckpt_dir)
    out = [p for p in sorted(os.listdir(ckpt_dir))
           if p.startswith("step_") and p.endswith(".npz")]
    if not out:
        no_teeth("no step_*.npz frames in " + ckpt_dir)
    return [os.path.join(ckpt_dir, p) for p in out]


def frame(path):
    with np.load(path, allow_pickle=True) as z:
        t = float(np.asarray(z["t"]).reshape(-1)[0])
        ts = V_REF + V_SCALE * np.asarray(z["TS_S"], dtype=float)
        sol = np.asarray(z["solid"], dtype=float)
        if "rhos" in z.files:
            rho_s = np.asarray(z["rhos"], dtype=float)
        else:
            rho_s = RHO_MATRIX * sol
        rad = (np.asarray(z["TS_radiation_surface"], dtype=float).sum()
               if "TS_radiation_surface" in z.files else 0.0)
    return t, ts, sol, rho_s, rad


def stats(path, dx):
    t, ts, sol, rho_s, rad = frame(path)
    vol = dx ** 3
    cap = CP_SOLID * rho_s
    m_s = float((rho_s * vol).sum())
    c_tot = float((cap * vol).sum())
    e = float((cap * (ts - 305.0) * vol).sum())
    w = float((cap * vol).sum())
    t_bar = float((cap * ts * vol).sum() / w) if w > 0 else float("nan")
    return {"t": t, "m_s": m_s, "C_tot": c_tot, "E": e, "T_bar": t_bar,
            "rad": rad, "file": os.path.basename(path)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR, DIR holds step_*.npz frames")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--rad-closure", default=None, choices=("off",),
                    help="print the band source of the E = 0 closure (no T^4 term)")
    ap.add_argument("--tamb", type=float, default=783.0)
    ap.add_argument("--csv", default=None,
                    help="write the per-window table here (label appended when --leg repeats)")
    ap.add_argument("--nonrad-pin", type=float, default=None,
                    help="subtract this constant radiative input [W] to get the non-radiative term and its integral")
    args = ap.parse_args(argv)

    multi = len(args.leg) > 1
    for item in args.leg:
        table = []
        label, _, directory = item.partition("=")
        if not directory:
            no_teeth("--leg wants LABEL=DIR")
        rows = [stats(p, args.dx) for p in frames(directory)]
        print("LEG %s  %s  frames=%d" % (label, directory, len(rows)))
        print("  %-18s %8s %11s %11s %11s %9s %8s"
              % ("frame", "t [s]", "m_s [kg]", "C_tot [J/K]", "E [J]",
                 "T_bar [K]", "rad [m2]"))
        for r in rows:
            print("  %-18s %8.3f %11.6e %11.4f %11.3f %9.3f %8.4e"
                  % (r["file"], r["t"], r["m_s"], r["C_tot"], r["E"],
                     r["T_bar"], r["rad"]))
        if len(rows) >= 2:
            print("  %-18s %8s %11s %11s %11s %11s %11s %11s"
                  % ("interval", "dt [s]", "dE/dt [W]", "carried [W]",
                     "supplied [W]", "dm/dt [kg/s]", "P_rad [W]", "non-rad [W]"))
            for a, b in zip(rows, rows[1:]):
                dt = b["t"] - a["t"]
                if dt <= 0:
                    continue
                de = (b["E"] - a["E"]) / dt
                dm = (b["m_s"] - a["m_s"]) / dt
                carried = -dm * CP_SOLID * (0.5 * (a["T_bar"] + b["T_bar"]) - 305.0)
                p_rad = float("nan")
                if args.rad_closure == "off":
                    area = 0.5 * (a["rad"] + b["rad"]) * args.dx ** 2
                    p_rad = SIGMA * args.tamb ** 4 * area
                nonrad = float("nan")
                if args.nonrad_pin is not None:
                    nonrad = de + carried - args.nonrad_pin
                print("  %-18s %8.3f %11.4f %11.4f %11.4f %11.4e %11.4f %11.4f"
                      % ("%.3f-%.3f" % (a["t"], b["t"]), dt, de, carried,
                         de + carried, dm, p_rad, nonrad))
                table.append((a["t"], b["t"], dt, de, carried, de + carried, dm, p_rad, nonrad))
            if args.nonrad_pin is not None:
                tot = 0.0
                span = 0.0
                for a, b in zip(rows, rows[1:]):
                    d = b["t"] - a["t"]
                    if d <= 0:
                        continue
                    car = -((b["m_s"] - a["m_s"]) / d) * CP_SOLID * (
                        0.5 * (a["T_bar"] + b["T_bar"]) - 305.0)
                    tot += ((b["E"] - a["E"]) / d + car - args.nonrad_pin) * d
                    span += d
                print("  non-radiative integral over %.3f s: %.1f J  (mean %.2f W)"
                      % (span, tot, tot / span if span > 0 else float("nan")))
        else:
            print("  NOTE: one frame only, no rate columns")
        if args.csv and table:
            path = args.csv
            if multi:
                stem, dot, ext = path.rpartition(".")
                path = (stem + "_" + label + dot + ext) if dot else path + "_" + label
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write("t0,t1,dt,dE_dt_W,carried_W,supplied_W,dm_dt_kg_s,P_rad_W,non_rad_W\n")
                for row in table:
                    fh.write(",".join("%.6e" % v for v in row) + "\n")
            print("  wrote %d windows to %s" % (len(table), path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
