"""Role: energy inside the surface shell against energy in the whole bed, from checkpoint frames.

Callers: scripts/experiments/ (hand-run); audit 5.242 quotes its numbers.

Audit 5.242 argues that our surface is throttled by conduction into a still-cold interior: the measured
surface decelerates less than ours between 10 and 25 s. That claim is about where the energy goes, so it
has to be measured as energy, not as temperature. This tool integrates the sensible enthalpy above the
initial temperature inside a shell of thickness `--shell` from the particle surface, and in the whole bed, at
every frame, and prints the rate of change of both.

The difference dE_total/dt - dE_shell/dt is the power that leaves the shell for the interior (conduction)
plus any exchange with the gas outside the shell; it is reported as "rest" so the sign is explicit.

Teeth: fewer than three frames, no specie_*_S fields, or a shell that contains no cell, is NO TEETH
(exit 2) -- an empty shell would print a perfectly flat zero and read as "no energy in the surface".
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from exp_energy_history import CP_OF, SOURCE_T


def load(path: Path, t_lo: float, t_hi: float):
    with np.load(path) as z:
        t = float(z["t"])
        raw = np.asarray(z["TS_S"], dtype=float)
        names = [k[len("specie_"):-len("_S")] for k in z.files
                 if k.startswith("specie_") and k.endswith("_S")]
        if not names:
            print("NO TEETH: %s carries no specie_*_S fields" % path)
            raise SystemExit(2)
        cap = np.zeros_like(raw)
        for name in names:
            cp = CP_OF.get(name)
            if cp is None:
                continue
            cap += np.asarray(z["specie_" + name + "_S"], dtype=float) * cp
    return t, t_lo + (t_hi - t_lo) * raw, cap


def geometry(shape, dx, centre, axisym):
    i = np.arange(shape[0], dtype=float) + 0.5
    j = np.arange(shape[1], dtype=float) + 0.5
    k = np.arange(shape[2], dtype=float) + 0.5
    if axisym:
        r = i * dx
        zz = k * dx
        dr = np.sqrt((r[:, None, None] - centre[0]) ** 2 + (zz[None, None, :] - centre[1]) ** 2)
        dvol = 2.0 * np.pi * r[:, None, None] * dx * dx * np.ones((1, shape[1], shape[2]))
        return dr, np.broadcast_to(dvol, shape)
    x = i * dx
    y = j * dx
    z = k * dx
    dist = np.sqrt((x[:, None, None] - centre[0]) ** 2
                   + (y[None, :, None] - centre[1]) ** 2
                   + (z[None, None, :] - centre[2]) ** 2)
    return dist, np.full(shape, dx ** 3)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", required=True, help="frame directory (or its parent)")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--radius", type=float, default=0.0127, help="particle radius [m]")
    ap.add_argument("--shell", type=float, default=1.0e-3, help="shell thickness from the surface [m]")
    ap.add_argument("--centre", default="0.0265,0.0265,0.15", help="3D particle centre [m]")
    ap.add_argument("--centre-rz", default="0.0,0.15", help="axisymmetric centre (r,z) [m]")
    ap.add_argument("--axisym", action="store_true")
    ap.add_argument("--t-lo", type=float, default=250.0)
    ap.add_argument("--t-hi", type=float, default=2300.0)
    args = ap.parse_args(argv)

    leg = Path(args.leg)
    frames = sorted(leg.glob("step_*.npz"))
    if not frames:
        frames = sorted((leg / "ckpt").glob("step_*.npz"))
    if len(frames) < 3:
        print("NO TEETH: %d frame(s) under %s" % (len(frames), leg))
        return 2
    centre = ([float(v) for v in args.centre_rz.split(",")] if args.axisym
              else [float(v) for v in args.centre.split(",")])

    print("shell %.1f..%.1f mm below the surface, radius %.2f mm"
          % ((args.radius - args.shell) * 1e3, args.radius * 1e3, args.radius * 1e3))
    print("%7s %10s %10s %11s %11s %10s %9s" % ("t [s]", "E_shell", "E_total", "dE_sh/dt", "dE_tot/dt",
                                                "rest", "avg T_sh"))
    prev = None
    rows = 0
    for path in frames:
        t, temp, cap = load(path, args.t_lo, args.t_hi)
        dist, dvol = geometry(temp.shape, args.dx, centre, args.axisym)
        depth = args.radius - dist
        shell = (depth >= 0.0) & (depth <= args.shell)
        n_sh = int(np.count_nonzero(shell))
        if n_sh == 0:
            print("NO TEETH: the shell holds no cell in %s (depth range %.3g..%.3g m)"
                  % (path, float(depth.min()), float(depth.max())))
            return 2
        c_sh = float(np.sum(cap[shell] * dvol[shell]))
        if c_sh <= 0.0:
            print("NO TEETH: zero capacity in the shell of %s" % path)
            return 2
        e_sh = float(np.sum(cap[shell] * (temp[shell] - SOURCE_T) * dvol[shell]))
        e_tot = float(np.sum(cap * (temp - SOURCE_T) * dvol))
        t_sh = SOURCE_T + e_sh / c_sh
        if prev is None:
            print("%7.2f %10.1f %10.1f %11s %11s %10s %9.1f" % (t, e_sh, e_tot, "-", "-", "-", t_sh))
        else:
            dt = t - prev[0]
            if dt > 0.0:
                sh_rate = (e_sh - prev[1]) / dt
                to_rate = (e_tot - prev[2]) / dt
                print("%7.2f %10.1f %10.1f %11.1f %11.1f %10.1f %9.1f"
                      % (t, e_sh, e_tot, sh_rate, to_rate, to_rate - sh_rate, t_sh))
        prev = (t, e_sh, e_tot)
        rows += 1
    if rows == 0:
        print("NO TEETH: no frame read")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
