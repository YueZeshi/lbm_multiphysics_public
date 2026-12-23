"""Judge a diagnostic arm against its pre-registered shape bands (design 8.19/8.21/8.22).

Role:
    Reads equal-depth surface temperature (default 0.5 mm), the centre probe, the
    surface-minus-centre gradient, the mid-shell gas-solid gap and the solid mass
    history of one leg, then compares each against the bands pre-registered for
    that arm in docs/design/acceptance_rescoping_2026-11-23.md.
Callers:
    operator (acceptance work, audit 5.153); imported by nothing.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from gas_gap_profile import shell_table
from surface_depth_profile import bin_profile, find_frame, interp_at, load_frame, parse_leg

V_REF = 250.0
V_SCALE = 2050.0
CP_SOLID = 1800.0

# arm -> list of (name, lo, hi, kind); kind: abs | rel
BANDS = {
    "o47": [
        ("surface@150", 700.0, 780.0, "abs"),
        ("centre@150", 490.0, 540.0, "abs"),
        ("gap_mid@150", 8.0, 16.0, "absgap"),
        ("X_mass@150", 30.0, 50.0, "abs"),
    ],
    "o47g1": [
        ("surface@150", 756.6 - 10.0, 756.6 + 10.0, "abs"),
        ("centre@150", 532.1 - 3.0, 532.1 + 3.0, "abs"),
        ("gap_mid@150", 10.0, 20.0, "absgap"),
        ("X_mass@150", 42.53 - 1.5, 42.53 + 1.5, "abs"),
    ],
    "shallow": [
        ("surface@20", 440.0, 480.0, "abs"),
        ("surface@150", 665.0, 710.0, "abs"),
        ("gradient@150", 195.0, 250.0, "abs"),
        ("X_mass@150", 13.0, 20.0, "abs"),
    ],
    "deep": [
        ("surface@20", 395.0, 415.0, "abs"),
        ("surface@150", 620.0, 650.0, "abs"),
        ("gradient@150", 140.0, 170.0, "abs"),
        ("X_mass@150", 10.0, 15.0, "abs"),
    ],
}


def no_teeth(message):
    print("NO TEETH: %s" % message)
    sys.exit(2)


def frame_root(leg):
    root = Path(leg["dir"])
    if any(root.glob("step_*.npz")):
        return root
    nested = root / "ckpt"
    return nested if any(nested.glob("step_*.npz")) else root


def center_csv(base):
    base = Path(base)
    direct = base / "TS_center_point.csv"
    if direct.exists():
        return direct
    nested = sorted(base.glob("*/TS_center_point.csv"))
    return nested[0] if nested else direct


def series(path, col=1):
    rows = []
    if not path.exists():
        return rows
    for row in csv.reader(path.open(encoding="utf-8")):
        if not row or row[0].startswith("#"):
            continue
        try:
            rows.append((float(row[0]), float(row[col])))
        except (ValueError, IndexError):
            continue
    return rows


def at_time(rows, t, tol):
    best = None
    for tt, vv in rows:
        if abs(tt - t) <= tol and (best is None or abs(tt - t) < abs(best[0] - t)):
            best = (tt, vv)
    return None if best is None else best[1]


def surface_at(leg, t, args):
    try:
        path, _stamp = find_frame(frame_root(leg), t, leg["dt"], args.tol)
    except SystemExit:
        return None
    dist, ts, weight = load_frame(path, leg["fmt"], leg["dx"], args.centre, args.centre_z)
    got = interp_at(bin_profile(args.radius - dist, ts, weight, args.edges), [args.depth])
    if not got or not np.isfinite(got[0][1]):
        return None
    return float(got[0][1])


def mass_history(leg, args):
    out = []
    for path in sorted(frame_root(leg).glob("step_*.npz")):
        with np.load(path) as d:
            if "tLattice" not in d.files:
                continue
            t = float(np.asarray(d["tLattice"]).ravel()[0]) * leg["dt"]
            rho_s = np.asarray(d["rhos"], float)
        if leg["fmt"] == "ax":
            nr = rho_s.shape[0]
            r = (np.arange(nr) + 0.5) * leg["dx"]
            vol = 2.0 * np.pi * r[:, None] * leg["dx"] * leg["dx"]
        else:
            vol = np.full(rho_s.shape, leg["dx"] ** 3)
        out.append((t, float((rho_s * vol).sum())))
    out.sort()
    return out


def mid_gap(leg, t, args):
    try:
        path, _stamp = find_frame(frame_root(leg), t, leg["dt"], args.tol)
    except SystemExit:
        return None
    rows = shell_table(path, leg["fmt"], leg["dx"], leg["dt"], args.centre,
                       [2.0e-3, 8.0e-3], args.radius)
    # rows[0] is the 2-8 mm mid shell, rows[1] is 8 mm..radius; the arm bands are
    # registered on the mid shell (the reference mid probe sits at r = 6.25 mm).
    if not rows or rows[0][2] == 0:
        return None
    return rows[0][6]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True, help="LABEL=DIR:FMT:DX:DT")
    ap.add_argument("--sampling", action="append", default=None, help="LABEL=DIR for TS_center_point.csv")
    ap.add_argument("--arm", action="append", required=True, choices=sorted(BANDS))
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--depth", type=float, default=5.0e-4)
    ap.add_argument("--bin", type=float, default=5.0e-4)
    ap.add_argument("--depth-max", type=float, default=3.0e-3)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--centre-z", type=float, default=0.150)
    args = ap.parse_args(argv)

    args.edges = np.arange(0.0, args.depth_max + 0.5 * args.bin, args.bin)
    legs = [parse_leg(t) for t in args.leg]
    sampling = {}
    for item in args.sampling or []:
        label, path = item.split("=", 1)
        sampling[label] = Path(path)

    verdicts = []
    for arm in args.arm:
        if arm not in BANDS:
            no_teeth("unknown arm %r" % arm)
        print("=== arm %s ===" % arm)
        for leg in legs:
            s20 = surface_at(leg, 20.0, args)
            s150 = surface_at(leg, 150.0, args)
            base = sampling.get(leg["label"], leg["dir"])
            c150 = at_time(series(center_csv(base)), 150.0, args.tol)
            gap = mid_gap(leg, 150.0, args)
            hist = mass_history(leg, args)
            xmass = None
            if len(hist) >= 2 and hist[0][1] > 0.0:
                xmass = 100.0 * (1.0 - hist[-1][1] / hist[0][1])
            grad = None if (s150 is None or c150 is None) else s150 - c150
            values = {
                "surface@20": s20,
                "surface@150": s150,
                "centre@150": c150,
                "gradient@150": grad,
                "gap_mid@150": gap,
                "X_mass@150": xmass,
            }
            print("leg %s: surface@20=%s surface@150=%s centre@150=%s gradient@150=%s gap_mid=%s X_mass=%s"
                  % (leg["label"],
                     "-" if s20 is None else "%.1f" % s20,
                     "-" if s150 is None else "%.1f" % s150,
                     "-" if c150 is None else "%.1f" % c150,
                     "-" if grad is None else "%.1f" % grad,
                     "-" if gap is None else "%+.2f" % gap,
                     "-" if xmass is None else "%.2f" % xmass))
            for name, lo, hi, kind in BANDS[arm]:
                val = values.get(name)
                if val is None:
                    print("  %-14s MISSING (NO TEETH for this row)" % name)
                    continue
                probe = abs(val) if kind == "absgap" else val
                ok = lo <= probe <= hi
                print("  %-14s %+9.2f  in [%+.2f, %+.2f] : %s" % (name, val, lo, hi, "PASS" if ok else "FAIL"))
                verdicts.append(ok)
    if not verdicts:
        no_teeth("no band could be evaluated (missing frames, sampling CSVs or mass history)")
    print()
    print("VERDICT: %d of %d rows in band" % (sum(verdicts), len(verdicts)))
    return 0 if all(verdicts) else 1


if __name__ == "__main__":
    sys.exit(main())
