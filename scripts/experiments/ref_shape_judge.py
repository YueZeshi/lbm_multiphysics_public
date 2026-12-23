"""Compare a leg surface/centre history with the 783 K OF reference at equal depth.

Role:
    Reads checkpoint frames and the reference probe CSV, then reports the
    surface temperature at a fixed depth (default 0.5 mm, the depth of the
    reference probe at r = 12.2 mm on a 12.7 mm particle), the centre
    temperature and the surface-minus-centre gradient at a list of times.
    The nearest-cell surface probe drifts with the grid (audit 5.86), so the
    equal-depth binning is what makes a leg comparable with the reference.
Callers:
    operator (acceptance work, audit 5.153); imported by nothing.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from surface_depth_profile import bin_profile, find_frame, interp_at, load_frame, parse_leg

REF_DIR = Path("data/reference/park_macro_tga/783K/of3d")
REF_COL_SURFACE = 6
REF_COL_CENTRE = 4


def no_teeth(message):
    print("NO TEETH: %s" % message)
    sys.exit(2)


def read_ref(path, col):
    rows = []
    if not path.exists():
        no_teeth("reference CSV missing: %s" % path)
    for row in csv.reader(path.open(encoding="utf-8")):
        if not row or row[0].startswith("#"):
            continue
        try:
            rows.append((float(row[0]), float(row[col])))
        except (ValueError, IndexError):
            continue
    if not rows:
        no_teeth("reference CSV %s has no numeric rows" % path)
    return rows


def at_time(rows, t, tol):
    best = None
    for tt, vv in rows:
        if abs(tt - t) <= tol and (best is None or abs(tt - t) < abs(best[0] - t)):
            best = (tt, vv)
    return None if best is None else best[1]


def center_csv(base):
    base = Path(base)
    direct = base / "TS_center_point.csv"
    if direct.exists():
        return direct
    nested = sorted(base.glob("*/TS_center_point.csv"))
    return nested[0] if nested else direct


def read_sampling(path, col=1):
    series = []
    if not path.exists():
        return series
    for row in csv.reader(path.open(encoding="utf-8")):
        if not row or row[0].startswith("#"):
            continue
        try:
            series.append((float(row[0]), float(row[col])))
        except (ValueError, IndexError):
            continue
    return series


def frame_root(leg):
    root = Path(leg["dir"])
    if any(root.glob("step_*.npz")):
        return root
    nested = root / "ckpt"
    return nested if any(nested.glob("step_*.npz")) else root


def surface_at(leg, t, args):
    try:
        path, stamp = find_frame(frame_root(leg), t, leg["dt"], args.tol)
    except SystemExit:
        return None, None
    dist, ts, weight = load_frame(path, leg["fmt"], leg["dx"], args.centre, args.centre_z)
    rows = bin_profile(args.radius - dist, ts, weight, args.edges)
    got = interp_at(rows, [args.depth])
    if not got or not np.isfinite(got[0][1]):
        return None, stamp
    return float(got[0][1]), stamp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:FMT:DX:DT, repeatable (FMT = ax | 3d); DIR is the leg directory holding ckpt frames")
    ap.add_argument("--sampling", action="append", default=None,
                    help="LABEL=DIR, repeatable; directory holding TS_center_point.csv (defaults to the leg dir)")
    ap.add_argument("--ref", default=str(REF_DIR))
    ap.add_argument("--times", type=float, nargs="+", default=[20.0, 50.0, 100.0, 150.0])
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--depth", type=float, default=5.0e-4, help="surface depth [m]")
    ap.add_argument("--bin", type=float, default=5.0e-4)
    ap.add_argument("--depth-max", type=float, default=3.0e-3)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--centre-z", type=float, default=0.150)
    ap.add_argument("--band-surface", type=float, default=30.0, help="signed tolerance on dT_surface [K]")
    args = ap.parse_args(argv)

    args.edges = np.arange(0.0, args.depth_max + 0.5 * args.bin, args.bin)
    legs = [parse_leg(t) for t in args.leg]
    sampling = {}
    for item in args.sampling or []:
        label, path = item.split("=", 1)
        sampling[label] = Path(path)

    ref = Path(args.ref)
    ref_s = read_ref(ref / "temperature_probes_1s.csv", REF_COL_SURFACE)
    ref_c = read_ref(ref / "temperature_probes_1s.csv", REF_COL_CENTRE)

    print("reference: %s  (surface = Ts at r = 12.2 mm, depth %.2f mm)" % (ref, 1e3 * (args.radius - 0.0122)))
    print("legs: " + ", ".join("%s(dx=%.1f mm)" % (L["label"], 1e3 * L["dx"]) for L in legs))
    print()
    head = "| t [s] | ref surf |" + "".join(" %s surf | d |" % L["label"] for L in legs) + " ref cent |"
    head += "".join(" %s cent |" % L["label"] for L in legs)
    head += " gradient ref |" + "".join(" %s |" % L["label"] for L in legs)
    print(head)
    print("|" + "---|" * (3 + 3 * len(legs)))

    fails = 0
    judged = 0
    for t in args.times:
        rs = at_time(ref_s, t, args.tol)
        rc = at_time(ref_c, t, args.tol)
        cells = ["%5.0f" % t, "-" if rs is None else "%.1f" % rs]
        cent = {}
        surf = {}
        for leg in legs:
            s, _stamp = surface_at(leg, t, args)
            surf[leg["label"]] = s
            if s is None:
                cells += ["-", "-"]
            elif rs is None:
                cells += ["%.1f" % s, "-"]
            else:
                d = s - rs
                judged += 1
                if abs(d) > args.band_surface:
                    fails += 1
                cells += ["%.1f" % s, "%+.1f" % d]
            base = sampling.get(leg["label"], leg["dir"])
            series = read_sampling(center_csv(base))
            cent[leg["label"]] = at_time(series, t, args.tol)
        cells.append("-" if rc is None else "%.1f" % rc)
        for leg in legs:
            c = cent[leg["label"]]
            cells.append("-" if c is None else "%.1f" % c)
        cells.append("-" if (rs is None or rc is None) else "%.1f" % (rs - rc))
        for leg in legs:
            s, c = surf[leg["label"]], cent[leg["label"]]
            cells.append("-" if (s is None or c is None) else "%.1f" % (s - c))
        print("| " + " | ".join(cells) + " |")

    print()
    if judged == 0:
        no_teeth("no leg row could be compared with the reference (missing frames or reference samples)")
    print("band: |dT_surface| <= %.1f K at depth %.2f mm, %d of %d rows inside"
          % (args.band_surface, 1e3 * args.depth, judged - fails, judged))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
