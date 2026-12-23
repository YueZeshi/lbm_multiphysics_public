"""Per-arm six-estimator surface interval, the form of the surface criteria after 8.27.

Role: diagnostic/verdict tool.  For each arm and each judged time it builds every
defensible surface reading of the same frame (see surface_estimator_spread.py) and
reports the [min, max] interval against the reference, then applies the 8.27.3 rule:

    PASS          max|dev| <= band          (all readings inside the band)
    FAIL          min|dev| >  band          (all readings outside the band)
    INCONCLUSIVE  the band falls inside the interval
    NOT JUDGEABLE no frame and no CSV sample at that time

Callers: human/agent judgment decks for shallow/deep/g1deep/g1t20; cited by audit
5.153.32 and design 8.27.  It never writes to a run directory.
"""
import argparse
import importlib.util
from pathlib import Path

_SPREAD = Path(__file__).with_name("surface_estimator_spread.py")
_spec = importlib.util.spec_from_file_location("surface_estimator_spread", _SPREAD)
_spread = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_spread)

BANDS = {150.0: 20.0, 20.0: 30.0, 50.0: 30.0}


def frame_for(leg_dir, t, dt, tol_frames=0.6):
    ckpt = Path(leg_dir) / "ckpt"
    if not ckpt.is_dir():
        return None
    want = t / dt
    best = None
    for p in ckpt.glob("step_*.npz"):
        try:
            step = int(p.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if abs(step - want) <= tol_frames and (best is None or abs(step - want) < abs(best[0] - want)):
            best = (step, p)
    return None if best is None else best[1]


def readings(leg_dir, npz, t, args):
    ts, solid = _spread.load_frame(npz)
    cx, cy, cz = args.centre
    rows = []
    c = _spread.csv_value(Path(leg_dir) / args.sampling_sub, t, args.tol)
    rows.append(("csv", c))
    p = _spread.point_value(ts, solid, args.dx, cx, cy, cz, args.probe_r, 0.6, 0.0, 0.0)
    rows.append(("point", None if p is None else p[1]))
    b, _n = _spread.bin_value(ts, solid, args.dx, cx, cy, cz, args.radius,
                              args.target - 1e-4, args.target + 1e-4)
    rows.append(("bin", b))
    e, _g = _spread.equator_column(ts, solid, args.dx, cx, cy, cz, args.radius, +1, args.target)
    rows.append(("eqcol", e))
    hp, _g = _spread.pole_column(ts, solid, args.dx, cx, cy, cz, args.radius, +1, args.target)
    rows.append(("pole+", hp))
    lp, _g = _spread.pole_column(ts, solid, args.dx, cx, cy, cz, args.radius, -1, args.target)
    rows.append(("pole-", lp))
    return [(n, v) for n, v in rows if v is not None]


def verdict(interval, ref, band):
    lo, hi = interval
    devs = [abs(lo - ref), abs(hi - ref)]
    if max(devs) <= band:
        return "PASS", max(devs)
    if min(devs) > band:
        return "FAIL", min(devs)
    return "INCONCLUSIVE", None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", action="append", required=True, help="label=dir (repeatable)")
    ap.add_argument("--time", type=float, action="append", required=True, help="judged time [s]")
    ap.add_argument("--ref", type=float, action="append", required=True, help="reference at --time, same order")
    ap.add_argument("--dt", type=float, default=2.5e-3)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--probe-r", type=float, default=0.0122)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--target", type=float, default=5.0e-4)
    ap.add_argument("--sampling-sub", default="T783")
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--band", type=float, action="append", default=None,
                    help="override band per --time (repeatable, same order)")
    args = ap.parse_args(argv)
    if len(args.ref) != len(args.time):
        raise SystemExit("--ref must be given once per --time")
    bands = args.band or [BANDS.get(t, 30.0) for t in args.time]
    if len(bands) != len(args.time):
        raise SystemExit("--band must be given once per --time")

    print("rule (design 8.27.3): PASS max|dev|<=band, FAIL min|dev|>band, else INCONCLUSIVE")
    any_teeth = False
    for item in args.leg:
        label, leg_dir = item.split("=", 1)
        print("leg %s  %s" % (label, leg_dir))
        for t, ref, band in zip(args.time, args.ref, bands):
            npz = frame_for(leg_dir, t, args.dt)
            if npz is None:
                csv = _spread.csv_value(Path(leg_dir) / args.sampling_sub, t, args.tol)
                if csv is None:
                    print("  t=%6.1f s  NOT JUDGEABLE (no frame, no csv)" % t)
                    continue
                print("  t=%6.1f s  NOT JUDGEABLE (no frame; csv=%.2f dev %+.2f, band %.1f)"
                      % (t, csv, csv - ref, band))
                continue
            any_teeth = True
            r = readings(leg_dir, npz, t, args)
            vals = [v for _n, v in r]
            lo, hi = min(vals), max(vals)
            v, stat = verdict((lo, hi), ref, band)
            detail = " ".join("%s %.1f" % (n, val) for n, val in r)
            print("  t=%6.1f s  [%.2f, %.2f] dev %+.2f..%+.2f  band %.1f  => %s"
                  % (t, lo, hi, lo - ref, hi - ref, band, v))
            print("           %s" % detail)
        print()
    if not any_teeth:
        raise SystemExit("NO TEETH: no arm had a frame at any judged time")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
