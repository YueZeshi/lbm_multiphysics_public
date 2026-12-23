"""Judge the B12 arms (1.2 mm deposition band, design section 8.35).

Role:
    Evaluates the five absolute predictions registered before the 1.2 mm legs
    existed.  The predictions are a two-point interpolation of the measured
    1.0 mm (shallow) and 1.5 mm (g1) legs at the same gain, so they test whether
    the 20 s surface is a smooth one-parameter function of the band thickness in
    that window, plus the additivity of the capacity book (B12-P6: the effect of
    capacityReference measured at 1.2 mm must match the one measured at 1.5 mm
    within 5 K) and the plane veto (B12-P7: if the capacity book moves the late
    surface by less than 20 K, no point of the (band thickness, capacity book)
    plane can close C-B1 and C-B2 at the same time).
Callers:
    operator (acceptance work, audit 5.153); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

from cb_judge import mass_series, no_teeth, surface_point
from cr_judge import mid, nearest_frame, skin
from ref_shape_judge import at_time, center_csv, read_sampling
from surface_depth_profile import parse_leg

# Measured anchors used by the interpolation (audit 5.153.39 and 5.153.41.6).
# g1 = 1.5 mm band, shallow = 1.0 mm band, both at gain 1.0 / 0.5843.
ANCHOR_G1 = {"surf20": 490.91, "surf150": 742.32, "mid150": 583.44,
             "centre150": 531.24, "x_mass": 41.676}
ANCHOR_SHALLOW = {"surf20": 433.80, "surf150": 657.10, "mid150": 533.57,
                  "centre150": 476.93, "x_mass": 12.95}
FRACTION = 0.4          # 1.2 mm sits 0.2 mm above 1.0 mm and 0.3 mm below 1.5 mm

BANDS = {"surf20": 10.0, "surf150": 15.0, "mid150": 10.0,
         "centre150": 10.0, "x_mass": 3.0}
ADDITIVITY_K = 5.0
VETO_MOVE_K = 20.0


def predicted():
    out = {}
    for key, lo in ANCHOR_SHALLOW.items():
        out[key] = lo + FRACTION * (ANCHOR_G1[key] - lo)
    return out


def read_leg(legs, args):
    """20 s and 150 s readings of one label (a trimmed leg may span directories)."""
    solid, ts, path, _stamp = nearest_frame(legs, 150.0, args.tol)
    dx = legs[0]["dx"]
    rec = {"path": path.name, "skin": skin(solid, ts, dx)[0], "mid": mid(solid, ts, dx)[0]}
    rec["mid150"] = rec["mid"]
    surf = None
    for one in legs:
        surf = surface_point(one, 150.0, args)
        if surf is not None:
            break
    rec["surf150"] = surf
    solid20, ts20, path20, _s = nearest_frame(legs, 20.0, args.tol)
    rec["path20"] = path20.name
    surf20 = None
    for one in legs:
        surf20 = surface_point(one, 20.0, args)
        if surf20 is not None:
            break
    rec["surf20"] = surf20
    base = Path(args.sampling[legs[0]["label"]]) if legs[0]["label"] in args.sampling else Path(legs[0]["dir"])
    cent = at_time(read_sampling(center_csv(base)), 150.0, args.tol)
    rec["centre150"] = cent
    series = mass_series(base)
    if series:
        rec["x_mass"] = 100.0 * (1.0 - at_time(series, 150.0, args.tol) / series[0][1])
    else:
        rec["x_mass"] = None
    missing = [k for k in ("surf20", "surf150", "centre150", "x_mass") if rec[k] is None]
    if missing or rec["skin"] is None:
        no_teeth("%s: missing %s (skin=%s, sampling=%s)"
                 % (legs[0]["label"], missing, rec["skin"], base))
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:3d:DX:DT, repeatable (B12, B12CR, ...)")
    ap.add_argument("--cr1", default=None,
                    help="the 1.5 mm capacity leg (LABEL=DIR:3d:DX:DT) used for P6")
    ap.add_argument("--sampling", action="append", default=None,
                    help="LABEL=DIR, repeatable; directory holding the sampler CSVs")
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--centre-z", type=float, default=0.150)
    args = ap.parse_args(argv)
    raw_sampling = args.sampling or []
    args.sampling = {}
    for item in raw_sampling:
        label, path = item.split("=", 1)
        args.sampling[label] = path

    def group(specs):
        out = {}
        for spec in specs:
            one = parse_leg(spec)
            out.setdefault(one["label"], []).append(one)
        return out

    legs = {label: read_leg(specs, args) for label, specs in group(args.leg).items()}
    want = predicted()
    print("prediction: 1.2 mm band interpolated %.2f %% of the way from 1.0 mm to 1.5 mm"
          % (100.0 * FRACTION))
    print("%-10s %9s %9s %9s %9s %9s" % ("leg", "surf20", "surf150", "mid150", "centre", "X %"))
    for label, rec in legs.items():
        print("%-10s %9.2f %9.2f %9.2f %9.2f %9.3f"
              % (label, rec["surf20"], rec["surf150"], rec["mid"], rec["centre150"], rec["x_mass"]))
    print("%-10s %9.2f %9.2f %9.2f %9.2f %9.3f"
          % ("predicted", want["surf20"], want["surf150"], want["mid150"],
             want["centre150"], want["x_mass"]))
    print()

    b12 = legs.get("B12")
    if b12 is None:
        no_teeth("no B12 leg given (labels: %s)" % sorted(legs))
    keys = (("surf20", "B12-P1"), ("surf150", "B12-P2"), ("mid150", "B12-P3"),
            ("centre150", "B12-P5"), ("x_mass", "B12-P4"))
    results = {}
    for key, name in keys:
        delta = b12[key] - want[key]
        ok = abs(delta) <= BANDS[key]
        results[name] = ok
        print("%s %s (B12 %s = %.3f, predicted %.3f, delta %+.3f, band %.1f)"
              % (name, "PASS" if ok else "FAIL", key, b12[key], want[key], delta, BANDS[key]))
    print()

    p6 = None
    d_cr_12 = None
    if args.cr1:
        cr1 = read_leg(group([args.cr1])[parse_leg(args.cr1)["label"]], args)
        b12cr = legs.get("B12CR")
        if b12cr is None:
            print("B12-P6 NOT JUDGEABLE (no B12CR leg)")
        else:
            d_cr_12 = b12cr["skin"] - b12["skin"]
            d_cr_15 = cr1["skin"] - (legs["G1"]["skin"] if "G1" in legs else float("nan"))
            d_surf_12 = b12cr["surf150"] - b12["surf150"]
            d_surf_15 = cr1["surf150"] - (legs["G1"]["surf150"] if "G1" in legs else float("nan"))
            if "G1" not in legs:
                print("B12-P6 NOT JUDGEABLE (pass --leg G1=... so the 1.5 mm capacity effect can be priced)")
            else:
                p6 = abs(d_cr_12 - d_cr_15) <= ADDITIVITY_K
                print("B12-P6 %s (d_skin: 1.2 mm %+.2f vs 1.5 mm %+.2f, |diff| %.2f <= %.1f)"
                      % ("PASS" if p6 else "FAIL", d_cr_12, d_cr_15,
                         abs(d_cr_12 - d_cr_15), ADDITIVITY_K))
                print("           surface@150 response: 1.2 mm %+.2f vs 1.5 mm %+.2f K"
                      % (d_surf_12, d_surf_15))
                if p6 and abs(d_surf_15) < VETO_MOVE_K:
                    print("B12-P7 PLANE VETO: the capacity book moves the 150 s surface by only "
                          "%+.2f K at 1.5 mm, so no (band thickness, capacity book) point in this "
                          "window can close both C-B1 (surface 20 K) and C-B2 (early 30 K)."
                          % d_surf_15)
    print()
    ok = all(results.values()) and (p6 is not False)
    print("VERDICT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
