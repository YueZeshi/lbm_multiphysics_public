"""Judge the gain-1.0 + deep-deposition arm against design section 8.26.

Role:
    Mechanically evaluates GD-P1..GD-P4 (the C-B tolerances of design 8.23) on a
    deep-deposition arm, and the directional GD-P5 gate that separates a depth
    effect (early surface cooler, late centre hotter than the thin-band twin)
    from a mere amplitude effect (both move the same way).  All four readings
    come from the sampler CSVs, so a trimmed checkpoint cannot fake a FAIL.
Callers:
    operator (acceptance work, audit 5.153); imported by nothing.
"""

import argparse
import sys
import types
from pathlib import Path

from cb_judge import mass_series, no_teeth, surface_point
from ref_shape_judge import at_time, center_csv, read_sampling
from surface_depth_profile import parse_leg

REF_SURF20 = 455.8
REF_SURF150 = 756.6
REF_CENT150 = 532.1
REF_XMASS = 42.53
REF_GRAD = 224.5


def read_leg(spec, tol, leg=None):
    """Read the four observables of one leg from its sampler directory.

    A leg spec (LABEL=DIR:FMT:DX:DT) switches the surface readings to the equatorial
    nearest solid cell at r = 12.2 mm, which design 8.24.1 names as the analogue of the
    OF probe. The CSV fallback reads TS_surface_point.csv, which sits on the z-axis pole
    at depth 0.2 mm and reads up to 24 K low on a theta-asymmetric field (audit
    5.153.41), so it must not drive a verdict when frames exist.
    """
    label, path = spec.split("=", 1)
    base = Path(path)
    c_rows = read_sampling(center_csv(base))
    series = mass_series(base)
    if not c_rows or not series:
        no_teeth("%s: missing centre/mass CSV under %s" % (label, base))
    if leg is not None:
        cands = leg if isinstance(leg, list) else [leg]
        ns = types.SimpleNamespace(tol=tol, centre_z=0.150)

        def first(t):
            for one in cands:
                val = surface_point(one, t, ns)
                if val is not None:
                    return val
            return None

        s20 = first(20.0)
        s150 = first(150.0)
        if s20 is None or s150 is None:
            no_teeth("%s: no checkpoint frame near 20/150 s under %s"
                     % (label, ", ".join(str(one["dir"]) for one in cands)))
    else:
        s_rows = read_sampling(base / "TS_surface_point.csv")
        if not s_rows:
            nested = sorted(base.glob("*/TS_surface_point.csv"))
            if nested:
                s_rows = read_sampling(nested[0])
        if not s_rows:
            no_teeth("%s: missing surface CSV under %s (pass --leg to use frames)" % (label, base))
        s20 = at_time(s_rows, 20.0, tol)
        s150 = at_time(s_rows, 150.0, tol)
    c150 = at_time(c_rows, 150.0, tol)
    m0 = series[0][1]
    m150 = at_time(series, 150.0, tol)
    if None in (s20, s150, c150, m150) or not m0:
        no_teeth("%s: no sample near 20/150 s (s20=%s s150=%s c150=%s m150=%s)"
                 % (label, s20, s150, c150, m150))
    return {"label": label, "s20": s20, "s150": s150, "c150": c150,
            "xmass": 100.0 * (1.0 - m150 / m0), "grad": s150 - c150}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="LABEL=DIR of the thin-band gain-1.0 twin")
    ap.add_argument("--arm", required=True, help="LABEL=DIR of the deep-deposition arm")
    ap.add_argument("--leg", action="append", default=None,
                    help="LABEL=DIR:FMT:DX:DT, repeatable; supplies the equatorial-point "
                         "surface readings of design 8.24.1. Without it the pole CSV is used.")
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--surface-k", type=float, default=30.0)
    ap.add_argument("--late-k", type=float, default=20.0)
    ap.add_argument("--centre-k", type=float, default=10.0)
    ap.add_argument("--xmass-pp", type=float, default=3.0)
    ap.add_argument("--gradient-k", type=float, default=30.0)
    args = ap.parse_args(argv)

    legs = {}
    for spec in (args.leg or []):
        leg = parse_leg(spec)
        legs.setdefault(leg["label"], []).append(leg)
    base_label = args.base.split("=", 1)[0]
    arm_label = args.arm.split("=", 1)[0]
    for label in (base_label, arm_label):
        if args.leg and label not in legs:
            raise SystemExit("--leg given but no entry for label %r (have %s); refusing to mix "
                             "conventions silently" % (label, sorted(legs)))
    base = read_leg(args.base, args.tol, legs.get(base_label))
    arm = read_leg(args.arm, args.tol, legs.get(arm_label))
    print("surface convention: %s"
          % ("equatorial point (design 8.24.1)" if args.leg else "pole CSV (legacy)"))
    print("reference: surface@20 %.1f / surface@150 %.1f / centre@150 %.1f / X_mass %.2f / gradient %.1f"
          % (REF_SURF20, REF_SURF150, REF_CENT150, REF_XMASS, REF_GRAD))
    for leg in (base, arm):
        print("%-10s surface@20 %.2f (%+.2f)  surface@150 %.2f (%+.2f)  centre@150 %.2f (%+.2f)  "
              "X_mass %.2f (%+.2f pp)  gradient %.2f (%+.2f)"
              % (leg["label"], leg["s20"], leg["s20"] - REF_SURF20,
                 leg["s150"], leg["s150"] - REF_SURF150,
                 leg["c150"], leg["c150"] - REF_CENT150,
                 leg["xmass"], leg["xmass"] - REF_XMASS,
                 leg["grad"], leg["grad"] - REF_GRAD))
    print()

    p1 = abs(arm["s20"] - REF_SURF20) <= args.surface_k
    p2 = abs(arm["s150"] - REF_SURF150) <= args.late_k
    p3 = abs(arm["c150"] - REF_CENT150) <= args.centre_k and abs(arm["xmass"] - REF_XMASS) <= args.xmass_pp
    p4 = abs(arm["grad"] - REF_GRAD) <= args.gradient_k
    p5 = arm["s20"] < base["s20"] and arm["c150"] > base["c150"]
    print("GD-P1 %s (|surface@20 - %.1f| = %.2f <= %.1f)"
          % ("PASS" if p1 else "FAIL", REF_SURF20, abs(arm["s20"] - REF_SURF20), args.surface_k))
    print("GD-P2 %s (|surface@150 - %.1f| = %.2f <= %.1f)"
          % ("PASS" if p2 else "FAIL", REF_SURF150, abs(arm["s150"] - REF_SURF150), args.late_k))
    print("GD-P3 %s (|centre - %.1f| = %.2f <= %.1f, |X_mass - %.2f| = %.2f <= %.2f pp)"
          % ("PASS" if p3 else "FAIL", REF_CENT150, abs(arm["c150"] - REF_CENT150), args.centre_k,
             REF_XMASS, abs(arm["xmass"] - REF_XMASS), args.xmass_pp))
    print("GD-P4 %s (|gradient - %.1f| = %.2f <= %.1f)"
          % ("PASS" if p4 else "FAIL", REF_GRAD, abs(arm["grad"] - REF_GRAD), args.gradient_k))
    print("GD-P5 %s (arm surface@20 %.2f vs base %.2f, arm centre@150 %.2f vs base %.2f; "
          "needs the first lower and the second higher)"
          % ("PASS" if p5 else "FAIL", arm["s20"], base["s20"], arm["c150"], base["c150"]))
    if not p5:
        print("NOTE: GD-P5 failed - this arm moved the total, not the depth; it may not be used for depth attribution")
    print()
    ok = p1 and p2 and p3 and p4 and p5
    print("VERDICT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
