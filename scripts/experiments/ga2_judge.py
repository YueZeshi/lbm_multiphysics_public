"""Judge the GA-2 arm against the closure rule pre-registered in design 8.56.7.

Role:
    Turns the GA-2 closure rule into a mechanical verdict instead of a prose
    reading. The rule was written before the arm ran (design 8.56.7): the arm
    passes C-B2 only if d50 <= +30 K with the other four items in band; d50 >=
    +31.2 K (no improvement over GA-1) means the exchange coefficient has
    saturated and the dose-times-coupling plane closes with no GA-3; anything
    between is MARGINAL and is not a PASS. Readings follow cb_judge's point
    convention (design 8.56.5): the equatorial nearest solid cell at
    r = 12.2 mm, so d = ours - reference (positive => we are hotter) and
    DELTA = arm - base are the same numbers the C-B family uses.

    The base leg is GA-1, and its printed d values are the anchor: if this tool
    cannot reproduce design 8.56.7 (+25.40 / +31.20 / -12.38 K, centre -5.24)
    it says NO TEETH and exits 2 rather than judging anything.
Callers:
    operator (acceptance work, audit 5.153); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

from k2_judge import REF_DIR, read_leg
from ref_shape_judge import at_time, read_ref
from surface_depth_profile import parse_leg

ANCHOR_D = (25.40, 31.20, -12.38)
ANCHOR_CENTRE = -5.24
ANCHOR_TOL = 0.05


def no_teeth(message):
    print("NO TEETH: %s" % message)
    sys.exit(2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="ga1=runs/_ga1:3d:1e-3:2.5e-3",
                    help="LABEL=DIR:FMT:DX:DT of the GA-1 base leg")
    ap.add_argument("--arm", default="ga2=runs/_ga2:3d:1e-3:2.5e-3",
                    help="LABEL=DIR:FMT:DX:DT of the GA-2 leg")
    ap.add_argument("--ref", default=str(REF_DIR))
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--centre-z", type=float, default=0.150)
    ap.add_argument("--surface-k", type=float, default=20.0)
    ap.add_argument("--centre-k", type=float, default=10.0)
    ap.add_argument("--xmass-pp", type=float, default=3.0)
    ap.add_argument("--early-k", type=float, default=30.0)
    ap.add_argument("--gradient-k", type=float, default=30.0)
    ap.add_argument("--d50-pass", type=float, default=30.0,
                    help="d50 at or below this with the rest in band is a C-B2 PASS")
    ap.add_argument("--d50-sat", type=float, default=31.2,
                    help="d50 at or above this means h saturated, plane closed")
    args = ap.parse_args(argv)

    ref_path = Path(args.ref)
    rows_s = read_ref(ref_path / "temperature_probes_1s.csv", 6)
    rows_c = read_ref(ref_path / "temperature_probes_1s.csv", 4)
    ref = {t: at_time(rows_s, t, args.tol) for t in (20.0, 50.0, 150.0)}
    ref["centre"] = at_time(rows_c, 150.0, args.tol)
    if ref[150.0] is None or ref["centre"] is None:
        no_teeth("reference has no sample near t = 150 s")
    ref["grad"] = ref[150.0] - ref["centre"]

    base_leg = parse_leg(args.base)
    arm_leg = parse_leg(args.arm)
    print("SIGN: d = ours - reference (positive => we are hotter); DELTA = arm - base")
    print("reference: surface@20/50/150 = %.2f / %.2f / %.2f K, centre = %.2f K, gradient = %.2f K"
          % (ref[20.0], ref[50.0], ref[150.0], ref["centre"], ref["grad"]))
    print()

    cache = {}
    base = read_leg(base_leg, args, ref, cache)
    arm = read_leg(arm_leg, args, ref, cache)
    for label, got in ((base_leg["label"], base), (arm_leg["label"], arm)):
        if got is None:
            no_teeth("leg %s has no frame at 20/50/150 s (a trimmed checkpoint is not a FAIL)" % label)

    for label, got in ((base_leg["label"], base), (arm_leg["label"], arm)):
        print("leg %s" % label)
        print("  surface@20/50/150 = %.2f (%+.2f) / %.2f (%+.2f) / %.2f (%+.2f) K"
              % (got["surf"][20.0], got["d"][20.0], got["surf"][50.0], got["d"][50.0],
                 got["surf"][150.0], got["d"][150.0]))
        print("  centre@150 %.2f (%+.2f)  X_mass %.2f %%  gradient %.2f (%+.2f)"
              % (got["cent"], got["d_cent"], got["x_mass"], got["grad"], got["d_grad"]))
    print()

    anchor_ok = (abs(base["d"][20.0] - ANCHOR_D[0]) <= ANCHOR_TOL
                 and abs(base["d"][50.0] - ANCHOR_D[1]) <= ANCHOR_TOL
                 and abs(base["d"][150.0] - ANCHOR_D[2]) <= ANCHOR_TOL
                 and abs(base["d_cent"] - ANCHOR_CENTRE) <= ANCHOR_TOL)
    print("base anchor (design 8.56.7): d20 %+.2f, d50 %+.2f, d150 %+.2f, centre %+.2f"
          % (base["d"][20.0], base["d"][50.0], base["d"][150.0], base["d_cent"]))
    if not anchor_ok:
        no_teeth("base leg does not reproduce design 8.56.7 (+25.40 / +31.20 / -12.38 / -5.24)")
    print()

    DELTA = {t: arm["d"][t] - base["d"][t] for t in (20.0, 50.0, 150.0)}
    DELTA_CENTRE = arm["d_cent"] - base["d_cent"]
    print("GA-2 minus GA-1 [h 0.2 -> 0.05]")
    print("  DELTA d20 %+.2f  d50 %+.2f  d150 %+.2f  centre %+.2f  grad %+.2f"
          % (DELTA[20.0], DELTA[50.0], DELTA[150.0], DELTA_CENTRE,
             arm["d_grad"] - base["d_grad"]))
    print("  prediction (design 8.56.7): d20 +22.2  d50 +30.1  d150 -5.9  centre -4")
    print()

    ok1 = (abs(arm["d"][150.0]) <= args.surface_k and abs(arm["d_cent"]) <= args.centre_k)
    ok2 = (abs(arm["d"][20.0]) <= args.early_k and abs(arm["d"][50.0]) <= args.early_k)
    ok3 = abs(arm["d_grad"]) <= args.gradient_k
    print("C-B1 %s (surface %.2f <= %.1f, centre %.2f <= %.1f)"
          % ("PASS" if ok1 else "FAIL", abs(arm["d"][150.0]), args.surface_k,
             abs(arm["d_cent"]), args.centre_k))
    print("C-B2 %s (early %.2f / %.2f <= %.1f)"
          % ("PASS" if ok2 else "FAIL", abs(arm["d"][20.0]), abs(arm["d"][50.0]), args.early_k))
    print("C-B3 %s (gradient %.2f <= %.1f)"
          % ("PASS" if ok3 else "FAIL", abs(arm["d_grad"]), args.gradient_k))
    print("  X_mass %.2f %% (%.2f pp; the C-B1 X leg is excluded, design 8.55)"
          % (arm["x_mass"], arm["x_mass"] - 42.53))
    print()

    d50 = arm["d"][50.0]
    others_in_band = (abs(arm["d"][20.0]) <= args.early_k
                      and abs(arm["d"][150.0]) <= args.surface_k
                      and abs(arm["d_cent"]) <= args.centre_k
                      and abs(arm["d_grad"]) <= args.gradient_k)
    if d50 <= args.d50_pass and others_in_band:
        verdict = "C-B2 PASS (h = 0.05 + OF equivalent dose)"
    elif d50 >= args.d50_sat:
        verdict = "FAIL-BY-TIMING (h saturated: d50 %.2f >= %.2f)" % (d50, args.d50_sat)
    else:
        verdict = ("MARGINAL (d50 %.2f inside (+%.1f, +%.1f); verdict band and model error "
                   "are the same size, so this is not a PASS)" % (d50, args.d50_pass, args.d50_sat))
    print("CLOSURE RULE (design 8.56.7, pre-registered):")
    print("  d50 %+.2f, others in band: %s" % (d50, "YES" if others_in_band else "NO"))
    print("  VERDICT %s" % verdict)
    print("  no GA-3: the dose x coupling plane closes with this arm whatever the outcome.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
