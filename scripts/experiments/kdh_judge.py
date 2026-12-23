"""Role: judge the KDH arm of design 8.78 - reference k and reference enthalpy together.

Callers: docs/design/acceptance_rescoping_2026-11-23.md 8.78.3 / 8.78.6,
         docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.214,
         tests/core/test_arm_judge_teeth.py.

Sign conventions: d = ours - reference for the C-B legs (reference is the 783 K of3d
probe set), and DELTA = arm - base for the refutation legs, where the base arm is KR
(design 8.71: co05 + reference k only).  Every printed table names the two sides.

Criteria (8.78.3), base arm KR:
  KDH-P0  config surgery whitelist (only name / path / output_dir prefixes and the three
          reference deltaH values may be added) AND the 20 s TS field is bitwise identical
          to KR, because enthalpy cannot act before the first reaction (audit 5.194)
  KDH-P1  |surface@150 - reference| <= 30 K
  KDH-P2  |centre@150 - reference| <= 10 K    (KR sits at +67.70 K; this is the core bet)
  KDH-P3  |X_mass - 42.53| <= 3 pp           (KR sits at +13.76 pp)
  KDH-P4  max(|d20|, |d50|) <= 30 K
  KDH-P5  |gradient - reference| <= 30 K     (KR sits at -72.02 K)
Refutation legs:
  A  20 s field not bitwise identical -> CONTAMINATED (the arm is void, not a FAIL)
  B  surface@150 worse than KR by more than 10 K -> TRADE
  C  centre still above +30 K -> the (k, enthalpy) plane cannot fix the core
Verdict: ADOPTABLE / NOT ADOPTABLE.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cb_judge import no_teeth  # noqa: E402
from kr_judge import read_leg, REF_CENTRE, REF_GRAD  # noqa: E402
from surface_depth_profile import parse_leg  # noqa: E402

SURF_BAND = 30.0
CENTRE_BAND = 10.0
XMASS_PP = 3.0
EARLY_BAND = 30.0
GRAD_BAND = 30.0
KR_CENTRE_D = 67.70
KR_X_D = 13.76
KR_GRAD_D = -72.02
REF_X_MASS_PP = 42.53
LEG_A_ZERO = 0.0
LEG_B_K = 10.0
LEG_C_K = 30.0
ALLOWED_ADDED = ("deltaH: 110000", "deltaH: 0.0", "deltaH: -210000",
                 "name:", "path: runs/_kr", "path: runs/_kdh",
                 "output_dir: runs/_kr", "output_dir: runs/_kdh")


def surgery(base_cfg, arm_cfg):
    """Return (ok, text) for the added-line whitelist between KR and KDH."""
    import difflib
    import io

    base = io.open(base_cfg, encoding="utf-8").read().splitlines()
    arm = io.open(arm_cfg, encoding="utf-8").read().splitlines()
    diff = list(difflib.unified_diff(base, arm, "base", "arm", n=0, lineterm=""))
    added = [line[1:].strip() for line in diff if line.startswith("+") and not line.startswith("+++")]
    bad = [line for line in added if not line.startswith(ALLOWED_ADDED)]
    text = "%d changed lines, %d added, %d outside the allowed set%s" % (
        len([line for line in diff if line[:1] in "+-" and not line.startswith(("+++", "---"))]),
        len(added), len(bad), "" if not bad else ": " + "; ".join(bad[:4]))
    return (not bad), text


def ref_values(ref_dir, tol):
    from ref_shape_judge import at_time, read_ref

    path = Path(ref_dir) / "temperature_probes_1s.csv"
    surf = read_ref(path, 6)
    cent = read_ref(path, 4)
    ref = {t: at_time(surf, t, tol) for t in (20.0, 50.0, 150.0)}
    ref["centre"] = at_time(cent, 150.0, tol)
    if ref[150.0] is None or ref["centre"] is None:
        no_teeth("reference %s has no sample near t = 150 s" % path)
    if abs(ref["centre"] - REF_CENTRE) > 1.0:
        no_teeth("reference centre %.2f K drifted from the pinned %.2f K" % (ref["centre"], REF_CENTRE))
    ref["grad"] = ref[150.0] - ref["centre"]
    if abs(ref["grad"] - REF_GRAD) > 1.0:
        no_teeth("reference gradient %.2f K drifted from the pinned %.2f K" % (ref["grad"], REF_GRAD))
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="KR=runs/_kr:3d:1e-3:2.5e-3")
    ap.add_argument("--arm", default="KDH=runs/_kdh:3d:1e-3:2.5e-3")
    ap.add_argument("--ref", default="data/reference/park_macro_tga/783K/of3d")
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--centre-z", type=float, default=0.150)
    ap.add_argument("--base-config", default="configs/park6_3d_2026-11-01/parity/T783_kr_refk_3d150_fv.yaml")
    ap.add_argument("--arm-config", default="configs/park6_3d_2026-11-01/parity/T783_kdh_ref_3d150_fv.yaml")
    args = ap.parse_args(argv)

    base = parse_leg(args.base)
    arm = parse_leg(args.arm)
    ref = ref_values(args.ref, args.tol)
    rows = {"base": read_leg(base, args, ref), "arm": read_leg(arm, args, ref)}
    if rows["base"] is None or rows["arm"] is None:
        no_teeth("one of the legs has no complete reading (base %s, arm %s)"
                 % (rows["base"] is not None, rows["arm"] is not None))
    b, a = rows["base"], rows["arm"]

    print("reference (783 K of3d): surface %.3f / %.3f / %.3f K, centre %.3f K, gradient %.3f K"
          % (ref[20.0], ref[50.0], ref[150.0], ref["centre"], ref["grad"]))
    print("")
    print("arm | surface@20 | @50 | @150 | d@150 | centre | d_centre | X_mass | d_X | gradient | d_grad")
    for label, row in (("KR", b), ("KDH", a)):
        print("%-4s | %9.3f | %8.3f | %9.3f | %+7.3f | %9.3f | %+8.3f | %8.3f | %+7.3f | %9.3f | %+8.3f"
              % (label, row["surf"][20.0], row["surf"][50.0], row["surf"][150.0], row["d"][150.0],
                 row["cent"], row["d_cent"], row["x_mass"], row["x_mass"] - REF_X_MASS_PP,
                 row["grad"], row["d_grad"]))
    print("")
    delta = {k: a[k] - b[k] for k in ("cent", "x_mass", "grad")}
    delta["d20"] = a["d"][20.0] - b["d"][20.0]
    delta["d50"] = a["d"][50.0] - b["d"][50.0]
    delta["d150"] = a["d"][150.0] - b["d"][150.0]
    print("DELTA = KDH - KR: d20 %+0.3f / d50 %+0.3f / d150 %+0.3f K, centre %+0.3f K, X_mass %+0.3f pp,"
          " gradient %+0.3f K" % (delta["d20"], delta["d50"], delta["d150"], delta["cent"],
                                  delta["x_mass"], delta["grad"]))

    ok_cfg, cfg_text = surgery(args.base_config, args.arm_config)
    print("")
    print("KDH-P0 config surgery: %s (%s)" % ("PASS" if ok_cfg else "FAIL", cfg_text))
    print("KDH-P0 structural leg: run field_bitwise_diff.py --arm KDH=%s --base KR=%s --t 20"
          % (arm["dir"], base["dir"]))
    print("         (bitwise result is reported by that tool; this judge records the surgery half)")

    p1 = abs(a["d"][150.0]) <= SURF_BAND
    p2 = abs(a["d_cent"]) <= CENTRE_BAND
    p3 = abs(a["x_mass"] - REF_X_MASS_PP) <= XMASS_PP
    early = max(abs(a["d"][20.0]), abs(a["d"][50.0]))
    p4 = early <= EARLY_BAND
    p5 = abs(a["d_grad"]) <= GRAD_BAND
    print("")
    print("KDH-P1 %s (surface@150 %+0.2f K, band %0.0f; KR %+0.2f)" % ("PASS" if p1 else "FAIL", a["d"][150.0], SURF_BAND, b["d"][150.0]))
    print("KDH-P2 %s (centre %+0.2f K, band %0.0f; KR %+0.2f)" % ("PASS" if p2 else "FAIL", a["d_cent"], CENTRE_BAND, b["d_cent"]))
    print("KDH-P3 %s (X_mass %+0.2f pp, band %0.0f; KR %+0.2f)" % ("PASS" if p3 else "FAIL", a["x_mass"] - REF_X_MASS_PP, XMASS_PP, b["x_mass"] - REF_X_MASS_PP))
    print("KDH-P4 %s (early %+0.2f K, band %0.0f; KR early %+0.2f)" % ("PASS" if p4 else "FAIL", early, EARLY_BAND, max(abs(b["d"][20.0]), abs(b["d"][50.0]))))
    print("KDH-P5 %s (gradient %+0.2f K, band %0.0f; KR %+0.2f)" % ("PASS" if p5 else "FAIL", a["d_grad"], GRAD_BAND, b["d_grad"]))

    leg_b = (a["d"][150.0] - b["d"][150.0]) > LEG_B_K
    leg_c = a["d_cent"] > LEG_C_K
    print("")
    print("refutation A (20 s bitwise): see field_bitwise_diff above; nonzero there voids the arm")
    print("refutation B (surface@150 worse than KR by %+0.2f K, limit +%0.0f): %s"
          % (delta["d150"], LEG_B_K, "TRIGGERED" if leg_b else "clear"))
    print("refutation C (centre %+0.2f K > +%0.0f): %s" % (a["d_cent"], LEG_C_K, "TRIGGERED" if leg_c else "clear"))
    adoptable = ok_cfg and p1 and p2 and p3 and p4 and p5 and not leg_b and not leg_c
    print("VERDICT %s" % ("ADOPTABLE" if adoptable else "NOT ADOPTABLE"))
    return 0 if adoptable else 1


if __name__ == "__main__":
    sys.exit(main())
