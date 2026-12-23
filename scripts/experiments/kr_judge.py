"""Judge the KR arm (solid conductivity set to the reference values) against co05.

Role:
    Mechanically evaluates the criteria pre-registered in
    docs/design/acceptance_rescoping_2026-11-23.md section 8.71.3 for the KR arm
    (T783_kr_refk_3d150_fv.yaml = co05 with wood 0.2046 -> 0.341 and
    intermediate/char 0.0936 -> 0.156, i.e. exactly the solid conductivities of
    docs/of/of_reference_case_parameters.yaml): the conductivity self-check
    KR-P0 (mixture ratio from the frame plus the knob-is-live divergence), the
    four parity legs KR-P1..KR-P4 evaluated on d = ours - reference and
    DELTA = arm - base, the configuration surgery check KR-P5, and the three
    falsification legs A (centre leaves the band => k cannot be adopted alone,
    the reaction-enthalpy arm of OI-51 is next), B (C-B2 still > 30 K => the
    early window has no single-knob solution) and C (X moves > 3 pp => TRADE).
Callers:
    operator (acceptance work, audit 5.195 / design 8.71); imported by nothing.
"""

import argparse
import difflib
import sys
from pathlib import Path

import numpy as np
from cb_judge import REF_X_MASS_PP, frame_mass, no_teeth, surface_point
from k2_judge import max_abs_diff
from ref_shape_judge import at_time, center_csv, frame_root, read_ref, read_sampling
from surface_depth_profile import find_frame, parse_leg

REF_DIR = Path("data/reference/park_macro_tga/783K/of3d")
SCALED = ("wood", "intermediate", "char")
# thermal.conductivity of the three species: co05 (base) and KR (reference file).
K_BASE = {"wood": 0.2046, "intermediate": 0.0936, "char": 0.0936}
K_ARM = {"wood": 0.341, "intermediate": 0.156, "char": 0.156}
# 0.341 / 0.2046 = 1.66667; the band in design 8.71.3 is +/-0.02.
K_RATIO = 1.667
# Reference values the criteria are written against (audit 5.195 / design 8.71).
REF_CENTRE = 532.08
REF_GRAD = 224.47
# Two different X live in this battle: REF_X_WOOD is the wood conversion (56.88 %,
# audit 5.194) while read_leg() measures the SOLID MASS loss 1 - m_s/m0, which must be
# compared against REF_X_MASS_PP = 42.53 (audit 5.200.3).  Judging the mass loss against
# the wood conversion silently passes an arm that burns 13.8 pp too much solid.
REF_X_WOOD = 56.88


def k_mixture_ratio(leg):
    """Volume-mean ratio of the mixture conductivity arm/base on the 20 s frame."""
    try:
        path, _stamp = find_frame(frame_root(leg), 20.0, leg["dt"], 0.8)
    except SystemExit:
        return None
    with np.load(path) as d:
        if "rhos" not in d.files:
            return None
        rhos = np.maximum(np.asarray(d["rhos"], dtype=np.float64), 1e-30)
        num = 0.0
        den = 0.0
        for name in SCALED:
            key = "specie_%s_S" % name
            if key not in d.files:
                return None
            s = np.asarray(d[key], dtype=np.float64)
            num += float((K_ARM[name] * s / rhos).sum())
            den += float((K_BASE[name] * s / rhos).sum())
    if den <= 0.0:
        return None
    return num / den


def config_surgery(base_path, arm_path):
    """KR-P5: the two yamls may differ only in the three k lines, name and run paths.

    Returns (ok, detail). The allowed changes are listed literally so a drifted
    arm cannot pass by resembling the base.
    """
    bp = Path(base_path)
    ap = Path(arm_path)
    if not bp.exists() or not ap.exists():
        return None, "missing config file"
    old = bp.read_text(encoding="utf-8").splitlines()
    new = ap.read_text(encoding="utf-8").splitlines()
    diff = [l for l in difflib.unified_diff(old, new, n=0, lineterm="")
            if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    allowed_prefixes = (
        "conductivity: 0.2046", "conductivity: 0.341",
        "conductivity: 0.0936", "conductivity: 0.156",
        "name:",
        "path: runs/_co05", "path: runs/_kr",
        "output_dir: runs/_co05", "output_dir: runs/_kr",
    )
    minus = [l[1:].strip() for l in diff if l.startswith("-")]
    plus = [l[1:].strip() for l in diff if l.startswith("+")]
    bad = [line for line in minus + plus if not line.startswith(allowed_prefixes)]
    return (not bad), "%d changed lines, %d outside the allowed set%s" % (
        len(minus) + len(plus), len(bad), "" if not bad else ": " + "; ".join(bad[:4]))


def read_leg(leg, args, ref):
    """Surface at 20/50/150 s (equatorial point), centre at 150 s, X_mass at 150 s."""
    surf = {}
    for t in (20.0, 50.0, 150.0):
        surf[t] = surface_point(leg, t, args)
    base = Path(leg["dir"])
    cent = at_time(read_sampling(center_csv(base)), 150.0, args.tol)
    m0 = frame_mass(leg, 0.0, args)[0]
    m150 = frame_mass(leg, 150.0, args)[0]
    if any(surf[t] is None for t in surf) or cent is None or m0 in (None, 0.0) or m150 is None:
        return None
    x_mass = 100.0 * (1.0 - m150 / m0)
    return {
        "surf": surf,
        "d": {t: surf[t] - ref[t] for t in surf},
        "cent": cent,
        "d_cent": cent - ref["centre"],
        "grad": surf[150.0] - cent,
        "d_grad": (surf[150.0] - cent) - ref["grad"],
        "x_mass": x_mass,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="co05=runs/_co05:3d:1e-3:2.5e-3",
                    help="LABEL=DIR:FMT:DX:DT of the co05 base leg")
    ap.add_argument("--arm", required=True, help="LABEL=DIR:FMT:DX:DT of the KR leg")
    ap.add_argument("--ref", default=str(REF_DIR))
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--centre-z", type=float, default=0.150)
    ap.add_argument("--base-config",
                    default="configs/park6_3d_2026-11-01/parity/T783_co05_3d150_fv.yaml")
    ap.add_argument("--arm-config",
                    default="configs/park6_3d_2026-11-01/parity/T783_kr_refk_3d150_fv.yaml")
    ap.add_argument("--ratio-tol", type=float, default=0.02)
    ap.add_argument("--band", type=float, default=30.0, help="C-B2 surface band")
    ap.add_argument("--centre-band", type=float, default=10.0, help="C-B1 centre band, also falsify A")
    ap.add_argument("--x-band", type=float, default=3.0, help="KR-P3 / falsify C, in pp")
    ap.add_argument("--grad-band", type=float, default=30.0, help="C-B3 gradient band")
    args = ap.parse_args(argv)

    ref_path = Path(args.ref)
    rows_s = read_ref(ref_path / "temperature_probes_1s.csv", 6)
    rows_c = read_ref(ref_path / "temperature_probes_1s.csv", 4)
    ref = {t: at_time(rows_s, t, args.tol) for t in (20.0, 50.0, 150.0)}
    ref["centre"] = at_time(rows_c, 150.0, args.tol)
    if ref[150.0] is None or ref["centre"] is None:
        no_teeth("reference has no sample near t = 150 s")
    ref["grad"] = ref[150.0] - ref["centre"]
    # The anchors are pre-registered numbers; if the CSV disagrees the constants drifted.
    if abs(ref["centre"] - REF_CENTRE) > 1.0:
        no_teeth("reference centre %.2f K drifted from the pinned %.2f K" % (ref["centre"], REF_CENTRE))
    if abs(ref["grad"] - REF_GRAD) > 1.0:
        no_teeth("reference gradient %.2f K drifted from the pinned %.2f K" % (ref["grad"], REF_GRAD))

    base_leg = parse_leg(args.base)
    arm_leg = parse_leg(args.arm)
    print("SIGN: d = ours - reference (positive => we are hotter); DELTA = arm - base")
    print("reference surface@20/50/150 = %.2f / %.2f / %.2f K, centre %.2f K, gradient %.2f K"
          % (ref[20.0], ref[50.0], ref[150.0], ref["centre"], ref["grad"]))
    print("reference X_mass = %.2f %% (1 - m_total_m0 = 1 - 0.574698, mass_yields 150 s)"
          % REF_X_MASS_PP)
    print("reference wood conversion X_wood = %.2f %% (audit 5.194) -- a DIFFERENT quantity"
          % REF_X_WOOD)
    print("KR conductivity ratio target %.3f +/- %.3f (wood 0.341 / 0.2046)" % (K_RATIO, args.ratio_tol))
    print()

    got = {}
    for leg in (base_leg, arm_leg):
        res = read_leg(leg, args, ref)
        if res is None:
            no_teeth("leg %s has no frame near 20/50/150 s or no centre sample" % leg["label"])
        got[leg["label"]] = res
        print("leg %-6s surface %.2f (%+.2f) / %.2f (%+.2f) / %.2f (%+.2f)  centre %.2f (%+.2f)  Xmass %.2f %%  grad %.2f"
              % (leg["label"], res["surf"][20.0], res["d"][20.0], res["surf"][50.0], res["d"][50.0],
                 res["surf"][150.0], res["d"][150.0], res["cent"], res["d_cent"],
                 res["x_mass"], res["grad"]))
    print()

    b = got[base_leg["label"]]
    a = got[arm_leg["label"]]
    print("DELTA (arm - base): d20 %+.2f  d50 %+.2f  d150 %+.2f  centre %+.2f  grad %+.2f  Xmass %+.2f pp"
          % (a["d"][20.0] - b["d"][20.0], a["d"][50.0] - b["d"][50.0], a["d"][150.0] - b["d"][150.0],
             a["d_cent"] - b["d_cent"], a["d_grad"] - b["d_grad"], a["x_mass"] - b["x_mass"]))
    print()

    ratio = k_mixture_ratio(arm_leg)
    live = max_abs_diff(arm_leg, base_leg, 20.0, args.tol)
    p0 = (ratio is not None and abs(ratio - K_RATIO) <= args.ratio_tol
          and live is not None and live > 0.5)
    print("KR-P0 %s (mixture k ratio %s vs %.3f +/- %.3f; max|dTS|@20s %s > 0.5 K)"
          % ("PASS" if p0 else "FAIL",
             "-" if ratio is None else "%.4f" % ratio, K_RATIO, args.ratio_tol,
             "-" if live is None else "%.3f" % live))
    p1 = abs(a["d"][20.0]) <= args.band and abs(a["d"][50.0]) <= args.band
    print("KR-P1 %s (|d20| %.2f and |d50| %.2f <= %.1f)"
          % ("PASS" if p1 else "FAIL", abs(a["d"][20.0]), abs(a["d"][50.0]), args.band))
    p2 = abs(a["d_cent"]) <= args.centre_band
    print("KR-P2 %s (centre %+.2f at %.2f K, band +/-%.1f)"
          % ("PASS" if p2 else "FAIL", a["d_cent"], a["cent"], args.centre_band))
    p3 = abs(a["x_mass"] - REF_X_MASS_PP) <= args.x_band
    print("KR-P3 %s (X_mass %.2f %% vs %.2f, band +/-%.1f pp)"
          % ("PASS" if p3 else "FAIL", a["x_mass"], REF_X_MASS_PP, args.x_band))
    p4 = abs(a["d_grad"]) <= args.grad_band
    print("KR-P4 %s (gradient %+.2f K, band +/-%.1f)"
          % ("PASS" if p4 else "FAIL", a["d_grad"], args.grad_band))
    ok5, detail5 = config_surgery(args.base_config, args.arm_config)
    p5 = bool(ok5)
    print("KR-P5 %s (config surgery: %s)" % ("PASS" if p5 else "FAIL", detail5))
    print()

    legs = []
    if abs(a["d_cent"]) > args.centre_band:
        legs.append("A")
        print("FALSIFY A fires (centre %+.2f leaves +/-%.1f): k cannot be adopted alone; the"
              % (a["d_cent"], args.centre_band))
        print("  reference k and our reaction enthalpies disagree (audit 5.195.3: 0.73x endothermic,")
        print("  1.43x exothermic, and its char step is thermoneutral) => next arm is the DH arm of OI-51")
    if abs(a["d"][20.0]) > args.band or abs(a["d"][50.0]) > args.band:
        legs.append("B")
        print("FALSIFY B fires (d20 %+.2f, d50 %+.2f): k is not the early lever either; with the depth"
              % (a["d"][20.0], a["d"][50.0]))
        print("  family closed by design 8.70 the early window has no single-knob solution => path B of design 8.69.5")
    if abs(a["x_mass"] - REF_X_MASS_PP) > args.x_band:
        legs.append("C")
        print("FALSIFY C fires (X_mass %.2f %% vs %.2f): TRADE, k accelerates the conversion"
              % (a["x_mass"], REF_X_MASS_PP))
    if not legs:
        print("FALSIFY legs: none fires")
    print()
    scored = [p0, p1, p2, p3, p4, p5]
    print("KR overall: %d/%d criteria, verdict %s"
          % (sum(1 for s in scored if s), len(scored),
             "ADOPTABLE" if all(scored) else "NOT ADOPTABLE"))
    return 0 if all(scored) else 1


if __name__ == "__main__":
    sys.exit(main())
