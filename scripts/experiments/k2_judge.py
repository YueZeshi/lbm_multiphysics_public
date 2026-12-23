"""Judge the K2 diagnostic arm (solid conductivity x2) against its co05 base.

Role:
    Mechanically evaluates the criteria pre-registered in
    docs/design/acceptance_rescoping_2026-11-23.md section 8.59.4 for the K2 arm
    (T783_ks2_3d150_fv.yaml = co05 with the three solid-species conductivities
    doubled): the conductivity self-check K2-P0 (mixture ratio from the frame's
    own species fields plus a divergence check that the knob actually moved the
    field), the four surface/centre criteria K2-P1..K2-P4 measured as
    DELTA = arm - base on the same d = ours - reference convention cb_judge uses,
    and the three falsification legs A (axis closed), B (live knob but needs a
    physical k_eff basis) and C (trade against the centre).
Callers:
    operator (acceptance work, audit 5.185); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from cb_judge import frame_mass, no_teeth, surface_point
from ref_shape_judge import at_time, center_csv, frame_root, read_ref, read_sampling
from surface_depth_profile import find_frame, parse_leg

REF_DIR = Path("data/reference/park_macro_tga/783K/of3d")
SCALED = ("wood", "intermediate", "char")
FIX_SPECIES = ("wood", "intermediate", "char", "moisture")
# thermal.conductivity of the three scaled species, base (co05) and arm (K2).
K_BASE = {"wood": 0.2046, "intermediate": 0.0936, "char": 0.0936}
K_ARM = {"wood": 0.4092, "intermediate": 0.1872, "char": 0.1872}


def k_mixture_ratio(leg):
    """Volume-mean ratio of the mixture conductivity arm/base on one frame.

    Uses the frame's own species fields, so the mixture formula of
    src/LBM/LBM3D/_thermal.py:86-97 is evaluated on real data rather than on the
    yaml values. Moisture carries no thermal block (OI-24 fallback to the
    field-level value) and is left out of both numerator and denominator, which
    makes the ratio an upper bound for the true in-kernel ratio.
    """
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
            # Same arithmetic as the kernel: kappa = sum_fix k_i * S_i / rhos.
            num += float((K_ARM[name] * s / rhos).sum())
            den += float((K_BASE[name] * s / rhos).sum())
    if den <= 0.0:
        return None
    return num / den


def max_abs_diff(leg_a, leg_b, t, tol):
    """max |TS - TS| between two legs on the frame nearest t (knob-is-live check)."""
    try:
        pa, _ = find_frame(frame_root(leg_a), t, leg_a["dt"], tol)
        pb, _ = find_frame(frame_root(leg_b), t, leg_b["dt"], tol)
    except SystemExit:
        return None
    with np.load(pa) as da, np.load(pb) as db:
        if "TS_S" not in da.files or "TS_S" not in db.files:
            return None
        a = np.asarray(da["TS_S"], dtype=np.float64)
        b = np.asarray(db["TS_S"], dtype=np.float64)
    if a.shape != b.shape:
        return None
    return float(np.abs(a - b).max()) * 2050.0


def read_leg(leg, args, ref, cache):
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
    ap.add_argument("--arm", required=True,
                    help="LABEL=DIR:FMT:DX:DT of the K2 leg")
    ap.add_argument("--ref", default=str(REF_DIR))
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--centre-z", type=float, default=0.150)
    ap.add_argument("--d50-low", type=float, default=-14.0)
    ap.add_argument("--d50-high", type=float, default=-8.0)
    ap.add_argument("--d150-cap", type=float, default=-20.0)
    ap.add_argument("--d20-low", type=float, default=-6.0)
    ap.add_argument("--d20-high", type=float, default=-3.0)
    ap.add_argument("--leg-a", type=float, default=4.0, help="|DELTA d50| below this closes the axis")
    ap.add_argument("--leg-b", type=float, default=15.0, help="|DELTA d50| above this demands k_eff physics")
    ap.add_argument("--centre-band", type=float, default=8.0)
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
    print("reference surface@20/50/150 = %.2f / %.2f / %.2f K, centre %.2f K, gradient %.2f K"
          % (ref[20.0], ref[50.0], ref[150.0], ref["centre"], ref["grad"]))
    print()

    cache = {}
    got = {}
    for leg in (base_leg, arm_leg):
        res = read_leg(leg, args, ref, cache)
        if res is None:
            no_teeth("leg %s has no frame near 20/50/150 s or no centre sample" % leg["label"])
        got[leg["label"]] = res
        print("leg %-6s surface %.2f (%+.2f) / %.2f (%+.2f) / %.2f (%+.2f)  centre %.2f (%+.2f)  X %.2f %% (%+.2f pp)"
              % (leg["label"], res["surf"][20.0], res["d"][20.0], res["surf"][50.0], res["d"][50.0],
                 res["surf"][150.0], res["d"][150.0], res["cent"], res["d_cent"],
                 res["x_mass"], res["x_mass"] - 42.53))
    print()

    b = got[base_leg["label"]]
    a = got[arm_leg["label"]]
    delta = {
        "d20": a["d"][20.0] - b["d"][20.0],
        "d50": a["d"][50.0] - b["d"][50.0],
        "d150": a["d"][150.0] - b["d"][150.0],
        "centre": a["d_cent"] - b["d_cent"],
        "grad": a["d_grad"] - b["d_grad"],
        "x": a["x_mass"] - b["x_mass"],
    }
    print("DELTA (arm - base): d20 %+.2f  d50 %+.2f  d150 %+.2f  centre %+.2f  grad %+.2f  X %+.2f pp"
          % (delta["d20"], delta["d50"], delta["d150"], delta["centre"], delta["grad"], delta["x"]))

    ratio = k_mixture_ratio(arm_leg)
    live = max_abs_diff(arm_leg, base_leg, 20.0, args.tol)
    p0 = (ratio is not None and 1.8 <= ratio <= 2.2 and live is not None and live > 0.5)
    print("K2-P0 %s (mixture k ratio %s in [1.8, 2.2]; max|dTS|@20s %s > 0.5 K)"
          % ("PASS" if p0 else "FAIL",
             "-" if ratio is None else "%.3f" % ratio,
             "-" if live is None else "%.3f" % live))
    p1 = args.d50_low <= delta["d50"] <= args.d50_high
    p2 = delta["d150"] <= -3.0 and a["d"][150.0] >= args.d150_cap
    p3 = delta["centre"] >= 2.0
    p4 = args.d20_low <= delta["d20"] <= args.d20_high
    print("K2-P1 %s (DELTA d50 %+.2f in [%+.1f, %+.1f])"
          % ("PASS" if p1 else "FAIL", delta["d50"], args.d50_low, args.d50_high))
    print("K2-P2 %s (DELTA d150 %+.2f <= -3 and arm d150 %+.2f >= %+.1f)"
          % ("PASS" if p2 else "FAIL", delta["d150"], a["d"][150.0], args.d150_cap))
    print("K2-P3 %s (DELTA centre %+.2f >= +2)" % ("PASS" if p3 else "FAIL", delta["centre"]))
    print("K2-P4 %s (DELTA d20 %+.2f in [%+.1f, %+.1f])"
          % ("PASS" if p4 else "FAIL", delta["d20"], args.d20_low, args.d20_high))
    print()

    legs = []
    if abs(delta["d50"]) < args.leg_a:
        legs.append("A")
        print("FALSIFY A fires (|DELTA d50| %.2f < %.1f): 50 s surface excess is NOT a conduction shortfall; "
              "the conduction axis is closed, next candidate = spatial distribution of gas-solid exchange + OI-44"
              % (abs(delta["d50"]), args.leg_a))
    if abs(delta["d50"]) >= args.leg_b:
        legs.append("B")
        print("FALSIFY B fires (|DELTA d50| %.2f >= %.1f): conduction is a live knob, but k x 2 needs a physical "
              "k_eff basis (bed correlation or in-pore radiation) before it can be called parity"
              % (abs(delta["d50"]), args.leg_b))
    if abs(a["d"][50.0]) <= 30.0 and abs(a["d_cent"]) > args.centre_band:
        legs.append("C")
        print("FALSIFY C fires (d50 %+.2f inside the band but centre %+.2f leaves +/-%.1f): TRADE, "
              "the axis cannot be used alone" % (a["d"][50.0], a["d_cent"], args.centre_band))
    if not legs:
        print("FALSIFY legs: none fires")
    print()
    scored = [p0, p1, p2, p3, p4]
    print("K2 overall: %d/%d criteria, verdict %s"
          % (sum(1 for s in scored if s), len(scored),
             "SUPPORTED" if all(scored) else "NOT SUPPORTED"))
    return 0 if all(scored) else 1


if __name__ == "__main__":
    sys.exit(main())
