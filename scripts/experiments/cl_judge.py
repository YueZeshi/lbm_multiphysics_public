"""Judge the CL-1 protocol-identification arm (design 8.40).

Role:
    Machine-judges design 8.40 CR-1: the arm turns re-emission off and sets the
    band gain to 0.4698 (P_abs 20.30 W); R(150) identifies the emission term and
    S(150) identifies the absorbed dose, so those two are reported as
    identification quantities. Everything else (CL-P1..CL-P7) is a pre-registered
    test that was NOT used in the fit -- that is what makes the identification
    falsifiable.
Callers:
    operators only (``python scripts/experiments/cl_judge.py --leg CL1=DIR:3d:1.0e-3:2.5e-3``).
    No production code imports this module.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cb_judge
import cr_judge
import early_shape_scaling as ess
from surface_depth_profile import parse_leg

# Reference columns (data/reference/park_macro_tga/783K/of3d, equatorial probe r=12.2 mm
# at 0.5 mm depth; the audit 5.153.39 mid-radius band; mass_yields for X).
REF_SURF20 = 455.81
REF_SURF50 = 574.19
REF_SURF150 = 756.56
REF_MID150 = 583.135
REF_CTR150 = 532.085
REF_X = 42.53
REF_CELL150 = 629.217
REF_R150 = 1.393
REF_R20 = 2.048

# Bands, copied from design 8.40.4 (written before any CL-1 reading).
B_P1 = 25.0
B_P2 = 15.0
B_P3 = 15.0
B_P4 = 4.0
B_P5 = 30.0
B_P6 = 30.0
B_P7 = 0.07
# Identification bands (design 8.40.3).
B_R150 = 0.07
B_S150 = 0.06

TAMB = 305.0

# Arm-specific pre-registrations (design 8.42 CL-2, 8.43 CL-3). Every number in this
# block was written down before its arm ran; the g1 column is the audit's reading of
# the SAME estimator this file uses (surface_point / cr_judge.mid / ess cell mean).
REF_CELL20 = 378.643         # of3d mass_yields.csv Ts_avg_K at 20 s (cell-count mean)
G1_SURF20 = 490.91           # surface_point @20 s, runs/_oi42g1
G1_SURF150 = 742.32          # surface_point @150 s, runs/_oi42g1
G1_MID150 = 583.44           # cr_judge.mid @150 s, runs/_oi42g1
G1_R150 = 1.220
G1_R20 = 2.016
G1_S20 = 1.226
C2_S20 = (1.20, 1.26)        # 8.42.2 C2-P3: total dose fixed => the scale must not move
C2_R150_MIN = 1.30           # C2-P2 pass floor
C2_R150_TARGET = 1.36        # C2-P2 target
C2_R150_FALSIFIER = 1.26     # design 8.42.2 falsifier: depth is NOT the shape knob
C2_MID_TOL = 8.0             # C2-P5
C2_SURF150_MAX = 800.0       # C2-P4 upper guard
C2_R20_BAND = (1.95, 2.15)   # C-B4c, recorded for the DEPTH-TRADE branch
C3_DR_ADDITIVE = 0.04        # 8.43 C3-I1
C3_DR_INTERACTION = 0.02
C3_DSURF_MIN = 5.0           # 8.43 C3-I2


def ratio(surface, cell_mean, reference=None):
    """Dimensionless shape ratio (T_surf - 305)/(T_mean - 305), audit 5.155."""
    denom = cell_mean - TAMB
    if abs(denom) < 1e-9:
        return float("nan")
    mine = (surface - TAMB) / denom
    if reference is None:
        return mine
    return mine, (reference - TAMB) / denom


def read_arm(specs, tol, dx):
    """One arm: surface (equatorial point), mid band, centre, cell mean, X, R(20), R(150)."""
    legs = {s["label"]: [] for s in specs}
    for s in specs:
        legs[s["label"]].append(s)
    out = {}
    for label, group in legs.items():
        rec = {"label": label}
        for t in (20.0, 50.0, 150.0):
            path = None
            stats = None
            surf = None
            for leg in group:
                try:
                    solid, ts, path, stamp = cr_judge.nearest_frame([leg], t, tol)
                except SystemExit:
                    continue
                stats = ess.frame_stats(path, leg["dx"], cr_judge.CENTRE, cr_judge.RADIUS)
                surf = cb_judge.surface_point(leg, t, argparse.Namespace(tol=tol, centre_z=0.150))
                rec["path%d" % int(t)] = path.name
                break
            if stats is None:
                cb_judge.no_teeth("%s: no frame within %.1f s of t=%.0f s" % (label, tol, t))
            rec["surface%d" % int(t)] = surf
            rec["cell%d" % int(t)] = stats["cell_mean"]
            rec["band%d" % int(t)] = stats["surface"]
            rec["centre%d" % int(t)] = stats["centre"]
            if t == 150.0:
                solid, ts, _, _ = cr_judge.nearest_frame(group, t, tol)
                rec["mid150"], rec["mid_n"] = cr_judge.mid(solid, ts, group[0]["dx"])
                rec["skin150"], rec["skin_n"] = cr_judge.skin(solid, ts, group[0]["dx"])
        rec["r20"] = ratio(rec["band20"], rec["cell20"])
        rec["r150"] = ratio(rec["band150"], rec["cell150"])
        # Scale S(t) is defined on the (T - 305) excess (design 8.37.2), NOT on the raw
        # ratio: the raw ratio moves +0.05 on park6 for free and would pass a band that
        # the audit's own reading (S(150) = 1.096) calls FAIL.
        rec["s150"] = ((rec["cell150"] - TAMB) / (REF_CELL150 - TAMB)
                       if rec.get("cell150") is not None else None)
        rec["s20"] = ((rec["cell20"] - TAMB) / (REF_CELL20 - TAMB)
                      if rec.get("cell20") is not None else None)
        ns = argparse.Namespace(tol=tol, centre_z=0.150)
        m0, _ = cb_judge.frame_mass(group[0], 0.0, ns)
        m150, _ = cb_judge.frame_mass(group[0], 150.0, ns)
        rec["m0"] = m0
        rec["x150"] = (None if (not m0 or m150 is None)
                       else 100.0 * (m0 - m150) / m0)
        out[label] = rec
    return out


def judge(rec):
    """CL-P1..CL-P7 (design 8.40.4) plus the two identification quantities."""
    rows = []

    def add(cid, what, value, target, band, more_is_fail=True):
        if value is None:
            rows.append((cid, what, None, target, band, "NO DATA"))
            return False
        d = value - target
        ok = abs(d) <= band
        rows.append((cid, what, value, target, d, "PASS" if ok else "FAIL"))
        return ok

    ok1 = add("CL-P1", "surface @150 s", rec.get("surface150"), REF_SURF150, B_P1)
    ok2 = add("CL-P2", "mid radius @150 s", rec.get("mid150"), REF_MID150, B_P2)
    ok3 = add("CL-P3", "particle centre @150 s", rec.get("centre150"), REF_CTR150, B_P3)
    ok4 = add("CL-P4", "X_mass @150 s [%]", rec.get("x150"), REF_X, B_P4)
    ok5 = add("CL-P5", "surface @20 s", rec.get("surface20"), REF_SURF20, B_P5)
    ok6 = add("CL-P6", "surface @50 s", rec.get("surface50"), REF_SURF50, B_P6)
    ok7 = add("CL-P7", "R(20)", rec.get("r20"), REF_R20, B_P7 * REF_R20)

    rows.append(("--", "R(150) identification", rec.get("r150"), REF_R150,
                 rec.get("r150") - REF_R150 if rec.get("r150") is not None else None,
                 "in band" if rec.get("r150") is not None and abs(rec["r150"] - REF_R150) <= B_R150 * REF_R150 else "OUT"))
    rows.append(("--", "S(150) identification", rec.get("s150"), 1.0,
                 rec.get("s150") - 1.0 if rec.get("s150") is not None else None,
                 "in band" if rec.get("s150") is not None and abs(rec["s150"] - 1.0) <= B_S150 else "OUT"))
    rows.append(("--", "S(20) (C-B4a band .94-1.06)", rec.get("s20"), 1.0,
                 rec.get("s20") - 1.0 if rec.get("s20") is not None else None,
                 "in band" if rec.get("s20") is not None and abs(rec["s20"] - 1.0) <= B_S150 else "OUT"))
    return rows, all((ok1, ok2, ok3, ok4, ok5, ok6, ok7))


def _row(cid, what, value, target, verdict, delta=None):
    v = float("nan") if value is None else value
    t = float("nan") if target is None else target
    d = (v - t) if (delta is None and target is not None and value is not None) else (
        float("nan") if delta is None else delta)
    return (cid, what, v, t, d, verdict)


def band_verdict(value, lo, hi):
    if value is None:
        return "NO DATA"
    return "PASS" if (lo <= value <= hi) else "FAIL"


def judge_c2(rec):
    """C2-P2..C2-P6 (design 8.42.2). C2-P1 is the band-gain identity: it lives in the
    arm's own config, so reemission_power.py judges it, not this file."""
    rows, ok = [], []

    v = rec.get("r150")
    verdict = "NO DATA" if v is None else ("PASS" if v >= C2_R150_MIN else "FAIL")
    rows.append(_row("C2-P2", "R(150) >= %.2f (target %.2f)" % (C2_R150_MIN, C2_R150_TARGET),
                     v, C2_R150_MIN, verdict))
    ok.append(verdict == "PASS")

    v = rec.get("s20")
    verdict = band_verdict(v, *C2_S20)
    rows.append(_row("C2-P3", "S(20) in [%.2f, %.2f]" % C2_S20, v, G1_S20, verdict))
    ok.append(verdict == "PASS")

    v = rec.get("surface150")
    if v is None:
        verdict = "NO DATA"
    elif v > C2_SURF150_MAX:
        verdict = "FAIL (over %.0f K)" % C2_SURF150_MAX
    elif v > G1_SURF150:
        verdict = "PASS"
    else:
        verdict = "FAIL (no move vs g1)"
    rows.append(_row("C2-P4", "surface @150 s > g1 %.2f K" % G1_SURF150, v, REF_SURF150, verdict))
    ok.append(verdict == "PASS")

    v = rec.get("mid150")
    verdict = "NO DATA" if v is None else ("PASS" if abs(v - G1_MID150) <= C2_MID_TOL else "FAIL")
    rows.append(_row("C2-P5", "mid @150 s within %.1f K of g1" % C2_MID_TOL, v, G1_MID150, verdict))
    ok.append(verdict == "PASS")

    rows.append(_row("C2-P6a", "record surface @20 s (g1 %.2f)" % G1_SURF20,
                     rec.get("surface20"), None, "record"))
    rows.append(_row("C2-P6b", "record R(20) in [%.2f, %.2f]" % C2_R20_BAND, rec.get("r20"), None,
                     band_verdict(rec.get("r20"), *C2_R20_BAND)))
    return rows, all(ok)


def falsifiers_c2(rec):
    """Design 8.42.2 branches: the falsifier and DEPTH-TRADE."""
    out = []
    r150, r20 = rec.get("r150"), rec.get("r20")
    if r150 is None:
        out.append("FALSIFIER: no R(150) -- the depth hypothesis was not tested")
        return out
    if r150 < C2_R150_FALSIFIER:
        out.append("FALSIFIER TRIGGERED: R(150)=%.3f < %.2f => deposition depth is NOT the "
                   "shape knob; next candidate = spatial distribution of the gas-solid "
                   "exchange (net -7.93 W @150 s) + OI-44" % (r150, C2_R150_FALSIFIER))
    elif r150 < C2_R150_MIN:
        out.append("FALSIFIER TRIGGERED: R(150)=%.3f < %.2f (pass floor)" % (r150, C2_R150_MIN))
    else:
        out.append("FALSIFIER NOT TRIGGERED: R(150)=%.3f >= %.2f" % (r150, C2_R150_MIN))
    if r20 is not None and r20 > C2_R20_BAND[1] and r150 >= C2_R150_MIN:
        out.append("DEPTH-TRADE: R(20)=%.3f is out of [%.2f, %.2f] while R(150) is in band "
                   "-- one knob cannot fix both" % (r20, C2_R20_BAND[0], C2_R20_BAND[1]))
    return out


def judge_c3(rec3, rec1):
    """C3-I1..C3-I3 (design 8.43): the CL-3 minus CL-1 contrast at equal dose."""
    rows, notes = [], []
    r3, r1 = rec3.get("r150"), rec1.get("r150")
    if r3 is None or r1 is None:
        rows.append(_row("C3-I1", "R(150) contrast", None, None, "NO DATA"))
        return rows, notes
    d = r3 - r1
    if abs(d) >= C3_DR_ADDITIVE:
        verdict = "ADDITIVE (depth still acts at low dose)"
    elif abs(d) <= C3_DR_INTERACTION:
        verdict = "INTERACTION (depth needs high dose)"
    else:
        verdict = "WEAK (between %.2f and %.2f)" % (C3_DR_INTERACTION, C3_DR_ADDITIVE)
    rows.append(_row("C3-I1", "R(150) CL3 - CL1", r3, r1, "%s |d|=%.3f" % (verdict, abs(d)), delta=d))

    s3, s1 = rec3.get("surface150"), rec1.get("surface150")
    if s3 is not None and s1 is not None:
        ds = s3 - s1
        rows.append(_row("C3-I2", "surface @150 s CL3 - CL1 >= %.0f K" % C3_DSURF_MIN, s3, s1,
                         ("PASS" if ds >= C3_DSURF_MIN else "FAIL") + " d=%+.2f K" % ds, delta=ds))
    rows.append(_row("C3-I3", "record S(150) CL3 / CL1", rec3.get("s150"), rec1.get("s150"),
                     "record", delta=None))
    rows.append(_row("C3-I3", "record skin 0-1 mm CL3 / CL1", rec3.get("skin150"), rec1.get("skin150"),
                     "record", delta=None))
    return rows, notes


def print_arm(rec):
    print("%s: frames %s / %s / %s"
          % (rec["label"], rec.get("path20"), rec.get("path50"), rec.get("path150")))
    print("  surface 20/50/150 : %.3f / %.3f / %.3f K"
          % (rec["surface20"], rec["surface50"], rec["surface150"]))
    print("  band    20/150    : %.3f / %.3f K" % (rec["band20"], rec["band150"]))
    print("  cell mean 20/150  : %.3f / %.3f K (ref 150 = %.3f)"
          % (rec["cell20"], rec["cell150"], REF_CELL150))
    print("  mid/centre @150   : %.3f (%d cells) / %.3f K"
          % (rec["mid150"], rec["mid_n"], rec["centre150"]))
    print("  skin 0-1 mm @150  : %.3f K (%d cells)" % (rec["skin150"], rec["skin_n"]))
    print("  X_mass @150       : %s %%"
          % ("n/a" if rec["x150"] is None else "%.4f" % rec["x150"]))
    print("  R(20) / R(150)    : %.4f / %.4f (ref %.3f / %.3f)"
          % (rec["r20"], rec["r150"], REF_R20, REF_R150))
    print("  S(150)            : %.4f" % rec["s150"])


def _print_rows(rows):
    print("  %-7s %-40s %10s %10s %10s  %s"
          % ("id", "quantity", "measured", "target", "delta", "verdict"))
    for cid, what, value, target, delta, verdict in rows:
        if value != value:            # NaN => no data
            print("  %-7s %-40s %10s %10s %10s  %s" % (cid, what, "n/a", "n/a", "n/a", verdict))
        else:
            print("  %-7s %-40s %10.3f %10.3f %+10.3f  %s" % (cid, what, value, target, delta, verdict))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", default=[], required=True,
                    metavar="LABEL=DIR:3d:DX:DT", help="arm to judge, repeatable")
    ap.add_argument("--tol", type=float, default=0.8, help="frame tolerance in seconds")
    ap.add_argument("--arm", choices=("cl1", "cl2", "cl3"), default="cl1",
                    help="which pre-registration to judge (design 8.40 / 8.42 / 8.43)")
    args = ap.parse_args(argv)

    specs = [parse_leg(s) for s in args.leg]
    arms = read_arm(specs, args.tol, specs[0]["dx"])

    if args.arm == "cl3":
        if len(arms) != 2:
            cb_judge.no_teeth("--arm cl3 needs exactly two legs (CL3=... and CL1=...)")
        labels = list(arms)
        k3 = next((k for k in labels if "CL3" in k.upper()), None)
        k1 = next((k for k in labels if "CL1" in k.upper()), None)
        if k3 is None or k1 is None:
            cb_judge.no_teeth("--arm cl3 needs one leg labelled CL3 and one labelled CL1")
        rec3, rec1 = arms[k3], arms[k1]
        for rec in (rec3, rec1):
            print_arm(rec)
        rows, _ = judge_c3(rec3, rec1)
        _print_rows(rows)
        print("OVERALL: see C3-I1 verdict (design 8.43; no single pass/fail bit)")
        return 0

    any_fail = False
    any_arm = False
    for label, rec in arms.items():
        if rec.get("surface20") is None and rec.get("surface150") is None:
            continue
        any_arm = True
        print_arm(rec)
        rows, ok = (judge_c2(rec) if args.arm == "cl2" else judge(rec))
        _print_rows(rows)
        if args.arm == "cl2":
            for line in falsifiers_c2(rec):
                print("  " + line)
        print("  verdict: %s" % ("PASS" if ok else "FAIL"))
        any_fail = any_fail or not ok
        print()
    if not any_arm:
        cb_judge.no_teeth("no arm had a usable frame; refusal to print a verdict")
    print("OVERALL: %s" % ("FAIL" if any_fail else "PASS"))
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
