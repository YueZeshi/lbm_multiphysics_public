"""Judge CR-P1..CR-P5 (the capacity-book arm of design section 8.33).

Role:
    Compares the CR1/CR2 capacity-book legs against their thin-band twin and
    evaluates the five criteria pre-registered before any CR reading existed:
    CR-P1 the 0-1 mm skin temperature must move more than 5 K in at least one
    leg, CR-P2 the mid-radius solid (r = 6.25 mm) must stay within 8 K in both,
    CR-P3 the 20 s surface must move toward the 455.81 K reference and CR2 must
    land at or below 470 K, CR-P4 the 150 s surface must move toward 756.56 K
    and stay below the 800 K overshoot veto, CR-P5 the two capacity multiples
    must give the same sign of response at both times (one mechanism, not a
    knob), CR-P6 (added before the readings, design 8.34.6) the 150 s skin must
    get at least 5 K warmer in one leg while the mid radius stays inside the
    CR-P2 band, because the capacity books only diverge after burnout and the
    late-time claim has to carry its own falsifier.  All temperatures are
    solid-volume-weighted band means except the
    surface, which is the nearest solid cell to r = 12.2 mm in the equatorial
    plane (design 8.24.1).  The 20 s surface falls back to the sampler CSV when the
    frame was thinned away, and the table prints which source each leg used.
Callers:
    operator (acceptance work, audit 5.153; CR queue writes the deck); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from cb_judge import no_teeth, surface_csv, surface_point
from ref_shape_judge import frame_root
from surface_depth_profile import find_frame, parse_leg

V_REF, V_SCALE = 250.0, 2050.0
CENTRE = (0.0265, 0.0265, 0.150)
RADIUS = 0.0127
REF_SURF20 = 455.81
REF_SURF150 = 756.56
OVERSHOOT = 800.0


def nearest_frame(legs, t, tol):
    """First frame near t over the leg directories of one label (a trimmed leg
    may only keep some times, so a 20 s slice can sit in a second directory)."""
    last = None
    for leg in legs:
        try:
            path, stamp = find_frame(frame_root(leg), t, leg["dt"], tol)
        except SystemExit as exc:
            last = exc
            continue
        with np.load(path) as d:
            fields = {k: np.asarray(d[k], dtype=np.float64) for k in ("solid", "TS_S")}
        ts = V_REF + V_SCALE * fields["TS_S"]
        return fields["solid"], ts, path, stamp
    raise SystemExit(str(last))


def band_mean(solid, ts, dx, r_lo, r_hi):
    """Solid-volume-weighted mean temperature over r_lo <= r < r_hi (metres)."""
    nx, ny, nz = solid.shape
    ax = (np.arange(nx) + 0.5) * dx - CENTRE[0]
    ay = (np.arange(ny) + 0.5) * dx - CENTRE[1]
    az = (np.arange(nz) + 0.5) * dx - CENTRE[2]
    r = np.sqrt(ax[:, None, None] ** 2 + ay[None, :, None] ** 2 + az[None, None, :] ** 2)
    mask = (solid > 0.0) & (r >= r_lo) & (r < r_hi)
    w = solid[mask]
    if w.size == 0:
        return None, 0
    return float((ts[mask] * w).sum() / w.sum()), int(w.size)


def skin(solid, ts, dx):
    """The 0-1 mm skin band: depth = R - r in [0, 1 mm)."""
    return band_mean(solid, ts, dx, RADIUS - 1.0e-3, RADIUS + 1.0e-6)


def mid(solid, ts, dx):
    """The mid-radius band, r = 6.25 mm +/- 0.5 mm (audit 5.153.39)."""
    return band_mean(solid, ts, dx, 6.25e-3 - 0.5e-3, 6.25e-3 + 0.5e-3)


def surface_at(legs, t, args):
    """Surface reading at t: equatorial frame cell first, sampler CSV as fallback.

    audit 5.170.6: the g1 twin lost its 20 s frame to ckpt thinning, so the base side of
    CR-P3/CR-P5 had no surface read and the whole leg exited NO TEETH.  The sampler writes
    one row per second and survives trimming, and cb_judge already falls back to it for the
    early history, so this reads the same pair in the same order and reports which one it
    used (a mixed frame/CSV pair is visible in the table instead of hiding in the code).
    """
    for leg in legs:
        surf = surface_point(leg, t, args)
        if surf is not None:
            return surf, "frame"
    for leg in legs:
        surf = surface_csv(Path(leg["dir"]), t, args.tol)
        if surf is not None:
            return surf, "csv"
    return None, "none"


def read_leg(legs, args):
    out = {}
    for t in (20.0, 150.0):
        surf, src = surface_at(legs, t, args)
        rec = {"surface": surf, "surface_src": src}
        if t == 150.0:
            solid, ts, path, stamp = nearest_frame(legs, t, args.tol)
            rec["path"] = path.name
            rec["stamp"] = stamp
            rec["skin"], rec["skin_n"] = skin(solid, ts, legs[0]["dx"])
            rec["mid"], rec["mid_n"] = mid(solid, ts, legs[0]["dx"])
        out[t] = rec
    missing = [t for t in (20.0, 150.0) if out[t]["surface"] is None]
    if missing:
        no_teeth("%s: no surface reading at %s (frames and sampler CSV both empty)"
                 % (legs[0]["label"], missing))
    if out[150.0]["skin"] is None or out[150.0]["mid"] is None:
        no_teeth("%s: empty skin or mid band at 150 s" % legs[0]["label"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", action="append", required=True,
                    help="LABEL=DIR:3d:DX:DT of the capacity-book twin (g1), repeatable")
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:3d:DX:DT, repeatable (CR1, CR2, ...)")
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--centre-z", type=float, default=CENTRE[2])
    ap.add_argument("--skin-k", type=float, default=5.0)
    ap.add_argument("--mid-k", type=float, default=8.0)
    args = ap.parse_args(argv)

    def group(specs):
        out = {}
        for spec in specs:
            one = parse_leg(spec)
            out.setdefault(one["label"], []).append(one)
        return out

    base_specs = group(args.base)
    leg_specs = group(args.leg)
    if len(base_specs) != 1:
        no_teeth("--base must name exactly one label, got %s" % sorted(base_specs))
    base = read_leg(list(base_specs.values())[0], args)
    legs = [(specs[0], read_leg(specs, args)) for specs in leg_specs.values()]

    print("reference: surface@20 %.2f K / surface@150 %.2f K; overshoot veto %.0f K"
          % (REF_SURF20, REF_SURF150, OVERSHOOT))
    print("%-6s %10s %10s %10s %10s %10s  %s" % ("leg", "surf20", "surf150", "skin150",
                                                       "mid150", "skin_n", "surf20 src"))
    for label, data in [("base", base)] + [(lg["label"], d) for lg, d in legs]:
        s150 = data[150.0]
        print("%-6s %10.2f %10.2f %10.2f %10.2f %10d  %s"
              % (label, data[20.0]["surface"], s150["surface"], s150["skin"],
                 s150["mid"], s150["skin_n"], data[20.0]["surface_src"]))
    print()

    d_skin = {lg["label"]: d[150.0]["skin"] - base[150.0]["skin"] for lg, d in legs}
    d_mid = {lg["label"]: d[150.0]["mid"] - base[150.0]["mid"] for lg, d in legs}
    d20 = {lg["label"]: d[20.0]["surface"] - base[20.0]["surface"] for lg, d in legs}
    d150 = {lg["label"]: d[150.0]["surface"] - base[150.0]["surface"] for lg, d in legs}

    p1 = max(abs(v) for v in d_skin.values()) > args.skin_k
    p2 = all(abs(v) <= args.mid_k for v in d_mid.values())
    toward20 = all(abs(base[20.0]["surface"] + v - REF_SURF20) < abs(base[20.0]["surface"] - REF_SURF20)
                   for v in d20.values())
    cap20 = any(d[20.0]["surface"] <= 470.0 for lg, d in legs if lg["label"] == "CR2") \
        if any(lg["label"] == "CR2" for lg, _ in legs) else False
    p3 = toward20 and cap20
    toward150 = all(abs(base[150.0]["surface"] + v - REF_SURF150) < abs(base[150.0]["surface"] - REF_SURF150)
                    for v in d150.values())
    p4 = toward150 and all(d[150.0]["surface"] < OVERSHOOT for _lg, d in legs)

    labels = [lg["label"] for lg, _ in legs]
    same_sign = True
    for deltas in (d20, d150):
        vals = [deltas[k] for k in labels]
        same_sign = same_sign and (all(v > 0 for v in vals) or all(v < 0 for v in vals))
    p5 = same_sign and len(labels) >= 2
    p6 = any(v >= args.skin_k for v in d_skin.values()) and p2

    print("deltas vs base (K):")
    for label in labels:
        print("  %-6s skin %+7.2f  mid %+7.2f  surf20 %+8.2f  surf150 %+8.2f"
              % (label, d_skin[label], d_mid[label], d20[label], d150[label]))
    print()
    print("CR-P1 %s (max |d_skin| = %.2f > %.1f)"
          % ("PASS" if p1 else "FAIL", max(abs(v) for v in d_skin.values()), args.skin_k))
    print("CR-P2 %s (max |d_mid| = %.2f <= %.1f)"
          % ("PASS" if p2 else "FAIL", max(abs(v) for v in d_mid.values()), args.mid_k))
    print("CR-P3 %s (toward 20 s reference: %s; CR2 surf20 = %s <= 470)"
          % ("PASS" if p3 else "FAIL", toward20,
             "%.2f" % [d[20.0]["surface"] for lg, d in legs if lg["label"] == "CR2"][0]
             if any(lg["label"] == "CR2" for lg, _ in legs) else "absent"))
    print("CR-P4 %s (toward 150 s reference: %s; all < %.0f: %s)"
          % ("PASS" if p4 else "FAIL", toward150, OVERSHOOT,
             all(d[150.0]["surface"] < OVERSHOOT for _lg, d in legs)))
    print("CR-P5 %s (same sign at both times over %s)" % ("PASS" if p5 else "FAIL", labels))
    print("CR-P6 %s (skin warmer by >= %.1f K in one leg: %s; mid inside band: %s)"
          % ("PASS" if p6 else "FAIL", args.skin_k,
             {k: round(v, 2) for k, v in d_skin.items()}, p2))
    print()
    ok = p1 and p2 and p3 and p4 and p5 and p6
    print("VERDICT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
