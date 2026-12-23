"""Judge the WZ diagnostic arm (adiabatic gas side walls) against its co05 base.

Role:
    Mechanically evaluates the criteria pre-registered in
    docs/design/acceptance_rescoping_2026-11-23.md section 8.60.4 for the WZ arm
    (T783_wz_3d150_fv.yaml = co05 with the four gas side walls switched from
    fixedValue 783 K to zeroGradient): WZ-P1 (50 s surface falls >= 10 K),
    WZ-P2 (20 s surface falls >= 8 K), WZ-P3 (150 s surface moves <= 5 K), the
    three falsification legs A/B/C, and the pore-gas surface temperature at 20 s
    read on the same shell (12.2-12.7 mm, solid cells) that produced the co05
    value 546.28 K in audit 5.177 - reproducing that number on the base leg is
    the instrument's own teeth check.
Callers:
    operator (acceptance work, audit 5.186); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from cb_judge import no_teeth, surface_point
from gas_solid_radial_profile import load as load_fields
from ref_shape_judge import at_time, frame_root, read_ref
from surface_depth_profile import find_frame, parse_leg

REF_DIR = Path("data/reference/park_macro_tga/783K/of3d")
GAS_SHELL_MM = (12.2, 12.7)
GAS_SHELL_CO05 = 546.28


def gas_shell_mean(leg, t, args, tol=0.8):
    """Mean pore-gas temperature over solid cells in the near-surface shell."""
    try:
        path, _stamp = find_frame(frame_root(leg), t, leg["dt"], tol)
    except SystemExit:
        return None
    _ts, tf, solid, _coef, _surf, _rhos, _stamp = load_fields(path, leg["dx"])
    nx, ny, nz = tf.shape
    x = (np.arange(nx) + 0.5) * leg["dx"]
    y = (np.arange(ny) + 0.5) * leg["dx"]
    z = (np.arange(nz) + 0.5) * leg["dx"]
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    r = np.sqrt((xx - args.centre[0]) ** 2 + (yy - args.centre[1]) ** 2 + (zz - args.centre[2]) ** 2)
    lo, hi = GAS_SHELL_MM[0] * 1e-3, GAS_SHELL_MM[1] * 1e-3
    m = (r >= lo) & (r < hi) & (solid > 1e-6)
    if not m.any():
        return None
    return float(tf[m].mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="co05=runs/_co05:3d:1e-3:2.5e-3")
    ap.add_argument("--arm", required=True, help="LABEL=DIR:FMT:DX:DT of the WZ leg")
    ap.add_argument("--ref", default=str(REF_DIR))
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--centre-z", type=float, default=0.150)
    ap.add_argument("--p1-drop", type=float, default=10.0)
    ap.add_argument("--p2-drop", type=float, default=8.0)
    ap.add_argument("--p3-tol", type=float, default=5.0)
    ap.add_argument("--leg-a", type=float, default=4.0)
    ap.add_argument("--leg-b", type=float, default=10.0)
    ap.add_argument("--gas-cap", type=float, default=520.0)
    ap.add_argument("--shell-tol", type=float, default=1.0,
                    help="base gas shell must reproduce audit 5.177 within this many K")
    args = ap.parse_args(argv)

    ref_path = Path(args.ref)
    rows_s = read_ref(ref_path / "temperature_probes_1s.csv", 6)
    ref = {t: at_time(rows_s, t, args.tol) for t in (20.0, 50.0, 150.0)}
    if any(v is None for v in ref.values()):
        no_teeth("reference has no sample near 20/50/150 s")

    legs = [parse_leg(args.base), parse_leg(args.arm)]
    got = {}
    print("SIGN: d = ours - reference (positive => we are hotter); DELTA = arm - base")
    print("reference surface@20/50/150 = %.2f / %.2f / %.2f K" % (ref[20.0], ref[50.0], ref[150.0]))
    for leg in legs:
        surf = {t: surface_point(leg, t, args) for t in (20.0, 50.0, 150.0)}
        if any(v is None for v in surf.values()):
            no_teeth("leg %s has no frame near 20/50/150 s" % leg["label"])
        gas = gas_shell_mean(leg, 20.0, args)
        got[leg["label"]] = {"surf": surf, "d": {t: surf[t] - ref[t] for t in surf}, "gas": gas}
        print("leg %-5s surface %.2f (%+.2f) / %.2f (%+.2f) / %.2f (%+.2f)  gas@20 (%.1f-%.1f mm) %s"
              % (leg["label"], surf[20.0], surf[20.0] - ref[20.0], surf[50.0], surf[50.0] - ref[50.0],
                 surf[150.0], surf[150.0] - ref[150.0], GAS_SHELL_MM[0], GAS_SHELL_MM[1],
                 "-" if gas is None else "%.2f K" % gas))
    print()

    b = got[legs[0]["label"]]
    a = got[legs[1]["label"]]
    if b["gas"] is not None and abs(b["gas"] - GAS_SHELL_CO05) > args.shell_tol:
        no_teeth("base gas shell reads %.2f K, audit 5.177 recorded %.2f K; the instrument is not comparable"
                 % (b["gas"], GAS_SHELL_CO05))
    delta = {t: a["d"][t] - b["d"][t] for t in (20.0, 50.0, 150.0)}
    print("DELTA (arm - base): d20 %+.2f  d50 %+.2f  d150 %+.2f"
          % (delta[20.0], delta[50.0], delta[150.0]))
    print("arm d20 %+.2f  d50 %+.2f  d150 %+.2f" % (a["d"][20.0], a["d"][50.0], a["d"][150.0]))
    print()

    p1 = delta[50.0] <= -args.p1_drop
    p2 = delta[20.0] <= -args.p2_drop
    p3 = abs(delta[150.0]) <= args.p3_tol
    print("WZ-P1 %s (DELTA d50 %+.2f <= %+.1f)" % ("PASS" if p1 else "FAIL", delta[50.0], -args.p1_drop))
    print("WZ-P2 %s (DELTA d20 %+.2f <= %+.1f)" % ("PASS" if p2 else "FAIL", delta[20.0], -args.p2_drop))
    print("WZ-P3 %s (|DELTA d150| %.2f <= %.1f)" % ("PASS" if p3 else "FAIL", abs(delta[150.0]), args.p3_tol))
    print()

    fired = []
    if abs(delta[50.0]) < args.leg_a:
        fired.append("A")
        print("FALSIFY A fires (|DELTA d50| %.2f < %.1f): the annulus gas is NOT the early lever; the early excess "
              "sits on the solid side (dose deposition time history / OI-44). Do NOT read this as geometry-is-fine."
              % (abs(delta[50.0]), args.leg_a))
    if delta[150.0] <= -args.leg_b:
        fired.append("B")
        print("FALSIFY B fires (DELTA d150 %+.2f <= %.1f): annulus heating is required late, so the mechanism is "
              "not 'a redundant early source'; audit 5.177.3 item 2 must be rewritten"
              % (delta[150.0], -args.leg_b))
    if abs(a["d"][50.0]) <= 30.0 and a["gas"] is not None and a["gas"] > args.gas_cap:
        fired.append("C")
        print("FALSIFY C fires (d50 %+.2f inside the band but gas@20 %.2f K > %.1f K): the gas residual heat is not "
              "reaching the solid through the exchange channel, so the channel itself needs review"
              % (a["d"][50.0], a["gas"], args.gas_cap))
    if not fired:
        print("FALSIFY legs: none fires")
    both = p1 and p2
    print()
    print("WZ early lever: %s (P1 %s, P2 %s)" % ("CONFIRMED" if both else "NOT CONFIRMED",
                                                "PASS" if p1 else "FAIL", "PASS" if p2 else "FAIL"))
    if both:
        print("=> C-B2's two early items must be recorded GEOMETRY-CONFOUNDED (design 8.60.5); "
              "the default config keeps fixedValue 783 K")
    return 0 if (p1 and p2 and p3) else 1


if __name__ == "__main__":
    sys.exit(main())
