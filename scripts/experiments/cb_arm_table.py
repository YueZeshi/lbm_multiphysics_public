"""Build the single table every C-B (absolute parity) arm is judged on.

Role:
    Reads one row per arm -- surface history at 20/50/150 s (equatorial frame cell
    first, sampler CSV fallback), centre at 150 s, solid-mass conversion and the
    surface-minus-centre gradient -- then prints the three registered C-B verdicts
    on the thresholds cb_judge uses, so a reader can see which arm passes which
    criterion without re-running a judge per arm.  Arms whose directory is gone are
    printed as MISSING instead of being dropped: a table that silently loses a leg
    would read as evidence it never was.
Callers:
    operator (acceptance work, audit 5.172); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

from cb_judge import (
    at_time,
    center_csv,
    mass_series,
    no_teeth,
    read_ref,
    read_sampling,
    surface_csv,
    surface_point,
)
from surface_depth_profile import parse_leg

REF_DIR = Path("data/reference/park_macro_tga/783K/of3d")
SURFACE_K, CENTRE_K, XMASS_PP, EARLY_K, GRADIENT_K = 20.0, 10.0, 3.0, 30.0, 30.0

# label, run directory, band gain, exchangeCoef, note.  gain None = not a band-gain arm.
ARMS = (
    ("g1", "runs/_oi42g1", 1.000, 2.0, "parity base, thin band 1.5 mm / 180 m^-1"),
    ("o47g1", "runs/_o47g1", 1.000, 0.2, "weak coupling, same gain"),
    ("co05", "runs/_co05", 1.000, 0.05, "weakest coupling (design 8.50)"),
    ("g08cf02", "runs/_g08cf02", 0.802, 0.2, "two knobs (design 8.25)"),
    ("g1deep", "runs/_g1deep", 1.000, 2.0, "6 mm band, gain ~1"),
    ("shallow", "runs/_shallowband", 0.584, 2.0, "1 mm band, clipped gain"),
    ("deep", "runs/_deepband", 0.584, 2.0, "6 mm band, clipped gain"),
    ("cl1", "runs/_cl1", 0.470, 2.0, "half dose, re-emission off"),
    ("cl2", "runs/_cl2", 1.000, 2.0, "0.5 mm band, same gain"),
    ("cl3", "runs/_cl3", 0.470, 2.0, "0.5 mm band, half dose"),
    ("cr1", "runs/_cr1", 1.000, 2.0, "capacity book 1800"),
    ("cr2", "runs/_cr2", 1.000, 2.0, "capacity book, cp-ref arm"),
    ("noqh", "runs/_noqh", 1.000, 2.0, "all six reaction enthalpies zero"),
    ("ga1", "runs/_ga1", 0.947, 0.2, "OF-equivalent dose (4-sigma arithmetic), design 8.56"),
    ("ga2", "runs/_ga2", 0.947, 0.05, "OF dose + weakest coupling, design 8.56.7"),
    ("k2", "runs/_ks2", 1.000, 0.05, "co05 with solid conductivity doubled, design 8.59"),
    ("wz", "runs/_wz", 1.000, 0.05, "co05 with adiabatic annulus walls, design 8.60"),
    ("kr", "runs/_kr", 1.000, 0.20, "co05 with reference solid conductivity (x1.667), design 8.71"),
    ("dh", "runs/_dh", 1.000, 0.05, "co05 with reference reaction enthalpies, design 8.74"),
)


def read_arm(leg, args, ref_s, ref_c):
    """One row: surface trio, centre, X_mass, gradient, and the three verdicts."""
    surf = {}
    src = {}
    for t in (20.0, 50.0, 150.0):
        pt = surface_point(leg, t, args)
        if pt is not None:
            surf[t], src[t] = pt, "frame"
            continue
        val = surface_csv(Path(leg["dir"]), t, args.tol)
        surf[t], src[t] = val, ("csv" if val is not None else "none")
    cent = at_time(read_sampling(center_csv(Path(leg["dir"]))), 150.0, args.tol)
    series = mass_series(Path(leg["dir"]))
    x_mass = None
    if series:
        m0 = series[0][1]
        m150 = at_time(series, 150.0, args.tol)
        if m0 and m150 is not None:
            x_mass = 100.0 * (1.0 - m150 / m0)
    if surf[150.0] is None or cent is None or x_mass is None:
        return {"miss": "surf150=%s centre=%s X=%s" % (surf[150.0], cent, x_mass)}
    grad = surf[150.0] - cent
    d = {t: (None if surf[t] is None else surf[t] - ref_s[t]) for t in surf}
    row = {
        "surf": surf, "src": src, "cent": cent, "x": x_mass, "grad": grad,
        "d": d, "d_cent": cent - ref_c, "d_x": x_mass - 42.53,
        "d_grad": grad - (ref_s[150.0] - ref_c),
    }
    x_ok = args.x_excluded or abs(row["d_x"]) <= XMASS_PP
    row["cb1"] = (abs(d[150.0]) <= SURFACE_K and abs(row["d_cent"]) <= CENTRE_K
                  and x_ok)
    early = [d[20.0], d[50.0]]
    row["cb2"] = None if any(v is None for v in early) else all(
        abs(v) <= EARLY_K for v in early)
    row["cb3"] = abs(row["d_grad"]) <= GRADIENT_K
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--centre-z", type=float, default=0.150)
    ap.add_argument("--out", default=None, help="write the rows as CSV here")
    ap.add_argument("--x-excluded", action="store_true",
                    help="drop the X leg from C-B1 (X is SCHEME-CONFOUNDED, design 8.55)")
    args = ap.parse_args(argv)

    ref_s = {t: at_time(read_ref(REF_DIR / "temperature_probes_1s.csv", 6), t, args.tol)
             for t in (20.0, 50.0, 150.0)}
    ref_c = at_time(read_ref(REF_DIR / "temperature_probes_1s.csv", 4), 150.0, args.tol)
    if any(v is None for v in ref_s.values()) or ref_c is None:
        no_teeth("reference probes unreadable under %s" % REF_DIR)

    print("SIGN: d = ours - reference (positive => we are hotter)")
    print("reference: surf 20/50/150 = %.2f / %.2f / %.2f K, centre = %.2f K, "
          "X_mass = 42.53 %%, gradient = %.2f K"
          % (ref_s[20.0], ref_s[50.0], ref_s[150.0], ref_c, ref_s[150.0] - ref_c))
    print("thresholds: surface +-%d K, centre +-%d K, X +-%.1f pp, early +-%d K, "
          "gradient +-%d K" % (SURFACE_K, CENTRE_K, XMASS_PP, EARLY_K, GRADIENT_K))
    if args.x_excluded:
        print("C-B1* = surface + centre only; the X leg is SCHEME-CONFOUNDED "
              "(design 8.55: park6 is +6.0 pp slower than the of scheme at the same "
              "temperature history), so it no longer votes.")
    print()
    cb1_label = "C-B1*" if args.x_excluded else "C-B1"
    header = ("| arm | gain | h | surf20 | surf50 | surf150 | centre | X % | grad | "
              + cb1_label + " | C-B2 | C-B3 |")
    print(header)
    print("|" + "---|" * 12)
    rows = []
    readable = 0
    for label, path, gain, h, note in ARMS:
        if not Path(path).exists():
            print("| %s | %.3f | %.2f | MISSING %s | | | | | | | |" % (label, gain, h, path))
            continue
        leg = parse_leg("%s=%s:3d:1.000000e-03:2.500000e-03" % (label, path))
        row = read_arm(leg, args, ref_s, ref_c)
        if "miss" in row:
            print("| %s | %.3f | %.2f | NO TEETH (%s) | | | | | | | |"
                  % (label, gain, h, row["miss"]))
            continue
        readable += 1
        fmt = lambda v: "  n/a" if v is None else "%+.1f" % v  # noqa: E731
        verdict = lambda ok: "n/a" if ok is None else ("PASS" if ok else "FAIL")  # noqa: E731
        print("| %s | %.3f | %.2f | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
              % (label, gain, h,
                 " n/a" if row["surf"][20.0] is None else "%.1f" % row["surf"][20.0],
                 " n/a" if row["surf"][50.0] is None else "%.1f" % row["surf"][50.0],
                 "%.1f" % row["surf"][150.0], "%.1f" % row["cent"], "%.2f" % row["x"],
                 "%.1f" % row["grad"], verdict(row["cb1"]), verdict(row["cb2"]),
                 verdict(row["cb3"])))
        rows.append((label, gain, h, row))
        print("|   |   |  d=ours-ref | %s | %s | %s | %s | %s | %s |   |   |   |"
              % (fmt(row["d"][20.0]), fmt(row["d"][50.0]), fmt(row["d"][150.0]),
                 fmt(row["d_cent"]), fmt(row["d_x"]), fmt(row["d_grad"])))
    if readable == 0:
        no_teeth("no arm produced a full row")
    print()
    print("readable arms: %d of %d" % (readable, len(ARMS)))
    if args.out:
        out = Path(args.out)
        with out.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("arm,gain,exchangeCoef,surf20,surf50,surf150,centre150,x_mass,"
                     "gradient,C_B1,C_B2,C_B3\n")
            for label, gain, h, row in rows:
                fh.write("%s,%.4f,%.3f,%s,%s,%.3f,%.3f,%.4f,%.3f,%s,%s,%s\n"
                         % (label, gain, h,
                            "" if row["surf"][20.0] is None else "%.3f" % row["surf"][20.0],
                            "" if row["surf"][50.0] is None else "%.3f" % row["surf"][50.0],
                            row["surf"][150.0], row["cent"], row["x"], row["grad"],
                            row["cb1"], row["cb2"], row["cb3"]))
        print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())