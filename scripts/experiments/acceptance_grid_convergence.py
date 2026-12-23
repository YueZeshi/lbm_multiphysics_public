"""Grid error versus the acceptance tolerance for the park6 legs (T783, 150 s).

Role
    The acceptance battery judges 3D against ax at dx = 0.8 mm. That comparison asks 3D at
    0.8 mm to reproduce ax at 0.8 mm, so it mixes two discretisations: agreement there can be
    two large errors cancelling. This front-end answers one question the per-format report
    (park6_dx_convergence.py) does not: how many tolerances wide is each format's own grid
    error at the comparison mesh?

    It reuses that report for every slope, fitted order and dx -> 0 extrapolation (one
    implementation of the mathematics, gated by tests/core/test_park6_dx_convergence.py) and
    adds only the grouping by format and the tolerance arithmetic. The limit is reported as a
    bracket over assumed orders because the mesh window is 1.5x wide and a three-point fit
    returns p = 0.05 .. 3.05 across series.

Callers
    Manual evidence runs (README 8.102, audit 5.12); lbm3d_acceptance.py prints the same
    numbers as its scope note. No solver code depends on it.

Reads the sampler CSVs of real run directories under runs/ (gitignored). A leg that stopped
before the target time is refused rather than read at the wrong time.

Exit codes: 0 analysis complete, 2 NO TEETH (fewer than two meshes for a format, a leg with no
sample at the target time, unparsable CSV).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

# Tolerances the battery judges against (lbm3d_acceptance.TOL_TS_CENTER / TOL_X_PP).
TOL = {
    "TS_center": 2.0,
    "TF_center": 2.0,
    "TS_surface": 2.0,
    "TF_surface": 2.0,
    "X_pct": 1.5,
}
UNITS = {
    "TS_center": "K",
    "TF_center": "K",
    "TS_surface": "K",
    "TF_surface": "K",
    "X_pct": "pp",
}

TARGET_DX_MM = 0.8

# Default legs. 3D has three meshes (1.0 / 0.8 / 0.66 mm), ax three (1.0 / 0.9 / 0.8 mm).
# Excluded: ax 0.66 mm diverges at the sphere pole (audit 5.12), and the first ax 0.9 mm run
# dropped 'bandVolumeWeighting: solid'. Its config was renamed _dx0p90_nobw and a fresh 0.9 mm
# leg carries the key; the pair is the same-mesh A/B of that key (audit 5.22) -- only the leg
# with the key may enter the slope.
DEFAULT_LEGS = (
    ("ax:1.0mm", "ax", 1.0, "runs/_axprobe/T783_ax150_eqdepth"),
    ("ax:0.9mm", "ax", 0.9, "runs/_axprobe/T783_ax150_eqdepth_dx0p90b"),
    ("ax:0.8mm", "ax", 0.8, "runs/_axprobe/T783_ax150_eqdepth_dx0p80"),
    ("3d:1.0mm", "3d", 1.0, "runs/park6_six/T783_3d150"),
    ("3d:0.8mm", "3d", 0.8, "runs/_mesh_open/T783_3d150_dx0p80c"),
    ("3d:0.66mm", "3d", 0.66, "runs/_mesh_open/T783_3d150_dx0p66_v2"),
)


def _dx_report():
    """Load park6_dx_convergence.py (a script, not a package module)."""
    spec = importlib.util.spec_from_file_location(
        "park6_dx_convergence_for_grid_error", Path(__file__).with_name("park6_dx_convergence.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bracket(points, orders, report_module):
    """[(p, T0)] over assumed orders; least squares on every point, h in mm."""
    out = []
    for p in orders:
        limit, _c = report_module.extrapolate([h for h, _v in points], [v for _h, v in points], p)
        out.append((p, limit))
    return out


def grid_error(points, h_target, orders, report_module):
    """(lo, hi) of |v(h_target) - T0| over assumed orders, or None without a reading there."""
    v = None
    for h, val in points:
        if abs(h - h_target) < 1.0e-9:
            v = val
    if v is None:
        return None
    errs = sorted(abs(v - limit) for _p, limit in bracket(points, orders, report_module))
    return errs[0], errs[-1]


def analyse(legs, t_target, orders, out=sys.stdout):
    """Print the per-format table and the tolerance verdict. Returns 0 or 2 (NO TEETH)."""
    report_module = _dx_report()
    by_format = {}
    for label, fmt, dx_mm, run_dir in legs:
        try:
            values = report_module.leg_values(run_dir, t_target)
        except (ValueError, FileNotFoundError, OSError) as exc:
            print("NO TEETH: leg %s under %s: %s" % (label, run_dir, exc), file=out)
            return 2
        by_format.setdefault(fmt, []).append((dx_mm, values, label))

    bad = ["%s has %d mesh(es)" % (fmt, len(pts)) for fmt, pts in by_format.items() if len(pts) < 2]
    if bad:
        print("NO TEETH: " + "; ".join(bad) +
              " -- a grid error needs two meshes per format", file=out)
        return 2

    print("Grid error at the comparison mesh, t=%g s. h is dx in mm." % t_target, file=out)
    print("T0 is the dx -> 0 limit (least squares over every mesh, order fixed); the bracket",
          file=out)
    print("spans the assumed orders, because the 1.5x mesh window cannot pin the order.",
          file=out)
    print("", file=out)

    grid = {}
    nonmono = {}
    for name in list(TOL):
        print("== %s [%s]" % (name, UNITS[name]), file=out)
        for fmt in sorted(by_format):
            points = sorted(((dx, vals[name]) for dx, vals, _lb in by_format[fmt]))
            rev = report_module.monotonicity(
                [(h, v, "") for h, v in points], report_module.NOISE_FLOOR.get(name, 0.05))
            nonmono[(name, fmt)] = rev is not None
            if rev is not None:
                print("  %-3s meshes: " % fmt +
                      ", ".join("%gmm=%.4f" % (dx, v) for dx, v in points), file=out)
                print("      T0 suppressed: the value reverses along dx (%+.3f then %+.3f), so "
                      "the meshes do not describe one error term" % rev[3], file=out)
                print("      (see park6_dx_convergence.py; audit 5.22)", file=out)
                grid[(name, fmt)] = None
                continue
            br = bracket(points, orders, report_module)
            ge = grid_error(points, TARGET_DX_MM, orders, report_module)
            ge_txt = "n/a" if ge is None else "%.3f..%.3f" % ge
            print("  %-3s meshes: " % fmt +
                  ", ".join("%gmm=%.4f" % (dx, v) for dx, v in points), file=out)
            print("      T0 [" + " / ".join("p=%g: %.3f" % (p, t0) for p, t0 in br) +
                  "]  grid error @%gmm = %s" % (TARGET_DX_MM, ge_txt), file=out)
            grid[(name, fmt)] = ge
        print("", file=out)

    print("Verdict per series: how many tolerances wide is the grid error at %g mm?"
          % TARGET_DX_MM, file=out)
    worst = []
    for name, tol in TOL.items():
        parts = []
        for fmt in sorted(by_format):
            ge = grid[(name, fmt)]
            if nonmono[(name, fmt)]:
                parts.append("%s: non-monotonic in dx, not judged" % fmt)
                continue
            if ge is None:
                parts.append("%s: no %g mm leg" % (fmt, TARGET_DX_MM))
                continue
            parts.append("%s: %.2f..%.2f %s = %.1f..%.1fx tol"
                         % (fmt, ge[0], ge[1], UNITS[name], ge[0] / tol, ge[1] / tol))
            worst.append((ge[0] / tol, name, fmt))
        print("  %-11s tol %g %s: " % (name, tol, UNITS[name]) + "; ".join(parts), file=out)
    print("", file=out)
    if not worst:
        print("NO TEETH: no series has a grid error, so nothing is judged", file=out)
        return 2
    lo = min(worst)
    print("Smallest grid error over all series/format pairs: %.1fx the tolerance (%s, %s)."
          % (lo[0], lo[1], lo[2]), file=out)
    if lo[0] > 1.0:
        print("RESULT: at %g mm every series sits inside a grid error larger than the "
              "tolerance it is judged" % TARGET_DX_MM, file=out)
        print("        against, so agreement there is not a convergence statement -- it is the",
              file=out)
        print("        difference of two large errors.", file=out)
    else:
        print("RESULT: at least one series resolves to within its tolerance at %g mm."
              % TARGET_DX_MM, file=out)
    return 0


def _self_test():
    """Check the tolerance arithmetic on data whose limit is known by construction."""
    report_module = _dx_report()
    fails = 0

    def check(name, got, want, tol):
        nonlocal fails
        ok = got is not None and abs(got - want) <= tol
        print(("PASS" if ok else "FAIL") + " " + name + ": got=" + str(got) + " want=" + str(want))
        if not ok:
            fails += 1

    # v = 400 + 47 h: the O(h) limit is 400 and the 0.8 mm reading sits 37.6 K above it.
    points = [(0.66, 400.0 + 47.0 * 0.66), (0.8, 400.0 + 47.0 * 0.8), (1.0, 400.0 + 47.0)]
    ge = grid_error(points, 0.8, (1.0,), report_module)
    check("grid_error_p1", ge[0] if ge else None, 37.6, 1.0e-9)
    # The O(h^2) reading of the same points puts the limit higher, so the bracket must widen:
    # a bracket that collapsed to one order would report a single order as fact.
    ge2 = grid_error(points, 0.8, (1.0, 2.0), report_module)
    print(("PASS" if ge2 and ge2[1] - ge2[0] > 1.0 else "FAIL") +
          " bracket_widens_with_the_order: " + str(ge2))
    if not (ge2 and ge2[1] - ge2[0] > 1.0):
        fails += 1
    ok = grid_error(points, 0.9, (1.0,), report_module) is None
    print(("PASS" if ok else "FAIL") + " no_reading_no_error")
    if not ok:
        fails += 1
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", metavar="LABEL:FORMAT:DX_MM=DIR",
                    help="override the leg list (repeatable)")
    ap.add_argument("--t", type=float, default=150.0, help="target time in s (default 150)")
    ap.add_argument("--orders", default="1,2",
                    help="assumed observed orders for the T0 bracket (default 1,2)")
    ap.add_argument("--self-test", action="store_true", help="check the arithmetic only")
    args = ap.parse_args(argv)

    if args.self_test:
        rc = _self_test()
        print("SELF-TEST " + ("OK" if rc == 0 else "FAILED"))
        return rc

    legs = DEFAULT_LEGS
    if args.leg:
        legs = []
        for spec in args.leg:
            try:
                label, rest = spec.split(":", 1)
                fmt, rest = rest.split(":", 1)
                dx_txt, run_dir = rest.split("=", 1)
                legs.append((label, fmt, float(dx_txt), run_dir))
            except ValueError:
                print("NO TEETH: --leg %r is not LABEL:FORMAT:DX_MM=DIR" % spec)
                return 2
    try:
        orders = tuple(float(x) for x in args.orders.split(",") if x.strip())
    except ValueError:
        print("NO TEETH: --orders %r is not a list of numbers" % args.orders)
        return 2
    if not orders:
        print("NO TEETH: --orders is empty")
        return 2
    return analyse(legs, args.t, orders)


if __name__ == "__main__":
    sys.exit(main())
