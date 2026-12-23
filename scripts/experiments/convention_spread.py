"""Role: print the surface-temperature convention spread of every judged 3D arm and re-evaluate
C-B2 under each convention (design 8.80, audit 5.214).

Callers: operator decks after audit 5.196.3 / 5.197 / 5.180; tests/core/test_convention_spread.py
checks the anchors below are present. Arithmetic: d = ours - reference (positive => we are hotter),
the same sign convention as cb_judge. The three conventions are (a) equatorial point probe
(cb_judge.surface_point, design 8.24.1 primary), (b) the sampler CSV pole probe
(cb_judge.surface_csv), (c) the 11.7-12.5 mm volume-weighted shell (cb_judge.surface_shell,
surface_history band 3). C-B2 is max(|d20|, |d50|) <= 30 K; the point of this table is that the
verdict of a 0.2 K margin depends on which of the three numbers the operator calls the surface.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cb_judge as cb  # noqa: E402
from ref_shape_judge import at_time, read_ref  # noqa: E402
from surface_depth_profile import parse_leg  # noqa: E402

REF_DIR = Path("data/reference/park_macro_tga/783K/of3d")
TIMES = (20.0, 50.0, 150.0)
EARLY_K = 30.0

ARMS = [
    ("g1", "runs/_oi42g1"),
    ("o47g1", "runs/_o47g1"),
    ("co05", "runs/_co05"),
    ("g08cf02", "runs/_g08cf02"),
    ("shallow", "runs/_shallowband"),
    ("deep", "runs/_deepband"),
    ("cl3", "runs/_cl3"),
    ("cr1", "runs/_cr1"),
    ("cr2", "runs/_cr2"),
    ("noqh", "runs/_noqh"),
    ("ga1", "runs/_ga1"),
    ("ga2", "runs/_ga2"),
    ("k2", "runs/_ks2"),
    ("wz", "runs/_wz"),
    ("kr", "runs/_kr"),
    ("dh", "runs/_dh"),
]


def no_teeth(message):
    print("NO TEETH: %s" % message)
    raise SystemExit(2)


def build_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--dt", type=float, default=2.5e-3)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--centre-z", type=float, default=0.150)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--depth", type=float, default=5.0e-4)
    ap.add_argument("--bin", type=float, default=5.0e-4)
    ap.add_argument("--depth-max", type=float, default=3.0e-3)
    ap.add_argument("--shell-lo", type=float, default=11.7e-3)
    ap.add_argument("--shell-hi", type=float, default=12.5e-3)
    ap.add_argument("--early-k", type=float, default=EARLY_K)
    ap.add_argument("--ref", default=str(REF_DIR))
    args = ap.parse_args(argv)
    return args


def main(argv=None):
    args = build_args(argv)
    ref_dir = Path(args.ref)
    ref_s = read_ref(ref_dir / "temperature_probes_1s.csv", 6)
    ref = {t: at_time(ref_s, t, args.tol) for t in TIMES}
    if any(v is None for v in ref.values()):
        no_teeth("reference has no sample at one of %s" % (TIMES,))
    print("reference: %s" % ref_dir)
    print("SIGN: d = ours - reference (positive => we are hotter)")
    print("  surface@20/50/150 = %.3f / %.3f / %.3f K" % (ref[20.0], ref[50.0], ref[150.0]))
    print("")

    rows = []
    for label, path in ARMS:
        leg = parse_leg("%s=%s:3d:%r:%r" % (label, path, args.dx, args.dt))
        sampling = Path(path) / "T783"
        get = {}
        for t in TIMES:
            get[t] = {
                "csv": cb.surface_csv(sampling, t, args.tol),
                "point": cb.surface_point(leg, t, args),
                "shell": cb.surface_shell(leg, t, args),
            }
        rows.append((label, get))

    have_csv = sum(1 for _l, g in rows if all(g[t]["csv"] is not None for t in (20.0, 50.0)))
    if have_csv < 10:
        no_teeth("only %d arms carry 20/50 s sampler rows (need >= 10)" % have_csv)

    header = "%-9s %-6s %9s %9s %9s %8s" % ("arm", "t", "csv", "point", "shell", "spread")
    print(header)
    print("-" * len(header))
    for label, get in rows:
        for t in TIMES:
            vals = [get[t][k] for k in ("csv", "point", "shell")]
            cell = ["%9.3f" % v if v is not None else "%9s" % "-" for v in vals]
            got = [v for v in vals if v is not None]
            spread = ("%8.3f" % (max(got) - min(got))) if len(got) >= 2 else "%8s" % "-"
            print("%-9s %-6.0f %s %s" % (label, t, " ".join(cell), spread))
        print("")

    print("C-B2 under each convention (max(|d20|, |d50|) <= %.0f K):" % args.early_k)
    print("%-9s %22s %22s %22s" % ("arm", "csv", "point", "shell"))
    verdicts = {"csv": [], "point": [], "shell": []}
    for label, get in rows:
        cells = []
        for key in ("csv", "point", "shell"):
            d20 = get[20.0][key] - ref[20.0] if get[20.0][key] is not None else None
            d50 = get[50.0][key] - ref[50.0] if get[50.0][key] is not None else None
            if d20 is None or d50 is None:
                cells.append("%22s" % "-")
                continue
            worst = max(abs(d20), abs(d50))
            ok = worst <= args.early_k
            verdicts[key].append((label, ok, worst))
            cells.append("%22s" % ("%+.2f %s" % (worst, "PASS" if ok else "FAIL")))
        print("%-9s %s" % (label, " ".join(cells)))

    print("")
    for key in ("csv", "point", "shell"):
        n = len(verdicts[key])
        p = sum(1 for _l, ok, _w in verdicts[key] if ok)
        print("%-6s convention: %d/%d PASS" % (key, p, n))
    flips = []
    for label, _g in rows:
        seen = {key: [ok for lab, ok, _w in verdicts[key] if lab == label] for key in verdicts}
        got = [v[0] for v in seen.values() if v]
        if len(got) >= 2 and len(set(got)) > 1:
            flips.append(label)
    print("arms whose C-B2 flips with the convention: %s" % (", ".join(flips) if flips else "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
