"""Reference-side cross-format floor: of3d vs ofax at 783 K and 879 K.

Role:  Measure how far the *reference* itself drifts between its two formats
       (of3d = porousGasificationFoam on OpenFOAM 8; ofax = pjzuk fork on ESI
       v2606), so that our own cross-format deltas (C-A1/C-A2/C-A3) and our
       surface targets (C-B1/C-B2, defined against of3d) can be read against a
       reference-side floor instead of against zero.
Callers: operator / agent reports on docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md
       section 5.208 and docs/design/acceptance_rescoping_2026-11-23.md 8.77.

Usage:
    python scripts/experiments/ref_cross_format.py
    python scripts/experiments/ref_cross_format.py --root data/reference/park_macro_tga --times 20,50,150

No teeth: fewer than four legs, a missing probe/yield file, or a probe row that
cannot be located within --tol of a requested time => exit 2 with NO TEETH.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

PROBE_COLS = ("Tg_c", "Tg_mid", "Tg_surf", "Ts_c", "Ts_mid", "Ts_surf")
YIELD_COLS = ("time_s", "m_total", "m_wood", "m_char1", "m_char", "m_total_m0",
              "m_wood_m0", "m_char1_m0", "m_char_m0", "m_gas_tar_m0", "Ts_avg_K")
TEMPS = ("783K", "879K")
FORMATS = ("of3d", "ofax")


def no_teeth(msg):
    print("NO TEETH: " + msg)
    raise SystemExit(2)


def numeric_table(path):
    out = []
    for ln in io.open(path, encoding="utf-8", errors="replace"):
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = [c.strip() for c in s.split(",")]
        try:
            out.append([float(p) for p in parts])
        except ValueError:
            continue
    return out


def yields_table(path):
    out = []
    for ln in io.open(path, encoding="utf-8", errors="replace"):
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = [c.strip() for c in s.split(",")]
        if len(parts) != len(YIELD_COLS):
            continue
        try:
            out.append(dict(zip(YIELD_COLS, [float(p) for p in parts])))
        except ValueError:
            continue
    return out


def at_time(rows, key, t, tol):
    if not rows:
        return None
    best = min(rows, key=lambda r: abs(r[key] - t))
    return best if abs(best[key] - t) <= tol else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="data/reference/park_macro_tga")
    ap.add_argument("--times", default="20,50,150")
    ap.add_argument("--tol", type=float, default=0.51, help="s; ofax samples every 5 s")
    args = ap.parse_args()
    times = [float(x) for x in args.times.split(",")]

    probes, yields, meta = {}, {}, {}
    for T in TEMPS:
        for fmt in FORMATS:
            d = os.path.join(args.root, T, fmt)
            p = os.path.join(d, "temperature_probes_1s.csv")
            m = os.path.join(d, "mass_yields.csv")
            if not (os.path.exists(p) and os.path.exists(m)):
                no_teeth("missing %s or %s" % (p, m))
            probes[(T, fmt)] = numeric_table(p)
            yields[(T, fmt)] = yields_table(m)
            mj = os.path.join(d, "meta.json")
            meta[(T, fmt)] = json.load(io.open(mj, encoding="utf-8")) if os.path.exists(mj) else {}
            if not probes[(T, fmt)] or not yields[(T, fmt)]:
                no_teeth("empty table for %s/%s" % (T, fmt))
    if len(probes) < 4:
        no_teeth("need four legs, got %d" % len(probes))

    print("REFERENCE CROSS-FORMAT FLOOR  (source: %s)" % args.root)
    for T in TEMPS:
        for fmt in FORMATS:
            md = meta[(T, fmt)]
            print("  %-5s %-4s solver=%s" % (T, fmt, str(md.get("solver", "?"))[:96]))
            print("        mesh=%s  n_cells=%s  m0_kg=%s" %
                  (str(md.get("mesh", "?"))[:96], md.get("n_cells"), md.get("m0_kg")))
    print()

    print("PROBES (K, intensive; no scaling). d = ofax - of3d")
    for T in TEMPS:
        print("  " + T)
        print("    %-6s %-5s " % ("t_s", "fmt") + " ".join("%9s" % c for c in PROBE_COLS))
        for t in times:
            got = {}
            for fmt in FORMATS:
                r = at_time(probes[(T, fmt)], 0, t, args.tol)
                if r is None:
                    no_teeth("no probe row at t=%g for %s/%s" % (t, T, fmt))
                got[fmt] = r
                print("    %-6.1f %-5s " % (t, fmt) + " ".join("%9.2f" % r[i + 1] for i in range(6)))
            print("    %-6s %-5s " % ("", "d") +
                  " ".join("%+9.2f" % (got["ofax"][i + 1] - got["of3d"][i + 1]) for i in range(6)))

    print()
    print("YIELDS at the last requested time, in percent of m0")
    t_y = times[-1]
    print("    %-10s %8s %8s %8s %8s %8s %9s" %
          ("leg", "X_wood", "X_mass", "char1", "char", "char_tot", "Ts_avg"))
    vals = {}
    for T in TEMPS:
        for fmt in FORMATS:
            r = at_time(yields[(T, fmt)], "time_s", t_y, args.tol)
            if r is None:
                no_teeth("no yield row at t=%g for %s/%s" % (t_y, T, fmt))
            v = (100.0 * (1.0 - r["m_wood_m0"]), 100.0 * (1.0 - r["m_total_m0"]),
                 100.0 * r["m_char1_m0"], 100.0 * r["m_char_m0"])
            vals[(T, fmt)] = v
            print("    %-10s %8.3f %8.3f %8.3f %8.3f %8.3f %9.1f" %
                  (T + "/" + fmt, v[0], v[1], v[2], v[3], v[2] + v[3], r["Ts_avg_K"]))
    print()
    for T in TEMPS:
        a, b = vals[(T, "of3d")], vals[(T, "ofax")]
        print("    %-5s d(ofax - of3d)  X_wood %+.3f pp  X_mass %+.3f pp  char_tot %+.3f pp" %
              (T, b[0] - a[0], b[1] - a[1], (b[2] + b[3]) - (a[2] + a[3])))
    print()
    print("READ: our own C-A1/C-A2 margins must be compared with these numbers, not with zero;")
    print("      and any surface target quoted from of3d carries the of3d-vs-ofax spread above.")


if __name__ == "__main__":
    main()
