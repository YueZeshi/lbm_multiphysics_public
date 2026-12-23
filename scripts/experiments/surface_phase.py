"""Role: Price the *phase* of the equatorial surface-temperature history against the
OpenFOAM reference: zero-crossing time, early excess, late deficit, and the slope at
150 s, for every 3D leg that still has its sampled surface CSV.

Callers: operator (scripts/experiments/surface_phase.py --leg label=runs/_x:gain).

Why: audit 5.162 showed the 14 K end-of-run surface deficit is a *phase* item (our whole
curve runs ~40 s ahead; the reference-minus-ours difference crosses zero at t~98 s), so
any uniform heat knob trades one end for the other. This tool asks whether that crossing
time moves when the radiation axis moves (gain 0.47...1.00, deposition depth 0.5...6 mm):
if it does not, the radiation axis cannot fix C-B1/C-B2 by construction.

Caveat (audit 5.169): the sampled `T783/TS_surface_point.csv` probe is NOT the reference
near-surface location. Its configured point is (0.0265, 0.0265, 0.1615), i.e. the north
pole at depth 1.2 mm, while the reference samples the equator at r = 12.2 mm (depth
0.5 mm). Measured pole-minus-equator gaps at 150 s are <= 4 K on nine arms but -23.6 K on
`_g1deep` (6 mm band, surface still rising at 3.8 K/s), so this table is a pole history and
must be cross-checked against the frame-based equatorial reading before a verdict.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REF = Path("data/reference/park_macro_tga/783K/of3d/temperature_probes_1s.csv")
REF_COL = 6  # Ts_solid_surface_K


def read_ref(path):
    t, v = [], []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p for p in line.replace(",", " ").split() if p]
            if len(parts) < REF_COL + 1:
                continue
            t.append(float(parts[0]))
            v.append(float(parts[REF_COL]))
    return np.asarray(t), np.asarray(v)


def read_leg(path):
    t, v = [], []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("t ("):
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            t.append(float(parts[0]))
            v.append(float(parts[1]))
    return np.asarray(t), np.asarray(v)


def at(t, v, query):
    if query < t[0] or query > t[-1]:
        return None
    return float(np.interp(query, t, v))


def crossing(t, d):
    sign = np.sign(d)
    for i in range(1, len(t)):
        if sign[i - 1] != 0 and sign[i] != 0 and sign[i - 1] != sign[i]:
            f = abs(d[i - 1]) / (abs(d[i - 1]) + abs(d[i]))
            return float(t[i - 1] + f * (t[i] - t[i - 1]))
    return None


def arm(label, directory, gain):
    t, v = read_leg(Path(directory) / "T783" / "TS_surface_point.csv")
    lo = max(t[0], reft[0])
    hi = min(t[-1], reft[-1])
    m = (t >= lo) & (t <= hi)
    d = v[m] - np.interp(t[m], reft, refv)
    tt = t[m]
    early = tt <= 95.0
    i_early = np.flatnonzero(early)
    i_late = np.flatnonzero(~early & (tt >= 105.0))
    ix = int(i_early[np.argmax(d[early])]) if i_early.size else None
    il = int(i_late[np.argmin(d[i_late])]) if i_late.size else None
    rec = {
        "label": label,
        "gain": gain,
        "t_end": float(t[-1]),
        "x": crossing(tt, d),
        "hot": (float(d[ix]), float(tt[ix])) if ix is not None else (None, None),
        "cold": (float(d[il]), float(tt[il])) if il is not None else (None, None),
        "d20": at(t, d, 20.0),
        "d50": at(t, d, 50.0),
        "d100": at(t, d, 100.0),
        "d150": at(t, d, 150.0),
        "surf150": at(t, v, 150.0),
        "rise140": (at(t, v, 150.0) - at(t, v, 140.0)) if at(t, v, 140.0) else None,
        "slope150": None,
    }
    if t[-1] >= 150.0 and len(t) >= 2:
        v145 = at(t, v, 145.0)
        if v145:
            rec["slope150"] = (at(t, v, 150.0) - v145) / 5.0
    return rec


def fmt(x, spec="%7.2f"):
    return "   n/a " if x is None else spec % x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", default=[], metavar="LABEL=DIR[:GAIN]",
                    help="leg directory (must contain T783/TS_surface_point.csv)")
    ap.add_argument("--ref", default=str(REF))
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if not args.leg:
        ap.error("--leg is required")
    global reft, refv
    reft, refv = read_ref(Path(args.ref))
    if len(reft) < 100:
        print("NO TEETH: reference has only %d rows" % len(reft))
        return 2
    rows = []
    for spec in args.leg:
        if "=" not in spec:
            ap.error("--leg wants LABEL=DIR[:GAIN], got %r" % spec)
        label, rest = spec.split("=", 1)
        parts = rest.rsplit(":", 1)
        if len(parts) == 2:
            directory, gain = parts[0], parts[1]
        else:
            directory, gain = rest, "-"
        path = Path(directory) / "T783" / "TS_surface_point.csv"
        if not path.is_file():
            print("MISSING %s -> %s" % (label, path))
            continue
        rows.append(arm(label, directory, gain))
    if not rows:
        print("NO TEETH: no leg readable")
        return 2
    out = []
    out.append("reference: %s  rows=%d  surface@150=%.2f" % (args.ref, len(reft),
                                                            at(reft, refv, 150.0)))
    out.append("")
    out.append("%-13s %5s %6s %8s %8s %8s %8s %8s %8s %8s"
               % ("arm", "gain", "t_end", "x[s]", "d20", "d50", "d100", "d150",
                  "hot(d,t)", "cold(d,t)"))
    for r in rows:
        out.append("%-13s %5s %6.1f %8s %8s %8s %8s %8s %8s %8s"
                   % (r["label"], r["gain"], r["t_end"], fmt(r["x"]),
                      fmt(r["d20"]), fmt(r["d50"]), fmt(r["d100"]), fmt(r["d150"]),
                      "%s@%s" % (fmt(r["hot"][0], "%6.2f"), fmt(r["hot"][1], "%5.1f")),
                      "%s@%s" % (fmt(r["cold"][0], "%6.2f"), fmt(r["cold"][1], "%5.1f"))))
    out.append("")
    out.append("SIGN: d = ours - reference (positive => we are hotter). x = zero crossing (interp).")
    out.append("hot = largest d before 95 s; cold = smallest d after 105 s.")
    out.append("")
    out.append("%-13s %8s %8s %9s %8s" % ("arm", "ours@150", "d150", "r140_150", "slope150"))
    for r in rows:
        out.append("%-13s %8s %8s %9s %8s"
                   % (r["label"], fmt(r["surf150"]), fmt(r["d150"]),
                      fmt(r["rise140"]), fmt(r["slope150"], "%8.3f")))
    text = "\n".join(out)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
