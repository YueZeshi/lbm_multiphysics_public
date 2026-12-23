"""P-T1 judge: does the ax b07 win line transfer to 3D?

Role:
    Judges design 8.76.48 (P-T1) on the 3D wet leg runs/_t879wet21ea40kepsb07: compares the
    150 s surface / centre / m-m0 / X_wood against the additive prediction registered BEFORE
    the leg finished, and fires the three pre-registered falsifiers (A surface outside
    836.18 +- 15 K, B m/m0 < 0.44, C centre outside 526.61 +- 12 K).
Callers:
    The operator after the leg finishes; tests/core/test_pt1_judge.py exercises the arithmetic,
    the falsifiers and the NO TEETH paths.

Usage:
    python scripts/experiments/pt1_judge.py [--leg runs/_t879wet21ea40kepsb07] [--dx 0.001]

Exit codes: 0 CONFIRMED, 1 NOT-TRANSFERABLE (a falsifier fired), 2 NOT JUDGEABLE.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import solid_mass_history as smh  # noqa: E402

# --- registered before the leg finished (design 8.76.48.2) -------------------------------
BASE_3D = {"surface": 859.111, "centre": 574.826, "m": 0.37888, "x": 76.28}
INC_AX = {"surface": -22.933, "centre": -48.220, "m": 0.11244, "x": -12.43}
BAND_PRED = {"surface": 12.0, "centre": 10.0, "m": 0.02, "x": 3.0}
ANCHOR = {"surface": 826.000, "centre": 530.000, "m": 0.4613, "x": 85.628}
TOL_EP = {"E-P1": 10.0, "E-P2": 10.0, "E-P3": 0.05}
FALSIFIER = {"A": 15.0, "B": 0.44, "C": 12.0}
T_TARGET = 150.0
T_TOL = 1.5


def no_teeth(msg):
    """Loud, non-zero failure (R62): a judge that read nothing is NO TEETH, not a pass."""
    print("NO TEETH: %s" % msg)
    raise SystemExit(2)


def predict():
    """Return the registered additive prediction from BASE_3D + INC_AX (recomputed, not copied)."""
    return {k: BASE_3D[k] + INC_AX[k] for k in BASE_3D}


def read_probe(path):
    """Read (t, value) rows of a sampler CSV: skip the banner and the header line."""
    if not os.path.exists(path):
        no_teeth("probe CSV missing: %s" % path)
    rows = []
    for line in io.open(path, encoding="utf-8", errors="replace").read().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) < 2:
            continue
        try:
            t = float(parts[0])
            v = float(parts[1])
        except ValueError:
            continue  # header line
        rows.append((t, v))
    if not rows:
        no_teeth("probe CSV has no numeric rows: %s" % path)
    return rows


def at(rows, t=T_TARGET, tol=T_TOL):
    """Value at time t (first sample within +-tol), or None."""
    best = None
    for ts, v in rows:
        if abs(ts - t) <= tol:
            if best is None or abs(ts - t) < abs(best[0] - t):
                best = (ts, v)
    return None if best is None else (best[0], best[1])


def judge(surface, centre, mfrac, xwood):
    """Apply the three pre-registered falsifiers. Returns (verdict, fired, rows)."""
    pred = predict()
    rows = []
    fired = []
    for key, actual in (("surface", surface), ("centre", centre), ("m", mfrac), ("x", xwood)):
        p = pred[key]
        band = BAND_PRED[key]
        d = None if actual is None else actual - p
        hit = d is not None and abs(d) > band
        rows.append((key, p, band, actual, d, hit))
    if surface is not None and abs(surface - pred["surface"]) > FALSIFIER["A"]:
        fired.append("A")
    if mfrac is not None and mfrac < FALSIFIER["B"]:
        fired.append("B")
    if centre is not None and abs(centre - pred["centre"]) > FALSIFIER["C"]:
        fired.append("C")
    verdict = "CONFIRMED" if not fired else "NOT-TRANSFERABLE(" + ",".join(fired) + ")"
    return verdict, fired, rows


def _fmt(v, spec="%.3f"):
    return "n/a" if v is None else spec % v


def main(argv=None):
    ap = argparse.ArgumentParser(description="P-T1: ax win line -> 3D transfer judge")
    ap.add_argument("--leg", default="runs/_t879wet21ea40kepsb07")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--fmt", default="3d", choices=("3d", "ax"))
    ap.add_argument("--m0", type=float, default=None,
                    help="initial condensable mass [kg] when the t=0 frame has been pruned")
    ap.add_argument("--wood0", type=float, default=None,
                    help="initial wood mass [kg] for X_wood (defaults to --m0)")
    args = ap.parse_args(argv)

    leg = Path(args.leg)
    surf_rows = read_probe(str(leg / "T879" / "TS_surface_point.csv"))
    cent_rows = read_probe(str(leg / "T879" / "TS_center_point.csv"))
    s = at(surf_rows)
    c = at(cent_rows)
    if s is None or c is None:
        no_teeth("leg %s has no 150 s sample (surface %r, centre %r)"
                 % (leg, s, c))

    hist = smh.history(str(leg), args.dx, args.fmt)
    m0, w0 = smh.baseline_of(hist, args.m0, args.wood0, label=str(leg))
    m_end = sum(hist[-1][2].values())
    mfrac = m_end / m0 if m0 > 0 else None
    xwood = 100.0 * (1.0 - hist[-1][2]["wood"] / w0) if w0 > 0 else None

    verdict, fired, rows = judge(s[1], c[1], mfrac, xwood)
    pred = predict()

    print("P-T1 judge: leg %s  (t = %.3f s / %.3f s, frames %d, dx %.4g, fmt %s)"
          % (leg, s[0], c[0], len(hist), args.dx, args.fmt))
    if args.m0 is not None:
        print("baseline: supplied m0 = %.9e kg, wood0 = %.9e kg; oldest frame sits at t=%.2f s"
              % (m0, w0, smh.frame_time(hist[0])))
    print("SIGN: d = ours - registered prediction (design 8.76.48.2)")
    print("")
    print("| quantity | 3D dry | ax increment | prediction | band | measured | d | in band |")
    print("|---|---|---|---|---|---|---|---|")
    label = {"surface": "surface 150 s", "centre": "centre 150 s",
             "m": "m/m0", "x": "X_wood"}
    for key, p, band, actual, d, hit in rows:
        spec = "%.5f" if key == "m" else "%.3f"
        print("| %s | %s | %+.3f | %s | %s | %s | %s | %s |"
              % (label[key], _fmt(BASE_3D[key], spec), INC_AX[key], _fmt(p, spec),
                 _fmt(band, spec), _fmt(actual, spec),
                 ("n/a" if d is None else "%+.3f" % d), "NO" if hit else "yes"))
    print("")
    print("Falsifiers: A |surface - %.2f| > %.1f ; B m/m0 < %.2f ; C |centre - %.2f| > %.1f"
          % (pred["surface"], FALSIFIER["A"], FALSIFIER["B"],
             pred["centre"], FALSIFIER["C"]))
    print("fired: %s" % (", ".join(fired) if fired else "none"))
    print("")
    for tag, key, anchor in (("E-P1", "surface", ANCHOR["surface"]),
                             ("E-P2", "centre", ANCHOR["centre"]),
                             ("E-P3", "m", ANCHOR["m"])):
        val = {"surface": s[1], "centre": c[1], "m": mfrac}[key]
        dd = val - anchor
        print("%s: %.3f vs anchor %.3f -> d %+.3f (tolerance %.2f) %s"
              % (tag, val, anchor, dd, TOL_EP[tag],
                 "PASS" if abs(dd) <= TOL_EP[tag] else "FAIL"))
    if xwood is not None:
        print("E-P5 (record): X_wood %.2f %% vs of3d %.2f %% -> %+.2f pp"
              % (xwood, ANCHOR["x"], xwood - ANCHOR["x"]))
    print("")
    print("VERDICT: %s" % verdict)
    return 0 if not fired else 1


if __name__ == "__main__":
    raise SystemExit(main())
