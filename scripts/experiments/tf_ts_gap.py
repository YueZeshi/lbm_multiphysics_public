"""Role: Print the gas-solid surface gap history (TS_surface - TF_surface) of sampler legs.

Callers: operator deck when a cross-format surface residual needs a mechanism (audit 5.217.4,
         design 8.76.8); tests/core/test_tf_ts_gap.py checks the tool has teeth.

Why a separate tool: sp_judge prints one instant (t = 150 s) and only the signed difference
between two legs.  Whether the solid surface is being fed or drained by the gas is a
*sign* question that changes over time, and the sign lives in one leg's own two columns --
not in any cross-leg delta.  The reference reads Ts - Tg = -15.5 K at r = 6.25 mm (audit
5.147.8), so the sign is a physical check, not a bookkeeping detail.

Reads only TS_surface_point.csv / TF_surface_point.csv from the sampler directory (the same
files lbm3d_acceptance.py reads), so the numbers match the battery.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lbm3d_acceptance as acc  # noqa: E402


def no_teeth(msg):
    print("NO TEETH: " + msg)
    raise SystemExit(2)


def load(run_dir):
    root = acc._sampler_dir(run_dir)
    ts = acc._rows(root / "TS_surface_point.csv")
    tf = acc._rows(root / "TF_surface_point.csv")
    if not ts or not tf:
        no_teeth("%s has no surface series (TS %d rows, TF %d rows)"
                 % (run_dir, len(ts), len(tf)))
    return root, ts, tf


def gap_at(ts, tf, t_target):
    a = acc._at(ts, t_target)
    b = acc._at(tf, t_target)
    if a is None or b is None:
        return None
    return a[0], a[1] - b[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description="gas-solid surface gap history of sampler legs")
    ap.add_argument("--leg", action="append", default=[], help="LABEL=DIR")
    ap.add_argument("--times", default="0,5,10,20,30,50,60,90,120,150",
                    help="comma separated sample times [s]")
    args = ap.parse_args(argv)
    if not args.leg:
        no_teeth("need at least one --leg LABEL=DIR")
    times = []
    for tok in args.times.split(","):
        tok = tok.strip()
        if tok:
            try:
                times.append(float(tok))
            except ValueError:
                no_teeth("cannot read a time from %r" % tok)
    if not times:
        no_teeth("--times is empty")

    legs = []
    for spec in args.leg:
        if "=" not in spec:
            no_teeth("--leg expects LABEL=DIR, got %r" % spec)
        label, _, run_dir = spec.partition("=")
        root, ts, tf = load(run_dir)
        legs.append((label, root, ts, tf))
        print("  %-12s %s  (%d TS rows, %d TF rows)" % (label, root, len(ts), len(tf)))

    print()
    print("  gap = TS_surface - TF_surface  [K]   (negative = gas colder than solid surface)")
    print("  %8s  %s" % ("t [s]", "  ".join("%12s" % lab for lab, _, _, _ in legs)))
    rows = 0
    for t in times:
        cells = []
        for label, _, ts, tf in legs:
            hit = gap_at(ts, tf, t)
            cells.append("        n/a " if hit is None else "%12.3f" % hit[1])
        if all(c.strip() == "n/a" for c in cells):
            continue
        rows += 1
        print("  %8.1f  %s" % (t, "  ".join(cells)))
    if not rows:
        no_teeth("not one requested time is covered by the sampler CSVs")

    # A sign judgement needs both legs at the same time, so say it out loud instead of
    # leaving the reader to compare two columns by eye.
    last = None
    for t in reversed(times):
        vals = [gap_at(ts, tf, t) for _, _, ts, tf in legs]
        if all(v is not None for v in vals):
            last = (t, vals)
            break
    if last is None:
        no_teeth("no time where every leg has a gap")
    t, vals = last
    print()
    print("  at t=%.1f s: %s" % (t, ", ".join("%s %+.3f K" % (lab, v[1])
                                              for (lab, _, _, _), v in zip(legs, vals))))
    signs = {v[1] > 0 for v in vals}
    if len(signs) > 1:
        print("  SIGN FLIP: the gas feeds the solid surface on one leg and drains it on another "
              "at the same instant -> the shell residual is a coupling-direction problem, not a "
              "dose problem (audit 5.217.4)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
