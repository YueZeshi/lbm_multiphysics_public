"""Role: score the arm table under competing C-B surface criteria and report which
criteria can actually discriminate (they must reject the arms we already rejected).

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.211,
         docs/design/acceptance_rescoping_2026-11-23.md 8.79,
         tests/core/test_criterion_options.py.

Why: the 783 K reference itself spans 117-146 K at the surface between its two
solvers (of3d vs ofax, audit 5.208). A band wide enough to cover that span stops
discriminating: it starts to pass arms whose physics we already rejected (half
dose, swapped depth). This tool measures that instead of arguing it.

Options (only the surface rule differs; the non-surface legs are shared):
  A  parity:   |ours - of3d| <= 30 K at 20/50/150 s          (the current C-B)
  C  interval: ours inside [ofax, of3d] at 20/50/150 s
  D  midpoint: |ours - (of3d + ofax)/2| <= 30 K at 20/50/150 s

Two tables:
  SURFACE-ONLY  does the surface rule alone pass/reject each arm
  FULL C-B1     surface rule AND |centre - 532.08| <= 10 K AND |X_mass - 42.53| <= 3 pp
                AND |gradient - 224.47| <= 30 K

A surface rule is DISCRIMINATING only if it rejects every negative control and
still passes at least one arm. Negative controls are arms already rejected on
physics grounds: cl1/cl3 (dose 0.47, reemission off, 43-67 K cold at 20 s),
shallow/deep (dose 0.584).
"""

from __future__ import annotations

import argparse
import csv
import sys

REF3 = {"s20": 455.81, "s50": 574.19, "s150": 756.56, "centre": 532.08, "x": 42.53, "grad": 224.47}
D_OFAX = {"s20": -117.32, "s50": -146.40, "s150": -145.39}
NEG_CONTROLS = ("cl1", "cl3", "shallow", "deep")

SURF_K = 30.0
CENTRE_K = 10.0
XMASS_PP = 3.0
GRAD_K = 30.0
MIN_ARMS = 10
MIN_NEG = 3
KEYS = ("s20", "s50", "s150")


def load(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def ofax_targets():
    return {k: REF3[k] + D_OFAX[k] for k in KEYS}


def surface_rule(option, vals):
    ofax = ofax_targets()
    if option == "A":
        return all(abs(vals[k] - REF3[k]) <= SURF_K for k in KEYS)
    if option == "C":
        return all(min(ofax[k], REF3[k]) <= vals[k] <= max(ofax[k], REF3[k]) for k in KEYS)
    if option == "D":
        return all(abs(vals[k] - 0.5 * (REF3[k] + ofax[k])) <= SURF_K for k in KEYS)
    raise ValueError(f"unknown option {option!r}")


def surface_vals(row):
    return {"s20": float(row["surf20"]), "s50": float(row["surf50"]), "s150": float(row["surf150"])}


def other_legs(row):
    return (abs(float(row["centre150"]) - REF3["centre"]) <= CENTRE_K
            and abs(float(row["x_mass"]) - REF3["x"]) <= XMASS_PP
            and abs(float(row["gradient"]) - REF3["grad"]) <= GRAD_K)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default="tests/docs/experiments/park6_3d_2026-11-01/cb_arms_xexcluded.csv")
    ap.add_argument("--options", default="A,C,D")
    args = ap.parse_args(argv)

    rows = load(args.table)
    names = [r.get("arm", "?") for r in rows]
    options = [o.strip().upper() for o in args.options.split(",") if o.strip()]
    if len(rows) < MIN_ARMS:
        print(f"NO TEETH: only {len(rows)} arms in {args.table} (need >= {MIN_ARMS})")
        return 2
    missing = [n for n in NEG_CONTROLS if n not in names]
    if len(NEG_CONTROLS) - len(missing) < MIN_NEG:
        print(f"NO TEETH: too few negative controls present: {', '.join(missing)} missing")
        return 2

    ofax = ofax_targets()
    print(f"criterion census: {len(rows)} arms, {len(options)} options, {len(NEG_CONTROLS)} negative controls")
    print("of3d surface " + " / ".join(f"{REF3[k]:.2f}" for k in KEYS) + " K")
    print("ofax surface " + " / ".join(f"{ofax[k]:.2f}" for k in KEYS) + " K ("
          + " / ".join(f"{D_OFAX[k]:+.2f}" for k in KEYS) + " vs of3d)")
    print(f"non-surface legs: |centre - {REF3['centre']:.2f}| <= {CENTRE_K:.0f}, "
          f"|X_mass - {REF3['x']:.2f}| <= {XMASS_PP:.0f} pp, |grad - {REF3['grad']:.0f}| <= {GRAD_K:.0f} K")
    print()

    surf_pass = {o: [n for n, r in zip(names, rows) if surface_rule(o, surface_vals(r))] for o in options}
    full_pass = {o: [n for n, r in zip(names, rows)
                     if surface_rule(o, surface_vals(r)) and other_legs(r)] for o in options}

    print("SURFACE-ONLY")
    print(f"{'arm':<9}" + "".join(f"{'option ' + o:<14}" for o in options))
    for name, row in zip(names, rows):
        vals = surface_vals(row)
        print(f"{name:<9}" + "".join(f"{('PASS' if surface_rule(o, vals) else 'fail'):<14}" for o in options))
    print()

    print("FULL C-B1 (surface rule + centre + X_mass + gradient)")
    print(f"{'arm':<9}" + "".join(f"{'option ' + o:<14}" for o in options))
    for name, row in zip(names, rows):
        vals = surface_vals(row)
        ok = other_legs(row)
        print(f"{name:<9}" + "".join(f"{('PASS' if (surface_rule(o, vals) and ok) else 'fail'):<14}"
                                    for o in options))
    print()

    negative_failures = 0
    for o in options:
        neg_hit = [n for n in surf_pass[o] if n in NEG_CONTROLS]
        disc = bool(surf_pass[o]) and not neg_hit
        negative_failures += 0 if disc else 1
        print(f"option {o}: surface-only {len(surf_pass[o])}/{len(rows)} pass; "
              f"full {len(full_pass[o])}/{len(rows)} pass ({', '.join(full_pass[o]) or 'none'})")
        if neg_hit:
            print(f"           passes negative controls: {', '.join(neg_hit)}")
        print(f"           VERDICT {'DISCRIMINATING' if disc else 'NON-DISCRIMINATING'}")
    print()
    print("reading: a surface rule that passes a negative control cannot tell 'we match physics'")
    print("from 'we are 40 K cold because the dose was halved'. Widening the band to cover the")
    print("reference's own 117-146 K spread buys coverage at the cost of that discrimination,")
    print("and it does not rescue acceptance either: the centre/X/gradient legs are unchanged.")
    return 0 if negative_failures < len(options) else 1


if __name__ == "__main__":
    sys.exit(main())
