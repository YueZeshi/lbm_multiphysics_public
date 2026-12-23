"""What removing the unbooked interface channel would do to the format gap (first order).

Role:
    L23 says the solid conductor leaks enthalpy through the shared scalar lattice.  Audit
    5.42/5.53 priced the fix (face flux + capacity floor) but never asked the prior
    question: if that channel vanished, would the two formats agree?  Both keep a *booked*
    exchange (TS_dS: exchange + radiation) and the booked parts already differ, so the
    answer is not "yes" by construction.  This script prints the ratio that decides it.

        dE      = booked + gap        (solid enthalpy rise)
        post-fix dE ratio -> booked ratio   (gap removed in BOTH formats)

    It freezes `booked` while removing the gap, so it is a sign-and-scale test, not a
    prediction of the value: cooling the solid also changes T_gas and hence the booked
    exchange.  A ratio near 1 would justify the multi-hour leg campaign; a ratio far from
    1 says the fix alone cannot close C5/C6 and the criteria have to be re-derived.

Callers:
    tests/core/test_postfix_expectation.py (the gate).
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.54 (the reading).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "experiments"))
import solid_enthalpy_ledger as led  # noqa: E402


def totals(root, dx, t0=None, t1=None):
    """Sum the ledger over a leg: frames, dE, booked, gap (all joules).

    t0/t1 keep the comparison honest when one leg has only a short frame pair left
    (the 3D 0.8 mm archive starts at t=144 s): both sides are then cut to the same window.
    """
    rows = led.report(root, dx)
    if t0 is not None or t1 is not None:
        lo = -float("inf") if t0 is None else float(t0)
        hi = float("inf") if t1 is None else float(t1)
        rows = [row for row in rows if lo <= 0.5 * (row["t0"] + row["t1"]) <= hi]
    if not rows:
        raise SystemExit(f"NO TEETH: {root} has fewer than two frames at t-steps of {led.DT} s")
    out = dict(frames=len(rows) + 1, t0=rows[0]["t0"], t1=rows[-1]["t1"])
    span = max(out["t1"] - out["t0"], 1e-30)
    out["span"] = span
    for key in ("dE", "booked", "gap"):
        out[key] = float(sum(row[key] for row in rows))
        # Rates, because the two legs can carry different frame spacing (the 3D 0.8 mm
        # archive starts at t=144 s); sums over unequal windows are not comparable.
        out[key + "_rate"] = out[key] / span
    out["share"] = 100.0 * out["gap"] / max(abs(out["dE"]), 1e-30)
    return out


def ratios(ax, td):
    """3D/ax for what is measured now and for the booked-only projection."""
    def ratio(a, b):
        return float(a) / float(b) if abs(float(b)) > 0.0 else float("nan")

    return {
        "dE": ratio(td["dE_rate"], ax["dE_rate"]),
        "booked": ratio(td["booked_rate"], ax["booked_rate"]),
        "gap": ratio(td["gap_rate"], ax["gap_rate"]),
        "postfix": ratio(td["booked_rate"], ax["booked_rate"]),
    }


def format_report(ax, td, r, dx):
    """Table plus the two sentences the audit cites."""
    lines = []
    lines.append("leg   dx[mm]  frames  t range [s]      span [s]   dE [J/s]  booked [J/s]  gap [J/s]  gap share")
    for name, leg in (("ax", ax), ("3d", td)):
        lines.append(
            f"{name:<5} {dx * 1e3:>7.3f} {leg['frames']:>7}  "
            f"{leg['t0']:>6.1f}..{leg['t1']:<6.1f} {leg['span']:>8.1f}  "
            f"{leg['dE_rate']:>9.2f} {leg['booked_rate']:>12.2f} {leg['gap_rate']:>10.2f} "
            f"{leg['share']:>9.1f} %"
        )
    lines.append("")
    lines.append(
        f"3D/ax now      : dE {r['dE']:.3f}  booked {r['booked']:.3f}  "
        f"gap {r['gap']:.3f}"
    )
    lines.append(f"3D/ax post-fix : dE -> {r['postfix']:.3f} (booked only, feedback frozen)")
    if 0.9 <= r["postfix"] <= 1.1:
        verdict = "the fix alone would leave the two formats within 10 % -- worth the leg campaign"
    elif r["postfix"] < 1.0 < r["dE"]:
        verdict = (
            "the fix OVERSHOOTS: 3D is the warmer side today and the cooler side after it, "
            "so C5/C6 has to be re-derived, not just re-run"
        )
    else:
        verdict = (
            "the booked exchange is the larger term on both sides: removing the leak "
            "does not close the gap"
        )
    spans = (ax["span"], td["span"])
    if max(spans) > 1.2 * min(spans):
        lines.append(
            f"WARNING: windows differ ({ax['t0']:.0f}..{ax['t1']:.0f} s vs {td['t0']:.0f}..{td['t1']:.0f} s); "
            "rates are decay-dependent, so this row is indicative only"
        )
        verdict = "indicative only -- align the windows before quoting this ratio"
    lines.append(f"VERDICT: {verdict}")
    return lines


def split(spec):
    """DIR:dx (Windows drive colons included)."""
    root, _, dx = spec.rpartition(":")
    if not root:
        raise SystemExit(f"bad --ax/--td value {spec!r}: want DIR:dx")
    return root, float(dx)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=False, metavar="DIR:dx")
    ap.add_argument("--td", required=False, metavar="DIR:dx")
    ap.add_argument("--t0", type=float, default=None, help="keep windows whose midpoint is >= this")
    ap.add_argument("--t1", type=float, default=None, help="keep windows whose midpoint is <= this")
    args = ap.parse_args(argv)
    if not args.ax or not args.td:
        print("NO TEETH: needs --ax DIR:dx and --td DIR:dx (one mesh pair per run)")
        return 2
    (ax_root, ax_dx), (td_root, td_dx) = split(args.ax), split(args.td)
    if abs(ax_dx - td_dx) > 1e-6 * max(ax_dx, td_dx):
        print(f"NO TEETH: the two legs are on different meshes ({ax_dx} vs {td_dx} m); this is a same-dx test")
        return 2
    ax = totals(ax_root, ax_dx, args.t0, args.t1)
    td = totals(td_root, td_dx, args.t0, args.t1)
    r = ratios(ax, td)
    for line in format_report(ax, td, r, ax_dx):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
