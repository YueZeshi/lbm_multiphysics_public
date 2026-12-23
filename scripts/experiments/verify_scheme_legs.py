"""Verify a T-scan family's legs: run identity, coverage, and an activity canary.

Role: the whole-family leg gate.  Per furnace level it asks
`scripts/experiments/sweep_leg_guard.py` whether the sampling directory really
holds the run this family expects, then checks the leg reached its canonical
endTime, then prints the terminal solid inventory and an activity canary.

Why the identity half is not optional: on two different six-reaction
parameterisations both called themselves `ax_ofcp_T736_park6`, so an archived leg
sat at the repository root under the name the new family expected.  The sweep
driver decides run-or-skip from leg COVERAGE, so it would have SKIPPED 736 K
rather than run it, and every reader of that directory would have quoted the other
parameter set's numbers.  Coverage alone cannot see that; only the run name
stamped into the sampling header can.

Why the canary: a leg can be complete and still have done no chemistry (a scheme
swap that silently failed to bind makes the run a replay).  A present, complete
leg whose char inventory is zero, or whose intermediate never forms in a family
that declares one, is a defect and fails here.

Callers: an operator runs it before quoting a family; the readings are archived in
the campaign report's evidence snapshot.

Usage (from the repository root; never `uv run`):

  .venv/Scripts/python.exe scripts/experiments/verify_scheme_legs.py --scheme park6
  .venv/Scripts/python.exe scripts/experiments/verify_scheme_legs.py --scheme park6comsol --strict

Exit: 0 = every present leg passed; 1 = some leg failed identity or the canary, or
`--strict` was asked for and a leg is missing or below 98 % of its endTime while
at least one leg was readable; 2 = no leg was readable at all (a gate that read
nothing is not a pass, and that verdict is taken before the strict failure so an
all-missing family reports NO TEETH rather than a bare FAIL).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import sweep_leg_guard as guard  # noqa: E402
import tscan_data as td  # noqa: E402

SCHEMES = ("park5", "park6", "park6comsol", "m3")


def peak(t, v):
    """(time, value) at the maximum, or (None, None) when there is no series."""
    if not t:
        return None, None
    i = max(range(len(v)), key=lambda k: v[k])
    return t[i], v[i]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scheme", default="park6", choices=SCHEMES)
    ap.add_argument("--strict", action="store_true",
                    help="a leg that has not run yet, or is still short of its "
                         "endTime, is also a failure")
    a = ap.parse_args(argv)

    state = td.scan_state(a.scheme)
    print(f"scheme = {a.scheme}   family size = {len(state)}   "
          f"sampling root = {td.SAMPLING_ROOT}")
    print(f"{'T[K]':>5} {'t_end':>8} {'endTime':>8} {'cov':>6} {'identity':>8} "
          f"{'wood/m0':>9} {'char/m0':>9} {'inter_pk':>11}  canary")

    bad = absent = readable = 0
    m0_seen = None
    for rec in state:
        T = int(rec["T"])
        d = Path(rec["d"])
        end = float(rec["end"])
        run = rec["run"]
        if not d.is_dir():
            print(f"{T:>5} {'--':>8} {end:>8.0f} {'--':>6} {'--':>8} "
                  f"{'--':>9} {'--':>9} {'--':>11}  NOT RUN")
            absent += 1
            if a.strict:
                bad += 1
            continue
        readable += 1
        try:
            guard.check_leg(d, run)
        except guard.WrongLeg as e:
            bad += 1
            print(f"{T:>5} {'--':>8} {end:>8.0f} {'--':>6} {'WRONG':>8} "
                  f"{'--':>9} {'--':>9} {'--':>11}  {e}")
            continue

        t_end = float(rec["t_end"] or 0.0)
        cov = t_end / end if end else 0.0
        _, w = guard.read_series(d, "wood_S_global_integral")
        _, c = guard.read_series(d, "char_S_global_integral")
        ti, iv = guard.read_series(d, "intermediate_S_global_integral")
        m0 = w[0] if w else float("nan")
        if m0_seen is None:
            m0_seen = m0
        wood = (w[-1] / m0) if w else float("nan")
        char = (c[-1] / m0) if c else float("nan")
        _tp, ipk = peak(ti, iv)

        notes = []
        if cov < 0.98:
            notes.append(f"PARTIAL (t={t_end:.0f}/{end:.0f} s -- not quotable)")
            if a.strict:
                bad += 1
        if not char > 0.0:
            notes.append("NO CHAR -- chemistry did not run")
            bad += 1
        if a.scheme != "park5" and not (ipk and ipk > 0.0):
            notes.append("NO INTERMEDIATE -- this family declares one")
            bad += 1
        canary = "ACTIVE" if not notes else "; ".join(notes)
        ipk_s = f"{ipk:.4e}" if ipk is not None else "--"
        print(f"{T:>5} {t_end:>8.1f} {end:>8.0f} {cov:>6.3f} {'OK':>8} "
              f"{wood:>9.4f} {char:>9.4f} {ipk_s:>11}  {canary}")

    print(f"RESULT scheme={a.scheme} present={readable} not_run={absent} "
          f"failed={bad}"
          + (f" m0={m0_seen * 1e3:.4f} g" if m0_seen else ""))
    if readable == 0:
        print("VERDICT: NO TEETH -- nothing was readable")
        return 2
    if bad:
        print("VERDICT: FAIL")
        return 1
    print("VERDICT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
