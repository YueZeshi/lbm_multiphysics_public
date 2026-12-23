"""Where the ax mesh response comes from: stored solid energy vs capacity inventory.

Role:
    For one format at several dx, print the solid sensible energy E, the capacity inventory
    C_tot, the solid volume and the capacity-weighted temperature Ts_bar at chosen times,
    straight from archived checkpoints via park6_channel_budget.series/absolute.
Callers:
    audit 5.24 (ax 0.9 mm bump), README 8.116, tests/core/test_park6_mesh_energy.py.

Why: audit 5.22 found ax TS_center reverses between 0.8 and 1.0 mm (435.086 / 458.792 /
452.423 K).  Ts_bar moves with it, so the question is arithmetic: is the bump more ENERGY
stored, or the same energy over a smaller capacity inventory?  At t = 25 s the answer is
energy already (565.74 / 598.06 / 488.73 J, identical C_tot = 9.73000) => the reversal is
born in the heating, before any chemistry; by t = 150 s the 0.9 mm leg also carries 2.1 %
less capacity (more conversion), which amplifies it.

Usage:
    python scripts/experiments/park6_mesh_energy.py --t 25 50 150
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import park6_channel_budget as cb  # noqa: E402

# Measured legs: 1.0 / 0.9 / 0.8 mm at T783, all with 25 s checkpoints.
LEGS = (
    ("ax:1.0mm", "runs/_axprobe/T783_ax150_eqdepth", 1.0e-3),
    ("ax:0.9mm", "runs/_axprobe/T783_ax150_eqdepth_dx0p90c", 9.0e-4),
    ("ax:0.8mm", "runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck", 8.0e-4),
)
DEFAULT_TIMES = (25.0, 50.0, 150.0)
# The checkpoint time is f32 and anneals (25.0007, 49.9923, 150.0686), so a requested
# round time has to be matched with a window rather than equality.
TIME_TOL = 0.1
# Capacity equality floor: at t = 25 s nothing has been consumed, so every leg must carry
# the same inventory to f32 noise.  A leg that violates this has a different solid gate.
CAP_REL_TOL = 1.0e-5
# A reversal below these is rounding: 1 J on E, 0.05 K on Ts_bar.
FLOOR_E = 1.0
FLOOR_T_BAR = 0.05


def metrics(snap):
    """E, C_tot, V_solid, Ts_bar for one snapshot (ledger cell volume and gate)."""
    V = snap["V"]
    C = snap["C_s"]
    dT = snap["Ts"] - 305.0
    c_tot = float((C * V).sum())
    e = float((C * dT * V).sum())
    ts_bar = float((C * snap["Ts"] * V).sum() / c_tot) if c_tot > 0.0 else float("nan")
    return {
        "t": float(snap["t"]),
        "E": e,
        "C_tot": c_tot,
        "V_solid": float((snap["solid"] * V).sum()),
        "Ts_bar": ts_bar,
    }


def matches(t_value, t_request):
    """True when a checkpoint time answers a requested round time (f32 anneal window)."""
    return abs(float(t_value) - float(t_request)) <= TIME_TOL


def probe(legs, times):
    """[label, dx, t, E, C_tot, V_solid, Ts_bar] at every requested time present."""
    rows = []
    for label, root, dx in legs:
        for snap in cb.series(root, label, dx=dx):
            m = metrics(snap)
            if any(matches(m["t"], t) for t in times):
                rows.append(dict(label=label, dx=dx, **m))
    return rows


def format_table(rows):
    """One line per leg; E and C_tot carry the argument, so they get the width."""
    out = ["%-9s %7s %10s %10s %11s %9s"
           % ("leg", "dx[mm]", "E[J]", "C_tot", "V_solid", "Ts_bar")]
    for r in rows:
        out.append("%-9s %7.3f %10.3f %10.5f %11.4e %9.2f"
                   % (r["label"], 1000.0 * r["dx"], r["E"], r["C_tot"], r["V_solid"],
                      r["Ts_bar"]))
    return chr(10).join(out)


def capacity_spread(rows):
    """Relative spread of C_tot (0 => same inventory, so Ts_bar moves only by energy)."""
    caps = [r["C_tot"] for r in rows]
    if not caps:
        return float("nan")
    mean = sum(caps) / len(caps)
    return (max(caps) - min(caps)) / mean if mean > 0.0 else float("nan")


def reversal(rows, key):
    """(middle row, d_left, d_right) when the middle reading beats both neighbours.

    The legs are ordered as given, so this only reports a shape: it never interpolates and
    never claims an order.  d_left = middle - first, d_right = middle - last.
    """
    floor = FLOOR_E if key == "E" else FLOOR_T_BAR
    if len(rows) < 3:
        return None
    first, mid, last = rows[0], rows[1], rows[2]
    d_left = mid[key] - first[key]
    d_right = mid[key] - last[key]
    if d_left * d_right > 0.0 and min(abs(d_left), abs(d_right)) > floor:
        return mid, d_left, d_right
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", default=[],
                    help="LABEL=DIR:DX (repeatable); defaults to the three ax mesh legs")
    ap.add_argument("--t", type=float, nargs="+", default=list(DEFAULT_TIMES))
    args = ap.parse_args()
    legs = []
    for spec in args.leg:
        label, rest = spec.split("=", 1)
        root, dx = rest.rsplit(":", 1)
        legs.append((label, root, float(dx)))
    legs = legs or list(LEGS)
    rows = probe(legs, args.t)
    if not rows:
        print("NO TEETH: no checkpoint matched the requested times under any leg")
        return 2
    for t in args.t:
        at_t = [r for r in rows if matches(r["t"], t)]
        if not at_t:
            continue
        print("")
        print("t = %.1f s (matched at %.4f s)" % (t, at_t[0]["t"]))
        print(format_table(at_t))
        print("  capacity spread across legs: %.3e (floor %.1e)"
              % (capacity_spread(at_t), CAP_REL_TOL))
        for key, floor in (("E", FLOOR_E), ("Ts_bar", FLOOR_T_BAR)):
            hit = reversal(at_t, key)
            if hit is None:
                print("  %s: no reversal along the listed legs (floor %g)" % (key, floor))
            else:
                _, dl, dr = hit
                print("  %s: middle leg is %+.3f vs the first and %+.3f vs the last"
                      " -- a reversal, not a trend" % (key, dl, dr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
