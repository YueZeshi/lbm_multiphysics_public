"""Role: print the 879 K same-mesh triple (ax and the two 3D dose legs) against the reference.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.217 (R9-3D verdict table).

The numbers come from the same reader the battery uses (sp_judge.read_row), so a row here is
bit-identical to what sp_judge / the acceptance battery would record.  Kept separate from
sp_judge because that tool judges a PAIR at one time; this one shows the TIME HISTORY of a
pair, the dose lever (bandPasses 3.25 vs 12.5) on the same mesh, and the delta to the 879 K
OpenFOAM reference (probe 6 = surface, probe 4 = centre).

Usage:
    python scripts/experiments/r93d_table.py                 # times 5/20/50/150
    python scripts/experiments/r93d_table.py --times 10 30   # custom times
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

from ref_shape_judge import at_time, read_ref  # noqa: E402

# The reader lives in the judgment instrument; import it by path so this tool can never
# drift from the numbers the battery records.
_spec = importlib.util.spec_from_file_location("sp_judge", HERE.parent / "sp_judge.py")
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

# label -> (run dir, dx in mm).  All three legs are 1.0 mm at 879 K; the ax leg is the
# same-mesh reference column, the two 3D legs differ ONLY in the dose key bandPasses.
LEGS = {
    "ax_12.5": ("runs/_r9ax", 1.0),
    "3d_3.25": ("runs/_t879dx10", 1.0),
    "3d_12.5": ("runs/_t879dx10d125", 1.0),
}

REF_DIR = REPO / "data/reference/park_macro_tga/879K/of3d"
REF_TOL = 1.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--times", nargs="+", type=float, default=[5.0, 20.0, 50.0, 150.0])
    args = ap.parse_args(argv)

    if not REF_DIR.is_dir():
        print("NO TEETH: reference dir %s is missing" % REF_DIR)
        return 1
    ref_s = read_ref(REF_DIR / "temperature_probes_1s.csv", 6)
    ref_c = read_ref(REF_DIR / "temperature_probes_1s.csv", 4)

    read = 0
    for t in args.times:
        rs = at_time(ref_s, t, REF_TOL)
        rc = at_time(ref_c, t, REF_TOL)
        print("t = %.1f s   ref surface %.3f   ref centre %.3f"
              % (t, rs if rs is not None else float("nan"),
                 rc if rc is not None else float("nan")))
        for label, (run_dir, dx) in LEGS.items():
            if not (REPO / run_dir).is_dir():
                print("  %-8s MISSING %s" % (label, run_dir))
                continue
            row = sp.read_row(label, str(REPO / run_dir), dx, t)
            if row is None:
                print("  %-8s NO READING at %.1f s (leg unfinished or too short)" % (label, t))
                continue
            read += 1
            d_s = row["TS_surface"] - rs if rs is not None else float("nan")
            d_c = row["TS_center"] - rc if rc is not None else float("nan")
            print("  " + sp.fmt(row) + "   d_surface %+7.2f  d_centre %+7.2f" % (d_s, d_c))
        print()

    if read == 0:
        print("NO TEETH: not a single row could be read from any leg")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
