"""OF-strict 736 K Park3 leg: persist the merged-solver run readings as a table.

Role:
    Turn one already-finished run directory into the readings table that
    ```` quotes,
    so every number in that report is script-generated (R68) and each line can
    be falsified by re-running this script.
Callers:
    Humans / agents reproducing the "update solver + run pyrolysis"
    session; the report above; ``docs/devlog//.md``.

The metric definitions are NOT re-implemented here: they are imported from
``park3_of_aligned_compare.analyze`` so the report and the OF comparison can
never disagree about how a sampling CSV is parsed (R52 / R64).

Usage (PowerShell, repo root)::

    .venv\\Scripts\\python.exe scripts\\experiments\\ofstrict_736_readings.py \\
        runs\\benchmarks\\park3_ax\\ofstrict_\\T736_park3_ofstrict
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The analyzer lives next to this file; import it rather than re-deriving the
# metrics (a second definition would be a silent divergence).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from park3_of_aligned_compare import analyze  # noqa: E402

# Built-in OF reference row, same book as the report's OF column: the
# ``OF ax`` row of ````
# section 2, which is also ``OF_AX_736`` inside ``park3_of_aligned_compare``.
OF_AX_736 = {
    "te_Ys_050_s": 221.1,
    "X_end_pct": 78.72,
    "char_frac_end": 0.212768,
    "Tc_peak_K": 958.9,
    "Ts_peak_K": 738.8,
}

# Archived pre-fix leg, quoted from
# ````
# section 6 (tree 31a02eaf, run ``runs/ofaligned_fix2_736``).  These are
# REFERENCES to that report, not measurements of this script -- the run
# directory is not in the repository and is not required here.
ARCHIVED_736 = {
    "te_Ys_050_s": 208.59,
    "X_end_pct": 78.18,
    "char_frac_end": 0.2182,
    "Tc_peak_K": 736.25,
    "Ts_peak_K": 734.30,
}

ROW_ORDER = [
    ("te_Ys_050_s", "te (y_solid=0.50) [s]", "{:.4f}"),
    ("X_end_pct", "X_end [%]", "{:.4f}"),
    ("char_frac_end", "char_frac_end [-]", "{:.6f}"),
    ("Tc_peak_K", "Tc_peak [K]", "{:.4f}"),
    ("Ts_peak_K", "Ts_peak [K]", "{:.4f}"),
]


def _pct(new: float, ref: float) -> str:
    if ref == 0.0:
        return "n/a"
    return f"{(new - ref) / ref * 100.0:+.2f} %"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", help="finished run directory (holds sampling/)")
    ap.add_argument("--label", default="merged solver run")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(
            f"[ofstrict736] {run_dir} is not a directory -- pass the run dir that "
            "holds sampling/ (runs/ is gitignored, so a clean clone has none)")
    res = analyze(run_dir, args.label)

    print(f"run_dir : {run_dir}")
    print(f"label   : {res['label']}")
    print(f"samples : {res['n_samples']}  t_end = {res['t_end_s']} s  "
          f"m0 = {res['m0_kg']:.10e} kg")
    print()
    header = f"{'metric':<24}{'merged':>14}{'archived 736':>16}{'OF ax 736':>14}"
    print(header)
    print("-" * len(header))
    for key, name, fmt in ROW_ORDER:
        got = fmt.format(res[key])
        arch = fmt.format(ARCHIVED_736[key])
        of = fmt.format(OF_AX_736[key])
        print(f"{name:<24}{got:>14}{arch:>16}{of:>14}")

    print()
    print("delta vs archived pre-fix leg :")
    for key, name, _ in ROW_ORDER:
        print(f"  {name:<24}{_pct(res[key], ARCHIVED_736[key])}")
    print("delta vs OF ax 736            :")
    for key, name, _ in ROW_ORDER:
        print(f"  {name:<24}{_pct(res[key], OF_AX_736[key])}")

    # A run that never reached endTime is not a comparable reading: say so
    # loudly instead of printing a table that silently means something else.
    if res["n_samples"] < 161:
        print(f"\nWARNING: only {res['n_samples']} samples (161 = full 0..800 s at "
              "5 s). This run did NOT reach endTime; the table above is a "
              "truncated reading, not a completion.")
    else:
        print(f"\nOK: {res['n_samples']} samples == full 0..800 s at 5 s cadence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
