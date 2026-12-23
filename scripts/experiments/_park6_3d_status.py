"""Print per-leg progress of a park6 3D campaign run (sampling-CSV based).

Role: monitoring helper (the CLI buffers its log when stdout is redirected).
Callers: manual.

The sampling interval is 10 s, so ``rows/t`` in the CSV is the reliable
progress signal: row count ``n`` means the leg reached ``(n-2)*10`` s.
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEMPS_DEFAULT = "633 688 736 783 831 879"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/park6_3d_2026-11-01_w100")
    ap.add_argument("--temps", default=TEMPS_DEFAULT)
    ap.add_argument("--end", type=float, default=100.0)
    args = ap.parse_args()

    root = REPO / args.root
    evid = REPO / "tests/docs/experiments/park6_3d_2026-11-01"
    for temp in args.temps.split():
        leg = root / f"park6_T{temp}_3d" / f"T{temp}"
        csv_path = leg / "wood_S_global_integral.csv"
        exit_json = evid / f"T{temp}_park6_3d{root.name.split('_')[-1]}_exit.json"
        if not csv_path.is_file():
            state = "no-csv (compiling or not started)"
            if exit_json.is_file():
                state = f"exit json: {exit_json.read_text(encoding='utf-8').strip()[:120]}"
            print(f"T{temp}: {state}")
            continue
        rows = [
            r for r in csv_path.read_text(encoding="utf-8").splitlines()
            if r and not r.startswith("#") and not r.startswith("t ")
        ]
        t_end = float(rows[-1].split(",")[0]) if rows else float("nan")
        frac = 100.0 * t_end / args.end if args.end else float("nan")
        print(f"T{temp}: rows={len(rows)} t={t_end:7.1f} s  ({frac:5.1f} % of {args.end:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
