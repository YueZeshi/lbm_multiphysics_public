"""Move every existing root-level run-output directory into ``runs/``.

The workspace tidy (branch ``chore/run-outputs-under-runs``) collects all
generated run data under one git-ignored ``runs/`` root.  The configs have
already been migrated (``migrate_config_outputs_to_runs.py``) so new runs land
there; this script relocates the *existing* directories that are still sitting
at the repository root:

    sampling_*   vtk_*   ckpt_*   output_*   output/   vtk/   jitprobe_*
    baseline3d   mesh_convergence_ax   visualization_*   _tmp_aot_ax   _viz/

Only directories are considered.  Anything already inside ``runs/`` is skipped
(``_archive`` and ``agent_reports`` are NOT run output and are never touched),
and the move is idempotent: a target that already exists is reported and left
alone instead of being merged or overwritten.

A ``--dry-run`` (default) prints the plan; ``--apply`` performs the moves.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"

# Prefixes / exact names that identify a generated run-output directory.
PATTERNS = (
    "sampling_*", "vtk_*", "ckpt_*", "output_*", "jitprobe_*",
    "visualization_*", "baseline3d", "mesh_convergence_ax",
    "_tmp_aot_ax", "_viz",
)
# Bare names produced by older defaults (`vtk: {path: vtk}`, `output/`).
EXACT = ("output", "vtk", "ckpt", "snapshot", "result", "sampling")


def candidates() -> list[Path]:
    seen: dict[Path, None] = {}
    for pat in PATTERNS:
        for p in sorted(REPO.glob(pat)):
            if p.is_dir() and p != RUNS:
                seen.setdefault(p)
    for name in EXACT:
        p = REPO / name
        if p.is_dir():
            seen.setdefault(p)
    return sorted(seen)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true",
                    help="perform the moves (default: dry run)")
    args = ap.parse_args()

    if not RUNS.exists():
        print(f"NO TEETH: {RUNS} does not exist — run the config migration first",
              file=sys.stderr)
        return 1

    RUNS.mkdir(parents=True, exist_ok=True)
    moved = skipped = 0
    for src in candidates():
        dst = RUNS / src.name
        if dst.exists():
            print(f"SKIP {src.name}: {dst} already exists")
            skipped += 1
            continue
        print(f"{'MOVE' if args.apply else 'WOULD MOVE'} {src.name} -> runs/{src.name}")
        if args.apply:
            shutil.move(str(src), str(dst))
        moved += 1
    print(f"directories: {moved} moved, {skipped} skipped")
    if not args.apply:
        print("(dry run — pass --apply to move)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
