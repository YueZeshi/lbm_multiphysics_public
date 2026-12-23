"""Role: delete checkpoint frames that no judgement needs, without ever emptying the directory.

Callers: _tmp/t879_3d10b.py and the arm queues; tests/core/test_thin_ckpt.py.

Why this exists: a queue script once ran its thinning pass unconditionally after a leg failed
at t = 136 s, matched none of its four targets (the 0 s frame had been consumed by a restart),
and deleted every checkpoint of a three hour leg. The deletion was silent: the log said
"kept 0 frames" only after the fact. The rule that prevents it is structural, not careful:
compute the selection first, refuse to delete anything unless EVERY requested time has a frame
within tolerance, and never delete the newest frame (it is the only restart point).

Exit codes: 0 thinned (or dry run), 2 NO TEETH (a requested time has no frame; nothing deleted).
"""
from __future__ import annotations

import argparse
import glob
import os
import re


def frame_times(ckpt_dir, dt):
    """Return [(path, t_seconds)] sorted by step number."""
    rows = []
    for path in glob.glob(os.path.join(ckpt_dir, "step_*.npz")):
        m = re.search(r"step_(\d+)", os.path.basename(path))
        if m:
            rows.append((int(m.group(1)) * dt, path))
    rows.sort()
    return [(path, t) for t, path in rows]


def select(rows, keep, tol):
    """Return (kept_paths, missing_targets) choosing the nearest frame per target."""
    kept = []
    missing = []
    for target in keep:
        best = None
        for path, t in rows:
            if abs(t - target) <= tol and (best is None or abs(t - target) < best[0]):
                best = (abs(t - target), path)
        if best is None:
            missing.append(target)
        else:
            kept.append(best[1])
    if rows:
        kept.append(rows[-1][0])
    return sorted(set(kept)), missing


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="checkpoint directory")
    ap.add_argument("--dt", type=float, required=True, help="time step [s]")
    ap.add_argument("--keep", default="0,20,50,150", help="times to keep [s], comma separated")
    ap.add_argument("--tol", type=float, default=0.6, help="frame tolerance [s]")
    ap.add_argument("--dry-run", action="store_true", help="report the selection only")
    args = ap.parse_args()
    keep = [float(v) for v in args.keep.split(",") if v.strip()]
    rows = frame_times(args.ckpt, args.dt)
    if not rows:
        print("NO TEETH no step_*.npz under %s" % args.ckpt)
        raise SystemExit(2)
    print("frames %d  t = %.3f .. %.3f s" % (len(rows), rows[0][1], rows[-1][1]))
    kept, missing = select(rows, keep, args.tol)
    if missing:
        print("NO TEETH no frame within %.2f s of: %s (nothing was deleted)"
              % (args.tol, ", ".join("%g s" % m for m in missing)))
        raise SystemExit(2)
    drop = [path for path, _t in rows if path not in kept]
    print("keep %d: %s" % (len(kept), ", ".join(os.path.basename(p) for p in kept)))
    print("drop %d" % len(drop))
    if args.dry_run:
        print("DRY RUN: nothing deleted")
        return
    for path in drop:
        os.remove(path)
    print("THINNED: kept %d, deleted %d, files now %d"
          % (len(kept), len(drop), len(frame_times(args.ckpt, args.dt))))


if __name__ == "__main__":
    main()