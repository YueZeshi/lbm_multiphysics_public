"""Role: bitwise comparison of one scalar field between two legs at one time.

Callers: _tmp/dh_queue.py, _tmp/kdh_queue.py (DH-P0 / KDH-P0 construction gates),
operator by hand.

Arm designs that claim "this knob cannot act before chemistry starts" (design 8.74.3)
are only testable as a bitwise claim: if the 20 s temperature field differs, either the
arm moved something it did not declare or the no-extent assumption is wrong. This tool
answers exactly that question and nothing else: max|dS|, the nonzero cell count, and a
PASS/FAIL on bit equality.

Exit codes: 0 bit-identical, 1 differs, 2 NO TEETH (missing frame / shape mismatch).
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np


def find_frame(leg, t, dt, tol=0.6):
    """Return the checkpoint closest to t seconds, or None."""
    best = None
    for path in sorted(glob.glob(os.path.join(leg, "ckpt", "step_*.npz"))):
        m = re.search(r"step_(\d+)", os.path.basename(path))
        if not m:
            continue
        tt = int(m.group(1)) * dt
        if abs(tt - t) <= tol:
            best = path
    return best


def load_scalar(path, prefix="TS"):
    data = np.load(path)
    if prefix + "_S" in data.files:
        key = prefix + "_S"
    else:
        keys = [k for k in data.files if k.startswith(prefix)]
        if not keys:
            raise KeyError("no field starting with %r in %s" % (prefix, path))
        key = keys[0]
    return key, np.asarray(data[key], dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", default="ARM=runs/_dh", metavar="LABEL=DIR")
    ap.add_argument("--base", default="BASE=runs/_co05", metavar="LABEL=DIR")
    ap.add_argument("--t", type=float, default=20.0)
    ap.add_argument("--dt", type=float, default=2.5e-3)
    ap.add_argument("--tol", type=float, default=0.6, help="frame tolerance in seconds")
    ap.add_argument("--field", default="TS", help="field prefix, default TS")
    args = ap.parse_args()
    arm_label, arm_dir = args.arm.split("=", 1)
    base_label, base_dir = args.base.split("=", 1)
    fa = find_frame(arm_dir, args.t, args.dt, args.tol)
    fb = find_frame(base_dir, args.t, args.dt, args.tol)
    if not fa or not fb:
        print("NO TEETH missing frames: arm=%s base=%s" % (fa, fb))
        raise SystemExit(2)
    key, a = load_scalar(fa, args.field)
    key_b, b = load_scalar(fb, args.field)
    if a.shape != b.shape:
        print("NO TEETH shape mismatch %s vs %s" % (a.shape, b.shape))
        raise SystemExit(2)
    d = a - b
    print("frames: %s | %s" % (os.path.basename(fa), os.path.basename(fb)))
    print("field %s shape %s  t = %g s" % (key, a.shape, args.t))
    print("%s vs %s" % (arm_label, base_label))
    print("max|d| = %.6e   nonzero cells = %d / %d" % (np.abs(d).max(), int((d != 0).sum()), d.size))
    ok = bool(np.abs(d).max() == 0.0)
    print("BITWISE %s at %g s" % ("PASS" if ok else "FAIL", args.t))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()