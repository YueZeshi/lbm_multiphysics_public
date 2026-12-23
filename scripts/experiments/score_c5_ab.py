"""Score the C5 A/B: bitwise proof for OFF, then the anchor movement.

    OFF  must be bitwise identical to the pre-change tree (SHA256 of every
         sampling CSV).  A bitwise claim is backed by a hash, not an argument.
    ON   pore-velocity species advection.  The round-15 prediction was
         "volatiles retained -> escape delayed -> te_Ys_050 HIGHER".  If that is
         right the fix is warranted; if te_Ys_050 does not move, C5 is demoted
         to a registered, bounded item and the switch is retired with it.

Usage:
    python score_c5_ab.py <off_sampling_dir> <on_sampling_dir> [<baseline_dir>]
"""

import hashlib
import os
import sys

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def series(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None, None
    rows = []
    with open(p, encoding="utf-8") as fh:
        next(fh, None)  # header
        for ln in fh:
            parts = ln.strip().split(",")
            if len(parts) < 2:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue  # not a data row
    if not rows:
        return None, None
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))


def main() -> int:
    off, on = sys.argv[1], sys.argv[2]
    base = sys.argv[3] if len(sys.argv) > 3 else None

    names = sorted(os.listdir(off))
    if base:
        print("=== bitwise proof: OFF leg vs the pre-change baseline ===")
        bad = []
        for n in names:
            p_off, p_base = os.path.join(off, n), os.path.join(base, n)
            if not os.path.exists(p_base):
                print(f"  {n:<44} baseline file absent -- skipped")
                continue
            same = sha(p_off) == sha(p_base)
            print(f"  {n:<44} {'IDENTICAL' if same else 'DIFFERS'}")
            if not same:
                bad.append(n)
        print(
            f"  -> {'the switch is bitwise inert when OFF' if not bad else 'NOT INERT: ' + ', '.join(bad)}"
        )
        print()

    print("=== anchors ===")
    keys = [
        ("char_S_global_integral.csv", "char / m0"),
        ("wood_S_global_integral.csv", "wood / m0"),
        ("intermediate_S_global_integral.csv", "intermediate / m0"),
        ("tar_S_global_integral.csv", "tar (released)"),
        ("syngas_S_global_integral.csv", "syngas (released)"),
    ]
    print(f"{'quantity':<24}{'t (s)':>8}{'OFF':>14}{'ON':>14}{'ON/OFF':>10}")
    print("-" * 70)
    for fname, label in keys:
        to, vo = series(off, fname)
        tn, vn = series(on, fname)
        if vo is None or vn is None:
            print(f"{label:<24}   (file missing: {fname})")
            continue
        n = min(len(vo), len(vn))
        k = n - 1
        ratio = vn[k] / vo[k] if vo[k] not in (0.0,) else float("nan")
        print(f"{label:<24}{tn[k]:8.1f}{vo[k]:14.6e}{vn[k]:14.6e}{ratio:10.4f}")

    # outlet closure on both legs: the retained-volatiles prediction should
    # show up as MORE volatiles still inside / fewer in the outlet channel.
    print()
    print("=== volatility retention (the round-15 prediction) ===")
    for fname, label in (
        ("tar_S_global_integral.csv", "tar"),
        ("syngas_S_global_integral.csv", "syngas"),
    ):
        to, vo = series(off, fname)
        tn, vn = series(on, fname)
        if vo is None or vn is None:
            continue
        n = min(len(vo), len(vn))
        # late-time slope = release rate; a faster escape shows up here
        s_off = np.polyfit(to[n - 4 : n], vo[n - 4 : n], 1)[0]
        s_on = np.polyfit(tn[n - 4 : n], vn[n - 4 : n], 1)[0]
        print(
            f"  {label:<10} late release rate  OFF {s_off:+.4e} /s   "
            f"ON {s_on:+.4e} /s   ON/OFF {s_on / s_off if s_off else float('nan'):.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
