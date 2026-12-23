"""Extract the campaign anchor set from a sampling dir and compare it to OF-ax.

WHY METRIC-BY-METRIC
--------------------
Round 23 measured ONE number (char/m0, 11.3 % low) and that alone does not
localise anything.  The anchor table has several, and the PATTERN says which
term is wrong:

  char low + Ts_center_peak low   -> the particle is under-heated: external
                                     heat transfer too weak / too slow
  char low + Ts_center_peak right -> the chemistry (yield split) is off
  Tgas_center_peak off           -> the gas phase / outlet is off, not the
                                     particle
  te_Ys_050 way off but char near -> the rate is off, not the endpoint

Reference (data/reference/park_macro_tga/anchors.csv, 688 K):
    ofax  char 0.2301  te_090 171.5  te_075 230.3  te_050 310.7
          Ts_center_peak 446.7  Tgas_center_peak 701.7

te_xxx is the first-crossing time of m_total/m0 below xxx, with
m_total = wood + intermediate + char and m0 = wood at t=0 -- the same
definition the reference file documents.

Usage:
    python extract_anchors.py <sampling_dir> [level_K]
"""

import os
import sys

import numpy as np

SPECIES = ("wood", "intermediate", "char", "tar", "syngas")
OF = {
    "688": dict(
        char=0.2301,
        te_090=171.5,
        te_075=230.3,
        te_050=310.7,
        ts_peak=446.7,
        tgas_peak=701.7,
        exp_char=0.2420,
    ),
    "879": dict(
        char=0.1836,
        te_090=33.9,
        te_075=63.6,
        te_050=114.1,
        ts_peak=205.6,
        tgas_peak=919.2,
        exp_char=0.1710,
    ),
}


def series(d, name, col=1):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None, None
    t, v = [], []
    with open(p, encoding="utf-8") as fh:
        for ln in fh:
            parts = ln.strip().split(",")
            if len(parts) <= col:
                continue
            try:
                t.append(float(parts[0]))
                v.append(float(parts[col]))
            except ValueError:
                continue
    return (np.array(t), np.array(v)) if t else (None, None)


def first_crossing(t, y, level):
    """First time y drops to or below `level` (None if it never does)."""
    below = np.nonzero(y <= level)[0]
    if below.size == 0:
        return None
    i = int(below[0])
    if i == 0:
        return float(t[0])
    y0, y1 = y[i - 1], y[i]
    if y0 == y1:
        return float(t[i])
    f = (y0 - level) / (y0 - y1)
    return float(t[i - 1] + f * (t[i] - t[i - 1]))


def main() -> int:
    d = sys.argv[1]
    lvl = sys.argv[2] if len(sys.argv) > 2 else "688"
    ref = OF[lvl]

    curves = {}
    for sp in SPECIES:
        curves[sp] = series(d, f"{sp}_S_global_integral.csv")
    if any(v[0] is None for v in curves.values()):
        missing = [s for s, v in curves.items() if v[0] is None]
        print(f"missing sampling: {missing}")
        return 1

    t = curves["wood"][0]
    n = min(len(curves[s][1]) for s in SPECIES)
    m = {s: curves[s][1][:n] for s in SPECIES}
    t = t[:n]
    m0 = m["wood"][0]
    total = m["wood"] + m["intermediate"] + m["char"]

    char_m0 = m["char"][-1] / m0
    te = {k: first_crossing(t, total / m0, k / 100.0) for k in (90, 75, 50, 25)}

    _t, ts = series(d, "TS_center_point.csv")
    _t, tf = series(d, "TF_center_point.csv")

    print(f"=== {lvl} K campaign leg, from {d} ===")
    print(f"window {t[-1]:.0f} s\n")
    rows = [
        ("char/m0", char_m0, ref["char"], "{:.4f}"),
        ("te_Ys_090 (s)", te[90], ref["te_090"], "{:.1f}"),
        ("te_Ys_075 (s)", te[75], ref["te_075"], "{:.1f}"),
        ("te_Ys_050 (s)", te[50], ref["te_050"], "{:.1f}"),
        ("te_Ys_025 (s)", te[25], None, "{:.1f}"),
        ("Ts_centre peak (K)", float(ts.max()), ref["ts_peak"], "{:.1f}"),
        ("Tgas_centre peak (K)", float(tf.max()), ref["tgas_peak"], "{:.1f}"),
    ]
    print(f"{'metric':<22}{'ax (this tree)':>16}{'ofax':>12}{'ax/ofax':>10}  reading")
    print("-" * 78)
    for name, got, want, fmt in rows:
        if got is None:
            print(f"{name:<22}{'never crossed':>16}{'-':>12}{'-':>10}")
            continue
        g = fmt.format(got)
        if want is None:
            print(f"{name:<22}{g:>16}{'-':>12}{'-':>10}")
            continue
        ratio = got / want if want else float("nan")
        flag = "  LOW" if ratio < 0.97 else ("  HIGH" if ratio > 1.03 else "  ok")
        print(f"{name:<22}{g:>16}{fmt.format(want):>12}{ratio:10.3f}{flag}")
    print()
    print(
        f"char/m0 vs the Park experiment value {ref['exp_char']:.4f}: "
        f"{char_m0 / ref['exp_char']:.3f}x"
    )
    print()
    print("READING: char low with Ts_peak low  => under-heated particle (external")
    print("         heat transfer).  char low with Ts_peak right => the yield")
    print("         split / chemistry.  Tgas_peak off => the gas phase.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
