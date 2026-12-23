"""Re-run the ANALYSIS on saved cylinder V&V force CSVs (no re-simulation).

Fixes the St frequency-unit bug (rfftfreq is per-sample; sampling every 5 steps)
and reads fluctuation amplitudes on a T/10-smoothed signal. Regenerates the
summary JSONs in place.

Usage: python scripts/experiments/lbm2d_cylinder_vv_reanalyze.py [out_dir]
"""
import csv
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D, U0, SAMPLE_EVERY = 20.0, 0.1, 5
LIT = {20: {"cd": (2.0, 2.2)}, 100: {"st": (0.160, 0.166), "cd": (1.33, 1.40), "cl_amp": (0.25, 0.34)},
       200: {"st": (0.19, 0.20), "cd": (1.34, 1.54), "cl_amp": (0.55, 0.75)}}


def analyze(arr, re, d_lu=D):
    t, cd, cl = arr[:, 0], arr[:, 1], arr[:, 2]
    out = {}
    if re < 60:
        n4 = len(t) // 4
        c1, c2 = float(cd[-n4:].mean()), float(cd[-2 * n4:-n4].mean())
        out.update(cd_mean=float(cd[-n4:].mean()), cd_std=float(cd[-n4:].std()),
                   cd_drift_rel=abs(c1 - c2) / max(abs(c1), 1e-12))
        lo, hi = LIT[re]["cd"]
        out["pass"] = bool(lo <= out["cd_mean"] <= hi * 1.3 and out["cd_drift_rel"] < 0.02)
        return out
    n = len(t)
    i0 = n * 2 // 5
    cd_s, cl_s = cd[i0:], cl[i0:]
    win = 24
    k = np.ones(win) / win
    cl_sm = np.convolve(cl_s, k, mode="valid")
    cd_sm = np.convolve(cd_s, k, mode="valid")
    c = cl_s - cl_s.mean()
    spec = np.convolve(np.abs(np.fft.rfft(c)), np.ones(5) / 5, mode="same")
    st_axis = np.fft.rfftfreq(len(c)) / SAMPLE_EVERY * d_lu / U0
    band = (st_axis > 0.05) & (st_axis < 0.5)
    ib = int(np.argmax(spec * band))
    if 0 < ib < len(st_axis) - 1:
        y0, y1, y2 = spec[ib - 1], spec[ib], spec[ib + 1]
        dbin = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    else:
        dbin = 0.0
    st_fft = float(st_axis[ib] + dbin * d_lu / U0 / SAMPLE_EVERY / len(c))
    cs = cl_sm - cl_sm.mean()
    sgn = np.sign(cs)
    zc = np.where((sgn[:-1] < 0) & (sgn[1:] > 0))[0]
    st_zc = float(d_lu / (U0 * np.mean(np.diff(zc)) * SAMPLE_EVERY)) if len(zc) > 3 else float("nan")
    out.update(cd_mean=float(cd_s.mean()),
               cd_amp=float((cd_sm.max() - cd_sm.min()) / 2),
               cl_mean=float(cl_s.mean()),
               cl_amp=float((cl_sm.max() - cl_sm.min()) / 2),
               cl_rms=float(cl_sm.std()),
               st_fft=st_fft, st_zerocross=st_zc)
    lo, hi = LIT[re]["st"]
    lo_c, hi_c = LIT[re]["cd"]
    lo_l, hi_l = LIT[re]["cl_amp"]
    out["pass"] = bool(lo <= st_fft <= hi and lo_c <= out["cd_mean"] <= hi_c
                       and lo_l <= out["cl_amp"] <= hi_l
                       and abs(st_fft - st_zc) / st_fft < 0.05)
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "output", "lbm2d_cylinder_vv")
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith("_forces.csv"):
            continue
        stem = fn[:-11]  # cyl_<method>_re<re>[_dN]_forces
        parts = stem.split("_")
        method, re = parts[1], int(parts[2][2:])
        dscale = int(parts[3][1:]) if len(parts) > 4 and parts[3].startswith("d") else 1
        d_lu = D * dscale
        with open(os.path.join(out_dir, fn)) as f:
            rows = list(csv.reader(f))[1:]
        arr = np.array(rows, dtype=float)
        upd = analyze(arr, re, d_lu)
        jpath = os.path.join(out_dir, f"cyl_{method}_re{re}_summary.json")
        with open(jpath) as f:
            summary = json.load(f)
        summary.update(upd)
        with open(jpath, "w") as f:
            json.dump(summary, f, indent=2)
        key = "Cd" if re < 60 else "St"
        val = upd.get("cd_mean") if re < 60 else upd.get("st_fft")
        print(f"{stem}: {key}={val:.4f} pass={upd['pass']}")


if __name__ == "__main__":
    main()
