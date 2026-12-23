"""Role: mechanical verdict for the reference-matched legs M1 / M2 / M3a / M3b.

Callers: `scripts/experiments/` only (an operator runs it by hand); design
doc `docs/design/acceptance_rescoping_2026-11-23.md` section 8.18 owns the bands.

Reads the sampler CSVs a leg writes (`TS_surface_point.csv`,
`TS_center_point.csv`, `wood_S_global_integral.csv`) at one target time and,
optionally, one checkpoint frame for the hottest gas cell (`TF_S`).  The
prediction bands are copied verbatim from design 8.18:

  M3a  surface temperature inside [756, 781] K   (reference closure replica)
  M3b  surface temperature inside [730, 750] K   (thin-shell estimate)
  M1   surface rise over the base leg [2, 6] K   (gas starts at 783 K)
  M2   surface rise [10, 30] K and hottest gas cell rise [20, 50] K

Exit codes: 0 every band hit, 1 at least one band missed, 2 NO TEETH (a leg
has no sample at the target time, no frame for the M2 gas reading, or no --leg
label matched a registered band - a run that judges nothing is not a pass).
"""

import argparse
import os
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0

BANDS = {
    "m3a": {"mode": "abs", "lo": 756.0, "hi": 781.0},
    "m3b": {"mode": "abs", "lo": 730.0, "hi": 750.0},
    "m1": {"mode": "delta", "lo": 2.0, "hi": 6.0},
    "m2": {"mode": "delta", "lo": 10.0, "hi": 30.0, "gas_lo": 20.0, "gas_hi": 50.0},
}


def no_teeth(msg):
    print("NO TEETH: " + msg)
    raise SystemExit(2)


def series(path):
    if not os.path.exists(path):
        no_teeth("missing " + path)
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s[0].isalpha():
                continue
            f = s.split(",")
            if len(f) < 2:
                continue
            try:
                out.append((float(f[0]), float(f[1])))
            except ValueError:
                continue
    if not out:
        no_teeth("no rows in " + path)
    return out


def at(rows, time, tol, tag):
    best = min(rows, key=lambda r: abs(r[0] - time))
    if abs(best[0] - time) > tol:
        no_teeth("%s has no sample within %.2f s of %.2f (nearest %.3f)"
                 % (tag, tol, time, best[0]))
    return best[1]


def leg(directory, time, tol):
    surf = at(series(os.path.join(directory, "TS_surface_point.csv")), time, tol,
              os.path.join(directory, "TS_surface_point.csv"))
    cent = at(series(os.path.join(directory, "TS_center_point.csv")), time, tol,
              os.path.join(directory, "TS_center_point.csv"))
    wood = series(os.path.join(directory, "wood_S_global_integral.csv"))
    w0 = wood[0][1]
    wt = at(wood, time, tol, os.path.join(directory, "wood_S_global_integral.csv"))
    return {"surface": surf, "centre": cent, "x_pct": 100.0 * (1.0 - wt / w0)}


def hottest_gas(ckpt_dir, time, tol):
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return None
    frames = [p for p in os.listdir(ckpt_dir) if p.startswith("step_") and p.endswith(".npz")]
    if not frames:
        return None
    best = None
    for name in frames:
        with np.load(os.path.join(ckpt_dir, name), allow_pickle=True) as z:
            t = float(np.asarray(z["t"]).reshape(-1)[0])
            if best is None or abs(t - time) < abs(best[0] - time):
                best = (t, name)
    if abs(best[0] - time) > tol:
        return None
    with np.load(os.path.join(ckpt_dir, best[1]), allow_pickle=True) as z:
        s = np.asarray(z["TF_S"], dtype=float)
    return float((V_REF + V_SCALE * s).max())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR, DIR is the sampler directory of the leg")
    ap.add_argument("--base", required=True, help="sampler directory of the base leg")
    ap.add_argument("--ckpt", action="append", default=[],
                    help="LABEL=DIR, checkpoint directory for the hottest gas cell")
    ap.add_argument("--base-ckpt", default=None,
                    help="checkpoint directory of the base leg (for the M2 gas band)")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    args = ap.parse_args(argv)

    base = leg(args.base, args.time, args.tol)
    ck = {}
    for item in args.ckpt:
        label, _, path = item.partition("=")
        ck[label] = path
    base_gas = hottest_gas(args.base_ckpt, args.time, args.tol)

    print("BASE %-42s surface %.3f  centre %.3f  X %.3f %%"
          % (args.base, base["surface"], base["centre"], base["x_pct"]))
    missed = 0
    judged = 0
    for item in args.leg:
        label, _, path = item.partition("=")
        if not path:
            no_teeth("--leg wants LABEL=DIR")
        got = leg(path, args.time, args.tol)
        d_surf = got["surface"] - base["surface"]
        gas = hottest_gas(ck.get(label), args.time, args.tol)
        d_gas = None if (gas is None or base_gas is None) else gas - base_gas
        print("LEG  %-12s %-34s surface %.3f (%+.2f)  centre %.3f (%+.2f)  X %.3f %%"
              % (label, path, got["surface"], d_surf, got["centre"],
                 got["centre"] - base["centre"], got["x_pct"]))
        if gas is not None:
            print("     hottest gas cell %.3f K%s"
                  % (gas, "" if d_gas is None else " (%+.2f vs base)" % d_gas))
        band = BANDS.get(label.lower())
        if band is None:
            print("     %-18s NO BAND REGISTERED, printed only" % "verdict:")
            continue
        judged += 1
        value = got["surface"] if band["mode"] == "abs" else d_surf
        ok = band["lo"] <= value <= band["hi"]
        print("     verdict: %-10s surface %.3f K in [%.2f, %.2f] : %s"
              % (label, value, band["lo"], band["hi"], "PASS" if ok else "FAIL"))
        if "gas_lo" in band:
            if d_gas is None:
                no_teeth("M2 needs --ckpt m2=DIR (and a base frame) for the gas band")
            ok_gas = band["gas_lo"] <= d_gas <= band["gas_hi"]
            print("     verdict: %-10s hottest gas %+.2f K in [%.2f, %.2f] : %s"
                  % ("gas", d_gas, band["gas_lo"], band["gas_hi"],
                     "PASS" if ok_gas else "FAIL"))
            ok = ok and ok_gas
        missed += 0 if ok else 1
    if judged == 0:
        no_teeth("no --leg label matched a registered band (BANDS: %s); a run "
                 "that judges nothing is not a pass" % ", ".join(sorted(BANDS)))
    print("VERDICT: %s" % ("ALL BANDS HIT" if missed == 0 else "%d band(s) missed" % missed))
    return 0 if missed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
