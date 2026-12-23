"""Role: judge the P-T3 arm (design 8.76.52) -- is flow topology the carrier of the
3D-vs-ax surface surplus that the wall-heating arm (P-T2) left unexplained?

Callers: manual runs after the 60 s low-inlet legs land
(scripts/experiments/pt3_judge.py --base3d ... --arm3d ... --base-ax ... --arm-ax ...).

The registered constants below are pinned from frames/CSVs read BEFORE the arm existed
(design 8.76.52); the tool refuses to judge when the baseline no longer reproduces them.
"""

import argparse
import io
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
DX_DEFAULT = 1.0e-3
SHAPE = (53, 53, 300)
SURFACE_CELL = (26, 26, 162)
CENTRE_CELL = (26, 26, 150)

BASE3D = {"surface": 726.066, "centre": 337.394}
BASE3D_TOL = 0.01
BASE_AX = {"surface": 707.4306, "centre": 336.6598}
LOW_AX = {"surface": 708.1205, "centre": 336.6833}
AX_TOL = 0.02
T_SAMPLE = 60.0
T_TOL = 1.5

GAP_CRIT = 5.0
CENTRE_CRIT = 2.0
SAME_GAP = 1.0

DEFAULT_BASE3D = "runs/_t879wet21ea40kepsb07/ckpt/step_0024000.npz"
DEFAULT_ARM3D = "runs/_t879lowin/ckpt/step_0024000.npz"
DEFAULT_BASE_AX = "runs/_r9axwet21ea40kepsb07"
DEFAULT_ARM_AX = "runs/_r9axlowin"


def no_teeth(msg):
    print("NO TEETH: " + msg)
    raise SystemExit(2)


def read_frame(path, dx=DX_DEFAULT):
    try:
        d = np.load(path)
    except OSError as exc:
        no_teeth("cannot open %s (%s)" % (path, exc))
    if "TS_S" not in d:
        no_teeth("%s has no TS_S field" % path)
    ts = V_REF + V_SCALE * np.asarray(d["TS_S"], dtype=np.float64)
    if ts.shape != SHAPE:
        no_teeth("%s is %s, expected %s" % (path, ts.shape, SHAPE))
    return {"surface": float(ts[SURFACE_CELL]), "centre": float(ts[CENTRE_CELL])}


def read_pair(path, t=T_SAMPLE, tol=T_TOL):
    try:
        text = io.open(path, encoding="utf-8").read()
    except OSError as exc:
        no_teeth("cannot open %s (%s)" % (path, exc))
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [c.strip() for c in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    if len(rows) < 5:
        no_teeth("%s yielded %d numeric rows" % (path, len(rows)))
    best = min(rows, key=lambda r: abs(r[0] - t))
    if abs(best[0] - t) > tol:
        no_teeth("%s has no sample near %.1f s (nearest %.3f)" % (path, t, best[0]))
    return best[1]


def read_ax(leg):
    return {
        "surface": read_pair(leg + "/TS_surface_point.csv"),
        "centre": read_pair(leg + "/TS_center_point.csv"),
    }


def classify(base3d, arm3d, base_ax, arm_ax):
    gap_base = base3d["surface"] - base_ax["surface"]
    gap_low = arm3d["surface"] - arm_ax["surface"]
    drop3d = base3d["surface"] - arm3d["surface"]
    dropax = base_ax["surface"] - arm_ax["surface"]
    crit = {
        "a": (gap_base - gap_low) >= GAP_CRIT,
        "b": True,
        "c": drop3d > dropax,
    }
    d_centre_base = base3d["centre"] - base_ax["centre"]
    crit["b"] = (abs(arm3d["centre"] - arm_ax["centre"]) <= CENTRE_CRIT
                 and abs(d_centre_base) <= CENTRE_CRIT)
    fals = []
    if abs(gap_base - gap_low) < SAME_GAP:
        fals.append("both formats shifted together")
    out = {
        "gap_base": gap_base,
        "gap_low": gap_low,
        "drop3d": drop3d,
        "dropax": dropax,
        "crit": crit,
        "fals": fals,
    }
    if fals:
        out["verdict"] = "NOT TOPOLOGY"
    elif all(crit.values()):
        out["verdict"] = "CONFIRMED"
    else:
        out["verdict"] = "PARTIAL (" + ",".join([k for k, v in crit.items() if not v]) + " failed)"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base3d", default=DEFAULT_BASE3D)
    ap.add_argument("--arm3d", default=DEFAULT_ARM3D)
    ap.add_argument("--base-ax", dest="base_ax", default=DEFAULT_BASE_AX)
    ap.add_argument("--arm-ax", dest="arm_ax", default=DEFAULT_ARM_AX)
    ap.add_argument("--dx", type=float, default=DX_DEFAULT)
    args = ap.parse_args(argv)

    base3d = read_frame(args.base3d, args.dx)
    drift = max(abs(base3d[k] - BASE3D[k]) for k in BASE3D)
    if drift > BASE3D_TOL:
        no_teeth("baseline 3D frame no longer reproduces the registered constants (max "
                 "drift %.3f K); re-register in design 8.76.52 instead of judging" % drift)
    base_ax = read_ax(args.base_ax)
    dax = max(abs(base_ax[k] - BASE_AX[k]) for k in BASE_AX)
    if dax > AX_TOL:
        no_teeth("baseline ax CSV no longer reproduces the registered constants (max "
                 "drift %.3f K)" % dax)
    arm_ax = read_ax(args.arm_ax)
    arm_ax_drift = max(abs(arm_ax[k] - LOW_AX[k]) for k in LOW_AX)
    if arm_ax_drift > AX_TOL:
        no_teeth("low-inlet ax CSV no longer reproduces the registered constants (max "
                 "drift %.3f K)" % arm_ax_drift)
    arm3d = read_frame(args.arm3d, args.dx)

    print("P-T3 arm readings (design 8.76.52, t = %.0f s)" % T_SAMPLE)
    print("%-18s %10s %10s" % ("quantity", "3D [K]", "ax [K]"))
    print("%-18s %10.3f %10.3f" % ("surface base", base3d["surface"], base_ax["surface"]))
    print("%-18s %10.3f %10.3f" % ("surface low inlet", arm3d["surface"], arm_ax["surface"]))
    print("%-18s %10.3f %10.3f" % ("centre base", base3d["centre"], base_ax["centre"]))
    print("%-18s %10.3f %10.3f" % ("centre low inlet", arm3d["centre"], arm_ax["centre"]))
    res = classify(base3d, arm3d, base_ax, arm_ax)
    print("")
    print("surface gap base %+.3f K, low inlet %+.3f K (change %+.3f K)" % (
        res["gap_base"], res["gap_low"], res["gap_low"] - res["gap_base"]))
    print("surface drop 3D %+.3f K, ax %+.3f K" % (res["drop3d"], res["dropax"]))
    for k in ("a", "b", "c"):
        print("P-T3-%s: %s" % (k, "PASS" if res["crit"][k] else "FAIL"))
    print("falsifiers fired: %s" % (", ".join(res["fals"]) or "none"))
    print("VERDICT: %s" % res["verdict"])
    return 0 if res["verdict"] == "CONFIRMED" else 1


if __name__ == "__main__":
    sys.exit(main())
