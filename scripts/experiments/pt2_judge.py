
"""Role: judge the P-T2 diagnostic arm (design 8.76.51) -- does the box side-wall heat
input carry the 3D surface surplus?

Callers: manual runs after the 60 s insulated-lateral-wall leg lands
(scripts/experiments/pt2_judge.py --arm runs/_t879wallgrad/ckpt/step_0024000.npz).

The pre-registered baseline readings and thresholds live in design 8.76.51 and are
repeated here as constants; the tool refuses to judge if the baseline frame no longer
reproduces them (teeth: a silently changed parent must not be judged against stale
constants).
"""

import argparse
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
DX_DEFAULT = 1.0e-3
SHAPE = (53, 53, 300)
SURFACE_CELL = (26, 26, 162)
CENTRE_CELL = (26, 26, 150)
CENTRE_XY = (0.0265, 0.0265)
PLANE_K = 150
SHELL_MM = (12.7, 13.5)
WALL_MM = (24.0, 26.5)

BASE = {"surface": 726.066, "centre": 337.394, "shell_gas": 707.373, "wall_gas": 857.695}
BASE_TOL = 0.01
CRIT = {"a": 5.0, "b": 2.0, "c": 10.0, "d": 20.0}
FALS = {"F1": 2.0, "F2": 5.0, "F3": 30.0}
DEFAULT_BASE = "runs/_t879wet21ea40kepsb07/ckpt/step_0024000.npz"
DEFAULT_ARM = "runs/_t879wallgrad/ckpt/step_0024000.npz"


def no_teeth(msg):
    print("NO TEETH: " + msg)
    raise SystemExit(2)


def read_leg(path, dx=DX_DEFAULT):
    try:
        d = np.load(path)
    except OSError as exc:
        no_teeth("cannot open %s (%s)" % (path, exc))
    for key in ("TS_S", "TF_S", "solid"):
        if key not in d:
            no_teeth("%s has no %s field" % (path, key))
    ts = V_REF + V_SCALE * np.asarray(d["TS_S"], dtype=np.float64)
    tf = V_REF + V_SCALE * np.asarray(d["TF_S"], dtype=np.float64)
    solid = np.asarray(d["solid"], dtype=np.float64)
    if solid.shape != SHAPE:
        no_teeth("%s is %s, expected %s" % (path, solid.shape, SHAPE))
    xs = (np.arange(SHAPE[0]) + 0.5) * dx
    xx, yy = np.meshgrid(xs - CENTRE_XY[0], xs - CENTRE_XY[1], indexing="ij")
    rad = np.sqrt(xx ** 2 + yy ** 2)
    gas = solid[:, :, PLANE_K] < 0.01
    tf_plane = tf[:, :, PLANE_K]
    shell = gas & (rad >= SHELL_MM[0] * 1e-3) & (rad < SHELL_MM[1] * 1e-3)
    wall = gas & (rad >= WALL_MM[0] * 1e-3) & (rad < WALL_MM[1] * 1e-3)
    if shell.sum() == 0 or wall.sum() == 0:
        no_teeth("%s has no gas cells in the shell/wall bands" % path)
    return {
        "surface": float(ts[SURFACE_CELL]),
        "centre": float(ts[CENTRE_CELL]),
        "shell_gas": float(tf_plane[shell].mean()),
        "wall_gas": float(tf_plane[wall].mean()),
        "n_shell": int(shell.sum()),
        "n_wall": int(wall.sum()),
    }


def classify(base, arm):
    d = {k: arm[k] - base[k] for k in ("surface", "centre", "shell_gas", "wall_gas")}
    out = {"delta": d, "crit": {}, "fals": []}
    out["crit"]["a"] = (-d["surface"]) >= CRIT["a"]
    out["crit"]["b"] = abs(d["centre"]) <= CRIT["b"]
    out["crit"]["c"] = (-d["shell_gas"]) >= CRIT["c"]
    out["crit"]["d"] = (-d["wall_gas"]) >= CRIT["d"]
    if abs(d["surface"]) < FALS["F1"]:
        out["fals"].append("F1")
    if abs(d["centre"]) > FALS["F2"]:
        out["fals"].append("F2")
    if (-d["surface"]) > FALS["F3"]:
        out["fals"].append("F3")
    if "F1" in out["fals"]:
        out["verdict"] = "NOT THE CARRIER"
    elif "F2" in out["fals"]:
        out["verdict"] = "NOT LOCALISED"
    elif "F3" in out["fals"]:
        out["verdict"] = "WALL DOMINANT (sensitivity only)"
    elif all(out["crit"].values()):
        out["verdict"] = "CONFIRMED"
    else:
        failed = [k for k, v in out["crit"].items() if not v]
        out["verdict"] = "PARTIAL (" + ",".join(failed) + " failed)"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--arm", default=DEFAULT_ARM)
    ap.add_argument("--dx", type=float, default=DX_DEFAULT)
    args = ap.parse_args(argv)

    base = read_leg(args.base, args.dx)
    drift = max(abs(base[k] - BASE[k]) for k in BASE)
    if drift > BASE_TOL:
        no_teeth("baseline frame no longer reproduces the registered constants (max drift "
                 "%.3f K); re-register in design 8.76.51 instead of judging" % drift)
    arm = read_leg(args.arm, args.dx)

    print("P-T2 arm readings (design 8.76.51)")
    print("%-10s %10s %10s %10s" % ("quantity", "base [K]", "arm [K]", "delta [K]"))
    for k in ("surface", "centre", "shell_gas", "wall_gas"):
        print("%-10s %10.3f %10.3f %+10.3f" % (k, base[k], arm[k], arm[k] - base[k]))
    res = classify(base, arm)
    print("")
    for k in ("a", "b", "c", "d"):
        print("P-T2-%s: %s" % (k, "PASS" if res["crit"][k] else "FAIL"))
    print("falsifiers fired: %s" % (", ".join(res["fals"]) or "none"))
    print("VERDICT: %s" % res["verdict"])
    return 0 if res["verdict"] == "CONFIRMED" else 1


if __name__ == "__main__":
    sys.exit(main())
