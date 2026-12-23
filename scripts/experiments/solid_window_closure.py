"""Per-window and per-shell solid heat closure of one leg, from files only.

Role:
    Post-processing CLI (numpy only).  Rolls the `solid_shell_budget.py` arithmetic
    over every adjacent-frame pair of a leg, so the residual time series can be read
    (its spread is the frame-spacing noise floor) and the last window can be split by
    shell.  `--p0d` applies the pre-registered audit 5.118.6 checks to the window.
Callers:
    `docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md` 5.118.6 (P-0D) quotes the
    verdict on the dense-frame 0.66 mm leg; `solid_energy_closure.py` is the
    integrated sibling and its residual is the `--closure-residual` input.

Example:
    python scripts/experiments/solid_window_closure.py \
        --leg runs/_chord783/ckpt:3d:0.001:0.001:0.0025:783
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solid_shell_budget as ssb  # noqa: E402


def no_teeth(message):
    print("NO TEETH: " + message)
    raise SystemExit(2)


def parse_leg(text):
    parts = text.split(":")
    if len(parts) not in (6, 7):
        no_teeth("--leg expects DIR:3d|ax:DX:DZ:DT:TAMB[:KS], got " + repr(text))
    if parts[1] not in ("3d", "ax"):
        no_teeth("--leg FMT must be 3d or ax, got " + repr(parts[1]))
    ks = float(parts[6]) if len(parts) == 7 else 0.2046
    return parts[0], parts[1], float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), ks


def geometry(fmt, shape, dx, dz):
    if fmt == "3d":
        return np.full(shape, dx ** 3)
    rc = (np.arange(shape[0]) + 0.5) * dx
    return 2.0 * np.pi * rc[:, None] * dx * dz * np.ones((1, shape[1]))


def window(a, b, fmt, dx, dz, dt_step, tamb, emissivity, ks):
    dt = b["t"] - a["t"]
    if dt <= 0.0:
        return None
    V = geometry(fmt, a["T"].shape, dx, dz)
    inside = (a["S"] > 0.0) | (b["S"] > 0.0)
    if not inside.any():
        return None
    k = ssb.k_field(a, ks, "intrinsic")
    P, R = ssb.div3d(a["T"], k, dx) if fmt == "3d" else ssb.divax(a["T"], k, dx, dz)
    capa = ssb.cap_field(a, "field")
    capb = ssb.cap_field(b, "field")
    stored = 0.5 * (capa + capb) * (b["T"] - a["T"]) * V / dt
    ea, _ = ssb.damp_exchange(a, a["coef"] * a["surf"] * (a["Tf"] - a["T"]) * V,
                            capa, 1139.0, 101325.0, 296.8, dt_step)
    eb, _ = ssb.damp_exchange(b, b["coef"] * b["surf"] * (b["Tf"] - b["T"]) * V,
                            capb, 1139.0, 101325.0, 296.8, dt_step)
    ex = 0.5 * (ea + eb)
    da = a["T"] - tamb
    db = b["T"] - tamb
    pra = emissivity * ssb.SIGMA * (a["rad"] / dx) * (-da * (a["T"] + tamb) * (a["T"] ** 2 + tamb ** 2)) * V
    prb = emissivity * ssb.SIGMA * (b["rad"] / dx) * (-db * (b["T"] + tamb) * (b["T"] ** 2 + tamb ** 2)) * V
    prad = 0.5 * (pra + prb)
    mass = 0.5 * (a["T"] + b["T"]) * (capb - capa) * V
    res = stored + P - ex - prad
    return dict(dt=dt, V=V, inside=inside, P=P, ex=ex, rad=prad, stored=stored,
                mass=mass, res=res, R=R)


def report_series(name, data):
    print("== %s  %d windows" % (name, len(data)))
    print("  %9s %9s %9s %9s %9s %9s %9s" % ("t0", "t1", "rad[W]", "ex[W]", "stored[W]", "mass[W]", "res[W]"))
    for w in data:
        m = w["inside"]
        print("  %9.2f %9.2f %+9.3f %+9.3f %+9.3f %+9.3f %+9.3f" % (
            w["t0"], w["t1"], float(w["rad"][m].sum()), float(w["ex"][m].sum()),
            float(w["stored"][m].sum()), float(w["mass"][m].sum() / w["dt"]), float(w["res"][m].sum())))
    res = [float(w["res"][w["inside"]].sum()) for w in data]
    print("  residual spread %.3f W (min %+.3f max %+.3f)" % (max(res) - min(res), min(res), max(res)))
    integ = sum(float(w["res"][w["inside"]].sum()) * w["dt"] for w in data)
    print("  integrated residual %+.3f J over %.3f s" % (integ, sum(w["dt"] for w in data)))
    return res, integ


def report_shells(name, w, radii):
    m = w["inside"]
    res = w["res"]
    print("  shell mm      rad[W]   ex[W]  stored[W]   res[W]  share")
    tot = float(res[m].sum())
    shares = []
    for i in range(len(radii) - 1):
        s = m & (w["R"] >= radii[i]) & (w["R"] < radii[i + 1])
        r = float(res[s].sum())
        shares.append((radii[i], radii[i + 1], r))
        print("  %4.1f-%4.1f %+9.3f %+8.3f %+9.3f %+9.3f  %+6.1f %%" % (
            1e3 * radii[i], 1e3 * radii[i + 1], float(w["rad"][s].sum()), float(w["ex"][s].sum()),
            float(w["stored"][s].sum()), r, 100.0 * r / tot if abs(tot) > 0 else float("nan")))
    print("  TOTAL     %+9.3f %+8.3f %+9.3f %+9.3f" % (float(w["rad"][m].sum()),
          float(w["ex"][m].sum()), float(w["stored"][m].sum()), tot))
    return shares, tot


def judge_p0d(data, shares, tot, closure_residual, spread_max, share_max):
    res = [float(w["res"][w["inside"]].sum()) for w in data]
    spread = max(res) - min(res)
    integ = sum(float(w["res"][w["inside"]].sum()) * w["dt"] for w in data)
    ok1 = spread <= spread_max
    ok2 = True
    if closure_residual is None:
        print("P-0D-2 UNDECIDED: pass --closure-residual (J) from solid_energy_closure.py")
    else:
        ok2 = abs(integ - closure_residual) <= 0.10 * abs(closure_residual)
        print("P-0D-2 integrated %+.3f J vs closure %+.3f J : %s" % (integ, closure_residual, "PASS" if ok2 else "FAIL"))
    inner = sum(s[2] for s in shares if s[1] <= 0.009 + 1e-12)
    frac = inner / tot if abs(tot) > 0 else float("nan")
    ok3 = abs(frac) <= share_max
    print("P-0D-1 window spread %.3f W <= %.2f W : %s" % (spread, spread_max, "PASS" if ok1 else "FAIL"))
    print("P-0D-3 0-9 mm share of the reaction heat %+.1f %% <= %.0f %% : %s"
          % (100.0 * frac, 100.0 * share_max, "PASS" if ok3 else "FAIL"))
    verdict = ok1 and ok2 and ok3
    print("P-0D: " + ("PASS" if verdict else "FAIL"))
    return 0 if verdict else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="per-window / per-shell solid heat closure")
    ap.add_argument("--leg", required=True, help="DIR:3d|ax:DX:DZ:DT:TAMB[:KS]")
    ap.add_argument("--t-min", type=float, default=None, help="keep windows starting at/after this time [s]")
    ap.add_argument("--t-max", type=float, default=None, help="keep windows ending at/before this time [s]")
    ap.add_argument("--stride", type=int, default=1, help="use every STRIDE-th frame pair")
    ap.add_argument("--radii", default="0,0.003,0.006,0.009,0.0125,0.0127", help="shell edges [m]")
    ap.add_argument("--emissivity", type=float, default=1.0)
    ap.add_argument("--p0d", action="store_true", help="apply the audit 5.118.6 P-0D checks")
    ap.add_argument("--p0d-spread", type=float, default=0.4, help="P-0D-1 window-spread bound [W]")
    ap.add_argument("--p0d-share", type=float, default=0.15, help="P-0D-3 0-9 mm share bound")
    ap.add_argument("--closure-residual", type=float, default=None,
                    help="integrated residual [J] from solid_energy_closure.py (P-0D-2)")
    args = ap.parse_args(argv)
    directory, fmt, dx, dz, dt_step, tamb, ks = parse_leg(args.leg)
    paths = [p for p in sorted(__import__("glob").glob(directory + "/step_*.npz")) if not p.endswith(".tmp.npz")]
    if len(paths) < 2:
        no_teeth("need two frames in " + directory)
    data = [ssb.load(p) for p in paths[::max(args.stride, 1)]]
    radii = [float(x) for x in args.radii.split(",")]
    wins = []
    for k in range(len(data) - 1):
        a, b = data[k], data[k + 1]
        if args.t_min is not None and a["t"] < args.t_min:
            continue
        if args.t_max is not None and b["t"] > args.t_max:
            continue
        w = window(a, b, fmt, dx, dz, dt_step, tamb, args.emissivity, ks)
        if w is None:
            continue
        w["t0"], w["t1"] = a["t"], b["t"]
        wins.append(w)
    if not wins:
        no_teeth("no usable window in " + directory + " for the requested time range")
    res, integ = report_series(os.path.basename(directory.rstrip("/\\")), wins)
    shares, tot = report_shells("last window", wins[-1], radii)
    if args.p0d:
        return judge_p0d(wins, shares, tot, args.closure_residual, args.p0d_spread, args.p0d_share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
