"""Role: mechanical judge for the pre-registered P-134 bands (P-a weight split,
    P-b shell/centre field shift, P-c cross-format centre-rate change) that the
    bandSdfMode=analytic probe leg was registered against.
Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.134.4;
    docs/design/acceptance_rescoping_2026-11-23.md 8.12.
    Reads checkpoint frames (solid, TS_S, TS_radiation_surface) and the
    TS_center_point.csv sampling channel; geometry helpers come from
    scripts/experiments/band_depth_parity_probe.py so the depth definition
    cannot drift from the tool that produced the pre-registration.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from band_depth_parity_probe import (  # noqa: E402
    _RADIUS_FRAME,
    CENTRE_XY,
    CENTRE_Z,
    _bins,
)

V_REF = 250.0
V_SCALE = 2050.0


def no_teeth(message):
    print("NO TEETH: " + message)
    raise SystemExit(2)


def _frame_root(directory):
    root = pathlib.Path(directory)
    if any(root.glob("step_*.npz")):
        return root
    if (root / "ckpt").is_dir() and any((root / "ckpt").glob("step_*.npz")):
        return root / "ckpt"
    hits = sorted(root.rglob("step_*.npz"))
    if not hits:
        no_teeth("no checkpoint frame under " + str(directory))
    return hits[-1].parent


def _frames(directory):
    frames = sorted(p for p in _frame_root(directory).glob("step_*.npz")
                    if not p.name.endswith(".tmp.npz"))
    if not frames:
        no_teeth("no checkpoint frame in " + str(directory))
    return frames


def _pick_frame(directory, time, tol):
    best = None
    for path in _frames(directory):
        with np.load(path) as data:
            t = float(np.asarray(data["t"]))
        gap = abs(t - time)
        if gap <= tol and (best is None or gap < best[0]):
            best = (gap, path, t)
    if best is None:
        no_teeth("no frame within %.2f s of t=%.2f s in %s" % (tol, time, directory))
    return best[1], best[2]


def _geometry(shape, fmt, dx):
    if fmt == "3d":
        nx, ny, nz = shape
        x = (np.arange(nx) + 0.5) * dx - CENTRE_XY
        y = (np.arange(ny) + 0.5) * dx - CENTRE_XY
        z = (np.arange(nz) + 0.5) * dx - CENTRE_Z
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        dist = np.sqrt(X * X + Y * Y + Z * Z)
        vol = np.full(shape, dx ** 3)
    elif fmt == "ax":
        r = (np.arange(shape[0]) + 0.5) * dx
        z = (np.arange(shape[1]) + 0.5) * dx - CENTRE_Z
        dist = np.sqrt(r[:, None] ** 2 + z[None, :] ** 2)
        vol = np.broadcast_to(2.0 * np.pi * r[:, None] * dx * dx, shape).copy()
    else:
        no_teeth("format must be 3d or ax, got " + fmt)
    return _RADIUS_FRAME - dist, vol


def _frame_quantities(directory, fmt, dx, time, tol, bin_w, depth_max, shell):
    path, t = _pick_frame(directory, time, tol)
    with np.load(path) as data:
        solid = np.asarray(data["solid"], dtype=float)
        rad = np.asarray(data["TS_radiation_surface"], dtype=float)
        ts = V_REF + V_SCALE * np.asarray(data["TS_S"], dtype=float)
    depth, vol = _geometry(solid.shape, fmt, dx)
    mask = solid > 0.0
    rad_w = rad * vol
    if float(rad_w.sum()) <= 0.0:
        no_teeth("empty radiation weight on " + str(path))
    shares = _bins(depth, rad_w, bin_w, depth_max)
    lo, hi = shell
    shell_mask = mask & (depth >= lo) & (depth < hi)
    if not shell_mask.any():
        no_teeth("no solid cell in the shell band on " + str(path))
    w = vol[shell_mask]
    shell_ts = float((ts[shell_mask] * w).sum() / w.sum())
    centre_mask = mask & (depth > _RADIUS_FRAME - dx)
    centre = float(ts[centre_mask].mean()) if centre_mask.any() else float("nan")
    return {"path": str(path), "t": t, "shares": shares, "shell_ts": shell_ts,
            "core": centre, "cells": int(mask.sum())}


def _rates(directory, window, time, tol):
    csv_path = pathlib.Path(directory)
    if csv_path.is_file():
        candidates = [csv_path]
    else:
        candidates = sorted(csv_path.rglob("TS_center_point.csv"))
    if not candidates and csv_path.name == "ckpt":
        candidates = sorted(csv_path.parent.rglob("TS_center_point.csv"))
    if not candidates:
        no_teeth("no TS_center_point.csv under " + str(directory))
    pts = []
    with candidates[0].open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#") or not row[0].strip():
                continue
            try:
                pts.append((float(row[0]), float(row[1])))
            except ValueError:
                continue
    t0, t1 = window
    sel = [(a, b) for a, b in pts if t0 <= a <= t1]
    if len(sel) < 5:
        no_teeth("fewer than 5 samples in %s for %s" % (str(window), str(candidates[0])))
    tt = np.array([p[0] for p in sel])
    yy = np.array([p[1] for p in sel])
    slope = float(np.polyfit(tt - tt[0], yy, 1)[0])
    at = [(abs(a - time), b) for a, b in pts]
    near = min(at) if (at and min(at)[0] <= tol) else None
    return slope, (near[1] if near else float("nan")), str(candidates[0])


def _wood(directory, time, tol):
    """X = 1 - wood_S(t)/wood_S(t0) in percent, t0 = first sample (audit 5.66)."""
    root = pathlib.Path(directory)
    candidates = sorted(root.rglob("wood_S_global_integral.csv"))
    if not candidates:
        no_teeth("no wood_S_global_integral.csv under " + str(directory))
    pts = []
    with candidates[0].open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#") or not row[0].strip():
                continue
            try:
                pts.append((float(row[0]), float(row[1])))
            except ValueError:
                continue
    if len(pts) < 2:
        no_teeth("fewer than 2 wood samples in " + str(candidates[0]))
    base = pts[0][1]
    near = min((abs(a - time), b) for a, b in pts)
    if near[0] > tol:
        no_teeth("no wood sample within %.2f s of t=%.2f s in %s"
                 % (tol, time, str(candidates[0])))
    return 100.0 * (1.0 - near[1] / base), str(candidates[0])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="baseline 3D leg directory")
    ap.add_argument("--new", required=True, help="analytic-weight 3D leg directory")
    ap.add_argument("--ax", default=None, help="ax leg directory for the P-c pair")
    ap.add_argument("--dx", type=float, default=0.001)
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--bin", type=float, default=0.0005)
    ap.add_argument("--depth-max", type=float, default=0.003)
    ap.add_argument("--shell", default="0.0,0.0005")
    ap.add_argument("--rate-window", default="50,150")
    ap.add_argument("--pa-first", default="26.8,32.8")
    ap.add_argument("--pa-second", default="18.2,24.2")
    ap.add_argument("--pa-wander", type=float, default=8.0)
    ap.add_argument("--pb-shell", default="-25.0,-5.0")
    ap.add_argument("--pb-centre", default="0.0,3.0")
    ap.add_argument("--pc-main", default="0.8,1.4")
    ap.add_argument("--pc-caliber", default="1.45,1.75")
    ap.add_argument("--pc-exclude", type=float, default=1.8)
    args = ap.parse_args(argv)

    shell = tuple(float(v) for v in args.shell.split(","))
    window = tuple(float(v) for v in args.rate_window.split(","))
    base = _frame_quantities(args.base, "3d", args.dx, args.time, args.tol,
                             args.bin, args.depth_max, shell)
    new = _frame_quantities(args.new, "3d", args.dx, args.time, args.tol,
                            args.bin, args.depth_max, shell)
    print("P-134 judge  dx = %.4f m  T = %.1f + %.1f*S" % (args.dx, V_REF, V_SCALE))
    for tag, q in (("base", base), ("new", new)):
        print("%s: %s  t = %.4f s  solid cells = %d  shell Ts = %.3f K  core Ts = %.3f K"
              % (tag, q["path"], q["t"], q["cells"], q["shell_ts"], q["core"]))

    print("| band [mm] | base stored [%] | new stored [%] | delta [pp] |")
    for a, b in zip(base["shares"], new["shares"]):
        print("| %.2f-%.2f | %.1f | %.1f | %+.1f |"
              % (a[0] * 1e3, a[1] * 1e3, a[3], b[3], b[3] - a[3]))

    def _band(row):
        return (row[0], row[1])

    first = [r for r in new["shares"] if _band(r) == (0.0, args.bin)][0]
    second = [r for r in new["shares"] if _band(r) == (1e-3, 1e-3 + args.bin)][0]
    lo1, hi1 = (float(v) for v in args.pa_first.split(","))
    lo2, hi2 = (float(v) for v in args.pa_second.split(","))
    pa_first = lo1 <= first[3] <= hi1
    pa_second = lo2 <= second[3] <= hi2
    print("P-a: first 0-0.5 mm %.1f%% in [%.1f, %.1f] : %s"
          % (first[3], lo1, hi1, "PASS" if pa_first else "FAIL"))
    print("P-a: second 1.0-1.5 mm %.1f%% in [%.1f, %.1f] : %s"
          % (second[3], lo2, hi2, "PASS" if pa_second else "FAIL"))
    void = False
    for r in new["shares"]:
        if _band(r) in ((0.0, args.bin), (1e-3, 1e-3 + args.bin)):
            continue
        gap = abs(r[3] - [b for b in base["shares"] if _band(b) == _band(r)][0][3])
        if gap > args.pa_wander:
            print("P-a VOID: band %.2f-%.2f moved %.1f pp (> %.1f pp)"
                  % (r[0] * 1e3, r[1] * 1e3, gap, args.pa_wander))
            void = True

    d_shell = new["shell_ts"] - base["shell_ts"]
    _rb0, cb0, _sb0 = _rates(args.base, window, args.time, args.tol)
    _rn0, cn0, _sn0 = _rates(args.new, window, args.time, args.tol)
    if np.isnan(cb0) or np.isnan(cn0):
        no_teeth("no TS_center_point sample within %.2f s of t=%.2f s" % (args.tol, args.time))
    d_centre = cn0 - cb0
    slo, shi = (float(v) for v in args.pb_shell.split(","))
    clo, chi = (float(v) for v in args.pb_centre.split(","))
    pb_shell = slo <= d_shell <= shi
    pb_centre = clo <= d_centre <= chi
    print("P-b: shell dTs %+.2f K in [%.1f, %.1f] : %s"
          % (d_shell, slo, shi, "PASS" if pb_shell else "FAIL"))
    print("P-b: centre dTs %+.2f K (CSV point probe, %.3f -> %.3f K) in [%.1f, %.1f] : %s"
          % (d_centre, cb0, cn0, clo, chi, "PASS" if pb_centre else "FAIL"))

    pc_state = "SKIPPED (no --ax)"
    if not args.ax:
        print("P-c: NOT JUDGED - no --ax leg, so the cross-format centre-rate is undefined")
    if args.ax:
        rb, cb, sb = _rates(args.base, window, args.time, args.tol)
        rn, cn, sn = _rates(args.new, window, args.time, args.tol)
        ra, ca, sa = _rates(args.ax, window, args.time, args.tol)
        d_base = 100.0 * (ra - rb) / (0.5 * (ra + rb))
        d_new = 100.0 * (ra - rn) / (0.5 * (ra + rn))
        print("P-c rates [K/s]: base %.5f  new %.5f  ax %.5f" % (rb, rn, ra))
        print("P-c sources: %s | %s | %s" % (sb, sn, sa))
        print("P-c |drate| base = %.3f %% -> new = %.3f %%" % (abs(d_base), abs(d_new)))
        mlo, mhi = (float(v) for v in args.pc_main.split(","))
        klo, khi = (float(v) for v in args.pc_caliber.split(","))
        mag = abs(d_new)
        if mag > args.pc_exclude:
            pc_state = "EXCLUDED (deposit is not the residual)"
        elif mlo <= mag <= mhi:
            pc_state = "PASS (deposit is the main residual)"
        elif klo <= mag <= khi:
            pc_state = "CALIBRE-ONLY (band moved but residual stays)"
        else:
            pc_state = "INCONCLUSIVE"
        print("P-c: %s" % pc_state)
        if abs(cn - cb) > 0.0 and abs(ca - cb) > 0.0:
            print("P-c note: centre at t=%.1f s base %.3f new %.3f ax %.3f K"
                  % (args.time, cb, cn, ca))

    xb, xb_src = _wood(args.base, args.time, args.tol)
    xn, xn_src = _wood(args.new, args.time, args.tol)
    print("pair: X base %.3f %% -> new %.3f %% (delta %+.3f pp)  sources: %s | %s"
          % (xb, xn, xn - xb, xb_src, xn_src))

    if void:
        return 3
    ok = pa_first and pa_second and pb_shell and pb_centre and pc_state.startswith("PASS")
    if ok:
        print("VERDICT: PASS")
        return 0
    if pa_first and pa_second and pb_shell and pb_centre and pc_state.startswith("SKIPPED"):
        print("VERDICT: PARTIAL - P-a/P-b judged, P-c needs an --ax leg; not a PASS")
        return 3
    print("VERDICT: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
