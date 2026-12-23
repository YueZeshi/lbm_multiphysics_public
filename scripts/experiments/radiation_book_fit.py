"""Which channel does the solver-written TS_dS disagree with: exchange or radiation?

Role:
    Round 48 found that at 879 K the solver written TS_dS is 12.8 % smaller than its own
    closed form (audit 5.57.4). The 3D radiation algebra is now proven exact to 6.6e-5
    (radiation_book_probe.py), so the disagreement has to be attributed per CHANNEL.
    One frame gives it: TS_dS = alpha*exchange + beta*radiation per cell, and a
    two-parameter fit on the gated cells says which coefficient is not 1.
Callers:
    manual diagnosis (scripts/experiments, not a gate).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import park6_channel_budget as cb  # noqa: E402


def pick_frame(root, t_target, tol=0.5):
    best = None
    for path in sorted(glob.glob(os.path.join(root, "ckpt", "*.npz"))):
        st = cb.load(path)
        if st is None:
            continue
        t = float(st["t"])
        if best is None or abs(t - t_target) < abs(best[0] - t_target):
            best = (t, path)
    if best is None:
        raise SystemExit("NO TEETH: no readable checkpoints under %s" % root)
    if abs(best[0] - t_target) > tol:
        raise SystemExit("NO TEETH: nearest frame to t=%g is t=%g under %s"
                         % (t_target, best[0], root))
    return best[1], best[0]


def channels(path, dx):
    st = cb.load(path)
    raw = np.load(path)
    ds = np.asarray(raw["TS_dS"], dtype=np.float64)
    tf = cb.V_REF + st["TF_S"] * cb.V_SCALE
    ts = cb.V_REF + st["TS_S"] * cb.V_SCALE
    cp_f = cb.cp_fluid(tf)
    num = np.zeros_like(ts)
    den = np.zeros_like(ts)
    for name, cp in cb.CP_SOLID.items():
        if st[name] is None:
            continue
        num += cp * st[name]
        den += st[name]
    cp_s = np.where(den > cb.TOL, num / np.maximum(den, cb.TOL), 2000.0)
    solid = st["solid"]
    eps = np.clip(1.0 - solid, 0.0, 1.0)
    gate = (solid > 0.0) & (solid < 1.0) & (st["rhos"] > cb.TOL)
    c_f = cp_f * st["rho"] * (305.0 / np.maximum(tf, 1.0)) * eps
    c_s = cp_s * st["rhos"]
    hA = st["TS_exchangeCoef"] * st["TS_exchangeSurface"]
    q_ex = cb.exchange_heat(tf - ts, hA, cb.DT, c_f, c_s)
    q_rad = (st["TS_emissivity"] * cb.SIGMA * (st["TS_radiation_surface"] / dx)
             * (st["TS_Tambient"] ** 4 - np.power(ts, 4)))
    cap = np.maximum(c_s, cb.CELL_FLOOR)
    a_ex = q_ex / cap / cb.V_SCALE
    b_rad = q_rad * cb.DT / cap / cb.V_SCALE
    y = ds
    return dict(t=float(st["t"]), gate=gate, ts=ts, a=a_ex, b=b_rad, y=y,
                q_ex=q_ex, q_rad=q_rad)


def fit(frame, label):
    g = frame["gate"]
    a = frame["a"][g].astype(np.float64)
    b = frame["b"][g].astype(np.float64)
    y = frame["y"][g].astype(np.float64)
    keep = np.isfinite(a) & np.isfinite(b) & np.isfinite(y)
    a, b, y = a[keep], b[keep], y[keep]
    M = np.stack([a, b], axis=1)
    coef, *_ = np.linalg.lstsq(M, y, rcond=None)
    res = y - M @ coef
    sum_y = float(y.sum())
    print("  %-10s t=%7.2f  cells=%6d  sum dS %+.6e  sum(a+b) %+.6e  ratio %.4f"
          % (label, frame["t"], a.size, sum_y, float((a + b).sum()),
             sum_y / float((a + b).sum()) if abs(float((a + b).sum())) > 0 else float("nan")))
    print("             alpha(exchange) = %.5f   beta(radiation) = %.5f"
          % (coef[0], coef[1]))
    print("             sum q_ex %+.4e  sum q_rad %+.4e  W/m3-ish  residual rms %.3e"
          % (float(frame["q_ex"][g].sum()), float(frame["q_rad"][g].sum()),
             float(np.sqrt((res ** 2).mean())) if res.size else float("nan")))
    return coef


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", action="append", default=[],
                    help="LABEL=DIR:DX (windows drive letters are safe: rsplit)")
    ap.add_argument("--t", type=float, default=125.0)
    args = ap.parse_args(argv)
    if not args.leg:
        print("NO TEETH: needs at least one --leg LABEL=DIR:DX")
        return 2
    for spec in args.leg:
        label, _, rest = spec.partition("=")
        head, _, dx_s = rest.rpartition(":")
        if not head:
            print("NO TEETH: bad --leg %r" % spec)
            return 2
        path, t = pick_frame(head, args.t)
        print("%s  frame %s" % (label, os.path.basename(path)))
        fit(channels(path, float(dx_s)), label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
