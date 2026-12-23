"""ax688_shell_ab.py - restart an independent FV from the LBM's OWN field.

Why this exists
---------------
ax688_conduction_adjudication.py pinned the whole particle skin to ONE scalar
(the `TS_surface` probe cell).  The skin of the staircase sphere is NOT
isothermal -- measured at t = 100 s on the nohx leg it runs 521.6 K at the
equator to 589.9 K at the poles -- so a scalar Dirichlet under-drives the
boundary and the "pure conduction" prediction came out too cold.

This script removes that freedom: it starts from the LBM's OWN TS field at t1
and pins the LBM's OWN 2-D skin field, i.e. the two integrations see the same
initial condition and the same boundary.  Anything left over is transport, not
boundary bookkeeping.

Two brackets on the skin history between t1 and t2 (only snapshots exist there):
  --mode hold   skin held at its t1 values          -> UPPER bound on the FV
  --mode ramp   skin ramped linearly t1 -> t2       -> LOWER-ish bound
The true trajectory sits between them; if even the HOLD bracket lands at or
below the LBM centre, the LBM interior is NOT faster than alpha_s.

Console output is ASCII-only (Windows console is GBK; see CONTRIBUTING.md).
"""
import argparse
import os

import numpy as np


def shell_mask(mask):
    out = np.zeros_like(mask)
    q = mask.astype(np.int8)
    out[1:, :] |= mask[1:, :] & (q[:-1, :] == 0)
    out[:-1, :] |= mask[:-1, :] & (q[1:, :] == 0)
    out[:, 1:] |= mask[:, 1:] & (q[:, :-1] == 0)
    out[:, :-1] |= mask[:, :-1] & (q[:, 1:] == 0)
    # i=0 is NOT excluded wholesale: r=0 is a symmetry plane only for the
    # RADIAL face, and the sphere's poles sit on i=0.  (0,j) is a skin cell
    # whenever its +/-z neighbour is void -- the loader's border has 72 cells
    # on this mask: 70 of them at i>0 plus the two poles.
    return out


def lap(T, mask, dx):
    nr, nz = mask.shape
    acc = np.zeros_like(T)
    den = 2.0 * np.arange(nr) + 1.0
    for i in range(nr):
        d = den[i]
        a = np.zeros(nz)
        if i + 1 < nr:
            a += (2.0 * (i + 1) / d) * (T[i + 1] - T[i]) * mask[i + 1]
        if i - 1 >= 0:
            a += (2.0 * i / d) * (T[i - 1] - T[i]) * mask[i - 1]
        a += (np.roll(T[i], -1) - T[i]) * np.roll(np.int8(mask[i]), -1)
        a += (np.roll(T[i], 1) - T[i]) * np.roll(np.int8(mask[i]), 1)
        acc[i] = a / dx ** 2
    return acc


def integrate(T0, mask, shell, skin_t1, skin_t2, dx, alpha, dt, t_span, mode,
              probe_t=None, probe_v=None, skin_at=None, t0=0.0):
    """mode 'probe' rebuilds the skin TIME SHAPE from the 2 s probe series.

    The skin is strongly concave in time (26 K/s at t=0, <1 K/s at t=200), so a
    linear ramp between the two snapshots under-drives the boundary by ~24 K in
    the middle of the window.  'probe' keeps the snapshot's SPATIAL pattern and
    lets its level follow the measured probe:

        skin(i,j,t) = A(t) + B(t) * (skin1(i,j) - mean(skin1))
        A(t) = mean1 + (mean2 - mean1) * (probe(t) - probe(t1)) / (probe(t2) - probe(t1))
        B(t) = 1 -> spread2/spread1   (the pattern flattens as the skin saturates)
    """
    T = T0.copy()
    T[shell] = skin_t1[shell]
    n = int(round(t_span / dt))
    if mode == "probe":
        dev1 = skin_t1 - skin_t1[shell].mean()
        mean1 = float(skin_t1[shell].mean())
        mean2 = float(skin_t2[shell].mean())
        s1 = float(np.sqrt(np.mean(dev1[shell] ** 2)))
        d2 = skin_t2 - mean2
        s2 = float(np.sqrt(np.mean(d2[shell] ** 2)))
        p1, p2 = float(probe_v[0]), float(probe_v[-1])
    for k in range(n):
        f = (k + 0.5) / n
        if mode == "hold":
            T[shell] = skin_t1[shell]
        elif mode == "snap":
            T[shell] = skin_at(t0 + (k + 0.5) * dt)[shell]
        elif mode == "hold2":
            T[shell] = skin_t2[shell]
        elif mode == "ramp":
            T[shell] = (skin_t1 + (skin_t2 - skin_t1) * f)[shell]
        else:
            tt = (k + 0.5) * dt
            p = float(np.interp(tt, probe_t, probe_v))
            frac = (p - p1) / (p2 - p1) if p2 != p1 else f
            A = mean1 + (mean2 - mean1) * frac
            B = 1.0 + (s2 / s1 - 1.0) * frac if s1 > 0 else 1.0
            T[shell] = (A + B * dev1)[shell]
        Tn = T + alpha * dt * lap(T, mask, dx)
        Tn[shell] = T[shell]
        Tn[~mask] = T0[~mask]
        T = Tn
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--t1", type=int, default=100)
    ap.add_argument("--t2", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=2.17e-7)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--jc", type=int, default=300)
    args = ap.parse_args()

    a = np.load(os.path.join(args.run, "fields_t%03d.npz" % args.t1))
    b = np.load(os.path.join(args.run, "fields_t%03d.npz" % args.t2))
    solid = a["solid"].astype(np.float64)
    T1 = a["TS_K"].astype(np.float64)
    T2 = b["TS_K"].astype(np.float64)
    dx = float(a["dx"])
    mask = solid > 0.0
    shell = shell_mask(mask)
    w = np.tile(((np.arange(mask.shape[0]) + 0.5) * dx)[:, None], (1, mask.shape[1]))

    def meanT(T):
        return float((T[mask] * w[mask]).sum() / w[mask].sum())

    print("run=%s  t1=%d -> t2=%d   alpha=%.3e  dt=%g" % (
        os.path.basename(args.run.rstrip("/\\")), args.t1, args.t2, args.alpha, args.dt))
    print("mask=%d  shell=%d  centre cell (0,%d)" % (
        int(mask.sum()), int(shell.sum()), args.jc))
    print("LBM  t=%d: centre=%.1f  <T>=%.1f   skin plain mean=%.1f  min=%.1f max=%.1f"
          % (args.t1, T1[0, args.jc], meanT(T1),
             T1[shell].mean(), T1[shell].min(), T1[shell].max()))
    print("LBM  t=%d: centre=%.1f  <T>=%.1f   skin plain mean=%.1f  min=%.1f max=%.1f"
          % (args.t2, T2[0, args.jc], meanT(T2),
             T2[shell].mean(), T2[shell].min(), T2[shell].max()))
    print("LBM interior heating actually realised: centre +%.1f K, <T> +%.1f K"
          % (T2[0, args.jc] - T1[0, args.jc], meanT(T2) - meanT(T1)))

    # TRUE skin history: every fields_t*.npz in the run dir (10 s cadence on the
    # control legs).  Linear interpolation between 10 s snapshots is far tighter
    # than any reconstruction from the end points.
    import glob
    import re
    snaps = {}
    for path in glob.glob(os.path.join(args.run, "fields_t*.npz")):
        mt = int(re.search(r"fields_t(\d+)\.npz", os.path.basename(path)).group(1))
        snaps[mt] = np.load(path)["TS_K"].astype(np.float64)
    snap_t = np.array(sorted(snaps), dtype=np.float64)

    def skin_at(tt):
        lo = snap_t[snap_t <= tt]
        hi = snap_t[snap_t >= tt]
        if lo.size == 0:
            return snaps[int(snap_t[0])]
        if hi.size == 0:
            return snaps[int(snap_t[-1])]
        a, b = float(lo.max()), float(hi.min())
        if a == b:
            return snaps[int(a)]
        f = (tt - a) / (b - a)
        return snaps[int(a)] * (1.0 - f) + snaps[int(b)] * f

    # probe series (2 s cadence) -> skin time shape
    import csv
    rows = list(csv.DictReader(open(os.path.join(args.run, "ax_timeseries.csv"))))
    pt = np.array([float(r["t"]) for r in rows])
    pv = np.array([float(r["TS_surface"]) for r in rows])
    sel = (pt >= args.t1 - 1e-9) & (pt <= args.t2 + 1e-9)
    probe_t, probe_v = pt[sel] - args.t1, pv[sel]

    span = float(args.t2 - args.t1)
    for mode, tag in (("snap", "TRUE skin history (10 s snapshots)"),
                      ("hold2", "HOLD at t2 (true UPPER bound)"),
                      ("probe", "PROBE-shaped (best estimate)"),
                      ("ramp", "RAMP"),
                      ("hold", "HOLD at t1 (true LOWER bound)")):
        T = integrate(T1, mask, shell, T1, T2, dx, args.alpha, args.dt, span, mode,
                      probe_t, probe_v, skin_at, args.t1)
        print()
        print("FV %s:" % tag)
        print("  centre@%d = %.1f K   (LBM %.1f)   gap = %+.1f K"
              % (args.t2, T[0, args.jc], T2[0, args.jc], T[0, args.jc] - T2[0, args.jc]))
        print("  <T>@%d    = %.1f K   (LBM %.1f)   gap = %+.1f K"
              % (args.t2, meanT(T), meanT(T2), meanT(T) - meanT(T2)))
        print("  equator profile i=0,4,8,12,16,20,24:")
        print("    FV  : " + " ".join("%.1f" % T[i, args.jc] for i in (0, 4, 8, 12, 16, 20, 24)))
        print("    LBM : " + " ".join("%.1f" % T2[i, args.jc] for i in (0, 4, 8, 12, 16, 20, 24)))


if __name__ == "__main__":
    main()
