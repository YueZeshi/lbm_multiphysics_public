"""ax688_conduction_residual.py - model-free check of the interior energy balance.

Takes two TS field snapshots of the same leg and asks, cell by cell,

    [T(t2) - T(t1)] / (t2 - t1)   ?=?   alpha_s * Laplacian_axisym(T)

on the LBM's OWN solid mask, with the OUTERMOST SHELL EXCLUDED (the shell is
where radiation/convection is injected, so it is a source cell, not a test
cell).

The Laplacian is the same finite-volume stencil used by
ax688_conduction_adjudication.py (radial face admittance 2(i+1)/(2i+1) and
2i/(2i+1), axial 1, mask-outside neighbour contributes nothing = staircase
Neumann).  No fitting, no tunables, no reference to the experiment.

Reading:
    residual ~ 0            -> the interior is pure conduction at alpha_s
    residual > 0            -> an extra volumetric source reaches the interior
    residual/|dT/dt| ~ const-> that fraction of the interior heating bypasses
                              the surface-to-centre conduction resistance

Console output is ASCII-only (Windows console is GBK; see CONTRIBUTING.md).
"""
import argparse
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(run, t1, t2):
    a = np.load(os.path.join(run, "fields_t%03d.npz" % t1))
    b = np.load(os.path.join(run, "fields_t%03d.npz" % t2))
    return (a["solid"].astype(np.float64), a["TS_K"].astype(np.float64),
            b["TS_K"].astype(np.float64), float(a["dx"]))


def shell_mask(mask):
    out = np.zeros_like(mask)
    m = mask.astype(np.int8)
    out[1:, :] |= mask[1:, :] & (m[:-1, :] == 0)
    out[:-1, :] |= mask[:-1, :] & (m[1:, :] == 0)
    out[:, 1:] |= mask[:, 1:] & (m[:, :-1] == 0)
    out[:, :-1] |= mask[:, :-1] & (m[:, 1:] == 0)
    # i=0 is NOT excluded wholesale: r=0 is a symmetry plane only for the
    # RADIAL face, and the sphere's poles sit on i=0.  (0,j) is a skin cell
    # whenever its +/-z neighbour is void -- the loader's border has 72 cells
    # on this mask: 70 of them at i>0 plus the two poles.
    return out


def laplacian(T, mask, dx):
    nr, nz = mask.shape
    acc = np.zeros_like(T)
    denom = 2.0 * np.arange(nr) + 1.0
    for i in range(nr):
        d = denom[i]
        a = np.zeros(nz)
        if i + 1 < nr:
            a += (2.0 * (i + 1) / d) * (T[i + 1] - T[i]) * mask[i + 1]
        if i - 1 >= 0:
            a += (2.0 * i / d) * (T[i - 1] - T[i]) * mask[i - 1]
        a += (np.roll(T[i], -1) - T[i]) * np.roll(np.int8(mask[i]), -1)
        a += (np.roll(T[i], 1) - T[i]) * np.roll(np.int8(mask[i]), 1)
        acc[i] = a / dx ** 2
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--t1", type=int, default=100)
    ap.add_argument("--t2", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=2.17e-7)
    ap.add_argument("--jc", type=int, default=300)
    args = ap.parse_args()

    solid, T1, T2, dx = load(args.run, args.t1, args.t2)
    mask = solid > 0.0
    shell = shell_mask(mask)
    dt = float(args.t2 - args.t1)

    rate = (T2 - T1) / dt
    # midpoint Laplacian: the balance is a secant over [t1, t2]
    lap = args.alpha * 0.5 * (laplacian(T1, mask, dx) + laplacian(T2, mask, dx))
    resid = rate - lap

    interior = mask & ~shell
    print("run=%s  t1=%d t2=%d  dx=%g  alpha=%.3e" % (
        os.path.basename(args.run.rstrip("/\\")), args.t1, args.t2, dx, args.alpha))
    print("mask=%d cells, shell=%d, interior=%d" % (
        int(mask.sum()), int(shell.sum()), int(interior.sum())))

    ri = resid[interior]
    ri_rate = rate[interior]
    print()
    print("interior (shell excluded), %d cells:" % ri.size)
    print("  mean dT/dt          = %+.4f K/s" % ri_rate.mean())
    print("  mean alpha*lap(T)   = %+.4f K/s" % lap[interior].mean())
    print("  mean residual       = %+.4f K/s" % ri.mean())
    print("  residual/|dT/dt|    = %+.3f" % (ri.mean() / abs(ri_rate.mean())))
    print("  residual percentiles (K/s): p05=%+.4f p50=%+.4f p95=%+.4f" % (
        np.percentile(ri, 5), np.percentile(ri, 50), np.percentile(ri, 95)))

    print()
    print("equator row j=%d, i=0..24:" % args.jc)
    print("  r[mm]  : " + " ".join("%6.2f" % ((i + 0.5) * dx * 1e3) for i in range(25)))
    print("  T(t1)  : " + " ".join("%6.1f" % T1[i, args.jc] for i in range(25)))
    print("  dT/dt  : " + " ".join("%6.4f" % rate[i, args.jc] for i in range(25)))
    print("  a*lap  : " + " ".join("%6.4f" % lap[i, args.jc] for i in range(25)))
    print("  resid  : " + " ".join("%6.4f" % resid[i, args.jc] for i in range(25)))

    # implied alpha if the interior really were pure conduction:
    #   rate = alpha_eff * lap/alpha  ->  least squares slope of rate on lap
    x = (lap[interior] / args.alpha).ravel()
    y = rate[interior].ravel()
    slope = float(np.dot(x, y) / np.dot(x, x))
    print()
    print("least-squares alpha_eff over the interior = %.4e  (ratio %.3f)" % (
        slope, slope / args.alpha))
    print("(only meaningful if the residual is spatially unstructured; a large")
    print(" positive mean residual means an extra SOURCE, not a faster operator)")


if __name__ == "__main__":
    main()
