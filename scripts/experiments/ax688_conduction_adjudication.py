"""ax688_conduction_adjudication.py - where does the excess centre heat come from?

Two candidate explanations for "the LBM centre is ~110 K hotter than Park's
thermocouple at t = 100 s":

  (A) too much heat enters the particle (surface too hot / source too strong),
      and the interior just follows;
  (B) the interior transports heat faster than alpha_s, so whatever arrives at
      the surface reaches the centre far too quickly.

This script separates them without any tunable.  It takes the LBM's OWN
outermost-solid-shell temperature history as a Dirichlet boundary condition and
integrates pure conduction inward with the CONFIGURED alpha_s on the same mask:

    dT/dt = alpha_s * [ (1/r) d/dr (r dT/dr) + d2T/dz2 ]

Whatever this predicts IS what a thermally thick sphere with that surface
history must do.  Comparing it to the LBM centre separates the two:

    predicted centre ~= LBM centre   -> (A): the surface history is the problem
    predicted centre  <  LBM centre  -> (B): the interior transport is too fast
    predicted centre ~= experiment   -> the LBM interior, not the surface, is
                                        what breaks thermal thickness

Console output is ASCII-only (Windows console is GBK; see CONTRIBUTING.md).
"""
import argparse
import csv
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))


def load_run(path):
    t, tc, ts = [], [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t.append(float(row["t"]))
            tc.append(float(row["TS_center"]))
            ts.append(float(row["TS_surface"]))
    return np.array(t), np.array(tc), np.array(ts)


def load_exp(path):
    t, s, c = [], [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            a, b, d = line.split(",")
            t.append(float(a)); s.append(float(b)); c.append(float(d))
    return np.array(t), np.array(s), np.array(c)


def build_mask(nr, nz, dx, z0, R):
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    rr, zz = np.meshgrid(r, z - z0, indexing="ij")
    return (np.sqrt(rr ** 2 + zz ** 2) < R), r


def shell_mask(mask):
    """Cells of the mask that touch a no-flux neighbour (the Dirichlet skin).

    The i=0 side is NOT a boundary: the r=0 face has zero area, so the axis is
    a symmetry plane, not a skin cell.
    """
    out = np.zeros_like(mask)
    m = mask.astype(np.int8)
    out[1:, :] |= mask[1:, :] & (m[:-1, :] == 0)
    out[:-1, :] |= mask[:-1, :] & (m[1:, :] == 0)
    out[:, 1:] |= mask[:, 1:] & (m[:, :-1] == 0)
    out[:, :-1] |= mask[:, :-1] & (m[:, 1:] == 0)
    out[0, :] = False          # r=0 is a symmetry plane, not a skin
    return out


def step(T, mask, shell, r_idx, alpha, dx, dt):
    nr, nz = mask.shape
    Tn = T.copy()
    denom = 2.0 * r_idx + 1.0
    for i in range(nr):
        d = denom[i]
        acc = np.zeros(nz)
        if i + 1 < nr:
            acc += (2.0 * (i + 1) / d) * (T[i + 1] - T[i]) * mask[i + 1]
        if i - 1 >= 0:
            acc += (2.0 * i / d) * (T[i - 1] - T[i]) * mask[i - 1]
        acc += (np.roll(T[i], -1) - T[i]) * np.roll(np.int8(mask[i]), -1)
        acc += (np.roll(T[i], 1) - T[i]) * np.roll(np.int8(mask[i]), 1)
        Tn[i] = T[i] + (alpha / dx ** 2) * dt * acc
    Tn[shell] = T[shell]
    Tn[~mask] = T[~mask]
    return Tn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--exp", default=os.path.join(
        REPO, "data", "reference", "park_macro_tga", "688K", "experiment",
        "temperature_park.csv"))
    ap.add_argument("--nr", type=int, default=41)
    ap.add_argument("--nz", type=int, default=600)
    ap.add_argument("--dx", type=float, default=5e-4)
    ap.add_argument("--z0", type=float, default=0.15)
    ap.add_argument("--R", type=float, default=0.0127)
    ap.add_argument("--alpha", type=float, default=2.17e-7)
    ap.add_argument("--t-end", type=float, default=None)
    args = ap.parse_args()

    t_l, tc_l, ts_l = load_run(args.run)
    t_e, s_e, c_e = load_exp(args.exp)

    mask, r = build_mask(args.nr, args.nz, args.dx, args.z0, args.R)
    shell = shell_mask(mask)
    r_idx = np.arange(args.nr)
    # centre cell = axis cell at the z row nearest the sphere centre
    jc = int(round(args.z0 / args.dx))
    icen = int(np.argwhere(mask[:, jc]).min())

    print("mask: %d solid cells, %d skin cells, centre cell (i=%d, j=%d)"
          % (int(mask.sum()), int(shell.sum()), icen, jc))
    print("alpha_s = %.3e m^2/s   R^2/alpha = %.0f s" % (
        args.alpha, args.R ** 2 / args.alpha))

    t_end = args.t_end if args.t_end is not None else min(t_l[-1], 400.0)
    dt = 0.01
    nsteps = int(round(t_end / dt))
    T = np.full(mask.shape, 305.0)
    T[~mask] = 305.0
    # surface history as a function of time, sampled from the LBM series
    ts_of_t = lambda x: np.interp(x, t_l, ts_l)
    rec_t, rec_c = [], []
    for n in range(nsteps):
        tn = (n + 0.5) * dt
        T[shell] = ts_of_t(tn)
        T = step(T, mask, shell, r_idx, args.alpha, args.dx, dt)
        if (n + 1) % int(round(10.0 / dt)) == 0:
            rec_t.append((n + 1) * dt)
            rec_c.append(T[icen, jc])

    print()
    print(" t[s]   LBM_Ts  LBM_Tc  FV_Tc(alpha_cfg)  exp_Ts  exp_Tc")
    for tt in [50.0, 100.0, 150.0, 200.0, 300.0, 400.0]:
        if tt > t_end:
            continue
        i_l = int(np.searchsorted(t_l, tt))
        i_e = int(np.searchsorted(t_e, tt))
        i_f = int(np.searchsorted(rec_t, tt))
        if i_l >= len(t_l) or i_e >= len(t_e) or i_f >= len(rec_c):
            continue
        print("%6.0f  %7.1f %7.1f %14.1f %8.1f %7.1f" % (
            tt, ts_l[i_l], tc_l[i_l], rec_c[i_f], s_e[i_e], c_e[i_e]))

    print()
    print("Reading: if FV_Tc << LBM_Tc, the interior transports heat faster")
    print("than the configured alpha_s; if FV_Tc ~= LBM_Tc, the interior is")
    print("faithful and the excess comes from the surface heat input.")


if __name__ == "__main__":
    main()
