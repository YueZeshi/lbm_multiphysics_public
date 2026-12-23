"""Chapman-Enskog check for the 3D D3Q7 scalar scheme, mirrored from the code.

The expressions below are line-for-line the ones the solver uses:

* weights / velocities   src/LBM/LBM3D/_initialize.py:513-522   w7 = (1/4, 1/8 x6), e7 = {0, +-x, +-y, +-z}
* equilibrium            src/LBM/common/_eq.py:48-55            w_q S (1 + 4 e.u + 8 (e.u)^2 - 2 u^2),  cs^2 = 1/4
* relaxation time        src/LBM/LBM3D/_scalarField.py:120-122  tau = 4 D_lu + 1/2
* collision + source     src/LBM/LBM3D/_evolution.py:1350-1426  g* = g - omega (g - geq) + geq(dS, u)
* macro recovery         src/LBM/LBM3D/_evolution.py:1906-1918  S = sum_q g_q (after streaming)

What is checked:

1. moment identities the CE expansion rests on: sum w = 1, sum w e = 0, sum w e_a e_b = cs^2 delta, cs^2 = 1/4;
2. the recovered diffusivity: a cosine mode must decay at D k^2 with D = (tau - 1/2)/4.  The first steps
   carry a start-up transient (the field is seeded at local equilibrium, so it loses one stencil pass),
   therefore the decay is measured between a burn-in sample and the end, and the residual linear-in-k^2
   dispersion is removed by extrapolating k -> 0;
3. a source injected as geq(dS) adds exactly dS per step and leaves a uniform field uniform.

Usage: python scripts/experiments/ce_d3q7_scalar_check.py [--tol 2e-3]
exit 0 = all legs inside tolerance, 1 = out of tolerance, 2 = NO TEETH.
"""

from __future__ import annotations

import argparse

import numpy as np

W7 = np.array([1.0 / 4.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0])
E7 = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])


def equilibrium(S, u=None):
    """w_q S (1 + 4 e.u + 8 (e.u)^2 - 2 u^2) for every q, vectorised over the grid."""
    if u is None:
        u = np.zeros((3,) + S.shape)
    eu = np.einsum("qa,a...->q...", E7.astype(np.float64), u)
    uu = np.einsum("a...,a...->...", u, u)
    return W7[:, None, None, None] * S[None] * (1.0 + 4.0 * eu + 8.0 * eu * eu - 2.0 * uu[None])


def stream(g):
    """g(x + e_q, t+1) = g*(x, t): roll by -e_q (periodic)."""
    out = np.empty_like(g)
    for q in range(7):
        out[q] = np.roll(g[q], shift=tuple(-E7[q]), axis=(0, 1, 2))
    return out


def amplitude(S, n):
    """cosine-mode amplitude along axis 0 (z), mean removed."""
    prof = S.mean(axis=(1, 2))
    return float(2.0 * np.abs(np.fft.rfft(prof - prof.mean())[1]) / n)


def decay_rate(n, d_lu, steps, burn=40):
    """Measure the decay rate of the first cosine mode, skipping the start-up transient."""
    omega = 1.0 / (4.0 * d_lu + 0.5)
    k = 2.0 * np.pi / n
    S = np.broadcast_to((1.0 + 0.1 * np.cos(k * np.arange(n)))[:, None, None], (n, n, n)).copy()
    g = equilibrium(S)
    a0 = None
    for step in range(steps):
        g = stream(g - omega * (g - equilibrium(S)))
        S = g.sum(axis=0)
        if step == burn - 1:
            a0 = amplitude(S, n)
    a1 = amplitude(S, n)
    return -np.log(a1 / a0) / (steps - burn), omega


def main(argv=None):
    ap = argparse.ArgumentParser(description="CE check of the 3D D3Q7 scalar scheme")
    ap.add_argument("--tol", type=float, default=2.0e-3)
    args = ap.parse_args(argv)

    mom1 = (W7[:, None] * E7).sum(axis=0)
    mom2 = np.einsum("q,qa,qb->ab", W7, E7.astype(float), E7.astype(float))
    cs2 = mom2[0, 0]
    print(f"sum w7 = {W7.sum():.17f}   sum w7 e7 = {mom1}   sum w7 e_a e_b diag = {np.diag(mom2)}  => cs^2 = {cs2:.4f}")
    if not np.allclose(mom1, 0.0, atol=1e-15) or abs(cs2 - 0.25) > 1e-15:
        print("NO TEETH: the D3Q7 moments are not the ones the CE expansion needs")
        return 2

    print("grid  k        steps   D_measured     D_CE       ratio")
    d_ce = 0.025
    ks, ratios = [], []
    for n in (24, 32, 48):
        steps = max(300, int(round(2400 * (24.0 / n) ** 2)))
        rate, omega = decay_rate(n, d_ce, steps)
        k = 2.0 * np.pi / n
        d_meas = rate / (k * k)
        ks.append(k * k)
        ratios.append(d_meas / d_ce)
        print(f"{n:4d} {k:8.5f} {steps:7d} {d_meas:14.6e} {d_ce:.6e}   {d_meas / d_ce:.6f}")
    slope, intercept = np.polyfit(ks, ratios, 1)
    print(f"extrapolated k -> 0: D_meas / D_CE = {intercept:.6f}   (slope {slope:.4f})")
    worst = abs(intercept - 1.0)

    n = 24
    S = np.ones((n, n, n))
    g = equilibrium(S)
    R, steps = 1.0e-4, 50
    omega = 1.0 / (4.0 * d_ce + 0.5)
    for _ in range(steps):
        g = stream(g - omega * (g - equilibrium(S)) + equilibrium(np.full_like(S, R)))
        S = g.sum(axis=0)
    gained = float(S.mean() - 1.0)
    expect = R * steps
    rel = abs(gained - expect) / expect
    spread = float(S.std())
    print(f"source leg: gained {gained:.8e} vs R*steps {expect:.8e}  rel {rel:.2e}  std {spread:.2e}")
    worst = max(worst, rel, spread)

    print(f"worst deviation {worst:.2e} (tol {args.tol:.1e})")
    if worst > args.tol:
        print("FAIL: the CE prediction is off by more than the tolerance")
        return 1
    print("PASS: D_lu = (tau-1/2)/4 and the source adds exactly dS per step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
