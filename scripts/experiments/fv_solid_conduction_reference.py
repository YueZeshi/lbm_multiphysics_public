"""Finite-volume reference for enthalpy-conserving solid conduction (P3 route B).

Role:
    Pins, in plain numpy, the three properties that OI-14 asks the solver to have, and
    shows the scheme the solver uses today fails the first of them.
    (1) a closed solid conserves enthalpy sum(C*T), not sum(T);
    (2) in a uniform medium the per-face scheme is second order in dx;
    (3) across a conductivity step the steady flux is continuous.
Callers:
    tests/core/test_fv_solid_conduction_reference.py (the gate).
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.40 (the readings).

The two schemes differ only in what the update divides by:

    per-face (route B):  C_i (T_i^+ - T_i) = dt/dx^2 * sum_f k_f (T_j - T_i)
    temperature (today): T_i^+ - T_i        = dt/dx^2 * sum_f D_i (T_j - T_i)

Both conserve the variable they act on, so the first conserves enthalpy sum(C T) and the
second conserves sum(T) -- a different quantity whenever C is not uniform. That
difference is the un-booked 34-48 percent of audit 5.36.
"""

from __future__ import annotations

import argparse

import numpy as np

STABILITY_FACTOR = 0.45
FINE_REFERENCE = 3200
T_END = 2.0e-3


def harmonic(a, b):
    """Face conductance: series resistance of the two half cells."""
    return 2.0 * a * b / (a + b)


def face_conductivity(k):
    """k on the n-1 interior faces of a 1-D chain."""
    return harmonic(k[:-1], k[1:])


def stable_dt(c, k, dx):
    """Largest explicit step that keeps the per-face scheme monotone (tightest cell)."""
    kf = face_conductivity(k)
    rate = np.zeros_like(c)
    rate[:-1] += kf
    rate[1:] += kf
    return STABILITY_FACTOR * float(np.min(c / np.maximum(rate, 1e-300))) * dx * dx


def step_per_face(t, c, k, dx, dt):
    """One explicit step of the enthalpy-conserving scheme (Neumann ends)."""
    out = t.copy()
    flux = face_conductivity(k) * (t[1:] - t[:-1]) / dx
    out[:-1] += dt * flux / (c[:-1] * dx)
    out[1:] -= dt * flux / (c[1:] * dx)
    return out


def step_temperature_based(t, c, k, dx, dt):
    """One explicit step of the scheme the solver uses today (one diffusivity per cell).

    D_i = k_i / C_i is the instantaneous density book; the operator applies the same D to
    every face of the cell, which is what makes it conserve sum(T) instead of sum(C T).
    """
    d = k / c
    out = t.copy()
    out[1:-1] += dt * d[1:-1] * (t[2:] - 2.0 * t[1:-1] + t[:-2]) / (dx * dx)
    out[0] += dt * d[0] * (t[1] - t[0]) / (dx * dx)
    out[-1] += dt * d[-1] * (t[-2] - t[-1]) / (dx * dx)
    return out


def step_temperature_reference(t, c, k, dx, dt, c_ref):
    """Temperature update with ONE diffusivity from a frozen reference capacity.

    This is what the 2D/3D solver does today: D = k / (rhos_ref * cp), rhos_ref frozen
    at its initial value.  Where the capacity has collapsed (pyrolysis burns the solid)
    the operator still moves heat at the full reference diffusivity, so the enthalpy it
    drops into a near-empty cell is not bounded by that cell's capacity.
    """
    d = k / c_ref
    out = t.copy()
    out[1:-1] += dt * d[1:-1] * (t[2:] - 2.0 * t[1:-1] + t[:-2]) / (dx * dx)
    out[0] += dt * d[0] * (t[1] - t[0]) / (dx * dx)
    out[-1] += dt * d[-1] * (t[-2] - t[-1]) / (dx * dx)
    return out


def enthalpy(t, c, dx):
    return float(np.sum(c * t) * dx)


def run(scheme, t, c, k, dx, steps):
    dt = stable_dt(c, k, dx)
    if scheme == "per_face":
        stepper = step_per_face
    elif scheme == "temperature_reference":
        c_ref = np.full_like(c, float(np.max(c)))
        stepper = lambda a, b, d, e, f: step_temperature_reference(a, b, d, e, f, c_ref)
    else:
        stepper = step_temperature_based
    e0 = enthalpy(t, c, dx)
    for _ in range(steps):
        t = stepper(t, c, k, dx, dt)
    return t, enthalpy(t, c, dx) - e0, steps * dt


def median_medium(n, c_left, c_right, k_left, k_right):
    """Half the chain one capacity/conductivity, half the other."""
    c = np.full(n, float(c_left))
    k = np.full(n, float(k_left))
    c[n // 2:] = c_right
    k[n // 2:] = k_right
    return c, k


def bump(n, amplitude=50.0):
    x = np.arange(n) - 0.5 * (n - 1)
    return 700.0 + amplitude * np.exp(-(x * x) / (2.0 * (n / 16.0) ** 2))


def uniform_profile(n, t_end=T_END):
    """Neumann chain, uniform medium, cosine mode; exact decay is exp(-pi^2 D t)."""
    dx = 1.0 / n
    c = np.full(n, 1.0)
    k = np.full(n, 1.0)
    dt = stable_dt(c, k, dx)
    steps = max(1, int(round(t_end / dt)))
    x = (np.arange(n) + 0.5) * dx
    t = np.cos(np.pi * x)
    for _ in range(steps):
        t = step_per_face(t, c, k, dx, dt)
    return t, steps * dt


def convergence(n):
    """L2 error against cos(pi x) exp(-pi^2 D t), the exact Neumann-mode decay."""
    t, t_end = uniform_profile(n)
    x = (np.arange(n) + 0.5) / n
    exact = np.cos(np.pi * x) * np.exp(-np.pi * np.pi * t_end)
    return float(np.sqrt(np.mean((t - exact) ** 2)))


def steady_state(n, k_left, k_right, t_left=400.0, t_right=800.0):
    """Solve the FV steady problem with Dirichlet ends; returns the two boundary fluxes."""
    dx = 1.0 / n
    k = np.full(n, float(k_left))
    k[n // 2:] = k_right
    kf = face_conductivity(k)
    a = np.zeros((n - 2, n - 2))
    rhs = np.zeros(n - 2)
    for row in range(n - 2):
        i = row + 1
        a[row, row] = kf[row] + kf[row + 1]
        if row > 0:
            a[row, row - 1] = -kf[row]
        if row < n - 3:
            a[row, row + 1] = -kf[row + 1]
    rhs[0] = kf[0] * t_left
    rhs[-1] = kf[-1] * t_right
    inner = np.linalg.solve(a, rhs)
    t = np.concatenate(([t_left], inner, [t_right]))
    q_left = kf[0] * (t[1] - t[0]) / dx
    q_right = kf[-1] * (t[-1] - t[-2]) / dx
    return q_left, q_right, t


def drift_report(n=400, steps=2000, c_left=630.0 * 1800.0, c_right=113.4,
                 k_left=0.2046, k_right=0.0936):
    """Relative enthalpy drift of the three schemes on one capacity step."""
    c, k = median_medium(n, c_left, c_right, k_left, k_right)
    t = bump(n)
    dx = 1.0 / n
    base = enthalpy(t, c, dx)
    out = {}
    for scheme in ("per_face", "temperature", "temperature_reference"):
        _, drift, _ = run(scheme, t, c, k, dx, steps)
        out[scheme] = drift / max(abs(base), 1e-30)
    return out


def convergence_ratios(sizes=(50, 100, 200, 400)):
    """Successive error ratios against the exact cosine decay (4.0 == second order)."""
    errs = [convergence(n) for n in sizes]
    return [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]


def flux_gaps(ratios=(1.0, 10.0, 100.0), n=200, k_left=0.0936):
    """Relative mismatch of the two end fluxes at steady state."""
    out = []
    for ratio in ratios:
        ql, qr, _ = steady_state(n, k_left, k_left * ratio)
        out.append(abs(ql - qr) / max(abs(ql), 1e-30))
    return out


def main(argv=None):

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args(argv)

    c, k = median_medium(args.n, 630.0 * 1800.0, 113.4, 0.2046, 0.0936)
    t = bump(args.n)
    dx = 1.0 / args.n
    base = enthalpy(t, c, dx)
    for scheme in ("per_face", "temperature", "temperature_reference"):
        _, drift, t_end = run(scheme, t, c, k, dx, args.steps)
        print("%-11s steps=%5d  t_end=%.4f s  dH=%+.6e J/m2  rel=%+.3e"
              % (scheme, args.steps, t_end, drift, drift / max(abs(base), 1e-30)))

    prev = None
    for n in (50, 100, 200, 400):
        err = convergence(n)
        ratio = "" if prev is None else "  ratio=%.2f" % (prev / err)
        print("uniform n=%4d dx=%.3e  L2err=%.4e%s" % (n, 1.0 / n, err, ratio))
        prev = err

    for ratio in (1.0, 10.0, 100.0):
        ql, qr, _ = steady_state(200, 0.0936, 0.0936 * ratio)
        print("steady k2/k1=%6.1f  q_left=%.6e  q_right=%.6e  rel_gap=%.3e"
              % (ratio, ql, qr, abs(ql - qr) / max(abs(ql), 1e-30)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
