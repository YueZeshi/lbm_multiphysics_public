"""Batched 1D spherical particle model: feasibility bench (NumPy only).

Role:
    One-off instrument for the design note
    ``docs/design/lbm-dem-biomass-pyrolysis.md``.  Measures the wall time of a
    batched (P particles x N radial cells) implicit conduction solve plus an
    Arrhenius source update, i.e. the per-update cost of running a 1D
    intra-particle model for every DEM particle on the Python side.

Callers:
    Manual: ``.venv/Scripts/python.exe scripts/experiments/particle1d_feasibility_bench.py``

What is timed (per thermal update, not per LBM step):
    1. batched Thomas solve of the radial conduction system (P, N);
    2. per-cell Arrhenius consumption of 3 solid pseudo-species;
    3. cell energy update and surface heat-flux bookkeeping.

The point is an order-of-magnitude answer to "can a per-particle 1D model run
online at cadence 1/updateEvery LBM steps?".  It does NOT validate physics.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

# Representative wood constants (SI).  Values are order-of-magnitude only; the
# design note states where each comes from.  No import from LBM on purpose.
K_S = 0.15          # W/(m K)
CP_S = 1500.0       # J/(kg K)
RHO_S = 630.0       # kg/m^3
R_P = 2.5e-3        # m
T_GAS = 800.0       # K
T_INIT = 300.0      # K
# Three pseudo-reactions, Park-style magnitudes (A, Ea, dH).
REACTIONS = (
    (2.0e10, 148_000.0, 110_000.0),
    (2.51e7, 117_000.0, 0.0),
    (1.38e10, 161_000.0, -210_000.0),
)


def _radial_grid(n_r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell-centred radii, face radii and shell volumes for a sphere."""
    r_f = np.linspace(0.0, R_P, n_r + 1)
    r_c = 0.5 * (r_f[:-1] + r_f[1:])
    vol = (4.0 / 3.0) * np.pi * (r_f[1:] ** 3 - r_f[:-1] ** 3)
    return r_c, r_f, vol


def _batched_thomas(a, b, c, d):
    """Thomas algorithm along the last axis, vectorised over leading axes.

    a, c: (..., N-1) sub/super diagonal; b, d: (..., N).
    Returns x with the same shape as d.
    """
    n = b.shape[-1]
    cp = np.empty(b.shape[:-1] + (n - 1,))
    dp = np.empty_like(b)
    cp[..., 0] = c[..., 0] / b[..., 0]
    dp[..., 0] = d[..., 0] / b[..., 0]
    for i in range(1, n):
        denom = b[..., i] - a[..., i - 1] * cp[..., i - 1]
        dp[..., i] = (d[..., i] - a[..., i - 1] * dp[..., i - 1]) / denom
        if i < n - 1:
            cp[..., i] = c[..., i] / denom
    x = np.empty_like(b)
    x[..., -1] = dp[..., -1]
    for i in range(n - 2, -1, -1):
        x[..., i] = dp[..., i] - cp[..., i] * x[..., i + 1]
    return x


def _one_update(seed: int, p: int, n_r: int, substeps: int = 1) -> None:
    rng = np.random.default_rng(seed)
    r_c, r_f, vol = _radial_grid(n_r)
    dr = np.diff(r_f)
    cap = RHO_S * CP_S * vol                      # J/K per cell
    t = np.full((p, n_r), T_INIT)
    m = np.full((p, n_r), RHO_S)                  # kg/m^3 of one solid species
    dt = 1.0e-3

    # Conductance between neighbours, G = k * A_face / dr.
    a_face = 4.0 * np.pi * r_f[1:-1] ** 2
    g = K_S * a_face / dr[1:]                     # (N-1,)
    surf = 4.0 * np.pi * R_P**2
    h = 300.0

    for _ in range(substeps):
        # Explicit source + implicit conduction (backward Euler).
        q = np.zeros_like(t)
        for _a, ea, dh in REACTIONS:
            k = _a * np.exp(-ea / (8.314 * t))
            q += dh * RHO_S * k                   # W/m^3, crude but bounded
        src = q * vol * dt
        lower = np.zeros((p, n_r - 1))
        upper = np.zeros((p, n_r - 1))
        diag = np.broadcast_to(cap / dt, (p, n_r)).copy()
        rhs = cap / dt * t + src / dt
        lower[:, :] = -g
        upper[:, :] = -g
        diag[:, :-1] += g
        diag[:, 1:] += g
        diag[:, -1] += h * surf
        rhs[:, -1] += h * surf * T_GAS
        t = _batched_thomas(lower, diag, upper, rhs)
        # Species bookkeeping (fully explicit, same cost class as the source).
        for _a, ea, _dh in REACTIONS:
            m *= np.exp(-_a * np.exp(-ea / (8.314 * t)) * dt)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--substeps", type=int, default=1)
    ap.add_argument("--particles", type=int, nargs="+", default=[1000, 10000])
    ap.add_argument("--cells", type=int, nargs="+", default=[16, 32, 64])
    args = ap.parse_args()

    print("# batched 1D particle model feasibility (NumPy, single thread)")
    print(f"# numpy {np.__version__}")
    print(f"{'P':>8} {'N':>4} {'ms/update':>10} {'us/particle':>12}")
    for p in args.particles:
        for n_r in args.cells:
            _one_update(0, p, n_r, args.substeps)  # warm-up
            best = float("inf")
            for i in range(args.reps):
                t0 = time.perf_counter()
                _one_update(i + 1, p, n_r, args.substeps)
                best = min(best, time.perf_counter() - t0)
            ms = best * 1e3
            print(f"{p:>8} {n_r:>4} {ms:>10.3f} {ms * 1e3 / p:>12.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
