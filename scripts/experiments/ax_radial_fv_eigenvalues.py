"""Eigenvalue CFL limit of the axisymmetric radial FV operator (report §3.1).

The mode-20 cylindrical closure forces the radial face flux explicitly, so its
stability is governed by the explicit-Euler limit ``d_lu * |Lambda|_max <= 2`` of
the volume-weighted radial operator ``M = V^-1 L`` (``V_i = r_i*dx``,
``L_ii = -(r_{i+1/2}+r_{i-1/2})D/dx``, ``L_{i,i+-1} = r_{i+-1/2}D/dx``, axis inner
face flux ``r_{1/2} = 0``).

Result (nr = 33): ``|Lambda|_max = 3.995 ~ 4`` so the RADIAL-only operator admits
``d_lu <= 0.50``.  The measured closure window is ``d_lu <= 0.25``, i.e. the 2-D
explicit condition ``d_lu*(|Lambda_r|+|Lambda_z|) <= 2 -> 2/(4+4) = 0.25``: the
axial direction is carried by the (unconditionally stable) LBM, but its
fluctuations couple into the forced radial flux.

Usage::

    .venv/Scripts/python.exe scripts/experiments/ax_radial_fv_eigenvalues.py [nr]
"""
import sys

import numpy as np


def radial_fv_operator(nr, dx=1.0):
    """Volume-weighted axisymmetric radial FV diffusion operator M."""
    r = (np.arange(nr) + 0.5) * dx
    V = r * dx                              # annulus volume / (2 pi dz)
    L = np.zeros((nr, nr))
    for i in range(nr):
        rf_p = (i + 1) * dx                 # right face radius
        rf_m = i * dx                       # left face radius (0 on the axis)
        if i + 1 < nr:
            L[i, i + 1] += rf_p / dx
        L[i, i] -= rf_p / dx
        if i - 1 >= 0:
            L[i, i - 1] += rf_m / dx
        L[i, i] -= rf_m / dx
    return L / V[:, None]


def main(nr=33):
    M = radial_fv_operator(nr)
    lam = np.sort(np.real(np.linalg.eigvals(M)))         # dx = 1 -> dimensionless
    amax = float(np.abs(lam).max())
    print(f"nr = {nr}")
    print(f"  Lambda = dx^2 * eig(M):  min = {lam.min():.4f}  max = {lam.max():.4f}")
    print(f"  |Lambda|_max = {amax:.4f}")
    print(f"  radial-only explicit Euler: d_lu <= 2/|Lambda|_max = {2.0 / amax:.4f}")
    print(f"  2-D (radial forced + axial LBM) empirical window: d_lu <= "
          f"{2.0 / (2.0 * amax):.4f}")
    return amax


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 33)
