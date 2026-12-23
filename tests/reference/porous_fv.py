"""Pure NumPy, uniform 1-D FV reference; not a production LBM solver.

C[k,i] = eps[i]*rho_g[i]*Y[k,i], R = eps*rho_g.
All transported species share D_p; the implicit inert uses the same operator.
D_eff means eps*D_p (not R*D_p). Fluxes are per bulk cross-sectional area.
"""

import numpy as np


def _positive(value, name):
    a = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError(f"{name} must be finite and strictly positive")
    return a


def pore_diffusivity(eps, d_eff):
    """Convert D_eff=eps*D_p to D_p; no additional porosity multiplier."""
    e = _positive(eps, "eps")
    if np.any(e > 1):
        raise ValueError("eps must be <= 1")
    d = np.asarray(d_eff, dtype=float)
    if not np.all(np.isfinite(d)) or np.any(d < 0):
        raise ValueError("D_eff must be finite and nonnegative")
    return d / e


def validate_state(r, c):
    r = _positive(r, "R")
    c = np.asarray(c, dtype=float)
    if r.ndim != 1 or c.ndim != 2 or c.shape[1] != r.size:
        raise ValueError("expected R[n] and C[species,n]")
    if not np.all(np.isfinite(c)) or np.any(c < 0):
        raise ValueError("C must be finite and nonnegative")
    if np.any(c.sum(axis=0) > r):
        raise ValueError("negative inert inventory: sum(C) > R")
    return r, c


def change_porosity(r, c, eps_new):
    """Sealed fixed bulk volume, no source: keep R,C, recover rho_g and Y.

    Changing pore volume compresses/expands gas. This is an inventory mapping,
    not an EOS, energy or pressure-relaxation solve.
    """
    r, c = validate_state(r, c)
    e = _positive(eps_new, "eps_new")
    if e.shape != r.shape or np.any(e > 1):
        raise ValueError("eps_new must have R shape and be <= 1")
    return r.copy(), c.copy(), r / e, c / r


def solid_to_gas(r, c, omega_bulk, dt):
    """Nonnegative solid gas production; source units mass/bulk-volume/time.

    R += dt*sum(omega), C += dt*omega: inert R-sum(C) stays unchanged.
    The corresponding solid inventory loss must be booked by the caller.
    """
    r, c = validate_state(r, c)
    dt = _positive(dt, "dt")
    omega = np.asarray(omega_bulk, dtype=float)
    if dt.ndim or omega.shape != c.shape or not np.all(np.isfinite(omega)) or np.any(omega < 0):
        raise ValueError("scalar dt and finite nonnegative omega matching C required")
    rn, cn = r + float(dt) * omega.sum(axis=0), c + float(dt) * omega
    validate_state(rn, cn)
    return rn, cn


class PorousFV1D:
    """Fixed eps/rho_g, constant-in-time coefficients, periodic or sealed wall.

    dx is one scalar; nonuniform meshes and zero-porosity cells are excluded.
    q is face superficial velocity [n+1]. rho_face is arithmetic averaged;
    m=q*rho_face must satisfy discrete div(m)=0 for fixed R and no bulk source.
    Face j separates cell j-1 from j. Faces 0,n are identical for periodic BC.
    D_p is scalar or cell array, shared by all species including inert.
    """

    def __init__(self, eps, rho_g, d_p, dx, boundary="periodic", q=None):
        self.eps = _positive(eps, "eps").copy()
        self.rho_g = _positive(rho_g, "rho_g").copy()
        if (
            self.eps.ndim != 1
            or self.eps.size < 2
            or self.rho_g.shape != self.eps.shape
            or np.any(self.eps > 1)
        ):
            raise ValueError("eps/rho_g need matching 1-D arrays, n>=2, eps<=1")
        spacing = _positive(dx, "dx")
        if spacing.ndim:
            raise ValueError("only uniform scalar dx is supported")
        self.dx = float(spacing)
        self.r = self.eps * self.rho_g
        self.n = self.r.size
        if boundary not in ("periodic", "wall"):
            raise ValueError("boundary must be periodic or wall")
        self.boundary = boundary
        self.d_p = np.broadcast_to(np.asarray(d_p, dtype=float), self.r.shape).copy()
        if not np.all(np.isfinite(self.d_p)) or np.any(self.d_p < 0):
            raise ValueError("D_p must be finite and nonnegative")
        face = np.arange(self.n + 1)
        self.left, self.right = (face - 1) % self.n, face % self.n
        a = self.r * self.d_p
        al, ar = a[self.left], a[self.right]
        # Two half-cell resistances in series; a zero conductor blocks the face.
        self.a_face = np.zeros(self.n + 1)
        mask = (al > 0) & (ar > 0)
        self.a_face[mask] = 2 / (1 / al[mask] + 1 / ar[mask])
        self.rho_face = (self.rho_g[self.left] + self.rho_g[self.right]) / 2
        if boundary == "wall":
            self.a_face[[0, -1]] = 0
            self.rho_face[[0, -1]] = self.rho_g[[0, -1]]
        q = np.zeros(self.n + 1) if q is None else np.asarray(q, dtype=float)
        if q.shape != (self.n + 1,) or not np.all(np.isfinite(q)):
            raise ValueError("q must be finite face array [n+1]")
        self.mass_flux = q * self.rho_face
        if boundary == "wall" and np.any(q[[0, -1]] != 0):
            raise ValueError("sealed walls require zero boundary q")
        if boundary == "periodic" and self.mass_flux[0] != self.mass_flux[-1]:
            raise ValueError("periodic boundary face fluxes must match")
        scale = max(float(np.max(np.abs(self.mass_flux))), np.finfo(float).tiny)
        if np.max(np.abs(np.diff(self.mass_flux))) > 64 * np.finfo(float).eps * scale:
            raise ValueError("fixed R requires discrete total-flow continuity")

    def flux(self, c):
        """Return one shared oriented face flux F=m*Y_upwind-A_face*dY/dx."""
        _, c = validate_state(self.r, c)
        y = c / self.r
        yl, yr = y[:, self.left], y[:, self.right]
        upwind = np.where(self.mass_flux >= 0, yl, yr)
        return self.mass_flux * upwind - self.a_face * (yr - yl) / self.dx

    def stable_dt(self):
        """Explicit Euler nonnegative diagonal-coefficient bound (no clipping)."""
        outgoing = (self.a_face[:-1] + self.a_face[1:]) / self.dx**2
        outgoing += (
            np.maximum(self.mass_flux[1:], 0) + np.maximum(-self.mass_flux[:-1], 0)
        ) / self.dx
        rate = outgoing / self.r
        # Stay strictly inside the analytic bound to avoid cancellation at zero diagonal.
        margin = 1 - 32 * np.finfo(float).eps
        return np.inf if not np.any(rate) else float(margin / np.max(rate))

    def step(self, c, dt):
        dt = _positive(dt, "dt")
        if dt.ndim or float(dt) > self.stable_dt():
            raise ValueError("dt exceeds nonnegative-coefficient stability bound")
        f = self.flux(c)
        result = np.asarray(c, dtype=float) - float(dt) * np.diff(f, axis=1) / self.dx
        validate_state(self.r, result)
        return result
