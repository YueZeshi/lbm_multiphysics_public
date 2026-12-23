"""D2Q5 BGK scalar transport on a static, explicitly prescribed porous medium.

All inputs use lattice units. C=sum(g)=eps*rho_g*Y, u=q/eps and the
continuum target is dC/dt+div(C*u)=div(R*Dp*grad(Y)). This is NOT the
main LBM2D porous step, a flow solver, or a fully coupled mixture model.
Call ti.init before construction. No runtime initialization on import.
"""
# Usage finding: this module is the standalone
# prescribed-porous transport research solver, imported by
# tests/scalar/test_prescribed_porous_scalar.py and pinned by the acceptance
# legs in . It is NOT wired into the
# production config path (porous transport in production goes through
# LBM2D mass_fraction_porous). Keep independent until a production consumer
# justifies the integration cost.

import numpy as np
import taichi as ti

from ..common._porous_transport import require_porous_diffusion_basis

_E = ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1))
_W = (1.0 / 3, 1.0 / 6, 1.0 / 6, 1.0 / 6, 1.0 / 6)
_OPP = (0, 3, 4, 1, 2)


def _array(value, shape, name):
    try:
        result = np.array(np.broadcast_to(value, shape), dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must broadcast to {shape}") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


@ti.data_oriented
class PrescribedPorousScalarD2Q5:
    """Independent species inventories plus dependent N2=R-sum(C).

    eps: nonempty (nx, ny), strictly 0<eps<=1; ny=1 is supported.
    mass_fractions: (species, nx, ny), or values broadcastable to it.
    species_count: number of independent species (N2 is not evolved).
    diffusivity: scalar or (species, nx, ny); strictly positive.
    diffusion_basis: 'pore' (Dp) or 'bulk' (Deff=eps*Dp).
    boundary: per-axis ('periodic'|'wall', 'periodic'|'wall').
    All prescribed arrays are copied and frozen; there is no field update API.
    max_speed is an explicit low-Mach guard, never a clipping threshold.
    """

    def __init__(self, eps, rho_g, q, mass_fractions, diffusivity, *,
                 species_count=1, diffusion_basis="pore",
                 boundary=("periodic", "periodic"), max_speed=0.1):
        eps = np.asarray(eps, dtype=np.float64)
        if eps.ndim != 2 or min(eps.shape) < 1:
            raise ValueError("eps must have a nonempty (nx, ny) shape")
        self.shape = eps.shape
        self.nx, self.ny = self.shape
        if isinstance(species_count, bool) or not isinstance(species_count, int) or species_count < 1:
            raise ValueError("species_count must be a positive integer")
        self.ns = species_count
        if len(boundary) != 2 or any(b not in ("periodic", "wall") for b in boundary):
            raise ValueError("boundary must contain two periodic/wall axis labels")
        self.periodic_x, self.periodic_y = (b == "periodic" for b in boundary)
        ep = _array(eps, self.shape, "eps")
        rho = _array(rho_g, self.shape, "rho_g")
        if np.any(ep <= 0) or np.any(ep > 1) or np.any(rho <= 0):
            raise ValueError("active cells require 0<eps<=1 and rho_g>0; no solid mask")
        q = np.asarray(q, dtype=np.float64)
        if q.ndim < 1 or q.shape[-1] not in (2, 3):
            raise ValueError("q must have 2 or 3 vector components")
        q = _array(q, self.shape + (q.shape[-1],), "q")
        if q.shape[-1] == 3 and np.any(q[..., 2] != 0):
            raise ValueError("nonzero u_z is outside D2Q5")
        u = q[..., :2] / ep[..., None]
        if not np.isfinite(max_speed) or not 0 < max_speed <= 1.0 / 3:
            raise ValueError("max_speed must lie in (0, 1/3]")
        if not np.isfinite(u).all() or np.any(np.linalg.norm(u, axis=-1) > max_speed):
            raise ValueError("q/eps exceeds the explicit lattice speed bound")
        for axis, periodic in enumerate((self.periodic_x, self.periodic_y)):
            if not periodic and (np.any(np.take(u[..., axis], 0, axis=axis) != 0)
                                 or np.any(np.take(u[..., axis], -1, axis=axis) != 0)):
                raise ValueError("wall boundary requires zero prescribed normal velocity")
        # Frozen R and zero sources require a divergence-free bulk mass flux.
        # Arithmetic face fluxes share the same centered periodic stencil as grad R.
        mass_flux = rho[..., None] * q[..., :2]
        if not np.isfinite(mass_flux).all():
            raise ValueError("rho_g*q must be finite")
        divergence = np.zeros(self.shape)
        for axis, periodic in enumerate((self.periodic_x, self.periodic_y)):
            flux = mass_flux[..., axis]
            plus = 0.5 * (flux + np.roll(flux, -1, axis=axis))
            minus = 0.5 * (flux + np.roll(flux, 1, axis=axis))
            if not periodic:
                edge = [slice(None), slice(None)]
                edge[axis] = -1
                plus[tuple(edge)] = 0
                edge[axis] = 0
                minus[tuple(edge)] = 0
            divergence += plus - minus
        flux_scale = float(np.max(np.abs(mass_flux)))
        if np.max(np.abs(divergence)) > 1e-12 * max(flux_scale, 1e-30):
            raise ValueError("fixed R requires discrete div(rho_g*q)=0 with zero wall face flux")
        self._R_np = ep * rho
        if not np.isfinite(self._R_np).all() or np.any(self._R_np <= 0):
            raise ValueError("R=eps*rho_g must be finite and positive")
        target = (self.ns,) + self.shape
        y = _array(mass_fractions, target, "mass_fractions")
        c = y * self._R_np
        self._validate_inventory(c)
        dp = _array(diffusivity, target, "diffusivity")
        if diffusion_basis == "bulk":
            dp /= ep
        else:
            require_porous_diffusion_basis(diffusion_basis)
        if not np.isfinite(dp).all() or np.any(dp <= 0):
            raise ValueError("pore diffusivity must be finite and positive")
        omega = 1.0 / (0.5 + 3.0 * dp)
        if np.any(omega <= 0) or np.any(omega >= 2):
            raise ValueError("diffusivity has no representable BGK rate in (0,2)")
        self._dp_np = dp.copy()
        grad = np.empty(self.shape + (2,), dtype=np.float64)
        for axis, periodic in enumerate((self.periodic_x, self.periodic_y)):
            plus = np.roll(self._R_np, -1, axis=axis)
            minus = np.roll(self._R_np, 1, axis=axis)
            if not periodic:
                edge = [slice(None), slice(None)]
                edge[axis] = -1
                plus[tuple(edge)] = self._R_np[tuple(edge)]
                edge[axis] = 0
                minus[tuple(edge)] = self._R_np[tuple(edge)]
            grad[..., axis] = 0.5 * (plus - minus)
        self._r = ti.field(ti.f64, shape=self.shape)
        self._u = ti.Vector.field(2, ti.f64, shape=self.shape)
        self._grad = ti.Vector.field(2, ti.f64, shape=self.shape)
        self._omega = ti.field(ti.f64, shape=target)
        self._g = ti.field(ti.f64, shape=target + (5,))
        self._next = ti.field(ti.f64, shape=target + (5,))
        self._r.from_numpy(self._R_np)
        self._u.from_numpy(u)
        self._grad.from_numpy(grad)
        self._omega.from_numpy(omega)
        eu = np.einsum("...d,ld->...l", u, np.asarray(_E))
        populations = c[..., None] * np.asarray(_W) * (1.0 + 3.0 * eu)
        self._g.from_numpy(populations)
        self.steps = 0

    def _validate_inventory(self, c):
        if not np.isfinite(c).all() or np.any(c < 0):
            raise ValueError("independent inventory must be finite and nonnegative")
        dependent = self._R_np - c.sum(axis=0)
        if not np.isfinite(dependent).all() or np.any(dependent < 0):
            raise ValueError("dependent N2 inventory must be finite and nonnegative")

    @property
    def R(self):
        return self._R_np.copy()

    @property
    def pore_diffusivity(self):
        return self._dp_np.copy()

    def inventories(self):
        return self._g.to_numpy().sum(axis=-1)

    def mass_fractions(self):
        return self.inventories() / self._R_np

    def dependent_n2(self):
        return self._R_np - self.inventories().sum(axis=0)

    def step(self, steps=1, *, bulk_mass_source=0.0, species_sources=0.0):
        """Advance with fixed fields. Sources are intentionally unsupported.

        Invalid post-stream inventories raise before buffer commit. This guard
        detects instability without clipping; no positivity theorem is claimed.
        Source arguments are rates per bulk volume and lattice time, NOT pore
        rates. Even balanced nonzero rates are outside this first version.
        """
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        total = _array(bulk_mass_source, self.shape, "bulk_mass_source")
        species = _array(species_sources, (self.ns,) + self.shape, "species_sources")
        if np.any(total != 0) or np.any(species != 0):
            raise NotImplementedError("nonzero sources require coupled R/C updates; prescribed-field version is source-free")
        for _ in range(steps):
            self._advance(self._g, self._next)
            candidate = self._next.to_numpy().sum(axis=-1)
            self._validate_inventory(candidate)
            self._g, self._next = self._next, self._g
            self.steps += 1

    @ti.kernel
    def _advance(self, src: ti.template(), dst: ti.template()):
        for s, i, j in ti.ndrange(self.ns, self.nx, self.ny):
            c = ti.cast(0.0, ti.f64)
            for a in ti.static(range(5)):
                c += src[s, i, j, a]
            y = c / self._r[i, j]
            omega = self._omega[s, i, j]
            for a in ti.static(range(5)):
                ex, ey = ti.static(_E[a])
                eu = ex * self._u[i, j][0] + ey * self._u[i, j][1]
                eg = ex * self._grad[i, j][0] + ey * self._grad[i, j][1]
                # Build rational weights in f64, independently of ti.init(default_fp).
                weight = ti.cast(1, ti.f64) / 6
                if ti.static(a == 0):
                    weight = ti.cast(1, ti.f64) / 3
                eq = weight * c * (1.0 + 3.0 * eu)
                force = (1.0 - 0.5 * omega) * weight * y * eg
                post = src[s, i, j, a] + omega * (eq - src[s, i, j, a]) + force
                ni, nj = i + ex, j + ey
                bounce = False
                if ti.static(self.periodic_x):
                    ni = (ni + self.nx) % self.nx
                else:
                    if ni < 0 or ni >= self.nx:
                        bounce = True
                if ti.static(self.periodic_y):
                    nj = (nj + self.ny) % self.ny
                else:
                    if nj < 0 or nj >= self.ny:
                        bounce = True
                if bounce:
                    dst[s, i, j, ti.static(_OPP[a])] = post
                else:
                    dst[s, ni, nj, a] = post
