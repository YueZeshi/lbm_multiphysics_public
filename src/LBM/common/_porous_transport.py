"""Shared porous-transport field validation for the D2Q5 / D3Q7 formats.

Role:
    Normalise/validate the ``(eps, rho_g, q)`` inputs of ``set_porous_transport_fields``;
    only the guards live here (u=q/eps advects species, R=eps*rho_g is the gas inventory).
Callers:
    LBM2D/_core.py, LBM3D/_core.py; transport/porous_scalar.py.
"""

import numpy as np

from ..util.validation import require_fraction_on_active


def _broadcast_to(value, shape, name):
    arr = np.asarray(value, dtype=np.float64)
    try:
        return np.array(np.broadcast_to(arr, shape))
    except ValueError:
        raise ValueError(f"{name} must broadcast to {shape}, got shape {arr.shape}") from None


def resolve_porous_transport_fields(*, shape, solid, eps, rho_g, q, active,
                                    dims, speed_bound, bound_text, boundary,
                                    extra_component="q_z"):
    """Validated ``(eps, rho_g, q, R, u)``; ``None`` means the neutral value (1-solid / 1 / zero)."""
    if eps is None:
        eps = 1.0 - solid
    eps = _broadcast_to(eps, shape, "porous eps")
    require_fraction_on_active("porous eps", "eps", eps, active)
    if rho_g is None:
        rho_g = 1.0
    rho_g = _broadcast_to(rho_g, shape, "porous rho_g")
    if (not np.isfinite(rho_g).all() or np.any(rho_g[active] <= 0)
            or np.any(rho_g[~active] < 0)):
        raise ValueError("porous rho_g must be finite and positive on active cells")
    if q is None:
        q = np.zeros(shape + (dims,))
    q = np.asarray(q, dtype=np.float64)
    if q.ndim == 1:
        q = np.broadcast_to(q, shape + (q.shape[0],))
    if q.shape[-1] > dims:
        if np.any(q[..., dims:] != 0):
            raise ValueError(
                f"nonzero {extra_component} is outside the {boundary} porous transport"
            )
        q = q[..., :dims]
    q = np.array(np.broadcast_to(q, shape + (dims,)))
    if not np.isfinite(q).all():
        raise ValueError("porous q must be finite")
    with np.errstate(divide="ignore", invalid="ignore"):
        u = q / np.maximum(eps, 1e-300)[..., None]
    speed = np.linalg.norm(u, axis=-1)
    if (not np.isfinite(speed[active]).all()
            or np.any(speed[active] >= speed_bound)):
        raise ValueError(f"u=q/eps exceeds the {boundary} low-Mach bound (<{bound_text})")
    R = eps * rho_g
    if not np.isfinite(R).all() or np.any(R[active] <= 0):
        raise ValueError("R=eps*rho_g must be finite and positive on active cells")
    return eps, rho_g, q, R, u


def require_static_porous_flux(mass_flux, divergence, checkerboard_ratio,
                               *, scale=1e-12, nyquist=0.9):
    flux_scale = max(float(np.max(np.abs(mass_flux))), 1e-30)
    if np.max(np.abs(divergence)) > scale * flux_scale:
        raise ValueError(
            "static R requires discrete div(rho_g*q)=0 (zero wall-normal "
            "face flux); adjust q or supply an explicit bulk source"
        )
    if checkerboard_ratio > nyquist:
        raise ValueError(
            "porous q is dominated by a checkerboard (Nyquist) mode: the "
            "centered-divergence gate cannot see it and static R would "
            "silently oscillate; smooth the prescribed field"
        )


def require_porous_diffusion_basis(basis, *, ready=False, previous=None):
    if basis not in ("pore", "bulk"):
        raise ValueError("diffusion_basis must explicitly be pore or bulk")
    if ready and previous is not None and previous != basis:
        raise ValueError(
            "porous diffusion_basis is compile-time static in the transport "
            "kernels; recreate the solver to change it"
        )
