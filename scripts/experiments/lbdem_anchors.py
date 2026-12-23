"""Role: Closed-form anchors of ``scripts/experiments/lbdem_cases.yaml``, recomputed live.

Callers:
    ``scripts/experiments/lbdem_acceptance.py --validate`` recomputes every registered
    anchor through :func:`evaluate` and fails a drifted one (NO TEETH), and
    ``tests/core/test_lbdem_acceptance.py::test_every_registered_anchor_recomputes``
    does the same in the default test lane.  ``scripts/experiments/lbdem_reference.py``
    re-exports :func:`evaluate` so the judge sees one module.

A registry anchor is a pre-registered number: the judge refuses a case whose anchor
no longer reproduces from physics.  Nothing here reads the registry, so a value can
only be reproduced, never echoed back.  The physical constants are the ambient-air
and silica-sand values the DPM cases pin; each anchor is a closed form of them.
"""

from __future__ import annotations

import math

import numpy as np

#: Ambient air and silica sand of the DPM cases (V2-V6 pins).
GRAVITY_M_S2 = 9.81
AIR_VISCOSITY_PA_S = 1.8e-5
AIR_DENSITY_KG_M3 = 1.2
PARTICLE_DENSITY_KG_M3 = 2500.0

_N_MODES = 400


# ------------------------------------------------------------- sphere transient
def _modes() -> np.ndarray:
    return np.arange(1, _N_MODES + 1, dtype=float).reshape(-1, 1, 1)


def exact_theta_point(xi: np.ndarray, fo: float) -> np.ndarray:
    """Exact ``theta(xi, Fo)`` for ``0 < xi <= 1`` (array broadcast, float64)."""
    x = np.asarray(xi, dtype=float).reshape(1, *np.shape(xi))
    k = _modes()
    amp = (-1.0) ** (k + 1) / k * np.exp(-(k**2) * np.pi**2 * fo)
    return ((2.0 / (np.pi * x)) * np.sum(amp * np.sin(k * np.pi * x), axis=0)).reshape(np.shape(xi))


def exact_theta_center(fo: float) -> float:
    """``theta(0, Fo) = 2 sum_k (-1)^(k+1) exp(-k^2 pi^2 Fo)`` (limit of the series)."""
    k = np.arange(1, _N_MODES + 1, dtype=float)
    return float(2.0 * np.sum(((-1.0) ** (k + 1)) * np.exp(-(k**2) * np.pi**2 * fo)))


def exact_energy_fraction(fo: float) -> float:
    """``1 - <theta>`` with ``<theta> = 6 sum_k exp(-k^2 pi^2 Fo)/(k^2 pi^2)``."""
    k = np.arange(1, _N_MODES + 1, dtype=float)
    return float(1.0 - 6.0 * np.sum(np.exp(-(k**2) * np.pi**2 * fo) / (k**2 * np.pi**2)))


# --------------------------------------------------------------- particle drag
def stokes_terminal_velocity(diameter_m: float) -> float:
    """``v = d^2 (rho_p - rho_g) g / (18 mu)``: the low-Re limit the DPM leg starts from."""
    return diameter_m**2 * (PARTICLE_DENSITY_KG_M3 - AIR_DENSITY_KG_M3) * GRAVITY_M_S2 / (
        18.0 * AIR_VISCOSITY_PA_S
    )


def _schiller_naumann_residual(velocity: float, diameter_m: float) -> float:
    """Drag minus weight over the projected area (zero at terminal velocity)."""
    reynolds = AIR_DENSITY_KG_M3 * velocity * diameter_m / AIR_VISCOSITY_PA_S
    drag_coefficient = 24.0 / reynolds * (1.0 + 0.15 * reynolds**0.687)
    return (
        0.75 * drag_coefficient * AIR_DENSITY_KG_M3 * velocity**2 / diameter_m
        - (PARTICLE_DENSITY_KG_M3 - AIR_DENSITY_KG_M3) * GRAVITY_M_S2
    )


def schiller_naumann_terminal_velocity(diameter_m: float) -> float:
    """Terminal velocity of a sphere with the Schiller-Naumann drag law (bisection)."""
    low, high = 1.0e-6, 100.0
    if _schiller_naumann_residual(low, diameter_m) > 0.0 or _schiller_naumann_residual(high, diameter_m) < 0.0:
        raise ValueError(f"terminal velocity of d={diameter_m} m is outside [1e-6, 100] m/s")
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _schiller_naumann_residual(middle, diameter_m) > 0.0:
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)


def ergun_pressure_gradient(porosity: float, diameter_m: float, velocity_m_s: float) -> float:
    """Ergun ``dP/L`` [Pa/m]: viscous ``150 mu (1-eps)^2 u /(eps^3 d^2)`` + inertial."""
    return (
        150.0 * AIR_VISCOSITY_PA_S * (1.0 - porosity) ** 2 * velocity_m_s / (porosity**3 * diameter_m**2)
        + 1.75 * AIR_DENSITY_KG_M3 * (1.0 - porosity) * velocity_m_s**2 / (porosity**3 * diameter_m)
    )


def wen_yu_minimum_fluidization_velocity(porosity: float, diameter_m: float) -> float:
    """``u_mf`` from Ergun at incipient fluidization (Wen-Yu): the positive root of the
    quadratic ``1.75 rho_g u^2/(eps^3 d) + 150 mu (1-eps) u/(eps^3 d^2) = (rho_p-rho_g) g``.
    """
    inertia = 1.75 * AIR_DENSITY_KG_M3 / (porosity**3 * diameter_m)
    viscous = 150.0 * AIR_VISCOSITY_PA_S * (1.0 - porosity) / (porosity**3 * diameter_m**2)
    weight = (PARTICLE_DENSITY_KG_M3 - AIR_DENSITY_KG_M3) * GRAVITY_M_S2
    return (-viscous + math.sqrt(viscous**2 + 4.0 * inertia * weight)) / (2.0 * inertia)


def ranz_marshall_nusselt(reynolds: float, prandtl: float) -> float:
    """``Nu = 2 + 0.6 Re^0.5 Pr^(1/3)``; ``Re -> 0`` gives the quiescent-sphere value 2."""
    return 2.0 + 0.6 * math.sqrt(reynolds) * prandtl ** (1.0 / 3.0)


# --------------------------------------------------------------------- registry
_ANCHORS = {
    "sphere_center_theta_Fo0p2": lambda: exact_theta_center(0.2),
    "sphere_energy_fraction_Fo0p2": lambda: exact_energy_fraction(0.2),
    # Lumped capacitance of a sphere: theta = exp(-Bi Fo * A R / V) = exp(-3 Bi Fo),
    # because the volume-to-surface ratio of a sphere is R/3.
    "lumped_theta_Bi0p01_Fo1p0": lambda: math.exp(-3.0 * 0.01 * 1.0),
    "nu_quiescent_sphere": lambda: ranz_marshall_nusselt(0.0, 0.71),
    "ranz_marshall_nu_Re20_Pr0p71": lambda: ranz_marshall_nusselt(20.0, 0.71),
    "free_fall_z_0p5s": lambda: 0.5 * GRAVITY_M_S2 * 0.5**2,
    "restitution_ratio_e0p5": lambda: 0.5,
    "restitution_ratio_e1p0": lambda: 1.0,
    "stokes_vt_d10um": lambda: stokes_terminal_velocity(10.0e-6),
    "terminal_v_d0p2mm": lambda: schiller_naumann_terminal_velocity(0.2e-3),
    "ergun_dp_per_m_eps0p4_d1mm_u0p01": lambda: ergun_pressure_gradient(0.4, 1.0e-3, 0.01),
    "wen_yu_umf_eps0p4_d0p5mm": lambda: wen_yu_minimum_fluidization_velocity(0.4, 0.5e-3),
}


def evaluate(name: str) -> float:
    """Recompute the anchor ``name``; an unknown name fails loudly (R16)."""
    try:
        return float(_ANCHORS[name]())
    except KeyError:
        known = ", ".join(sorted(_ANCHORS))
        raise ValueError(f"unknown anchor {name!r}; known anchors: {known}") from None
