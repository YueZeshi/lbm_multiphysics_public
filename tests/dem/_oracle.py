"""Analytic oracles for the DEM validation benchmarks.

Role:
    Reference physics for the granular gates, written with numpy only and
    without importing ``DEM`` so that an implementation bug cannot leak
    into its own oracle. All quantities are SI: m, s, kg, N, Pa, rad.
Callers:
    tests/dem/_metrics.py, tests/dem/_gates.py,
    tests/dem/test_dem_oracle_selftest.py
"""

import numpy as np

# Standard gravity [m/s^2], CODATA / SI definition. Reference value only; every
# gate passes its own gravity vector so a case can run at another g.
G_STANDARD = 9.81


def freefall(x0, v0, g, t):
    """Constant-acceleration trajectory: returns ``(x, v)`` after ``t`` seconds.

    Exact for velocity Verlet (the position update is algebraically the Taylor
    series of a constant acceleration), and the reference the semi-implicit
    Euler error ``0.5*g*dt*t`` is measured against.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    t = float(t)
    return x0 + v0 * t + 0.5 * g * t * t, v0 + g * t


def effective_mass(m1, m2):
    """Reduced mass ``m1*m2/(m1+m2)`` [kg] of a two-body contact."""
    m1 = float(m1)
    m2 = float(m2)
    if m1 <= 0.0 or m2 <= 0.0:
        raise ValueError(f"masses must be positive, got {m1!r}, {m2!r}")
    return m1 * m2 / (m1 + m2)


def contact_time(k_normal, m_eff):
    """Half-period ``pi*sqrt(m_eff/k_n)`` [s] of an undamped linear spring.

    With a dashpot the measured contact is slightly shorter; the value is used
    only to size the observation window, never as a pass criterion.
    """
    k_normal = float(k_normal)
    m_eff = float(m_eff)
    if k_normal <= 0.0 or m_eff <= 0.0:
        raise ValueError(f"k and m_eff must be positive, got {k_normal!r}, {m_eff!r}")
    return np.pi * np.sqrt(m_eff / k_normal)


def restitution_pair(v1, v2, m1, m2, e):
    """Post-impact normal velocities of a two-body impact with restitution ``e``.

    Momentum ``m1*v1 + m2*v2`` is conserved identically; the normal relative
    velocity is reversed and scaled by ``e``. ``e == 0`` gives the common
    velocity, ``e == 1`` the elastic exchange (for equal masses).
    """
    m1 = float(m1)
    m2 = float(m2)
    e = float(e)
    if m1 <= 0.0 or m2 <= 0.0:
        raise ValueError(f"masses must be positive, got {m1!r}, {m2!r}")
    if not 0.0 <= e <= 1.0:
        raise ValueError(f"restitution must lie in [0, 1], got {e!r}")
    v_cm = (m1 * float(v1) + m2 * float(v2)) / (m1 + m2)
    v_rel = float(v1) - float(v2)
    return (
        v_cm - m2 / (m1 + m2) * e * v_rel,
        v_cm + m1 / (m1 + m2) * e * v_rel,
    )


def restitution_coefficient(v1_pre, v2_pre, v1_post, v2_post):
    """Measured ``e = (v2' - v1') / (v1 - v2)`` along the contact normal.

    The caller projects both states on the unit normal, so ``v1_pre > v2_pre``
    for a closing pair and the result is positive.
    """
    denom = float(v1_pre) - float(v2_pre)
    if abs(denom) < 1e-15:
        raise ValueError("resting pair: relative normal velocity is zero")
    return (float(v2_post) - float(v1_post)) / denom


def kinetic_energy(mass, velocity):
    """Translational kinetic energy ``0.5*m*|v|^2`` [J] (``mass`` may be scalar)."""
    v = np.asarray(velocity, dtype=np.float64)
    return 0.5 * float(mass) * float(np.sum(v * v))


def particle_mass(ndim, radius, density):
    """Mass of one sphere (3D) or of one disk of unit depth (2D), in kg.

    Same convention as ``DEMSystem.add_particles``: 2D is ``rho*pi*r^2`` (unit
    depth), 3D is ``rho*4/3*pi*r^3``. Gates must use the real mass -- a contact
    period evaluated with an O(1) placeholder mass is wrong by
    ``sqrt(m_real/m_placeholder)`` and turns a tolerance into noise.
    """
    return float(density) * float(solid_measure(np.array([radius]), ndim))


def solid_measure(radii, ndim):
    """Total solid measure of ``N`` spheres/disks: area (2D) or volume (3D).

    The 2D value is the projected disk area per unit depth, the convention the
    2D LBM cell books use (``cell_volume = dx*dx`` in ``src/LBM/DPM/_base.py``).
    """
    radii = np.asarray(radii, dtype=np.float64)
    if ndim == 2:
        return float(np.sum(np.pi * radii * radii))
    if ndim == 3:
        return float(np.sum(4.0 / 3.0 * np.pi * radii ** 3))
    raise ValueError(f"ndim must be 2 or 3, got {ndim!r}")


def bed_top(centers, radii, fraction=0.03, axis=-1):
    """Robust free-surface position [m] of a settled bed.

    Averages the highest ``fraction`` of ``center + radius`` along the gravity
    axis instead of taking the single tallest particle, which would jitter by
    one radius. The estimator sits about half a radius below the true surface, a
    bias common to every run, so packing trends across friction are unaffected.
    """
    centers = np.asarray(centers, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64).reshape(-1)
    if centers.ndim == 1:
        centers = centers.reshape(-1, 1)
    if centers.shape[0] != radii.size:
        raise ValueError(f"centers {centers.shape} and radii {radii.shape} disagree on N")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"fraction must lie in (0, 1], got {fraction!r}")
    heights = np.sort(centers[:, axis] + radii)
    if heights.size == 0:
        raise ValueError("empty bed")
    k = max(1, int(np.ceil(heights.size * float(fraction))))
    return float(np.mean(heights[-k:]))


def bed_porosity(radii, ndim, base, height):
    """Void fraction of a bed slab: ``1 - V_solid / (base * height)``.

    ``base`` is the container width [m] for 2D and the floor area [m^2] for 3D,
    matched to :func:`solid_measure`. Returns ``(epsilon, phi_solid, solid)``.
    """
    base = float(base)
    height = float(height)
    if base <= 0.0 or height <= 0.0:
        raise ValueError(f"base and height must be positive, got {base!r}, {height!r}")
    solid = solid_measure(radii, ndim)
    bed = base * height
    if solid >= bed:
        raise ValueError(f"solid measure {solid!r} does not fit in bed measure {bed!r}")
    phi = solid / bed
    return 1.0 - phi, phi, solid


def stokes_drag_sphere(mu, radius, speed):
    """Stokes drag ``6*pi*mu*R*U`` [N] on a sphere (reporting scale only)."""
    return float(6.0 * np.pi * float(mu) * float(radius) * float(speed))


def rolling_spin_decay(ndim, omega0, mu_r, g, radius, t):
    """Spin decay of an isolated rolling-friction test particle.

    Torque ``mu_r * m * g * R`` against ``I = 0.4*m*R^2`` (solid sphere) or
    ``I = 0.5*m*R^2`` (2D disk) gives ``domega/dt = -2.5*mu_r*g/R`` (3D) and
    ``-2*mu_r*g/R`` (2D), independent of mass. Clipped at zero.

    Not a v1 gate: a pure position-projection wall carries no normal load and
    no tangential/rolling resistance, so this oracle is documented for the v2
    wall-contact benchmark (see ``docs/design/dem-module.md``).
    """
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got {ndim!r}")
    rate = (2.5 if ndim == 3 else 2.0) * float(mu_r) * float(g) / float(radius)
    return max(0.0, float(omega0) - rate * float(t))
