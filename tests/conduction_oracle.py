"""Shared analytic oracle for the slab-transient conduction gates.

One copy on purpose.  This repository has already been burned by a criterion
existing as two transcriptions that drift apart (AGENTS A38: the te-anchor
loop was copied into a second script, the copy was wrong, and it survived
because its symmetric point p = 50 is invariant under the error).  The Fourier
sine series below is the reference both the ax gate
(``tests/axisym/test_ax_conduction_analytic.py``) and the 3D gate
(``tests/core/test_lbm3d_conduction_analytic.py``) are judged against, so it
lives here and each gate imports it.

Problem: a slab of thickness ``L``, initially at ``T_I``, whose ``z = 0`` face
is suddenly held at ``T_1`` while ``z = L`` is insulated.  In the reduced
temperature ``theta = (T - T_1) / (T_I - T_1)`` the solution is

    theta(z/L, Fo) = sum_k (4 / (m pi)) sin(m pi z / 2L) exp(-m^2 pi^2 Fo / 4),
                     m = 2k + 1,  Fo = alpha t / L^2

which is ``series_slab`` below (the odd-m substitution folds the quarter-range
expansion into ``lam = m pi / 2``).

Sampling convention shared by both gates: cell centres at ``(i + 0.5) / L``,
the first few centres excluded (``z/L > 0.04``) because the Dirichlet step is
a discontinuity the one-step-diffusion stencil cannot represent, and the RMS
taken over the remaining profile.  Keep both gates on the same protocol or the
numbers are not comparable — see the ax gate's comment on the ax
production-diffusivity legs, where the *same* diffusivity reads 0.025 under
this file's geometry and 0.060 under a trajectory-sampled one.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "series_slab", "profile_coordinates", "reduced_temperature", "rms_error",
    "series_sphere_dirichlet", "series_sphere_centre", "sphere_conduction_rms",
    "series_cylinder_dirichlet", "series_cylinder_centre", "cylinder_conduction_rms",
    "solve_radial_conduction_fd",
    "surface_to_volume_ratio", "lumped_radiation_coeff", "radiative_lumped_temperature",
    "solve_radial_conduction_radiation_fd",
]


def series_slab(z_over_L, fo, n=200):
    """theta(z/L, Fo) for the step-Dirichlet / insulated-back slab."""
    th = np.zeros_like(z_over_L, dtype=float)
    for k in range(n):
        m = 2 * k + 1
        lam = m * math.pi / 2.0
        th += (4.0 / (m * math.pi)) * np.sin(lam * z_over_L) * math.exp(-lam * lam * fo)
    return th


def profile_coordinates(nz: int, L: int) -> np.ndarray:
    """z/L at cell centres, the shared sampling grid."""
    return (np.arange(nz, dtype=float) + 0.5) / L


def reduced_temperature(profile, s_face: float, s_initial: float) -> np.ndarray:
    """Map a normalized-state profile onto theta, the oracle's own scale."""
    return (profile - s_face) / (s_initial - s_face)


def rms_error(profile, z_over_L, fo, mask_above: float = 0.04) -> float:
    """RMS of (profile - oracle) over the cells the stencil can represent."""
    ref = series_slab(z_over_L, fo)
    keep = z_over_L > mask_above
    return float(np.sqrt(((profile[keep] - ref[keep]) ** 2).mean()))


# ---------------------------------------------------------------------------
# Sphere / cylinder transient conduction — Carslaw & Jaeger 1D theory
# ---------------------------------------------------------------------------
# These are the "1D theoretical solutions" for a *particle* (sphere) or an
# *infinite cylinder* suddenly exposed to a bath at T_1 (surface held at T_1,
# Bi -> infinity) starting from a uniform interior T_I.  In reduced temperature
# theta = (T - T_1) / (T_I - T_1) the sphere series is
#
#     theta(r, t) = 2R / (pi r) *
#         sum_{m=1}^oo  (-1)^{m+1} / m * sin(m pi r / R) * exp(-m^2 pi^2 Fo),
#         Fo = alpha t / R^2,
#
# and at the centre (r -> 0) the 2R/(pi r) * sin(m pi r / R) factor tends to
# 2m, so theta(0, t) = 2 * sum_{m=1}^oo (-1)^{m+1} exp(-m^2 pi^2 Fo).
#
# The cylinder series uses Bessel zeros (see solve_radial_conduction_fd, which
# is the ground-truth cross-check rather than a closed form).
#
# Sampling protocol (shared with the slab gate): report RMS over r/R in
# (mask_above, 1.0); the r/R -> 0 neighbourhood is excluded because the one-step
# stencil cannot represent the curvature singularity cleanly.

def series_sphere_dirichlet(r_over_R, fo, n: int = 600):
    """theta(r/R, Fo) for a sphere with its surface suddenly held at T_1.

    Bi -> infinity (fixed surface temperature).  Vectorised over ``r_over_R``.
    """
    r = np.asarray(r_over_R, dtype=float)
    m = np.arange(1, n + 1)
    signs = ((-1.0) ** (m + 1)) / m
    expo = np.exp(-(m * math.pi) ** 2 * fo)  # (n,)
    coef = signs * expo  # (n,)
    # factor = 2/(pi * x) * sin(m*pi*x); limit at x->0 is 2m
    x = r[..., None]  # (...,1)
    sin_mx = np.sin(m * math.pi * x)  # (...,n)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(x > 1e-9, 2.0 / (math.pi * x) * sin_mx, 2.0 * m)
    series = np.sum(coef[None, :] * factor, axis=-1)  # (...,)
    return series


def solve_radial_conduction_fd(
    R_cells: int,
    d_lu: float,
    fo: float,
    bi: float = float("inf"),
    geom: str = "sphere",
    n_out: int | None = None,
):
    """Explicit 1D radial-conduction solver — ground truth for the series.

    Reduced temperature theta = (T - T_1) / (T_I - T_1); bath T_1 = 0, initial
    T_I = 1.  ``bi`` is the Biot number (h R / k); ``bi = inf`` pins the
    surface at theta = 0 (Dirichlet).  Returns ``(r_over_R, theta)`` sampled at
    the interior cell centres.  Used to (a) self-test ``series_sphere_dirichlet``
    and (b) supply the oracle for the convective / radiative (finite-Bi) case,
    where the closed-form coefficient is error-prone.

    Lattice semantics: dx = dt = 1, so the per-step update is
    dT = (a_out*f_out + a_in*f_in) / a_c  with the Fourier flux
    f = alpha*(T_nb - T)  and  alpha = d_lu.  Fo = alpha*t/R^2 with
    t = nsteps (dt = 1) and R = n (dr = 1)  ->  nsteps = Fo * n^2 / d_lu.
    """
    if geom not in ("sphere", "cylinder"):
        raise ValueError(f"geom must be sphere|cylinder, got {geom!r}")
    n = int(R_cells)
    area_exp = 2.0 if geom == "sphere" else 1.0  # r^2 (sphere) or r (cylinder)
    r_c = np.arange(n, dtype=float) + 0.5
    r_in = np.arange(n, dtype=float)            # inner face radius (0 at centre)
    r_out = np.arange(n, dtype=float) + 1.0     # outer face radius
    a_c = r_c ** area_exp
    a_in = r_in ** area_exp
    a_out = r_out ** area_exp
    nsteps = max(1, int(round(fo * n * n / d_lu)))
    T = np.ones(n, dtype=float)  # theta = 1 everywhere initially
    bi_lat = 0.0 if bi == float("inf") else bi
    for _ in range(nsteps):
        T_inner = np.empty(n, dtype=float)
        T_inner[1:] = T[:-1]
        T_inner[0] = 0.0  # no inner face at the centre -> zero inward flux
        if bi == float("inf"):
            T_outer = np.empty(n, dtype=float)
            T_outer[:-1] = T[1:]
            T_outer[-1] = 0.0  # Dirichlet ghost = T_1 = 0
        else:
            T_outer = np.empty(n, dtype=float)
            T_outer[:-1] = T[1:]
            # Robin ghost: integrate the surface balance -> T_ghost = T_s/(1+Bi/n)
            T_outer[-1] = T[-1] / (1.0 + bi_lat / n)
        f_in = d_lu * (T_inner - T)
        f_out = d_lu * (T_outer - T)
        # dT = (a_out*f_out + a_in*f_in)/a_c  (dr = 1)
        T = T + (a_out * f_out + a_in * f_in) / a_c
    r_over_R = r_c / n
    if n_out is None:
        return r_over_R, T
    idx = np.linspace(0, n - 1, n_out).astype(int)
    return r_over_R[idx], T[idx]


def sphere_conduction_rms(profile_r_over_R, profile_theta, fo, mask_above: float = 0.04):
    """RMS of (simulated sphere profile - Carslaw-Jaeger Dirichlet series)."""
    ref = series_sphere_dirichlet(profile_r_over_R, fo)
    keep = profile_r_over_R > mask_above
    return float(np.sqrt(((profile_theta[keep] - ref[keep]) ** 2).mean()))


# ---------------------------------------------------------------------------
# Infinite-cylinder transient conduction — Carslaw & Jaeger 1D theory
# ---------------------------------------------------------------------------
# THIS is the 1D radial theory the axisymmetric (cylindrical, r-z) AX conduction
# operator actually solves: a purely radial temperature field T = T(r) in the
# axisymmetric heat equation reduces to the infinite-cylinder problem.  (A
# sphere would require the spherical Laplacian 1/r^2 d/dr(r^2 dT/dr), which is a
# *different* operator — that is ``series_sphere_dirichlet`` above, supplied for
# genuine spherical-symmetry runs, e.g. the 3D radial solver.)
#
# Surface held at T_1 (Bi -> infinity), uniform initial T_I, in reduced
# temperature theta = (T - T_1)/(T_I - T_1):
#
#     theta(r, t) = sum_n  2 J_0(beta_n * r/R) / (beta_n J_1(beta_n))
#                       * exp(-beta_n^2 Fo),
#
# where beta_n are the positive roots of J_0(beta) = 0 and Fo = alpha t / R^2.
# At the centre theta(0, t) = sum_n 2/(beta_n J_1(beta_n)) exp(-beta_n^2 Fo).

def series_cylinder_dirichlet(r_over_R, fo, n: int = 400):
    """theta(r/R, Fo) for an infinite cylinder with its surface at T_1 (Bi->inf).

    Vectorised over ``r_over_R``.  Uses scipy's Bessel zeros/functions; the
    import is lazy so the module still imports where scipy is absent.
    """
    from scipy.special import j0, j1, jn_zeros

    r = np.asarray(r_over_R, dtype=float)
    beta = jn_zeros(0, n)  # roots of J_0(beta) = 0
    j1b = j1(beta)         # J_1(beta_n)
    coef = (2.0 / (beta * j1b)) * np.exp(-(beta ** 2) * fo)  # (n,)
    # J_0(beta_n * r/R) over r; r=0 -> J_0(0)=1 (handled by j0 directly)
    arg = beta[None, :] * r[..., None]      # (..., n)
    series = np.sum(coef[None, :] * j0(arg), axis=-1)  # (...,)
    return series


def series_cylinder_centre(fo: float, n: int = 400) -> float:
    """Reduced centre temperature of the infinite cylinder, theta(0, Fo)."""
    from scipy.special import j1, jn_zeros

    beta = jn_zeros(0, n)
    j1b = j1(beta)
    return float(np.sum(2.0 / (beta * j1b) * np.exp(-(beta ** 2) * fo)))


def cylinder_conduction_rms(profile_r_over_R, profile_theta, fo, mask_above: float = 0.04):
    """RMS of (simulated cylinder profile - Carslaw-Jaeger Dirichlet series)."""
    ref = series_cylinder_dirichlet(profile_r_over_R, fo)
    keep = profile_r_over_R > mask_above
    return float(np.sqrt(((profile_theta[keep] - ref[keep]) ** 2).mean()))


# ---------------------------------------------------------------------------
# Radiation (surface heat-flux boundary) reference tools
# ---------------------------------------------------------------------------
# Surface radiation is, in the solver, a volumetric source on the solid shell
#
#     q_vol = eps * sigma * (S/V) * (T_amb^4 - T^4)
#
# which is just a (temperature-dependent) surface heat-flux boundary: the same
# Stefan-Boltzmann law a body exchanges with its surroundings.  Two independent
# rulers are provided below -- a lumped (uniform-T) ODE and a coupled
# conduction + radiation 1D radial FD -- so a radiation gate can be checked both
# ways.  Both work in PHYSICAL units (T in K, t in s), matching a `units: si`
# config run 1:1.

def surface_to_volume_ratio(geom: str, R: float) -> float:
    """S/V of a body of the given geometry, used by the lumped radiation ODE.

    sphere -> 3/R, infinite cylinder -> 2/R, slab (half-thickness R) -> 1/R.
    """
    return {"sphere": 3.0, "cylinder": 2.0, "slab": 1.0}[geom] / R


def lumped_radiation_coeff(eps: float, sigma: float, sv: float, rho_cp: float) -> float:
    """C = eps*sigma*sv / rho_cp  [1/(K^3 s)] for the lumped ODE."""
    return eps * sigma * sv / rho_cp


def radiative_lumped_temperature(t_grid, T_I: float, T_amb: float, C: float) -> np.ndarray:
    """Lumped (uniform-temperature) radiative cooling/heating temperature.

    Solves dT/dt = -C * (T^4 - T_amb^4)  (C = eps*sigma*sv/rho_cp) by RK4 with
    internal sub-stepping, recording T at each point of ``t_grid`` (t in s, T in
    K).  Ignores internal conduction (valid when Bi_rad = 4*eps*sigma*T^3*R/k << 1,
    i.e. the particle is thermally thin).
    """
    t_grid = np.asarray(t_grid, dtype=float)
    out = np.empty(len(t_grid), dtype=float)
    T = T_I
    t = 0.0
    # characteristic radiation time scale guard so the step is always small
    def rhs(temp: float) -> float:
        return -C * (temp**4 - T_amb**4)

    for k, t_end in enumerate(t_grid):
        span = t_end - t
        dt = min(1e-3 * abs(T_I - T_amb) / max(C * abs(T_I**4 - T_amb**4), 1e-12),
                 1e-3 * (t_grid[-1] - t_grid[0] + 1.0), span / 50.0)
        dt = max(dt, 1e-12)
        nsub = max(1, int(np.ceil(span / dt)))
        h = span / nsub
        for _ in range(nsub):
            k1 = rhs(T)
            k2 = rhs(T + 0.5 * h * k1)
            k3 = rhs(T + 0.5 * h * k2)
            k4 = rhs(T + h * k3)
            T = T + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += h
        out[k] = T
    return out


def solve_radial_conduction_radiation_fd(
    R_m: float,
    alpha_phys: float,
    rho_cp: float,
    eps: float,
    sigma: float,
    T_amb: float,
    T_I: float,
    geom: str = "sphere",
    n_cells: int = 400,
    t_grid=None,
    t_end: float = 1.0,
    n_out_points: int = 200,
):
    """Coupled 1D radial conduction + surface radiation, physical units.

    Solves (in T [K], t [s])

        dT/dt = alpha_phys * Lap(T)               (interior)
        -k dT/dr |_R = eps*sigma*(T(R)^4 - T_amb^4)   (surface, k = rho_cp*alpha_phys)

    by the same conservative finite-volume stencil as ``solve_radial_conduction_fd``
    but in real units, with the radiation entering as a nonlinear Robin boundary
    flux (the surface shell is the only place radiation acts, matching the
    solver's ``surface`` deposition mode).  Returns ``(r_over_R, T_at_t_grid)``
    where ``T_at_t_grid`` is (n_out_points, n_times) and ``t_grid`` is the time
    axis.  Use this to validate a real radiation run including the internal
    conduction limitation (finite Bi_rad).
    """
    if geom not in ("sphere", "cylinder"):
        raise ValueError(f"geom must be sphere|cylinder, got {geom!r}")
    area_exp = 2.0 if geom == "sphere" else 1.0
    n = int(n_cells)
    dr_m = R_m / n
    a_c = (np.arange(n, dtype=float) + 0.5) ** area_exp
    a_in = np.arange(n, dtype=float) ** area_exp
    a_out = (np.arange(n, dtype=float) + 1.0) ** area_exp
    k = rho_cp * alpha_phys
    if t_grid is None:
        t_grid = np.linspace(0.0, t_end, n_out_points)
    else:
        t_grid = np.asarray(t_grid, dtype=float)
    # Conservative explicit stepping.  The stencil coefficient is the *discrete*
    # Fo  dFo = alpha*dt/dr_m^2  (NOT the global Fo = alpha*t/R^2).  We therefore
    # convert each physical-time span into discrete-Fo to advance.  The centre cell
    # has a_out/a_c = 4 for a sphere, so we need 4*dFo <= 1; use dFo = 0.2.
    dFo = 0.2
    T = np.full(n, T_I, dtype=float)
    out_T = np.empty((n, len(t_grid)), dtype=float)
    for kt, t_target in enumerate(t_grid):
        span_t = t_target - (0.0 if kt == 0 else t_grid[kt - 1])
        span_dFo = alpha_phys * span_t / dr_m**2  # discrete Fo to accumulate over this span
        steps = max(1, int(round(span_dFo / dFo)))
        for _ in range(steps):
            T_inner = np.empty(n, dtype=float)
            T_inner[1:] = T[:-1]
            T_inner[0] = T[0]  # axis: no inner flux
            T_outer = np.empty(n, dtype=float)
            T_outer[:-1] = T[1:]
            # radiative conductive flux out of the surface into the ghost shell.
            # Outward radiative flux (leaving the body, + when T>Tamb) is
            #   q_rad = eps*sigma*(T_surf^4 - T_amb^4)
            # matching the solver's surface source eps*sigma*(T_amb^4 - T^4)
            # (which is negative when hot, i.e. it removes energy).  Continuity
            #   -k*(T_ghost - T_surf)/dr_m = q_rad
            #   -> T_ghost = T_surf - q_rad*dr_m/k   (ghost cooler when hot => outflow)
            q_rad = eps * sigma * (T[-1]**4 - T_amb**4)  # W/m^2 (outward, + when hot)
            T_outer[-1] = T[-1] - q_rad * dr_m / k  # ghost temperature for the Robin flux
            T = T + dFo * (a_out * (T_outer - T) + a_in * (T_inner - T)) / a_c
        out_T[:, kt] = T
    r_over_R = (np.arange(n, dtype=float) + 0.5) / n
    return r_over_R, out_T


def series_sphere_centre(fo: float, n: int = 2000) -> float:
    """Reduced centre temperature theta(0, Fo) = 2*sum_{m>=1} (-1)^{m+1} e^{-m^2 pi^2 Fo}.

    The closed-form limit of ``series_sphere_dirichlet`` as r -> 0; used as an
    independent algebraic check on the series.
    """
    m = np.arange(1, n + 1)
    return float(2.0 * np.sum(((-1.0) ** (m + 1)) * np.exp(-(m * math.pi) ** 2 * fo)))



if __name__ == "__main__":
    import sys

    # --- self-test 1: analytic limits of the series ------------------------
    # (a) centre limit theta(0,Fo) = 2*sum (-1)^{m+1} e^{-m^2 pi^2 Fo}
    for fo in (0.05, 0.15, 0.40):
        centre_series = series_sphere_dirichlet(np.array([1e-4]), fo)[0]
        centre_limit = series_sphere_centre(fo)
        d = abs(centre_series - centre_limit)
        print(f"[sphere centre] Fo={fo:.2f}  series={centre_series:.5f}  limit={centre_limit:.5f}  d={d:.2e}")
        assert d < 1e-3, f"centre limit mismatch at Fo={fo}: {d}"
    # (b) surface held at T_1 -> theta(1, Fo) = 0 ; (c) initial -> theta(r,0)=1
    # (Fo=0 needs many terms to beat the Gibbs tail at mid-radius)
    assert abs(series_sphere_dirichlet(np.array([0.5]), 0.0, n=4000)[0] - 1.0) < 1e-3
    surf = series_sphere_dirichlet(np.array([0.999]), 0.20)[0]
    print(f"[sphere surface] Fo=0.20 theta(0.999)={surf:.3e} (expect ~0)")
    assert abs(surf) < 1e-2

    # --- self-test 2: analytic series vs 1D radial FD (cross-check) --------
    R = 400
    d_lu = 0.05
    for fo in (0.05, 0.15, 0.40):
        r, th_fd = solve_radial_conduction_fd(R, d_lu, fo, bi=float("inf"), geom="sphere")
        th_an = series_sphere_dirichlet(r, fo)
        # exclude the very centre (curvature singular stencil) and the surface
        keep = (r > 0.04) & (r < 0.96)
        rms = float(np.sqrt(((th_fd[keep] - th_an[keep]) ** 2).mean()))
        print(f"[sphere Dirichlet] Fo={fo:.2f}  RMS(FD vs series)={rms:.3e}  "
              f"theta_center FD={th_fd[0]:.4f} analytic={th_an[0]:.4f}")
        assert rms < 2e-3, f"sphere series disagrees with FD at Fo={fo}: rms={rms}"

    # --- finite-Bi (convective / linearised-radiative) cross-check ---------
    for bi in (0.5, 2.0, 10.0):
        r, th_fd = solve_radial_conduction_fd(R, d_lu, 0.20, bi=bi, geom="sphere")
        print(f"[sphere Bi={bi}] Fo=0.20  theta_center(FD)={th_fd[0]:.4f}  "
              f"theta_surface(FD)={th_fd[-1]:.4f}")

    # --- cylinder vs sphere at equal Fo (sanity: both decay, sphere faster) -
    r_s, th_s = solve_radial_conduction_fd(R, d_lu, 0.20, bi=float("inf"), geom="sphere")
    r_c, th_c = solve_radial_conduction_fd(R, d_lu, 0.20, bi=float("inf"), geom="cylinder")
    print(f"[geom] Fo=0.20 centre: sphere={th_s[0]:.4f}  cylinder={th_c[0]:.4f} "
          f"(sphere should be cooler)")

    # --- self-test 3: analytic CYLINDER series vs 1D radial FD -------------
    # The cylinder series is the 1D radial theory the AX (cylindrical) conduction
    # operator solves; validate it against the independent FD (geom="cylinder").
    for fo in (0.05, 0.15, 0.40):
        r, th_fd = solve_radial_conduction_fd(R, d_lu, fo, bi=float("inf"), geom="cylinder")
        th_an = series_cylinder_dirichlet(r, fo)
        keep = (r > 0.04) & (r < 0.96)
        rms = float(np.sqrt(((th_fd[keep] - th_an[keep]) ** 2).mean()))
        centre_series = series_cylinder_dirichlet(np.array([1e-4]), fo)[0]
        centre_limit = series_cylinder_centre(fo)
        print(f"[cyl Dirichlet] Fo={fo:.2f}  RMS(FD vs series)={rms:.3e}  "
              f"centre series={centre_series:.4f} limit={centre_limit:.4f}")
        assert rms < 2e-3, f"cylinder series disagrees with FD at Fo={fo}: rms={rms}"
        assert abs(centre_series - centre_limit) < 1e-3

    # --- self-test 4: radiation reference tools ----------------------------
    sigma = 5.670374e-8
    T_I, T_amb = 873.0, 300.0
    eps = 0.9
    R = 0.03
    rho_cp = 9.45e5
    sv = surface_to_volume_ratio("sphere", R)
    C = lumped_radiation_coeff(eps, sigma, sv, rho_cp)
    # (a) lumped ODE small-time slope == analytic -C*(T_I^4 - T_amb^4)
    t_s = np.array([0.0, 0.05])
    Tt = radiative_lumped_temperature(t_s, T_I, T_amb, C)
    slope_num = (Tt[1] - Tt[0]) / 0.05
    slope_an = -C * (T_I**4 - T_amb**4)
    print(f"[rad lumped] slope num={slope_num:.3e} analytic={slope_an:.3e}")
    assert abs(slope_num - slope_an) / abs(slope_an) < 0.02
    # (b) lumped cools monotonically toward T_amb; with C=eps*sigma*sv/rho_cp
    # (~5.4e-12 1/(K^3 s) here) the radiation time scale is ~2200 s, so we must
    # integrate long enough to actually approach ambient (NOT 20 s).
    T_long = radiative_lumped_temperature(np.linspace(0.0, 3000.0, 301), T_I, T_amb, C)
    print(f"[rad lumped] T(3000s)={T_long[-1]:.2f} K (T_amb={T_amb})")
    assert np.all(np.diff(T_long) < 0.0), "lumped temperature must cool monotonically"
    assert T_long[-1] < T_amb + 30.0, "lumped must converge to within 30 K of ambient"
    assert T_long[-1] > T_amb - 30.0, "lumped must not overshoot ambient"
    # (c) coupled FD at very high alpha collapses to the uniform lumped ODE
    #     (Bi_rad = h_rad*R/k -> 0, so internal gradient vanishes)
    r, Tfd = solve_radial_conduction_radiation_fd(
        R, 1e-2, rho_cp, eps, sigma, T_amb, T_I, geom="sphere",
        n_cells=80, t_grid=np.array([1.0]))
    T_lumped = radiative_lumped_temperature(np.array([1.0]), T_I, T_amb, C)[0]
    print(f"[rad coupled->lumped] FD mean={Tfd[:, 0].mean():.2f}  lumped={T_lumped:.2f}")
    assert abs(Tfd[:, 0].mean() - T_lumped) < 2.0
    # (d) coupled FD at modest alpha: surface cooler than centre, heads to T_amb
    r, Tfd2 = solve_radial_conduction_radiation_fd(
        R, 1e-5, rho_cp, eps, sigma, T_amb, T_I, geom="sphere",
        n_cells=80, t_grid=np.array([5.0]))
    centre, surf = Tfd2[0, 0], Tfd2[-1, 0]
    print(f"[rad coupled] t=5s centre={centre:.2f}  surface={surf:.2f}  (surface cooler)")
    assert surf < centre - 1.0
    assert centre < T_I  # net cooling

    print("OK: conduction_oracle self-test passed" if "--quiet" not in sys.argv else "")
