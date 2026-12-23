"""Native implementation of the nonswirling Guo et al. (2009) model.

This is the paper's transformed distribution formulation: g_i = r * f_tilde_i,
with explicit forcing G_i and pure characteristic streaming of g-hat.  It is
kept separate from the provisional ordinary-f plus macroscopic-source model.
"""

from __future__ import annotations

import numpy as np

E9 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
               [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
W9 = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9,
               1 / 36, 1 / 36, 1 / 36, 1 / 36], dtype=float)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=int)
CS2 = 1.0 / 3.0


def equilibrium_g(rho, u, r, rt=CS2):
    r = np.asarray(r, dtype=float)
    rr = r.reshape((-1,) + (1,) * (np.ndim(rho) - 1))
    eu = np.einsum("qa,...a->...q", E9, u)
    uu = np.sum(u * u, axis=-1)
    return rr[..., None] * W9 * (
        rho[..., None] + rho[..., None] * (eu / rt + eu * eu / (2 * rt * rt) - uu[..., None] / (2 * rt))
    )


def paper_acceleration(rho, u, r, acceleration=(0.0, 0.0), tau=1.0, rt=CS2):
    """Eq. (33)-(34), nonswirling case, with vector order (r,x)."""
    acc = np.asarray(acceleration, dtype=float)
    ar, ax = acc[..., 0], acc[..., 1]
    ar = np.broadcast_to(ar, u.shape[:-1])
    ax = np.broadcast_to(ax, u.shape[:-1])
    ur = u[..., 0]
    rr = np.asarray(r, dtype=float)
    if rr.ndim == 0:
        rr = np.full(u.shape[:-1], rr)
    else:
        rr = np.broadcast_to(rr.reshape((-1,) + (1,) * (u.ndim - 2)), u.shape[:-1])
    at_r = ar + rt / rr * (1.0 - 2.0 * tau * ur / rr)
    return np.stack([at_r, ax], axis=-1)


def source_factor(u, r, tau, acceleration=(0.0, 0.0), rt=CS2):
    """Coefficient K in G_i=K_i*g_i, from Eq. (39)."""
    at = paper_acceleration(np.ones(u.shape[:-1]), u, r, acceleration, tau=tau, rt=rt)
    cu = np.einsum("qa,...a->...q", E9, at)
    ua = np.sum(u * at, axis=-1)
    return (cu - ua[..., None]) / rt


def source_factor_axial(u, acceleration=(0.0, 0.0), rt=CS2):
    """Diagnostic source coefficient with only prescribed acceleration."""
    acc = np.asarray(acceleration, dtype=float)
    at = np.zeros_like(u, dtype=float) + acc
    cu = np.einsum("qa,...a->...q", E9, at)
    ua = np.sum(u * at, axis=-1)
    return (cu - ua[..., None]) / rt


def physical_g_from_ghat(ghat, geq, u, r, tau, acceleration=(0.0, 0.0), rt=CS2):
    """Recover g from Eq. (43) for multiplicative G_i=K_i g_i."""
    k = source_factor(u, r, tau, acceleration, rt=rt)
    # ghat = (1 + 1/(2*tau) - K/2) g - geq/(2*tau).
    denom = 1.0 + 0.5 / tau - 0.5 * k
    return (ghat + geq / (2.0 * tau)) / denom



def forcing_g(g, rho, u, r, tau, acceleration=(0.0, 0.0), rt=CS2, geq=None):
    """Eq. (39): equilibrium-weighted source ``G_i=K_i*g_i^(eq)``."""
    source_distribution = g if geq is None else geq
    return source_factor(u, r, tau, acceleration, rt=rt) * source_distribution


def axis_ghost(post):
    """Eq. (53) mapping for native ``E9=(r,x)`` ordering."""
    ghost = np.zeros_like(post)
    ghost[..., 1] = post[..., 3]
    ghost[..., 5] = post[..., 7]
    ghost[..., 8] = post[..., 6]
    return ghost


def equilibrium_local_g(rho, u, r, rt=CS2):
    """Eq. (38a) evaluated at one physical node radius."""
    rho = np.asarray(rho)
    u = np.asarray(u)
    eu = np.einsum("qa,...a->...q", E9, u)
    uu = np.sum(u * u, axis=-1)
    return np.asarray(r) * W9 * (rho[..., None] + rho[..., None] * (
        eu / rt + eu * eu / (2 * rt * rt) - uu[..., None] / (2 * rt)))


def nees_wall_post_regularized(hat1, hat2, rho1, rho2, u1, u2, rho_w, wall_u,
                               source, omega, delta, r1, r2, rw, rt=CS2):
    """Eq.(48) with a second-order tensor-regularized hatted NEQ diagnostic."""
    eq1 = equilibrium_local_g(rho1, u1, r1, rt=rt)
    eq2 = equilibrium_local_g(rho2, u2, r2, rt=rt)
    neq1 = hat1 - eq1
    neq2 = hat2 - eq2
    neq1 = neq1 / np.asarray(r1)
    neq2 = neq2 / np.asarray(r2)
    neq = delta * neq1 + (1.0 - delta) * neq2 if delta < 0.75 else neq1
    pi = np.einsum("qa,qb,...q->...ab", E9, E9, neq)
    ident = np.eye(2)
    qhermite = np.einsum("qa,qb->qab", E9, E9) - rt * ident[None, :, :]
    reg = np.asarray(rw) * (W9[None, :] / (2.0 * rt * rt)) * np.einsum("qac,...ac->...q", qhermite, pi)
    eqw = equilibrium_local_g(rho_w, wall_u, rw, rt=rt)
    return eqw + (1.0 - omega) * reg + (1.0 - omega / 2.0) * np.asarray(source)


def nees_wall_ghost(post1, post2, rho1, u1, rho2, u2, rho_w, u_w, source, omega,
                    delta, r1, r2, r_wall, rt=CS2):
    """Eq. (48)-(50) ghost-wall reconstruction for one boundary layer."""
    eq1 = equilibrium_local_g(rho1, u1, r1, rt=rt)
    eq2 = equilibrium_local_g(rho2, u2, r2, rt=rt)
    eqw = equilibrium_local_g(rho_w, u_w, r_wall, rt=rt)
    neq1 = post1 - eq1
    neq2 = post2 - eq2
    neqw = delta * neq1 + (1.0 - delta) * neq2 if delta < 0.75 else neq1
    return eqw + (1.0 - omega) * neqw + (1.0 - omega / 2.0) * source


def wall_velocity_eq49(uw, u1, u2, delta):
    if delta < 0.75:
        return ((3.0 - delta) * uw + (delta * delta - 1.0) * u1
                - (1.0 - delta) ** 2 * u2) / (1.0 + delta)
    return (uw + (delta - 1.0) * u1) / delta


def nees_wall_post_consistent(hat1, hat2, rho1, rho2, u1, u2, rho_w, uw,
                              omega, delta, r1, r2, rw, tau, acceleration=(0.0, 0.0),
                              rt=CS2):
    """Eq. (48) with Eq. (39) source evaluated from the physical wall g.

    Eq. (39) is multiplicative in g, so using ``K*g_eq`` at the wall is only
    an approximation.  Solve the scalar trapezoidal transform together with
    Eq. (48) for each population before constructing the ghost postcollision
    value.
    """
    wall_u = wall_velocity_eq49(np.asarray(uw), np.asarray(u1), np.asarray(u2), delta)
    eq1 = equilibrium_local_g(rho1, u1, r1, rt=rt)
    eq2 = equilibrium_local_g(rho2, u2, r2, rt=rt)
    eqw = equilibrium_local_g(rho_w, wall_u, rw, rt=rt)
    neq1 = hat1 - eq1
    neq2 = hat2 - eq2
    neqw = delta * neq1 + (1.0 - delta) * neq2 if delta < 0.75 else neq1
    base = eqw + (1.0 - omega) * neqw
    k = source_factor(wall_u, rw, tau, acceleration, rt=rt)
    denom_hat = 1.0 + 0.5 / tau - 0.5 * k
    alpha = 1.0 - omega / 2.0
    wall_hat = eqw + neqw
    gwall = (wall_hat + eqw / (2.0 * tau)) / denom_hat
    return base + alpha * k * gwall


def nees_wall_post_from_collided(post1, post2, rho1, rho2, u1, u2, rho_w, uw,
                                  delta, r1, r2, rw, rt=CS2,
                                  wall_neq_projection="none", source=None):
    """Eq.(48) diagnostic using collided hatted populations directly.

    ``post1/post2`` already contain BGK and source contributions, so this
    variant does not apply a second relaxation factor. ``source`` is optional
    only for comparing source bookkeeping conventions.
    """
    wall_u = wall_velocity_eq49(np.asarray(uw), np.asarray(u1), np.asarray(u2), delta)
    eq1 = equilibrium_local_g(rho1, u1, r1, rt=rt)
    eq2 = equilibrium_local_g(rho2, u2, r2, rt=rt)
    neq1 = post1 - eq1
    neq2 = post2 - eq2
    neq_wall = delta * neq1 + (1.0 - delta) * neq2 if delta < 0.75 else neq1
    if wall_neq_projection == "zero":
        neq_wall = 0.0 * neq_wall
    eqw = equilibrium_local_g(rho_w, wall_u, rw, rt=rt)
    source = np.zeros_like(eqw) if source is None else np.asarray(source)
    return eqw + neq_wall + source


def _wall_neq_from_hats(hat1, hat2, rho1, rho2, u1, u2, r1, r2, delta, rt,
                         transport="g", rw=None):
    eq1 = equilibrium_local_g(rho1, u1, r1, rt=rt)
    eq2 = equilibrium_local_g(rho2, u2, r2, rt=rt)
    neq1 = hat1 - eq1
    neq2 = hat2 - eq2
    if transport == "f":
        # Convert each node to f-units before interpolation, then restore rw.
        neq1 = neq1 / np.asarray(r1)
        neq2 = neq2 / np.asarray(r2)
    neqw = delta * neq1 + (1.0 - delta) * neq2 if delta < 0.75 else neq1
    if transport == "f":
        neqw = neqw * np.asarray(rw)
    return neqw


def nees_wall_post(hat1, hat2, rho1, rho2, u1, u2, rho_w, wall_u, source,
                   omega, delta, r1, r2, rw, rt=CS2, wall_neq_normalization="g",
                   wall_neq_radius_correction=False, wall_neq_projection="none"):
    """Eq.(48)-(50); ``wall_u`` is the resolved wall velocity."""
    wall_u = np.asarray(wall_u)
    neq_wall = _wall_neq_from_hats(
        hat1, hat2, rho1, rho2, u1, u2, r1, r2, delta, rt,
        transport="f" if wall_neq_normalization == "f" else "g", rw=rw)
    if wall_neq_radius_correction:
        neq_wall = neq_wall * (rw / np.asarray(r1))
    eqw = equilibrium_local_g(rho_w, wall_u, rw, rt=rt)
    if wall_neq_projection == "zero":
        neq_wall = 0.0 * neq_wall
    elif wall_neq_projection == "half-range-mass":
        incoming = np.array([3, 7, 6])
        neq_wall[..., incoming] -= neq_wall[..., incoming].sum(axis=-1, keepdims=True) / 3.0
    source = np.asarray(source)
    if source.shape != eqw.shape:
        raise ValueError("wall source must have the full D2Q9 wall shape")
    return eqw + (1.0 - omega) * neq_wall + (1.0 - omega / 2.0) * source


def project_incoming_source(source, incoming=(3, 7, 6)):
    """Remove incoming half-range mass (and hence radial momentum) only."""
    result = np.zeros_like(source)
    idx = np.asarray(incoming, dtype=int)
    values = np.asarray(source)[..., idx]
    result[..., idx] = values - values.sum(axis=-1, keepdims=True) / len(idx)
    return result


def constrain_incoming_wall(tentative, outgoing, incoming=(3, 7, 6), outward=(1, 5, 8)):
    """Minimum-L2 correction enforcing mass/radial flux and no-slip axial momentum."""
    result = np.array(tentative, copy=True)
    h = result[..., list(incoming)]
    o = np.asarray(outgoing)[..., list(outward)]
    rm = o.sum(axis=-1) - h.sum(axis=-1)
    target_axial = o[..., 2] - o[..., 1]
    ra = target_axial - (h[..., 2] - h[..., 1])
    h[..., 0] += rm / 3.0
    h[..., 1] += rm / 3.0 - ra / 2.0
    h[..., 2] += rm / 3.0 + ra / 2.0
    result[..., list(incoming)] = h
    return result


def wall_normal_flux_correction(wall_ghost, post, incoming=(3, 7, 6), outward=(1, 5, 8)):
    """Correct incoming ghost mass so the first fluid line has zero radial flux."""
    incoming = np.asarray(incoming, dtype=int)
    outward = np.asarray(outward, dtype=int)
    flux = np.sum(E9[incoming, 0] * wall_ghost[..., incoming], axis=-1)
    flux += np.sum(E9[outward, 0] * post[..., outward], axis=-1)
    correction = flux / len(incoming)
    corrected = np.array(wall_ghost, copy=True)
    corrected[..., incoming] += correction[..., None]
    return corrected


def wall_ghost_from_linkwise_bounce(post, wall_eq, wall_source, incoming=(3, 7, 6), outward=(1, 5, 8)):
    """Diagnostic linkwise halfway closure: bounce outgoing plus wall correction."""
    result = np.array(wall_eq, copy=True)
    result[..., incoming] = post[..., outward]
    result[..., incoming] += (1.0 - 0.5 / (0.75 + 0.5)) * wall_source[..., incoming]
    return result


def wall_source_from_ghost_hat(wall_hat, wall_eq, wall_u, rw, tau, acceleration=(0.0, 0.0), rt=CS2,
                                source_radius=None):
    """Evaluate Eq.(39) from reconstructed pre-collision wall ``ghat``."""
    radius = rw if source_radius is None else source_radius
    k = source_factor(wall_u, radius, tau, acceleration, rt=rt)
    denom = 1.0 + 0.5 / tau - 0.5 * k
    wall_g = (wall_hat + wall_eq / (2.0 * tau)) / denom
    return k * wall_g


def initialize(nr, nz, rho=1.0, u=None, tau=1.0, acceleration=(0.0, 0.0)):
    r = np.arange(nr, dtype=float) + 0.5
    rho_a = np.full((nr, nz), rho, dtype=float)
    if u is None:
        u = np.zeros((nr, nz, 2), dtype=float)
    g = equilibrium_g(rho_a, u, r)
    # Eq. (43): ghat = g - 0.5*(Omega + G), with Omega=0 initially.
    ghat = g - 0.5 * forcing_g(g, rho_a, u, r, tau, acceleration)
    return r, ghat


def macro_ghat(ghat, r, tau, acceleration=(0.0, 0.0), rt=CS2):
    """Eq. (46), nonswirling g equation, vector order (r,x)."""
    rho = np.sum(ghat, axis=-1) / r[:, None]
    mom = np.einsum("qa,...q->...a", E9, ghat) / r[:, None, None]
    acc = np.broadcast_to(acceleration, rho.shape + (2,))
    # Eq. (46), with dt=1 and u_theta=0:
    # rho*u_alpha = r/(r+tau*RT*delta_alpha,r) *
    # [sum(c_alpha*g_hat)/r + 0.5*rho*a_alpha
    #  + 0.5*rho*RT*delta_alpha,r].
    ur = (mom[..., 0] / rho + 0.5 * acc[..., 0] + 0.5 * rt / r[:, None]) * r[:, None] / (r[:, None] + tau * rt)
    ux = mom[..., 1] / rho + 0.5 * acc[..., 1]
    u = np.stack([ur, ux], axis=-1)
    return rho, u


def step(ghat, r, tau, acceleration=(0.0, 0.0), periodic_z=True,
         rt=CS2, wall_nees=False, wall_velocity=(0.0, 0.0), wall_radius=None,
         wall_source_enabled=True, wall_neq_enabled=True, wall_source_model="full",
         wall_neq_factor=1.0, wall_neq_normalization="g", wall_velocity_extrapolate=True,
         wall_source_links="full", wall_stream_mode="ghost", wall_neq_radius_correction=False,
         wall_source_scale=1.0, wall_source_direction="same", wall_source_mode="full",
         wall_source_projection="none", wall_source_projection_axis="mass", wall_source_approximation=True,
         wall_neq_projection="none", wall_density_mode="rho1", wall_exact_source=True,
         wall_neq_transport="interpolate", wall_ghost_radius_mode="ghost", wall_ghost_source_mode="direct", wall_neq_layer="ghat", wall_source_radius_mode="ghost", wall_source_projection_model="mean", wall_neq_reconstruction="paper", wall_stream_axial_shift=False, wall_delta=0.5, wall_destination_normalize=False, wall_split_radius=False, wall_neq_regularized=False, wall_hybrid_bounce=False, wall_constrained=False, wall_mass_projection=False):
    """One explicit Eq. (44) step with optional Eq. (48)-(50) outer wall."""
    rho, u = macro_ghat(ghat, r, tau, acceleration, rt=rt)
    geq = equilibrium_g(rho, u, r, rt=rt)
    # Eq. (39) uses physical g; recover it by the scalar multiplicative solve.
    g_phys = physical_g_from_ghat(ghat, geq, u, r, tau, acceleration, rt=rt)
    G = forcing_g(g_phys, rho, u, r, tau, acceleration, rt=rt, geq=geq)
    omega = 1.0 / (tau + 0.5)
    post = (1.0 - omega) * ghat + omega * geq + (1.0 - omega / 2.0) * G
    wall_ghost = None
    if wall_nees and r.size >= 2:
        rho1, u1 = rho[-1], u[-1]
        rho2, u2 = rho[-2], u[-2]
        uw = np.broadcast_to(wall_velocity, u1.shape)
        rw = (r[-1] + 1.0 if wall_ghost_radius_mode == "ghost" else r[-1] + 0.5)
        if wall_radius is not None:
            rw = float(wall_radius) + (0.5 if wall_ghost_radius_mode == "ghost" else 0.0)
        wall_u = (wall_velocity_eq49(uw, u1, u2, wall_delta)
                  if wall_velocity_extrapolate else uw)
        rho_w = rho1 if wall_density_mode == "rho1" else (2.0 * rho1 - rho2)
        wall_eq = equilibrium_local_g(rho_w, wall_u, rw, rt=rt)
        if not wall_source_enabled:
            wall_source = 0.0 * wall_eq
        elif wall_source_mode == "axial-only":
            wall_source = source_factor_axial(wall_u, acceleration, rt=rt) * wall_eq
        elif wall_source_links == "incoming":
            wall_source = np.zeros_like(wall_eq)
            full_source = source_factor(wall_u, rw, tau, acceleration, rt=rt) * wall_eq
            wall_source[..., [3, 7, 6]] = full_source[..., [3, 7, 6]]
        else:
            wall_source = source_factor(wall_u, rw, tau, acceleration, rt=rt) * wall_eq
        if wall_source_direction == "opposite":
            wall_source = wall_source[..., OPP]
        if wall_source_enabled and not wall_source_approximation:
            eq1_wall = equilibrium_local_g(rho1, u1, r[-1], rt=rt)
            eq2_wall = equilibrium_local_g(rho2, u2, r[-2], rt=rt)
            neq_wall = 0.5 * (ghat[-1] - eq1_wall) + 0.5 * (ghat[-2] - eq2_wall)
            wall_hat = wall_eq + neq_wall
            source_radius = (r[-1] + 0.5 if wall_source_radius_mode == "physical" else rw)
            wall_source = wall_source_from_ghost_hat(
                wall_hat, wall_eq, wall_u, rw, tau, acceleration, rt=rt,
                source_radius=source_radius)
        wall_source = wall_source * wall_source_scale
        if wall_source_model == "incoming":
            wall_source[..., [0, 1, 2, 4, 5, 8]] = 0.0
        if wall_source_projection_model == "flux":
            wall_source = project_incoming_source(wall_source)
        if wall_source_projection == "half-range-mass":
            if wall_source_projection_model == "mean":
                wall_source = project_incoming_source(wall_source)
            elif wall_source_projection_model == "zero":
                wall_source[..., [3, 7, 6]] = 0.0
        if wall_neq_reconstruction == "equilibrium":
            wall_neq_projection = "zero"
        if wall_neq_transport == "none":
            wall_neq_projection = "zero"
        if wall_neq_regularized:
            wall_ghost = nees_wall_post_regularized(
                ghat[-1], ghat[-2], rho1, rho2, u1, u2, rho_w, wall_u,
                wall_source, omega, wall_delta, r[-1], r[-2], rw, rt=rt)
        elif wall_neq_layer == "post":
            wall_ghost = nees_wall_post_from_collided(
                post[-1], post[-2], rho1, rho2, u1, u2, rho_w, wall_u,
                wall_delta, r[-1], r[-2], rw, rt=rt,
                wall_neq_projection=wall_neq_projection, source=wall_source)
        else:
            wall_ghost = nees_wall_post(
                ghat[-1], ghat[-2], rho1, rho2, u1, u2, rho_w, wall_u,
                wall_source, omega, wall_delta, r[-1], r[-2], rw, rt=rt,
                wall_neq_radius_correction=wall_neq_radius_correction,
                wall_neq_projection=wall_neq_projection)
        if not wall_neq_enabled:
            wall_ghost = wall_eq + (1.0 - omega / 2.0) * wall_source
        if wall_neq_factor != 1.0:
            wall_ghost = wall_eq + wall_neq_factor * (wall_ghost - wall_eq)
        if wall_constrained:
            wall_ghost = constrain_incoming_wall(wall_ghost, post[-1])
        if wall_mass_projection:
            # Reflection constraint ( kernel ``set_wall_mass_
            # projection``): scale the three incoming ghost stamps so their
            # H-sum equals the wall cell's own outward post-collision trio
            # — the population the halfway reflection physically replaces.
            # The NEES stamp's H-sum equals that only on the linear rest
            # profile; under any drive the mismatch drains the domain
            # H-total linearly.  Kernel parity: m_out from the SAME
            # collision ingredients as the interior formula (here ``post``
            # is exactly that collided state).
            m_out = post[-1][..., [1, 5, 8]].sum(axis=-1)
            m_in = wall_ghost[..., [3, 7, 6]].sum(axis=-1)
            safe = np.abs(m_in) > 1.0e-12
            scale = np.where(safe, m_out / np.where(safe, m_in, 1.0), 1.0)
            wall_ghost = np.array(wall_ghost, copy=True)
            wall_ghost[..., [3, 7, 6]] *= scale[..., None]
        if wall_neq_reconstruction == "flux":
            wall_ghost = wall_normal_flux_correction(wall_ghost, post[-1])
    out = np.zeros_like(ghat)
    for q, (dr, dz) in enumerate(E9.astype(int)):
        for i in range(r.size):
            ii = i + dr
            jj = (np.arange(ghat.shape[1]) + dz) % ghat.shape[1] if periodic_z else np.clip(np.arange(ghat.shape[1]) + dz, 0, ghat.shape[1] - 1)
            if ii < 0:
                if q in (3, 6, 7):
                    out[0, jj, {3: 1, 6: 5, 7: 8}[q]] += post[0, :, q]
            elif ii >= r.size:
                if wall_ghost is not None and i == r.size - 1 and dr > 0:
                    qi = OPP[q]
                    if wall_stream_mode == "bounce":
                        out[-1, jj, qi] += post[i, :, q]
                    else:
                        jwall = np.arange(ghat.shape[1]) + (dz if wall_stream_axial_shift else 0)
                        jwall %= ghat.shape[1]
                        wall_value = wall_ghost[:, qi]
                        if wall_hybrid_bounce:
                            wall_value = post[-1, :, q] + (r[-1] / rw) * (wall_value - wall_eq[:, qi])
                        elif wall_destination_normalize:
                            if wall_split_radius:
                                wall_value = equilibrium_local_g(rho_w, wall_u, r[-1], rt=rt)[:, qi] + (r[-1] / rw) * (wall_value - wall_eq[:, qi])
                            else:
                                wall_value = (r[-1] / rw) * wall_value
                        out[-1, jwall, qi] = wall_value
                elif wall_ghost is None or i != r.size - 1 or dr <= 0:
                    out[-1, jj, OPP[q]] += post[i, :, q]
            else:
                out[ii, jj, q] += post[i, :, q]
    return out
