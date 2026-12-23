"""
Collision operators for D2Q5 (scalar), D2Q9 (flow), and SLBM (simplified LBM).

Role:
    Collision / equilibrium library for D2Q5 (scalar), D2Q9 (flow) and
    SLBM, as free @ti.func with explicit parameters (no self) so callers
    outside this package can inline the identical lattice algebra.
Callers:
    Eight LBM2D modules (_bchandler_scalar, _boundary, _chemical, _evolution,
    _flow, _scalarField, _step_sources, _thermal) and, by design, LBM_ax
    (_collision, _flow, _slbm, _step_sources import D2Q9 + D2Q5 kernels
    from here).

Contents: geq5/bgk_collide_D2Q5 (D2Q5), feq9_D2Q9 plus the four MRT D2Q9 kernels
(f32/f64 unified via DTYPE), slbm_collide_mrt (SLBM; its BGK is inlined in
_slbm_flow_point_BGK). MRT matrices are gated by
tests/core/test_mrt_D2Q9_matrix.py and tests/flow/test_mrt_inlined_matrices_3d.py.
"""

import taichi as ti

from ..common._eq import equilibrium_cs3, equilibrium_cs3_eos
from ..util.constant import EPS, INV_POROSITY_MAX
from ..util.flag import FLUID_STATE_EQUATION


@ti.func
def geq5(s: ti.i32, S: ti.f32, u: ti.template(), w5: ti.template(), e5: ti.template()) -> ti.f32:
    """D2Q5 scalar equilibrium (cs²=1/3) — delegates to shared _eq (S as density)."""
    return equilibrium_cs3(s, S, u, w5, e5)




@ti.func
def feq9_D2Q9(
    s: ti.i32,
    rho: ti.f32,
    u: ti.template(),
    w9: ti.template(),
    e9: ti.template(),
    EOS: ti.template(),
) -> ti.f32:
    return equilibrium_cs3_eos(s, rho, u, w9, e9, EOS)




@ti.func
def bgk_collide_D2Q5(
    g_local: ti.template(),
    S_local: ti.f32,
    u: ti.template(),
    tau: ti.f32,
    dS_local: ti.f32,
    w5: ti.template(),
    e5: ti.template(),
) -> ti.template():
    """BGK collision for D2Q5 scalar transport with source term.
    """
    g_out = ti.Vector([0.0] * 5)
    # 不在内核里钳位 ω：τ 下限已由设率处（ScalarField.tau / _init_mrt_rates /
    # porous τ 分支）抬到 TAU_SCALAR_MIN = 1/OMEGA_SCALAR_MAX (1.9996)，故 ω ≤ 1.95
    # 由构造成立。在内核里静默改 ω 会与设率处不一致，且仍保留临界瞬态。
    omega = 1.0 / tau
    uu = u.dot(u)  # hoisted — same for all q
    for q in ti.static(range(5)):
        eu = e5[q].dot(u)  # direction-specific but same for eq + source
        invar = w5[q] * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu)
        geq = invar * S_local
        g_out[q] = g_local[q] - omega * (g_local[q] - geq)
        g_out[q] += invar * dS_local
    return g_out




@ti.func
def mrt_collide_D2Q5(
    g_local: ti.template(),
    S_local: ti.f32,
    u: ti.template(),
    tau: ti.f32,
    dS_local: ti.f32,
    w5: ti.template(),
    e5: ti.template(),
    M5: ti.template(),
    invM5: ti.template(),
    s_mrt: ti.template(),
    local_flux_rate: ti.template(),
) -> ti.template():
    """MRT collision for D2Q5 scalar transport with source term.

    ``local_flux_rate`` (compile-time bool) picks the flux-moment (m1/m2) rate:
    True → this cell's local ``1/tau``, False → the pre-baked ``s_mrt[1..2]``.
    ``s_mrt`` is baked once from the init-time ``_D_phys``, so a state-dependent
    diffusion model (species SCHMIDT via ν(T), thermal PRANDTL / DERIVED) would
    be silently replaced by one init-time number — for Schmidt species the bake
    was ω=0, i.e. flux moments never relaxing. Ghost moments (m3/m4) keep the
    preset rates (including the scalar-TRT Λ override). CONSTANT-model fields
    pass False: their local 1/tau equals the baked value, so archived
    trajectories stay bit-identical.
    """
    uv = u.dot(u)
    m = ti.Vector([0.0] * 5)
    for i in ti.static(range(5)):
        for j in ti.static(range(5)):
            m[i] += M5[i, j] * g_local[j]

    # meq[0]=S, meq[1]=S·ux, meq[2]=S·uy, meq[3]=(5/2)S·uv-(10/9)S (w5-GS energy),
    # meq[4]=(3/2)S·(ux²-uy²) (w5-GS diagonal) — the constants below are those coefs.
    MRT_COEF_ENERGY = 2.5  # = 5/2, from M5 Gram-Schmidt energy basis
    MRT_CONST_ENERGY = 10.0 / 9.0  # from c_s² * trace_weight
    MRT_COEF_DIAG = 1.5  # = 3/2, from M5 Gram-Schmidt diagonal basis
    meq = ti.Vector([0.0] * 5)
    meq[0] = S_local
    meq[1] = S_local * u[0]
    meq[2] = S_local * u[1]
    meq[3] = MRT_COEF_ENERGY * S_local * uv - MRT_CONST_ENERGY * S_local
    meq[4] = MRT_COEF_DIAG * S_local * (u[0] * u[0] - u[1] * u[1])

    m_out = ti.Vector([0.0] * 5)
    for i in ti.static(range(5)):
        if ti.static(local_flux_rate and i in (1, 2)):
            m_out[i] = m[i] + (1.0 / tau) * (meq[i] - m[i])
        else:
            m_out[i] = m[i] + s_mrt[i] * (meq[i] - m[i])

    g_out = ti.Vector([0.0] * 5)
    for i in ti.static(range(5)):
        for j in ti.static(range(5)):
            g_out[i] += invM5[i, j] * m_out[j]

    if dS_local != 0.0:
        for q in ti.static(range(5)):
            eu = e5[q].dot(u)
            invar = w5[q] * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
            g_out[q] += invar * dS_local

    return g_out


# D2Q9 MRT — dtype dispatch. f32 branches are identity/default-inference and
# reproduce the historical f32 pipeline bitwise (fixtures pin it); f64 branches
# force f64 storage so the pipeline is drift-free.


@ti.func
def _mrt_as(x, DTYPE: ti.template()):
    """Cast scalar x to the MRT dtype — identity for ti.f32 (inserts no cast node,
    so the f32 instantiation stays bitwise identical to the old pipeline)."""
    if ti.static(DTYPE == ti.f32):
        return x
    else:
        return ti.cast(x, ti.f64)


@ti.func
def _mrt_vec9(DTYPE: ti.template()):
    """Zero 9-vector with dtype dispatch: f32 → default inference (follows the
    active ti.init default_fp, the pinned historical behaviour); f64 → explicit."""
    if ti.static(DTYPE == ti.f32):
        return ti.Vector([0.0] * 9)
    else:
        return ti.Vector([0.0] * 9, dt=ti.f64)


# ★ ❶/❷ D2Q9 MRT forward transform m = M@f, inlined sparse: 59 nonzero of 81
# entries, integer arithmetic only, zero global memory reads.


@ti.func
def mrt_transform_D2Q9(f, DTYPE: ti.template()):
    """Forward D2Q9 MRT: m = M@f, standard d'Humieres (2002) polynomial moment
    basis (not w-orthogonal): m0=ρ, m1=e, m2=ε, m3=jx, m4=qx, m5=jy, m6=qy,
    m7=pxx, m8=pxy. Verified invM@M = I in exact float32 rational arithmetic.
    """
    m = _mrt_vec9(DTYPE)
    m[0] = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8]
    m[1] = (
        -4.0 * f[0] - f[1] - f[2] - f[3] - f[4] + 2.0 * f[5] + 2.0 * f[6] + 2.0 * f[7] + 2.0 * f[8]
    )
    m[2] = (
        4.0 * f[0] - 2.0 * f[1] - 2.0 * f[2] - 2.0 * f[3] - 2.0 * f[4] + f[5] + f[6] + f[7] + f[8]
    )
    m[3] = f[1] - f[3] + f[5] - f[6] - f[7] + f[8]
    m[4] = -2.0 * f[1] + 2.0 * f[3] + f[5] - f[6] - f[7] + f[8]
    m[5] = f[2] - f[4] + f[5] + f[6] - f[7] - f[8]
    m[6] = -2.0 * f[2] + 2.0 * f[4] + f[5] - f[6] + f[7] - f[8]
    m[7] = f[1] - f[2] + f[3] - f[4]
    m[8] = f[5] - f[6] + f[7] - f[8]
    return m


# ★ ❶/❷ D2Q9 MRT back transform f = invM@m, inlined sparse: all entries are
# rational fractions (exact float32 at compile time), zero global memory reads.


@ti.func
def mrt_invtransform_D2Q9(m, DTYPE: ti.template()):
    """Inlined invM@m — exact inverse of mrt_transform_D2Q9 (M@invM = I to machine
    precision); DTYPE dispatch per _mrt_vec9.
    """
    f = _mrt_vec9(DTYPE)
    f[0] = (1.0 / 9.0) * m[0] - (1.0 / 9.0) * m[1] + (1.0 / 9.0) * m[2]
    f[1] = (
        (1.0 / 9.0) * m[0]
        - (1.0 / 36.0) * m[1]
        - (1.0 / 18.0) * m[2]
        + (1.0 / 6.0) * m[3]
        - (1.0 / 6.0) * m[4]
        + (1.0 / 4.0) * m[7]
    )
    f[2] = (
        (1.0 / 9.0) * m[0]
        - (1.0 / 36.0) * m[1]
        - (1.0 / 18.0) * m[2]
        - (1.0 / 4.0) * m[6]
        - (1.0 / 4.0) * m[7]
        + (1.0 / 4.0) * m[8]
    )
    f[3] = (
        (1.0 / 9.0) * m[0]
        - (1.0 / 36.0) * m[1]
        - (1.0 / 18.0) * m[2]
        - (1.0 / 6.0) * m[3]
        + (1.0 / 6.0) * m[4]
        + (1.0 / 4.0) * m[7]
    )
    f[4] = (
        (1.0 / 9.0) * m[0]
        - (1.0 / 36.0) * m[1]
        - (1.0 / 18.0) * m[2]
        + (1.0 / 4.0) * m[6]
        - (1.0 / 4.0) * m[7]
        - (1.0 / 4.0) * m[8]
    )
    f[5] = (
        (1.0 / 9.0) * m[0]
        + (1.0 / 18.0) * m[1]
        + (1.0 / 36.0) * m[2]
        + (1.0 / 6.0) * m[3]
        + (1.0 / 12.0) * m[4]
        + (1.0 / 4.0) * m[5]
        + (1.0 / 8.0) * m[6]
        + (1.0 / 8.0) * m[8]
    )
    f[6] = (
        (1.0 / 9.0) * m[0]
        + (1.0 / 18.0) * m[1]
        + (1.0 / 36.0) * m[2]
        - (1.0 / 6.0) * m[3]
        - (1.0 / 12.0) * m[4]
        + (1.0 / 4.0) * m[5]
        + (1.0 / 8.0) * m[6]
        - (3.0 / 8.0) * m[8]
    )
    f[7] = (
        (1.0 / 9.0) * m[0]
        + (1.0 / 18.0) * m[1]
        + (1.0 / 36.0) * m[2]
        - (1.0 / 6.0) * m[3]
        - (1.0 / 12.0) * m[4]
        - (1.0 / 4.0) * m[5]
        - (1.0 / 8.0) * m[6]
        + (3.0 / 8.0) * m[8]
    )
    f[8] = (
        (1.0 / 9.0) * m[0]
        + (1.0 / 18.0) * m[1]
        + (1.0 / 36.0) * m[2]
        + (1.0 / 6.0) * m[3]
        + (1.0 / 12.0) * m[4]
        - (1.0 / 4.0) * m[5]
        - (1.0 / 8.0) * m[6]
        - (1.0 / 8.0) * m[8]
    )
    return f




@ti.func
def mrt_relaxation_D2Q9(tau: ti.f32, s_mrt: ti.template(), DTYPE: ti.template()):
    """Build the MRT relaxation rates vector (dtype per DTYPE).
    """
    s = _mrt_vec9(DTYPE)
    s[0] = 0.0
    s[1] = _mrt_as(s_mrt[1], DTYPE)
    s[2] = _mrt_as(s_mrt[2], DTYPE)
    s[3] = 0.0
    s[4] = _mrt_as(s_mrt[4], DTYPE)
    s[5] = 0.0
    s[6] = _mrt_as(s_mrt[6], DTYPE)
    s[7] = _mrt_as(s_mrt[7], DTYPE)
    s[8] = _mrt_as(s_mrt[8], DTYPE)
    return s


# ★ ❶/❷ D2Q9 MRT full collision pipeline, unified f32/f64 (M→meq→relax→source→
# invM→clip→fix). DTYPE: ti.f32 = historical bitwise path, ti.f64 = drift-free.


@ti.func
def mrt_collide_D2Q9(
    f_local: ti.template(),
    rho: ti.f32,
    ux: ti.f32,
    uy: ti.f32,
    tau: ti.f32,
    eps: ti.f32,
    drho: ti.f32,
    s_mrt: ti.template(),
    EOS: ti.template(),
    e9: ti.template(),
    w9: ti.template(),
    DTYPE: ti.template(),
):
    """Full MRT collision for D2Q9 — unified f32/f64.

    ti.f32 reproduces the historical pipeline bitwise; ti.f64 runs
    transform/equilibrium/relaxation/invtransform in f64 (rationals 1/9, 1/12, …
    exact, no f32 accumulation drift) and casts back to f32 before clip + fix.
    Returns a 9-vector of post-collision distributions.
    """
    m = mrt_transform_D2Q9(f_local, DTYPE)

    rho_d = _mrt_as(rho, DTYPE)
    ux_d = _mrt_as(ux, DTYPE)
    uy_d = _mrt_as(uy, DTYPE)
    uv = ux_d * ux_d + uy_d * uy_d
    scale = 1.0 / (_mrt_as(eps, DTYPE) + EPS)
    scale = ti.min(scale, INV_POROSITY_MAX)
    feq_local = _mrt_vec9(DTYPE)
    u_d = ti.Vector([ux_d, uy_d, _mrt_as(0.0, DTYPE)])
    for q in ti.static(range(9)):
        eu = e9[q].dot(u_d)
        if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            feq_local[q] = w9[q] * (rho_d + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uv * scale)
        else:
            feq_local[q] = w9[q] * rho_d * (1.0 + 3.0 * eu + (4.5 * eu * eu - 1.5 * uv) * scale)
    meq = mrt_transform_D2Q9(feq_local, DTYPE)

    s = mrt_relaxation_D2Q9(tau, s_mrt, DTYPE)

    for q in ti.static(range(9)):
        m[q] -= s[q] * (m[q] - meq[q])

    # 5. Density source injection (linear in ρ — multiply meq by drho/ρ)
    if drho != 0.0:
        factor = _mrt_as(drho, DTYPE) / (rho_d + _mrt_as(1e-20, DTYPE))
        for q in ti.static(range(9)):
            m[q] += factor * meq[q]

    f_mid = mrt_invtransform_D2Q9(m, DTYPE)

    # 7. Materialize + f ≥ 0 clip (prevents float32 rounding drift). f_out is
    # pre-declared with default inference because Taichi block-scopes variables
    # first assigned inside a branch; that dtype matches both precision paths.
    f_out = ti.Vector([0.0] * 9)
    if ti.static(DTYPE == ti.f64):
        for q in ti.static(range(9)):
            fq = ti.cast(f_mid[q], ti.f32)
            if fq < 0.0:
                fq = 0.0
            f_out[q] = fq
    else:
        f_out = f_mid
        for q in ti.static(range(9)):
            if f_out[q] < 0.0:
                f_out[q] = 0.0

    f_sum = (
        f_out[0]
        + f_out[1]
        + f_out[2]
        + f_out[3]
        + f_out[4]
        + f_out[5]
        + f_out[6]
        + f_out[7]
        + f_out[8]
    )
    rho_dest = rho + drho
    delta = rho_dest - f_sum
    if delta >= 0.0:
        f_out[0] += delta
    else:
        # Remove excess proportionally (f *= rho_dest/f_sum): clamping f[0] alone
        # accumulates a mass surplus and drifts the density.
        scale_fix = rho_dest / ti.max(f_sum, 1e-20)
        for q in ti.static(range(9)):
            f_out[q] = ti.max(f_out[q] * scale_fix, 1e-20)
    return f_out




@ti.func
def slbm_collide_mrt(feq_nb_vec: ti.template(), feq_local_vec: ti.template(), s_mrt: ti.template()):
    """MRT collision for SLBM via the inlined D2Q9 transforms: neighbour and local
    equilibrium → moment space, MRT relaxation, back-transform. Returns the
    9-vector of post-collision distributions for accumulation.
    """
    m_nb = mrt_transform_D2Q9(feq_nb_vec, ti.f32)
    m_local = mrt_transform_D2Q9(feq_local_vec, ti.f32)

    m_relaxed = ti.Vector([0.0] * 9)
    for i in ti.static(range(9)):
        si = s_mrt[i]
        m_relaxed[i] = m_nb[i] - si * (m_nb[i] - m_local[i])

    f_out = mrt_invtransform_D2Q9(m_relaxed, ti.f32)

    for q in ti.static(range(9)):
        if f_out[q] < 0.0:
            f_out[q] = 0.0
    return f_out
