"""
LBM_ax._collision — Axisymmetric scalar collision and shared lattice helpers.

Role:
    ax-only collision algebra as free @ti.func (no self): the D2Q5 SCALAR fields (volumetric
    BGK/MRT collide, H = r·phi), the velocity limiter, the Guo half-step momentum readout, the
    mass-fraction-weighted solid property and the solid/fluid capacity models. The D2Q9 flow
    COLLISION is not here -- it lives in _flow.py.
Callers:
    _chemical.py, _flow.py, _slbm.py, _step_sources.py; mrt_collide_D2Q5 comes from
    LBM2D._collision.
"""

import taichi as ti

from ..LBM2D._collision import mrt_collide_D2Q5
from ..util.constant import EPS, R
from ..util.flag import FLUID_STATE_EQUATION, THERMO_MODEL


@ti.func
def limit_velocity_axial(v: ti.template(), v_max: ti.f32):
    """Clamp |v| (r,z components) to ``v_max`` (BGK stability boundary), NaN-safe.

    Mirrors LBM3D.limit_velocity: D2Q9 BGK with ω = 1/τ > 1 becomes exponentially unstable
    once |u| ≳ 0.5·cs (cs = 1/√3 ≈ 0.577 LU), and closed-furnace volatile sources drive
    pressure jets past the sound speed → NaN in a few steps. The physical volatile outflow
    (u_max ≈ 6e-4 LU) is far below the cap, so the limiter only binds on supersonic excursions.
    """
    n2 = v[0] * v[0] + v[1] * v[1]
    v_out = v
    if n2 != n2:
        # NaN guard (mirrors 3D limit_velocity)
        v_out = ti.Vector([0.0, 0.0, 0.0])
    else:
        if n2 > v_max * v_max:
            s = v_max / ti.sqrt(n2)
            v_out = ti.Vector([v[0] * s, v[1] * s, 0.0])
    return v_out


@ti.func
def guo_half_step_velocity(rho: ti.f32, ext_f: ti.template(), EOS: ti.template()):
    """Guo macro-velocity half-step increment, in LATTICE units (Δt_lu ≡ 1).

    Mirrors the SLBM force path's EOS convention: the ρ-free (INCOMPRESSIBLE) branch injects
    Δ(ρu) = F, so ``ext_f`` is a momentum-source density (increment F/(2ρ)); the ρ-carrying
    branch injects ρ·F, so it is an acceleration (increment a/2). A ``dt`` factor would make
    the reported velocity depend on the unit scale.
    """
    inc = ti.Vector([0.0, 0.0, 0.0])
    if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
        inc = ext_f / (2.0 * ti.max(rho, EPS))
    else:
        inc = ext_f * 0.5
    return inc


# D2Q5 scalar transport (axisymmetric volumetric): H_i = r·g_i, with
# H_eq_i = r · w5_i · S(ρ) · (1 + 3·e·u); S(ρ) = T for temperature,
# S(ρ) = ρ·Y for species.


@ti.func
def bgk_collide_D2Q5_axial(H_local: ti.template(), S_local: ti.f32,
                            u: ti.template(), tau: ti.f32,
                            dS_local: ti.f32, r: ti.f32,
                            w5: ti.template(), e5: ti.template(),
                            use_rho: ti.template(),
                            rho: ti.f32 = 1.0) -> ti.template():
    """BGK collision for volumetric D2Q5 scalar transport.

    H_out = H - ω·(H - H_eq) + r·invar·dS, with H_eq = r·invar·S(ρ) (×ρ for species) and
    invar = w5·(1 + 3·e·u + 4.5·(e·u)² - 1.5·u·u).

    There is NO omega cap in this kernel and none may be added back: every caller floors tau
    (``tau = ti.max(tau, TAU_MIN)``) while ``OMEGA_SCALAR_MAX`` is DEFINED as ``1/TAU_MIN``,
    so ``min(1/tau, OMEGA_SCALAR_MAX) == 1/tau`` identically. The bound lives where it can
    act: ``_io._scalar_tau_omega`` REJECTS a diffusivity below
    ``(1/OMEGA_SCALAR_MAX - 0.5)/3`` with a load-time ValueError.
    """
    H_out = ti.Vector([0.0] * 5)
    omega = 1.0 / tau
    uv = u.dot(u)
    for q in ti.static(range(5)):
        eu = e5[q].dot(u)
        invar = w5[q] * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
        Heq = r * S_local * invar
        if ti.static(use_rho):
            Heq = Heq * rho
        H_out[q] = H_local[q] - omega * (H_local[q] - Heq)
        # Source term: r · invar · dS (consistent with volumetric formulation)
        H_out[q] += r * invar * dS_local
    return H_out




@ti.func
def mrt_collide_D2Q5_axial(H_local: ti.template(), S_local: ti.f32,
                           u: ti.template(), tau: ti.f32,
                           dS_local: ti.f32, r: ti.f32,
                           w5: ti.template(), e5: ti.template(),
                           M5: ti.template(), invM5: ti.template(),
                           s_mrt: ti.template(),
                           use_rho: ti.template(),
                           rho: ti.f32 = 1.0) -> ti.template():
    """MRT collision for volumetric D2Q5 scalar transport (G = r·g), same H convention as
    the BGK path above.
    """
    inv_r = 1.0 / r
    g_std = H_local * inv_r
    g_c = mrt_collide_D2Q5(
        g_std,
        S_local,
        u,
        tau,
        dS_local,
        w5,
        e5,
        M5,
        invM5,
        s_mrt,
        # local_flux_rate=False: 显式钉住 ax 的历史行为（率集取构造期按
        # TF/TS_thermal_diff 烤好的常数），使归档 ax 数字逐位可复现。
        False,
    )
    H_out = ti.Vector([0.0] * 5)
    for q in ti.static(range(5)):
        H_out[q] = g_c[q] * r
    # For species (use_rho=True) the rho factor is already in S_local; no extra scaling.
    return H_out


@ti.func
def fix_mass_weighted(lbm, i, j, use_cond: ti.template()) -> ti.f32:
    """Mass-fraction-weighted solid property (Zuk Table 3: x_s = Σ_k Y_s,k·x_s,k).

    ``use_cond`` selects the per-FIX-species table (conductivity W/mK or cp J/kgK) from
    ``lbm._fix_cond`` / ``lbm._fix_cp``. Returns -1.0 where no solid mass is present so callers
    keep the single configured value.
    """
    num = 0.0
    den = 0.0
    for k in ti.static(range(ti.static(len(lbm.sp_FIX_S)))):
        if ti.static(lbm.sp_fix_is_solid[k]):
            s = ti.max(ti.static(lbm.sp_FIX_S[k])[i, j], 0.0)
            if ti.static(use_cond):
                num += ti.static(lbm._fix_cond[k]) * s
            else:
                num += ti.static(lbm._fix_cp[k]) * s
            den += s
    out = -1.0
    if den > EPS:
        out = num / den
    return out


@ti.func
def solid_capacity_model(lbm, T_phys: ti.f32, i, j) -> ti.f32:
    """Solid specific heat capacity (J/kgK) — CONSTANT / POLYNOMIAL / NASA7 / MIXTURE.

    Single definition shared by the transport sources and the reaction-heat routing, so a leg
    cannot normalise two different cps. NASA7 coefficients are Cp/R → ×R gives J/(kg·K); the
    field convention is kg-based (M = 1 kg/mol implied).
    """
    cm = lbm.TS_capacity
    if ti.static(lbm.TS_capacity_model == THERMO_MODEL.POLYNOMIAL):
        cm = lbm.TS_cm_poly[0] + T_phys * (
            lbm.TS_cm_poly[1]
            + T_phys * (
                lbm.TS_cm_poly[2]
                + T_phys * (lbm.TS_cm_poly[3] + T_phys * lbm.TS_cm_poly[4])
            )
        )
    elif ti.static(lbm.TS_capacity_model == THERMO_MODEL.NASA7):
        if T_phys < lbm.TS_Trange[1]:
            cm = (
                ((lbm.TS_NASA_coef[0][4] * T_phys + lbm.TS_NASA_coef[0][3]) * T_phys
                 + lbm.TS_NASA_coef[0][2])
                * T_phys + lbm.TS_NASA_coef[0][1]
            ) * T_phys + lbm.TS_NASA_coef[0][0]
        else:
            cm = (
                ((lbm.TS_NASA_coef[1][4] * T_phys + lbm.TS_NASA_coef[1][3]) * T_phys
                 + lbm.TS_NASA_coef[1][2])
                * T_phys + lbm.TS_NASA_coef[1][1]
            ) * T_phys + lbm.TS_NASA_coef[1][0]
        cm *= R
    elif ti.static(lbm.TS_capacity_model == THERMO_MODEL.MIXTURE):
        cm_w = fix_mass_weighted(lbm, i, j, False)
        if cm_w > 0.0:
            cm = cm_w
    return cm


@ti.func
def fluid_capacity_model(lbm, T_phys: ti.f32) -> ti.f32:
    """FLUID specific heat capacity (J/kgK) — CONSTANT / POLYNOMIAL / NASA7.

    The fluid twin of ``solid_capacity_model``, for the same reason (2D/3D do this via
    ``common/_thermal_base.fluid_capacity_m``). MIXTURE is deliberately absent: it is
    FIX-species weighted, a solid-phase inventory.
    """
    cm = lbm.TF_capacity
    if ti.static(lbm.TF_capacity_model == THERMO_MODEL.POLYNOMIAL):
        cm = lbm.TF_cm_poly[0] + T_phys * (
            lbm.TF_cm_poly[1]
            + T_phys * (
                lbm.TF_cm_poly[2]
                + T_phys * (lbm.TF_cm_poly[3] + T_phys * lbm.TF_cm_poly[4])
            )
        )
    elif ti.static(lbm.TF_capacity_model == THERMO_MODEL.NASA7):
        if T_phys < lbm.TF_Trange[1]:
            cm = (
                ((lbm.TF_NASA_coef[0][4] * T_phys + lbm.TF_NASA_coef[0][3]) * T_phys
                 + lbm.TF_NASA_coef[0][2])
                * T_phys + lbm.TF_NASA_coef[0][1]
            ) * T_phys + lbm.TF_NASA_coef[0][0]
        else:
            cm = (
                ((lbm.TF_NASA_coef[1][4] * T_phys + lbm.TF_NASA_coef[1][3]) * T_phys
                 + lbm.TF_NASA_coef[1][2])
                * T_phys + lbm.TF_NASA_coef[1][1]
            ) * T_phys + lbm.TF_NASA_coef[1][0]
        cm *= R
    return cm
