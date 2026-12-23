"""Boundary condition handlers for D2Q9 flow and D2Q5 scalar transport.

Role:
    D2Q9 flow boundary handlers as free @ti.func -- NEE / NEBB / ES /
    regularized / Bouzidi, in AB, AA and ET variants. Formulas only: no
    field allocation and no BC selection (that is _boundary.py). Scalar BC
    lives in _bchandler_scalar.py.
Callers:
    _boundary.py imports the module and calls the handlers per face.

D2Q9 flow BC (f_comp): apply_NEE_flow_face / _AB, apply_NEBB_flow_face,
apply_ES_flow_face, apply_symmetric_flow_face, driven by the data tables
D2Q9_INFLOW / D2Q9_INTERIOR. D2Q5 scalar BC (g_comp): apply_NEE_scalar_face_AB /
_AA_face, driven by D2Q5_INFLOW / D2Q5_NONFLOW.

All functions are @ti.func — compile-time inlined.

NOTE: 'face' must be a ti.template() compile-time constant (0-3), NOT a runtime
ti.i32: Taichi cannot index Python lists with an Expr.
"""

import taichi as ti

from ..util.constant import BOUZIDI_Q_CEIL, BOUZIDI_Q_FLOOR, EPS
from ..util.flag import FLUID_STATE_EQUATION

# D2Q9 inflow index sets per face
# face 0 (left, i=0):   missing [1,5,8] (+x)    interior-streamed [3,6,7]
# face 1 (right, i=nx-1): missing [3,6,7] (-x)   interior-streamed [1,5,8]
# face 2 (bottom, j=0):  missing [2,5,6] (+y)    interior-streamed [4,7,8]
# face 3 (top, j=ny-1):  missing [4,7,8] (-y)    interior-streamed [2,5,6]
D2Q9_INFLOW = [
    [1, 5, 8],
    [3, 6, 7],
    [2, 5, 6],
    [4, 7, 8],
]

D2Q9_INTERIOR = [
    [3, 6, 7],
    [1, 5, 8],
    [4, 7, 8],
    [2, 5, 6],
]



@ti.func
def _neighbor(face: ti.template(), i: ti.i32, j: ti.i32):
    if ti.static(face == 0):
        return i + 1, j
    elif ti.static(face == 1):
        return i - 1, j
    elif ti.static(face == 2):
        return i, j + 1
    else:
        return i, j - 1


@ti.func
def _pbc(nx: ti.i32, ny: ti.i32, i: ti.i32, j: ti.i32):
    """Clamp coordinates to [0, nx-1] × [0, ny-1].
    NOTE: despite the name, this CLAMPS rather than wraps — safe because boundary
    cells are corrected later by the BC kernel. A true periodic BC would use
    (i + nx) % nx. Do NOT rename without auditing call sites: AA neighbour
    streaming relies on the clamp to stay in bounds.
    """
    return ti.max(0, ti.min(nx - 1, i)), ti.max(0, ti.min(ny - 1, j))




@ti.func
def _face_axis(face: ti.template()) -> ti.template():
    if ti.static(face <= 1):
        return 0
    else:
        return 1


@ti.func
def _face_other_axis(face: ti.template()) -> ti.template():
    if ti.static(face <= 1):
        return 1
    else:
        return 0


@ti.func
def apply_NEE_flow_face(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    v_bc_profile: ti.template(),
    rho_bc_profile: ti.template(),
    # rho_BC: 正则化重建需要它（与 AB 同名参数、与 REGULARIZED 编排器一致）：
    # AA 路径漏声明会让 regularized_bc 分支对它 NameError。
    rho_BC: ti.template(),
    bc_is_fixed_v: ti.template(),
    bc_is_zero_grad_v: ti.template(),
    bc_is_convective_v: ti.template(),
    bc_is_fixed_rho: ti.template(),
    bc_is_zero_grad_rho: ti.template(),
    bc_is_convective_rho: ti.template(),
    bc_is_wall: ti.template(),
    regularized_bc: ti.template(),
    conv_speed: ti.template(),
    conv_cfl: ti.template(),
    conv_alpha: ti.template(),
    even_step: ti.i32,
    e9: ti.template(),
    LR: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
):
    """NEE flow boundary for one face point (AA mode).
    """
    if solid[i, j, k] < 1.0:
        ni, nj = _neighbor(face, i, j)

        if ti.static(bc_is_fixed_v):
            if ti.static(face <= 1):
                v[i, j, k] = v_bc_profile[face][0, j, k]
            else:
                v[i, j, k] = v_bc_profile[face][i, 0, k]
        elif ti.static(bc_is_zero_grad_v):
            v[i, j, k] = v[ni, nj, k]
        elif ti.static(bc_is_convective_v):
            axis = ti.static(_face_axis(face))
            other = ti.static(_face_other_axis(face))
            u_conv = conv_speed[face]
            if u_conv <= 0:
                u_conv = ti.abs(v[ni, nj, k][axis])
            cfl_val = ti.min(u_conv * conv_cfl[face], conv_cfl[face])
            v[i, j, k][axis] -= cfl_val * (v[i, j, k][axis] - v[ni, nj, k][axis])
            v[i, j, k][other] = v[ni, nj, k][other]

        # Density BC (compile-time dispatch). WALL faces are excluded: the wall
        # preset's zeroGradient ρ must not stomp the wall cell's own density before
        # NEE reads it — feq_b would use the neighbour's density and the wall row
        # loses its density memory every step (deterministic global mass leak).
        if ti.static(bc_is_fixed_rho and not bc_is_wall):
            if ti.static(face <= 1):
                rho[i, j, k] = rho_bc_profile[face][0, j, k]
            else:
                rho[i, j, k] = rho_bc_profile[face][i, 0, k]
        elif ti.static(bc_is_zero_grad_rho and not bc_is_wall):
            rho[i, j, k] = rho[ni, nj, k]
        elif ti.static(bc_is_convective_rho):
            u_conv_rho = conv_speed[face]
            if u_conv_rho <= 0:
                axis = ti.static(_face_axis(face))
                u_conv_rho = ti.abs(v[ni, nj, k][axis])
            cfl_rho = ti.min(u_conv_rho * conv_cfl[face], conv_cfl[face])
            rho[i, j, k] -= cfl_rho * (rho[i, j, k] - rho[ni, nj, k])

        nx, ny = f_comp[0].shape[0], f_comp[0].shape[1]
        if ti.static(bc_is_wall):
            if ti.static(regularized_bc):
                # Regularized (stress-based) wall, as in the AB path: the all-9
                # raw-fneq copy sustains a Nyquist/checkerboard mode along no-slip
                # walls, so only the 3 inflow directions are reconstructed from the
                # interior neighbour's Π^neq (AA-aware write pattern).
                apply_regularized_flow_face_AA(
                    face, i, j, k, rho, v, solid, f_comp,
                    v_bc_profile, rho_bc_profile, rho_BC,
                    ti.static(bc_is_fixed_v), ti.static(bc_is_zero_grad_v),
                    ti.static(bc_is_convective_v), ti.static(bc_is_fixed_rho),
                    ti.static(bc_is_zero_grad_rho), ti.static(bc_is_convective_rho),
                    ti.static(bc_is_wall), conv_speed, conv_alpha, even_step,
                    e9, LR, w9, ti.static(EOS),
                )
            else:
                # Wall BC: full NEE for ALL 9 directions via _apply_nee_inner
                # (which handles both even/odd write patterns). Pure-equilibrium
                # walls discard the non-equilibrium part of f_nbr — feq(nbr), where
                # wall shear-stress information lives: ~8% systematic L2 error in
                # the AA lid-driven cavity (vs Ghia, Re=100, N=64).
                for q_idx in ti.static(range(9)):
                    q = ti.static(q_idx)
                    _apply_nee_inner(rho, f_comp, q, i, j, k, ni, nj, v, e9, LR, even_step, nx, ny, w9, EOS)
        elif ti.static(bc_is_fixed_v):
            if ti.static(regularized_bc):
                # Regularized (stress-based) inlet (AA-aware write pattern): matches
                # the interior non-equilibrium via Π^neq, closing the wall↔inlet
                # checkerboard feedback loop. Mirrors the AB path.
                apply_regularized_flow_face_AA(
                    face, i, j, k, rho, v, solid, f_comp,
                    v_bc_profile, rho_bc_profile, rho_BC,
                    ti.static(bc_is_fixed_v), ti.static(bc_is_zero_grad_v),
                    ti.static(bc_is_convective_v), ti.static(bc_is_fixed_rho),
                    ti.static(bc_is_zero_grad_rho), ti.static(bc_is_convective_rho),
                    ti.static(bc_is_wall), conv_speed, conv_alpha, even_step,
                    e9, LR, w9, ti.static(EOS),
                )
            else:
                # Legacy Equilibrium Scheme for ALL 9 directions (pre-default for
                # AA NEE inlets); see the AB counterpart for rationale.
                ub = v[i, j, k]; uv_b = ub.dot(ub)
                rho_b = rho[i, j, k]
                for q_idx in ti.static(range(9)):
                    q = ti.static(q_idx)
                    eu_b = e9[q].dot(ub)
                    feq_bdy = 0.0
                    if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                        feq_bdy = w9[q] * rho_b + w9[q] * (3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
                    else:
                        feq_bdy = rho_b * w9[q] * (1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
                    if even_step:
                        ip_x = i + e9[q][0]; ip_y = j + e9[q][1]
                        if 0 <= ip_x < nx and 0 <= ip_y < ny:
                            ti.static(f_comp[LR[q]])[ip_x, ip_y] = feq_bdy
                        else:
                            ti.static(f_comp[LR[q]])[i, j] = feq_bdy
                    else:
                        ti.static(f_comp[q])[i, j] = feq_bdy
        else:
            for q_idx in ti.static(range(3)):
                q = ti.static(D2Q9_INFLOW[face][q_idx])
                _apply_nee_inner(rho, f_comp, q, i, j, k, ni, nj, v, e9, LR, even_step, nx, ny, w9, EOS)




@ti.func
def apply_symmetric_flow_face(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    even_step: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
    e9: ti.template(),
    LR: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
):
    """Symmetric (mirror) BC for D2Q9.
    """
    if solid[i, j, k] < 1.0:
        ni, nj = _neighbor(face, i, j)

        axis = ti.static(_face_axis(face))
        ti.static(_face_other_axis(face))
        v[i, j, k] = v[ni, nj, k]
        v[i, j, k][axis] = 0.0

        rho[i, j, k] = rho[ni, nj, k]

        for q_idx in ti.static(range(3)):
            q = ti.static(D2Q9_INFLOW[face][q_idx])
            _apply_nee_inner(rho, f_comp, q, i, j, k, ni, nj, v, e9, LR, even_step, nx, ny, w9, EOS)


@ti.func
def _apply_nee_inner(
    rho: ti.template(),
    f_comp: ti.template(),
    q: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    ni: ti.i32,
    nj: ti.i32,
    v: ti.template(),
    e9: ti.template(),
    LR: ti.template(),
    even_step: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
    w9: ti.template(),
    EOS: ti.template(),
):
    """Inner NEE reconstruction for one D2Q9 direction.
    """
    ub = v[i, j, k]
    eu_b = e9[q].dot(ub)
    uv_b = ub.dot(ub)

    un = v[ni, nj, k]
    eu_n = e9[q].dot(un)
    uv_n = un.dot(un)

    feq_bdy = 0.0
    feq_nbr = 0.0
    if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
        feq_bdy = w9[q] * rho[i, j, k] + w9[q] * (3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
        feq_nbr = w9[q] * rho[ni, nj, k] + w9[q] * (3.0 * eu_n + 4.5 * eu_n * eu_n - 1.5 * uv_n)
    else:
        feq_bdy = rho[i, j, k] * w9[q] * (1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
        feq_nbr = rho[ni, nj, k] * w9[q] * (1.0 + 3.0 * eu_n + 4.5 * eu_n * eu_n - 1.5 * uv_n)

    # Post-kernel: write NEE-corrected distributions. On the even step the
    # boundary collision output is replaced by NEE reconstruction at interior
    # neighbour cells: bounce-back macro reads are right for the collision but give
    # velocities inconsistent with the near-wall NEE equilibrium.
    if even_step:
        ip_x = i + e9[q][0]
        ip_y = j + e9[q][1]
        nbr_lr_x = ni + e9[q][0]
        nbr_lr_y = nj + e9[q][1]
        if 0 <= ip_x < nx and 0 <= ip_y < ny:
            ti.static(f_comp[LR[q]])[ip_x, ip_y] = feq_bdy + (
                ti.static(f_comp[LR[q]])[nbr_lr_x, nbr_lr_y] - feq_nbr
            )
        else:
            ti.static(f_comp[LR[q]])[i, j] = feq_bdy + (
                ti.static(f_comp[LR[q]])[ni, nj] - feq_nbr
            )
    else:
        ti.static(f_comp[q])[i, j] = feq_bdy + (ti.static(f_comp[q])[ni, nj] - feq_nbr)


# D2Q5 NEE scalar boundary (AA streaming pattern). Uses the actual flow velocity
# u[i,j,k] (pre-set by the flow BC); the D2Q5 equilibrium carries the w5[q]
# weight. Rest direction g_comp[0] is untouched — the collision overwrites it.




@ti.func
def apply_ES_flow_face(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    v_bc_profile: ti.template(),
    rho_BC: ti.template(),
    bc_is_fixed_v: ti.template(),
    bc_is_zero_grad_v: ti.template(),
    bc_is_fixed_rho: ti.template(),
    bc_is_zero_grad_rho: ti.template(),
    e9: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
):
    """Equilibrium Scheme: set macro quantities, fill all 9 dirs with feq.
    face must be compile-time (0-3). BC types via compile-time booleans.
    """
    ni, nj = _neighbor(face, i, j)

    if ti.static(bc_is_fixed_v):
        if ti.static(face <= 1):
            v[i, j, k] = v_bc_profile[face][0, j, k]
        else:
            v[i, j, k] = v_bc_profile[face][i, 0, k]
    elif ti.static(bc_is_zero_grad_v):
        v[i, j, k] = v[ni, nj, k]

    if ti.static(bc_is_fixed_rho):
        rho[i, j, k] = rho_BC[face]
    elif ti.static(bc_is_zero_grad_rho):
        rho[i, j, k] = rho[ni, nj, k]

    uv = v[i, j, k].dot(v[i, j, k])
    for q in ti.static(range(9)):
        eu = e9[q].dot(v[i, j, k])
        feq = 0.0
        if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            feq = w9[q] * rho[i, j, k] + w9[q] * (3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
        else:
            feq = w9[q] * rho[i, j, k] * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
        f_comp[q][i, j] = feq


# D2Q9 NEE flow boundary — AB streaming mode. Differs from AA NEE:
#   1. conv_alpha instead of conv_cfl for the convective BC, and the convective
#      rho uses raw conv_alpha (no speed scaling).
#   2. No even_step — always a direct write.
#   3. Non-convective rho reconstructs ALL 9 directions; convective rho only the
#      3 inflow ones.
#   4. face 0 reads rho_bc_profile, faces 1-3 read the scalar rho_BC.


@ti.func
def _nee_wall_second_order_AB(
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    e9: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    ni: ti.i32,
    nj: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
):
    """Guo-style second-order fneq extrapolation at an AB NEE wall: fneq_wall ≈
    2·fneq₁ − fneq₂ instead of a first-order copy from row 1. For a Poiseuille-like
    profile fneq is ≈ linear in the wall-normal coordinate, so this is near-exact
    and removes the first-order wall-shear bias (−0.48% channel amplitude residual
    at H=24). Falls back to first order when the second cell is out of bounds or
    solid."""
    ni2 = 2 * ni - i
    nj2 = 2 * nj - j
    ub = v[i, j, k]
    uv_b = ub.dot(ub)
    un = v[ni, nj, k]
    uv_n = un.dot(un)
    for q_idx in ti.static(range(9)):
        q = ti.static(q_idx)
        eu_b = e9[q].dot(ub)
        eu_n = e9[q].dot(un)
        feq_b = 0.0
        feq_1 = 0.0
        if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            feq_b = w9[q] * rho[i, j, k] + w9[q] * (
                3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b
            )
            feq_1 = w9[q] * rho[ni, nj, k] + w9[q] * (
                3.0 * eu_n + 4.5 * eu_n * eu_n - 1.5 * uv_n
            )
        else:
            feq_b = rho[i, j, k] * w9[q] * (
                1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b
            )
            feq_1 = rho[ni, nj, k] * w9[q] * (
                1.0 + 3.0 * eu_n + 4.5 * eu_n * eu_n - 1.5 * uv_n
            )
        fneq = ti.static(f_comp[q])[ni, nj] - feq_1
        if 0 <= ni2 < nx and 0 <= nj2 < ny and solid[ni2, nj2, k] < 1.0:
            u2 = v[ni2, nj2, k]
            eu_2 = e9[q].dot(u2)
            uv_2 = u2.dot(u2)
            feq_2 = 0.0
            if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                feq_2 = w9[q] * rho[ni2, nj2, k] + w9[q] * (
                    3.0 * eu_2 + 4.5 * eu_2 * eu_2 - 1.5 * uv_2
                )
            else:
                feq_2 = rho[ni2, nj2, k] * w9[q] * (
                    1.0 + 3.0 * eu_2 + 4.5 * eu_2 * eu_2 - 1.5 * uv_2
                )
            fneq = 2.0 * fneq - (
                ti.static(f_comp[q])[ni2, nj2] - feq_2
            )
        ti.static(f_comp[q])[i, j] = feq_b + fneq


@ti.func
def apply_NEE_flow_face_AB(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    v_bc_profile: ti.template(),
    rho_bc_profile: ti.template(),
    rho_BC: ti.template(),
    bc_is_fixed_v: ti.template(),
    bc_is_zero_grad_v: ti.template(),
    bc_is_convective_v: ti.template(),
    bc_is_fixed_rho: ti.template(),
    bc_is_zero_grad_rho: ti.template(),
    bc_is_convective_rho: ti.template(),
    bc_is_wall: ti.template(),
    clamp_inlet_rho: ti.template(),
    regularized_bc: ti.template(),
    wall_second_order: ti.template(),
    wall_rho_relax: ti.template(),
    conv_speed: ti.template(),
    conv_alpha: ti.template(),
    e9: ti.template(),
    LR: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
    f_prev: ti.template(),
):
    """AB NEE flow boundary for one face point (face compile-time, 0-3).
    BC types resolve via compile-time booleans (ti.template()). clamp_inlet_rho is
    True only when the transverse axis is periodic (the wrap-around case the ρ=1
    reset exists for), so a user-set inlet density survives ordinary configs.
    wall_second_order: Guo-style fneq_wall = 2·fneq₁ − fneq₂ (falls back to first
    order when the second cell is out of bounds or solid).
    """
    if solid[i, j, k] < 1.0:
        ni, nj = _neighbor(face, i, j)

        if ti.static(bc_is_fixed_v):
            if ti.static(face <= 1):
                v[i, j, k] = v_bc_profile[face][0, j, k]
            else:
                v[i, j, k] = v_bc_profile[face][i, 0, k]
        elif ti.static(bc_is_zero_grad_v):
            v[i, j, k] = v[ni, nj, k]
        elif ti.static(bc_is_convective_v):
            axis = ti.static(_face_axis(face))
            other = ti.static(_face_other_axis(face))
            u_conv = conv_speed[face]
            if u_conv <= 0:
                u_conv = ti.abs(v[ni, nj, k][axis])
            alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
            v[i, j, k][axis] -= alpha_v * (v[i, j, k][axis] - v[ni, nj, k][axis])
            v[i, j, k][other] = v[ni, nj, k][other]

        # Density BC (compile-time dispatch). WALL faces are excluded: a wall
        # cell's density is a dynamic unknown (its bounce-back mass), not a
        # prescribed BC value. The wall preset's zeroGradient ρ used to stomp
        # rho[wall] = rho[nbr] BEFORE NEE read it, so feq_b used the NEIGHBOUR's
        # density and the wall row lost its density memory every step — a
        # deterministic global mass leak (≈ −1.2e-7/step, ~2% Poiseuille amplitude
        # deficit at 16k steps, NX-dependent stationary x-wave). NEBB walls (no
        # stomp) give the exact textbook amplitude at the same working point.
        if ti.static(bc_is_fixed_rho and not bc_is_wall):
            if ti.static(face == 0):
                rho[i, j, k] = rho_bc_profile[0][0, j, k]
            else:
                rho[i, j, k] = rho_BC[face]
        elif ti.static(bc_is_zero_grad_rho and not bc_is_wall):
            rho[i, j, k] = rho[ni, nj, k]
        elif ti.static(bc_is_convective_rho):
            rho[i, j, k] -= conv_alpha[face] * (rho[i, j, k] - rho[ni, nj, k])

        # Inlet density clamp: prevent the periodic-y + compressibility NaN. Periodic
        # y wraps hot outlet fluid to the inlet corner, and the weakly compressible
        # EOS couples T and ρ, so corner excess T perturbs ρ and feeds back into the
        # flow NEE → RHO NaN at ~26500 steps. Gated to periodic-transverse configs:
        # applying it to every face-0 fixed-v inlet silently overrides user rho_BC.
        if ti.static(face == 0 and bc_is_fixed_v and clamp_inlet_rho):
            rho[i, j, k] = 1.0

        nx, ny = f_comp[0].shape[0], f_comp[0].shape[1]
        if ti.static(bc_is_wall):
            if ti.static(regularized_bc):
                # Regularized (stress-based) wall: rebuild only the 3 inflow
                # directions from the interior neighbour's stress tensor Π^neq
                # (f^neq = w_q·4.5·Π^neq:(e_q e_q − cs²I)). The all-9 raw-fneq copy
                # below carries the wall bounce-back's Nyquist/checkerboard (mode-2)
                # mode verbatim and sustains a grid-scale odd-even oscillation along
                # no-slip boundaries near inlets/corners — the "spokes" in the Kármán
                # vortex street. The stress projection filters mode-2 while keeping
                # second-order no-slip accuracy; reuses apply_regularized_flow_face.
                apply_regularized_flow_face(
                    face, i, j, k, rho, v, solid, f_comp,
                    v_bc_profile, rho_bc_profile, rho_BC,
                    ti.static(bc_is_fixed_v), ti.static(bc_is_zero_grad_v),
                    ti.static(bc_is_convective_v), ti.static(bc_is_fixed_rho),
                    ti.static(bc_is_zero_grad_rho), ti.static(bc_is_convective_rho),
                    ti.static(bc_is_wall), conv_speed, conv_alpha,
                    e9, LR, w9, ti.static(EOS),
                )
            elif ti.static(wall_second_order):
                _nee_wall_second_order_AB(
                    rho, v, solid, f_comp, e9, w9, ti.static(EOS),
                    i, j, k, ni, nj, nx, ny,
                )
            else:
                for q_idx in ti.static(range(9)):
                    q = ti.static(q_idx)
                    _apply_nee_inner(rho, f_comp, q, i, j, k, ni, nj, v, e9, LR, 0, nx, ny, w9, EOS)
            # Zero-gradient density at walls (post-reconstruction, momentum
            # neutral): relax the wall cell's MASS to the interior neighbour's.
            # The reconstruction above deliberately used the wall cell's OWN
            # density; leaving it fully free lets a hydrostatic column (vdW force)
            # settle onto a steady ~1e-2 residual current. diff is redistributed
            # w-weighted (Σ w e = 0 ⇒ momentum-neutral) and → 0 at steady state;
            # in a body-force channel ∂ρ/∂y ≈ 0, so it is a no-op there.
            if ti.static(wall_rho_relax):
                mass_b = 0.0
                for q_idx in ti.static(range(9)):
                    mass_b += ti.static(f_prev[q_idx])[i, j]
                diff_b = rho[ni, nj, k] - mass_b
                for q_idx in ti.static(range(9)):
                    ti.static(f_comp[q_idx])[i, j] += diff_b * w9[q_idx]
        elif ti.static(bc_is_convective_rho):
            # Convective rho: only the 3 inflow directions (a stray all-9 loop
            # used to overwrite this branch, making convective outlets behave like
            # equilibrium walls).
            for q_idx in ti.static(range(3)):
                q = ti.static(D2Q9_INFLOW[face][q_idx])
                _apply_nee_inner(rho, f_comp, q, i, j, k, ni, nj, v, e9, LR, 0, nx, ny, w9, EOS)
        elif ti.static(bc_is_fixed_v):
            if ti.static(regularized_bc):
                # Regularized (stress-based) inlet: rebuild the 3 inflow directions
                # from the interior neighbour's Π^neq. This MATCHES the interior
                # non-equilibrium (unlike ES-all-9's fneq=0 or the 3-direction NEE's
                # raw fneq copy), so there is no fneq jump at the no-slip inlet
                # corner to seed the Nyquist mode; with the regularized wall it closes
                # the wall↔inlet loop that produced the odd-even "spokes".
                apply_regularized_flow_face(
                    face, i, j, k, rho, v, solid, f_comp,
                    v_bc_profile, rho_bc_profile, rho_BC,
                    ti.static(bc_is_fixed_v), ti.static(bc_is_zero_grad_v),
                    ti.static(bc_is_convective_v), ti.static(bc_is_fixed_rho),
                    ti.static(bc_is_zero_grad_rho), ti.static(bc_is_convective_rho),
                    ti.static(bc_is_wall), conv_speed, conv_alpha,
                    e9, LR, w9, ti.static(EOS),
                )
            else:
                # Legacy Equilibrium Scheme for ALL 9 directions (pre-default for AB
                # NEE inlets, kept as an escape hatch). It imposes fneq=0 at the
                # inlet, which can re-seed the checkerboard mode at no-slip corners.
                ub = v[i, j, k]; uv_b = ub.dot(ub)
                rho_b = rho[i, j, k]
                for q_idx in ti.static(range(9)):
                    q = ti.static(q_idx)
                    eu_b = e9[q].dot(ub)
                    feq_bdy = 0.0
                    if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                        feq_bdy = w9[q] * rho_b + w9[q] * (3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
                    else:
                        feq_bdy = rho_b * w9[q] * (1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
                    ti.static(f_comp[q])[i, j] = feq_bdy
        else:
            # Standard NEE (inlet/outlet): only the 3 inflow directions are
            # reconstructed; outflow is correctly streamed from the interior.
            for q_idx in ti.static(range(3)):
                q = ti.static(D2Q9_INFLOW[face][q_idx])
                _apply_nee_inner(rho, f_comp, q, i, j, k, ni, nj, v, e9, LR, 0, nx, ny, w9, EOS)


# D2Q9 NEE flow boundary — ET (Esoteric Pull) mode.
# ET post-kernel BC with phase et_even = not even_step: after an EVEN kernel the
# state is at odd-phase start (physical DDF d in slot d), after an ODD kernel at
# even-phase start (DDF d in slot LR[d]). The corrected DDF q is written at the
# boundary cell in the slot where DDF q lives, and the interior non-equilibrium
# is read from the SAME slot at the interior neighbour — exactly the read the
# next kernel performs (pull), mirroring the AA odd-step write location.


@ti.func
def _nee_et_val(
    rho: ti.template(),
    f_comp: ti.template(),
    q: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    ni: ti.i32,
    nj: ti.i32,
    v: ti.template(),
    e9: ti.template(),
    LR: ti.template(),
    et_even: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
    w9: ti.template(),
    EOS: ti.template(),
):
    """NEE reconstruction VALUE for direction q (READ-ONLY on f_comp).
    """
    ub = v[i, j, k]
    eu_b = e9[q].dot(ub)
    uv_b = ub.dot(ub)

    un = v[ni, nj, k]
    eu_n = e9[q].dot(un)
    uv_n = un.dot(un)

    feq_bdy = 0.0
    feq_nbr = 0.0
    if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
        feq_bdy = w9[q] * rho[i, j, k] + w9[q] * (3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
        feq_nbr = w9[q] * rho[ni, nj, k] + w9[q] * (3.0 * eu_n + 4.5 * eu_n * eu_n - 1.5 * uv_n)
    else:
        feq_bdy = rho[i, j, k] * w9[q] * (1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
        feq_nbr = rho[ni, nj, k] * w9[q] * (1.0 + 3.0 * eu_n + 4.5 * eu_n * eu_n - 1.5 * uv_n)

    # physical DDF q at the interior neighbour: slot q (even kernel) or LR[q]
    # (odd kernel); both reads are safe, select at runtime.
    fq = ti.select(
        et_even,
        ti.static(f_comp[q])[ni, nj],
        ti.static(f_comp[LR[q]])[ni, nj],
    )
    return feq_bdy + (fq - feq_nbr)


@ti.func
def _nee_et_write(
    f_comp: ti.template(),
    q: ti.template(),
    i: ti.i32,
    j: ti.i32,
    et_even: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
    e9: ti.template(),
    LR: ti.template(),
    val: ti.f32,
):
    """Write a reconstructed DDF (ET twisted slots).
    """
    if et_even:
        ti.static(f_comp[q])[i, j] = val
    else:
        ti.static(f_comp[LR[q]])[i, j] = val


@ti.func
def _apply_nee_inner_et(
    rho: ti.template(),
    f_comp: ti.template(),
    q: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    ni: ti.i32,
    nj: ti.i32,
    v: ti.template(),
    e9: ti.template(),
    LR: ti.template(),
    et_even: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
    w9: ti.template(),
    EOS: ti.template(),
):
    val = _nee_et_val(rho, f_comp, q, i, j, k, ni, nj, v, e9, LR, et_even, nx, ny, w9, EOS)
    _nee_et_write(f_comp, q, i, j, et_even, nx, ny, e9, LR, val)


@ti.func
def apply_NEE_flow_face_ET(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    v_bc_profile: ti.template(),
    rho_bc_profile: ti.template(),
    bc_is_fixed_v: ti.template(),
    bc_is_zero_grad_v: ti.template(),
    bc_is_convective_v: ti.template(),
    bc_is_fixed_rho: ti.template(),
    bc_is_zero_grad_rho: ti.template(),
    bc_is_convective_rho: ti.template(),
    bc_is_wall: ti.template(),
    conv_speed: ti.template(),
    conv_cfl: ti.template(),
    et_even: ti.i32,
    e9: ti.template(),
    LR: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
):
    """NEE flow boundary for one face point (ET post-kernel).
    """
    if solid[i, j, k] < 1.0:
        ni, nj = _neighbor(face, i, j)

        if ti.static(bc_is_fixed_v):
            if ti.static(face <= 1):
                v[i, j, k] = v_bc_profile[face][0, j, k]
            else:
                v[i, j, k] = v_bc_profile[face][i, 0, k]
        elif ti.static(bc_is_zero_grad_v):
            v[i, j, k] = v[ni, nj, k]
        elif ti.static(bc_is_convective_v):
            axis = ti.static(_face_axis(face))
            other = ti.static(_face_other_axis(face))
            u_conv = conv_speed[face]
            if u_conv <= 0:
                u_conv = ti.abs(v[ni, nj, k][axis])
            cfl_val = ti.min(u_conv * conv_cfl[face], conv_cfl[face])
            v[i, j, k][axis] -= cfl_val * (v[i, j, k][axis] - v[ni, nj, k][axis])
            v[i, j, k][other] = v[ni, nj, k][other]

        # Density BC (compile-time dispatch). WALL faces are excluded, as in
        # apply_NEE_flow_face_AB: the wall preset's zeroGradient ρ must not stomp
        # the wall cell's own density before NEE reads it.
        if ti.static(bc_is_fixed_rho and not bc_is_wall):
            if ti.static(face <= 1):
                rho[i, j, k] = rho_bc_profile[face][0, j, k]
            else:
                rho[i, j, k] = rho_bc_profile[face][i, 0, k]
        elif ti.static(bc_is_zero_grad_rho and not bc_is_wall):
            rho[i, j, k] = rho[ni, nj, k]
        elif ti.static(bc_is_convective_rho):
            u_conv_rho = conv_speed[face]
            if u_conv_rho <= 0:
                axis = ti.static(_face_axis(face))
                u_conv_rho = ti.abs(v[ni, nj, k][axis])
            cfl_rho = ti.min(u_conv_rho * conv_cfl[face], conv_cfl[face])
            rho[i, j, k] -= cfl_rho * (rho[i, j, k] - rho[ni, nj, k])

        nx, ny = f_comp[0].shape[0], f_comp[0].shape[1]
        if ti.static(bc_is_wall):
            # Wall BC: NEE for the 3 inflow directions, written at the WALL cell
            # (slot q after an even kernel, LR[q] after an odd one). The all-9
            # wall-cell write is MRT-unstable (linearized |λ| ≈ 1.14-1.16); the
            # writeinner variant is stable but 12% low vmax + asymmetric profile +
            # mass growth (ET BGK rho_mean → 1.037). The in3 variant is stable in
            # the model at both sizes (dom 0.9996/0.9997) — verify vmax.
            for q_idx in ti.static(range(3)):
                q = ti.static(D2Q9_INFLOW[face][q_idx])
                val = _nee_et_val(rho, f_comp, q, i, j, k, ni, nj, v, e9, LR, et_even, nx, ny, w9, EOS)
                if et_even:
                    ti.static(f_comp[q])[i, j] = val
                else:
                    ti.static(f_comp[LR[q]])[i, j] = val
        elif ti.static(bc_is_fixed_v):
            # Inlet (fixed velocity, not wall): Equilibrium Scheme for ALL 9
            # directions, mirroring AA (3-direction NEE seeds inlet checkerboard).
            ub = v[i, j, k]
            uv_b = ub.dot(ub)
            rho_b = rho[i, j, k]
            for q_idx in ti.static(range(9)):
                q = ti.static(q_idx)
                eu_b = e9[q].dot(ub)
                feq_bdy = 0.0
                if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    feq_bdy = w9[q] * rho_b + w9[q] * (3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
                else:
                    feq_bdy = rho_b * w9[q] * (1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
                if et_even:
                    ti.static(f_comp[q])[i, j] = feq_bdy
                else:
                    # Odd phase: write feq at the boundary cell, slot LR[q]. ET pull
                    # geometry: the next even kernel reads the inflow q-DDF of the
                    # interior cell (i+e_q) FROM (i,j), so both phases write at (i,j).
                    ti.static(f_comp[LR[q]])[i, j] = feq_bdy
        else:
            for q_idx in ti.static(range(3)):
                q = ti.static(D2Q9_INFLOW[face][q_idx])
                _apply_nee_inner_et(rho, f_comp, q, i, j, k, ni, nj, v, e9, LR, et_even, nx, ny, w9, EOS)


@ti.func
def apply_symmetric_flow_face_et(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    et_even: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
    e9: ti.template(),
    LR: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
):
    """Symmetric (mirror) BC for D2Q9 (ET post-kernel).
    """
    if solid[i, j, k] < 1.0:
        ni, nj = _neighbor(face, i, j)
        axis = ti.static(_face_axis(face))
        ti.static(_face_other_axis(face))
        v[i, j, k] = v[ni, nj, k]
        v[i, j, k][axis] = 0.0
        rho[i, j, k] = rho[ni, nj, k]
        for q_idx in ti.static(range(3)):
            q = ti.static(D2Q9_INFLOW[face][q_idx])
            _apply_nee_inner_et(rho, f_comp, q, i, j, k, ni, nj, v, e9, LR, et_even, nx, ny, w9, EOS)


@ti.func
def apply_corner_equilibrium_et(
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    et_even: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
    e9: ti.template(),
    LR: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
):
    """Set ALL 9 f directions to equilibrium at a corner cell (ET slots).
    The corner's ρ and v must already be set by face-wise BC processing. Writes
    DDF q to slot q (after an even kernel) or LR[q] (after an odd one).
    """
    ub = v[i, j, k]
    uv_b = ub.dot(ub)
    rho_b = rho[i, j, k]
    for q_idx in ti.static(range(9)):
        q = ti.static(q_idx)
        eu_b = e9[q].dot(ub)
        feq_bdy = 0.0
        if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            feq_bdy = w9[q] * rho_b + w9[q] * (3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
        else:
            feq_bdy = rho_b * w9[q] * (1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
        if et_even:
            ti.static(f_comp[q])[i, j] = feq_bdy
        else:
            ti.static(f_comp[LR[q]])[i, j] = feq_bdy


# D2Q9 NEBB (Non-Equilibrium Bounce-Back) flow boundary: bounce-back for walls,
# Zou/He velocity/pressure BC for inlets/outlets — f_missing = f_opposite +
# equilibrium correction. face must be compile-time (0-3).


@ti.func
def apply_NEBB_flow_face(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    v_BC: ti.template(),
    rho_BC: ti.template(),
    bc_is_wall: ti.template(),
    bc_is_inlet: ti.template(),
    bc_is_outlet: ti.template(),
    bc_is_pressure_inlet: ti.template() = False,
    bc_is_bouzidi: ti.template() = False,
    solid: ti.template() = None,
):
    """NEBB flow boundary for one face point (face compile-time, 0-3).
    """
    if ti.static(bc_is_wall):
        if ti.static(bc_is_bouzidi):
            _bouzidi_wall(face, i, j, k, rho, v, solid, f_comp)
        else:
            _nebb_wall(face, i, j, k, rho, v, f_comp)

    elif ti.static(bc_is_inlet):
        _nebb_inlet(face, i, j, k, rho, v, f_comp, v_BC)

    elif ti.static(bc_is_pressure_inlet):
        _nebb_pressure_inlet_2d(face, i, j, k, rho, v, f_comp, rho_BC)

    elif ti.static(bc_is_outlet):
        _nebb_outlet(face, i, j, k, rho, v, f_comp, rho_BC)


@ti.func
def _nebb_pressure_inlet_2d(
    face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32,
    rho: ti.template(), v: ti.template(), f_comp: ti.template(), rho_BC: ti.template(),
):
    ni, nj = _neighbor(face, i, j)
    rho_b = rho_BC[face]
    ub = v[ni, nj, k]
    un = v[ni, nj, k]
    uv_b = ub.dot(ub)
    uv_n = un.dot(un)
    rho[i, j, k] = rho_b
    v[i, j, k] = ub
    for q in ti.static(range(9)):
        eu_b = f_comp[q][i, j] * 0.0 + (q * 0.0)
        feq_b = 0.0
        feq_n = 0.0
        if ti.static(q == 0):
            feq_b = 4.0 / 9.0 * rho_b * (1.0 - 1.5 * uv_b)
            feq_n = 4.0 / 9.0 * rho[ni, nj, k] * (1.0 - 1.5 * uv_n)
        else:
            wq = 1.0 / 9.0 if q < 5 else 1.0 / 36.0
            ex = 0.0; ey = 0.0
            if ti.static(q == 1 or q == 5 or q == 8): ex = 1.0
            elif ti.static(q == 3 or q == 6 or q == 7): ex = -1.0
            if ti.static(q == 2 or q == 5 or q == 6): ey = 1.0
            elif ti.static(q == 4 or q == 7 or q == 8): ey = -1.0
            eu_b = ex * ub[0] + ey * ub[1]
            eu_n = ex * un[0] + ey * un[1]
            feq_b = wq * rho_b * (1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
            feq_n = wq * rho[ni, nj, k] * (1.0 + 3.0 * eu_n + 4.5 * eu_n * eu_n - 1.5 * uv_n)
        ti.static(f_comp[q])[i, j] = feq_b + (ti.static(f_comp[q])[ni, nj] - feq_n)
@ti.func
def _nebb_wall(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
):
    if ti.static(face == 0):
        rho_val = (
            f_comp[0][i, j]
            + f_comp[2][i, j]
            + f_comp[4][i, j]
            + 2.0 * (f_comp[3][i, j] + f_comp[6][i, j] + f_comp[7][i, j])
        )
        f_comp[1][i, j] = f_comp[3][i, j]
        f_comp[5][i, j] = f_comp[7][i, j] + 0.5 * (f_comp[4][i, j] - f_comp[2][i, j])
        f_comp[8][i, j] = f_comp[6][i, j] + 0.5 * (f_comp[2][i, j] - f_comp[4][i, j])
        rho[i, j, k] = rho_val
        v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
    elif ti.static(face == 1):
        rho_val = (
            f_comp[0][i, j]
            + f_comp[2][i, j]
            + f_comp[4][i, j]
            + 2.0 * (f_comp[1][i, j] + f_comp[5][i, j] + f_comp[8][i, j])
        )
        f_comp[3][i, j] = f_comp[1][i, j]
        f_comp[6][i, j] = f_comp[8][i, j] + 0.5 * (f_comp[4][i, j] - f_comp[2][i, j])
        f_comp[7][i, j] = f_comp[5][i, j] + 0.5 * (f_comp[2][i, j] - f_comp[4][i, j])
        rho[i, j, k] = rho_val
        v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
    elif ti.static(face == 2):
        # South wall: missing (inflow) directions are q2/q5/q6 (+y); q4/q7/q8 are
        # known post-streaming. Zou/He: f2=f4, f5=f7+½(f3−f1), f6=f8+½(f1−f3),
        # ρ = f0+f1+f3+2(f4+f7+f8). (an inverted read/write set was fixed here.)
        f_comp[2][i, j] = f_comp[4][i, j]
        f_comp[5][i, j] = f_comp[7][i, j] + 0.5 * (f_comp[3][i, j] - f_comp[1][i, j])
        f_comp[6][i, j] = f_comp[8][i, j] + 0.5 * (f_comp[1][i, j] - f_comp[3][i, j])
        rho_val = (
            f_comp[0][i, j]
            + f_comp[1][i, j]
            + f_comp[3][i, j]
            + 2.0 * (f_comp[4][i, j] + f_comp[7][i, j] + f_comp[8][i, j])
        )
        rho[i, j, k] = rho_val
        v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
    else:  # face 3
        # North wall: missing (inflow) directions are q4/q7/q8 (−y); q2/q5/q6 are
        # known post-streaming. Zou/He: f4=f2, f7=f5+½(f1−f3), f8=f6+½(f3−f1),
        # ρ = f0+f1+f3+2(f2+f5+f6).
        f_comp[4][i, j] = f_comp[2][i, j]
        f_comp[7][i, j] = f_comp[5][i, j] + 0.5 * (f_comp[1][i, j] - f_comp[3][i, j])
        f_comp[8][i, j] = f_comp[6][i, j] + 0.5 * (f_comp[3][i, j] - f_comp[1][i, j])
        rho_val = (
            f_comp[0][i, j]
            + f_comp[1][i, j]
            + f_comp[3][i, j]
            + 2.0 * (f_comp[2][i, j] + f_comp[5][i, j] + f_comp[6][i, j])
        )
        rho[i, j, k] = rho_val
        v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])


@ti.func
def _bouzidi_wall(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
):
    """Bouzidi interpolation bounce-back for curved walls.
    Wall distance q = 1 − solid, clamped to [BOUZIDI_Q_FLOOR, BOUZIDI_Q_CEIL]
    (util.constant); f_missing = q·f_opposite(x) + (1−q)·f_opposite(x + e_missing).
    The per-face missing/opposite/neighbour sets are shared with the verified AA
    implementation and the neighbour read is corner-safe (out-of-domain → q→1
    pure bounce-back). Density from the known directions + doubled opposites.
    """
    q = ti.min(BOUZIDI_Q_CEIL, ti.max(BOUZIDI_Q_FLOOR, 1.0 - solid[i, j, k]))
    rho_val = 0.0
    for q_idx in ti.static(range(9)):
        known = 1
        for m_idx in ti.static(range(3)):
            if ti.static(_D2Q9_NEBB_MISSING[face][m_idx] == q_idx):
                known = 0
        if known == 1:
            rho_val += ti.static(f_comp[q_idx])[i, j]
    for q_idx in ti.static(range(3)):
        q_miss = ti.static(_D2Q9_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D2Q9_NEBB_OPPOSITE[face][q_idx])
        rho_val += ti.static(f_comp[q_opp])[i, j]
        di = ti.static(_D2Q9_BOUZIDI_NB[face][q_idx][0])
        dj = ti.static(_D2Q9_BOUZIDI_NB[face][q_idx][1])
        nb_val = ti.static(f_comp[q_opp])[i, j]
        _nbx = i + di
        _nby = j + dj
        if 0 <= _nbx < f_comp[0].shape[0] and 0 <= _nby < f_comp[0].shape[1]:
            nb_val = ti.static(f_comp[q_opp])[_nbx, _nby]
        ti.static(f_comp[q_miss])[i, j] = q * ti.static(f_comp[q_opp])[i, j] + (1.0 - q) * nb_val
    rho[i, j, k] = rho_val
    v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])


@ti.func
def _nebb_inlet(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    v_BC: ti.template(),
):
    """NEBB inlet: Zou/He velocity BC — velocity from v_BC, density from the mass
    flux, missing directions via bounce-back + equilibrium correction."""
    v[i, j, k] = v_BC[face]
    u = v[i, j, k][0]
    w = v[i, j, k][1]

    if ti.static(face == 0):
        rho_val = (
            f_comp[0][i, j]
            + f_comp[2][i, j]
            + f_comp[4][i, j]
            + 2.0 * (f_comp[3][i, j] + f_comp[6][i, j] + f_comp[7][i, j])
        ) / (1.0 - u)
        f_comp[1][i, j] = f_comp[3][i, j] + 2.0 / 3.0 * rho_val * u
        f_comp[5][i, j] = (
            f_comp[7][i, j]
            + 0.5 * (f_comp[4][i, j] - f_comp[2][i, j])
            + 1.0 / 6.0 * rho_val * u
            + 0.5 * rho_val * w
        )
        f_comp[8][i, j] = (
            f_comp[6][i, j]
            + 0.5 * (f_comp[2][i, j] - f_comp[4][i, j])
            + 1.0 / 6.0 * rho_val * u
            - 0.5 * rho_val * w
        )
        rho[i, j, k] = rho_val
    elif ti.static(face == 1):
        rho_val = (
            f_comp[0][i, j]
            + f_comp[2][i, j]
            + f_comp[4][i, j]
            + 2.0 * (f_comp[1][i, j] + f_comp[5][i, j] + f_comp[8][i, j])
        ) / (1.0 + u)
        f_comp[3][i, j] = f_comp[1][i, j] - 2.0 / 3.0 * rho_val * u
        # Hecht-Harting tangential terms (±ρw/2) — previously omitted on this
        # face (wrong for oblique inflow; matches face 0 and the AA inlet).
        f_comp[6][i, j] = (
            f_comp[8][i, j]
            + 0.5 * (f_comp[4][i, j] - f_comp[2][i, j])
            - 1.0 / 6.0 * rho_val * u
            + 0.5 * rho_val * w
        )
        f_comp[7][i, j] = (
            f_comp[5][i, j]
            + 0.5 * (f_comp[2][i, j] - f_comp[4][i, j])
            - 1.0 / 6.0 * rho_val * u
            - 0.5 * rho_val * w
        )
        rho[i, j, k] = rho_val
    elif ti.static(face == 2):
        rho_val = (
            f_comp[0][i, j]
            + f_comp[1][i, j]
            + f_comp[3][i, j]
            + 2.0 * (f_comp[4][i, j] + f_comp[7][i, j] + f_comp[8][i, j])
        ) / (1.0 - w)
        f_comp[2][i, j] = f_comp[4][i, j] + 2.0 / 3.0 * rho_val * w
        f_comp[5][i, j] = (
            f_comp[7][i, j]
            + 0.5 * (f_comp[3][i, j] - f_comp[1][i, j])
            + 1.0 / 6.0 * rho_val * w
            + 0.5 * rho_val * u
        )
        f_comp[6][i, j] = (
            f_comp[8][i, j]
            + 0.5 * (f_comp[1][i, j] - f_comp[3][i, j])
            + 1.0 / 6.0 * rho_val * w
            - 0.5 * rho_val * u
        )
        rho[i, j, k] = rho_val
    else:  # face 3
        rho_val = (
            f_comp[0][i, j]
            + f_comp[1][i, j]
            + f_comp[3][i, j]
            + 2.0 * (f_comp[2][i, j] + f_comp[5][i, j] + f_comp[6][i, j])
        ) / (1.0 + w)
        f_comp[4][i, j] = f_comp[2][i, j] - 2.0 / 3.0 * rho_val * w
        # Hecht-Harting tangential terms (±ρu/2) — previously omitted on this
        # face (wrong for oblique inflow; matches face 2 and the AA inlet).
        f_comp[7][i, j] = (
            f_comp[5][i, j]
            + 0.5 * (f_comp[1][i, j] - f_comp[3][i, j])
            - 0.5 * rho_val * u
            - 1.0 / 6.0 * rho_val * w
        )
        f_comp[8][i, j] = (
            f_comp[6][i, j]
            + 0.5 * (f_comp[3][i, j] - f_comp[1][i, j])
            + 0.5 * rho_val * u
            - 1.0 / 6.0 * rho_val * w
        )
        rho[i, j, k] = rho_val


@ti.func
def _nebb_outlet(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    rho_BC: ti.template(),
):
    """NEBB outlet: Zou/He pressure BC — density from rho_BC, velocity from the
    momentum flux, missing directions via bounce-back + equilibrium correction."""
    if ti.static(face == 0):
        rho_val = rho_BC[face]
        # Zou/He pressure BC (left): u_x = 1 − S/ρ, S = Σ_other + 2Σ_opp
        # (sign matters: the mirrored form is wrong).
        u = (
            1.0
            - (
                2.0 * (f_comp[3][i, j] + f_comp[6][i, j] + f_comp[7][i, j])
                + f_comp[0][i, j]
                + f_comp[2][i, j]
                + f_comp[4][i, j]
            )
            / rho_val
        )
        f_comp[1][i, j] = f_comp[3][i, j] + 2.0 / 3.0 * rho_val * u
        f_comp[5][i, j] = (
            f_comp[7][i, j] + 0.5 * (f_comp[4][i, j] - f_comp[2][i, j]) + 1.0 / 6.0 * rho_val * u
        )
        f_comp[8][i, j] = (
            f_comp[6][i, j] + 0.5 * (f_comp[2][i, j] - f_comp[4][i, j]) + 1.0 / 6.0 * rho_val * u
        )
        v[i, j, k] = ti.Vector([u, 0.0, 0.0])
        rho[i, j, k] = rho_val
    elif ti.static(face == 1):
        rho_val = rho_BC[face]
        # Zou/He pressure BC (right): u_x = −1 + S/ρ (sign mirrored vs left).
        u = (
            -1.0
            + (
                2.0 * (f_comp[1][i, j] + f_comp[5][i, j] + f_comp[8][i, j])
                + f_comp[0][i, j]
                + f_comp[2][i, j]
                + f_comp[4][i, j]
            )
            / rho_val
        )
        f_comp[3][i, j] = f_comp[1][i, j] - 2.0 / 3.0 * rho_val * u
        f_comp[6][i, j] = (
            f_comp[8][i, j] + 0.5 * (f_comp[4][i, j] - f_comp[2][i, j]) - 1.0 / 6.0 * rho_val * u
        )
        f_comp[7][i, j] = (
            f_comp[5][i, j] + 0.5 * (f_comp[2][i, j] - f_comp[4][i, j]) - 1.0 / 6.0 * rho_val * u
        )
        v[i, j, k] = ti.Vector([u, 0.0, 0.0])
        rho[i, j, k] = rho_val
    elif ti.static(face == 2):
        rho_val = rho_BC[face]
        # Zou/He pressure BC (bottom): u_y = 1 − S/ρ.
        w = (
            1.0
            - (
                2.0 * (f_comp[4][i, j] + f_comp[7][i, j] + f_comp[8][i, j])
                + f_comp[0][i, j]
                + f_comp[1][i, j]
                + f_comp[3][i, j]
            )
            / rho_val
        )
        f_comp[2][i, j] = f_comp[4][i, j] + 2.0 / 3.0 * rho_val * w
        f_comp[5][i, j] = (
            f_comp[7][i, j] + 0.5 * (f_comp[3][i, j] - f_comp[1][i, j]) + 1.0 / 6.0 * rho_val * w
        )
        f_comp[6][i, j] = (
            f_comp[8][i, j] + 0.5 * (f_comp[1][i, j] - f_comp[3][i, j]) + 1.0 / 6.0 * rho_val * w
        )
        v[i, j, k] = ti.Vector([0.0, w, 0.0])
        rho[i, j, k] = rho_val
    else:  # face 3
        rho_val = rho_BC[face]
        # Zou/He pressure BC (top): u_y = −1 + S/ρ.
        w = (
            -1.0
            + (
                2.0 * (f_comp[2][i, j] + f_comp[5][i, j] + f_comp[6][i, j])
                + f_comp[0][i, j]
                + f_comp[1][i, j]
                + f_comp[3][i, j]
            )
            / rho_val
        )
        f_comp[4][i, j] = f_comp[2][i, j] - 2.0 / 3.0 * rho_val * w
        f_comp[7][i, j] = (
            f_comp[5][i, j] + 0.5 * (f_comp[1][i, j] - f_comp[3][i, j]) - 1.0 / 6.0 * rho_val * w
        )
        f_comp[8][i, j] = (
            f_comp[6][i, j] + 0.5 * (f_comp[3][i, j] - f_comp[1][i, j]) - 1.0 / 6.0 * rho_val * w
        )
        v[i, j, k] = ti.Vector([0.0, w, 0.0])
        rho[i, j, k] = rho_val


# D2Q9 NEBB AA — Non-Equilibrium Bounce-Back for the AA single buffer (ported
# from LBM3D's D3Q19 version). AA storage: after an even substep the live value of
# direction q at (i,j) sits in slot LR[q], after an odd substep in slot q — every
# read/write below is phase-aware via _aa_read_d2q9 / _aa_write_d2q9.
# Unconditionally reading f_comp[q] (as the AB functions do) corrupts the boundary
# density/momentum sums and AA NEBB diverges.
# Zou/He (Hecht & Harting): f_m = f_opp + tang_corr(m) + vel_term(m), with
#   tang_corr(m) = (1/2)·Σ_{j: c_j·n=0} f_j·(t_i·c_j),  i = opposite(m)
#   vel_term(m)  = −6·w_i·ρ·(c_i·u) − (ρ/3)·(t_i·u),   t_i = c_i − (c_i·n)·n
#   ρ = Σ_other + 2·Σ_opp.
# Reproduces the AB formulas exactly on faces 0/2 and adds the tangential terms
# on faces 1/3 (the AB hand-written diagonals omit them; matching LBM3D).

_D2Q9_E = [
    (0, 0), (1, 0), (0, 1), (-1, 0), (0, -1),
    (1, 1), (-1, 1), (-1, -1), (1, -1),
]
_D2Q9_W = [4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
           1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0]

_D2Q9_NEBB_MISSING = [
    [1, 5, 8],   # face 0 (left,  x=0):     +x inflow
    [3, 6, 7],   # face 1 (right, x=nx-1):  -x inflow
    [2, 5, 6],   # face 2 (bottom, y=0):    +y inflow
    [4, 7, 8],   # face 3 (top,   y=ny-1):  -y inflow
]
_D2Q9_NEBB_OPPOSITE = [
    [3, 7, 6],
    [1, 8, 5],
    [4, 7, 8],
    [2, 5, 6],
]
_D2Q9_NEBB_NORMAL = [(-1, 0), (1, 0), (0, -1), (0, 1)]

_D2Q9_NEBB_TANG = []
for _face in range(4):
    _n = _D2Q9_NEBB_NORMAL[_face]
    _face_tab = []
    for _q_miss in _D2Q9_NEBB_MISSING[_face]:
        _q_i = _D2Q9_NEBB_OPPOSITE[_face][_D2Q9_NEBB_MISSING[_face].index(_q_miss)]
        _c_i = _D2Q9_E[_q_i]
        _ci_dot_n = _c_i[0] * _n[0] + _c_i[1] * _n[1]
        _t_i = (_c_i[0] - _ci_dot_n * _n[0], _c_i[1] - _ci_dot_n * _n[1])
        _pairs = []
        for _j in range(9):
            _c_j = _D2Q9_E[_j]
            _cj_dot_n = _c_j[0] * _n[0] + _c_j[1] * _n[1]
            if abs(_cj_dot_n) < EPS:  # tangential to the face (known after streaming)
                _coeff = _t_i[0] * _c_j[0] + _t_i[1] * _c_j[1]
                if _coeff != 0:
                    _pairs.append((_j, _coeff))
        _face_tab.append(_pairs)
    _D2Q9_NEBB_TANG.append(_face_tab)


@ti.func
def _aa_read_d2q9(
    f_comp: ti.template(),
    LR: ti.template(),
    q: ti.template(),
    i: ti.i32,
    j: ti.i32,
    even_step: ti.i32,
) -> ti.f32:
    val = 0.0
    if even_step:
        if ti.static(q == 0): val = f_comp[0][i, j]
        elif ti.static(q == 1): val = f_comp[3][i, j]
        elif ti.static(q == 2): val = f_comp[4][i, j]
        elif ti.static(q == 3): val = f_comp[1][i, j]
        elif ti.static(q == 4): val = f_comp[2][i, j]
        elif ti.static(q == 5): val = f_comp[7][i, j]
        elif ti.static(q == 6): val = f_comp[8][i, j]
        elif ti.static(q == 7): val = f_comp[5][i, j]
        else: val = f_comp[6][i, j]
    else:
        if ti.static(q == 0): val = f_comp[0][i, j]
        elif ti.static(q == 1): val = f_comp[1][i, j]
        elif ti.static(q == 2): val = f_comp[2][i, j]
        elif ti.static(q == 3): val = f_comp[3][i, j]
        elif ti.static(q == 4): val = f_comp[4][i, j]
        elif ti.static(q == 5): val = f_comp[5][i, j]
        elif ti.static(q == 6): val = f_comp[6][i, j]
        elif ti.static(q == 7): val = f_comp[7][i, j]
        else: val = f_comp[8][i, j]
    return val


@ti.func
def _aa_write_val(
    f_comp: ti.template(),
    q: ti.template(),
    x: ti.i32,
    y: ti.i32,
    even_step: ti.i32,
    val,
):
    """Write physical DDF q to (x, y) in this substep's storage slot.
    Odd substep: identity slot. Even substep: the interleaved layout stores q
    at the slot of its opposite direction (compile-time-expanded chain)."""
    if even_step:
        if ti.static(q == 0): f_comp[0][x, y] = val
        elif ti.static(q == 1): f_comp[3][x, y] = val
        elif ti.static(q == 2): f_comp[4][x, y] = val
        elif ti.static(q == 3): f_comp[1][x, y] = val
        elif ti.static(q == 4): f_comp[2][x, y] = val
        elif ti.static(q == 5): f_comp[7][x, y] = val
        elif ti.static(q == 6): f_comp[8][x, y] = val
        elif ti.static(q == 7): f_comp[5][x, y] = val
        else: f_comp[6][x, y] = val
    else:
        ti.static(f_comp[q])[x, y] = val


@ti.func
def _aa_neighbor_cell(
    q: ti.template(),
    i: ti.i32,
    j: ti.i32,
):
    wi = i
    wj = j
    if ti.static(q == 1): wi = i + 1
    elif ti.static(q == 2): wj = j + 1
    elif ti.static(q == 3): wi = i - 1
    elif ti.static(q == 4): wj = j - 1
    elif ti.static(q == 5): wi = i + 1; wj = j + 1
    elif ti.static(q == 6): wi = i - 1; wj = j + 1
    elif ti.static(q == 7): wi = i - 1; wj = j - 1
    elif ti.static(q == 8): wi = i + 1; wj = j - 1
    return wi, wj


@ti.func
def _aa_write_d2q9(
    f_comp: ti.template(),
    LR: ti.template(),
    q: ti.template(),
    i: ti.i32,
    j: ti.i32,
    even_step: ti.i32,
    val,
    write_neighbor: ti.template() = False,
):
    _aa_write_val(f_comp, q, i, j, even_step, val)
    if ti.static(write_neighbor):
        if even_step:
            wi, wj = _aa_neighbor_cell(q, i, j)
            if 0 <= wi < f_comp[0].shape[0] and 0 <= wj < f_comp[0].shape[1]:
                _aa_write_val(f_comp, q, wi, wj, even_step, val)


@ti.func
def _nebb_rho_2d_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    f_comp: ti.template(),
    LR: ti.template(),
    even_step: ti.i32,
) -> ti.f32:
    rho_val = 0.0
    for q in ti.static(range(9)):
        if ti.static(q not in _D2Q9_NEBB_MISSING[face]):
            rho_val += _aa_read_d2q9(f_comp, LR, q, i, j, even_step)
    for q_idx in ti.static(range(3)):
        q_opp = ti.static(_D2Q9_NEBB_OPPOSITE[face][q_idx])
        rho_val += _aa_read_d2q9(f_comp, LR, q_opp, i, j, even_step)
    return rho_val


@ti.func
def _nebb_tangential_correction_2d_AA(
    face: ti.template(),
    q_idx: ti.template(),
    i: ti.i32,
    j: ti.i32,
    f_comp: ti.template(),
    LR: ti.template(),
    even_step: ti.i32,
) -> ti.f32:
    corr = 0.0
    for pair in ti.static(_D2Q9_NEBB_TANG[face][q_idx]):
        jj = ti.static(pair[0])
        coeff = ti.static(pair[1])
        corr += coeff * _aa_read_d2q9(f_comp, LR, jj, i, j, even_step)
    return 0.5 * corr


@ti.func
def _nebb_velocity_term_2d(
    face: ti.template(),
    q_idx: ti.template(),
    rho_val: ti.f32,
    u: ti.template(),
) -> ti.f32:
    q_i = ti.static(_D2Q9_NEBB_OPPOSITE[face][q_idx])
    ex = ti.static(_D2Q9_E[q_i][0])
    ey = ti.static(_D2Q9_E[q_i][1])
    n = ti.static(_D2Q9_NEBB_NORMAL[face])
    ci_dot_n = ti.static(ex * n[0] + ey * n[1])
    tx = ti.static(ex - ci_dot_n * n[0])
    ty = ti.static(ey - ci_dot_n * n[1])
    ci_dot_u = ex * u[0] + ey * u[1]
    t_dot_u = tx * u[0] + ty * u[1]
    return (
        -6.0 * ti.static(_D2Q9_W[q_i]) * rho_val * ci_dot_u
        - (rho_val / 3.0) * t_dot_u
    )


@ti.func
def _nebb_wall_2d_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    even_step: ti.i32,
    LR: ti.template(),
):
    """NEBB wall for AA mode: bounce-back fill for 3 missing D2Q9 directions.
    Writes are phase-aware; reads use the live slot of the substep."""
    for q_idx in ti.static(range(3)):
        q_miss = ti.static(_D2Q9_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D2Q9_NEBB_OPPOSITE[face][q_idx])
        opp_val = _aa_read_d2q9(f_comp, LR, q_opp, i, j, even_step)
        tang_corr = _nebb_tangential_correction_2d_AA(
            face, q_idx, i, j, f_comp, LR, even_step
        )
        _aa_write_d2q9(f_comp, LR, q_miss, i, j, even_step, opp_val + tang_corr)
    rho[i, j, k] = _nebb_rho_2d_AA(face, i, j, f_comp, LR, even_step)
    v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])


@ti.func
def _nebb_inlet_2d_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    v_BC: ti.template(),
    even_step: ti.i32,
    LR: ti.template(),
):
    v_known = v_BC[face]
    v[i, j, k] = v_known
    sigma_other = 0.0
    sigma_opp = 0.0
    for q in ti.static(range(9)):
        if ti.static(q not in _D2Q9_NEBB_MISSING[face]):
            if ti.static(q in _D2Q9_NEBB_OPPOSITE[face]):
                sigma_opp += _aa_read_d2q9(f_comp, LR, q, i, j, even_step)
            else:
                sigma_other += _aa_read_d2q9(f_comp, LR, q, i, j, even_step)
    u_norm = 0.0
    if ti.static(face == 0):
        u_norm = v_known[0]
    elif ti.static(face == 1):
        u_norm = -v_known[0]
    elif ti.static(face == 2):
        u_norm = v_known[1]
    else:
        u_norm = -v_known[1]
    rho_val = (sigma_other + 2.0 * sigma_opp) / (1.0 - u_norm)
    rho[i, j, k] = rho_val
    for q_idx in ti.static(range(3)):
        q_miss = ti.static(_D2Q9_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D2Q9_NEBB_OPPOSITE[face][q_idx])
        opp_val = _aa_read_d2q9(f_comp, LR, q_opp, i, j, even_step)
        tang_corr = _nebb_tangential_correction_2d_AA(
            face, q_idx, i, j, f_comp, LR, even_step
        )
        vel_term = _nebb_velocity_term_2d(face, q_idx, rho_val, v_known)
        # Variant A write (KEPT, measured 2026-12-21): the neighbour write is
        # deliberately OFF at the inlet -- turning it on measured a 244 %
        # interior-flux deviation on MRT+AA.  The outlet keeps variant B.
        _aa_write_d2q9(
            f_comp, LR, q_miss, i, j, even_step,
            opp_val + tang_corr + vel_term,
            write_neighbor=False,
        )


@ti.func
def _nebb_outlet_2d_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    rho_BC: ti.template(),
    even_step: ti.i32,
    LR: ti.template(),
):
    """NEBB outlet for AA mode: Zou/He pressure BC for D2Q9.
    ρ fixed; normal velocity from momentum flux; 3 missing dirs filled."""
    rho_val = rho_BC[face]
    sigma_other = 0.0
    sigma_opp = 0.0
    for q in ti.static(range(9)):
        if ti.static(q not in _D2Q9_NEBB_MISSING[face]):
            if ti.static(q in _D2Q9_NEBB_OPPOSITE[face]):
                sigma_opp += _aa_read_d2q9(f_comp, LR, q, i, j, even_step)
            else:
                sigma_other += _aa_read_d2q9(f_comp, LR, q, i, j, even_step)
    S = sigma_other + 2.0 * sigma_opp
    if ti.static(face == 0):
        u_norm = 1.0 - S / rho_val
        v[i, j, k] = ti.Vector([u_norm, 0.0, 0.0])
    elif ti.static(face == 1):
        u_norm = -1.0 + S / rho_val
        v[i, j, k] = ti.Vector([u_norm, 0.0, 0.0])
    elif ti.static(face == 2):
        v_norm = 1.0 - S / rho_val
        v[i, j, k] = ti.Vector([0.0, v_norm, 0.0])
    else:
        v_norm = -1.0 + S / rho_val
        v[i, j, k] = ti.Vector([0.0, v_norm, 0.0])
    v_known = v[i, j, k]
    rho[i, j, k] = rho_val
    for q_idx in ti.static(range(3)):
        q_miss = ti.static(_D2Q9_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D2Q9_NEBB_OPPOSITE[face][q_idx])
        opp_val = _aa_read_d2q9(f_comp, LR, q_opp, i, j, even_step)
        tang_corr = _nebb_tangential_correction_2d_AA(
            face, q_idx, i, j, f_comp, LR, even_step
        )
        vel_term = _nebb_velocity_term_2d(face, q_idx, rho_val, v_known)
        # Variant B write (KEPT, measured 2026-12-21): even steps ALSO deliver
        # the reconstructed value into the interior neighbour's LR[q] slot, so
        # the neighbour sees the same BC value on both substeps.  After the
        # clamp fix, variant A measures a 1422.99 % interior-flux deviation on
        # MRT+AA vs 3.35 % for variant B -- do not "simplify" it back.
        _aa_write_d2q9(
            f_comp, LR, q_miss, i, j, even_step,
            opp_val + tang_corr + vel_term,
            write_neighbor=True,
        )


@ti.func
def apply_NEBB_flow_face_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    v_BC: ti.template(),
    rho_BC: ti.template(),
    bc_is_wall: ti.template(),
    bc_is_inlet: ti.template(),
    bc_is_outlet: ti.template(),
    bc_is_pressure_inlet: ti.template(),
    even_step: ti.i32,
    LR: ti.template(),
):
    """NEBB flow boundary for one D2Q9 face point (AA mode).
    Wall: bounce-back. Inlet: Zou/He velocity. Outlet: Zou/He pressure.
    Uses even/odd write pattern to maintain AA consistency."""
    if ti.static(bc_is_wall):
        _nebb_wall_2d_AA(face, i, j, k, rho, v, f_comp, even_step, LR)
    elif ti.static(bc_is_inlet):
        _nebb_inlet_2d_AA(face, i, j, k, rho, v, f_comp, v_BC, even_step, LR)
    elif ti.static(bc_is_pressure_inlet):
        _nebb_pressure_inlet_2d_AA(face, i, j, k, rho, v, f_comp, rho_BC, even_step, LR)
    elif ti.static(bc_is_outlet):
        _nebb_outlet_2d_AA(face, i, j, k, rho, v, f_comp, rho_BC, even_step, LR)


@ti.func
def _nebb_pressure_inlet_2d_AA(
    face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32,
    rho: ti.template(), v: ti.template(), f_comp: ti.template(), rho_BC: ti.template(),
    even_step: ti.i32, LR: ti.template(),
):
    rho_val = rho_BC[face]
    sigma_other = 0.0
    sigma_opp = 0.0
    for q in ti.static(range(9)):
        if ti.static(q not in _D2Q9_NEBB_MISSING[face]):
            if ti.static(q in _D2Q9_NEBB_OPPOSITE[face]):
                sigma_opp += _aa_read_d2q9(f_comp, LR, q, i, j, even_step)
            else:
                sigma_other += _aa_read_d2q9(f_comp, LR, q, i, j, even_step)
    S = sigma_other + 2.0 * sigma_opp
    if ti.static(face == 0):
        v[i, j, k] = ti.Vector([1.0 - S / rho_val, 0.0, 0.0])
    elif ti.static(face == 1):
        v[i, j, k] = ti.Vector([-1.0 + S / rho_val, 0.0, 0.0])
    elif ti.static(face == 2):
        v[i, j, k] = ti.Vector([0.0, 1.0 - S / rho_val, 0.0])
    else:
        v[i, j, k] = ti.Vector([0.0, -1.0 + S / rho_val, 0.0])
    rho[i, j, k] = rho_val
    for q_idx in ti.static(range(3)):
        q_miss = ti.static(_D2Q9_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D2Q9_NEBB_OPPOSITE[face][q_idx])
        opp_val = _aa_read_d2q9(f_comp, LR, q_opp, i, j, even_step)
        tang_corr = _nebb_tangential_correction_2d_AA(face, q_idx, i, j, f_comp, LR, even_step)
        vel_term = _nebb_velocity_term_2d(face, q_idx, rho_val, v[i, j, k])
        _aa_write_d2q9(f_comp, LR, q_miss, i, j, even_step, opp_val + tang_corr + vel_term)


# D2Q9 BOUZIDI AA — the AB _bouzidi_wall interpolation on AA single-buffer
# storage. Per missing direction m: f_m = q·f_opp(wall cell) +
# (1−q)·f_opp(interior neighbour), q = min(0.99, max(0.01, 1 − solid)). Reads and
# writes are phase-aware via _aa_read_d2q9 / _aa_write_d2q9 (own slot only: the
# interior neighbour gets the boundary cell's post-collision value through the
# kernel's streaming write, so walls need no variant-B neighbour write).
# Per-face interior-neighbour offsets (the (1−q) read node is wall_cell +
# e_missing, so the entry paired with missing q reads f_opposite at x_b + e_q):
#   face 0 (miss 1,5,8):  (i+1,j)  (i+1,j+1)  (i+1,j-1)
#   face 1 (miss 3,6,7):  (i-1,j)  (i-1,j+1)  (i-1,j-1)
#   face 2 (miss 2,5,6):  (i,j+1)  (i+1,j+1)  (i-1,j+1)
#   face 3 (miss 4,7,8):  (i,j-1)  (i-1,j-1)  (i+1,j-1)
# The two diagonal offsets of faces 0/2/3 were once pairwise swapped (each
# missing direction read the opposite diagonal's link) — invisible in
# x-translation-invariant channel validation, an asymmetric lateral bias else.
_D2Q9_BOUZIDI_NB = [
    [(1, 0), (1, 1), (1, -1)],
    [(-1, 0), (-1, 1), (-1, -1)],
    [(0, 1), (1, 1), (-1, 1)],
    [(0, -1), (-1, -1), (1, -1)],
]

# 待办（大型重构，未解决）：①边界施加按格点×方向铺开，分支树深，能否改为按
#   「面×类型」分派的小内核族？②每个 @ti.func 分支组合都会实例化编译，BC 组合
#   多时 JIT 时间显著，重构方向是减少 ti.static 分支维度。实测
#   （scripts/bench/bench_bc_jit_cost.py，2D 20x10 AB CPU）：各 BC 模型首步 JIT
#   3.8-4.8 s（首个模型付全管线，增量 0.2-0.9 s/模型），稳态 1.2-1.5 ms/步；
#   5 模型矩阵合计增量 ~2-3 s，存在但非主导项，3D 多组合矩阵里更小。
@ti.func
def _bouzidi_wall_2d_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    even_step: ti.i32,
    LR: ti.template(),
):
    """Bouzidi interpolation bounce-back for one D2Q9 wall point (AA mode).
    Same formula as the AB _bouzidi_wall with phase-aware AA reads/writes. The
    interior-neighbour read is corner-safe: outside the domain (only at corners)
    the wall cell's own opposite value is used (q → 1, pure bounce-back)."""
    q = ti.min(BOUZIDI_Q_CEIL, ti.max(BOUZIDI_Q_FLOOR, 1.0 - solid[i, j, k]))
    for q_idx in ti.static(range(3)):
        q_miss = ti.static(_D2Q9_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D2Q9_NEBB_OPPOSITE[face][q_idx])
        di = ti.static(_D2Q9_BOUZIDI_NB[face][q_idx][0])
        dj = ti.static(_D2Q9_BOUZIDI_NB[face][q_idx][1])
        opp_val = _aa_read_d2q9(f_comp, LR, q_opp, i, j, even_step)
        nb_val = opp_val
        _nbx = i + di
        _nby = j + dj
        if 0 <= _nbx < f_comp[0].shape[0] and 0 <= _nby < f_comp[0].shape[1]:
            nb_val = _aa_read_d2q9(f_comp, LR, q_opp, _nbx, _nby, even_step)
        _aa_write_d2q9(
            f_comp, LR, q_miss, i, j, even_step,
            q * opp_val + (1.0 - q) * nb_val,
        )
    rho[i, j, k] = _nebb_rho_2d_AA(face, i, j, f_comp, LR, even_step)
    v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])


@ti.func
def apply_BOUZIDI_flow_face_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    even_step: ti.i32,
    LR: ti.template(),
):
    _bouzidi_wall_2d_AA(face, i, j, k, rho, v, solid, f_comp, even_step, LR)


# D2Q9 Regularized BC — stress-based reconstruction (Guo 2002). Inflow directions
# are rebuilt from the neighbour's non-equilibrium stress tensor, which blends
# non-equilibrium smoothly across all directions (more stable than NEE):
# f_bc[q] = feq(ρ_bc, u_bc) + w_q * (Π^neq : (e_q e_q − cs² I)) / (2·cs⁴).
# As in Palabos RegularizedBoundary and OpenLB regularizedBC.


@ti.func
def apply_regularized_flow_face(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    v_bc_profile: ti.template(),
    rho_bc_profile: ti.template(),
    rho_BC: ti.template(),
    bc_is_fixed_v: ti.template(),
    bc_is_zero_grad_v: ti.template(),
    bc_is_convective_v: ti.template(),
    bc_is_fixed_rho: ti.template(),
    bc_is_zero_grad_rho: ti.template(),
    bc_is_convective_rho: ti.template(),
    bc_is_wall: ti.template(),
    conv_speed: ti.template(),
    conv_alpha: ti.template(),
    e9: ti.template(),
    LR: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
):
    """Regularized BC — stress-based reconstruction for D2Q9.
    face must be compile-time (0-3). Reconstructs inflow directions using
    non-equilibrium stress tensor from the interior neighbor."""
    if solid[i, j, k] < 1.0:
        ni, nj = _neighbor(face, i, j)

        if ti.static(bc_is_fixed_v):
            if ti.static(face <= 1):
                v[i, j, k] = v_bc_profile[face][0, j, k]
            else:
                v[i, j, k] = v_bc_profile[face][i, 0, k]
        elif ti.static(bc_is_zero_grad_v):
            v[i, j, k] = v[ni, nj, k]
        elif ti.static(bc_is_convective_v):
            axis = ti.static(_face_axis(face))
            other = ti.static(_face_other_axis(face))
            u_conv = conv_speed[face]
            if u_conv <= 0:
                u_conv = ti.abs(v[ni, nj, k][axis])
            alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
            v[i, j, k][axis] -= alpha_v * (v[i, j, k][axis] - v[ni, nj, k][axis])
            v[i, j, k][other] = v[ni, nj, k][other]

        if ti.static(bc_is_fixed_rho):
            if ti.static(face == 0):
                rho[i, j, k] = rho_bc_profile[0][0, j, k]
            else:
                rho[i, j, k] = rho_BC[face]
        elif ti.static(bc_is_zero_grad_rho):
            rho[i, j, k] = rho[ni, nj, k]
        elif ti.static(bc_is_convective_rho):
            rho[i, j, k] -= conv_alpha[face] * (rho[i, j, k] - rho[ni, nj, k])

        rho_nb = 0.0
        u_nb_x = 0.0
        u_nb_y = 0.0
        Pxx = 0.0
        Pxy = 0.0
        Pyy = 0.0
        for q in ti.static(range(9)):
            fq = ti.static(f_comp[q])[ni, nj]
            ex = e9[q][0]
            ey = e9[q][1]
            rho_nb += fq
            u_nb_x += fq * ex
            u_nb_y += fq * ey
            Pxx += fq * ex * ex
            Pxy += fq * ex * ey
            Pyy += fq * ey * ey

        u_nb_x = u_nb_x / ti.max(rho_nb, 1e-20)
        u_nb_y = u_nb_y / ti.max(rho_nb, 1e-20)

        cs2 = 1.0 / 3.0
        Peq_xx = rho_nb * u_nb_x * u_nb_x + rho_nb * cs2
        Peq_xy = rho_nb * u_nb_x * u_nb_y
        Peq_yy = rho_nb * u_nb_y * u_nb_y + rho_nb * cs2

        Pneq_xx = Pxx - Peq_xx
        Pneq_xy = Pxy - Peq_xy
        Pneq_yy = Pyy - Peq_yy

        rho_bc = rho[i, j, k]
        ubx = v[i, j, k][0]
        uby = v[i, j, k][1]
        uv = ubx * ubx + uby * uby
        inv_2cs4 = 4.5  # 1 / (2*cs⁴) = 1 / (2/9) = 4.5

        for q_idx in ti.static(range(3)):
            q = ti.static(D2Q9_INFLOW[face][q_idx])
            ex = e9[q][0]
            ey = e9[q][1]
            eu = ex * ubx + ey * uby

            feq_q = 0.0
            if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                feq_q = w9[q] * rho_bc + w9[q] * (3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
            else:
                feq_q = rho_bc * w9[q] * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)

            fnq_q = (
                w9[q]
                * inv_2cs4
                * (Pneq_xx * (ex * ex - cs2) + 2.0 * Pneq_xy * ex * ey + Pneq_yy * (ey * ey - cs2))
            )

            ti.static(f_comp[q])[i, j] = feq_q + fnq_q


@ti.func
def apply_regularized_flow_face_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    v_bc_profile: ti.template(),
    rho_bc_profile: ti.template(),
    rho_BC: ti.template(),
    bc_is_fixed_v: ti.template(),
    bc_is_zero_grad_v: ti.template(),
    bc_is_convective_v: ti.template(),
    bc_is_fixed_rho: ti.template(),
    bc_is_zero_grad_rho: ti.template(),
    bc_is_convective_rho: ti.template(),
    bc_is_wall: ti.template(),
    conv_speed: ti.template(),
    conv_alpha: ti.template(),
    even_step: ti.i32,
    e9: ti.template(),
    LR: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
):
    """Regularized BC for AA (Even-Odd) streaming — stress-based reconstruction.
    """
    if solid[i, j, k] < 1.0:
        ni, nj = _neighbor(face, i, j)

        if ti.static(bc_is_fixed_v):
            if ti.static(face <= 1):
                v[i, j, k] = v_bc_profile[face][0, j, k]
            else:
                v[i, j, k] = v_bc_profile[face][i, 0, k]
        elif ti.static(bc_is_zero_grad_v):
            v[i, j, k] = v[ni, nj, k]
        elif ti.static(bc_is_convective_v):
            axis = ti.static(_face_axis(face))
            other = ti.static(_face_other_axis(face))
            u_conv = conv_speed[face]
            if u_conv <= 0:
                u_conv = ti.abs(v[ni, nj, k][axis])
            alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
            v[i, j, k][axis] -= alpha_v * (v[i, j, k][axis] - v[ni, nj, k][axis])
            v[i, j, k][other] = v[ni, nj, k][other]

        if ti.static(bc_is_fixed_rho):
            if ti.static(face == 0):
                rho[i, j, k] = rho_bc_profile[0][0, j, k]
            else:
                rho[i, j, k] = rho_BC[face]
        elif ti.static(bc_is_zero_grad_rho):
            rho[i, j, k] = rho[ni, nj, k]
        elif ti.static(bc_is_convective_rho):
            rho[i, j, k] -= conv_alpha[face] * (rho[i, j, k] - rho[ni, nj, k])

        # Stress from the neighbour distribution. AA: even step uses the 2x-interior
        # neighbour (n2i,n2j) where f_comp[q] storage is isotropic, odd step the
        # direct neighbour (ni,nj).
        n2i, n2j = _neighbor(face, ni, nj)  # 2x-interior for even step
        si, sj = n2i, n2j
        if not even_step:
            si, sj = ni, nj  # odd step: direct neighbor

        rho_nb = 0.0
        u_nb_x = 0.0
        u_nb_y = 0.0
        Pxx = 0.0
        Pxy = 0.0
        Pyy = 0.0
        for q in ti.static(range(9)):
            fq = ti.static(f_comp[q])[si, sj]
            ex = e9[q][0]
            ey = e9[q][1]
            rho_nb += fq
            u_nb_x += fq * ex
            u_nb_y += fq * ey
            Pxx += fq * ex * ex
            Pxy += fq * ex * ey
            Pyy += fq * ey * ey

        u_nb_x = u_nb_x / ti.max(rho_nb, 1e-20)
        u_nb_y = u_nb_y / ti.max(rho_nb, 1e-20)

        cs2 = 1.0 / 3.0
        Peq_xx = rho_nb * u_nb_x * u_nb_x + rho_nb * cs2
        Peq_xy = rho_nb * u_nb_x * u_nb_y
        Peq_yy = rho_nb * u_nb_y * u_nb_y + rho_nb * cs2

        Pneq_xx = Pxx - Peq_xx
        Pneq_xy = Pxy - Peq_xy
        Pneq_yy = Pyy - Peq_yy

        rho_bc = rho[i, j, k]
        ubx = v[i, j, k][0]
        uby = v[i, j, k][1]
        uv = ubx * ubx + uby * uby
        inv_2cs4 = 4.5

        for q_idx in ti.static(range(3)):
            q = ti.static(D2Q9_INFLOW[face][q_idx])
            ex = e9[q][0]
            ey = e9[q][1]
            eu = ex * ubx + ey * uby

            feq_q = 0.0
            if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                feq_q = w9[q] * rho_bc + w9[q] * (3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
            else:
                feq_q = rho_bc * w9[q] * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)

            fnq_q = (
                w9[q]
                * inv_2cs4
                * (Pneq_xx * (ex * ex - cs2) + 2.0 * Pneq_xy * ex * ey + Pneq_yy * (ey * ey - cs2))
            )

            # AA write pattern — variant B (mirrors NEBB inlet/outlet): even steps
            # deliver the reconstruction into BOTH the boundary cell's own LR[q] slot
            # and the interior neighbour's LR[q] slot. With neighbour-only writes
            # the boundary cell's odd-substep read stays stale, its collided value
            # streams stale data into the first interior row, and the interior
            # alternates between reconstruction and stale collided values → near-wall
            # velocity deficit. Writing both slots keeps both substeps consistent.
            _aa_write_d2q9(
                f_comp, LR, q, i, j, even_step,
                feq_q + fnq_q,
                write_neighbor=True,
            )


# D2Q9 Corner equilibrium (all directions = feq, no NEE). Standard LBM practice:
# both axial neighbours sit on boundaries whose f may be contaminated, and NEE
# from them introduces boundary feedback → NaN.


@ti.func
def apply_corner_equilibrium(
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    even_step: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
    e9: ti.template(),
    LR: ti.template(),
    w9: ti.template(),
    EOS: ti.template(),
):
    """Set ALL 9 f directions to equilibrium at a corner cell.
    The corner's ρ and v must already be set by face-wise BC processing; all
    f_comp values are rebuilt from equilibrium, discarding NEE contributions from
    boundary-contaminated neighbours.
    """
    ub = v[i, j, k]
    uv_b = ub.dot(ub)
    rho_b = rho[i, j, k]
    for q_idx in ti.static(range(9)):
        q = ti.static(q_idx)
        eu_b = e9[q].dot(ub)
        feq_bdy = 0.0
        if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            feq_bdy = w9[q] * rho_b + w9[q] * (
                3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b
            )
        else:
            feq_bdy = rho_b * w9[q] * (
                1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b
            )
        if even_step:
            ip_x = i + e9[q][0]
            ip_y = j + e9[q][1]
            if 0 <= ip_x < nx and 0 <= ip_y < ny:
                ti.static(f_comp[LR[q]])[ip_x, ip_y] = feq_bdy
            else:
                ti.static(f_comp[LR[q]])[i, j] = feq_bdy
        else:
            ti.static(f_comp[q])[i, j] = feq_bdy
