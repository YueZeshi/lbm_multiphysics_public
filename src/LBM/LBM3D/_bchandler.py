"""
Boundary condition handlers for D3Q19 flow and D3Q7 scalar transport.
All functions are @ti.func — compile-time inlined.

Role:
    D3Q19 flow boundary handlers as free @ti.func -- NEE / NEBB / ES /
    regularized / Bouzidi, in AB and AA variants, plus the D3Q7 scalar
    inflow / outflow direction tables. Formulas only; BC selection is
    _boundary.py.
Callers:
    _boundary.py (handlers + the inflow tables) and _bchandler_scalar.py
    (the same direction tables).

face is a ti.template() compile-time constant; BC types resolve through
compile-time booleans; feq19 is inlined (no callback).
"""

import taichi as ti

from ..util.constant import BOUZIDI_Q_CEIL, BOUZIDI_Q_FLOOR, EPS

# D3Q19 directions:
#   0:[0,0,0]   1:[1,0,0]   2:[-1,0,0]  3:[0,1,0]   4:[0,-1,0]
#   5:[0,0,1]   6:[0,0,-1]  7:[1,1,0]   8:[-1,1,0]  9:[1,-1,0]
#  10:[-1,-1,0] 11:[1,0,1]  12:[-1,0,1] 13:[1,0,-1] 14:[-1,0,-1]
#  15:[0,1,1]   16:[0,-1,1] 17:[0,1,-1] 18:[0,-1,-1]
# Inflow sets per face (stream INTO the domain, unobtainable by streaming): _D3Q19_INFLOW.

D3Q19_INFLOW = [
    [1, 7, 9, 11, 13],  # face 0: left
    [2, 8, 10, 12, 14],  # face 1: right
    [3, 7, 8, 15, 17],  # face 2: front
    [4, 9, 10, 16, 18],  # face 3: back
    [5, 11, 12, 15, 16],  # face 4: bottom
    [6, 13, 14, 17, 18],  # face 5: top
]



@ti.func
def _neighbor_3d(face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32):
    """Get interior neighbor for zero-gradient extrapolation in 3D."""
    if ti.static(face == 0):
        return i + 1, j, k
    elif ti.static(face == 1):
        return i - 1, j, k
    elif ti.static(face == 2):
        return i, j + 1, k
    elif ti.static(face == 3):
        return i, j - 1, k
    elif ti.static(face == 4):
        return i, j, k + 1
    else:
        return i, j, k - 1


@ti.func
def _pbc_3d(f_comp: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32):
    """Periodic boundary clamp (stay within [0, nx-1] × [0, ny-1] × [0, nz-1])."""
    nx = f_comp[0].shape[0]
    ny = f_comp[0].shape[1]
    nz = f_comp[0].shape[2]
    return (
        ti.max(0, ti.min(nx - 1, i)),
        ti.max(0, ti.min(ny - 1, j)),
        ti.max(0, ti.min(nz - 1, k)),
    )


def _face_axis_3d(face: ti.template()):
    """Return (normal_axis, tan_axis1, tan_axis2) for D3Q19 faces.

    faces 0-1: (0,1,2); faces 2-3: (1,2,0); faces 4-5: (2,0,1). Compile-time dispatch only —
    NOT a @ti.func (returns Python ints, inlined as constants).
    """
    if face == 0 or face == 1:
        return 0, 1, 2  # x-normal
    elif face == 2 or face == 3:
        return 1, 2, 0  # y-normal
    else:  # face 4 or 5
        return 2, 0, 1  # z-normal


@ti.func
def _profile_index_3d(face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32):
    """Return (pi, pj, pk) for indexing v_bc_profile[face]/rho_bc_profile[face].

    Profiles are stored compactly with normal index = 0: (0,j,k) / (i,0,k) / (i,j,0).
    """
    pi = ti.i32(0)
    pj = ti.i32(0)
    pk = ti.i32(0)
    # ti.static branches are compile-time eliminated — only one survives
    if ti.static(face == 0) or ti.static(face == 1):
        pi = 0
        pj = j
        pk = k
    elif ti.static(face == 2) or ti.static(face == 3):
        pi = i
        pj = 0
        pk = k
    else:  # face 4 or 5
        pi = i
        pj = j
        pk = 0
    return pi, pj, pk


@ti.func
def _feq19_inline(
    q: ti.i32,
    rho_val: ti.f32,
    v_val: ti.template(),
    e19: ti.template(),
    uv: ti.f32,
    w19: ti.template(),
) -> ti.f32:
    """Inline D3Q19 equilibrium: feq = w19[q]*rho*(1 + 3*eu + 4.5*eu² - 1.5*uv),
    uv = v·v pre-computed once per point, eu = e19[q]·v."""
    eu = e19[q].dot(v_val)
    return w19[q] * rho_val * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)


# D3Q19 ES (Equilibrium Scheme) — all 19 directions filled with feq


@ti.func
def apply_ES_flow_face_3d(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    v_BC: ti.template(),
    rho_BC: ti.template(),
    bc_is_fixed_v: ti.template(),
    bc_is_zero_grad_v: ti.template(),
    bc_is_fixed_rho: ti.template(),
    bc_is_zero_grad_rho: ti.template(),
    e19: ti.template(),
    w19: ti.template(),
):
    """Apply D3Q19 Equilibrium Scheme for one face point.

    v/rho from the scalar face values (v_BC, rho_BC), then all 19 directions = feq19 — no
    non-equilibrium correction, no AA pattern, no convective BC. face 0-5 compile-time.
    """
    ni, nj, nk = _neighbor_3d(face, i, j, k)

    if ti.static(bc_is_fixed_v):
        v[i, j, k] = v_BC[face]
    elif ti.static(bc_is_zero_grad_v):
        v[i, j, k] = v[ni, nj, nk]

    if ti.static(bc_is_fixed_rho):
        rho[i, j, k] = rho_BC[face]
    elif ti.static(bc_is_zero_grad_rho):
        rho[i, j, k] = rho[ni, nj, nk]

    uv = v[i, j, k].dot(v[i, j, k])
    for q in ti.static(range(19)):
        feq = _feq19_inline(q, rho[i, j, k], v[i, j, k], e19, uv, w19)
        f_comp[q][i, j, k] = feq


# D3Q19 NEE boundary — AA mode (5 inflow directions, even/odd pattern)


@ti.func
def _apply_nee_inner_3d(
    rho: ti.template(),
    f_comp: ti.template(),
    q: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    ni: ti.i32,
    nj: ti.i32,
    nk: ti.i32,
    v: ti.template(),
    e19: ti.template(),
    LR: ti.template(),
    even_step: ti.i32,
    w19: ti.template(),
):
    """Inner NEE reconstruction for one D3Q19 direction (AA mode).

    f_out = feq(bdy) + (f_neighbor - feq(neighbor)). Even step writes the neighbor's LR slot when
    in-bounds, else the boundary cell's own LR slot (avoids _pbc_3d clamping placing corner values
    at the wrong cell). Odd step writes the boundary cell's own q slot.
    """
    nx = f_comp[0].shape[0]
    ny = f_comp[0].shape[1]
    nz = f_comp[0].shape[2]
    uv_b = v[i, j, k].dot(v[i, j, k])
    uv_n = v[ni, nj, nk].dot(v[ni, nj, nk])
    feq_bdy = _feq19_inline(q, rho[i, j, k], v[i, j, k], e19, uv_b, w19)
    feq_nbr = _feq19_inline(q, rho[ni, nj, nk], v[ni, nj, nk], e19, uv_n, w19)
    if even_step:
        ip_x = i + e19[q][0]
        ip_y = j + e19[q][1]
        ip_z = k + e19[q][2]
        nbr_x = ni + e19[q][0]
        nbr_y = nj + e19[q][1]
        nbr_z = nk + e19[q][2]
        if 0 <= ip_x < nx and 0 <= ip_y < ny and 0 <= ip_z < nz:
            ti.static(f_comp[LR[q]])[ip_x, ip_y, ip_z] = feq_bdy + (
                ti.static(f_comp[LR[q]])[nbr_x, nbr_y, nbr_z] - feq_nbr
            )
        else:
            ti.static(f_comp[LR[q]])[i, j, k] = feq_bdy + (
                ti.static(f_comp[LR[q]])[ni, nj, nk] - feq_nbr
            )
    else:
        ti.static(f_comp[q])[i, j, k] = feq_bdy + (
            ti.static(f_comp[q])[ni, nj, nk] - feq_nbr
        )


@ti.func
def _nee_velocity_bc(
    face: ti.template(),
    i: ti.i32, j: ti.i32, k: ti.i32,
    ni: ti.i32, nj: ti.i32, nk: ti.i32,
    v: ti.template(),
    v_bc_profile: ti.template(),
    bc_is_fixed_v: ti.template(),
    bc_is_zero_grad_v: ti.template(),
    bc_is_convective_v: ti.template(),
    conv_speed: ti.template(),
    conv_alpha: ti.template(),
):
    """NEE velocity BC at one AA face point; convective uses the speed-scaled
    Orlanski formula per face axis."""
    if ti.static(bc_is_fixed_v):
        pi, pj, pk = _profile_index_3d(face, i, j, k)
        v[i, j, k] = v_bc_profile[face][pi, pj, pk]
    elif ti.static(bc_is_zero_grad_v):
        v[i, j, k] = v[ni, nj, nk]
    elif ti.static(bc_is_convective_v):
        v_bc = ti.Vector([0.0, 0.0, 0.0])  # pre-declare (visible after static-if)
        if ti.static(face == 0) or ti.static(face == 1):
            u_conv = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][0])
            alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
            v_bc[0] = v[i, j, k][0] - alpha_v * (v[i, j, k][0] - v[ni, nj, nk][0])
            v_bc[1] = v[ni, nj, nk][1]
            v_bc[2] = v[ni, nj, nk][2]
        elif ti.static(face == 2) or ti.static(face == 3):
            u_conv = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][1])
            alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
            v_bc[1] = v[i, j, k][1] - alpha_v * (v[i, j, k][1] - v[ni, nj, nk][1])
            v_bc[2] = v[ni, nj, nk][2]
            v_bc[0] = v[ni, nj, nk][0]
        else:
            u_conv = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][2])
            alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
            v_bc[2] = v[i, j, k][2] - alpha_v * (v[i, j, k][2] - v[ni, nj, nk][2])
            v_bc[0] = v[ni, nj, nk][0]
            v_bc[1] = v[ni, nj, nk][1]
        v[i, j, k] = v_bc


@ti.func
def _nee_density_bc(
    face: ti.template(),
    i: ti.i32, j: ti.i32, k: ti.i32,
    ni: ti.i32, nj: ti.i32, nk: ti.i32,
    v: ti.template(),
    rho: ti.template(),
    rho_bc_profile: ti.template(),
    bc_is_fixed_rho: ti.template(),
    bc_is_zero_grad_rho: ti.template(),
    bc_is_convective_rho: ti.template(),
    conv_speed: ti.template(),
    conv_alpha: ti.template(),
):
    """NEE density BC at one AA face point; convective rho uses the speed-scaled
    CFL Orlanski formula per face axis."""
    if ti.static(bc_is_fixed_rho):
        pi, pj, pk = _profile_index_3d(face, i, j, k)
        rho[i, j, k] = rho_bc_profile[face][pi, pj, pk]
    elif ti.static(bc_is_zero_grad_rho):
        rho[i, j, k] = rho[ni, nj, nk]
    elif ti.static(bc_is_convective_rho):
        # AA mode: speed-scaled CFL convective rho
        u_conv_rho = conv_speed[face]  # pre-declare (visible after static-if)
        if ti.static(face == 0) or ti.static(face == 1):
            u_conv_rho = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][0])
        elif ti.static(face == 2) or ti.static(face == 3):
            u_conv_rho = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][1])
        else:
            u_conv_rho = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][2])
        alpha_rho = ti.min(u_conv_rho * conv_alpha[face], conv_alpha[face])
        rho[i, j, k] -= alpha_rho * (rho[i, j, k] - rho[ni, nj, nk])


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
    e19: ti.template(),
    LR: ti.template(),
    w19: ti.template(),
):
    """Apply D3Q19 NEE boundary for one AA face point (face 0-5 compile-time).

    AA write pattern: even step (even_step==0) writes f_comp[opp] at (i+e19[q]) via periodic
    clamp; odd step writes f_comp[q] at (i,j,k) directly.
    """
    if solid[i, j, k] < 1.0:
        ni, nj, nk = _neighbor_3d(face, i, j, k)

        _nee_velocity_bc(
            face, i, j, k, ni, nj, nk,
            v, v_bc_profile,
            bc_is_fixed_v, bc_is_zero_grad_v, bc_is_convective_v,
            conv_speed, conv_alpha,
        )
        _nee_density_bc(
            face, i, j, k, ni, nj, nk,
            v, rho, rho_bc_profile,
            bc_is_fixed_rho, bc_is_zero_grad_rho, bc_is_convective_rho,
            conv_speed, conv_alpha,
        )

        if ti.static(bc_is_wall):
            # Wall: full NEE for ALL 19 directions — wall shear stress lives in the non-equilibrium
            # components, so pure feq would bias the wall profile (LBM2D parity).
            for q_idx in ti.static(range(19)):
                q = ti.static(q_idx)
                _apply_nee_inner_3d(
                    rho, f_comp, q, i, j, k, ni, nj, nk, v, e19, LR, even_step, w19
                )
        elif ti.static(bc_is_fixed_v):
            # Inlet: ES for ALL 19 directions. NEE on only the 5 inflow dirs creates an AA checkerboard
            # (the even-step write at the neighbor is re-read as reflected bounce-back on the next odd
            # step → negative vx at i=1); ES at the prescribed v/rho eliminates it (LBM2D inlet ES fix).
            uv_b = v[i, j, k].dot(v[i, j, k])
            for q_idx in ti.static(range(19)):
                q = ti.static(q_idx)
                feq_bdy = _feq19_inline(q, rho[i, j, k], v[i, j, k], e19, uv_b, w19)
                if even_step:
                    ip_x = i + e19[q][0]
                    ip_y = j + e19[q][1]
                    ip_z = k + e19[q][2]
                    if (
                        0 <= ip_x < f_comp[0].shape[0]
                        and 0 <= ip_y < f_comp[0].shape[1]
                        and 0 <= ip_z < f_comp[0].shape[2]
                    ):
                        ti.static(f_comp[LR[q]])[ip_x, ip_y, ip_z] = feq_bdy
                    else:
                        ti.static(f_comp[LR[q]])[i, j, k] = feq_bdy
                else:
                    ti.static(f_comp[q])[i, j, k] = feq_bdy
        else:
            # Outlet/symmetric: NEE for the 5 inflowing D3Q19 directions.
            for q_idx in ti.static(range(5)):
                q = ti.static(D3Q19_INFLOW[face][q_idx])
                _apply_nee_inner_3d(
                    rho, f_comp, q, i, j, k, ni, nj, nk, v, e19, LR, even_step, w19
                )


# D3Q19 NEE boundary — AB mode (all 19 directions, direct write)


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
    bc_is_fixed_v: ti.template(),
    bc_is_zero_grad_v: ti.template(),
    bc_is_convective_v: ti.template(),
    bc_is_fixed_rho: ti.template(),
    bc_is_zero_grad_rho: ti.template(),
    bc_is_convective_rho: ti.template(),
    conv_speed: ti.template(),
    conv_alpha: ti.template(),
    e19: ti.template(),
    LR: ti.template(),
    w19: ti.template(),
):
    """Apply D3Q19 NEE boundary for one AB face point (face 0-5 compile-time).

    Same BC logic as AA, but writes ALL 19 directions, has no even_step parameter, and
    rho-convective uses raw conv_alpha (no speed scaling — matches original LBM3D AB).
    """
    if solid[i, j, k] < 1.0:
        ni, nj, nk = _neighbor_3d(face, i, j, k)

        if ti.static(bc_is_fixed_v):
            pi, pj, pk = _profile_index_3d(face, i, j, k)
            v[i, j, k] = v_bc_profile[face][pi, pj, pk]
        elif ti.static(bc_is_zero_grad_v):
            v[i, j, k] = v[ni, nj, nk]
        elif ti.static(bc_is_convective_v):
            v_bc = ti.Vector([0.0, 0.0, 0.0])  # pre-declare (visible after static-if)
            if ti.static(face == 0) or ti.static(face == 1):
                u_conv = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][0])
                alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
                v_bc[0] = v[i, j, k][0] - alpha_v * (v[i, j, k][0] - v[ni, nj, nk][0])
                v_bc[1] = v[ni, nj, nk][1]
                v_bc[2] = v[ni, nj, nk][2]
            elif ti.static(face == 2) or ti.static(face == 3):
                u_conv = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][1])
                alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
                v_bc[1] = v[i, j, k][1] - alpha_v * (v[i, j, k][1] - v[ni, nj, nk][1])
                v_bc[2] = v[ni, nj, nk][2]
                v_bc[0] = v[ni, nj, nk][0]
            else:
                u_conv = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][2])
                alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
                v_bc[2] = v[i, j, k][2] - alpha_v * (v[i, j, k][2] - v[ni, nj, nk][2])
                v_bc[0] = v[ni, nj, nk][0]
                v_bc[1] = v[ni, nj, nk][1]
            v[i, j, k] = v_bc

        if ti.static(bc_is_fixed_rho):
            pi, pj, pk = _profile_index_3d(face, i, j, k)
            rho[i, j, k] = rho_bc_profile[face][pi, pj, pk]
        elif ti.static(bc_is_zero_grad_rho):
            rho[i, j, k] = rho[ni, nj, nk]
        elif ti.static(bc_is_convective_rho):
            # AB mode: raw conv_alpha (NO speed scaling — matches original LBM3D AB behavior)
            rho[i, j, k] -= conv_alpha[face] * (rho[i, j, k] - rho[ni, nj, nk])

        uv_b = v[i, j, k].dot(v[i, j, k])
        uv_n = v[ni, nj, nk].dot(v[ni, nj, nk])

        for q in ti.static(range(19)):
            feq_bdy = _feq19_inline(q, rho[i, j, k], v[i, j, k], e19, uv_b, w19)
            feq_nbr = _feq19_inline(q, rho[ni, nj, nk], v[ni, nj, nk], e19, uv_n, w19)
            ti.static(f_comp[q])[i, j, k] = feq_bdy + (ti.static(f_comp[q])[ni, nj, nk] - feq_nbr)


# D3Q19 BOUZIDI — q-weighted interpolation bounce-back (AB)


@ti.func
def _nb_3d(face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32):
    """Interior neighbor for face."""
    if ti.static(face == 0):
        return ti.Vector([i + 1, j, k])
    elif ti.static(face == 1):
        return ti.Vector([i - 1, j, k])
    elif ti.static(face == 2):
        return ti.Vector([i, j + 1, k])
    elif ti.static(face == 3):
        return ti.Vector([i, j - 1, k])
    elif ti.static(face == 4):
        return ti.Vector([i, j, k + 1])
    else:
        return ti.Vector([i, j, k - 1])


@ti.func
def _nebb_rho_3d(face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32, f_comp: ti.template()):
    """Wall density from the 14 known directions PLUS the 5 bounce-back-filled ones.

    The 5 missing directions are filled from their opposite at the same cell, so the true density
    is ρ = Σ_other + 2·Σ_opp; summing only the 14 undercounts by one Σ_opp → wall density low by
    ~ρ/6 (measured 0.833 vs 1.0 at rest).
    """
    rho_val = 0.0
    for q in ti.static(range(19)):
        if ti.static(q not in _D3Q19_NEBB_MISSING[face]):
            rho_val += ti.static(f_comp[q])[i, j, k]
    # Add the 5 bounce-back-filled directions (= their opposites at same cell)
    for q_idx in ti.static(range(5)):
        q_opp = ti.static(_D3Q19_NEBB_OPPOSITE[face][q_idx])
        rho_val += ti.static(f_comp[q_opp])[i, j, k]
    return rho_val


@ti.func
def _bouzidi_wall_3d(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
):
    """Bouzidi q-weighted interpolation bounce-back: f_miss = q*f_opp[self] +
    (1-q)*f_opp[neighbor], q = min(BOUZIDI_Q_CEIL, max(BOUZIDI_Q_FLOOR, 1-solid))
    (util.constant); wall velocity = 0."""
    q = ti.min(BOUZIDI_Q_CEIL, ti.max(BOUZIDI_Q_FLOOR, 1.0 - solid[i, j, k]))
    nb = _nb_3d(face, i, j, k)
    for q_idx in ti.static(range(5)):
        q_miss = ti.static(_D3Q19_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D3Q19_NEBB_OPPOSITE[face][q_idx])
        opp_self = ti.static(f_comp[q_opp])[i, j, k]
        opp_nb = ti.static(f_comp[q_opp])[nb[0], nb[1], nb[2]]
        ti.static(f_comp[q_miss])[i, j, k] = q * opp_self + (1.0 - q) * opp_nb
    rho[i, j, k] = _nebb_rho_3d(face, i, j, k, f_comp)
    v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])


@ti.func
def apply_bouzidi_flow_face_3d(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    solid: ti.template(),
    f_comp: ti.template(),
    v_BC: ti.template(),
    rho_BC: ti.template(),
    e19: ti.template(),
    w19: ti.template(),
    bc_is_wall: ti.template(),
    bc_is_inlet: ti.template(),
    bc_is_outlet: ti.template(),
    bc_is_pressure_inlet: ti.template() = False,
):
    """Bouzidi flow boundary for one D3Q19 face (AB mode).

    Wall: q-weighted interpolation bounce-back; every other BC type falls through to the NEBB
    closure. The 16-parameter signature is what the call sites pass (written against
    `apply_NEBB_flow_face_3d`); with 13 params BOUZIDI raised at TRACE time. Branch order matches
    the NEBB orchestrator (wall → pressure_inlet → inlet → outlet).
    """
    if ti.static(bc_is_wall):
        _bouzidi_wall_3d(face, i, j, k, rho, v, solid, f_comp)
    elif ti.static(bc_is_pressure_inlet):
        _nebb_pressure_inlet_3d(face, i, j, k, rho, v, f_comp, rho_BC, e19, w19)
    elif ti.static(bc_is_inlet):
        _nebb_inlet_3d(face, i, j, k, rho, v, f_comp, v_BC)
    elif ti.static(bc_is_outlet):
        _nebb_outlet_3d(face, i, j, k, rho, v, f_comp, rho_BC)


# D3Q19 NEBB (Non-Equilibrium Bounce-Back): bounce-back walls + Zou/He inlets/outlets, operating
# on F_comp (post-streaming) in AB mode. Key tables per face (missing × opposite × interior nb):
#   face 0 (left, x=0):      missing=[1,7,9,11,13], opp=[2,10,8,14,12], nb=(i+1,j,k)
#   face 1 (right, x=nx-1):  missing=[2,8,10,12,14], opp=[1,9,7,13,11], nb=(i-1,j,k)
#   face 2 (front, y=0):     missing=[3,7,8,15,17],  opp=[4,10,9,18,16], nb=(i,j+1,k)
#   face 3 (back, y=ny-1):   missing=[4,9,10,16,18], opp=[3,7,8,17,15], nb=(i,j-1,k)
#   face 4 (bottom, z=0):    missing=[5,11,12,15,16],opp=[6,14,13,18,17],nb=(i,j,k+1)
#   face 5 (top, z=nz-1):    missing=[6,13,14,17,18],opp=[5,11,12,15,16],nb=(i,j,k-1)

# _D3Q19_NEBB_OPPOSITE[k] MUST be the true antipode of _D3Q19_NEBB_MISSING[k]: the closures zip
# the two rows, so a row that is only a permutation of the right SET bounces the wrong population
# (rows 3/5 carried [3,7,8,17,15]/[5,11,12,15,16] — 2 and 4 wrong entries). Density was unaffected
# (order-free), the populations were not. Gated by tests/flow/test_lbm3d_nebb_tables.py.
_D3Q19_NEBB_MISSING = [
    [1, 7, 9, 11, 13],
    [2, 8, 10, 12, 14],
    [3, 7, 8, 15, 17],
    [4, 9, 10, 16, 18],
    [5, 11, 12, 15, 16],
    [6, 13, 14, 17, 18],
]
_D3Q19_NEBB_OPPOSITE = [
    [2, 10, 8, 14, 12],
    [1, 9, 7, 13, 11],
    [4, 10, 9, 18, 16],
    [3, 8, 7, 17, 15],
    [6, 14, 13, 18, 17],
    [5, 12, 11, 16, 15],
]

_D3Q19_E = [
    (0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1), (1, 1, 0), (-1, 1, 0), (1, -1, 0),
    (-1, -1, 0), (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
    (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
]
_D3Q19_W = [1.0 / 3.0] + [1.0 / 18.0] * 6 + [1.0 / 36.0] * 12

# Hecht-Harting D3Q19 Zou/He tables. For each missing direction m (outward normal n):
#     f_m = f_opp + tang_corr(m) + vel_term(m)                      (H&H Eq. 8)
#     tang_corr(m) = (1/2) * Σ_{j: c_j·n = 0} f_j * (t_i·c_j)
#     vel_term(m)  = -6*w_i*ρ*(c_i·u) - (ρ/3)*(t_i·u)
# with i = opposite of m, t_i = c_i - (c_i·n)*n, summed over the 9 tangential dirs (known after
# streaming). _NEBB_TANG[face][q_idx] = [(j, t_i·c_j != 0)].
_NEBB_NORMAL = [
    (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1),
]
_NEBB_TANG = []
for _face in range(6):
    _n = _NEBB_NORMAL[_face]
    _face_tab = []
    for _q_miss in _D3Q19_NEBB_MISSING[_face]:
        _q_i = _D3Q19_NEBB_OPPOSITE[_face][_D3Q19_NEBB_MISSING[_face].index(_q_miss)]
        _c_i = _D3Q19_E[_q_i]
        _ci_dot_n = _c_i[0] * _n[0] + _c_i[1] * _n[1] + _c_i[2] * _n[2]
        _t_i = (
            _c_i[0] - _ci_dot_n * _n[0],
            _c_i[1] - _ci_dot_n * _n[1],
            _c_i[2] - _ci_dot_n * _n[2],
        )
        _pairs = []
        for _j in range(19):
            _c_j = _D3Q19_E[_j]
            _cj_dot_n = _c_j[0] * _n[0] + _c_j[1] * _n[1] + _c_j[2] * _n[2]
            if abs(_cj_dot_n) < EPS:  # tangential to the face (known after streaming)
                _coeff = _t_i[0] * _c_j[0] + _t_i[1] * _c_j[1] + _t_i[2] * _c_j[2]
                if _coeff != 0:
                    _pairs.append((_j, _coeff))
        _face_tab.append(_pairs)
    _NEBB_TANG.append(_face_tab)


@ti.func
def _nebb_tangential_correction_3d(
    face: ti.template(),
    q_idx: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    f_comp: ti.template(),
) -> ti.f32:
    """Hecht-Harting tangential non-equilibrium correction for a missing dir:
    (1/2)·Σ_{j tangential} f_j·(t_opp·c_j) — enforces zero tangential velocity at the wall
    (and correct tangential momentum for velocity BCs)."""
    corr = 0.0
    for pair in ti.static(_NEBB_TANG[face][q_idx]):
        jj = ti.static(pair[0])
        coeff = ti.static(pair[1])
        corr += coeff * ti.static(f_comp[jj])[i, j, k]
    return 0.5 * corr


@ti.func
def _nebb_velocity_term_3d(
    face: ti.template(),
    q_idx: ti.template(),
    rho_val: ti.f32,
    u: ti.template(),
) -> ti.f32:
    """Hecht-Harting velocity term: -6*w_i*ρ*(c_i·u) - (ρ/3)*(t_i·u), with i = opposite
    of m and t_i = c_i - (c_i·n)*n. Vanishes for a wall at rest (u=0)."""
    q_i = ti.static(_D3Q19_NEBB_OPPOSITE[face][q_idx])
    ex = ti.static(_D3Q19_E[q_i][0])
    ey = ti.static(_D3Q19_E[q_i][1])
    ez = ti.static(_D3Q19_E[q_i][2])
    n = ti.static(_NEBB_NORMAL[face])
    ci_dot_n = ti.static(ex * n[0] + ey * n[1] + ez * n[2])
    tx = ti.static(ex - ci_dot_n * n[0])
    ty = ti.static(ey - ci_dot_n * n[1])
    tz = ti.static(ez - ci_dot_n * n[2])
    ci_dot_u = ex * u[0] + ey * u[1] + ez * u[2]
    t_dot_u = tx * u[0] + ty * u[1] + tz * u[2]
    return (
        -6.0 * ti.static(_D3Q19_W[q_i]) * rho_val * ci_dot_u
        - (rho_val / 3.0) * t_dot_u
    )


@ti.func
def _nebb_wall_3d(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
):
    """NEBB wall: bounce-back fill for the 5 missing directions from the opposite at the
    SAME cell (post-streaming F_comp holds the interior-streamed value) plus the Zou/He
    tangential correction; v=0, density from the 14 known directions."""
    # Bounce-back from the opposite at the SAME cell: in AB mode F_comp[q_opp] at the boundary
    # already holds the interior-streamed value (the neighbor cell is 2 cells in).
    for q_idx in ti.static(range(5)):
        q_miss = ti.static(_D3Q19_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D3Q19_NEBB_OPPOSITE[face][q_idx])
        opp_val = ti.static(f_comp[q_opp])[i, j, k]
        tang_corr = _nebb_tangential_correction_3d(face, q_idx, i, j, k, f_comp)
        ti.static(f_comp[q_miss])[i, j, k] = opp_val + tang_corr

    # Density = sum of the 14 known directions (correctly streamed from interior).
    rho[i, j, k] = _nebb_rho_3d(face, i, j, k, f_comp)
    v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])


@ti.func
def _nebb_inlet_3d(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    v_BC: ti.template(),
):
    """NEBB inlet: Zou/He velocity BC. v from v_BC[face], rho from the mass flux:
      ρ = (Σ_other_known + 2*Σ_opp_normal) / (1 + sign*u_norm)
      f_missing[q] = f_opposite[q] + 6*w_q*ρ*(e_q·v)
    sign = +1 for faces 0,2,4 and -1 for 1,3,5; u_norm = normal component of v_BC[face]."""
    v[i, j, k] = v_BC[face]
    u = v[i, j, k][0]
    vv = v[i, j, k][1]
    w = v[i, j, k][2]

    sigma_opp = 0.0
    sigma_other = 0.0

    # Σ_other_known and Σ_opp_normal, both summed in one pass over the 19 directions; the 5
    # opposite and 9 other-known directions are compile-time enumerated below.
    for q in ti.static(range(19)):
        if ti.static(q not in _D3Q19_NEBB_MISSING[face]):
            # This direction is known (was correctly streamed from interior)
            if ti.static(q in _D3Q19_NEBB_OPPOSITE[face]):
                sigma_opp += ti.static(f_comp[q])[i, j, k]
            else:
                sigma_other += ti.static(f_comp[q])[i, j, k]

    # Density from mass conservation (pre-declared: vars assigned inside ti.static branches are not
    # visible outside them in Taichi).
    rho_val = 0.0
    if ti.static(face == 0):
        # normal = +x, u_norm = u
        rho_val = (sigma_other + 2.0 * sigma_opp) / (1.0 - u)
    elif ti.static(face == 1):
        # normal = -x, u_norm = -u; ρ = (Σ_other + 2*Σ_opp) / (1 + u), u < 0
        rho_val = (sigma_other + 2.0 * sigma_opp) / (1.0 + u)
    elif ti.static(face == 2):
        # normal = +y, u_norm = vv
        rho_val = (sigma_other + 2.0 * sigma_opp) / (1.0 - vv)
    elif ti.static(face == 3):
        # normal = -y, u_norm = -vv (vv < 0 for inlet at back)
        rho_val = (sigma_other + 2.0 * sigma_opp) / (1.0 + vv)
    elif ti.static(face == 4):
        # normal = +z, u_norm = w
        rho_val = (sigma_other + 2.0 * sigma_opp) / (1.0 - w)
    else:
        # normal = -z, u_norm = -w (w < 0 for inlet at top)
        rho_val = (sigma_other + 2.0 * sigma_opp) / (1.0 + w)

    rho[i, j, k] = rho_val

    # Zou/He: f_missing = f_opposite + tangential_correction + velocity_term; the normal dir gets
    # (2/3)·ρ·e_n·u_n, diagonals (1/6)·ρ·e_n·u_n + (1/2)·ρ·Σ_t e_t·u_t.
    for q_idx in ti.static(range(5)):
        q_miss = ti.static(_D3Q19_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D3Q19_NEBB_OPPOSITE[face][q_idx])
        # The opposite value at the SAME point (interpolated from interior via streaming)
        opp_val = ti.static(f_comp[q_opp])[i, j, k]
        tang_corr = _nebb_tangential_correction_3d(face, q_idx, i, j, k, f_comp)
        vel_term = _nebb_velocity_term_3d(face, q_idx, rho_val, v[i, j, k])
        ti.static(f_comp[q_miss])[i, j, k] = opp_val + tang_corr + vel_term


@ti.func
def _nebb_outlet_3d(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    rho_BC: ti.template(),
):
    """NEBB outlet: Zou/He pressure BC. rho from rho_BC[face], normal velocity from the
    momentum flux, tangential velocities zero (standard outflow assumption):
      u_norm = 1 - (Σ_other_known + 2*Σ_opp_normal) / ρ   (positive normal face)
      f_missing[q] = f_opposite[q] + 6*w_q*ρ*(e_q·v)"""
    rho_val = rho_BC[face]

    # Compute Σ_other_known and Σ_opp_normal
    sigma_opp = 0.0
    sigma_other = 0.0
    for q in ti.static(range(19)):
        if ti.static(q not in _D3Q19_NEBB_MISSING[face]):
            if ti.static(q in _D3Q19_NEBB_OPPOSITE[face]):
                sigma_opp += ti.static(f_comp[q])[i, j, k]
            else:
                sigma_other += ti.static(f_comp[q])[i, j, k]

    S = sigma_other + 2.0 * sigma_opp
    if ti.static(face == 0):
        u_norm = 1.0 - S / rho_val
        v[i, j, k] = ti.Vector([u_norm, 0.0, 0.0])
    elif ti.static(face == 1):
        u_norm = -1.0 + S / rho_val  # negative for right face outflow
        v[i, j, k] = ti.Vector([u_norm, 0.0, 0.0])
    elif ti.static(face == 2):
        v_norm = 1.0 - S / rho_val
        v[i, j, k] = ti.Vector([0.0, v_norm, 0.0])
    elif ti.static(face == 3):
        v_norm = -1.0 + S / rho_val
        v[i, j, k] = ti.Vector([0.0, v_norm, 0.0])
    elif ti.static(face == 4):
        w_norm = 1.0 - S / rho_val
        v[i, j, k] = ti.Vector([0.0, 0.0, w_norm])
    else:
        w_norm = -1.0 + S / rho_val
        v[i, j, k] = ti.Vector([0.0, 0.0, w_norm])

    # Fill missing directions with Zou/He reconstruction
    for q_idx in ti.static(range(5)):
        q_miss = ti.static(_D3Q19_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D3Q19_NEBB_OPPOSITE[face][q_idx])
        opp_val = ti.static(f_comp[q_opp])[i, j, k]
        tang_corr = _nebb_tangential_correction_3d(face, q_idx, i, j, k, f_comp)
        vel_term = _nebb_velocity_term_3d(face, q_idx, rho_val, v[i, j, k])
        ti.static(f_comp[q_miss])[i, j, k] = opp_val + tang_corr + vel_term

    rho[i, j, k] = rho_val


@ti.func
def _nebb_pressure_inlet_3d(
    face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32,
    rho: ti.template(), v: ti.template(), f_comp: ti.template(),
    rho_BC: ti.template(), e19: ti.template(), w19: ti.template(),
):
    """Fixed-density pressure inlet with full NEE reconstruction."""
    ni, nj, nk = _neighbor_3d(face, i, j, k)
    rho_b = rho_BC[face]
    v_b = v[ni, nj, nk]
    rho_n = rho[ni, nj, nk]
    uv_b = v_b.dot(v_b)
    uv_n = v[ni, nj, nk].dot(v[ni, nj, nk])
    rho[i, j, k] = rho_b
    v[i, j, k] = v_b
    for q in ti.static(range(19)):
        feq_b = _feq19_inline(q, rho_b, v_b, e19, uv_b, w19)
        feq_n = _feq19_inline(q, rho_n, v[ni, nj, nk], e19, uv_n, w19)
        ti.static(f_comp[q])[i, j, k] = feq_b + (ti.static(f_comp[q])[ni, nj, nk] - feq_n)


@ti.func
def apply_NEBB_flow_face_3d(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    v_BC: ti.template(),
    rho_BC: ti.template(),
    e19: ti.template(),
    w19: ti.template(),
    bc_is_wall: ti.template(),
    bc_is_inlet: ti.template(),
    bc_is_outlet: ti.template(),
    bc_is_pressure_inlet: ti.template() = False,
):
    """NEBB flow boundary for one D3Q19 face point (face 0-5 compile-time): wall, velocity
    inlet, pressure inlet, pressure outlet. Operates on F_comp (post-streaming) in AB."""
    # Wall: bounce-back (5 missing directions from interior neighbor)
    if ti.static(bc_is_wall):
        _nebb_wall_3d(face, i, j, k, rho, v, f_comp)

    # Pressure inlet: fixed density, zero-gradient velocity
    elif ti.static(bc_is_pressure_inlet):
        _nebb_pressure_inlet_3d(face, i, j, k, rho, v, f_comp, rho_BC, e19, w19)
    elif ti.static(bc_is_inlet):
        _nebb_inlet_3d(face, i, j, k, rho, v, f_comp, v_BC)

    # Outlet: Zou/He pressure BC
    elif ti.static(bc_is_outlet):
        _nebb_outlet_3d(face, i, j, k, rho, v, f_comp, rho_BC)


# D3Q19 Regularized BC (Guo, Zheng, Shi 2002):
#   f_i = feq_i(ρ_BC, u_BC) + w_i·Π^neq : (e_i⊗e_i - cs²·I) / (2·cs⁴)
#   Π^neq = Π_neighbor - Π^eq(ρ_neighbor, u_neighbor),  Π_αβ = Σ f_i·e_iα·e_iβ,
#   Π^eq_αβ = ρ·u_α·u_β + ρ·cs²·δ_αβ.  Reconstructs only the 5 inflow directions.


@ti.func
def _aa_read(
    f_comp: ti.template(),
    LR: ti.template(),
    r: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    even_step: ti.i32,
) -> ti.f32:
    """Read D3Q19 direction r at (i,j,k), phase-aware for AA single-buffer storage.

    After an even substep the live value sits in the LR[q] slot, after an odd one in the q slot;
    reading f_comp[q] unconditionally (as the AB functions do) corrupts the boundary sums → AA
    NEBB diverges (ρ→−81 on a channel). `even_step` is the phase that just completed.
    """
    val = 0.0  # pre-declare (assigned inside runtime if/else, not visible after otherwise)
    if even_step:
        val = ti.static(f_comp[LR[r]])[i, j, k]
    else:
        val = ti.static(f_comp[r])[i, j, k]
    return val


@ti.func
def _nebb_rho_3d_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    f_comp: ti.template(),
    LR: ti.template(),
    even_step: ti.i32,
) -> ti.f32:
    """AA-mode wall density = Σ_other + 2·Σ_opp, with phase-aware AA reads."""
    rho_val = 0.0
    for q in ti.static(range(19)):
        if ti.static(q not in _D3Q19_NEBB_MISSING[face]):
            rho_val += _aa_read(f_comp, LR, q, i, j, k, even_step)
    for q_idx in ti.static(range(5)):
        q_opp = ti.static(_D3Q19_NEBB_OPPOSITE[face][q_idx])
        rho_val += _aa_read(f_comp, LR, q_opp, i, j, k, even_step)
    return rho_val


@ti.func
def _nebb_tangential_correction_3d_AA(
    face: ti.template(),
    q_idx: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    f_comp: ti.template(),
    LR: ti.template(),
    even_step: ti.i32,
) -> ti.f32:
    """Hecht-Harting tangential non-equilibrium correction, phase-aware AA reads."""
    corr = 0.0
    for pair in ti.static(_NEBB_TANG[face][q_idx]):
        jj = ti.static(pair[0])
        coeff = ti.static(pair[1])
        corr += coeff * _aa_read(f_comp, LR, jj, i, j, k, even_step)
    return 0.5 * corr


@ti.func
def _nebb_wall_3d_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    even_step: ti.i32,
    e19: ti.template(),
    LR: ti.template(),
):
    """NEBB wall for AA mode: bounce-back fill for the 5 missing directions (AA write
    pattern even→f_comp[LR[q]], odd→f_comp[q]); opposite read from the boundary cell itself."""
    # Bounce-back: fill 5 missing directions from opposite at the SAME cell
    for q_idx in ti.static(range(5)):
        q_miss = ti.static(_D3Q19_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D3Q19_NEBB_OPPOSITE[face][q_idx])
        opp_val = _aa_read(f_comp, LR, q_opp, i, j, k, even_step)
        tang_corr = _nebb_tangential_correction_3d_AA(
            face, q_idx, i, j, k, f_comp, LR, even_step
        )
        if even_step:
            ti.static(f_comp[LR[q_miss]])[i, j, k] = opp_val + tang_corr
        else:
            ti.static(f_comp[q_miss])[i, j, k] = opp_val + tang_corr

    # Density = Σ_other + 2·Σ_opp (phase-aware reads)
    rho[i, j, k] = _nebb_rho_3d_AA(face, i, j, k, f_comp, LR, even_step)
    v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])


@ti.func
def _nebb_inlet_3d_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    v_BC: ti.template(),
    even_step: ti.i32,
    e19: ti.template(),
    LR: ti.template(),
    w19: ti.template(),
):
    """NEBB inlet for AA mode: Zou/He velocity BC for D3Q19."""
    v_known = v_BC[face]
    v[i, j, k] = v_known

    # Zou/He density: ρ = (Σ_other + 2·Σ_opp) / (1 − u_inward), Σ_other = 9 non-opposite known
    # dirs, Σ_opp = 5 opposite dirs (both phase-remapped). The 5 opposites MUST NOT also be in
    # Σ_other: counting all 14 plus 2·Σ_opp double-counts (measured +16.7% at rest), and the
    # denominator sign was reversed on all 6 faces (1 − u_inward matches the AB/SPLIT Zou/He).
    sigma_other = 0.0
    sigma_opp = 0.0
    for q in ti.static(range(19)):
        if ti.static(q not in _D3Q19_NEBB_MISSING[face]):
            if ti.static(q in _D3Q19_NEBB_OPPOSITE[face]):
                sigma_opp += _aa_read(f_comp, LR, q, i, j, k, even_step)
            else:
                sigma_other += _aa_read(f_comp, LR, q, i, j, k, even_step)

    u_norm = 0.0
    if ti.static(face == 0):
        u_norm = v_known[0]
    elif ti.static(face == 1):
        u_norm = -v_known[0]
    elif ti.static(face == 2):
        u_norm = v_known[1]
    elif ti.static(face == 3):
        u_norm = -v_known[1]
    elif ti.static(face == 4):
        u_norm = v_known[2]
    else:
        u_norm = -v_known[2]
    rho_val = (sigma_other + 2.0 * sigma_opp) / (1.0 - u_norm)
    rho[i, j, k] = rho_val

    # Zou/He: f_missing = f_opposite[neighbor] + tangential_correction + velocity_term.
    for q_idx in ti.static(range(5)):
        q_miss = ti.static(_D3Q19_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D3Q19_NEBB_OPPOSITE[face][q_idx])
        opp_val = _aa_read(f_comp, LR, q_opp, i, j, k, even_step)
        tang_corr = _nebb_tangential_correction_3d_AA(
            face, q_idx, i, j, k, f_comp, LR, even_step
        )
        vel_term = _nebb_velocity_term_3d(face, q_idx, rho_val, v_known)
        if even_step:
            ti.static(f_comp[LR[q_miss]])[i, j, k] = opp_val + tang_corr + vel_term
        else:
            ti.static(f_comp[q_miss])[i, j, k] = opp_val + tang_corr + vel_term


@ti.func
def _nebb_pressure_inlet_3d_AA(
    face: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32,
    rho: ti.template(), v: ti.template(), f_comp: ti.template(),
    rho_BC: ti.template(), even_step: ti.i32, e19: ti.template(),
    LR: ti.template(), w19: ti.template(),
):
    """AA pressure inlet: fixed rho with phase-aware interior extrapolation."""
    ni, nj, nk = _neighbor_3d(face, i, j, k)
    rho_b = rho_BC[face]
    v_b = v[ni, nj, nk]
    rho_n = rho[ni, nj, nk]
    uv_b = v_b.dot(v_b)
    uv_n = v[ni, nj, nk].dot(v[ni, nj, nk])
    rho[i, j, k] = rho_b
    v[i, j, k] = v_b
    for q in ti.static(range(19)):
        fb = _feq19_inline(q, rho_b, v_b, e19, uv_b, w19)
        fn = _feq19_inline(q, rho_n, v[ni, nj, nk], e19, uv_n, w19)
        val = fb + (_aa_read(f_comp, LR, q, ni, nj, nk, even_step) - fn)
        if even_step:
            ti.static(f_comp[LR[q]])[i, j, k] = val
        else:
            ti.static(f_comp[q])[i, j, k] = val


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
    e19: ti.template(),
    LR: ti.template(),
    w19: ti.template(),
):
    """AA NEBB dispatch for wall, velocity inlet, pressure inlet, outlet."""
    if ti.static(bc_is_wall):
        _nebb_wall_3d_AA(face, i, j, k, rho, v, f_comp, even_step, e19, LR)
    elif ti.static(bc_is_pressure_inlet):
        _nebb_pressure_inlet_3d_AA(face, i, j, k, rho, v, f_comp, rho_BC, even_step, e19, LR, w19)
    elif ti.static(bc_is_inlet):
        _nebb_inlet_3d_AA(face, i, j, k, rho, v, f_comp, v_BC, even_step, e19, LR, w19)
    elif ti.static(bc_is_outlet):
        _nebb_outlet_3d_AA(face, i, j, k, rho, v, f_comp, rho_BC, even_step, e19, LR, w19)


@ti.func
def _nebb_outlet_3d_AA(
    face: ti.template(),
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    rho_BC: ti.template(),
    even_step: ti.i32,
    e19: ti.template(),
    LR: ti.template(),
    w19: ti.template(),
):
    """NEBB outlet for AA mode: Zou/He pressure BC (rho from rho_BC[face], normal velocity
    from the momentum flux, 5 missing dirs filled NEE-style as in _nebb_inlet_3d_AA)."""
    rho_val = rho_BC[face]

    # Zou/He pressure BC: S = Σ_other + 2·Σ_opp (9 non-opposite known dirs + 5 opposites, both
    # phase-remapped). The 5 opposites must NOT also be in Σ_other — that biases the outflow velocity.
    sigma_other = 0.0
    sigma_opp = 0.0
    for q in ti.static(range(19)):
        if ti.static(q not in _D3Q19_NEBB_MISSING[face]):
            if ti.static(q in _D3Q19_NEBB_OPPOSITE[face]):
                sigma_opp += _aa_read(f_comp, LR, q, i, j, k, even_step)
            else:
                sigma_other += _aa_read(f_comp, LR, q, i, j, k, even_step)

    S = sigma_other + 2.0 * sigma_opp

    # Zou/He normal velocity: u_norm = ±(1 - S/rho)
    if ti.static(face == 0):
        u_norm = 1.0 - S / rho_val
        v[i, j, k] = ti.Vector([u_norm, 0.0, 0.0])
    elif ti.static(face == 1):
        u_norm = -1.0 + S / rho_val
        v[i, j, k] = ti.Vector([u_norm, 0.0, 0.0])
    elif ti.static(face == 2):
        v_norm = 1.0 - S / rho_val
        v[i, j, k] = ti.Vector([0.0, v_norm, 0.0])
    elif ti.static(face == 3):
        v_norm = -1.0 + S / rho_val
        v[i, j, k] = ti.Vector([0.0, v_norm, 0.0])
    elif ti.static(face == 4):
        w_norm = 1.0 - S / rho_val
        v[i, j, k] = ti.Vector([0.0, 0.0, w_norm])
    else:
        w_norm = -1.0 + S / rho_val
        v[i, j, k] = ti.Vector([0.0, 0.0, w_norm])

    v_known = v[i, j, k]
    rho[i, j, k] = rho_val

    # Zou/He: f_missing = f_opposite[neighbor] + tangential_correction + velocity_term (outlet: u_t = 0).
    for q_idx in ti.static(range(5)):
        q_miss = ti.static(_D3Q19_NEBB_MISSING[face][q_idx])
        q_opp = ti.static(_D3Q19_NEBB_OPPOSITE[face][q_idx])
        opp_val = _aa_read(f_comp, LR, q_opp, i, j, k, even_step)
        tang_corr = _nebb_tangential_correction_3d_AA(
            face, q_idx, i, j, k, f_comp, LR, even_step
        )
        vel_term = _nebb_velocity_term_3d(face, q_idx, rho_val, v_known)
        if even_step:
            ti.static(f_comp[LR[q_miss]])[i, j, k] = opp_val + tang_corr + vel_term
        else:
            ti.static(f_comp[q_miss])[i, j, k] = opp_val + tang_corr + vel_term


@ti.func
def apply_regularized_flow_face_3d(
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
    e19: ti.template(),
    LR: ti.template(),
    w19: ti.template(),
):
    """D3Q19 Regularized BC for one face point (face 0-5 compile-time): reconstructs the 5
    inflow directions from the interior neighbor's non-equilibrium stress tensor; wall BC
    sets v=0 and takes rho from the interior neighbor."""
    if solid[i, j, k] < 1.0:
        ni, nj, nk = _neighbor_3d(face, i, j, k)

        if ti.static(bc_is_fixed_v):
            pi, pj, pk = _profile_index_3d(face, i, j, k)
            v[i, j, k] = v_bc_profile[face][pi, pj, pk]
        elif ti.static(bc_is_zero_grad_v):
            v[i, j, k] = v[ni, nj, nk]
        elif ti.static(bc_is_convective_v):
            v_bc = ti.Vector([0.0, 0.0, 0.0])  # pre-declare (visible after static-if)
            if ti.static(face == 0) or ti.static(face == 1):
                u_conv = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][0])
                alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
                v_bc[0] = v[i, j, k][0] - alpha_v * (v[i, j, k][0] - v[ni, nj, nk][0])
                v_bc[1] = v[ni, nj, nk][1]
                v_bc[2] = v[ni, nj, nk][2]
            elif ti.static(face == 2) or ti.static(face == 3):
                u_conv = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][1])
                alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
                v_bc[1] = v[i, j, k][1] - alpha_v * (v[i, j, k][1] - v[ni, nj, nk][1])
                v_bc[2] = v[ni, nj, nk][2]
                v_bc[0] = v[ni, nj, nk][0]
            else:
                u_conv = conv_speed[face] if conv_speed[face] > 0 else ti.abs(v[ni, nj, nk][2])
                alpha_v = ti.min(u_conv * conv_alpha[face], conv_alpha[face])
                v_bc[2] = v[i, j, k][2] - alpha_v * (v[i, j, k][2] - v[ni, nj, nk][2])
                v_bc[0] = v[ni, nj, nk][0]
                v_bc[1] = v[ni, nj, nk][1]
            v[i, j, k] = v_bc

        # Wall: velocity = 0
        if ti.static(bc_is_wall):
            v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])

        if ti.static(bc_is_fixed_rho):
            pi, pj, pk = _profile_index_3d(face, i, j, k)
            rho[i, j, k] = rho_bc_profile[face][pi, pj, pk]
        elif ti.static(bc_is_zero_grad_rho):
            rho[i, j, k] = rho[ni, nj, nk]
        elif ti.static(bc_is_convective_rho):
            # AB mode: raw conv_alpha (matches NEE AB behavior)
            rho[i, j, k] -= conv_alpha[face] * (rho[i, j, k] - rho[ni, nj, nk])

        # Read neighbor distribution & compute stress tensor
        rho_nb = 0.0
        u_nb_x = 0.0
        u_nb_y = 0.0
        u_nb_z = 0.0
        Pxx = 0.0
        Pyy = 0.0
        Pzz = 0.0
        Pxy = 0.0
        Pxz = 0.0
        Pyz = 0.0
        for q in ti.static(range(19)):
            fq = ti.static(f_comp[q])[ni, nj, nk]
            ex = e19[q][0]
            ey = e19[q][1]
            ez = e19[q][2]
            rho_nb += fq
            u_nb_x += fq * ex
            u_nb_y += fq * ey
            u_nb_z += fq * ez
            Pxx += fq * ex * ex
            Pyy += fq * ey * ey
            Pzz += fq * ez * ez
            Pxy += fq * ex * ey
            Pxz += fq * ex * ez
            Pyz += fq * ey * ez

        u_nb_x = u_nb_x / ti.max(rho_nb, 1e-20)
        u_nb_y = u_nb_y / ti.max(rho_nb, 1e-20)
        u_nb_z = u_nb_z / ti.max(rho_nb, 1e-20)

        cs2 = 1.0 / 3.0
        Peq_xx = rho_nb * u_nb_x * u_nb_x + rho_nb * cs2
        Peq_yy = rho_nb * u_nb_y * u_nb_y + rho_nb * cs2
        Peq_zz = rho_nb * u_nb_z * u_nb_z + rho_nb * cs2
        Peq_xy = rho_nb * u_nb_x * u_nb_y
        Peq_xz = rho_nb * u_nb_x * u_nb_z
        Peq_yz = rho_nb * u_nb_y * u_nb_z

        # Non-equilibrium stress
        Pneq_xx = Pxx - Peq_xx
        Pneq_yy = Pyy - Peq_yy
        Pneq_zz = Pzz - Peq_zz
        Pneq_xy = Pxy - Peq_xy
        Pneq_xz = Pxz - Peq_xz
        Pneq_yz = Pyz - Peq_yz

        rho_bc = rho[i, j, k]
        ubx = v[i, j, k][0]
        uby = v[i, j, k][1]
        ubz = v[i, j, k][2]
        uv = ubx * ubx + uby * uby + ubz * ubz

        # wall: use neighbor density (wall sets v=0, rho comes from BC)
        if ti.static(bc_is_wall):
            rho_bc = rho[i, j, k]  # already set by zero_grad or fixed

        inv_2cs4 = 4.5  # 1 / (2*cs⁴) = 1 / (2/9) = 4.5

        for q_idx in ti.static(range(5)):
            q = ti.static(D3Q19_INFLOW[face][q_idx])
            ex = e19[q][0]
            ey = e19[q][1]
            ez = e19[q][2]
            eu = ex * ubx + ey * uby + ez * ubz

            feq_q = w19[q] * rho_bc * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)

            # feq = w_q*ρ*(1 + 3*eu + 4.5*eu² - 1.5*uv);
            # f^neq = w_q*4.5*[Pneq_xx*(ex²-cs²) + Pneq_yy*(ey²-cs²) + Pneq_zz*(ez²-cs²)
            #                + 2*Pneq_xy*ex*ey + 2*Pneq_xz*ex*ez + 2*Pneq_yz*ey*ez]
            fnq_q = (
                w19[q]
                * inv_2cs4
                * (
                    Pneq_xx * (ex * ex - cs2)
                    + Pneq_yy * (ey * ey - cs2)
                    + Pneq_zz * (ez * ez - cs2)
                    + 2.0 * Pneq_xy * ex * ey
                    + 2.0 * Pneq_xz * ex * ez
                    + 2.0 * Pneq_yz * ey * ez
                )
            )

            ti.static(f_comp[q])[i, j, k] = feq_q + fnq_q


# D3Q7 scalar boundary — consolidated template dispatch (used by _scalarField.py).
# D3Q7 directions: 0:[0,0,0] 1:[1,0,0] 2:[-1,0,0] 3:[0,1,0] 4:[0,-1,0] 5:[0,0,1] 6:[0,0,-1]
# Per-face parameters (face 0-5): INFLOW = direction streaming FROM interior TO boundary;
# OUTFLOW = opposite of inflow; NONFLOW = all directions except inflow and outflow.
D3Q7_SCALAR_INFLOW = [1, 2, 3, 4, 5, 6]
D3Q7_SCALAR_OUTFLOW = [2, 1, 4, 3, 6, 5]
D3Q7_SCALAR_NONFLOW = [
    [0, 3, 4, 5, 6],  # face 0: x=0
    [0, 3, 4, 5, 6],  # face 1: x=nx-1
    [0, 1, 2, 5, 6],  # face 2: y=0
    [0, 1, 2, 5, 6],  # face 3: y=ny-1
    [0, 1, 2, 3, 4],  # face 4: z=0
    [0, 1, 2, 3, 4],  # face 5: z=nz-1
]


@ti.func
def _periodic_3d(
    nx: ti.i32, ny: ti.i32, nz: ti.i32,
    i: ti.i32, j: ti.i32, k: ti.i32,
):
    """Periodic wrap for 3D coordinates."""
    if i < 0:
        i += nx
    elif i >= nx:
        i -= nx
    if j < 0:
        j += ny
    elif j >= ny:
        j -= ny
    if k < 0:
        k += nz
    elif k >= nz:
        k -= nz
    return ti.Vector([i, j, k])


@ti.func
def apply_corner_equilibrium_aa(
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    es: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    e19: ti.template(),
    LR: ti.template(),
    w19: ti.template(),
    pex: ti.template(),
    pey: ti.template(),
    pez: ti.template(),
    active: ti.template(),
):
    """AA NEE 角点平衡重建（8 角点）。

    active：角点至少触及一面非周期时才盖章：全周期域的「角点」是周期缝上的内部点，写 feq 会
    抹掉局部非平衡。AB 的 NEE 在面盖章后调 apply_corner_equilibrium_3d；AA 此前无角点处理，
    角点由 3 个面各自 clamp 零梯度读，交点处分布不自洽。

    相位感知槽位（AA 单缓冲：偶相读 f_comp[q][nb] / 写 f_comp[LR[q]][ip]；奇相读
    f_comp[LR[q]][own] / 写 f_comp[q][own]），es = 刚完成的相位。ρ/v 由面函数已盖章。
    """
    ub = v[i, j, k]
    uv_b = ub.dot(ub)
    rho_b = rho[i, j, k]
    for q_idx in ti.static(range(19)):
        q = ti.static(q_idx)
        eu_b = e19[q].dot(ub)
        feq_b = rho_b * w19[q] * (1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
        if ti.static(not active):
            continue
        if es == 1:
            # 刚完成偶相 → 重写邻居 LR 槽（域内或周期回绕才写）
            ti_q = i + e19[q][0]
            tj_q = j + e19[q][1]
            tk_q = k + e19[q][2]
            ok = 1
            if ti_q < 0:
                if ti.static(pex):
                    ti_q += nx
                else:
                    ok = 0
            elif ti_q >= nx:
                if ti.static(pex):
                    ti_q -= nx
                else:
                    ok = 0
            if tj_q < 0:
                if ti.static(pey):
                    tj_q += ny
                else:
                    ok = 0
            elif tj_q >= ny:
                if ti.static(pey):
                    tj_q -= ny
                else:
                    ok = 0
            if tk_q < 0:
                if ti.static(pez):
                    tk_q += nz
                else:
                    ok = 0
            elif tk_q >= nz:
                if ti.static(pez):
                    tk_q -= nz
                else:
                    ok = 0
            if ok == 1:
                ti.static(f_comp[LR[q]])[ti_q, tj_q, tk_q] = feq_b
        else:
            # 刚完成奇相 → 重写本格 q 槽（下一偶相邻居读这里）
            ti.static(f_comp[q])[i, j, k] = feq_b


@ti.func
def apply_corner_equilibrium_3d(
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    rho: ti.template(),
    v: ti.template(),
    f_comp: ti.template(),
    even_step: ti.i32,
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    e19: ti.template(),
    LR: ti.template(),
    w19: ti.template(),
):
    """Set ALL 19 f directions to equilibrium at a 3D corner cell (the corner's ρ and v
    must already be set by face-wise BC processing). D3Q19 equilibrium, cs²=1/3;
    even_step=0 (always even) for AB mode."""
    ub = v[i, j, k]
    uv_b = ub.dot(ub)
    rho_b = rho[i, j, k]
    for q_idx in ti.static(range(19)):
        q = ti.static(q_idx)
        eu_b = e19[q].dot(ub)
        feq_bdy = rho_b * w19[q] * (
            1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b
        )
        if even_step:
            ip = _periodic_3d(nx, ny, nz,
                              i + e19[q][0], j + e19[q][1], k + e19[q][2])
            ti.static(f_comp[LR[q]])[ip[0], ip[1], ip[2]] = feq_bdy
        else:
            ti.static(f_comp[q])[i, j, k] = feq_bdy
