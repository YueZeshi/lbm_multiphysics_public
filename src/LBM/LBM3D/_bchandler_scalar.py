"""D3Q7 scalar BC handlers -- NEE for AA and AB streaming.

Role:
    NEE scalar BC for D3Q7, including the mass-fraction fixed-value face
    reconstruction. All @ti.func -- compile-time inlined.
Callers:
    _boundary.py (per-face orchestration) and _scalarField.py (field BC stamp).
"""
import taichi as ti

from ..common._eq import equilibrium_cs4
from ._bchandler import D3Q7_SCALAR_INFLOW, D3Q7_SCALAR_OUTFLOW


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
    """Periodic BC check for 3D scalar field (D3Q7)."""
    if i < 0 or i >= f_comp.shape[0]:
        return 1  # out of bounds
    if j < 0 or j >= f_comp.shape[1]:
        return 1
    if k < 0 or k >= f_comp.shape[2]:
        return 1
    return 0


@ti.func
def apply_NEE_scalar_face_AB(
    face: ti.template(),
    i: ti.i32, j: ti.i32, k: ti.i32,
    nx: ti.i32, ny: ti.i32, nz: ti.i32,
    S: ti.template(),
    g_comp: ti.template(),
    raw_S: ti.template(),
    s_BC: ti.template(),
    bc_is_fixed: ti.template(),
    bc_is_zero_grad: ti.template(),
    bc_is_no_slip: ti.template(),
    is_temperature: ti.template(),
    is_solid_temp: ti.template(),
    dS: ti.template(),
    e7: ti.template(), w7: ti.template(),
    u: ti.template(),
    rho: ti.template(),
):
    """NEE scalar boundary for AB streaming (D3Q7).

    noSlip = zeroGradient's no-flux behaviour plus an explicit population reflect: fraction mirrored
    from the neighbour, the streamed interior->boundary OUTFLOW population kept (never NEE-overwritten)
    and copied into the INFLOW slot -- zero net normal flux -- with the amplitude keeping the boundary
    cell's own pre-BC sum(g). TS adiabatic faces keep ``own_raw + dS``: snapping the amplitude to the
    neighbour deletes the booked gas-solid / reaction enthalpy every step (measured ~12-25x suppression).
    """
    ni, nj, nk = _neighbor_3d(face, i, j, k)

    if ti.static(bc_is_fixed):
        S[i, j, k] = s_BC[face]
    elif ti.static(bc_is_zero_grad or bc_is_no_slip):
        S[i, j, k] = S[ni, nj, nk]

    q_in = ti.static(D3Q7_SCALAR_INFLOW[face])
    q_out = ti.static(D3Q7_SCALAR_OUTFLOW[face])
    reflected = 0.0
    if ti.static(bc_is_no_slip):
        reflected = ti.static(g_comp[q_out])[i, j, k]
    # 2D own_raw convention: the boundary cell's sum(g) BEFORE any correction -- computed here (not
    # read from raw_S) because TF/TS never populate raw_S in 3D.
    own_raw = ti.static(g_comp[0])[i, j, k]
    for q in ti.static(range(1, 7)):
        own_raw += ti.static(g_comp[q])[i, j, k]

    S_bdy = S[i, j, k]
    u_bdy = u[i, j, k]

    for q in ti.static(range(7)):
        if ti.static(bc_is_no_slip and q == q_out):
            # Keep the streamed interior→boundary population (2D parity); the reflect below copies it
            # into the inflow slot.
            continue
        geq_bdy = equilibrium_cs4(q, S_bdy, u_bdy, w7, e7)
        g_nbr = ti.static(g_comp[q])[ni, nj, nk]
        geq_nbr = equilibrium_cs4(q, S[ni, nj, nk], u[ni, nj, nk], w7, e7)
        ti.static(g_comp[q])[i, j, k] = geq_bdy + (g_nbr - geq_nbr)
    if ti.static(bc_is_no_slip):
        ti.static(g_comp[q_in])[i, j, k] = reflected

    total_current = ti.static(g_comp[0])[i, j, k]
    for q in ti.static(range(1, 7)):
        total_current += ti.static(g_comp[q])[i, j, k]
    # Target the recovered macroscopic scalar: S = sum(g)/Yall is scale-invariant, so never multiply by
    # Yall; rho-scaling only retracks the raw amplitude.
    total_target = S[i, j, k]
    if ti.static(not is_temperature):
        # 物种 sum(g) 携带原始浓度；S = phi/Yall 与 raw 不同标度，故零梯度只镜像分数 S_bdy=S_nbr，
        # 振幅保持本格 raw_S（无通量，出流由流动带走）；镜像邻格 raw_S 会把边界格质量吸附到内格
        # （实测 +21%，慢裂解链上放大到 ~5×）。定值 (s_BC) 场景按 S*rho 回退（2D 约定）。
        if ti.static(bc_is_zero_grad or bc_is_no_slip):
            total_target = raw_S[i, j, k]
        else:
            total_target *= rho[i, j, k]
    elif ti.static(is_solid_temp and (bc_is_zero_grad or bc_is_no_slip)):
        # 固相温度绝热面：振幅 = 本格 pre-BC sum(g) + 本步已记账源项（气固换热 / 反应焓 / 辐射）；
        # 吸附到邻格值会每步删掉该源。
        total_target = own_raw + dS[i, j, k]
    diff = total_target - total_current
    for q in ti.static(range(7)):
        ti.static(g_comp[q])[i, j, k] += diff * w7[q]
    # raw_S 必须与 BC pin 的振幅一致：碰撞用它作平衡振幅，沿用 macro 恢复的 pre-BC 流值会让 BGK
    # 过松弛（ω>1）把差值逐级放大成指数失稳。
    raw_S[i, j, k] = total_target


@ti.func
def apply_NEE_scalar_AA_face(
    face: ti.template(),
    i: ti.i32, j: ti.i32, k: ti.i32,
    nx: ti.i32, ny: ti.i32, nz: ti.i32,
    S: ti.template(),
    g_comp: ti.template(),
    raw_S: ti.template(),
    s_BC: ti.template(),
    bc_is_fixed: ti.template(),
    bc_is_zero_grad: ti.template(),
    bc_is_no_slip: ti.template(),
    even_step: ti.i32,
    e7: ti.template(), w7: ti.template(),
    u: ti.template(),
    is_temperature: ti.template(),
    rho: ti.template(),
    LR: ti.template(),
):
    """NEE scalar boundary for AA (even-odd) streaming (D3Q7).

    fixedValue temperature uses NEE reconstruction, not direct equilibrium seeding (seeding loses the
    interior gradient: profile error 0.78 vs 0.97); the residual 1-2% AA-vs-AB gap is the single-buffer
    half-step BC delay. noSlip = zeroGradient plus an S mirror -- the single-buffer handler has no
    population reflect.
    """
    if ti.static(bc_is_fixed):
        S[i, j, k] = s_BC[face]
    elif ti.static(bc_is_zero_grad or bc_is_no_slip):
        ni, nj, nk = _neighbor_3d(face, i, j, k)
        S[i, j, k] = S[ni, nj, nk]

    ni, nj, nk = _neighbor_3d(face, i, j, k)
    n2i, n2j, n2k = _neighbor_3d(face, ni, nj, nk)

    u_bdy = u[i, j, k]
    u_nbr = u[ni, nj, nk]
    u_n2 = u[n2i, n2j, n2k]

    for q in ti.static(range(7)):
        geq_bdy = equilibrium_cs4(q, S[i, j, k], u_bdy, w7, e7)
        if even_step:
            g_nbr = ti.static(g_comp[q])[ni, nj, nk]
            geq_nbr = equilibrium_cs4(q, S[ni, nj, nk], u_nbr, w7, e7)
            ti.static(g_comp[LR[q]])[ni, nj, nk] = geq_bdy + (g_nbr - geq_nbr)
        else:
            g_nbr = ti.static(g_comp[q])[n2i, n2j, n2k]
            geq_nbr = equilibrium_cs4(q, S[n2i, n2j, n2k], u_n2, w7, e7)
            ti.static(g_comp[q])[i, j, k] = geq_bdy + (g_nbr - geq_nbr)

    # Enforce the target macroscopic scalar on the boundary cell: S = sum(g)/Yall is scale-invariant, so
    # never multiply by Yall; rho-scaling only hits raw.
    total_current = ti.static(g_comp[0])[i, j, k]
    for q in ti.static(range(1, 7)):
        total_current += ti.static(g_comp[q])[i, j, k]
    total_target = S[i, j, k]
    if ti.static(not is_temperature):
        # 同 AB: 3D 物种 S=phi/Yall，零梯度复制邻格 raw_S 防壁面质量汇，但复制振幅会把边界格质量吸附
        # 到内格（实测 +21%，慢裂解链上放大到 ~5×）。只镜像分数 S_bdy=S_nbr，振幅保持本格 raw_S。
        if ti.static(bc_is_zero_grad or bc_is_no_slip):
            total_target = raw_S[i, j, k]
        else:
            total_target *= rho[i, j, k]
    diff = total_target - total_current
    for q in ti.static(range(7)):
        ti.static(g_comp[q])[i, j, k] += diff * w7[q]
    # 同 AB：pin raw_S 与 BC 振幅一致，避免边界碰撞过松弛放大（AA 物种路径）
    raw_S[i, j, k] = total_target


@ti.func
def apply_mass_fraction_fixed_AB(
    face: ti.template(), i, snapshot: ti.template(), output: ti.template(),
    values: ti.template(), rho: ti.template(), velocity: ti.template(),
    weights: ti.template(), directions: ti.template(),
):
    """Current-time capacity*Y NEE for the 3D mass_fraction face stamp.

    Boundary population = geq(capacity*Y_face) + (neighbour snapshot - geq(neighbour inventory)) with a
    rest-only correction preserving the first moment. `rho` and `velocity` are generic capacity/velocity
    fields (caller dispatches by form: flow rho/v for plain mass_fraction, porous_R/porous_u for
    mass_fraction_porous). The snapshot is read-only across faces, so a corner cell's two stamps see
    immutable neighbour data (one writer per cell).
    """
    ni, nj, nk = _neighbor_3d(face, i[0], i[1], i[2])
    neighbor = ti.Vector([ni, nj, nk])
    phi_neighbor = 0.0
    for q in ti.static(range(7)):
        phi_neighbor += snapshot[neighbor][q]
    target = rho[i] * values[face]
    total = 0.0
    for q in ti.static(range(7)):
        value = (
            equilibrium_cs4(q, target, velocity[i], weights, directions)
            + snapshot[neighbor][q]
            - equilibrium_cs4(q, phi_neighbor, velocity[neighbor], weights, directions)
        )
        output[q][i[0], i[1], i[2]] = value
        total += value
    # Rest-only correction preserves the reconstructed first moment.
    output[0][i[0], i[1], i[2]] += target - total
