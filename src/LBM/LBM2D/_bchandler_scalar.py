"""D2Q5 scalar BC handlers — NEE for AA and AB streaming.

Role:
    D2Q5 scalar BC handlers -- NEE for AA and AB streaming, mass-fraction
    fixed-value face reconstruction. All @ti.func (compile-time inlined).
    Kept separate from _bchandler.py on purpose: the D2Q5 NEE/sync direction
    tables are self-contained and _bchandler.py is already 1700+ lines.
Callers:
    _boundary.py (per-face orchestration) and _scalarField.py (the field's
    own BC stamping).
"""
import taichi as ti

from ..util.constant import D2Q5_LR
from . import _collision as collision

# D2Q5 inflow index sets per face (face order 0..3 = right/left/top/bottom)
D2Q5_INFLOW = [[1], [3], [2], [4]]

# D2Q5 non-flow directions per face (directions parallel to the boundary)
D2Q5_NONFLOW = [
    [0, 2, 4],
    [0, 2, 4],
    [0, 1, 3],
    [0, 1, 3],
]

# D2Q5 G_comp sync direction sets per face
D2Q5_GCOMP_SYNC = [
    [0, 1, 2, 4],
    [0, 2, 3, 4],
    [0, 1, 2, 3],
    [0, 1, 3, 4],
]

# D2Q5 LR（反向方向映射）定义在 util/constant.py，与 ax 共享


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
    """Periodic wrap on 2D grid."""
    if i < 0:
        i += nx
    elif i >= nx:
        i -= nx
    if j < 0:
        j += ny
    elif j >= ny:
        j -= ny
    return i, j


@ti.func
def apply_NEE_scalar_AA_face(
    face: ti.template(),
    i: ti.i32, j: ti.i32, k: ti.i32,
    S: ti.template(),
    g_comp: ti.template(),
    s_BC: ti.template(),
    bc_is_fixed: ti.template(),
    bc_is_zero_grad: ti.template(),
    bc_is_no_slip: ti.template(),
    even_step: ti.i32,
    e5: ti.template(), w5: ti.template(),
    u: ti.template(),
    is_temperature: ti.template(),
    rho: ti.template(),
    LR: ti.template(),
):
    """NEE scalar boundary for AA (Even-Odd) streaming (D2Q5).
    """
    ni_m, nj_m = _neighbor(face, i, j)
    if ti.static(bc_is_fixed):
        S[i, j, k] = s_BC[face]
    elif ti.static(bc_is_zero_grad):
        S[i, j, k] = S[ni_m, nj_m, k]
    elif ti.static(bc_is_no_slip):
        S[i, j, k] = S[ni_m, nj_m, k]

    # Boundary cell's own raw distribution amplitude before any correction.
    own_raw = ti.static(g_comp[0])[i, j]
    for q_idx in ti.static(range(1, 5)):
        own_raw += ti.static(g_comp[q_idx])[i, j]

    q = ti.static(D2Q5_INFLOW[face][0])
    geq_bdy = collision.geq5(q, S[i, j, k], u[i, j, k], w5, e5)
    if even_step:
        # Post-even: b→n leg lives in slot LR[q] at n (written by b's kernel).
        g_nbr = ti.static(g_comp[q])[ni_m, nj_m]
        geq_nbr = collision.geq5(q, S[ni_m, nj_m, k], u[ni_m, nj_m, k], w5, e5)
        ti.static(g_comp[LR[q]])[ni_m, nj_m] = geq_bdy + (g_nbr - geq_nbr)
    else:
        # Post-odd: b→n leg is pending at b in slot q.
        n2i, n2j = _neighbor(face, ni_m, nj_m)
        g_in = ti.static(g_comp[q])[n2i, n2j]
        geq_in = collision.geq5(q, S[n2i, n2j, k], u[n2i, n2j, k], w5, e5)
        ti.static(g_comp[q])[i, j] = geq_bdy + (g_in - geq_in)

    total_current = ti.static(g_comp[0])[i, j]
    for q_idx in ti.static(range(1, 5)):
        q_m = ti.static(q_idx)
        total_current += ti.static(g_comp[q_m])[i, j]
    # Temperature targets the normalized S directly. Species recovery divides
    # by ρ (S = Σg/ρ): fixedValue keeps the S·ρ convention, zeroGradient/noSlip
    # keeps the cell's OWN raw amplitude (no snapping = mass conservation).
    total_target = S[i, j, k]
    if ti.static(not is_temperature):
        if ti.static(bc_is_zero_grad or bc_is_no_slip):
            total_target = own_raw
        else:
            total_target *= rho[i, j, k]
    diff = total_target - total_current
    for q_m in ti.static(range(5)):
        ti.static(g_comp[q_m])[i, j] += diff * w5[q_m]


@ti.func
def apply_mass_fraction_fixed_AB(
    face: ti.template(), i, snapshot: ti.template(), output: ti.template(),
    values: ti.template(), rho: ti.template(), velocity: ti.template(),
    weights: ti.template(), directions: ti.template(),
):
    """Current-time rhoY NEE; snapshot is read-only across all faces."""
    ni, nj = _neighbor(face, i[0], i[1])
    neighbor = ti.Vector([ni, nj, i[2]])
    phi_neighbor = snapshot[neighbor].sum()
    target = rho[i] * values[face]
    total = 0.0
    for q in ti.static(range(5)):
        value = (collision.geq5(q, target, velocity[i], weights, directions)
                 + snapshot[neighbor][q]
                 - collision.geq5(q, phi_neighbor, velocity[neighbor], weights, directions))
        output[q][i[0], i[1]] = value
        total += value
    # Rest-only correction preserves the reconstructed first moment.
    output[0][i[0], i[1]] += target - total


@ti.func
def apply_NEE_scalar_face_AB(
    face: ti.template(),
    i: ti.i32, j: ti.i32, k: ti.i32,
    S: ti.template(),
    g_comp: ti.template(),
    G_comp: ti.template(),
    dS: ti.template(),
    s_BC: ti.template(),
    bc_is_fixed: ti.template(),
    bc_is_zero_grad: ti.template(),
    bc_is_no_slip: ti.template(),
    is_wall_face: ti.template(),
    is_temperature: ti.template(),
    is_solid_temp: ti.template(),
    e5: ti.template(), w5: ti.template(),
    u: ti.template(), rho: ti.template(),
):
    ni, nj = _neighbor(face, i, j)

    if ti.static(bc_is_fixed):
        S[i, j, k] = s_BC[face]
    elif ti.static(bc_is_zero_grad):
        S[i, j, k] = S[ni, nj, k]
    elif ti.static(bc_is_no_slip):
        S[i, j, k] = S[ni, nj, k]

    if ti.static(not is_temperature and (bc_is_zero_grad or bc_is_no_slip)
                 and is_wall_face):
        # Zero-flux wall (D2Q5): the streaming step already reflects every
        # outgoing population into the opposite slot of the same cell, which is
        # the exact bounce-back and is mass-exact by construction. Rewriting
        # populations here (NEE reconstruction) and then forcing sum(g) back to
        # the pre-BC value is a non-conservative source: the per-cell term
        # own_raw - sum(g) does not sum to zero over the boundary, so a reacting
        # boundary cell loses its net exchange with the interior every step
        # (measured: 2D wall + gas<->solid source drifts 0.8-4.2 % in 6 steps,
        # while the same case is exact on a periodic domain).
        return

    # Boundary cell's own raw distribution amplitude before any correction.
    own_raw = ti.static(g_comp[0])[i, j]
    for q_idx in ti.static(range(1, 5)):
        own_raw += ti.static(g_comp[q_idx])[i, j]

    S_bdy = S[i, j, k]
    u_bdy = u[i, j, k]

    for q_idx in ti.static(range(3)):
        q = ti.static(D2Q5_NONFLOW[face][q_idx])
        geq_bdy = collision.geq5(q, S_bdy, u_bdy, w5, e5)
        g_nbr = ti.static(g_comp[q])[ni, nj]
        geq_nbr = collision.geq5(q, S[ni, nj, k], u[ni, nj, k], w5, e5)
        ti.static(g_comp[q])[i, j] = geq_bdy + (g_nbr - geq_nbr)

    q = ti.static(D2Q5_INFLOW[face][0])
    if ti.static(bc_is_no_slip):
        out_dir = ti.static(D2Q5_LR[q])
        ti.static(g_comp[q])[i, j] = ti.static(g_comp[out_dir])[i, j]
    else:
        geq_bdy = collision.geq5(q, S_bdy, u_bdy, w5, e5)
        g_nbr = ti.static(g_comp[q])[ni, nj]
        geq_nbr = collision.geq5(q, S[ni, nj, k], u[ni, nj, k], w5, e5)
        ti.static(g_comp[q])[i, j] = geq_bdy + (g_nbr - geq_nbr)

    total_current = ti.static(g_comp[0])[i, j]
    for q_idx in ti.static(range(1, 5)):
        q = ti.static(q_idx)
        total_current += ti.static(g_comp[q])[i, j]
    # Temperature targets the normalized S directly. Species recovery divides
    # by ρ (S = Σg/ρ): fixedValue keeps the S·ρ convention, zeroGradient/noSlip
    # keeps the cell's OWN raw amplitude (no snapping = mass conservation).
    total_target = S[i, j, k]
    if ti.static(not is_temperature):
        if ti.static(bc_is_zero_grad or bc_is_no_slip):
            total_target = own_raw
        else:
            total_target *= rho[i, j, k]
    elif ti.static(is_solid_temp and (bc_is_zero_grad or bc_is_no_slip)):
        # Adiabatic solid temperature: own amplitude PLUS this step's volumetric
        # source (exchange / reaction enthalpy / radiation) — snapping to the
        # neighbour's temperature deletes that source (measured ~12-25x).
        total_target = own_raw + dS[i, j, k]
    diff = total_target - total_current
    for q in ti.static(range(5)):
        val = ti.static(g_comp[q])[i, j] + diff * w5[q]
        ti.static(g_comp[q])[i, j] = val
        ti.static(G_comp[q])[i, j] = val
