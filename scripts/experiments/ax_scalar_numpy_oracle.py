"""Float64 numpy oracle of the LBM_ax AB D2Q5 scalar pipeline (u=0, no source).

Replicates step_ab_scalar_sources + _ab_scalar_stream + step_ab_macro_scalar
one-to-one so correction variants can be iterated offline.  Validates against
the Taichi solver to f32 tolerance, then measures eigenmode decay + inventory
drift for each cylindrical-correction variant.

Usage: PYTHONPATH=src uv run python scripts/experiments/ax_scalar_numpy_oracle.py
"""
import numpy as np

W5 = np.array([1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
E5 = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)])
LR = (0, 3, 4, 1, 2)


def make_state(nr, nz, field, D=0.05, dt=1.0, dx=1.0):
    r = np.arange(nr) + 0.5
    g = np.zeros((5, nr, nz))
    for q in range(5):
        g[q] = (r * W5[q])[:, None] * field[:, None]
    return dict(nr=nr, nz=nz, D=D, dt=dt, dx=dx, r=r.astype(np.float64), g=g,
                S=field.astype(np.float64).copy())


def step(st, variant="none", closure="reflect", r_arr=None):
    proj = variant.endswith("|proj")
    if proj:
        variant = variant[: -len("|proj")]
    # Plan C full: the axis cell is a pure FV boundary node.  The link (0,1)
    # quanta are folded home on BOTH sides pre-stream (LBM exchange across
    # the link is switched off entirely), and an explicit physical face flux
    # dSH_ax = D*(phi_1 - phi_ax) is applied post-stream (pairwise on q0).
    # This kills the +w*phi*dr axis pump at its root: cell 0 never runs the
    # r-weighted link machinery, so its phi equilibrium is the physical one.
    fvC = variant.endswith("|fvC")
    if fvC:
        variant = variant[: -len("|fvC")]
    """closure: reflect (current) | mirror (axis odd-H ghost + zeroGradient wall
    even-phi ghost) | mirror_axis | mirror_wall"""
    nr, nz, r, g = st["nr"], st["nz"], st["r"], st["g"]
    D, dt, dx = st["D"], st["dt"], st["dx"]
    tau = 3.0 * D * dt / dx**2 + 0.5
    om = 1.0 / tau
    d_lu = (tau - 0.5) / 3.0
    phi = st["S"]  # recovered (clamped) field from previous macro
    # Fix B: axis cell bookkeeping uses the effective radius r_eff = dx
    # (its own outward face) instead of r0 = dx/2, removing the 3x quantum
    # weight mismatch against cell 1 that drove the axis phi inflation.
    if r_arr is None:
        r_arr = r.copy()
        r_arr[0] = dx
    G = np.zeros_like(g)
    for i in range(nr):
        for j in range(nz):
            H = g[:, i, j].copy()
            S = H.sum() / r_arr[i]
            Heq = r_arr[i] * S * W5
            H = H - om * (H - Heq)
            # ── cylindrical correction variants (post-collision) ──
            if variant == "pairwise":
                if i < nr - 1:
                    H[1] += d_lu * 0.5 * (S + phi[i + 1])
                if i > 0:
                    H[3] -= d_lu * 0.5 * (phi[i - 1] + S)
            elif variant == "pairwise_mirror":
                # + q0 boundary patches so end cells get the mirror-extended
                # telescoping value instead of the truncated +/- gamma
                if i < nr - 1:
                    H[1] += d_lu * 0.5 * (S + phi[i + 1])
                if i > 0:
                    H[3] -= d_lu * 0.5 * (phi[i - 1] + S)
                if i == 0:
                    H[0] += d_lu * 0.5 * (S - phi[1])
                if i == nr - 1:
                    H[0] += d_lu * 0.5 * (phi[i - 1] - S)
            elif variant in ("pairwise_interior", "pairwise_interior_strict", "strict+block21"):
                # correction only on FULLY interior links: both the sender
                # boost and the receiver reduction of link (k,k+1) are booked
                # only when 2 <= k+1 <= nr-2, so no link is half-corrected
                # (a half-corrected link leaks gamma per step)
                if 1 <= i <= nr - 3:
                    # BOTH sides of link (i,i+1) must read gamma from the
                    # SAME stored field — mixing the local S with the stored
                    # phi breaks bitwise pairing and leaks mass wherever
                    # S != phi (clamped/z-copied boundary cells).
                    H[1] += d_lu * 0.5 * (phi[i] + phi[i + 1])
                if 2 <= i <= nr - 2:
                    H[3] -= d_lu * 0.5 * (phi[i - 1] + phi[i])
            elif variant == "field_iso":
                # direct -D*dphi/dr field term as iso source (telescoping
                # endpoint at boundaries: mirror)
                if i == 0:
                    corr = d_lu * 0.5 * (phi[0] - phi[1])
                elif i == nr - 1:
                    corr = d_lu * 0.5 * (phi[i - 1] - phi[i])
                else:
                    corr = -d_lu * 0.5 * (phi[i + 1] - phi[i - 1])
                H += W5 * corr
            # negative-population fold (conservative)
            for q in range(5):
                if H[q] < 0.0:
                    H[0] += H[q]
                    H[q] = 0.0
            # ── per-link exact exchange correction (mode 20 candidate) ──
            # Each radial link (k,k+1) has actual net exchange
            # E_k = H1*(k) - H3*(k+1) (cell k's perspective).  For a uniform
            # field E_k = -w*phi*dx != 0: a spurious leftward current sourced
            # at the wall and sunk at the axis (THE artifact).  Force
            # E_k -> F_des(k+1/2) = -D_lu*r_face*(phi_{k+1}-phi_k)/dx by
            # scaling the RIGHT cell's outgoing q3 with a keep-at-home q0
            # transfer (conservative: the mass never leaves the sender).
            # delta_k = F_des - E_k, booked at cell k+1: H3 -= delta, H0 += delta.
            # Replicating H1*(k) from the shared pre-collision buffer keeps
            # the two sides' books bitwise identical.
            if variant.startswith("exchange") or variant.startswith("strict+exchange") or variant.endswith("axscale"):
                # Plan A': axis-link phi-consistent send scaling at cell 1:
                # cell 1's leftward send to the axis is rescaled to the
                # AXIS's own r-weight (r0/r1), so the axis cell's phi reads
                # the neighbor's phi correctly (no 3x r-weight inflation).
                # The removed part stays at cell 1 (q0) — conservative.
                # Plan A': axis-link phi-consistent send scaling at cell 1:
                # cell 1's leftward send to the axis is rescaled to the
                # AXIS's own r-weight (r0/r1), so the axis cell's phi reads
                # the neighbor's phi correctly (no 3x r-weight inflation).
                # The removed part stays at cell 1 (q0) — conservative.
                # (Skipped under fvC: the axis link is closed there.)
                if i == 1 and not fvC:
                    over = H[3] * (1.0 - r[0] / r[1])
                    H[3] -= over
                    H[0] += over
                lam = float(variant.split("|lam")[1]) if "|lam" in variant else 1.0
                S_here = H.sum() / r[i]
                if i >= (2 if fvC else 1):
                    S_nb = g[:, i - 1, j].sum() / r[i - 1]
                    H1c_nb = g[1, i - 1, j] - om * (g[1, i - 1, j] - W5[1] * r[i - 1] * S_nb)
                    delta = lam * (-d_lu * i * (S_here - S_nb) - (H1c_nb - H[3]))
                    delta = min(delta, H[3])
                    delta = max(delta, -H[0])
                    H[3] -= delta
                    H[0] += delta
            # ── endpoint FV projection (in-loop, replica-paired) ──
            # The reflected axis/wall closures give the end cells a transport
            # pump (+w*phi*dr axis, -w*phi*dr wall).  Book the EXACT desired
            # exchange across each boundary link onto q0, with the paired
            # negative on the inner neighbour; both sides replicate the same
            # arithmetic from the same pre-collision buffer -> bitwise exact.
            if variant in ("endproj", "strict+endproj", "block21", "strict+block21"):
                # boundary keep-at-home pump blocking: cell 1 and the wall
                # cell reduce their leftward over-send (H3* - replica of the
                # neighbour's q1) to zero, keeping the mass at home (q0).
                # Only-reduce (funds clamp) -> conservative.  Blocks the pump
                # at BOTH ends; interior links pass it net-zero.
                if variant in ("block21", "strict+block21"):
                    if i == 1:
                        S_ax = g[:, 0, j].sum() / r[0]
                        H1c_ax = g[1, 0, j] - om * (g[1, 0, j] - W5[1] * r[0] * S_ax)
                        over = max(0.0, H[3] - H1c_ax)
                        H[3] -= over
                        H[0] += over
                    if i == nr - 1:
                        S_nb = g[:, nr - 2, j].sum() / r[nr - 2]
                        H1c_nb = g[1, nr - 2, j] - om * (g[1, nr - 2, j] - W5[1] * r[nr - 2] * S_nb)
                        over = max(0.0, H[3] - H1c_nb)
                        H[3] -= over
                        H[0] += over
            if variant in ("endproj", "strict+endproj"):
                S_here = H.sum() / r[i]
                if i == 0:
                    S_nb = g[:, 1, j].sum() / r[1]
                    H3c_nb = g[3, 1, j] - om * (g[3, 1, j] - W5[3] * r[1] * S_nb)
                    H1c_here = H[1]
                    delta = d_lu * (S_nb - S_here) - (H3c_nb - H1c_here)
                    H[0] += delta
                elif i == 1:
                    S_ax = g[:, 0, j].sum() / r[0]
                    H1c_ax = g[1, 0, j] - om * (g[1, 0, j] - W5[1] * r[0] * S_ax)
                    H3c_here = H[3]
                    delta = d_lu * (S_here - S_ax) - (H3c_here - H1c_ax)
                    H[0] -= delta
                elif i == nr - 1:
                    S_nb = g[:, nr - 2, j].sum() / r[nr - 2]
                    H1c_nb = g[1, nr - 2, j] - om * (g[1, nr - 2, j] - W5[1] * r[nr - 2] * S_nb)
                    H3c_here = H[3]
                    delta = -d_lu * (nr - 1.0) * (S_here - S_nb) - (H1c_nb - H3c_here)
                    H[0] += delta
                elif i == nr - 2:
                    S_w = g[:, nr - 1, j].sum() / r[nr - 1]
                    H3c_w = g[3, nr - 1, j] - om * (g[3, nr - 1, j] - W5[3] * r[nr - 1] * S_w)
                    H1c_here = H[1]
                    delta = -d_lu * (nr - 1.0) * (S_w - S_here) - (H1c_here - H3c_w)
                    H[0] -= delta
            # ── axexp: axis-cell export weighting (face-consistent r) ──
            if "axexp" in variant and i == 0:
                # the axis cell's H quanta carry its own small r0 = dx/2
                # weight; its face-consistent export to cell 1 should carry
                # the face weight r_face = dx — scale the outgoing q1 by
                # r1/r0 so the axis's phi exchange balances cell 1's.
                H[1] *= (r[1] / r[0])
            # ── Plan C: close the axis link pre-stream (both sides) ──
            if fvC:
                if i == 0:
                    H[0] += H[1]
                    H[1] = 0.0
                elif i == 1:
                    H[0] += H[3]
                    H[3] = 0.0
            # ── stream (pure shift + reflection pre-pass) ──
            out = np.zeros((5, nr, nz))
            hp = H.copy()
            for q in range(1, 5):
                ni, nj = i + E5[q][0], j + E5[q][1]
                if ni < 0 or ni >= nr:
                    if closure in ("mirror", "mirror_axis") and ni < 0:
                        # mirror ghost at r_{-1} = -r_0: H = r*phi is ODD
                        # across r=0 (phi even), so the ghost's outgoing q1
                        # is -H1*(cell 0) — kills the +w*phi*dr axis pump
                        out[1, i, j] -= hp[1]
                        hp[1] = 0.0   # q3 population is replaced, not returned
                    elif closure in ("mirror", "mirror_wall") and ni >= nr:
                        # zeroGradient ghost at r_{nr} = r_{nr-1} + dx: even
                        # phi, ghost q1 equilibrium = W5[1]*r_{nr}*phi_wall
                        out[3, i, j] += W5[1] * nr * st["S"][i]
                        hp[1] = 0.0
                    else:
                        out[LR[q], i, j] += hp[q]
                    hp[q] = 0.0
            for q in range(5):
                ni, nj = i + E5[q][0], (j + E5[q][1]) % nz
                if 0 <= ni < nr:
                    out[q, ni, nj] += hp[q]
            G += out
    # ── Fix C-lite: axis cell as a pure FV boundary point ──
    if variant.endswith("|fixC"):
        # fold the axis cell's radial populations home (q1,q3 -> q0), then
        # apply the explicit physical face flux to cell 1 (pairwise, taken
        # from cell 1's q0): H_axis += D*(phi_1 - phi_axis)
        g0 = G[:, 0, :]
        D_ax = D
        S1 = G[:, 1, :].sum(axis=0) / r[1]
        flux = D_ax * (S1 - (g0.sum(axis=0) / r[0]))
        G[:, 0, :] = 0.0
        G[0, 0, :] += g0.sum(axis=0) + flux
        G[0, 1, :] -= flux
    # ── Plan C: explicit physical face flux across the axis link ──
    # Axis annulus [0,dx]: V0 = dx^2/2 = 0.5 (LU), face r_f = dx, so
    # dSH_ax/dt = D*r_f*(phi_1-phi_ax)/dx = D*(phi_1-phi_ax)  -> the classic
    # axis-node FV update phi_ax += 2*D*(phi_1-phi_ax).  Pairwise on q0:
    # exactly conservative per z-column.
    if fvC:
        phi_ax = G[:, 0, :].sum(axis=0) / 0.5
        phi_1 = G[:, 1, :].sum(axis=0) / r[1]
        flux = D * (phi_1 - phi_ax)
        G[0, 0, :] += flux
        G[0, 1, :] -= flux
    st["g"] = G
    Snew = np.clip(G.sum(axis=0) / r[:, None], 0.0, 1.0)
    st["S"] = Snew.mean(axis=1)  # z-uniform fixtures: keep phi 1-D


def run(nr=12, nz=4, steps=40, variant="none", offset=0.5, D=0.05):
    from scipy.special import j0, jn_zeros
    lam = float(jn_zeros(1, 1)[0])
    r = np.arange(nr) + 0.5
    field = offset + 0.2 * j0(lam * r / nr)
    st = make_state(nr, nz, field, D=D)
    m0 = st["g"].sum()  # inventory = sum(H) unweighted (H = r*phi carries r)
    for _ in range(steps):
        step(st, variant)
    m1 = st["g"].sum()
    exact = offset + 0.2 * j0(lam * r / nr) * np.exp(-D * (lam / nr) ** 2 * steps)
    num = st["S"]  # z-mean profile, all radial cells (taichi test trims z only)
    w = r / r.sum()
    err_all = np.sqrt((w * (num - exact) ** 2).sum()) / np.sqrt((w * exact**2).sum())
    ii = slice(2, nr - 2)
    err_in = np.sqrt((w[ii] * (num[ii] - exact[ii]) ** 2).sum()) / np.sqrt(
        (w[ii] * exact[ii] ** 2).sum())
    return err_all, err_in, m1 / m0 - 1.0


if __name__ == "__main__":
    for variant in ("none", "pairwise", "pairwise_mirror", "pairwise_interior",
                    "field_iso"):
        ea, ei, dr = run(variant=variant)
        print(f"{variant:20s} err_all={ea:.4f} err_interior={ei:.4f} drift={dr:+.2e}")
