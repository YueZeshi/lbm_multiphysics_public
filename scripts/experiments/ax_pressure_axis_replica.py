"""Numpy single-step replica of the ax AB axis row -- the H2(b)/R1 design bench.

Role: standalone diagnostic (no solver state, no kernel launch, never imported by
      src).  It re-implements in plain numpy the arithmetic of ONE AB step of
      ``src/LBM/LBM_ax/_flow.py`` (``_geq`` / ``_acceleration`` / ``_macro_local``
      / ``_source`` / the streaming+axis-reflection block) on a radially bounded,
      axially uniform slab, so the axis-row moment book can be decomposed term
      by term without touching the kernel.
Callers: humans / agents working the pressure-arm axis-row defect; its readings
      are quoted in  §8.12.

WHY A REPLICA.  The b2 v1 edit ("book the geometric term as a
Theta-carried equilibrium source") was made in the kernel first and measured
after: it blew up to 7.8e10 in one step because ``sum_k w e_i e_j = delta_ij/3``
survives the equilibrium shape, so the geometric half injected ``r Theta at_geom``
of FIRST moment into a book whose momentum carrier is ``rho0``.  Method rule now
enforced: pin the moment identities with a numpy single step BEFORE editing
``_flow.py``.

BOUNDARY MODEL (deliberate deviation, documented): both radial ends are specular
mirrors (axis: the production map; outer end: the same mirror instead of the
NEES wall).  A uniform static state is then an exact fixed point for a
*consistent* scheme -- the property under test.  The production outer-wall
closure is NOT replicated.

USAGE
    PYTHONPATH=src python scripts/experiments/ax_pressure_axis_replica.py \
        <density|pressure> <steps> [--rho0 N] [--theta T] [--nr N] \
        [--seed] [--geom full|ur|i0zero|none] [--book code|srcR] \
        [--fix none|seedp|nseed|seedn] [--kappa K] [--kappa-n K] \
        [--nseed-amp A] [--force-amp A] [--profile] [--jacobian] \
        [--pops] [--book1] [--criteria]

MODES
    --criteria : print the three acceptance readings the Lead fixed on: (C1) is the geometric source identically zero at
                 rest, (C2) is the i=0 row's geometric contribution zero,
                 (C3) do the two moment identities hold (zeroth = carrier,
                 first = n*u) once the scheme is consistent.
    --book1    : one-step provenance table of the axis cell.
    --fix seedp: 8.12 prototype -- Theta-carried seed in the source, the read
                 side takes back 0.5 r Theta at_static, force half keeps the
                 full geometric drive.  Known to drift (report 8.18).
    --fix nseed: item (i) written literally in the source (``3 e_r s (r w n)``
                 next to the Theta seed).  MEASURED: no fixed point
                 at any amplitude (8.19) -- the source term also moves the
                 zeroth book.
    --fix seedn: item (i) written on the BOOKS: the Theta seed stays in the
                 source unchanged, the force half may only see the u_r part of
                 the geometric drive (``_drive_geom``), and the read side takes
                 back ``0.5 r at_static (Theta - n)`` -- the Theta half is the
                 zeroth book's own entry, the n half is the first book's entry
                 at ITS carrier.  Exact fixed point (8.19).
    --jacobian : numeric spectrum of the one-step map at the current state.
"""

from __future__ import annotations

import argparse

import numpy as np

# --- fixture scales (H1/G4 probe fixture: 879 K N2, dc = 6e10 1/m^2) --------
DX = 1.0e-3
DT = 2.5e-3
MU = 4.15e-5
RHO_PHYS = 0.3882
NU_PHYS = MU / RHO_PHYS
NU_LU = NU_PHYS * DT / DX ** 2
DC_LU = 6.0e10 * DX ** 2
POROSITY = 0.4
TAU = 3.0 * NU_LU
OMEGA = min(1.0 / (TAU + 0.5), 1.8)
EPS = 1.0e-12

# calibration knobs for the double-book scan (report 8.13); 1.0 = the
# literature-shaped default.  SEED_AMP is pinned by the scan (sharp
# optimum); MIRROR_FAC / OUT_FAC are the axis-mirror bookkeeping factors.
SEED_AMP = 1.0
MIRROR_FAC = 1.0
OUT_FAC = 1.0

# --- 8.19 (item (i) of the ruling): n-scale first-moment seed ----
# The zeroth (Theta) book keeps the carrier-scaled seed it has always had;
# the first (n) book gets the SAME geometric quantity written with ITS own
# carrier, i.e. ``3 e_r s (r w n)`` with ``s = 1/(6 r_lu)`` -- the momentum
# version of the density arm's ``-s`` seed.  ``KAPPA`` is the read-side
# coefficient (was hard-coded 0.5).  ``FORCE_AMP`` scales the split arm's
# force half so the scan can attribute where the axis residual comes from.
KAPPA = 0.5
KAPPA_N = 0.0            # extra n-carrier part of the read side (2-book conventions)
NSEED_AMP = 1.0
FORCE_AMP = 1.0
PSEUDO_DP = 100.0 / 2.31          # Pa per unit of absolute Theta offset (report 8.15)
SEED_FIXES = ("seedp", "nseed", "seedn")
# Fixes whose FIRST-moment book carries the take-back.  ``seedn`` and ``seedk``
# differ only in whether the source half is booked: ``seedn`` adds the explicit
# Theta-carried geometric seed ``+3 e_r at_static (r w Theta)`` in the source,
# ``seedk`` does not (it is the minimal two-edit kernel translation the Lead
# asked for: force half pinned to u_r + read side ``(Theta-n)/2``).  Comparing
# the two answers the only question that decides the kernel diff.
READBACK_FIXES = ("seedp", "nseed", "seedn", "seedk")

# State precision of the replica map.  ``np.float64`` reproduces the report
# readings; ``np.float32`` answers the "does the exact cancellation survive the
# production field precision" question (prep item 1).  Diagnostics
# (report/profile/spectrum) always read the state as float64 so the instrument
# never perturbs the map (R34).
FLOAT_DTYPE = np.float64

# D2Q9 layout of the ax solver (verified against LBM2DAxialSolver().e9)
E9 = np.array([
    [0, 0],
    [1, 0], [0, 1], [-1, 0], [0, -1],
    [1, 1], [-1, 1], [-1, -1], [1, -1],
], dtype=np.int64)
W9 = np.array([4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
               1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0])
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)  # full reversal (solid BB)
MIRROR = np.array([0, 3, 2, 1, 4, 6, 5, 8, 7], dtype=np.int64)  # specular: e_r -> -e_r
TRIO_IN = (3, 6, 7)          # e_r = -1: streamed inward from i+1


def _r_of(i):
    return (i + 0.5) * DX


def _geq(k, rho, u, r, eps=1.0, split=False, rho0=1.0):
    eu = E9[k][0] * u[0] + E9[k][1] * u[1]
    uu = u[0] * u[0] + u[1] * u[1]
    scale = min(1.0 / max(eps, EPS), 1.0e6)   # porous_eq_superficial is OFF
    if split:
        return r * W9[k] * (rho + rho0 * (3.0 * eu + (4.5 * eu * eu - 1.5 * uu) * scale))
    return r * W9[k] * rho * (1.0 + 3.0 * eu + (4.5 * eu * eu - 1.5 * uu) * scale)


def _acceleration(i, u0, seed=True, drag=True):
    """``_flow.py::_acceleration`` for the porous, no-IBM, no-thermal arm."""
    a0 = 0.0
    a1 = 0.0
    if not drag:
        return (a0, a1), (u0[0], u0[1])
    beta = POROSITY * NU_LU * DC_LU
    v0, v1 = u0[0], u0[1]
    if seed:
        r_lu = i + 0.5
        f_rec = r_lu / (r_lu + TAU / 3.0)
        s = 1.0 / (6.0 * r_lu)
        vp0 = (v0 + s) * f_rec
        u0d = vp0 / (1.0 + 0.5 * beta * f_rec)
        u1d = v1 / (1.0 + 0.5 * beta)
    else:
        u0d = v0 / (1.0 + 0.5 * beta)
        u1d = v1 / (1.0 + 0.5 * beta)
    a0 -= beta * u0d
    a1 -= beta * u1d
    return (a0, a1), (u0d, u1d)


def _at_static(i):
    """The u-independent geometric polarisation, ``(1/3)/r_lu``.

    This is the piece the literature calls "not a discretisation": it is the
    static geometric seed.  The density arm carries it at rho scale and its
    axis cell is an exact fixed point BECAUSE of it (``--geom none`` costs 74 %
    on step 1).  The pressure arm must carry it at Theta scale, and the first
    moment it adds must be excluded from the momentum read -- that pair is the
    "double book".
    """
    r_lu = _r_of(i) / DX
    return (1.0 / 3.0) / r_lu


def _s_seed(i):
    """``s = 1/(6 r_lu)``: the density arm's raw-momentum seed (``u0_r = -s``).

    ``_at_static = 2 s``, so the two amplitudes differ by exactly the factor 2
    that the geq/source book puts between "source coefficient" and "raw
    momentum".  Item (i) of the ruling writes the first-moment seed
    at THIS scale, i.e. with its own carrier ``n``.
    """
    return 1.0 / (6.0 * (i + 0.5))


def _at_geom(i, u_r, geom):
    """The geometric drive of ``_flow.py::_source`` under a bookkeeping policy."""
    if geom == "none":
        return 0.0
    r_lu = i + 0.5
    full = (1.0 / 3.0) / r_lu * (1.0 - 2.0 * (TAU + 0.5) * u_r / r_lu)
    if geom == "full":
        return full
    if geom == "ur":                       # literature: both terms carry u_r
        return (1.0 / 3.0) / r_lu * (-2.0 * (TAU + 0.5) * u_r / r_lu)
    if geom == "i0zero":                   # full, but nothing is discretised at i=0
        return 0.0 if i == 0 else full
    raise SystemExit(f"unknown geom mode {geom}")


def _drive_geom(fix, geom):
    """Which geometric drive the SPLIT arm's force half may see (8.19).

    ``_flow.py:791-828`` says it in the code: the static polarisation
    ``(1/3)/r_lu`` has no finite axis-row limit, i.e. it is not a
    discretisation of anything, so it may not be handed to the force half as a
    source -- doing so injects ``-1/3 Theta`` on row 0 (the 8.10 closed form)
    at carrier ``n``.  The static piece is booked by the seed pair instead.
    Only its u_r-dependent part is a genuine drive.  ``seedn`` therefore pins
    the drive to ``ur``; every other mode keeps the requested policy so the
    scan matrix stays reproducible.
    """
    return "ur" if fix in ("seedn", "seedk") else geom


def _macro(G, i, split, rho0, seed=True, drag=True, book="code", fix="none", phys=None):
    r = _r_of(i)
    sumG = float(np.sum(G, dtype=FLOAT_DTYPE))
    mr = float(np.dot(E9[:, 0].astype(FLOAT_DTYPE), G))
    mz = float(np.dot(E9[:, 1].astype(FLOAT_DTYPE), G))
    if book == "code":
        rho = max(sumG / r, EPS)
    else:                                  # source-node radius readout (axis)
        rho = max(sumG / r, EPS)
    div = r * (rho0 if split else rho)
    if fix in READBACK_FIXES and split:
        # DOUBLE BOOK, half 2: the carrier-scaled *static* seed polarisation
        # shifts the first moment by -0.5 r Theta at_static; take it out.
        # ``seedn`` (8.19, item (i) done at the book rather than in the source)
        # writes the take-back as the CARRIER DIFFERENCE ``(Theta - n)/2``:
        # the Theta half is the zeroth book's own entry, the n half is the
        # first book's entry at ITS carrier.  Written on the book, both books
        # are exact simultaneously; written into ``_source`` (``nseed``) the
        # same term also moves the zeroth book and there is no fixed point at
        # all (8.19 scan).
        mr = mr + (KAPPA * rho + KAPPA_N * rho0) * r * _at_static(i) * SEED_AMP
    u0 = (mr / div, mz / div)
    a, u = _acceleration(i, u0, seed=seed, drag=drag)
    r_lu = r / DX
    ur = (u0[0] + 0.5 * a[0] + 1.0 / (6.0 * r_lu)) * r_lu / (r_lu + TAU / 3.0)
    if phys is not None:
        # the drag-consistent velocity `_acceleration` returns is the PHYSICAL
        # one; `ur` above is the collision-side reconstruction, which keeps the
        # lattice seed +1/(6 r_lu).  The lead's item 1 asks for exactly this
        # difference to be printed, so expose it instead of guessing.
        phys.append(u[0])
    return rho, (ur, u[1]), a, u0


def _source(k, rho, u, r, i, a, split=False, rho0=1.0, geom="full", fix="none",
            ur_phys=None):
    u_r_geom = u[0] if ur_phys is None else ur_phys
    at_r = a[0] + _at_geom(i, u_r_geom, _drive_geom(fix, geom))
    at_z = a[1]
    if split:
        fr = FORCE_AMP * rho0 * at_r
        fz = FORCE_AMP * rho0 * at_z
        eu = E9[k][0] * u[0] + E9[k][1] * u[1]
        ef = E9[k][0] * fr + E9[k][1] * fz
        out = (r * W9[k] * (3.0 * ((E9[k][0] - u[0]) * fr + (E9[k][1] - u[1]) * fz)
                             + 9.0 * eu * ef))
        if fix in SEED_FIXES:
            # DOUBLE BOOK, half 1: the carrier-scaled geometric seed, exactly the
            # shape the density arm gets for free from its rho-scaled source.
            # Zeroth (Theta) book: unchanged, carrier Theta.
            out += 3.0 * E9[k][0] * _at_static(i) * (r * W9[k] * rho) * SEED_AMP
            if fix == "nseed":
                # First (n) book: the same geometric quantity written with ITS
                # carrier -- ``3 e_r s (r w n)``, s = 1/(6 r_lu) (item (i)).
                out += 3.0 * E9[k][0] * NSEED_AMP * _s_seed(i) * (r * W9[k] * rho0)
        return out
    geq_force = _geq(k, rho, u, r, 1.0)
    K = 3.0 * ((E9[k][0] - u[0]) * at_r + (E9[k][1] - u[1]) * at_z)
    return K * geq_force


def build(nr, split, rho0, carrier, seed=True, geom="full", fix="none", uz=0.0):
    """IC exactly as ``init_flow_strict`` builds it: G = geq - 0.5 source.

    NOTE: that kernel's source uses ``_acceleration_at_velocity`` -- the NO-seed
    path, a = -beta*u = 0 at u = 0 -- not the seeded ``_acceleration`` used
    inside the stepping macro.  That is what gives the IC its O(1) geometric
    polarisation (k1 -> 0, k3 -> 2 eq), and it is the whole reason the density
    arm's axis cell is an exact fixed point while the pressure arm's is not.
    """
    G = np.zeros((nr, 9), dtype=FLOAT_DTYPE)
    for i in range(nr):
        r = _r_of(i)
        u = (0.0, uz)
        a = (0.0, 0.0)                  # _acceleration_at_velocity at u = 0
        geq = np.array([_geq(k, carrier, u, r, POROSITY, split, rho0) for k in range(9)])
        src = np.array([_source(k, carrier, u, r, i, a, split, rho0, geom, fix)
                        for k in range(9)])
        G[i] = geq - 0.5 * src
    return G


def step(G, split, rho0, seed=True, drag=True, geom="full", detail_out=None, fix="none",
         phys_ur=False):
    nr = G.shape[0]
    post = np.zeros_like(G)
    meta = []
    for i in range(nr):
        r = _r_of(i)
        phys = [] if phys_ur else None
        rho, u, a, u0 = _macro(G[i], i, split, rho0, seed=seed, drag=drag, fix=fix,
                               phys=phys)
        geq = np.array([_geq(k, rho, u, r, POROSITY, split, rho0) for k in range(9)])
        u_r_geom = phys[0] if phys else None
        src = np.array([_source(k, rho, u, r, i, a, split, rho0, geom, fix, u_r_geom)
                        for k in range(9)])
        # State precision experiment (prep item 1): the collision/forcing
        # blocks are rounded to FLOAT_DTYPE before they are combined, and the
        # combination is rounded once into the state -- i.e. exactly one
        # rounding per cell per step on top of the f32-valued g/eq/source
        # blocks.  A true f32 Taichi kernel rounds every intermediate as well,
        # so readings here are a LOWER bound on the f32 error (which is the
        # direction that matters for "must the pressure arm be f64").
        c1 = FLOAT_DTYPE(1.0 - OMEGA)
        c2 = FLOAT_DTYPE(OMEGA)
        c3 = FLOAT_DTYPE(1.0 - 0.5 * OMEGA)
        geq_d = geq.astype(FLOAT_DTYPE)
        src_d = src.astype(FLOAT_DTYPE)
        post[i] = c1 * G[i] + c2 * geq_d + c3 * src_d
        meta.append(dict(rho=rho, u=u, a=a, u0=u0, geq=geq, src=src,
                         u_r_geom=(u_r_geom if u_r_geom is not None else u[0])))
    Gd = np.zeros_like(G)
    for i in range(nr):
        for k in range(9):
            er = E9[k][0]
            if er == 0:
                Gd[i][k] += post[i][k]
            elif er == -1:
                if i - 1 >= 0:
                    Gd[i - 1][k] += post[i][k]
                else:                       # axis mirror: e_r = -1 slot -> +1 slot
                    Gd[0][MIRROR[k]] += post[i][k] * MIRROR_FAC
            else:
                if i + 1 < nr:
                    # OUT_FAC: the axis row's outward trio written into row 1 at
                    # r_0 (1.0) or area-weighted r_0/r_1 (1/3) -- the lead's
                    # "outflow side" bookkeeping experiment.
                    Gd[i + 1][k] += post[i][k] * (OUT_FAC if i == 0 else 1.0)
                else:                       # outer mirror (replica only)
                    Gd[i][MIRROR[k]] += post[i][k]
    if detail_out is not None:
        detail_out.extend(meta)
    return Gd


def carrier_of(G, i):
    return float(np.sum(G[i])) / _r_of(i)


def report(tag, G, split, rho0, carrier, mass0=None):
    """One-line state report.

    ``mass = sum_ij G_ij = sum_i r_i Theta_i`` is the arm's only conserved
    quantity (``Sigma r Theta``; the 2*pi and the axial cell width cancel in
    the relative drift), so ``dmass`` and ``dsig`` below ARE the conservation
    reading of item 2 -- there is no separate column.
    """
    nr = G.shape[0]
    th = np.array([carrier_of(G, i) for i in range(nr)])
    rel = np.abs(th - carrier) / carrier
    rms = float(np.sqrt(np.mean(rel ** 2)))
    off = float(th[0] - carrier)                 # axis-row offset, Theta units
    mass = float(np.sum(G))                      # == sum_i r_i Theta_i (2*pi aside)
    dtxt = "" if mass0 is None else (f" dmass={(mass - mass0) / mass0:+.3e}"
                                     f" dsig={mass - mass0:+.3e}")
    print(f"{tag} th=[{th.min():.6f},{th.max():.6f}] max_rel={rel.max():.3e} "
          f"rms_rel={rms:.3e} axis_rel={rel[0]:.3e} "
          f"axis_off={off:+.6e} dP_pa={off * PSEUDO_DP:+.3e} "
          f"u0_axis=({_mr(G,0):+.3e}){dtxt}")
    return rel


def _mr(G, i):
    r = _r_of(i)
    return float(np.dot(E9[:, 0], G[i])) / r


def book1(G, split, rho0, carrier, seed=True, drag=True, geom="full", fix="none"):
    """One step, axis cell decomposed into own / mirrored / streamed parts."""
    nr = G.shape[0]
    meta = []
    Gd = step(G, split, rho0, seed=seed, drag=drag, geom=geom, detail_out=meta,
              fix=fix)
    # recompute the axis post only (deterministic; avoids storing all posts)
    r0 = _r_of(0)
    rho, u, a, u0 = _macro(G[0], 0, split, rho0, seed=seed, drag=drag, fix=fix)
    geq = np.array([_geq(k, rho, u, r0, POROSITY, split, rho0) for k in range(9)])
    src = np.array([_source(k, rho, u, r0, 0, a, split, rho0, geom, fix)
                    for k in range(9)])
    post_row = (1.0 - OMEGA) * G[0] + OMEGA * geq + (1.0 - 0.5 * OMEGA) * src
    own_total = float(post_row.sum())
    print("  --- axis cell (i=0) book, one AB step ---")
    print(f"  r0 = {r0:.3e}  carrier = {carrier:.6f}  r0*carrier = {r0 * carrier:.9e}")
    print(f"  own post     : {np.array2string(post_row, precision=6, floatmode='fixed')}")
    print(f"  post sum     : {own_total:+.9e}   (r0*carrier {r0 * carrier:+.9e})")
    print(f"  streamed trio (k=3,6,7 of i=1, r1 = 3*r0): "
          f"{float(post_row[TRIO_IN].sum()):+.9e} (own posts, for scale)")
    print(f"  axis sumG/r0 = {np.sum(Gd[0]) / r0:+.9f}")
    print(f"  axis mr/r0   = {np.dot(E9[:, 0], Gd[0]) / r0:+.6e}   "
          f"mz/r0 = {np.dot(E9[:, 1], Gd[0]) / r0:+.6e}")
    print(f"  macro i=0    : rho={rho:.6f} u=({u[0]:+.6e},{u[1]:+.6e}) "
          f"a=({a[0]:+.6e},{a[1]:+.6e}) u0=({u0[0]:+.6e},{u0[1]:+.6e})")
    print(f"  source i=0   : sumS={src.sum():+.6e}  sum eS=({np.dot(E9[:,0],src):+.6e},"
          f"{np.dot(E9[:,1],src):+.6e})")
    print(f"  source sums  : rows sumS={[round(float(np.sum(meta[i]['src'])), 9) for i in range(nr)]}")
    print(f"                 rows eS_r={[round(float(np.dot(E9[:,0],meta[i]['src'])), 6) for i in range(nr)]}")
    print(f"                 rows at_r={[round(float(meta[i]['a'][0] + _at_geom(i, meta[i]['u'][0], geom)), 6) for i in range(nr)]}")
    return Gd


def criteria(split, rho0, carrier, nr, seed=True, drag=True, geom="full"):
    """The three readings the Lead fixed: rest-state source, i=0 row, moments."""
    G = build(nr, split, rho0, carrier, seed=seed, geom=geom)
    # (C1) source moments at rest (u = 0 exactly): recompute the source blocks
    print("== C1: geometric source at rest (u = 0) ==")
    ok1 = True
    for i in range(nr):
        r = _r_of(i)
        u = (0.0, 0.0)
        a, _ = _acceleration(i, u, seed=seed, drag=drag)
        src = np.array([_source(k, carrier, u, r, i, a, split, rho0, geom, "none") for k in range(9)])
        m0 = float(src.sum())
        m1 = (float(np.dot(E9[:, 0], src)), float(np.dot(E9[:, 1], src)))
        at_r = a[0] + _at_geom(i, u[0], geom)
        print(f"  i={i} r_lu={i+0.5:.1f} at_r={at_r:+.6e}  sumS={m0:+.3e}  "
              f"sumES=({m1[0]:+.3e},{m1[1]:+.3e})")
        if abs(at_r) > 0.0 or abs(m1[0]) > 0.0:
            ok1 = False
    print(f"  C1 static-zero-source: {'PASS' if ok1 else 'FAIL'}")
    # (C2) i=0 row geometric contribution
    print("== C2: i=0 geometric contribution ==")
    at0 = _at_geom(0, 0.0, geom)
    print(f"  at_geom(i=0, u=0) = {at0:+.6e}  "
          f"(=(1/3)/0.5 = 0.666667 in the code form)")
    print(f"  C2 i0-zero-geometry: {'PASS' if at0 == 0.0 else 'FAIL'}")
    # (C3) moment identities after one step
    print("== C3: one-step moment identities (uniform static) ==")
    Gd = step(G, split, rho0, seed=seed, drag=drag, geom=geom)
    r0 = _r_of(0)
    th0 = np.sum(Gd[0]) / r0
    mr0 = np.dot(E9[:, 0], Gd[0]) / r0
    u = _macro(Gd[0], 0, split, rho0, seed=seed, drag=drag, fix="none")[1]
    print(f"  i=0 zeroth: sumG/r0 = {th0:+.9f} vs carrier {carrier:+.9f} "
          f"(rel {abs(th0 - carrier) / carrier:.3e})")
    print(f"  i=0 first : mr/r0 = {mr0:+.6e} vs carrier*u_r = {u[0]:+.6e}")
    print(f"  C3 axes: zeroth {'PASS' if abs(th0 - carrier) / carrier < 1e-6 else 'FAIL'}")
    return ok1 and at0 == 0.0 and abs(th0 - carrier) / carrier < 1e-6


def main():
    global KAPPA, KAPPA_N, NSEED_AMP, FORCE_AMP, MIRROR_FAC, OUT_FAC, FLOAT_DTYPE
    global TAU, OMEGA
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["density", "pressure"])
    ap.add_argument("steps", type=int, nargs="?", default=3)
    ap.add_argument("--rho0", type=float, default=1.0)
    ap.add_argument("--theta", type=float, default=4811.0)
    ap.add_argument("--nr", type=int, default=6)
    ap.add_argument("--seed", default="1", choices=["0", "1"])
    ap.add_argument("--drag", default="1", choices=["0", "1"])
    ap.add_argument("--geom", default="full", choices=["full", "ur", "i0zero", "none"])
    ap.add_argument("--pops", action="store_true")
    ap.add_argument("--book1", action="store_true")
    ap.add_argument("--fix", default="none",
                    choices=["none", "seedp", "nseed", "seedn", "seedk"])
    ap.add_argument("--kappa", type=float, default=None,
                    help="read-side coefficient of the Theta book's seed first moment "
                         "(default 0.5; seedn: 0.5)")
    ap.add_argument("--kappa-n", type=float, default=None,
                    help="n-carrier part of the read side: removal = (kappa*Theta + kappa_n*n)*r*at_static "
                         "(default 0.0; seedn: -0.5)")
    ap.add_argument("--nseed-amp", type=float, default=1.0,
                    help="amplitude of the n-scale seed (1 = 3 e_r s r w n, 2 = at_static)")
    ap.add_argument("--force-amp", type=float, default=1.0,
                    help="scale of the split arm's force half (attribution scan)")
    ap.add_argument("--mirror-fac", type=float, default=1.0,
                    help="axis-mirror bookkeeping factor; the derivable value is "
                         "r_0/r_1 = 1/3 (report 8.17), 1.0 = copy G verbatim")
    ap.add_argument("--out-fac", type=float, default=1.0,
                    help="outward-trio bookkeeping factor at the axis row")
    ap.add_argument("--criteria", action="store_true")
    ap.add_argument("--phys-ur", action="store_true",
                    help="use the PHYSICAL u_r in the geometric ur-half")
    ap.add_argument("--uz", type=float, default=0.0, help="uniform axial flow (si LU)")
    ap.add_argument("--envelope", action="store_true",
                    help="print the C1/C2/C3 residual envelope")
    ap.add_argument("--omega", type=float, default=None,
                    help="override the BGK relaxation frequency OMEGA = 1/(TAU+0.5); "
                         "TAU is then re-derived as 1/OMEGA - 0.5 (prep item 3: the "
                         "kappa = 1/2 identity must be omega-independent).  NU_LU/beta "
                         "are NOT re-derived: this is an algebraic-identity probe, not "
                         "a physical point.")
    ap.add_argument("--f32", action="store_true",
                    help="store the state (and the rounded geq/source blocks) in "
                         "np.float32: the production-field-precision robustness test "
                         "(prep item 1).  Diagnostics still read the state as float64.")
    ap.add_argument("--profile", action="store_true",
                    help="print the final radial Theta and u_r profile")
    ap.add_argument("--jacobian", action="store_true",
                    help="numeric spectrum of the one-step map (dense FD Jacobian)")
    args = ap.parse_args()

    split = args.arm == "pressure"
    seed, drag = args.seed == "1", args.drag == "1"
    # seedn pins the two derived coefficients: the take-back of the seed's own
    # first moment is 1/2 (at_static = 2s), and the first book's entry carries
    # -n/2.  They are NOT tuning knobs -- the 8.19 kappa scan is a knife edge
    # at 0.5, which is what "derived, not fitted" looks like numerically.
    d_kappa, d_kappa_n = ((0.5, -0.5) if args.fix in ("seedn", "seedk")
                          else (0.5, 0.0))
    KAPPA = d_kappa if args.kappa is None else args.kappa
    KAPPA_N = d_kappa_n if args.kappa_n is None else args.kappa_n
    NSEED_AMP, FORCE_AMP = args.nseed_amp, args.force_amp
    MIRROR_FAC, OUT_FAC = args.mirror_fac, args.out_fac
    FLOAT_DTYPE = np.float32 if args.f32 else np.float64
    if args.omega is not None:
        OMEGA = float(args.omega)
        TAU = 1.0 / OMEGA - 0.5
    print(f"# replica arm={args.arm} rho0={args.rho0} carrier={args.theta} "
          f"nr={args.nr} tau={TAU:.6f} omega={OMEGA:.6f} nu_lu={NU_LU:.6f} "
          f"beta={POROSITY * NU_LU * DC_LU:.4f} seed={seed} drag={drag} geom={args.geom}")
    print(f"# dtype={np.dtype(FLOAT_DTYPE).name}")
    print(f"# fix={args.fix} kappa={KAPPA} kappa_n={KAPPA_N} nseed_amp={NSEED_AMP} "
          f"force_amp={FORCE_AMP} seed_amp={SEED_AMP} mirror_fac={MIRROR_FAC} "
          f"out_fac={OUT_FAC}")
    if args.criteria:
        ok = criteria(split, args.rho0, args.theta, args.nr, seed, drag, args.geom)
        print(f"# CRITERIA {'ALL PASS' if ok else 'NOT ALL PASS'}")
        return 0 if ok else 1

    G = build(args.nr, split, args.rho0, args.theta, seed=seed, geom=args.geom,
               fix=args.fix, uz=args.uz)
    mass0 = float(np.sum(G))
    report("ic   ", G, split, args.rho0, args.theta, mass0)
    if args.book1:
        G = book1(G, split, args.rho0, args.theta, seed, drag, args.geom,
                  args.fix)
    env = []
    for t in range(1, args.steps + 1):
        G = step(G, split, args.rho0, seed=seed, drag=drag, geom=args.geom,
                  fix=args.fix, phys_ur=args.phys_ur)
        report(f"step{t:<5d}", G, split, args.rho0, args.theta, mass0)
        if args.envelope:
            e = _envelope(G, split, args.rho0, args.theta, seed, drag, args.geom,
                           args.fix, args.phys_ur, args.uz)
            env.append(e)
            if t <= 3 or t % 50 == 0:
                print("  env  " + " ".join(f"{k}={v:+.3e}" for k, v in e.items()))
            elif not np.all(np.isfinite(list(e.values()))):
                print(f"# envelope non-finite at step {t}")
                return 1
        if args.pops and t <= 2:
            print(f"  pops i=0: {np.array2string(G[0], precision=6, floatmode='fixed')}")
            print(f"  pops i=1: {np.array2string(G[1], precision=6, floatmode='fixed')}")
        if not np.all(np.isfinite(G)):
            print(f"# NON-FINITE at step {t}")
            return 1
    if args.profile:
        profile("final", G, split, args.rho0, args.theta, seed, drag, args.fix)
    if args.envelope and env:
        print("# envelope summary (max | final over the run)")
        for k in env[0]:
            vals = np.array([e[k] for e in env], dtype=float)
            bounded = (
                np.all(np.isfinite(vals))
                and np.nanmax(np.abs(vals)) < 10.0 * max(abs(vals[-1]), 1e-30)
            )
            print(f"  {k:<8s} max={np.nanmax(np.abs(vals)):.3e}  final={vals[-1]:+.3e}  "
                  f"bounded={'yes' if bounded else 'NO'}")
    if args.jacobian:
        spectrum("final", G, split, args.rho0, seed, drag, args.geom, args.fix,
                 args.phys_ur)
    return 0


def profile(tag, G, split, rho0, carrier, seed=True, drag=True, fix="none"):
    """Radial Theta / u_r / a_r table -- the 'axis deficit, exterior rise' check."""
    nr = G.shape[0]
    print(f"# profile {tag} (Theta units; dTheta = Theta_i - carrier)")
    print(f"  {'i':>2s} {'r_lu':>6s} {'Theta':>14s} {'dTheta':>11s} {'u_r_phys':>12s} "
          f"{'a_r':>12s} {'dP_pa':>12s}")
    for i in range(nr):
        r = _r_of(i)
        rho = float(np.sum(G[i])) / r
        phys = []
        _, u, a, u0 = _macro(G[i], i, split, rho0, seed=seed, drag=drag, fix=fix,
                             phys=phys)
        print(f"  {i:2d} {i + 0.5:6.1f} {rho:14.9f} {rho - carrier:+.3e} "
              f"{phys[0]:+.3e} {a[0]:+.3e} {(rho - carrier) * PSEUDO_DP:+.3e}")


def spectrum(tag, G, split, rho0, seed, drag, geom, fix, phys_ur, h_rel=1.0e-7):
    """Numeric spectrum of one step of the replica map (report 8.18 method).

    The state is the flattened 54-vector ``G`` (nr=6 x 9); the map is one AB
    step.  Central differences with ``h = h_rel*max|G|`` -- same calibration as
    the 8.18 run -- then eigenvalues of the dense Jacobian.
    """
    nr = G.shape[0]
    nd = G.size
    h = h_rel * float(np.max(np.abs(G)))

    def f(x):
        return step(x.reshape(nr, 9), split, rho0, seed=seed, drag=drag, geom=geom,
                    fix=fix, phys_ur=phys_ur).ravel()

    J = np.zeros((nd, nd))
    x0 = G.ravel().copy()
    for j in range(nd):
        xp = x0.copy()
        xm = x0.copy()
        xp[j] += h
        xm[j] -= h
        J[:, j] = (f(xp) - f(xm)) / (2.0 * h)
    lam = np.linalg.eigvals(J)
    mag = np.abs(lam)
    order = np.argsort(-mag)
    print(f"# spectrum {tag}: {nd}x{nd} FD Jacobian, h={h:.3e}")
    q = 1.0 - OMEGA / 2.0
    print(f"  analytic bodies: (1-w/2)/w = {q / OMEGA:.6f}   w={OMEGA:.6f}")
    for a, k in enumerate(order[:6]):
        d = mag[k] - 1.0
        print(f"  #{a + 1} |lam|={mag[k]:.10f}  delta={d:+.3e}  arg={np.angle(lam[k]):+.6f}")
    print(f"  |lam|max = {mag.max():.10f}   "
          f"<=1+1e-12: {'PASS' if mag.max() <= 1.0 + 1e-12 else 'FAIL'}")
    return float(mag.max())


def _envelope(G, split, rho0, carrier, seed, drag, geom, fix, phys_ur, uz):
    """C1/C2/C3 residuals of one macro state (lead item 2: 200-step envelope)."""
    nr = G.shape[0]
    c1 = 0.0
    c3_abs = 0.0
    c3_rel = 0.0
    c3_raw = 0.0
    for i in range(nr):
        r = _r_of(i)
        rho = max(float(np.sum(G[i])) / r, EPS)
        mr = float(np.dot(E9[:, 0], G[i])) / r
        phys = [] if phys_ur else None
        _, u, _, _ = _macro(G[i], i, split, rho0, seed=seed, drag=drag, fix=fix,
                            phys=phys)
        u_r_phys = phys[0] if phys else u[0]
        n = rho0 if split else rho
        c1 = max(c1, abs(rho - carrier) / carrier)
        mr_raw = mr
        if fix in READBACK_FIXES and split:
            # the arm's momentum *book* is the raw first moment minus the
            # carrier-scaled seed's own first moment (the second half of the
            # double book), so the identity is stated on the book.
            mr = mr + (KAPPA * rho + KAPPA_N * rho0) * _at_static(i)
        resid = mr - n * u_r_phys
        c3_abs = max(c3_abs, abs(resid))
        c3_rel = max(c3_rel, abs(resid) / max(n * abs(u_r_phys), 1e-12))
        c3_raw = max(locals().get("c3_raw", 0.0), abs(mr_raw - n * u_r_phys))
    return dict(C1=c1, C2=float(np.sum(G[0])) / _r_of(0) - carrier,
                C3raw=c3_raw, C3abs=c3_abs, C3rel=c3_rel)


if __name__ == "__main__":
    raise SystemExit(main())


