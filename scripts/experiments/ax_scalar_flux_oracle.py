"""Float64 oracle: ax volumetric D2Q5 scalar scheme + radial cylindrical-flux
correction variants .

WHY
---
The ax scalar fields are transported as the volumetric distribution
``H_q = r*phi`` (per-cell sum ``H_i = r_i*phi_i``, ``r_i = (i+1/2)*dx``) with
PURE-SHIFT streaming.  The collision is a plain D2Q5 BGK on the array ``H_i``,
so the recovered macroscopic equation carries the CARTESIAN Laplacian of
``H = r*phi``::

    dphi/dt + cylindric_advection = D*[phi_rr + 2*phi_r/r + phi_zz] + S

while the cylinder needs ``phi_rr + phi_r/r + phi_zz``.  The single systematic
defect is the radial DIFFUSIVE flux, and it is exactly computable.

EXACT IDENTITY
--------------
For the radial face k+1/2 (``r_face = (k+1)*dx``) the pure-shift face flux is
``E_k = H1*(k) - H3*(k+1)`` from the POST-COLLISION populations, while the target
cylindrical finite-volume flux is::

    Phi_k = -D_lu*r_face*(phi_{k+1}-phi_k)/dx + r_face*u_face*phi_face

with centred face values (the pure-shift D2Q5 advective flux IS the centred face
flux, so the advective parts cancel identically in the excess).  The exact
excess ``gamma_k = Phi_k - E_k`` needs no fitted constant: its inputs are D_lu,
r_face, the D2Q5 weights and the measured populations.

Booking ``dH_i = gamma_{i-1/2} - gamma_{i+1/2}`` makes the cell balance EXACTLY
the cylindrical FV balance.  It telescopes when ``gamma = 0`` on the outer
half-faces (axis/wall), so ``sum_i dH_i = 0`` exactly.

TWO INDEPENDENT CHOICES, MATRIXED HERE
--------------------------------------
gamma (the flux defect)  : "exact" (Phi-E) | "D" (D_lu*(phi+phi')/2, the
                           quasi-steady flux-law form) | "w1" (bare-equilibrium)
booking (where dH_i goes): "q0"   rest slot: mass stays home -> the cell balance
                                  is exactly corrected, flux slots untouched
                           "flux" keep-at-home q3->q0 transfer (mode 20): the
                                  face flux itself is forced to Phi
                           "pair" q1 += gamma_right, q3 -= gamma_left
                                  (mode 19 style: real face-flux correction)
                           "iso"  equilibrium-shaped injection over all 5 slots
                                  (mode 17 style: 2/3 stays home, 1/6 goes to
                                  each neighbour -- does NOT realise the
                                  intended cell balance)

Usage::

    .venv/Scripts/python.exe scripts/experiments/ax_scalar_flux_oracle.py
"""
from __future__ import annotations

import numpy as np

W5 = np.array([1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
E5 = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)])
LR = (0, 3, 4, 1, 2)
W1 = W5[1]

# (gamma, booking) combinations under test
COMBOS = (
    ("none", "none"),
    ("exact", "q0"),
    ("exact", "flux"),
    ("exact", "pair"),
    ("lag", "q0"),
    ("lag", "flux"),
    ("lag", "pair"),
    ("D", "q0"),
    ("D", "pair"),
    ("w1", "q0"),
    ("D", "flux"),          # = mode 20 without the advective term
    ("iso17", "iso"),       # legacy mode 17
)


# ─────────────────────────────────────────────────────────────────────────────
# state
# ─────────────────────────────────────────────────────────────────────────────
def make_state(nr, nz=1, phi=None, D_lu=0.05, u_r=None, u_z=None,
               D_target=None, dS=None, tau=None):
    r = np.arange(nr) + 0.5
    if phi is None:
        phi = np.ones(nr)
    phi = np.asarray(phi, dtype=np.float64)
    g = np.zeros((5, nr, nz))
    for q in range(5):
        g[q] = (r * W5[q])[:, None] * phi[:, None]
    st = dict(nr=nr, nz=nz, r=r, D_lu=float(D_lu), g=g,
              u=np.zeros((nr, nz, 2)),
              # D_target: the diffusivity the FV target flux uses.  Equal to
              # D_lu by default; a DIFFERENT value models the omega-clamp
              # compensation (transport runs at D_lu, the physics asks for
              # D_target) -- the exact excess correction absorbs the difference.
              D_target=float(D_lu if D_target is None else D_target),
              dS=0.0 if dS is None else float(dS),
              tau=float(tau) if tau is not None else None)
    if u_r is not None:
        st["u"][:, :, 0] = np.asarray(u_r, dtype=np.float64)[:, None]
    if u_z is not None:
        st["u"][:, :, 1] = np.asarray(u_z, dtype=np.float64)[None, :]
    return st


def macro(st, g=None):
    g = st["g"] if g is None else g
    return g.sum(axis=0) / st["r"][:, None]


def inventory(st, g=None):
    g = st["g"] if g is None else g
    return float(g.sum())


# ─────────────────────────────────────────────────────────────────────────────
# one step
# ─────────────────────────────────────────────────────────────────────────────
def collide_all(st):
    """Collide every cell on the shared pre-collision buffer (conservative
    negative-population fold included).  Returns Hstar[5,nr,nz]."""
    nr, nz, r, g = st["nr"], st["nz"], st["r"], st["g"]
    tau = st["tau"] if st["tau"] is not None else 3.0 * st["D_lu"] + 0.5
    om = 1.0 / tau
    dS = st["dS"]
    Hstar = np.empty_like(g)
    for i in range(nr):
        for j in range(nz):
            H = g[:, i, j]
            S = H.sum() / r[i]
            u = st["u"][i, j]
            uv = float(u @ u)
            Hc = np.empty(5)
            for q in range(5):
                eu = float(E5[q] @ u)
                invar = W5[q] * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
                Heq = r[i] * S * invar
                Hc[q] = H[q] - om * (H[q] - Heq) + r[i] * invar * dS
            for q in range(1, 5):
                if Hc[q] < 0.0:
                    Hc[0] += Hc[q]
                    Hc[q] = 0.0
            Hstar[:, i, j] = Hc
    return Hstar


def target_flux(st, k):
    """Cylindrical FV flux across face k+1/2 (from cell k to cell k+1), all z."""
    D_lu, u, phi = st["D_target"], st["u"], st["_phi"]
    r_face = (k + 1) * 1.0                       # dx = 1
    dphi = phi[k + 1] - phi[k]
    u_face = 0.5 * (u[k + 1, :, 0] + u[k, :, 0])
    phi_face = 0.5 * (phi[k + 1] + phi[k])
    return -D_lu * r_face * dphi + r_face * u_face * phi_face


def gamma_faces(st, Hstar, gmode):
    """gamma[k] = defect on face k+1/2 for k = 0..nr-2 (0 beyond the domain).

    "exact" : E from THIS step's post-collision populations (needs the
              neighbour's collided q1/q3 -> cross-cell replication in Taichi).
    "lag"   : E from the SHARED stored buffer, i.e. the exchange actually
              booked during the previous step.  Pure-shift streaming puts cell
              k's outgoing q1 in slot 1 of cell k+1 and cell k+1's outgoing q3
              in slot 3 of cell k, so ``E_k = g[1,k+1] - g[3,k]`` is the exact
              delivered flux with no replication at all -- both cells of the
              face read identical bits.  One-step lagged (deferred correction).
    """
    nr, nz = st["nr"], st["nz"]
    phi = st["_phi"]
    g = st["g"]
    gam = np.zeros((nr, nz))
    if gmode == "none":
        return gam
    for k in range(nr - 1):
        if gmode == "exact":
            E = Hstar[1, k, :] - Hstar[3, k + 1, :]
            gam[k] = target_flux(st, k) - E
        elif gmode == "lag":
            E = g[1, k + 1, :] - g[3, k, :]
            gam[k] = target_flux(st, k) - E
        elif gmode == "D":
            gam[k] = 0.5 * st["D_lu"] * (phi[k] + phi[k + 1])
        elif gmode == "w1":
            gam[k] = 0.5 * W1 * (phi[k] + phi[k + 1])
    return gam


def step(st, gmode="none", book="none", wall="reflect", bc_val=0.0):
    """One AB scalar step: collide -> cylindrical correction -> pure shift."""
    nr, nz = st["nr"], st["nz"]
    r, g = st["r"], st["g"]
    st["_phi"] = macro(st)                 # SHARED pre-collision macro
    phi = st["_phi"]
    Hstar = collide_all(st)
    gam = gamma_faces(st, Hstar, gmode)
    G = np.zeros_like(g)

    for i in range(nr):
        for j in range(nz):
            Hc = Hstar[:, i, j].copy()

            if gmode == "iso17":
                if i == 0:
                    corr = 0.5 * st["D_lu"] * (phi[0, j] - phi[1, j])
                elif i == nr - 1:
                    corr = 0.5 * st["D_lu"] * (phi[i - 1, j] - phi[i, j])
                else:
                    corr = -0.5 * st["D_lu"] * (phi[i + 1, j] - phi[i - 1, j])
                Hc += W5 * corr
            elif book != "none":
                gl = gam[i - 1, j] if i >= 1 else 0.0
                gr = gam[i, j] if i <= nr - 2 else 0.0
                if book == "q0":
                    # rest slot: the cell keeps exactly dH_i, no flux change
                    Hc[0] += gl - gr
                elif book == "iso":
                    Hc += W5 * (gl - gr)
                elif book == "pair":
                    Hc[1] += gr
                    Hc[3] -= gl
                elif book == "flux":
                    # keep-at-home q3->q0 transfer (mode 20 booking)
                    d = gl
                    d = min(d, Hc[3])
                    d = max(d, -Hc[0])
                    Hc[3] -= d
                    Hc[0] += d

            for q in range(1, 5):
                if Hc[q] < 0.0:
                    Hc[0] += Hc[q]
                    Hc[q] = 0.0

            if wall == "dirichlet" and i == nr - 1:
                for q in range(5):
                    G[q, i, j] += r[i] * bc_val * W5[q]
                continue
            for q in range(5):
                ni = i + int(E5[q][0])
                nj = (j + int(E5[q][1])) % nz
                if ni < 0 or ni >= nr:
                    G[LR[q], i, j] += Hc[q]
                else:
                    G[q, ni, nj] += Hc[q]

    st["g"] = G


# ─────────────────────────────────────────────────────────────────────────────
# fixtures / diagnostics
# ─────────────────────────────────────────────────────────────────────────────
def _wrel(num, exact, r, ii=None):
    w = r / r.sum()
    if ii is not None:
        w, num, exact = w[ii], num[ii], exact[ii]
        w = w / w.sum()
    return float(np.sqrt((w * (num - exact) ** 2).sum())
                 / np.sqrt((w * exact ** 2).sum()))


def run_uniform(nr=12, nz=1, steps=100, gmode="none", book="none", D_lu=0.05,
                phi0=1.0, u_lin=0.0):
    """Uniform field: exact steady solution of the insulated problem (u=0), or
    uniform compression ``phi(t) = phi0*exp(-2*u_lin*t)`` for ``u_r = u_lin*r``.

    The two end cells are reported separately: their deviation is the
    axis/wall closure artifact, the interior deviation is transport error.
    """
    u_r = u_lin * (np.arange(nr) + 0.5) if u_lin else None
    st = make_state(nr, nz, phi=[phi0] * nr, D_lu=D_lu, u_r=u_r)
    m0 = inventory(st)
    for _ in range(steps):
        step(st, gmode, book)
    ph = macro(st)[:, 0]
    ii = slice(1, nr - 1)
    return dict(int_maxdev=float(np.max(np.abs(ph[ii] - ph[ii].mean()))),
                end_axis=float(ph[0]), end_wall=float(ph[-1]),
                int_mean=float(ph[ii].mean()),
                exact_mean=float(phi0 * np.exp(-2.0 * u_lin * steps)),
                drift=inventory(st) / m0 - 1.0, profile=ph)


def run_eigen(nr=12, nz=4, steps=40, gmode="none", book="none", D_lu=0.05,
              offset=0.5):
    """Adiabatic Bessel J0 eigenmode decay vs the analytic solution."""
    from scipy.special import j0, jn_zeros
    lam = float(jn_zeros(1, 1)[0])
    r = np.arange(nr) + 0.5
    phi = offset + 0.2 * j0(lam * r / nr)
    st = make_state(nr, nz, phi=phi, D_lu=D_lu)
    m0 = inventory(st)
    for _ in range(steps):
        step(st, gmode, book)
    exact = offset + 0.2 * j0(lam * r / nr) * np.exp(-D_lu * (lam / nr) ** 2 * steps)
    num = macro(st)[:, 0]
    return dict(err_all=_wrel(num, exact, r),
                err_in=_wrel(num, exact, r, slice(2, nr - 2)),
                drift=inventory(st) / m0 - 1.0, profile=num, exact=exact)


def adv_profile(a0, a2, D_lu, nr):
    """Manufactured steady radial advection-diffusion pair.

    phi(r) = a0 + a2*r^2 ,  u_r(r) = 2*D_lu*a2*r/phi(r)

    satisfies ``(1/r) d(r u phi)/dr = (D/r) d(r dphi/dr)/dr`` with ZERO net
    radial flux ``r(u phi - D dphi/dr) = 0`` -- compatible with the adiabatic
    axis AND wall closures, advection and diffusion balanced at every point.
    """
    r = np.arange(nr) + 0.5
    phi = a0 + a2 * r ** 2
    u_r = 2.0 * D_lu * a2 * r / phi
    return phi, u_r


def run_adv(nr=16, nz=1, steps=400, gmode="none", book="none", D_lu=0.05,
            a0=1.0, a2=0.02):
    phi, u_r = adv_profile(a0, a2, D_lu, nr)
    st = make_state(nr, nz, phi=phi, D_lu=D_lu, u_r=u_r)
    m0 = inventory(st)
    for _ in range(steps):
        step(st, gmode, book)
    num = macro(st)[:, 0]
    r = st["r"]
    return dict(err=_wrel(num, phi, r), err_in=_wrel(num, phi, r, slice(1, nr - 1)),
                drift=inventory(st) / m0 - 1.0, umax=float(np.max(np.abs(u_r))))


def run_blob(nr=24, nz=1, steps=400, gmode="none", book="none", D_lu=0.05):
    """Closed-box conservation + finiteness under a sharp initial blob."""
    r = np.arange(nr) + 0.5
    phi = 1.0 + 0.8 * np.exp(-((r - 0.6 * nr) ** 2) / (2 * (0.12 * nr) ** 2))
    st = make_state(nr, nz, phi=phi, D_lu=D_lu)
    m0 = inventory(st)
    for _ in range(steps):
        step(st, gmode, book)
    num = macro(st)[:, 0]
    return dict(drift=inventory(st) / m0 - 1.0, vmin=float(num.min()),
                vmax=float(num.max()), finite=bool(np.all(np.isfinite(num))))


def run_source(nr=12, nz=1, steps=100, gmode="none", book="none", D_lu=0.05,
               dS=1e-3, phi0=1.0):
    """Insulated box with a uniform volumetric source: exact solution is the
    uniform field ``phi0 + dS*t`` (the source must not excite the axis pump)."""
    st = make_state(nr, nz, phi=[phi0] * nr, D_lu=D_lu, dS=dS)
    m0 = inventory(st)
    for _ in range(steps):
        step(st, gmode, book)
    ph = macro(st)[:, 0]
    ii = slice(1, nr - 1)
    return dict(int_maxdev=float(np.max(np.abs(ph[ii] - ph[ii].mean()))),
                int_mean=float(ph[ii].mean()), exact=float(phi0 + dS * steps),
                axis=float(ph[0]), wall=float(ph[-1]),
                drift=inventory(st) / m0 - 1.0)


def run_compensation(nr=12, nz=4, steps=40, gmode="exact", book="pair",
                     D_lu=0.40, D_target=0.05, offset=0.5):
    """omega-clamp compensation: the lattice transports at ``D_lu`` (clamped
    tau) while the physics asks for ``D_target``; the exact excess must make the
    observed decay follow ``D_target``."""
    from scipy.special import j0, jn_zeros
    lam = float(jn_zeros(1, 1)[0])
    r = np.arange(nr) + 0.5
    phi = offset + 0.2 * j0(lam * r / nr)
    st = make_state(nr, nz, phi=phi, D_lu=D_lu, D_target=D_target)
    for _ in range(steps):
        step(st, gmode, book)
    exact = offset + 0.2 * j0(lam * r / nr) * np.exp(-D_target * (lam / nr) ** 2 * steps)
    exact_t = offset + 0.2 * j0(lam * r / nr) * np.exp(-D_lu * (lam / nr) ** 2 * steps)
    num = macro(st)[:, 0]
    return dict(err_target=_wrel(num, exact, r), err_transport=_wrel(num, exact_t, r))


def _tag(c):
    return f"{c[0]}/{c[1]}"


if __name__ == "__main__":
    print("== uniform field, u=0 (nr=12, 100 steps, D_lu=0.05) ==")
    print(f"{'gamma/book':16s} {'interior maxdev':>16s} {'axis':>10s} {'wall':>10s} "
          f"{'drift':>10s}")
    for c in COMBOS:
        r = run_uniform(nr=12, steps=100, gmode=c[0], book=c[1])
        print(f"{_tag(c):16s} {r['int_maxdev']:16.3e} {r['end_axis']:10.6f} "
              f"{r['end_wall']:10.6f} {r['drift']:+10.2e}")

    print("\n== uniform + radial compression u_r=0.002*r (nr=12, 100 steps) ==")
    print(f"{'gamma/book':16s} {'interior maxdev':>16s} {'int mean':>10s} "
          f"{'exact':>10s} {'axis':>10s} {'wall':>10s}")
    for c in COMBOS:
        r = run_uniform(nr=12, steps=100, gmode=c[0], book=c[1], u_lin=0.002)
        print(f"{_tag(c):16s} {r['int_maxdev']:16.3e} {r['int_mean']:10.6f} "
              f"{r['exact_mean']:10.6f} {r['end_axis']:10.6f} {r['end_wall']:10.6f}")

    print("\n== adiabatic Bessel eigenmode (nr=12, 100 steps) ==")
    for c in COMBOS:
        r = run_eigen(nr=12, steps=100, gmode=c[0], book=c[1])
        print(f"{_tag(c):16s} err_all={r['err_all']:.5f} err_in={r['err_in']:.5f} "
              f"drift={r['drift']:+.2e}")

    print("\n== steady radial advection-diffusion (nr=16, 400 steps) ==")
    for c in COMBOS:
        r = run_adv(nr=16, steps=400, gmode=c[0], book=c[1])
        print(f"{_tag(c):16s} err={r['err']:.3e} err_in={r['err_in']:.3e} "
              f"drift={r['drift']:+.2e} umax={r['umax']:.4f}")

    print("\n== resolution sweep (eigenmode, scaled steps) ==")
    for c in COMBOS:
        row = [run_eigen(nr=n, steps=int(40 * n / 12), gmode=c[0], book=c[1])["err_all"]
               for n in (12, 24, 48)]
        print(f"{_tag(c):16s} " + "  ".join(f"nr{n}={e:.5f}"
                                            for n, e in zip((12, 24, 48), row)))

    print("\n== closed box blob (nr=24, 400 steps): D_lu=0.05 | TF-scale 0.40 ==")
    for c in COMBOS:
        r1 = run_blob(nr=24, steps=400, gmode=c[0], book=c[1], D_lu=0.05)
        r2 = run_blob(nr=24, steps=400, gmode=c[0], book=c[1], D_lu=0.40)
        print(f"{_tag(c):16s} D.05 drift={r1['drift']:+.1e} "
              f"range=[{r1['vmin']:.3f},{r1['vmax']:.3f}] | "
              f"D.40 drift={r2['drift']:+.1e} range=[{r2['vmin']:.3f},{r2['vmax']:.3f}]")

    print("\n== insulated box + uniform source dS=1e-3 (nr=12, 100 steps) ==")
    for c in COMBOS:
        r = run_source(nr=12, steps=100, gmode=c[0], book=c[1])
        print(f"{_tag(c):16s} int maxdev={r['int_maxdev']:.2e} mean={r['int_mean']:.6f} "
              f"(exact {r['exact']:.6f}) axis={r['axis']:.6f} wall={r['wall']:.6f} "
              f"drift={r['drift']:+.2e}")

    print("\n== omega-cap compensation: transport D_lu=0.40, target D=0.05 ==")
    for c in (("none", "none"), ("exact", "pair"), ("exact", "q0"),
              ("D", "pair"), ("D", "q0")):
        r = run_compensation(gmode=c[0], book=c[1])
        print(f"{_tag(c):16s} err_vs_target={r['err_target']:.5f}  "
              f"err_vs_transport={r['err_transport']:.5f}")
