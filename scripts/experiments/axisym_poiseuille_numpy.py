"""Standalone pure-NumPy prototype of the axisymmetric LBM (Hagen-Poiseuille).

Reproduces two published axisymmetric D2Q9 LBM schemes side by side on the
same staggered (r, z) grid and validates both against the analytic
Hagen-Poiseuille profile, before anything is ported into ``src/LBM/LBM_ax``.

Schemes (equations transcribed verbatim from the PDFs in ``docs/ref``)
---------------------------------------------------------------------
reis : Reis & Phillips, PRE 75, 056703 (2007) + numerical validation PRE 77,
       026703 (2008).  Standard D2Q9 populations N_i plus a geometric source
       S_i = S_i^(1) + S_i^(2)::

           N_i(x+c_i, t+1) = N_i(x,t) - omega*(N_i - N_i^eq) + S_i(x,t)   (RP08 Eq.15)
           N_i^eq = w_i*rho*(1 + 3 c_i.u - 1.5 u^2 + 4.5 (c_i.u)^2)       (RP08 Eq.12)
           S_i^(1) = -w_i*rho*u_y/y                                       (RP08 Eq.17)
           S_i^(2) = (3 w_i / y) * [ (c_iy^2/2)*(rho*ux*dx_uy
                                      - 1.5*uy*omega*Q_xx - 3*uy*omega*Q_yy
                                      - rho*uy^2/y)
                                    - c_ix*( 6*nu/(6*nu+1)*Q_xy
                                             + rho/6*dx_uy - rho*ux*uy )
                                    + c_iy*(1-12*nu)*( Q_yy/(2*(1+6*nu))
                                                       + rho*uy/y - rho*uy^2 ) ]  (RP08 Eq.18)
           Q_ab = sum_i (N_i - N_i^eq) c_ia c_ib        (nonequilibrium 2nd moment)
           dx_uy : central finite difference (the ONLY FD term of the scheme).

zhou : Zhou, PRE 78, 036701 (2008).  Populations f_i with source/sink theta
       and geometric force F_i injected per the paper's own format::

           f_a(x+e_a, t+1) - f_a(x,t) = -(1/tau)(f_a - f_a^eq)
                                         + theta*dt + dt*(e_ai F_i)/(K e^2)   (Z08 Eq.5/14)
           theta = -u_r/(9 r)                                              (Z08 Eq.27)
           F_i/rho = -u_i u_r/r + (nu/r) du_i/dr - nu u_i delta_ir / r^2   (Z08 Eq.47)
           du_x/dr = -(3/(rho tau e^2 dt)) * sum_a e_ax e_ar (f_a - f_a^eq)
                     - du_r/dx                                             (Z08 Eq.51)
           du_r/dr = -(3/(2 rho tau e^2 dt)) * sum_a e_ar e_ar (f_a - f_a^eq)
                     - u_r/(2 r)                                           (Z08 Eq.52)
           K = 6 (Z08 Eq.6);  tau = 3*nu + 0.5  (Z08 Eq.40 with dt = e = 1).
       The source/force are evaluated with Zhou's centered scheme
       (Z08 Eqs.17-20): value at (x + e_a dt/2, t + dt/2) ~= 0.5*[S(pre-collision)
       + S(post-collision)] -- the trapezoidal-rule-consistent discretisation
       (Zhang et al., PRE 95, 043311 (2017) show direct forcing yields wrong
       macroscopic equations for axisymmetric source terms).
       ``--forcing direct`` evaluates S at (x, t) only (lattice-effect control).

Shared conventions
------------------
- Grid: cylinder with specular symmetry at the axis and halfway bounce-back at
  the wall R.  Each scheme keeps its own paper's arrangement: reis puts the
  axis ON node row 0 (RP08: "line of symmetry at y = 0", L'Hopital makes
  S_i = 0 there), R = (nr - 1/2) dx; zhou puts the axis mid-link below row 0
  (Z08 Sec. IV: centerline "in the middle of two consecutive horizontal
  lattice lines" -- the same staggered arrangement as LBM_ax's r_field),
  R = nr dx.
- Axial direction x: periodic; flow driven by a constant body force g (the
  Womersley-paper route "equivalent periodic body force", Z08 Sec. IV.A,
  here with constant drive; reis adds it directly, zhou inside F_i per Z08
  Eq. 56).
- Relaxation: omega = 1/(3 nu + 1/2)  <=>  tau = 3 nu + 1/2 (both papers).
- Analytic steady solution: u_x(r) = g (R^2 - r^2) / (4 nu),
  u_max = g R^2 / (4 nu) at the centerline.  The numeric u_max is taken from
  the parabola apex (same estimator for both grids).

Diagnostics (paper-level criteria)
----------------------------------
- Parabolic fit u(r) = A - C r^2 over all cell centres:
  u_max_fit = A, R_eff = sqrt(A/C), nu_eff = g/(4C), R^2 of the fit.
- Relative error of the numerical centerline velocity vs analytic (RP08
  Table I reports ~1e-4 at 256x64 with the inlet-BC arrangement).
- Cross-scheme profile agreement (reis vs zhou).
- Global mass drift |sum rho(t) - sum rho(0)|.

Examples
--------
    python scripts/experiments/axisym_poiseuille_numpy.py --scheme both --case repo
    python scripts/experiments/axisym_poiseuille_numpy.py --scheme both --case paper
    python scripts/experiments/axisym_poiseuille_numpy.py --scheme zhou --forcing direct

Reference numbers reproduced by this script live in
````.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]

# D2Q9: index 0 rest; 1..4 axis; 5..8 diagonal.  x = axial, y = radial.
E = np.array(
    [
        [0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
        [1, 1], [-1, 1], [-1, -1], [1, -1],
    ],
    dtype=np.int64,
)
W = np.array([4.0 / 9.0] + [1.0 / 9.0] * 4 + [1.0 / 36.0] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])  # full velocity reversal
SPEC = np.array([0, 1, 4, 3, 2, 8, 7, 6, 5])  # flip radial (y) component only
E2 = (E.astype(np.float64) ** 2).sum(axis=1)  # per-direction |e_a|^2 (Zhou Eq.10)


def equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """Standard D2Q9 equilibrium (RP08 Eq.12 == Z08 Eq.10), shape (nz, nr, 9)."""
    eu = (
        E[None, None, :, 0] * ux[..., None]
        + E[None, None, :, 1] * uy[..., None]
    )
    # Zhou's anisotropic-e form with per-direction |e_a|^2 is algebraically
    # identical to the isotropic 3/4.5 form on this lattice.
    uu = ux * ux + uy * uy
    return W * rho[..., None] * (
        1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu[..., None]
    )


def macroscopic(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rho = f.sum(axis=-1)
    ux = (f @ E[:, 0]) / rho
    uy = (f @ E[:, 1]) / rho
    return rho, ux, uy


def q_moments(f: np.ndarray, feq: np.ndarray) -> tuple[float, float, float]:
    """RP08 Eq.19 nonequilibrium second moments Q_xx, Q_yy, Q_xy."""
    dneq = f - feq
    qxx = (dneq @ (E[:, 0] * E[:, 0])).mean()
    qyy = (dneq @ (E[:, 1] * E[:, 1])).mean()
    qxy = (dneq @ (E[:, 0] * E[:, 1])).mean()
    return qxx, qyy, qxy


def guo_momentum(rho, ux, uy, Fx, Fr, margin):
    """Guo-format post-collision injection of a momentum force (per unit mass).

    sum(f) unchanged; sum(e*f) gains margin*rho*F.  This is the trapezoidal-
    rule discretisation (Zhang et al. PRE 95, 043311 (2017)) and is what the
    repo's ``guo_force_term_axial`` implements.
    """
    eF = E[None, None, :, 0] * Fx[..., None] + E[None, None, :, 1] * Fr[..., None]
    eu = E[None, None, :, 0] * ux[..., None] + E[None, None, :, 1] * uy[..., None]
    uF = ux[..., None] * Fx[..., None] + uy[..., None] * Fr[..., None]
    return margin * rho[..., None] * W * (3.0 * eF + 9.0 * eu * eF - 3.0 * uF)


def guo_mass(rho, ux, uy, Phi, margin):
    """Trapezoidal injection of a pure mass source (sum(f) gains margin*Phi).

    Shaped by the equilibrium polynomial so that Galilean-consistency holds to
    O(u); the total is exact: sum(f_new) = sum(f) + margin*Phi.
    """
    eu = E[None, None, :, 0] * ux[..., None] + E[None, None, :, 1] * uy[..., None]
    uu = ux * ux + uy * uy
    shape = W * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu[..., None])
    return margin * Phi[..., None] * shape


def source_reis(
    f: np.ndarray,
    rho: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    r: np.ndarray,
    nu: float,
    omega: float,
) -> np.ndarray:
    """RP08 Eqs.17-18 geometric source S_i, shape (nz, nr, 9).

    Grid convention: axis AT node r=0 (row 0).  Per RP08 Sec. III-IV, singular
    1/y terms are L'Hopital-limited there, leaving S_i = 0 on the axis node;
    S is computed for rows y >= dx only.  (On a mid-link axis the row-0
    specular fill makes Q_yy/Q_xy O(u) and the (1-12 nu) term self-excites.)
    """
    feq = equilibrium(rho, ux, uy)
    qxx = f - feq
    Qxx = (qxx @ (E[:, 0] * E[:, 0]))  # (nz, nr) full fields (not means)
    Qyy = (qxx @ (E[:, 1] * E[:, 1]))
    Qxy = (qxx @ (E[:, 0] * E[:, 1]))
    dx_uy = (np.roll(uy, -1, axis=0) - np.roll(uy, 1, axis=0)) / 2.0

    cx = E[None, None, :, 0]
    cy = E[None, None, :, 1]
    y = r[None, :, None].copy()  # radial axis is axis=1 in (nz, nr, 9) fields
    y[0, 0, 0] = 1.0  # sentinel to avoid 1/0; row 0 is zeroed below

    t1 = (cy * cy / 2.0) * (
        rho[..., None] * ux[..., None] * dx_uy[..., None]
        - 1.5 * uy[..., None] * omega * Qxx[..., None]
        - 3.0 * uy[..., None] * omega * Qyy[..., None]
        - rho[..., None] * uy[..., None] ** 2 / y
    )
    t2 = -cx * (
        (6.0 * nu / (6.0 * nu + 1.0)) * Qxy[..., None]
        + (rho[..., None] / 6.0) * dx_uy[..., None]
        - rho[..., None] * ux[..., None] * uy[..., None]
    )
    t3 = cy * (1.0 - 12.0 * nu) * (
        Qyy[..., None] / (2.0 * (1.0 + 6.0 * nu))
        + rho[..., None] * uy[..., None] / y
        - rho[..., None] * uy[..., None] ** 2
    )
    S = (3.0 * W / y) * (t1 + t2 + t3)
    S += -W * rho[..., None] * uy[..., None] / y  # S^(1), RP08 Eq.17
    S[:, 0, :] = 0.0  # L'Hopital at the axis node (RP08 Sec. III)
    return S


def stream(fpost: np.ndarray) -> np.ndarray:
    """Push streaming with periodic x, specular axis, halfway-BB wall."""
    nz, nr, _ = fpost.shape
    fnew = np.zeros_like(fpost)
    src_rows = np.arange(nr)
    for k in range(9):
        dx, dy = E[k]
        js = (np.arange(nz) + dx) % nz
        dst_rows = src_rows + dy
        interior = (dst_rows >= 0) & (dst_rows < nr)
        fnew[js[:, None], dst_rows[None, interior], k] += fpost[:, interior, k]
        if dy < 0:
            # leaving row 0 toward the axis -> specular reflection back into row 0
            fnew[js, 0, SPEC[k]] += fpost[:, 0, k]
        elif dy > 0:
            # leaving row nr-1 toward the wall -> halfway bounce-back
            fnew[js, nr - 1, OPP[k]] += fpost[:, nr - 1, k]
    return fnew


def step_reis(f, r, nu, omega, g):
    """Reis & Phillips 2007/08 scheme, exactly as published (RP08 Eqs.11-19).

    S_i is added directly at (x, t); its built-in Q (nonequilibrium) terms
    supply the trapezoidal compensation (RP07 Eqs.24-27), so no Guo margin and
    no macroscopic-velocity shift are used -- matching RP08 Eqs.13-14.  The
    constant body-force drive uses the classical direct injection
    dt * 3 w_i rho (e_i.g), exact for steady Poiseuille.
    """
    rho, ux, uy = macroscopic(f)
    S = source_reis(f, rho, ux, uy, r, nu, omega)
    feq = equilibrium(rho, ux, uy)
    fpost = f - omega * (f - feq) + S
    fpost += 3.0 * W * rho[..., None] * E[None, None, :, 0] * g
    return stream(fpost)


def step_zhou(f, r, nu, tau, g, forcing="guo"):
    """Zhou 2008 geometric terms (Z08 Eqs.27, 47, 51, 52) + body force.

    ``guo``   : trapezoidal (Guo-format) injection of (Phi, F) -- the CE-
                consistent realisation of Zhou's centered scheme (identical
                recovered equations at O(dt^2)); the drive g is appended to
                F_x exactly as in Zhou's own Eq. 56 route.  The macroscopic
                velocity entering feq and the Guo coupling carries the force
                correction  rho u = sum e f + F dt / 2  (Guo 2002); without it
                the steady force acts at strength (1 - 1/(2 tau)) F.
    ``direct``: Zhou's literal per-direction format theta + (e_a.F)/(K e^2),
                K = 6, evaluated at (x, t) only (control experiment: Zhang
                2017 shows direct forcing yields wrong macroscopic equations).
    """
    rho, ux, uy = macroscopic(f)
    feq0 = equilibrium(rho, ux, uy)
    dneq = f - feq0
    lam_xr = dneq @ (E[:, 0] * E[:, 1])  # sum_a e_ax e_ar (f - feq)
    lam_rr = dneq @ (E[:, 1] * E[:, 1])  # sum_a e_ar e_ar (f - feq)
    dx_ur = (np.roll(uy, -1, axis=0) - np.roll(uy, 1, axis=0)) / 2.0

    # Z08 Eqs.51-52: exact reconstruction (verified: -3/(rho tau) Lam_xr
    # = du_x/dr + du_r/dx in the CE limit); e^2 = dt = 1
    dux_dr = -3.0 / (rho * tau) * lam_xr - dx_ur
    dur_dr = -3.0 / (2.0 * rho * tau) * lam_rr - 0.5 * uy / r[None, :]

    # Z08 Eq.47 geometric force (per unit mass), i in {x, r}, + constant drive g
    Fx = -ux * uy / r[None, :] + (nu / r[None, :]) * dux_dr + g
    Fr = -uy * uy / r[None, :] + (nu / r[None, :]) * dur_dr - nu * uy / r[None, :] ** 2
    Phi = -uy / r[None, :]  # continuity source rate (Z08 Eq.27 times 9)

    margin = 1.0 - 0.5 / tau
    if forcing == "guo":
        # Guo velocity correction: rho u = sum e f + F dt / 2; the SHIFTED
        # velocity must enter the equilibrium too (that is the compensation
        # channel -- shifting only the Guo coupling terms has no effect).
        ux_s = ux + 0.5 * Fx / rho
        uy_s = uy + 0.5 * Fr / rho
        feq_s = equilibrium(rho, ux_s, uy_s)
        df = guo_momentum(rho, ux_s, uy_s, Fx, Fr, margin) + guo_mass(
            rho, ux, uy, Phi, margin
        )
        return stream(f - (1.0 / tau) * (f - feq_s) + df)
    # literal Zhou Eq.5/14 format at (x, t): theta + (e_a.F)/(K e^2), K = 6
    S = (Phi / 9.0)[..., None] + (
        E[None, None, :, 0] * Fx[..., None] + E[None, None, :, 1] * Fr[..., None]
    ) / 6.0
    return stream(f - (1.0 / tau) * dneq + S)


def analytic_profile(r: np.ndarray, R: float, nu: float, g: float) -> np.ndarray:
    return g * (R * R - r * r) / (4.0 * nu)


def fit_parabola(r: np.ndarray, u: np.ndarray, g: float):
    """Fit u = A - C r^2; return dict with umax, R_eff, nu_eff, r2."""
    A_mat = np.column_stack([np.ones_like(r), -(r * r)])
    coef, res, *_ = np.linalg.lstsq(A_mat, u, rcond=None)
    A, C = coef
    u_fit = A_mat @ coef
    ss_res = ((u - u_fit) ** 2).sum()
    ss_tot = ((u - u.mean()) ** 2).sum()
    r2 = 1.0 - ss_res / ss_tot
    return {
        "umax_fit": float(A),
        "R_eff": float(np.sqrt(A / C)),
        "nu_eff": float(g / (4.0 * C)),
        "r2": float(r2),
    }


def run_case(
    scheme: str,
    nr: int,
    nz: int,
    nu: float,
    g: float,
    steps: int,
    forcing: str = "guo",
    tol: float = 1e-13,
    check_every: int = 200,
    history: bool = False,
):
    """Run one case; returns dict of diagnostics + final profile.

    Grid conventions follow each paper: reis places the symmetry axis ON
    node row 0 (RP08: "line of symmetry at y = 0"), wall mid-link at
    R = (nr-1/2) dx; zhou places the axis mid-link below row 0 (Z08 Sec. IV),
    wall mid-link at R = nr dx.  Both use specular reflection at the axis and
    halfway bounce-back at the wall.
    """
    if scheme == "reis":
        r_row = np.arange(nr, dtype=np.float64)  # axis node r=0
        R = nr - 0.5
    else:
        r_row = np.arange(nr) + 0.5  # axis mid-link, first row r = dx/2
        R = float(nr)
    omega = 1.0 / (3.0 * nu + 0.5)
    tau = 3.0 * nu + 0.5

    # init: fluid at rest, rho = 1
    f = np.zeros((nz, nr, 9))
    f[..., 0] = W[0]
    f[..., 1:] = W[1:]
    mass0 = float(f.sum())

    umax_hist = []
    u_prof = None
    converged = False
    for it in range(1, steps + 1):
        if scheme == "reis":
            f = step_reis(f, r_row, nu, omega, g)
        else:
            f = step_zhou(f, r_row, nu, tau, g, forcing)
        if it % check_every == 0 or it == steps:
            umax = float(macroscopic(f)[1].max())
            umax_hist.append((it, umax))
            if history and it % (check_every * 10) == 0:
                print(f"    step {it:6d}  umax={umax:.10f}")
            if (
                len(umax_hist) >= 3
                and abs(umax_hist[-1][1] - umax_hist[-2][1]) < tol
                and abs(umax_hist[-2][1] - umax_hist[-3][1]) < tol
            ):
                converged = True
                break
    rho, ux, uy = macroscopic(f)
    u_prof = ux.mean(axis=0)
    if scheme == "zhou":
        # Guo macroscopic velocity correction: rho u = sum e f + F dt / 2
        u_prof = u_prof + 0.5 * g

    u_ana = analytic_profile(r_row, R, nu, g)
    umax_ana = g * R * R / (4.0 * nu)
    fit = fit_parabola(r_row, u_prof, g)
    return {
        "scheme": scheme,
        "nr": nr,
        "nz": nz,
        "nu": nu,
        "g": g,
        "R": R,
        "steps_run": umax_hist[-1][0],
        "converged": converged,
        "umax_num": float(fit["umax_fit"]),  # parabola apex, same estimator both
        "u_axis_node": float(u_prof[0]),  # reis only: sampled at r = 0
        "umax_ana": float(umax_ana),
        "vmax_rel_err": float((fit["umax_fit"] - umax_ana) / umax_ana),
        "mass_drift": float(abs(float(rho.sum()) - mass0)),
        "uy_absmax": float(np.abs(uy).max()),
        "profile_num": u_prof,
        "profile_ana": u_ana,
        "r": r_row.copy(),
        "umax_hist": umax_hist,
        **fit,
    }


CASES = {
    # aligned with tests/axisym/test_axisym_poiseuille.py (Taichi LBM_ax)
    "repo": dict(nr=40, nz=20, nu=0.2, g=2e-5, steps=50_000),
    # R&P08-scaled pipe: R=64, target umax=0.05
    "paper": dict(nr=64, nz=64, nu=0.1, g=4.8828125e-06, steps=50_000),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--scheme", choices=["reis", "zhou", "both"], default="both")
    ap.add_argument("--case", choices=sorted(CASES), default="repo")
    ap.add_argument("--nr", type=int, default=None)
    ap.add_argument("--nz", type=int, default=None)
    ap.add_argument("--nu", type=float, default=None)
    ap.add_argument("--force", type=float, default=None, dest="g")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--forcing", choices=["guo", "direct"], default="guo")
    ap.add_argument("--out", default="output_axisym_numpy")
    args = ap.parse_args(argv)

    params = CASES[args.case]
    for key in ("nr", "nz", "nu", "g", "steps"):
        override = getattr(args, key)
        if override is not None:
            params[key] = override

    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)

    schemes = ["reis", "zhou"] if args.scheme == "both" else [args.scheme]
    results = {}
    for scheme in schemes:
        print(f"[{args.case}] scheme={scheme} forcing={args.forcing} params={params}")
        res = run_case(scheme, forcing=args.forcing, history=True, **params)
        results[scheme] = res
        print(
            f"    umax={res['umax_num']:.10f} (ana {res['umax_ana']:.10f}, "
            f"rel err {res['vmax_rel_err']:+.3e})  R_eff={res['R_eff']:.4f}  "
            f"nu_eff={res['nu_eff']:.6f}  R2={res['r2']:.10f}  "
            f"mass_drift={res['mass_drift']:.2e}  steps={res['steps_run']}"
        )
        tag = f"{args.case}_{scheme}_{args.forcing}"
        np.savetxt(
            out / f"profile_{tag}.csv",
            np.column_stack([res["r"], res["profile_num"], res["profile_ana"]]),
            header="r,u_numeric,u_analytic",
            comments="",
            delimiter=",",
        )
        np.savetxt(
            out / f"convergence_{tag}.csv",
            np.array(res["umax_hist"]),
            delimiter=",",
            header="step,umax",
            comments="",
        )

    if len(results) == 2:
        a, b = results["reis"], results["zhou"]
        print(
            f"    cross-scheme: d(umax_rel_err) = "
            f"{a['vmax_rel_err'] - b['vmax_rel_err']:+.3e}  "
            f"d(R_eff/R) = {a['R_eff'] / a['R'] - b['R_eff'] / b['R']:+.3e}  "
            f"d(nu_eff/nu) = {a['nu_eff'] / a['nu'] - b['nu_eff'] / b['nu']:+.3e}"
        )

    summary = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("profile_num", "profile_ana", "r")}
        for k, v in results.items()
    }
    (out / f"summary_{args.case}_{args.forcing}.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"    outputs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
