r"""LTNE benchmark for the ax format WITH a real gas velocity field.

Companion to ``ltne_ax_oracle.py`` (exchange + diffusion at rest).  This one
adds the ingredients that test cannot reach: a gas velocity driven through the
bed, and the axial advection that comes with it.  Two hydrodynamic lanes are
covered:

    porous   Darcy plug flow (dc = 1e7 m^-2, eps = 0.6, dragSeedCompensation +
             wallMassProjection ON -- the production-pinned combination, see
             scripts/experiments/ax_darcy_pipe_profile_verify.py)
    laminar  same solid fraction but zero drag coefficient (the exchange kernel
             is gated on ``solid > 0``, _step_sources.py:2125, so the solid
             must stay non-zero for LTNE to be active at all) -> Hagen-
             Poiseuille parabola, checked against eps*G(R^2-r^2)/(4 nu) with
             the wall pinned at R = nr*dx and nu_lu = visco.

Reference solutions
-------------------
The LTNE advection-exchange system has an exact eigen-decomposition.  With a
steady velocity u, define

    Te = (Cf*Tf + Cs*Ts)/(Cf + Cs)      equilibrium temperature (eigenvalue 0)
    D  = Cs*Tf - Cf*Ts                  difference mode (eigenvalue -lambda)
    lambda = h*(1/Cf + 1/Cs)

Then, in the CONTINUUM (unsplit) limit:

    (Cf + Cs) dTe/dt + Cf*u dTe/dz = (Cf*af + Cs*as) lap(Te)
        -> Te advects at u_e = Cf*u/(Cf+Cs) and diffuses at
           ae = (Cf*af + Cs*as)/(Cf+Cs)          (capacity-weighted mean)
    dD/dt = -lambda*D - u*Cs/(Cf+Cs) dD/dz      -> D decays at lambda

Those are the h -> infinity (LOCKED) asymptotes.  At finite h the two modes
are not exactly Te and D: the slow eigenvalue of the full 2x2 system

    M = [[-i k u - af k^2 - h/Cf, h/Cf], [h/Cs, -as k^2 - h/Cs]]

is a MIXTURE, and its phase velocity drops well below Cf*u/(Cf+Cs) as soon as
the exchange is weak compared with the advection (the slow root becomes the
non-advecting solid mode).  ``eq_mode_eigen`` evaluates that root exactly, so
B2 is scored against it at EVERY rung; the locked-limit formulas are reported
alongside as the asymptotes they are.

Three legs are benchmarked:

    B1   a SPATIALLY UNIFORM two-temperature state relaxing under porous
         through-flow.  A uniform field is an exact fixed point of every
         spatial operator (pinned by
         tests/axisym/test_ax_scalar_closure_operator.py), so the only active
         process is the exchange and the closed form must hold to round-off --
         while the bed is flowing at a measured velocity.  lambda must be
         independent of that velocity.
    B1L  the same proposition under LAMINAR Poiseuille flow (dc = 0): the
         relaxation is still exact (a uniform state is inert under any
         profile), and the velocity field itself is scored against the
         analytic parabola.  This is the "laminar flow + LTNE" leg.
    B2   the equilibrium wave: a z-sinusoid in Te travels and decays, and both
         its phase velocity and its decay rate are scored against the exact
         continuum eigenvalue, with ubar MEASURED from the solver's own
         velocity field (the reference assumes no flow model).  The retardation
         factor 1/(1 + Cs/Cf) is the signature LTNE-under-flow result, recovered
         as the h -> inf asymptote.

WHY B2 SWEEPS h.  The retardation law Cf*u/(Cf+Cs) is a property of the locked
regime; the sweep {0, 1e3, 1e4, 1e5, 1e6} brackets the approach to it and shows
the solver tracking the exact (much slower) finite-h eigenvalue at every rung.
Note this is NOT an operator-splitting artefact: at h = 1e3 the continuum wave
is itself essentially stationary (u_e_exact/u_e_th = 0.011), because the slow
root is the non-advecting solid mode.

B2 runs at a deliberately REDUCED solid capacity: at the production
Cs/Cf = 945 the equilibrium wave moves at u/946 and a measurable phase advance
would need ~3e5 steps, by which time axial conduction (exp(-af k^2 t)) has
damped the mode by e^-15.  This is a numerical-oracle choice and is recorded in
the JSON; B1 runs at the production ratio.

Residuals to expect: axial conduction damps both legs symmetrically (no phase
shift, so B2's velocity is unaffected) and the operator splitting is
O(lambda*dt) -- both quantified in the JSON.

Run:
    OMP_NUM_THREADS=1 ... TI_CPU_MULTI_THREAD=0 \
    .venv/Scripts/python.exe scripts/experiments/ltne_ax_flow_oracle.py
"""

from __future__ import annotations

import argparse
import cmath
import json
import math
import os
import sys
from typing import Dict

import numpy as np
import taichi as ti

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (ROOT, os.path.join(ROOT, "src"), os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ltne_pure_diffusion_oracle import exchange_rate  # noqa: E402  (also inits taichi)

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

T_REF, T_SCALE = 300.0, 2000.0
NU_LU = 0.2          # s.visco is the LATTICE kinematic viscosity (ax _io.py:470)


def eq_mode_eigen(iku, af, as_, h, cf, cs, k):
    """Exact continuum eigenvalue of the LTNE advection-exchange system.

    For the axial Fourier mode e^{ikz} the two-temperature system is the
    constant-coefficient 2x2 ODE

        d/dt [a_f; a_s] = M [a_f; a_s],   M = [[A, B], [C, D]]
        A = -i k u - af k^2 - h/Cf      B = h/Cf
        C = h/Cs                        D = -as k^2 - h/Cs

    The root with the smaller |Re| is the EQUILIBRIUM mode (Te); the other is
    the difference mode (decays at lambda = h(1/Cf+1/Cs)).  Returns
    (u_e, alpha) of the equilibrium mode: the wave speed and the decay rate
    converted back to a diffusivity.  In the locked limit (h -> inf) these
    tend to Cf*u/(Cf+Cs) and (Cf*af + Cs*as)/(Cf+Cs); at finite h they carry
    the O(h) correction, which is why the JSON reports both.
    """
    k2 = k * k
    A = -1j * iku - af * k2 - h / cf
    B = h / cf
    C = h / cs
    D = -as_ * k2 - h / cs
    tr = A + D
    det = A * D - B * C
    disc = cmath.sqrt(tr * tr - 4.0 * det)
    l1 = 0.5 * (tr + disc)
    l2 = 0.5 * (tr - disc)
    lam = l1 if abs(l1.real) < abs(l2.real) else l2
    return -lam.imag / k, -lam.real / k2


def _to_phys(a):
    return T_REF + a * T_SCALE


def _to_norm(t):
    return (t - T_REF) / T_SCALE


def _build(nr, nz, dx, dt, af, as_, cp_f, cp_s, rhos, dc_phys, eps, accel,
           drag=True):
    """Ax pipe, periodic in z, driven by an axial body force.

    ``drag=True``   Darcy bed: LU drag coefficient dc_phys*dx^2 (the field
                    stores the LU coefficient) -> plug profile.
    ``drag=False``  clear fluid: same solid fraction (the exchange kernel is
                    gated on ``solid > 0``, _step_sources.py:2125, so the
                    solid MUST stay non-zero for LTNE to be active at all)
                    but zero drag coefficient -> Hagen-Poiseuille parabola.
                    beta = eps*mu_lu*coefDarcy (_flow.py:1278) vanishes with
                    coefDarcy, so the solid fraction is hydrodynamically
                    inert in this lane; the measured profile below is the
                    proof of that.

    The two production-pinned drag switches are ON in both lanes (see
    scripts/experiments/ax_darcy_pipe_profile_verify.py): dragSeedCompensation
    makes the drag act on the derived physical velocity, wallMassProjection
    preserves the wall no-flux closure under drag.
    """
    s = LBM2DAxialSolver(
        Lx=float(nr - 1) * dx, Ly=float(nz) * dx, nz=nz, dx=dx, dt=dt,
        isPoro=True, isThermal=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = NU_LU
    s.tol = 1e-12
    s.rho.fill(1.0); s.v.fill(0.0); s.v_raw.fill(0.0); s.drho.fill(0.0)
    s.solid.fill(1.0 - eps)
    s.coefDarcy.fill((dc_phys * dx ** 2) if drag else 0.0)
    s.coefForchheimer.fill(0.0)
    s.rhos.fill(rhos)
    s.set_drag_seed_compensation(True)
    s.set_wall_mass_projection(True)
    s.ext_f[None] = ti.Vector([0.0, accel, 0.0])
    s.set_fluid_thermal_diff(af)
    s.set_solid_thermal_diff(as_)
    s.set_fluid_capacity(cp_f)
    s.set_solid_capacity(cp_s)
    for f in range(4):
        s.set_TF_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
        s.set_TS_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
    s.flow.init_flow_strict()
    return s


def _arm(s, h):
    s.TS_exchangeSurface.fill(1.0)
    s.TS_exchangeCoef.fill(float(h))


def _flow_stats(s):
    """Area-weighted mean axial velocity, plug deviation, and the raw profile."""
    vz = s.v_raw.to_numpy()[:, :, 1]
    r = np.array([s.r_field[i] for i in range(s.nr)])
    row = vz.mean(axis=1)
    ubar = float(np.sum(row * r) / np.sum(r))
    spread = float((row.max() - row.min()) / max(abs(ubar), 1e-30))
    return ubar, spread, row, r


# ---------------------------------------------------------------------------
# B1 / B1L -- uniform two-temperature relaxation while the bed is flowing
# ---------------------------------------------------------------------------


def _run_uniform(nr, nz, dx, dt, af, as_, cp_f, cp_s, rhos, dc_phys, eps, accel,
                 drag, h, tf0, ts0, steps, settle):
    s = _build(nr, nz, dx, dt, af, as_, cp_f, cp_s, rhos, dc_phys, eps, accel,
               drag=drag)
    _arm(s, h)
    for _ in range(settle):
        s.step()
    ubar, spread, row, r = _flow_stats(s)

    out: Dict = {
        "h": h, "lane": "porous" if drag else "laminar",
        "ubar": ubar, "plug_spread": spread, "Courant": ubar * dt / dx,
        "vz_profile": row.tolist(), "r_field": r.tolist(),
    }

    if not drag:
        # Analytic Hagen-Poiseuille.  The solver REPORTS the porosity-scaled
        # (superficial) velocity: with isPoro=True the measured profile is
        # eps * G(R^2-r^2)/(4 nu), measured here as 0.602/0.605 of the plain
        # parabola against eps = 0.6.  So the reference carries the eps factor
        # explicitly and the residual is the pure shape/discretisation error.
        # (The interstitial-vs-superficial basis of the TF advection is a
        # separate, already-registered open item; every reference below uses
        # the solver's OWN reported velocity, so it is self-consistent.)
        R = float(nr)                    # lattice radius (outer face of the last cell)
        R_phys = nr * dx                 # same radius in metres, for the shape
        u_max_th = eps * accel * R * R / (4.0 * NU_LU)
        ubar_th = eps * accel * R * R / (8.0 * NU_LU)
        para = u_max_th * (1.0 - (r / R_phys) ** 2)
        out["poiseuille"] = {
            "nu_lu": NU_LU, "R_lu": R, "accel_LU": accel, "eps": eps,
            "u_max_theory": u_max_th, "u_max_meas": float(row.max()),
            "ubar_theory": ubar_th, "ubar_meas": ubar,
            "u_max_rel_err": float(abs(row.max() - u_max_th) / u_max_th),
            "ubar_rel_err": float(abs(ubar - ubar_th) / ubar_th),
            "porosity_scale_meas": float(ubar / (accel * R * R / (8.0 * NU_LU))),
            "profile_rms_rel_err": float(np.sqrt(np.mean((row - para) ** 2))
                                         / max(ubar_th, 1e-30)),
            "profile": para.tolist(),
        }

    s.TF_S.from_numpy(np.full((nr, nz), _to_norm(tf0), dtype=np.float32))
    s.TS_S.from_numpy(np.full((nr, nz), _to_norm(ts0), dtype=np.float32))
    s.scalar.init_scalar_g_from_S()

    cf, cs = cp_f * 1.0, cp_s * rhos
    times, tf_h, ts_h, dt_h = [], [], [], []
    for i in range(steps):
        times.append(i * dt)
        tf = float(np.mean(_to_phys(s.TF_S.to_numpy())))
        ts = float(np.mean(_to_phys(s.TS_S.to_numpy())))
        tf_h.append(tf); ts_h.append(ts); dt_h.append(tf - ts)
        s.step()
    tf = float(np.mean(_to_phys(s.TF_S.to_numpy())))
    ts = float(np.mean(_to_phys(s.TS_S.to_numpy())))
    times.append(steps * dt); tf_h.append(tf); ts_h.append(ts); dt_h.append(tf - ts)

    times = np.array(times)
    tf_num = np.array(tf_h)
    dt_arr = np.array(dt_h)
    lam = exchange_rate(h, cf, cs)
    scale = max(abs(tf0 - ts0), 1e-12)

    # step-ratio criterion (immune to phase and fit resolution)
    expected = math.exp(-lam * dt)
    ratios = [dt_arr[i + 1] / dt_arr[i] for i in range(1, len(dt_arr) - 1)
              if abs(dt_arr[i]) > 1e-2 * abs(tf0 - ts0)]
    ratio_err = (float(np.max(np.abs(np.array(ratios) - expected)) / expected)
                 if ratios else float("nan"))
    first = float(dt_arr[1] / dt_arr[0]) if len(dt_arr) > 1 else float("nan")

    # trajectory residual, best of the two time alignments
    from ltne_pure_diffusion_oracle import lumped_solution
    ta, _ = lumped_solution(h, cf, cs, tf0, ts0, times)
    tb, _ = lumped_solution(h, cf, cs, tf0, ts0, np.maximum(times - dt, 0.0))
    ea = float(np.max(np.abs(tf_num - ta)) / scale)
    eb = float(np.max(np.abs(tf_num - tb)) / scale)
    out.update({
        "lambda_theory": lam, "a_step": lam * dt,
        "step_ratio_err": ratio_err, "first_step_ratio": first,
        "max_rel_err_TF": min(ea, eb),
        "alignment": "A" if ea <= eb else "B",
        "times": times.tolist(), "tf_num": tf_num.tolist(),
        "dT_num": dt_arr.tolist(),
    })
    return out


# ---------------------------------------------------------------------------
# B2 -- the equilibrium wave travels at Cf*ubar/(Cf + Cs)
# ---------------------------------------------------------------------------


def _run_wave(nr, nz, dx, dt, af, as_, cp_f, cp_s, rhos, dc_phys, eps, accel,
              h, amp, t_mean, steps, settle):
    s = _build(nr, nz, dx, dt, af, as_, cp_f, cp_s, rhos, dc_phys, eps, accel)
    _arm(s, h)
    for _ in range(settle):
        s.step()
    ubar, spread, row, r = _flow_stats(s)

    z = (np.arange(nz) + 0.5) * dx
    k = 2.0 * math.pi / (nz * dx)
    cf, cs = cp_f * 1.0, cp_s * rhos
    cos = np.cos(k * z)
    sin = np.sin(k * z)
    # Te carries the cosine; D starts at zero (Ts = Tf)
    tf0 = np.broadcast_to(t_mean + amp * cos, (nr, nz))
    s.TF_S.from_numpy(_to_norm(tf0).astype(np.float32))
    s.TS_S.from_numpy(_to_norm(tf0).astype(np.float32))
    s.scalar.init_scalar_g_from_S()

    times, te_amp, te_phase, dT_max = [], [], [], []
    for i in range(steps):
        s.step()
        if i % 10 == 0 or i == steps - 1:
            times.append((i + 1) * dt)
            tf = _to_phys(s.TF_S.to_numpy())
            ts = _to_phys(s.TS_S.to_numpy())
            te = (cf * tf + cs * ts) / (cf + cs) - t_mean
            te_amp.append(float(np.sum(te * cos[None, :]) / np.sum(cos ** 2) / nr))
            te_phase.append(float(np.sum(te * sin[None, :]) / np.sum(sin ** 2) / nr))
            dT_max.append(float(np.max(np.abs(tf - ts))))
    times = np.array(times)
    te_amp = np.array(te_amp)
    te_phase = np.array(te_phase)
    # the MODE MAGNITUDE is the envelope; the raw cos/sin coefficients each
    # cross zero when the phase passes pi/2 (the wave only moves ~0.28 of the
    # domain, so the phase sweeps ~1.3 rad and the cosine coefficient does go
    # negative near the end of the window -- fitting log of it is meaningless)
    mag = np.hypot(te_amp, te_phase)
    ph = np.unwrap(np.arctan2(te_phase, te_amp))
    vel_fit = float(np.polyfit(times, ph, 1)[0]) / k
    u_e = cf * ubar / (cf + cs)
    ae = (cf * af + cs * as_) / (cf + cs)          # locked-limit composite alpha
    u_e_exact, alpha_exact = eq_mode_eigen(k * ubar, af, as_, h, cf, cs, k)
    # amplitude decay fit over the well-sampled tail (D transient excluded)
    tail = mag > 0.05 * mag[0]
    if tail.sum() >= 5:
        slope = float(np.polyfit(times[tail], np.log(mag[tail]), 1)[0])
    else:
        slope = float("nan")
    alpha_fit = -slope / (k * k)
    lam = exchange_rate(h, cf, cs)
    return {
        "h": h, "ubar": ubar, "plug_spread": spread, "Courant": ubar * dt / dx,
        "u_e_theory": u_e, "u_e_fit": vel_fit,
        "u_e_rel_err": float(abs(vel_fit - u_e) / max(abs(u_e), 1e-30)),
        "u_e_exact": u_e_exact,
        "u_e_rel_err_exact": float(abs(vel_fit - u_e_exact) / max(abs(u_e_exact), 1e-30)),
        "alpha_e_theory": ae, "alpha_exact": alpha_exact, "alpha_fit": alpha_fit,
        "alpha_rel_err": float(abs(alpha_fit - ae) / max(ae, 1e-30)),
        "alpha_rel_err_exact": float(abs(alpha_fit - alpha_exact)
                                     / max(alpha_exact, 1e-30)),
        "retardation": 1.0 / (1.0 + cs / cf), "Cs_over_Cf": cs / cf, "k": k,
        "a_step": lam * dt,
        "lock_ratio": float(lam * dt / max(ubar * dt / dx, 1e-30)),
        "axial_conduction_survival_gas": float(np.exp(-af * k * k * times[-1])),
        "axial_conduction_survival_composite": float(np.exp(-ae * k * k * times[-1])),
        "max_abs_dT_gas_solid": max(dT_max),
        "times": times.tolist(), "te_amp": te_amp.tolist(),
        "te_phase": te_phase.tolist(), "te_mag": mag.tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="LTNE ax + flow oracle")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    nr, nz = 16, 32
    dx, dt = 1e-3, 1e-3
    af, as_ = 2.0e-5, 5.0e-6
    cp_f, cp_s = 1000.0, 1500.0
    eps = 0.6
    dc_phys = 1.0e7          # the validated plug lane (see ax_darcy_pipe_profile_verify)
    accel_porous = 0.1       # LU body force; ~Co 0.05, well below the 0.3 LU cap
    accel_lam = 3.0e-4       # Poiseuille: u_max = G R^2/(4 nu) = 0.096 LU (< 0.3 cap)
    settle = 3000
    t_mean = 600.0

    print(f"grid {nr}x{nz}  R={nr*dx} m  L={nz*dx} m  Dc={dc_phys:g} m^-2  "
          f"eps={eps}  nu_lu={NU_LU}")
    print(f"D_lu fluid={af*dt/dx**2:.4f} solid={as_*dt/dx**2:.4f}")

    results: Dict = {
        "setup": {
            "nr": nr, "nz": nz, "dx": dx, "dt": dt, "af": af, "as": as_,
            "cp_f": cp_f, "cp_s": cp_s, "eps": eps, "Dc_phys": dc_phys,
            "nu_lu": NU_LU, "accel_LU_porous": accel_porous,
            "accel_LU_laminar": accel_lam, "flow_settle": settle,
            "t_mean": t_mean, "T_REF": T_REF, "T_SCALE": T_SCALE,
            "note": "dragSeedCompensation + wallMassProjection ON (production-pinned)",
        },
        "b1_uniform_porous": [],
        "b1l_uniform_laminar": [],
        "b2_equilibrium_wave": [],
    }

    # --- B1: production capacity ratio, porous plug flow --------------------
    rhos_prod = 630.0
    cf, cs = cp_f * 1.0, cp_s * rhos_prod
    print(f"\n=== B1  uniform LTNE relaxation under porous plug flow "
          f"(Cs/Cf = {cs/cf:.0f}) ===")
    for h in ([1.0e3, 1.0e4, 1.0e5, 1.0e6] if not args.quick else [1.0e6]):
        row = _run_uniform(nr, nz, dx, dt, af, as_, cp_f, cp_s, rhos_prod,
                           dc_phys, eps, accel_porous, True, h, 800.0, 400.0,
                           3000, settle)
        results["b1_uniform_porous"].append(row)
        print(f"  h={h:>9.1e}  a_step={row['a_step']:.3e}  "
              f"step_ratio_err={row['step_ratio_err']:.3e}  "
              f"resid={row['max_rel_err_TF']:.3e} ({row['alignment']})  "
              f"ubar={row['ubar']:.4e} (Co={row['Courant']:.3f})  "
              f"plug_spread={row['plug_spread']:.2%}  step0={row['first_step_ratio']:.8f}")

    # --- B1L: same proposition under laminar Poiseuille flow ----------------
    print(f"\n=== B1L uniform LTNE relaxation under laminar Poiseuille flow "
          f"(Cs/Cf = {cs/cf:.0f}) ===")
    for h in ([1.0e3, 1.0e6] if not args.quick else [1.0e6]):
        row = _run_uniform(nr, nz, dx, dt, af, as_, cp_f, cp_s, rhos_prod,
                           dc_phys, eps, accel_lam, False, h, 800.0, 400.0,
                           3000, settle)
        results["b1l_uniform_laminar"].append(row)
        p = row["poiseuille"]
        print(f"  h={h:>9.1e}  a_step={row['a_step']:.3e}  "
              f"step_ratio_err={row['step_ratio_err']:.3e}  "
              f"resid={row['max_rel_err_TF']:.3e} ({row['alignment']})  "
              f"ubar={row['ubar']:.4e} (Co={row['Courant']:.3f})  "
              f"profile_spread={row['plug_spread']:.2%}")
        print(f"        Poiseuille: u_max {p['u_max_meas']:.4f} vs "
              f"{p['u_max_theory']:.4f} ({p['u_max_rel_err']:.2%})  "
              f"ubar {p['ubar_meas']:.4f} vs {p['ubar_theory']:.4f} "
              f"({p['ubar_rel_err']:.2%})  profile_rms={p['profile_rms_rel_err']:.2%}")

    # --- B2: reduced capacity ratio (stated as a numerical-oracle choice) ----
    rhos_oracle = cp_f * 10.0 / cp_s          # Cs/Cf = 10
    cf2, cs2 = cp_f * 1.0, cp_s * rhos_oracle
    print(f"\n=== B2  equilibrium wave under porous plug flow "
          f"(Cs/Cf = {cs2/cf2:.0f}, reduced on purpose) ===")
    for h in ([0.0, 1.0e3, 1.0e4, 1.0e5, 1.0e6] if not args.quick else [1.0e6]):
        row = _run_wave(nr, nz, dx, dt, af, as_, cp_f, cp_s, rhos_oracle,
                        dc_phys, eps, accel_porous, h, 200.0, t_mean, 2000, settle)
        results["b2_equilibrium_wave"].append(row)
        print(f"  h={h:>9.1e}  lock={row['lock_ratio']:8.2f}  "
              f"ubar={row['ubar']:.4e}  u_e={row['u_e_theory']:.4e}  "
              f"u_e_fit={row['u_e_fit']:.4e}  rel_err={row['u_e_rel_err']:.3e}  "
              f"ae={row['alpha_e_theory']:.3e}  ae_fit={row['alpha_fit']:.3e} "
              f"({row['alpha_rel_err']:.1%})")

    out_dir = args.out_dir or os.path.join(
        ROOT, "tests", "docs", "experiments", "figs", "ltne_ax")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "ltne_ax_flow.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
