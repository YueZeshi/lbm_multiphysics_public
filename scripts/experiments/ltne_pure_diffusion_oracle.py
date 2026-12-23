r"""LTNE (local thermal non-equilibrium) pure-diffusion oracle.

WHAT THIS IS
    A closed-form reference for the *coupled two-temperature* (gas T_f /
    solid T_s) pure-diffusion system, and a runner that scores the solver
    against it:

        C_f dT_f/dt = k_f_eff * lap(T_f) + h*(T_s - T_f)
        C_s dT_s/dt = k_s_eff * lap(T_s) - h*(T_s - T_f)

    with C_f/C_s the *volumetric* heat capacities used by the kernel
    (c_f = cp_f*rho, c_s = cp_s*rhos) and h = exchangeCoef*exchangeSurface
    [W/(m^3*K)].

    On a periodic domain a single Fourier mode k turns the PDE into a 2x2
    linear ODE -- no discretisation anywhere:

        d/dt [a_f; a_s] = M [a_f; a_s]
        M = [[-af*k^2 - h/Cf,        h/Cf     ],
             [       h/Cs   , -as*k^2 - h/Cs  ]]

    exp(M t) is evaluated analytically (2x2, trace/determinant form), so the
    reference has no time-stepping error of its own.  That is the whole point:
    the only error left in the comparison is the solver's own space/time
    discretisation.

WHY IT MATTERS (the gap it closes)
    tests/conduction_oracle.py holds *single-phase* series only (slab, sphere,
    cylinder).  The gas-solid exchange line has a 0-D stability test
    (tests/core/test_f08_exchange_stability.py) and coefficient-sweep
    experiments, but nothing scores exchange *coupled to diffusion* against a
    closed form.  LTNE is exactly the regime this project runs in (Park bed
    legs), so it was the largest untested operator pair.

TWO SCORES, DELIBERATELY SEPARATED
    L1 (0-D, no gradient): the kernel integrates the stiff exchange with the
       analytic factor q = dT*h*dt*(1-exp(-a))/a, a = dt*h*(1/Cf + 1/Cs).
       For a linear problem that is an exact exponential integrator, so the
       numerical dT must track exp(-lambda*t) to round-off -- *including*
       stiff rungs a >> 1 where explicit q = h*dT*dt would blow up.  This is a
       zero-tolerance check on the exchange operator itself.

    L2 (single mode, gradient on): the solver does diffusion first, then
       exchange, every step (step_ab_scalar_sources -> step_ab_macro_scalar).
       What remains against the continuum is (i) D2Q5's O(dx^2) space error on
       the mode and (ii) the O(dt) splitting error.  Both must shrink with
       refinement, so L2 is run on a dx ladder and the trend is the verdict.

    L3 energy: periodic diffusion and the exchange line are both conservative
       (the same q is booked +/- on the two sides), so total sensible heat
       must be flat to round-off.  A drift here invalidates L1/L2.

RUN
    OMP_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \
        .venv/Scripts/python.exe scripts/experiments/ltne_pure_diffusion_oracle.py

    --formats 2d / --mode-grid 48 / --quick for a smoke pass.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import taichi as ti

# Taichi must be initialised before any solver field is allocated (the repo's
# pytest conftest does this for tests; a standalone script must do it itself).
ti.init(arch=ti.cpu)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

# ----------------------------------------------------------------------------
# Reference solution
# ----------------------------------------------------------------------------


def mode_matrix(af: float, as_: float, h: float, cf: float, cs: float, k: float):
    """2x2 generator of the coupled mode amplitudes (continuum, exact)."""
    k2 = k * k
    return np.array(
        [
            [-af * k2 - h / cf, h / cf],
            [h / cs, -as_ * k2 - h / cs],
        ],
        dtype=float,
    )


def expm2(m: np.ndarray, t: float) -> np.ndarray:
    """Analytic matrix exponential of a real 2x2 (handles complex roots)."""
    tr = m[0, 0] + m[1, 1]
    det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
    half = 0.5 * tr
    disc = complex(half * half - det)
    root = np.sqrt(disc)
    e = complex(math.exp(half * t))
    # cosh(root t) and sinh(root t)/root are entire in root^2 -> safe at root->0
    rt = root * t
    cosh_rt = np.cosh(rt)
    if abs(rt) > 1e-12:
        sinh_over = np.sinh(rt) / root
    else:
        sinh_over = complex(t)  # limit sinh(z)/z -> 1, times t
    ident = np.eye(2, dtype=complex)
    mshift = m.astype(complex) - half * ident
    return (e * (cosh_rt * ident + sinh_over * mshift)).real


def mode_solution(
    af: float,
    as_: float,
    h: float,
    cf: float,
    cs: float,
    k: float,
    a0: Tuple[float, float],
    times: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (a_f(t), a_s(t)) for the mode, closed form."""
    m = mode_matrix(af, as_, h, cf, cs, k)
    v0 = np.array(a0, dtype=float)
    out_f = np.empty_like(times, dtype=float)
    out_s = np.empty_like(times, dtype=float)
    for i, t in enumerate(times):
        v = expm2(m, float(t)) @ v0
        out_f[i] = v[0]
        out_s[i] = v[1]
    return out_f, out_s


def exchange_rate(h: float, cf: float, cs: float) -> float:
    """0-D relaxation rate lambda = h*(1/Cf + 1/Cs) [1/s]."""
    return h * (1.0 / cf + 1.0 / cs)


def lumped_solution(
    h: float, cf: float, cs: float, tf0: float, ts0: float, times: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """0-D two-temperature relaxation (no gradient), closed form."""
    lam = exchange_rate(h, cf, cs)
    t_star = (cf * tf0 + cs * ts0) / (cf + cs)
    d0 = tf0 - ts0
    decay = np.exp(-lam * times)
    tf = t_star + (cs / (cf + cs)) * d0 * decay
    ts = t_star - (cf / (cf + cs)) * d0 * decay
    return tf, ts


# ----------------------------------------------------------------------------
# Solver runners
# ----------------------------------------------------------------------------

T_REF, T_SCALE = 300.0, 1000.0


def _build_2d(nx: int, ny: int, dx: float, dt: float):
    from LBM.LBM2D import LBM2DSolver

    s = LBM2DSolver(
        X=nx * dx,
        Y=ny * dx,
        Z=dx,
        dx=dx,
        dt=dt,
        name="ltne2d",
        isThermal=True,
        isChemical=False,
        isPoro=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    return s


def _prime(s, af: float, as_: float, cp_f: float, cp_s: float, rhos: float, h: float):
    """Fill the uniform porous state and arm the exchange."""
    s.set_fluid_thermal_diff(af)
    s.set_solid_thermal_diff(as_)
    s.set_fluid_capacity(cp_f)
    s.set_solid_capacity(cp_s)
    s.init_simulation()
    s.solid.fill(0.4)
    s.rhos.fill(rhos)
    s.rho.fill(1.0)
    # h_total = exchangeCoef * exchangeSurface; keep surface = 1 so the
    # coefficient *is* the volumetric h in W/(m^3 K).
    s.TS.exchangeSurface.fill(1.0)
    s.TS.exchangeCoef.fill(h)
    phys = getattr(s, "physical_value", None)
    return phys


def _to_phys(s_arr: np.ndarray) -> np.ndarray:
    return T_REF + s_arr * T_SCALE


def _run_0d(
    fmt: str, nx: int, ny: int, dx: float, dt: float,
    af: float, as_: float, cp_f: float, cp_s: float, rhos: float,
    h: float, tf0: float, ts0: float, steps: int, sample_every: int,
) -> Dict:
    """Uniform initial field -> pure exchange, no gradient anywhere."""
    s = _build_2d(nx, ny, dx, dt)
    _prime(s, af, as_, cp_f, cp_s, rhos, h)
    tf_val = (tf0 - T_REF) / T_SCALE
    ts_val = (ts0 - T_REF) / T_SCALE
    tf_np = np.full(s.TF.S.shape, tf_val, dtype=np.float32)
    ts_np = np.full(s.TS.S.shape, ts_val, dtype=np.float32)
    s.TF.S.from_numpy(tf_np)
    s.TS.S.from_numpy(ts_np)
    s.init_kernel()

    times, tf_hist, ts_hist, dt_hist = [], [], [], []
    for i in range(steps):
        if i % sample_every == 0:
            # Sampled BEFORE the step: after n executed steps the state is at
            # t = n*dt.  Sampling after step() and calling it (i+1)*dt assumes
            # the source lands in the same step; if the booked dS is applied on
            # the NEXT collision instead, that off-by-one shows up as an error
            # equal to one step of advance (a_step * dT).  Both alignments are
            # scored so the observation, not the guess, decides.
            times.append(i * dt)
            tf_v = float(np.mean(_to_phys(s.TF.S.to_numpy()[..., 0])))
            ts_v = float(np.mean(_to_phys(s.TS.S.to_numpy()[..., 0])))
            tf_hist.append(tf_v)
            ts_hist.append(ts_v)
            dt_hist.append(tf_v - ts_v)
        s.step()
    times.append(steps * dt)
    tf_v = float(np.mean(_to_phys(s.TF.S.to_numpy()[..., 0])))
    ts_v = float(np.mean(_to_phys(s.TS.S.to_numpy()[..., 0])))
    tf_hist.append(tf_v)
    ts_hist.append(ts_v)
    dt_hist.append(tf_v - ts_v)

    times = np.array(times)
    tf_num = np.array(tf_hist)
    ts_num = np.array(ts_hist)
    scale = max(abs(tf0 - ts0), 1e-12)
    cf, cs = cp_f * 1.0, cp_s * rhos

    # alignment A: state after n steps == t = n*dt (times as recorded)
    tf_a, ts_a = lumped_solution(h, cf, cs, tf0, ts0, times)
    err_a = (float(np.max(np.abs(tf_num - tf_a)) / scale),
             float(np.max(np.abs(ts_num - ts_a)) / scale))
    # alignment B: sources land one step late -> state after n steps == t=(n-1)dt
    tf_b, ts_b = lumped_solution(h, cf, cs, tf0, ts0, np.maximum(times - dt, 0.0))
    err_b = (float(np.max(np.abs(tf_num - tf_b)) / scale),
             float(np.max(np.abs(ts_num - ts_b)) / scale))

    best = "A" if max(err_a) <= max(err_b) else "B"

    # Rate fit -- the phase (which step the source lands in) is a separate
    # question from the rate.  ln|dT| is linear in t with slope -lambda for an
    # exact exponential integrator, so the fitted slope is the zero-tolerance
    # number; fit only where dT is still well above float noise.
    dt_arr = np.array(dt_hist)

    # Hardest available check: the exchange line integrates dT over the step
    # analytically, so EACH step must multiply dT by exactly exp(-a), at any
    # stiffness (a > 2 is where explicit q = h*dT*dt diverges).  This is free
    # of both the one-step phase offset and of any fitting resolution limit.
    expected = math.exp(-h * dt * (1.0 / cf + 1.0 / cs))
    # Step 0 -> 1 carries no exchange: the first step() is a start-up transient
    # (measured ratio ~1.0 to 1e-7 on every rung).  That is the same one-step
    # phase offset the A/B alignment scan reports.  Steady-state steps are the
    # ones the integrator claim is about, so step 0 is excluded -- and reported
    # separately rather than hidden.
    ratios = []
    for i in range(1, len(dt_arr) - 1):
        if abs(dt_arr[i]) > 1e-2 * abs(tf0 - ts0):
            ratios.append(dt_arr[i + 1] / dt_arr[i])
    ratio_err = float("nan")
    if ratios:
        ratio_err = float(np.max(np.abs(np.array(ratios) - expected)) / expected)
    first_step_ratio = float("nan")
    if len(dt_arr) > 1 and abs(dt_arr[0]) > 1e-12:
        first_step_ratio = float(dt_arr[1] / dt_arr[0])

    lam = exchange_rate(h, cf, cs)
    mask = dt_arr > 1e-3 * abs(tf0 - ts0)
    lam_fit = float("nan")
    rate_err = float("nan")
    if mask.sum() >= 5:
        slope = np.polyfit(times[mask], np.log(np.abs(dt_arr[mask])), 1)[0]
        lam_fit = -float(slope)
        rate_err = (lam_fit - lam) / lam

    return {
        "h": h,
        "lambda_fit": lam_fit,
        "rate_rel_err": rate_err,
        "step_ratio": expected,
        "step_ratio_err": ratio_err,
        "first_step_ratio": first_step_ratio,
        "times": times.tolist(),
        "dT_num": dt_arr.tolist(),
        "dT_ana": (np.abs(tf0 - ts0) * np.exp(-lam * times)).tolist(),
        "a_step": h * dt * (1.0 / cf + 1.0 / cs),
        "lambda": exchange_rate(h, cf, cs),
        "max_rel_err_TF": err_a[0] if best == "A" else err_b[0],
        "max_rel_err_TS": err_a[1] if best == "A" else err_b[1],
        "max_rel_err_TF_alignA": err_a[0],
        "max_rel_err_TS_alignA": err_a[1],
        "max_rel_err_TF_alignB": err_b[0],
        "max_rel_err_TS_alignB": err_b[1],
        "alignment": best,
        "n_samples": len(times),
    }


def _run_mode(
    fmt: str, nx: int, ny: int, dx: float, dt: float,
    af: float, as_: float, cp_f: float, cp_s: float, rhos: float,
    h: float, amp_f: float, amp_s: float, t_mean: float,
    steps: int, sample_every: int, mode_n: int = 1,
) -> Dict:
    """Single Fourier mode -> coupled diffusion + exchange."""
    s = _build_2d(nx, ny, dx, dt)
    _prime(s, af, as_, cp_f, cp_s, rhos, h)

    xs = np.arange(nx) * dx
    length = nx * dx
    k = 2.0 * math.pi * mode_n / length
    cos = np.cos(k * xs)[:, None]  # (nx, 1) broadcast over y

    tf_phys = (t_mean + amp_f * cos) * np.ones((1, ny))
    ts_phys = (t_mean + amp_s * cos) * np.ones((1, ny))
    s.TF.S.from_numpy((((tf_phys - T_REF) / T_SCALE).astype(np.float32))[..., None])
    s.TS.S.from_numpy((((ts_phys - T_REF) / T_SCALE).astype(np.float32))[..., None])
    s.init_kernel()

    cf = cp_f * 1.0
    cs = cp_s * rhos
    times, af_hist, as_hist, energy = [], [], [], []
    denom = float(np.sum(cos[:, 0] ** 2)) * ny
    e0 = None
    for i in range(steps):
        s.step()
        if i % sample_every == 0 or i == steps - 1:
            tf = _to_phys(s.TF.S.to_numpy()[..., 0])
            ts = _to_phys(s.TS.S.to_numpy()[..., 0])
            times.append((i + 1) * dt)
            af_hist.append(float(np.sum((tf - t_mean) * cos) / denom))
            as_hist.append(float(np.sum((ts - t_mean) * cos) / denom))
            e = float(np.sum(cf * tf + cs * ts))
            energy.append(e)
            if e0 is None:
                e0 = e

    times = np.array(times)
    ana_f, ana_s = mode_solution(af, as_, h, cf, cs, k, (amp_f, amp_s), times)
    num_f = np.array(af_hist)
    num_s = np.array(as_hist)
    scale = max(abs(amp_f), abs(amp_s), 1e-12)
    rms_f = float(np.sqrt(np.mean((num_f - ana_f) ** 2)) / scale)
    rms_s = float(np.sqrt(np.mean((num_s - ana_s) ** 2)) / scale)
    # The solid mode amplitude is NOT the gas one: with Cs/Cf ~ 1e3 a gas mode
    # of 200 K only drives a ~0.09 K solid mode.  Normalising that by the GAS
    # amplitude hides it; normalising by the solid's OWN amplitude exposes it.
    # Both are kept -- and the solid's own scale is the one to read.
    amp_s_own = float(np.max(np.abs(ana_s)))
    rms_s_own = float(np.sqrt(np.mean((num_s - ana_s) ** 2)) / max(amp_s_own, 1e-30))
    energy = np.array(energy)
    drift = float(np.max(np.abs(energy - e0)) / max(abs(e0), 1e-30))
    return {
        "h": h,
        "k": k,
        "dx": dx,
        "dt": dt,
        "amp_f": amp_f,
        "amp_s": amp_s,
        "rms_rel_TF": rms_f,
        "rms_rel_TS": rms_s,
        "rms_TS_own": rms_s_own,
        "max_ana_s": amp_s_own,
        "max_ana_f": float(np.max(np.abs(ana_f))),
        "energy_drift": drift,
        "times": times.tolist(),
        "num_f": num_f.tolist(),
        "num_s": num_s.tolist(),
        "ana_f": ana_f.tolist(),
        "ana_s": ana_s.tolist(),
    }


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="LTNE pure-diffusion oracle")
    ap.add_argument("--formats", default="2d")
    ap.add_argument("--mode-grid", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="shorter runs, fewer rungs")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    # --- physical setup -----------------------------------------------------
    dx = 1e-3
    dt = 2e-3
    af = 2.0e-5          # gas thermal diffusivity [m^2/s]
    as_ = 5.0e-6         # solid thermal diffusivity [m^2/s]
    cp_f, cp_s, rhos = 1000.0, 1500.0, 630.0
    cf, cs = cp_f * 1.0, cp_s * rhos

    # D_lu = alpha*dt/dx^2 must clear the D2Q5 reachable floor (4.2735e-3);
    # below it omega is clamped and AB+BGK grows a checkerboard mode
    # (2d_thermal_slab_validator_regression_).
    d_lu_f = af * dt / dx**2
    d_lu_s = as_ * dt / dx**2
    print(f"D_lu fluid={d_lu_f:.4f} solid={d_lu_s:.4f} (floor 0.0042735)")

    nx = ny = args.mode_grid
    length = nx * dx
    k1 = 2.0 * math.pi / length
    lam_diff = af * k1**2
    print(f"mode k={k1:.2f} 1/m, gas diffusion rate={lam_diff:.4f} 1/s")

    # h rungs: lambda_ex = h*(1/Cf+1/Cs) spans 0.3x .. 300x the diffusion rate
    h_rungs = [0.0, 300.0, 1.0e3, 3.0e3, 1.0e4, 1.0e5] if not args.quick else [0.0, 1.0e3, 1.0e4]
    steps = 1500 if not args.quick else 600
    every = 10

    results: Dict = {
        "setup": {
            "dx": dx, "dt": dt, "af": af, "as": as_, "cp_f": cp_f, "cp_s": cp_s,
            "rhos": rhos, "Cf": cf, "Cs": cs, "nx": nx, "ny": ny,
            "D_lu_fluid": d_lu_f, "D_lu_solid": d_lu_s, "steps": steps,
            "Cs_over_Cf": cs / cf, "t_mean": 600.0,
        },
        "l1_lumped": [],
        "l2_mode": [],
        "l3_energy": [],
    }

    # --- L1: 0-D exchange relaxation (stiff rungs included) ------------------
    print("\n=== L1  0-D exchange relaxation (no gradient) ===")
    tf0, ts0 = 800.0, 400.0
    for h in [1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6]:
        # Stiff rungs relax in a handful of steps: sample every step and cap
        # the run at ~8 relaxation times, otherwise ln|dT| has too few points
        # above float noise to fit a rate at all (that was the NaN on a=2).
        lam_h = exchange_rate(h, cf, cs)
        n_steps = int(min(400, max(40, 8.0 / max(lam_h * dt, 1e-12))))
        r = _run_0d("2d", 8, 8, dx, dt, af, as_, cp_f, cp_s, rhos, h,
                    tf0, ts0, steps=n_steps, sample_every=1)
        results["l1_lumped"].append(r)
        print(f"  h={h:>9.1e}  a_step={r['a_step']:.3e}  "
              f"step_ratio_err={r['step_ratio_err']:.3e}  "
              f"rate_err={r['rate_rel_err']:+.3e}  resid={r['max_rel_err_TF']:.3e}  "
              f"step0={r['first_step_ratio']:.8f}")

    # --- L2: single-mode coupled diffusion -----------------------------------
    # amp_s is set to a FULL amplitude, not zero.  With Cs/Cf ~ 1e3, a cold
    # solid (amp_s = 0) only ever develops a ~0.09 K mode on top of a 600 K
    # base, and float32 ULP at 600 K is 2.98e-5 K -- the solid signal is then
    # ~3000 ULP wide but moves ~7 ULP per step, so the accumulated rounding
    # bias dominates its error and the dx ladder goes NON-monotone (measured
    # 1.7e-3 -> 1.8e-3 -> 1.4e-2 K).  That is a property of the test design,
    # not of the scheme: with amp_s = 100 K the same ladder is monotone and
    # ~O(dx^2).  Both are reported below under "l2b_ladder*".
    print("\n=== L2  single-mode coupled diffusion + exchange ===")
    amp_f, amp_s, t_mean = 200.0, 100.0, 600.0
    for h in h_rungs:
        r = _run_mode("2d", nx, ny, dx, dt, af, as_, cp_f, cp_s, rhos, h,
                      amp_f, amp_s, t_mean, steps, every)
        results["l2_mode"].append(r)
        lam_ex = exchange_rate(h, cf, cs)
        print(f"  h={h:>9.1e}  lambda_ex={lam_ex:8.3f} 1/s  "
              f"rms_TF={r['rms_rel_TF']:.4e}  rms_TS_own={r['rms_TS_own']:.4e}  "
              f"dE/E={r['energy_drift']:.2e}")

    # --- L2b: dx ladder at fixed coupling (space convergence) ----------------
    # Run for BOTH solid amplitudes: the balanced one measures the scheme, the
    # cold-solid one measures the float32 floor.  Same grid, same h, same
    # physical window -- only the solid signal size differs.
    print("\n=== L2b dx ladder (h = 1e3, coupled regime) ===")
    for tag, amp_s_l in (("balanced", amp_s), ("cold_solid", 0.0)):
        ladder = []
        print(f"  -- solid initial amplitude {amp_s_l:g} K ({tag})")
        for grid in ([16, 32, 64] if not args.quick else [16, 32]):
            dx_l = length / grid  # keep the physical domain and the mode fixed
            # keep D_lu in band: dt scales with dx^2/D_lu -> hold D_lu constant
            dt_l = dt * (dx_l / dx) ** 2
            r = _run_mode("2d", grid, max(grid // 2, 8), dx_l, dt_l, af, as_,
                          cp_f, cp_s, rhos, 1.0e3, amp_f, amp_s_l, t_mean,
                          steps=max(300, int(4.0 / dt_l)), sample_every=5)
            ladder.append({"grid": grid, "dx": dx_l, "dt": dt_l,
                           "rms_TF": r["rms_rel_TF"], "rms_TS": r["rms_rel_TS"],
                           "rms_TS_own": r["rms_TS_own"],
                           "max_ana_s": r["max_ana_s"],
                           "energy_drift": r["energy_drift"]})
            print(f"     grid={grid:>3}  dx={dx_l:.5f}  dt={dt_l:.2e}  "
                  f"rms_TF={r['rms_rel_TF']:.4e}  "
                  f"rms_TS_own={r['rms_TS_own']:.4e}  "
                  f"(|ana_s|max={r['max_ana_s']:.4f} K)")
        results[f"l2b_ladder_{tag}"] = ladder
    # Quantization budget, so the cold-solid ladder is readable without re-deriving it
    ulp = float(np.spacing(np.float32((t_mean - T_REF) / T_SCALE)) * T_SCALE)
    results["quantization"] = {
        "note": "TS is stored as (T-T_REF)/T_SCALE in float32; one ULP at the "
                "600 K base is the resolution floor of the solid field.",
        "T_REF": T_REF, "T_SCALE": T_SCALE, "ulp_K_at_600K": ulp,
        "Cs": cs, "Cs_times_ulp_J_per_m3": cs * ulp,
        "Cs_over_Cf": cs / cf,
    }
    print(f"  float32 ULP at {t_mean:g} K = {ulp:.3e} K; "
          f"Cs*ULP = {cs * ulp:.1f} J/m^3 (Cs/Cf = {cs / cf:.0f})")

    # --- L2c: dt ladder at stiff coupling (time convergence) -----------------
    # Operator splitting (diffusion, then exchange, once per step) is first
    # order in dt*lambda.  At h = 1e5, lambda*dt = 0.2 -- if the 1.4e-2 RMS
    # seen above is splitting error and not a defect, halving dt must halve it.
    print("\n=== L2c dt ladder (h = 1e5, stiff coupling) ===")
    dt_ladder = []
    for dt_l in ([2.0e-3, 1.0e-3, 5.0e-4] if not args.quick else [2.0e-3, 1.0e-3]):
        r = _run_mode("2d", nx, ny, dx, dt_l, af, as_, cp_f, cp_s, rhos,
                      1.0e5, amp_f, amp_s, t_mean,
                      steps=int(3.0 / dt_l), sample_every=max(1, int(0.02 / dt_l)))
        lam_ex = exchange_rate(1.0e5, cf, cs)
        dt_ladder.append({"dt": dt_l, "lambda_dt": lam_ex * dt_l,
                          "rms_TF": r["rms_rel_TF"], "rms_TS": r["rms_rel_TS"],
                          "rms_TS_own": r["rms_TS_own"]})
        print(f"  dt={dt_l:.1e}  lambda*dt={lam_ex * dt_l:.3f}  "
              f"rms_TF={r['rms_rel_TF']:.4e}  rms_TS_own={r['rms_TS_own']:.4e}")
    results["l2c_dt_ladder"] = dt_ladder

    out_dir = args.out_dir or os.path.join(
        ROOT, "tests", "docs", "experiments", "figs", "ltne_pure_diffusion"
    )
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "ltne_pure_diffusion.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
