r"""LTNE benchmarks for the AXISYMMETRIC (ax) format against closed forms.

Companion to ``ltne_pure_diffusion_oracle.py`` (2D).  The 2D run validated the
exchange integrator and the Cartesian mode; this one asks the two questions the
2D run cannot reach:

    A1  does the ax EXCHANGE line reproduce the same closed-form relaxation?
        (ax has its own capacity conventions: Cf = cp_f*rho_LATTICE, and an
        optional pore-volume factor that is OFF by default.)
    A2  does the ax RADIAL operator reproduce the cylindrical Laplacian?
        Eigenfunctions are J0(lambda r) with dJ0/dr = 0 at r = R, i.e. lambda*R
        = first zero of J1 (3.8317...).  Reference = 2x2 exp(M t) with
        k^2 -> lambda^2.
    A3  does the ax AXIAL operator agree with the already-validated 2D line?
        Same single cosine mode, periodic z, radially uniform -> the ax run
        must reproduce the 2D numbers (cross-format parity).

The bent Bessel reference is CONTINUUM, so A2 converges as O(dx^2) rather than
matching to round-off; that is measured, not assumed.

Run:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \
    .venv/Scripts/python.exe scripts/experiments/ltne_ax_oracle.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, Tuple

import numpy as np
import taichi as ti

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (ROOT, os.path.join(ROOT, "src"), os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Importing the 2D oracle ALSO performs `ti.init(arch=ti.cpu)` (standalone
# scripts must), so it doubles as the Taichi bootstrap here -- do not add a
# second ti.init, Taichi refuses to re-initialise.
from ltne_pure_diffusion_oracle import (  # noqa: E402
    exchange_rate,
    expm2,
    lumped_solution,
    mode_solution,
)
from scipy.optimize import brentq  # noqa: E402
from scipy.special import j0, j1  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

# ---------------------------------------------------------------------------
# ax normalisation defaults (src/LBM/LBM_ax/_core.py:820-823)
# ---------------------------------------------------------------------------

T_REF, T_SCALE = 300.0, 2000.0

# First zero of J1 == first non-trivial Neumann eigenvalue of the radial
# Laplacian: d/dr J0(lambda*r) = -lambda*J1(lambda*r) vanishes at r = R.
# Pinned at runtime rather than hardcoded so it cannot drift.
J1_ROOT1 = float(brentq(j1, 3.0, 4.5))


def _to_phys(s_arr: np.ndarray) -> np.ndarray:
    return T_REF + s_arr * T_SCALE


def _to_norm(t_phys: np.ndarray) -> np.ndarray:
    return (t_phys - T_REF) / T_SCALE


# ---------------------------------------------------------------------------
# Solver construction
# ---------------------------------------------------------------------------


def _build_ax(
    nr: int,
    nz: int,
    dx: float,
    dt: float,
    af: float,
    as_: float,
    cp_f: float,
    cp_s: float,
    rhos: float,
):
    """Build a porous one-material ax pipe at rest.

    note: unlike the LU-scaled ``ax_darcy_range_oracle`` fixture (dx = dt = 1,
    where the two coincide), this script runs in SI, so the thermal setters
    take the PHYSICAL diffusivity alpha in m^2/s -- the solver converts
    internally (``_io._scalar_tau_omega``: ``D_lu = alpha*dt/dx^2``).  Same
    argument convention as LBM2D's ``set_fluid_thermal_diff``.
    """
    s = LBM2DAxialSolver(
        Lx=float(nr - 1) * dx,
        Ly=float(nz) * dx,
        nz=nz,
        dx=dx,
        dt=dt,
        isPoro=True,
        isThermal=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 0.2
    s.tol = 1e-12
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.drho.fill(0.0)
    s.solid.fill(0.4)          # pore gas is 60 % of the cell -> exchange is armed
    s.coefDarcy.fill(0.0)      # at rest: no spurious advection
    s.coefForchheimer.fill(0.0)
    s.rhos.fill(rhos)
    s.set_fluid_thermal_diff(af)
    s.set_solid_thermal_diff(as_)
    s.set_fluid_capacity(cp_f)
    s.set_solid_capacity(cp_s)
    # radial faces insulated (Neumann), z periodic -> no axial variation unless
    # the initial condition puts one there
    for f in range(4):
        s.set_TF_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
        s.set_TS_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
    s.flow.init_flow_strict()
    return s


def _arm_exchange(s, h: float) -> None:
    """h_sav = exchangeCoef * exchangeSurface; keep surface = 1 so the
    coefficient *is* the volumetric h in W/(m^3 K)."""
    s.TS_exchangeSurface.fill(1.0)
    s.TS_exchangeCoef.fill(float(h))


# ---------------------------------------------------------------------------
# A1 -- 0-D exchange in ax (no gradient anywhere)
# ---------------------------------------------------------------------------


def _run_0d(
    nr: int, nz: int, dx: float, dt: float,
    af: float, as_: float, cp_f: float, cp_s: float, rhos: float,
    h: float, tf0: float, ts0: float, steps: int,
) -> Dict:
    s = _build_ax(nr, nz, dx, dt, af, as_, cp_f, cp_s, rhos)
    _arm_exchange(s, h)
    s.TF_S.from_numpy(np.full((nr, nz), _to_norm(tf0), dtype=np.float32))
    s.TS_S.from_numpy(np.full((nr, nz), _to_norm(ts0), dtype=np.float32))
    s.scalar.init_scalar_g_from_S()

    times, tf_hist, ts_hist = [], [], []
    for i in range(steps):
        # sampled BEFORE the step -> after n steps the state is at t = n*dt
        times.append(i * dt)
        tf_hist.append(float(np.mean(_to_phys(s.TF_S.to_numpy()))))
        ts_hist.append(float(np.mean(_to_phys(s.TS_S.to_numpy()))))
        s.step()
    times.append(steps * dt)
    tf_hist.append(float(np.mean(_to_phys(s.TF_S.to_numpy()))))
    ts_hist.append(float(np.mean(_to_phys(s.TS_S.to_numpy()))))

    times = np.array(times)
    tf_num = np.array(tf_hist)
    ts_num = np.array(ts_hist)
    dt_arr = tf_num - ts_num
    cf, cs = cp_f * 1.0, cp_s * rhos
    scale = max(abs(tf0 - ts0), 1e-12)

    # alignment A: after n steps == t = n*dt; alignment B: sources land one
    # step late -> t = (n-1)*dt.  Both are scored; whichever fits wins.
    tfa, _ = lumped_solution(h, cf, cs, tf0, ts0, times)
    tfb, _ = lumped_solution(h, cf, cs, tf0, ts0, np.maximum(times - dt, 0.0))
    err_a = float(np.max(np.abs(tf_num - tfa)) / scale)
    err_b = float(np.max(np.abs(tf_num - tfb)) / scale)

    return {
        "h": h,
        "a_step": exchange_rate(h, cf, cs) * dt,
        "first_step_ratio": float(dt_arr[1] / dt_arr[0]) if len(dt_arr) > 1 else float("nan"),
        "step_ratio_err": _step_ratio_err(dt_arr, tf0 - ts0, h, cf, cs, dt),
        "max_rel_err_TF": min(err_a, err_b),
        "max_rel_err_TF_A": err_a,
        "max_rel_err_TF_B": err_b,
        "alignment": "A" if err_a <= err_b else "B",
        "times": times.tolist(),
        "tf_num": tf_num.tolist(),
        "ts_num": ts_num.tolist(),
        "dT_num": dt_arr.tolist(),
        "dT_ana": (np.exp(-exchange_rate(h, cf, cs) * times) * (tf0 - ts0)).tolist(),
    }


def _step_ratio_err(dt_arr, dT0, h, cf, cs, dt) -> float:
    """Steady-state per-step decay must be exactly exp(-a).

    Step 0->1 carries no exchange in AB (the booked dS lands on the following
    collision), so step 0 is excluded -- reported separately elsewhere.
    """
    expected = math.exp(-exchange_rate(h, cf, cs) * dt)
    ratios = []
    for i in range(1, len(dt_arr) - 1):
        if abs(dt_arr[i]) > 1e-2 * abs(dT0):
            ratios.append(dt_arr[i + 1] / dt_arr[i])
    if not ratios:
        return float("nan")
    return float(np.max(np.abs(np.array(ratios) - expected)) / expected)


# ---------------------------------------------------------------------------
# A2 / A3 -- single-mode coupled diffusion in ax
# ---------------------------------------------------------------------------


def _run_mode(
    nr: int, nz: int, dx: float, dt: float,
    af: float, as_: float, cp_f: float, cp_s: float, rhos: float,
    h: float, kind: str, amp_f: float, amp_s: float, t_mean: float,
    steps: int, every: int,
) -> Dict:
    """kind = 'radial' -> J0(lambda r) Neumann mode; 'axial' -> cos(k z)."""
    s = _build_ax(nr, nz, dx, dt, af, as_, cp_f, cp_s, rhos)
    _arm_exchange(s, h)
    r = (np.arange(nr) + 0.5) * dx          # cell centres, r[0] = dx/2 on the axis
    R = nr * dx                              # wall sits half a cell past the last centre
    z = (np.arange(nz) + 0.5) * dx

    if kind == "radial":
        lam = J1_ROOT1 / R
        shape = j0(lam * r)[:, None] * np.ones((1, nz))
        # cylindrical inner product <f,g> = int f g r dr -> cell weight r_i
        w = np.repeat(r[:, None], nz, axis=1)
        w_den = float(np.sum(shape[:, 0] ** 2 * r) * nz)
        ksq = lam ** 2
    else:  # 'axial'
        k = 2.0 * math.pi / (nz * dx)
        shape = np.ones((nr, 1)) * np.cos(k * z)[None, :]
        w = np.ones((nr, nz))
        w_den = float(np.sum(shape[0, :] ** 2) * nr)
        ksq = k ** 2

    s.TF_S.from_numpy(_to_norm(t_mean + amp_f * shape).astype(np.float32))
    s.TS_S.from_numpy(_to_norm(t_mean + amp_s * shape).astype(np.float32))
    s.scalar.init_scalar_g_from_S()

    cf, cs = cp_f * 1.0, cp_s * rhos
    times, af_hist, as_hist, energy = [], [], [], []
    e0 = None
    for i in range(steps):
        s.step()
        if i % every == 0 or i == steps - 1:
            times.append((i + 1) * dt)
            tf = _to_phys(s.TF_S.to_numpy())
            ts = _to_phys(s.TS_S.to_numpy())
            af_hist.append(float(np.sum((tf - t_mean) * shape * w) / w_den))
            as_hist.append(float(np.sum((ts - t_mean) * shape * w) / w_den))
            e = float(np.sum((cf * tf + cs * ts) * w))
            energy.append(e)
            if e0 is None:
                e0 = e
                tf0 = tf

    times = np.array(times)
    matt = (af, as_, h, cf, cs, math.sqrt(ksq))
    ana_f, ana_s = mode_solution(*matt, (amp_f, amp_s), times)
    num_f = np.array(af_hist)
    num_s = np.array(as_hist)
    scale = max(abs(amp_f), abs(amp_s), 1e-12)
    amp_s_own = float(np.max(np.abs(ana_s)))
    energy = np.array(energy)
    return {
        "h": h,
        "kind": kind,
        "nr": nr, "nz": nz, "dx": dx, "dt": dt,
        "k_or_lambda": math.sqrt(ksq),
        "R": R if kind == "radial" else None,
        "amp_f": amp_f, "amp_s": amp_s,
        "rms_rel_TF": float(np.sqrt(np.mean((num_f - ana_f) ** 2)) / scale),
        "rms_rel_TS": float(np.sqrt(np.mean((num_s - ana_s) ** 2)) / scale),
        "rms_TS_own": float(np.sqrt(np.mean((num_s - ana_s) ** 2)) / max(amp_s_own, 1e-30)),
        "max_ana_s": amp_s_own,
        "max_ana_f": float(np.max(np.abs(ana_f))),
        "energy_drift": float(np.max(np.abs(energy - e0)) / max(abs(e0), 1e-30)),
        "times": times.tolist(),
        "num_f": num_f.tolist(), "ana_f": ana_f.tolist(),
        "num_s": num_s.tolist(), "ana_s": ana_s.tolist(),
        "profile_num_f": (tf - t_mean).mean(axis=1).tolist(),
        "r": r.tolist(),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="LTNE ax oracle")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    dx, dt = 1e-3, 2e-3
    af, as_ = 2.0e-5, 5.0e-6          # SI thermal diffusivities
    cp_f, cp_s, rhos = 1000.0, 1500.0, 630.0
    cf, cs = cp_f * 1.0, cp_s * rhos
    # ax setters take the PHYSICAL diffusivity; the solver derives
    # D_lu = alpha*dt/dx^2 itself (and errors out below its D2Q5 floor)
    d_lu_f = af * dt / dx ** 2
    d_lu_s = as_ * dt / dx ** 2
    print(f"D_lu fluid={d_lu_f:.4f} solid={d_lu_s:.4f} "
          f"(solver-side floor 3.3333e-5)")
    print(f"Cf={cf:g} Cs={cs:g} J/(m3 K)  Cs/Cf={cs / cf:.0f}")
    print(f"J1 first zero = {J1_ROOT1:.12f}")
    ulp = float(np.spacing(np.float32(_to_norm(600.0))) * T_SCALE)
    print(f"float32 ULP at 600 K = {ulp:.3e} K")

    results: Dict = {
        "setup": {
            "dx": dx, "dt": dt, "af": af, "as": as_, "cp_f": cp_f,
            "cp_s": cp_s, "rhos": rhos, "Cf": cf, "Cs": cs,
            "Cs_over_Cf": cs / cf, "D_lu_fluid": d_lu_f, "D_lu_solid": d_lu_s,
            "T_REF": T_REF, "T_SCALE": T_SCALE,
            "ulp_K_at_600K": ulp, "J1_root1": J1_ROOT1,
        },
        "a1_exchange": [],
        "a2_radial": [],
        "a2_radial_ladder": [],
        "a3_axial": [],
    }

    # --- A1: 0-D exchange, stiff rungs included -----------------------------
    print("\n=== A1  0-D exchange in ax (no gradient) ===")
    for h in [1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6]:
        lam = exchange_rate(h, cf, cs)
        n_steps = int(min(400, max(40, 8.0 / max(lam * dt, 1e-12))))
        row = _run_0d(6, 4, dx, dt, af, as_, cp_f, cp_s, rhos, h,
                      800.0, 400.0, n_steps)
        results["a1_exchange"].append(row)
        print(f"  h={h:>9.1e}  a_step={row['a_step']:.3e}  "
              f"step_ratio_err={row['step_ratio_err']:.3e}  "
              f"resid={row['max_rel_err_TF']:.3e} ({row['alignment']})  "
              f"step0={row['first_step_ratio']:.8f}")

    # --- A2: radial Bessel mode ---------------------------------------------
    print("\n=== A2  radial J0 mode (Neumann/Neumann) ===")
    R0 = 0.016
    nr0 = 16
    lam0 = J1_ROOT1 / R0
    print(f"  R={R0} m  lambda={lam0:.2f} 1/m  decay rate={af * lam0 ** 2:.4f} 1/s")
    t_win = 2.0
    for h in ([0.0, 1.0e3, 1.0e4, 1.0e5] if not args.quick else [0.0, 1.0e3]):
        row = _run_mode(nr0, 4, R0 / nr0, dt, af, as_, cp_f, cp_s, rhos,
                        h, "radial", 200.0, 100.0, 600.0,
                        steps=int(t_win / dt), every=5)
        results["a2_radial"].append(row)
        print(f"  h={h:>9.1e}  rms_TF={row['rms_rel_TF']:.4e}  "
              f"rms_TS_own={row['rms_TS_own']:.4e}  dE/E={row['energy_drift']:.2e}")

    print("\n=== A2b radial dx ladder (h = 1e3, R and lambda fixed) ===")
    for nr in ([16, 32, 64] if not args.quick else [16, 32]):
        dx_l = R0 / nr
        dt_l = dt * (dx_l / dx) ** 2      # hold D_lu constant
        row = _run_mode(nr, 4, dx_l, dt_l, af, as_, cp_f, cp_s, rhos,
                        1.0e3, "radial", 200.0, 100.0, 600.0,
                        steps=int(t_win / dt_l), every=max(1, int(0.01 / dt_l)))
        results["a2_radial_ladder"].append(
            {"nr": nr, "dx": dx_l, "dt": dt_l,
             "rms_TF": row["rms_rel_TF"], "rms_TS_own": row["rms_TS_own"],
             "energy_drift": row["energy_drift"]})
        print(f"  nr={nr:>3}  dx={dx_l:.5f}  dt={dt_l:.2e}  "
              f"rms_TF={row['rms_rel_TF']:.4e}  rms_TS_own={row['rms_TS_own']:.4e}")

    # --- A3: axial cosine mode, must match the 2D numbers -------------------
    print("\n=== A3  axial cosine mode (cross-format parity with 2D) ===")
    nz = 32
    k = 2.0 * math.pi / (nz * dx)
    print(f"  k={k:.2f} 1/m  decay rate={af * k ** 2:.4f} 1/s")
    for h in ([0.0, 1.0e3, 1.0e4, 1.0e5] if not args.quick else [0.0, 1.0e3]):
        row = _run_mode(6, nz, dx, dt, af, as_, cp_f, cp_s, rhos,
                        h, "axial", 200.0, 100.0, 600.0,
                        steps=int(3.0 / dt), every=10)
        results["a3_axial"].append(row)
        print(f"  h={h:>9.1e}  rms_TF={row['rms_rel_TF']:.4e}  "
              f"rms_TS_own={row['rms_TS_own']:.4e}  dE/E={row['energy_drift']:.2e}")

    out_dir = args.out_dir or os.path.join(
        ROOT, "tests", "docs", "experiments", "figs", "ltne_ax")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "ltne_ax.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
