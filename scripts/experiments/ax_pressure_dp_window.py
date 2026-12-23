"""DT window of the ax pressure-carrier Darcy leg: does Lambda = 3 p'/(rho_ref u_ref^2) control it?

Role:
    Probe (not a gate).  Reruns ONE physical leg -- pressure-driven Darcy in the
    ax duct, two z faces at `outlet_pressure`, stationary start, darcy-high,
    f64 -- at several time steps DT and reports, per DT, the derived quantities
    (u_ref, P_ref, nu_lu, Dc_lu, beta, tau, the imposed Theta drop) and the
    measured response (dtheta_meas, u_bulk).  The target physics is DT
    independent: u_phys = 1.0e-3 m/s, i.e. u_LU_target = u_phys/u_ref.

Callers:
    Ad-hoc CLI only.  The solver setup mirrors
    scripts/experiments/ax_pressure_dp_book.py (BOOK=rel arm), and the physical
    constants are the ones declared in
    scripts/experiments/ax_pressure_h1_darcy.py lines 35-67; nothing imports
    this module.

Usage (from the repo root; DT window [2.5e-3 .. 2.5e-6], 400 steps each):
    PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/ax_pressure_dp_window.py
    PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/ax_pressure_dp_window.py --dt 2.5e-5 --steps 400

The no-argument form runs each DT in its OWN process (one Taichi runtime per
process, R07/TI_CPU_MULTI_THREAD=0), tees the child console output to
_tmp/window_<DT>.txt and prints the final table.  ASCII only on stdout (GBK
console, R08).

Bookkeeping (see _config_loader._load_eq_split and
_evolution._check_pressure_arm_gauge): the pressure arm's zeroth moment is the
pressure potential Theta, the first moment is n*u with n = eqRefDensity.  This
probe keeps n = 1 (relative book, Theta_lo = 1.0, Theta_hi = 1.0 + dtheta) so
the imposed drop is dtheta = p'/(P_ref*cs^2), P_ref = rho_ref * u_ref^2.
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

# --- physical constants (scripts/experiments/ax_pressure_h1_darcy.py:35-67) --
NR, NZ = 6, 41                        # radial rows (cell-centred), axial cells
DX = 1.0e-3                           # m
MU = 4.15e-5                          # Pa s, dynamic viscosity at 879 K
RHO_PHYS = 0.3882                     # kg/m^3, 101325/(296.9443*879)
NU = MU / RHO_PHYS                    # m^2/s, kinematic
POROSITY = 0.4
DC = 6.0e10                           # 1/m^2, darcy-high coefficient
P0, R_GAS, T_REF = 101325.0, 296.9443, 879.0
CS2 = 1.0 / 3.0
L_LU = float(NZ - 1)                  # axial length in cells
DP_TARGET = 39.86                     # Pa, report acceptance point
U_PHYS_TARGET = 1.0e-3                # m/s, Darcy target
N_CARRIER = 1.0                       # eqRefDensity (relative book)
THETA_LO = 1.0
DT_LIST = (2.5e-3, 2.5e-4, 2.5e-5, 2.5e-6)
STEPS = 400

# D2Q9 velocity table, same order the ax strict kernel uses (probe parity).
E9 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
               [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=np.float64)


def derived(dt):
    """Every DT-dependent derived quantity of the leg (SI unless *_LU)."""
    u_ref = DX / dt
    p_ref = RHO_PHYS * u_ref * u_ref
    nu_lu = NU * dt / DX ** 2
    dc_lu = DC * DX ** 2
    beta = POROSITY * nu_lu * dc_lu
    tau = 3.0 * nu_lu + 0.5
    lam = 3.0 * DP_TARGET / (RHO_PHYS * u_ref * u_ref)
    dtheta = DP_TARGET / (p_ref * CS2)          # == lam, by construction
    u_lu_target = U_PHYS_TARGET / u_ref
    return {
        "dt": float(dt), "u_ref": u_ref, "p_ref": p_ref,
        "nu_lu": nu_lu, "dc_lu": dc_lu, "beta": beta, "tau": tau,
        "lambda_rel": lam, "dtheta_imposed": dtheta,
        "u_lu_target": u_lu_target, "u_phys_target": U_PHYS_TARGET,
        "n_carrier": N_CARRIER, "theta_lo": THETA_LO,
        "theta_hi": THETA_LO + dtheta, "L_lu": L_LU,
        "dp_target_Pa": DP_TARGET,
        "nu_phys": NU, "mu_phys": MU, "rho_ref_phys": RHO_PHYS,
    }


def _build(dt, d):
    """Same solver setup as ax_pressure_dp_book.py (BOOK=rel), dt = argument."""
    import taichi as ti

    from LBM.config._config_loader import _load_eq_split
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f64)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1) * DX, Ly=float(NZ) * DX, nz=NZ, dx=DX, dt=float(dt),
        isPoro=True, isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall,
            BC_FLOW.outlet_pressure, BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    s.set_viscosity(NU)
    s.solid.fill(1.0 - POROSITY)
    # The z-face closure is guarded by `solid[i, j] <= 0` (production legs have
    # solid = 0 on the two face rows); free them explicitly, probe parity.
    sm = s.solid.to_numpy()
    sm[:, 0] = 0.0
    sm[:, NZ - 1] = 0.0
    s.solid.from_numpy(sm)
    s.coefForchheimer.fill(0.0)
    s.set_fluid_Trange([T_REF, T_REF + 1700.0])
    s.set_solid_Trange([T_REF, T_REF + 1700.0])
    s.init_field(s.TF_S, 0.0)
    s.init_field(s.TS_S, 0.0)
    mask = np.full(s.solid.shape, 1.0, dtype=np.float32)
    s.set_poro_Darcy_high(mask, DC)
    s.set_gas_state(P0, R_GAS, T_REF)
    _load_eq_split({"eqSplit": "pressure", "eqRefDensity": float(N_CARRIER)},
                   s, logging.getLogger("window"))
    s.set_rho_BC_value(2, float(d["theta_hi"]))   # j = 0, upstream
    s.set_rho_BC_value(3, float(d["theta_lo"]))   # j = nz-1, downstream
    # Uniform Theta_lo IC + u = 0 => the leg starts at rest; the whole imposed
    # drop sits on the face rows (same IC as the dp_book probe default).
    s.rho.from_numpy(np.full((NR, NZ), float(d["theta_lo"]), dtype=np.float64))
    uv = np.zeros((NR, NZ, 3), dtype=np.float64)
    s.v.from_numpy(uv)
    s.v_raw.from_numpy(uv)
    s.init_simulation()
    s.flow.init_flow_strict()
    return s


def _rest_state(s):
    """Read back the seeded state: is it at rest (u = 0) after init_flow_strict?"""
    v = s.v.to_numpy()
    vraw = s.v_raw.to_numpy()
    G = s.G_comp.to_numpy()
    r = s.r_field.to_numpy()[:, None]
    mz = np.einsum("k,ijk->ij", E9[:, 1], G)
    uz_rec = mz / (r * N_CARRIER)
    reads = {
        "v_max": float(np.abs(v).max()),
        "v_raw_max": float(np.abs(vraw).max()),
        "uz_moment_max": float(np.abs(uz_rec).max()),
        "theta_min": float(s.rho.to_numpy().min()),
        "theta_max": float(s.rho.to_numpy().max()),
        "finite": bool(np.isfinite(G).all() and np.isfinite(v).all()),
    }
    return reads


def _report(s, dt, step, d, profile=False):
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    G = s.G_comp.to_numpy()
    th = rho[NR // 2, :]
    dth = float(th[0] - th[-1])
    uz = v[NR // 2, 2:-2, 1]
    u_bulk = float(np.mean(uz))
    vmax = float(np.abs(v).max())
    # momentum balance of THIS book (same expression as ax_pressure_dp_book.py):
    # cs^2 dTheta/dz / (n beta) == u  at a steady state.
    jj = np.arange(2, NZ - 2).astype(np.float64)
    slope = float(np.polyfit(jj, th[2:-2], 1)[0]) if th[2:-2].size > 2 else float("nan")
    u_bal = float(CS2 * slope / (N_CARRIER * d["beta"]))
    finite = bool(np.isfinite(rho).all() and np.isfinite(v).all()
                  and np.isfinite(G).all())
    out = {
        "dt": float(dt), "step": int(step),
        "th_mid_min": float(th.min()), "th_mid_max": float(th.max()),
        "theta_min": float(rho.min()), "theta_max": float(rho.max()),
        "dtheta_meas": dth, "slope_mid": slope, "u_bal_lu": u_bal,
        "u_bal_mps": u_bal * d["u_ref"],
        "u_bulk_lu": u_bulk,
        "u_bulk_mps": u_bulk * d["u_ref"],
        "bal_ratio": (u_bulk / u_bal) if u_bal not in (0.0,) else float("nan"),
        "vmax": vmax, "finite": finite,
    }
    print("WINDOWSTEP dt=%.6g step=%d th_mid=[%.6g,%.6g] th=[%.6g,%.6g] "
          "dth_meas=%.6g slope=%.6g u_bal=%.6g u_bulk=%.6g u_bulk_mps=%.6g "
          "vmax=%.6g finite=%s"
          % (dt, step, out["th_mid_min"], out["th_mid_max"],
             out["theta_min"], out["theta_max"], dth, slope, u_bal,
             u_bulk, out["u_bulk_mps"], vmax, finite))
    if profile:
        _profile(s, dt)
    return out


def _profile(s, dt):
    """ASCII uz / vr profiles at the mid radial row, plus per-row Theta range."""
    v = s.v.to_numpy()
    th = s.rho.to_numpy()
    print("WINDOWPROF dt=%.6g uz=" % dt
          + " ".join("%d:%.4g" % (q, v[NR // 2, q, 1]) for q in range(NZ)))
    print("WINDOWPROF dt=%.6g vr=" % dt
          + " ".join("%d:%.4g" % (q, v[0, q, 0]) for q in range(NZ)))
    print("WINDOWPROF dt=%.6g th_i=" % dt
          + " ".join("%d:[%.4g,%.4g]" % (i, th[i].min(), th[i].max())
                     for i in range(NR)))
    print("WINDOWPROF dt=%.6g vr_max_i=" % dt
          + " ".join("%d:%.4g" % (i, np.abs(v[i, :, 0]).max())
                     for i in range(NR)))


def window(dt, steps=STEPS, every=100, profile=True):
    """Run the leg at one DT; return the summary dict (also printed)."""
    d = derived(dt)
    print("WINDOW beta=%.6g nu_lu=%.6g tau=%.6g" % (d["beta"], d["nu_lu"], d["tau"]))
    out = dict(d)
    out.update({"steps": int(steps), "error": None, "warnings": []})
    last = None
    wrec = []
    try:
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            s = _build(dt, d)
            rest = _rest_state(s)
            print("WINDOWREST dt=%.6g v_max=%.3g v_raw_max=%.3g "
                  "uz_moment_max=%.3g theta=[%.6g,%.6g] finite=%s"
                  % (dt, rest["v_max"], rest["v_raw_max"],
                     rest["uz_moment_max"], rest["theta_min"],
                     rest["theta_max"], rest["finite"]))
            out["rest_at_rest"] = bool(rest["v_max"] == 0.0
                                       and rest["uz_moment_max"] < 1e-12)
            last = _report(s, dt, 0, d)
            for k in range(steps):
                s.step()
                if (k + 1) % every == 0 or k == 0:
                    last = _report(s, dt, k + 1, d)
                if not last["finite"]:
                    print("WINDOWNAN dt=%.6g at step %d" % (dt, k + 1))
                    break
            # one extra report at the true end (not a multiple of `every`)
            if last["finite"] and steps % every != 0:
                last = _report(s, dt, steps, d)
            if profile and last["finite"]:
                _profile(s, dt)
    except ValueError as exc:
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
        print("WINDOWERROR dt=%.6g %s" % (dt, out["error"]))
    out["warnings"] = ["%s: %s" % (w.category.__name__, w.message) for w in wrec]
    for msg in out["warnings"]:
        print("WINDOWWARN dt=%.6g %s" % (dt, msg))
    if last is None:
        out.update({"finite": False, "dtheta_meas": float("nan"),
                    "u_bulk_lu": float("nan"), "u_bulk_mps": float("nan"),
                    "u_bal_lu": float("nan"), "bal_ratio": float("nan"),
                    "vmax": float("nan"), "dth_rel": float("nan"),
                    "u_ratio": float("nan")})
    else:
        out.update(last)
        dth = d["dtheta_imposed"]
        out["dth_rel"] = abs(out["dtheta_meas"] - dth) / abs(dth)
        out["u_ratio"] = out["u_bulk_mps"] / U_PHYS_TARGET
        out["u_within_30pct"] = bool(out["finite"]
                                     and abs(out["u_ratio"] - 1.0) <= 0.30)
        out["dth_within_1e6"] = bool(out["finite"] and out["dth_rel"] <= 1e-6)
    print("WINDOW dt=%.6g uref=%.6e Lambda=%.6e dth_imp=%.6e dth_meas=%.6e "
          "dth_rel=%.3e u_bulk_LU=%.6e u_bulk_mps=%.6e target_mps=%.6e "
          "ratio=%.6e u_bal_LU=%.6e bal_ratio=%.6e vmax=%.6e finite=%s "
          "steps=%d"
          % (dt, d["u_ref"], d["lambda_rel"], d["dtheta_imposed"],
             out["dtheta_meas"], out["dth_rel"], out["u_bulk_lu"],
             out["u_bulk_mps"], U_PHYS_TARGET, out["u_ratio"],
             out["u_bal_lu"], out["bal_ratio"], out["vmax"], out["finite"],
             steps))
    if out.get("finite"):
        print("WINDOWCHECK dt=%.6g u_within_30pct=%s dth_rel=%.3e "
              "dth_within_1e-6=%s"
              % (dt, out["u_within_30pct"], out["dth_rel"],
                 out["dth_within_1e6"]))
    return out


def _one(dt, steps, every, profile):
    window(dt, steps, every, profile)
    sys.stdout.flush()


def _run_all(dts, steps, every):
    tmp = os.path.join(REPO, "_tmp")
    os.makedirs(tmp, exist_ok=True)
    rows = []
    for dt in dts:
        tag = "%.1e" % dt
        path = os.path.join(tmp, "window_%s.txt" % tag)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(REPO, "src")
        env["TI_CPU_MULTI_THREAD"] = "0"
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[name] = "1"
        cmd = [sys.executable, os.path.abspath(__file__),
               "--dt", repr(dt), "--steps", str(steps), "--every", str(every)]
        proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace")
        text = proc.stdout or ""
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.write("\n[exit code: %d]\n" % proc.returncode)
        print("----- %s (exit %d) -----" % (path, proc.returncode))
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()
        row = None
        for line in text.splitlines():
            if line.startswith("WINDOW ") and "Lambda=" in line:
                row = line
        rows.append((dt, row))
    print("")
    print("WINDOWTABLE (one row per DT; source: _tmp/window_<DT>.txt)")
    print("%-10s %-11s %-11s %-11s %-11s %-10s %-11s %-10s %-6s %-5s"
          % ("DT[s]", "u_ref[m/s]", "Lambda", "dth_imp", "dth_meas",
             "dth_rel", "u_bulk[m/s]", "ratio", "fin", ">30%"))
    for dt, row in rows:
        if row is None:
            print("%-10s -- no summary line (see _tmp/window_%.1e.txt)"
                  % ("%.1e" % dt, dt))
            continue
        kv = {}
        for tok in row.split()[1:]:
            if "=" in tok:
                key, _, val = tok.partition("=")
                kv[key] = val
        try:
            fin = kv.get("finite", "False") == "True"
            ratio = float(kv.get("ratio", "nan"))
            flag = "-" if not fin else str(abs(ratio - 1.0) <= 0.30)
        except ValueError:
            fin, flag = False, "-"
        print("%-10s %-11s %-11s %-11s %-11s %-10s %-11s %-10s %-6s %-5s"
              % ("%.1e" % dt, kv.get("uref", "?"), kv.get("Lambda", "?"),
                 kv.get("dth_imp", "?"), kv.get("dth_meas", "?"),
                 kv.get("dth_rel", "?"), kv.get("u_bulk_mps", "?"),
                 kv.get("ratio", "?"), fin, flag))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dt", type=float, default=None,
                    help="single DT in seconds; omit to run the whole window")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--every", type=int, default=100,
                    help="report cadence in steps (default 100)")
    ap.add_argument("--no-profile", action="store_true",
                    help="suppress the final uz/vr profile line")
    ap.add_argument("--dts", type=str, default=None,
                    help="comma separated DT list for the window mode")
    args = ap.parse_args()
    if args.dt is not None:
        _one(args.dt, args.steps, args.every, not args.no_profile)
        return
    dts = ([float(x) for x in args.dts.split(",") if x.strip()]
           if args.dts else list(DT_LIST))
    _run_all(dts, args.steps, args.every)


if __name__ == "__main__":
    main()
