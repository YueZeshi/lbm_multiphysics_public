"""Ax five-scenario V&V sweep: axis behaviour + flux consistency.

Scenarios (all AB + BGK, strict unless noted):
  S1 poiseuille_periodic : axis/wall/periodic-z duct, body-force driven
  S2 poiseuille_velocity : inlet/outlet directed z BC driven duct
  S3 poiseuille_wallbc   : same as S1 for each wall closure
                           (nees/bb/neen/neebn — the ghost-radius nee/neeb
                           variants were removed: rw/r_iw mass source)
  S4 diffusion_periodic  : scalar eigenmode decay, z-periodic + closure radial
  S5 diffusion_wall      : Bessel eigenmode, adiabatic vs Dirichlet wall

Metrics per scenario: axis anomalies (u_r at axis, rho drift, axis-corner
|v|) and flux consistency (U_flux same-denominator annulus integral, MEM wall
momentum self-closure, mass in/out, D_eff/D, scalar mass drift).

Usage:
    python scripts/probe/ax_scenario_sweep.py [s1|s2|s3|s4|s5|all]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

import taichi as ti  # noqa: E402
from scipy.special import j0, jn_zeros  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW  # noqa: E402


def init_once():
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)


def r_of(s):
    return np.array([s.r_field[i] for i in range(s.nr)], dtype=np.float64)


def uz_profile(s, drop_z=2):
    v = s.v.to_numpy()
    return v[:, drop_z:-drop_z, 1].mean(axis=1)


def rho_range(s):
    r = s.rho.to_numpy()
    return float(r.min()), float(r.max())


def ur_max(s):
    v = s.v.to_numpy()
    return float(np.abs(v[..., 0]).max())


def u_flux(r, uz):
    """Same-denominator annulus integral: sum(2*pi*r*u)/sum(2*pi*r)."""
    w = 2.0 * np.pi * r
    return float((w * uz).sum() / w.sum())


def fit_umar(r, uz):
    A = np.column_stack([np.ones(len(r)), -r**2])
    (U, B), *_ = np.linalg.lstsq(A, uz, rcond=None)
    return float(U), float(np.sqrt(max(U / B, 0.0))) if B > 0 else 0.0


def fmt(x):
    return f"{x:+.4g}"


# ── S1: periodic Poiseuille (body force) ─────────────────────────────────
def s1(steps=30000, nr=40, nz=20, nu=0.2, F=2e-5, mem=True):
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
    init_once()
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, F, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    rho_trace = []
    for k in range(steps):
        s.step()
        if k % 1000 == 0:
            rho_trace.append(s.rho.to_numpy().mean())
    r = r_of(s)
    uz = uz_profile(s)
    U_fit, R_fit = fit_umar(r, uz)
    rc = r + 0.0  # r_field already staggered (i+0.5)
    U_exact = F * (nr + 2.0 / 3.0) ** 2 / (4.0 * nu)
    ana = U_fit * (1 - (rc / R_fit) ** 2)
    l2 = float(np.sqrt(((uz - ana) ** 2).sum() / (ana**2).sum()))
    flux_meas = u_flux(rc, uz)
    ana_sampled = U_fit * (1 - (rc / R_fit) ** 2)
    flux_ana = u_flux(rc, ana_sampled)
    out = {
        "U_fit": U_fit, "U_theory_Reff": U_exact,
        "bias_vs_Reff%": (U_fit - U_exact) / U_exact * 100,
        "shape_L2": l2,
        "U_flux_meas": flux_meas, "U_flux_ana": flux_ana,
        "U_flux_err%": (flux_meas - flux_ana) / flux_ana * 100,
        "ur_max": ur_max(s), "rho_minmax": rho_range(s),
        "rho_drift_trace_max%": float(np.abs(np.array(rho_trace) / rho_trace[0] - 1).max() * 100),
    }
    if mem:
        # MEM self-closure ( §2h): at steady state the
        # whole-domain wall extraction raw*2*pi/dx equals the whole-domain
        # drive F * sum(2*pi*r_i) * nz (grid-weight convention, −0.18%).
        s.flow.wall_pair_probe()
        raw = s.wall_momentum_flux()
        F_wall = 2.0 * np.pi * raw / s.dx
        F_drive = F * (2.0 * np.pi * r).sum() * nz
        out["F_wall"] = F_wall
        out["F_drive_total"] = F_drive
        out["mem_closure%"] = (F_wall - F_drive) / F_drive * 100
    return out


# ── S1b: §2h calibration fixture replication (nr=21, nz=80, DX=1e-5) ─────
def s1b(steps=60000, nr=21, nz=80, nu=0.1, A0=6.25e-7, dx=1e-5):
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
    init_once()
    s = LBM2DAxialSolver(Lx=float(nr) * dx, Ly=float(nz) * dx, nz=nz,
                         dx=dx, dt=dx,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, A0, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    for _ in range(steps):
        s.step()
    r = r_of(s)
    uz = uz_profile(s)
    U_fit, _ = fit_umar(r, uz)
    s.flow.wall_pair_probe()
    raw = s.wall_momentum_flux()
    F_wall = 2.0 * np.pi * raw / dx
    # doc convention: drive in LU uses the CELL-count radius
    # (F_drive = A0 * sum(2*pi*r_lu) * nz; ax_vv_ladder §2h table)
    r_lu = (np.arange(nr) + 0.5)
    F_drive = A0 * (2.0 * np.pi * r_lu).sum() * nz
    return {
        "U_fit": U_fit,
        "F_wall": F_wall, "F_drive_total": F_drive,
        "mem_closure%": (F_wall - F_drive) / F_drive * 100,
        "ur_max": ur_max(s), "rho_minmax": rho_range(s),
    }


# ── S2: velocity-boundary Poiseuille (directed z BC) ─────────────────────
def s2(steps=15000, nr=24, nz=80, nu=0.03, u_in=0.01):
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
    init_once()
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
    s.set_v_BC_value(2, [0.0, u_in, 0.0])
    s.set_rho_BC_value(2, 1.0)
    s.set_rho_BC_value(3, 1.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    for _ in range(steps):
        s.step()
    r = r_of(s)
    v = s.v.to_numpy()
    uz_out = v[:, -8:, 1].mean(axis=1)          # developed region near outlet
    U_fit, R_fit = fit_umar(r, uz_out)
    # flux-matched developed U_max for a uniform inlet u_in: U_max = 2*u_in
    U_dev = 2.0 * u_in
    corner = float(np.linalg.norm(v[:2, :3, :], axis=-1).max())
    rho_min, rho_max = rho_range(s)
    # mass flux at both z faces (rho * u_z, annulus-weighted)
    w = 2.0 * np.pi * r
    mdot_in = float((w * v[:, 1, 1] * s.rho.to_numpy()[:, 1]).sum())
    mdot_out = float((w * v[:, -2, 1] * s.rho.to_numpy()[:, -2]).sum())
    return {
        "U_fit_outlet": U_fit, "U_flux_matched": U_dev,
        "bias_vs_fluxmatch%": (U_fit - U_dev) / U_dev * 100,
        "shape_L2": float(np.sqrt(((uz_out - U_fit * (1 - (r / R_fit) ** 2)) ** 2).sum()
                                  / (U_fit**2))),
        "mdot_in": mdot_in, "mdot_out": mdot_out,
        "mdot_imbalance%": (mdot_out - mdot_in) / abs(mdot_in) * 100 if mdot_in else float("nan"),
        "ur_max": ur_max(s), "axis_corner_vmax": corner,
        "rho_minmax": (rho_min, rho_max),
    }


# ── S3: wall-BC family on the S1 duct ────────────────────────────────────
def s3(steps=8000, nr=40, nz=20, nu=0.2, F=2e-5):
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
    rows = {}
    for mode in ["nees", "bb", "neen", "neebn"]:
        init_once()
        s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                             streaming_model=STREAMING_MODEL.AB,
                             collision_model=COLLISION_MODEL.BGK)
        s.eos = 0
        s.visco = nu
        s.set_wall_bc(mode)
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
        s.rho.fill(1.0)
        s.v.fill(0.0)
        s.v_raw.fill(0.0)
        s.ext_f[None] = ti.Vector([0.0, F, 0.0])
        s.flow.init_flow_strict()
        s.set_time_lattice(1.0)
        diverged = None
        for k in range(steps):
            s.step()
            if k % 500 == 0 and not np.isfinite(s.rho.to_numpy()).all():
                diverged = k
                break
        if diverged is not None:
            rows[mode] = f"DIVERGED@{diverged}"
            continue
        r = r_of(s)
        uz = uz_profile(s)
        U_fit, _ = fit_umar(r, uz)
        U_exact = F * (nr + 2.0 / 3.0) ** 2 / (4.0 * nu)
        rows[mode] = {
            "U_fit": U_fit,
            "bias_vs_Reff%": (U_fit - U_exact) / U_exact * 100,
            "ur_max": ur_max(s), "rho_minmax": rho_range(s),
        }
    return rows


# ── S4: periodic diffusion (z-periodic + closure radial) ─────────────────
def s4(steps=4000, nr=33, nz=32, d_lu=0.02):
    init_once()
    dx, dt = 5e-4, 1e-3
    D_phys = d_lu * dx**2 / dt
    s = LBM2DAxialSolver(Lx=float(nr - 1) * dx, Ly=float(nz) * dx, nz=nz,
                         dx=dx, dt=dt, isThermal=True)
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
    s.streaming_model = STREAMING_MODEL.AB
    s.collision_model = COLLISION_MODEL.BGK
    s.eos = 1
    s.visco = 0.02
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.set_fluid_thermal_diff(D_phys)
    s.set_solid_thermal_diff(D_phys)
    s.set_fluid_capacity(1000.0)
    s.set_solid_capacity(1500.0)
    s.set_porous_solid(np.ones((s.nr, s.nz), dtype=np.float32), 0.4, 400.0, 0.0, 0.0)
    s.TS_exchangeSurface.fill(0.0)
    s.TS_exchangeCoef.fill(0.0)
    for face in range(4):
        s.set_TS_BC(face, BC.periodic if face in (2, 3) else BC.zeroGradient)
        s.set_TF_BC(face, BC.periodic if face in (2, 3) else BC.zeroGradient)
    T_REF, AMP = 500.0, 20.0
    # axial sinusoid, uniform in r: measures axial D
    z = np.arange(nz)
    prof = T_REF + AMP * np.cos(2 * np.pi * z / nz)
    s.init_field(s.TS_S, s.TS.get_normalized_value(T_REF))
    s.init_field(s.TF_S, s.TF.get_normalized_value(T_REF))
    prof2d = np.repeat(prof[None, :], s.nr, axis=0).astype(np.float32)
    s.init_field(s.TS_S, s.TS.get_normalized_value(prof2d))
    s.init_simulation()
    s.set_time_lattice(1.0)

    def _amp1():
        ts = s.TS.get_physical_value(s.TS_S.to_numpy()).mean(axis=0)
        return float(np.abs(np.fft.rfft(ts - ts.mean()))[1])
    amp0 = _amp1()
    mass0 = sum(f.to_numpy().sum() for f in s.TS_g_comp)
    for _ in range(steps):
        s.step()
    amp1 = _amp1()
    t = steps * dt
    D_eff_ax = -np.log(max(amp1 / amp0, 1e-12)) / ((2 * np.pi / (nz * dx)) ** 2 * t)
    mass1 = float(sum(f.to_numpy().sum() for f in s.TS_g_comp))
    return {
        "D_ax_eff_over_D": float(D_eff_ax / D_phys),
        "scalar_mass_drift": abs(mass1 / mass0 - 1.0),
        "axis_TS": float(s.TS.get_physical_value(s.TS_S.to_numpy())[0, nz // 2]),
        "rho_minmax": rho_range(s), "ur_max": ur_max(s),
    }


# ── S5: wall diffusion (adiabatic vs Dirichlet Bessel) ───────────────────
def _bessel(nr, nz, steps, dirichlet, d_lu=0.05):
    init_once()
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=4.0, nz=nz, dx=1.0, dt=1.0,
                         isThermal=True)
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
    s.streaming_model = STREAMING_MODEL.AB
    s.collision_model = COLLISION_MODEL.BGK
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
    s.set_fluid_thermal_diff(d_lu * 1.0)  # dx=dt=1 -> d_lu = D
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_TF_BC(1, BC.fixedValue if dirichlet else BC.zeroGradient)
    # eigenvalue: Dirichlet cylinder -> J0's first zero at the wall CELL
    # centre (R = (nr-0.5)dx); adiabatic (Neumann) -> J1's first zero (R = nr dx)
    offset = 0.0 if dirichlet else 0.5  # keep the field positive (funds pools)
    amp = 1.0 if dirichlet else 0.4
    if dirichlet:
        lam = float(jn_zeros(0, 1)[0])
        R = float(nr - 0.5)
    else:
        lam = float(jn_zeros(1, 1)[0])
        R = float(nr)
    r = np.arange(nr, dtype=np.float64) + 0.5
    field = offset + amp * j0(lam * r / R)
    s.TF_S.from_numpy(np.repeat(field[:, None].astype(np.float32), s.nz, axis=1))
    if dirichlet:
        # UNIT INVARIANT: set_TF_BC_value takes a PHYSICAL temperature — a
        # bare 0.0 means 0 K = normalized −v_ref/v_scale (fixture bug that
        # once masqueraded as a wall-flux anomaly).
        s.set_TF_BC_value(1, s.TF.v_ref)
    s.init_simulation()
    # scalar inventory trace for the wall-flux check
    inv0 = sum(float(f.to_numpy().sum()) for f in s.TF_g_comp)
    for _ in range(steps):
        s.step()
    inv1 = sum(float(f.to_numpy().sum()) for f in s.TF_g_comp)
    numerical = s.TF_S.to_numpy()[:, 1:-1].mean(axis=1)
    decay = np.exp(-d_lu * (lam / R) ** 2 * steps)
    exact = offset + amp * j0(lam * r / R) * decay
    w = r / r.sum()
    err = float(np.sqrt((w * (numerical - exact) ** 2).sum())
                / np.sqrt((w * exact**2).sum()))
    inv_exact_ratio = float(decay) if dirichlet else 1.0
    inv_meas_ratio = inv1 / inv0
    return {
        "bessel_L2err": err,
        "inventory_decay_meas": inv_meas_ratio,
        "inventory_decay_exact": inv_exact_ratio,
        "wall_flux_err%": (inv_meas_ratio - inv_exact_ratio) / inv_exact_ratio * 100,
        "axis_TF": float(s.TF_S.to_numpy()[0, nz // 2]),
    }


def s5():
    return {
        "adiabatic_nr12": _bessel(12, 4, 40, dirichlet=False),
        "dirichlet_nr12": _bessel(12, 4, 40, dirichlet=True),
        "dirichlet_nr16": _bessel(16, 4, 80, dirichlet=True),
    }


def report(name, d, indent=2):
    pad = " " * indent
    print(f"{name}:")
    for k, v in d.items():
        if isinstance(v, dict):
            report(k, v, indent + 4)
        else:
            print(f"{pad}{k}: {v}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("s1", "all"):
        report("S1 poiseuille_periodic", s1())
    if which in ("s2", "all"):
        report("S2 poiseuille_velocity", s2())
    if which in ("s3", "all"):
        report("S3 poiseuille_wallbc", s3())
    if which in ("s4", "all"):
        report("S4 diffusion_periodic", s4())
    if which in ("s5", "all"):
        report("S5 diffusion_wall", s5())
