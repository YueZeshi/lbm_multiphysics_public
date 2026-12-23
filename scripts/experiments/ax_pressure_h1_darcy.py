"""H1: steady Darcy leg with a KNOWN pressure drop -- pins the eqRefDensity (n) semantics.

Fixture: ax duct, nr=6 radial cells, nz=41 axial cells (L = 40 cells = 40 mm),
DX=1e-3 m, DT=2.5e-3 s, 879 K N2 (rho=0.388, nu=1.07e-4 m2/s), porosity 0.4,
darcy-high 6e10 1/m2, inlet axial velocity 1 mm/s, outlet Theta Dirichlet = 1.

Analytic targets (LU):
  u_LU = 1e-3/0.4 = 2.5e-3
  beta = eps * nu_LU * dc_LU = 0.4 * 0.2673 * 6e4 = 6415
  dTheta = n * beta * u_LU * L_LU / cs^2 = n * 1924
  physical:  dp = eps*mu*dc*U*L = 39.84 Pa   (Darcy law, INDEPENDENT of n)

Reading A (self-consistent):  p_phys = cs^2 * rho_phys * u_ref^2 * Theta / n
Reading B (rejected):         p_phys = cs^2 * rho_phys * u_ref^2 * Theta
=> dTheta(n) must scale like n (code momentum balance) and dp_A must stay
   constant while dp_B scales like n.

Usage: PYTHONPATH=src python scripts/experiments/ax_pressure_h1_darcy.py <n> <steps> [arm]
       H1_DT=<dt> selects the time step; H1_FULL=1 prints the whole JSON block.
       Readings feed section 8.1 of docs/audit/ax_reaudit_/
       pressure_format_arm.md and the xfail leg in tests/axisym/test_ax_pressure_format.py.
"""
import json
import logging
import os
import sys

import numpy as np
import taichi as ti

from LBM.config._config_loader import _load_eq_split
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 6, 41
DX = 1.0e-3
DT = float(os.environ.get("H1_DT", "2.5e-3"))
MU = 4.15e-5                      # dynamic viscosity at 879 K [Pa s]
RHO_PHYS = 0.3882                 # 101325 / (296.9443 * 879)
NU = MU / RHO_PHYS                # kinematic [m2/s]
POROSITY = 0.4
DC = 6.0e10                       # m^-2
P0, R_GAS, T_REF = 101325.0, 296.9443, 879.0
U_PHYS = 1.0e-3                   # 1 mm/s

U_REF = DX / DT                   # 0.4 m/s
U_LU = U_PHYS / U_REF             # 2.5e-3
NU_LU = NU * DT / DX ** 2
DC_LU = DC * DX ** 2              # 6e4
BETA = POROSITY * NU_LU * DC_LU
L_LU = NZ - 1
CS2 = 1.0 / 3.0
U_REF2 = U_REF ** 2
RHO_U2 = RHO_PHYS * U_REF2        # 0.0621 Pa

# --- gauge reference state (Lead ④ ruling) -----------------------
# The pressure arm's zeroth moment must carry GAUGE pressure p' = p - p0, so the
# carrier n is the ambient-pressure carrier THETA_ABS = p_abs/(cs^2 * rho u_ref^2)
# and Theta = THETA_ABS + p'/cs^2.  With that bookkeeping Theta/n is O(1) instead
# of the 4811 of the old fixture (which shoved the absolute 1 atm into Theta).
# H1_GAUGE=1 selects it; H1_FP64=1 is required (f32 cannot resolve this fixture:
# the momentum book's ulp/r is ~0.24 at Theta/n = 4811, see report 8.19 19)(f)).
FP64 = os.environ.get("H1_FP64") == "1"
GAUGE = os.environ.get("H1_GAUGE", "1") == "1"   # gauge is the DEFAULT book now
NP_REAL = np.float64 if FP64 else np.float32
THETA_ABS = P0 / (RHO_PHYS * U_REF2) / CS2      # 4.895e6 (1 atm in Theta units)
DP_PHYS = POROSITY * MU * DC * U_PHYS * (L_LU * DX)


def _solver(n, theta_out=1.0, arm="pressure"):
    ti.init(arch=ti.cpu, offline_cache=False,
            default_fp=ti.f64 if FP64 else ti.f32)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1) * DX, Ly=float(NZ) * DX, nz=NZ, dx=DX, dt=DT,
        isPoro=True, isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    s.set_viscosity(NU)
    s.solid.fill(1.0 - POROSITY)
    # The axial (z-face) inlet/outlet closure is guarded by `solid[i, j] <= 0`
    # inside `apply_flow_BC` (src/LBM/LBM_ax/_flow.py).  A uniform porous fill
    # (solid = 1 - eps on EVERY cell) makes that guard false on the two face
    # rows, so the closure never runs and the fixture silently falls back to the
    # periodic z wrap (measured: apply_flow_BC changed no field component at all,
    # and the face rows read Theta +-329 of the wrap, not the closure).
    # The guard is the PRODUCTION semantic (the production leg has solid = 0 on
    # j = 0 / j = nz-1: its `solid` comes from the sphere zone only), so free the
    # two face rows here instead of touching the guard.
    _sm = s.solid.to_numpy()
    _sm[:, 0] = 0.0
    _sm[:, NZ - 1] = 0.0
    s.solid.from_numpy(_sm)
    s.coefForchheimer.fill(0.0)
    s.set_fluid_Trange([T_REF, T_REF + 1700.0])
    s.set_solid_Trange([T_REF, T_REF + 1700.0])
    s.init_field(s.TF_S, 0.0)
    s.init_field(s.TS_S, 0.0)
    mask = np.full(s.solid.shape, 1.0, dtype=np.float32)
    s.set_poro_Darcy_high(mask, DC)
    s.set_gas_state(P0, R_GAS, T_REF)
    # arm the pressure format BEFORE any kernel compiles
    flow_cfg = {"eqSplit": arm}
    if arm == "pressure":
        flow_cfg["eqRefDensity"] = float(n)
    _load_eq_split(flow_cfg, s, logging.getLogger("h1"))
    s.set_rho_BC_value(2, theta_out)     # inlet face (overwritten by velocity inlet)
    s.set_rho_BC_value(3, theta_out)     # outlet: Theta_out Dirichlet
    s.bc_v[2] = (0.0, U_LU, 0.0)         # inlet velocity
    # analytic steady IC: momentum balance (cs^2/n) dTheta/dz = -beta u
    # gauge book: Theta = THETA_ABS + p'/cs^2, so the drop is p'_LU/(cs^2 L_LU)
    # and does NOT scale with the carrier n (n multiplies the momentum, not p').
    dtheta = (BETA * U_LU / CS2) if GAUGE else (n * BETA * U_LU / CS2)
    if os.environ.get("H1_UNIFORM") == "1":   # diagnostic: kill the gradient, keep the carrier
        dtheta = 0.0
    j = np.arange(NZ, dtype=NP_REAL)
    theta = theta_out + dtheta * (L_LU - j)   # highest upstream (j=0)
    s.rho.from_numpy(np.repeat(theta[None, :], NR, axis=0))
    uv = np.zeros((NR, NZ, 3), dtype=NP_REAL)
    uv[:, :, 1] = U_LU
    s.v.from_numpy(uv)
    s.v_raw.from_numpy(uv)
    s.init_simulation()
    s.flow.init_flow_strict()
    return s


def _report(s, tag):
    rho = s.rho.to_numpy()
    _n = (float(s.flow.LBM._p_eq_rho0)
          if s.flow.LBM._p_eq_split_pressure else 1.0)
    v = s.v.to_numpy()
    G = s.G_comp.to_numpy()
    # zeroth moment of the stored distribution: sum_k f_k with f_k = G_k
    sumf = G.sum(axis=2).reshape(rho.shape)     # (NR,NZ)
    r = s.r_field.to_numpy()[:, None]            # physical radius, (NR,1)
    theta_mom = sumf / r                       # should equal Theta
    uz = v[:, :, 1]
    ic = NR // 2
    th_prof = rho[ic, :]
    uz_prof = uz[ic, :]
    dtheta_meas = float(th_prof[0] - th_prof[-1])
    # dp under the two readings
    dp_a = CS2 * RHO_U2 * dtheta_meas / s.flow.LBM._p_eq_rho0
    dp_b = CS2 * RHO_U2 * dtheta_meas
    # gauge book: Theta = THETA_ABS + p'/cs^2  =>  p' = cs^2 * dTheta (no /n).
    dp_g = CS2 * RHO_U2 * dtheta_meas
    closure = np.abs(theta_mom - rho) / np.maximum(np.abs(rho), 1e-30)
    out = {
        "tag": tag,
        "arm": "pressure" if s.flow.LBM._p_eq_split_pressure else "density",
        "n": float(s.flow.LBM._p_eq_rho0) if s.flow.LBM._p_eq_split_pressure else 0.0,
        "steps": int(s._step_count) if hasattr(s, "_step_count") else -1,
        "finite_rho": bool(np.isfinite(rho).all()),
        "finite_v": bool(np.isfinite(v).all()),
        "finite_G": bool(np.isfinite(G).all()),
        "theta_min": float(rho.min()), "theta_max": float(rho.max()),
        "theta_prof_head": [float(x) for x in th_prof[:3]],
        "theta_prof_tail": [float(x) for x in th_prof[-3:]],
        "uz_min": float(uz.min()), "uz_max": float(uz.max()),
        "uz_prof_mid": [float(x) for x in uz_prof[[0, NZ // 2, -1]]],
        "dtheta_meas": dtheta_meas,
        "dtheta_target": float((BETA * U_LU / CS2 * L_LU) if GAUGE
                               else (_n * BETA * U_LU / CS2 * L_LU)),
        "beta": BETA, "u_lu": U_LU, "dp_phys_darcy": DP_PHYS,
        "dp_reading_A": float(dp_a), "dp_reading_B": float(dp_b),
        "dp_reading_gauge": float(dp_g),
        "theta_over_n_max": float(rho.max() / _n),
        "gauge": bool(GAUGE), "fp64": bool(FP64),
        "closure_max_rel": float(closure.max()),
        "closure_ok": bool(closure.max() < 1e-6),
        "axis_vr_absmax": float(np.abs(v[0, :, 0]).max()),
        "vmax": float(np.abs(uz).max()),
        "u_phys_mid": float(uz_prof[NZ // 2] * U_REF),
    }
    print("H1COMPACT %s th=[%.4g,%.4g] uz=[%.3g,%.3g] vr=%.2g dpA=%.4g fin=%s"
          % (tag, out["theta_min"], out["theta_max"], out["uz_min"],
             out["uz_max"], out["axis_vr_absmax"], out["dp_reading_A"],
             out["finite_rho"] and out["finite_v"] and out["finite_G"]))
    if os.environ.get("H1_FULL"):
        print("H1 " + json.dumps(out, sort_keys=True))
    return out


def main():
    arm = sys.argv[3] if len(sys.argv) > 3 else 'pressure'
    n = float(sys.argv[1])
    steps = int(sys.argv[2])
    if GAUGE:
        # Gauge reference state (Lead ④): Theta = THETA_ABS + p'/cs^2,
        # carrier n = THETA_ABS, so Theta/n = 1 + p'/p_abs = O(1).  The per-cell
        # Theta drop is the pressure drop in Theta units, independent of n.
        n = THETA_ABS
        dtheta_per_cell = BETA * U_LU / CS2
        theta_out = THETA_ABS
    else:
        # Gauge: Theta_bc must exceed the per-cell pressure drop by ~100x, otherwise
        # the Zou-He mass closure reads the O(dTheta/cell) imbalance as a velocity.
        dtheta_per_cell = n * BETA * U_LU / CS2
        theta_out = max(1.0, 100.0 * dtheta_per_cell)
    print("H1GAUGE " + json.dumps({"dtheta_per_cell": dtheta_per_cell,
                                   "theta_out": theta_out,
                                   "theta_over_n_out": theta_out / n,
                                   "gauge": GAUGE, "fp64": FP64}))
    s = _solver(n, theta_out=theta_out, arm=arm)
    logs = []
    logs.append(_report(s, "ic"))
    for k in range(steps):
        s.step()
        if (k + 1) % 10 == 0 or k < 4:
            logs.append(_report(s, f"step{k + 1}"))
    print("H1_SUMMARY " + json.dumps(logs[-1], sort_keys=True))
    print("H1_ANALYTIC " + json.dumps({
        "beta": BETA, "nu_lu": NU_LU, "dc_lu": DC_LU, "u_lu": U_LU,
        "dtheta_per_n": BETA * U_LU / CS2 * L_LU,
        "dp_phys_darcy": DP_PHYS, "rho_u2": RHO_U2,
        "dp_reading_A": CS2 * RHO_U2 * (BETA * U_LU / CS2 * L_LU) / 1.0,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
