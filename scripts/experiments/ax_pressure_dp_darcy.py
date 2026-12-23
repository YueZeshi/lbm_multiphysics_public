"""Pressure-driven Darcy leg for the ax AB/BGK pressure-carrier arm (eqSplit: pressure).

Why this fixture exists (Lead, report 8.20): the velocity-inlet leg
cannot be used to validate the pressure book.  At a j = 0 velocity inlet the three
unknown populations {2,5,6} all carry e_z = +1, so their SUM and their z MOMENTUM
are the same functional; prescribing n*u on that sum necessarily also injects
n*u of Theta at the face (measured: +2.3 % of Theta_abs in 60 steps, which then
breaks the axis seed pair's cancellation and pumps momentum -> the 80x drop).
The pressure book's natural driver is a Theta (pressure) Dirichlet difference with
the velocity left to the drag, which is also what the Darcy operating point is.
So: BOTH z-faces get outlet_pressure (Theta Dirichlet), no velocity BC anywhere,
fluid at rest, and the steady axial velocity is measured.

Book: gauge.  Theta = THETA_ABS + p'/(cs^2 rho_ref u_ref^2), carrier n = THETA_ABS.
     dP_DTHETA  = total Theta drop across the leg [Theta units]
     p' = cs^2 * rho_ref * u_ref^2 * dP_DTHETA                     [Pa]
     momentum: cs^2 dTheta/dz = n * beta * u   =>  u = cs^2 dTheta/(n beta L)
so the leg predicts u_LU = cs^2 * dtheta_total / (n * beta * L_LU).

Usage:  PYTHONPATH=src python scripts/experiments/ax_pressure_dp_darcy.py <dtheta_total> <steps>
        H1_DT=<dt> optional.  Prints DPSUMMARY json on the last line.
"""
import json
import logging
import os
import sys

import ax_pressure_h1_darcy  # noqa: N812  (H1 = the velocity-inlet fixture this one replaces)
import numpy as np
import taichi as ti

from LBM.config._config_loader import _load_eq_split
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ, DX, DT = ax_pressure_h1_darcy.NR, ax_pressure_h1_darcy.NZ, ax_pressure_h1_darcy.DX, ax_pressure_h1_darcy.DT
POROSITY, DC = ax_pressure_h1_darcy.POROSITY, ax_pressure_h1_darcy.DC
NU, P0, R_GAS, T_REF = ax_pressure_h1_darcy.NU, ax_pressure_h1_darcy.P0, ax_pressure_h1_darcy.R_GAS, ax_pressure_h1_darcy.T_REF
CS2, U_REF, U_LU = ax_pressure_h1_darcy.CS2, ax_pressure_h1_darcy.U_REF, ax_pressure_h1_darcy.U_LU
NU_LU, DC_LU, BETA, L_LU = ax_pressure_h1_darcy.NU_LU, ax_pressure_h1_darcy.DC_LU, ax_pressure_h1_darcy.BETA, ax_pressure_h1_darcy.L_LU
RHO_U2 = ax_pressure_h1_darcy.RHO_U2
THETA_ABS = ax_pressure_h1_darcy.THETA_ABS
FP64 = True
NP_REAL = np.float64


def solver(dtheta_total):
    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f64)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1) * DX, Ly=float(NZ) * DX, nz=NZ, dx=DX, dt=DT,
        isPoro=True, isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    # BOTH z-faces are Theta Dirichlet: the pressure book is driven by a pressure
    # difference, there is no velocity BC in this fixture.
    s.bc = [BC_FLOW.axis, BC_FLOW.wall,
            BC_FLOW.outlet_pressure, BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    s.set_viscosity(NU)
    s.solid.fill(1.0 - POROSITY)
    sm = s.solid.to_numpy()
    sm[:, 0] = 0.0
    sm[:, NZ - 1] = 0.0          # the z-face closure is guarded by solid <= 0
    s.solid.from_numpy(sm)
    s.coefForchheimer.fill(0.0)
    s.set_fluid_Trange([T_REF, T_REF + 1700.0])
    s.set_solid_Trange([T_REF, T_REF + 1700.0])
    s.init_field(s.TF_S, 0.0)
    s.init_field(s.TS_S, 0.0)
    mask = np.full(s.solid.shape, 1.0, dtype=np.float32)
    s.set_poro_Darcy_high(mask, DC)
    s.set_gas_state(P0, R_GAS, T_REF)
    _load_eq_split({"eqSplit": "pressure", "eqRefDensity": float(THETA_ABS)},
                   s, logging.getLogger("dp"))
    s.set_rho_BC_value(2, THETA_ABS + dtheta_total)   # j = 0, upstream
    s.set_rho_BC_value(3, THETA_ABS)                  # j = nz-1, downstream
    s.rho.from_numpy(np.full((NR, NZ), THETA_ABS, dtype=NP_REAL))
    uv = np.zeros((NR, NZ, 3), dtype=NP_REAL)
    s.v.from_numpy(uv)
    s.v_raw.from_numpy(uv)
    s.init_simulation()
    s.flow.init_flow_strict()
    return s


def report(s, tag, dtheta_total):
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    G = s.G_comp.to_numpy()
    r = s.r_field.to_numpy()[:, None]
    theta_mom = G.sum(axis=2) / r
    ic = NR // 2
    th = rho[ic, :]
    uz = v[ic, :, 1]
    dth_meas = float(th[0] - th[-1])
    # measured axial slope of Theta in the bulk (skip the two closure rows)
    jj = np.arange(2, NZ - 2)
    slope = float(np.polyfit(jj, th[2:-2], 1)[0]) if th[2:-2].size > 2 else 0.0
    u_bulk = float(np.mean(uz[2:-2]))
    # drag balance: cs^2 * dTheta/dz  vs  n * beta * u   (both in LU pressure/length)
    lhs = CS2 * slope
    rhs = THETA_ABS * BETA * u_bulk
    dp_meas = CS2 * RHO_U2 * dth_meas            # gauge reading, [Pa]
    dp_target = CS2 * RHO_U2 * dtheta_total
    out = {
        "tag": tag,
        "dtheta_imposed": float(dtheta_total),
        "dtheta_meas": dth_meas,
        "dp_meas_Pa": dp_meas, "dp_target_Pa": dp_target,
        "u_bulk_lu": u_bulk, "u_bulk_mm_s": u_bulk * U_REF * 1e3,
        "u_pred_lu": (CS2 * dtheta_total / (THETA_ABS * BETA * L_LU)
                      if BETA > 0.0 else float("inf")),
        "balance_lhs": lhs, "balance_rhs": rhs,
        "balance_ratio": (lhs / rhs) if rhs != 0.0 else float("nan"),
        "theta_min": float(rho.min()), "theta_max": float(rho.max()),
        "theta_head": [float(x) for x in th[:3]],
        "theta_tail": [float(x) for x in th[-3:]],
        "finite": bool(np.isfinite(rho).all() and np.isfinite(v).all()
                       and np.isfinite(G).all()),
        "closure_max_rel": float(np.abs(theta_mom - rho).max()
                                 / np.abs(rho).max()),
        "axis_vr_absmax": float(np.abs(v[0, :, 0]).max()),
        "vmax": float(np.abs(uz).max()),
    }
    print("DPCOMPACT %s th=[%.6g,%.6g] dth=%.4g uz=%.3g (%.3g mm/s) ratio=%.3g fin=%s"
          % (tag, out["theta_min"], out["theta_max"], dth_meas, u_bulk,
             out["u_bulk_mm_s"], out["balance_ratio"], out["finite"]))
    if os.environ.get("DP_PROFILE"):
        # Where does the beta-independent momentum source live?  Steady momentum
        # balance in the split book is  cs^2 dTheta/dz + n*beta*u = 0, so the
        # per-cell residual scaled by the pressure force says whether the spurious
        # source is spread through the bulk or pinned to the faces / the axis row.
        dth_dz = np.gradient(th)
        res = CS2 * dth_dz + THETA_ABS * BETA * uz
        ref = CS2 * float(np.mean(np.abs(dth_dz[2:-2])))
        pr = (0, 1, 2, 5, 10, 20, 30, NZ - 3, NZ - 2, NZ - 1)
        print("DPPROFILE uz = " + " ".join("%d:%.3g" % (q, uz[q]) for q in pr))
        print("DPPROFILE u/udarcy = " + " ".join(
            "%.3g" % (uz[q] / (CS2 * dth_dz[q] / (THETA_ABS * BETA)))
            for q in (2, 10, 20, 30, NZ - 3)))
        print("DPPROFILE res/ref = " + " ".join("%.3g" % (res[q] / ref) for q in pr))
        print("DPPROFILE vr row = " + " ".join("%.3g" % x for x in v[:, NZ // 2, 0]))
    return out


def main():
    dtheta_total = float(sys.argv[1]) if len(sys.argv) > 1 else 1925.0
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    print("DPCONST " + json.dumps({
        "beta": BETA, "nu_lu": NU_LU, "dc_lu": DC_LU, "n": THETA_ABS,
        "u_pred_lu": CS2 * dtheta_total / (THETA_ABS * BETA * L_LU),
        "dp_target_Pa": CS2 * RHO_U2 * dtheta_total,
        "dt": DT,
    }, sort_keys=True))
    s = solver(dtheta_total)
    last = report(s, "ic", dtheta_total)
    for k in range(steps):
        s.step()
        if (k + 1) % 250 == 0:
            last = report(s, "step%d" % (k + 1), dtheta_total)
    print("DPSUMMARY " + json.dumps(last, sort_keys=True))


if __name__ == "__main__":
    main()
