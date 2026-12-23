"""Which (Theta, n) BOOK can the ax pressure carrier actually run? Probe, not a gate.

The pressure arm's momentum equation is (loader docstring, and the kernel):
    D_t u = -(cs^2/n) grad Theta - beta u + ...
so `n = eqRefDensity` enters as the LU DENSITY that divides the pressure drive,
and Theta = p_LU/cs^2 is the pressure dressed as a zeroth moment.  The two are
different physical quantities, so the pair is NOT free up to a common scale:
for the Darcy leg `cs^2 dTheta/dz / n = beta u` to reproduce `dp = eps mu Dc u`,
n must be the dimensionless reference density rho_phys/rho_ref = 1.

The DP leg set n = THETA_ABS = 4.89e6 (the 1-atm pressure carrier)
and imposed dTheta = 1925 (the 39.8 Pa drop in Theta units).  That is the same
pair with n multiplied by 4.89e6 alone: the pressure drive is then 4.89e6x too
weak, which is the "1724x low" of report 8.21 -- read against a 5.1e-10 LU
momentum-balance target the measured 1.448e-6 is 2824x HIGH, whose size is the
spurious source the report localised at the faces.

This probe runs the SAME leg under four books and one conditioning point:

  BOOK=rel    n=1,     Theta = 1            .. 1 + dTheta        (gauge around 1)
  BOOK=abs    n=1,     Theta = THETA_ABS    .. THETA_ABS + dTheta (1 atm in Theta)
  BOOK=gauge  n=THETA_ABS, Theta = THETA_ABS .. + dTheta          (the leg)
  BOOK=cond   n=N_COND, Theta = 1 .. 1 + dTheta                   (loader's conditioning idea)

Usage: PYTHONPATH=src python scripts/experiments/ax_pressure_dp_book.py <book> <dtheta> <steps>
Prints one BOOKLINE per reported step and a BOOKSUMMARY json last.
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

import ax_pressure_h1_darcy as H1  # noqa: N812  shared fixture constants

NR, NZ, DX, DT = H1.NR, H1.NZ, H1.DX, H1.DT
POROSITY, DC = H1.POROSITY, H1.DC
NU, P0, R_GAS, T_REF = H1.NU, H1.P0, H1.R_GAS, H1.T_REF
CS2, U_REF, U_LU = H1.CS2, H1.U_REF, H1.U_LU
NU_LU, DC_LU, BETA, L_LU = H1.NU_LU, H1.DC_LU, H1.BETA, H1.L_LU
RHO_U2 = H1.RHO_U2
THETA_ABS = H1.THETA_ABS
N_COND = float(os.environ.get("N_COND", "500"))


def book_pair(book, dtheta_total):
    """(n_carrier, theta_lo, theta_hi) for one book."""
    if book == "rel":
        return 1.0, 1.0, 1.0 + dtheta_total
    if book == "abs":
        # BOOK_THETA0 probes whether the level itself (Theta/n >> 1) drives the
        # face-row instability: same closure, same n=1, only the level changes.
        t0 = float(os.environ.get("BOOK_THETA0", THETA_ABS))
        return 1.0, t0, t0 + dtheta_total
    if book == "gauge":
        return THETA_ABS, THETA_ABS, THETA_ABS + dtheta_total
    if book == "cond":
        return N_COND, 1.0, 1.0 + dtheta_total
    raise SystemExit("unknown BOOK %r (rel|abs|gauge|cond)" % book)


def solver(book, dtheta_total):
    n_carrier, theta_lo, theta_hi = book_pair(book, dtheta_total)
    if os.environ.get("BOOK_IGNORE_GUARD") == "1":
        # Probe-only: the f32-motivated reference-state guard raises for the
        # absolute book (Theta/n = 4.9e6).  The f64 book cancels the seed
        # residual exactly, which is the hypothesis under test here.
        from LBM.LBM_ax._evolution import AxialEvolution
        AxialEvolution._check_pressure_arm_gauge = lambda self: None
        print("BOOKGUARD bypassed (BOOK_IGNORE_GUARD=1)")
    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f64)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1) * DX, Ly=float(NZ) * DX, nz=NZ, dx=DX, dt=DT,
        isPoro=True, isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    bc1 = os.environ.get("BOOK_BC1", "wall")
    bc_out = os.environ.get("BOOK_BC2", "outlet_pressure")
    bc1_enum = {"wall": BC_FLOW.wall, "outlet_pressure": BC_FLOW.outlet_pressure,
                "pressure": BC_FLOW.outlet_pressure}[bc1]
    bc_out_enum = {"outlet_pressure": BC_FLOW.outlet_pressure,
                   "wall": BC_FLOW.wall}[bc_out]
    s.bc = [BC_FLOW.axis, bc1_enum, bc_out_enum, bc_out_enum]
    s.set_BCs(s.bc)
    s.set_viscosity(NU)
    s.solid.fill(1.0 - POROSITY)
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
    s.set_poro_Darcy_high(mask, float(os.environ.get("BOOK_DC", DC)))
    s.set_gas_state(P0, R_GAS, T_REF)
    _load_eq_split({"eqSplit": "pressure", "eqRefDensity": float(n_carrier)},
                   s, logging.getLogger("book"))
    s.set_rho_BC_value(2, theta_hi)   # j = 0, upstream
    s.set_rho_BC_value(3, theta_lo)   # j = nz-1, downstream
    if os.environ.get("BOOK_LINEAR_IC") == "1":
        # The H1 fixture seeds a linear Theta ramp; the uniform-IC book puts the
        # whole imposed drop on the face row at step 1 (a Theta_hi/Theta_lo jump
        # in the closure's mass book => a clamped face velocity).
        ramp = np.linspace(theta_hi, theta_lo, NZ)[None, :] * np.ones((NR, 1))
        s.rho.from_numpy(np.ascontiguousarray(ramp, dtype=np.float64))
        print("BOOKIC linear ramp [%.6g, %.6g]" % (theta_hi, theta_lo))
    else:
        s.rho.from_numpy(np.full((NR, NZ), theta_lo, dtype=np.float64))
    uv = np.zeros((NR, NZ, 3), dtype=np.float64)
    s.v.from_numpy(uv)
    s.v_raw.from_numpy(uv)
    s.init_simulation()
    s.flow.init_flow_strict()
    return s, n_carrier, theta_lo, theta_hi


def moments(s):
    """Row-wise moment book of the STORED distributions (no kernel instrumentation).

    `_macro_local` reads: rho = sum(G)/r, mr_raw = sum(e_r G), then (split arm)
    mr = mr_raw + 0.5*r*at_static*(Theta - n), u_r = mr/(r*n) reconstructed.
    Everything except the drag acceleration is visible here, so the probe prints
    the two halves of the book separately -- that is where a face-row mismatch
    shows up.
    """
    G = s.G_comp.to_numpy()
    r = s.r_field.to_numpy()[:, None]
    e = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
                  [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=np.float64)
    m0 = G.sum(axis=2)
    mr = np.einsum("k,ijk->ij", e[:, 0], G)
    mz = np.einsum("k,ijk->ij", e[:, 1], G)
    return G, r, m0, mr, mz


def report(s, tag, book, n_carrier, dtheta_total, theta_lo, theta_hi):
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    G, r, m0, mr, mz = moments(s)
    th = rho[NR // 2, :]
    uz = v[NR // 2, :, 1]
    dth_meas = float(th[0] - th[-1])
    u_bulk = float(np.mean(uz[2:-2]))
    # momentum balance in THIS book: cs^2 dTheta/dz / n  ==  beta u
    jj = np.arange(2, NZ - 2)
    slope = float(np.polyfit(jj, th[2:-2], 1)[0]) if th[2:-2].size > 2 else 0.0
    u_bal = CS2 * slope / (n_carrier * BETA) if n_carrier > 0 else float("nan")
    # the raw first-moment book offset the read side has to take out
    at_static = (1.0 / 3.0) / (r / DX)
    readback = 0.5 * r * at_static * (m0 / r - n_carrier)
    u_raw_r = (mr / (r * n_carrier))
    finite = bool(np.isfinite(rho).all() and np.isfinite(v).all()
                  and np.isfinite(G).all())
    out = {
        "book": book, "tag": tag, "n": float(n_carrier),
        "theta_lo": float(theta_lo), "theta_hi": float(theta_hi),
        "dtheta_imposed": float(dtheta_total), "dtheta_meas": dth_meas,
        "dp_meas_Pa": CS2 * RHO_U2 * dth_meas,
        "dp_book_Pa": CS2 * RHO_U2 * dth_meas / n_carrier,
        "u_bulk_lu": u_bulk, "u_bulk_mm_s": u_bulk * U_REF * 1e3,
        "u_balance_lu": u_bal, "u_darcy_lu": U_LU,
        "theta_min": float(rho.min()), "theta_max": float(rho.max()),
        "vr_max": float(np.abs(v[:, :, 0]).max()),
        "vmax": float(np.abs(uz).max()),
        "finite": finite,
        "mr_raw_over_rn_mid": float(u_raw_r[NR // 2, NZ // 2]),
        "readback_over_rn_mid": float(readback[NR // 2, NZ // 2] / (r[NR // 2, 0] * n_carrier)),
        "uz_prof": [float(x) for x in uz],
    }
    print("BOOKLINE %s th=[%.6g,%.6g] dth=%.6g uz=%.3g bal=%.3g darcy=%.3g imax=%.3g fin=%s"
          % (tag, out["theta_min"], out["theta_max"], dth_meas, u_bulk,
             u_bal, U_LU, out["vmax"], finite))
    print("BOOKPROF uz = " + " ".join("%d:%.3g" % (q, uz[q]) for q in
                                      (0, 1, 2, 5, 10, 20, 30, NZ - 3, NZ - 2, NZ - 1)))
    print("BOOKPROF vr = " + " ".join("%d:%.3g" % (q, v[0, q, 0]) for q in
                                      (0, 5, 10, 20, 30, NZ - 1)))
    return out


def main():
    book = sys.argv[1] if len(sys.argv) > 1 else "rel"
    dtheta_total = float(sys.argv[2]) if len(sys.argv) > 2 else 1925.0
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    s, n_carrier, theta_lo, theta_hi = solver(book, dtheta_total)
    print("BOOKCONST " + json.dumps({
        "book": book, "n": float(n_carrier), "beta": BETA, "nu_lu": NU_LU,
        "dc_lu": DC_LU, "theta_lo": float(theta_lo), "theta_hi": float(theta_hi),
        "u_darcy_lu": U_LU, "u_balance_lu": CS2 * dtheta_total / (n_carrier * BETA * L_LU),
        "dt": DT, "fp64": True,
    }, sort_keys=True))
    last = report(s, "ic", book, n_carrier, dtheta_total, theta_lo, theta_hi)
    for k in range(steps):
        s.step()
        if k < 10 or (k + 1) % 50 == 0:
            last = report(s, "step%d" % (k + 1), book, n_carrier,
                          dtheta_total, theta_lo, theta_hi)
        if not np.isfinite(s.rho.to_numpy()).all():
            print("BOOKNAN at step %d" % (k + 1))
            break
    print("BOOKSUMMARY " + json.dumps(last, sort_keys=True))


if __name__ == "__main__":
    main()
